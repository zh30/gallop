//! Real-weight verification & M2 Max throughput benchmark for `Qwen/Qwen4-35B-A3B` (MLX affine 4-bit).

use anyhow::Result;
use clap::Parser;
use gallop_engine::{render_qwen4_prompt, LogitsMode, Qwen4MetalModel, Qwen4StreamParser, ParsedStreamEvent};
use gallop_metal::MetalContext;
use gallop_protocol::{ChatCompletionRequest, ChatMessage, MessageContent, ReasoningEffort};
use gallop_weights::Qwen4ModelFiles;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Parser)]
struct Cli {
    #[arg(long, default_value = "/Users/zhanghe/.gallop/models/Qwen4-35B-A3B-4bit")]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 32_768)]
    max_ctx: usize,
    #[arg(long, default_value_t = 96)]
    max_tokens: usize,
    #[arg(long, default_value = "off")]
    effort: String,
    #[arg(long, default_value = "用简洁的中文解释一下为什么天空是蓝色的？")]
    prompt: String,
    #[arg(long)]
    test_sparse_qsa: bool,
    #[arg(long)]
    profile: bool,
}

fn argmax(logits: &[f32]) -> (u32, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i as u32, best_v)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t0 = Instant::now();
    let ctx = Arc::new(MetalContext::new()?);
    let files = Qwen4ModelFiles::open(&cli.model_dir)?;
    println!(
        "Opened Qwen4 checkpoint in {:.2}s: GPU weights = {:.2} GiB, MMap PLE = {:.2} GiB, norms_fold_one = {}",
        t0.elapsed().as_secs_f32(),
        files.gpu_weights_mib() as f32 / 1024.0,
        files.ple_mmap_mib() as f32 / 1024.0,
        files.norms_need_fold_one,
    );
    let stop_ids = files.config.stop_token_ids.clone();
    let tokenizer = Tokenizer::from_file(&files.tokenizer_path)
        .map_err(|e| anyhow::anyhow!("tokenizer error: {e}"))?;

    let t_load = Instant::now();
    let mut model = Qwen4MetalModel::load(ctx, files, cli.max_ctx)?;
    println!(
        "Zero-copy Metal load done in {:.2}s (State Arena = {:.1} MiB, Scratch = {:.1} MiB)",
        t_load.elapsed().as_secs_f32(),
        model.state_arena.total_bytes() as f32 / (1024.0 * 1024.0),
        model.scratch.total_bytes() as f32 / (1024.0 * 1024.0),
    );

    let req = ChatCompletionRequest {
        model: "qwen4-35b-a3b".into(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: Some(MessageContent::Text(cli.prompt.clone())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
        }],
        tools: None,
        tool_choice: None,
        temperature: Some(0.0),
        top_p: None,
        max_tokens: Some(cli.max_tokens),
        max_completion_tokens: None,
        stream: Some(false),
        stop: None,
        reasoning_effort: Some(serde_json::json!(cli.effort)),
        seed: Some(42),
    };
    let (rendered, thinking) = render_qwen4_prompt(&req, ReasoningEffort::High);
    let enc = tokenizer
        .encode(rendered.as_str(), false)
        .map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
    println!("Prompt tokens: {} (thinking_prefilled={thinking}) ids={:?}", prompt_ids.len(), &prompt_ids[..prompt_ids.len().min(32)]);

    // Quick 1-token sanity probe ("Hello" = 9707) from fresh state!
    if std::env::var("QWEN4_PROBE_ONE").is_ok() {
        let l1 = model.forward(&[9707], LogitsMode::LastTokenOnly)?;
        let mut t5: Vec<(usize, f32)> = l1.iter().copied().enumerate().collect();
        t5.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        t5.truncate(5);
        println!("Single-token [9707 'Hello'] top-5:");
        for (id, val) in &t5 {
            println!("  id={id:6} logit={val:8.3} text={:?}", tokenizer.decode(&[*id as u32], false).unwrap_or_default());
        }
        model.state_arena.reset();
    }

    // 1. Prefill
    let t_pf = Instant::now();
    let mut logits = model.forward(&prompt_ids, LogitsMode::LastTokenOnly)?;
    let pf_s = t_pf.elapsed().as_secs_f64();
    let nan_count = logits.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan_count, 0, "NaN/Inf detected in prefill logits!");

    // Show top-5 first tokens
    let mut top5: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top5.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    top5.truncate(5);
    println!(
        "Prefill {} tok in {:.1} ms ({:.1} tok/s), top-5 first token logits:",
        prompt_ids.len(),
        pf_s * 1000.0,
        prompt_ids.len() as f64 / pf_s
    );
    for (id, val) in &top5 {
        let s = tokenizer.decode(&[*id as u32], false).unwrap_or_default();
        println!("  id={id:6} logit={val:8.3} text={s:?}");
    }

    // 2. Greedy Decode
    let mut parser = Qwen4StreamParser::new(thinking);
    let mut reasoning_out = String::new();
    let mut content_out = String::new();
    let t_dec = Instant::now();
    let mut gen_count = 0usize;
    let (mut next_tok, _) = argmax(&logits);

    while gen_count < cli.max_tokens {
        gen_count += 1;
        if stop_ids.contains(&next_tok) {
            break;
        }
        if let Ok(piece) = tokenizer.decode(&[next_tok], false) {
            let mut stop = false;
            for ev in parser.push_text(&piece) {
                match ev {
                    ParsedStreamEvent::ReasoningDelta(r) => reasoning_out.push_str(&r),
                    ParsedStreamEvent::ContentDelta(c) => content_out.push_str(&c),
                    ParsedStreamEvent::ToolCall { name, arguments, .. } => {
                        content_out.push_str(&format!("\n[TOOL_CALL {name}({arguments})]\n"));
                    }
                    ParsedStreamEvent::EndSampling => stop = true,
                }
            }
            if stop {
                break;
            }
        }
        if gen_count >= cli.max_tokens {
            break;
        }
        logits = model.forward(&[next_tok], LogitsMode::LastTokenOnly)?;
        let nans = logits.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(nans, 0, "NaN/Inf detected at decode step {gen_count}!");
        next_tok = argmax(&logits).0;
    }
    for ev in parser.finish() {
        match ev {
            ParsedStreamEvent::ReasoningDelta(r) => reasoning_out.push_str(&r),
            ParsedStreamEvent::ContentDelta(c) => content_out.push_str(&c),
            _ => {}
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    println!(
        "\nDecoded {gen_count} tok in {:.2}s => {:.2} tok/s",
        dec_s,
        gen_count as f64 / dec_s
    );
    if !reasoning_out.is_empty() {
        println!("\n--- THINKING ---\n{reasoning_out}");
    }
    println!("\n--- RESPONSE ---\n{content_out}\n");

    // 3. Optional Sparse QSA (> 2048 tokens) & Stage Breakdown Profiler
    if cli.profile {
        println!("\n=== [STAGE BREAKDOWN @ B=1, seq={}] ===", model.state_arena.seq_pos);
        let p = model.profile_decode_stages(9707)?;
        let stage_sum = p.embed_ple_ms + p.hc_ms + p.deltanet_proj_ms + p.deltanet_core_ms
            + p.qsa_proj_ms + p.qsa_core_ms + p.moe_router_ms + p.moe_switch_ms
            + p.moe_shared_ms + p.lm_head_ms;
        println!("  True Single-CB E2E : {:6.2} ms ({:.1} tok/s)", p.total_ms, 1000.0 / p.total_ms);
        println!("  Embed + PLE        : {:6.2} ms", p.embed_ple_ms);
        println!("  Hyper-Connections  : {:6.2} ms (193 MB -> {:.0} GB/s)", p.hc_ms, 193.0 / p.hc_ms.max(0.01));
        println!("  DeltaNet Proj (30L): {:6.2} ms (566 MB -> {:.0} GB/s)", p.deltanet_proj_ms, 566.0 / p.deltanet_proj_ms.max(0.01));
        println!("  DeltaNet Core (30L): {:6.2} ms (120 MB -> {:.0} GB/s)", p.deltanet_core_ms, 120.0 / p.deltanet_core_ms.max(0.01));
        println!("  QSA Proj (10L)     : {:6.2} ms (161 MB -> {:.0} GB/s)", p.qsa_proj_ms, 161.0 / p.qsa_proj_ms.max(0.01));
        println!("  QSA Core (10L)     : {:6.2} ms", p.qsa_core_ms);
        println!("  MoE Router (40L)   : {:6.2} ms ( 42 MB -> {:.0} GB/s)", p.moe_router_ms, 42.0 / p.moe_router_ms.max(0.01));
        println!("  MoE Switch (40L)   : {:6.2} ms (566 MB -> {:.0} GB/s)", p.moe_switch_ms, 566.0 / p.moe_switch_ms.max(0.01));
        println!("  MoE Shared (40L)   : {:6.2} ms ( 71 MB -> {:.0} GB/s)", p.moe_shared_ms, 71.0 / p.moe_shared_ms.max(0.01));
        println!("  LM Head (248K)     : {:6.2} ms (286 MB -> {:.0} GB/s)", p.lm_head_ms, 286.0 / p.lm_head_ms.max(0.01));
        println!("  (Sum of separate-CB stages: {:6.2} ms)", stage_sum);
    }

    if cli.test_sparse_qsa {
        println!("\n=== Testing Sparse QSA path (kv_len > 2048) ===");
        model.state_arena.reset();
        let mut long_ids = Vec::with_capacity(2400);
        while long_ids.len() < 2350 {
            long_ids.extend_from_slice(&prompt_ids);
        }
        long_ids.truncate(2350);
        let t_sp = Instant::now();
        let sp_logits = model.forward(&long_ids, LogitsMode::LastTokenOnly)?;
        let sp_nans = sp_logits.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(sp_nans, 0, "NaN in sparse QSA prefill!");
        let (tok0, val0) = argmax(&sp_logits);
        let t_sd = Instant::now();
        let mut cur = tok0;
        let mut sparse_seq = vec![cur];
        for step in 0..16 {
            let l = model.forward(&[cur], LogitsMode::LastTokenOnly)?;
            assert_eq!(l.iter().filter(|v| !v.is_finite()).count(), 0, "NaN in sparse decode {step}");
            cur = argmax(&l).0;
            sparse_seq.push(cur);
        }
        let sd_s = t_sd.elapsed().as_secs_f64();
        println!(
            "Sparse QSA (2350 ctx): prefill={:.1} tok/s (top0={tok0}, logit={val0:.2}), sparse decode 16 tok = {:.2} tok/s (0 NaNs!)",
            long_ids.len() as f64 / t_sp.elapsed().as_secs_f64(),
            16.0 / sd_s
        );
        println!("Sparse greedy_8={:?}", &sparse_seq[..8]);
        if cli.profile {
            let ps = model.profile_decode_stages(9707)?;
            println!("  [SPARSE @ seq={}] E2E={:.2} ms ({:.1} tok/s) | QSA Core={:.2} ms",
                ps.seq_pos, ps.total_ms, 1000.0 / ps.total_ms, ps.qsa_core_ms);
        }
    }

    Ok(())
}
