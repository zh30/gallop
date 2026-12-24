//! Real-weight verification & M2 Max throughput benchmark for `Qwen/Qwen4-35B-A3B` (MLX affine 4-bit).

use anyhow::Result;
use clap::Parser;
use gallop_engine::{
    propose_suffix_draft_adaptive, render_qwen4_prompt, LogitsMode, ParsedStreamEvent,
    Qwen4MetalModel, Qwen4StreamParser,
};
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
    #[arg(long)]
    test_speculative: bool,
    #[arg(long)]
    test_mtp: bool,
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
        "Opened Qwen4 checkpoint in {:.2}s: GPU weights = {:.2} GiB, MMap PLE = {:.2} GiB, MTP = {} (fold_one={}), norms_fold_one = {}",
        t0.elapsed().as_secs_f32(),
        files.gpu_weights_mib() as f32 / 1024.0,
        files.ple_mmap_mib() as f32 / 1024.0,
        if files.has_mtp { format!("{:.1} MiB", files.mtp_weights_bytes as f64 / (1024.0 * 1024.0)) } else { "none".into() },
        files.mtp_norms_need_fold_one,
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
    let logits = model.forward(&prompt_ids, LogitsMode::LastTokenOnly)?;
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
        let (tok_gpu, _val_gpu, has_nan) = model.forward_decode_argmax_gpu(next_tok)?;
        assert!(!has_nan, "NaN/Inf detected at decode step {gen_count}!");
        next_tok = tok_gpu;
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
        println!("\n{}", model.profile_bandwidth_ledger(9707)?.format_table());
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
            let (tok_next, _, has_nan) = model.forward_decode_argmax_gpu(cur)?;
            assert!(!has_nan, "NaN in sparse decode {step}");
            cur = tok_next;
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

    if cli.test_speculative {
        println!("\n=== Testing Qwen4 Lossless Speculative Verify + Bit-Exact Rollback ===");
        let code_prompt = "Below is a Rust function. Reproduce it verbatim with one extra doc comment line at the top:\n```rust\npub fn compute_prefix_match_len(live: &[u32], prompt: &[u32]) -> usize {\n    let limit = prompt.len().saturating_sub(1);\n    live.iter()\n        .zip(prompt.iter())\n        .take_while(|(a, b)| a == b)\n        .count()\n        .min(limit)\n}\n```\nOutput ONLY the updated Rust code block:";
        let spec_req = ChatCompletionRequest {
            model: "qwen4-35b-a3b".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(MessageContent::Text(code_prompt.into())),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
            }],
            tools: None,
            tool_choice: None,
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(96),
            max_completion_tokens: None,
            stream: Some(false),
            stop: None,
            reasoning_effort: Some(serde_json::json!("off")),
            seed: Some(42),
        };
        let (spec_rendered, _) = render_qwen4_prompt(&spec_req, ReasoningEffort::High);
        let spec_ids: Vec<u32> = tokenizer
            .encode(spec_rendered.as_str(), false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?
            .get_ids()
            .to_vec();

        // 1. Reference pure B=1 greedy sequence (64 tokens)
        model.state_arena.reset();
        let l0 = model.forward(&spec_ids, LogitsMode::LastTokenOnly)?;
        let first_tok = argmax(&l0).0;
        let ckpt_after_pf = model.state_arena.capture_checkpoint();
        let t_b1 = Instant::now();
        let mut ref_seq = vec![first_tok];
        let mut cur = first_tok;
        for _ in 1..64 {
            let (nt, _, has_nan) = model.forward_decode_argmax_gpu(cur)?;
            assert!(!has_nan);
            ref_seq.push(nt);
            cur = nt;
            if stop_ids.contains(&cur) {
                break;
            }
        }
        let b1_s = t_b1.elapsed().as_secs_f64();
        println!(
            "  [REF B=1]  {} tok in {:.3}s => {:.2} tok/s",
            ref_seq.len(),
            b1_s,
            ref_seq.len() as f64 / b1_s
        );

        // 2. Benchmark raw verify(K=4, 5, 6, 7, 8) + rollback(keep=2)
        for &k in &[4usize, 5usize, 6usize, 7usize, 8usize] {
            model.state_arena.restore_checkpoint(&ckpt_after_pf);
            let probe = &ref_seq[..k.min(ref_seq.len())];
            let t_v = Instant::now();
            let (guard, res) = model.forward_verify_argmax_gpu(probe)?;
            let v_ms = t_v.elapsed().as_secs_f64() * 1000.0;
            let t_rb = Instant::now();
            model.rollback_speculative(guard, &probe[..2]);
            let rb_ms = t_rb.elapsed().as_secs_f64() * 1000.0;
            assert!(res.iter().all(|&(_, _, nan)| !nan));
            println!(
                "  [VERIFY B={k}] forward={v_ms:.2} ms ({:.2} ms/tok, max {:.1} tok/s) | rollback(keep=2)={rb_ms:.2} ms",
                v_ms / k as f64,
                (k as f64 * 1000.0) / v_ms,
            );
        }

        // 3. Full lossless speculative decode loop with `propose_suffix_draft_adaptive` + BIT-EXACT parity check!
        model.state_arena.restore_checkpoint(&ckpt_after_pf);
        let mut hist = spec_ids.clone();
        let mut spec_seq = vec![first_tok];
        let mut cur_anchor = first_tok;
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let mut verify_calls = 0usize;
        let t_spec = Instant::now();

        while spec_seq.len() < ref_seq.len() && !stop_ids.contains(&cur_anchor) {
            let rem = ref_seq.len() - spec_seq.len();
            if rem >= 2 {
                if let Some(prop) = propose_suffix_draft_adaptive(&hist, cur_anchor, 7.min(rem)) {
                    verify_calls += 1;
                    let k_draft = prop.draft_tokens.len();
                    draft_proposed += k_draft;
                    let mut block = Vec::with_capacity(1 + k_draft);
                    block.push(cur_anchor);
                    block.extend_from_slice(&prop.draft_tokens);
                    let (guard, verified) = model.forward_verify_argmax_gpu(&block)?;
                    let mut accepted = 0usize;
                    let mut next_tok = verified[0].0;
                    for i in 0..k_draft {
                        let pred = verified[i].0;
                        if pred == prop.draft_tokens[i] {
                            accepted += 1;
                            next_tok = verified[i + 1].0;
                        } else {
                            next_tok = pred;
                            break;
                        }
                    }
                    draft_accepted += accepted;
                    let keep = 1 + accepted;
                    model.rollback_speculative(guard, &block[..keep]);
                    hist.extend_from_slice(&block[..keep]);
                    for &d_tok in &prop.draft_tokens[..accepted] {
                        spec_seq.push(d_tok);
                        if stop_ids.contains(&d_tok) || spec_seq.len() >= ref_seq.len() {
                            break;
                        }
                    }
                    if spec_seq.len() < ref_seq.len() && !stop_ids.contains(spec_seq.last().unwrap()) {
                        spec_seq.push(next_tok);
                        cur_anchor = next_tok;
                    } else {
                        break;
                    }
                    continue;
                }
            }
            let (nt, _, has_nan) = model.forward_decode_argmax_gpu(cur_anchor)?;
            assert!(!has_nan);
            hist.push(cur_anchor);
            spec_seq.push(nt);
            cur_anchor = nt;
        }
        let spec_s = t_spec.elapsed().as_secs_f64();
        let exact_matches = ref_seq.iter().zip(spec_seq.iter()).filter(|(a, b)| a == b).count();
        println!(
            "  [SPEC CODE] {} tok in {:.3}s => {:.2} tok/s ({:.2}x vs B=1!) | verify_calls={verify_calls} accepted={draft_accepted}/{draft_proposed} ({:.1}%) | PARITY={exact_matches}/{}",
            spec_seq.len(),
            spec_s,
            spec_seq.len() as f64 / spec_s,
            b1_s / spec_s,
            if draft_proposed > 0 { 100.0 * draft_accepted as f64 / draft_proposed as f64 } else { 0.0 },
            ref_seq.len(),
        );
        assert_eq!(
            ref_seq, spec_seq,
            "Speculative decode diverged from pure B=1 reference!"
        );
        println!("  [SPEC CODE] 100% BIT-EXACT PARITY VERIFIED!");
    }

    if cli.test_mtp {
        println!("\n=== Testing Official Qwen4 1207 Neural MTP Speculative Decoding ===");
        anyhow::ensure!(model.has_mtp(), "No mtp.safetensors loaded in model directory!");

        let workloads: Vec<(&str, Vec<u32>)> = vec![
            ("ZH PROSE", prompt_ids.clone()),
            (
                "NEW CODE",
                {
                    let req_c = ChatCompletionRequest {
                        model: "qwen4-35b-a3b".into(),
                        messages: vec![
                            ChatMessage {
                                role: "system".into(),
                                content: Some(MessageContent::Text(
                                    "You are an expert Rust systems programmer.".into(),
                                )),
                                tool_calls: None,
                                tool_call_id: None,
                                name: None,
                                reasoning_content: None,
                            },
                            ChatMessage {
                                role: "user".into(),
                                content: Some(MessageContent::Text(
                                    "Write a clean lock-free ring buffer in Rust with push, pop, and len methods, using AtomicUsize and MaybeUninit.".into(),
                                )),
                                tool_calls: None,
                                tool_call_id: None,
                                name: None,
                                reasoning_content: None,
                            },
                        ],
                        tools: None,
                        tool_choice: None,
                        temperature: Some(0.0),
                        top_p: None,
                        max_tokens: Some(64),
                        max_completion_tokens: None,
                        stream: Some(false),
                        stop: None,
                        reasoning_effort: Some(serde_json::json!("off")),
                        seed: None,
                    };
                    let (p_str, _) = render_qwen4_prompt(&req_c, ReasoningEffort::High);
                    tokenizer
                        .encode(p_str.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("encode error: {e}"))?
                        .get_ids()
                        .to_vec()
                },
            ),
        ];

        for (label, w_ids) in &workloads {
            // 1. Pure B=1 reference (64 tokens)
            model.state_arena.reset();
            let l0 = model.forward(w_ids, LogitsMode::LastTokenOnly)?;
            let first_tok = argmax(&l0).0;
            let t_b1 = Instant::now();
            let mut ref_seq = vec![first_tok];
            let mut cur = first_tok;
            for _ in 1..64 {
                let (nt, _, has_nan) = model.forward_decode_argmax_gpu(cur)?;
                assert!(!has_nan);
                ref_seq.push(nt);
                cur = nt;
                if stop_ids.contains(&cur) {
                    break;
                }
            }
            let b1_s = t_b1.elapsed().as_secs_f64();
            println!(
                "\n  [{label}] REF B=1: {} tok in {:.3}s => {:.2} tok/s",
                ref_seq.len(),
                b1_s,
                ref_seq.len() as f64 / b1_s
            );

            // 2. Test K=1, 2, 3, 4 neural MTP drafts with 100% bit-exact parity!
            for &k_draft in &[1usize, 2usize, 3usize, 4usize] {
                model.state_arena.reset();
                let l0 = model.forward(w_ids, LogitsMode::LastTokenOnly)?;
                let first_tok = argmax(&l0).0;
                assert!(model.mtp_is_synced(), "MTP must be synced right after prefill");

                let mut mtp_seq = vec![first_tok];
                let mut cur_anchor = first_tok;
                let mut rounds = 0usize;
                let mut total_proposed = 0usize;
                let mut total_accepted = 0usize;
                let mut pos_hits = vec![0usize; k_draft];
                let mut draft_ms_sum = 0.0f64;
                let mut verify_ms_sum = 0.0f64;
                let mut rb_ms_sum = 0.0f64;
                let t_mtp = Instant::now();

                while mtp_seq.len() < ref_seq.len() && !stop_ids.contains(&cur_anchor) {
                    let rem = ref_seq.len() - mtp_seq.len();
                    let k = k_draft.min(rem);
                    if k == 0 {
                        break;
                    }
                    rounds += 1;
                    let t_d = Instant::now();
                    let drafts = model.mtp_sync_and_draft_argmax(cur_anchor, k)?;
                    draft_ms_sum += t_d.elapsed().as_secs_f64() * 1000.0;
                    assert!(drafts.iter().all(|&(_, _, nan)| !nan), "NaN in MTP draft!");

                    let mut block = Vec::with_capacity(1 + drafts.len());
                    block.push(cur_anchor);
                    for &(dt, _, _) in &drafts {
                        block.push(dt);
                    }
                    let t_v = Instant::now();
                    let (guard, verified) = model.forward_verify_argmax_gpu(&block)?;
                    verify_ms_sum += t_v.elapsed().as_secs_f64() * 1000.0;
                    assert!(verified.iter().all(|&(_, _, nan)| !nan), "NaN in verify!");

                    let mut accepted = 0usize;
                    let mut next_tok = verified[0].0;
                    for i in 0..drafts.len() {
                        let pred = verified[i].0;
                        if pred == drafts[i].0 {
                            accepted += 1;
                            if i < pos_hits.len() {
                                pos_hits[i] += 1;
                            }
                            next_tok = verified[i + 1].0;
                        } else {
                            next_tok = pred;
                            break;
                        }
                    }
                    total_proposed += drafts.len();
                    total_accepted += accepted;
                    let keep = 1 + accepted;
                    let t_rb = Instant::now();
                    model.rollback_speculative(guard, &block[..keep]);
                    rb_ms_sum += t_rb.elapsed().as_secs_f64() * 1000.0;

                    for &(dt, _, _) in &drafts[..accepted] {
                        mtp_seq.push(dt);
                        if stop_ids.contains(&dt) || mtp_seq.len() >= ref_seq.len() {
                            break;
                        }
                    }
                    if mtp_seq.len() < ref_seq.len() && !stop_ids.contains(mtp_seq.last().unwrap()) {
                        mtp_seq.push(next_tok);
                        cur_anchor = next_tok;
                    } else {
                        break;
                    }
                }
                let mtp_s = t_mtp.elapsed().as_secs_f64();
                let exact = ref_seq.iter().zip(mtp_seq.iter()).filter(|(a, b)| a == b).count();
                let pos_pcts: Vec<String> = pos_hits
                    .iter()
                    .enumerate()
                    .map(|(i, &h)| format!("d{}={:.0}%", i + 1, 100.0 * h as f64 / rounds.max(1) as f64))
                    .collect();
                println!(
                    "  [{label}] MTP K={k_draft}: {} tok in {:.3}s => {:6.2} tok/s ({:.2}x vs B=1) | avg_commit={:.2} tok/rnd | acc={total_accepted}/{total_proposed} ({:.1}%: {}) | draft={:.2}ms ver={:.2}ms rb={:.2}ms | PARITY={exact}/{}",
                    mtp_seq.len(),
                    mtp_s,
                    mtp_seq.len() as f64 / mtp_s,
                    b1_s / mtp_s,
                    (rounds + total_accepted) as f64 / rounds.max(1) as f64,
                    100.0 * total_accepted as f64 / total_proposed.max(1) as f64,
                    pos_pcts.join(" "),
                    draft_ms_sum / rounds.max(1) as f64,
                    verify_ms_sum / rounds.max(1) as f64,
                    rb_ms_sum / rounds.max(1) as f64,
                    ref_seq.len(),
                );
                assert_eq!(ref_seq, mtp_seq, "MTP K={k_draft} diverged on {label}!");
            }
        }
        println!("  [MTP] 100% BIT-EXACT PARITY VERIFIED ACROSS ALL K=1..4 & WORKLOADS!");
    }

    Ok(())
}
