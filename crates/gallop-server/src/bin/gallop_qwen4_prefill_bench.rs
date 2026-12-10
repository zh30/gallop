//! Qwen4-35B-A3B Prefill RSI Profiler & Parity Verification Harness (Apple M2 Max 64 GB UMA).
//!
//! Measures:
//! 1. Strict Parity Anchors (`[PARITY-512]` dense & `[PARITY-2350]` sparse QSA):
//!    `first_max`, `top5_sum`, `greedy_8`, `nan_count = 0`.
//! 2. Warm Real-World Prefill Benchmarks:
//!    - `[PF-256 @ 0]`
//!    - `[PF-1024 @ 0]`
//!    - `[PF-2350 @ 0]` (crosses Dense -> Sparse QSA boundary)
//!    - `[PF-8192 @ 0]` (sustained long-context Sparse QSA)
//!    - `[PF-1024 @ 12K]` (Pi Agent tool-output suffix prefill at 12,288 ctx)
//! 3. 14-Stage Per-Kernel GPU Breakdown at `chunk = MAX_PREFILL_CHUNK` (`pos=0` AND `pos=12,288`).
//! 4. Decode Regression Quick-Check (`DEC-512` & `DEC-2350` sparse).

use anyhow::Result;
use clap::Parser;
use gallop_engine::{LogitsMode, Qwen4MetalModel, Qwen4PrefillStageProfile};
use gallop_metal::MetalContext;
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
    #[arg(long)]
    skip_long: bool,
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

fn top5_sum(logits: &[f32]) -> f32 {
    let mut top = [f32::NEG_INFINITY; 5];
    for &v in logits {
        if v > top[4] {
            top[4] = v;
            let mut j = 4;
            while j > 0 && top[j] > top[j - 1] {
                top.swap(j, j - 1);
                j -= 1;
            }
        }
    }
    top.iter().sum()
}

fn print_profile(label: &str, p: &Qwen4PrefillStageProfile) {
    let sum = p.ple_cpu_ms
        + p.embed_ple_gpu_ms
        + p.hc_ms
        + p.deltanet_proj_ms
        + p.deltanet_conv_ms
        + p.deltanet_recur_ms
        + p.qsa_proj_ms
        + p.qsa_prep_idx_ms
        + p.qsa_attn_ms
        + p.moe_router_tiles_ms
        + p.moe_switch_gate_up_ms
        + p.moe_switch_down_ms
        + p.moe_shared_ms
        + p.lm_head_ms;
    let pct = |x: f64| 100.0 * x / sum.max(1e-6);
    println!(
        "\n=== [PREFILL BREAKDOWN {label}: chunk={}, seq_pos={}] ===",
        p.chunk_len, p.seq_pos
    );
    println!(
        "  True Single-CB E2E       : {:7.2} ms  ({:7.1} tok/s)",
        p.total_single_cb_ms,
        (p.chunk_len as f64) * 1000.0 / p.total_single_cb_ms.max(1e-6)
    );
    println!("  0. CPU PLE Lookup        : {:7.2} ms  ({:5.1}%)", p.ple_cpu_ms, pct(p.ple_cpu_ms));
    println!("  1. Embed + PLE GPU       : {:7.2} ms  ({:5.1}%)", p.embed_ple_gpu_ms, pct(p.embed_ple_gpu_ms));
    println!("  2. Hyper-Connections 81x : {:7.2} ms  ({:5.1}%)", p.hc_ms, pct(p.hc_ms));
    println!("  3a. DeltaNet Projs (30L) : {:7.2} ms  ({:5.1}%)", p.deltanet_proj_ms, pct(p.deltanet_proj_ms));
    println!("  3b. DeltaNet Conv1d (30L): {:7.2} ms  ({:5.1}%)", p.deltanet_conv_ms, pct(p.deltanet_conv_ms));
    println!("  3c. DeltaNet Recur (30L) : {:7.2} ms  ({:5.1}%)", p.deltanet_recur_ms, pct(p.deltanet_recur_ms));
    println!("  4a. QSA Projs (10L)      : {:7.2} ms  ({:5.1}%)", p.qsa_proj_ms, pct(p.qsa_proj_ms));
    println!("  4b. QSA Prep+Idx (10L)   : {:7.2} ms  ({:5.1}%)", p.qsa_prep_idx_ms, pct(p.qsa_prep_idx_ms));
    println!("  4c. QSA Attn Core (10L)  : {:7.2} ms  ({:5.1}%)", p.qsa_attn_ms, pct(p.qsa_attn_ms));
    println!("  5a. MoE Router+Tile(40L) : {:7.2} ms  ({:5.1}%)", p.moe_router_tiles_ms, pct(p.moe_router_tiles_ms));
    println!("  5b. MoE Switch Up (40L)  : {:7.2} ms  ({:5.1}%)", p.moe_switch_gate_up_ms, pct(p.moe_switch_gate_up_ms));
    println!("  5c. MoE Switch Down(40L) : {:7.2} ms  ({:5.1}%)", p.moe_switch_down_ms, pct(p.moe_switch_down_ms));
    println!("  5d. MoE Shared+Red (40L) : {:7.2} ms  ({:5.1}%)", p.moe_shared_ms, pct(p.moe_shared_ms));
    println!("  6. Final HC + LM Head    : {:7.2} ms  ({:5.1}%)", p.lm_head_ms, pct(p.lm_head_ms));
    println!("  Sum of separate stages   : {:7.2} ms", sum);
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let ctx = Arc::new(MetalContext::new()?);
    let files = Qwen4ModelFiles::open(&cli.model_dir)?;
    let tokenizer = Tokenizer::from_file(&files.tokenizer_path)
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let mut model = Qwen4MetalModel::load(ctx, files, cli.max_ctx)?;
    let chunk = Qwen4MetalModel::max_prefill_chunk();
    println!(
        "Loaded Qwen4 (max_prefill_chunk={chunk}, StateArena={:.1} MiB, Scratch={:.1} MiB)",
        model.state_arena.total_bytes() as f64 / (1024.0 * 1024.0),
        model.scratch.total_bytes() as f64 / (1024.0 * 1024.0),
    );

    // Deterministic rich realistic coding + Chinese + English corpus for repeatable tokens
    let seed_text = concat!(
        "<|im_start|>system\nYou are an expert Rust and Apple Silicon Metal systems engineer.<|im_end|>\n",
        "<|im_start|>user\nAnalyze the following high-performance Metal compute kernel and explain how ",
        "simdgroup_matrix_multiply_accumulate interacts with threadgroup memory banks, occupancy cliffs, ",
        "and unified memory bandwidth on Apple M2 Max. 请同时用中文总结三条最关键的优化策略。\n",
        "```rust\n",
        "pub fn encode_grouped_moe(ctx: &MetalContext, x: BufSlice<'_>, experts: u32) {\n",
        "    // Coalesced row-major tile loading with 4 threadgroups per GPU core\n",
        "    for layer in 0..40 { dispatch_tile(layer, experts); }\n",
        "}\n```\n",
        "In addition, compare Gated DeltaNet recurrent state updates with QSA sparse block attention ",
        "across 16K context windows, focusing on arithmetic intensity, cache reuse, and FP16 precision bounds.<|im_end|>\n",
        "<|im_start|>assistant\n<|thought|>\n<|/thought|>\n"
    );
    let base_ids: Vec<u32> = tokenizer
        .encode(seed_text, false)
        .map_err(|e| anyhow::anyhow!("encode: {e}"))?
        .get_ids()
        .to_vec();

    let make_tokens = |len: usize| -> Vec<u32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            out.extend_from_slice(&base_ids);
        }
        out.truncate(len);
        out
    };

    // Warmup GPU pipelines & mmap PLE pages on our deterministic corpus
    let warm_ids = make_tokens(512);
    let _ = model.forward(&warm_ids, LogitsMode::LastTokenOnly)?;
    model.state_arena.reset();

    // 1. Parity Anchor @ 512 (Dense QSA) + Decode Quick-Check
    let t_p512 = Instant::now();
    let logits_512 = model.forward(&warm_ids, LogitsMode::LastTokenOnly)?;
    let ms_512 = t_p512.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(logits_512.iter().filter(|v| !v.is_finite()).count(), 0);
    let (tok0, max0) = argmax(&logits_512);
    let t5_512 = top5_sum(&logits_512);
    let mut g8_512 = vec![tok0];
    let mut cur = tok0;
    let t_dec512 = Instant::now();
    for _ in 0..15 {
        let l = model.forward(&[cur], LogitsMode::LastTokenOnly)?;
        assert_eq!(l.iter().filter(|v| !v.is_finite()).count(), 0);
        cur = argmax(&l).0;
        if g8_512.len() < 8 {
            g8_512.push(cur);
        }
    }
    let dec512_tps = 15.0 / t_dec512.elapsed().as_secs_f64();
    println!(
        "[PARITY-512] first_max={max0:.4} | top5_sum={t5_512:.4} | greedy_8={g8_512:?} | DEC-512={dec512_tps:.2} tok/s"
    );

    // 2. Warm Prefill Suite
    let bench_pf = |model: &mut Qwen4MetalModel, name: &str, ids: &[u32]| -> Result<(f64, Vec<f32>)> {
        model.state_arena.reset();
        let t = Instant::now();
        let l = model.forward(ids, LogitsMode::LastTokenOnly)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(l.iter().filter(|v| !v.is_finite()).count(), 0);
        let tps = (ids.len() as f64) * 1000.0 / ms;
        println!("[{name:14}] {:7.1} ms  ({:7.1} tok/s)", ms, tps);
        Ok((ms, l))
    };

    let ids_256 = make_tokens(256);
    let ids_1024 = make_tokens(1024);
    let ids_2350 = make_tokens(2350);

    let _ = bench_pf(&mut model, "PF-256 @ 0", &ids_256)?;
    println!("[PF-512 @ 0    ] {:7.1} ms  ({:7.1} tok/s)", ms_512, 512_000.0 / ms_512);
    let _ = bench_pf(&mut model, "PF-1024 @ 0", &ids_1024)?;

    // 3. Parity Anchor @ 2350 (Sparse QSA!) + Sparse Decode Quick-Check
    let (_, logits_2350) = bench_pf(&mut model, "PF-2350 @ 0", &ids_2350)?;
    let (stok0, smax0) = argmax(&logits_2350);
    let st5 = top5_sum(&logits_2350);
    let mut g8_2350 = vec![stok0];
    let mut scur = stok0;
    let t_sdec = Instant::now();
    for _ in 0..15 {
        let l = model.forward(&[scur], LogitsMode::LastTokenOnly)?;
        assert_eq!(l.iter().filter(|v| !v.is_finite()).count(), 0);
        scur = argmax(&l).0;
        if g8_2350.len() < 8 {
            g8_2350.push(scur);
        }
    }
    let sdec_tps = 15.0 / t_sdec.elapsed().as_secs_f64();
    println!(
        "[PARITY-2350] first_max={smax0:.4} | top5_sum={st5:.4} | greedy_8={g8_2350:?} | DEC-2350={sdec_tps:.2} tok/s"
    );

    // 4. Stage Breakdown at pos=0 (Dense QSA)
    model.state_arena.reset();
    let prof_ids = make_tokens(chunk);
    let p0 = model.profile_prefill_stages(&prof_ids)?;
    print_profile("DENSE @ pos=0", &p0);

    if !cli.skip_long {
        // 5. Long Context: PF-8192 @ 0 and PF-1024 @ 12K + Sparse Stage Breakdown @ 12K!
        let ids_8192 = make_tokens(8192);
        let _ = bench_pf(&mut model, "PF-8192 @ 0", &ids_8192)?;

        // Advance to 12,288 tokens total, then measure 1024-tok suffix + stage breakdown
        let extra_4096 = make_tokens(4096);
        let _ = model.forward(&extra_4096, LogitsMode::None)?;
        assert_eq!(model.state_arena.seq_pos, 12_288);

        let p12k = model.profile_prefill_stages(&prof_ids)?;
        print_profile("SPARSE @ pos=12288", &p12k);

        let t_suf = Instant::now();
        let l_suf = model.forward(&ids_1024, LogitsMode::LastTokenOnly)?;
        let ms_suf = t_suf.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(l_suf.iter().filter(|v| !v.is_finite()).count(), 0);
        println!(
            "[PF-1024 @ 12K ] {:7.1} ms  ({:7.1} tok/s)",
            ms_suf,
            1024_000.0 / ms_suf
        );
    }

    Ok(())
}
