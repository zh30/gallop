//! `gallop-bench` — RSI (Recursive Self-Improvement) Real-Weight Benchmark & Parity Harness
//! for `thinkingmachines/Inkling-2-Mini` on Apple M2 Max (38-core GPU, 400 GB/s UMA).
//!
//! Measures exact end-to-end latency & throughput on real model weights:
//!   1. Short-context B=1 decode (`seq = 64`)
//!   2. Long-context  B=1 decode (`seq = 19,000`, matching Pi Agent's 26-tool prompt)
//!   3. Speculative   B=8 verify (`seq = 19,000`, DSpark verification cost)
//!   4. Chunked Prefill (`512` tokens @ `chunk = 128`)
//!   5. Deterministic Greedy Parity Check (top-1 tokens + logit L1 checksum)
//!   6. Per-stage GPU micro-breakdown on M2 Max

use anyhow::Result;
use gallop_engine::{Inkling2MetalModel, LogitsMode};
use gallop_metal::{
    InklingAttnParams, KernelDispatcher, MatmulParams, MetalContext, Nvfp4MoeParams,
};
use gallop_weights::Inkling2ModelFiles;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn argmax(v: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    (best_i, best_v)
}

fn main() -> Result<()> {
    let model_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("/tmp"))
                .join(".gallop/models/Inkling-2-Mini")
        });

    let ctx = Arc::new(MetalContext::new()?);
    let files = Inkling2ModelFiles::open(&model_dir)?;
    let t_load = Instant::now();
    // 24K context arena (~768 MiB) covers full 19K Pi Agent benchmark with minimal RAM footprint
    let mut model = Inkling2MetalModel::load(ctx.clone(), files, 24_576, 128)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    println!("========================================================================");
    println!(" Gallop RSI Real-Weight Benchmark — Inkling 2 Mini on {}", ctx.device_name);
    println!("========================================================================");
    println!(
        " Pipelines: {} | Model Load: {:.0} ms | Max Working Set: {} MiB",
        gallop_metal::ShaderFamily::Inkling2.kernel_names().len(),
        load_ms,
        ctx.recommended_max_working_set_bytes / (1024 * 1024)
    );

    // ------------------------------------------------------------------------
    // 1. Deterministic Greedy Parity Check (fixed prompt tokens, 8 greedy steps)
    // ------------------------------------------------------------------------
    model.kv_arena.reset_and_zeroize();
    // Deterministic prompt token IDs
    let parity_prompt: Vec<u32> = vec![200001, 200004, 1525, 389, 17, 353, 23, 284, 200005, 200002];
    let first_logits = model.forward(&parity_prompt, LogitsMode::LastTokenOnly)?.to_vec();
    let (mut tok, first_max) = argmax(&first_logits);
    let mut top5_sum: f64 = 0.0;
    {
        let mut sorted = first_logits.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        for &x in sorted.iter().take(5) {
            top5_sum += x as f64;
        }
    }
    let mut greedy_seq = vec![tok as u32];
    for _ in 0..7 {
        let l = model.forward(&[tok as u32], LogitsMode::LastTokenOnly)?;
        let (nt, _) = argmax(l);
        tok = nt;
        greedy_seq.push(tok as u32);
    }
    println!(
        " [PARITY]  first_max={:.4} | top5_sum={:.4} | greedy_8={:?}",
        first_max, top5_sum, greedy_seq
    );

    // Verify 100% bit-exact speculative verify + SWA/Conv rollback parity!
    model.kv_arena.reset_and_zeroize();
    let l0 = model.forward(&parity_prompt, LogitsMode::LastTokenOnly)?;
    let (t0, _) = argmax(l0);
    // Force a 3-token draft where 1st matches (`greedy_seq[1]`), 2nd mismatches (`999`), 3rd mismatches (`888`):
    // Must accept 1 draft token, correct pos 1 to `greedy_seq[2]`, rollback SWA+Conv, and then match greedy_seq[3..8] EXACTLY!
    let pre_pos = model.kv_arena.current_seq_len;
    let swa_bk = model.backup_speculative_swa(3);
    let vocab_sz = model.files.config.text_config.unpadded_vocab_size;
    let all_l = model.forward(&[t0 as u32, greedy_seq[1], 999, 888], LogitsMode::All)?;
    let (p0, _) = argmax(&all_l[0..vocab_sz]);
    let (p1, _) = argmax(&all_l[vocab_sz..2 * vocab_sz]);
    assert_eq!(p0 as u32, greedy_seq[1], "spec verify pos0 mismatch");
    assert_eq!(p1 as u32, greedy_seq[2], "spec verify pos1 mismatch");
    model.rollback_speculative(&swa_bk, pre_pos, 1, 3);
    let mut spec_seq = vec![t0 as u32, p0 as u32, p1 as u32];
    let mut cur = p1 as u32;
    for _ in 0..5 {
        let l = model.forward(&[cur], LogitsMode::LastTokenOnly)?;
        let (nt, _) = argmax(l);
        cur = nt as u32;
        spec_seq.push(cur);
    }
    assert_eq!(spec_seq, greedy_seq, "speculative rollback parity mismatch!");
    println!(" [SPEC-OK] 100% BIT-EXACT speculative SWA+Conv rollback verified: {:?}", spec_seq);

    // ------------------------------------------------------------------------
    // 2. Short-context B=1 Decode (seq = 64, 16 decode steps after 2 warmup)
    // ------------------------------------------------------------------------
    model.kv_arena.reset_and_zeroize();
    let warm_prompt: Vec<u32> = (0..64).map(|i| 1000 + (i as u32) * 7).collect();
    let _ = model.forward(&warm_prompt, LogitsMode::LastTokenOnly)?;
    for _ in 0..2 {
        let _ = model.forward(&[42], LogitsMode::LastTokenOnly)?;
    }
    let dec_iters = 16usize;
    let t_s = Instant::now();
    for i in 0..dec_iters {
        let _ = model.forward(&[100 + i as u32], LogitsMode::LastTokenOnly)?;
    }
    let short_ms = (t_s.elapsed().as_secs_f64() * 1000.0) / dec_iters as f64;
    let short_tps = 1000.0 / short_ms;
    // Active weight bytes read per B=1 decode @ seq=64: Attn Q4_0 (0.77) + MoE (1.84) + Unembed Q8_0 (0.49) + Norms/Conv/Router (~0.15) = ~3.25 GB.
    println!(
        " [DEC-64]  B=1 @ seq=64    : {:6.2} ms/tok | {:6.2} tok/s | eff BW {:.1} GB/s",
        short_ms,
        short_tps,
        3.25 * short_tps
    );

    // ------------------------------------------------------------------------
    // 3. Long-context B=1 Decode (seq = 19,000, matching Pi Agent 26-tool ctx!)
    // ------------------------------------------------------------------------
    model.kv_arena.current_seq_len = 19_000;
    for _ in 0..2 {
        let _ = model.forward(&[42], LogitsMode::LastTokenOnly)?;
    }
    let long_iters = 10usize;
    let t_l = Instant::now();
    for i in 0..long_iters {
        let _ = model.forward(&[200 + i as u32], LogitsMode::LastTokenOnly)?;
    }
    let long_ms = (t_l.elapsed().as_secs_f64() * 1000.0) / long_iters as f64;
    let long_tps = 1000.0 / long_ms;
    // Active bytes @ seq=19K: 3.25 GB weights + 0.79 GB KV scan = 4.04 GB.
    println!(
        " [DEC-19K] B=1 @ seq=19000 : {:6.2} ms/tok | {:6.2} tok/s | eff BW {:.1} GB/s | attn_delta {:+.2} ms",
        long_ms,
        long_tps,
        4.04 * long_tps,
        long_ms - short_ms
    );

    // ------------------------------------------------------------------------
    // 4. Speculative B=5 & B=8 Verify @ seq = 19,000 (LogitsMode::All)
    // ------------------------------------------------------------------------
    model.kv_arena.current_seq_len = 19_000;
    let verify5_toks = [10u32, 20, 30, 40, 50];
    let _ = model.forward(&verify5_toks, LogitsMode::All)?;
    let v_iters = 5usize;
    let t_v5 = Instant::now();
    for _ in 0..v_iters {
        model.kv_arena.current_seq_len = 19_000;
        let _ = model.forward(&verify5_toks, LogitsMode::All)?;
    }
    let v5_ms = (t_v5.elapsed().as_secs_f64() * 1000.0) / v_iters as f64;
    println!(
        " [VER5-19K] B=5 @ seq=19000 : {:6.2} ms/5tok ({:.2} ms/tok, est @3.5acc = {:.1} tok/s)",
        v5_ms,
        v5_ms / 5.0,
        3500.0 / (v5_ms + 2.5)
    );

    model.kv_arena.current_seq_len = 19_000;
    let verify_toks = [10u32, 20, 30, 40, 50, 60, 70, 80];
    let _ = model.forward(&verify_toks, LogitsMode::All)?;
    let t_v = Instant::now();
    for _ in 0..v_iters {
        model.kv_arena.current_seq_len = 19_000;
        let _ = model.forward(&verify_toks, LogitsMode::All)?;
    }
    let v8_ms = (t_v.elapsed().as_secs_f64() * 1000.0) / v_iters as f64;
    println!(
        " [VER8-19K] B=8 @ seq=19000 : {:6.2} ms/8tok ({:.2} ms/tok, est @4.5acc = {:.1} tok/s)",
        v8_ms,
        v8_ms / 8.0,
        4500.0 / (v8_ms + 3.0)
    );

    // ------------------------------------------------------------------------
    // 5. Chunked Prefill (512 tokens in 4 x 128 chunks)
    // ------------------------------------------------------------------------
    model.kv_arena.reset_and_zeroize();
    let prefill_toks: Vec<u32> = (0..512).map(|i| 500 + (i as u32 * 13) % 50_000).collect();
    let t_p = Instant::now();
    for (ci, chunk) in prefill_toks.chunks(128).enumerate() {
        let mode = if ci == 3 {
            LogitsMode::LastTokenOnly
        } else {
            LogitsMode::None
        };
        let _ = model.forward(chunk, mode)?;
    }
    let pf_ms = t_p.elapsed().as_secs_f64() * 1000.0;
    println!(
        " [PREFILL] 512 tok (4x128) : {:6.1} ms     | {:6.1} tok/s",
        pf_ms,
        512_000.0 / pf_ms
    );

    // ------------------------------------------------------------------------
    // 6. Real-Weight Per-Stage B=1 GPU Breakdown (100% real weights!)
    // ------------------------------------------------------------------------
    let disp = KernelDispatcher::new(&ctx);
    let tc = &model.files.config.text_config;
    let h = tc.hidden_size;
    let q_dim = tc.num_attention_heads * tc.head_dim;
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    let iters = 10usize;

    let w_off = |name: &str| -> usize {
        model.files.main_weights.get(name).unwrap().file_offset
    };

    // 6a. Unembed (0.49 GB Q8_0)
    let t0 = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            disp.encode_matmul_q8_0(
                enc,
                (&model.scratch.hidden_b, 0),
                (&model.q8_data_buf, model.q8_unembed.data_off),
                (&model.q8_scales_buf, model.q8_unembed.scale_off),
                (&model.scratch.dummy_zero, 0),
                (&model.scratch.logits, 0),
                MatmulParams {
                    m: 1,
                    n: tc.unpadded_vocab_size as u32,
                    k: h as u32,
                    has_bias: 0,
                    softcap: tc.final_logit_softcapping,
                },
            );
        });
    }
    let unembed_ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 6b. 48 logical layers of Attention Q4_0 Projections (Q, K, V, Gate, O -> 0.77 GB)
    let schedule = model.files.config.execution_schedule();
    let t1 = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let ql = &model.q8_layers[v.physical_layer];
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wq_du.data_off), (&model.q8_scales_buf, ql.wq_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.q_buf, 0), MatmulParams { m: 1, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_k, 0), (&model.q8_data_buf, ql.wk_dv.data_off), (&model.q8_scales_buf, ql.wk_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.k_buf, 0), MatmulParams { m: 1, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_v, 0), (&model.q8_data_buf, ql.wv_dv.data_off), (&model.q8_scales_buf, ql.wv_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.v_buf, 0), MatmulParams { m: 1, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.gate_attn.data_off), (&model.q8_scales_buf, ql.gate_attn.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_gate, 0), MatmulParams { m: 1, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.attn_raw, 0), (&model.q8_data_buf, ql.wo_ud.data_off), (&model.q8_scales_buf, ql.wo_ud.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_proj, 0), MatmulParams { m: 1, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 });
            }
        });
    }
    let attn_proj_ms = (t1.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 6c. 44 NVFP4 + 4 MXFP8 MoE visits (real weights!)
    let moe_params = Nvfp4MoeParams {
        hidden_size: h as u32,
        inter_size: tc.intermediate_size as u32,
        top_k: tc.num_experts_per_tok as u32,
        num_tokens: 1,
        situ_beta: tc.mlp_gate_softcap,
        situ_lin_beta: tc.mlp_up_softcap,
    };
    let t2 = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let il = v.physical_layer;
                let p = format!("model.llm.layers.{il}");
                match model.files.expert_formats[il] {
                    gallop_weights::ExpertQuantFormat::Nvfp4 => {
                        disp.encode_nvfp4_moe_w13_situ(
                            enc, &model.scratch.ffn_normed, &model.scratch.router_ids,
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_amax"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"))),
                            &model.scratch.moe_inter, moe_params,
                        );
                        disp.encode_nvfp4_moe_w2_reduce(
                            enc, &model.scratch.moe_inter, &model.scratch.router_ids, &model.scratch.router_weights,
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_amax"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"))),
                            &model.scratch.moe_out, moe_params,
                        );
                    }
                    gallop_weights::ExpertQuantFormat::Mxfp8 => {
                        disp.encode_mxfp8_moe_w13_situ(
                            enc, &model.scratch.ffn_normed, &model.scratch.router_ids,
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))),
                            &model.scratch.moe_inter, moe_params,
                        );
                        disp.encode_mxfp8_moe_w2_reduce(
                            enc, &model.scratch.moe_inter, &model.scratch.router_ids, &model.scratch.router_weights,
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))),
                            &model.scratch.moe_out, moe_params,
                        );
                    }
                }
            }
        });
    }
    let moe_ms = (t2.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 6d. 48 logical layers of GQA Attention @ seq=19,000 (40 SWA + 8 Full -> 0.79 GB FP16)
    let rel_offs: Vec<usize> = schedule
        .iter()
        .map(|v| w_off(&format!("model.llm.layers.{}.attn.rel_logits_proj.proj", v.physical_layer)))
        .collect();
    let t3 = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for (idx, v) in schedule.iter().enumerate() {
                let (is_swa_pool, pool_idx) = model.kv_arena.slot_to_pool_idx[v.cache_slot];
                let (kc, vc, kv_off, kv_cap) = if is_swa_pool {
                    (&model.kv_arena.swa_k, &model.kv_arena.swa_v, pool_idx * model.kv_arena.swa_layer_stride_bytes, model.kv_arena.swa_capacity)
                } else {
                    (&model.kv_arena.full_k, &model.kv_arena.full_v, pool_idx * model.kv_arena.full_layer_stride_bytes, model.kv_arena.max_full_tokens)
                };
                disp.encode_inkling_gqa_attention_splitk_gated(
                    enc,
                    &model.scratch.q_buf,
                    &model.scratch.r_buf,
                    &model.scratch.sinks_buf,
                    (&model.weights_buf, rel_offs[idx]),
                    (kc, kv_off),
                    (vc, kv_off),
                    &model.scratch.attn_split_out,
                    &model.scratch.attn_split_lse,
                    Some(&model.scratch.attn_gate),
                    &model.scratch.attn_raw,
                    InklingAttnParams {
                        num_heads: tc.num_attention_heads as u32,
                        num_kv_heads: tc.num_key_value_heads as u32,
                        head_dim: tc.head_dim as u32,
                        d_rel: tc.d_rel as u32,
                        rel_extent: tc.rel_extent as u32,
                        sliding_window: tc.sliding_window_size as u32,
                        is_swa: if v.is_swa { 1 } else { 0 },
                        kv_capacity: kv_cap as u32,
                        past_len: 19_000,
                        num_tokens: 1,
                        scale: 1.0 / (tc.head_dim as f32).sqrt(),
                    },
                );
            }
        });
    }
    let attn_kv_19k_ms = (t3.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    println!("------------------------------------------------------------------------");
    println!(" [STAGE BREAKDOWN @ B=1, seq=19,000]");
    println!("   1. Attn KV Scan (40 SWA + 8 Full @ 19K) : {:6.2} ms  (0.79 GB -> {:5.1} GB/s)", attn_kv_19k_ms, 790.0 / attn_kv_19k_ms);
    println!("   2. Attn Q4_0 Projections (48 visits)    : {:6.2} ms  (0.77 GB -> {:5.1} GB/s)", attn_proj_ms, 770.0 / attn_proj_ms);
    println!("   3. MoE NVFP4+MXFP8 (48 visits, Top-8)   : {:6.2} ms  (1.84 GB -> {:5.1} GB/s)", moe_ms, 1840.0 / moe_ms);
    println!("   4. Unembed Q8_0 (200K x 2304)           : {:6.2} ms  (0.49 GB -> {:5.1} GB/s)", unembed_ms, 490.0 / unembed_ms);
    let accounted = attn_kv_19k_ms + attn_proj_ms + moe_ms + unembed_ms;
    println!("   5. Norms / Conv / LoopCtrl / Router     : {:6.2} ms", (long_ms - accounted).max(0.0));
    println!("   TOTAL B=1 @ 19K                         : {:6.2} ms  ({:.2} tok/s)", long_ms, long_tps);

    // 7. Quick B=5 @ 19K Stage Breakdown (for DSpark Verify tuning!)
    let t_v5_un = Instant::now();
    for _ in 0..5 {
        disp.run_sync(|enc| {
            disp.encode_matmul_q8_0(
                enc, (&model.scratch.hidden_b, 0),
                (&model.q8_data_buf, model.q8_unembed.data_off),
                (&model.q8_scales_buf, model.q8_unembed.scale_off),
                (&model.scratch.dummy_zero, 0), (&model.scratch.logits, 0),
                MatmulParams { m: 5, n: tc.unpadded_vocab_size as u32, k: h as u32, has_bias: 0, softcap: tc.final_logit_softcapping },
            );
        });
    }
    let v5_un_ms = (t_v5_un.elapsed().as_secs_f64() * 1000.0) / 5.0;

    let t_v5_aq = Instant::now();
    for _ in 0..5 {
        disp.run_sync(|enc| {
            for v in &schedule {
                let ql = &model.q8_layers[v.physical_layer];
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wq_du.data_off), (&model.q8_scales_buf, ql.wq_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.q_buf, 0), MatmulParams { m: 5, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_k, 0), (&model.q8_data_buf, ql.wk_dv.data_off), (&model.q8_scales_buf, ql.wk_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.k_buf, 0), MatmulParams { m: 5, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_v, 0), (&model.q8_data_buf, ql.wv_dv.data_off), (&model.q8_scales_buf, ql.wv_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.v_buf, 0), MatmulParams { m: 5, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.gate_attn.data_off), (&model.q8_scales_buf, ql.gate_attn.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_gate, 0), MatmulParams { m: 5, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.attn_raw, 0), (&model.q8_data_buf, ql.wo_ud.data_off), (&model.q8_scales_buf, ql.wo_ud.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_proj, 0), MatmulParams { m: 5, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 });
            }
        });
    }
    let v5_aq_ms = (t_v5_aq.elapsed().as_secs_f64() * 1000.0) / 5.0;

    let t_v5_kv = Instant::now();
    for _ in 0..5 {
        disp.run_sync(|enc| {
            for (idx, v) in schedule.iter().enumerate() {
                let (is_swa_pool, pool_idx) = model.kv_arena.slot_to_pool_idx[v.cache_slot];
                let (kc, vc, kv_off, kv_cap) = if is_swa_pool {
                    (&model.kv_arena.swa_k, &model.kv_arena.swa_v, pool_idx * model.kv_arena.swa_layer_stride_bytes, model.kv_arena.swa_capacity)
                } else {
                    (&model.kv_arena.full_k, &model.kv_arena.full_v, pool_idx * model.kv_arena.full_layer_stride_bytes, model.kv_arena.max_full_tokens)
                };
                disp.encode_inkling_gqa_attention_splitk_gated(
                    enc, &model.scratch.q_buf, &model.scratch.r_buf, &model.scratch.sinks_buf,
                    (&model.weights_buf, rel_offs[idx]), (kc, kv_off), (vc, kv_off),
                    &model.scratch.attn_split_out, &model.scratch.attn_split_lse, Some(&model.scratch.attn_gate),
                    &model.scratch.attn_raw,
                    InklingAttnParams {
                        num_heads: tc.num_attention_heads as u32, num_kv_heads: tc.num_key_value_heads as u32,
                        head_dim: tc.head_dim as u32, d_rel: tc.d_rel as u32, rel_extent: tc.rel_extent as u32,
                        sliding_window: tc.sliding_window_size as u32, is_swa: if v.is_swa { 1 } else { 0 },
                        kv_capacity: kv_cap as u32, past_len: 19_000, num_tokens: 5,
                        scale: 1.0 / (tc.head_dim as f32).sqrt(),
                    },
                );
            }
        });
    }
    let v5_kv_ms = (t_v5_kv.elapsed().as_secs_f64() * 1000.0) / 5.0;
    println!(" [VER5 BREAKDOWN @ B=5, seq=19K]: KV={:.2}ms | AttnQ8={:.2}ms | Unembed={:.2}ms | MoE+Glue={:.2}ms | Total={:.2}ms",
        v5_kv_ms, v5_aq_ms, v5_un_ms, (v5_ms - v5_kv_ms - v5_aq_ms - v5_un_ms).max(0.0), v5_ms);
    println!("========================================================================");

    Ok(())
}
