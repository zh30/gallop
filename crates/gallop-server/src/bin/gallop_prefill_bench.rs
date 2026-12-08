//! `gallop-prefill-bench` — Dedicated Prefill RSI Real-Weight Profiler & Parity Harness
//! for `thinkingmachines/Inkling-2-Mini` on Apple M2 Max (38-core GPU, 64 GB UMA, 400 GB/s).
//!
//! Measures end-to-end prefill throughput & exact 8-stage GPU kernel breakdown + logit parity:
//!   - `[PARITY-PF]`    512-tok real-weight prefill logit & greedy_8 parity check
//!   - `[PF-512 @ 0]`   512-token cold prefill
//!   - `[PF-2048 @ 0]`  2,048-token sustained cold prefill (mirrors cold Pi System+Tools)
//!   - `[PF-512 @ 19K]` 512-token suffix prefill @ seq=19,000 (mirrors Pi tool output)
//!   - 8-stage GPU breakdown: FlashPrefill (Full vs SWA), Attn Q4_0, MoE Tiles, NVFP4 (w13/w2),
//!     MXFP8 (w13/w2), LoopCtrl (144 gates), Router (48 visits), Sconv + Norms + Glue.

use anyhow::Result;
use gallop_engine::{Inkling2MetalModel, LogitsMode};
use gallop_metal::{
    InklingAttnParams, KernelDispatcher, LoopCtrlParams, MatmulParams, MetalContext,
    Nvfp4MoeParams, RouterParams,
};
use gallop_weights::Inkling2ModelFiles;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn argmax(v: &[f32]) -> (u32, f32) {
    let mut bi = 0u32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i as u32;
        }
    }
    (bi, bv)
}

fn top5_sum(v: &[f32]) -> f32 {
    let mut top = [f32::NEG_INFINITY; 5];
    for &x in v {
        if x > top[4] {
            top[4] = x;
            top.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        }
    }
    top.iter().sum()
}

fn main() -> Result<()> {
    let chunk_size: usize = std::env::var("GALLOP_PF_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);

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
    let mut model = Inkling2MetalModel::load(ctx.clone(), files, 24_576, chunk_size.max(256))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    println!("==============================================================================");
    println!(" Gallop PREFILL RSI Profiler — Inkling 2 Mini on {} (chunk={})", ctx.device_name, chunk_size);
    println!("==============================================================================");
    println!(" Load: {:.0} ms | Scratch max_batch: {}", load_ms, model.scratch.max_batch);

    // ------------------------------------------------------------------------
    // 1. [PARITY-PF] Deterministic 512-token Prefill + 8-token Greedy Parity
    // ------------------------------------------------------------------------
    let pf_512: Vec<u32> = (0..512).map(|i| 500 + ((i as u32 * 37 + 13) % 45_000)).collect();
    let pf_2048: Vec<u32> = (0..2048).map(|i| 500 + ((i as u32 * 41 + 19) % 45_000)).collect();

    // Warmup 1 chunk
    model.kv_arena.reset_and_zeroize();
    let _ = model.forward(&pf_512[..chunk_size.min(512)], LogitsMode::None)?;

    // Parity + PF-512 @ seq=0
    model.kv_arena.reset_and_zeroize();
    let t0 = Instant::now();
    let mut last_logits = Vec::new();
    let chunks_512: Vec<&[u32]> = pf_512.chunks(chunk_size).collect();
    for (ci, ch) in chunks_512.iter().enumerate() {
        let mode = if ci + 1 == chunks_512.len() { LogitsMode::LastTokenOnly } else { LogitsMode::None };
        let l = model.forward(ch, mode)?;
        if !l.is_empty() {
            last_logits = l.to_vec();
        }
    }
    let pf512_0_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (tok0, max0) = argmax(&last_logits);
    let t5_0 = top5_sum(&last_logits);
    let mut greedy8 = vec![tok0];
    let mut cur = tok0;
    for _ in 0..7 {
        let l = model.forward(&[cur], LogitsMode::LastTokenOnly)?;
        cur = argmax(l).0;
        greedy8.push(cur);
    }
    println!(
        " [PARITY-PF]    first_max={:.4} | top5_sum={:.4} | greedy_8={:?}",
        max0, t5_0, greedy8
    );
    println!(
        " [PF-512 @ 0]   512 tok @ seq=0     : {:7.1} ms | {:6.1} tok/s",
        pf512_0_ms,
        512_000.0 / pf512_0_ms
    );

    // ------------------------------------------------------------------------
    // 2. [PF-2048 @ 0] Sustained 2,048-token Cold Prefill
    // ------------------------------------------------------------------------
    model.kv_arena.reset_and_zeroize();
    let t2k = Instant::now();
    let chunks_2048: Vec<&[u32]> = pf_2048.chunks(chunk_size).collect();
    for (ci, ch) in chunks_2048.iter().enumerate() {
        let mode = if ci + 1 == chunks_2048.len() { LogitsMode::LastTokenOnly } else { LogitsMode::None };
        let _ = model.forward(ch, mode)?;
    }
    let pf2048_ms = t2k.elapsed().as_secs_f64() * 1000.0;
    println!(
        " [PF-2048 @ 0] 2048 tok @ seq=0     : {:7.1} ms | {:6.1} tok/s",
        pf2048_ms,
        2_048_000.0 / pf2048_ms
    );

    // ------------------------------------------------------------------------
    // 3. [PF-512 @ 19K] Long-Context Tool-Output Suffix Prefill @ seq=19,000
    // ------------------------------------------------------------------------
    model.kv_arena.current_seq_len = 19_000;
    let t19k = Instant::now();
    for (ci, ch) in chunks_512.iter().enumerate() {
        let mode = if ci + 1 == chunks_512.len() { LogitsMode::LastTokenOnly } else { LogitsMode::None };
        let _ = model.forward(ch, mode)?;
    }
    let pf512_19k_ms = t19k.elapsed().as_secs_f64() * 1000.0;
    println!(
        " [PF-512 @ 19K] 512 tok @ seq=19000 : {:7.1} ms | {:6.1} tok/s (19K attn delta {:+.1} ms)",
        pf512_19k_ms,
        512_000.0 / pf512_19k_ms,
        pf512_19k_ms - pf512_0_ms
    );

    // ------------------------------------------------------------------------
    // 4. Exact 8-Stage GPU Kernel Breakdown (1 chunk = `chunk_size` tok @ seq=19,000)
    // ------------------------------------------------------------------------
    let disp = KernelDispatcher::new(&ctx);
    let tc = &model.files.config.text_config;
    let h = tc.hidden_size;
    let q_dim = tc.num_attention_heads * tc.head_dim;
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    let schedule = model.files.config.execution_schedule();
    let w_off = |name: &str| -> usize { model.files.main_weights.get(name).unwrap().file_offset };
    let rel_offs: Vec<usize> = schedule
        .iter()
        .map(|v| w_off(&format!("model.llm.layers.{}.attn.rel_logits_proj.proj", v.physical_layer)))
        .collect();

    let m = chunk_size as u32;
    let iters = 2usize;

    // 4a. FlashPrefill: 8 Global Full @ 19K vs 40 SWA @ 1024
    let mut full_attn_ms = 0.0;
    let mut swa_attn_ms = 0.0;
    for (label_is_swa, out_ms) in [(false, &mut full_attn_ms), (true, &mut swa_attn_ms)] {
        let t = Instant::now();
        for _ in 0..iters {
            disp.run_sync(|enc| {
                for (idx, v) in schedule.iter().enumerate() {
                    if v.is_swa != label_is_swa {
                        continue;
                    }
                    let (is_swa_pool, pool_idx) = model.kv_arena.slot_to_pool_idx[v.cache_slot];
                    let (kc, vc, kv_off, kv_cap) = if is_swa_pool {
                        (&model.kv_arena.swa_k, &model.kv_arena.swa_v, pool_idx * model.kv_arena.swa_layer_stride_bytes, model.kv_arena.swa_capacity)
                    } else {
                        (&model.kv_arena.full_k, &model.kv_arena.full_v, pool_idx * model.kv_arena.full_layer_stride_bytes, model.kv_arena.max_full_tokens)
                    };
                    disp.encode_inkling_gqa_attention(
                        enc, &model.scratch.q_buf, &model.scratch.r_buf, &model.scratch.sinks_buf,
                        (&model.weights_buf, rel_offs[idx]), (kc, kv_off), (vc, kv_off), &model.scratch.attn_raw,
                        InklingAttnParams {
                            num_heads: tc.num_attention_heads as u32, num_kv_heads: tc.num_key_value_heads as u32,
                            head_dim: tc.head_dim as u32, d_rel: tc.d_rel as u32, rel_extent: tc.rel_extent as u32,
                            sliding_window: tc.sliding_window_size as u32, is_swa: u32::from(v.is_swa),
                            kv_capacity: kv_cap as u32, past_len: 19_000, num_tokens: m,
                            scale: 1.0 / (tc.head_dim as f32).sqrt(),
                        },
                    );
                }
            });
        }
        *out_ms = (t.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    }

    // 4b. Attn Q4_0 Projections (Q, K, V, R, Gate, O across 48 visits)
    let ta = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let ql = &model.q8_layers[v.physical_layer];
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wq_du.data_off), (&model.q8_scales_buf, ql.wq_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.q_buf, 0), MatmulParams { m, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_k, 0), (&model.q8_data_buf, ql.wk_dv.data_off), (&model.q8_scales_buf, ql.wk_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.k_buf, 0), MatmulParams { m, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_v, 0), (&model.q8_data_buf, ql.wv_dv.data_off), (&model.q8_scales_buf, ql.wv_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.v_buf, 0), MatmulParams { m, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wr_du.data_off), (&model.q8_scales_buf, ql.wr_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.r_buf, 0), MatmulParams { m, n: (tc.num_attention_heads * tc.d_rel) as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.gate_attn.data_off), (&model.q8_scales_buf, ql.gate_attn.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_gate, 0), MatmulParams { m, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.attn_raw, 0), (&model.q8_data_buf, ql.wo_ud.data_off), (&model.q8_scales_buf, ql.wo_ud.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_proj, 0), MatmulParams { m, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 });
            }
        });
    }
    let attn_q4_ms = (ta.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 4c. MoE Router (48 visits)
    let router_p = RouterParams { hidden_size: h as u32, n_experts: tc.n_routed_experts as u32, top_k: tc.num_experts_per_tok as u32, num_tokens: m, route_scale: tc.route_scale };
    let tr = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let p = format!("model.llm.layers.{}", v.physical_layer);
                disp.encode_moe_router_topk8(
                    enc, &model.scratch.ffn_normed,
                    (&model.weights_buf, w_off(&format!("{p}.mlp.gate.weight"))),
                    (&model.weights_buf, w_off(&format!("{p}.mlp.gate.bias"))),
                    &model.scratch.router_scores, &model.scratch.router_ids, &model.scratch.router_weights, router_p,
                );
                KernelDispatcher::barrier(enc);
            }
        });
    }
    let router_ms = (tr.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 4d. MoE Build Tiles (48 visits)
    let tt = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for _ in &schedule {
                disp.encode_moe_build_expert_tiles(enc, &model.scratch.router_ids, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, router_p);
                KernelDispatcher::barrier(enc);
            }
        });
    }
    let tiles_ms = (tt.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    let built_tiles = model.scratch.moe_num_tiles.as_slice::<u32>()[0];

    // 4e. Grouped MoE NVFP4 (40 visits: w13 vs w2) + MXFP8 (8 visits)
    let tile_sz = if chunk_size >= 64 { 32 } else { 16 };
    let max_tiles = (chunk_size * tc.num_experts_per_tok).min(tc.n_routed_experts + (chunk_size * tc.num_experts_per_tok) / tile_sz);
    let moe_p = Nvfp4MoeParams { hidden_size: h as u32, inter_size: tc.intermediate_size as u32, top_k: tc.num_experts_per_tok as u32, num_tokens: m, situ_beta: tc.mlp_gate_softcap, situ_lin_beta: tc.mlp_up_softcap };

    let tw13 = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let il = v.physical_layer;
                if !matches!(model.files.expert_formats[il], gallop_weights::ExpertQuantFormat::Nvfp4) { continue; }
                let p = format!("model.llm.layers.{il}");
                disp.encode_nvfp4_moe_w13_situ_grouped(enc, &model.scratch.ffn_normed, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_amax"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"))), &model.scratch.moe_inter, max_tiles, moe_p);
                KernelDispatcher::barrier(enc);
            }
        });
    }
    let nvfp4_w13_ms = (tw13.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    let tw2 = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let il = v.physical_layer;
                if !matches!(model.files.expert_formats[il], gallop_weights::ExpertQuantFormat::Nvfp4) { continue; }
                let p = format!("model.llm.layers.{il}");
                disp.encode_nvfp4_moe_w2_grouped(enc, &model.scratch.moe_inter, &model.scratch.router_weights, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_amax"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"))), &model.scratch.moe_w2_slots, max_tiles, moe_p);
                KernelDispatcher::barrier(enc);
                disp.encode_moe_w2_sum_slots(enc, &model.scratch.moe_w2_slots, &model.scratch.moe_out, moe_p);
                KernelDispatcher::barrier(enc);
            }
        });
    }
    let nvfp4_w2_ms = (tw2.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    let tmxf = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let il = v.physical_layer;
                if !matches!(model.files.expert_formats[il], gallop_weights::ExpertQuantFormat::Mxfp8) { continue; }
                let p = format!("model.llm.layers.{il}");
                disp.encode_mxfp8_moe_w13_situ_grouped(enc, &model.scratch.ffn_normed, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))), &model.scratch.moe_inter, max_tiles, moe_p);
                KernelDispatcher::barrier(enc);
                disp.encode_mxfp8_moe_w2_grouped(enc, &model.scratch.moe_inter, &model.scratch.router_weights, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))), &model.scratch.moe_w2_slots, max_tiles, moe_p);
                KernelDispatcher::barrier(enc);
                disp.encode_moe_w2_sum_slots(enc, &model.scratch.moe_w2_slots, &model.scratch.moe_out, moe_p);
                KernelDispatcher::barrier(enc);
            }
        });
    }
    let mxfp8_ms = (tmxf.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 4f. LoopCtrl Cross-Pass Gates (30 visits x 4 controllers = 120 calls!)
    let tl = Instant::now();
    let lc_p = LoopCtrlParams { hidden_size: h as u32, rank: tc.loop_config.gate_rank as u32, num_tokens: m, eps: tc.rms_norm_eps };
    let mut lc_calls = 0usize;
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                if !v.has_cross_pass_ctrl { continue; }
                let p = format!("model.llm.layers.{}", v.physical_layer);
                for cname in ["attn", "k", "v", "mlp"] {
                    let down = w_off(&format!("{p}.controllers.{cname}.down_weight"));
                    let gain = w_off(&format!("{p}.controllers.{cname}.gain_weight"));
                    let forget = w_off(&format!("{p}.controllers.{cname}.forget_weight"));
                    disp.encode_loop_ctrl_gate(
                        enc, (&model.scratch.mixed_inputs, 0), (&model.scratch.cross_pass_msgs, 0),
                        (&model.scratch.ctrl_inv_rms, 0), (&model.scratch.ctrl_g_lat, 0),
                        (&model.weights_buf, down), (&model.weights_buf, gain), (&model.weights_buf, forget),
                        (&model.scratch.mixed_inputs, 0), lc_p,
                    );
                    KernelDispatcher::barrier(enc);
                    lc_calls += 1;
                }
            }
        });
    }
    let loop_ctrl_ms = (tl.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    lc_calls /= iters;

    let chunk_total_ms = pf512_19k_ms / (512.0 / chunk_size as f64);
    let accounted = full_attn_ms + swa_attn_ms + attn_q4_ms + router_ms + tiles_ms + nvfp4_w13_ms + nvfp4_w2_ms + mxfp8_ms + loop_ctrl_ms;
    let glue_ms = (chunk_total_ms - accounted).max(0.0);

    println!("------------------------------------------------------------------------------");
    println!(" [PREFILL-{} BREAKDOWN @ seq=19,000] (1 chunk = {:.1} ms -> {:.1} tok/s | active_tiles={})", chunk_size, chunk_total_ms, (chunk_size as f64 * 1000.0) / chunk_total_ms, built_tiles);
    println!("   1a. FlashPrefill 8x Full @ 19K   : {:6.1} ms ({:4.1}%)", full_attn_ms, 100.0 * full_attn_ms / chunk_total_ms);
    println!("   1b. FlashPrefill 40x SWA @ 1024  : {:6.1} ms ({:4.1}%)", swa_attn_ms, 100.0 * swa_attn_ms / chunk_total_ms);
    println!("   2.  Attn Q4_0 Projections (48x)  : {:6.1} ms ({:4.1}%)", attn_q4_ms, 100.0 * attn_q4_ms / chunk_total_ms);
    println!("   3a. NVFP4 MoE w13+SITU (40x)     : {:6.1} ms ({:4.1}%)", nvfp4_w13_ms, 100.0 * nvfp4_w13_ms / chunk_total_ms);
    println!("   3b. NVFP4 MoE w2+sum   (40x)     : {:6.1} ms ({:4.1}%)", nvfp4_w2_ms, 100.0 * nvfp4_w2_ms / chunk_total_ms);
    println!("   3c. MXFP8 MoE w13+w2   ( 8x)     : {:6.1} ms ({:4.1}%)", mxfp8_ms, 100.0 * mxfp8_ms / chunk_total_ms);
    println!("   4.  LoopCtrl Cross-Pass ({:3}x)   : {:6.1} ms ({:4.1}%)", lc_calls, loop_ctrl_ms, 100.0 * loop_ctrl_ms / chunk_total_ms);
    println!("   5.  MoE Router Top-8   (48x)     : {:6.1} ms ({:4.1}%)", router_ms, 100.0 * router_ms / chunk_total_ms);
    println!("   6.  MoE Build Tiles    (48x)     : {:6.1} ms ({:4.1}%)", tiles_ms, 100.0 * tiles_ms / chunk_total_ms);
    println!("   7.  Sconv / Norms / AttnRes/Glue : {:6.1} ms ({:4.1}%)", glue_ms, 100.0 * glue_ms / chunk_total_ms);
    println!("==============================================================================");

    Ok(())
}
