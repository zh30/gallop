//! `gallop-cache-bench` — Dedicated Cache RSI Real-Weight Benchmark & Bit-Exact Parity Harness
//! for `thinkingmachines/Inkling-2-Mini` on Apple M2 Max (64 GB UMA).
//!
//! Measures:
//!   1. `[C-PARITY-SWA]` Bit-exactness after SWA-wraparound (>1024 tok) rewind (reproduces & verifies SWA fix!)
//!   2. `[C-PREFILL-0]`  Cold prefill throughput (`512` tok @ `seq = 0`, 4x128) + 4-stage GPU breakdown
//!   3. `[C-PREFILL-19K]` Long-context tool-output suffix prefill (`512` tok @ `seq = 19,000`, 4x128) + stage breakdown
//!   4. `[C-L2-UMA]`     L2 Resident UMA Prefix Snapshot Save & Restore latency for a 19,000-token prefix (756 MiB)
//!   5. `[C-L3-NVME]`    L3 Persistent NVMe Binary Cache Save & Restore latency for a 19,000-token prefix

use anyhow::Result;
use gallop_engine::{Inkling2MetalModel, LogitsMode, TieredPrefixCache};
use gallop_metal::{InklingAttnParams, KernelDispatcher, MatmulParams, MetalContext, Nvfp4MoeParams, RouterParams};
use gallop_weights::Inkling2ModelFiles;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

fn argmax(v: &[f32]) -> (usize, f32) {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    (bi, bv)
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
    let mut model = Inkling2MetalModel::load(ctx.clone(), files, 24_576, 256)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    println!("==========================================================================");
    println!(" Gallop CACHE RSI Real-Weight Benchmark — Inkling 2 Mini on {}", ctx.device_name);
    println!("==========================================================================");
    println!(" Load: {:.0} ms | KV Arena (24K): {:.1} MiB", load_ms, model.kv_arena.total_bytes() as f64 / (1024.0 * 1024.0));

    // ------------------------------------------------------------------------
    // 1. [C-PARITY-SWA] SWA Ring-Buffer Rewind Parity Check (>1024 token overwrite!)
    // ------------------------------------------------------------------------
    let prefix_a: Vec<u32> = (0..1280).map(|i| 1000 + ((i as u32 * 37 + 11) % 30_000)).collect();
    let branch_1: Vec<u32> = (0..1152).map(|i| 5000 + ((i as u32 * 53 + 7) % 30_000)).collect();
    let probe_tok = 4242u32;

    let swa_window = model.files.config.text_config.sliding_window_size;
    let kv_dim_cfg = model.files.config.text_config.num_key_value_heads * model.files.config.text_config.head_dim;

    // Ground truth: cold prefill prefix_a (1280 tok) -> step probe_tok
    model.kv_arena.reset_and_zeroize();
    for chunk in prefix_a.chunks(128) {
        let _ = model.forward(chunk, LogitsMode::None)?;
    }
    let conv_at_1280 = model.kv_arena.snapshot_conv_state();
    let swa_conv_ckpt = model.kv_arena.capture_swa_conv(swa_window, kv_dim_cfg);
    let gold_logits = model.forward(&[probe_tok], LogitsMode::LastTokenOnly)?.to_vec();
    let (gold_tok, gold_max) = argmax(&gold_logits);

    // Now simulate C0 bug: continue 1152 tokens (>1024 SWA window!), then rewind ONLY conv + seq_len (no SWA restore!)
    model.kv_arena.restore_swa_conv(&swa_conv_ckpt, swa_window, kv_dim_cfg);
    for chunk in branch_1.chunks(128) {
        let _ = model.forward(chunk, LogitsMode::None)?;
    }
    // C0 naive rewind (forgets SWA ring buffer!)
    model.kv_arena.restore_conv_state(&conv_at_1280);
    model.kv_arena.current_seq_len = 1280;
    let c0_logits = model.forward(&[probe_tok], LogitsMode::LastTokenOnly)?.to_vec();
    let (c0_tok, _) = argmax(&c0_logits);
    let c0_err = gold_logits
        .iter()
        .zip(c0_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        " [C0-SWA-BUG]   Gold tok={} (max={:.3}) | Naive Rewind tok={} | max_err={:.4} ({})",
        gold_tok,
        gold_max,
        c0_tok,
        c0_err,
        if c0_err > 1e-3 { "CORRUPTED!" } else { "OK" }
    );

    // C1 Exact SWA + Conv Rewind after >1024-token overwrite!
    let t_c1 = Instant::now();
    model.kv_arena.restore_swa_conv(&swa_conv_ckpt, swa_window, kv_dim_cfg);
    let c1_restore_ms = t_c1.elapsed().as_secs_f64() * 1000.0;
    let c1_logits = model.forward(&[probe_tok], LogitsMode::LastTokenOnly)?.to_vec();
    let (c1_tok, _) = argmax(&c1_logits);
    let c1_err = gold_logits
        .iter()
        .zip(c1_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        " [C1-SWA-EXACT] Restore {:.2} ms ({:.1} MiB) | tok={} | max_err={:.6} ({})",
        c1_restore_ms,
        swa_conv_ckpt.byte_size() as f64 / (1024.0 * 1024.0),
        c1_tok,
        c1_err,
        if c1_err == 0.0 && c1_tok == gold_tok { "BIT-EXACT!" } else { "MISMATCH!" }
    );

    // ------------------------------------------------------------------------
    // 1b. [C2-L2-UMA & C3-L3-NVME] 19,000-token Full Prefix Snapshot Benchmarks!
    // ------------------------------------------------------------------------
    let prefix_19k: Vec<u32> = (0..19_000).map(|i| 1000 + ((i as u32 * 41 + 3) % 40_000)).collect();
    // Simulate a populated 19,000-token KV state and verify exact L2/L3 roundtrip
    model.kv_arena.current_seq_len = 19_000;
    let t_l2_cap = Instant::now();
    let snap_19k = Arc::new(model.kv_arena.capture_full_snapshot(&prefix_19k, swa_window, kv_dim_cfg));
    let l2_cap_ms = t_l2_cap.elapsed().as_secs_f64() * 1000.0;
    let snap_mib = snap_19k.byte_size() as f64 / (1024.0 * 1024.0);
    let gold_19k = model.forward(&[probe_tok], LogitsMode::LastTokenOnly)?.to_vec();

    // Wipe arena completely (simulating session switch to a different Pi session!)
    model.kv_arena.reset_and_zeroize();

    // Restore from L2 UMA Pool!
    let t_l2_res = Instant::now();
    model.kv_arena.restore_full_snapshot(&snap_19k, swa_window);
    let l2_res_ms = t_l2_res.elapsed().as_secs_f64() * 1000.0;
    let l2_19k = model.forward(&[probe_tok], LogitsMode::LastTokenOnly)?.to_vec();
    let l2_err = gold_19k.iter().zip(l2_19k.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        " [C2-L2-UMA]    19K prefix ({:.1} MiB) | Save {:5.1} ms | Restore {:5.1} ms | max_err={:.6} ({})",
        snap_mib,
        l2_cap_ms,
        l2_res_ms,
        l2_err,
        if l2_err == 0.0 { "BIT-EXACT!" } else { "MISMATCH!" }
    );

    // L3 NVMe SSD Persist + Cold Daemon Restart Reload!
    let tmp_l3_dir = std::env::temp_dir().join(format!("gallop_l3_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_l3_dir);
    let fp = 0x1234_5678_9ABC_DEF0u64;
    let mut cache_w = TieredPrefixCache::new(true, 4 * 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024, tmp_l3_dir.clone(), fp);
    let t_l3_save = Instant::now();
    cache_w.persist_l3_sync(&snap_19k)?;
    let l3_save_ms = t_l3_save.elapsed().as_secs_f64() * 1000.0;

    // Simulate brand new cold gallopd process scanning disk + loading L3 + restoring GPU arena!
    model.kv_arena.reset_and_zeroize();
    let mut query_19k = prefix_19k.clone();
    query_19k.push(probe_tok);
    let t_l3_scan = Instant::now();
    let mut cache_r = TieredPrefixCache::new(true, 4 * 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024, tmp_l3_dir.clone(), fp);
    let l3_scan_ms = t_l3_scan.elapsed().as_secs_f64() * 1000.0;
    let t_l3_load = Instant::now();
    let loaded_19k = cache_r.load_best_l3(&query_19k).expect("L3 19K cache hit expected");
    model.kv_arena.restore_full_snapshot(&loaded_19k, swa_window);
    let l3_load_ms = t_l3_load.elapsed().as_secs_f64() * 1000.0;
    let l3_19k = model.forward(&[probe_tok], LogitsMode::LastTokenOnly)?.to_vec();
    let l3_err = gold_19k.iter().zip(l3_19k.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        " [C3-L3-NVME]   19K prefix ({:.1} MiB) | Save {:5.1} ms | Scan {:4.1} ms | Load+Restore {:5.1} ms ({:.2} GB/s) | max_err={:.6} ({})",
        snap_mib,
        l3_save_ms,
        l3_scan_ms,
        l3_load_ms,
        (snap_mib / 1024.0) / (l3_load_ms / 1000.0),
        l3_err,
        if l3_err == 0.0 { "BIT-EXACT!" } else { "MISMATCH!" }
    );
    cache_r.purge_and_zeroize();
    let _ = std::fs::remove_dir_all(&tmp_l3_dir);

    // ------------------------------------------------------------------------
    // 2. [C-PREFILL-0] Cold Prefill 512 tokens @ seq = 0 (2 x 256)
    // ------------------------------------------------------------------------
    model.kv_arena.reset_and_zeroize();
    let pf_toks: Vec<u32> = (0..512).map(|i| 500 + (i as u32 * 13) % 50_000).collect();
    // warmup 1 chunk
    let _ = model.forward(&pf_toks[..256], LogitsMode::None)?;
    model.kv_arena.reset_and_zeroize();
    let t0 = Instant::now();
    for (ci, chunk) in pf_toks.chunks(256).enumerate() {
        let mode = if ci == 1 { LogitsMode::LastTokenOnly } else { LogitsMode::None };
        let _ = model.forward(chunk, mode)?;
    }
    let pf0_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(" [PREFILL-0]   512 tok @ seq=0     : {:7.1} ms | {:6.1} tok/s", pf0_ms, 512_000.0 / pf0_ms);

    // ------------------------------------------------------------------------
    // 3. [C-PREFILL-19K] Tool-Output Suffix Prefill 512 tokens @ seq = 19,000 (2 x 256)
    // ------------------------------------------------------------------------
    model.kv_arena.current_seq_len = 19_000;
    let t1 = Instant::now();
    for (ci, chunk) in pf_toks.chunks(256).enumerate() {
        let mode = if ci == 1 { LogitsMode::LastTokenOnly } else { LogitsMode::None };
        let _ = model.forward(chunk, mode)?;
    }
    let pf19k_ms = t1.elapsed().as_secs_f64() * 1000.0;
    println!(
        " [PREFILL-19K] 512 tok @ seq=19000 : {:7.1} ms | {:6.1} tok/s (19K attn delta {:+.1} ms)",
        pf19k_ms,
        512_000.0 / pf19k_ms,
        pf19k_ms - pf0_ms
    );

    // ------------------------------------------------------------------------
    // 4. [PREFILL-256 @ seq=19,000] Exact 4-Stage GPU Breakdown!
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

    let m = 256u32;
    let iters = 2usize;

    // 4a. Attn Q4_0 Projections (m = 128)
    let ta = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let ql = &model.q8_layers[v.physical_layer];
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wq_du.data_off), (&model.q8_scales_buf, ql.wq_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.q_buf, 0), MatmulParams { m, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_k, 0), (&model.q8_data_buf, ql.wk_dv.data_off), (&model.q8_scales_buf, ql.wk_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.k_buf, 0), MatmulParams { m, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_v, 0), (&model.q8_data_buf, ql.wv_dv.data_off), (&model.q8_scales_buf, ql.wv_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.v_buf, 0), MatmulParams { m, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.gate_attn.data_off), (&model.q8_scales_buf, ql.gate_attn.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_gate, 0), MatmulParams { m, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                disp.encode_matmul_q4_0(enc, (&model.scratch.attn_raw, 0), (&model.q8_data_buf, ql.wo_ud.data_off), (&model.q8_scales_buf, ql.wo_ud.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_proj, 0), MatmulParams { m, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 });
            }
        });
    }
    let pf_attn_proj_ms = (ta.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 4b. FlashPrefill Attention @ seq=19,000 (m = 128)
    let tb = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for (idx, v) in schedule.iter().enumerate() {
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
    let pf_flash_attn_ms = (tb.elapsed().as_secs_f64() * 1000.0) / iters as f64;

    // 4c. Grouped MoE NVFP4+MXFP8 (m = 256, BM = 16)
    let max_tiles = (256 * tc.num_experts_per_tok).min(tc.n_routed_experts + (256 * tc.num_experts_per_tok) / 16);
    let router_p = RouterParams { hidden_size: h as u32, n_experts: tc.n_routed_experts as u32, top_k: tc.num_experts_per_tok as u32, num_tokens: m, route_scale: tc.route_scale };
    let moe_p = Nvfp4MoeParams { hidden_size: h as u32, inter_size: tc.intermediate_size as u32, top_k: tc.num_experts_per_tok as u32, num_tokens: m, situ_beta: tc.mlp_gate_softcap, situ_lin_beta: tc.mlp_up_softcap };
    let tc_t = Instant::now();
    for _ in 0..iters {
        disp.run_sync(|enc| {
            for v in &schedule {
                let il = v.physical_layer;
                let p = format!("model.llm.layers.{il}");
                disp.encode_moe_build_expert_tiles(enc, &model.scratch.router_ids, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, router_p);
                KernelDispatcher::barrier(enc);
                match model.files.expert_formats[il] {
                    gallop_weights::ExpertQuantFormat::Nvfp4 => {
                        disp.encode_nvfp4_moe_w13_situ_grouped(enc, &model.scratch.ffn_normed, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_amax"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"))), &model.scratch.moe_inter, max_tiles, moe_p);
                        KernelDispatcher::barrier(enc);
                        disp.encode_nvfp4_moe_w2_grouped(enc, &model.scratch.moe_inter, &model.scratch.router_weights, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_amax"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"))), &model.scratch.moe_w2_slots, max_tiles, moe_p);
                        KernelDispatcher::barrier(enc);
                        disp.encode_moe_w2_sum_slots(enc, &model.scratch.moe_w2_slots, &model.scratch.moe_out, moe_p);
                    }
                    gallop_weights::ExpertQuantFormat::Mxfp8 => {
                        disp.encode_mxfp8_moe_w13_situ_grouped(enc, &model.scratch.ffn_normed, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))), &model.scratch.moe_inter, max_tiles, moe_p);
                        KernelDispatcher::barrier(enc);
                        disp.encode_mxfp8_moe_w2_grouped(enc, &model.scratch.moe_inter, &model.scratch.router_weights, &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles, (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))), (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))), &model.scratch.moe_w2_slots, max_tiles, moe_p);
                        KernelDispatcher::barrier(enc);
                        disp.encode_moe_w2_sum_slots(enc, &model.scratch.moe_w2_slots, &model.scratch.moe_out, moe_p);
                    }
                }
                KernelDispatcher::barrier(enc);
            }
        });
    }
    let pf_moe_ms = (tc_t.elapsed().as_secs_f64() * 1000.0) / iters as f64;
    let chunk_total_ms = pf19k_ms / 2.0;
    println!("--------------------------------------------------------------------------");
    println!(" [PREFILL-256 BREAKDOWN @ seq=19,000] (1 chunk = {:.1} ms -> {:.1} tok/s)", chunk_total_ms, 256_000.0 / chunk_total_ms);
    println!("   1. FlashPrefill Attention @ 19K : {:6.1} ms ({:5.1} ms / 128 tok)", pf_flash_attn_ms, pf_flash_attn_ms / 2.0);
    println!("   2. Attn Q4_0 Projections (m=256): {:6.1} ms ({:5.1} ms / 128 tok)", pf_attn_proj_ms, pf_attn_proj_ms / 2.0);
    println!("   3. Grouped MoE NVFP4+MXFP8      : {:6.1} ms ({:5.1} ms / 128 tok)", pf_moe_ms, pf_moe_ms / 2.0);
    println!("   4. Norms / LoopCtrl / Sconv/Glue: {:6.1} ms", (chunk_total_ms - pf_flash_attn_ms - pf_attn_proj_ms - pf_moe_ms).max(0.0));
    println!("==========================================================================");

    Ok(())
}
