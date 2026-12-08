//! `gallop-dspark-bench` — RSI Benchmark & Parity Harness for:
//!   1. `B=4, 5, 6, 8` Target Verification Per-Stage GPU Breakdown @ `seq = 19,000`
//!   2. Real Official `DSpark` Neural Draft Model (`mtp.safetensors`):
//!      - Draft pass latency (3-layer backbone + base_logits + Markov head + ctx KV store)
//!      - Real acceptance rate across Chinese, English, and Rust coding prompts (@ 64 and @ 19K)
//!      - 100% Bit-Exact Greedy Parity vs non-speculative B=1 decode
//!      - Sustained End-to-End Decode `tok/s`!

use anyhow::Result;
use gallop_engine::{
    verify_speculative_block, DsparkMetalModel, Inkling2MetalModel, LogitsMode,
};
use gallop_metal::{
    InklingAttnParams, KernelDispatcher, MatmulParams, MetalContext, Nvfp4MoeParams, RouterParams,
};
use gallop_weights::{ExpertQuantFormat, Inkling2ModelFiles};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

fn argmax_u32(v: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i as u32;
        }
    }
    best_i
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
    let has_mtp = files.dspark_weights.is_some();
    let t_load = Instant::now();
    let mut model = Inkling2MetalModel::load(ctx.clone(), files, 24_576, 128)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    println!("========================================================================");
    println!(
        " Gallop DSpark + Verify RSI Benchmark — {} | mtp.safetensors={} | load={:.0} ms",
        ctx.device_name, has_mtp, load_ms
    );
    println!("========================================================================");

    // Populate real KV + router activations with a realistic 64-tok prefill, then test @ 19K
    model.kv_arena.reset_and_zeroize();
    let warm: Vec<u32> = (0..64).map(|i| 1000 + (i as u32) * 17).collect();
    let _ = model.forward(&warm, LogitsMode::LastTokenOnly)?;

    let disp = KernelDispatcher::new(&ctx);
    let tc = model.files.config.text_config.clone();
    let h = tc.hidden_size;
    let q_dim = tc.num_attention_heads * tc.head_dim;
    let kv_dim = tc.num_key_value_heads * tc.head_dim;
    let schedule = model.files.config.execution_schedule();
    let rel_offs: Vec<usize> = schedule
        .iter()
        .map(|v| {
            model
                .files
                .main_weights
                .get(&format!(
                    "model.llm.layers.{}.attn.rel_logits_proj.proj",
                    v.physical_layer
                ))
                .unwrap()
                .file_offset
        })
        .collect();

    // ------------------------------------------------------------------------
    // Part 1: Full End-to-End Verify Latency + Exact Per-Stage Breakdown
    //         for B = 1, 4, 5, 6, 8 @ seq = 19,000
    // ------------------------------------------------------------------------
    for &b in &[1usize, 4, 5, 6, 8] {
        let toks: Vec<u32> = (0..b).map(|i| 1525 + (i as u32) * 37).collect();
        let mode = if b == 1 {
            LogitsMode::LastTokenOnly
        } else {
            LogitsMode::All
        };
        // Warmup (also populates realistic router_ids for B tokens!)
        for _ in 0..2 {
            model.kv_arena.current_seq_len = 19_000;
            let _ = model.forward(&toks, mode)?;
        }
        let iters = 6usize;
        let t_tot = Instant::now();
        for _ in 0..iters {
            model.kv_arena.current_seq_len = 19_000;
            let _ = model.forward(&toks, mode)?;
        }
        let tot_ms = (t_tot.elapsed().as_secs_f64() * 1000.0) / iters as f64;

        if b == 1 {
            println!(
                " [B=1 @ 19K] Total={:6.2} ms ({:5.2} tok/s)",
                tot_ms,
                1000.0 / tot_ms
            );
            continue;
        }

        // Per-stage micro-breakdown at this exact B (with realistic router_ids from last forward!)
        let b_iters = 5usize;

        // Stage A: KV Scan (48 visits: 40 SWA + 8 Full @ 19K)
        let t = Instant::now();
        for _ in 0..b_iters {
            disp.run_sync(|enc| {
                for (idx, v) in schedule.iter().enumerate() {
                    let (is_swa_pool, pool_idx) = model.kv_arena.slot_to_pool_idx[v.cache_slot];
                    let (kc, vc, kv_off, kv_cap) = if is_swa_pool {
                        (
                            &model.kv_arena.swa_k,
                            &model.kv_arena.swa_v,
                            pool_idx * model.kv_arena.swa_layer_stride_bytes,
                            model.kv_arena.swa_capacity,
                        )
                    } else {
                        (
                            &model.kv_arena.full_k,
                            &model.kv_arena.full_v,
                            pool_idx * model.kv_arena.full_layer_stride_bytes,
                            model.kv_arena.max_full_tokens,
                        )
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
                            num_tokens: b as u32,
                            scale: 1.0 / (tc.head_dim as f32).sqrt(),
                        },
                    );
                }
            });
        }
        let kv_ms = (t.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;

        // Stage B: Attn Q4_0 Projections (Q, K, V, R, Gate CONCURRENT + O x 48 visits, matching model.rs!)
        let t = Instant::now();
        for _ in 0..b_iters {
            disp.run_sync_concurrent(|enc| {
                for v in &schedule {
                    let ql = &model.q8_layers[v.physical_layer];
                    disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wq_du.data_off), (&model.q8_scales_buf, ql.wq_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.q_buf, 0), MatmulParams { m: b as u32, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                    disp.encode_matmul_q4_0(enc, (&model.scratch.normed_k, 0), (&model.q8_data_buf, ql.wk_dv.data_off), (&model.q8_scales_buf, ql.wk_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.k_buf, 0), MatmulParams { m: b as u32, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                    disp.encode_matmul_q4_0(enc, (&model.scratch.normed_v, 0), (&model.q8_data_buf, ql.wv_dv.data_off), (&model.q8_scales_buf, ql.wv_dv.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.v_buf, 0), MatmulParams { m: b as u32, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                    disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.wr_du.data_off), (&model.q8_scales_buf, ql.wr_du.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.r_buf, 0), MatmulParams { m: b as u32, n: (tc.num_attention_heads * tc.d_rel) as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                    disp.encode_matmul_q4_0(enc, (&model.scratch.normed_q, 0), (&model.q8_data_buf, ql.gate_attn.data_off), (&model.q8_scales_buf, ql.gate_attn.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_gate, 0), MatmulParams { m: b as u32, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 });
                    KernelDispatcher::barrier(enc);
                    disp.encode_matmul_q4_0(enc, (&model.scratch.attn_raw, 0), (&model.q8_data_buf, ql.wo_ud.data_off), (&model.q8_scales_buf, ql.wo_ud.scale_off), (&model.scratch.dummy_zero, 0), (&model.scratch.attn_proj, 0), MatmulParams { m: b as u32, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 });
                    KernelDispatcher::barrier(enc);
                }
            });
        }
        let attn_q4_ms = (t.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;

        // Stage C: MoE (BuildTiles + NVFP4/MXFP8 w13 + w2 + SumSlots x 48 visits)
        let router_params = RouterParams {
            hidden_size: h as u32,
            n_experts: tc.n_routed_experts as u32,
            top_k: tc.num_experts_per_tok as u32,
            num_tokens: b as u32,
            route_scale: tc.route_scale,
        };
        let moe_params = Nvfp4MoeParams {
            hidden_size: h as u32,
            inter_size: tc.intermediate_size as u32,
            top_k: tc.num_experts_per_tok as u32,
            num_tokens: b as u32,
            situ_beta: tc.mlp_gate_softcap,
            situ_lin_beta: tc.mlp_up_softcap,
        };
        let max_tiles = (b * tc.num_experts_per_tok)
            .min(tc.n_routed_experts + (b * tc.num_experts_per_tok) / 8);

        // Measure MoE w13, w2, and sum_slots separately!
        let w_off = |name: &str| -> usize { model.files.main_weights.get(name).unwrap().file_offset };
        let mut moe_w13_ms = 0.0;
        let mut moe_w2_ms = 0.0;
        let mut moe_sum_ms = 0.0;

        // Build tiles once so moe_tile_meta is populated with realistic expert distribution
        disp.run_sync(|enc| {
            disp.encode_moe_build_expert_tiles(
                enc,
                &model.scratch.router_ids,
                &model.scratch.moe_sorted_tok,
                &model.scratch.moe_sorted_slot,
                &model.scratch.moe_tile_meta,
                &model.scratch.moe_num_tiles,
                router_params,
            );
        });
        let num_unique_tiles = model.scratch.moe_num_tiles.as_slice::<u32>()[0];

        let t = Instant::now();
        for _ in 0..b_iters {
            disp.run_sync(|enc| {
                for v in &schedule {
                    let il = v.physical_layer;
                    let p = format!("model.llm.layers.{il}");
                    match model.files.expert_formats[il] {
                        ExpertQuantFormat::Nvfp4 => {
                            disp.encode_nvfp4_moe_w13_situ_dedup(
                                enc, &model.scratch.ffn_normed, &model.scratch.moe_sorted_tok,
                                &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta,
                                &model.scratch.moe_num_tiles,
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_amax"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"))),
                                &model.scratch.moe_inter, max_tiles, moe_params,
                            );
                        }
                        ExpertQuantFormat::Mxfp8 => {
                            disp.encode_mxfp8_moe_w13_situ_dedup(
                                enc, &model.scratch.ffn_normed, &model.scratch.moe_sorted_tok,
                                &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta,
                                &model.scratch.moe_num_tiles,
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w13_weight_scale"))),
                                &model.scratch.moe_inter, max_tiles, moe_params,
                            );
                        }
                    }
                    KernelDispatcher::barrier(enc);
                }
            });
        }
        moe_w13_ms += (t.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;

        let t = Instant::now();
        for _ in 0..b_iters {
            disp.run_sync(|enc| {
                for v in &schedule {
                    let il = v.physical_layer;
                    let p = format!("model.llm.layers.{il}");
                    match model.files.expert_formats[il] {
                        ExpertQuantFormat::Nvfp4 => {
                            disp.encode_nvfp4_moe_w2_dedup(
                                enc, &model.scratch.moe_inter, &model.scratch.router_weights,
                                &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot,
                                &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles,
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_amax"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"))),
                                &model.scratch.moe_w2_slots, max_tiles, moe_params,
                            );
                        }
                        ExpertQuantFormat::Mxfp8 => {
                            disp.encode_mxfp8_moe_w2_dedup(
                                enc, &model.scratch.moe_inter, &model.scratch.router_weights,
                                &model.scratch.moe_sorted_tok, &model.scratch.moe_sorted_slot,
                                &model.scratch.moe_tile_meta, &model.scratch.moe_num_tiles,
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight"))),
                                (&model.weights_buf, w_off(&format!("{p}.mlp.experts.w2_weight_scale"))),
                                &model.scratch.moe_w2_slots, max_tiles, moe_params,
                            );
                        }
                    }
                    KernelDispatcher::barrier(enc);
                }
            });
        }
        moe_w2_ms += (t.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;

        let t = Instant::now();
        for _ in 0..b_iters {
            disp.run_sync(|enc| {
                for _ in &schedule {
                    disp.encode_moe_w2_sum_slots(
                        enc,
                        &model.scratch.moe_w2_slots,
                        &model.scratch.moe_out,
                        moe_params,
                    );
                    KernelDispatcher::barrier(enc);
                }
            });
        }
        moe_sum_ms += (t.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;

        // Stage D: Unembed Q8_0 (B x 200K x 2304)
        let t = Instant::now();
        for _ in 0..b_iters {
            disp.run_sync(|enc| {
                disp.encode_matmul_q8_0(
                    enc,
                    (&model.scratch.hidden_b, 0),
                    (&model.q8_data_buf, model.q8_unembed.data_off),
                    (&model.q8_scales_buf, model.q8_unembed.scale_off),
                    (&model.scratch.dummy_zero, 0),
                    (&model.scratch.logits, 0),
                    MatmulParams {
                        m: b as u32,
                        n: tc.unpadded_vocab_size as u32,
                        k: h as u32,
                        has_bias: 0,
                        softcap: tc.final_logit_softcapping,
                    },
                );
            });
        }
        let unembed_ms = (t.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;

        let moe_tot = moe_w13_ms + moe_w2_ms + moe_sum_ms;
        let glue_ms = (tot_ms - kv_ms - attn_q4_ms - moe_tot - unembed_ms).max(0.0);
        println!(
            " [B={} @ 19K] Total={:6.2}ms | KV={:5.2} | AttnQ4={:5.2} | MoE={:5.2} (w13={:5.2} w2={:5.2} sum={:4.2}, uniq={}/{}) | Unemb={:5.2} | Glue={:5.2}",
            b, tot_ms, kv_ms, attn_q4_ms, moe_tot, moe_w13_ms, moe_w2_ms, moe_sum_ms,
            num_unique_tiles, b * tc.num_experts_per_tok, unembed_ms, glue_ms
        );
        if b == 5 || b == 8 {
            // Measure Router + BuildTiles (48 visits) explicitly!
            let t_r = Instant::now();
            for _ in 0..b_iters {
                disp.run_sync_concurrent(|enc| {
                    for v in &schedule {
                        let p = format!("model.llm.layers.{}", v.physical_layer);
                        disp.encode_moe_router_topk8(
                            enc, &model.scratch.ffn_normed,
                            (&model.weights_buf, w_off(&format!("{p}.mlp.gate.weight"))),
                            (&model.weights_buf, w_off(&format!("{p}.mlp.gate.bias"))),
                            &model.scratch.router_scores, &model.scratch.router_ids, &model.scratch.router_weights,
                            router_params,
                        );
                        KernelDispatcher::barrier(enc);
                        disp.encode_moe_build_expert_tiles(
                            enc, &model.scratch.router_ids, &model.scratch.moe_sorted_tok,
                            &model.scratch.moe_sorted_slot, &model.scratch.moe_tile_meta,
                            &model.scratch.moe_num_tiles, router_params,
                        );
                        KernelDispatcher::barrier(enc);
                    }
                });
            }
            let rtr_ms = (t_r.elapsed().as_secs_f64() * 1000.0) / b_iters as f64;
            println!("   [B={} GLUE-DIAG] Router+Tiles(48x)={:5.2}ms", b, rtr_ms);
        }
    }
    println!("========================================================================");

    // ------------------------------------------------------------------------
    // Part 2: REAL Official DSpark Neural Draft Engine Test & Parity Gate!
    // ------------------------------------------------------------------------
    let t_dload = Instant::now();
    let mut dspark = DsparkMetalModel::load(&model)?;
    let dload_ms = t_dload.elapsed().as_secs_f64() * 1000.0;
    model.capture_dspark_taps = true;
    println!(
        " [DSPARK LOAD] mtp.safetensors -> Q8_0 + folded lm_head ready in {:.1} ms",
        dload_ms
    );

    let tokenizer = Tokenizer::from_file(&model.files.tokenizer_path)
        .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;
    let vocab_sz = tc.unpadded_vocab_size;

    let prompts: &[(&str, usize, &str)] = &[
        (
            "ZH-Tech",
            64,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>请用简洁清晰的中文解释什么是 Speculative Decoding（投机解码），以及为什么它能把大语言模型的解码速度提升2到3倍且保持输出100%无损。<|end_message|><|message_model|><|content_text|>",
        ),
        (
            "Rust-Code",
            220,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Output ONLY raw Rust code (no explanation) implementing an LRU cache with O(1) get and put using HashMap.<|end_message|><|message_model|><|content_text|>",
        ),
        (
            "JSON-Tool",
            160,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Output ONLY a valid JSON schema for a Rust crate Cargo.toml parser with fields name, version, edition, dependencies, dev_dependencies, features, and workspace.<|end_message|><|message_model|><|content_text|>",
        ),
    ];

    let mut rng = rand::rng();

    for &(label, n_gen, prompt_text) in prompts {
        let enc = tokenizer
            .encode(prompt_text, true)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
        let prompt_ids: Vec<u32> = enc.get_ids().to_vec();

        // 2a. Reference B=1 greedy tokens (for 100% bit-exact parity proof!)
        model.capture_dspark_taps = false;
        model.kv_arena.reset_and_zeroize();
        let l0 = model.forward(&prompt_ids, LogitsMode::LastTokenOnly)?;
        let mut ref_tokens = vec![argmax_u32(l0)];
        let t_ref = Instant::now();
        for _ in 1..n_gen {
            let last = *ref_tokens.last().unwrap();
            let l = model.forward(&[last], LogitsMode::LastTokenOnly)?;
            ref_tokens.push(argmax_u32(l));
        }
        let ref_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
        let ref_tps = ((n_gen - 1) as f64 * 1000.0) / ref_ms;
        let preview = tokenizer.decode(&ref_tokens[..24.min(ref_tokens.len())], true).unwrap_or_default().replace('\n', " ");
        println!(" [PROMPT {:9}] len={} | ref_preview=\"{}\"", label, prompt_ids.len(), preview);

        // 2b. Test real DSpark for K = 4, 5, 7 draft tokens!
        model.capture_dspark_taps = true;
        for &k_draft in &[4usize, 5, 7] {
            model.kv_arena.reset_and_zeroize();
            dspark.reset();
            let l0 = model.forward(&prompt_ids, LogitsMode::LastTokenOnly)?;
            let first_tok = argmax_u32(l0);
            dspark.ingest_context_taps(&model, 0, prompt_ids.len(), true);

            let mut gen_tokens = vec![first_tok];
            let mut total_steps = 0usize;
            let mut total_accepted = 0usize;
            let mut draft_ms_sum = 0.0f64;
            let mut verify_ms_sum = 0.0f64;
            let mut ingest_ms_sum = 0.0f64;

            let t_spec = Instant::now();
            while gen_tokens.len() < n_gen {
                let anchor = *gen_tokens.last().unwrap();
                let rem = n_gen - gen_tokens.len();
                let k_use = k_draft.min(rem);
                if k_use == 0 {
                    break;
                }

                let td = Instant::now();
                let prop = dspark.propose_block(&model, anchor, k_use, 0.0, &mut rng);
                draft_ms_sum += td.elapsed().as_secs_f64() * 1000.0;

                let pre_pos = model.kv_arena.current_seq_len;
                let swa_bk = model.backup_speculative_swa(k_use);
                let mut block = Vec::with_capacity(k_use + 1);
                block.push(anchor);
                block.extend_from_slice(&prop.draft_tokens);

                let tv = Instant::now();
                let all_logits = model.forward(&block, LogitsMode::All)?;
                let slices: Vec<&[f32]> = (0..=k_use)
                    .map(|i| &all_logits[i * vocab_sz..(i + 1) * vocab_sz])
                    .collect();
                let outcome = verify_speculative_block(&prop, &slices, 0.0, &mut rng);
                verify_ms_sum += tv.elapsed().as_secs_f64() * 1000.0;

                if outcome.accepted_draft_count < k_use {
                    model.rollback_speculative(&swa_bk, pre_pos, outcome.accepted_draft_count, k_use);
                }

                // Ingest accepted tokens (anchor + accepted drafts = accepted_draft_count + 1 tokens)
                // into DSpark context KV + compute f_rnn on the last valid token!
                let n_valid = outcome.accepted_draft_count + 1;
                let ti = Instant::now();
                dspark.ingest_context_taps(&model, pre_pos, n_valid, true);
                ingest_ms_sum += ti.elapsed().as_secs_f64() * 1000.0;

                for tok in outcome.committed_tokens {
                    if gen_tokens.len() < n_gen {
                        gen_tokens.push(tok);
                    }
                }
                total_steps += 1;
                total_accepted += outcome.accepted_draft_count;
            }
            let spec_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
            let spec_tps = ((gen_tokens.len() - 1) as f64 * 1000.0) / spec_ms;
            let avg_acc = total_accepted as f64 / total_steps.max(1) as f64;
            let avg_tok_step = (gen_tokens.len() - 1) as f64 / total_steps.max(1) as f64;
            let exact_match = gen_tokens == ref_tokens;
            println!(
                " [DSPARK {:9} K={}] parity={} | acc={:.2}/{} ({:.2} tok/step) | draft={:.2}ms ver={:.2}ms ing={:.2}ms | {:6.2} tok/s (vs B1 {:5.2}, {:.2}x)",
                label,
                k_draft,
                if exact_match { "100% EXACT" } else { "MISMATCH!!" },
                avg_acc,
                k_draft,
                avg_tok_step,
                draft_ms_sum / total_steps.max(1) as f64,
                verify_ms_sum / total_steps.max(1) as f64,
                ingest_ms_sum / total_steps.max(1) as f64,
                spec_tps,
                ref_tps,
                spec_tps / ref_tps
            );
            if !exact_match {
                if let Some(pos) = gen_tokens.iter().zip(ref_tokens.iter()).position(|(a, b)| a != b) {
                    println!("   [PARITY DIFF @ pos={}] ref={} vs got={}", pos, ref_tokens[pos], gen_tokens[pos]);
                }
            }
        }
    }
    println!("========================================================================");

    Ok(())
}
