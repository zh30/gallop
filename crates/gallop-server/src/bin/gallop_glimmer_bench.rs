//! Muse Glimmer 1.5 30B INT4 text-only benchmark & parity harness (Apple M2 Max target).
//!
//! Usage:
//!   gallop-glimmer-bench ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4
//!   gallop-glimmer-bench --max-tokens 64 --prefill-len 512 <model-dir>

use anyhow::Result;
use clap::Parser;
use gallop_engine::{DflashBudget, GlimmerMetalModel, LogitsMode, sample_temperature_fast};
use rand::SeedableRng;
use gallop_metal::MetalContext;
use gallop_weights::GlimmerModelFiles;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "gallop-glimmer-bench")]
struct Args {
    #[arg(default_value = "~/.gallop/models/Muse-Glimmer-1.5-30B-INT4")]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 32_768)]
    max_context: usize,
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    #[arg(long, default_value_t = 512)]
    prefill_len: usize,
    #[arg(long)]
    no_int8_act: bool,
    #[arg(long)]
    no_2cb: bool,
    /// Verify drafts with the decode kernels and require speculative output to match.
    #[arg(long)]
    exact_verify: bool,
    #[arg(long, default_value_t = 0)]
    long_ctx: usize,
}

fn argmax(logits: &[f32]) -> (u32, f32) {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    (best_i, best_v)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let model_dir = if args.model_dir.starts_with("~/") {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(&args.model_dir.as_os_str().to_string_lossy()[2..])
    } else {
        args.model_dir
    };

    let ctx = Arc::new(MetalContext::new()?);
    let files = GlimmerModelFiles::open_text_only(&model_dir)?;
    let tokenizer = Tokenizer::from_file(&files.tokenizer_path).ok();

    println!("========================================================================");
    println!(
        " Gallop Muse Glimmer 1.5 INT4 Bench — {} (text-only shards)",
        ctx.device_name
    );
    println!(
        " GPU weights mmap: {:.2} GiB | Max ctx: {}K | INT8a={} | 2-CB={} | exact verify={}",
        files.gpu_weights_mib() as f32 / 1024.0,
        args.max_context / 1024,
        !args.no_int8_act,
        !args.no_2cb,
        args.exact_verify
    );
    println!("========================================================================");

    let t0 = Instant::now();
    let mut model = GlimmerMetalModel::load(ctx.clone(), files, args.max_context)?;
    model.use_int8_act_quant = !args.no_int8_act;
    model.use_2cb_decode = !args.no_2cb;
    model.exact_verify = args.exact_verify;
    println!(
        "Model load: {:.0} ms | KV cache: {:.1} MiB",
        t0.elapsed().as_secs_f64() * 1000.0,
        model.kv_memory_bytes() as f64 / (1024.0 * 1024.0)
    );

    // 1. Real prompt coherence & greedy decode benchmark
    let prompt_text = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Write a concise Rust function to compute Fibonacci numbers iteratively.<|eot|><|start|>assistant";
    let prompt_ids: Vec<u32> = if let Some(ref tok) = tokenizer {
        tok.encode(prompt_text, false)
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?
            .get_ids()
            .to_vec()
    } else {
        vec![200_000, 42, 17, 99, 100, 200, 5]
    };

    // Warmup 1 token to prime page cache & Metal shaders
    let _ = model.forward_decode_argmax_gpu(200_000, false)?;
    model.reset_cache();

    let t_pf = Instant::now();
    let logits = model.forward(&prompt_ids, LogitsMode::LastTokenOnly)?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    let nan_count = logits.iter().filter(|v| !v.is_finite()).count();
    let (tok0, max_l) = argmax(&logits);
    println!(
        "[PROMPT] {} tok in {:.1} ms ({:.1} tok/s) | NaNs={} | top0={} (logit={:.3})",
        prompt_ids.len(),
        pf_ms,
        prompt_ids.len() as f64 / (pf_ms / 1000.0),
        nan_count,
        tok0,
        max_l
    );

    let mut greedy = vec![tok0];
    let t_dec = Instant::now();
    for _ in 1..args.max_tokens {
        let next = model.forward_decode_argmax_gpu(*greedy.last().unwrap(), false)?;
        greedy.push(next);
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let dec_n = greedy.len().saturating_sub(1).max(1);
    let dec_tps = dec_n as f64 / (dec_ms / 1000.0);
    let eff_gbs = dec_tps * 14.3;
    println!(
        "[DECODE B=1] {:.2} tok/s over {} steps ({:.2} ms/tok, ~{:.1} GB/s effective BW)",
        dec_tps,
        dec_n,
        dec_ms / dec_n as f64,
        eff_gbs
    );
    if let Some(ref tok) = tokenizer {
        let text = tok.decode(&greedy, false).unwrap_or_default();
        println!("[OUTPUT] {text}");
    } else {
        println!("[OUTPUT IDS] {:?}", &greedy[..greedy.len().min(16)]);
    }

    // 2. Batched Prefill benchmark (args.prefill_len tokens)
    model.reset_cache();
    let mut big_prompt = Vec::with_capacity(args.prefill_len);
    while big_prompt.len() < args.prefill_len {
        for &id in &prompt_ids {
            if big_prompt.len() < args.prefill_len {
                big_prompt.push(id);
            }
        }
    }
    let t_big = Instant::now();
    let _ = model.forward(&big_prompt, LogitsMode::LastTokenOnly)?;
    let big_ms = t_big.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[PREFILL B={}] {:.1} ms ({:.1} tok/s)",
        args.prefill_len,
        big_ms,
        args.prefill_len as f64 / (big_ms / 1000.0)
    );

    // 3. Dense B=8 and B=16 Verify benchmarks (DFlash-2 verification speed!)
    let verify_toks_8: Vec<u32> = (0..8).map(|i| greedy[i % greedy.len()]).collect();
    let t_v8 = Instant::now();
    let v8_ids = model.forward_batch_verify_greedy(&verify_toks_8, true)?;
    let v8_ms = t_v8.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[VERIFY B=8  + TAPS] {:.2} ms ({:.2} ms/tok amortized, ids[0..4]={:?})",
        v8_ms,
        v8_ms / 8.0,
        &v8_ids[..4]
    );
    let verify_toks: Vec<u32> = (0..16).map(|i| greedy[i % greedy.len()]).collect();
    let t_v16 = Instant::now();
    let v_ids = model.forward_batch_verify_greedy(&verify_toks, true)?;
    let v16_ms = t_v16.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[VERIFY B=16 + TAPS] {:.2} ms ({:.2} ms/tok amortized, ids[0..4]={:?})",
        v16_ms,
        v16_ms / 16.0,
        &v_ids[..4]
    );

    // 4. Real DFlash-2 Lossless Speculative Decoding Benchmark + 100% Bit-Exact Parity Check!
    if let Some(assist_dir) = gallop_weights::GlimmerDflash2Files::discover_for_model(&model_dir) {
        println!("------------------------------------------------------------------------");
        let t_df_load = Instant::now();
        let mut dflash = gallop_engine::GlimmerDflash2Model::load(ctx.clone(), &assist_dir)?;
        println!(
            "[DFLASH-2] Loaded {} ({} MiB) in {:.0} ms",
            assist_dir.display(),
            dflash.files.size_mib(),
            t_df_load.elapsed().as_secs_f64() * 1000.0
        );

        model.reset_cache();
        dflash.reset();
        let logits_df = model.forward_prefill_with_dflash2(&prompt_ids, &mut dflash)?;
        let (ctx_amax, ctx_rms, ctx_nf) = dflash.ctx_h_stats(prompt_ids.len().min(128));
        println!(
            "[DFLASH-2 CTX] amax={ctx_amax:.4} rms={ctx_rms:.4} nonfinite={ctx_nf}"
        );

        let tc = &model.files.config.text_config;
        let run_dflash_mode = |label: &str,
                               fixed_verify_len: usize, // 0 = adaptive verification budget
                               p_ids: &[u32],
                               ref_greedy: &[u32],
                               max_toks: usize,
                               verbose: bool,
                               model: &mut GlimmerMetalModel,
                               dflash: &mut gallop_engine::GlimmerDflash2Model|
         -> Result<()> {
            dflash.use_candidate_selector = true;
            dflash.selector_output_mult = 1.0;
            dflash.selector_softcap = 0.0;
            model.reset_cache();
            dflash.reset();
            let logits_df = model.forward_prefill_with_dflash2(p_ids, dflash)?;
            let (tok0_df, _) = argmax(&logits_df);
            let mut spec_tokens = vec![tok0_df];
            let mut next_tok = tok0_df;
            let mut total_drafted = 0usize;
            let mut total_accepted = 0usize;
            let mut total_steps = 0usize;
            let mut draft_inj_ms_acc = 0.0f64;
            let mut verify_ms_acc = 0.0f64;
            let mut singles = 0usize;
            let mut budget = DflashBudget::new(model.exact_verify);
            let mut pending_inject: Option<(usize, usize)> = None;


            let t_spec = Instant::now();
            while spec_tokens.len() < max_toks {
                let start_pos = model.seq_pos();
                let limit = if fixed_verify_len > 0 {
                    fixed_verify_len
                } else {
                    budget.limit(max_toks - spec_tokens.len())
                };
                let (inj_pos, inj_n) = pending_inject.take().unwrap_or((start_pos, 0));
                if limit == 0 {
                    dflash.inject_from_target_taps(model, inj_pos, inj_n)?;
                    let t = Instant::now();
                    next_tok = model.forward_decode_argmax_gpu(next_tok, true)?;
                    budget.record_decode(t.elapsed().as_secs_f32() * 1000.0);
                    dflash.inject_from_target_taps(model, start_pos, 1)?;
                    spec_tokens.push(next_tok);
                    singles += 1;
                    continue;
                }
                let td = Instant::now();
                let (all_drafts, slot_probs) = dflash.inject_and_draft_greedy_with_conf(
                    model, inj_pos, inj_n, next_tok, start_pos,
                )?;
                draft_inj_ms_acc += td.elapsed().as_secs_f64() * 1000.0;

                let vlen = if fixed_verify_len > 0 {
                    fixed_verify_len
                } else {
                    budget.greedy_limit(max_toks - spec_tokens.len(), slot_probs.first().copied().unwrap_or_default())
                }.min(all_drafts.len());
                let drafts = &all_drafts[..vlen];

                let mut verify_in = Vec::with_capacity(1 + drafts.len());
                verify_in.push(next_tok);
                verify_in.extend_from_slice(drafts);

                let tv = Instant::now();
                let target_argmax = model.forward_batch_verify_greedy(&verify_in, true)?;
                verify_ms_acc += tv.elapsed().as_secs_f64() * 1000.0;

                let mut accepted = 0usize;
                while accepted < drafts.len() && target_argmax[accepted] == drafts[accepted] {
                    accepted += 1;
                }
                budget.record_block(vlen, accepted, td.elapsed().as_secs_f32() * 1000.0);
                if verbose && total_steps < 5 {
                    println!(
                        "  [step {total_steps}] B={} acc={accepted}/{vlen} | p0={:.2} | draft={:?} | tgt={:?}",
                        vlen + 1,
                        slot_probs.first().copied().unwrap_or(0.0),
                        &drafts[..drafts.len().min(8)],
                        &target_argmax[..target_argmax.len().min(8)]
                    );
                }
                let bonus = target_argmax[accepted];
                let n_committed = accepted + 1;

                model.truncate_cache(start_pos + n_committed);
                pending_inject = Some((start_pos, n_committed));

                total_steps += 1;
                total_drafted += drafts.len();
                total_accepted += accepted;

                for &d in &drafts[..accepted] {
                    if spec_tokens.len() < max_toks {
                        spec_tokens.push(d);
                    }
                }
                if spec_tokens.len() < max_toks {
                    spec_tokens.push(bonus);
                }
                next_tok = bonus;
            }
            let spec_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
            let spec_n = spec_tokens.len().saturating_sub(1).max(1);
            let spec_tps = spec_n as f64 / (spec_ms / 1000.0);
            let matches = ref_greedy.iter().zip(&spec_tokens).take_while(|(a,b)| a == b).count();
            anyhow::ensure!(
                !model.exact_verify || spec_tokens == ref_greedy,
                "{label}: greedy mismatch at output {} (reference {:?}, verified {:?})",
                matches + 1, ref_greedy.get(matches), spec_tokens.get(matches)
            );
            println!(
                "[DFLASH-2 {label}] {:.2} tok/s ({:.2}x vs B=1) | steps={total_steps} + {singles} single steps | mean_acc={:.2} ({:.1}%) | inj+draft={:.1}ms verify={:.1}ms | match={}/{}",
                spec_tps,
                spec_tps / dec_tps.max(0.01),
                total_accepted as f64 / total_steps.max(1) as f64,
                100.0 * total_accepted as f64 / total_drafted.max(1) as f64,
                draft_inj_ms_acc / total_steps.max(1) as f64,
                verify_ms_acc / total_steps.max(1) as f64,
                matches,
                ref_greedy.len().min(spec_tokens.len())
            );
            Ok(())
        };

        let out_mult = tc.output_multiplier;
        let softcap = tc.final_logit_softcapping;
        run_dflash_mode("REASON B=16 fixed  ", 15, &prompt_ids, &greedy, args.max_tokens, false, &mut model, &mut dflash)?;
        run_dflash_mode("REASON B=8  fixed  ",  7, &prompt_ids, &greedy, args.max_tokens, false, &mut model, &mut dflash)?;
        run_dflash_mode("REASON ADAPT(1–8) ",  0, &prompt_ids, &greedy, args.max_tokens, true,  &mut model, &mut dflash)?;

        // Also test Rust code completion prompt (higher predictability!)
        let code_prompt = "<|begin_of_text|><|start|>system<|message|>You are a coding assistant.<|eot|><|start|>user<|message|>Write only the Rust code for iterative Fibonacci and binary search.<|eot|><|start|>assistant to=user<|message|>```rust\npub fn fib(n: u64) -> u64 {\n";
        if let Some(ref tok) = tokenizer {
            let code_ids: Vec<u32> = tok.encode(code_prompt, false).unwrap().get_ids().to_vec();
            // Use a real decode reference for the code workload as well.
            model.reset_cache();
            let first = model.forward(&code_ids, LogitsMode::LastTokenOnly)?;
            let mut code_ref = vec![argmax(&first).0];
            for i in 1..128 {
                code_ref.push(model.forward_decode_argmax_gpu(code_ref[i - 1], false)?);
            }
            run_dflash_mode("CODE   B=16 fixed  ", 15, &code_ids, &code_ref, 128, false, &mut model, &mut dflash)?;
            run_dflash_mode("CODE   B=8  fixed  ",  7, &code_ids, &code_ref, 128, false, &mut model, &mut dflash)?;
            run_dflash_mode("CODE   ADAPT(1–8) ",  0, &code_ids, &code_ref, 128, true,  &mut model, &mut dflash)?;

            // Sampled T=0.6 zero-copy GPU rejection sampling (Pi Agent default!)
            let zh_prompt = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.<|eot|><|start|>user<|message|>请详细分析在 Apple M2 Max 芯片上优化 30B 稠密 INT4 模型推理速度的瓶颈，并给出可落地的工程方案。<|eot|><|start|>assistant";
            let zh_ids: Vec<u32> = tok.encode(zh_prompt, false).unwrap().get_ids().to_vec();

            let run_dflash_sampled = |label: &str, p_ids: &[u32], max_toks: usize, model: &mut GlimmerMetalModel, dflash: &mut gallop_engine::GlimmerDflash2Model| -> Result<()> {
                let temp = 0.6f32;
                let mut rng = 0xCAFE_BABE_1234_5678u64;
                model.reset_cache();
                dflash.reset();
                let logits_df = model.forward_prefill_with_dflash2(p_ids, dflash)?;
                let (tok0, _) = argmax(&logits_df);
                let mut out_toks = vec![tok0];
                let mut next_tok = tok0;
                let mut total_steps = 0usize;
                let mut total_acc = 0usize;
                let mut total_draft = 0usize;
                let mut draft_ms = 0.0f64;
                let mut verify_ms = 0.0f64;
                let mut singles = 0usize;
                let mut budget = DflashBudget::new(model.exact_verify);
                let mut pending_inject: Option<(usize, usize)> = None;
                let mut single_rng = rand::rngs::StdRng::seed_from_u64(rng);
                let t0 = Instant::now();
                while out_toks.len() < max_toks {
                    let start_pos = model.seq_pos();
                    let (inj_pos, inj_n) = pending_inject.take().unwrap_or((start_pos, 0));
                    let limit = budget.limit(max_toks - out_toks.len());
                    if limit == 0 {
                        dflash.inject_from_target_taps(model, inj_pos, inj_n)?;
                        let t = Instant::now();
                        let logits = model.forward_decode_logits_slice(next_tok, true)?;
                        next_tok = sample_temperature_fast(logits, temp, &mut single_rng);
                        budget.record_decode(t.elapsed().as_secs_f32() * 1000.0);
                        dflash.inject_from_target_taps(model, start_pos, 1)?;
                        out_toks.push(next_tok);
                        singles += 1;
                        continue;
                    }
                    let td = Instant::now();
                    let sd = dflash.inject_and_draft_sampled(model, inj_pos, inj_n, next_tok, start_pos, temp, &mut rng)?;
                    draft_ms += td.elapsed().as_secs_f64() * 1000.0;
                    let vlen = limit.min(sd.tokens.len());
                    let mut verify_in = Vec::with_capacity(1 + vlen);
                    verify_in.push(next_tok);
                    verify_in.extend_from_slice(&sd.tokens[..vlen]);
                    let tv = Instant::now();
                    let (acc, bonus) = model.forward_batch_verify_sampled_gpu(
                        &verify_in, true, temp, &sd.cand_ids[..vlen], &sd.q_probs[..vlen], &mut rng,
                    )?;
                    verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
                    budget.record_block(vlen, acc, td.elapsed().as_secs_f32() * 1000.0);
                    let n_comm = acc + 1;
                    model.truncate_cache(start_pos + n_comm);
                    pending_inject = Some((start_pos, n_comm));
                    total_steps += 1;
                    total_draft += vlen;
                    total_acc += acc;
                    for &d in &sd.tokens[..acc] {
                        if out_toks.len() < max_toks { out_toks.push(d); }
                    }
                    if out_toks.len() < max_toks { out_toks.push(bonus); }
                    next_tok = bonus;
                }
                let dt = t0.elapsed().as_secs_f64();
                let n = out_toks.len().saturating_sub(1).max(1);
                let tps = n as f64 / dt;
                println!(
                    "[DFLASH-2 {label}] {tps:.2} tok/s ({:.2}x vs B=1) | steps={total_steps} + {singles} single steps | mean_acc={:.2} ({:.1}%) | inj+draft={:.1}ms verify={:.1}ms | u={:.2} d={:.2}",
                    tps / dec_tps.max(0.01),
                    total_acc as f64 / total_steps.max(1) as f64,
                    100.0 * total_acc as f64 / total_draft.max(1) as f64,
                    draft_ms / total_steps.max(1) as f64,
                    verify_ms / total_steps.max(1) as f64,
                    dflash.last_unary_abs_max,
                    dflash.last_dot_abs_max,
                );
                Ok(())
            };
            run_dflash_sampled("EN REASON SAMP T=0.6", &prompt_ids, args.max_tokens, &mut model, &mut dflash)?;
            run_dflash_sampled("ZH REASON SAMP T=0.6", &zh_ids, args.max_tokens, &mut model, &mut dflash)?;
            run_dflash_sampled("CODE      SAMP T=0.6", &code_ids, 128, &mut model, &mut dflash)?;

            if args.long_ctx > 0 {
                let mut lc_prompt = Vec::with_capacity(args.long_ctx);
                while lc_prompt.len() < args.long_ctx {
                    for &id in &prompt_ids {
                        if lc_prompt.len() < args.long_ctx { lc_prompt.push(id); }
                    }
                }
                model.reset_cache();
                dflash.reset();
                let tl = Instant::now();
                let lc_logits = model.forward_prefill_with_dflash2(&lc_prompt, &mut dflash)?;
                let lc_ms = tl.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[LONG-CTX PREFILL {}] {:.1} ms ({:.1} tok/s)",
                    args.long_ctx,
                    lc_ms,
                    args.long_ctx as f64 / (lc_ms / 1000.0)
                );
                let tv8 = Instant::now();
                let _ = model.forward_batch_verify_greedy(&verify_toks_8, true)?;
                let lv8 = tv8.elapsed().as_secs_f64() * 1000.0;
                model.truncate_cache(args.long_ctx);
                let tv16 = Instant::now();
                let _ = model.forward_batch_verify_greedy(&verify_toks, true)?;
                let lv16 = tv16.elapsed().as_secs_f64() * 1000.0;
                model.truncate_cache(args.long_ctx);
                let td = Instant::now();
                let _ = dflash.inject_and_draft_greedy_with_conf(&model, args.long_ctx, 0, greedy[0], args.long_ctx)?;
                let ld = td.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "[LONG-CTX @ {}] VERIFY B=8: {lv8:.2} ms | VERIFY B=16: {lv16:.2} ms | DFLASH draft: {ld:.2} ms",
                    args.long_ctx
                );

                // 32-token DFlash-2 acceptance check at long_ctx (T=0.0 & T=0.6) to rule out ring_mask/split-K bugs!
                let (lc_tok0, _) = argmax(&lc_logits);
                let run_lc_dflash = |label: &str, temp: f32, model: &mut GlimmerMetalModel, dflash: &mut gallop_engine::GlimmerDflash2Model| -> Result<()> {
                    model.truncate_cache(args.long_ctx);
                    dflash.truncate(args.long_ctx);
                    let mut out_toks = vec![lc_tok0];
                    let mut next_tok = lc_tok0;
                    let mut rng = 0x1234_5678_9ABC_DEF0u64;
                    let mut steps = 0usize;
                    let mut acc_tot = 0usize;
                    let mut draft_tot = 0usize;
                    let mut d_ms = 0.0f64;
                    let mut v_ms = 0.0f64;
                    let mut pend: Option<(usize, usize)> = None;
                    let mut ema8 = (lv8 as f32) + (ld as f32);
                    let mut ema16 = (lv16 as f32) + (ld as f32);
                    let t0 = Instant::now();
                    while out_toks.len() < 32 {
                        let sp = model.seq_pos();
                        let (ip, in_n) = pend.take().unwrap_or((sp, 0));
                        let td = Instant::now();
                        if temp <= 1e-5 {
                            let (all_d, probs) = dflash.inject_and_draft_greedy_with_conf(model, ip, in_n, next_tok, sp)?;
                            d_ms += td.elapsed().as_secs_f64() * 1000.0;
                            let vlen = gallop_engine::glimmer_dflash2::choose_dflash2_verify_len(&probs, ema8, ema16).min(all_d.len());
                            let mut vin = Vec::with_capacity(1 + vlen);
                            vin.push(next_tok);
                            vin.extend_from_slice(&all_d[..vlen]);
                            let tv = Instant::now();
                            let tgt = model.forward_batch_verify_greedy(&vin, true)?;
                            v_ms += tv.elapsed().as_secs_f64() * 1000.0;
                            let mut acc = 0usize;
                            while acc < vlen && tgt[acc] == all_d[acc] { acc += 1; }
                            let bonus = tgt[acc];
                            let cyc = (td.elapsed() + tv.elapsed()).as_secs_f32() * 1000.0;
                            if vlen <= 7 { ema8 = ema8 * 0.8 + cyc * 0.2; } else { ema16 = ema16 * 0.8 + cyc * 0.2; }
                            model.truncate_cache(sp + acc + 1);
                            pend = Some((sp, acc + 1));
                            steps += 1; draft_tot += vlen; acc_tot += acc;
                            for &d in &all_d[..acc] { if out_toks.len() < 32 { out_toks.push(d); } }
                            if out_toks.len() < 32 { out_toks.push(bonus); }
                            next_tok = bonus;
                        } else {
                            let sd = dflash.inject_and_draft_sampled(model, ip, in_n, next_tok, sp, temp, &mut rng)?;
                            d_ms += td.elapsed().as_secs_f64() * 1000.0;
                            let sq: Vec<f32> = sd.tokens.iter().enumerate().map(|(i, &tk)| {
                                sd.cand_ids[i].iter().zip(sd.q_probs[i].iter()).find(|&(&cid, _)| cid == tk).map(|(_, &qp)| qp).unwrap_or(0.0)
                            }).collect();
                            let vlen = gallop_engine::glimmer_dflash2::choose_dflash2_verify_len(&sq, ema8, ema16).min(sd.tokens.len());
                            let mut vin = Vec::with_capacity(1 + vlen);
                            vin.push(next_tok);
                            vin.extend_from_slice(&sd.tokens[..vlen]);
                            let tv = Instant::now();
                            let (acc, bonus) = model.forward_batch_verify_sampled_gpu(&vin, true, temp, &sd.cand_ids[..vlen], &sd.q_probs[..vlen], &mut rng)?;
                            v_ms += tv.elapsed().as_secs_f64() * 1000.0;
                            let cyc = (td.elapsed() + tv.elapsed()).as_secs_f32() * 1000.0;
                            if vlen <= 7 { ema8 = ema8 * 0.8 + cyc * 0.2; } else { ema16 = ema16 * 0.8 + cyc * 0.2; }
                            model.truncate_cache(sp + acc + 1);
                            pend = Some((sp, acc + 1));
                            steps += 1; draft_tot += vlen; acc_tot += acc;
                            for &d in &sd.tokens[..acc] { if out_toks.len() < 32 { out_toks.push(d); } }
                            if out_toks.len() < 32 { out_toks.push(bonus); }
                            next_tok = bonus;
                        }
                    }
                    let n = out_toks.len().saturating_sub(1).max(1);
                    let tps = n as f64 / t0.elapsed().as_secs_f64();
                    println!(
                        "[LONG-CTX DFLASH-2 @ {} {label}] {tps:.2} tok/s | steps={steps} | mean_acc={:.2} ({:.1}%) | draft={:.1}ms verify={:.1}ms",
                        args.long_ctx,
                        acc_tot as f64 / steps.max(1) as f64,
                        100.0 * acc_tot as f64 / draft_tot.max(1) as f64,
                        d_ms / steps.max(1) as f64,
                        v_ms / steps.max(1) as f64,
                    );
                    Ok(())
                };
                run_lc_dflash("T=0.0", 0.0, &mut model, &mut dflash)?;
                run_lc_dflash("T=0.6", 0.6, &mut model, &mut dflash)?;
            }
        }
        let _ = (logits_df, out_mult, softcap);
    }

    Ok(())
}
