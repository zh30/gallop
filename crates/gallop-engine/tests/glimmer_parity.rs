//! Run with cargo test --release -p gallop-engine --test glimmer_parity -- --ignored --nocapture
use anyhow::Result;
use gallop_engine::{GlimmerMetalModel, LogitsMode};
use gallop_metal::MetalContext;
use gallop_weights::GlimmerModelFiles;
use std::{path::PathBuf, sync::Arc, time::Instant};

#[test]
#[ignore = "requires Glimmer INT4 weights and Metal"]
fn verify_matches_decode() -> Result<()> {
    let dir = std::env::var_os("GLIMMER_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap())
                .join(".gallop/models/Muse-Glimmer-1.5-30B-INT4")
        });
    let files = GlimmerModelFiles::open_text_only(&dir)?;
    let tokenizer = tokenizers::Tokenizer::from_file(&files.tokenizer_path).unwrap();
    let prompt = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Write a concise Rust function to compute Fibonacci numbers iteratively.<|eot|><|start|>assistant";
    let ids = tokenizer.encode(prompt, false).unwrap();
    let mut model = GlimmerMetalModel::load(Arc::new(MetalContext::new()?), files, 8192)?;
    model.exact_verify = true;
    let argmax = |v: &[f32]| {
        assert!(v.iter().all(|x| x.is_finite()));
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    let _ = model.forward_decode_argmax_gpu(42, false)?;
    let mut previous = None;
    for &len in &[ids.len(), 256, 512, 512, 512, 253, 2045] {
        model.reset_cache();
        let input: Vec<_> = ids.get_ids().iter().copied().cycle().take(len).collect();
        let t = Instant::now();
        let logits = model.forward(&input, LogitsMode::LastTokenOnly)?;
        let ms = t.elapsed().as_secs_f64() * 1000.;
        let hash = logits.iter().fold(0u64, |h, x| {
            h.wrapping_mul(31).wrapping_add(x.to_bits() as u64)
        });
        println!(
            "prefill {len} {ms:.2} ms logits={hash:x} top={}",
            argmax(&logits)
        );
        if len == 512 {
            if let Some(ref prev) = previous {
                assert_eq!(&logits, prev, "non-deterministic prefill");
            }
            previous = Some(logits);
            continue;
        }
        if len == 256 {
            continue;
        }
        // The additional prefixes cross the split-K and sliding-window boundaries.
        let (steps, batches): (usize, &[usize]) = if len == ids.len() {
            (32, &[1, 2, 3, 4, 8, 16, 32])
        } else {
            (9, &[9])
        };
        let mut tok = argmax(&logits);
        let mut tokens = vec![];
        let mut reference = vec![];
        for _ in 0..steps {
            tokens.push(tok);
            let row = model.forward_decode_logits_slice(tok, false)?;
            tok = argmax(row);
            reference.push(row.to_vec());
        }
        for &b in batches {
            model.truncate_cache(len);
            let mut position = len;
            let mut ms = 0.;
            for (chunk, expected) in tokens.chunks(b).zip(reference.chunks(b)) {
                let t = Instant::now();
                let logits = model.forward_batch_verify_logits(chunk, true)?;
                ms += t.elapsed().as_secs_f64() * 1000.;
                assert_eq!(logits.len(), expected.len() * expected[0].len());
                for (row, r) in logits.chunks_exact(expected[0].len()).zip(expected) {
                    if let Some(i) = row
                        .iter()
                        .zip(r)
                        .position(|(x, y)| x.to_bits() != y.to_bits())
                    {
                        panic!(
                            "B={b} position={position} logit={i} batch={} decode={}",
                            row[i], r[i]
                        );
                    }
                    position += 1;
                }
            }
            println!(
                "verify B={b} {:.2} ms per block, all logits identical",
                ms / steps.div_ceil(b) as f64
            );
        }
        if len == ids.len() {
            // The default matrix kernels round differently, so only require that they
            // agree with decode on most positions. A broken path agrees on almost none.
            model.exact_verify = false;
            model.truncate_cache(len);
            let mut agree = 0;
            for (chunk, expected) in tokens.chunks(8).zip(reference.chunks(8)) {
                let logits = model.forward_batch_verify_logits(chunk, true)?;
                for (row, r) in logits.chunks_exact(expected[0].len()).zip(expected) {
                    agree += usize::from(argmax(row) == argmax(r));
                }
            }
            println!("fast verify agrees with decode on {agree}/{steps} positions");
            assert!(agree * 4 >= steps * 3, "fast verify agreement {agree}/{steps}");
            model.exact_verify = true;
        }
    }
    Ok(())
}
