//! Muse Glimmer 1.5 30B INT4 text-only benchmark harness (M2 Max 64 GB target).
//!
//! Usage:
//!   gallop-glimmer-bench ~/.gallop/models/Muse-Glimmer-1.5-30B-INT4
//!   gallop-glimmer-bench --profile --max-tokens 64 <model-dir>
//!
//! External baseline (same machine): Meta `muse-inference` Metal INT4 text server.

use anyhow::Result;
use clap::Parser;
use gallop_engine::{GlimmerMetalModel, LogitsMode};
use gallop_metal::MetalContext;
use gallop_weights::GlimmerModelFiles;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "gallop-glimmer-bench")]
struct Args {
    #[arg(default_value = "~/.gallop/models/Muse-Glimmer-1.5-30B-INT4")]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 131_072)]
    max_context: usize,
    #[arg(long, default_value_t = 32)]
    max_tokens: usize,
    #[arg(long)]
    profile: bool,
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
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
    println!("========================================================================");
    println!(
        " Gallop Glimmer 1.5 INT4 bench — {} (text-only shards)",
        ctx.device_name
    );
    println!(" GPU weights mmap: {:.1} GiB | Max ctx: {}K",
        files.gpu_weights_mib() as f32 / 1024.0,
        args.max_context / 1024);
    println!("========================================================================");

    let t0 = Instant::now();
    let mut model = GlimmerMetalModel::load(ctx.clone(), files, args.max_context)?;
    println!("Model load: {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);

    let parity_prompt: Vec<u32> = vec![
        200_000, 42, 17, 99, 200_001, 200_004, 100, 200, 5,
    ];
    let t_prefill = Instant::now();
    let logits = model.forward(&parity_prompt, LogitsMode::LastTokenOnly)?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let tok0 = argmax(&logits);
    let mut greedy = vec![tok0];
    let decode_start = Instant::now();
    for _ in 1..args.max_tokens.min(8) {
        let l = model.forward(&[*greedy.last().unwrap()], LogitsMode::LastTokenOnly)?;
        greedy.push(argmax(&l));
    }
    let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
  let decode_n = greedy.len().saturating_sub(1).max(1);
    let decode_tps = decode_n as f64 / (decode_ms / 1000.0);

    println!(
        "[PARITY] prefill {} tok in {:.1} ms ({:.1} tok/s) | greedy_{}={:?}",
        parity_prompt.len(),
        prefill_ms,
        parity_prompt.len() as f64 / (prefill_ms / 1000.0),
        greedy.len(),
        greedy
    );
    println!(
        "[DECODE] {:.2} tok/s over {} steps ({:.1} ms/tok)",
        decode_tps,
        decode_n,
        decode_ms / decode_n as f64
    );
    if args.profile {
        println!("[NOTE] Stage profiler: enable on M2 Max with real INT4 weights; compare to muse-inference metal-int4-text.");
    }
    Ok(())
}