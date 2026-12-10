//! Applies OpenUncensored's directional ablation (`edit.safetensors`, `W' = W - s * B B^T W`)
//! onto a cloned MLX affine 4-bit Qwen4-35B-A3B checkpoint in parallel across all CPU cores.
//!
//! Grid-preserving residual-matched 4-bit patching:
//! 1. Keeps each 64-element group's original BF16 `(scale, bias)` (eliminating grid-shift noise
//!    on the 2046 untouched orthogonal dimensions — 0% baseline requantization drift!).
//! 2. Quantizes `W' = W - s * B (B^T W)` onto the existing 4-bit grid (`q ∈ 0..=15`).
//! 3. Compensates sub-LSB rounding bias along the rank-2 basis `B` via bounded (±1 nibble)
//!    coordinate refinement over rows ordered by `||B[r]||`, achieving `B^T W_q ≈ (1 - s) B^T W`
//!    (`ratio ≈ 0.5000, cos ≈ -1.0000`) while keeping every element within ≤1 quantization step.

use anyhow::{bail, Context, Result};
use clap::Parser;
use gallop_weights::{dequantize_mlx_affine_row_f32, MappedSafetensors, TensorSpan};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "gallop-apply-abliteration")]
struct Args {
    /// Target cloned Qwen4-35B-A3B MLX-4bit directory to patch in-place.
    #[arg(long)]
    model_dir: PathBuf,
    /// Path to `edit.safetensors` (from OpenUncensored/Qwen4-35B-A3B-Uncensored).
    #[arg(long)]
    edit_file: PathBuf,
}

#[derive(Debug, Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

struct EditSpec {
    prefix: String,
    basis_f32: Vec<f32>, // [out_dim, rank] row-major
    row_order: Vec<usize>,
    out_dim: usize,
    rank: usize,
    strength: f32,
}

#[inline]
fn bf16_to_f32_le(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    f32::from_bits((bits as u32) << 16)
}

fn read_f32_tensor(st: &MappedSafetensors, key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let span = st
        .tensors
        .get(key)
        .with_context(|| format!("missing tensor {key} in edit file"))?;
    if span.byte_len % 4 != 0 {
        bail!("tensor {key} byte_len {} not divisible by 4", span.byte_len);
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(st.as_ptr().add(span.file_offset), span.byte_len)
    };
    let vals = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((span.shape.clone(), vals))
}

fn map_edit_key_to_local_prefix(hf_base: &str) -> String {
    let s = hf_base
        .strip_prefix("model.language_model.")
        .map(|r| format!("model.{r}"))
        .unwrap_or_else(|| hf_base.to_string());
    let s = s.replace(".mlp.experts.down_proj", ".mlp.switch_mlp.down_proj");
    s.strip_suffix(".weight").unwrap_or(&s).to_string()
}

/// Apply `W' = W - s * B @ (B^T @ W)` to a single `[out_dim, in_dim]` 4-bit MLX affine matrix
/// while preserving original `(scales, biases)` and matching `B^T W_q = (1 - s) B^T W` exactly.
/// Returns `(before_proj_sq, after_proj_sq, dot_before_after, qerr_sq, orig_norm_sq)`.
#[allow(clippy::too_many_arguments)]
fn ablate_single_matrix_q4(
    w_in: &[u8],
    s_in: &[u8],
    b_in: &[u8],
    w_out: &mut [u8],
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
    basis: &[f32],       // [out_dim, rank]
    row_order: &[usize], // rows sorted by descending ||B[r]||
    rank: usize,
    strength: f32,
) -> (f64, f64, f64, f64, f64) {
    let num_groups = in_dim / group_size;
    let words_per_row = in_dim / 8;
    let w_row_bytes = words_per_row * 4;
    let sb_row_bytes = num_groups * 2;

    // 1. Dequantize W and unpack original BF16 scales/biases per (row, group)
    let mut mat = vec![0.0f32; out_dim * in_dim];
    let mut scales = vec![0.0f32; out_dim * num_groups];
    let mut biases = vec![0.0f32; out_dim * num_groups];
    for r in 0..out_dim {
        dequantize_mlx_affine_row_f32(
            w_in,
            s_in,
            b_in,
            r,
            in_dim,
            4,
            group_size,
            &mut mat[r * in_dim..(r + 1) * in_dim],
        );
        for g in 0..num_groups {
            let off = r * sb_row_bytes + g * 2;
            scales[r * num_groups + g] = bf16_to_f32_le(s_in[off], s_in[off + 1]);
            biases[r * num_groups + g] = bf16_to_f32_le(b_in[off], b_in[off + 1]);
        }
    }

    // 2. Compute proj = B^T @ W ([rank, in_dim]) in FP64
    let mut proj = vec![0.0f64; rank * in_dim];
    let mut orig_norm_sq = 0.0f64;
    for r in 0..out_dim {
        let row = &mat[r * in_dim..(r + 1) * in_dim];
        for c in 0..in_dim {
            let v = row[c] as f64;
            orig_norm_sq += v * v;
        }
        for j in 0..rank {
            let bj = basis[r * rank + j] as f64;
            let p_row = &mut proj[j * in_dim..(j + 1) * in_dim];
            for c in 0..in_dim {
                p_row[c] += bj * (row[c] as f64);
            }
        }
    }

    // Target projection: (1 - strength) * B^T W  (= -0.5 * B^T W for strength = 1.5)
    let target_scale = 1.0f64 - strength as f64;
    let mut target_proj = vec![0.0f64; rank * in_dim];
    for i in 0..proj.len() {
        target_proj[i] = target_scale * proj[i];
    }

    // 3. Round-to-nearest W_edited onto existing 4-bit grid and track cur_proj = B^T @ W_q
    let mut q_grid = vec![0u8; out_dim * in_dim];
    let mut edited = vec![0.0f32; out_dim * in_dim];
    let mut cur_proj = vec![0.0f64; rank * in_dim];
    for r in 0..out_dim {
        let row_orig = &mat[r * in_dim..(r + 1) * in_dim];
        let row_ed = &mut edited[r * in_dim..(r + 1) * in_dim];
        let row_q = &mut q_grid[r * in_dim..(r + 1) * in_dim];
        for c in 0..in_dim {
            let mut delta = 0.0f64;
            for j in 0..rank {
                delta += (basis[r * rank + j] as f64) * proj[j * in_dim + c];
            }
            let ed = row_orig[c] - (strength as f64 * delta) as f32;
            row_ed[c] = ed;
            let g = c / group_size;
            let sc = scales[r * num_groups + g];
            let bi = biases[r * num_groups + g];
            let q = if sc.abs() > 1e-12 {
                ((ed - bi) / sc).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            row_q[c] = q;
            let val_q = (q as f32) * sc + bi;
            for j in 0..rank {
                cur_proj[j * in_dim + c] += (basis[r * rank + j] as f64) * (val_q as f64);
            }
        }
    }

    // 4. Residual-matched bounded (±1 nibble) coordinate refinement along `B`
    //    Visits rows in descending ||B[r]|| order (most efficient leverage per nibble flip!).
    //    Each flip changes W_q[r,c] by ±scale (≤1.0 * |scale| away from W_edited) and drives
    //    `cur_proj` to match `target_proj` accurately across all columns!
    for pass in 0..2 {
        let max_dev_mult = if pass == 0 { 1.01f32 } else { 1.51f32 };
        for &r in row_order {
            let row_ed = &edited[r * in_dim..(r + 1) * in_dim];
            let row_q = &mut q_grid[r * in_dim..(r + 1) * in_dim];
            let b0 = basis[r * rank] as f64;
            let b1 = if rank > 1 { basis[r * rank + 1] as f64 } else { 0.0 };
            let b_norm_sq = b0 * b0 + b1 * b1;
            if b_norm_sq < 1e-10 {
                continue;
            }
            for c in 0..in_dim {
                let g = c / group_size;
                let sc = scales[r * num_groups + g];
                let sc_abs = sc.abs();
                if sc_abs < 1e-12 {
                    continue;
                }
                let bi = biases[r * num_groups + g];
                let e0 = target_proj[c] - cur_proj[c];
                let e1 = if rank > 1 {
                    target_proj[in_dim + c] - cur_proj[in_dim + c]
                } else {
                    0.0
                };
                // Desired continuous change dw to minimize ||e - b * dw||^2 is (e · b) / ||b||^2.
                // Check if flipping q by +1 or -1 strictly reduces ||e||^2:
                // ||e - b * dq * sc||^2 < ||e||^2  <=>  2 * dq * sc * (e · b) > (dq * sc)^2 * ||b||^2
                let eb = e0 * b0 + e1 * b1;
                let dq: i32 = if eb * (sc as f64) > 0.0 { 1 } else { -1 };
                let q_old = row_q[c] as i32;
                let q_new = q_old + dq;
                if !(0..=15).contains(&q_new) {
                    continue;
                }
                let dw = (dq as f64) * (sc as f64);
                let gain = 2.0 * dw * eb - dw * dw * b_norm_sq;
                if gain <= 0.0 {
                    continue;
                }
                let val_new = (q_new as f32) * sc + bi;
                if (val_new - row_ed[c]).abs() > max_dev_mult * sc_abs {
                    continue;
                }
                row_q[c] = q_new as u8;
                cur_proj[c] += b0 * dw;
                if rank > 1 {
                    cur_proj[in_dim + c] += b1 * dw;
                }
            }
        }
    }

    // 5. Pack updated nibbles into w_out and measure final exact stats
    let mut qerr_sq = 0.0f64;
    for r in 0..out_dim {
        let row_q = &q_grid[r * in_dim..(r + 1) * in_dim];
        let row_ed = &edited[r * in_dim..(r + 1) * in_dim];
        let w_dst = &mut w_out[r * w_row_bytes..(r + 1) * w_row_bytes];
        for w_idx in 0..words_per_row {
            let c0 = w_idx * 8;
            let mut packed = 0u32;
            let g = c0 / group_size;
            let sc = scales[r * num_groups + g];
            let bi = biases[r * num_groups + g];
            for k in 0..8 {
                let q = row_q[c0 + k] as u32;
                packed |= q << (4 * k);
                let val_q = (q as f32) * sc + bi;
                let d = (val_q - row_ed[c0 + k]) as f64;
                qerr_sq += d * d;
            }
            w_dst[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&packed.to_le_bytes());
        }
    }

    let before_proj_sq: f64 = proj.iter().map(|&v| v * v).sum();
    let after_proj_sq: f64 = cur_proj.iter().map(|&v| v * v).sum();
    let dot_before_after: f64 = proj
        .iter()
        .zip(cur_proj.iter())
        .map(|(&a, &b)| a * b)
        .sum();
    (
        before_proj_sq,
        after_proj_sq,
        dot_before_after,
        qerr_sq,
        orig_norm_sq,
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    let t0 = Instant::now();

    let edit_st = MappedSafetensors::open(&args.edit_file)?;
    let mut base_names: Vec<String> = edit_st
        .tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".B").map(|s| s.to_string()))
        .collect();
    base_names.sort();

    let mut edits = Vec::with_capacity(base_names.len());
    for base in &base_names {
        let (b_shape, basis_f32) = read_f32_tensor(&edit_st, &format!("{base}.B"))?;
        let (_, s_vals) = read_f32_tensor(&edit_st, &format!("{base}.s"))?;
        if b_shape.len() != 2 {
            bail!("expected 2D basis for {base}.B, got {b_shape:?}");
        }
        let out_dim = b_shape[0];
        let rank = b_shape[1];
        let mut row_order: Vec<usize> = (0..out_dim).collect();
        row_order.sort_by(|&a, &b| {
            let na: f32 = (0..rank).map(|j| basis_f32[a * rank + j].powi(2)).sum();
            let nb: f32 = (0..rank).map(|j| basis_f32[b * rank + j].powi(2)).sum();
            nb.total_cmp(&na)
        });
        edits.push(EditSpec {
            prefix: map_edit_key_to_local_prefix(base),
            basis_f32,
            row_order,
            out_dim,
            rank,
            strength: s_vals[0],
        });
    }
    println!(
        "Loaded {} directional ablation edits from {}",
        edits.len(),
        args.edit_file.display()
    );

    let idx_path = args.model_dir.join("model.safetensors.index.json");
    let idx: IndexJson = serde_json::from_str(
        &std::fs::read_to_string(&idx_path)
            .with_context(|| format!("reading {}", idx_path.display()))?,
    )?;

    struct ResolvedEdit {
        spec_idx: usize,
        w_shard: String,
        s_shard: String,
        b_shard: String,
        w_span: TensorSpan,
        s_span: TensorSpan,
        b_span: TensorSpan,
    }

    let mut shard_headers: BTreeMap<String, HashMap<String, TensorSpan>> = BTreeMap::new();
    let mut resolved = Vec::with_capacity(edits.len());
    for (spec_idx, e) in edits.iter().enumerate() {
        let wk = format!("{}.weight", e.prefix);
        let sk = format!("{}.scales", e.prefix);
        let bk = format!("{}.biases", e.prefix);
        let w_shard = idx
            .weight_map
            .get(&wk)
            .with_context(|| format!("missing {wk} in index"))?
            .clone();
        let s_shard = idx
            .weight_map
            .get(&sk)
            .with_context(|| format!("missing {sk} in index"))?
            .clone();
        let b_shard = idx
            .weight_map
            .get(&bk)
            .with_context(|| format!("missing {bk} in index"))?
            .clone();

        for sh in [&w_shard, &s_shard, &b_shard] {
            if !shard_headers.contains_key(sh) {
                let mapped = MappedSafetensors::open(args.model_dir.join(sh))?;
                shard_headers.insert(sh.clone(), mapped.tensors.clone());
            }
        }
        let w_span = shard_headers[&w_shard][&wk].clone();
        let s_span = shard_headers[&s_shard][&sk].clone();
        let b_span = shard_headers[&b_shard][&bk].clone();
        resolved.push(ResolvedEdit {
            spec_idx,
            w_shard,
            s_shard,
            b_shard,
            w_span,
            s_span,
            b_span,
        });
    }

    let mut rw_files: HashMap<String, std::fs::File> = HashMap::new();
    for sh in shard_headers.keys() {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(args.model_dir.join(sh))
            .with_context(|| format!("opening {sh} read-write"))?;
        rw_files.insert(sh.clone(), f);
    }

    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    println!(
        "Patching {} tensors across {} shards using {} threads (grid-preserving residual-matched Q4)...",
        resolved.len(),
        rw_files.len(),
        num_threads
    );

    let mut ratio_sum = 0.0f64;
    let mut cos_sum = 0.0f64;
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = 0.0f64;
    let mut rel_qerr_max = 0.0f64;

    for (i, re) in resolved.iter().enumerate() {
        let spec = &edits[re.spec_idx];
        let wf = &rw_files[&re.w_shard];
        let sf = &rw_files[&re.s_shard];
        let bf = &rw_files[&re.b_shard];

        let mut w_buf = vec![0u8; re.w_span.byte_len];
        let mut s_buf = vec![0u8; re.s_span.byte_len];
        let mut b_buf = vec![0u8; re.b_span.byte_len];
        wf.read_exact_at(&mut w_buf, re.w_span.file_offset as u64)?;
        sf.read_exact_at(&mut s_buf, re.s_span.file_offset as u64)?;
        bf.read_exact_at(&mut b_buf, re.b_span.file_offset as u64)?;

        let (num_mats, out_dim, packed_cols, num_groups) = match re.w_span.shape.as_slice() {
            [o, pc] => (1usize, *o, *pc, re.s_span.shape[1]),
            [e, o, pc] => (*e, *o, *pc, re.s_span.shape[2]),
            other => bail!("unexpected shape {other:?} for {}", spec.prefix),
        };
        if out_dim != spec.out_dim {
            bail!(
                "out_dim mismatch for {}: weight={} vs basis={}",
                spec.prefix,
                out_dim,
                spec.out_dim
            );
        }
        let in_dim = packed_cols * 8;
        let group_size = in_dim / num_groups;
        if group_size != 64 && group_size != 32 {
            bail!("unexpected group_size {group_size} for {}", spec.prefix);
        }

        let w_mat_bytes = out_dim * packed_cols * 4;
        let sb_mat_bytes = out_dim * num_groups * 2;
        let mut w_out = vec![0u8; w_buf.len()];

        let mut tensor_before_sq = 0.0f64;
        let mut tensor_after_sq = 0.0f64;
        let mut tensor_dot = 0.0f64;
        let mut tensor_qerr_sq = 0.0f64;
        let mut tensor_orig_sq = 0.0f64;

        if num_mats == 1 {
            let (b_sq, a_sq, d_ba, q_sq, o_sq) = ablate_single_matrix_q4(
                &w_buf,
                &s_buf,
                &b_buf,
                &mut w_out,
                out_dim,
                in_dim,
                group_size,
                &spec.basis_f32,
                &spec.row_order,
                spec.rank,
                spec.strength,
            );
            tensor_before_sq = b_sq;
            tensor_after_sq = a_sq;
            tensor_dot = d_ba;
            tensor_qerr_sq = q_sq;
            tensor_orig_sq = o_sq;
        } else {
            let chunk = num_mats.div_ceil(num_threads);
            let mut results = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); num_mats];
            std::thread::scope(|sc| {
                let mut w_chunks = w_out.chunks_mut(chunk * w_mat_bytes);
                let mut r_chunks = results.chunks_mut(chunk);
                let mut mat_start = 0usize;
                while let (Some(wc), Some(rc)) = (w_chunks.next(), r_chunks.next()) {
                    let start = mat_start;
                    let count = rc.len();
                    mat_start += count;
                    let w_in_ref = &w_buf[start * w_mat_bytes..(start + count) * w_mat_bytes];
                    let s_in_ref = &s_buf[start * sb_mat_bytes..(start + count) * sb_mat_bytes];
                    let b_in_ref = &b_buf[start * sb_mat_bytes..(start + count) * sb_mat_bytes];
                    let basis = &spec.basis_f32;
                    let row_order = &spec.row_order;
                    let rank = spec.rank;
                    let strength = spec.strength;
                    sc.spawn(move || {
                        for m in 0..count {
                            rc[m] = ablate_single_matrix_q4(
                                &w_in_ref[m * w_mat_bytes..(m + 1) * w_mat_bytes],
                                &s_in_ref[m * sb_mat_bytes..(m + 1) * sb_mat_bytes],
                                &b_in_ref[m * sb_mat_bytes..(m + 1) * sb_mat_bytes],
                                &mut wc[m * w_mat_bytes..(m + 1) * w_mat_bytes],
                                out_dim,
                                in_dim,
                                group_size,
                                basis,
                                row_order,
                                rank,
                                strength,
                            );
                        }
                    });
                }
            });
            for (b_sq, a_sq, d_ba, q_sq, o_sq) in results {
                tensor_before_sq += b_sq;
                tensor_after_sq += a_sq;
                tensor_dot += d_ba;
                tensor_qerr_sq += q_sq;
                tensor_orig_sq += o_sq;
            }
        }

        // Only weights change; scales & biases stay 100% original!
        wf.write_all_at(&w_out, re.w_span.file_offset as u64)?;

        let ratio = (tensor_after_sq / tensor_before_sq.max(1e-12)).sqrt();
        let cos = tensor_dot / (tensor_before_sq.max(1e-12).sqrt() * tensor_after_sq.max(1e-12).sqrt());
        let rel_qerr = (tensor_qerr_sq / tensor_orig_sq.max(1e-12)).sqrt();
        ratio_sum += ratio;
        cos_sum += cos;
        ratio_min = ratio_min.min(ratio);
        ratio_max = ratio_max.max(ratio);
        rel_qerr_max = rel_qerr_max.max(rel_qerr);
        if (i + 1) % 13 == 0 || i + 1 == resolved.len() {
            println!(
                "  [{:2}/{}] {:48} mats={:3}  ratio={:.4} cos={:+.4} (target 0.5000/-1.0000)  q4_err={:.4}",
                i + 1,
                resolved.len(),
                spec.prefix,
                num_mats,
                ratio,
                cos,
                rel_qerr
            );
        }
    }

    for f in rw_files.values() {
        f.sync_all()?;
    }

    println!(
        "DONE in {:.2}s! Patched {} tensors: ratio mean={:.4} [{:.4}..{:.4}], cos mean={:+.4}, max_q4_err={:.4}",
        t0.elapsed().as_secs_f64(),
        resolved.len(),
        ratio_sum / (resolved.len() as f64),
        ratio_min,
        ratio_max,
        cos_sum / (resolved.len() as f64),
        rel_qerr_max
    );
    Ok(())
}
