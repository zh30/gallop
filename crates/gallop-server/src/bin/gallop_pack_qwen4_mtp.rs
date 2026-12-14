//! Quantizes and packs official `Qwen/Qwen4-35B-A3B` BF16 MTP weights (`1207` update)
//! into a single 16-byte-aligned MLX 4-bit affine (`group_size=64`) `mtp.safetensors`
//! ready for zero-copy Metal 4 execution in Gallop.
//!
//! Transformations applied (100% mathematically aligned with Gallop's Qwen4 Metal kernels):
//! 1. Folds `+1.0` into all 9 GemmaRMSNorm BF16 tensors (`mtp_norms_folded = "true"`).
//! 2. Fuses `block_inject_weight [4, 8192]` onto `input_mix_weight_down [256, 8192]` -> `[260, 8192]`
//!    for `attn_hyper_connection` and `mlp_hyper_connection` (matches `qwen4_hc_down_act_q4`).
//! 3. Splits `mlp.experts.gate_up_proj [256, 1024, 2048]` -> `mlp.switch_mlp.gate_proj [256, 512, 2048]`
//!    and `mlp.switch_mlp.up_proj [256, 512, 2048]`, and renames `mlp.experts.down_proj` ->
//!    `mlp.switch_mlp.down_proj`.
//! 4. Keeps `mtp.layers.0.mlp.gate.weight` and all 9 norm weights in BF16; quantizes all linear & MoE
//!    weights to exact MLX 4-bit affine (`group_size=64`) with BF16 scales/biases.
//! 5. 16-byte aligns every tensor offset inside `mtp.safetensors` so `w_byte_rem == 0` for peak bandwidth!

use anyhow::{Context, Result};
use clap::Parser;
use gallop_weights::qwen4::quantize_mlx_affine_row_q4_f32;
use half::bf16;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const GROUP_SIZE: usize = 64;

#[derive(Debug, Parser)]
#[command(name = "gallop-pack-qwen4-mtp")]
struct Cli {
    /// Directory containing `manifest.json` and raw BF16 `.bin` tensors downloaded from `Qwen/Qwen4-35B-A3B`
    #[arg(long)]
    raw_dir: PathBuf,

    /// Output path(s) for packed `mtp.safetensors` (can be specified multiple times)
    #[arg(long, required = true)]
    output: Vec<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    revision: String,
    source: String,
    tensors: BTreeMap<String, RawTensorEntry>,
}

#[derive(Debug, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    file: String,
    bytes: usize,
}

struct PackedTensor {
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn read_bf16_as_f32(raw_dir: &Path, entry: &RawTensorEntry) -> Result<Vec<f32>> {
    anyhow::ensure!(entry.dtype == "BF16", "expected BF16, got {}", entry.dtype);
    let path = raw_dir.join(&entry.file);
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    anyhow::ensure!(
        bytes.len() == entry.bytes,
        "byte size mismatch for {}: {} != {}",
        entry.file,
        bytes.len(),
        entry.bytes
    );
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        let bits = u16::from_le_bytes([ch[0], ch[1]]);
        out.push(bf16::from_bits(bits).to_f32());
    }
    Ok(out)
}

fn read_raw_bytes(raw_dir: &Path, entry: &RawTensorEntry) -> Result<Vec<u8>> {
    let path = raw_dir.join(&entry.file);
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    anyhow::ensure!(bytes.len() == entry.bytes);
    Ok(bytes)
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

/// Quantize a `[..., rows, cols]` matrix (flattened as `num_rows` rows of `cols` f32s)
/// into `(weight_u32_bytes, scales_bf16_bytes, biases_bf16_bytes)` using parallel threads!
fn quantize_matrix_q4_parallel(
    data: &[f32],
    num_rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(data.len(), num_rows * cols);
    assert_eq!(cols % GROUP_SIZE, 0);
    let row_w_bytes = (cols / 8) * 4;
    let row_sb_bytes = (cols / GROUP_SIZE) * 2;
    let mut w_all = vec![0u8; num_rows * row_w_bytes];
    let mut s_all = vec![0u8; num_rows * row_sb_bytes];
    let mut b_all = vec![0u8; num_rows * row_sb_bytes];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(12)
        .min(num_rows.max(1));
    let rows_per = num_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut w_rem = w_all.as_mut_slice();
        let mut s_rem = s_all.as_mut_slice();
        let mut b_rem = b_all.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * rows_per;
            if r0 >= num_rows {
                break;
            }
            let r_cnt = (num_rows - r0).min(rows_per);
            let (w_chunk, w_next) = w_rem.split_at_mut(r_cnt * row_w_bytes);
            let (s_chunk, s_next) = s_rem.split_at_mut(r_cnt * row_sb_bytes);
            let (b_chunk, b_next) = b_rem.split_at_mut(r_cnt * row_sb_bytes);
            w_rem = w_next;
            s_rem = s_next;
            b_rem = b_next;
            let src_chunk = &data[r0 * cols..(r0 + r_cnt) * cols];
            scope.spawn(move || {
                for r in 0..r_cnt {
                    quantize_mlx_affine_row_q4_f32(
                        &src_chunk[r * cols..(r + 1) * cols],
                        GROUP_SIZE,
                        &mut w_chunk[r * row_w_bytes..(r + 1) * row_w_bytes],
                        &mut s_chunk[r * row_sb_bytes..(r + 1) * row_sb_bytes],
                        &mut b_chunk[r * row_sb_bytes..(r + 1) * row_sb_bytes],
                    );
                }
            });
        }
    });

    (w_all, s_all, b_all)
}

fn insert_q4_2d(
    out: &mut BTreeMap<String, PackedTensor>,
    prefix: &str,
    data: &[f32],
    rows: usize,
    cols: usize,
) {
    let (w, s, b) = quantize_matrix_q4_parallel(data, rows, cols);
    out.insert(
        format!("{prefix}.weight"),
        PackedTensor {
            dtype: "U32".into(),
            shape: vec![rows, cols / 8],
            data: w,
        },
    );
    out.insert(
        format!("{prefix}.scales"),
        PackedTensor {
            dtype: "BF16".into(),
            shape: vec![rows, cols / GROUP_SIZE],
            data: s,
        },
    );
    out.insert(
        format!("{prefix}.biases"),
        PackedTensor {
            dtype: "BF16".into(),
            shape: vec![rows, cols / GROUP_SIZE],
            data: b,
        },
    );
}

fn insert_q4_3d(
    out: &mut BTreeMap<String, PackedTensor>,
    prefix: &str,
    data: &[f32],
    experts: usize,
    rows: usize,
    cols: usize,
) {
    let (w, s, b) = quantize_matrix_q4_parallel(data, experts * rows, cols);
    out.insert(
        format!("{prefix}.weight"),
        PackedTensor {
            dtype: "U32".into(),
            shape: vec![experts, rows, cols / 8],
            data: w,
        },
    );
    out.insert(
        format!("{prefix}.scales"),
        PackedTensor {
            dtype: "BF16".into(),
            shape: vec![experts, rows, cols / GROUP_SIZE],
            data: s,
        },
    );
    out.insert(
        format!("{prefix}.biases"),
        PackedTensor {
            dtype: "BF16".into(),
            shape: vec![experts, rows, cols / GROUP_SIZE],
            data: b,
        },
    );
}

fn write_aligned_safetensors(
    path: &Path,
    tensors: &BTreeMap<String, PackedTensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    // 16-byte align every tensor's start offset relative to the file start!
    // First build draft header to get exact header length, then pad header JSON with trailing spaces
    // so `(8 + header_len) % 16 == 0`!
    let mut offsets: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut cur = 0usize;
    for (name, t) in tensors {
        cur = (cur + 15) & !15;
        let end = cur + t.data.len();
        offsets.insert(name.clone(), (cur, end));
        cur = end;
    }

    let mut hdr_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    for (k, v) in metadata {
        meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    hdr_map.insert("__metadata__".into(), serde_json::Value::Object(meta_obj));
    for (name, t) in tensors {
        let (s0, s1) = offsets[name];
        let mut obj = serde_json::Map::new();
        obj.insert("dtype".into(), serde_json::Value::String(t.dtype.clone()));
        obj.insert(
            "shape".into(),
            serde_json::Value::Array(t.shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
        );
        obj.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![serde_json::Value::from(s0), serde_json::Value::from(s1)]),
        );
        hdr_map.insert(name.clone(), serde_json::Value::Object(obj));
    }

    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr_map))?;
    while (8 + hdr_bytes.len()) % 16 != 0 {
        hdr_bytes.push(b' ');
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("safetensors.tmp");
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&tmp)?);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_bytes)?;

    let mut written = 0usize;
    let zeros = [0u8; 16];
    for (name, t) in tensors {
        let (s0, _) = offsets[name];
        if s0 > written {
            w.write_all(&zeros[..s0 - written])?;
            written = s0;
        }
        w.write_all(&t.data)?;
        written += t.data.len();
    }
    w.flush()?;
    drop(w);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t0 = Instant::now();
    let manifest: Manifest = serde_json::from_str(
        &fs::read_to_string(cli.raw_dir.join("manifest.json"))
            .context("reading manifest.json")?,
    )?;
    println!(
        "Packing {} official MTP tensors from {} @ {}...",
        manifest.tensors.len(),
        manifest.source,
        manifest.revision
    );

    let mut packed: BTreeMap<String, PackedTensor> = BTreeMap::new();

    // 1. Fold +1.0 into all 9 GemmaRMSNorm BF16 weights
    let norm_keys = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    ];
    for k in norm_keys {
        let entry = manifest
            .tensors
            .get(k)
            .with_context(|| format!("missing norm {k}"))?;
        let mut vals = read_bf16_as_f32(&cli.raw_dir, entry)?;
        let mean_before = vals.iter().sum::<f32>() / vals.len() as f32;
        for v in &mut vals {
            *v += 1.0;
        }
        let mean_after = vals.iter().sum::<f32>() / vals.len() as f32;
        println!("  [NORM +1.0] {k:<55} mean {mean_before:+.4} -> {mean_after:+.4}");
        packed.insert(
            k.to_string(),
            PackedTensor {
                dtype: "BF16".into(),
                shape: entry.shape.clone(),
                data: f32_to_bf16_bytes(&vals),
            },
        );
    }

    // 2. Keep MoE router gate.weight in BF16 (matches mlx-community 4-bit layout)
    {
        let k = "mtp.layers.0.mlp.gate.weight";
        let entry = manifest.tensors.get(k).context("missing mlp.gate.weight")?;
        packed.insert(
            k.to_string(),
            PackedTensor {
                dtype: "BF16".into(),
                shape: entry.shape.clone(),
                data: read_raw_bytes(&cli.raw_dir, entry)?,
            },
        );
    }

    // 3. Fuse `block_inject_weight [4, 8192]` onto `input_mix_weight_down [256, 8192]` -> `[260, 8192]`
    for hc_prefix in [
        "mtp.layers.0.attn_hyper_connection",
        "mtp.layers.0.mlp_hyper_connection",
    ] {
        let dn_k = format!("{hc_prefix}.input_mix_weight_down.weight");
        let bi_k = format!("{hc_prefix}.block_inject_weight.weight");
        let dn_e = manifest.tensors.get(&dn_k).with_context(|| format!("missing {dn_k}"))?;
        let bi_e = manifest.tensors.get(&bi_k).with_context(|| format!("missing {bi_k}"))?;
        let mut fused = read_bf16_as_f32(&cli.raw_dir, dn_e)?;
        let bi_vals = read_bf16_as_f32(&cli.raw_dir, bi_e)?;
        fused.extend_from_slice(&bi_vals);
        let rows = dn_e.shape[0] + bi_e.shape[0];
        let cols = dn_e.shape[1];
        println!("  [HC FUSE+Q4] {hc_prefix}.input_mix_weight_down [{rows}, {cols}]");
        insert_q4_2d(
            &mut packed,
            &format!("{hc_prefix}.input_mix_weight_down"),
            &fused,
            rows,
            cols,
        );
    }

    // 4. Quantize all standalone 2D dense linears to MLX 4-bit affine gs=64
    let linear_prefixes = [
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "mtp.hyper_connection_mixer.input_mix_weight_down",
        "mtp.hyper_connection_mixer.input_mix_weight_up",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.self_attn.k_proj",
        "mtp.layers.0.self_attn.v_proj",
        "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.self_attn.indexer.index_qk_proj",
        "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.mlp.shared_expert.up_proj",
        "mtp.layers.0.mlp.shared_expert.down_proj",
        "mtp.layers.0.mlp.shared_expert_gate",
    ];
    for p in linear_prefixes {
        let k = format!("{p}.weight");
        let entry = manifest.tensors.get(&k).with_context(|| format!("missing {k}"))?;
        let vals = read_bf16_as_f32(&cli.raw_dir, entry)?;
        insert_q4_2d(&mut packed, p, &vals, entry.shape[0], entry.shape[1]);
    }

    // 5. Split `experts.gate_up_proj [256, 1024, 2048]` -> `switch_mlp.{gate_proj, up_proj}` & quantize `down_proj`
    {
        let gu_e = manifest
            .tensors
            .get("mtp.layers.0.mlp.experts.gate_up_proj")
            .context("missing experts.gate_up_proj")?;
        let n_exp = gu_e.shape[0];
        let two_inter = gu_e.shape[1];
        let inter = two_inter / 2;
        let hidden = gu_e.shape[2];
        println!("  [MOE SPLIT+Q4] gate_up_proj [{n_exp}, {two_inter}, {hidden}] -> gate/up [{n_exp}, {inter}, {hidden}]");
        let gu = read_bf16_as_f32(&cli.raw_dir, gu_e)?;
        let mut gate_f32 = Vec::with_capacity(n_exp * inter * hidden);
        let mut up_f32 = Vec::with_capacity(n_exp * inter * hidden);
        for e in 0..n_exp {
            let e_base = e * two_inter * hidden;
            gate_f32.extend_from_slice(&gu[e_base..e_base + inter * hidden]);
            up_f32.extend_from_slice(&gu[e_base + inter * hidden..e_base + two_inter * hidden]);
        }
        insert_q4_3d(
            &mut packed,
            "mtp.layers.0.mlp.switch_mlp.gate_proj",
            &gate_f32,
            n_exp,
            inter,
            hidden,
        );
        insert_q4_3d(
            &mut packed,
            "mtp.layers.0.mlp.switch_mlp.up_proj",
            &up_f32,
            n_exp,
            inter,
            hidden,
        );
    }
    {
        let dn_e = manifest
            .tensors
            .get("mtp.layers.0.mlp.experts.down_proj")
            .context("missing experts.down_proj")?;
        let n_exp = dn_e.shape[0];
        let hidden = dn_e.shape[1];
        let inter = dn_e.shape[2];
        println!("  [MOE Q4] down_proj [{n_exp}, {hidden}, {inter}]");
        let dn = read_bf16_as_f32(&cli.raw_dir, dn_e)?;
        insert_q4_3d(
            &mut packed,
            "mtp.layers.0.mlp.switch_mlp.down_proj",
            &dn,
            n_exp,
            hidden,
            inter,
        );
    }

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "pt".into());
    meta.insert("source".into(), manifest.source);
    meta.insert("source_commit".into(), manifest.revision);
    meta.insert("mtp_norms_folded".into(), "true".into());
    meta.insert("quant_bits".into(), "4".into());
    meta.insert("quant_group_size".into(), GROUP_SIZE.to_string());

    for out_path in &cli.output {
        write_aligned_safetensors(out_path, &packed, &meta)?;
        let sz = fs::metadata(out_path)?.len();
        println!(
            "Wrote {} ({:.2} MiB, {} tensors, 16B-aligned) in {:.2}s",
            out_path.display(),
            sz as f64 / (1024.0 * 1024.0),
            packed.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
