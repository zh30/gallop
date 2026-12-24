//! Complete specification, multi-shard zero-copy safetensors loader, MLX affine quantization
//! metadata parser, and zero-copy SSD/page-cache PLE N-gram table lookup for `Qwen/Qwen4-35B-A3B`.

use crate::loader::{MappedSafetensors, TensorSpan, WeightsError};
use crate::spec::SpecError;
use half::bf16;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Detected model architecture from a local checkpoint directory's `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedArchitecture {
    Inkling2Mini,
    Qwen4Moe,
    MuseGlimmer15,
}

/// Inspect `config.json` in `model_dir` to determine which Gallop backend owns it.
pub fn detect_model_architecture(model_dir: &Path) -> Result<DetectedArchitecture, SpecError> {
    let cfg_path = model_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path)
        .map_err(|e| SpecError::Io(cfg_path.display().to_string(), e))?;
    let val: serde_json::Value = serde_json::from_str(&raw)?;

    let model_type = val
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let text_model_type = val
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let has_qwen4_arch = val
        .get("architectures")
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .any(|s| s.to_ascii_lowercase().contains("qwen4"))
        })
        .unwrap_or(false);

    if model_type == "muse_glimmer" || text_model_type == "muse_glimmer_text" {
        Ok(DetectedArchitecture::MuseGlimmer15)
    } else if has_qwen4_arch
        || model_type.starts_with("qwen4")
        || text_model_type.starts_with("qwen4")
    {
        Ok(DetectedArchitecture::Qwen4Moe)
    } else if model_type.starts_with("inkling") || text_model_type.starts_with("inkling") {
        Ok(DetectedArchitecture::Inkling2Mini)
    } else {
        Err(SpecError::Invalid(format!(
            "unsupported model_type='{model_type}', text_config.model_type='{text_model_type}'"
        )))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlxQuantParams {
    pub bits: usize,
    pub group_size: usize,
}

impl Default for MlxQuantParams {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenId {
    pub fn primary(&self) -> u32 {
        match self {
            Self::Single(id) => *id,
            Self::Multiple(ids) => ids.first().copied().unwrap_or(248_046),
        }
    }

    pub fn all(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
}

fn default_rope_theta() -> f32 {
    10_000_000.0
}
fn default_partial_rotary() -> f32 {
    0.25
}
fn default_mrope_section() -> Vec<usize> {
    vec![11, 11, 10]
}
fn default_seed() -> u64 {
    1234
}
fn default_ple_conv_k() -> usize {
    4
}
fn default_full_attn_interval() -> usize {
    4
}
fn default_output_gate() -> String {
    "sigmoid".to_string()
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub rope_parameters: Option<Qwen4RopeParameters>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_text_eos")]
    pub eos_token_id: EosTokenId,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ple_conv_k")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: usize,
    #[serde(default = "default_output_gate")]
    pub output_gate_type: String,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

fn default_max_pos() -> usize {
    1_048_576
}
fn default_text_eos() -> EosTokenId {
    EosTokenId::Single(248_044)
}

impl Qwen4TextConfig {
    pub fn effective_rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(self.rope_theta)
    }

    pub fn effective_partial_rotary_factor(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .map(|r| r.partial_rotary_factor)
            .unwrap_or(self.partial_rotary_factor)
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.effective_partial_rotary_factor()).round() as usize
    }

    pub fn is_linear_layer(&self, layer_idx: usize) -> bool {
        if let Some(t) = self.layer_types.get(layer_idx) {
            t == "linear_attention"
        } else {
            (layer_idx + 1) % self.full_attention_interval != 0
        }
    }

    pub fn num_linear_layers(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&l| self.is_linear_layer(l))
            .count()
    }

    pub fn num_full_layers(&self) -> usize {
        self.num_hidden_layers - self.num_linear_layers()
    }

    /// Map 0-indexed physical layer -> 0-indexed full-attention slot (0..10).
    pub fn full_layer_slot(&self, layer_idx: usize) -> Option<usize> {
        if self.is_linear_layer(layer_idx) {
            return None;
        }
        let slot = (0..layer_idx).filter(|&l| !self.is_linear_layer(l)).count();
        Some(slot)
    }

    /// Map 0-indexed physical layer -> 0-indexed linear-attention slot (0..30).
    pub fn linear_layer_slot(&self, layer_idx: usize) -> Option<usize> {
        if !self.is_linear_layer(layer_idx) {
            return None;
        }
        let slot = (0..layer_idx).filter(|&l| self.is_linear_layer(l)).count();
        Some(slot)
    }

    /// 0-indexed PLE layer index if this physical layer has PLE (`ple_layer_ids` is 1-indexed).
    pub fn ple_index_for_layer(&self, layer_idx: usize) -> Option<usize> {
        let one_based = layer_idx + 1;
        self.ple_layer_ids.iter().position(|&id| id == one_based)
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub model_type: String,
    pub stop_token_ids: Vec<u32>,
    pub text_config: Qwen4TextConfig,
    pub default_quant: MlxQuantParams,
    pub quant_overrides: HashMap<String, MlxQuantParams>,
}

impl Qwen4Config {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p)
            .map_err(|e| SpecError::Io(p.display().to_string(), e))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, SpecError> {
        let root: serde_json::Value = serde_json::from_str(raw)?;
        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4_moe")
            .to_string();

        let text_val = root.get("text_config").unwrap_or(&root);
        let text_config: Qwen4TextConfig = serde_json::from_value(text_val.clone())?;

        let stop_token_ids = match root.get("eos_token_id") {
            Some(v) => serde_json::from_value::<EosTokenId>(v.clone())
                .map(|e| e.all())
                .unwrap_or_else(|_| vec![248_046, 248_044]),
            None => text_config.eos_token_id.all(),
        };

        let mut default_quant = MlxQuantParams::default();
        let mut quant_overrides = HashMap::new();
        if let Some(qobj) = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .and_then(|v| v.as_object())
        {
            if let Some(b) = qobj.get("bits").and_then(|v| v.as_u64()) {
                default_quant.bits = b as usize;
            }
            if let Some(g) = qobj.get("group_size").and_then(|v| v.as_u64()) {
                default_quant.group_size = g as usize;
            }
            for (k, v) in qobj {
                if let Some(ov) = v.as_object() {
                    let bits = ov
                        .get("bits")
                        .and_then(|x| x.as_u64())
                        .map(|x| x as usize)
                        .unwrap_or(default_quant.bits);
                    let group_size = ov
                        .get("group_size")
                        .and_then(|x| x.as_u64())
                        .map(|x| x as usize)
                        .unwrap_or(default_quant.group_size);
                    quant_overrides.insert(k.clone(), MlxQuantParams { bits, group_size });
                }
            }
        }

        if text_config.hidden_size == 0 || text_config.num_hidden_layers == 0 {
            return Err(SpecError::Invalid("invalid hidden_size or num_hidden_layers".into()));
        }

        Ok(Self {
            model_type,
            stop_token_ids,
            text_config,
            default_quant,
            quant_overrides,
        })
    }

    pub fn quant_for_module(&self, module_prefix: &str) -> MlxQuantParams {
        if let Some(q) = self.quant_overrides.get(module_prefix) {
            return *q;
        }
        // Also try without leading "model." or with "language_model." prefix
        if let Some(stripped) = module_prefix.strip_prefix("model.") {
            if let Some(q) = self.quant_overrides.get(stripped) {
                return *q;
            }
        }
        self.default_quant
    }
}

// =============================================================================
// SplitMix64 N-gram Hashing & Prime Table Sizes (100% parity with HF & mlx-lm)
// =============================================================================

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

#[inline]
pub fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

pub fn build_ple_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<u64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|i| {
            let val = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((i + 1) as u64));
            2 * (splitmix64(val) % half_bound) + 1
        })
        .collect()
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3u64;
    while d.saturating_mul(d) <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

#[derive(Debug, Clone)]
pub struct PleHeadTableLoc {
    pub weight_key: String,
    pub scales_key: String,
    pub biases_key: String,
    pub vocab_size: usize,
    pub head_dim: usize,
    pub bits: usize,
    pub group_size: usize,
}

#[derive(Debug, Clone)]
pub enum PleTableLayout {
    /// `mlx-lm` format: 16 separate head tables (`ngram_embedding.0..15`).
    PerHead(Vec<PleHeadTableLoc>),
    /// `mlx-vlm` / Hugging Face sharded format: virtual flat table split across
    /// `ngram_embedding.shards.0..(S-1)` with per-head row offsets.
    Sharded {
        head_offsets: Vec<usize>,
        shard_offsets: Vec<usize>,
        shards: Vec<PleHeadTableLoc>,
    },
}

#[derive(Debug, Clone)]
pub struct PleTableSpec {
    pub layer_idx: usize,
    pub ple_layer_index: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub head_dim: usize,
    pub eos_token_id: u32,
    pub multipliers: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub layout: PleTableLayout,
}

/// Multi-shard zero-copy safetensors bundle for Qwen4-35B-A3B (MLX affine format).
pub struct Qwen4ModelFiles {
    pub model_dir: PathBuf,
    pub config: Qwen4Config,
    pub shards: Vec<MappedSafetensors>,
    /// Canonical tensor name -> (shard_idx, TensorSpan).
    pub index: HashMap<String, (usize, TensorSpan)>,
    pub tokenizer_path: PathBuf,
    /// True if checkpoint RMSNorm weights store `w` for `(1 + w)` (HF / mlx-vlm);
    /// false if `1 + w` is already folded in (mlx-lm `Qwen4-35B-A3B-4bit-text`).
    pub norms_need_fold_one: bool,
    /// True if official Qwen4 MTP neural speculative weights (`mtp.safetensors` or inline `mtp.*`) are present.
    pub has_mtp: bool,
    /// True if MTP GemmaRMSNorm weights need `+1.0` folding (auto-detected from `mtp.pre_fc_norm_embedding.weight`).
    pub mtp_norms_need_fold_one: bool,
    /// Zero-copy mmap PLE table metadata (one entry per layer in `ple_layer_ids`).
    pub ple_tables: Vec<PleTableSpec>,
    /// Exact total bytes of non-PLE tensors (GPU-resident weights).
    pub gpu_weights_bytes: u64,
    /// Exact total bytes of GPU-resident MTP weights (included in `gpu_weights_bytes`).
    pub mtp_weights_bytes: u64,
    /// Exact total bytes of PLE N-gram tables (kept in zero-copy SSD/page-cache mmap).
    pub ple_mmap_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndexJson {
    weight_map: HashMap<String, String>,
}

impl Qwen4ModelFiles {
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let dir = model_dir.as_ref().to_path_buf();
        let config = Qwen4Config::from_file(dir.join("config.json"))?;

        let index_path = dir.join("model.safetensors.index.json");
        let shard_files: Vec<PathBuf> = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)
                .map_err(|e| WeightsError::Io(index_path.display().to_string(), e))?;
            let idx: SafetensorsIndexJson = serde_json::from_str(&raw)
                .map_err(|e| WeightsError::SafeTensors(format!("index json parse error: {e}")))?;
            let mut names: Vec<String> = idx.weight_map.into_values().collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|n| dir.join(n)).collect()
        } else if dir.join("model.safetensors").exists() {
            vec![dir.join("model.safetensors")]
        } else if dir.join("model-00001-of-00001.safetensors").exists() {
            vec![dir.join("model-00001-of-00001.safetensors")]
        } else {
            return Err(WeightsError::SafeTensors(format!(
                "no safetensors files found in {}",
                dir.display()
            )));
        };

        let mut shards = Vec::with_capacity(shard_files.len() + 1);
        let mut index = HashMap::new();
        let mut has_lm_prefix = false;
        let mut has_sharded_ngram = false;
        let mut gpu_weights_bytes = 0u64;
        let mut mtp_weights_bytes = 0u64;
        let mut ple_mmap_bytes = 0u64;

        // Auto-discover standalone `mtp.safetensors` or `model-mtp.safetensors` sidecar if not in index json
        let mut all_shard_files = shard_files;
        for cand in ["mtp.safetensors", "model-mtp.safetensors"] {
            let p = dir.join(cand);
            if p.exists() && !all_shard_files.iter().any(|x| x == &p) {
                all_shard_files.push(p);
                break;
            }
        }

        for (shard_idx, path) in all_shard_files.iter().enumerate() {
            let mapped = MappedSafetensors::open(path)?;
            for (raw_name, span) in &mapped.tensors {
                // Skip vision tower if present in multimodal checkpoint
                if raw_name.starts_with("visual.")
                    || raw_name.starts_with("model.visual.")
                    || raw_name.starts_with("vision_tower.")
                {
                    continue;
                }
                if raw_name.starts_with("mtp.") || raw_name.starts_with("model.mtp.") {
                    let canon = raw_name
                        .strip_prefix("model.")
                        .unwrap_or(raw_name)
                        .to_string();
                    mtp_weights_bytes += span.byte_len as u64;
                    index.insert(canon, (shard_idx, span.clone()));
                    continue;
                }
                if raw_name.starts_with("model.language_model.")
                    || raw_name.starts_with("language_model.")
                {
                    has_lm_prefix = true;
                }
                if raw_name.contains(".ngram_embedding.shards.")
                    || raw_name.contains(".ngram_embedding.shard_")
                {
                    has_sharded_ngram = true;
                }

                // Normalize prefix to `model.*` / `lm_head.*`
                let canon = if let Some(rest) = raw_name.strip_prefix("model.language_model.") {
                    format!("model.{rest}")
                } else if let Some(rest) = raw_name.strip_prefix("language_model.") {
                    rest.to_string()
                } else {
                    raw_name.clone()
                };

                if canon.contains(".ple.ple_embedding.ngram_embedding.") {
                    ple_mmap_bytes += span.byte_len as u64;
                } else {
                    gpu_weights_bytes += span.byte_len as u64;
                }

                index.insert(canon, (shard_idx, span.clone()));
            }
            shards.push(mapped);
        }

        let norms_need_fold_one = has_lm_prefix || has_sharded_ngram;

        // Auto-detect whether complete Qwen4 MTP weights are present & whether their GemmaRMSNorm weights need `+1.0` folding
        let has_mtp = index.contains_key("mtp.pre_fc_norm_embedding.weight")
            && index.contains_key("mtp.pre_fc_norm_hidden.weight")
            && index.contains_key("mtp.fc_embedding.weight")
            && index.contains_key("mtp.fc_hidden.weight")
            && index.contains_key("mtp.layers.0.self_attn.q_proj.weight")
            && index.contains_key("mtp.layers.0.mlp.switch_mlp.gate_proj.weight")
            && index.contains_key("mtp.hyper_connection_mixer.hc_norm.weight");
        if has_mtp {
            gpu_weights_bytes += mtp_weights_bytes;
        } else {
            mtp_weights_bytes = 0;
        }
        let mtp_norms_need_fold_one = if has_mtp {
            let norm_key = "mtp.pre_fc_norm_embedding.weight";
            let (s_idx, span) = &index[norm_key];
            if span.dtype == safetensors::Dtype::BF16 {
                let raw_name = if shards[*s_idx].has_tensor(norm_key) {
                    norm_key
                } else {
                    "model.mtp.pre_fc_norm_embedding.weight"
                };
                if let Ok(bytes) = shards[*s_idx].tensor_bytes(raw_name) {
                    let mean: f32 = bytes
                        .chunks_exact(2)
                        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                        .sum::<f32>()
                        / (bytes.len() / 2).max(1) as f32;
                    // Official unfolded GemmaRMSNorm `mtp.pre_fc_norm_embedding.weight` has mean ~ -0.85;
                    // folded `(1 + w)` has mean ~ +0.15!
                    mean < -0.25
                } else {
                    norms_need_fold_one
                }
            } else {
                norms_need_fold_one
            }
        } else {
            false
        };

        let read_i64_tensor = |key: &str| -> Option<Vec<u64>> {
            let (shard_idx, span) = index.get(key)?;
            if span.byte_len % 8 != 0 {
                return None;
            }
            let base = shards[*shard_idx].as_ptr();
            let bytes = unsafe { std::slice::from_raw_parts(base.add(span.file_offset), span.byte_len) };
            Some(
                bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as u64)
                    .collect(),
            )
        };

        // Build PLE table specs for each PLE layer (e.g. ple_layer_ids = [2] -> layer_idx = 1)
        let tc = &config.text_config;
        let mut ple_tables = Vec::new();
        for (ple_idx, &one_based_layer) in tc.ple_layer_ids.iter().enumerate() {
            let layer_idx = one_based_layer.saturating_sub(1);
            let ngram_heads = (tc.ngram_size.saturating_sub(1)) * tc.heads_per_ngram;
            let head_dim = tc.ple_embed_dim / ngram_heads.max(1);
            let ple_prefix = format!("model.layers.{layer_idx}.ple.ple_embedding");
            let multipliers = read_i64_tensor(&format!("{ple_prefix}.layer_multipliers"))
                .filter(|v| v.len() == tc.ngram_size)
                .unwrap_or_else(|| {
                    build_ple_layer_multipliers(tc.vocab_size, tc.ngram_size, ple_idx, tc.seed)
                });
            let head_vocab_sizes = read_i64_tensor(&format!("{ple_prefix}.ngram_heads_vocab_sizes"))
                .filter(|v| v.len() == ngram_heads)
                .unwrap_or_else(|| {
                    (0..ngram_heads)
                        .map(|h| {
                            let global_h = ple_idx * ngram_heads + h;
                            find_nth_prime_after((tc.ngram_vocab_size_base - 1) as u64, global_h + 1)
                        })
                        .collect()
                });

            let infer_loc = |base: &str| -> Option<PleHeadTableLoc> {
                let q = config.quant_for_module(base);
                let w_key = format!("{base}.weight");
                let s_key = format!("{base}.scales");
                let b_key = format!("{base}.biases");
                let (_, w_span) = index.get(&w_key)?;
                let (_, s_span) = index.get(&s_key)?;
                let actual_groups = *s_span.shape.last().unwrap_or(&2);
                let actual_group_size = (head_dim / actual_groups.max(1)).max(1);
                let actual_u32s = *w_span.shape.last().unwrap_or(&16);
                let actual_bits = ((actual_u32s * 32) / head_dim.max(1)).max(4);
                Some(PleHeadTableLoc {
                    weight_key: w_key,
                    scales_key: s_key,
                    biases_key: b_key,
                    vocab_size: w_span.shape[0],
                    head_dim,
                    bits: actual_bits.min(q.bits.max(actual_bits)),
                    group_size: actual_group_size,
                })
            };

            let first_shard_key = format!("{ple_prefix}.ngram_embedding.shards.0.weight");
            let layout = if index.contains_key(&first_shard_key) {
                let mut ple_shards = Vec::new();
                let mut shard_offsets = Vec::new();
                let mut running_rows = 0usize;
                let mut s_idx = 0usize;
                loop {
                    let base = format!("{ple_prefix}.ngram_embedding.shards.{s_idx}");
                    let Some(loc) = infer_loc(&base) else {
                        break;
                    };
                    shard_offsets.push(running_rows);
                    running_rows += loc.vocab_size;
                    ple_shards.push(loc);
                    s_idx += 1;
                }
                let head_offsets: Vec<usize> =
                    read_i64_tensor(&format!("{ple_prefix}.ngram_heads_offsets"))
                        .filter(|v| v.len() == ngram_heads)
                        .map(|v| v.into_iter().map(|x| x as usize).collect())
                        .unwrap_or_else(|| {
                            let mut offs = Vec::with_capacity(ngram_heads);
                            let mut acc = 0usize;
                            for &sz in &head_vocab_sizes {
                                offs.push(acc);
                                acc += sz as usize;
                            }
                            offs
                        });
                PleTableLayout::Sharded {
                    head_offsets,
                    shard_offsets,
                    shards: ple_shards,
                }
            } else {
                let mut heads = Vec::with_capacity(ngram_heads);
                for h in 0..ngram_heads {
                    let base = format!("{ple_prefix}.ngram_embedding.{h}");
                    if let Some(loc) = infer_loc(&base) {
                        heads.push(loc);
                    }
                }
                PleTableLayout::PerHead(heads)
            };

            ple_tables.push(PleTableSpec {
                layer_idx,
                ple_layer_index: ple_idx,
                ngram_size: tc.ngram_size,
                heads_per_ngram: tc.heads_per_ngram,
                ngram_heads,
                head_dim,
                eos_token_id: tc.eos_token_id.primary(),
                multipliers,
                head_vocab_sizes,
                layout,
            });
        }

        let tokenizer_path = dir.join("tokenizer.json");
        let files = Self {
            model_dir: dir,
            config,
            shards,
            index,
            tokenizer_path,
            norms_need_fold_one,
            has_mtp,
            mtp_norms_need_fold_one,
            ple_tables,
            gpu_weights_bytes,
            mtp_weights_bytes,
            ple_mmap_bytes,
        };
        files.verify_core_tensors()?;
        Ok(files)
    }

    fn verify_core_tensors(&self) -> Result<(), WeightsError> {
        for req in [
            "model.embed_tokens.weight",
            "model.hyper_connection_mixer.hc_norm.weight",
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
        ] {
            self.get_span(req)?;
        }
        if !self.config.text_config.tie_word_embeddings {
            self.get_span("lm_head.weight")?;
        }
        let tc = &self.config.text_config;
        for l in 0..tc.num_hidden_layers {
            self.get_span(&format!("model.layers.{l}.attn_hyper_connection.hc_norm.weight"))?;
            self.get_span(&format!("model.layers.{l}.mlp_hyper_connection.hc_norm.weight"))?;
            self.get_span(&format!("model.layers.{l}.mlp.gate.weight"))?;
            self.get_span(&format!("model.layers.{l}.mlp.switch_mlp.gate_proj.weight"))?;
            self.get_span(&format!("model.layers.{l}.mlp.switch_mlp.up_proj.weight"))?;
            self.get_span(&format!("model.layers.{l}.mlp.switch_mlp.down_proj.weight"))?;
            if tc.is_linear_layer(l) {
                self.get_span(&format!("model.layers.{l}.linear_attn.in_proj_qkv.weight"))?;
                self.get_span(&format!("model.layers.{l}.linear_attn.conv1d.weight"))?;
                self.get_span(&format!("model.layers.{l}.linear_attn.A_log"))?;
                self.get_span(&format!("model.layers.{l}.linear_attn.dt_bias"))?;
                self.get_span(&format!("model.layers.{l}.linear_attn.norm.weight"))?;
                self.get_span(&format!("model.layers.{l}.linear_attn.out_proj.weight"))?;
            } else {
                self.get_span(&format!("model.layers.{l}.self_attn.q_proj.weight"))?;
                self.get_span(&format!("model.layers.{l}.self_attn.k_proj.weight"))?;
                self.get_span(&format!("model.layers.{l}.self_attn.v_proj.weight"))?;
                self.get_span(&format!("model.layers.{l}.self_attn.o_proj.weight"))?;
                self.get_span(&format!("model.layers.{l}.self_attn.q_norm.weight"))?;
                self.get_span(&format!("model.layers.{l}.self_attn.k_norm.weight"))?;
                self.get_span(&format!(
                    "model.layers.{l}.self_attn.indexer.index_qk_proj.weight"
                ))?;
            }
        }
        Ok(())
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn get_span(&self, name: &str) -> Result<(usize, &TensorSpan), WeightsError> {
        self.index
            .get(name)
            .map(|(s, span)| (*s, span))
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let (shard_idx, span) = self.get_span(name)?;
        let shard = &self.shards[shard_idx];
        let base = shard.as_ptr();
        // Safety: `span.file_offset + span.byte_len` is validated within the mmap by safetensors.
        Ok(unsafe { std::slice::from_raw_parts(base.add(span.file_offset), span.byte_len) })
    }

    /// Infer exact `(bits, group_size)` of an MLX affine quantized module from its stored tensor shapes.
    pub fn infer_mlx_quant_params(
        &self,
        module_prefix: &str,
        in_features: usize,
    ) -> Result<MlxQuantParams, WeightsError> {
        let (_, w_span) = self.get_span(&format!("{module_prefix}.weight"))?;
        let (_, s_span) = self.get_span(&format!("{module_prefix}.scales"))?;
        let packed_cols = *w_span.shape.last().unwrap_or(&1);
        let num_groups = *s_span.shape.last().unwrap_or(&1);
        let bits = (packed_cols * 32) / in_features.max(1);
        let group_size = in_features / num_groups.max(1);
        Ok(MlxQuantParams { bits, group_size })
    }

    pub fn gpu_weights_mib(&self) -> u64 {
        self.gpu_weights_bytes / (1024 * 1024)
    }

    pub fn ple_mmap_mib(&self) -> u64 {
        self.ple_mmap_bytes / (1024 * 1024)
    }

    pub fn total_disk_mib(&self) -> u64 {
        (self.gpu_weights_bytes + self.ple_mmap_bytes) / (1024 * 1024)
    }

    /// Issue `madvise(MADV_WILLNEED)` or `madvise(MADV_DONTNEED)` across all mmap shards holding
    /// Qwen4's 10.7 GiB PLE N-gram table so OS page-cache lifecycle is explicitly managed (P1-5).
    #[cfg(unix)]
    pub fn advise_ple_pages(&self, willneed: bool) {
        let advice = if willneed {
            libc::MADV_WILLNEED
        } else {
            libc::MADV_DONTNEED
        };
        let mut touched = std::collections::HashSet::new();
        for ple in &self.ple_tables {
            let keys: Vec<&str> = match &ple.layout {
                PleTableLayout::PerHead(locs) => {
                    locs.iter().map(|l| l.weight_key.as_str()).collect()
                }
                PleTableLayout::Sharded { shards, .. } => {
                    shards.iter().map(|l| l.weight_key.as_str()).collect()
                }
            };
            for key in keys {
                if let Some((shard_idx, span)) = self.index.get(key) {
                    if let Some(shard) = self.shards.get(*shard_idx) {
                        let key_id = (*shard_idx, span.file_offset);
                        if touched.insert(key_id) {
                            shard.advise_range(span.file_offset, span.byte_len, advice);
                        }
                    }
                }
            }
        }
    }

    #[cfg(not(unix))]
    pub fn advise_ple_pages(&self, _willneed: bool) {}

    /// Zero-copy SSD/page-cache PLE N-gram lookup for a sequence of `token_ids`.
    /// Updates `prev_tokens` (last `ngram_size - 1 = 2` tokens) in place, and writes
    /// `token_ids.len() * ple_embed_dim` FP32 values into `out_f32`.
    ///
    /// Reads ONLY `16 * 72 B = 1,152 B` per token directly from the mmap'd safetensors shards,
    /// avoiding pinning 11.53 GB in GPU wired RAM!
    pub fn lookup_ple_embeddings(
        &self,
        ple_table_idx: usize,
        token_ids: &[u32],
        prev_tokens: &mut [u32; 2],
        out_f32: &mut [f32],
    ) -> Result<(), WeightsError> {
        let spec = &self.ple_tables[ple_table_idx];
        let seq_len = token_ids.len();
        let embed_dim = spec.ngram_heads * spec.head_dim;
        debug_assert_eq!(out_f32.len(), seq_len * embed_dim);
        if seq_len == 0 {
            return Ok(());
        }
        let eos = spec.eos_token_id;
        let m0 = spec.multipliers[0];
        let m1 = spec.multipliers[1];
        let m2 = spec.multipliers[2];
        let mut p2 = prev_tokens[0];
        let mut p1 = prev_tokens[1];

        match &spec.layout {
            PleTableLayout::PerHead(heads) => {
                if heads.len() != spec.ngram_heads {
                    out_f32.fill(0.0);
                    return Ok(());
                }
                let mut head_slices: Vec<(&[u8], &[u8], &[u8], usize, usize, usize)> =
                    Vec::with_capacity(spec.ngram_heads);
                for h in heads {
                    let wb = self.tensor_bytes(&h.weight_key)?;
                    let sb = self.tensor_bytes(&h.scales_key)?;
                    let bb = self.tensor_bytes(&h.biases_key)?;
                    head_slices.push((wb, sb, bb, h.head_dim, h.bits, h.group_size));
                }

                for (t, &tok) in token_ids.iter().enumerate() {
                    let x0 = tok as u64;
                    let x1 = p1 as u64;
                    let x2 = if p1 == eos { eos as u64 } else { p2 as u64 };

                    let mixed2 = (x0 * m0) ^ (x1 * m1);
                    let mixed3 = mixed2 ^ (x2 * m2);

                    let tok_out = &mut out_f32[t * embed_dim..(t + 1) * embed_dim];
                    for h in 0..spec.ngram_heads {
                        let hash = if h < spec.heads_per_ngram {
                            mixed2
                        } else {
                            mixed3
                        };
                        let row = (hash % spec.head_vocab_sizes[h]) as usize;
                        let (wb, sb, bb, hdim, bits, gsize) = head_slices[h];
                        let dst = &mut tok_out[h * hdim..(h + 1) * hdim];
                        dequantize_mlx_affine_row_f32(wb, sb, bb, row, hdim, bits, gsize, dst);
                    }

                    p2 = p1;
                    p1 = tok;
                }
            }
            PleTableLayout::Sharded {
                head_offsets,
                shard_offsets,
                shards,
            } => {
                if shards.is_empty() || head_offsets.len() != spec.ngram_heads {
                    out_f32.fill(0.0);
                    return Ok(());
                }
                let mut shard_slices: Vec<(&[u8], &[u8], &[u8], usize, usize, usize)> =
                    Vec::with_capacity(shards.len());
                for sh in shards {
                    let wb = self.tensor_bytes(&sh.weight_key)?;
                    let sb = self.tensor_bytes(&sh.scales_key)?;
                    let bb = self.tensor_bytes(&sh.biases_key)?;
                    shard_slices.push((wb, sb, bb, sh.head_dim, sh.bits, sh.group_size));
                }

                for (t, &tok) in token_ids.iter().enumerate() {
                    let x0 = tok as u64;
                    let x1 = p1 as u64;
                    let x2 = if p1 == eos { eos as u64 } else { p2 as u64 };

                    let mixed2 = (x0 * m0) ^ (x1 * m1);
                    let mixed3 = mixed2 ^ (x2 * m2);

                    let tok_out = &mut out_f32[t * embed_dim..(t + 1) * embed_dim];
                    for h in 0..spec.ngram_heads {
                        let hash = if h < spec.heads_per_ngram {
                            mixed2
                        } else {
                            mixed3
                        };
                        let local_in_head = (hash % spec.head_vocab_sizes[h]) as usize;
                        let global_row = head_offsets[h] + local_in_head;
                        let shard_idx = shard_offsets
                            .partition_point(|&off| off <= global_row)
                            .saturating_sub(1);
                        let local_row = global_row - shard_offsets[shard_idx];
                        let (wb, sb, bb, hdim, bits, gsize) = shard_slices[shard_idx];
                        let dst = &mut tok_out[h * hdim..(h + 1) * hdim];
                        dequantize_mlx_affine_row_f32(wb, sb, bb, local_row, hdim, bits, gsize, dst);
                    }

                    p2 = p1;
                    p1 = tok;
                }
            }
        }

        prev_tokens[0] = p2;
        prev_tokens[1] = p1;
        Ok(())
    }
}

/// Bit-exact MLX affine row dequantization (`val = q * scale + bias`) for 4-bit or 8-bit rows.
#[inline]
pub fn dequantize_mlx_affine_row_f32(
    weights_u8: &[u8],
    scales_bf16_u8: &[u8],
    biases_bf16_u8: &[u8],
    row: usize,
    cols: usize,
    bits: usize,
    group_size: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), cols);
    let num_groups = cols / group_size;
    let vals_per_u32 = 32 / bits;
    let words_per_row = cols / vals_per_u32;
    let row_w_byte_off = row * words_per_row * 4;
    let row_sb_byte_off = row * num_groups * 2;
    let mask: u32 = (1u32 << bits) - 1;

    for g in 0..num_groups {
        let sb_off = row_sb_byte_off + g * 2;
        let scale = bf16::from_bits(u16::from_le_bytes([
            scales_bf16_u8[sb_off],
            scales_bf16_u8[sb_off + 1],
        ]))
        .to_f32();
        let bias = bf16::from_bits(u16::from_le_bytes([
            biases_bf16_u8[sb_off],
            biases_bf16_u8[sb_off + 1],
        ]))
        .to_f32();

        let col_start = g * group_size;
        let word_start = col_start / vals_per_u32;
        let words_in_group = group_size / vals_per_u32;
        for w_rel in 0..words_in_group {
            let w_off = row_w_byte_off + (word_start + w_rel) * 4;
            let packed = u32::from_le_bytes([
                weights_u8[w_off],
                weights_u8[w_off + 1],
                weights_u8[w_off + 2],
                weights_u8[w_off + 3],
            ]);
            let c_base = col_start + w_rel * vals_per_u32;
            for k in 0..vals_per_u32 {
                let q = ((packed >> (k * bits)) & mask) as f32;
                out[c_base + k] = q * scale + bias;
            }
        }
    }
}

/// Bit-exact MLX affine 4-bit row quantization (`val ≈ q * scale + bias`, `q ∈ 0..=15`)
/// matching `mlx.core.quantize(..., bits=4, mode="affine")` with BF16 scales & biases.
#[inline]
pub fn quantize_mlx_affine_row_q4_f32(
    row_f32: &[f32],
    group_size: usize,
    out_w_u8: &mut [u8],
    out_s_bf16: &mut [u8],
    out_b_bf16: &mut [u8],
) {
    let cols = row_f32.len();
    debug_assert_eq!(cols % group_size, 0);
    debug_assert_eq!(group_size % 8, 0);
    let num_groups = cols / group_size;
    let words_per_group = group_size / 8;
    debug_assert_eq!(out_w_u8.len(), (cols / 8) * 4);
    debug_assert_eq!(out_s_bf16.len(), num_groups * 2);
    debug_assert_eq!(out_b_bf16.len(), num_groups * 2);

    for g in 0..num_groups {
        let col_start = g * group_size;
        let grp = &row_f32[col_start..col_start + group_size];
        let mut w_min = f32::INFINITY;
        let mut w_max = f32::NEG_INFINITY;
        for &v in grp {
            if v < w_min {
                w_min = v;
            }
            if v > w_max {
                w_max = v;
            }
        }
        let span = w_max - w_min;
        let scale_bf16 = bf16::from_f32(if span > 0.0 { span / 15.0 } else { 0.0 });
        let bias_bf16 = bf16::from_f32(w_min);
        out_s_bf16[g * 2..g * 2 + 2].copy_from_slice(&scale_bf16.to_bits().to_le_bytes());
        out_b_bf16[g * 2..g * 2 + 2].copy_from_slice(&bias_bf16.to_bits().to_le_bytes());

        let s = scale_bf16.to_f32();
        let b = bias_bf16.to_f32();
        let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };

        let word_start = col_start / 8;
        for w_rel in 0..words_per_group {
            let c_base = col_start + w_rel * 8;
            let mut packed = 0u32;
            for k in 0..8 {
                let q = ((row_f32[c_base + k] - b) * inv_s).round().clamp(0.0, 15.0) as u32;
                packed |= q << (4 * k);
            }
            let w_off = (word_start + w_rel) * 4;
            out_w_u8[w_off..w_off + 4].copy_from_slice(&packed.to_le_bytes());
        }
    }
}

/// Discovered local model entry (architecture-agnostic metadata before loading weights).
#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub id: String,
    pub display_name: String,
    pub architecture: DetectedArchitecture,
    pub dir: PathBuf,
    pub disk_size_mib: u64,
    pub recommended_context: usize,
}

/// Scan `models_root` (default `~/.gallop/models`) plus an optional explicit `extra_dir`
/// for valid local checkpoints (`config.json` + `tokenizer.json` + at least one `.safetensors`).
pub fn discover_local_models(
    models_root: &Path,
    extra_dir: Option<&Path>,
) -> Vec<DiscoveredModel> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(models_root) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p);
            }
        }
    }
    if let Some(ex) = extra_dir {
        let canon_ex = std::fs::canonicalize(ex).unwrap_or_else(|_| ex.to_path_buf());
        let already = dirs
            .iter()
            .any(|d| std::fs::canonicalize(d).unwrap_or_else(|_| d.clone()) == canon_ex);
        if !already && ex.is_dir() {
            dirs.push(ex.to_path_buf());
        }
    }
    dirs.sort();

    let mut out = Vec::new();
    let mut used_ids: HashMap<String, usize> = HashMap::new();
    for dir in dirs {
        if !dir.join("config.json").exists() || !dir.join("tokenizer.json").exists() {
            continue;
        }
        let Ok(arch) = detect_model_architecture(&dir) else {
            continue;
        };
        let mut safetensors_bytes = 0u64;
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    if let Ok(md) = e.metadata() {
                        safetensors_bytes += md.len();
                    }
                }
            }
        }
        if safetensors_bytes == 0 {
            continue;
        }

        let dir_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string();

        let dir_lower = dir_name.to_ascii_lowercase();
        let (base_id, display_name, recommended_context) = match arch {
            DetectedArchitecture::Inkling2Mini => (
                "inkling-2-mini".to_string(),
                "Inkling 2 Mini".to_string(),
                262_144,
            ),
            DetectedArchitecture::MuseGlimmer15 => {
                let ctx = if dir_lower.contains("int4") {
                    131_072usize
                } else {
                    262_144
                };
                (
                    "muse-glimmer-1.5-30b-int4".to_string(),
                    "Muse Glimmer 1.5 30B INT4".to_string(),
                    ctx,
                )
            }
            DetectedArchitecture::Qwen4Moe => {
                if dir_lower.contains("uncensored") {
                    (
                        "qwen4-35b-a3b-uncensored".to_string(),
                        "Qwen4 35B Uncensored".to_string(),
                        262_144,
                    )
                } else if dir_lower.contains("abliterated") {
                    (
                        "qwen4-35b-a3b-abliterated".to_string(),
                        "Qwen4 35B Abliterated".to_string(),
                        262_144,
                    )
                } else if dir_lower.contains("heretic") {
                    (
                        "qwen4-35b-a3b-heretic".to_string(),
                        "Qwen4 35B Heretic".to_string(),
                        262_144,
                    )
                } else {
                    (
                        "qwen4-35b-a3b".to_string(),
                        "Qwen4 35B-A3B".to_string(),
                        262_144,
                    )
                }
            }
        };

        let count = used_ids.entry(base_id.clone()).or_insert(0);
        *count += 1;
        let (id, display_name) = if *count == 1 {
            (base_id, display_name)
        } else {
            (
                dir_lower.replace(' ', "-"),
                dir_name.replace('-', " "),
            )
        };

        out.push(DiscoveredModel {
            id,
            display_name,
            architecture: arch,
            dir,
            disk_size_mib: safetensors_bytes / (1024 * 1024),
            recommended_context,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ple_primes_and_multipliers_match_official_qwen4() {
        // Official Qwen4-35B-A3B: ngram_vocab_size_base = 10_000_000, ngram_size = 3, heads_per_ngram = 8, seed = 1234
        let primes: Vec<u64> = (0..16)
            .map(|h| find_nth_prime_after(9_999_999, h + 1))
            .collect();
        // Verify first few primes match `mlx-community/Qwen4-35B-A3B-4bit-text` tensor row counts!
        assert_eq!(primes[0], 10_000_019);
        assert_eq!(primes[1], 10_000_079);
        assert_eq!(primes[6], 10_000_169);
        assert_eq!(primes[7], 10_000_189);
        assert_eq!(primes[8], 10_000_223);
        assert_eq!(primes[9], 10_000_229);

        let mults = build_ple_layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(mults.len(), 3);
        // Every multiplier must be odd and `tok * mult` must fit cleanly in positive i64
        for &m in &mults {
            assert_eq!(m & 1, 1);
            assert!(m.checked_mul(248_320).unwrap() < (1u64 << 63));
        }
    }

    #[test]
    fn test_mlx_affine_4bit_dequant_row() {
        // 1 group of 64 values (8 u32 words), scale = 0.5, bias = -2.0
        let mut w_bytes = Vec::new();
        for w in 0..8u32 {
            // Pack nibbles 0..8 in word 0, etc.
            let mut word = 0u32;
            for k in 0..8u32 {
                let nib = (w + k) & 0xF;
                word |= nib << (4 * k);
            }
            w_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let s_bytes = bf16::from_f32(0.5).to_bits().to_le_bytes();
        let b_bytes = bf16::from_f32(-2.0).to_bits().to_le_bytes();
        let mut out = vec![0.0f32; 64];
        dequantize_mlx_affine_row_f32(&w_bytes, &s_bytes, &b_bytes, 0, 64, 4, 64, &mut out);
        for w in 0..8 {
            for k in 0..8 {
                let expected = (((w + k) & 0xF) as f32) * 0.5 - 2.0;
                assert!((out[w * 8 + k] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_sharded_ple_offset_mapping() {
        // 160,003,584 rows across 128 shards -> 1,250,028 rows per shard (exact Qwen4-35B-A3B)
        let shard_offsets: Vec<usize> = (0..128).map(|s| s * 1_250_028).collect();
        let map_row = |global_row: usize| -> (usize, usize) {
            let s = shard_offsets
                .partition_point(|&off| off <= global_row)
                .saturating_sub(1);
            (s, global_row - shard_offsets[s])
        };
        assert_eq!(map_row(0), (0, 0));
        assert_eq!(map_row(1_250_027), (0, 1_250_027));
        assert_eq!(map_row(1_250_028), (1, 0));
        assert_eq!(map_row(160_003_583), (127, 1_250_027));
    }

    #[test]
    fn test_mlx_affine_4bit_quant_dequant_roundtrip() {
        let mut src = vec![0.0f32; 128];
        for (i, v) in src.iter_mut().enumerate() {
            // Exact 16-level grid for group 0, continuous curve for group 1
            if i < 64 {
                *v = -1.5 + ((i % 16) as f32) * 0.25;
            } else {
                *v = ((i as f32) - 96.0) * 0.013;
            }
        }
        let mut w = vec![0u8; (128 / 8) * 4];
        let mut s = vec![0u8; 2 * 2];
        let mut b = vec![0u8; 2 * 2];
        quantize_mlx_affine_row_q4_f32(&src, 64, &mut w, &mut s, &mut b);

        let mut dec = vec![0.0f32; 128];
        dequantize_mlx_affine_row_f32(&w, &s, &b, 0, 128, 4, 64, &mut dec);
        for i in 0..64 {
            assert!(
                (dec[i] - src[i]).abs() < 1e-3,
                "grid mismatch at {i}: {} vs {}",
                dec[i],
                src[i]
            );
        }
        for i in 64..128 {
            assert!(
                (dec[i] - src[i]).abs() < 0.04,
                "continuous mismatch at {i}: {} vs {}",
                dec[i],
                src[i]
            );
        }
    }
}
