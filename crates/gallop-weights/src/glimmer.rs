//! Muse Glimmer 1.5 30B INT4 checkpoint loader (text-only) and architecture config.

use crate::loader::{MappedSafetensors, TensorSpan, WeightsError};
use crate::spec::SpecError;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const GLIMMER_VISION_SHARD: &str = "model-00004-of-00004.safetensors";
pub const GLIMMER_LM_SHARD_PREFIX: &str = "model-0000";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerLayerKind {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GlimmerTextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    #[serde(default = "default_post_norm_eps")]
    pub post_norm_eps: f32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub layer_rope_theta: Vec<f32>,
    #[serde(default = "default_qk_scale")]
    pub qk_scale_factor: f32,
    #[serde(default = "default_output_mult")]
    pub output_multiplier: f32,
    #[serde(default = "default_logit_softcap")]
    pub final_logit_softcapping: f32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: u32,
}

fn default_post_norm_eps() -> f32 {
    1e-8
}
fn default_qk_scale() -> f32 {
    3.87
}
fn default_output_mult() -> f32 {
    0.196_116_135_138_184_04
}
fn default_logit_softcap() -> f32 {
    20.0
}

impl GlimmerTextConfig {
    pub fn layer_kind(&self, layer: usize) -> GlimmerLayerKind {
        match self.layer_types.get(layer).map(String::as_str) {
            Some("sliding_attention") => GlimmerLayerKind::SlidingAttention,
            Some("full_attention") => GlimmerLayerKind::FullAttention,
            _ => {
                if layer % 4 == 3 {
                    GlimmerLayerKind::FullAttention
                } else {
                    GlimmerLayerKind::SlidingAttention
                }
            }
        }
    }

    pub fn rope_theta_for_layer(&self, layer: usize) -> f32 {
        self.layer_rope_theta
            .get(layer)
            .copied()
            .unwrap_or(500_000.0)
    }

    pub fn uses_rope(&self, layer: usize) -> bool {
        self.rope_theta_for_layer(layer) > 0.0
    }

    pub fn is_global_kv_int4_layer(&self, layer: usize) -> bool {
        matches!(self.layer_kind(layer), GlimmerLayerKind::FullAttention)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

#[derive(Debug, Clone)]
pub struct GlimmerConfig {
    pub model_type: String,
    pub text_config: GlimmerTextConfig,
    pub stop_token_ids: Vec<u32>,
}

impl GlimmerConfig {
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
            .unwrap_or("muse_glimmer")
            .to_string();
        let tc_val = root.get("text_config").ok_or_else(|| {
            SpecError::Invalid("muse_glimmer missing text_config".into())
        })?;
        let text_config: GlimmerTextConfig = serde_json::from_value(tc_val.clone())?;
        let eos = text_config.eos_token_id;
        // Official Muse Glimmer 1.5 generation_config.json uses eos_token_id = [200001, 200008]
        // (<|end_of_text|> and <|eot|>).
        let mut stop_token_ids = vec![eos];
        if eos == 200_001 {
            stop_token_ids.push(200_008);
        }
        Ok(Self {
            model_type,
            stop_token_ids,
            text_config,
        })
    }
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndexJson {
    weight_map: HashMap<String, String>,
}

/// Multi-shard mmap bundle for Muse Glimmer 1.5 INT4 (language model shards only).
pub struct GlimmerModelFiles {
    pub model_dir: PathBuf,
    pub config: GlimmerConfig,
    pub shards: Vec<MappedSafetensors>,
    pub index: HashMap<String, (usize, TensorSpan)>,
    pub tokenizer_path: PathBuf,
    pub chat_template_path: PathBuf,
    pub text_only: bool,
    pub gpu_weights_bytes: u64,
}

impl GlimmerModelFiles {
    pub fn open_text_only(model_dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        Self::open_with_options(model_dir, true)
    }

    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        Self::open_with_options(model_dir, true)
    }

    fn open_with_options(model_dir: impl AsRef<Path>, text_only: bool) -> Result<Self, WeightsError> {
        let dir = model_dir.as_ref().to_path_buf();
        let mut config = GlimmerConfig::from_file(dir.join("config.json"))
            .map_err(|e| WeightsError::SafeTensors(format!("glimmer config: {e}")))?;
        let gen_cfg_path = dir.join("generation_config.json");
        if gen_cfg_path.exists() {
            if let Ok(raw) = std::fs::read_to_string(&gen_cfg_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(arr) = val.get("eos_token_id").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(id) = item.as_u64() {
                                let id = id as u32;
                                if !config.stop_token_ids.contains(&id) {
                                    config.stop_token_ids.push(id);
                                }
                            }
                        }
                    } else if let Some(id) = val.get("eos_token_id").and_then(|v| v.as_u64()) {
                        let id = id as u32;
                        if !config.stop_token_ids.contains(&id) {
                            config.stop_token_ids.push(id);
                        }
                    }
                }
            }
        }

        let index_path = dir.join("model.safetensors.index.json");
        let shard_files: Vec<PathBuf> = if index_path.exists() {
            let raw = std::fs::read_to_string(&index_path)
                .map_err(|e| WeightsError::Io(index_path.display().to_string(), e))?;
            let idx: SafetensorsIndexJson = serde_json::from_str(&raw)
                .map_err(|e| WeightsError::SafeTensors(format!("index json: {e}")))?;
            let mut names: HashSet<String> = HashSet::new();
            for (tensor, shard) in &idx.weight_map {
                if text_only
                    && (tensor.starts_with("model.vision")
                        || tensor.starts_with("model.vision_tower")
                        || tensor.starts_with("model.vision_adapter")
                        || tensor.starts_with("model.vision_projection"))
                {
                    continue;
                }
                if text_only && shard == GLIMMER_VISION_SHARD {
                    continue;
                }
                if text_only
                    && !(tensor.starts_with("model.language_model.")
                        || tensor.starts_with("lm_head.")
                        || tensor == "model.language_model.norm.weight")
                {
                    continue;
                }
                names.insert(shard.clone());
            }
            let mut sorted: Vec<String> = names.into_iter().collect();
            sorted.sort();
            sorted.into_iter().map(|n| dir.join(n)).collect()
        } else if dir.join("model.safetensors").exists() {
            vec![dir.join("model.safetensors")]
        } else {
            return Err(WeightsError::SafeTensors(format!(
                "no safetensors index in {}",
                dir.display()
            )));
        };

        let mut shards = Vec::new();
        let mut index = HashMap::new();
        let mut gpu_weights_bytes = 0u64;

        for (shard_idx, path) in shard_files.iter().enumerate() {
            let mapped = MappedSafetensors::open(path)?;
            for (raw_name, span) in &mapped.tensors {
                if text_only
                    && (raw_name.starts_with("model.vision")
                        || raw_name.starts_with("model.vision_tower")
                        || raw_name.starts_with("model.vision_adapter")
                        || raw_name.starts_with("model.vision_projection"))
                {
                    continue;
                }
                if text_only && !raw_name.starts_with("model.language_model.") && !raw_name.starts_with("lm_head.") {
                    continue;
                }
                gpu_weights_bytes += span.byte_len as u64;
                index.insert(raw_name.clone(), (shard_idx, span.clone()));
            }
            shards.push(mapped);
        }

        if index.is_empty() {
            return Err(WeightsError::SafeTensors(
                "glimmer text-only index is empty — check shard filter".into(),
            ));
        }

        Ok(Self {
            model_dir: dir.clone(),
            config,
            shards,
            index,
            tokenizer_path: dir.join("tokenizer.json"),
            chat_template_path: dir.join("chat_template.jinja"),
            text_only,
            gpu_weights_bytes,
        })
    }

    pub fn get(&self, name: &str) -> Result<(usize, &TensorSpan), WeightsError> {
        let (si, span) = self
            .index
            .get(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        Ok((*si, span))
    }

    pub fn shard_base_ptr(&self, shard_idx: usize) -> *const u8 {
        self.shards[shard_idx].as_ptr()
    }

    pub fn gpu_weights_mib(&self) -> u64 {
        self.gpu_weights_bytes / (1024 * 1024)
    }

    pub fn disk_size_mib(&self) -> u64 {
        let mut bytes = 0u64;
        if let Ok(rd) = std::fs::read_dir(&self.model_dir) {
            for e in rd.flatten() {
                let p = e.path();
                if self.text_only {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name == GLIMMER_VISION_SHARD {
                        continue;
                    }
                }
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    if let Ok(md) = e.metadata() {
                        bytes += md.len();
                    }
                }
            }
        }
        (bytes / (1024 * 1024)).max(self.gpu_weights_mib())
    }
}

/// DFlash-2 configuration from `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct GlimmerDflash2SubConfig {
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GlimmerDflash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default = "default_dflash_window")]
    pub sliding_window: usize,
    #[serde(default = "default_dflash_theta")]
    pub rope_theta: f32,
    pub dflash_config: GlimmerDflash2SubConfig,
}

fn default_dflash_window() -> usize {
    2048
}
fn default_dflash_theta() -> f32 {
    500_000.0
}

impl GlimmerDflash2Config {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| SpecError::Io(path.as_ref().display().to_string(), e))?;
        let val: serde_json::Value = serde_json::from_str(&raw)?;
        let mut cfg: Self = serde_json::from_value(val.clone())?;
        if let Some(theta) = val
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|v| v.as_f64())
        {
            cfg.rope_theta = theta as f32;
        }
        Ok(cfg)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

/// Zero-copy mmap bundle for `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (~1.75 GB).
pub struct GlimmerDflash2Files {
    pub dir: PathBuf,
    pub config: GlimmerDflash2Config,
    pub shard: MappedSafetensors,
}

impl GlimmerDflash2Files {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let dir = dir.as_ref().to_path_buf();
        let config = GlimmerDflash2Config::from_file(dir.join("config.json"))
            .map_err(|e| WeightsError::SafeTensors(format!("dflash2 config: {e}")))?;
        let shard = MappedSafetensors::open(dir.join("model.safetensors"))?;
        Ok(Self { dir, config, shard })
    }

    /// Auto-discover sibling `<model_dir>-assistant` or child `<model_dir>/assistant`.
    pub fn discover_for_model(model_dir: &Path) -> Option<PathBuf> {
        let child = model_dir.join("assistant");
        if child.join("model.safetensors").exists() && child.join("config.json").exists() {
            return Some(child);
        }
        if let Some(parent) = model_dir.parent() {
            if let Some(name) = model_dir.file_name().and_then(|s| s.to_str()) {
                let sibling = parent.join(format!("{name}-assistant"));
                if sibling.join("model.safetensors").exists() && sibling.join("config.json").exists() {
                    return Some(sibling);
                }
            }
        }
        None
    }

    pub fn get(&self, name: &str) -> Result<&TensorSpan, WeightsError> {
        self.shard.get(name)
    }

    pub fn size_mib(&self) -> u64 {
        (self.shard.byte_len() as u64) / (1024 * 1024)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_config_layer_pattern() {
        let raw = r#"{
            "model_type": "muse_glimmer",
            "text_config": {
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 131072,
                "sliding_window": 2048,
                "layer_types": ["sliding_attention","sliding_attention","sliding_attention","full_attention"],
                "layer_rope_theta": [500000,500000,500000,0],
                "rms_norm_eps": 1e-5,
                "bos_token_id": 1,
                "eos_token_id": 2
            }
        }"#;
        let cfg = GlimmerConfig::from_json_str(raw).unwrap();
        assert_eq!(cfg.text_config.layer_kind(3), GlimmerLayerKind::FullAttention);
        assert!(!cfg.text_config.uses_rope(3));
    }
}