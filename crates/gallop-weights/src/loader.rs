use crate::spec::{ExpertQuantFormat, Inkling2Config, SpecError};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum WeightsError {
    #[error("spec error: {0}")]
    Spec(#[from] SpecError),
    #[error("I/O error on {0}: {1}")]
    Io(String, #[source] std::io::Error),
    #[error("safetensors error: {0}")]
    SafeTensors(String),
    #[error("missing required tensor: {0}")]
    MissingTensor(String),
    #[error("tensor {name} shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
pub struct TensorSpan {
    pub name: String,
    pub dtype: safetensors::Dtype,
    pub shape: Vec<usize>,
    /// Byte offset inside the memory-mapped safetensors file (relative to mmap base).
    pub file_offset: usize,
    /// Exact byte length of tensor data.
    pub byte_len: usize,
}

/// Memory-mapped safetensors archive supporting zero-copy Metal `newBufferWithBytesNoCopy`.
pub struct MappedSafetensors {
    pub path: PathBuf,
    mmap: Mmap,
    pub header_size: usize,
    pub tensors: HashMap<String, TensorSpan>,
}

impl MappedSafetensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| WeightsError::Io(path.display().to_string(), e))?;
        // Safety: The checkpoint file is opened read-only and never mutated while mapped.
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| WeightsError::Io(path.display().to_string(), e))?;

        if mmap.len() < 8 {
            return Err(WeightsError::SafeTensors("file too short for safetensors header".into()));
        }
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&mmap[0..8]);
    let hdr_len = u64::from_le_bytes(len_bytes) as usize;
        let data_start = 8 + hdr_len;

        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| WeightsError::SafeTensors(e.to_string()))?;

        let mut tensors = HashMap::new();
        let base_ptr = mmap.as_ptr() as usize;
        for (name, view) in st.tensors() {
            let slice = view.data();
            let offset = (slice.as_ptr() as usize).saturating_sub(base_ptr);
            tensors.insert(
                name.clone(),
                TensorSpan {
                    name,
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    file_offset: offset,
                    byte_len: slice.len(),
                },
            );
        }

        Ok(Self {
            path,
            mmap,
            header_size: data_start,
            tensors,
        })
    }

    /// Base raw pointer to the mapped file (page-aligned by `mmap`).
    pub fn as_ptr(&self) -> *const u8 {
        self.mmap.as_ptr()
    }

    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn get(&self, name: &str) -> Result<&TensorSpan, WeightsError> {
        self.tensors
            .get(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let span = self.get(name)?;
        Ok(&self.mmap[span.file_offset..span.file_offset + span.byte_len])
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Issue advisory `madvise` over a byte span inside this mapped safetensors file (P1-5).
    #[cfg(unix)]
    pub fn advise_range(&self, file_offset: usize, byte_len: usize, advice: i32) {
        let end = file_offset.saturating_add(byte_len);
        if byte_len == 0 || end > self.mmap.len() {
            return;
        }
        // SAFETY: `[as_ptr() + file_offset, + byte_len)` is strictly inside the valid `Mmap`.
        unsafe {
            let ptr = self.mmap.as_ptr().add(file_offset) as *mut libc::c_void;
            let _ = libc::madvise(ptr, byte_len, advice);
        }
    }
}

/// Complete Inkling 2 Mini model bundle (config + main weights + optional DSpark `mtp.safetensors`).
pub struct Inkling2ModelFiles {
    pub model_dir: PathBuf,
    pub config: Inkling2Config,
    pub main_weights: MappedSafetensors,
    pub dspark_weights: Option<MappedSafetensors>,
    pub tokenizer_path: PathBuf,
    pub expert_formats: Vec<ExpertQuantFormat>,
}

impl Inkling2ModelFiles {
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let dir = model_dir.as_ref().to_path_buf();
        let config = Inkling2Config::from_file(dir.join("config.json"))?;

        // Support single-shard `model-00001-of-00001.safetensors` or `model.safetensors`
        let main_path = if dir.join("model-00001-of-00001.safetensors").exists() {
            dir.join("model-00001-of-00001.safetensors")
        } else {
            dir.join("model.safetensors")
        };
        let main_weights = MappedSafetensors::open(&main_path)?;

        let mtp_path = dir.join("mtp.safetensors");
        let dspark_weights = if mtp_path.exists() {
            Some(MappedSafetensors::open(&mtp_path)?)
        } else {
            None
        };

        // Detect exact per-layer expert quantization format directly from stored tensors
        let mut expert_formats = Vec::with_capacity(config.text_config.num_hidden_layers);
        for l in 0..config.text_config.num_hidden_layers {
            let amax_key = format!("model.llm.layers.{l}.mlp.experts.w13_weight_amax");
            let fmt = if main_weights.has_tensor(&amax_key) {
                ExpertQuantFormat::Nvfp4
            } else {
                ExpertQuantFormat::Mxfp8
            };
            expert_formats.push(fmt);
        }

        let tokenizer_path = dir.join("tokenizer.json");
        let bundle = Self {
            model_dir: dir,
            config,
            main_weights,
            dspark_weights,
            tokenizer_path,
            expert_formats,
        };
        bundle.verify_required_tensors()?;
        Ok(bundle)
    }

    fn verify_required_tensors(&self) -> Result<(), WeightsError> {
        let tc = &self.config.text_config;
        let lc = &tc.loop_config;
        for name in [
            "model.llm.embed.weight",
            "model.llm.embed_norm.weight",
            "model.llm.norm.weight",
            "model.llm.unembed.weight",
            "model.llm.attn_res.output_query",
            "model.llm.middle_cycle_cross_pass_queries",
            "model.llm.middle_cycle_cross_pass_kv_queries",
        ] {
            self.main_weights.get(name)?;
        }

        for l in 0..tc.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            for suffix in [
                "attn.wq_du.weight",
                "attn.wk_dv.weight",
                "attn.wv_dv.weight",
                "attn.wo_ud.weight",
                "attn.wr_du.weight",
                "attn.gate_attn.weight",
                "attn.attn_sink_proj.weight",
                "attn.q_l2_clip.scale",
                "attn.rel_l2_clip.scale",
                "attn.rel_logits_proj.proj",
                "attn_sconv.weight",
                "mlp_sconv.weight",
                "mlp_norm.weight",
                "mlp.gate.weight",
                "mlp.gate.bias",
                "mlp.experts.w13_weight",
                "mlp.experts.w13_weight_scale",
                "mlp.experts.w2_weight",
                "mlp.experts.w2_weight_scale",
            ] {
                self.main_weights.get(&format!("{p}.{suffix}"))?;
            }
            if self.config.is_swa_physical(l) {
                self.main_weights.get(&format!("{p}.attn_norm.weight"))?;
                self.main_weights.get(&format!("{p}.attn.k_sconv.weight"))?;
                self.main_weights.get(&format!("{p}.attn.v_sconv.weight"))?;
            } else {
                for s in [
                    "q_input_norm.weight",
                    "k_input_norm.weight",
                    "v_input_norm.weight",
                    "attn.k_sconv.static_w",
                    "attn.k_sconv.weight_proj",
                    "attn.v_sconv.static_w",
                    "attn.v_sconv.weight_proj",
                ] {
                    self.main_weights.get(&format!("{p}.{s}"))?;
                }
            }
            if l >= lc.core_start && l < lc.core_end {
                for ctrl in ["attn", "k", "v", "mlp"] {
                    for part in ["down_weight", "gain_weight", "forget_weight"] {
                        self.main_weights
                            .get(&format!("{p}.controllers.{ctrl}.{part}"))?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn weights_size_mib(&self) -> u64 {
        (self.main_weights.byte_len() as u64) / (1024 * 1024)
    }

    pub fn dspark_size_mib(&self) -> u64 {
        self.dspark_weights
            .as_ref()
            .map(|m| (m.byte_len() as u64) / (1024 * 1024))
            .unwrap_or(0)
    }
}
