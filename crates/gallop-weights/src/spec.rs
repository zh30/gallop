use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SpecError {
    #[error("failed to read config file {0}: {1}")]
    Io(String, #[source] std::io::Error),
    #[error("failed to parse config JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid Inkling 2 Mini config: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inkling2Config {
    pub model_type: String,
    pub eos_token_id: u32,
    pub text_config: TextConfig,
    #[serde(default)]
    pub mtp_config: Option<MtpConfig>,
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextConfig {
    pub model_type: String,
    pub model_max_length: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f32,
    pub swa_head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    #[serde(default = "default_true")]
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
}

/// Expert weight quantization format for each physical layer of Inkling 2 Mini.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertQuantFormat {
    /// Layers 0..=19: packed FP4 E2M1 (u8) + FP8 E4M3 block-16 scales + per-expert amax / denom.
    Nvfp4,
    /// Layers 20..=23: FP8 E4M3 weights + UE8M0 block-32 scales.
    Mxfp8,
}

/// A single logical layer visit in the 48-visit unrolled execution schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogicalLayerVisit {
    /// Execution order index `0..48` (used for DSpark target feature tapping).
    pub visit_idx: usize,
    /// Physical decoder layer index `0..24` whose weights are executed.
    pub physical_layer: usize,
    /// Cache slot index `0..48` (each loop pass gets an independent KV + Conv state slot).
    pub cache_slot: usize,
    /// Loop pass index (`0` for prelude, coda, and first core pass; `1..3` for looped passes).
    pub loop_pass: usize,
    /// Whether this layer uses 1,024-token Sliding Window Attention (true) or Global Full Attention (false).
    pub is_swa: bool,
    /// Whether this visit receives cross-pass Rank-64 controller messages (loop_pass > 0).
    pub has_cross_pass_ctrl: bool,
}

impl Inkling2Config {
    /// Canonical default configuration matching `thinkingmachines/Inkling-2-Mini`.
    pub fn inkling_2_mini_default() -> Self {
        Self {
            model_type: "inkling2_loop".to_string(),
            eos_token_id: 200_006,
            text_config: TextConfig {
                model_type: "inkling2_loop_text".to_string(),
                model_max_length: 1_048_576,
                hidden_size: 2304,
                num_hidden_layers: 24,
                vocab_size: 201_024,
                unpadded_vocab_size: 200_058,
                num_attention_heads: 24,
                num_key_value_heads: 8,
                head_dim: 128,
                d_rel: 16,
                rel_extent: 1024,
                q_bias: false,
                o_bias: false,
                log_scaling_n_floor: 8192,
                log_scaling_alpha: 0.1,
                rms_norm_eps: 1e-6,
                use_value_norm_no_gamma: true,
                qk_l2_clip_threshold: 22.627_417,
                rel_l2_clip_threshold: 8.0,
                local_layer_ids: vec![
                    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
                ],
                sconv_kernel_size: 4,
                final_logit_softcapping: 30.0,
                swa_head_dim: 128,
                swa_num_attention_heads: 24,
                swa_num_key_value_heads: 8,
                sliding_window_size: 1024,
                n_layers_per_attn_res_block: 6,
                attn_res_normalize_values: true,
                n_routed_experts: 128,
                num_experts_per_tok: 8,
                n_shared_experts: 0,
                intermediate_size: 1152,
                mlp_gate_softcap: 4.0,
                mlp_up_softcap: 25.0,
                route_scale: 8.0,
                use_gate_bias: true,
                loop_config: LoopConfig {
                    core_start: 6,
                    core_end: 18,
                    num_passes: 3,
                    gate_rank: 64,
                    is_varloop: false,
                },
            },
            mtp_config: Some(MtpConfig {
                hidden_size: 2304,
                num_hidden_layers: 3,
                num_attention_heads: 24,
                num_key_value_heads: 8,
                head_dim: 128,
                intermediate_size: 9216,
                max_position_embeddings: 1_048_576,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                local_layer_ids: vec![0, 2],
                sliding_window_size: 1024,
                block_size: 8,
                markov_rank: 256,
                markov_head_type: "rnn_hidden".to_string(),
                target_layer_ids: vec![5, 23, 41, 48],
            }),
            quantization_config: None,
        }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let p = path.as_ref();
        let data = std::fs::read_to_string(p)
            .map_err(|e| SpecError::Io(p.display().to_string(), e))?;
        let cfg: Self = serde_json::from_str(&data)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), SpecError> {
        let tc = &self.text_config;
        let lc = &tc.loop_config;
        if tc.num_hidden_layers == 0 || tc.hidden_size == 0 {
            return Err(SpecError::Invalid("zero hidden_size or num_hidden_layers".into()));
        }
        if lc.core_start >= lc.core_end || lc.core_end > tc.num_hidden_layers {
            return Err(SpecError::Invalid(format!(
                "invalid loop range [{}, {}) for {} physical layers",
                lc.core_start, lc.core_end, tc.num_hidden_layers
            )));
        }
        if lc.core_start % tc.n_layers_per_attn_res_block != 0
            || lc.core_end % tc.n_layers_per_attn_res_block != 0
        {
            return Err(SpecError::Invalid(
                "loop core boundaries must align with n_layers_per_attn_res_block".into(),
            ));
        }
        if lc.num_passes < 2 && !lc.is_varloop {
            return Err(SpecError::Invalid("fixed loop requires num_passes >= 2".into()));
        }
        if tc.unpadded_vocab_size > tc.vocab_size {
            return Err(SpecError::Invalid("unpadded_vocab_size > vocab_size".into()));
        }
        if tc.num_attention_heads % tc.num_key_value_heads != 0 {
            return Err(SpecError::Invalid("GQA heads not divisible".into()));
        }
        Ok(())
    }

    /// Total logical layer visits = `n_phys + (num_passes - 1) * (core_end - core_start)` = 48.
    pub fn total_logical_layers(&self) -> usize {
        let tc = &self.text_config;
        let lc = &tc.loop_config;
        tc.num_hidden_layers + (lc.num_passes - 1) * (lc.core_end - lc.core_start)
    }

    /// Returns whether physical layer `layer_id` uses 1,024-token SWA (`true`) or global Full Attention (`false`).
    pub fn is_swa_physical(&self, layer_id: usize) -> bool {
        self.text_config.local_layer_ids.contains(&layer_id)
    }

    /// Builds the exact 48-step execution schedule matching `Inkling2LoopForConditionalGeneration`.
    pub fn execution_schedule(&self) -> Vec<LogicalLayerVisit> {
        let tc = &self.text_config;
        let lc = &tc.loop_config;
        let local_set: HashSet<usize> = tc.local_layer_ids.iter().copied().collect();
        let n_phys = tc.num_hidden_layers;
        let core_len = lc.core_end - lc.core_start;

        let mut schedule = Vec::with_capacity(self.total_logical_layers());
        let mut visit_idx = 0;

        // 1. Prelude: layers 0..core_start (once)
        for il in 0..lc.core_start {
            schedule.push(LogicalLayerVisit {
                visit_idx,
                physical_layer: il,
                cache_slot: il,
                loop_pass: 0,
                is_swa: local_set.contains(&il),
                has_cross_pass_ctrl: false,
            });
            visit_idx += 1;
        }

        // 2. Loop Core: layers core_start..core_end executed num_passes (3) times
        for pass in 0..lc.num_passes {
            for ip in lc.core_start..lc.core_end {
                let cache_slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * core_len + (ip - lc.core_start)
                };
                schedule.push(LogicalLayerVisit {
                    visit_idx,
                    physical_layer: ip,
                    cache_slot,
                    loop_pass: pass,
                    is_swa: local_set.contains(&ip),
                    has_cross_pass_ctrl: pass > 0,
                });
                visit_idx += 1;
            }
        }

        // 3. Coda: layers core_end..n_phys (once)
        for il in lc.core_end..n_phys {
            schedule.push(LogicalLayerVisit {
                visit_idx,
                physical_layer: il,
                cache_slot: il,
                loop_pass: 0,
                is_swa: local_set.contains(&il),
                has_cross_pass_ctrl: false,
            });
            visit_idx += 1;
        }

        schedule
    }

    /// Number of global full-attention logical slots (8 out of 48 for Inkling 2 Mini).
    pub fn global_logical_layer_count(&self) -> usize {
        self.execution_schedule().iter().filter(|v| !v.is_swa).count()
    }

    /// Number of sliding-window logical slots (40 out of 48 for Inkling 2 Mini).
    pub fn swa_logical_layer_count(&self) -> usize {
        self.execution_schedule().iter().filter(|v| v.is_swa).count()
    }

    /// Exact KV cache bytes per token across all 8 global full-attention logical slots.
    pub fn global_kv_bytes_per_token(&self, bytes_per_elem: usize) -> usize {
        let tc = &self.text_config;
        let global_layers = self.global_logical_layer_count();
        global_layers * 2 * tc.num_key_value_heads * tc.head_dim * bytes_per_elem
    }

    /// Exact SWA fixed KV cache bytes across all 40 local SWA logical slots (constant for any context).
    pub fn swa_kv_total_bytes(&self, bytes_per_elem: usize) -> usize {
        let tc = &self.text_config;
        let swa_layers = self.swa_logical_layer_count();
        swa_layers
            * tc.sliding_window_size
            * 2
            * tc.swa_num_key_value_heads
            * tc.swa_head_dim
            * bytes_per_elem
    }

    /// Exact short-conv state bytes across all 48 logical slots per sequence.
    /// Stores `(sconv_kernel_size - 1) = 3` frames of `[K(1024), V(1024), attn_out(2304), ffn_out(2304)]`.
    pub fn conv_state_bytes_per_seq(&self) -> usize {
        let tc = &self.text_config;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let channels = 2 * kv_dim + 2 * tc.hidden_size; // 2*1024 + 2*2304 = 6656
        self.total_logical_layers() * (tc.sconv_kernel_size - 1) * channels * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inkling2_mini_schedule_exact() {
        let cfg = Inkling2Config::inkling_2_mini_default();
        cfg.validate().unwrap();
        assert_eq!(cfg.total_logical_layers(), 48);
        assert_eq!(cfg.global_logical_layer_count(), 8);
        assert_eq!(cfg.swa_logical_layer_count(), 40);

        let sched = cfg.execution_schedule();
        assert_eq!(sched.len(), 48);
        // Verify unique cache slots 0..48
        let unique_slots: HashSet<usize> = sched.iter().map(|v| v.cache_slot).collect();
        assert_eq!(unique_slots.len(), 48);

        // Verify global visits: layer 5 (visit 5), 11/17 x 3 passes, layer 23 (visit 47)
        let global_phys: Vec<usize> = sched
            .iter()
            .filter(|v| !v.is_swa)
            .map(|v| v.physical_layer)
            .collect();
        assert_eq!(global_phys, vec![5, 11, 17, 11, 17, 11, 17, 23]);

        // Verify KV cache roofline math:
        // Global FP16: 8 * 2 * 8 * 128 * 2 = 32,768 bytes/token (32 KiB/tok)
        assert_eq!(cfg.global_kv_bytes_per_token(2), 32_768);
        // SWA FP16: 40 * 1024 * 2 * 8 * 128 * 2 = 167,772,160 bytes (~160 MiB)
        assert_eq!(cfg.swa_kv_total_bytes(2), 167_772_160);
    }
}
