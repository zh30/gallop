//! Unified `ModelBackend` trait reducing duplication across model architectures (P2-4).

use crate::glimmer_model::GlimmerMetalModel;
use crate::model::{Inkling2MetalModel, LogitsMode};
use crate::qwen4_model::Qwen4MetalModel;
use anyhow::Result;
use gallop_protocol::ModelArchitecture;

/// Common execution contract implemented by Qwen4-35B-A3B, Inkling-2-Mini, and Muse Glimmer 1.5.
/// Enables shared scheduler, cache-management, and benchmarking logic without duplicating
/// model-specific loops across `runtime.rs`.
pub trait ModelBackend {
    fn architecture(&self) -> ModelArchitecture;
    fn max_context_tokens(&self) -> usize;
    fn seq_pos(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn prefill_tokens(&mut self, tokens: &[u32], compute_last_logits: bool) -> Result<()>;
    fn decode_argmax(&mut self, token: u32) -> Result<(u32, f32, bool)>;
    fn decode_logits_slice(&mut self, token: u32) -> Result<&[f32]>;
    fn reset_and_zeroize(&mut self);
}

impl ModelBackend for Inkling2MetalModel {
    fn architecture(&self) -> ModelArchitecture {
        ModelArchitecture::Inkling2Mini
    }

    fn max_context_tokens(&self) -> usize {
        self.kv_arena.max_full_tokens
    }

    fn seq_pos(&self) -> usize {
        self.kv_arena.current_seq_len
    }

    fn vocab_size(&self) -> usize {
        self.files.config.text_config.vocab_size
    }

    fn prefill_tokens(&mut self, tokens: &[u32], compute_last_logits: bool) -> Result<()> {
        let mode = if compute_last_logits {
            LogitsMode::LastTokenOnly
        } else {
            LogitsMode::None
        };
        let _ = self.forward(tokens, mode)?;
        Ok(())
    }

    fn decode_argmax(&mut self, token: u32) -> Result<(u32, f32, bool)> {
        let logits = self.forward(&[token], LogitsMode::LastTokenOnly)?;
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        let mut has_nan = false;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                if v.is_nan() {
                    has_nan = true;
                }
                continue;
            }
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        Ok((best_id, best_val, has_nan))
    }

    fn decode_logits_slice(&mut self, token: u32) -> Result<&[f32]> {
        Ok(self.forward(&[token], LogitsMode::LastTokenOnly)?)
    }

    fn reset_and_zeroize(&mut self) {
        self.kv_arena.reset_and_zeroize();
    }
}

impl ModelBackend for Qwen4MetalModel {
    fn architecture(&self) -> ModelArchitecture {
        ModelArchitecture::Qwen4Moe
    }

    fn max_context_tokens(&self) -> usize {
        self.state_arena.max_context_tokens
    }

    fn seq_pos(&self) -> usize {
        self.state_arena.seq_pos
    }

    fn vocab_size(&self) -> usize {
        self.files.config.text_config.vocab_size
    }

    fn prefill_tokens(&mut self, tokens: &[u32], compute_last_logits: bool) -> Result<()> {
        let mode = if compute_last_logits {
            LogitsMode::LastTokenOnly
        } else {
            LogitsMode::None
        };
        let _ = self.forward(tokens, mode)?;
        Ok(())
    }

    fn decode_argmax(&mut self, token: u32) -> Result<(u32, f32, bool)> {
        self.forward_decode_argmax_gpu(token)
    }

    fn decode_logits_slice(&mut self, token: u32) -> Result<&[f32]> {
        self.forward_decode_logits_slice(token)
    }

    fn reset_and_zeroize(&mut self) {
        self.state_arena.zeroize_all();
    }
}

impl ModelBackend for GlimmerMetalModel {
    fn architecture(&self) -> ModelArchitecture {
        ModelArchitecture::MuseGlimmer15
    }

    fn max_context_tokens(&self) -> usize {
        self.kv.max_context_tokens
    }

    fn seq_pos(&self) -> usize {
        self.kv.seq_len
    }

    fn vocab_size(&self) -> usize {
        self.files.config.text_config.vocab_size
    }

    fn prefill_tokens(&mut self, tokens: &[u32], compute_last_logits: bool) -> Result<()> {
        let mode = if compute_last_logits {
            LogitsMode::LastTokenOnly
        } else {
            LogitsMode::None
        };
        let _ = self.forward(tokens, mode)?;
        Ok(())
    }

    fn decode_argmax(&mut self, token: u32) -> Result<(u32, f32, bool)> {
        let id = self.forward_decode_argmax_gpu(token, false)?;
        Ok((id, 0.0, false))
    }

    fn decode_logits_slice(&mut self, token: u32) -> Result<&[f32]> {
        self.forward_decode_logits_slice(token, false)
    }

    fn reset_and_zeroize(&mut self) {
        self.kv.reset_and_zeroize();
    }
}
