//! Complete 48-logical-layer Metal execution graph for `thinkingmachines/Inkling-2-Mini`.
//!
//! Orchestrates all 24 physical layers across:
//!   - Prelude (0..6, 1 pass)
//!   - Loop Core (6..18, 3 passes reusing identical physical weights with Rank-64 controllers)
//!   - Coda (18..24, 1 pass)
//!
//! All dispatches for a forward step are encoded into a single Metal command buffer over
//! zero-copy `mmap` safetensors weights in Apple Silicon Unified Memory.

use gallop_metal::{
    AttnResParams, EmbedNormParams, FusedNormAttnResParams, InklingAttnParams, KernelDispatcher,
    KvFusedStoreParams, L2ClipParams, LoopCtrlParams, MatmulParams, MetalBuffer, MetalContext,
    Nvfp4MoeParams, QuantQ8Params, RmsNormParams, RouterParams, SconvParams,
};
use gallop_protocol::KvPrecision;
use gallop_weights::{ExpertQuantFormat, Inkling2Config, Inkling2ModelFiles};
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLDispatchType};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsMode {
    /// Skip output norm & `unembed` completely (used for intermediate prefill chunks!).
    None,
    /// Compute `unembed` logits ONLY for the last token in the batch (saves 31x–63x DRAM on final prefill chunk!).
    LastTokenOnly,
    /// Compute `unembed` logits for all tokens in the batch (used for DSpark B=8 verification).
    All,
}

#[derive(Debug, Error)]
pub enum ModelExecError {
    #[error("metal error: {0}")]
    Metal(#[from] gallop_metal::MetalError),
    #[error("weights error: {0}")]
    Weights(#[from] gallop_weights::WeightsError),
    #[error("batch size {0} exceeds scratch arena capacity {1}")]
    BatchTooLarge(usize, usize),
    #[error("context length {requested} exceeds maximum allocated window {max_context}")]
    ContextLimitExceeded { requested: usize, max_context: usize },
    #[error("invalid request: {0}")]
    InvalidRequest(String),
}

/// Lightweight L1 checkpoint for the active GPU arena: stores exact 40-layer SWA ring buffer
/// (`<= 160 MiB`) + 48-slot short-conv state (`3.83 MiB`), sharing the append-only Full KV buffer!
#[derive(Clone)]
pub struct SwaConvCheckpoint {
    pub pos: usize,
    pub swa_valid_frames: usize,
    pub swa_k: Vec<u16>,
    pub swa_v: Vec<u16>,
    pub conv_state: Vec<f32>,
    pub dspark_kv: Option<crate::dspark::DsparkKvSnapshot>,
}

impl SwaConvCheckpoint {
    pub fn byte_size(&self) -> usize {
        (self.swa_k.len() + self.swa_v.len()) * 2
            + self.conv_state.len() * 4
            + self.dspark_kv.as_ref().map_or(0, |d| d.byte_size())
    }

    pub fn zeroize(&mut self) {
        self.swa_k.fill(0);
        self.swa_v.fill(0);
        self.conv_state.fill(0.0);
        if let Some(d) = self.dspark_kv.as_mut() {
            d.zeroize();
        }
    }
}

/// Complete self-contained L2 (UMA) / L3 (NVMe) prefix snapshot for bit-exact multi-session
/// switching & instant cold-restart restore (~756 MiB for a 19,000-token Pi Agent prompt!).
#[derive(Clone)]
pub struct FullPrefixSnapshot {
    pub tokens: Vec<u32>,
    pub n_full_layers: usize,
    pub n_swa_layers: usize,
    pub swa_valid_frames: usize,
    pub kv_dim: usize,
    pub full_kv_q8: bool,
    pub full_k: Vec<u16>,
    pub full_v: Vec<u16>,
    pub full_k_q8: Vec<i8>,
    pub full_v_q8: Vec<i8>,
    pub full_k_scales: Vec<u16>,
    pub full_v_scales: Vec<u16>,
    pub swa_k: Vec<u16>,
    pub swa_v: Vec<u16>,
    pub conv_state: Vec<f32>,
    pub dspark_kv: Option<crate::dspark::DsparkKvSnapshot>,
}

impl FullPrefixSnapshot {
    pub fn byte_size(&self) -> usize {
        self.tokens.len() * 4
            + (self.full_k.len()
                + self.full_v.len()
                + self.full_k_scales.len()
                + self.full_v_scales.len()
                + self.swa_k.len()
                + self.swa_v.len())
                * 2
            + self.full_k_q8.len()
            + self.full_v_q8.len()
            + self.conv_state.len() * 4
            + self.dspark_kv.as_ref().map_or(0, |d| d.byte_size())
    }

    pub fn zeroize(&mut self) {
        self.tokens.fill(0);
        self.full_k.fill(0);
        self.full_v.fill(0);
        self.full_k_q8.fill(0);
        self.full_v_q8.fill(0);
        self.full_k_scales.fill(0);
        self.full_v_scales.fill(0);
        self.swa_k.fill(0);
        self.swa_v.fill(0);
        self.conv_state.fill(0.0);
        if let Some(d) = self.dspark_kv.as_mut() {
            d.zeroize();
        }
    }
}

/// Pre-allocated per-layer Hybrid KV (FP16 SWA + FP16 or Q8_0 Full) + short-conv state arena in Unified Memory.
pub struct HybridKvConvArena {
    /// 40 SWA logical layers: fixed power-of-two ring buffer in FP16.
    pub swa_k: MetalBuffer,
    pub swa_v: MetalBuffer,
    /// 8 Global Full-Attention logical layers: linear FP16 (`u16`) or Q8_0 (`i8`) KV buffer (`max_ctx` tokens).
    pub full_k: MetalBuffer,
    pub full_v: MetalBuffer,
    /// Per-head FP16 scales for Q8_0 Full KV (`[8, max_ctx, num_kv_heads]`, or tiny 64B dummy in FP16 mode).
    pub full_k_scales: MetalBuffer,
    pub full_v_scales: MetalBuffer,
    /// 48 logical slots x 3 frames x 6,656 channels (`K[1024], V[1024], attn[2304], ffn[2304]`).
    pub conv_states: MetalBuffer,
    /// Map cache_slot `0..48` -> index within `swa_*` (0..40) or `full_*` (0..8).
    pub slot_to_pool_idx: Vec<(bool, usize)>,
    pub swa_layer_stride_bytes: usize,
    pub full_layer_stride_bytes: usize,
    pub full_scale_layer_stride_bytes: usize,
    pub conv_slot_stride_bytes: usize,
    pub full_kv_q8: bool,
    pub num_kv_heads: usize,
    /// Power-of-two ring capacity `>= sliding_window_size + max_batch` so multi-token
    /// forward passes (`B = 2..2048`) NEVER overwrite live past SWA frames before attention reads them!
    pub swa_capacity: usize,
    pub max_full_tokens: usize,
    pub current_seq_len: usize,
}

impl HybridKvConvArena {
    pub fn allocate(
        ctx: &MetalContext,
        cfg: &Inkling2Config,
        max_full_tokens: usize,
        max_batch: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, ModelExecError> {
        let tc = &cfg.text_config;
        let sched = cfg.execution_schedule();
        let mut swa_idx = 0usize;
        let mut full_idx = 0usize;
        let mut slot_to_pool_idx = vec![(true, 0usize); cfg.total_logical_layers()];
        for visit in &sched {
            if visit.is_swa {
                slot_to_pool_idx[visit.cache_slot] = (true, swa_idx);
                swa_idx += 1;
            } else {
                slot_to_pool_idx[visit.cache_slot] = (false, full_idx);
                full_idx += 1;
            }
        }

        let kv_dim = tc.num_key_value_heads * tc.head_dim; // 1024
        let full_kv_q8 = kv_precision == KvPrecision::Q8_0;
        let swa_capacity = (tc.sliding_window_size + max_batch.max(8)).next_power_of_two();
        let swa_layer_stride_bytes = swa_capacity * kv_dim * 2; // FP16
        let full_layer_stride_bytes = if full_kv_q8 {
            max_full_tokens * kv_dim // Q8_0 int8 = 1 byte/elem (2x smaller!)
        } else {
            max_full_tokens * kv_dim * 2 // FP16
        };
        let full_scale_layer_stride_bytes = if full_kv_q8 {
            max_full_tokens * tc.num_key_value_heads * 2 // FP16 scale per (tok, kv_head)
        } else {
            0
        };
        let conv_channels = 2 * kv_dim + 2 * tc.hidden_size; // 6656
        let conv_slot_stride_bytes = (tc.sconv_kernel_size - 1) * conv_channels * 4; // F32

        let swa_k = ctx.alloc_buffer(swa_idx * swa_layer_stride_bytes)?;
        let swa_v = ctx.alloc_buffer(swa_idx * swa_layer_stride_bytes)?;
        let full_k = ctx.alloc_buffer(full_idx * full_layer_stride_bytes)?;
        let full_v = ctx.alloc_buffer(full_idx * full_layer_stride_bytes)?;
        let scale_bytes = (full_idx * full_scale_layer_stride_bytes).max(64);
        let full_k_scales = ctx.alloc_buffer(scale_bytes)?;
        let full_v_scales = ctx.alloc_buffer(scale_bytes)?;
        let conv_states = ctx.alloc_buffer(cfg.total_logical_layers() * conv_slot_stride_bytes)?;

        Ok(Self {
            swa_k,
            swa_v,
            full_k,
            full_v,
            full_k_scales,
            full_v_scales,
            conv_states,
            slot_to_pool_idx,
            swa_layer_stride_bytes,
            full_layer_stride_bytes,
            full_scale_layer_stride_bytes,
            conv_slot_stride_bytes,
            full_kv_q8,
            num_kv_heads: tc.num_key_value_heads,
            swa_capacity,
            max_full_tokens,
            current_seq_len: 0,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.swa_k.len
            + self.swa_v.len
            + self.full_k.len
            + self.full_v.len
            + self.full_k_scales.len
            + self.full_v_scales.len
            + self.conv_states.len
    }

    pub fn reset_and_zeroize(&mut self) {
        self.swa_k.zeroize();
        self.swa_v.zeroize();
        self.full_k.zeroize();
        self.full_v.zeroize();
        self.full_k_scales.zeroize();
        self.full_v_scales.zeroize();
        self.conv_states.zeroize();
        self.current_seq_len = 0;
    }

    /// O(1) rollback pointer for speculative decoding rejection (no KV buffer copy needed).
    pub fn rewind_to(&mut self, new_seq_len: usize) {
        self.current_seq_len = new_seq_len.min(self.current_seq_len);
    }

    /// Capture lightweight CPU snapshot of the 48-slot short-conv state for Radix Prefix Cache.
    pub fn snapshot_conv_state(&self) -> Vec<f32> {
        self.conv_states.as_slice::<f32>().to_vec()
    }

    /// Restore short-conv state snapshot on a Radix Prefix Cache hit.
    pub fn restore_conv_state(&mut self, snap: &[f32]) {
        let dst = self.conv_states.as_mut_slice::<f32>();
        let n = dst.len().min(snap.len());
        dst[..n].copy_from_slice(&snap[..n]);
    }

    /// Capture bit-exact L1 checkpoint: active SWA live window frames (in logical order `start..pos`) + all 48 short-conv states!
    /// (Full KV is append-only in `kv_arena`, and only `<= swa_window` live SWA frames are saved regardless of `swa_capacity`!)
    pub fn capture_swa_conv(&self, swa_window: usize, kv_dim: usize) -> SwaConvCheckpoint {
        let pos = self.current_seq_len;
        let n_swa = self.swa_k.len / self.swa_layer_stride_bytes;
        let layer_u16 = self.swa_layer_stride_bytes / 2;
        let cap = self.swa_capacity;
        let valid_frames = pos.min(swa_window);
        let start = pos - valid_frames;
        let start_slot = start % cap;
        let first_part = valid_frames.min(cap - start_slot);
        let second_part = valid_frames - first_part;

        let k_all = self.swa_k.as_slice::<u16>();
        let v_all = self.swa_v.as_slice::<u16>();

        let mut swa_k = Vec::with_capacity(n_swa * valid_frames * kv_dim);
        let mut swa_v = Vec::with_capacity(n_swa * valid_frames * kv_dim);
        for l in 0..n_swa {
            let l_base = l * layer_u16;
            if first_part > 0 {
                let s0 = l_base + start_slot * kv_dim;
                let n0 = first_part * kv_dim;
                swa_k.extend_from_slice(&k_all[s0..s0 + n0]);
                swa_v.extend_from_slice(&v_all[s0..s0 + n0]);
            }
            if second_part > 0 {
                let n1 = second_part * kv_dim;
                swa_k.extend_from_slice(&k_all[l_base..l_base + n1]);
                swa_v.extend_from_slice(&v_all[l_base..l_base + n1]);
            }
        }
        SwaConvCheckpoint {
            pos,
            swa_valid_frames: valid_frames,
            swa_k,
            swa_v,
            conv_state: self.snapshot_conv_state(),
            dspark_kv: None,
        }
    }

    /// Restore bit-exact L1 checkpoint (live SWA frames back into their exact `% swa_capacity` ring slots + short-conv + seq_len).
    pub fn restore_swa_conv(&mut self, ckpt: &SwaConvCheckpoint, _swa_window: usize, kv_dim: usize) {
        let pos = ckpt.pos;
        let valid_frames = ckpt.swa_valid_frames;
        let n_swa = self.swa_k.len / self.swa_layer_stride_bytes;
        let layer_u16 = self.swa_layer_stride_bytes / 2;
        let cap = self.swa_capacity;
        let start = pos - valid_frames;
        let start_slot = start % cap;
        let first_part = valid_frames.min(cap - start_slot);
        let second_part = valid_frames - first_part;
        let copy_u16 = valid_frames * kv_dim;

        let k_dst = self.swa_k.as_mut_slice::<u16>();
        let v_dst = self.swa_v.as_mut_slice::<u16>();
        for l in 0..n_swa {
            let l_base = l * layer_u16;
            let src_base = l * copy_u16;
            if first_part > 0 {
                let d0 = l_base + start_slot * kv_dim;
                let n0 = first_part * kv_dim;
                k_dst[d0..d0 + n0].copy_from_slice(&ckpt.swa_k[src_base..src_base + n0]);
                v_dst[d0..d0 + n0].copy_from_slice(&ckpt.swa_v[src_base..src_base + n0]);
            }
            if second_part > 0 {
                let n0 = first_part * kv_dim;
                let n1 = second_part * kv_dim;
                k_dst[l_base..l_base + n1]
                    .copy_from_slice(&ckpt.swa_k[src_base + n0..src_base + n0 + n1]);
                v_dst[l_base..l_base + n1]
                    .copy_from_slice(&ckpt.swa_v[src_base + n0..src_base + n0 + n1]);
            }
        }
        self.restore_conv_state(&ckpt.conv_state);
        self.current_seq_len = pos;
    }

    /// Capture a complete self-contained L2/L3 prefix snapshot (`Full KV + SWA KV + Conv`)
    /// for multi-session switching (~3.5 ms in UMA) and persistent NVMe SSD caching!
    pub fn capture_full_snapshot(
        &self,
        tokens: &[u32],
        swa_window: usize,
        kv_dim: usize,
    ) -> FullPrefixSnapshot {
        let pos = tokens.len().min(self.current_seq_len);
        let n_full = self.full_k.len / self.full_layer_stride_bytes;

        let (full_k, full_v, full_k_q8, full_v_q8, full_k_scales, full_v_scales) = if self.full_kv_q8 {
            let full_layer_i8 = self.full_layer_stride_bytes;
            let full_copy_i8 = pos * kv_dim;
            let fk_all = self.full_k.as_slice::<i8>();
            let fv_all = self.full_v.as_slice::<i8>();
            let mut qk = Vec::with_capacity(n_full * full_copy_i8);
            let mut qv = Vec::with_capacity(n_full * full_copy_i8);
            for l in 0..n_full {
                let off = l * full_layer_i8;
                qk.extend_from_slice(&fk_all[off..off + full_copy_i8]);
                qv.extend_from_slice(&fv_all[off..off + full_copy_i8]);
            }
            let sc_layer_u16 = self.full_scale_layer_stride_bytes / 2;
            let sc_copy_u16 = pos * self.num_kv_heads;
            let ks_all = self.full_k_scales.as_slice::<u16>();
            let vs_all = self.full_v_scales.as_slice::<u16>();
            let mut ks = Vec::with_capacity(n_full * sc_copy_u16);
            let mut vs = Vec::with_capacity(n_full * sc_copy_u16);
            for l in 0..n_full {
                let off = l * sc_layer_u16;
                ks.extend_from_slice(&ks_all[off..off + sc_copy_u16]);
                vs.extend_from_slice(&vs_all[off..off + sc_copy_u16]);
            }
            (Vec::new(), Vec::new(), qk, qv, ks, vs)
        } else {
            let full_layer_u16 = self.full_layer_stride_bytes / 2;
            let full_copy_u16 = pos * kv_dim;
            let fk_all = self.full_k.as_slice::<u16>();
            let fv_all = self.full_v.as_slice::<u16>();
            let mut fk = Vec::with_capacity(n_full * full_copy_u16);
            let mut fv = Vec::with_capacity(n_full * full_copy_u16);
            for l in 0..n_full {
                let off = l * full_layer_u16;
                fk.extend_from_slice(&fk_all[off..off + full_copy_u16]);
                fv.extend_from_slice(&fv_all[off..off + full_copy_u16]);
            }
            (fk, fv, Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let n_swa = self.swa_k.len / self.swa_layer_stride_bytes;
        let swa_ckpt = self.capture_swa_conv(swa_window, kv_dim);

        FullPrefixSnapshot {
            tokens: tokens[..pos].to_vec(),
            n_full_layers: n_full,
            n_swa_layers: n_swa,
            swa_valid_frames: swa_ckpt.swa_valid_frames,
            kv_dim,
            full_kv_q8: self.full_kv_q8,
            full_k,
            full_v,
            full_k_q8,
            full_v_q8,
            full_k_scales,
            full_v_scales,
            swa_k: swa_ckpt.swa_k,
            swa_v: swa_ckpt.swa_v,
            conv_state: swa_ckpt.conv_state,
            dspark_kv: None,
        }
    }

    /// Restore a complete self-contained L2/L3 prefix snapshot directly into the GPU KV arena (~3.5 ms!).
    pub fn restore_full_snapshot(&mut self, snap: &FullPrefixSnapshot, _swa_window: usize) -> bool {
        let pos = snap.tokens.len();
        if pos > self.max_full_tokens || snap.full_kv_q8 != self.full_kv_q8 {
            return false;
        }
        let n_full = self.full_k.len / self.full_layer_stride_bytes;
        let n_swa = self.swa_k.len / self.swa_layer_stride_bytes;
        if snap.n_full_layers != n_full || snap.n_swa_layers != n_swa {
            return false;
        }
        if self.full_kv_q8 {
            let full_layer_i8 = self.full_layer_stride_bytes;
            let full_copy_i8 = pos * snap.kv_dim;
            let sc_layer_u16 = self.full_scale_layer_stride_bytes / 2;
            let sc_copy_u16 = pos * self.num_kv_heads;
            if snap.full_k_q8.len() != n_full * full_copy_i8
                || snap.full_v_q8.len() != n_full * full_copy_i8
                || snap.full_k_scales.len() != n_full * sc_copy_u16
                || snap.full_v_scales.len() != n_full * sc_copy_u16
            {
                return false;
            }
            let fk_dst = self.full_k.as_mut_slice::<i8>();
            let fv_dst = self.full_v.as_mut_slice::<i8>();
            let ks_dst = self.full_k_scales.as_mut_slice::<u16>();
            let vs_dst = self.full_v_scales.as_mut_slice::<u16>();
            for l in 0..n_full {
                let d_off = l * full_layer_i8;
                let s_off = l * full_copy_i8;
                fk_dst[d_off..d_off + full_copy_i8]
                    .copy_from_slice(&snap.full_k_q8[s_off..s_off + full_copy_i8]);
                fv_dst[d_off..d_off + full_copy_i8]
                    .copy_from_slice(&snap.full_v_q8[s_off..s_off + full_copy_i8]);
                let sd_off = l * sc_layer_u16;
                let ss_off = l * sc_copy_u16;
                ks_dst[sd_off..sd_off + sc_copy_u16]
                    .copy_from_slice(&snap.full_k_scales[ss_off..ss_off + sc_copy_u16]);
                vs_dst[sd_off..sd_off + sc_copy_u16]
                    .copy_from_slice(&snap.full_v_scales[ss_off..ss_off + sc_copy_u16]);
            }
        } else {
            let full_layer_u16 = self.full_layer_stride_bytes / 2;
            let full_copy_u16 = pos * snap.kv_dim;
            if snap.full_k.len() != n_full * full_copy_u16 || snap.full_v.len() != n_full * full_copy_u16 {
                return false;
            }
            let fk_dst = self.full_k.as_mut_slice::<u16>();
            let fv_dst = self.full_v.as_mut_slice::<u16>();
            for l in 0..n_full {
                let dst_off = l * full_layer_u16;
                let src_off = l * full_copy_u16;
                fk_dst[dst_off..dst_off + full_copy_u16]
                    .copy_from_slice(&snap.full_k[src_off..src_off + full_copy_u16]);
                fv_dst[dst_off..dst_off + full_copy_u16]
                    .copy_from_slice(&snap.full_v[src_off..src_off + full_copy_u16]);
            }
        }

        let swa_layer_u16 = self.swa_layer_stride_bytes / 2;
        let valid_frames = snap.swa_valid_frames;
        let swa_copy_u16 = valid_frames * snap.kv_dim;
        let cap = self.swa_capacity;
        let start = pos.saturating_sub(valid_frames);
        let start_slot = start % cap;
        let first_part = valid_frames.min(cap - start_slot);
        let second_part = valid_frames - first_part;
        let sk_dst = self.swa_k.as_mut_slice::<u16>();
        let sv_dst = self.swa_v.as_mut_slice::<u16>();
        for l in 0..n_swa {
            let l_base = l * swa_layer_u16;
            let src_base = l * swa_copy_u16;
            if first_part > 0 {
                let d0 = l_base + start_slot * snap.kv_dim;
                let n0 = first_part * snap.kv_dim;
                sk_dst[d0..d0 + n0].copy_from_slice(&snap.swa_k[src_base..src_base + n0]);
                sv_dst[d0..d0 + n0].copy_from_slice(&snap.swa_v[src_base..src_base + n0]);
            }
            if second_part > 0 {
                let n0 = first_part * snap.kv_dim;
                let n1 = second_part * snap.kv_dim;
                sk_dst[l_base..l_base + n1]
                    .copy_from_slice(&snap.swa_k[src_base + n0..src_base + n0 + n1]);
                sv_dst[l_base..l_base + n1]
                    .copy_from_slice(&snap.swa_v[src_base + n0..src_base + n0 + n1]);
            }
        }
        self.restore_conv_state(&snap.conv_state);
        self.current_seq_len = pos;
        true
    }

    /// Save the `k_draft` SWA ring slots at `(pre_pos + 1 ..= pre_pos + k_draft) % swa_capacity`
    /// before speculative verification so partial rejection restores ring frames bit-for-bit!
    pub fn backup_swa_slots(&self, pre_pos: usize, k_draft: usize, _swa_window: usize, kv_dim: usize) -> Vec<u16> {
        let n_swa = self.swa_k.len / self.swa_layer_stride_bytes;
        let frame_u16 = kv_dim; // FP16 elements per token frame
        let layer_u16 = self.swa_layer_stride_bytes / 2;
        let cap = self.swa_capacity;
        let k_all = self.swa_k.as_slice::<u16>();
        let v_all = self.swa_v.as_slice::<u16>();
        let mut out = Vec::with_capacity(n_swa * k_draft * frame_u16 * 2);
        for l in 0..n_swa {
            let l_base = l * layer_u16;
            for j in 1..=k_draft {
                let slot = (pre_pos + j) % cap;
                let off = l_base + slot * frame_u16;
                out.extend_from_slice(&k_all[off..off + frame_u16]);
                out.extend_from_slice(&v_all[off..off + frame_u16]);
            }
        }
        out
    }

    /// Restore rejected SWA ring slots `(pre_pos + accepted + 1 ..= pre_pos + k_draft) % swa_capacity` after speculative rejection.
    pub fn restore_swa_slots(
        &mut self,
        backup: &[u16],
        pre_pos: usize,
        accepted: usize,
        k_draft: usize,
        _swa_window: usize,
        kv_dim: usize,
    ) {
        if accepted >= k_draft {
            return;
        }
        let n_swa = self.swa_k.len / self.swa_layer_stride_bytes;
        let frame_u16 = kv_dim;
        let layer_u16 = self.swa_layer_stride_bytes / 2;
        let cap = self.swa_capacity;
        let k_all = self.swa_k.as_mut_slice::<u16>();
        let v_all = self.swa_v.as_mut_slice::<u16>();
        for l in 0..n_swa {
            let l_base = l * layer_u16;
            for j in (accepted + 1)..=k_draft {
                let slot = (pre_pos + j) % cap;
                let off = l_base + slot * frame_u16;
                let b_off = (l * k_draft + (j - 1)) * frame_u16 * 2;
                k_all[off..off + frame_u16].copy_from_slice(&backup[b_off..b_off + frame_u16]);
                v_all[off..off + frame_u16].copy_from_slice(&backup[b_off + frame_u16..b_off + 2 * frame_u16]);
            }
        }
    }
}

/// Reusable activation scratchpad in Unified Memory (zero per-step allocations).
pub struct ScratchArena {
    pub max_batch: usize,
    pub token_ids: MetalBuffer,
    pub tau: MetalBuffer,
    pub hidden_a: MetalBuffer,
    pub hidden_b: MetalBuffer,
    pub prelude_saved: MetalBuffer,
    /// Up to 12 normalized block states for AttnRes depth mixing `[12, max_batch, 2304]`.
    pub attn_res_stack: MetalBuffer,
    /// Previous loop pass normalized bank `[4, max_batch, 2304]` (bank blocks + bank_out).
    pub bank_stack: MetalBuffer,
    /// Cross-pass mixed messages `[4, max_batch, 2304]` (Q, K, V, MLP).
    pub cross_pass_msgs: MetalBuffer,
    /// Up to 4 mixed inputs `[4, max_batch, 2304]` (Q/K/V).
    pub mixed_inputs: MetalBuffer,
    pub ctrl_tmp: MetalBuffer,
    pub ctrl_inv_rms: MetalBuffer,
    pub ctrl_g_lat: MetalBuffer,
    pub router_scores: MetalBuffer,
    pub normed_q: MetalBuffer,
    pub normed_k: MetalBuffer,
    pub normed_v: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub k_buf: MetalBuffer,
    pub v_buf: MetalBuffer,
    pub k_conv_buf: MetalBuffer,
    pub v_conv_buf: MetalBuffer,
    pub dyn_taps_buf: MetalBuffer,
    pub dyn_taps_v_buf: MetalBuffer,
    pub r_buf: MetalBuffer,
    pub sinks_buf: MetalBuffer,
    pub attn_raw: MetalBuffer,
    pub attn_split_out: MetalBuffer,
    pub attn_split_lse: MetalBuffer,
    pub attn_gate: MetalBuffer,
    pub attn_proj: MetalBuffer,
    pub attn_sconv_out: MetalBuffer,
    pub ffn_inp: MetalBuffer,
    pub ffn_normed: MetalBuffer,
    pub router_ids: MetalBuffer,
    pub router_weights: MetalBuffer,
    pub moe_sorted_tok: MetalBuffer,
    pub moe_sorted_slot: MetalBuffer,
    pub moe_tile_meta: MetalBuffer,
    pub moe_num_tiles: MetalBuffer,
    pub moe_w2_slots: MetalBuffer,
    pub moe_inter: MetalBuffer,
    pub moe_out: MetalBuffer,
    pub ffn_sconv_out: MetalBuffer,
    /// Cross-pass packed 4-query buffers `[12][4 * 2304]` for layers 6..18.
    pub loop_msg_queries: MetalBuffer,
    /// Final logits `[max_batch, unpadded_vocab_size]` (F32).
    pub logits: MetalBuffer,
    pub dummy_zero: MetalBuffer,
    /// Captured hidden states for DSpark `target_layer_ids = [5, 23, 41, 48]`.
    pub dspark_taps: [MetalBuffer; 4],
    /// Per-token post-step conv-state snapshots (`8 * conv_states.len`) for bit-exact speculative rollback.
    pub conv_snaps: MetalBuffer,
}

impl ScratchArena {
    pub fn allocate(
        ctx: &MetalContext,
        cfg: &Inkling2Config,
        files: &Inkling2ModelFiles,
        max_batch: usize,
    ) -> Result<Self, ModelExecError> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size; // 2304
        let q_dim = tc.num_attention_heads * tc.head_dim; // 3072
        let kv_dim = tc.num_key_value_heads * tc.head_dim; // 1024
        let r_dim = tc.num_attention_heads * tc.d_rel; // 384

        // Pre-pack middle_cycle_cross_pass_queries + kv_queries into `[12, 4, 2304]` F32
        // matching Inkling2LoopModel: [q[2*i], kv[2*i], kv[2*i+1], q[2*i+1]] for core layer 6+i.
        let core_len = tc.loop_config.core_end - tc.loop_config.core_start;
        let q_bytes = files
            .main_weights
            .tensor_bytes("model.llm.middle_cycle_cross_pass_queries")?;
        let kv_bytes = files
            .main_weights
            .tensor_bytes("model.llm.middle_cycle_cross_pass_kv_queries")?;
        let q_f32: &[f32] = bytemuck::cast_slice(q_bytes);
        let kv_f32: &[f32] = bytemuck::cast_slice(kv_bytes);
        let mut packed_queries = Vec::with_capacity(core_len * 4 * h);
        for i in 0..core_len {
            packed_queries.extend_from_slice(&q_f32[(2 * i) * h..(2 * i + 1) * h]);
            packed_queries.extend_from_slice(&kv_f32[(2 * i) * h..(2 * i + 1) * h]);
            packed_queries.extend_from_slice(&kv_f32[(2 * i + 1) * h..(2 * i + 2) * h]);
            packed_queries.extend_from_slice(&q_f32[(2 * i + 1) * h..(2 * i + 2) * h]);
        }

        let b_h = max_batch * h * 4;
        Ok(Self {
            max_batch,
            token_ids: ctx.alloc_buffer(max_batch * 4)?,
            tau: ctx.alloc_buffer(max_batch * 4)?,
            hidden_a: ctx.alloc_buffer(b_h)?,
            hidden_b: ctx.alloc_buffer(b_h)?,
            prelude_saved: ctx.alloc_buffer(b_h)?,
            attn_res_stack: ctx.alloc_buffer(12 * b_h)?,
            bank_stack: ctx.alloc_buffer(4 * b_h)?,
            cross_pass_msgs: ctx.alloc_buffer(4 * b_h)?,
            mixed_inputs: ctx.alloc_buffer(4 * b_h)?,
            ctrl_tmp: ctx.alloc_buffer(b_h)?,
            ctrl_inv_rms: ctx.alloc_buffer(3 * max_batch * 256)?,
            ctrl_g_lat: ctx.alloc_buffer(3 * ((max_batch * tc.loop_config.gate_rank * 4 + 255) & !255))?,
            router_scores: ctx.alloc_buffer(max_batch * tc.n_routed_experts * 4)?,
            normed_q: ctx.alloc_buffer(b_h)?,
            normed_k: ctx.alloc_buffer(b_h)?,
            normed_v: ctx.alloc_buffer(b_h)?,
            q_buf: ctx.alloc_buffer(max_batch * q_dim * 4)?,
            k_buf: ctx.alloc_buffer(max_batch * kv_dim * 4)?,
            v_buf: ctx.alloc_buffer(max_batch * kv_dim * 4)?,
            k_conv_buf: ctx.alloc_buffer(max_batch * kv_dim * 4)?,
            v_conv_buf: ctx.alloc_buffer(max_batch * kv_dim * 4)?,
            dyn_taps_buf: ctx.alloc_buffer(max_batch * tc.num_key_value_heads * tc.sconv_kernel_size * 4)?,
            dyn_taps_v_buf: ctx.alloc_buffer(max_batch * tc.num_key_value_heads * tc.sconv_kernel_size * 4)?,
            r_buf: ctx.alloc_buffer(max_batch * r_dim * 4)?,
            sinks_buf: ctx.alloc_buffer(max_batch * tc.num_attention_heads * 4)?,
            attn_raw: ctx.alloc_buffer(max_batch * q_dim * 4)?,
            attn_split_out: ctx.alloc_buffer(8 * 256 * q_dim * 4)?,
            attn_split_lse: ctx.alloc_buffer(8 * 256 * tc.num_attention_heads * 8)?,
            attn_gate: ctx.alloc_buffer(max_batch * q_dim * 4)?,
            attn_proj: ctx.alloc_buffer(b_h)?,
            attn_sconv_out: ctx.alloc_buffer(b_h)?,
            ffn_inp: ctx.alloc_buffer(b_h)?,
            ffn_normed: ctx.alloc_buffer(b_h)?,
            router_ids: ctx.alloc_buffer(max_batch * tc.num_experts_per_tok * 4)?,
            router_weights: ctx.alloc_buffer(max_batch * tc.num_experts_per_tok * 4)?,
            moe_sorted_tok: ctx.alloc_buffer(max_batch * tc.num_experts_per_tok * 4)?,
            moe_sorted_slot: ctx.alloc_buffer(max_batch * tc.num_experts_per_tok * 4)?,
            moe_tile_meta: ctx.alloc_buffer(
                (max_batch * tc.num_experts_per_tok)
                    .min(tc.n_routed_experts + (max_batch * tc.num_experts_per_tok) / 8)
                    .max(1)
                    * 16,
            )?,
            moe_num_tiles: ctx.alloc_buffer(4)?,
            // Grouped prefill (n_tok >= 16) stores SLC-resident FP16; dedup (n_tok <= 15) uses FP32.
            moe_w2_slots: ctx.alloc_buffer(
                (max_batch * tc.num_experts_per_tok * h * 2)
                    .max(16 * tc.num_experts_per_tok * h * 4),
            )?,
            moe_inter: ctx.alloc_buffer(
                (max_batch * tc.num_experts_per_tok * tc.intermediate_size * 2)
                    .max(16 * tc.num_experts_per_tok * tc.intermediate_size * 4),
            )?,
            moe_out: ctx.alloc_buffer(b_h)?,
            ffn_sconv_out: ctx.alloc_buffer(b_h)?,
            loop_msg_queries: ctx.alloc_from_slice(&packed_queries)?,
            // LogitsMode::All is only used for speculative verification (B <= 8); cap at 16 rows (~8 MiB vs 1 GiB!).
            logits: ctx.alloc_buffer(max_batch.min(16) * tc.unpadded_vocab_size * 4)?,
            dummy_zero: ctx.alloc_buffer(4096)?,
            dspark_taps: [
                ctx.alloc_buffer(b_h)?,
                ctx.alloc_buffer(b_h)?,
                ctx.alloc_buffer(b_h)?,
                ctx.alloc_buffer(b_h)?,
            ],
            conv_snaps: {
                let conv_channels = 2 * kv_dim + 2 * h;
                let total_conv_bytes =
                    cfg.total_logical_layers() * (tc.sconv_kernel_size - 1) * conv_channels * 4;
                ctx.alloc_buffer(8 * total_conv_bytes)?
            },
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.hidden_a.len * 10 + self.attn_res_stack.len + self.logits.len + self.moe_inter.len
    }
}

/// Pre-resolved byte offsets into `weights_buf` for one physical layer (ZERO heap allocs/hash lookups per token!).
#[derive(Clone, Copy)]
struct CtrlOffsets {
    down: usize,
    gain: usize,
    forget: usize,
}

#[derive(Clone, Copy)]
struct PhysicalLayerOffsets {
    attn_res_query: Option<usize>,
    mlp_res_query: usize,
    attn_norm: usize,
    q_input_norm: usize,
    k_input_norm: usize,
    v_input_norm: usize,
    wq_du: usize,
    wk_dv: usize,
    wv_dv: usize,
    wr_du: usize,
    attn_sink_proj: usize,
    gate_attn: usize,
    k_sconv_proj: usize,
    k_sconv_w: usize,
    v_sconv_proj: usize,
    v_sconv_w: usize,
    q_l2_scale: usize,
    rel_l2_scale: usize,
    rel_logits_proj: usize,
    wo_ud: usize,
    attn_sconv_w: usize,
    mlp_norm: usize,
    gate_w: usize,
    gate_bias: usize,
    w13_w: usize,
    w13_s: usize,
    w13_amax: usize,
    w13_denom: usize,
    w2_w: usize,
    w2_s: usize,
    w2_amax: usize,
    w2_denom: usize,
    mlp_sconv_w: usize,
    ctrls: Option<[CtrlOffsets; 4]>, // [attn, k, v, mlp] for core layers 6..18
}

#[derive(Clone, Copy)]
struct GlobalOffsets {
    embed: usize,
    embed_norm: usize,
    attn_res_output_query: usize,
    norm: usize,
    unembed: usize,
}

#[derive(Clone, Copy)]
pub struct Q8TensorRef {
    pub data_off: usize,
    pub scale_off: usize,
}

#[derive(Clone, Copy)]
pub struct Q8LayerRefs {
    pub wq_du: Q8TensorRef,
    pub wk_dv: Q8TensorRef,
    pub wv_dv: Q8TensorRef,
    pub wr_du: Q8TensorRef,
    pub gate_attn: Q8TensorRef,
    pub wo_ud: Q8TensorRef,
}

/// Complete loaded Inkling 2 Mini Metal Model ready for zero-copy M2 Max execution.
pub struct Inkling2MetalModel {
    pub ctx: Arc<MetalContext>,
    pub files: Inkling2ModelFiles,
    /// Single zero-copy `MTLBuffer` wrapping the entire 20.5GB `model-00001-of-00001.safetensors` mmap!
    pub weights_buf: MetalBuffer,
    /// Optional zero-copy `MTLBuffer` wrapping `mtp.safetensors` (DSpark speculator).
    pub dspark_buf: Option<MetalBuffer>,
    /// Compact online-quantized Q8_0 buffers (~1.12 GiB total) for Attention + Unembed (1.88x less DRAM!).
    pub q8_data_buf: MetalBuffer,
    pub q8_scales_buf: MetalBuffer,
    pub q8_layers: Vec<Q8LayerRefs>,
    pub q8_unembed: Q8TensorRef,
    pub kv_arena: HybridKvConvArena,
    pub scratch: ScratchArena,
    /// When true, captures the 4 official DSpark target feature taps (`visits [5, 23, 41, 48]`)
    /// into `scratch.dspark_taps[0..4]` for every token in `forward()`.
    pub capture_dspark_taps: bool,
    pub dspark_tap_visits: [usize; 3],
    schedule: Vec<gallop_weights::LogicalLayerVisit>,
    global_offs: GlobalOffsets,
    layer_offs: Vec<PhysicalLayerOffsets>,
}

impl Inkling2MetalModel {
    pub fn embed_offset(&self) -> usize {
        self.global_offs.embed
    }
    pub fn embed_norm_offset(&self) -> usize {
        self.global_offs.embed_norm
    }
    pub fn unembed_offset(&self) -> usize {
        self.global_offs.unembed
    }
    pub fn load(
        ctx: Arc<MetalContext>,
        files: Inkling2ModelFiles,
        max_full_tokens: usize,
        max_batch: usize,
    ) -> Result<Self, ModelExecError> {
        Self::load_with_precision(ctx, files, max_full_tokens, max_batch, KvPrecision::Fp16)
    }

    pub fn load_with_precision(
        ctx: Arc<MetalContext>,
        files: Inkling2ModelFiles,
        max_full_tokens: usize,
        max_batch: usize,
        kv_precision: KvPrecision,
    ) -> Result<Self, ModelExecError> {
        let weights_buf = unsafe {
            ctx.wrap_mmap_no_copy(files.main_weights.as_ptr(), files.main_weights.byte_len())?
        };
        let dspark_buf = match &files.dspark_weights {
            Some(mtp) => Some(unsafe { ctx.wrap_mmap_no_copy(mtp.as_ptr(), mtp.byte_len())? }),
            None => None,
        };
        let kv_arena = HybridKvConvArena::allocate(&ctx, &files.config, max_full_tokens, max_batch, kv_precision)?;
        let scratch = ScratchArena::allocate(&ctx, &files.config, &files, max_batch)?;

        let off = |name: &str| -> usize {
            files
                .main_weights
                .get(name)
                .unwrap_or_else(|e| panic!("missing tensor {name}: {e}"))
                .file_offset
        };

        let tc = &files.config.text_config;
        let global_offs = GlobalOffsets {
            embed: off("model.llm.embed.weight"),
            embed_norm: off("model.llm.embed_norm.weight"),
            attn_res_output_query: off("model.llm.attn_res.output_query"),
            norm: off("model.llm.norm.weight"),
            unembed: off("model.llm.unembed.weight"),
        };

        let mut layer_offs = Vec::with_capacity(tc.num_hidden_layers);
        for il in 0..tc.num_hidden_layers {
            let p = format!("model.llm.layers.{il}");
            let is_swa = tc.local_layer_ids.contains(&il);
            let is_nvfp4 = matches!(files.expert_formats[il], ExpertQuantFormat::Nvfp4);
            let is_core = il >= tc.loop_config.core_start && il < tc.loop_config.core_end;

            let ctrls = if is_core {
                let names = ["attn", "k", "v", "mlp"];
                let mut arr = [CtrlOffsets { down: 0, gain: 0, forget: 0 }; 4];
                for (i, cn) in names.iter().enumerate() {
                    arr[i] = CtrlOffsets {
                        down: off(&format!("{p}.controllers.{cn}.down_weight")),
                        gain: off(&format!("{p}.controllers.{cn}.gain_weight")),
                        forget: off(&format!("{p}.controllers.{cn}.forget_weight")),
                    };
                }
                Some(arr)
            } else {
                None
            };

            layer_offs.push(PhysicalLayerOffsets {
                attn_res_query: if il > 0 { Some(off(&format!("model.llm.attn_res.attn_queries.{}", il - 1))) } else { None },
                mlp_res_query: off(&format!("model.llm.attn_res.mlp_queries.{il}")),
                attn_norm: if is_swa { off(&format!("{p}.attn_norm.weight")) } else { 0 },
                q_input_norm: if !is_swa { off(&format!("{p}.q_input_norm.weight")) } else { 0 },
                k_input_norm: if !is_swa { off(&format!("{p}.k_input_norm.weight")) } else { 0 },
                v_input_norm: if !is_swa { off(&format!("{p}.v_input_norm.weight")) } else { 0 },
                wq_du: off(&format!("{p}.attn.wq_du.weight")),
                wk_dv: off(&format!("{p}.attn.wk_dv.weight")),
                wv_dv: off(&format!("{p}.attn.wv_dv.weight")),
                wr_du: off(&format!("{p}.attn.wr_du.weight")),
                attn_sink_proj: off(&format!("{p}.attn.attn_sink_proj.weight")),
                gate_attn: off(&format!("{p}.attn.gate_attn.weight")),
                k_sconv_proj: if !is_swa { off(&format!("{p}.attn.k_sconv.weight_proj")) } else { 0 },
                k_sconv_w: if is_swa { off(&format!("{p}.attn.k_sconv.weight")) } else { off(&format!("{p}.attn.k_sconv.static_w")) },
                v_sconv_proj: if !is_swa { off(&format!("{p}.attn.v_sconv.weight_proj")) } else { 0 },
                v_sconv_w: if is_swa { off(&format!("{p}.attn.v_sconv.weight")) } else { off(&format!("{p}.attn.v_sconv.static_w")) },
                q_l2_scale: off(&format!("{p}.attn.q_l2_clip.scale")),
                rel_l2_scale: off(&format!("{p}.attn.rel_l2_clip.scale")),
                rel_logits_proj: off(&format!("{p}.attn.rel_logits_proj.proj")),
                wo_ud: off(&format!("{p}.attn.wo_ud.weight")),
                attn_sconv_w: off(&format!("{p}.attn_sconv.weight")),
                mlp_norm: off(&format!("{p}.mlp_norm.weight")),
                gate_w: off(&format!("{p}.mlp.gate.weight")),
                gate_bias: off(&format!("{p}.mlp.gate.bias")),
                w13_w: off(&format!("{p}.mlp.experts.w13_weight")),
                w13_s: off(&format!("{p}.mlp.experts.w13_weight_scale")),
                w13_amax: if is_nvfp4 { off(&format!("{p}.mlp.experts.w13_weight_amax")) } else { 0 },
                w13_denom: if is_nvfp4 { off(&format!("{p}.mlp.experts.w13_weight_outer_scale_denominator")) } else { 0 },
                w2_w: off(&format!("{p}.mlp.experts.w2_weight")),
                w2_s: off(&format!("{p}.mlp.experts.w2_weight_scale")),
                w2_amax: if is_nvfp4 { off(&format!("{p}.mlp.experts.w2_weight_amax")) } else { 0 },
                w2_denom: if is_nvfp4 { off(&format!("{p}.mlp.experts.w2_weight_outer_scale_denominator")) } else { 0 },
                mlp_sconv_w: off(&format!("{p}.mlp_sconv.weight")),
                ctrls,
            });
        }
        let schedule = files.config.execution_schedule();

        // Online GPU Q8_0 packing for Attention (24 physical layers) + Unembed (~1.12 GiB, ~12 ms on M2 Max!)
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let vocab = tc.unpadded_vocab_size;

        let mut data_cursor = 0usize;
        let mut scale_cursor = 0usize;
        let mut alloc_quant = |n: usize, k: usize, bytes_per_2: usize| -> Q8TensorRef {
            // Align each tensor to 256 bytes for optimal Apple Silicon cache-line coalescing
            data_cursor = (data_cursor + 255) & !255;
            scale_cursor = (scale_cursor + 255) & !255;
            let r = Q8TensorRef {
                data_off: data_cursor,
                scale_off: scale_cursor,
            };
            data_cursor += (n * k * bytes_per_2) / 2;
            scale_cursor += n * (k / 32) * 2;
            r
        };

        // Attention projections -> Q4_0 (4.5 bits/w = 0.77 GB active vs 1.37 GB Q8_0 -> 1.78x less Attn DRAM!)
        // Unembed (201K vocab)  -> Q8_0 (8.5 bits/w = 0.49 GB -> razor-sharp output logits!)
        let mut q8_layers = Vec::with_capacity(tc.num_hidden_layers);
        for _ in 0..tc.num_hidden_layers {
            q8_layers.push(Q8LayerRefs {
                wq_du: alloc_quant(q_dim, h, 1),
                wk_dv: alloc_quant(kv_dim, h, 1),
                wv_dv: alloc_quant(kv_dim, h, 1),
                wr_du: alloc_quant(r_dim, h, 1),
                gate_attn: alloc_quant(q_dim, h, 1),
                wo_ud: alloc_quant(h, q_dim, 1),
            });
        }
        let q8_unembed = alloc_quant(vocab, h, 2);

        let q8_data_buf = ctx.alloc_buffer(data_cursor)?;
        let q8_scales_buf = ctx.alloc_buffer(scale_cursor)?;
        {
            let disp = KernelDispatcher::new(&ctx);
            disp.run_sync(|enc| {
                for il in 0..tc.num_hidden_layers {
                    let lo = &layer_offs[il];
                    let ql = &q8_layers[il];
                    for (bf16_off, qr, n, k) in [
                        (lo.wq_du, ql.wq_du, q_dim, h),
                        (lo.wk_dv, ql.wk_dv, kv_dim, h),
                        (lo.wv_dv, ql.wv_dv, kv_dim, h),
                        (lo.wr_du, ql.wr_du, r_dim, h),
                        (lo.gate_attn, ql.gate_attn, q_dim, h),
                        (lo.wo_ud, ql.wo_ud, h, q_dim),
                    ] {
                        disp.encode_quantize_bf16_to_q4_0(
                            enc,
                            (&weights_buf, bf16_off),
                            (&q8_data_buf, qr.data_off),
                            (&q8_scales_buf, qr.scale_off),
                            QuantQ8Params { n: n as u32, k: k as u32 },
                        );
                    }
                }
                disp.encode_quantize_bf16_to_q8_0(
                    enc,
                    (&weights_buf, global_offs.unembed),
                    (&q8_data_buf, q8_unembed.data_off),
                    (&q8_scales_buf, q8_unembed.scale_off),
                    QuantQ8Params { n: vocab as u32, k: h as u32 },
                );
            });
        }

        Ok(Self {
            ctx,
            files,
            weights_buf,
            dspark_buf,
            q8_data_buf,
            q8_scales_buf,
            q8_layers,
            q8_unembed,
            kv_arena,
            scratch,
            capture_dspark_taps: false,
            dspark_tap_visits: [5, 23, 41],
            schedule,
            global_offs,
            layer_offs,
        })
    }

    /// Execute one full 48-logical-layer forward pass for `tokens` starting at `past_len`.
    /// - `LogitsMode::None`: returns empty slice (skips 0.92 GB/tok `unembed` during intermediate prefill chunks)
    /// - `LogitsMode::LastTokenOnly`: computes logits ONLY for `tokens[n_tok - 1]` (returns `[unpadded_vocab_size]`)
    /// - `LogitsMode::All`: returns `[n_tok * unpadded_vocab_size]`
    pub fn forward(&mut self, tokens: &[u32], logits_mode: LogitsMode) -> Result<&[f32], ModelExecError> {
        let n_tok = tokens.len();
        if n_tok == 0 || n_tok > self.scratch.max_batch {
            return Err(ModelExecError::BatchTooLarge(n_tok, self.scratch.max_batch));
        }

        let tc = &self.files.config.text_config;
        let past_len = self.kv_arena.current_seq_len;
        if past_len + n_tok > self.kv_arena.max_full_tokens {
            return Err(ModelExecError::ContextLimitExceeded {
                requested: past_len + n_tok,
                max_context: self.kv_arena.max_full_tokens,
            });
        }
        let h = tc.hidden_size;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let q_dim = tc.num_attention_heads * tc.head_dim;

        // Populate token IDs and log-length scaling factor tau[t] = 1 + alpha * ln(max(1, (pos+1)/floor))
        self.scratch.token_ids.as_mut_slice::<u32>()[..n_tok].copy_from_slice(tokens);
        {
            let tau_dst = self.scratch.tau.as_mut_slice::<f32>();
            for t in 0..n_tok {
                let pos = (past_len + t) as f32;
                let ratio = ((pos + 1.0) / tc.log_scaling_n_floor as f32).max(1.0);
                tau_dst[t] = 1.0 + tc.log_scaling_alpha * ratio.ln();
            }
        }

        let disp = KernelDispatcher::new(&self.ctx);
        let cb = self.ctx.new_command_buffer();
        let Some(enc) = cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        else {
            return Err(ModelExecError::InvalidRequest(
                "failed to create concurrent Metal compute encoder".into(),
            ));
        };

        // 0. Token Embedding + Embed RMSNorm -> scratch.hidden_a
        disp.encode_embed_rms_norm(
            &enc,
            &self.scratch.token_ids,
            (&self.weights_buf, self.global_offs.embed),
            (&self.weights_buf, self.global_offs.embed_norm),
            &self.scratch.hidden_a,
            EmbedNormParams {
                hidden_size: h as u32,
                num_tokens: n_tok as u32,
                eps: tc.rms_norm_eps,
            },
        );
        KernelDispatcher::barrier(&enc);

        let block_stride = n_tok * h * 4;
        let core_start = tc.loop_config.core_start;
        let mut n_blocks = 0usize; // committed AttnRes blocks in attn_res_stack[0..n_blocks]
        let mut prelude_n_blocks = 0usize;
        let mut bank_states = 0usize;
        let mut prev_pass = 0usize;

        // Execute all 48 logical layer visits in ONE Concurrent Metal command buffer!
        for visit in &self.schedule {
            let il = visit.physical_layer;
            let lo = &self.layer_offs[il];
            let ql = &self.q8_layers[il];
            let is_swa = visit.is_swa;

            // Capture raw unnormalized prelude right before entering core pass 0 (visit_idx == 6)
            if visit.visit_idx == core_start {
                prelude_n_blocks = n_blocks;
                disp.encode_copy(
                    &enc,
                    (&self.scratch.hidden_a, 0),
                    (&self.scratch.prelude_saved, 0),
                    (n_tok * h) as u32,
                );
            }

            // On transition into pass 1 or pass 2:
            // All bank_stack copies + bank_out norm are independent of each other!
            if visit.loop_pass > prev_pass {
                prev_pass = visit.loop_pass;
                let mut b_idx = 0usize;
                for src_b in (prelude_n_blocks + 1)..n_blocks {
                    disp.encode_copy(
                        &enc,
                        (&self.scratch.attn_res_stack, src_b * block_stride),
                        (&self.scratch.bank_stack, b_idx * block_stride),
                        (n_tok * h) as u32,
                    );
                    b_idx += 1;
                }
                disp.encode_rms_norm(
                    &enc,
                    (&self.scratch.hidden_a, 0),
                    (&self.scratch.dummy_zero, 0),
                    (&self.scratch.bank_stack, b_idx * block_stride),
                    RmsNormParams {
                        dim: h as u32,
                        num_rows: n_tok as u32,
                        eps: tc.rms_norm_eps,
                        has_gamma: 0,
                    },
                );
                bank_states = b_idx + 1;
                KernelDispatcher::barrier(&enc);

                // Restore raw prelude state and block count for the new pass
                disp.encode_copy(
                    &enc,
                    (&self.scratch.prelude_saved, 0),
                    (&self.scratch.hidden_a, 0),
                    (n_tok * h) as u32,
                );
                n_blocks = prelude_n_blocks;
                KernelDispatcher::barrier(&enc);
            }

            // Capture official DSpark target feature taps [5, 23, 41] before layer execution
            // (matches vLLM Inkling2LoopModel.forward: `if visit in aux_hidden_state_layers: append(stack[num_blocks])`)
            if self.capture_dspark_taps {
                let tv = self.dspark_tap_visits;
                let tap_slot = if visit.visit_idx == tv[0] {
                    Some(0usize)
                } else if visit.visit_idx == tv[1] {
                    Some(1usize)
                } else if visit.visit_idx == tv[2] {
                    Some(2usize)
                } else {
                    None
                };
                if let Some(tap_slot) = tap_slot {
                    disp.encode_copy(
                        &enc,
                        (&self.scratch.hidden_a, 0),
                        (&self.scratch.dspark_taps[tap_slot], 0),
                        (n_tok * h) as u32,
                    );
                }
            }

            // 1. TRIPLE/DOUBLE-FUSED: RMSNorm(hidden_a -> attn_res_stack[n_blocks]) + AttnRes Mix (+ Input RMSNorm!)
            // Eliminates up to 94 dispatches & 94 full-GPU barriers on the Attention entry path!
            let mut attn_q_already_normed = false;
            let (q_src_buf, q_src_off, mut k_src_off, mut v_src_off) = if let Some(aq_off) = lo.attn_res_query {
                if is_swa && !visit.has_cross_pass_ctrl {
                    // Triple-fused: norm(hidden_a) -> attn_res_stack + mix -> RMSNorm(attn_norm) -> normed_q!
                    disp.encode_fused_norm_attn_res_mix(
                        &enc,
                        (&self.scratch.hidden_a, 0),
                        &self.scratch.attn_res_stack,
                        (&self.weights_buf, aq_off),
                        (&self.weights_buf, lo.attn_norm),
                        &self.scratch.normed_q,
                        FusedNormAttnResParams {
                            hidden_size: h as u32,
                            num_states: (n_blocks + 1) as u32,
                            num_queries: 1,
                            num_tokens: n_tok as u32,
                            eps: tc.rms_norm_eps,
                            apply_out_norm: 1,
                        },
                    );
                    attn_q_already_normed = true;
                    (&self.scratch.mixed_inputs, 0, 0, 0)
                } else {
                    let n_q = if is_swa { 1u32 } else { 3u32 };
                    disp.encode_fused_norm_attn_res_mix(
                        &enc,
                        (&self.scratch.hidden_a, 0),
                        &self.scratch.attn_res_stack,
                        (&self.weights_buf, aq_off),
                        (&self.scratch.dummy_zero, 0),
                        &self.scratch.mixed_inputs,
                        FusedNormAttnResParams {
                            hidden_size: h as u32,
                            num_states: (n_blocks + 1) as u32,
                            num_queries: n_q,
                            num_tokens: n_tok as u32,
                            eps: tc.rms_norm_eps,
                            apply_out_norm: 0,
                        },
                    );
                    if is_swa {
                        (&self.scratch.mixed_inputs, 0, 0, 0)
                    } else {
                        (&self.scratch.mixed_inputs, 0, block_stride, 2 * block_stride)
                    }
                }
            } else {
                // Visit 0 only: run attn_res_stack[0] norm + normed_q norm CONCURRENTLY!
                disp.encode_rms_norm(
                    &enc,
                    (&self.scratch.hidden_a, 0),
                    (&self.scratch.dummy_zero, 0),
                    (&self.scratch.attn_res_stack, n_blocks * block_stride),
                    RmsNormParams {
                        dim: h as u32,
                        num_rows: n_tok as u32,
                        eps: tc.rms_norm_eps,
                        has_gamma: 0,
                    },
                );
                if is_swa && !visit.has_cross_pass_ctrl {
                    disp.encode_rms_norm(
                        &enc,
                        (&self.scratch.hidden_a, 0),
                        (&self.weights_buf, lo.attn_norm),
                        (&self.scratch.normed_q, 0),
                        RmsNormParams {
                            dim: h as u32,
                            num_rows: n_tok as u32,
                            eps: tc.rms_norm_eps,
                            has_gamma: 1,
                        },
                    );
                    attn_q_already_normed = true;
                }
                (&self.scratch.hidden_a, 0, 0, 0)
            };

            if visit.has_cross_pass_ctrl {
                let core_idx = il - core_start;
                let msg_q_off = core_idx * 4 * h * 4;
                disp.encode_attn_res_mix(
                    &enc,
                    &self.scratch.bank_stack,
                    (&self.scratch.loop_msg_queries, msg_q_off),
                    &self.scratch.cross_pass_msgs,
                    AttnResParams {
                        hidden_size: h as u32,
                        num_states: bank_states as u32,
                        num_queries: 4,
                        num_tokens: n_tok as u32,
                    },
                );
            }
            KernelDispatcher::barrier(&enc);

            // 1b. Cross-pass Rank-64 message controllers (3-way concurrent waves: 3 barriers vs 9!)
            if visit.has_cross_pass_ctrl {
                let Some(ctrls) = lo.ctrls else {
                    return Err(ModelExecError::InvalidRequest(
                        "missing core layer controllers for cross-pass visit".into(),
                    ));
                };
                let ctrl_params = LoopCtrlParams {
                    hidden_size: h as u32,
                    rank: tc.loop_config.gate_rank as u32,
                    num_tokens: n_tok as u32,
                    eps: tc.rms_norm_eps,
                };
                let (k_dst_off, v_dst_off) = if is_swa {
                    (block_stride, 2 * block_stride)
                } else {
                    (k_src_off, v_src_off)
                };
                let inv_stride = ((n_tok * 8 + 255) & !255).max(256);
                let glat_stride = (n_tok * tc.loop_config.gate_rank * 4 + 255) & !255;
                disp.encode_loop_ctrl_triple_concurrent(
                    &enc,
                    [
                        (
                            (q_src_buf, k_src_off),
                            (&self.scratch.cross_pass_msgs, block_stride),
                            (&self.weights_buf, ctrls[1].down),
                            (&self.weights_buf, ctrls[1].gain),
                            (&self.weights_buf, ctrls[1].forget),
                            (q_src_buf, k_dst_off),
                        ),
                        (
                            (q_src_buf, v_src_off),
                            (&self.scratch.cross_pass_msgs, 2 * block_stride),
                            (&self.weights_buf, ctrls[2].down),
                            (&self.weights_buf, ctrls[2].gain),
                            (&self.weights_buf, ctrls[2].forget),
                            (q_src_buf, v_dst_off),
                        ),
                        (
                            (q_src_buf, q_src_off),
                            (&self.scratch.cross_pass_msgs, 0),
                            (&self.weights_buf, ctrls[0].down),
                            (&self.weights_buf, ctrls[0].gain),
                            (&self.weights_buf, ctrls[0].forget),
                            (q_src_buf, q_src_off),
                        ),
                    ],
                    &self.scratch.ctrl_inv_rms,
                    &self.scratch.ctrl_g_lat,
                    inv_stride,
                    glat_stride,
                    ctrl_params,
                );
                KernelDispatcher::barrier(&enc);
                k_src_off = k_dst_off;
                v_src_off = v_dst_off;
            }

            // 2. Input RMSNorm for Q/K/V (skipped when triple-fused above!)
            if !attn_q_already_normed {
                if is_swa {
                    for (src_off, dst_buf) in [
                        (q_src_off, &self.scratch.normed_q),
                        (k_src_off, &self.scratch.normed_k),
                        (v_src_off, &self.scratch.normed_v),
                    ] {
                        disp.encode_rms_norm(
                            &enc,
                            (q_src_buf, src_off),
                            (&self.weights_buf, lo.attn_norm),
                            (dst_buf, 0),
                            RmsNormParams {
                                dim: h as u32,
                                num_rows: n_tok as u32,
                                eps: tc.rms_norm_eps,
                                has_gamma: 1,
                            },
                        );
                    }
                } else {
                    for (src_off, dst_buf, norm_off) in [
                        (q_src_off, &self.scratch.normed_q, lo.q_input_norm),
                        (k_src_off, &self.scratch.normed_k, lo.k_input_norm),
                        (v_src_off, &self.scratch.normed_v, lo.v_input_norm),
                    ] {
                        disp.encode_rms_norm(
                            &enc,
                            (q_src_buf, src_off),
                            (&self.weights_buf, norm_off),
                            (dst_buf, 0),
                            RmsNormParams {
                                dim: h as u32,
                                num_rows: n_tok as u32,
                                eps: tc.rms_norm_eps,
                                has_gamma: 1,
                            },
                        );
                    }
                }
                KernelDispatcher::barrier(&enc);
            }

            let distinct_qkv = !is_swa || visit.has_cross_pass_ctrl;
            let k_in_norm = if distinct_qkv { &self.scratch.normed_k } else { &self.scratch.normed_q };
            let v_in_norm = if distinct_qkv { &self.scratch.normed_v } else { &self.scratch.normed_q };

            // 3. ALL 6-8 Attention Projections RUN 100% CONCURRENTLY across all 38 M2 Max cores (Q4_0 = 1.78x less DRAM!)
            disp.encode_matmul_q4_0(
                &enc,
                (&self.scratch.normed_q, 0),
                (&self.q8_data_buf, ql.wq_du.data_off),
                (&self.q8_scales_buf, ql.wq_du.scale_off),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.q_buf, 0),
                MatmulParams { m: n_tok as u32, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
            );
            disp.encode_matmul_q4_0(
                &enc,
                (k_in_norm, 0),
                (&self.q8_data_buf, ql.wk_dv.data_off),
                (&self.q8_scales_buf, ql.wk_dv.scale_off),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.k_buf, 0),
                MatmulParams { m: n_tok as u32, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
            );
            disp.encode_matmul_q4_0(
                &enc,
                (v_in_norm, 0),
                (&self.q8_data_buf, ql.wv_dv.data_off),
                (&self.q8_scales_buf, ql.wv_dv.scale_off),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.v_buf, 0),
                MatmulParams { m: n_tok as u32, n: kv_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
            );
            disp.encode_matmul_q4_0(
                &enc,
                (&self.scratch.normed_q, 0),
                (&self.q8_data_buf, ql.wr_du.data_off),
                (&self.q8_scales_buf, ql.wr_du.scale_off),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.r_buf, 0),
                MatmulParams {
                    m: n_tok as u32,
                    n: (tc.num_attention_heads * tc.d_rel) as u32,
                    k: h as u32,
                    has_bias: 0,
                    softcap: 0.0,
                },
            );
            disp.encode_matmul_bf16(
                &enc,
                (&self.scratch.normed_q, 0),
                (&self.weights_buf, lo.attn_sink_proj),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.sinks_buf, 0),
                MatmulParams {
                    m: n_tok as u32,
                    n: tc.num_attention_heads as u32,
                    k: h as u32,
                    has_bias: 0,
                    softcap: 0.0,
                },
            );
            disp.encode_matmul_q4_0(
                &enc,
                (&self.scratch.normed_q, 0),
                (&self.q8_data_buf, ql.gate_attn.data_off),
                (&self.q8_scales_buf, ql.gate_attn.scale_off),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.attn_gate, 0),
                MatmulParams { m: n_tok as u32, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
            );
            if !is_swa {
                disp.encode_matmul_bf16(
                    &enc,
                    (k_in_norm, 0),
                    (&self.weights_buf, lo.k_sconv_proj),
                    (&self.scratch.dummy_zero, 0),
                    (&self.scratch.dyn_taps_buf, 0),
                    MatmulParams {
                        m: n_tok as u32,
                        n: (tc.num_key_value_heads * tc.sconv_kernel_size) as u32,
                        k: h as u32,
                        has_bias: 0,
                        softcap: 0.0,
                    },
                );
                disp.encode_matmul_bf16(
                    &enc,
                    (v_in_norm, 0),
                    (&self.weights_buf, lo.v_sconv_proj),
                    (&self.scratch.dummy_zero, 0),
                    (&self.scratch.dyn_taps_v_buf, 0),
                    MatmulParams {
                        m: n_tok as u32,
                        n: (tc.num_key_value_heads * tc.sconv_kernel_size) as u32,
                        k: h as u32,
                        has_bias: 0,
                        softcap: 0.0,
                    },
                );
            }
            KernelDispatcher::barrier(&enc);

            // 4. Sconvs (K, V) + Q/R L2 Clips RUN 4-WAY CONCURRENTLY!
            let conv_slot_base = visit.cache_slot * self.kv_arena.conv_slot_stride_bytes;
            let conv_k_off = conv_slot_base;
            let conv_v_off = conv_slot_base + 3 * kv_dim * 4;
            let conv_attn_off = conv_v_off + 3 * kv_dim * 4;
            let conv_ffn_off = conv_attn_off + 3 * h * 4;

            let save_snaps = u32::from(logits_mode == LogitsMode::All && n_tok >= 2 && n_tok <= 8);
            let snap_stride_f32 = (self.kv_arena.conv_states.len / 4) as u32;

            disp.encode_sconv_k4(
                &enc,
                &self.scratch.k_buf,
                (&self.weights_buf, lo.k_sconv_w),
                &self.scratch.dyn_taps_buf,
                (&self.kv_arena.conv_states, conv_k_off),
                &self.scratch.k_conv_buf,
                &self.scratch.dummy_zero,
                (&self.scratch.conv_snaps, conv_k_off),
                SconvParams {
                    channels: kv_dim as u32,
                    num_tokens: n_tok as u32,
                    num_heads: tc.num_key_value_heads as u32,
                    has_dynamic: u32::from(!is_swa),
                    static_flipped: u32::from(!is_swa),
                    add_residual: 0,
                    save_snaps,
                    snap_stride_f32,
                },
            );
            disp.encode_sconv_k4(
                &enc,
                &self.scratch.v_buf,
                (&self.weights_buf, lo.v_sconv_w),
                &self.scratch.dyn_taps_v_buf,
                (&self.kv_arena.conv_states, conv_v_off),
                &self.scratch.v_conv_buf,
                &self.scratch.dummy_zero,
                (&self.scratch.conv_snaps, conv_v_off),
                SconvParams {
                    channels: kv_dim as u32,
                    num_tokens: n_tok as u32,
                    num_heads: tc.num_key_value_heads as u32,
                    has_dynamic: u32::from(!is_swa),
                    static_flipped: u32::from(!is_swa),
                    add_residual: 0,
                    save_snaps,
                    snap_stride_f32,
                },
            );
            disp.encode_l2_clip_scale(
                &enc,
                &self.scratch.q_buf,
                (&self.weights_buf, lo.q_l2_scale),
                &self.scratch.tau,
                L2ClipParams {
                    head_dim: tc.head_dim as u32,
                    num_heads: tc.num_attention_heads as u32,
                    num_tokens: n_tok as u32,
                    threshold: tc.qk_l2_clip_threshold,
                    has_scale: 1,
                    apply_tau: u32::from(!is_swa),
                },
            );
            disp.encode_l2_clip_scale(
                &enc,
                &self.scratch.r_buf,
                (&self.weights_buf, lo.rel_l2_scale),
                &self.scratch.tau,
                L2ClipParams {
                    head_dim: tc.d_rel as u32,
                    num_heads: tc.num_attention_heads as u32,
                    num_tokens: n_tok as u32,
                    threshold: tc.rel_l2_clip_threshold,
                    has_scale: 1,
                    apply_tau: u32::from(!is_swa),
                },
            );
            KernelDispatcher::barrier(&enc);

            // 5+6. Fused K L2-Clip + V RMSNorm + Hybrid KV Cache Store (FP16 for SWA, FP16 or Q8_0 for 8 Full layers!)
            let (slot_is_swa, pool_idx) = self.kv_arena.slot_to_pool_idx[visit.cache_slot];
            let use_q8_full = !slot_is_swa && self.kv_arena.full_kv_q8;
            let (k_cache_buf, v_cache_buf, kv_off, kv_cap) = if slot_is_swa {
                (
                    &self.kv_arena.swa_k,
                    &self.kv_arena.swa_v,
                    pool_idx * self.kv_arena.swa_layer_stride_bytes,
                    self.kv_arena.swa_capacity,
                )
            } else {
                (
                    &self.kv_arena.full_k,
                    &self.kv_arena.full_v,
                    pool_idx * self.kv_arena.full_layer_stride_bytes,
                    self.kv_arena.max_full_tokens,
                )
            };
            let store_params = KvFusedStoreParams {
                num_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                is_swa: u32::from(slot_is_swa),
                kv_capacity: kv_cap as u32,
                past_len: past_len as u32,
                num_tokens: n_tok as u32,
                k_clip_threshold: tc.qk_l2_clip_threshold,
                v_norm_eps: tc.rms_norm_eps,
            };

            if use_q8_full {
                let sc_off = pool_idx * self.kv_arena.full_scale_layer_stride_bytes;
                disp.encode_kv_clip_norm_store_q8(
                    &enc,
                    &self.scratch.k_conv_buf,
                    &self.scratch.v_conv_buf,
                    (k_cache_buf, kv_off),
                    (&self.kv_arena.full_k_scales, sc_off),
                    (v_cache_buf, kv_off),
                    (&self.kv_arena.full_v_scales, sc_off),
                    store_params,
                );
            } else {
                disp.encode_kv_clip_norm_store_fp16(
                    &enc,
                    &self.scratch.k_conv_buf,
                    &self.scratch.v_conv_buf,
                    (k_cache_buf, kv_off),
                    (v_cache_buf, kv_off),
                    store_params,
                );
            }
            KernelDispatcher::barrier(&enc);

            let attn_params = InklingAttnParams {
                num_heads: tc.num_attention_heads as u32,
                num_kv_heads: tc.num_key_value_heads as u32,
                head_dim: tc.head_dim as u32,
                d_rel: tc.d_rel as u32,
                rel_extent: tc.rel_extent as u32,
                sliding_window: tc.sliding_window_size as u32,
                is_swa: u32::from(slot_is_swa),
                kv_capacity: kv_cap as u32,
                past_len: past_len as u32,
                num_tokens: n_tok as u32,
                scale: 1.0f32 / (tc.head_dim as f32).sqrt(),
            };

            // 6b+7a. Relative-Position Zero-Sink GQA Attention with Fused Sigmoid Gate!
            let gate_fused = if use_q8_full {
                let sc_off = pool_idx * self.kv_arena.full_scale_layer_stride_bytes;
                disp.encode_inkling_gqa_attention_q8_gated(
                    &enc,
                    &self.scratch.q_buf,
                    &self.scratch.r_buf,
                    &self.scratch.sinks_buf,
                    (&self.weights_buf, lo.rel_logits_proj),
                    (k_cache_buf, kv_off),
                    (&self.kv_arena.full_k_scales, sc_off),
                    (v_cache_buf, kv_off),
                    (&self.kv_arena.full_v_scales, sc_off),
                    &self.scratch.attn_split_out,
                    &self.scratch.attn_split_lse,
                    Some(&self.scratch.attn_gate),
                    &self.scratch.dummy_zero,
                    &self.scratch.attn_raw,
                    attn_params,
                );
                true
            } else {
                disp.encode_inkling_gqa_attention_splitk_gated(
                    &enc,
                    &self.scratch.q_buf,
                    &self.scratch.r_buf,
                    &self.scratch.sinks_buf,
                    (&self.weights_buf, lo.rel_logits_proj),
                    (k_cache_buf, kv_off),
                    (v_cache_buf, kv_off),
                    &self.scratch.attn_split_out,
                    &self.scratch.attn_split_lse,
                    Some(&self.scratch.attn_gate),
                    &self.scratch.attn_raw,
                    attn_params,
                )
            };
            KernelDispatcher::barrier(&enc);

            if !gate_fused {
                disp.encode_sigmoid_mul_inplace(
                    &enc,
                    &self.scratch.attn_raw,
                    &self.scratch.attn_gate,
                    (n_tok * q_dim) as u32,
                );
                KernelDispatcher::barrier(&enc);
            }

            disp.encode_matmul_q4_0(
                &enc,
                (&self.scratch.attn_raw, 0),
                (&self.q8_data_buf, ql.wo_ud.data_off),
                (&self.q8_scales_buf, ql.wo_ud.scale_off),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.attn_proj, 0),
                MatmulParams { m: n_tok as u32, n: h as u32, k: q_dim as u32, has_bias: 0, softcap: 0.0 },
            );
            KernelDispatcher::barrier(&enc);

            // Fused attn_sconv + residual boundary (eliminates 40 add_inplace dispatches & barriers!)
            let add_attn_res = il % tc.n_layers_per_attn_res_block != 0;
            if !add_attn_res {
                n_blocks = (n_blocks + 1).min(11);
            }
            disp.encode_sconv_k4(
                &enc,
                &self.scratch.attn_proj,
                (&self.weights_buf, lo.attn_sconv_w),
                &self.scratch.dummy_zero,
                (&self.kv_arena.conv_states, conv_attn_off),
                &self.scratch.attn_sconv_out,
                &self.scratch.hidden_a,
                (&self.scratch.conv_snaps, conv_attn_off),
                SconvParams {
                    channels: h as u32,
                    num_tokens: n_tok as u32,
                    num_heads: 1,
                    has_dynamic: 0,
                    static_flipped: 0,
                    add_residual: u32::from(add_attn_res),
                    save_snaps,
                    snap_stride_f32,
                },
            );
            KernelDispatcher::barrier(&enc);

            // 8. TRIPLE/DOUBLE-FUSED MoE Sublayer Entry: RMSNorm(attn_sconv_out -> attn_res_stack) + AttnRes Mix (+ MLP RMSNorm!)
            if visit.has_cross_pass_ctrl {
                disp.encode_fused_norm_attn_res_mix(
                    &enc,
                    (&self.scratch.attn_sconv_out, 0),
                    &self.scratch.attn_res_stack,
                    (&self.weights_buf, lo.mlp_res_query),
                    (&self.scratch.dummy_zero, 0),
                    &self.scratch.mixed_inputs,
                    FusedNormAttnResParams {
                        hidden_size: h as u32,
                        num_states: (n_blocks + 1) as u32,
                        num_queries: 1,
                        num_tokens: n_tok as u32,
                        eps: tc.rms_norm_eps,
                        apply_out_norm: 0,
                    },
                );
                KernelDispatcher::barrier(&enc);

                let Some(ctrls) = lo.ctrls else {
                    return Err(ModelExecError::InvalidRequest(
                        "missing core layer controllers for post-attn visit".into(),
                    ));
                };
                let c = ctrls[3];
                disp.encode_loop_ctrl_gate(
                    &enc,
                    (&self.scratch.mixed_inputs, 0),
                    (&self.scratch.cross_pass_msgs, 3 * block_stride),
                    (&self.scratch.ctrl_inv_rms, 0),
                    (&self.scratch.ctrl_g_lat, 0),
                    (&self.weights_buf, c.down),
                    (&self.weights_buf, c.gain),
                    (&self.weights_buf, c.forget),
                    (&self.scratch.mixed_inputs, 0),
                    LoopCtrlParams {
                        hidden_size: h as u32,
                        rank: tc.loop_config.gate_rank as u32,
                        num_tokens: n_tok as u32,
                        eps: tc.rms_norm_eps,
                    },
                );
                KernelDispatcher::barrier(&enc);

                disp.encode_rms_norm(
                    &enc,
                    (&self.scratch.mixed_inputs, 0),
                    (&self.weights_buf, lo.mlp_norm),
                    (&self.scratch.ffn_normed, 0),
                    RmsNormParams {
                        dim: h as u32,
                        num_rows: n_tok as u32,
                        eps: tc.rms_norm_eps,
                        has_gamma: 1,
                    },
                );
                KernelDispatcher::barrier(&enc);
            } else {
                // Triple-fused: norm(attn_sconv_out) -> attn_res_stack + mix -> RMSNorm(mlp_norm) -> ffn_normed!
                disp.encode_fused_norm_attn_res_mix(
                    &enc,
                    (&self.scratch.attn_sconv_out, 0),
                    &self.scratch.attn_res_stack,
                    (&self.weights_buf, lo.mlp_res_query),
                    (&self.weights_buf, lo.mlp_norm),
                    &self.scratch.ffn_normed,
                    FusedNormAttnResParams {
                        hidden_size: h as u32,
                        num_states: (n_blocks + 1) as u32,
                        num_queries: 1,
                        num_tokens: n_tok as u32,
                        eps: tc.rms_norm_eps,
                        apply_out_norm: 1,
                    },
                );
                KernelDispatcher::barrier(&enc);
            }

            let router_params = RouterParams {
                hidden_size: h as u32,
                n_experts: tc.n_routed_experts as u32,
                top_k: tc.num_experts_per_tok as u32,
                num_tokens: n_tok as u32,
                route_scale: tc.route_scale,
            };
            disp.encode_moe_router_topk8(
                &enc,
                &self.scratch.ffn_normed,
                (&self.weights_buf, lo.gate_w),
                (&self.weights_buf, lo.gate_bias),
                &self.scratch.router_scores,
                &self.scratch.router_ids,
                &self.scratch.router_weights,
                router_params,
            );
            KernelDispatcher::barrier(&enc);

            let moe_params = Nvfp4MoeParams {
                hidden_size: h as u32,
                inter_size: tc.intermediate_size as u32,
                top_k: tc.num_experts_per_tok as u32,
                num_tokens: n_tok as u32,
                situ_beta: tc.mlp_gate_softcap,
                situ_lin_beta: tc.mlp_up_softcap,
            };

            // Adaptive MoE dispatch:
            //   - B >= 16 (Prefill):        expert-grouped simdgroup_float8x8 MoE
            //   - B in 2..=15 (DSpark Ver): zero-waste Sub-SIMD Expert-Dedup MoE (reads each unique expert ONCE!)
            //   - B == 1 (Decode):          zero-waste Sub-SIMD MoE with fused Top-8 reduction
            if n_tok >= 16 {
                let tile_sz = if n_tok >= 64 { 32 } else { 16 };
                let max_tiles = (n_tok * tc.num_experts_per_tok)
                    .min(tc.n_routed_experts + (n_tok * tc.num_experts_per_tok) / tile_sz);
                disp.encode_moe_build_expert_tiles(
                    &enc,
                    &self.scratch.router_ids,
                    &self.scratch.moe_sorted_tok,
                    &self.scratch.moe_sorted_slot,
                    &self.scratch.moe_tile_meta,
                    &self.scratch.moe_num_tiles,
                    router_params,
                );
                KernelDispatcher::barrier(&enc);
                match self.files.expert_formats[il] {
                    ExpertQuantFormat::Nvfp4 => {
                        disp.encode_nvfp4_moe_w13_situ_grouped(
                            &enc,
                            &self.scratch.ffn_normed,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w13_w),
                            (&self.weights_buf, lo.w13_s),
                            (&self.weights_buf, lo.w13_amax),
                            (&self.weights_buf, lo.w13_denom),
                            &self.scratch.moe_inter,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_nvfp4_moe_w2_grouped(
                            &enc,
                            &self.scratch.moe_inter,
                            &self.scratch.router_weights,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w2_w),
                            (&self.weights_buf, lo.w2_s),
                            (&self.weights_buf, lo.w2_amax),
                            (&self.weights_buf, lo.w2_denom),
                            &self.scratch.moe_w2_slots,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_moe_w2_sum_slots(
                            &enc,
                            &self.scratch.moe_w2_slots,
                            &self.scratch.moe_out,
                            moe_params,
                        );
                    }
                    ExpertQuantFormat::Mxfp8 => {
                        disp.encode_mxfp8_moe_w13_situ_grouped(
                            &enc,
                            &self.scratch.ffn_normed,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w13_w),
                            (&self.weights_buf, lo.w13_s),
                            &self.scratch.moe_inter,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_mxfp8_moe_w2_grouped(
                            &enc,
                            &self.scratch.moe_inter,
                            &self.scratch.router_weights,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w2_w),
                            (&self.weights_buf, lo.w2_s),
                            &self.scratch.moe_w2_slots,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_moe_w2_sum_slots(
                            &enc,
                            &self.scratch.moe_w2_slots,
                            &self.scratch.moe_out,
                            moe_params,
                        );
                    }
                }
            } else if n_tok >= 2 {
                let max_tiles = (n_tok * tc.num_experts_per_tok)
                    .min(tc.n_routed_experts + (n_tok * tc.num_experts_per_tok) / 8);
                disp.encode_moe_build_expert_tiles(
                    &enc,
                    &self.scratch.router_ids,
                    &self.scratch.moe_sorted_tok,
                    &self.scratch.moe_sorted_slot,
                    &self.scratch.moe_tile_meta,
                    &self.scratch.moe_num_tiles,
                    router_params,
                );
                KernelDispatcher::barrier(&enc);
                match self.files.expert_formats[il] {
                    ExpertQuantFormat::Nvfp4 => {
                        disp.encode_nvfp4_moe_w13_situ_dedup(
                            &enc,
                            &self.scratch.ffn_normed,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w13_w),
                            (&self.weights_buf, lo.w13_s),
                            (&self.weights_buf, lo.w13_amax),
                            (&self.weights_buf, lo.w13_denom),
                            &self.scratch.moe_inter,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_nvfp4_moe_w2_dedup(
                            &enc,
                            &self.scratch.moe_inter,
                            &self.scratch.router_weights,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w2_w),
                            (&self.weights_buf, lo.w2_s),
                            (&self.weights_buf, lo.w2_amax),
                            (&self.weights_buf, lo.w2_denom),
                            &self.scratch.moe_w2_slots,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_moe_w2_sum_slots(
                            &enc,
                            &self.scratch.moe_w2_slots,
                            &self.scratch.moe_out,
                            moe_params,
                        );
                    }
                    ExpertQuantFormat::Mxfp8 => {
                        disp.encode_mxfp8_moe_w13_situ_dedup(
                            &enc,
                            &self.scratch.ffn_normed,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w13_w),
                            (&self.weights_buf, lo.w13_s),
                            &self.scratch.moe_inter,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_mxfp8_moe_w2_dedup(
                            &enc,
                            &self.scratch.moe_inter,
                            &self.scratch.router_weights,
                            &self.scratch.moe_sorted_tok,
                            &self.scratch.moe_sorted_slot,
                            &self.scratch.moe_tile_meta,
                            &self.scratch.moe_num_tiles,
                            (&self.weights_buf, lo.w2_w),
                            (&self.weights_buf, lo.w2_s),
                            &self.scratch.moe_w2_slots,
                            max_tiles,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_moe_w2_sum_slots(
                            &enc,
                            &self.scratch.moe_w2_slots,
                            &self.scratch.moe_out,
                            moe_params,
                        );
                    }
                }
            } else {
                match self.files.expert_formats[il] {
                    ExpertQuantFormat::Nvfp4 => {
                        disp.encode_nvfp4_moe_w13_situ(
                            &enc,
                            &self.scratch.ffn_normed,
                            &self.scratch.router_ids,
                            (&self.weights_buf, lo.w13_w),
                            (&self.weights_buf, lo.w13_s),
                            (&self.weights_buf, lo.w13_amax),
                            (&self.weights_buf, lo.w13_denom),
                            &self.scratch.moe_inter,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_nvfp4_moe_w2_reduce(
                            &enc,
                            &self.scratch.moe_inter,
                            &self.scratch.router_ids,
                            &self.scratch.router_weights,
                            (&self.weights_buf, lo.w2_w),
                            (&self.weights_buf, lo.w2_s),
                            (&self.weights_buf, lo.w2_amax),
                            (&self.weights_buf, lo.w2_denom),
                            &self.scratch.moe_out,
                            moe_params,
                        );
                    }
                    ExpertQuantFormat::Mxfp8 => {
                        disp.encode_mxfp8_moe_w13_situ(
                            &enc,
                            &self.scratch.ffn_normed,
                            &self.scratch.router_ids,
                            (&self.weights_buf, lo.w13_w),
                            (&self.weights_buf, lo.w13_s),
                            &self.scratch.moe_inter,
                            moe_params,
                        );
                        KernelDispatcher::barrier(&enc);
                        disp.encode_mxfp8_moe_w2_reduce(
                            &enc,
                            &self.scratch.moe_inter,
                            &self.scratch.router_ids,
                            &self.scratch.router_weights,
                            (&self.weights_buf, lo.w2_w),
                            (&self.weights_buf, lo.w2_s),
                            &self.scratch.moe_out,
                            moe_params,
                        );
                    }
                }
            }
            KernelDispatcher::barrier(&enc);

            // Fused mlp_sconv + residual add (eliminates 48 add_inplace dispatches & barriers!)
            disp.encode_sconv_k4(
                &enc,
                &self.scratch.moe_out,
                (&self.weights_buf, lo.mlp_sconv_w),
                &self.scratch.dummy_zero,
                (&self.kv_arena.conv_states, conv_ffn_off),
                &self.scratch.hidden_a,
                &self.scratch.attn_sconv_out,
                (&self.scratch.conv_snaps, conv_ffn_off),
                SconvParams {
                    channels: h as u32,
                    num_tokens: n_tok as u32,
                    num_heads: 1,
                    has_dynamic: 0,
                    static_flipped: 0,
                    add_residual: 1,
                    save_snaps,
                    snap_stride_f32,
                },
            );
            KernelDispatcher::barrier(&enc);
        }

        // 9. Output Head: AttnRes Output Mix -> Final RMSNorm -> Unembed + Softcap(30.0)
        // When `capture_dspark_taps` is enabled, ALWAYS compute the final-norm output for all `n_tok`
        // tokens into `dspark_taps[3]` (tap #48) and reuse it directly for `unembed`!
        let logits_count = if self.capture_dspark_taps {
            disp.encode_rms_norm(
                &enc,
                (&self.scratch.hidden_a, 0),
                (&self.scratch.dummy_zero, 0),
                (&self.scratch.attn_res_stack, n_blocks * block_stride),
                RmsNormParams {
                    dim: h as u32,
                    num_rows: n_tok as u32,
                    eps: tc.rms_norm_eps,
                    has_gamma: 0,
                },
            );
            KernelDispatcher::barrier(&enc);
            disp.encode_attn_res_mix(
                &enc,
                &self.scratch.attn_res_stack,
                (&self.weights_buf, self.global_offs.attn_res_output_query),
                &self.scratch.mixed_inputs,
                AttnResParams {
                    hidden_size: h as u32,
                    num_states: (n_blocks + 1) as u32,
                    num_queries: 1,
                    num_tokens: n_tok as u32,
                },
            );
            KernelDispatcher::barrier(&enc);
            disp.encode_rms_norm(
                &enc,
                (&self.scratch.mixed_inputs, 0),
                (&self.weights_buf, self.global_offs.norm),
                (&self.scratch.dspark_taps[3], 0),
                RmsNormParams {
                    dim: h as u32,
                    num_rows: n_tok as u32,
                    eps: tc.rms_norm_eps,
                    has_gamma: 1,
                },
            );
            KernelDispatcher::barrier(&enc);
            match logits_mode {
                LogitsMode::None => 0usize,
                LogitsMode::LastTokenOnly => {
                    let last_tok_off = (n_tok - 1) * h * 4;
                    disp.encode_matmul_q8_0(
                        &enc,
                        (&self.scratch.dspark_taps[3], last_tok_off),
                        (&self.q8_data_buf, self.q8_unembed.data_off),
                        (&self.q8_scales_buf, self.q8_unembed.scale_off),
                        (&self.scratch.dummy_zero, 0),
                        (&self.scratch.logits, 0),
                        MatmulParams {
                            m: 1,
                            n: tc.unpadded_vocab_size as u32,
                            k: h as u32,
                            has_bias: 0,
                            softcap: tc.final_logit_softcapping,
                        },
                    );
                    tc.unpadded_vocab_size
                }
                LogitsMode::All => {
                    debug_assert!(n_tok <= 16, "LogitsMode::All supports up to 16 tokens");
                    disp.encode_matmul_q8_0(
                        &enc,
                        (&self.scratch.dspark_taps[3], 0),
                        (&self.q8_data_buf, self.q8_unembed.data_off),
                        (&self.q8_scales_buf, self.q8_unembed.scale_off),
                        (&self.scratch.dummy_zero, 0),
                        (&self.scratch.logits, 0),
                        MatmulParams {
                            m: n_tok as u32,
                            n: tc.unpadded_vocab_size as u32,
                            k: h as u32,
                            has_bias: 0,
                            softcap: tc.final_logit_softcapping,
                        },
                    );
                    n_tok * tc.unpadded_vocab_size
                }
            }
        } else {
            match logits_mode {
                LogitsMode::None => 0usize,
                LogitsMode::LastTokenOnly => {
                    disp.encode_rms_norm(
                        &enc,
                        (&self.scratch.hidden_a, 0),
                        (&self.scratch.dummy_zero, 0),
                        (&self.scratch.attn_res_stack, n_blocks * block_stride),
                        RmsNormParams {
                            dim: h as u32,
                            num_rows: n_tok as u32,
                            eps: tc.rms_norm_eps,
                            has_gamma: 0,
                        },
                    );
                    KernelDispatcher::barrier(&enc);
                    disp.encode_attn_res_mix(
                        &enc,
                        &self.scratch.attn_res_stack,
                        (&self.weights_buf, self.global_offs.attn_res_output_query),
                        &self.scratch.mixed_inputs,
                        AttnResParams {
                            hidden_size: h as u32,
                            num_states: (n_blocks + 1) as u32,
                            num_queries: 1,
                            num_tokens: n_tok as u32,
                        },
                    );
                    KernelDispatcher::barrier(&enc);
                    let last_tok_off = (n_tok - 1) * h * 4;
                    disp.encode_rms_norm(
                        &enc,
                        (&self.scratch.mixed_inputs, last_tok_off),
                        (&self.weights_buf, self.global_offs.norm),
                        (&self.scratch.hidden_b, 0),
                        RmsNormParams {
                            dim: h as u32,
                            num_rows: 1,
                            eps: tc.rms_norm_eps,
                            has_gamma: 1,
                        },
                    );
                    KernelDispatcher::barrier(&enc);
                    disp.encode_matmul_q8_0(
                        &enc,
                        (&self.scratch.hidden_b, 0),
                        (&self.q8_data_buf, self.q8_unembed.data_off),
                        (&self.q8_scales_buf, self.q8_unembed.scale_off),
                        (&self.scratch.dummy_zero, 0),
                        (&self.scratch.logits, 0),
                        MatmulParams {
                            m: 1,
                            n: tc.unpadded_vocab_size as u32,
                            k: h as u32,
                            has_bias: 0,
                            softcap: tc.final_logit_softcapping,
                        },
                    );
                    tc.unpadded_vocab_size
                }
                LogitsMode::All => {
                    debug_assert!(n_tok <= 16, "LogitsMode::All supports up to 16 tokens");
                    disp.encode_rms_norm(
                        &enc,
                        (&self.scratch.hidden_a, 0),
                        (&self.scratch.dummy_zero, 0),
                        (&self.scratch.attn_res_stack, n_blocks * block_stride),
                        RmsNormParams {
                            dim: h as u32,
                            num_rows: n_tok as u32,
                            eps: tc.rms_norm_eps,
                            has_gamma: 0,
                        },
                    );
                    KernelDispatcher::barrier(&enc);
                    disp.encode_attn_res_mix(
                        &enc,
                        &self.scratch.attn_res_stack,
                        (&self.weights_buf, self.global_offs.attn_res_output_query),
                        &self.scratch.mixed_inputs,
                        AttnResParams {
                            hidden_size: h as u32,
                            num_states: (n_blocks + 1) as u32,
                            num_queries: 1,
                            num_tokens: n_tok as u32,
                        },
                    );
                    KernelDispatcher::barrier(&enc);
                    disp.encode_rms_norm(
                        &enc,
                        (&self.scratch.mixed_inputs, 0),
                        (&self.weights_buf, self.global_offs.norm),
                        (&self.scratch.hidden_b, 0),
                        RmsNormParams {
                            dim: h as u32,
                            num_rows: n_tok as u32,
                            eps: tc.rms_norm_eps,
                            has_gamma: 1,
                        },
                    );
                    KernelDispatcher::barrier(&enc);
                    disp.encode_matmul_q8_0(
                        &enc,
                        (&self.scratch.hidden_b, 0),
                        (&self.q8_data_buf, self.q8_unembed.data_off),
                        (&self.q8_scales_buf, self.q8_unembed.scale_off),
                        (&self.scratch.dummy_zero, 0),
                        (&self.scratch.logits, 0),
                        MatmulParams {
                            m: n_tok as u32,
                            n: tc.unpadded_vocab_size as u32,
                            k: h as u32,
                            has_bias: 0,
                            softcap: tc.final_logit_softcapping,
                        },
                    );
                    n_tok * tc.unpadded_vocab_size
                }
            }
        };

        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            let err_desc = cb
                .error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_else(|| format!("status={:?}", cb.status()));
            tracing::error!(
                status = ?cb.status(),
                error = %err_desc,
                past_len,
                n_tok,
                "Metal command buffer did not complete cleanly"
            );
            return Err(ModelExecError::Metal(
                gallop_metal::MetalError::CommandBufferFailed(err_desc),
            ));
        }

        self.kv_arena.current_seq_len += n_tok;
        Ok(&self.scratch.logits.as_slice::<f32>()[..logits_count])
    }

    /// Capture SWA ring frames that would be overwritten by `k_draft` speculative draft tokens.
    pub fn backup_speculative_swa(&self, k_draft: usize) -> Vec<u16> {
        let tc = &self.files.config.text_config;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        self.kv_arena.backup_swa_slots(
            self.kv_arena.current_seq_len,
            k_draft,
            tc.sliding_window_size,
            kv_dim,
        )
    }

    /// 100% bit-exact rollback of Full KV pointer, SWA ring slots, and all 48 short-conv states
    /// after verifying `[anchor, d_1..d_k]` at `pre_pos` when `accepted < k_draft` draft tokens matched.
    pub fn rollback_speculative(
        &mut self,
        swa_backup: &[u16],
        pre_pos: usize,
        accepted: usize,
        k_draft: usize,
    ) {
        if accepted >= k_draft {
            return;
        }
        let tc = &self.files.config.text_config;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        // 1. Rewind KV pointer to post-(anchor + accepted drafts)
        self.kv_arena.rewind_to(pre_pos + accepted + 1);
        // 2. Restore overwritten SWA ring slots for rejected positions
        self.kv_arena.restore_swa_slots(
            swa_backup,
            pre_pos,
            accepted,
            k_draft,
            tc.sliding_window_size,
            kv_dim,
        );
        // 3. Restore exact post-token `accepted` short-conv state from GPU snapshot `conv_snaps[accepted]`!
        let conv_f32_len = self.kv_arena.conv_states.len / 4;
        let snap_src = &self.scratch.conv_snaps.as_slice::<f32>()
            [accepted * conv_f32_len..(accepted + 1) * conv_f32_len];
        self.kv_arena
            .conv_states
            .as_mut_slice::<f32>()
            .copy_from_slice(snap_src);
    }
}
