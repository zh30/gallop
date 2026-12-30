//! Muse Glimmer 1.5 30B INT4 Metal 4 text-only engine (Apple M2 Max target).
//!
//! Matches official Meta `MuseGlimmerForConditionalGeneration` + `qat_quantization_spec.json`:
//! - 52 dense Transformer layers (`hidden_size=6656`, `intermediate_size=19968`, GQA 32Q/2KV, `head_dim=128`)
//! - `[Local SWA=2048 (RoPE θ=500K), Local, Local, Global (NoPE)] x 13`
//! - `embed_tokens` + weightless `embed_norm` (eps=1e-5)
//! - 4 `CenteredRMSNorm` (`1.0 + w`) per layer (pre eps=1e-5, post eps=1e-8) + standard final `RMSNorm` (`w`, eps=1e-5)
//! - Weightless `qk_norm` (eps=1e-5), `Q *= qk_scale_factor (3.87)`, HF half-split RoPE, `sigmoid(gate) * attn_out`
//! - `fractional_q4` (gs=256, IEEE FP16 scales/offsets) with 128-bit dual-row / fused4 / fused2_silu GEMV for `B=1`
//!   and `simdgroup_matrix` MMA (`32x64` / `64x64`) for prefill and speculative verification.
//!   `exact_verify` switches verification to the B=1 decode reductions.
//! - Hybrid FP16 KV cache (4096-slot ring buffer for 39 local SWA layers = 163 MB; linear FP16 for 13 global layers)
//! - GPU-side KV write (zero CPU memcpy), 2-CB pipelining, 2-pass zero-copy GPU Argmax, and DFlash-2 tap hooks!

use crate::model::LogitsMode;
use anyhow::{Context, Result};
use gallop_metal::glimmer_kernels::{
    encode_glimmer_argmax_2pass, encode_glimmer_dynamic_quant, encode_glimmer_embed,
    encode_glimmer_gqa_decode_rows_f16, encode_glimmer_gqa_prefill_f16,
    encode_glimmer_logit_softcapping, encode_glimmer_matmul_frac_q4,
    encode_glimmer_decode_silu_rows, encode_glimmer_matmul_frac_q4_fused4,
    encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu,
    encode_glimmer_matmul_frac_q4_mma16x32_fused4, encode_glimmer_matmul_frac_q4_u4_2row,
    encode_glimmer_post_norm_add, encode_glimmer_post_norm_add_pre_norm_quant,
    encode_glimmer_qk_norm_rope_kv_write_f16, encode_glimmer_rmsnorm_quant,
    encode_glimmer_sigmoid_gate_mul_quant, encode_glimmer_silu_mul_quant,
    encode_glimmer_verify_sample_residual, encode_glimmer_verify_softmax_stats, FracQ4Weight,
    GlimmerBuf, GlimmerNormMode,
};
use gallop_metal::{KernelDispatcher, MetalBuffer, MetalContext};
use gallop_weights::{GlimmerLayerKind, GlimmerModelFiles};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;
use std::sync::Arc;
use tracing::info;

/// Max tokens per batched prefill chunk (fits cleanly in scratch arena & triggers `mma64x64` B=256 peak).
pub const GLIMMER_PREFILL_CHUNK: usize = 256;

/// Ring-buffer capacity for 39 local SWA-2048 layers (power of 2, > 2048 + 6144 speculative/L1 rollback headroom).
/// Total memory for all 39 SWA layers: 39 * 2 * 8192 * 256 * 2 bytes = 327.7 MiB!
pub const GLIMMER_SWA_RING_CAP: usize = 8192;
pub const GLIMMER_SWA_RING_MASK: u32 = (GLIMMER_SWA_RING_CAP - 1) as u32;

/// Default DFlash-2 target layer tap indices (input to layer `id` == output of layer `id - 1`).
pub const GLIMMER_DFLASH2_TAP_LAYER_OUTS: [usize; 5] = [0, 12, 24, 36, 48];

#[derive(Clone, Copy)]
struct TensorRef {
    shard: usize,
    offset: usize,
}

#[derive(Clone, Copy)]
struct FracQ4Ref {
    packed: TensorRef,
    scale: TensorRef,
    offset: TensorRef,
}

struct GlimmerLayerWeights {
    layer_idx: usize,
    is_local: bool,
    rope_theta: f32,
    input_ln: TensorRef,
    post_attn_ln: TensorRef,
    pre_ff_ln: TensorRef,
    post_ff_ln: TensorRef,
    q_proj: FracQ4Ref,
    k_proj: FracQ4Ref,
    v_proj: FracQ4Ref,
    gate_proj: FracQ4Ref,
    o_proj: FracQ4Ref,
    mlp_gate: FracQ4Ref,
    mlp_up: FracQ4Ref,
    mlp_down: FracQ4Ref,
}

/// Per-layer FP16 KV cache (4096-slot ring buffer for SWA layers, linear `[max_ctx]` for Global layers).
pub struct GlimmerKvLayer {
    pub k: MetalBuffer,
    pub v: MetalBuffer,
    pub is_local: bool,
    pub ring_mask: u32,
}

pub struct GlimmerKvCache {
    pub layers: Vec<GlimmerKvLayer>,
    pub seq_len: usize,
    pub max_context_tokens: usize,
}

impl GlimmerKvCache {
    pub fn allocate(
        ctx: &MetalContext,
        files: &GlimmerModelFiles,
        max_context_tokens: usize,
    ) -> Result<Self> {
        let tc = &files.config.text_config;
        let kv_dim = tc.kv_dim(); // 2 * 128 = 256
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut total_bytes = 0usize;
        for l in 0..tc.num_hidden_layers {
            let is_local = matches!(tc.layer_kind(l), GlimmerLayerKind::SlidingAttention);
            let slots = if is_local {
                GLIMMER_SWA_RING_CAP
            } else {
                max_context_tokens
            };
            let bytes = slots * kv_dim * 2; // FP16
            let k = ctx.alloc_buffer(bytes)?;
            let v = ctx.alloc_buffer(bytes)?;
            total_bytes += bytes * 2;
            layers.push(GlimmerKvLayer {
                k,
                v,
                is_local,
                ring_mask: if is_local { GLIMMER_SWA_RING_MASK } else { 0 },
            });
        }
        info!(
            "GlimmerKvCache allocated: {:.1} MiB (39 SWA-4096 ring + 13 Global {}K FP16)",
            total_bytes as f64 / (1024.0 * 1024.0),
            max_context_tokens / 1024
        );
        Ok(Self {
            layers,
            seq_len: 0,
            max_context_tokens,
        })
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn reset_and_zeroize(&mut self) {
        self.seq_len = 0;
        for l in &self.layers {
            unsafe {
                std::ptr::write_bytes(l.k.contents_ptr(), 0, l.k.len);
                std::ptr::write_bytes(l.v.contents_ptr(), 0, l.v.len);
            }
        }
    }

    /// O(1) rollback for speculative decoding rejection (ring_cap=4096 preserves SWA-2048 window).
    pub fn truncate(&mut self, new_seq_len: usize) {
        self.seq_len = self.seq_len.min(new_seq_len);
    }

    pub fn total_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.k.len + l.v.len).sum()
    }

    pub fn total_kv_bytes(&self) -> usize {
        self.total_bytes()
    }
}

struct GlimmerScratch {
    max_batch: usize,
    token_ids: MetalBuffer,      // [max_batch] u32
    hidden: MetalBuffer,         // [max_batch, hidden] f32
    normed: MetalBuffer,         // [max_batch, hidden] f32
    q: MetalBuffer,              // [max_batch, q_dim] f32
    k: MetalBuffer,              // [max_batch, kv_dim] f32
    v: MetalBuffer,              // [max_batch, kv_dim] f32
    gate: MetalBuffer,           // [max_batch, q_dim] f32
    attn_out: MetalBuffer,       // [max_batch, q_dim] f32
    attn_partial_out: MetalBuffer, // [16 rows, num_heads, 16 splits, head_dim] f32 (shared with B=1 decode)
    attn_partial_ml: MetalBuffer,  // [16 rows, num_heads, 16 splits, 2] f32
    sub_out: MetalBuffer,        // [max_batch, hidden] f32
    mlp_gate: MetalBuffer,       // [max_batch, inter] f32
    mlp_up: MetalBuffer,         // [max_batch, inter] f32
    mlp_mid: MetalBuffer,        // [max_batch, inter] f32
    logits: MetalBuffer,         // [max_logits_rows, vocab] f32
    argmax_bvals: MetalBuffer,   // [max_logits_rows, 256] f32
    argmax_bidxs: MetalBuffer,   // [max_logits_rows, 256] u32
    argmax_out: MetalBuffer,     // [max_logits_rows] u32
    verify_block_m: MetalBuffer, // [max_logits_rows, 256] f32
    verify_block_l: MetalBuffer, // [max_logits_rows, 256] f32
    verify_row_ml: MetalBuffer,  // [max_logits_rows, 2] f32
    verify_block_rsum: MetalBuffer, // [256] f32
    verify_cand_ids: MetalBuffer,   // [16] u32
    verify_q_probs: MetalBuffer,    // [16] f32
    /// DFlash-2 captured target hidden states: `[max_batch, 5, hidden]` f32
    tap_hidden: MetalBuffer,
}

impl GlimmerScratch {
    fn allocate(ctx: &MetalContext, files: &GlimmerModelFiles, max_batch: usize) -> Result<Self> {
        let tc = &files.config.text_config;
        let h = tc.hidden_size;
        let inter = tc.intermediate_size;
        let qd = tc.q_dim();
        let kvd = tc.kv_dim();
        let vocab = tc.vocab_size;
        let max_logits_rows = 32usize; // supports B=16 DFlash-2 verify + AllTokens chunks
        Ok(Self {
            max_batch,
            token_ids: ctx.alloc_buffer(max_batch * 4)?,
            hidden: ctx.alloc_buffer(max_batch * h * 4)?,
            normed: ctx.alloc_buffer(max_batch * h * 4)?,
            q: ctx.alloc_buffer(max_batch * qd * 4)?,
            k: ctx.alloc_buffer(max_batch * kvd * 4)?,
            v: ctx.alloc_buffer(max_batch * kvd * 4)?,
            gate: ctx.alloc_buffer(max_batch * qd * 4)?,
            attn_out: ctx.alloc_buffer(max_batch * qd * 4)?,
            attn_partial_out: ctx.alloc_buffer(16 * tc.num_attention_heads * 16 * tc.head_dim * 4)?,
            attn_partial_ml: ctx.alloc_buffer(16 * tc.num_attention_heads * 16 * 2 * 4)?,
            sub_out: ctx.alloc_buffer(max_batch * h * 4)?,
            mlp_gate: ctx.alloc_buffer(max_batch * inter * 4)?,
            mlp_up: ctx.alloc_buffer(max_batch * inter * 4)?,
            mlp_mid: ctx.alloc_buffer(max_batch * inter * 4)?,
            logits: ctx.alloc_buffer(max_logits_rows * vocab * 4)?,
            argmax_bvals: ctx.alloc_buffer(max_logits_rows * 256 * 4)?,
            argmax_bidxs: ctx.alloc_buffer(max_logits_rows * 256 * 4)?,
            argmax_out: ctx.alloc_buffer(max_logits_rows * 4)?,
            verify_block_m: ctx.alloc_buffer(max_logits_rows * 256 * 4)?,
            verify_block_l: ctx.alloc_buffer(max_logits_rows * 256 * 4)?,
            verify_row_ml: ctx.alloc_buffer(max_logits_rows * 2 * 4)?,
            verify_block_rsum: ctx.alloc_buffer(256 * 4)?,
            verify_cand_ids: ctx.alloc_buffer(16 * 4)?,
            verify_q_probs: ctx.alloc_buffer(16 * 4)?,
            tap_hidden: ctx.alloc_buffer(max_batch * 5 * h * 4)?,
        })
    }
}

pub struct GlimmerMetalModel {
    pub ctx: Arc<MetalContext>,
    pub files: GlimmerModelFiles,
    shard_buffers: Vec<MetalBuffer>,
    embed_tokens: FracQ4Ref,
    final_norm: TensorRef,
    lm_head: FracQ4Ref,
    layers: Vec<GlimmerLayerWeights>,
    pub kv: GlimmerKvCache,
    scratch: GlimmerScratch,
    /// Enable QAT dynamic per-token symmetric INT8 activation quantization (default: true).
    pub use_int8_act_quant: bool,
    /// Enable 2-CB CPU/GPU overlap during B=1 decode (default: true).
    pub use_2cb_decode: bool,
    /// Run speculative verification through the B=1 decode kernels (default: false).
    ///
    /// The default matrix kernels are faster but round activations and weights to FP16, so
    /// speculative and plain greedy output can differ. Set this when they must match bit
    /// for bit.
    pub exact_verify: bool,
    /// Target layer output indices to tap into `scratch.tap_hidden` (e.g. `[0, 12, 24, 36, 48]`).
    pub tap_layer_outs: [usize; 5],
}

impl GlimmerMetalModel {
    pub fn load(
        ctx: Arc<MetalContext>,
        files: GlimmerModelFiles,
        max_context_tokens: usize,
    ) -> Result<Self> {
        let mut shard_buffers = Vec::with_capacity(files.shards.len());
        for shard in &files.shards {
            let buf = unsafe { ctx.wrap_mmap_no_copy(shard.as_ptr(), shard.byte_len())? };
            shard_buffers.push(buf);
        }

        let get_ref = |name: &str| -> Result<TensorRef> {
            let (si, span) = files
                .get(name)
                .with_context(|| format!("missing Glimmer tensor {name}"))?;
            Ok(TensorRef {
                shard: si,
                offset: span.file_offset,
            })
        };

        let get_q4 = |prefix: &str| -> Result<FracQ4Ref> {
            Ok(FracQ4Ref {
                packed: get_ref(&format!("{prefix}.weight_packed"))?,
                scale: get_ref(&format!("{prefix}.weight_scale"))?,
                offset: get_ref(&format!("{prefix}.weight_offset"))?,
            })
        };

        let embed_tokens = get_q4("model.language_model.embed_tokens")?;
        let final_norm = get_ref("model.language_model.norm.weight")?;
        let lm_head = get_q4("lm_head")?;

        let tc = &files.config.text_config;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            let p = format!("model.language_model.layers.{i}");
            let is_local = matches!(tc.layer_kind(i), GlimmerLayerKind::SlidingAttention);
            let rope_theta = if is_local {
                tc.rope_theta_for_layer(i)
            } else {
                0.0
            };
            layers.push(GlimmerLayerWeights {
                layer_idx: i,
                is_local,
                rope_theta,
                input_ln: get_ref(&format!("{p}.input_layernorm.weight"))?,
                post_attn_ln: get_ref(&format!("{p}.post_attention_layernorm.weight"))?,
                pre_ff_ln: get_ref(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ff_ln: get_ref(&format!("{p}.post_feedforward_layernorm.weight"))?,
                q_proj: get_q4(&format!("{p}.self_attn.q_proj"))?,
                k_proj: get_q4(&format!("{p}.self_attn.k_proj"))?,
                v_proj: get_q4(&format!("{p}.self_attn.v_proj"))?,
                gate_proj: get_q4(&format!("{p}.self_attn.gate_proj"))?,
                o_proj: get_q4(&format!("{p}.self_attn.o_proj"))?,
                mlp_gate: get_q4(&format!("{p}.mlp.gate_proj"))?,
                mlp_up: get_q4(&format!("{p}.mlp.up_proj"))?,
                mlp_down: get_q4(&format!("{p}.mlp.down_proj"))?,
            });
        }

        let kv = GlimmerKvCache::allocate(&ctx, &files, max_context_tokens)?;
        let scratch = GlimmerScratch::allocate(&ctx, &files, GLIMMER_PREFILL_CHUNK)?;

        info!(
            "GlimmerMetalModel ready: {} layers, hidden={}, inter={}, vocab={}, weights={:.1} MiB",
            tc.num_hidden_layers,
            tc.hidden_size,
            tc.intermediate_size,
            tc.vocab_size,
            files.gpu_weights_mib() as f64
        );

        Ok(Self {
            ctx,
            files,
            shard_buffers,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            kv,
            scratch,
            use_int8_act_quant: true,
            use_2cb_decode: true,
            exact_verify: false,
            tap_layer_outs: GLIMMER_DFLASH2_TAP_LAYER_OUTS,
        })
    }

    #[inline]
    fn tbuf(&self, r: TensorRef) -> GlimmerBuf<'_> {
        GlimmerBuf {
            buf: &self.shard_buffers[r.shard],
            offset: r.offset,
        }
    }

    #[inline]
    fn q4buf(&self, r: FracQ4Ref) -> FracQ4Weight<'_> {
        FracQ4Weight {
            packed: self.tbuf(r.packed),
            scale: self.tbuf(r.scale),
            offset: self.tbuf(r.offset),
        }
    }

    /// Access target `embed_tokens` (used by DFlash-2 for un-normed token embeddings).
    pub fn embed_weight_ref(&self) -> FracQ4Weight<'_> {
        self.q4buf(self.embed_tokens)
    }

    /// Access target `lm_head` (shared by DFlash-2).
    pub fn lm_head_weight_ref(&self) -> FracQ4Weight<'_> {
        self.q4buf(self.lm_head)
    }

    /// Access the captured DFlash-2 tap hidden states buffer (`[n_tokens, 5, hidden_size]` f32).
    pub fn tap_hidden_buffer(&self) -> &MetalBuffer {
        &self.scratch.tap_hidden
    }

    pub fn reset_cache(&mut self) {
        self.kv.reset();
    }

    pub fn truncate_cache(&mut self, seq_len: usize) {
        self.kv.truncate(seq_len);
    }

    pub fn seq_pos(&self) -> usize {
        self.kv.seq_len
    }

    pub fn kv_memory_bytes(&self) -> usize {
        self.kv.total_bytes()
    }

    pub fn scratch_total_bytes(&self) -> usize {
        let s = &self.scratch;
        s.token_ids.len
            + s.hidden.len
            + s.normed.len
            + s.q.len
            + s.k.len
            + s.v.len
            + s.gate.len
            + s.attn_out.len
            + s.attn_partial_out.len
            + s.attn_partial_ml.len
            + s.sub_out.len
            + s.mlp_gate.len
            + s.mlp_up.len
            + s.mlp_mid.len
            + s.logits.len
            + s.argmax_bvals.len
            + s.argmax_bidxs.len
            + s.argmax_out.len
            + s.verify_block_m.len
            + s.verify_block_l.len
            + s.verify_row_ml.len
            + s.verify_block_rsum.len
            + s.verify_cand_ids.len
            + s.verify_q_probs.len
            + s.tap_hidden.len
    }

    fn tap_slot_for_layer(&self, layer_idx: usize, capture_taps: bool) -> u32 {
        if !capture_taps {
            return u32::MAX;
        }
        for (slot, &l_out) in self.tap_layer_outs.iter().enumerate() {
            if l_out == layer_idx {
                return slot as u32;
            }
        }
        u32::MAX
    }

    /// Encode one Transformer layer for `seq_len` tokens starting at `start_pos`.
    fn encode_layer<const VERIFY: bool>(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        lw: &GlimmerLayerWeights,
        start_pos: usize,
        seq_len: usize,
        capture_taps: bool,
    ) {
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let inter = tc.intermediate_size as u32;
        let qd = tc.q_dim() as u32;
        let kvd = tc.kv_dim() as u32;
        let n_heads = tc.num_attention_heads as u32;
        let n_kv = tc.num_key_value_heads as u32;
        let hd = tc.head_dim as u32;
        let seq_u32 = seq_len as u32;
        let do_quant = self.use_int8_act_quant;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        let hidden_buf = GlimmerBuf { buf: &self.scratch.hidden, offset: 0 };
        let normed_buf = GlimmerBuf { buf: &self.scratch.normed, offset: 0 };
        let q_buf = GlimmerBuf { buf: &self.scratch.q, offset: 0 };
        let k_buf = GlimmerBuf { buf: &self.scratch.k, offset: 0 };
        let v_buf = GlimmerBuf { buf: &self.scratch.v, offset: 0 };
        let gate_buf = GlimmerBuf { buf: &self.scratch.gate, offset: 0 };
        let attn_out_buf = GlimmerBuf { buf: &self.scratch.attn_out, offset: 0 };
        let sub_out_buf = GlimmerBuf { buf: &self.scratch.sub_out, offset: 0 };
        let mlp_gate_buf = GlimmerBuf { buf: &self.scratch.mlp_gate, offset: 0 };
        let mlp_up_buf = GlimmerBuf { buf: &self.scratch.mlp_up, offset: 0 };
        let mlp_mid_buf = GlimmerBuf { buf: &self.scratch.mlp_mid, offset: 0 };

        // 1. Pre-attention CenteredRMSNorm (1+w, eps=1e-5) + fused INT8 dynamic quant
        encode_glimmer_rmsnorm_quant(
            &self.ctx,
            enc,
            hidden_buf,
            self.tbuf(lw.input_ln),
            normed_buf,
            h,
            seq_u32,
            tc.rms_norm_eps,
            GlimmerNormMode::Centered,
            do_quant,
        );

        // `VERIFY` reproduces the decode reductions, including rounding before dynamic
        // quantization. The MMA kernels use FP16 inputs and a different accumulation order.
        let project = if VERIFY {
            encode_glimmer_matmul_frac_q4_u4_2row
        } else {
            encode_glimmer_matmul_frac_q4
        };
        if VERIFY && seq_len > 1 {
            for (w, dst, width) in [
                (lw.q_proj, q_buf, qd),
                (lw.k_proj, k_buf, kvd),
                (lw.v_proj, v_buf, kvd),
                (lw.gate_proj, gate_buf, qd),
            ] {
                project(&self.ctx, enc, normed_buf, self.q4buf(w), dst, h, width, seq_u32);
            }
        } else if seq_len == 1 {
            encode_glimmer_matmul_frac_q4_fused4(
                &self.ctx,
                enc,
                normed_buf,
                self.q4buf(lw.q_proj),
                self.q4buf(lw.k_proj),
                self.q4buf(lw.v_proj),
                self.q4buf(lw.gate_proj),
                q_buf,
                k_buf,
                v_buf,
                gate_buf,
                h,
                [qd, kvd, kvd, qd],
            );
        } else if seq_len <= 16 && qd % 32 == 0 && kvd % 32 == 0 {
            encode_glimmer_matmul_frac_q4_mma16x32_fused4(
                &self.ctx,
                enc,
                normed_buf,
                self.q4buf(lw.q_proj),
                self.q4buf(lw.k_proj),
                self.q4buf(lw.v_proj),
                self.q4buf(lw.gate_proj),
                q_buf,
                k_buf,
                v_buf,
                gate_buf,
                h,
                seq_u32,
                [qd, kvd, kvd, qd],
            );
        } else {
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_buf, self.q4buf(lw.q_proj), q_buf, h, qd, seq_u32,
            );
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_buf, self.q4buf(lw.k_proj), k_buf, h, kvd, seq_u32,
            );
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_buf, self.q4buf(lw.v_proj), v_buf, h, kvd, seq_u32,
            );
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_buf, self.q4buf(lw.gate_proj), gate_buf, h, qd, seq_u32,
            );
        }

        // 3. Fused QK-Norm (weightless, Q *= 3.87) + HF RoPE (local only) + GPU FP16 KV write
        let kv_layer = &self.kv.layers[lw.layer_idx];
        let k_cache_buf = GlimmerBuf { buf: &kv_layer.k, offset: 0 };
        let v_cache_buf = GlimmerBuf { buf: &kv_layer.v, offset: 0 };
        encode_glimmer_qk_norm_rope_kv_write_f16(
            &self.ctx,
            enc,
            q_buf,
            k_buf,
            v_buf,
            k_cache_buf,
            v_cache_buf,
            n_heads,
            n_kv,
            hd,
            start_pos as u32,
            seq_u32,
            lw.rope_theta,
            tc.rms_norm_eps,
            tc.qk_scale_factor,
            kv_layer.ring_mask,
        );

        // 4. GQA Attention (Split-K FP16 decode vs causal FP16 prefill)
        let window = if lw.is_local {
            tc.sliding_window as u32
        } else {
            0
        };
        if VERIFY || seq_len == 1 {
            encode_glimmer_gqa_decode_rows_f16(
                &self.ctx,
                enc,
                q_buf,
                k_cache_buf,
                v_cache_buf,
                attn_out_buf,
                GlimmerBuf { buf: &self.scratch.attn_partial_out, offset: 0 },
                GlimmerBuf { buf: &self.scratch.attn_partial_ml, offset: 0 },
                (start_pos + 1) as u32,
                seq_u32,
                window,
                n_heads,
                n_kv,
                attn_scale,
                kv_layer.ring_mask,
                16,
            );
        } else {
            encode_glimmer_gqa_prefill_f16(
                &self.ctx,
                enc,
                q_buf,
                k_cache_buf,
                v_cache_buf,
                attn_out_buf,
                GlimmerBuf { buf: &self.scratch.attn_partial_out, offset: 0 },
                GlimmerBuf { buf: &self.scratch.attn_partial_ml, offset: 0 },
                start_pos as u32,
                seq_u32,
                window,
                n_heads,
                n_kv,
                attn_scale,
                kv_layer.ring_mask,
            );
        }

        // 5. Gated attention output: attn_out *= sigmoid(gate) + optional INT8 quant
        encode_glimmer_sigmoid_gate_mul_quant(
            &self.ctx, enc, attn_out_buf, gate_buf, qd, seq_u32, do_quant,
        );

        // 6. Output projection o_proj
        project(
            &self.ctx, enc, attn_out_buf, self.q4buf(lw.o_proj), sub_out_buf, qd, h, seq_u32,
        );

        // 7. Fused Post-Attn CenteredRMSNorm (eps=1e-8) + Residual Add
        //    + Pre-FFN CenteredRMSNorm (eps=1e-5) + INT8 quant
        encode_glimmer_post_norm_add_pre_norm_quant(
            &self.ctx,
            enc,
            hidden_buf,
            sub_out_buf,
            self.tbuf(lw.post_attn_ln),
            self.tbuf(lw.pre_ff_ln),
            normed_buf,
            h,
            seq_u32,
            tc.post_norm_eps,
            tc.rms_norm_eps,
            do_quant,
        );

        // 8. MLP: SwiGLU(gate_proj, up_proj) -> optional INT8 quant -> down_proj
        if VERIFY || seq_len == 1 {
            encode_glimmer_decode_silu_rows(
                &self.ctx,
                enc,
                normed_buf,
                self.q4buf(lw.mlp_gate),
                self.q4buf(lw.mlp_up),
                mlp_mid_buf,
                h,
                inter,
                seq_u32,
            );
            if do_quant {
                encode_glimmer_dynamic_quant(&self.ctx, enc, mlp_mid_buf, mlp_mid_buf, inter, seq_u32);
            }
            encode_glimmer_matmul_frac_q4_u4_2row(
                &self.ctx, enc, mlp_mid_buf, self.q4buf(lw.mlp_down), sub_out_buf, inter, h, seq_u32,
            );
        } else if seq_len <= 16 {
            encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu(
                &self.ctx,
                enc,
                normed_buf,
                self.q4buf(lw.mlp_gate),
                self.q4buf(lw.mlp_up),
                mlp_mid_buf,
                h,
                inter,
                seq_u32,
            );
            if do_quant {
                encode_glimmer_dynamic_quant(
                    &self.ctx, enc, mlp_mid_buf, mlp_mid_buf, inter, seq_u32,
                );
            }
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, mlp_mid_buf, self.q4buf(lw.mlp_down), sub_out_buf, inter, h, seq_u32,
            );
        } else {
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_buf, self.q4buf(lw.mlp_gate), mlp_gate_buf, h, inter, seq_u32,
            );
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_buf, self.q4buf(lw.mlp_up), mlp_up_buf, h, inter, seq_u32,
            );
            encode_glimmer_silu_mul_quant(
                &self.ctx, enc, mlp_gate_buf, mlp_up_buf, mlp_mid_buf, inter, seq_u32, do_quant,
            );
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, mlp_mid_buf, self.q4buf(lw.mlp_down), sub_out_buf, inter, h, seq_u32,
            );
        }

        // 9. Fused Post-FFN CenteredRMSNorm (eps=1e-8) + Residual Add (+ optional DFlash-2 tap copy)
        let tap_slot = self.tap_slot_for_layer(lw.layer_idx, capture_taps);
        encode_glimmer_post_norm_add(
            &self.ctx,
            enc,
            hidden_buf,
            sub_out_buf,
            self.tbuf(lw.post_ff_ln),
            GlimmerBuf { buf: &self.scratch.tap_hidden, offset: 0 },
            h,
            seq_u32,
            tc.post_norm_eps,
            tap_slot,
            self.tap_layer_outs.len() as u32,
        );
    }

    /// One layer of a speculative verification pass, on the kernels `exact_verify` selects.
    fn encode_verify_layer(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        lw: &GlimmerLayerWeights,
        start_pos: usize,
        seq_len: usize,
        capture_taps: bool,
    ) {
        if self.exact_verify {
            self.encode_layer::<true>(enc, lw, start_pos, seq_len, capture_taps);
        } else {
            self.encode_layer::<false>(enc, lw, start_pos, seq_len, capture_taps);
        }
    }

    fn encode_verify_lm_head(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        hidden_row_offset: usize,
        num_logits_rows: usize,
        apply_softcap: bool,
        run_argmax: bool,
    ) {
        if self.exact_verify {
            self.encode_lm_head::<true>(enc, hidden_row_offset, num_logits_rows, apply_softcap, run_argmax);
        } else {
            self.encode_lm_head::<false>(enc, hidden_row_offset, num_logits_rows, apply_softcap, run_argmax);
        }
    }

    fn encode_lm_head<const VERIFY: bool>(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        hidden_row_offset: usize,
        num_logits_rows: usize,
        apply_softcap: bool,
        run_argmax: bool,
    ) {
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size as u32;
        let n_rows = num_logits_rows as u32;

        let hidden_in = GlimmerBuf {
            buf: &self.scratch.hidden,
            offset: hidden_row_offset * tc.hidden_size * 4,
        };
        let normed_out = GlimmerBuf { buf: &self.scratch.normed, offset: 0 };
        let logits_buf = GlimmerBuf { buf: &self.scratch.logits, offset: 0 };

        // Final model.language_model.norm is STANDARD RMSNorm (* w, NOT 1+w!), eps=1e-5
        encode_glimmer_rmsnorm_quant(
            &self.ctx,
            enc,
            hidden_in,
            self.tbuf(self.final_norm),
            normed_out,
            h,
            n_rows,
            tc.rms_norm_eps,
            GlimmerNormMode::Standard,
            self.use_int8_act_quant,
        );

        if VERIFY || num_logits_rows == 1 {
            encode_glimmer_matmul_frac_q4_u4_2row(
                &self.ctx, enc, normed_out, self.q4buf(self.lm_head), logits_buf, h, vocab, n_rows,
            );
        } else {
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, normed_out, self.q4buf(self.lm_head), logits_buf, h, vocab, n_rows,
            );
        }

        if apply_softcap {
            encode_glimmer_logit_softcapping(
                &self.ctx,
                enc,
                logits_buf,
                vocab,
                n_rows,
                tc.final_logit_softcapping,
                tc.output_multiplier,
            );
        }

        if run_argmax {
            encode_glimmer_argmax_2pass(
                &self.ctx,
                enc,
                logits_buf,
                GlimmerBuf { buf: &self.scratch.argmax_bvals, offset: 0 },
                GlimmerBuf { buf: &self.scratch.argmax_bidxs, offset: 0 },
                GlimmerBuf { buf: &self.scratch.argmax_out, offset: 0 },
                vocab,
                n_rows,
            );
        }
    }

    /// Fast `B=1` greedy decode using 2-pass zero-copy GPU Argmax (no 800KB logits readback!).
    /// Optionally captures DFlash-2 tap hidden states for this single token into `tap_hidden[0..5]`.
    pub fn forward_decode_argmax_gpu(&mut self, token: u32, capture_taps: bool) -> Result<u32> {
        let start_pos = self.kv.seq_len;
        if start_pos >= self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={start_pos}, max={}",
                self.kv.max_context_tokens
            );
        }
        unsafe {
            *(self.scratch.token_ids.contents_ptr() as *mut u32) = token;
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let eps = tc.rms_norm_eps;
        let disp = KernelDispatcher::new(&self.ctx);

        if self.use_2cb_decode && self.layers.len() >= 26 {
            let split = self.layers.len() / 2;
            disp.run_2cb_sync(
                |enc| {
                    encode_glimmer_embed(
                        &self.ctx,
                        enc,
                        GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                        self.q4buf(self.embed_tokens),
                        GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                        h,
                        1,
                        eps,
                        true,
                    );
                    for lw in &self.layers[..split] {
                        self.encode_layer::<false>(enc, lw, start_pos, 1, capture_taps);
                    }
                },
                |enc| {
                    for lw in &self.layers[split..] {
                        self.encode_layer::<false>(enc, lw, start_pos, 1, capture_taps);
                    }
                    // tanh(x * mult / cap) is strictly monotonic (mult > 0, cap > 0), so argmax is identical!
                    self.encode_lm_head::<false>(enc, 0, 1, false, true);
                },
            );
        } else {
            disp.run_sync(|enc| {
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                    self.q4buf(self.embed_tokens),
                    GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                    h,
                    1,
                    eps,
                    true,
                );
                for lw in &self.layers {
                    self.encode_layer::<false>(enc, lw, start_pos, 1, capture_taps);
                }
                self.encode_lm_head::<false>(enc, 0, 1, false, true);
            });
        }

        self.kv.seq_len = start_pos + 1;
        let best_id = unsafe { *(self.scratch.argmax_out.contents_ptr() as *const u32) };
        Ok(best_id)
    }

    /// Fast `B=1` decode returning a zero-copy UMA slice `&[f32]` of softcapped logits (for sampling).
    pub fn forward_decode_logits_slice(
        &mut self,
        token: u32,
        capture_taps: bool,
    ) -> Result<&[f32]> {
        let start_pos = self.kv.seq_len;
        if start_pos >= self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={start_pos}, max={}",
                self.kv.max_context_tokens
            );
        }
        unsafe {
            *(self.scratch.token_ids.contents_ptr() as *mut u32) = token;
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size;
        let eps = tc.rms_norm_eps;
        let disp = KernelDispatcher::new(&self.ctx);

        if self.use_2cb_decode && self.layers.len() >= 26 {
            let split = self.layers.len() / 2;
            disp.run_2cb_sync(
                |enc| {
                    encode_glimmer_embed(
                        &self.ctx,
                        enc,
                        GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                        self.q4buf(self.embed_tokens),
                        GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                        h,
                        1,
                        eps,
                        true,
                    );
                    for lw in &self.layers[..split] {
                        self.encode_layer::<false>(enc, lw, start_pos, 1, capture_taps);
                    }
                },
                |enc| {
                    for lw in &self.layers[split..] {
                        self.encode_layer::<false>(enc, lw, start_pos, 1, capture_taps);
                    }
                    self.encode_lm_head::<false>(enc, 0, 1, true, false);
                },
            );
        } else {
            disp.run_sync(|enc| {
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                    self.q4buf(self.embed_tokens),
                    GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                    h,
                    1,
                    eps,
                    true,
                );
                for lw in &self.layers {
                    self.encode_layer::<false>(enc, lw, start_pos, 1, capture_taps);
                }
                self.encode_lm_head::<false>(enc, 0, 1, true, false);
            });
        }

        self.kv.seq_len = start_pos + 1;
        let logits_slice =
            unsafe { std::slice::from_raw_parts(self.scratch.logits.contents_ptr() as *const f32, vocab) };
        Ok(logits_slice)
    }

    /// Batched forward for speculative verification (`tokens.len() <= 32`, e.g. DFlash-2 `B=16`).
    /// Returns one GPU argmax per position. When requested, tap rows remain available
    /// for injection after accepting a prefix.
    pub fn forward_batch_verify_greedy(
        &mut self,
        tokens: &[u32],
        capture_taps: bool,
    ) -> Result<Vec<u32>> {
        let n = tokens.len();
        if n == 0 || n > 32 {
            anyhow::bail!("forward_batch_verify_greedy expects 1..=32 tokens, got {n}");
        }
        let start_pos = self.kv.seq_len;
        if start_pos + n > self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={start_pos} + {n} > {}",
                self.kv.max_context_tokens
            );
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.scratch.token_ids.contents_ptr() as *mut u32,
                n,
            );
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let eps = tc.rms_norm_eps;
        let disp = KernelDispatcher::new(&self.ctx);

        let split = self.layers.len() / 2;
        disp.run_2cb_sync(
            |enc| {
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                    self.q4buf(self.embed_tokens),
                    GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                    h,
                    n as u32,
                    eps,
                    true,
                );
                for lw in &self.layers[..split] {
                    self.encode_verify_layer(enc, lw, start_pos, n, capture_taps);
                }
            },
            |enc| {
                for lw in &self.layers[split..] {
                    self.encode_verify_layer(enc, lw, start_pos, n, capture_taps);
                }
                self.encode_verify_lm_head(enc, 0, n, false, true);
            },
        );

        self.kv.seq_len = start_pos + n;
        let mut out = vec![0u32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.scratch.argmax_out.contents_ptr() as *const u32,
                out.as_mut_ptr(),
                n,
            );
        }
        Ok(out)
    }

    /// Batched forward for speculative verification returning full softcapped logits `[n, vocab]`.
    pub fn forward_batch_verify_logits(
        &mut self,
        tokens: &[u32],
        capture_taps: bool,
    ) -> Result<&[f32]> {
        let n = tokens.len();
        if n == 0 || n > 32 {
            anyhow::bail!("forward_batch_verify_logits expects 1..=32 tokens, got {n}");
        }
        let start_pos = self.kv.seq_len;
        if start_pos + n > self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={start_pos} + {n} > {}",
                self.kv.max_context_tokens
            );
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.scratch.token_ids.contents_ptr() as *mut u32,
                n,
            );
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size;
        let eps = tc.rms_norm_eps;
        let disp = KernelDispatcher::new(&self.ctx);

        let split = self.layers.len() / 2;
        disp.run_2cb_sync(
            |enc| {
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                    self.q4buf(self.embed_tokens),
                    GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                    h,
                    n as u32,
                    eps,
                    true,
                );
                for lw in &self.layers[..split] {
                    self.encode_verify_layer(enc, lw, start_pos, n, capture_taps);
                }
            },
            |enc| {
                for lw in &self.layers[split..] {
                    self.encode_verify_layer(enc, lw, start_pos, n, capture_taps);
                }
                self.encode_verify_lm_head(enc, 0, n, true, false);
            },
        );

        self.kv.seq_len = start_pos + n;
        let slice = unsafe {
            std::slice::from_raw_parts(self.scratch.logits.contents_ptr() as *const f32, n * vocab)
        };
        Ok(slice)
    }

    /// Zero-copy GPU exact Leviathan/Chen sampled verification for DFlash-2 (`T > 0`).
    /// Runs batched target forward + 2-pass GPU softmax `(row_max, row_sum)` without copying
    /// full `[n, vocab]` logits to CPU, then samples the single rejected/bonus row on GPU!
    pub fn forward_batch_verify_sampled_gpu(
        &mut self,
        tokens: &[u32],
        capture_taps: bool,
        temperature: f32,
        draft_cand_ids: &[Vec<u32>],
        draft_q_probs: &[Vec<f32>],
        rng: &mut u64,
    ) -> Result<(usize, u32)> {
        let n = tokens.len();
        if n == 0 || n > 32 {
            anyhow::bail!("forward_batch_verify_sampled_gpu expects 1..=32 tokens, got {n}");
        }
        let vlen = n - 1;
        let start_pos = self.kv.seq_len;
        if start_pos + n > self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={start_pos} + {n} > {}",
                self.kv.max_context_tokens
            );
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.scratch.token_ids.contents_ptr() as *mut u32,
                n,
            );
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size;
        let eps = tc.rms_norm_eps;
        let inv_t = 1.0f32 / temperature.max(1e-5);
        let disp = KernelDispatcher::new(&self.ctx);

        let split = self.layers.len() / 2;
        disp.run_2cb_sync(
            |enc| {
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                    self.q4buf(self.embed_tokens),
                    GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                    h,
                    n as u32,
                    eps,
                    true,
                );
                for lw in &self.layers[..split] {
                    self.encode_verify_layer(enc, lw, start_pos, n, capture_taps);
                }
            },
            |enc| {
                for lw in &self.layers[split..] {
                    self.encode_verify_layer(enc, lw, start_pos, n, capture_taps);
                }
                self.encode_verify_lm_head(enc, 0, n, true, false);
                encode_glimmer_verify_softmax_stats(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.logits, offset: 0 },
                    GlimmerBuf { buf: &self.scratch.verify_block_m, offset: 0 },
                    GlimmerBuf { buf: &self.scratch.verify_block_l, offset: 0 },
                    GlimmerBuf { buf: &self.scratch.verify_row_ml, offset: 0 },
                    vocab as u32,
                    n as u32,
                    inv_t,
                );
            },
        );
        self.kv.seq_len = start_pos + n;

        // O(1) per draft slot acceptance check directly via UMA pointers (zero logits copy!)
        let mut accepted = 0usize;
        let logits_ptr = self.scratch.logits.contents_ptr() as *const f32;
        let row_ml_ptr = self.scratch.verify_row_ml.contents_ptr() as *const f32;
        for i in 0..vlen {
            let d_tok = tokens[i + 1];
            let (rm, rl) = unsafe { (*row_ml_ptr.add(i * 2), *row_ml_ptr.add(i * 2 + 1)) };
            let p_d = if rl > 0.0 && rl.is_finite() {
                let lv = unsafe { *logits_ptr.add(i * vocab + d_tok as usize) };
                ((lv * inv_t) - rm).exp() / rl
            } else {
                0.0
            };
            let mut q_d = 0.0f32;
            for (&cid, &qp) in draft_cand_ids[i].iter().zip(draft_q_probs[i].iter()) {
                if cid == d_tok {
                    q_d += qp;
                }
            }
            let u = crate::glimmer_dflash2::xorshift64_f32(rng);
            if q_d > 0.0 && u * q_d <= p_d {
                accepted += 1;
            } else {
                break;
            }
        }

        // Sample the single rejected/bonus row on GPU (pass u32::MAX ids for pure-p bonus row)
        let mut cids = [u32::MAX; 16];
        let mut qps = [0.0f32; 16];
        if accepted < vlen {
            let src_c = &draft_cand_ids[accepted];
            let src_q = &draft_q_probs[accepted];
            let copy_n = src_c.len().min(src_q.len()).min(16);
            cids[..copy_n].copy_from_slice(&src_c[..copy_n]);
            qps[..copy_n].copy_from_slice(&src_q[..copy_n]);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                cids.as_ptr(),
                self.scratch.verify_cand_ids.contents_ptr() as *mut u32,
                16,
            );
            std::ptr::copy_nonoverlapping(
                qps.as_ptr(),
                self.scratch.verify_q_probs.contents_ptr() as *mut f32,
                16,
            );
        }
        let u_bonus = crate::glimmer_dflash2::xorshift64_f32(rng);
        disp.run_sync(|enc| {
            encode_glimmer_verify_sample_residual(
                &self.ctx,
                enc,
                GlimmerBuf { buf: &self.scratch.logits, offset: 0 },
                GlimmerBuf { buf: &self.scratch.verify_row_ml, offset: 0 },
                GlimmerBuf { buf: &self.scratch.verify_block_m, offset: 0 },
                GlimmerBuf { buf: &self.scratch.verify_block_l, offset: 0 },
                GlimmerBuf { buf: &self.scratch.verify_cand_ids, offset: 0 },
                GlimmerBuf { buf: &self.scratch.verify_q_probs, offset: 0 },
                GlimmerBuf { buf: &self.scratch.verify_block_rsum, offset: 0 },
                GlimmerBuf { buf: &self.scratch.argmax_out, offset: 0 },
                vocab as u32,
                accepted as u32,
                inv_t,
                u_bonus,
            );
        });
        let bonus_tok = unsafe { *(self.scratch.argmax_out.contents_ptr() as *const u32) };
        Ok((accepted, bonus_tok))
    }

    /// Execute a single batched prefill chunk (`tokens.len() <= max_batch`) with optional DFlash-2 tap inject.
    pub fn forward_prefill_chunk_with_dflash2(
        &mut self,
        tokens: &[u32],
        is_last_chunk: bool,
        need_taps: bool,
        dflash: Option<&mut crate::glimmer_dflash2::GlimmerDflash2Model>,
    ) -> Result<Vec<f32>> {
        let chunk_len = tokens.len();
        if chunk_len == 0 {
            return Ok(Vec::new());
        }
        if chunk_len > self.scratch.max_batch {
            anyhow::bail!(
                "forward_prefill_chunk_with_dflash2 chunk_len={chunk_len} exceeds max_batch={}",
                self.scratch.max_batch
            );
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size;
        let eps = tc.rms_norm_eps;
        let start_pos = self.kv.seq_len;
        let chunk_end = start_pos + chunk_len;
        if chunk_end > self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={chunk_end} > {}",
                self.kv.max_context_tokens
            );
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                tokens.as_ptr(),
                self.scratch.token_ids.contents_ptr() as *mut u32,
                chunk_len,
            );
        }

        let disp = KernelDispatcher::new(&self.ctx);
        let split = self.layers.len() / 2;
        disp.run_2cb_sync(
            |enc| {
                encode_glimmer_embed(
                    &self.ctx,
                    enc,
                    GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                    self.q4buf(self.embed_tokens),
                    GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                    h,
                    chunk_len as u32,
                    eps,
                    true,
                );
                for lw in &self.layers[..split] {
                    self.encode_layer::<false>(enc, lw, start_pos, chunk_len, need_taps);
                }
            },
            |enc| {
                for lw in &self.layers[split..] {
                    self.encode_layer::<false>(enc, lw, start_pos, chunk_len, need_taps);
                }
                if is_last_chunk {
                    self.encode_lm_head::<false>(enc, chunk_len - 1, 1, true, false);
                }
            },
        );
        self.kv.seq_len = chunk_end;

        if let Some(df) = dflash {
            if need_taps {
                df.inject_from_target_taps(self, start_pos, chunk_len)?;
            } else {
                df.ctx_len = chunk_end;
            }
        }

        if is_last_chunk {
            let slice = unsafe {
                std::slice::from_raw_parts(self.scratch.logits.contents_ptr() as *const f32, vocab)
            };
            Ok(slice.to_vec())
        } else {
            Ok(Vec::new())
        }
    }

    /// Capture an exact FP16 prefix snapshot of all 39 SWA layers, 13 Global layers, and optional DFlash-2 KV.
    pub fn capture_full_snapshot(
        &self,
        tokens: &[u32],
        dflash: Option<&crate::glimmer_dflash2::GlimmerDflash2Model>,
        model_fingerprint: u64,
    ) -> crate::glimmer_cache::GlimmerFullPrefixSnapshot {
        let tc = &self.files.config.text_config;
        let kv_dim = tc.kv_dim();
        let win = tc.sliding_window;
        let seq_len = self.kv.seq_len.min(tokens.len());
        let kept_swa = seq_len.min(win);
        let swa_start = seq_len.saturating_sub(kept_swa);

        let mut swa_k = Vec::new();
        let mut swa_v = Vec::new();
        let mut global_k = Vec::new();
        let mut global_v = Vec::new();

        for l in &self.kv.layers {
            if l.is_local {
                let mut k_out = vec![0u16; kept_swa * kv_dim];
                let mut v_out = vec![0u16; kept_swa * kv_dim];
                unsafe {
                    let kp = l.k.contents_ptr() as *const u16;
                    let vp = l.v.contents_ptr() as *const u16;
                    for i in 0..kept_swa {
                        let slot = (swa_start + i) & (l.ring_mask as usize);
                        std::ptr::copy_nonoverlapping(
                            kp.add(slot * kv_dim),
                            k_out.as_mut_ptr().add(i * kv_dim),
                            kv_dim,
                        );
                        std::ptr::copy_nonoverlapping(
                            vp.add(slot * kv_dim),
                            v_out.as_mut_ptr().add(i * kv_dim),
                            kv_dim,
                        );
                    }
                }
                swa_k.push(k_out);
                swa_v.push(v_out);
            } else {
                let n = seq_len * kv_dim;
                let mut k_out = vec![0u16; n];
                let mut v_out = vec![0u16; n];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        l.k.contents_ptr() as *const u16,
                        k_out.as_mut_ptr(),
                        n,
                    );
                    std::ptr::copy_nonoverlapping(
                        l.v.contents_ptr() as *const u16,
                        v_out.as_mut_ptr(),
                        n,
                    );
                }
                global_k.push(k_out);
                global_v.push(v_out);
            }
        }

        let (dflash_k, dflash_v) = dflash
            .map(|df| df.capture_kv_snapshot(seq_len))
            .unwrap_or_default();

        crate::glimmer_cache::GlimmerFullPrefixSnapshot {
            model_fingerprint,
            tokens: tokens[..seq_len].to_vec(),
            sliding_window: win,
            swa_k,
            swa_v,
            global_k,
            global_v,
            dflash_k,
            dflash_v,
        }
    }

    /// Restore an exact FP16 prefix snapshot into target + optional DFlash-2 KV caches.
    pub fn restore_full_snapshot(
        &mut self,
        snap: &crate::glimmer_cache::GlimmerFullPrefixSnapshot,
        dflash: Option<&mut crate::glimmer_dflash2::GlimmerDflash2Model>,
    ) -> bool {
        let tc = &self.files.config.text_config;
        let kv_dim = tc.kv_dim();
        let seq_len = snap.tokens.len();
        if seq_len == 0 || seq_len > self.kv.max_context_tokens {
            return false;
        }
        let mut swa_i = 0usize;
        let mut glob_i = 0usize;
        for l in &self.kv.layers {
            if l.is_local {
                if swa_i >= snap.swa_k.len() || swa_i >= snap.swa_v.len() {
                    return false;
                }
                let sk = &snap.swa_k[swa_i];
                let sv = &snap.swa_v[swa_i];
                if sk.len() != sv.len() || sk.len() % kv_dim != 0 {
                    return false;
                }
                let kept = sk.len() / kv_dim;
                let start = seq_len.saturating_sub(kept);
                unsafe {
                    let kp = l.k.contents_ptr() as *mut u16;
                    let vp = l.v.contents_ptr() as *mut u16;
                    for i in 0..kept {
                        let slot = (start + i) & (l.ring_mask as usize);
                        std::ptr::copy_nonoverlapping(
                            sk.as_ptr().add(i * kv_dim),
                            kp.add(slot * kv_dim),
                            kv_dim,
                        );
                        std::ptr::copy_nonoverlapping(
                            sv.as_ptr().add(i * kv_dim),
                            vp.add(slot * kv_dim),
                            kv_dim,
                        );
                    }
                }
                swa_i += 1;
            } else {
                if glob_i >= snap.global_k.len() || glob_i >= snap.global_v.len() {
                    return false;
                }
                let gk = &snap.global_k[glob_i];
                let gv = &snap.global_v[glob_i];
                let n = seq_len * kv_dim;
                if gk.len() != n || gv.len() != n {
                    return false;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(gk.as_ptr(), l.k.contents_ptr() as *mut u16, n);
                    std::ptr::copy_nonoverlapping(gv.as_ptr(), l.v.contents_ptr() as *mut u16, n);
                }
                glob_i += 1;
            }
        }
        self.kv.seq_len = seq_len;
        if let Some(df) = dflash {
            if !snap.dflash_k.is_empty() && !snap.dflash_v.is_empty() {
                if !df.restore_kv_snapshot(seq_len, &snap.dflash_k, &snap.dflash_v) {
                    return false;
                }
            } else {
                df.ctx_len = seq_len;
            }
        }
        true
    }

    /// True batched chunked prefill + decode forward pass.
    /// When `capture_last_chunk_taps` is true, `scratch.tap_hidden` holds the taps for the last chunk!
    pub fn forward_with_taps(
        &mut self,
        tokens: &[u32],
        mode: LogitsMode,
        capture_taps: bool,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 && mode == LogitsMode::LastTokenOnly {
            let slice = self.forward_decode_logits_slice(tokens[0], capture_taps)?;
            return Ok(slice.to_vec());
        }

        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size;
        let eps = tc.rms_norm_eps;
        let total_new = tokens.len();
        if self.kv.seq_len + total_new > self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={} + {} > {}",
                self.kv.seq_len,
                total_new,
                self.kv.max_context_tokens
            );
        }

        let chunk_cap = match mode {
            LogitsMode::None | LogitsMode::LastTokenOnly => self.scratch.max_batch,
            LogitsMode::All => 32.min(self.scratch.max_batch),
        };
        let mut all_logits = match mode {
            LogitsMode::None | LogitsMode::LastTokenOnly => Vec::new(),
            LogitsMode::All => Vec::with_capacity(total_new * vocab),
        };

        let disp = KernelDispatcher::new(&self.ctx);
        let mut offset = 0usize;
        while offset < total_new {
            let chunk_len = (total_new - offset).min(chunk_cap);
            let is_last_chunk = offset + chunk_len == total_new;
            let start_pos = self.kv.seq_len;

            unsafe {
                std::ptr::copy_nonoverlapping(
                    tokens[offset..offset + chunk_len].as_ptr(),
                    self.scratch.token_ids.contents_ptr() as *mut u32,
                    chunk_len,
                );
            }

            let want_taps = capture_taps && is_last_chunk;
            let split = self.layers.len() / 2;
            disp.run_2cb_sync(
                |enc| {
                    encode_glimmer_embed(
                        &self.ctx,
                        enc,
                        GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                        self.q4buf(self.embed_tokens),
                        GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                        h,
                        chunk_len as u32,
                        eps,
                        true,
                    );
                    for lw in &self.layers[..split] {
                        self.encode_layer::<false>(enc, lw, start_pos, chunk_len, want_taps);
                    }
                },
                |enc| {
                    for lw in &self.layers[split..] {
                        self.encode_layer::<false>(enc, lw, start_pos, chunk_len, want_taps);
                    }
                    match mode {
                        LogitsMode::LastTokenOnly if is_last_chunk => {
                            self.encode_lm_head::<false>(enc, chunk_len - 1, 1, true, false);
                        }
                        LogitsMode::All => {
                            self.encode_lm_head::<false>(enc, 0, chunk_len, true, false);
                        }
                        _ => {}
                    }
                },
            );

            self.kv.seq_len = start_pos + chunk_len;

            match mode {
                LogitsMode::LastTokenOnly if is_last_chunk => {
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.logits.contents_ptr() as *const f32,
                            vocab,
                        )
                    };
                    all_logits = slice.to_vec();
                }
                LogitsMode::All => {
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            self.scratch.logits.contents_ptr() as *const f32,
                            chunk_len * vocab,
                        )
                    };
                    all_logits.extend_from_slice(slice);
                }
                _ => {}
            }

            offset += chunk_len;
        }

        Ok(all_logits)
    }

    /// Standard forward pass (batched chunked prefill or single-token decode).
    pub fn forward(&mut self, tokens: &[u32], mode: LogitsMode) -> Result<Vec<f32>> {
        self.forward_with_taps(tokens, mode, false)
    }

    /// Chunked batched prefill that simultaneously feeds target hidden-state taps into
    /// `GlimmerDflash2Model` for all chunks touching the trailing 2048-token SWA window!
    pub fn forward_prefill_with_dflash2(
        &mut self,
        tokens: &[u32],
        dflash: &mut crate::glimmer_dflash2::GlimmerDflash2Model,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let tc = &self.files.config.text_config;
        let h = tc.hidden_size as u32;
        let vocab = tc.vocab_size;
        let eps = tc.rms_norm_eps;
        let total_new = tokens.len();
        let final_pos = self.kv.seq_len + total_new;
        let inject_from = final_pos.saturating_sub(dflash.files.config.sliding_window);
        if final_pos > self.kv.max_context_tokens {
            anyhow::bail!(
                "Glimmer KV cache full: pos={final_pos} > {}",
                self.kv.max_context_tokens
            );
        }

        let disp = KernelDispatcher::new(&self.ctx);
        let mut offset = 0usize;
        let mut last_logits = Vec::new();
        while offset < total_new {
            let chunk_len = (total_new - offset).min(self.scratch.max_batch);
            let is_last_chunk = offset + chunk_len == total_new;
            let start_pos = self.kv.seq_len;
            let chunk_end = start_pos + chunk_len;
            let need_taps = chunk_end > inject_from;

            unsafe {
                std::ptr::copy_nonoverlapping(
                    tokens[offset..offset + chunk_len].as_ptr(),
                    self.scratch.token_ids.contents_ptr() as *mut u32,
                    chunk_len,
                );
            }

            let split = self.layers.len() / 2;
            disp.run_2cb_sync(
                |enc| {
                    encode_glimmer_embed(
                        &self.ctx,
                        enc,
                        GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 },
                        self.q4buf(self.embed_tokens),
                        GlimmerBuf { buf: &self.scratch.hidden, offset: 0 },
                        h,
                        chunk_len as u32,
                        eps,
                        true,
                    );
                    for lw in &self.layers[..split] {
                        self.encode_layer::<false>(enc, lw, start_pos, chunk_len, need_taps);
                    }
                },
                |enc| {
                    for lw in &self.layers[split..] {
                        self.encode_layer::<false>(enc, lw, start_pos, chunk_len, need_taps);
                    }
                    if is_last_chunk {
                        self.encode_lm_head::<false>(enc, chunk_len - 1, 1, true, false);
                    }
                },
            );

            self.kv.seq_len = chunk_end;
            if need_taps {
                dflash.inject_from_target_taps(self, start_pos, chunk_len)?;
            } else {
                dflash.ctx_len = chunk_end;
            }
            if is_last_chunk {
                let slice = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.logits.contents_ptr() as *const f32,
                        vocab,
                    )
                };
                last_logits = slice.to_vec();
            }
            offset += chunk_len;
        }
        Ok(last_logits)
    }
}
