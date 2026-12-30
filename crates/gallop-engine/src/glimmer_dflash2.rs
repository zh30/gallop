//! Real Metal 4 DFlash-2 block-diffusion speculative drafter for Muse Glimmer 1.5 30B INT4.
//!
//! Loads Meta's official `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (~1.75 GB):
//! - 5 Qwen3-style non-causal block-diffusion layers (`hidden=6656`, `inter=19968`, `32Q/8KV`, `head_dim=128`)
//! - W4A16 `fractional_q4` (gs=256, FP16 scale/offset) projections + BF16 grouped dynamic convolutions
//!   (`kernel_size=2`, `group_size=16`) around both attention and MLP
//! - Target hidden-state context injection from layers `[1, 13, 25, 37, 49]` via `fc` + `hidden_norm`
//! - Shared target un-normed `embed_tokens` and `lm_head` (`output_multiplier=1.0`, no softcap)
//! - GPU 2-pass Top-16 + low-rank bilinear Markov `CandidateSelector` (`rank=256`, `top_k=16`)

use crate::glimmer_model::{GlimmerMetalModel, GLIMMER_SWA_RING_CAP, GLIMMER_SWA_RING_MASK};
use anyhow::{Context, Result};
use gallop_metal::glimmer_kernels::{
    encode_glimmer_bf16_matmul_mma16x64, encode_glimmer_dflash2_attn,
    encode_glimmer_dflash2_grouped_conv, encode_glimmer_dflash2_qk_norm_rope,
    encode_glimmer_embed, encode_glimmer_matmul_frac_q4,
    encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu, encode_glimmer_matmul_frac_q4_mma16x32,
    encode_glimmer_matmul_frac_q4_mma32x64, encode_glimmer_rmsnorm_quant,
    encode_glimmer_topk16_2pass, FracQ4Weight, GlimmerBuf, GlimmerNormMode,
};
use gallop_metal::{KernelDispatcher, MetalBuffer, MetalContext};
use gallop_weights::GlimmerDflash2Files;
use half::bf16;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;
use std::path::Path;
use std::sync::Arc;
use tracing::info;

#[derive(Clone, Copy)]
struct DFlashFracQ4 {
    packed_off: usize,
    scale_off: usize,
    offset_off: usize,
}

struct DFlash2LayerWeights {
    input_ln_off: usize,
    post_attn_ln_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    attn_conv_base_off: usize,
    attn_conv_proj_off: usize,
    mlp_conv_base_off: usize,
    mlp_conv_proj_off: usize,
    q_proj: DFlashFracQ4,
    k_proj: DFlashFracQ4,
    v_proj: DFlashFracQ4,
    o_proj: DFlashFracQ4,
    mlp_gate: DFlashFracQ4,
    mlp_up: DFlashFracQ4,
    mlp_down: DFlashFracQ4,
}

struct DFlash2KvLayer {
    k: MetalBuffer,
    v: MetalBuffer,
}

struct DFlash2Scratch {
    max_inject: usize,
    token_ids: MetalBuffer,      // [16] u32
    ctx_h: MetalBuffer,          // [max_inject, 6656] f32
    hidden: MetalBuffer,         // [16, 6656] f32
    normed: MetalBuffer,         // [16, 6656] f32
    conv_coeffs: MetalBuffer,    // [16, 1664] f32
    conv_in: MetalBuffer,        // [16, 6656] f32
    q: MetalBuffer,              // [16, 4096] f32
    k: MetalBuffer,              // [max_inject, 1024] f32
    v: MetalBuffer,              // [max_inject, 1024] f32
    attn_out: MetalBuffer,       // [16, 4096] f32
    attn_partial_out: MetalBuffer, // [16, 32, 4, 128] f32 (1.0 MiB)
    attn_partial_ml: MetalBuffer,  // [16, 32, 4, 2] f32 (16 KiB)
    sub_out: MetalBuffer,        // [16, 6656] f32
    mlp_mid: MetalBuffer,        // [16, 19968] f32
    logits: MetalBuffer,         // [15, 202048] f32
    topk_blk_vals: MetalBuffer,  // [15, 1024] f32
    topk_blk_idxs: MetalBuffer,  // [15, 1024] u32
    topk_vals: MetalBuffer,      // [15, 16] f32
    topk_idxs: MetalBuffer,      // [15, 16] u32
    selector_gate: MetalBuffer,  // [15, 256] f32
}

/// Per-request verification budget, tuned to the kernels that verify the drafts.
///
/// Exact verification makes every extra row expensive, so it shortens or suspends blocks
/// early. The default matrix verification is cheap enough to always check seven drafts
/// and to back off only after repeated losses.
pub struct DflashBudget {
    exact: bool,
    drafts: usize,
    slow_rounds: usize,
    zero_rounds: usize,
    cooldown: usize,
    decode_ms: f32,
}

impl DflashBudget {
    pub fn new(exact: bool) -> Self {
        Self { exact, drafts: 7, slow_rounds: 0, zero_rounds: 0, cooldown: 0, decode_ms: 53.0 }
    }

    /// Reserve one output for the target's correction or bonus token.
    /// Zero means perform a normal decode step without running the drafter.
    pub fn limit(&self, remaining: usize) -> usize {
        if self.cooldown > 0 || remaining < 4 {
            return 0;
        }
        self.drafts.min(remaining - 1)
    }

    /// Greedy drafts are deterministic. With exact verification and a diffuse first slot,
    /// a rejection wastes the rest of the block, so verify only the first candidate.
    /// Never condition the sampled path on a proposed token.
    pub fn greedy_limit(&self, remaining: usize, first_confidence: f32) -> usize {
        if self.limit(remaining) == 0 {
            return 0;
        }
        if self.exact && first_confidence < 0.25 {
            1
        } else {
            7.min(remaining - 1)
        }
    }

    pub fn record_decode(&mut self, elapsed_ms: f32) {
        self.cooldown = self.cooldown.saturating_sub(1);
        if (1.0..500.0).contains(&elapsed_ms) {
            self.decode_ms = 0.8 * self.decode_ms + 0.2 * elapsed_ms;
        }
    }

    pub fn record_block(&mut self, drafted: usize, accepted: usize, elapsed_ms: f32) {
        let tokens = (accepted + 1) as f32;
        if self.exact {
            if elapsed_ms > tokens * self.decode_ms {
                // Probe with a smaller block before suspending speculation.
                self.drafts = 3;
                self.slow_rounds += 1;
                if self.slow_rounds >= 3 || (drafted <= 3 && self.slow_rounds >= 2) {
                    self.cooldown = 8;
                    self.slow_rounds = 0;
                }
            } else {
                self.slow_rounds = 0;
                if accepted == drafted {
                    self.drafts = 7;
                }
            }
            return;
        }
        // Pause after four rounds below 92% of plain decode, or three with no accepts.
        let slow = tokens * self.decode_ms < 0.92 * elapsed_ms;
        self.slow_rounds = if slow { self.slow_rounds + 1 } else { 0 };
        self.zero_rounds = if accepted == 0 { self.zero_rounds + 1 } else { 0 };
        if self.zero_rounds >= 3 || self.slow_rounds >= 4 {
            self.cooldown = 8;
            self.zero_rounds = 0;
            self.slow_rounds = 0;
        }
    }
}

/// Choose optimal DFlash-2 draft verification length (`7` for `B=8` vs `15` for `B=16`)
/// by maximizing expected accepted tokens per millisecond: `E[tokens] / T_step`.
pub fn choose_dflash2_verify_len(slot_probs: &[f32], t8_ms: f32, t16_ms: f32) -> usize {
    let n = slot_probs.len();
    if n <= 7 {
        return n;
    }
    let k8 = 7.min(n);
    let k16 = 15.min(n);
    let mut prod = 1.0f32;
    let mut e8 = 1.0f32;
    let mut e16 = 1.0f32;
    for (i, &p) in slot_probs.iter().take(k16).enumerate() {
        prod *= p.clamp(0.0, 1.0);
        if i < k8 {
            e8 += prod;
        }
        e16 += prod;
    }
    if (e8 / t8_ms.max(1.0)) > (e16 / t16_ms.max(1.0)) {
        k8
    } else {
        k16
    }
}

/// Drafted block plus sparse proposal distributions `q` for exact speculative rejection sampling.
pub struct Dflash2SampledDraft {
    pub tokens: Vec<u32>,
    /// Candidate token IDs per draft slot (`len = n_draft`, each `len = top_k`).
    pub cand_ids: Vec<Vec<u32>>,
    /// Exact softmax probabilities over `cand_ids` at the requested `temperature`.
    pub q_probs: Vec<Vec<f32>>,
}

#[inline]
pub fn xorshift64_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
pub fn softmax_f32_inplace(vals: &mut [f32]) {
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in vals.iter_mut() {
            *v *= inv;
        }
    }
}

#[inline]
fn sample_categorical(probs: &[f32], rng: &mut u64) -> usize {
    let u = xorshift64_f32(rng);
    let mut cdf = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u <= cdf {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

/// Exact Leviathan/Chen rejection step for one draft position with sparse proposal `q`.
/// Returns `Ok(())` when `draft_tok` is accepted, or `Err(bonus_tok)` sampled from
/// `normalize(max(0, p - q))` (falling back to `p` if residual mass is zero).
pub fn dflash2_rejection_step(
    target_logits: &[f32],
    temperature: f32,
    draft_tok: u32,
    cand_ids: &[u32],
    q_probs: &[f32],
    rng: &mut u64,
) -> std::result::Result<(), u32> {
    let inv_t = 1.0 / temperature.max(1e-5);
    let max_l = target_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut p = Vec::with_capacity(target_logits.len());
    let mut sum_p = 0.0f32;
    for &l in target_logits {
        let e = ((l - max_l) * inv_t).exp();
        p.push(e);
        sum_p += e;
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return Err(0);
    }
    let inv_sum = 1.0 / sum_p;
    for v in &mut p {
        *v *= inv_sum;
    }

    let mut q_d = 0.0f32;
    for (&cid, &qp) in cand_ids.iter().zip(q_probs.iter()) {
        if cid == draft_tok {
            q_d += qp;
        }
    }
    let p_d = p.get(draft_tok as usize).copied().unwrap_or(0.0);
    let u = xorshift64_f32(rng);
    if q_d > 0.0 && u * q_d <= p_d {
        return Ok(());
    }

    // Residual r = max(0, p - q) (sparse subtraction of q over Top-16 candidates)
    let mut r = p.clone();
    for (&cid, &qp) in cand_ids.iter().zip(q_probs.iter()) {
        if let Some(slot) = r.get_mut(cid as usize) {
            *slot = (*slot - qp).max(0.0);
        }
    }
    let r_sum: f32 = r.iter().sum();
    let dist = if r_sum > 1e-12 && r_sum.is_finite() {
        let inv_r = 1.0 / r_sum;
        for v in &mut r {
            *v *= inv_r;
        }
        &r
    } else {
        &p
    };
    Err(sample_categorical(dist, rng) as u32)
}

/// Loaded Metal 4 DFlash-2 drafter paired with `GlimmerMetalModel`.
pub struct GlimmerDflash2Model {
    ctx: Arc<MetalContext>,
    pub files: GlimmerDflash2Files,
    shard_buf: MetalBuffer,
    fc: DFlashFracQ4,
    hidden_norm_off: usize,
    final_norm_off: usize,
    selector_hidden_proj_off: usize,
    selector_prev_off: usize,
    selector_next_off: usize,
    layers: Vec<DFlash2LayerWeights>,
    kv: Vec<DFlash2KvLayer>,
    scratch: DFlash2Scratch,
    pub ctx_len: usize,
    /// Diagnostic / tuning controls for `CandidateSelector` unary logit transform.
    pub selector_output_mult: f32,
    pub selector_softcap: f32,
    pub use_candidate_selector: bool,
    /// Target model logit scaling (`output_multiplier`, `final_logit_softcapping`) for calibrated greedy confidence.
    pub target_output_mult: f32,
    pub target_softcap: f32,
    pub last_unary_abs_max: f32,
    pub last_dot_abs_max: f32,
}

impl GlimmerDflash2Model {
    pub fn load(ctx: Arc<MetalContext>, dir: impl AsRef<Path>) -> Result<Self> {
        let files = GlimmerDflash2Files::open(dir)?;
        let cfg = &files.config;
        let shard_buf = unsafe { ctx.wrap_mmap_no_copy(files.shard.as_ptr(), files.shard.byte_len())? };

        let get_off = |name: &str| -> Result<usize> {
            Ok(files
                .get(name)
                .with_context(|| format!("missing DFlash-2 tensor {name}"))?
                .file_offset)
        };
        let get_q4 = |prefix: &str| -> Result<DFlashFracQ4> {
            Ok(DFlashFracQ4 {
                packed_off: get_off(&format!("{prefix}.weight_packed"))?,
                scale_off: get_off(&format!("{prefix}.weight_scale"))?,
                offset_off: get_off(&format!("{prefix}.weight_offset"))?,
            })
        };

        let fc = get_q4("fc")?;
        let hidden_norm_off = get_off("hidden_norm.weight")?;
        let final_norm_off = get_off("norm.weight")?;
        let selector_hidden_proj_off = get_off("candidate_selector.hidden_projection.weight")?;
        let selector_prev_off = get_off("candidate_selector.predecessor_codebook")?;
        let selector_next_off = get_off("candidate_selector.successor_codebook")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv = Vec::with_capacity(cfg.num_hidden_layers);
        let kv_dim = cfg.kv_dim(); // 8 * 128 = 1024
        let kv_bytes = GLIMMER_SWA_RING_CAP * kv_dim * 2; // FP16 SWA-4096 ring

        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            layers.push(DFlash2LayerWeights {
                input_ln_off: get_off(&format!("{p}.input_layernorm.weight"))?,
                post_attn_ln_off: get_off(&format!("{p}.post_attention_layernorm.weight"))?,
                q_norm_off: get_off(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm_off: get_off(&format!("{p}.self_attn.k_norm.weight"))?,
                attn_conv_base_off: get_off(&format!("{p}.attention_conv.base_kernel"))?,
                attn_conv_proj_off: get_off(&format!("{p}.attention_conv.kernel_projection.weight"))?,
                mlp_conv_base_off: get_off(&format!("{p}.mlp_conv.base_kernel"))?,
                mlp_conv_proj_off: get_off(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
                q_proj: get_q4(&format!("{p}.self_attn.q_proj"))?,
                k_proj: get_q4(&format!("{p}.self_attn.k_proj"))?,
                v_proj: get_q4(&format!("{p}.self_attn.v_proj"))?,
                o_proj: get_q4(&format!("{p}.self_attn.o_proj"))?,
                mlp_gate: get_q4(&format!("{p}.mlp.gate_proj"))?,
                mlp_up: get_q4(&format!("{p}.mlp.up_proj"))?,
                mlp_down: get_q4(&format!("{p}.mlp.down_proj"))?,
            });
            kv.push(DFlash2KvLayer {
                k: ctx.alloc_buffer(kv_bytes)?,
                v: ctx.alloc_buffer(kv_bytes)?,
            });
        }

        let block_size = cfg.dflash_config.block_size; // 16
        let n_draft = block_size - 1; // 15
        let max_inject = 256usize; // matches GLIMMER_PREFILL_CHUNK
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let qd = cfg.q_dim();
        let conv_proj_dim = 2 * cfg.dflash_config.conv_kernel_size * (h / cfg.dflash_config.conv_group_size);
        let rank = cfg.dflash_config.selector_rank;
        let top_k = cfg.dflash_config.selector_top_k;

        let scratch = DFlash2Scratch {
            max_inject,
            token_ids: ctx.alloc_buffer(block_size * 4)?,
            ctx_h: ctx.alloc_buffer(max_inject * h * 4)?,
            hidden: ctx.alloc_buffer(block_size * h * 4)?,
            normed: ctx.alloc_buffer(block_size * h * 4)?,
            conv_coeffs: ctx.alloc_buffer(block_size * conv_proj_dim * 4)?,
            conv_in: ctx.alloc_buffer(block_size * h * 4)?,
            q: ctx.alloc_buffer(block_size * qd * 4)?,
            k: ctx.alloc_buffer(max_inject * kv_dim * 4)?,
            v: ctx.alloc_buffer(max_inject * kv_dim * 4)?,
            attn_out: ctx.alloc_buffer(block_size * qd * 4)?,
            attn_partial_out: ctx.alloc_buffer(block_size * cfg.num_attention_heads * 4 * cfg.head_dim * 4)?,
            attn_partial_ml: ctx.alloc_buffer(block_size * cfg.num_attention_heads * 4 * 2 * 4)?,
            sub_out: ctx.alloc_buffer(block_size * h * 4)?,
            mlp_mid: ctx.alloc_buffer(block_size * inter * 4)?,
            logits: ctx.alloc_buffer(n_draft * cfg.vocab_size * 4)?,
            topk_blk_vals: ctx.alloc_buffer(n_draft * 1024 * 4)?,
            topk_blk_idxs: ctx.alloc_buffer(n_draft * 1024 * 4)?,
            topk_vals: ctx.alloc_buffer(n_draft * top_k * 4)?,
            topk_idxs: ctx.alloc_buffer(n_draft * top_k * 4)?,
            selector_gate: ctx.alloc_buffer(n_draft * rank * 4)?,
        };

        info!(
            "GlimmerDflash2Model loaded: {} layers, block_size={}, mask_id={}, taps={:?}, weights={} MiB, KV={:.1} MiB",
            cfg.num_hidden_layers,
            block_size,
            cfg.dflash_config.mask_token_id,
            cfg.dflash_config.target_layer_ids,
            files.size_mib(),
            (cfg.num_hidden_layers * kv_bytes * 2) as f64 / (1024.0 * 1024.0)
        );

        Ok(Self {
            ctx,
            files,
            shard_buf,
            fc,
            hidden_norm_off,
            final_norm_off,
            selector_hidden_proj_off,
            selector_prev_off,
            selector_next_off,
            layers,
            kv,
            scratch,
            ctx_len: 0,
            selector_output_mult: 1.0,
            selector_softcap: 0.0,
            use_candidate_selector: true,
            target_output_mult: 0.19611613513818404,
            target_softcap: 20.0,
            last_unary_abs_max: 0.0,
            last_dot_abs_max: 0.0,
        })
    }

    #[inline]
    fn sbuf(&self, offset: usize) -> GlimmerBuf<'_> {
        GlimmerBuf {
            buf: &self.shard_buf,
            offset,
        }
    }

    #[inline]
    fn q4buf(&self, w: DFlashFracQ4) -> FracQ4Weight<'_> {
        FracQ4Weight {
            packed: self.sbuf(w.packed_off),
            scale: self.sbuf(w.scale_off),
            offset: self.sbuf(w.offset_off),
        }
    }

    pub fn block_size(&self) -> usize {
        self.files.config.dflash_config.block_size
    }

    pub fn n_draft(&self) -> usize {
        self.block_size().saturating_sub(1)
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn truncate(&mut self, new_ctx_len: usize) {
        self.ctx_len = self.ctx_len.min(new_ctx_len);
    }

    pub fn zeroize(&mut self) {
        self.ctx_len = 0;
        for l in &self.kv {
            unsafe {
                std::ptr::write_bytes(l.k.contents_ptr(), 0, l.k.len);
                std::ptr::write_bytes(l.v.contents_ptr(), 0, l.v.len);
            }
        }
    }

    /// Capture trailing `min(seq_len, sliding_window)` DFlash-2 FP16 KV slots in logical order.
    pub fn capture_kv_snapshot(&self, seq_len: usize) -> (Vec<Vec<u16>>, Vec<Vec<u16>>) {
        let kv_dim = self.files.config.kv_dim();
        let win = self.files.config.sliding_window;
        let kept = seq_len.min(win);
        let start = seq_len.saturating_sub(kept);
        let mut dk = Vec::with_capacity(self.kv.len());
        let mut dv = Vec::with_capacity(self.kv.len());
        for l in &self.kv {
            let mut k_out = vec![0u16; kept * kv_dim];
            let mut v_out = vec![0u16; kept * kv_dim];
            unsafe {
                let kp = l.k.contents_ptr() as *const u16;
                let vp = l.v.contents_ptr() as *const u16;
                for i in 0..kept {
                    let slot = (start + i) & (GLIMMER_SWA_RING_CAP - 1);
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
            dk.push(k_out);
            dv.push(v_out);
        }
        (dk, dv)
    }

    /// Restore DFlash-2 FP16 KV ring buffer from a logical-order snapshot ending at `seq_len`.
    pub fn restore_kv_snapshot(
        &mut self,
        seq_len: usize,
        dk: &[Vec<u16>],
        dv: &[Vec<u16>],
    ) -> bool {
        if dk.len() != self.kv.len() || dv.len() != self.kv.len() {
            return false;
        }
        let kv_dim = self.files.config.kv_dim();
        for (li, l) in self.kv.iter().enumerate() {
            if dk[li].len() != dv[li].len() || dk[li].len() % kv_dim != 0 {
                return false;
            }
            let kept = dk[li].len() / kv_dim;
            let start = seq_len.saturating_sub(kept);
            unsafe {
                let kp = l.k.contents_ptr() as *mut u16;
                let vp = l.v.contents_ptr() as *mut u16;
                for i in 0..kept {
                    let slot = (start + i) & (GLIMMER_SWA_RING_CAP - 1);
                    std::ptr::copy_nonoverlapping(
                        dk[li].as_ptr().add(i * kv_dim),
                        kp.add(slot * kv_dim),
                        kv_dim,
                    );
                    std::ptr::copy_nonoverlapping(
                        dv[li].as_ptr().add(i * kv_dim),
                        vp.add(slot * kv_dim),
                        kv_dim,
                    );
                }
            }
        }
        self.ctx_len = seq_len;
        true
    }

    /// Encode injecting `num_tokens` of captured target hidden states (`target.tap_hidden_buffer()[0..num_tokens]`)
    /// into DFlash-2's 5-layer SWA-4096 context KV cache at `[start_pos .. start_pos + num_tokens)`.
    fn encode_inject_from_target_taps(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        target: &GlimmerMetalModel,
        start_pos: usize,
        num_tokens: usize,
    ) {
        let cfg = &self.files.config;
        let h = cfg.hidden_size as u32;
        let n_taps = cfg.dflash_config.target_layer_ids.len() as u32;
        let fc_in = h * n_taps; // 33280
        let kvd = cfg.kv_dim() as u32; // 1024
        let n_heads = cfg.num_attention_heads as u32;
        let n_kv = cfg.num_key_value_heads as u32;
        let hd = cfg.head_dim as u32;
        let seq_u32 = num_tokens as u32;

        let tap_buf = GlimmerBuf {
            buf: target.tap_hidden_buffer(),
            offset: 0,
        };
        let ctx_h = GlimmerBuf { buf: &self.scratch.ctx_h, offset: 0 };
        let k_buf = GlimmerBuf { buf: &self.scratch.k, offset: 0 };
        let v_buf = GlimmerBuf { buf: &self.scratch.v, offset: 0 };
        let q_dummy = GlimmerBuf { buf: &self.scratch.q, offset: 0 };

        // 1. fc(tap) -> RMSNorm(hidden_norm.weight)
        // Use exact FP32-accumulator MMA (in_dim=33280 overflows FP16 mma64x64 accumulators!).
        if seq_u32 <= 8 {
            encode_glimmer_matmul_frac_q4(
                &self.ctx, enc, tap_buf, self.q4buf(self.fc), ctx_h, fc_in, h, seq_u32,
            );
        } else if seq_u32 <= 16 {
            encode_glimmer_matmul_frac_q4_mma16x32(
                &self.ctx, enc, tap_buf, self.q4buf(self.fc), ctx_h, fc_in, h, seq_u32,
            );
        } else {
            encode_glimmer_matmul_frac_q4_mma32x64(
                &self.ctx, enc, tap_buf, self.q4buf(self.fc), ctx_h, fc_in, h, seq_u32,
            );
        }
        encode_glimmer_rmsnorm_quant(
            &self.ctx,
            enc,
            ctx_h,
            self.sbuf(self.hidden_norm_off),
            ctx_h,
            h,
            seq_u32,
            cfg.rms_norm_eps,
            GlimmerNormMode::Standard,
            false,
        );

        // 2. Project K & V for all 5 draft layers and store into SWA-4096 ring KV cache
        for (li, lw) in self.layers.iter().enumerate() {
            if seq_u32 <= 8 {
                encode_glimmer_matmul_frac_q4(
                    &self.ctx, enc, ctx_h, self.q4buf(lw.k_proj), k_buf, h, kvd, seq_u32,
                );
                encode_glimmer_matmul_frac_q4(
                    &self.ctx, enc, ctx_h, self.q4buf(lw.v_proj), v_buf, h, kvd, seq_u32,
                );
            } else if seq_u32 <= 16 {
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, ctx_h, self.q4buf(lw.k_proj), k_buf, h, kvd, seq_u32,
                );
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, ctx_h, self.q4buf(lw.v_proj), v_buf, h, kvd, seq_u32,
                );
            } else {
                encode_glimmer_matmul_frac_q4_mma32x64(
                    &self.ctx, enc, ctx_h, self.q4buf(lw.k_proj), k_buf, h, kvd, seq_u32,
                );
                encode_glimmer_matmul_frac_q4_mma32x64(
                    &self.ctx, enc, ctx_h, self.q4buf(lw.v_proj), v_buf, h, kvd, seq_u32,
                );
            }
            encode_glimmer_dflash2_qk_norm_rope(
                &self.ctx,
                enc,
                q_dummy,
                k_buf,
                v_buf,
                self.sbuf(lw.q_norm_off),
                self.sbuf(lw.k_norm_off),
                GlimmerBuf { buf: &self.kv[li].k, offset: 0 },
                GlimmerBuf { buf: &self.kv[li].v, offset: 0 },
                n_heads,
                n_kv,
                hd,
                start_pos as u32,
                seq_u32,
                cfg.rope_theta,
                cfg.rms_norm_eps,
                GLIMMER_SWA_RING_MASK,
                true,
            );
        }
    }

    /// Inject `num_tokens` of captured target hidden states (`target.tap_hidden_buffer()[0..num_tokens]`)
    /// into DFlash-2's 5-layer SWA-4096 context KV cache at positions `[start_pos .. start_pos + num_tokens)`.
    pub fn inject_from_target_taps(
        &mut self,
        target: &GlimmerMetalModel,
        start_pos: usize,
        num_tokens: usize,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens > self.scratch.max_inject {
            anyhow::bail!(
                "DFlash-2 inject num_tokens={num_tokens} exceeds max_inject={}",
                self.scratch.max_inject
            );
        }
        let disp = KernelDispatcher::new(&self.ctx);
        disp.run_sync(|enc| {
            self.encode_inject_from_target_taps(enc, target, start_pos, num_tokens);
        });
        self.ctx_len = start_pos + num_tokens;
        Ok(())
    }

    /// Encode the 5-layer DFlash-2 GPU forward pass + shared LM head + Top-16 + `selector_gate` projection.
    fn encode_draft_block_gpu(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        target: &GlimmerMetalModel,
        ctx_len: usize,
        anchor_pos: usize,
    ) {
        let cfg = &self.files.config;
        let block_size = cfg.dflash_config.block_size; // 16
        let n_draft = block_size - 1; // 15
        let h = cfg.hidden_size as u32;
        let inter = cfg.intermediate_size as u32;
        let qd = cfg.q_dim() as u32;
        let kvd = cfg.kv_dim() as u32;
        let n_heads = cfg.num_attention_heads as u32;
        let n_kv = cfg.num_key_value_heads as u32;
        let hd = cfg.head_dim as u32;
        let conv_group = cfg.dflash_config.conv_group_size as u32;
        let conv_proj_dim = (2 * cfg.dflash_config.conv_kernel_size * (cfg.hidden_size / cfg.dflash_config.conv_group_size)) as u32;
        let rank = cfg.dflash_config.selector_rank;
        let vocab = cfg.vocab_size as u32;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        let tok_buf = GlimmerBuf { buf: &self.scratch.token_ids, offset: 0 };
        let hidden = GlimmerBuf { buf: &self.scratch.hidden, offset: 0 };
        let normed = GlimmerBuf { buf: &self.scratch.normed, offset: 0 };
        let conv_coeffs = GlimmerBuf { buf: &self.scratch.conv_coeffs, offset: 0 };
        let conv_in = GlimmerBuf { buf: &self.scratch.conv_in, offset: 0 };
        let q_buf = GlimmerBuf { buf: &self.scratch.q, offset: 0 };
        let k_buf = GlimmerBuf { buf: &self.scratch.k, offset: 0 };
        let v_buf = GlimmerBuf { buf: &self.scratch.v, offset: 0 };
        let attn_out = GlimmerBuf { buf: &self.scratch.attn_out, offset: 0 };
        let sub_out = GlimmerBuf { buf: &self.scratch.sub_out, offset: 0 };
        let mlp_mid = GlimmerBuf { buf: &self.scratch.mlp_mid, offset: 0 };
        let logits_buf = GlimmerBuf { buf: &self.scratch.logits, offset: 0 };

        {
            // 1. Un-normed token embeddings from target `embed_tokens`!
            encode_glimmer_embed(
                &self.ctx,
                enc,
                tok_buf,
                target.embed_weight_ref(),
                hidden,
                h,
                block_size as u32,
                cfg.rms_norm_eps,
                false, // DFlash-2 requires raw embeddings without embed_norm!
            );

            // 2. 5 DFlash-2 block-diffusion layers (W4A16, no activation quant)
            for (li, lw) in self.layers.iter().enumerate() {
                // Pre-attention RMSNorm
                encode_glimmer_rmsnorm_quant(
                    &self.ctx,
                    enc,
                    hidden,
                    self.sbuf(lw.input_ln_off),
                    normed,
                    h,
                    block_size as u32,
                    cfg.rms_norm_eps,
                    GlimmerNormMode::Standard,
                    false,
                );
                // Attention input grouped conv (prepare)
                encode_glimmer_bf16_matmul_mma16x64(
                    &self.ctx,
                    enc,
                    normed,
                    self.sbuf(lw.attn_conv_proj_off),
                    conv_coeffs,
                    h,
                    conv_proj_dim,
                    block_size as u32,
                );
                encode_glimmer_dflash2_grouped_conv(
                    &self.ctx,
                    enc,
                    normed,
                    conv_coeffs,
                    self.sbuf(lw.attn_conv_base_off),
                    conv_in,
                    h,
                    block_size as u32,
                    conv_group,
                    0,
                    false,
                );
                // Q, K, V projections (MMA 32x64)
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, conv_in, self.q4buf(lw.q_proj), q_buf, h, qd, block_size as u32,
                );
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, conv_in, self.q4buf(lw.k_proj), k_buf, h, kvd, block_size as u32,
                );
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, conv_in, self.q4buf(lw.v_proj), v_buf, h, kvd, block_size as u32,
                );
                // Weighted QK-Norm + RoPE (in-place, write_kv=false)
                let k_ctx = GlimmerBuf { buf: &self.kv[li].k, offset: 0 };
                let v_ctx = GlimmerBuf { buf: &self.kv[li].v, offset: 0 };
                encode_glimmer_dflash2_qk_norm_rope(
                    &self.ctx,
                    enc,
                    q_buf,
                    k_buf,
                    v_buf,
                    self.sbuf(lw.q_norm_off),
                    self.sbuf(lw.k_norm_off),
                    k_ctx,
                    v_ctx,
                    n_heads,
                    n_kv,
                    hd,
                    anchor_pos as u32,
                    block_size as u32,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    GLIMMER_SWA_RING_MASK,
                    false,
                );
                // Non-causal attention over [cached ctx_KV] U [block_KV]
                encode_glimmer_dflash2_attn(
                    &self.ctx,
                    enc,
                    q_buf,
                    k_ctx,
                    v_ctx,
                    k_buf,
                    v_buf,
                    attn_out,
                    GlimmerBuf { buf: &self.scratch.attn_partial_out, offset: 0 },
                    GlimmerBuf { buf: &self.scratch.attn_partial_ml, offset: 0 },
                    ctx_len as u32,
                    block_size as u32,
                    cfg.sliding_window as u32,
                    n_heads,
                    n_kv,
                    attn_scale,
                    GLIMMER_SWA_RING_MASK,
                );
                // o_proj -> output grouped conv (finish) + residual add into hidden
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, attn_out, self.q4buf(lw.o_proj), sub_out, qd, h, block_size as u32,
                );
                encode_glimmer_dflash2_grouped_conv(
                    &self.ctx,
                    enc,
                    sub_out,
                    conv_coeffs,
                    self.sbuf(lw.attn_conv_base_off),
                    hidden,
                    h,
                    block_size as u32,
                    conv_group,
                    1,
                    true, // residual add into hidden!
                );

                // Post-attention RMSNorm
                encode_glimmer_rmsnorm_quant(
                    &self.ctx,
                    enc,
                    hidden,
                    self.sbuf(lw.post_attn_ln_off),
                    normed,
                    h,
                    block_size as u32,
                    cfg.rms_norm_eps,
                    GlimmerNormMode::Standard,
                    false,
                );
                // MLP input grouped conv (prepare)
                encode_glimmer_bf16_matmul_mma16x64(
                    &self.ctx,
                    enc,
                    normed,
                    self.sbuf(lw.mlp_conv_proj_off),
                    conv_coeffs,
                    h,
                    conv_proj_dim,
                    block_size as u32,
                );
                encode_glimmer_dflash2_grouped_conv(
                    &self.ctx,
                    enc,
                    normed,
                    conv_coeffs,
                    self.sbuf(lw.mlp_conv_base_off),
                    conv_in,
                    h,
                    block_size as u32,
                    conv_group,
                    0,
                    false,
                );
                // SwiGLU MLP (fused 16x16 MMA gate+up+SiLU, zero extra quant!)
                encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu(
                    &self.ctx,
                    enc,
                    conv_in,
                    self.q4buf(lw.mlp_gate),
                    self.q4buf(lw.mlp_up),
                    mlp_mid,
                    h,
                    inter,
                    block_size as u32,
                );
                encode_glimmer_matmul_frac_q4_mma16x32(
                    &self.ctx, enc, mlp_mid, self.q4buf(lw.mlp_down), sub_out, inter, h, block_size as u32,
                );
                // MLP output grouped conv (finish) + residual add into hidden
                encode_glimmer_dflash2_grouped_conv(
                    &self.ctx,
                    enc,
                    sub_out,
                    conv_coeffs,
                    self.sbuf(lw.mlp_conv_base_off),
                    hidden,
                    h,
                    block_size as u32,
                    conv_group,
                    1,
                    true,
                );
            }

            // 3. Final RMSNorm on draft positions [1..block_size] (15 rows!)
            let draft_hidden = GlimmerBuf {
                buf: &self.scratch.hidden,
                offset: cfg.hidden_size * 4, // skip row 0 (anchor)
            };
            let draft_emb = GlimmerBuf { buf: &self.scratch.normed, offset: 0 };
            encode_glimmer_rmsnorm_quant(
                &self.ctx,
                enc,
                draft_hidden,
                self.sbuf(self.final_norm_off),
                draft_emb,
                h,
                n_draft as u32,
                cfg.rms_norm_eps,
                GlimmerNormMode::Standard,
                false,
            );

            // 4. Shared Target LM Head (output_multiplier=1.0, NO softcap!) + GPU 2-Pass Top-16
            encode_glimmer_matmul_frac_q4_mma16x32(
                &self.ctx,
                enc,
                draft_emb,
                target.lm_head_weight_ref(),
                logits_buf,
                h,
                vocab,
                n_draft as u32,
            );
            encode_glimmer_topk16_2pass(
                &self.ctx,
                enc,
                logits_buf,
                GlimmerBuf { buf: &self.scratch.topk_blk_vals, offset: 0 },
                GlimmerBuf { buf: &self.scratch.topk_blk_idxs, offset: 0 },
                GlimmerBuf { buf: &self.scratch.topk_vals, offset: 0 },
                GlimmerBuf { buf: &self.scratch.topk_idxs, offset: 0 },
                vocab,
                n_draft as u32,
            );

            // 5. CandidateSelector hidden_projection(draft_emb) -> [15, 256]
            encode_glimmer_bf16_matmul_mma16x64(
                &self.ctx,
                enc,
                draft_emb,
                self.sbuf(self.selector_hidden_proj_off),
                GlimmerBuf { buf: &self.scratch.selector_gate, offset: 0 },
                h,
                rank as u32,
                n_draft as u32,
            );
        }
    }

    #[inline]
    fn fill_draft_token_ids(&self, anchor_tok: u32) {
        let block_size = self.files.config.dflash_config.block_size;
        let mask_id = self.files.config.dflash_config.mask_token_id;
        unsafe {
            let ptr = self.scratch.token_ids.contents_ptr() as *mut u32;
            *ptr = anchor_tok;
            for i in 1..block_size {
                *ptr.add(i) = mask_id;
            }
        }
    }

    fn walk_greedy_with_conf(&mut self, anchor_tok: u32) -> (Vec<u32>, Vec<f32>) {
        let cfg = &self.files.config;
        let n_draft = cfg.dflash_config.block_size - 1;
        let rank = cfg.dflash_config.selector_rank;
        let top_k = cfg.dflash_config.selector_top_k;

        let cand_vals = unsafe {
            std::slice::from_raw_parts(self.scratch.topk_vals.contents_ptr() as *const f32, n_draft * top_k)
        };
        let cand_ids = unsafe {
            std::slice::from_raw_parts(self.scratch.topk_idxs.contents_ptr() as *const u32, n_draft * top_k)
        };
        let gates = unsafe {
            std::slice::from_raw_parts(self.scratch.selector_gate.contents_ptr() as *const f32, n_draft * rank)
        };

        let base_ptr = self.files.shard.as_ptr();
        let prev_table = unsafe { base_ptr.add(self.selector_prev_off) };
        let next_table = unsafe { base_ptr.add(self.selector_next_off) };

        let mut cond = vec![0.0f32; rank];
        let mut draft_tokens = Vec::with_capacity(n_draft);
        let mut slot_probs = Vec::with_capacity(n_draft);
        let mut scores = Vec::with_capacity(top_k);
        let mut prev_tok = anchor_tok as usize;
        let mut max_u = 0.0f32;
        let mut max_d = 0.0f32;

        for s in 0..n_draft {
            scores.clear();
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            if !self.use_candidate_selector {
                for c in 0..top_k {
                    let v = cand_vals[s * top_k + c];
                    scores.push(v);
                    if v > best_score {
                        best_score = v;
                        best_idx = c;
                    }
                }
                max_u = max_u.max(best_score.abs());
            } else {
                let gate_row = &gates[s * rank..(s + 1) * rank];
                let prev_row_ptr = unsafe { prev_table.add(prev_tok * rank * 2) };
                for r in 0..rank {
                    let lo = unsafe { *prev_row_ptr.add(r * 2) };
                    let hi = unsafe { *prev_row_ptr.add(r * 2 + 1) };
                    let pv = bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32();
                    cond[r] = pv * gate_row[r];
                }
                for c in 0..top_k {
                    let cid = cand_ids[s * top_k + c] as usize;
                    let mut unary = cand_vals[s * top_k + c] * self.selector_output_mult;
                    if self.selector_softcap > 0.0 {
                        unary = self.selector_softcap * (unary / self.selector_softcap).tanh();
                    }
                    max_u = max_u.max(unary.abs());
                    let next_row_ptr = unsafe { next_table.add(cid * rank * 2) };
                    let mut dot = 0.0f32;
                    for r in 0..rank {
                        let lo = unsafe { *next_row_ptr.add(r * 2) };
                        let hi = unsafe { *next_row_ptr.add(r * 2 + 1) };
                        let nv = bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32();
                        dot += cond[r] * nv;
                    }
                    max_d = max_d.max(dot.abs());
                    let score = unary + dot;
                    scores.push(score);
                    if score > best_score {
                        best_score = score;
                        best_idx = c;
                    }
                }
            }
            // Calibrated confidence probability for `choose_dflash2_verify_len` (greedy argmax untouched!)
            let conf_scale = self.target_output_mult.max(1e-4);
            let mut sum_exp = 0.0f32;
            for &sc in &scores {
                sum_exp += ((sc - best_score) * conf_scale).exp();
            }
            let top1_p = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let best_tok = cand_ids[s * top_k + best_idx];
            draft_tokens.push(best_tok);
            slot_probs.push(top1_p);
            prev_tok = best_tok as usize;
        }
        self.last_unary_abs_max = max_u;
        self.last_dot_abs_max = max_d;
        (draft_tokens, slot_probs)
    }

    fn walk_sampled(&mut self, anchor_tok: u32, temperature: f32, rng: &mut u64) -> Dflash2SampledDraft {
        let cfg = &self.files.config;
        let n_draft = cfg.dflash_config.block_size - 1;
        let rank = cfg.dflash_config.selector_rank;
        let top_k = cfg.dflash_config.selector_top_k;
        let inv_t = 1.0 / temperature.max(1e-5);

        let cand_vals = unsafe {
            std::slice::from_raw_parts(self.scratch.topk_vals.contents_ptr() as *const f32, n_draft * top_k)
        };
        let cand_ids_raw = unsafe {
            std::slice::from_raw_parts(self.scratch.topk_idxs.contents_ptr() as *const u32, n_draft * top_k)
        };
        let gates = unsafe {
            std::slice::from_raw_parts(self.scratch.selector_gate.contents_ptr() as *const f32, n_draft * rank)
        };

        let base_ptr = self.files.shard.as_ptr();
        let prev_table = unsafe { base_ptr.add(self.selector_prev_off) };
        let next_table = unsafe { base_ptr.add(self.selector_next_off) };

        let mut cond = vec![0.0f32; rank];
        let mut tokens = Vec::with_capacity(n_draft);
        let mut cand_ids = Vec::with_capacity(n_draft);
        let mut q_probs = Vec::with_capacity(n_draft);
        let mut prev_tok = anchor_tok as usize;
        let mut max_u = 0.0f32;
        let mut max_d = 0.0f32;

        for s in 0..n_draft {
            let slot_ids = cand_ids_raw[s * top_k..(s + 1) * top_k].to_vec();
            let mut scores = Vec::with_capacity(top_k);
            if self.use_candidate_selector {
                let gate_row = &gates[s * rank..(s + 1) * rank];
                let prev_row_ptr = unsafe { prev_table.add(prev_tok * rank * 2) };
                for r in 0..rank {
                    let lo = unsafe { *prev_row_ptr.add(r * 2) };
                    let hi = unsafe { *prev_row_ptr.add(r * 2 + 1) };
                    let pv = bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32();
                    cond[r] = pv * gate_row[r];
                }
                for c in 0..top_k {
                    let cid = slot_ids[c] as usize;
                    let mut unary = cand_vals[s * top_k + c] * self.selector_output_mult;
                    if self.selector_softcap > 0.0 {
                        unary = self.selector_softcap * (unary / self.selector_softcap).tanh();
                    }
                    max_u = max_u.max(unary.abs());
                    let next_row_ptr = unsafe { next_table.add(cid * rank * 2) };
                    let mut dot = 0.0f32;
                    for r in 0..rank {
                        let lo = unsafe { *next_row_ptr.add(r * 2) };
                        let hi = unsafe { *next_row_ptr.add(r * 2 + 1) };
                        let nv = bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32();
                        dot += cond[r] * nv;
                    }
                    max_d = max_d.max(dot.abs());
                    scores.push((unary + dot) * inv_t);
                }
            } else {
                for c in 0..top_k {
                    scores.push(cand_vals[s * top_k + c] * inv_t);
                }
            }
            softmax_f32_inplace(&mut scores);
            let picked_idx = sample_categorical(&scores, rng);
            let picked_tok = slot_ids[picked_idx];
            tokens.push(picked_tok);
            cand_ids.push(slot_ids);
            q_probs.push(scores);
            prev_tok = picked_tok as usize;
        }
        self.last_unary_abs_max = max_u;
        self.last_dot_abs_max = max_d;
        Dflash2SampledDraft { tokens, cand_ids, q_probs }
    }

    /// Run 1 parallel block-diffusion forward pass (`B=16`) + greedy Markov walk.
    pub fn draft_block_greedy(
        &mut self,
        target: &GlimmerMetalModel,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<Vec<u32>> {
        Ok(self.draft_block_greedy_with_conf(target, anchor_tok, anchor_pos)?.0)
    }

    /// Run 1 parallel block-diffusion forward pass (`B=16`) + greedy Markov walk returning `(drafts, top1_probs)`.
    pub fn draft_block_greedy_with_conf(
        &mut self,
        target: &GlimmerMetalModel,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.target_output_mult = target.files.config.text_config.output_multiplier;
        self.target_softcap = target.files.config.text_config.final_logit_softcapping;
        self.fill_draft_token_ids(anchor_tok);
        let disp = KernelDispatcher::new(&self.ctx);
        disp.run_sync(|enc| {
            self.encode_draft_block_gpu(enc, target, self.ctx_len, anchor_pos);
        });
        Ok(self.walk_greedy_with_conf(anchor_tok))
    }

    /// Fused single-command-buffer `inject(previous taps) + draft(new block)` (eliminates CPU<->GPU bubble!).
    pub fn inject_and_draft_greedy_with_conf(
        &mut self,
        target: &GlimmerMetalModel,
        inject_start_pos: usize,
        inject_num_tokens: usize,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if inject_num_tokens > self.scratch.max_inject {
            anyhow::bail!(
                "DFlash-2 inject num_tokens={inject_num_tokens} exceeds max_inject={}",
                self.scratch.max_inject
            );
        }
        self.target_output_mult = target.files.config.text_config.output_multiplier;
        self.target_softcap = target.files.config.text_config.final_logit_softcapping;
        let next_ctx_len = if inject_num_tokens > 0 {
            inject_start_pos + inject_num_tokens
        } else {
            self.ctx_len
        };
        self.fill_draft_token_ids(anchor_tok);
        let disp = KernelDispatcher::new(&self.ctx);
        disp.run_sync(|enc| {
            if inject_num_tokens > 0 {
                self.encode_inject_from_target_taps(enc, target, inject_start_pos, inject_num_tokens);
            }
            self.encode_draft_block_gpu(enc, target, next_ctx_len, anchor_pos);
        });
        self.ctx_len = next_ctx_len;
        Ok(self.walk_greedy_with_conf(anchor_tok))
    }

    /// Run 1 parallel block-diffusion forward pass (`B=16`) + sampled Markov walk (`temperature > 0`).
    pub fn draft_block_sampled(
        &mut self,
        target: &GlimmerMetalModel,
        anchor_tok: u32,
        anchor_pos: usize,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2SampledDraft> {
        self.target_output_mult = target.files.config.text_config.output_multiplier;
        self.target_softcap = target.files.config.text_config.final_logit_softcapping;
        self.fill_draft_token_ids(anchor_tok);
        let disp = KernelDispatcher::new(&self.ctx);
        disp.run_sync(|enc| {
            self.encode_draft_block_gpu(enc, target, self.ctx_len, anchor_pos);
        });
        Ok(self.walk_sampled(anchor_tok, temperature, rng))
    }

    /// Fused single-command-buffer `inject(previous taps) + draft_sampled(new block)` for `temperature > 0`.
    pub fn inject_and_draft_sampled(
        &mut self,
        target: &GlimmerMetalModel,
        inject_start_pos: usize,
        inject_num_tokens: usize,
        anchor_tok: u32,
        anchor_pos: usize,
        temperature: f32,
        rng: &mut u64,
    ) -> Result<Dflash2SampledDraft> {
        if inject_num_tokens > self.scratch.max_inject {
            anyhow::bail!(
                "DFlash-2 inject num_tokens={inject_num_tokens} exceeds max_inject={}",
                self.scratch.max_inject
            );
        }
        self.target_output_mult = target.files.config.text_config.output_multiplier;
        self.target_softcap = target.files.config.text_config.final_logit_softcapping;
        let next_ctx_len = if inject_num_tokens > 0 {
            inject_start_pos + inject_num_tokens
        } else {
            self.ctx_len
        };
        self.fill_draft_token_ids(anchor_tok);
        let disp = KernelDispatcher::new(&self.ctx);
        disp.run_sync(|enc| {
            if inject_num_tokens > 0 {
                self.encode_inject_from_target_taps(enc, target, inject_start_pos, inject_num_tokens);
            }
            self.encode_draft_block_gpu(enc, target, next_ctx_len, anchor_pos);
        });
        self.ctx_len = next_ctx_len;
        Ok(self.walk_sampled(anchor_tok, temperature, rng))
    }

    /// Read diagnostic stats for the injected `ctx_h` buffer (min/max/rms/non-finite count).
    pub fn ctx_h_stats(&self, num_tokens: usize) -> (f32, f32, usize) {
        let len = num_tokens * self.files.config.hidden_size;
        let s = unsafe { std::slice::from_raw_parts(self.scratch.ctx_h.contents_ptr() as *const f32, len) };
        let mut amax = 0.0f32;
        let mut sumsq = 0.0f64;
        let mut nonfinite = 0usize;
        for &v in s {
            if v.is_finite() {
                amax = amax.max(v.abs());
                sumsq += (v as f64) * (v as f64);
            } else {
                nonfinite += 1;
            }
        }
        let rms = if len > nonfinite {
            (sumsq / (len - nonfinite) as f64).sqrt() as f32
        } else {
            f32::NAN
        };
        (amax, rms, nonfinite)
    }
}

/// Runtime tracker + optional loaded `GlimmerDflash2Model` drafter.
pub struct GlimmerDflash2Engine {
    pub enabled: bool,
    pub model: Option<GlimmerDflash2Model>,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub total_steps: u64,
}

impl GlimmerDflash2Engine {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            model: None,
            total_drafted: 0,
            total_accepted: 0,
            total_steps: 0,
        }
    }

    pub fn try_load_for_model(ctx: Arc<MetalContext>, model_dir: &Path, enabled: bool) -> Self {
        if !enabled {
            return Self::new(false);
        }
        let mut eng = Self::new(true);
        if let Some(assist_dir) = GlimmerDflash2Files::discover_for_model(model_dir) {
            match GlimmerDflash2Model::load(ctx, &assist_dir) {
                Ok(m) => {
                    eng.model = Some(m);
                }
                Err(e) => {
                    tracing::warn!("DFlash-2 assistant load failed ({}): {e}", assist_dir.display());
                }
            }
        }
        eng
    }

    pub fn is_ready(&self) -> bool {
        self.enabled && self.model.is_some()
    }

    pub fn mean_accepted(&self) -> f32 {
        if self.total_steps == 0 {
            0.0
        } else {
            self.total_accepted as f32 / self.total_steps as f32
        }
    }

    pub fn reset(&mut self) {
        if let Some(m) = self.model.as_mut() {
            m.reset();
        }
    }

    pub fn zeroize(&mut self) {
        if let Some(m) = self.model.as_mut() {
            m.zeroize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_metal::glimmer_kernels::{
        encode_glimmer_matmul_frac_q4_fused2_silu, encode_glimmer_matmul_frac_q4_mma16x32,
        encode_glimmer_matmul_frac_q4_mma64x64, encode_glimmer_matmul_frac_q4_u4_2row,
    };
    use std::path::PathBuf;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn bench_real_glimmer_kernels_on_assistant_weights() {
        let home = std::env::var("HOME").unwrap();
        let dir = PathBuf::from(home).join(".gallop/models/Muse-Glimmer-1.5-30B-INT4-assistant");
        if !dir.join("model.safetensors").exists() {
            println!("Skipping: assistant weights not present");
            return;
        }
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let df = GlimmerDflash2Model::load(ctx.clone(), &dir).expect("load dflash2");
        let disp = KernelDispatcher::new(&ctx);

        let x_buf = ctx.alloc_buffer(128 * 19968 * 4).unwrap();
        let y_buf = ctx.alloc_buffer(128 * 19968 * 4).unwrap();
        // Fill x with small non-zero values
        unsafe {
            let p = x_buf.contents_ptr() as *mut f32;
            for i in 0..(128 * 19968) {
                *p.add(i) = ((i % 17) as f32 - 8.0) * 0.01;
            }
        }
        let lw0 = &df.layers[0];
        let x = GlimmerBuf { buf: &x_buf, offset: 0 };
        let y = GlimmerBuf { buf: &y_buf, offset: 0 };

        // 1. B=1 u4_2row on mlp.down_proj [6656, 19968] (~68.5 MB)
        let bytes_down = 6656.0 * 19968.0 * (0.5 + 4.0 / 256.0);
        for _ in 0..5 {
            disp.run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_u4_2row(&ctx, enc, x, df.q4buf(lw0.mlp_down), y, 19968, 6656, 1);
            });
        }
        let iters = 30;
        let t0 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..iters {
                encode_glimmer_matmul_frac_q4_u4_2row(&ctx, enc, x, df.q4buf(lw0.mlp_down), y, 19968, 6656, 1);
            }
        });
        let ms_down = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "[B=1 u4_2row down 19968->6656] {:.3} ms ({:.1} GB/s)",
            ms_down,
            (bytes_down / 1e9) / (ms_down / 1000.0)
        );

        // 2. B=1 fused2_silu on (mlp.gate_proj + mlp.up_proj) [2 x 19968 x 6656] (~137.0 MB)
        let bytes_gu = 2.0 * bytes_down;
        for _ in 0..5 {
            disp.run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_fused2_silu(&ctx, enc, x, df.q4buf(lw0.mlp_gate), df.q4buf(lw0.mlp_up), y, 6656, 19968);
            });
        }
        let t1 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..iters {
                encode_glimmer_matmul_frac_q4_fused2_silu(&ctx, enc, x, df.q4buf(lw0.mlp_gate), df.q4buf(lw0.mlp_up), y, 6656, 19968);
            }
        });
        let ms_gu = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "[B=1 fused2_silu gate+up 6656->19968] {:.3} ms ({:.1} GB/s)",
            ms_gu,
            (bytes_gu / 1e9) / (ms_gu / 1000.0)
        );

        // 3. B=16 mma16x32 vs mma32x64 on mlp.down_proj (DFlash-2 Verify batch size!)
        for _ in 0..3 {
            disp.run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, df.q4buf(lw0.mlp_down), y, 19968, 6656, 16);
            });
        }
        let t2 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..iters {
                encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, df.q4buf(lw0.mlp_down), y, 19968, 6656, 16);
            }
        });
        let ms_m16_16 = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops_16 = (2.0 * 16.0 * 6656.0 * 19968.0 / 1e12) / (ms_m16_16 / 1000.0);
        println!(
            "[B=16 mma16x32 K64 down 19968->6656] {:.3} ms ({:.1} GB/s, {:.2} TFLOP/s) -> est 52-layer verify ~{:.1} ms",
            ms_m16_16,
            (bytes_down / 1e9) / (ms_m16_16 / 1000.0),
            tflops_16,
            ms_m16_16 * 3.85 * 52.0
        );

        // 4. B=128 mma64x64 vs mma32x64 on mlp.down_proj (Prefill!)
        let t3 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..10 {
                encode_glimmer_matmul_frac_q4_mma64x64(&ctx, enc, x, df.q4buf(lw0.mlp_down), y, 19968, 6656, 128);
            }
        });
        let ms_m64_128 = t3.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let tflops_128 = (2.0 * 128.0 * 6656.0 * 19968.0 / 1e12) / (ms_m64_128 / 1000.0);
        let est_pf_tps = 128.0 / ((ms_m64_128 * 3.85 * 52.0) / 1000.0);
        println!(
            "[B=128 mma64x64 down 19968->6656] {:.3} ms ({:.2} TFLOP/s) -> est 52-layer prefill ~{:.0} tok/s",
            ms_m64_128, tflops_128, est_pf_tps
        );

        // 5. B=16 bf16_matmul_mma32x64 on attention_conv.kernel_projection [1664, 6656] (~22.1 MB)
        let bytes_conv = 1664.0 * 6656.0 * 2.0;
        let t4 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..iters {
                encode_glimmer_bf16_matmul_mma16x64(&ctx, enc, x, df.sbuf(lw0.attn_conv_proj_off), y, 6656, 1664, 16);
            }
        });
        let ms_conv = t4.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "[B=16 bf16_mma16x64 conv_proj 6656->1664] {:.3} ms ({:.1} GB/s, 10 convs = {:.2} ms)",
            ms_conv,
            (bytes_conv / 1e9) / (ms_conv / 1000.0),
            ms_conv * 10.0
        );
    }

    #[test]
    fn dflash2_rejection_sampling_preserves_target_distribution() {
        let mut q = vec![0.1f32, 0.7f32, 0.2f32];
        softmax_f32_inplace(&mut q);
        let q_sum: f32 = q.iter().sum();
        assert!((q_sum - 1.0).abs() < 1e-6);

        // Known target distribution p over vocab=6; sparse proposal q covers only [0, 2, 4]
        let target_logits = [1.2f32, 0.4, -0.3, 1.5, 0.1, -0.8];
        let cand_ids = [0u32, 2, 4];
        let mut expected_p: Vec<f32> = target_logits.to_vec();
        softmax_f32_inplace(&mut expected_p);

        let mut q_probs = vec![0.9f32, 0.0f32, -0.5f32]; // deliberately mismatched proposal!
        softmax_f32_inplace(&mut q_probs);
        assert!((q_probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);

        let n_trials = 100_000usize;
        let mut counts = [0usize; 6];
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        for _ in 0..n_trials {
            let pick_i = sample_categorical(&q_probs, &mut rng);
            let draft_tok = cand_ids[pick_i];
            let out_tok = match dflash2_rejection_step(
                &target_logits,
                1.0,
                draft_tok,
                &cand_ids,
                &q_probs,
                &mut rng,
            ) {
                Ok(()) => draft_tok,
                Err(bonus) => bonus,
            };
            counts[out_tok as usize] += 1;
        }
        for (tok, &exp_p) in expected_p.iter().enumerate() {
            let obs_p = counts[tok] as f32 / n_trials as f32;
            assert!(
                (obs_p - exp_p).abs() < 0.01,
                "tok={tok} obs={obs_p:.4} exp={exp_p:.4}"
            );
        }
    }

    #[test]
    fn verification_budget_respects_output_limit_and_recovers() {
        let mut budget = DflashBudget::new(true);
        assert_eq!(budget.limit(3), 0);
        assert_eq!(budget.limit(5), 4);
        assert_eq!(budget.greedy_limit(5, 0.1), 1);
        assert_eq!(budget.greedy_limit(5, 0.8), 4);
        assert_eq!(budget.limit(32), 7);
        budget.record_block(7, 1, 270.0);
        assert_eq!(budget.limit(32), 3);
        budget.record_block(3, 0, 156.0);
        for _ in 0..8 {
            assert_eq!(budget.limit(32), 0);
            budget.record_decode(51.0);
        }
        assert_eq!(budget.limit(32), 3);
        budget.record_block(3, 3, 156.0);
        assert_eq!(budget.limit(32), 7);
    }

    #[test]
    fn fast_verification_budget_keeps_full_blocks_and_backs_off() {
        let mut budget = DflashBudget::new(false);
        assert_eq!(budget.greedy_limit(32, 0.1), 7);
        for _ in 0..3 {
            budget.record_block(7, 1, 160.0);
            assert_eq!(budget.limit(32), 7);
        }
        budget.record_block(7, 1, 160.0);
        assert_eq!(budget.limit(32), 0);

        let mut budget = DflashBudget::new(false);
        for _ in 0..3 {
            budget.record_block(7, 0, 40.0);
        }
        assert_eq!(budget.limit(32), 0);
    }

    #[test]
    fn choose_dflash2_verify_len_adapts_to_confidence() {
        let high_conf = [0.95f32; 15];
        assert_eq!(choose_dflash2_verify_len(&high_conf, 145.0, 215.0), 15);
        let low_conf = [0.55f32; 15];
        assert_eq!(choose_dflash2_verify_len(&low_conf, 145.0, 215.0), 7);
    }
}
