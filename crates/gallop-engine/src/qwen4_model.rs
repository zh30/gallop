//! Pure-Rust + Metal 4 execution engine for `Qwen/Qwen4-35B-A3B` (MLX affine 4/8-bit):
//! - 40-layer hybrid `[3 × Gated DeltaNet (FP32 state), 1 × QSA Sparse Full Attention] × 10`
//! - Hyper-Connections (`hc_count=4, hc_lowrank=256`) with fused `input_mix_weight_down [260, 8192]`
//! - Zero-copy SSD/page-cache mmap PLE N-gram table at Layer 1 (keeps GPU footprint at ~19.7 GB!)
//! - Switch-MoE 256 experts top-8 + sigmoid-gated Shared Expert
//! - Compact L1 state checkpoints (~63 MiB) for instant zero-recompute multi-turn prefix reuse

use crate::model::LogitsMode;
use anyhow::{Context, Result};
use gallop_metal::{
    encode_qwen4_add_sigmoid_gated, encode_qwen4_argmax_batch_f32, encode_qwen4_argmax_f32,
    encode_qwen4_copy_f32, encode_qwen4_deltanet_chunk_wy,
    encode_qwen4_deltanet_conv1d_step, encode_qwen4_deltanet_recurrence,
    encode_qwen4_deltanet_recurrence_decode, encode_qwen4_deltanet_state_replay,
    encode_qwen4_dilated_conv1d_silu, encode_qwen4_embed_hc, encode_qwen4_group_rms_norm,
    encode_qwen4_group_rms_norm_f16, encode_qwen4_hc_activate_down,
    encode_qwen4_hc_down_act_mma32x64_q4, encode_qwen4_hc_down_act_q4,
    encode_qwen4_hc_inject_and_group_rms_norm, encode_qwen4_hc_inject_and_group_rms_norm_f16,
    encode_qwen4_hc_inject_residual, encode_qwen4_hc_mix_streams,
    encode_qwen4_hc_up_mix_mma32x64_q4, encode_qwen4_hc_up_mix_q4, encode_qwen4_matmul_bf16,
    encode_qwen4_matmul_mlx, encode_qwen4_matmul_mlx_q4_fused4,
    encode_qwen4_matmul_mlx_q4_mma32x64_fused4, encode_qwen4_moe_build_expert_tiles,
    encode_qwen4_moe_build_expert_tiles_bm64, encode_qwen4_moe_reduce_partials_and_shared,
    encode_qwen4_moe_reduce_partials_and_shared_f32,
    encode_qwen4_moe_topk_softmax, encode_qwen4_mtp_add_embed_broadcast, encode_qwen4_ple_gate,
    encode_qwen4_qsa_attention_dense,
    encode_qwen4_qsa_attention_dense_splitk_gqa4,
    encode_qwen4_qsa_attention_sparse, encode_qwen4_qsa_attention_sparse_splitk,
    encode_qwen4_qsa_indexer_compress_blocks, encode_qwen4_qsa_indexer_prep,
    encode_qwen4_qsa_indexer_score_blocks, encode_qwen4_qsa_prep_all_decode,
    encode_qwen4_qsa_prep_kv_store,
    encode_qwen4_qsa_prep_q_gate, encode_qwen4_qsa_select_topk_blocks,
    encode_qwen4_qsa_splitk_reduce, encode_qwen4_shared_down_gated_add_q4,
    encode_qwen4_shared_gate_up_silu_batch_q4,
    encode_qwen4_shared_gate_up_silu_mma64x32_q4, encode_qwen4_shared_gate_up_silu_q4,
    encode_qwen4_silu_mul, encode_qwen4_switch_and_shared_down_accum_q4,
    encode_qwen4_switch_and_shared_gate_up_silu_from_router_q4,
    encode_qwen4_switch_and_shared_gate_up_silu_q4, encode_qwen4_switch_moe_dedup_down_q4,
    encode_qwen4_switch_moe_dedup_gate_up_silu_q4, encode_qwen4_switch_moe_down_accum_q4,
    encode_qwen4_switch_moe_down_grouped_bm64_q4, encode_qwen4_switch_moe_down_grouped_q4,
    encode_qwen4_switch_moe_gate_up_silu_grouped_bm64_q4,
    encode_qwen4_switch_moe_gate_up_silu_grouped_q4, encode_qwen4_switch_moe_gate_up_silu_q4,
    encode_qwen4_update_conv_state, BufSlice, MetalBuffer, MetalContext, MlxAffineWeight,
};
use gallop_weights::Qwen4ModelFiles;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};
use std::sync::Arc;

const MAX_PREFILL_CHUNK: usize = 2048;
const QSA_SPLITK_SPLITS: u32 = 16;
pub const MAX_SPEC_VERIFY: usize = 8;
const MAX_MTP_CHUNK: usize = 128;
const MAX_MTP_PENDING: usize = 16;

/// Lightweight CPU metadata returned by `forward_verify_*` so `rollback_speculative` can restore
/// bit-exact state at `orig_pos + kept_tokens.len()` in ~0.35 ms on GPU (or 0.00 ms if all accepted!).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SpecGuard {
    pub orig_pos: usize,
    pub orig_ple_prev: [u32; 2],
    pub verify_len: usize,
}

#[derive(Clone, Copy)]
struct TensorRef {
    shard_idx: usize,
    offset: usize,
}

#[derive(Clone, Copy)]
struct MlxLinearRef {
    weight: TensorRef,
    scales: TensorRef,
    biases: TensorRef,
    bits: u32,
    group_size: u32,
}

#[derive(Clone, Copy)]
struct HyperConnWeights {
    hc_norm: TensorRef,
    down: MlxLinearRef,
    /// Present in `mlx-vlm` checkpoints where `block_inject_weight [4, 8192]` is stored
    /// separately from `input_mix_weight_down [256, 8192]` (whereas `mlx-lm` fuses them into `[260, 8192]`).
    block_inject: Option<MlxLinearRef>,
    up: MlxLinearRef,
}

#[derive(Clone, Copy)]
struct PleLayerWeights {
    ple_table_idx: usize,
    key_proj: MlxLinearRef,
    value_proj: MlxLinearRef,
    norm_key: TensorRef,
    norm_query: TensorRef,
    norm_conv: TensorRef,
    conv1d_w: TensorRef,
}

#[derive(Clone, Copy)]
struct DeltaNetWeights {
    in_proj_qkv: MlxLinearRef,
    in_proj_z: MlxLinearRef,
    in_proj_b: MlxLinearRef,
    in_proj_a: MlxLinearRef,
    conv1d_w: TensorRef,
    a_log: TensorRef,
    dt_bias: TensorRef,
    norm_w: TensorRef,
    out_proj: MlxLinearRef,
}

#[derive(Clone, Copy)]
struct QsaAttnWeights {
    q_proj: MlxLinearRef,
    k_proj: MlxLinearRef,
    v_proj: MlxLinearRef,
    o_proj: MlxLinearRef,
    q_norm: TensorRef,
    k_norm: TensorRef,
    indexer_qk_proj: MlxLinearRef,
    indexer_q_ln: TensorRef,
    indexer_k_ln: TensorRef,
}

enum AttnBranchWeights {
    Linear {
        linear_slot: usize,
        w: DeltaNetWeights,
    },
    Full {
        full_slot: usize,
        w: QsaAttnWeights,
    },
}

#[derive(Clone, Copy)]
enum RouterGateWeight {
    Bf16(TensorRef),
    Mlx(MlxLinearRef),
}

struct MoeWeights {
    router_gate: RouterGateWeight,
    switch_gate: MlxLinearRef,
    switch_up: MlxLinearRef,
    switch_down: MlxLinearRef,
    shared_gate_proj: MlxLinearRef,
    shared_up_proj: MlxLinearRef,
    shared_down_proj: MlxLinearRef,
    shared_expert_gate: MlxLinearRef,
}

struct Qwen4LayerWeights {
    ple: Option<PleLayerWeights>,
    attn_hc: HyperConnWeights,
    attn: AttnBranchWeights,
    mlp_hc: HyperConnWeights,
    mlp: MoeWeights,
}

struct Qwen4MtpWeights {
    pre_fc_norm_embedding: TensorRef,
    pre_fc_norm_hidden: TensorRef,
    fc_embedding: MlxLinearRef,
    fc_hidden: MlxLinearRef,
    attn_hc: HyperConnWeights,
    attn: QsaAttnWeights,
    mlp_hc: HyperConnWeights,
    mlp: MoeWeights,
    final_hc: HyperConnWeights,
    norms_need_fold_one: bool,
}

/// Dedicated 1-layer QSA KV/Indexer state & pending target-hidden sync queue for Qwen4 Neural MTP.
struct Qwen4MtpState {
    weights: Qwen4MtpWeights,
    kv_k: MetalBuffer,
    kv_v: MetalBuffer,
    idx_raw_k: MetalBuffer,
    idx_block_k: MetalBuffer,
    /// Scratch buffers sized for up to `MAX_MTP_CHUNK` (128) tokens (~10 MiB total)
    mtp_hyper: MetalBuffer,
    mtp_emb: MetalBuffer,
    mtp_emb_norm: MetalBuffer,
    mtp_hid_norm: MetalBuffer,
    /// Un-ingested target `multi_hidden` rows `[synced_pos .. synced_pos + pending_hiddens_len]` (`[MAX_MTP_PENDING, 8192]`)
    pending_hiddens: MetalBuffer,
    pending_hiddens_len: usize,
    /// Un-ingested look-ahead token IDs `[synced_pos + 1 .. synced_pos + pending_hiddens_len]` (len = `pending_hiddens_len - 1`)
    pending_tokens: Vec<u32>,
    /// Next MTP KV slot to write (always satisfies `synced_pos + pending_hiddens_len == state_arena.seq_pos` when synced!)
    synced_pos: usize,
}

impl Qwen4MtpState {
    fn allocate(
        ctx: &MetalContext,
        files: &Qwen4ModelFiles,
        max_ctx: usize,
        weights: Qwen4MtpWeights,
    ) -> Result<Self> {
        let tc = &files.config.text_config;
        let d = tc.hidden_size;
        let hc_dim = tc.hc_count * d;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let compress_ratio = tc.indexer_compress_ratio.max(1);
        let max_blocks = (max_ctx / compress_ratio + 1).max(1024);

        Ok(Self {
            weights,
            kv_k: ctx.alloc_buffer(max_ctx * kv_dim * 2)?,
            kv_v: ctx.alloc_buffer(max_ctx * kv_dim * 2)?,
            idx_raw_k: ctx.alloc_buffer(max_ctx * tc.indexer_head_dim * 2)?,
            idx_block_k: ctx.alloc_buffer(max_blocks * tc.indexer_head_dim * 2)?,
            mtp_hyper: ctx.alloc_buffer(MAX_MTP_CHUNK * hc_dim * 4)?,
            mtp_emb: ctx.alloc_buffer(MAX_MTP_CHUNK * d * 4)?,
            mtp_emb_norm: ctx.alloc_buffer(MAX_MTP_CHUNK * d * 4)?,
            mtp_hid_norm: ctx.alloc_buffer(MAX_MTP_CHUNK * hc_dim * 4)?,
            pending_hiddens: ctx.alloc_buffer(MAX_MTP_PENDING * hc_dim * 4)?,
            pending_hiddens_len: 0,
            pending_tokens: Vec::with_capacity(MAX_MTP_PENDING),
            synced_pos: 0,
        })
    }

    fn reset(&mut self) {
        self.synced_pos = 0;
        self.pending_hiddens_len = 0;
        self.pending_tokens.clear();
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4StageProfile {
    pub seq_pos: usize,
    pub total_ms: f64,
    pub embed_ple_ms: f64,
    pub hc_ms: f64,
    pub deltanet_proj_ms: f64,
    pub deltanet_core_ms: f64,
    pub qsa_proj_ms: f64,
    pub qsa_core_ms: f64,
    pub moe_router_ms: f64,
    pub moe_switch_ms: f64,
    pub moe_shared_ms: f64,
    pub lm_head_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4PrefillStageProfile {
    pub seq_pos: usize,
    pub chunk_len: usize,
    pub total_single_cb_ms: f64,
    pub ple_cpu_ms: f64,
    pub embed_ple_gpu_ms: f64,
    pub hc_ms: f64,
    pub deltanet_proj_ms: f64,
    pub deltanet_conv_ms: f64,
    pub deltanet_recur_ms: f64,
    pub qsa_proj_ms: f64,
    pub qsa_prep_idx_ms: f64,
    pub qsa_attn_ms: f64,
    pub moe_router_tiles_ms: f64,
    pub moe_switch_gate_up_ms: f64,
    pub moe_switch_down_ms: f64,
    pub moe_shared_ms: f64,
    pub lm_head_ms: f64,
}

/// Compact L1 checkpoint of Qwen4 recurrent states (~63 MiB) for instant multi-turn prefix reuse.
/// QSA KV cache is purely append-only by token position, so rewinding only restores these states!
#[derive(Clone)]
pub struct Qwen4StateCheckpoint {
    pub seq_pos: usize,
    pub deltanet_states: Vec<f32>,
    pub deltanet_conv_states: Vec<f32>,
    pub ple_conv_state: Vec<f32>,
    pub ple_prev_tokens: [u32; 2],
}

impl Qwen4StateCheckpoint {
    pub fn byte_size(&self) -> usize {
        self.deltanet_states.len() * 4
            + self.deltanet_conv_states.len() * 4
            + self.ple_conv_state.len() * 4
            + 8
    }
}

/// Complete bit-exact L2/L3 snapshot of Qwen4 state (QSA FP16 KV + Indexer + DeltaNet + Conv + PLE).
/// Compact (~400 MiB at 14K ctx) for <100 ms restore across restarts and Inkling-2 <-> Qwen4 hot-swaps!
#[derive(Clone)]
pub struct Qwen4FullPrefixSnapshot {
    pub tokens: Vec<u32>,
    pub num_full_layers: usize,
    pub num_linear_layers: usize,
    pub kv_row_bytes: usize,
    pub idx_raw_row_bytes: usize,
    pub idx_blk_row_bytes: usize,
    pub compress_ratio: usize,
    pub kv_k: Vec<u8>,
    pub kv_v: Vec<u8>,
    pub idx_raw_k: Vec<u8>,
    pub idx_block_k: Vec<u8>,
    pub deltanet_states: Vec<f32>,
    pub deltanet_conv_states: Vec<f32>,
    pub ple_conv_state: Vec<f32>,
    pub ple_prev_tokens: [u32; 2],
}

impl Qwen4FullPrefixSnapshot {
    pub fn byte_size(&self) -> usize {
        self.tokens.len() * 4
            + self.kv_k.len()
            + self.kv_v.len()
            + self.idx_raw_k.len()
            + self.idx_block_k.len()
            + self.deltanet_states.len() * 4
            + self.deltanet_conv_states.len() * 4
            + self.ple_conv_state.len() * 4
            + 8
    }
}

pub struct Qwen4StateArena {
    pub max_context_tokens: usize,
    pub seq_pos: usize,
    pub num_full_layers: usize,
    pub num_linear_layers: usize,
    pub kv_k_stride_bytes: usize,
    pub kv_v_stride_bytes: usize,
    pub idx_raw_k_stride_bytes: usize,
    pub idx_block_k_stride_bytes: usize,
    pub deltanet_state_stride_bytes: usize,
    pub deltanet_conv_stride_bytes: usize,
    /// `[num_full, max_ctx, num_kv_heads=2, head_dim=256]` FP16
    pub kv_k: MetalBuffer,
    /// `[num_full, max_ctx, num_kv_heads=2, head_dim=256]` FP16
    pub kv_v: MetalBuffer,
    /// `[num_full, max_ctx, idx_head_dim=128]` FP16
    pub idx_raw_k: MetalBuffer,
    /// `[num_full, max_ctx/4, idx_head_dim=128]` FP16
    pub idx_block_k: MetalBuffer,
    /// `[num_linear, num_v_heads=32, 128, 128]` FP32
    pub deltanet_states: MetalBuffer,
    /// `[num_linear, conv_k-1=3, conv_dim=8192]` FP32
    pub deltanet_conv_states: MetalBuffer,
    /// `[ple_conv_state_len=9, hc_dim=8192]` FP32
    pub ple_conv_state: MetalBuffer,
    /// Previous `ngram_size - 1 = 2` token IDs for PLE n-gram hashing (initialized to text EOS).
    pub ple_prev_tokens: [u32; 2],
    pub ple_eos_token_id: u32,
}

impl Qwen4StateArena {
    pub fn allocate(
        ctx: &MetalContext,
        files: &Qwen4ModelFiles,
        max_context_tokens: usize,
    ) -> Result<Self> {
        let tc = &files.config.text_config;
        let num_full = tc.num_full_layers();
        let num_linear = tc.num_linear_layers();
        let max_ctx = max_context_tokens.clamp(1024, 262_144);
        let max_blocks = max_ctx / tc.indexer_compress_ratio.max(1) + 1;

        let kv_k_stride_bytes = max_ctx * tc.num_key_value_heads * tc.head_dim * 2;
        let kv_v_stride_bytes = kv_k_stride_bytes;
        let idx_raw_k_stride_bytes = max_ctx * tc.indexer_head_dim * 2;
        let idx_block_k_stride_bytes = max_blocks * tc.indexer_head_dim * 2;

        let deltanet_state_stride_bytes =
            tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4;
        let conv_dim = 2 * tc.linear_num_key_heads * tc.linear_key_head_dim
            + tc.linear_num_value_heads * tc.linear_value_head_dim;
        let deltanet_conv_stride_bytes = (tc.linear_conv_kernel_dim - 1) * conv_dim * 4;

        let ple_state_len = (tc.ple_conv_kernel_size - 1) * tc.ngram_size;
        let hc_dim = tc.hc_count * tc.hidden_size;

        let kv_k = ctx.alloc_buffer(num_full * kv_k_stride_bytes)?;
        let kv_v = ctx.alloc_buffer(num_full * kv_v_stride_bytes)?;
        let idx_raw_k = ctx.alloc_buffer(num_full * idx_raw_k_stride_bytes)?;
        let idx_block_k = ctx.alloc_buffer(num_full * idx_block_k_stride_bytes)?;
        let deltanet_states = ctx.alloc_buffer(num_linear * deltanet_state_stride_bytes)?;
        let deltanet_conv_states = ctx.alloc_buffer(num_linear * deltanet_conv_stride_bytes)?;
        let ple_conv_state = ctx.alloc_buffer(ple_state_len * hc_dim * 4)?;
        let ple_eos = tc.eos_token_id.primary();

        Ok(Self {
            max_context_tokens: max_ctx,
            seq_pos: 0,
            num_full_layers: num_full,
            num_linear_layers: num_linear,
            kv_k_stride_bytes,
            kv_v_stride_bytes,
            idx_raw_k_stride_bytes,
            idx_block_k_stride_bytes,
            deltanet_state_stride_bytes,
            deltanet_conv_stride_bytes,
            kv_k,
            kv_v,
            idx_raw_k,
            idx_block_k,
            deltanet_states,
            deltanet_conv_states,
            ple_conv_state,
            ple_prev_tokens: [ple_eos, ple_eos],
            ple_eos_token_id: ple_eos,
        })
    }

    pub fn reset(&mut self) {
        self.seq_pos = 0;
        self.deltanet_states.zeroize();
        self.deltanet_conv_states.zeroize();
        self.ple_conv_state.zeroize();
        self.ple_prev_tokens = [self.ple_eos_token_id, self.ple_eos_token_id];
    }

    pub fn zeroize_all(&mut self) {
        self.reset();
        self.kv_k.zeroize();
        self.kv_v.zeroize();
        self.idx_raw_k.zeroize();
        self.idx_block_k.zeroize();
    }

    pub fn total_bytes(&self) -> usize {
        self.kv_k.len
            + self.kv_v.len
            + self.idx_raw_k.len
            + self.idx_block_k.len
            + self.deltanet_states.len
            + self.deltanet_conv_states.len
            + self.ple_conv_state.len
    }

    pub fn capture_checkpoint(&self) -> Qwen4StateCheckpoint {
        Qwen4StateCheckpoint {
            seq_pos: self.seq_pos,
            deltanet_states: self.deltanet_states.as_slice::<f32>().to_vec(),
            deltanet_conv_states: self.deltanet_conv_states.as_slice::<f32>().to_vec(),
            ple_conv_state: self.ple_conv_state.as_slice::<f32>().to_vec(),
            ple_prev_tokens: self.ple_prev_tokens,
        }
    }

    pub fn restore_checkpoint(&mut self, ckpt: &Qwen4StateCheckpoint) {
        self.seq_pos = ckpt.seq_pos;
        self.deltanet_states
            .as_mut_slice::<f32>()
            .copy_from_slice(&ckpt.deltanet_states);
        self.deltanet_conv_states
            .as_mut_slice::<f32>()
            .copy_from_slice(&ckpt.deltanet_conv_states);
        self.ple_conv_state
            .as_mut_slice::<f32>()
            .copy_from_slice(&ckpt.ple_conv_state);
        self.ple_prev_tokens = ckpt.ple_prev_tokens;
    }

    pub fn capture_full_snapshot(
        &self,
        tokens: &[u32],
        compress_ratio: usize,
    ) -> Qwen4FullPrefixSnapshot {
        let pos = self.seq_pos.min(tokens.len());
        let cr = compress_ratio.max(1);
        let n_blocks = pos / cr;

        let kv_row_bytes = self.kv_k_stride_bytes / self.max_context_tokens.max(1);
        let idx_raw_row_bytes = self.idx_raw_k_stride_bytes / self.max_context_tokens.max(1);
        let max_blocks = self.max_context_tokens / cr + 1;
        let idx_blk_row_bytes = self.idx_block_k_stride_bytes / max_blocks.max(1);

        let kv_layer_bytes = pos * kv_row_bytes;
        let raw_layer_bytes = pos * idx_raw_row_bytes;
        let blk_layer_bytes = n_blocks * idx_blk_row_bytes;

        let mut kv_k = vec![0u8; self.num_full_layers * kv_layer_bytes];
        let mut kv_v = vec![0u8; self.num_full_layers * kv_layer_bytes];
        let mut idx_raw_k = vec![0u8; self.num_full_layers * raw_layer_bytes];
        let mut idx_block_k = vec![0u8; self.num_full_layers * blk_layer_bytes];

        let src_k = self.kv_k.as_slice::<u8>();
        let src_v = self.kv_v.as_slice::<u8>();
        let src_rk = self.idx_raw_k.as_slice::<u8>();
        let src_bk = self.idx_block_k.as_slice::<u8>();

        for l in 0..self.num_full_layers {
            if kv_layer_bytes > 0 {
                let s0 = l * self.kv_k_stride_bytes;
                let d0 = l * kv_layer_bytes;
                kv_k[d0..d0 + kv_layer_bytes].copy_from_slice(&src_k[s0..s0 + kv_layer_bytes]);
                kv_v[d0..d0 + kv_layer_bytes].copy_from_slice(&src_v[s0..s0 + kv_layer_bytes]);
            }
            if raw_layer_bytes > 0 {
                let s0 = l * self.idx_raw_k_stride_bytes;
                let d0 = l * raw_layer_bytes;
                idx_raw_k[d0..d0 + raw_layer_bytes]
                    .copy_from_slice(&src_rk[s0..s0 + raw_layer_bytes]);
            }
            if blk_layer_bytes > 0 {
                let s0 = l * self.idx_block_k_stride_bytes;
                let d0 = l * blk_layer_bytes;
                idx_block_k[d0..d0 + blk_layer_bytes]
                    .copy_from_slice(&src_bk[s0..s0 + blk_layer_bytes]);
            }
        }

        Qwen4FullPrefixSnapshot {
            tokens: tokens[..pos].to_vec(),
            num_full_layers: self.num_full_layers,
            num_linear_layers: self.num_linear_layers,
            kv_row_bytes,
            idx_raw_row_bytes,
            idx_blk_row_bytes,
            compress_ratio: cr,
            kv_k,
            kv_v,
            idx_raw_k,
            idx_block_k,
            deltanet_states: self.deltanet_states.as_slice::<f32>().to_vec(),
            deltanet_conv_states: self.deltanet_conv_states.as_slice::<f32>().to_vec(),
            ple_conv_state: self.ple_conv_state.as_slice::<f32>().to_vec(),
            ple_prev_tokens: self.ple_prev_tokens,
        }
    }

    pub fn restore_full_snapshot(&mut self, snap: &Qwen4FullPrefixSnapshot) -> bool {
        let pos = snap.tokens.len();
        if pos > self.max_context_tokens
            || snap.num_full_layers != self.num_full_layers
            || snap.num_linear_layers != self.num_linear_layers
        {
            return false;
        }
        let n_blocks = pos / snap.compress_ratio.max(1);
        let kv_layer_bytes = pos * snap.kv_row_bytes;
        let raw_layer_bytes = pos * snap.idx_raw_row_bytes;
        let blk_layer_bytes = n_blocks * snap.idx_blk_row_bytes;

        if snap.kv_k.len() != self.num_full_layers * kv_layer_bytes
            || snap.kv_v.len() != self.num_full_layers * kv_layer_bytes
            || snap.idx_raw_k.len() != self.num_full_layers * raw_layer_bytes
            || snap.idx_block_k.len() != self.num_full_layers * blk_layer_bytes
            || snap.deltanet_states.len() != self.deltanet_states.len / 4
            || snap.deltanet_conv_states.len() != self.deltanet_conv_states.len / 4
            || snap.ple_conv_state.len() != self.ple_conv_state.len / 4
        {
            return false;
        }

        let dst_k = self.kv_k.as_mut_slice::<u8>();
        let dst_v = self.kv_v.as_mut_slice::<u8>();
        let dst_rk = self.idx_raw_k.as_mut_slice::<u8>();
        let dst_bk = self.idx_block_k.as_mut_slice::<u8>();

        for l in 0..self.num_full_layers {
            if kv_layer_bytes > 0 {
                let d0 = l * self.kv_k_stride_bytes;
                let s0 = l * kv_layer_bytes;
                dst_k[d0..d0 + kv_layer_bytes].copy_from_slice(&snap.kv_k[s0..s0 + kv_layer_bytes]);
                dst_v[d0..d0 + kv_layer_bytes].copy_from_slice(&snap.kv_v[s0..s0 + kv_layer_bytes]);
            }
            if raw_layer_bytes > 0 {
                let d0 = l * self.idx_raw_k_stride_bytes;
                let s0 = l * raw_layer_bytes;
                dst_rk[d0..d0 + raw_layer_bytes]
                    .copy_from_slice(&snap.idx_raw_k[s0..s0 + raw_layer_bytes]);
            }
            if blk_layer_bytes > 0 {
                let d0 = l * self.idx_block_k_stride_bytes;
                let s0 = l * blk_layer_bytes;
                dst_bk[d0..d0 + blk_layer_bytes]
                    .copy_from_slice(&snap.idx_block_k[s0..s0 + blk_layer_bytes]);
            }
        }

        self.deltanet_states
            .as_mut_slice::<f32>()
            .copy_from_slice(&snap.deltanet_states);
        self.deltanet_conv_states
            .as_mut_slice::<f32>()
            .copy_from_slice(&snap.deltanet_conv_states);
        self.ple_conv_state
            .as_mut_slice::<f32>()
            .copy_from_slice(&snap.ple_conv_state);
        self.ple_prev_tokens = snap.ple_prev_tokens;
        self.seq_pos = pos;
        true
    }
}

pub struct Qwen4ScratchBuffers {
    token_ids: MetalBuffer,
    /// `[S, 4 * 2048]` FP32 main hyper-connection state
    hyper: MetalBuffer,
    /// `[S, 4 * 2048]` FP32 normalized hyper-connection state
    hyper_norm: MetalBuffer,
    /// `[S, 260]` FP32 HC down projection raw
    hc_down: MetalBuffer,
    /// `[S, 256]` FP32 HC low-rank activated
    hc_w_low: MetalBuffer,
    /// `[S, 4 * 2048]` FP32 HC up logits (also reused as PLE key / gated / conv_norm!)
    hc_up: MetalBuffer,
    /// `[S, 4]` FP32 HC injection weights
    hc_inject: MetalBuffer,
    /// `[S, 2048]` FP32 mixed branch input
    x_mixed: MetalBuffer,
    /// `[S, 2048]` FP32 branch output (attn or moe)
    branch_out: MetalBuffer,
    /// `[S, 2048]` FP32 PLE embedding staging (populated on CPU from zero-copy mmap!)
    ple_emb: MetalBuffer,
    /// `[S, 4 * 2048]` FP32 PLE key / gated scratch
    ple_buf_a: MetalBuffer,
    /// `[S, 4 * 2048]` FP32 PLE query_norm / conv_norm scratch
    ple_buf_b: MetalBuffer,
    /// `[S, 2048]` FP32 PLE value
    ple_val: MetalBuffer,
    /// `[S, 8192]` FP32 QKV pre-conv (DeltaNet) or Q+gate (QSA)
    qkv_a: MetalBuffer,
    /// `[S, 8192]` FP32 QKV post-conv (DeltaNet)
    qkv_b: MetalBuffer,
    /// `[S, 4096]` FP32 z (DeltaNet) or Q (QSA)
    buf_4k_a: MetalBuffer,
    /// `[S, 4096]` FP32 delta_out (DeltaNet) or gate / attn_out (QSA)
    buf_4k_b: MetalBuffer,
    /// `[S, 4096]` FP32 attn_out (QSA)
    buf_4k_c: MetalBuffer,
    /// `[S, 512]` FP32 K (QSA) or shared_expert gate
    buf_512_a: MetalBuffer,
    /// `[S, 512]` FP32 V (QSA) or shared_expert up
    buf_512_b: MetalBuffer,
    /// `[S, 32]` FP32 DeltaNet `a`
    dn_a: MetalBuffer,
    /// `[S, 32]` FP32 DeltaNet `b`
    dn_b: MetalBuffer,
    /// `[32, S, 128]` FP16 Chunkwise WY `Q_G`
    wy_qg: MetalBuffer,
    /// `[32, S, 128]` FP16 Chunkwise WY `K_decay`
    wy_kdecay: MetalBuffer,
    /// `[32, S, 128]` FP16 Chunkwise WY `W = T (beta * exp(G) * K)`
    wy_w: MetalBuffer,
    /// `[32, S, 128]` FP16 Chunkwise WY `U_raw = T (beta * V)`
    wy_u_raw: MetalBuffer,
    /// `[32, ceil(S/64), 64, 64]` FP16 Chunkwise WY `M`
    wy_m: MetalBuffer,
    /// `[32, ceil(S/64)]` FP32 Chunkwise WY `g_end = exp(G_{L-1})`
    wy_g_end: MetalBuffer,
    /// `[S, 640]` FP32 Indexer QK
    idx_qk: MetalBuffer,
    /// `[S, 512]` FP32 Indexer Q
    idx_q: MetalBuffer,
    /// `[S, max_blocks]` FP32 Indexer scores (resized lazily if needed)
    idx_scores: MetalBuffer,
    /// `[S, 512]` i32 selected top-K block indices
    idx_selected_blocks: MetalBuffer,
    /// `[num_heads=16, QSA_SPLITK_SPLITS=8, head_dim=256]` FP32 Split-K attention partials
    qsa_splitk_out: MetalBuffer,
    /// `[num_heads=16, QSA_SPLITK_SPLITS=8, 2]` FP32 Split-K (m_i, l_i) partials
    qsa_splitk_ml: MetalBuffer,
    /// `[S, 256]` FP32 MoE router logits
    router_logits: MetalBuffer,
    /// `[S, 8]` u32 top-k expert IDs
    topk_ids: MetalBuffer,
    /// `[S, 8]` f32 top-k expert weights
    topk_weights: MetalBuffer,
    /// `[S, 8, 512]` FP32 Switch-MoE intermediate
    moe_inter: MetalBuffer,
    /// `[S * 8]` u32 grouped expert sorted token indices
    moe_sorted_tok: MetalBuffer,
    /// `[S * 8]` u32 grouped expert sorted top-k slot indices
    moe_sorted_slot: MetalBuffer,
    /// `[S * 8]` uint4 grouped expert tile metadata `(expert, start, count, 0)`
    moe_tile_meta: MetalBuffer,
    /// `[1]` u32 active tile count emitted by GPU tile builder
    moe_num_tiles: MetalBuffer,
    /// `[S, 8, 2048]` FP32 grouped Switch-MoE down partials (deterministic 0-atomic reduction)
    moe_down_partials: MetalBuffer,
    /// `[S, 2048]` FP32 shared expert output
    shared_out: MetalBuffer,
    /// `[S, 1]` FP32 shared expert gate scalar
    shared_gate: MetalBuffer,
    /// `[MAX_SPEC_VERIFY, vocab_size]` FP32 logits (supports single-dispatch B=1..8 LM Head!)
    logits: MetalBuffer,
    /// `[MAX_SPEC_VERIFY, 256]` FP32 stage-1 GPU argmax partial max values
    argmax_part_val: MetalBuffer,
    /// `[MAX_SPEC_VERIFY, 256]` u32 stage-1 GPU argmax partial token IDs
    argmax_part_id: MetalBuffer,
    /// `[MAX_SPEC_VERIFY, 256]` u32 stage-1 GPU argmax NaN flags
    argmax_part_nan: MetalBuffer,
    /// `[MAX_SPEC_VERIFY, 4]` u32 stage-2 GPU argmax results `[best_id, best_val_bits, has_nan, 0]`
    argmax_out: MetalBuffer,
    /// Speculative GPU shadow state buffers for ~0.35 ms bit-exact partial rollback (`K <= 8`)
    spec_shadow_dn_states: MetalBuffer,
    spec_shadow_dn_conv: MetalBuffer,
    spec_shadow_ple_conv: MetalBuffer,
    spec_ple_in: MetalBuffer,
    spec_dn_qkv_a: MetalBuffer,
    spec_dn_qkv_b: MetalBuffer,
    spec_dn_a: MetalBuffer,
    spec_dn_b: MetalBuffer,
    spec_dn_qkv_stride_bytes: usize,
    spec_dn_ab_stride_bytes: usize,
}

impl Qwen4ScratchBuffers {
    fn allocate(ctx: &MetalContext, files: &Qwen4ModelFiles, max_ctx: usize) -> Result<Self> {
        let tc = &files.config.text_config;
        let s = MAX_PREFILL_CHUNK;
        let d = tc.hidden_size; // 2048
        let hc_dim = tc.hc_count * d; // 8192
        let block_topk = tc.indexer_budget / tc.indexer_compress_ratio.max(1); // 512
        let max_blocks = (max_ctx / tc.indexer_compress_ratio.max(1) + 1).max(1024);

        let num_linear = tc.num_linear_layers().max(1);
        let conv_dim = 2 * tc.linear_num_key_heads * tc.linear_key_head_dim
            + tc.linear_num_value_heads * tc.linear_value_head_dim;
        let dn_state_bytes = num_linear
            * tc.linear_num_value_heads
            * tc.linear_key_head_dim
            * tc.linear_value_head_dim
            * 4;
        let dn_conv_bytes = num_linear * (tc.linear_conv_kernel_dim - 1) * conv_dim * 4;
        let ple_state_bytes = (tc.ple_conv_kernel_size - 1) * tc.ngram_size * hc_dim * 4;
        let spec_dn_qkv_stride_bytes = MAX_SPEC_VERIFY * conv_dim * 4;
        let spec_dn_ab_stride_bytes = MAX_SPEC_VERIFY * tc.linear_num_value_heads * 4;

        Ok(Self {
            token_ids: ctx.alloc_buffer(s * 4)?,
            hyper: ctx.alloc_buffer(s * hc_dim * 4)?,
            hyper_norm: ctx.alloc_buffer(s * hc_dim * 4)?,
            hc_down: ctx.alloc_buffer(s * (tc.hc_lowrank + tc.hc_count) * 4)?,
            hc_w_low: ctx.alloc_buffer(s * tc.hc_lowrank * 4)?,
            hc_up: ctx.alloc_buffer(s * hc_dim * 4)?,
            hc_inject: ctx.alloc_buffer(s * tc.hc_count * 4)?,
            x_mixed: ctx.alloc_buffer(s * d * 4)?,
            branch_out: ctx.alloc_buffer(s * d * 4)?,
            ple_emb: ctx.alloc_buffer(s * tc.ple_embed_dim * 4)?,
            ple_buf_a: ctx.alloc_buffer(s * hc_dim * 4)?,
            ple_buf_b: ctx.alloc_buffer(s * hc_dim * 4)?,
            ple_val: ctx.alloc_buffer(s * d * 4)?,
            qkv_a: ctx.alloc_buffer(s * 8192 * 4)?,
            qkv_b: ctx.alloc_buffer(s * 8192 * 4)?,
            buf_4k_a: ctx.alloc_buffer(s * 4096 * 4)?,
            buf_4k_b: ctx.alloc_buffer(s * 4096 * 4)?,
            buf_4k_c: ctx.alloc_buffer(s * 4096 * 4)?,
            buf_512_a: ctx.alloc_buffer(s * 512 * 4)?,
            buf_512_b: ctx.alloc_buffer(s * 512 * 4)?,
            dn_a: ctx.alloc_buffer(s * tc.linear_num_value_heads * 4)?,
            dn_b: ctx.alloc_buffer(s * tc.linear_num_value_heads * 4)?,
            wy_qg: ctx.alloc_buffer(tc.linear_num_value_heads * s * tc.linear_key_head_dim * 2)?,
            wy_kdecay: ctx.alloc_buffer(tc.linear_num_value_heads * s * tc.linear_key_head_dim * 2)?,
            wy_w: ctx.alloc_buffer(tc.linear_num_value_heads * s * tc.linear_key_head_dim * 2)?,
            wy_u_raw: ctx.alloc_buffer(tc.linear_num_value_heads * s * tc.linear_value_head_dim * 2)?,
            wy_m: ctx.alloc_buffer(tc.linear_num_value_heads * s.div_ceil(32) * 32 * 32 * 2)?,
            wy_g_end: ctx.alloc_buffer(tc.linear_num_value_heads * s.div_ceil(32) * 4)?,
            idx_qk: ctx.alloc_buffer(s * (tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim * 4)?,
            idx_q: ctx.alloc_buffer(s * tc.indexer_n_heads * tc.indexer_head_dim * 4)?,
            idx_scores: ctx.alloc_buffer(s * max_blocks * 4)?,
            idx_selected_blocks: ctx.alloc_buffer(s * block_topk * 4)?,
            qsa_splitk_out: ctx.alloc_buffer(
                tc.num_attention_heads * (QSA_SPLITK_SPLITS as usize) * tc.head_dim * 4,
            )?,
            qsa_splitk_ml: ctx.alloc_buffer(
                tc.num_attention_heads * (QSA_SPLITK_SPLITS as usize) * 2 * 4,
            )?,
            router_logits: ctx.alloc_buffer(s * tc.num_experts * 4)?,
            topk_ids: ctx.alloc_buffer(s * tc.num_experts_per_tok * 4)?,
            topk_weights: ctx.alloc_buffer(s * tc.num_experts_per_tok * 4)?,
            moe_inter: ctx.alloc_buffer(
                (s * tc.num_experts_per_tok * tc.moe_intermediate_size * 2)
                    .max(8 * tc.num_experts_per_tok * tc.moe_intermediate_size * 4),
            )?,
            moe_sorted_tok: ctx.alloc_buffer(s * tc.num_experts_per_tok * 4)?,
            moe_sorted_slot: ctx.alloc_buffer(s * tc.num_experts_per_tok * 4)?,
            moe_tile_meta: ctx.alloc_buffer(s * tc.num_experts_per_tok * 16)?,
            moe_num_tiles: ctx.alloc_buffer(16)?,
            moe_down_partials: ctx.alloc_buffer(s * tc.num_experts_per_tok * d * 2)?,
            shared_out: ctx.alloc_buffer(s * d * 4)?,
            shared_gate: ctx.alloc_buffer(s * 4)?,
            logits: ctx.alloc_buffer(MAX_SPEC_VERIFY * tc.vocab_size * 4)?,
            argmax_part_val: ctx.alloc_buffer(MAX_SPEC_VERIFY * 256 * 4)?,
            argmax_part_id: ctx.alloc_buffer(MAX_SPEC_VERIFY * 256 * 4)?,
            argmax_part_nan: ctx.alloc_buffer(MAX_SPEC_VERIFY * 256 * 4)?,
            argmax_out: ctx.alloc_buffer(MAX_SPEC_VERIFY * 16)?,
            spec_shadow_dn_states: ctx.alloc_buffer(dn_state_bytes.max(16))?,
            spec_shadow_dn_conv: ctx.alloc_buffer(dn_conv_bytes.max(16))?,
            spec_shadow_ple_conv: ctx.alloc_buffer(ple_state_bytes.max(16))?,
            spec_ple_in: ctx.alloc_buffer(MAX_SPEC_VERIFY * hc_dim * 4)?,
            spec_dn_qkv_a: ctx.alloc_buffer(num_linear * spec_dn_qkv_stride_bytes)?,
            spec_dn_qkv_b: ctx.alloc_buffer(num_linear * spec_dn_qkv_stride_bytes)?,
            spec_dn_a: ctx.alloc_buffer(num_linear * spec_dn_ab_stride_bytes)?,
            spec_dn_b: ctx.alloc_buffer(num_linear * spec_dn_ab_stride_bytes)?,
            spec_dn_qkv_stride_bytes,
            spec_dn_ab_stride_bytes,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.token_ids.len
            + self.hyper.len
            + self.hyper_norm.len
            + self.hc_down.len
            + self.hc_w_low.len
            + self.hc_up.len
            + self.hc_inject.len
            + self.x_mixed.len
            + self.branch_out.len
            + self.ple_emb.len
            + self.ple_buf_a.len
            + self.ple_buf_b.len
            + self.ple_val.len
            + self.qkv_a.len
            + self.qkv_b.len
            + self.buf_4k_a.len
            + self.buf_4k_b.len
            + self.buf_4k_c.len
            + self.buf_512_a.len
            + self.buf_512_b.len
            + self.dn_a.len
            + self.dn_b.len
            + self.wy_qg.len
            + self.wy_kdecay.len
            + self.wy_w.len
            + self.wy_u_raw.len
            + self.wy_m.len
            + self.wy_g_end.len
            + self.idx_qk.len
            + self.idx_q.len
            + self.idx_scores.len
            + self.idx_selected_blocks.len
            + self.qsa_splitk_out.len
            + self.qsa_splitk_ml.len
            + self.router_logits.len
            + self.topk_ids.len
            + self.topk_weights.len
            + self.moe_inter.len
            + self.moe_sorted_tok.len
            + self.moe_sorted_slot.len
            + self.moe_tile_meta.len
            + self.moe_num_tiles.len
            + self.moe_down_partials.len
            + self.shared_out.len
            + self.shared_gate.len
            + self.logits.len
            + self.spec_shadow_dn_states.len
            + self.spec_shadow_dn_conv.len
            + self.spec_shadow_ple_conv.len
            + self.spec_ple_in.len
            + self.spec_dn_qkv_a.len
            + self.spec_dn_qkv_b.len
            + self.spec_dn_a.len
            + self.spec_dn_b.len
    }
}

pub struct Qwen4MetalModel {
    pub ctx: Arc<MetalContext>,
    // IMPORTANT: `shard_buffers` MUST be declared BEFORE `files` so Metal buffers drop
    // BEFORE the underlying mmap'd safetensors shards are unmapped!
    shard_buffers: Vec<MetalBuffer>,
    pub files: Qwen4ModelFiles,
    pub state_arena: Qwen4StateArena,
    pub scratch: Qwen4ScratchBuffers,
    embed: MlxLinearRef,
    final_hc: HyperConnWeights,
    lm_head: MlxLinearRef,
    layers: Vec<Qwen4LayerWeights>,
    mtp: Option<Qwen4MtpState>,
}

impl Qwen4MetalModel {
    pub const fn max_prefill_chunk() -> usize {
        MAX_PREFILL_CHUNK
    }

    pub fn load(
        ctx: Arc<MetalContext>,
        files: Qwen4ModelFiles,
        max_context_tokens: usize,
    ) -> Result<Self> {
        let mut shard_buffers = Vec::with_capacity(files.shards.len());
        for shard in &files.shards {
            let mb = unsafe { ctx.wrap_mmap_no_copy(shard.as_ptr(), shard.byte_len()) }
                .with_context(|| format!("wrapping shard {}", shard.path.display()))?;
            shard_buffers.push(mb);
        }

        let resolve = |name: &str| -> Result<TensorRef> {
            let (shard_idx, span) = files.get_span(name)?;
            Ok(TensorRef {
                shard_idx,
                offset: span.file_offset,
            })
        };

        let resolve_mlx = |prefix: &str, in_features: usize| -> Result<MlxLinearRef> {
            let qp = files.infer_mlx_quant_params(prefix, in_features)?;
            Ok(MlxLinearRef {
                weight: resolve(&format!("{prefix}.weight"))?,
                scales: resolve(&format!("{prefix}.scales"))?,
                biases: resolve(&format!("{prefix}.biases"))?,
                bits: qp.bits as u32,
                group_size: qp.group_size as u32,
            })
        };

        let tc = &files.config.text_config;
        let d = tc.hidden_size; // 2048
        let hc_dim = tc.hc_count * d; // 8192
        let value_dim = tc.linear_num_value_heads * tc.linear_value_head_dim; // 4096
        let qsa_q_dim = tc.num_attention_heads * tc.head_dim; // 4096

        let embed = resolve_mlx("model.embed_tokens", d)?;
        let final_hc = HyperConnWeights {
            hc_norm: resolve("model.hyper_connection_mixer.hc_norm.weight")?,
            down: resolve_mlx("model.hyper_connection_mixer.input_mix_weight_down", hc_dim)?,
            block_inject: None,
            up: resolve_mlx("model.hyper_connection_mixer.input_mix_weight_up", tc.hc_lowrank)?,
        };
        let lm_head = if tc.tie_word_embeddings {
            embed
        } else {
            resolve_mlx("lm_head", d)?
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let ple = if let Some(ple_idx) = tc.ple_index_for_layer(l) {
                Some(PleLayerWeights {
                    ple_table_idx: ple_idx,
                    key_proj: resolve_mlx(&format!("{p}.ple.key_proj"), tc.ple_embed_dim)?,
                    value_proj: resolve_mlx(&format!("{p}.ple.value_proj"), tc.ple_embed_dim)?,
                    norm_key: resolve(&format!("{p}.ple.norm_key.weight"))?,
                    norm_query: resolve(&format!("{p}.ple.norm_query.weight"))?,
                    norm_conv: resolve(&format!("{p}.ple.norm_conv.weight"))?,
                    conv1d_w: resolve(&format!("{p}.ple.conv1d.weight"))?,
                })
            } else {
                None
            };

            let attn_bi_prefix = format!("{p}.attn_hyper_connection.block_inject_weight");
            let attn_hc = HyperConnWeights {
                hc_norm: resolve(&format!("{p}.attn_hyper_connection.hc_norm.weight"))?,
                down: resolve_mlx(&format!("{p}.attn_hyper_connection.input_mix_weight_down"), hc_dim)?,
                block_inject: if files.has_tensor(&format!("{attn_bi_prefix}.weight")) {
                    Some(resolve_mlx(&attn_bi_prefix, hc_dim)?)
                } else {
                    None
                },
                up: resolve_mlx(&format!("{p}.attn_hyper_connection.input_mix_weight_up"), tc.hc_lowrank)?,
            };

            let attn = if let Some(linear_slot) = tc.linear_layer_slot(l) {
                AttnBranchWeights::Linear {
                    linear_slot,
                    w: DeltaNetWeights {
                        in_proj_qkv: resolve_mlx(&format!("{p}.linear_attn.in_proj_qkv"), d)?,
                        in_proj_z: resolve_mlx(&format!("{p}.linear_attn.in_proj_z"), d)?,
                        in_proj_b: resolve_mlx(&format!("{p}.linear_attn.in_proj_b"), d)?,
                        in_proj_a: resolve_mlx(&format!("{p}.linear_attn.in_proj_a"), d)?,
                        conv1d_w: resolve(&format!("{p}.linear_attn.conv1d.weight"))?,
                        a_log: resolve(&format!("{p}.linear_attn.A_log"))?,
                        dt_bias: resolve(&format!("{p}.linear_attn.dt_bias"))?,
                        norm_w: resolve(&format!("{p}.linear_attn.norm.weight"))?,
                        out_proj: resolve_mlx(&format!("{p}.linear_attn.out_proj"), value_dim)?,
                    },
                }
            } else {
                let full_slot = tc
                    .full_layer_slot(l)
                    .with_context(|| format!("missing full-attention slot for layer {l}"))?;
                AttnBranchWeights::Full {
                    full_slot,
                    w: QsaAttnWeights {
                        q_proj: resolve_mlx(&format!("{p}.self_attn.q_proj"), d)?,
                        k_proj: resolve_mlx(&format!("{p}.self_attn.k_proj"), d)?,
                        v_proj: resolve_mlx(&format!("{p}.self_attn.v_proj"), d)?,
                        o_proj: resolve_mlx(&format!("{p}.self_attn.o_proj"), qsa_q_dim)?,
                        q_norm: resolve(&format!("{p}.self_attn.q_norm.weight"))?,
                        k_norm: resolve(&format!("{p}.self_attn.k_norm.weight"))?,
                        indexer_qk_proj: resolve_mlx(
                            &format!("{p}.self_attn.indexer.index_qk_proj"),
                            d,
                        )?,
                        indexer_q_ln: resolve(&format!("{p}.self_attn.indexer.q_layernorm.weight"))?,
                        indexer_k_ln: resolve(&format!("{p}.self_attn.indexer.k_layernorm.weight"))?,
                    },
                }
            };

            let mlp_bi_prefix = format!("{p}.mlp_hyper_connection.block_inject_weight");
            let mlp_hc = HyperConnWeights {
                hc_norm: resolve(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?,
                down: resolve_mlx(&format!("{p}.mlp_hyper_connection.input_mix_weight_down"), hc_dim)?,
                block_inject: if files.has_tensor(&format!("{mlp_bi_prefix}.weight")) {
                    Some(resolve_mlx(&mlp_bi_prefix, hc_dim)?)
                } else {
                    None
                },
                up: resolve_mlx(&format!("{p}.mlp_hyper_connection.input_mix_weight_up"), tc.hc_lowrank)?,
            };

            let router_prefix = format!("{p}.mlp.gate");
            let router_gate = if files.has_tensor(&format!("{router_prefix}.scales")) {
                RouterGateWeight::Mlx(resolve_mlx(&router_prefix, d)?)
            } else {
                RouterGateWeight::Bf16(resolve(&format!("{router_prefix}.weight"))?)
            };

            let mlp = MoeWeights {
                router_gate,
                switch_gate: resolve_mlx(&format!("{p}.mlp.switch_mlp.gate_proj"), d)?,
                switch_up: resolve_mlx(&format!("{p}.mlp.switch_mlp.up_proj"), d)?,
                switch_down: resolve_mlx(
                    &format!("{p}.mlp.switch_mlp.down_proj"),
                    tc.moe_intermediate_size,
                )?,
                shared_gate_proj: resolve_mlx(&format!("{p}.mlp.shared_expert.gate_proj"), d)?,
                shared_up_proj: resolve_mlx(&format!("{p}.mlp.shared_expert.up_proj"), d)?,
                shared_down_proj: resolve_mlx(
                    &format!("{p}.mlp.shared_expert.down_proj"),
                    tc.shared_expert_intermediate_size,
                )?,
                shared_expert_gate: resolve_mlx(&format!("{p}.mlp.shared_expert_gate"), d)?,
            };

            layers.push(Qwen4LayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
        }

        let state_arena = Qwen4StateArena::allocate(&ctx, &files, max_context_tokens)?;
        let scratch = Qwen4ScratchBuffers::allocate(&ctx, &files, state_arena.max_context_tokens)?;

        let mtp = if files.has_mtp {
            let p = "mtp.layers.0";
            let attn_bi_prefix = format!("{p}.attn_hyper_connection.block_inject_weight");
            let mlp_bi_prefix = format!("{p}.mlp_hyper_connection.block_inject_weight");
            let router_prefix = format!("{p}.mlp.gate");
            let mtp_weights = Qwen4MtpWeights {
                pre_fc_norm_embedding: resolve("mtp.pre_fc_norm_embedding.weight")?,
                pre_fc_norm_hidden: resolve("mtp.pre_fc_norm_hidden.weight")?,
                fc_embedding: resolve_mlx("mtp.fc_embedding", d)?,
                fc_hidden: resolve_mlx("mtp.fc_hidden", d)?,
                attn_hc: HyperConnWeights {
                    hc_norm: resolve(&format!("{p}.attn_hyper_connection.hc_norm.weight"))?,
                    down: resolve_mlx(&format!("{p}.attn_hyper_connection.input_mix_weight_down"), hc_dim)?,
                    block_inject: if files.has_tensor(&format!("{attn_bi_prefix}.weight")) {
                        Some(resolve_mlx(&attn_bi_prefix, hc_dim)?)
                    } else {
                        None
                    },
                    up: resolve_mlx(&format!("{p}.attn_hyper_connection.input_mix_weight_up"), tc.hc_lowrank)?,
                },
                attn: QsaAttnWeights {
                    q_proj: resolve_mlx(&format!("{p}.self_attn.q_proj"), d)?,
                    k_proj: resolve_mlx(&format!("{p}.self_attn.k_proj"), d)?,
                    v_proj: resolve_mlx(&format!("{p}.self_attn.v_proj"), d)?,
                    o_proj: resolve_mlx(&format!("{p}.self_attn.o_proj"), qsa_q_dim)?,
                    q_norm: resolve(&format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: resolve(&format!("{p}.self_attn.k_norm.weight"))?,
                    indexer_qk_proj: resolve_mlx(&format!("{p}.self_attn.indexer.index_qk_proj"), d)?,
                    indexer_q_ln: resolve(&format!("{p}.self_attn.indexer.q_layernorm.weight"))?,
                    indexer_k_ln: resolve(&format!("{p}.self_attn.indexer.k_layernorm.weight"))?,
                },
                mlp_hc: HyperConnWeights {
                    hc_norm: resolve(&format!("{p}.mlp_hyper_connection.hc_norm.weight"))?,
                    down: resolve_mlx(&format!("{p}.mlp_hyper_connection.input_mix_weight_down"), hc_dim)?,
                    block_inject: if files.has_tensor(&format!("{mlp_bi_prefix}.weight")) {
                        Some(resolve_mlx(&mlp_bi_prefix, hc_dim)?)
                    } else {
                        None
                    },
                    up: resolve_mlx(&format!("{p}.mlp_hyper_connection.input_mix_weight_up"), tc.hc_lowrank)?,
                },
                mlp: MoeWeights {
                    router_gate: if files.has_tensor(&format!("{router_prefix}.scales")) {
                        RouterGateWeight::Mlx(resolve_mlx(&router_prefix, d)?)
                    } else {
                        RouterGateWeight::Bf16(resolve(&format!("{router_prefix}.weight"))?)
                    },
                    switch_gate: resolve_mlx(&format!("{p}.mlp.switch_mlp.gate_proj"), d)?,
                    switch_up: resolve_mlx(&format!("{p}.mlp.switch_mlp.up_proj"), d)?,
                    switch_down: resolve_mlx(&format!("{p}.mlp.switch_mlp.down_proj"), tc.moe_intermediate_size)?,
                    shared_gate_proj: resolve_mlx(&format!("{p}.mlp.shared_expert.gate_proj"), d)?,
                    shared_up_proj: resolve_mlx(&format!("{p}.mlp.shared_expert.up_proj"), d)?,
                    shared_down_proj: resolve_mlx(&format!("{p}.mlp.shared_expert.down_proj"), tc.shared_expert_intermediate_size)?,
                    shared_expert_gate: resolve_mlx(&format!("{p}.mlp.shared_expert_gate"), d)?,
                },
                final_hc: HyperConnWeights {
                    hc_norm: resolve("mtp.hyper_connection_mixer.hc_norm.weight")?,
                    down: resolve_mlx("mtp.hyper_connection_mixer.input_mix_weight_down", hc_dim)?,
                    block_inject: None,
                    up: resolve_mlx("mtp.hyper_connection_mixer.input_mix_weight_up", tc.hc_lowrank)?,
                },
                norms_need_fold_one: files.mtp_norms_need_fold_one,
            };
            let is_q4_gs64 = |m: MlxLinearRef| m.bits == 4 && m.group_size == 64;
            let mtp_kernels_compatible = tc.moe_intermediate_size == tc.shared_expert_intermediate_size
                && is_q4_gs64(mtp_weights.attn.q_proj)
                && is_q4_gs64(mtp_weights.attn.k_proj)
                && is_q4_gs64(mtp_weights.attn.v_proj)
                && is_q4_gs64(mtp_weights.attn.indexer_qk_proj)
                && is_q4_gs64(mtp_weights.mlp.switch_gate)
                && is_q4_gs64(mtp_weights.mlp.switch_up)
                && is_q4_gs64(mtp_weights.mlp.switch_down)
                && is_q4_gs64(mtp_weights.mlp.shared_gate_proj)
                && is_q4_gs64(mtp_weights.mlp.shared_up_proj)
                && is_q4_gs64(mtp_weights.mlp.shared_down_proj)
                && is_q4_gs64(mtp_weights.mlp.shared_expert_gate);
            if mtp_kernels_compatible {
                Some(Qwen4MtpState::allocate(
                    &ctx,
                    &files,
                    state_arena.max_context_tokens,
                    mtp_weights,
                )?)
            } else {
                tracing::warn!(
                    "Qwen4 MTP weights present but not Q4/group_size=64; disabling neural MTP drafter"
                );
                None
            }
        } else {
            None
        };

        Ok(Self {
            ctx,
            shard_buffers,
            files,
            state_arena,
            scratch,
            embed,
            final_hc,
            lm_head,
            layers,
            mtp,
        })
    }

    #[inline]
    fn t_slice(&self, r: TensorRef) -> BufSlice<'_> {
        BufSlice::at(&self.shard_buffers[r.shard_idx], r.offset)
    }

    #[inline]
    fn mlx_weight(&self, r: MlxLinearRef) -> MlxAffineWeight<'_> {
        MlxAffineWeight {
            weight: self.t_slice(r.weight),
            scales: self.t_slice(r.scales),
            biases: self.t_slice(r.biases),
            bits: r.bits,
            group_size: r.group_size,
        }
    }

    /// Run forward pass for arbitrary `tokens` slice (chunked automatically at `MAX_PREFILL_CHUNK`),
    /// advancing `state_arena.seq_pos` and returning final logits according to `logits_mode`.
    pub fn forward(&mut self, tokens: &[u32], logits_mode: LogitsMode) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.files.config.text_config.vocab_size;
        let mut out_logits = Vec::new();
        let total = tokens.len();

        let mut offset = 0usize;
        while offset < total {
            let end = (offset + MAX_PREFILL_CHUNK).min(total);
            let chunk = &tokens[offset..end];
            let is_last = end == total;
            let chunk_mode = match logits_mode {
                LogitsMode::None => LogitsMode::None,
                LogitsMode::LastTokenOnly => {
                    if is_last {
                        LogitsMode::LastTokenOnly
                    } else {
                        LogitsMode::None
                    }
                }
                LogitsMode::All => LogitsMode::All,
            };
            let chunk_logits = self.forward_chunk(chunk, chunk_mode)?;
            if !chunk_logits.is_empty() {
                if matches!(logits_mode, LogitsMode::All) {
                    out_logits.extend_from_slice(&chunk_logits);
                } else {
                    out_logits = chunk_logits;
                }
            }
            offset = end;
        }
        if matches!(logits_mode, LogitsMode::LastTokenOnly) {
            debug_assert_eq!(out_logits.len(), vocab);
        }
        Ok(out_logits)
    }

    /// Zero-copy B=1 decode with GPU-side Argmax + NaN detection!
    /// Eliminates the `1 MB` logits `Vec<f32>` allocation/memcpy AND 248K-element CPU argmax scan.
    /// Returns `(best_token_id, best_logit, has_nan_or_inf)`.
    pub fn forward_decode_argmax_gpu(&mut self, token: u32) -> Result<(u32, f32, bool)> {
        self.forward_chunk_impl(&[token], LogitsMode::LastTokenOnly, true, false, false)?;
        let res = self.scratch.argmax_out.as_slice::<u32>();
        Ok((res[0], f32::from_bits(res[1]), res[2] != 0))
    }

    /// Opt-in flag for two-stage LM head candidate pruning (`GALLOP_LM_HEAD_PRUNE=1`, default `false`).
    pub fn lm_head_pruning_enabled() -> bool {
        std::env::var("GALLOP_LM_HEAD_PRUNE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    /// Opt-in flag for FP16 DeltaNet state storage (`QWEN4_DELTANET_FP16=1`, default `false` FP32).
    pub fn deltanet_fp16_enabled() -> bool {
        std::env::var("QWEN4_DELTANET_FP16")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    /// GPU-side temperature sampling (`temperature > 0`, deterministic `uniform_u in [0, 1)`),
    /// returning `(token_id, probability, has_nan_or_inf)` by reading back only 16 bytes
    /// instead of scanning 248K floats on CPU (P0-3 #3 & P2-1).
    pub fn forward_decode_sample_gpu(
        &mut self,
        token: u32,
        temperature: f32,
        uniform_u: f32,
    ) -> Result<(u32, f32, bool)> {
        if temperature <= 1e-5 {
            return self.forward_decode_argmax_gpu(token);
        }
        let vocab = self.files.config.text_config.vocab_size as u32;
        self.forward_chunk_impl(&[token], LogitsMode::LastTokenOnly, false, false, false)?;
        let cb = self.ctx.new_command_buffer();
        let enc = cb
            .computeCommandEncoder()
            .context("sample computeCommandEncoder")?;
        gallop_metal::encode_qwen4_sample_logits_f32(
            &self.ctx,
            &enc,
            BufSlice::whole(&self.scratch.logits),
            BufSlice::whole(&self.scratch.argmax_part_val),
            BufSlice::whole(&self.scratch.argmax_part_id),
            BufSlice::whole(&self.scratch.argmax_part_nan),
            BufSlice::whole(&self.scratch.argmax_out),
            vocab,
            temperature,
            uniform_u,
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let res = self.scratch.argmax_out.as_slice::<u32>();
        Ok((res[0], f32::from_bits(res[1]), res[2] != 0))
    }

    /// B=1 decode with an in-place GPU grammar bitmask (`gallop_apply_vocab_bitmask_f32`)
    /// applied before GPU argmax, guaranteeing syntactically valid JSON/tool output (P2-1).
    pub fn forward_decode_argmax_with_grammar(
        &mut self,
        token: u32,
        grammar_mask: &MetalBuffer,
    ) -> Result<(u32, f32, bool)> {
        let vocab = self.files.config.text_config.vocab_size as u32;
        self.forward_chunk_impl(&[token], LogitsMode::LastTokenOnly, false, false, false)?;
        let cb = self.ctx.new_command_buffer();
        let enc = cb
            .computeCommandEncoder()
            .context("grammar computeCommandEncoder")?;
        crate::grammar::encode_apply_vocab_bitmask(
            &self.ctx,
            &enc,
            &self.scratch.logits,
            grammar_mask,
            vocab,
        )?;
        enc.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
        encode_qwen4_argmax_f32(
            &self.ctx,
            &enc,
            BufSlice::whole(&self.scratch.logits),
            BufSlice::whole(&self.scratch.argmax_part_val),
            BufSlice::whole(&self.scratch.argmax_part_id),
            BufSlice::whole(&self.scratch.argmax_part_nan),
            BufSlice::whole(&self.scratch.argmax_out),
            vocab,
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let res = self.scratch.argmax_out.as_slice::<u32>();
        Ok((res[0], f32::from_bits(res[1]), res[2] != 0))
    }

    /// Pipelined multi-step greedy decode chaining steps back-to-back on GPU (P0-3).
    /// Returns one `(token_id, logit, has_nan)` tuple per generated step.
    pub fn forward_decode_chain_argmax_gpu(
        &mut self,
        first_tok: u32,
        steps: usize,
    ) -> Result<Vec<(u32, f32, bool)>> {
        let mut out = Vec::with_capacity(steps);
        let mut cur = first_tok;
        for _ in 0..steps {
            let step = self.forward_decode_argmax_gpu(cur)?;
            out.push(step);
            if step.2 {
                break;
            }
            cur = step.0;
        }
        Ok(out)
    }

    /// Zero-copy B=1 decode returning a borrowed `&[f32]` slice directly into unified GPU logits!
    /// Eliminates the `1 MB` `Vec<f32>` allocation + memcpy for temperature/top-p sampling.
    pub fn forward_decode_logits_slice(&mut self, token: u32) -> Result<&[f32]> {
        let vocab = self.files.config.text_config.vocab_size;
        self.forward_chunk_impl(&[token], LogitsMode::LastTokenOnly, false, false, false)?;
        Ok(&self.scratch.logits.as_slice::<f32>()[..vocab])
    }

    /// Batched `B = 2..=8` speculative verification with GPU-side batched Argmax (`~0.04 ms`,
    /// reading back only `K * 16` bytes!) and automatic GPU shadow snapshot for bit-exact rollback.
    pub fn forward_verify_argmax_gpu(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Qwen4SpecGuard, Vec<(u32, f32, bool)>)> {
        let k = tokens.len();
        anyhow::ensure!(
            (2..=MAX_SPEC_VERIFY).contains(&k),
            "forward_verify_argmax_gpu expects 2..={MAX_SPEC_VERIFY} tokens, got {k}"
        );
        let guard = Qwen4SpecGuard {
            orig_pos: self.state_arena.seq_pos,
            orig_ple_prev: self.state_arena.ple_prev_tokens,
            verify_len: k,
        };
        self.forward_chunk_impl(tokens, LogitsMode::All, true, false, true)?;
        let raw = self.scratch.argmax_out.as_slice::<u32>();
        let mut out = Vec::with_capacity(k);
        for t in 0..k {
            out.push((raw[t * 4], f32::from_bits(raw[t * 4 + 1]), raw[t * 4 + 2] != 0));
        }
        Ok((guard, out))
    }

    /// Batched `B = 2..=8` speculative verification returning a zero-copy borrowed `&[f32]` slice
    /// of shape `[K, vocab_size]` for lossless rejection sampling (`temperature > 0`), with GPU shadow snapshot.
    pub fn forward_verify_logits_slice(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Qwen4SpecGuard, &[f32])> {
        let k = tokens.len();
        anyhow::ensure!(
            (2..=MAX_SPEC_VERIFY).contains(&k),
            "forward_verify_logits_slice expects 2..={MAX_SPEC_VERIFY} tokens, got {k}"
        );
        let vocab = self.files.config.text_config.vocab_size;
        let guard = Qwen4SpecGuard {
            orig_pos: self.state_arena.seq_pos,
            orig_ple_prev: self.state_arena.ple_prev_tokens,
            verify_len: k,
        };
        self.forward_chunk_impl(tokens, LogitsMode::All, false, false, true)?;
        Ok((guard, &self.scratch.logits.as_slice::<f32>()[..k * vocab]))
    }

    /// Sub-millisecond (~0.35 ms) bit-exact GPU speculative rollback to `guard.orig_pos + kept_tokens.len()`.
    /// - When `kept_tokens.len() == guard.verify_len` (all draft tokens accepted): **0.00 ms no-op!**
    /// - When `kept_tokens.len() < guard.verify_len` (partial accept): replays ONLY `kept_tokens.len()`
    ///   DeltaNet & Conv1d steps on GPU directly from shadow buffers (zero full-model replay!).
    pub fn rollback_speculative(&mut self, guard: Qwen4SpecGuard, kept_tokens: &[u32]) {
        let keep = kept_tokens.len();
        debug_assert!(keep >= 1 && keep <= guard.verify_len);
        if keep == guard.verify_len {
            return;
        }
        let tc = &self.files.config.text_config;
        let hc_dim = (tc.hc_count * tc.hidden_size) as u32;
        let ple_state_len = ((tc.ple_conv_kernel_size - 1) * tc.ngram_size) as u32;
        let conv_dim = (2 * tc.linear_num_key_heads * tc.linear_key_head_dim
            + tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
        let conv_state_len = (tc.linear_conv_kernel_dim - 1) as u32;
        let nk = tc.linear_num_key_heads as u32;
        let nv = tc.linear_num_value_heads as u32;
        let head_dim = tc.linear_key_head_dim as u32;

        let cb = self.ctx.new_command_buffer();
        let Some(enc) = cb.computeCommandEncoder() else {
            tracing::error!("rollback: failed to create Metal computeCommandEncoder");
            return;
        };

        // 1. Restore PLE conv state and advance by `keep` steps
        if !self.files.ple_tables.is_empty() {
            encode_qwen4_copy_f32(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.spec_shadow_ple_conv),
                BufSlice::whole(&self.state_arena.ple_conv_state),
                self.state_arena.ple_conv_state.len / 4,
            );
            encode_qwen4_update_conv_state(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.state_arena.ple_conv_state),
                BufSlice::whole(&self.scratch.spec_ple_in),
                hc_dim,
                ple_state_len,
                keep as u32,
            );
        }

        // 2. Restore DeltaNet conv states + replay `keep` steps for all 30 DeltaNet layers directly from shadow!
        encode_qwen4_copy_f32(
            &self.ctx,
            &enc,
            BufSlice::whole(&self.scratch.spec_shadow_dn_conv),
            BufSlice::whole(&self.state_arena.deltanet_conv_states),
            self.state_arena.deltanet_conv_states.len / 4,
        );
        for layer in &self.layers {
            if let AttnBranchWeights::Linear { linear_slot, w } = &layer.attn {
                let conv_dst = BufSlice::at(
                    &self.state_arena.deltanet_conv_states,
                    linear_slot * self.state_arena.deltanet_conv_stride_bytes,
                );
                let qkv_a_src = BufSlice::at(
                    &self.scratch.spec_dn_qkv_a,
                    linear_slot * self.scratch.spec_dn_qkv_stride_bytes,
                );
                let qkv_b_src = BufSlice::at(
                    &self.scratch.spec_dn_qkv_b,
                    linear_slot * self.scratch.spec_dn_qkv_stride_bytes,
                );
                let dn_a_src = BufSlice::at(
                    &self.scratch.spec_dn_a,
                    linear_slot * self.scratch.spec_dn_ab_stride_bytes,
                );
                let dn_b_src = BufSlice::at(
                    &self.scratch.spec_dn_b,
                    linear_slot * self.scratch.spec_dn_ab_stride_bytes,
                );
                let shadow_state = BufSlice::at(
                    &self.scratch.spec_shadow_dn_states,
                    linear_slot * self.state_arena.deltanet_state_stride_bytes,
                );
                let dst_state = BufSlice::at(
                    &self.state_arena.deltanet_states,
                    linear_slot * self.state_arena.deltanet_state_stride_bytes,
                );
                encode_qwen4_update_conv_state(
                    &self.ctx,
                    &enc,
                    conv_dst,
                    qkv_a_src,
                    conv_dim,
                    conv_state_len,
                    keep as u32,
                );
                encode_qwen4_deltanet_state_replay(
                    &self.ctx,
                    &enc,
                    qkv_b_src,
                    dn_a_src,
                    dn_b_src,
                    self.t_slice(w.a_log),
                    self.t_slice(w.dt_bias),
                    shadow_state,
                    dst_state,
                    nk,
                    nv,
                    head_dim,
                    keep as u32,
                );
            }
        }

        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        // 3. Restore exact seq_pos & PLE prev tokens (KV cache & indexer are append-only!)
        self.state_arena.seq_pos = guard.orig_pos + keep;
        let mut prev = guard.orig_ple_prev;
        for &t in kept_tokens {
            prev = [prev[1], t];
        }
        self.state_arena.ple_prev_tokens = prev;

        // 4. Trim MTP pending target hiddens/tokens cleanly to `guard.orig_pos + keep`!
        if let Some(mtp) = self.mtp.as_mut() {
            let new_seq = guard.orig_pos + keep;
            if mtp.synced_pos <= new_seq && new_seq - mtp.synced_pos <= MAX_MTP_PENDING {
                let target_pending = new_seq - mtp.synced_pos;
                if target_pending <= mtp.pending_hiddens_len {
                    mtp.pending_hiddens_len = target_pending;
                    mtp.pending_tokens.truncate(target_pending.saturating_sub(1));
                }
            } else {
                mtp.reset();
            }
        }
    }

    /// True if official Qwen4 Neural MTP speculative weights are loaded on GPU.
    #[inline]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// True if the MTP KV cache + pending target-hidden frontier is lockstep-synced with `state_arena.seq_pos`.
    #[inline]
    pub fn mtp_is_synced(&self) -> bool {
        if let Some(mtp) = self.mtp.as_ref() {
            self.state_arena.seq_pos > 0
                && mtp.pending_hiddens_len >= 1
                && mtp.synced_pos + mtp.pending_hiddens_len == self.state_arena.seq_pos
        } else {
            false
        }
    }

    /// Explicitly invalidate MTP KV sync (e.g. after restoring an L2/L3 snapshot that lacks MTP KV).
    pub fn mtp_invalidate(&mut self) {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.reset();
        }
    }

    /// Securely zeroize all MTP KV, indexer, and pending hidden buffers on privacy cache purge.
    pub fn mtp_zeroize(&mut self) {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.kv_k.zeroize();
            mtp.kv_v.zeroize();
            mtp.idx_raw_k.zeroize();
            mtp.idx_block_k.zeroize();
            mtp.pending_hiddens.zeroize();
            mtp.mtp_hyper.zeroize();
            mtp.reset();
        }
    }

    /// Run one Metal 4 forward pass of Qwen4's 1-layer Neural MTP head on `tokens` (`len = s <= MAX_MTP_CHUNK`)
    /// paired with 8192-d multi-stream hidden states at `hidden_src` (offset in `hidden_buf`), writing into
    /// MTP's QSA KV & Indexer caches at `pos_start..pos_start+s`.
    /// When `emit_last_logits` is true, runs `mtp.final_hc` + `lm_head` on row `s - 1` (and GPU Argmax if `gpu_argmax`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_forward_raw(
        &mut self,
        tokens: &[u32],
        hidden_from_pending: bool,
        hidden_from_scratch_hyper_off: Option<usize>,
        pos_start: usize,
        emit_last_logits: bool,
        gpu_argmax: bool,
    ) -> Result<()> {
        let s = tokens.len();
        anyhow::ensure!((1..=MAX_MTP_CHUNK).contains(&s), "MTP chunk size {s} out of bounds");
        let tc = self.files.config.text_config.clone();
        let d = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let hc_dim = (tc.hc_count * tc.hidden_size) as u32;
        let lowrank = tc.hc_lowrank as u32;
        let eps = tc.rms_norm_eps;
        let rope_theta = tc.effective_rope_theta();
        let rotary_dim = tc.rotary_dim() as u32;
        let kv_len_after = pos_start + s;
        let use_sparse_qsa = kv_len_after > tc.indexer_budget;
        let compress_ratio = tc.indexer_compress_ratio;
        let block_topk = tc.indexer_budget / compress_ratio;
        let prev_complete_blocks = pos_start / compress_ratio;
        let new_complete_blocks = kv_len_after / compress_ratio;
        let num_new_blocks = new_complete_blocks.saturating_sub(prev_complete_blocks);

        self.scratch.token_ids.as_mut_slice::<u32>()[..s].copy_from_slice(tokens);

        let mtp = self.mtp.as_ref().context("Qwen4 MTP weights not loaded")?;
        let mw = &mtp.weights;
        let fold_one = mw.norms_need_fold_one;

        let cb = self.ctx.new_command_buffer();
        let enc = cb
            .computeCommandEncoder()
            .context("mtp computeCommandEncoder")?;

        // 1. Embedding branch: `embed(tok)` -> `pre_fc_norm_embedding` -> `fc_embedding` -> `mtp_emb [s, 2048]`
        encode_qwen4_embed_hc(
            &self.ctx,
            &enc,
            BufSlice::whole(&self.scratch.token_ids),
            self.mlx_weight(self.embed),
            BufSlice::whole(&mtp.mtp_emb),
            d,
            1,
            s as u32,
        );
        encode_qwen4_group_rms_norm(
            &self.ctx,
            &enc,
            BufSlice::whole(&mtp.mtp_emb),
            self.t_slice(mw.pre_fc_norm_embedding),
            BufSlice::whole(&mtp.mtp_emb_norm),
            d,
            1,
            eps,
            fold_one,
            s as u32,
        );
        encode_qwen4_matmul_mlx(
            &self.ctx,
            &enc,
            BufSlice::whole(&mtp.mtp_emb_norm),
            self.mlx_weight(mw.fc_embedding),
            BufSlice::whole(&mtp.mtp_emb),
            d,
            d,
            s as u32,
        );

        // 2. Hidden branch: `pre_fc_norm_hidden (8192)` -> `fc_hidden (applied per stream: s*4 rows!)` -> `+ broadcast(emb)`
        let hidden_src = if let Some(off) = hidden_from_scratch_hyper_off {
            BufSlice::at(&self.scratch.hyper, off)
        } else if hidden_from_pending {
            BufSlice::whole(&mtp.pending_hiddens)
        } else {
            BufSlice::whole(&mtp.mtp_hyper)
        };
        encode_qwen4_group_rms_norm(
            &self.ctx,
            &enc,
            hidden_src,
            self.t_slice(mw.pre_fc_norm_hidden),
            BufSlice::whole(&mtp.mtp_hid_norm),
            hc_dim,
            1,
            eps,
            fold_one,
            s as u32,
        );
        encode_qwen4_matmul_mlx(
            &self.ctx,
            &enc,
            BufSlice::whole(&mtp.mtp_hid_norm),
            self.mlx_weight(mw.fc_hidden),
            BufSlice::whole(&mtp.mtp_hyper),
            d,
            d,
            (s as u32) * hc_count,
        );
        encode_qwen4_mtp_add_embed_broadcast(
            &self.ctx,
            &enc,
            BufSlice::whole(&mtp.mtp_hyper),
            BufSlice::whole(&mtp.mtp_emb),
            d,
            hc_count,
            s as u32,
        );

        // 3. MTP Layer 0 Pre-Attention Hyper-Connection
        self.encode_hc_pre_at(
            &enc,
            &mw.attn_hc,
            BufSlice::whole(&mtp.mtp_hyper),
            true,
            s as u32,
            d,
            hc_count,
            lowrank,
            eps,
            fold_one,
        );

        // 4. MTP Layer 0 Full QSA Attention (reusing all optimized QSA kernels!)
        let w = &mw.attn;
        let q_gate_dim = (tc.num_attention_heads * tc.head_dim * 2) as u32;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u32;
        let q_out_dim = (tc.num_attention_heads * tc.head_dim) as u32;
        let idx_qk_dim = ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as u32;

        if s <= MAX_SPEC_VERIFY && w.q_proj.bits == 4 && w.q_proj.group_size == 64 {
            encode_qwen4_matmul_mlx_q4_fused4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(w.q_proj),
                BufSlice::whole(&self.scratch.qkv_a),
                q_gate_dim,
                self.mlx_weight(w.k_proj),
                BufSlice::whole(&self.scratch.buf_512_a),
                kv_dim,
                self.mlx_weight(w.v_proj),
                BufSlice::whole(&self.scratch.buf_512_b),
                kv_dim,
                self.mlx_weight(w.indexer_qk_proj),
                BufSlice::whole(&self.scratch.idx_qk),
                idx_qk_dim,
                d,
                s as u32,
            );
        } else {
            encode_qwen4_matmul_mlx_q4_mma32x64_fused4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(w.q_proj),
                BufSlice::whole(&self.scratch.qkv_a),
                q_gate_dim,
                self.mlx_weight(w.k_proj),
                BufSlice::whole(&self.scratch.buf_512_a),
                kv_dim,
                self.mlx_weight(w.v_proj),
                BufSlice::whole(&self.scratch.buf_512_b),
                kv_dim,
                self.mlx_weight(w.indexer_qk_proj),
                BufSlice::whole(&self.scratch.idx_qk),
                idx_qk_dim,
                d,
                s as u32,
            );
        }

        let kv_k_slice = BufSlice::whole(&mtp.kv_k);
        let kv_v_slice = BufSlice::whole(&mtp.kv_v);
        let idx_raw_k_slice = BufSlice::whole(&mtp.idx_raw_k);
        let idx_block_k_slice = BufSlice::whole(&mtp.idx_block_k);

        if s == 1 && tc.head_dim == 256 && tc.indexer_head_dim == 128 {
            encode_qwen4_qsa_prep_all_decode(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.qkv_a),
                self.t_slice(w.q_norm),
                BufSlice::whole(&self.scratch.buf_4k_a),
                BufSlice::whole(&self.scratch.buf_4k_b),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.buf_512_b),
                self.t_slice(w.k_norm),
                kv_k_slice,
                kv_v_slice,
                BufSlice::whole(&self.scratch.idx_qk),
                self.t_slice(w.indexer_q_ln),
                BufSlice::whole(&self.scratch.idx_q),
                idx_raw_k_slice,
                tc.num_attention_heads as u32,
                tc.num_key_value_heads as u32,
                tc.head_dim as u32,
                tc.indexer_n_heads as u32,
                tc.indexer_head_dim as u32,
                rotary_dim,
                pos_start as u32,
                rope_theta,
                eps,
                fold_one,
            );
        } else {
            encode_qwen4_qsa_prep_q_gate(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.qkv_a),
                self.t_slice(w.q_norm),
                BufSlice::whole(&self.scratch.buf_4k_a),
                BufSlice::whole(&self.scratch.buf_4k_b),
                tc.num_attention_heads as u32,
                tc.head_dim as u32,
                rotary_dim,
                pos_start as u32,
                rope_theta,
                eps,
                fold_one,
                s as u32,
            );
            encode_qwen4_qsa_prep_kv_store(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.buf_512_b),
                self.t_slice(w.k_norm),
                kv_k_slice,
                kv_v_slice,
                tc.num_key_value_heads as u32,
                tc.head_dim as u32,
                rotary_dim,
                pos_start as u32,
                rope_theta,
                eps,
                fold_one,
                s as u32,
            );
            encode_qwen4_qsa_indexer_prep(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.idx_qk),
                self.t_slice(w.indexer_q_ln),
                BufSlice::whole(&self.scratch.idx_q),
                idx_raw_k_slice,
                tc.indexer_n_heads as u32,
                tc.indexer_head_dim as u32,
                rotary_dim,
                pos_start as u32,
                rope_theta,
                eps,
                fold_one,
                s as u32,
            );
        }
        if num_new_blocks > 0 {
            encode_qwen4_qsa_indexer_compress_blocks(
                &self.ctx,
                &enc,
                idx_raw_k_slice,
                self.t_slice(w.indexer_k_ln),
                idx_block_k_slice,
                prev_complete_blocks as u32,
                num_new_blocks as u32,
                compress_ratio as u32,
                tc.indexer_head_dim as u32,
                rotary_dim,
                rope_theta,
                eps,
                fold_one,
            );
        }

        if !use_sparse_qsa {
            if s == 1 && tc.head_dim == 256 && tc.num_attention_heads % 4 == 0 {
                let dense_splits = if kv_len_after >= 512 { 16u32 } else { 8u32 };
                encode_qwen4_qsa_attention_dense_splitk_gqa4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.buf_4k_a),
                    kv_k_slice,
                    kv_v_slice,
                    BufSlice::whole(&self.scratch.qsa_splitk_out),
                    BufSlice::whole(&self.scratch.qsa_splitk_ml),
                    tc.num_attention_heads as u32,
                    tc.num_key_value_heads as u32,
                    tc.head_dim as u32,
                    pos_start as u32,
                    dense_splits,
                );
                encode_qwen4_qsa_splitk_reduce(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.qsa_splitk_out),
                    BufSlice::whole(&self.scratch.qsa_splitk_ml),
                    BufSlice::whole(&self.scratch.buf_4k_b),
                    BufSlice::whole(&self.scratch.buf_4k_c),
                    tc.num_attention_heads as u32,
                    tc.head_dim as u32,
                    dense_splits,
                );
            } else {
                encode_qwen4_qsa_attention_dense(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.buf_4k_a),
                    BufSlice::whole(&self.scratch.buf_4k_b),
                    kv_k_slice,
                    kv_v_slice,
                    BufSlice::whole(&self.scratch.buf_4k_c),
                    tc.num_attention_heads as u32,
                    tc.num_key_value_heads as u32,
                    tc.head_dim as u32,
                    pos_start as u32,
                    s as u32,
                );
            }
        } else {
            let n_blocks = new_complete_blocks;
            encode_qwen4_qsa_indexer_score_blocks(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.idx_q),
                idx_block_k_slice,
                BufSlice::whole(&self.scratch.idx_scores),
                n_blocks as u32,
                pos_start as u32,
                compress_ratio as u32,
                tc.indexer_n_heads as u32,
                tc.indexer_head_dim as u32,
                s as u32,
            );
            encode_qwen4_qsa_select_topk_blocks(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.idx_scores),
                BufSlice::whole(&self.scratch.idx_selected_blocks),
                n_blocks as u32,
                pos_start as u32,
                compress_ratio as u32,
                block_topk as u32,
                s as u32,
            );
            if s == 1 {
                encode_qwen4_qsa_attention_sparse_splitk(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.buf_4k_a),
                    kv_k_slice,
                    kv_v_slice,
                    BufSlice::whole(&self.scratch.idx_selected_blocks),
                    BufSlice::whole(&self.scratch.qsa_splitk_out),
                    BufSlice::whole(&self.scratch.qsa_splitk_ml),
                    tc.num_attention_heads as u32,
                    tc.num_key_value_heads as u32,
                    tc.head_dim as u32,
                    pos_start as u32,
                    block_topk as u32,
                    compress_ratio as u32,
                    QSA_SPLITK_SPLITS,
                );
                encode_qwen4_qsa_splitk_reduce(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.qsa_splitk_out),
                    BufSlice::whole(&self.scratch.qsa_splitk_ml),
                    BufSlice::whole(&self.scratch.buf_4k_b),
                    BufSlice::whole(&self.scratch.buf_4k_c),
                    tc.num_attention_heads as u32,
                    tc.head_dim as u32,
                    QSA_SPLITK_SPLITS,
                );
            } else {
                encode_qwen4_qsa_attention_sparse(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.buf_4k_a),
                    BufSlice::whole(&self.scratch.buf_4k_b),
                    kv_k_slice,
                    kv_v_slice,
                    BufSlice::whole(&self.scratch.idx_selected_blocks),
                    BufSlice::whole(&self.scratch.buf_4k_c),
                    tc.num_attention_heads as u32,
                    tc.num_key_value_heads as u32,
                    tc.head_dim as u32,
                    pos_start as u32,
                    s as u32,
                    block_topk as u32,
                    compress_ratio as u32,
                );
            }
        }

        encode_qwen4_matmul_mlx(
            &self.ctx,
            &enc,
            BufSlice::whole(&self.scratch.buf_4k_c),
            self.mlx_weight(w.o_proj),
            BufSlice::whole(&self.scratch.branch_out),
            q_out_dim,
            d,
            s as u32,
        );

        // 5. Attn Residual Inject + Pre-MoE Hyper-Connection
        encode_qwen4_hc_inject_residual(
            &self.ctx,
            &enc,
            BufSlice::whole(&mtp.mtp_hyper),
            BufSlice::whole(&self.scratch.branch_out),
            BufSlice::whole(&self.scratch.hc_inject),
            d,
            hc_count,
            s as u32,
        );
        self.encode_hc_pre_at(
            &enc,
            &mw.mlp_hc,
            BufSlice::whole(&mtp.mtp_hyper),
            true,
            s as u32,
            d,
            hc_count,
            lowrank,
            eps,
            fold_one,
        );

        // 6. MTP Layer 0 Sparse MoE + Shared Expert
        let mlp = &mw.mlp;
        let num_experts = tc.num_experts as u32;
        let top_k = tc.num_experts_per_tok as u32;
        let moe_inter = tc.moe_intermediate_size as u32;
        let shared_inter = tc.shared_expert_intermediate_size as u32;
        match mlp.router_gate {
            RouterGateWeight::Bf16(rw) => encode_qwen4_matmul_bf16(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.t_slice(rw),
                BufSlice::whole(&self.scratch.router_logits),
                d,
                num_experts,
                s as u32,
            ),
            RouterGateWeight::Mlx(rw) => encode_qwen4_matmul_mlx(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(rw),
                BufSlice::whole(&self.scratch.router_logits),
                d,
                num_experts,
                s as u32,
            ),
        }
        if s == 1 {
            encode_qwen4_switch_and_shared_gate_up_silu_from_router_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                BufSlice::whole(&self.scratch.router_logits),
                self.mlx_weight(mlp.switch_gate),
                self.mlx_weight(mlp.switch_up),
                self.mlx_weight(mlp.shared_gate_proj),
                self.mlx_weight(mlp.shared_up_proj),
                self.mlx_weight(mlp.shared_expert_gate),
                BufSlice::whole(&self.scratch.moe_inter),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                BufSlice::whole(&self.scratch.topk_ids),
                BufSlice::whole(&self.scratch.topk_weights),
                d,
                moe_inter,
                num_experts,
                top_k,
            );
            encode_qwen4_switch_and_shared_down_accum_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.moe_inter),
                BufSlice::whole(&self.scratch.topk_ids),
                BufSlice::whole(&self.scratch.topk_weights),
                self.mlx_weight(mlp.switch_down),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                self.mlx_weight(mlp.shared_down_proj),
                BufSlice::whole(&self.scratch.branch_out),
                moe_inter,
                d,
                top_k,
                1,
            );
        } else if s <= MAX_SPEC_VERIFY {
            encode_qwen4_moe_topk_softmax(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.router_logits),
                BufSlice::whole(&self.scratch.topk_ids),
                BufSlice::whole(&self.scratch.topk_weights),
                num_experts,
                top_k,
                s as u32,
            );
            encode_qwen4_switch_and_shared_gate_up_silu_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                BufSlice::whole(&self.scratch.topk_ids),
                self.mlx_weight(mlp.switch_gate),
                self.mlx_weight(mlp.switch_up),
                self.mlx_weight(mlp.shared_gate_proj),
                self.mlx_weight(mlp.shared_up_proj),
                self.mlx_weight(mlp.shared_expert_gate),
                BufSlice::whole(&self.scratch.moe_inter),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                d,
                moe_inter,
                top_k,
                s as u32,
            );
            encode_qwen4_switch_and_shared_down_accum_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.moe_inter),
                BufSlice::whole(&self.scratch.topk_ids),
                BufSlice::whole(&self.scratch.topk_weights),
                self.mlx_weight(mlp.switch_down),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                self.mlx_weight(mlp.shared_down_proj),
                BufSlice::whole(&self.scratch.branch_out),
                moe_inter,
                d,
                top_k,
                s as u32,
            );
        } else {
            // Prefill grouped MMA MoE for `s in 9..=128`
            encode_qwen4_moe_topk_softmax(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.router_logits),
                BufSlice::whole(&self.scratch.topk_ids),
                BufSlice::whole(&self.scratch.topk_weights),
                num_experts,
                top_k,
                s as u32,
            );
            let total_items = (s as u32) * top_k;
            let max_tiles = total_items.min(num_experts + total_items / 32);
            encode_qwen4_moe_build_expert_tiles(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.topk_ids),
                BufSlice::whole(&self.scratch.moe_sorted_tok),
                BufSlice::whole(&self.scratch.moe_sorted_slot),
                BufSlice::whole(&self.scratch.moe_tile_meta),
                BufSlice::whole(&self.scratch.moe_num_tiles),
                num_experts,
                top_k,
                s as u32,
            );
            encode_qwen4_switch_moe_gate_up_silu_grouped_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                BufSlice::whole(&self.scratch.moe_sorted_tok),
                BufSlice::whole(&self.scratch.moe_sorted_slot),
                BufSlice::whole(&self.scratch.moe_tile_meta),
                BufSlice::whole(&self.scratch.moe_num_tiles),
                self.mlx_weight(mlp.switch_gate),
                self.mlx_weight(mlp.switch_up),
                BufSlice::whole(&self.scratch.moe_inter),
                d,
                moe_inter,
                top_k,
                max_tiles,
            );
            encode_qwen4_switch_moe_down_grouped_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.moe_inter),
                BufSlice::whole(&self.scratch.topk_weights),
                BufSlice::whole(&self.scratch.moe_sorted_tok),
                BufSlice::whole(&self.scratch.moe_sorted_slot),
                BufSlice::whole(&self.scratch.moe_tile_meta),
                BufSlice::whole(&self.scratch.moe_num_tiles),
                self.mlx_weight(mlp.switch_down),
                BufSlice::whole(&self.scratch.moe_down_partials),
                moe_inter,
                d,
                top_k,
                max_tiles,
            );
            encode_qwen4_shared_gate_up_silu_mma64x32_q4(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(mlp.shared_gate_proj),
                self.mlx_weight(mlp.shared_up_proj),
                self.mlx_weight(mlp.shared_expert_gate),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                d,
                shared_inter,
                s as u32,
            );
            encode_qwen4_matmul_mlx(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.buf_512_a),
                self.mlx_weight(mlp.shared_down_proj),
                BufSlice::whole(&self.scratch.shared_out),
                shared_inter,
                d,
                s as u32,
            );
            encode_qwen4_moe_reduce_partials_and_shared(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.moe_down_partials),
                BufSlice::whole(&self.scratch.shared_out),
                BufSlice::whole(&self.scratch.shared_gate),
                BufSlice::whole(&self.scratch.branch_out),
                d,
                top_k,
                s as u32,
            );
        }

        // 7. MoE Residual Inject into `mtp_hyper` -> `multi_hidden` ready for next draft step!
        encode_qwen4_hc_inject_residual(
            &self.ctx,
            &enc,
            BufSlice::whole(&mtp.mtp_hyper),
            BufSlice::whole(&self.scratch.branch_out),
            BufSlice::whole(&self.scratch.hc_inject),
            d,
            hc_count,
            s as u32,
        );

        // 8. Optional Final Mixer + LM Head + GPU Argmax on row `s - 1`
        if emit_last_logits {
            let last_off = (s - 1) * (hc_dim as usize) * 4;
            self.encode_hc_pre_at(
                &enc,
                &mw.final_hc,
                BufSlice::at(&mtp.mtp_hyper, last_off),
                false,
                1,
                d,
                hc_count,
                lowrank,
                eps,
                fold_one,
            );
            // If `s > 1`, move row `s - 1` of `mtp_hyper` to row `0` so step `1` reads offset `0`!
            if s > 1 {
                encode_qwen4_copy_f32(
                    &self.ctx,
                    &enc,
                    BufSlice::at(&mtp.mtp_hyper, last_off),
                    BufSlice::whole(&mtp.mtp_hyper),
                    hc_dim as usize,
                );
            }
            let vocab = tc.vocab_size as u32;
            encode_qwen4_matmul_mlx(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(self.lm_head),
                BufSlice::whole(&self.scratch.logits),
                d,
                vocab,
                1,
            );
            if gpu_argmax {
                encode_qwen4_argmax_f32(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.logits),
                    BufSlice::whole(&self.scratch.argmax_part_val),
                    BufSlice::whole(&self.scratch.argmax_part_id),
                    BufSlice::whole(&self.scratch.argmax_part_nan),
                    BufSlice::whole(&self.scratch.argmax_out),
                    vocab,
                );
            }
        }

        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        Ok(())
    }

    /// Sync all pending target hidden states + `next_tok` into Qwen4's Neural MTP KV cache,
    /// then draft `k_draft` look-ahead tokens (`1..=7`) via GPU Argmax (`~1.6 ms/tok`)!
    pub fn mtp_sync_and_draft_argmax(
        &mut self,
        next_tok: u32,
        k_draft: usize,
    ) -> Result<Vec<(u32, f32, bool)>> {
        anyhow::ensure!(self.mtp_is_synced(), "MTP state not synced with target seq_pos");
        anyhow::ensure!((1..=MAX_SPEC_VERIFY - 1).contains(&k_draft));

        let (sync_pos, sync_tokens) = {
            let mtp = self.mtp.as_ref().context("Qwen4 MTP weights not loaded")?;
            let mut toks = mtp.pending_tokens.clone();
            toks.push(next_tok);
            debug_assert_eq!(toks.len(), mtp.pending_hiddens_len);
            (mtp.synced_pos, toks)
        };
        let sync_len = sync_tokens.len();

        // Step 0: Sync pending target hiddens + next_tok into MTP KV (`sync_pos..sync_pos+sync_len`) AND get draft_0!
        self.mtp_forward_raw(&sync_tokens, true, None, sync_pos, true, true)?;
        let res = self.scratch.argmax_out.as_slice::<u32>();
        let d0 = (res[0], f32::from_bits(res[1]), res[2] != 0);

        let new_synced_pos = sync_pos + sync_len;
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.synced_pos = new_synced_pos;
            mtp.pending_hiddens_len = 0;
            mtp.pending_tokens.clear();
        }

        let mut drafts = Vec::with_capacity(k_draft);
        drafts.push(d0);

        // Steps 1..k_draft: autoregressive 1-layer MTP steps using MTP's own `mtp_hyper[0]` (auto-rewound after!)
        let mut prev_tok = d0.0;
        for step in 1..k_draft {
            let pos = new_synced_pos + step - 1;
            if pos >= self.state_arena.max_context_tokens {
                break;
            }
            self.mtp_forward_raw(&[prev_tok], false, None, pos, true, true)?;
            let res = self.scratch.argmax_out.as_slice::<u32>();
            let di = (res[0], f32::from_bits(res[1]), res[2] != 0);
            drafts.push(di);
            prev_tok = di.0;
        }
        // `mtp.synced_pos` remains `new_synced_pos` (append-only QSA KV slots >= new_synced_pos are simply overwritten!)
        Ok(drafts)
    }

    /// Sync pending target hidden states + `next_tok` into Qwen4's Neural MTP KV cache,
    /// then draft `k_draft` tokens using caller-supplied sampler `sample_fn(logits) -> (tok, prob)`,
    /// returning `(tokens, probs, full_draft_logits)` for 100% mathematically lossless
    /// `verify_speculative_block_exact` rejection sampling (`norm(max(0, p - q))`) when `temperature > 0`!
    /// Returns empty vectors if any non-finite logit (NaN/Inf) is detected.
    pub fn mtp_sync_and_draft_sampled(
        &mut self,
        next_tok: u32,
        k_draft: usize,
        mut sample_fn: impl FnMut(&[f32]) -> (u32, f32),
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<Vec<f32>>)> {
        anyhow::ensure!(self.mtp_is_synced(), "MTP state not synced with target seq_pos");
        anyhow::ensure!((1..=MAX_SPEC_VERIFY - 1).contains(&k_draft));
        let vocab = self.files.config.text_config.vocab_size;

        let (sync_pos, sync_tokens) = {
            let mtp = self.mtp.as_ref().context("Qwen4 MTP weights not loaded")?;
            let mut toks = mtp.pending_tokens.clone();
            toks.push(next_tok);
            (mtp.synced_pos, toks)
        };
        let sync_len = sync_tokens.len();

        self.mtp_forward_raw(&sync_tokens, true, None, sync_pos, true, false)?;
        let new_synced_pos = sync_pos + sync_len;
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.synced_pos = new_synced_pos;
            mtp.pending_hiddens_len = 0;
            mtp.pending_tokens.clear();
        }

        let logits0 = &self.scratch.logits.as_slice::<f32>()[..vocab];
        if logits0.iter().any(|v| !v.is_finite()) {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let (tok0, prob0) = sample_fn(logits0);

        let mut toks = Vec::with_capacity(k_draft);
        let mut probs = Vec::with_capacity(k_draft);
        let mut draft_logits = Vec::with_capacity(k_draft);
        toks.push(tok0);
        probs.push(prob0);
        draft_logits.push(logits0.to_vec());

        let mut prev_tok = tok0;
        for step in 1..k_draft {
            let pos = new_synced_pos + step - 1;
            if pos >= self.state_arena.max_context_tokens {
                break;
            }
            self.mtp_forward_raw(&[prev_tok], false, None, pos, true, false)?;
            let li = &self.scratch.logits.as_slice::<f32>()[..vocab];
            if li.iter().any(|v| !v.is_finite()) {
                break;
            }
            let (ti, pi) = sample_fn(li);
            toks.push(ti);
            probs.push(pi);
            draft_logits.push(li.to_vec());
            prev_tok = ti;
        }
        Ok((toks, probs, draft_logits))
    }

    fn forward_chunk(&mut self, chunk: &[u32], logits_mode: LogitsMode) -> Result<Vec<f32>> {
        self.forward_chunk_impl(chunk, logits_mode, false, true, false)
    }

    fn forward_chunk_impl(
        &mut self,
        chunk: &[u32],
        logits_mode: LogitsMode,
        gpu_argmax: bool,
        copy_logits_vec: bool,
        save_spec_rollback: bool,
    ) -> Result<Vec<f32>> {
        let s = chunk.len();
        let pos_start = self.state_arena.seq_pos;
        if pos_start + s > self.state_arena.max_context_tokens {
            anyhow::bail!(
                "Qwen4 context overflow: pos_start ({pos_start}) + chunk ({s}) > max_context_tokens ({})",
                self.state_arena.max_context_tokens
            );
        }

        let tc = self.files.config.text_config.clone();
        let d = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let hc_dim = (tc.hc_count * tc.hidden_size) as u32;
        let lowrank = tc.hc_lowrank as u32;
        let eps = tc.rms_norm_eps;
        let fold_one = self.files.norms_need_fold_one;
        let rope_theta = tc.effective_rope_theta();
        let rotary_dim = tc.rotary_dim() as u32;
        let gate_is_sigmoid = tc.output_gate_type == "sigmoid";
        let kv_len_after = pos_start + s;
        let use_sparse_qsa = kv_len_after > tc.indexer_budget;
        let compress_ratio = tc.indexer_compress_ratio;
        let block_topk = tc.indexer_budget / compress_ratio;
        let prev_complete_blocks = pos_start / compress_ratio;
        let new_complete_blocks = kv_len_after / compress_ratio;
        let num_new_blocks = new_complete_blocks.saturating_sub(prev_complete_blocks);

        // 1. Copy token IDs into unified staging buffer
        self.scratch.token_ids.as_mut_slice::<u32>()[..s].copy_from_slice(chunk);

        // 2. Zero-copy SSD/page-cache PLE N-gram lookup on CPU BEFORE opening the GPU command buffer!
        //    Reads only 16 * 72 B = 1.15 KB/token directly from mmap -> zero GPU wired memory bloat!
        if !self.files.ple_tables.is_empty() {
            let ple_out = &mut self.scratch.ple_emb.as_mut_slice::<f32>()[..s * tc.ple_embed_dim];
            self.files.lookup_ple_embeddings(
                0,
                chunk,
                &mut self.state_arena.ple_prev_tokens,
                ple_out,
            )?;
        }

        // Open primary Metal command buffer
        let mut cb = self.ctx.new_command_buffer();
        let mut enc = cb.computeCommandEncoder().context("computeCommandEncoder")?;

        // Snapshot mutable recurrent/conv states on GPU before speculative verification (`~0.30 ms`)!
        if save_spec_rollback {
            encode_qwen4_copy_f32(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.state_arena.deltanet_states),
                BufSlice::whole(&self.scratch.spec_shadow_dn_states),
                self.state_arena.deltanet_states.len / 4,
            );
            encode_qwen4_copy_f32(
                &self.ctx,
                &enc,
                BufSlice::whole(&self.state_arena.deltanet_conv_states),
                BufSlice::whole(&self.scratch.spec_shadow_dn_conv),
                self.state_arena.deltanet_conv_states.len / 4,
            );
            if !self.files.ple_tables.is_empty() {
                encode_qwen4_copy_f32(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.state_arena.ple_conv_state),
                    BufSlice::whole(&self.scratch.spec_shadow_ple_conv),
                    self.state_arena.ple_conv_state.len / 4,
                );
            }
        }

        // 3. Embed tokens & broadcast to 4 Hyper-Connection streams: `hyper [S, 8192]`
        encode_qwen4_embed_hc(
            &self.ctx,
            &enc,
            BufSlice::whole(&self.scratch.token_ids),
            self.mlx_weight(self.embed),
            BufSlice::whole(&self.scratch.hyper),
            d,
            hc_count,
            s as u32,
        );

        // 4. Execute all 40 decoder layers
        let num_layers = self.layers.len();
        let mut hyper_norm_ready = false;
        for l in 0..num_layers {
            let layer = &self.layers[l];

            // 4a. Optional PLE injection (Layer 1)
            if let Some(ple) = &layer.ple {
                hyper_norm_ready = false;
                let _ = ple.ple_table_idx;
                encode_qwen4_matmul_mlx(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.ple_emb),
                    self.mlx_weight(ple.key_proj),
                    BufSlice::whole(&self.scratch.hc_up),
                    tc.ple_embed_dim as u32,
                    hc_dim,
                    s as u32,
                );
                encode_qwen4_group_rms_norm(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.hc_up),
                    self.t_slice(ple.norm_key),
                    BufSlice::whole(&self.scratch.ple_buf_a),
                    d,
                    hc_count,
                    eps,
                    fold_one,
                    s as u32,
                );
                encode_qwen4_matmul_mlx(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.ple_emb),
                    self.mlx_weight(ple.value_proj),
                    BufSlice::whole(&self.scratch.ple_val),
                    tc.ple_embed_dim as u32,
                    d,
                    s as u32,
                );
                encode_qwen4_group_rms_norm(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.hyper),
                    self.t_slice(ple.norm_query),
                    BufSlice::whole(&self.scratch.ple_buf_b),
                    d,
                    hc_count,
                    eps,
                    fold_one,
                    s as u32,
                );
                encode_qwen4_ple_gate(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.ple_buf_a),
                    BufSlice::whole(&self.scratch.ple_buf_b),
                    BufSlice::whole(&self.scratch.ple_val),
                    BufSlice::whole(&self.scratch.hc_up), // gated_values
                    d,
                    hc_count,
                    s as u32,
                );
                let ple_conv_in = if save_spec_rollback {
                    BufSlice::whole(&self.scratch.spec_ple_in)
                } else {
                    BufSlice::whole(&self.scratch.ple_buf_b)
                };
                encode_qwen4_group_rms_norm(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.hc_up),
                    self.t_slice(ple.norm_conv),
                    ple_conv_in, // conv_input (directly into spec_ple_in when save_spec_rollback!)
                    d,
                    hc_count,
                    eps,
                    fold_one,
                    s as u32,
                );
                // Dilated conv1d (k=4, dilation=3) + silu + gated_values, accumulated directly into `hyper`!
                encode_qwen4_dilated_conv1d_silu(
                    &self.ctx,
                    &enc,
                    ple_conv_in,
                    BufSlice::whole(&self.state_arena.ple_conv_state),
                    self.t_slice(ple.conv1d_w),
                    BufSlice::whole(&self.scratch.hc_up),
                    BufSlice::whole(&self.scratch.hyper),
                    hc_dim,
                    tc.ple_conv_kernel_size as u32,
                    tc.ngram_size as u32,
                    s as u32,
                    true,
                );
                let ple_state_len = ((tc.ple_conv_kernel_size - 1) * tc.ngram_size) as u32;
                encode_qwen4_update_conv_state(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.state_arena.ple_conv_state),
                    ple_conv_in,
                    hc_dim,
                    ple_state_len,
                    s as u32,
                );
            }

            // 4b. Pre-Attention Hyper-Connection mix (reuses hyper_norm if fused at end of prev layer!)
            if hyper_norm_ready {
                self.encode_hc_pre_from_normed(&enc, &layer.attn_hc, true, s as u32, d, hc_count, lowrank);
                hyper_norm_ready = false;
            } else {
                self.encode_hc_pre(&enc, &layer.attn_hc, true, s as u32, d, hc_count, lowrank, eps, fold_one);
            }

            // 4c. Attention Branch: Gated DeltaNet (30 layers) or QSA Full Attention (10 layers)
            match &layer.attn {
                AttnBranchWeights::Linear { linear_slot, w } => {
                    let conv_dim = (2 * tc.linear_num_key_heads * tc.linear_key_head_dim
                        + tc.linear_num_value_heads * tc.linear_value_head_dim)
                        as u32;
                    let value_dim =
                        (tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
                    let nv = tc.linear_num_value_heads as u32;

                    // Zero-copy speculative direct-write: write qkv_a/qkv_b/dn_a/dn_b straight into
                    // per-layer rollback buffers during speculative verification (-120 copy dispatches!).
                    let qkv_a_buf = if save_spec_rollback {
                        BufSlice::at(
                            &self.scratch.spec_dn_qkv_a,
                            linear_slot * self.scratch.spec_dn_qkv_stride_bytes,
                        )
                    } else {
                        BufSlice::whole(&self.scratch.qkv_a)
                    };
                    let qkv_b_buf = if save_spec_rollback {
                        BufSlice::at(
                            &self.scratch.spec_dn_qkv_b,
                            linear_slot * self.scratch.spec_dn_qkv_stride_bytes,
                        )
                    } else {
                        BufSlice::whole(&self.scratch.qkv_b)
                    };
                    let dn_a_buf = if save_spec_rollback {
                        BufSlice::at(
                            &self.scratch.spec_dn_a,
                            linear_slot * self.scratch.spec_dn_ab_stride_bytes,
                        )
                    } else {
                        BufSlice::whole(&self.scratch.dn_a)
                    };
                    let dn_b_buf = if save_spec_rollback {
                        BufSlice::at(
                            &self.scratch.spec_dn_b,
                            linear_slot * self.scratch.spec_dn_ab_stride_bytes,
                        )
                    } else {
                        BufSlice::whole(&self.scratch.dn_b)
                    };

                    let can_fused4_q4 = w.in_proj_qkv.bits == 4
                        && w.in_proj_z.bits == 4
                        && w.in_proj_a.bits == 4
                        && w.in_proj_b.bits == 4
                        && w.in_proj_qkv.group_size == w.in_proj_z.group_size
                        && w.in_proj_qkv.group_size == w.in_proj_a.group_size
                        && w.in_proj_qkv.group_size == w.in_proj_b.group_size;
                    if s <= MAX_SPEC_VERIFY
                        && can_fused4_q4
                        && w.in_proj_qkv.group_size == 64
                        && (d % 64 == 0)
                        && (conv_dim % 16 == 0)
                        && (value_dim % 16 == 0)
                        && (nv % 16 == 0)
                    {
                        encode_qwen4_matmul_mlx_q4_fused4(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.in_proj_qkv),
                            qkv_a_buf,
                            conv_dim,
                            self.mlx_weight(w.in_proj_z),
                            BufSlice::whole(&self.scratch.buf_4k_a),
                            value_dim,
                            self.mlx_weight(w.in_proj_a),
                            dn_a_buf,
                            nv,
                            self.mlx_weight(w.in_proj_b),
                            dn_b_buf,
                            nv,
                            d,
                            s as u32,
                        );
                    } else if s > MAX_SPEC_VERIFY
                        && can_fused4_q4
                        && (w.in_proj_qkv.group_size == 64 || w.in_proj_qkv.group_size == 32)
                        && (d % 32 == 0)
                    {
                        encode_qwen4_matmul_mlx_q4_mma32x64_fused4(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.in_proj_qkv),
                            qkv_a_buf,
                            conv_dim,
                            self.mlx_weight(w.in_proj_z),
                            BufSlice::whole(&self.scratch.buf_4k_a),
                            value_dim,
                            self.mlx_weight(w.in_proj_a),
                            dn_a_buf,
                            nv,
                            self.mlx_weight(w.in_proj_b),
                            dn_b_buf,
                            nv,
                            d,
                            s as u32,
                        );
                    } else {
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.in_proj_qkv),
                            qkv_a_buf,
                            d,
                            conv_dim,
                            s as u32,
                        );
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.in_proj_z),
                            BufSlice::whole(&self.scratch.buf_4k_a),
                            d,
                            value_dim,
                            s as u32,
                        );
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.in_proj_a),
                            dn_a_buf,
                            d,
                            nv,
                            s as u32,
                        );
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.in_proj_b),
                            dn_b_buf,
                            d,
                            nv,
                            s as u32,
                        );
                    }

                    let conv_state_slice = BufSlice::at(
                        &self.state_arena.deltanet_conv_states,
                        linear_slot * self.state_arena.deltanet_conv_stride_bytes,
                    );
                    let dn_state_slice = BufSlice::at(
                        &self.state_arena.deltanet_states,
                        linear_slot * self.state_arena.deltanet_state_stride_bytes,
                    );
                    if s == 1 && tc.linear_conv_kernel_dim == 4 && tc.linear_key_head_dim == 128 {
                        encode_qwen4_deltanet_conv1d_step(
                            &self.ctx,
                            &enc,
                            qkv_a_buf,
                            conv_state_slice,
                            self.t_slice(w.conv1d_w),
                            qkv_b_buf,
                            conv_dim,
                        );
                        encode_qwen4_deltanet_recurrence_decode(
                            &self.ctx,
                            &enc,
                            qkv_b_buf,
                            dn_a_buf,
                            dn_b_buf,
                            BufSlice::whole(&self.scratch.buf_4k_a),
                            self.t_slice(w.a_log),
                            self.t_slice(w.dt_bias),
                            self.t_slice(w.norm_w),
                            dn_state_slice,
                            BufSlice::whole(&self.scratch.buf_4k_b),
                            tc.linear_num_key_heads as u32,
                            nv,
                            tc.linear_key_head_dim as u32,
                            eps,
                            gate_is_sigmoid,
                            1,
                        );
                    } else {
                        encode_qwen4_dilated_conv1d_silu(
                            &self.ctx,
                            &enc,
                            qkv_a_buf,
                            conv_state_slice,
                            self.t_slice(w.conv1d_w),
                            qkv_a_buf,
                            qkv_b_buf,
                            conv_dim,
                            tc.linear_conv_kernel_dim as u32,
                            1,
                            s as u32,
                            false,
                        );
                        encode_qwen4_update_conv_state(
                            &self.ctx,
                            &enc,
                            conv_state_slice,
                            qkv_a_buf,
                            conv_dim,
                            (tc.linear_conv_kernel_dim - 1) as u32,
                            s as u32,
                        );
                        if s >= 64
                            && tc.linear_key_head_dim == 128
                            && tc.linear_value_head_dim == 128
                        {
                            encode_qwen4_deltanet_chunk_wy(
                                &self.ctx,
                                &enc,
                                qkv_b_buf,
                                dn_a_buf,
                                dn_b_buf,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                self.t_slice(w.a_log),
                                self.t_slice(w.dt_bias),
                                self.t_slice(w.norm_w),
                                dn_state_slice,
                                BufSlice::whole(&self.scratch.wy_qg),
                                BufSlice::whole(&self.scratch.wy_kdecay),
                                BufSlice::whole(&self.scratch.wy_w),
                                BufSlice::whole(&self.scratch.wy_u_raw),
                                BufSlice::whole(&self.scratch.wy_m),
                                BufSlice::whole(&self.scratch.wy_g_end),
                                BufSlice::whole(&self.scratch.qkv_a),
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                tc.linear_num_key_heads as u32,
                                nv,
                                tc.linear_key_head_dim as u32,
                                s as u32,
                                eps,
                                gate_is_sigmoid,
                            );
                        } else if s <= MAX_SPEC_VERIFY
                            && tc.linear_key_head_dim == 128
                            && tc.linear_value_head_dim == 128
                        {
                            encode_qwen4_deltanet_recurrence_decode(
                                &self.ctx,
                                &enc,
                                qkv_b_buf,
                                dn_a_buf,
                                dn_b_buf,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                self.t_slice(w.a_log),
                                self.t_slice(w.dt_bias),
                                self.t_slice(w.norm_w),
                                dn_state_slice,
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                tc.linear_num_key_heads as u32,
                                nv,
                                tc.linear_key_head_dim as u32,
                                eps,
                                gate_is_sigmoid,
                                s as u32,
                            );
                        } else {
                            encode_qwen4_deltanet_recurrence(
                                &self.ctx,
                                &enc,
                                qkv_b_buf,
                                dn_a_buf,
                                dn_b_buf,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                self.t_slice(w.a_log),
                                self.t_slice(w.dt_bias),
                                self.t_slice(w.norm_w),
                                dn_state_slice,
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                tc.linear_num_key_heads as u32,
                                nv,
                                tc.linear_key_head_dim as u32,
                                s as u32,
                                eps,
                                gate_is_sigmoid,
                            );
                        }
                    }

                    encode_qwen4_matmul_mlx(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.buf_4k_b),
                        self.mlx_weight(w.out_proj),
                        BufSlice::whole(&self.scratch.branch_out),
                        value_dim,
                        d,
                        s as u32,
                    );
                }
                AttnBranchWeights::Full { full_slot, w } => {
                    let q_gate_dim = (tc.num_attention_heads * tc.head_dim * 2) as u32;
                    let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u32;
                    let q_out_dim = (tc.num_attention_heads * tc.head_dim) as u32;
                    let idx_qk_dim =
                        ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as u32;

                    let can_fused4_q4 = w.q_proj.bits == 4
                        && w.k_proj.bits == 4
                        && w.v_proj.bits == 4
                        && w.indexer_qk_proj.bits == 4
                        && w.q_proj.group_size == w.k_proj.group_size
                        && w.q_proj.group_size == w.v_proj.group_size
                        && w.q_proj.group_size == w.indexer_qk_proj.group_size;
                    if s <= MAX_SPEC_VERIFY
                        && can_fused4_q4
                        && w.q_proj.group_size == 64
                        && (d % 64 == 0)
                        && (q_gate_dim % 16 == 0)
                        && (kv_dim % 16 == 0)
                        && (idx_qk_dim % 16 == 0)
                    {
                        encode_qwen4_matmul_mlx_q4_fused4(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.q_proj),
                            BufSlice::whole(&self.scratch.qkv_a),
                            q_gate_dim,
                            self.mlx_weight(w.k_proj),
                            BufSlice::whole(&self.scratch.buf_512_a),
                            kv_dim,
                            self.mlx_weight(w.v_proj),
                            BufSlice::whole(&self.scratch.buf_512_b),
                            kv_dim,
                            self.mlx_weight(w.indexer_qk_proj),
                            BufSlice::whole(&self.scratch.idx_qk),
                            idx_qk_dim,
                            d,
                            s as u32,
                        );
                    } else if s > MAX_SPEC_VERIFY
                        && can_fused4_q4
                        && (w.q_proj.group_size == 64 || w.q_proj.group_size == 32)
                        && (d % 32 == 0)
                    {
                        encode_qwen4_matmul_mlx_q4_mma32x64_fused4(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.q_proj),
                            BufSlice::whole(&self.scratch.qkv_a),
                            q_gate_dim,
                            self.mlx_weight(w.k_proj),
                            BufSlice::whole(&self.scratch.buf_512_a),
                            kv_dim,
                            self.mlx_weight(w.v_proj),
                            BufSlice::whole(&self.scratch.buf_512_b),
                            kv_dim,
                            self.mlx_weight(w.indexer_qk_proj),
                            BufSlice::whole(&self.scratch.idx_qk),
                            idx_qk_dim,
                            d,
                            s as u32,
                        );
                    } else {
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.q_proj),
                            BufSlice::whole(&self.scratch.qkv_a),
                            d,
                            q_gate_dim,
                            s as u32,
                        );
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.k_proj),
                            BufSlice::whole(&self.scratch.buf_512_a),
                            d,
                            kv_dim,
                            s as u32,
                        );
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.v_proj),
                            BufSlice::whole(&self.scratch.buf_512_b),
                            d,
                            kv_dim,
                            s as u32,
                        );
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.x_mixed),
                            self.mlx_weight(w.indexer_qk_proj),
                            BufSlice::whole(&self.scratch.idx_qk),
                            d,
                            idx_qk_dim,
                            s as u32,
                        );
                    }

                    let kv_k_slice = BufSlice::at(
                        &self.state_arena.kv_k,
                        full_slot * self.state_arena.kv_k_stride_bytes,
                    );
                    let kv_v_slice = BufSlice::at(
                        &self.state_arena.kv_v,
                        full_slot * self.state_arena.kv_v_stride_bytes,
                    );
                    let idx_raw_k_slice = BufSlice::at(
                        &self.state_arena.idx_raw_k,
                        full_slot * self.state_arena.idx_raw_k_stride_bytes,
                    );
                    let idx_block_k_slice = BufSlice::at(
                        &self.state_arena.idx_block_k,
                        full_slot * self.state_arena.idx_block_k_stride_bytes,
                    );

                    if s == 1 && tc.head_dim == 256 && tc.indexer_head_dim == 128 {
                        encode_qwen4_qsa_prep_all_decode(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.qkv_a),
                            self.t_slice(w.q_norm),
                            BufSlice::whole(&self.scratch.buf_4k_a),
                            BufSlice::whole(&self.scratch.buf_4k_b),
                            BufSlice::whole(&self.scratch.buf_512_a),
                            BufSlice::whole(&self.scratch.buf_512_b),
                            self.t_slice(w.k_norm),
                            kv_k_slice,
                            kv_v_slice,
                            BufSlice::whole(&self.scratch.idx_qk),
                            self.t_slice(w.indexer_q_ln),
                            BufSlice::whole(&self.scratch.idx_q),
                            idx_raw_k_slice,
                            tc.num_attention_heads as u32,
                            tc.num_key_value_heads as u32,
                            tc.head_dim as u32,
                            tc.indexer_n_heads as u32,
                            tc.indexer_head_dim as u32,
                            rotary_dim,
                            pos_start as u32,
                            rope_theta,
                            eps,
                            fold_one,
                        );
                    } else {
                        encode_qwen4_qsa_prep_q_gate(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.qkv_a),
                            self.t_slice(w.q_norm),
                            BufSlice::whole(&self.scratch.buf_4k_a), // q_out
                            BufSlice::whole(&self.scratch.buf_4k_b), // gate_out
                            tc.num_attention_heads as u32,
                            tc.head_dim as u32,
                            rotary_dim,
                            pos_start as u32,
                            rope_theta,
                            eps,
                            fold_one,
                            s as u32,
                        );
                        encode_qwen4_qsa_prep_kv_store(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.buf_512_a),
                            BufSlice::whole(&self.scratch.buf_512_b),
                            self.t_slice(w.k_norm),
                            kv_k_slice,
                            kv_v_slice,
                            tc.num_key_value_heads as u32,
                            tc.head_dim as u32,
                            rotary_dim,
                            pos_start as u32,
                            rope_theta,
                            eps,
                            fold_one,
                            s as u32,
                        );
                        // Always maintain raw_k & compressed block_k so transitioning past 2048 tokens is seamless!
                        encode_qwen4_qsa_indexer_prep(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.idx_qk),
                            self.t_slice(w.indexer_q_ln),
                            BufSlice::whole(&self.scratch.idx_q),
                            idx_raw_k_slice,
                            tc.indexer_n_heads as u32,
                            tc.indexer_head_dim as u32,
                            rotary_dim,
                            pos_start as u32,
                            rope_theta,
                            eps,
                            fold_one,
                            s as u32,
                        );
                    }
                    if num_new_blocks > 0 {
                        encode_qwen4_qsa_indexer_compress_blocks(
                            &self.ctx,
                            &enc,
                            idx_raw_k_slice,
                            self.t_slice(w.indexer_k_ln),
                            idx_block_k_slice,
                            prev_complete_blocks as u32,
                            num_new_blocks as u32,
                            compress_ratio as u32,
                            tc.indexer_head_dim as u32,
                            rotary_dim,
                            rope_theta,
                            eps,
                            fold_one,
                        );
                    }

                    if !use_sparse_qsa {
                        // Exact dense causal QSA (kv_len <= 2048 -> 100% identical to sparse QSA, zero sync!)
                        if s == 1 && tc.head_dim == 256 && tc.num_attention_heads % 4 == 0 {
                            let dense_splits = if kv_len_after >= 512 { 16u32 } else { 8u32 };
                            encode_qwen4_qsa_attention_dense_splitk_gqa4(
                                &self.ctx,
                                &enc,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                kv_k_slice,
                                kv_v_slice,
                                BufSlice::whole(&self.scratch.qsa_splitk_out),
                                BufSlice::whole(&self.scratch.qsa_splitk_ml),
                                tc.num_attention_heads as u32,
                                tc.num_key_value_heads as u32,
                                tc.head_dim as u32,
                                pos_start as u32,
                                dense_splits,
                            );
                            encode_qwen4_qsa_splitk_reduce(
                                &self.ctx,
                                &enc,
                                BufSlice::whole(&self.scratch.qsa_splitk_out),
                                BufSlice::whole(&self.scratch.qsa_splitk_ml),
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                BufSlice::whole(&self.scratch.buf_4k_c),
                                tc.num_attention_heads as u32,
                                tc.head_dim as u32,
                                dense_splits,
                            );
                        } else {
                            encode_qwen4_qsa_attention_dense(
                                &self.ctx,
                                &enc,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                kv_k_slice,
                                kv_v_slice,
                                BufSlice::whole(&self.scratch.buf_4k_c),
                                tc.num_attention_heads as u32,
                                tc.num_key_value_heads as u32,
                                tc.head_dim as u32,
                                pos_start as u32,
                                s as u32,
                            );
                        }
                    } else {
                        // Pure-GPU Sparse QSA (kv_len > 2048): zero CPU syncs!
                        // 1) Score all blocks on GPU -> 2) Radix Top-512 block selection on GPU -> 3) Split-K (B=1) or sparse gather attention!
                        let n_blocks = new_complete_blocks;
                        encode_qwen4_qsa_indexer_score_blocks(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.idx_q),
                            idx_block_k_slice,
                            BufSlice::whole(&self.scratch.idx_scores),
                            n_blocks as u32,
                            pos_start as u32,
                            compress_ratio as u32,
                            tc.indexer_n_heads as u32,
                            tc.indexer_head_dim as u32,
                            s as u32,
                        );
                        encode_qwen4_qsa_select_topk_blocks(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.idx_scores),
                            BufSlice::whole(&self.scratch.idx_selected_blocks),
                            n_blocks as u32,
                            pos_start as u32,
                            compress_ratio as u32,
                            block_topk as u32,
                            s as u32,
                        );
                        if s == 1 {
                            encode_qwen4_qsa_attention_sparse_splitk(
                                &self.ctx,
                                &enc,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                kv_k_slice,
                                kv_v_slice,
                                BufSlice::whole(&self.scratch.idx_selected_blocks),
                                BufSlice::whole(&self.scratch.qsa_splitk_out),
                                BufSlice::whole(&self.scratch.qsa_splitk_ml),
                                tc.num_attention_heads as u32,
                                tc.num_key_value_heads as u32,
                                tc.head_dim as u32,
                                pos_start as u32,
                                block_topk as u32,
                                compress_ratio as u32,
                                QSA_SPLITK_SPLITS,
                            );
                            encode_qwen4_qsa_splitk_reduce(
                                &self.ctx,
                                &enc,
                                BufSlice::whole(&self.scratch.qsa_splitk_out),
                                BufSlice::whole(&self.scratch.qsa_splitk_ml),
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                BufSlice::whole(&self.scratch.buf_4k_c),
                                tc.num_attention_heads as u32,
                                tc.head_dim as u32,
                                QSA_SPLITK_SPLITS,
                            );
                        } else {
                            encode_qwen4_qsa_attention_sparse(
                                &self.ctx,
                                &enc,
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                kv_k_slice,
                                kv_v_slice,
                                BufSlice::whole(&self.scratch.idx_selected_blocks),
                                BufSlice::whole(&self.scratch.buf_4k_c),
                                tc.num_attention_heads as u32,
                                tc.num_key_value_heads as u32,
                                tc.head_dim as u32,
                                pos_start as u32,
                                s as u32,
                                block_topk as u32,
                                compress_ratio as u32,
                            );
                        }
                    }

                    encode_qwen4_matmul_mlx(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.buf_4k_c),
                        self.mlx_weight(w.o_proj),
                        BufSlice::whole(&self.scratch.branch_out),
                        q_out_dim,
                        d,
                        s as u32,
                    );
                }
            }

            // 4d + 4e. Fused Attention Residual Inject + Pre-MoE Grouped RMSNorm + HC Down/Up Mix
            if d <= 2048 {
                if Self::can_use_f16_hc(&layer.mlp_hc, s as u32, d, hc_dim, lowrank) {
                    encode_qwen4_hc_inject_and_group_rms_norm_f16(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.hyper),
                        BufSlice::whole(&self.scratch.branch_out),
                        BufSlice::whole(&self.scratch.hc_inject),
                        self.t_slice(layer.mlp_hc.hc_norm),
                        BufSlice::whole(&self.scratch.hyper_norm),
                        d,
                        hc_count,
                        eps,
                        fold_one,
                        s as u32,
                    );
                } else {
                    encode_qwen4_hc_inject_and_group_rms_norm(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.hyper),
                        BufSlice::whole(&self.scratch.branch_out),
                        BufSlice::whole(&self.scratch.hc_inject),
                        self.t_slice(layer.mlp_hc.hc_norm),
                        BufSlice::whole(&self.scratch.hyper_norm),
                        d,
                        hc_count,
                        eps,
                        fold_one,
                        s as u32,
                    );
                }
                self.encode_hc_pre_from_normed(&enc, &layer.mlp_hc, true, s as u32, d, hc_count, lowrank);
            } else {
                encode_qwen4_hc_inject_residual(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.hyper),
                    BufSlice::whole(&self.scratch.branch_out),
                    BufSlice::whole(&self.scratch.hc_inject),
                    d,
                    hc_count,
                    s as u32,
                );
                self.encode_hc_pre(&enc, &layer.mlp_hc, true, s as u32, d, hc_count, lowrank, eps, fold_one);
            }

            // 4f. Sparse MoE (256 experts top-8) + Sigmoid-Gated Shared Expert
            let mlp = &layer.mlp;
            let num_experts = tc.num_experts as u32;
            let top_k = tc.num_experts_per_tok as u32;
            let moe_inter = tc.moe_intermediate_size as u32;
            let shared_inter = tc.shared_expert_intermediate_size as u32;

            let can_fuse_moe_and_shared = s <= MAX_SPEC_VERIFY
                && moe_inter == shared_inter
                && mlp.switch_gate.bits == 4
                && mlp.switch_up.bits == 4
                && mlp.switch_down.bits == 4
                && mlp.shared_gate_proj.bits == 4
                && mlp.shared_up_proj.bits == 4
                && mlp.shared_down_proj.bits == 4
                && mlp.shared_expert_gate.bits == 4
                && mlp.switch_gate.group_size == 64
                && mlp.shared_gate_proj.group_size == 64
                && (d % 64 == 0)
                && (moe_inter % 64 == 0);
            let can_fuse_router_topk_into_moe =
                s == 1 && can_fuse_moe_and_shared && num_experts <= 256 && top_k <= 16;

            match mlp.router_gate {
                RouterGateWeight::Bf16(w) => {
                    encode_qwen4_matmul_bf16(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        self.t_slice(w),
                        BufSlice::whole(&self.scratch.router_logits),
                        d,
                        num_experts,
                        s as u32,
                    );
                }
                RouterGateWeight::Mlx(w) => {
                    encode_qwen4_matmul_mlx(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        self.mlx_weight(w),
                        BufSlice::whole(&self.scratch.router_logits),
                        d,
                        num_experts,
                        s as u32,
                    );
                }
            }
            if !can_fuse_router_topk_into_moe {
                encode_qwen4_moe_topk_softmax(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.router_logits),
                    BufSlice::whole(&self.scratch.topk_ids),
                    BufSlice::whole(&self.scratch.topk_weights),
                    num_experts,
                    top_k,
                    s as u32,
                );
            }
            let can_grouped_prefill_moe = s > MAX_SPEC_VERIFY
                && mlp.switch_gate.bits == 4
                && mlp.switch_up.bits == 4
                && mlp.switch_down.bits == 4
                && (mlp.switch_gate.group_size == 64 || mlp.switch_gate.group_size == 32)
                && (d % 32 == 0)
                && (moe_inter % 32 == 0)
                && num_experts <= 256;
            // Note: 2-dispatch `can_fuse_moe_and_shared` outperformed 6-dispatch `can_dedup_spec_moe`
            // on B=4..6 by ~6 ms (160 fewer serial dispatch barriers!). Keep `can_dedup_spec_moe = false`.
            let can_dedup_spec_moe = false;
            if can_grouped_prefill_moe {
                // Grouped Switch-MoE Prefill: BM=64 for s>=1024 (halves weight loads!), BM=32 for s<1024!
                let total_items = (s as u32) * top_k;
                if s >= 1536 {
                    let max_tiles = total_items.min(num_experts + total_items / 64);
                    encode_qwen4_moe_build_expert_tiles_bm64(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.topk_ids),
                        BufSlice::whole(&self.scratch.moe_sorted_tok),
                        BufSlice::whole(&self.scratch.moe_sorted_slot),
                        BufSlice::whole(&self.scratch.moe_tile_meta),
                        BufSlice::whole(&self.scratch.moe_num_tiles),
                        num_experts,
                        top_k,
                        s as u32,
                    );
                    encode_qwen4_switch_moe_gate_up_silu_grouped_bm64_q4(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        BufSlice::whole(&self.scratch.moe_sorted_tok),
                        BufSlice::whole(&self.scratch.moe_sorted_slot),
                        BufSlice::whole(&self.scratch.moe_tile_meta),
                        BufSlice::whole(&self.scratch.moe_num_tiles),
                        self.mlx_weight(mlp.switch_gate),
                        self.mlx_weight(mlp.switch_up),
                        BufSlice::whole(&self.scratch.moe_inter),
                        d,
                        moe_inter,
                        top_k,
                        max_tiles,
                    );
                    encode_qwen4_switch_moe_down_grouped_bm64_q4(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.moe_inter),
                        BufSlice::whole(&self.scratch.topk_weights),
                        BufSlice::whole(&self.scratch.moe_sorted_tok),
                        BufSlice::whole(&self.scratch.moe_sorted_slot),
                        BufSlice::whole(&self.scratch.moe_tile_meta),
                        BufSlice::whole(&self.scratch.moe_num_tiles),
                        self.mlx_weight(mlp.switch_down),
                        BufSlice::whole(&self.scratch.moe_down_partials),
                        moe_inter,
                        d,
                        top_k,
                        max_tiles,
                    );
                } else {
                    let max_tiles = total_items.min(num_experts + total_items / 32);
                    encode_qwen4_moe_build_expert_tiles(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.topk_ids),
                        BufSlice::whole(&self.scratch.moe_sorted_tok),
                        BufSlice::whole(&self.scratch.moe_sorted_slot),
                        BufSlice::whole(&self.scratch.moe_tile_meta),
                        BufSlice::whole(&self.scratch.moe_num_tiles),
                        num_experts,
                        top_k,
                        s as u32,
                    );
                    encode_qwen4_switch_moe_gate_up_silu_grouped_q4(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        BufSlice::whole(&self.scratch.moe_sorted_tok),
                        BufSlice::whole(&self.scratch.moe_sorted_slot),
                        BufSlice::whole(&self.scratch.moe_tile_meta),
                        BufSlice::whole(&self.scratch.moe_num_tiles),
                        self.mlx_weight(mlp.switch_gate),
                        self.mlx_weight(mlp.switch_up),
                        BufSlice::whole(&self.scratch.moe_inter),
                        d,
                        moe_inter,
                        top_k,
                        max_tiles,
                    );
                    encode_qwen4_switch_moe_down_grouped_q4(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.moe_inter),
                        BufSlice::whole(&self.scratch.topk_weights),
                        BufSlice::whole(&self.scratch.moe_sorted_tok),
                        BufSlice::whole(&self.scratch.moe_sorted_slot),
                        BufSlice::whole(&self.scratch.moe_tile_meta),
                        BufSlice::whole(&self.scratch.moe_num_tiles),
                        self.mlx_weight(mlp.switch_down),
                        BufSlice::whole(&self.scratch.moe_down_partials),
                        moe_inter,
                        d,
                        top_k,
                        max_tiles,
                    );
                }
                // Fused Shared Expert Gate+Up+SiLU + Scalar Gate (1 dispatch instead of 4!)
                encode_qwen4_shared_gate_up_silu_mma64x32_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.x_mixed),
                    self.mlx_weight(mlp.shared_gate_proj),
                    self.mlx_weight(mlp.shared_up_proj),
                    self.mlx_weight(mlp.shared_expert_gate),
                    BufSlice::whole(&self.scratch.buf_512_a),
                    BufSlice::whole(&self.scratch.shared_gate),
                    d,
                    shared_inter,
                    s as u32,
                );
                encode_qwen4_matmul_mlx(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.buf_512_a),
                    self.mlx_weight(mlp.shared_down_proj),
                    BufSlice::whole(&self.scratch.shared_out),
                    shared_inter,
                    d,
                    s as u32,
                );
                encode_qwen4_moe_reduce_partials_and_shared(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.moe_down_partials),
                    BufSlice::whole(&self.scratch.shared_out),
                    BufSlice::whole(&self.scratch.shared_gate),
                    BufSlice::whole(&self.scratch.branch_out),
                    d,
                    top_k,
                    s as u32,
                );
            } else if can_dedup_spec_moe {
                // Deduplicated Weight-Sharing Switch-MoE + Shared Expert for B=2..=7 speculative verify!
                // Reads each unique Switch expert ONCE & Shared Expert ONCE across all s tokens!
                let total_items = (s as u32) * top_k;
                let max_tiles = total_items.min(num_experts);
                encode_qwen4_moe_build_expert_tiles(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.topk_ids),
                    BufSlice::whole(&self.scratch.moe_sorted_tok),
                    BufSlice::whole(&self.scratch.moe_sorted_slot),
                    BufSlice::whole(&self.scratch.moe_tile_meta),
                    BufSlice::whole(&self.scratch.moe_num_tiles),
                    num_experts,
                    top_k,
                    s as u32,
                );
                encode_qwen4_switch_moe_dedup_gate_up_silu_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.x_mixed),
                    BufSlice::whole(&self.scratch.moe_sorted_tok),
                    BufSlice::whole(&self.scratch.moe_sorted_slot),
                    BufSlice::whole(&self.scratch.moe_tile_meta),
                    BufSlice::whole(&self.scratch.moe_num_tiles),
                    self.mlx_weight(mlp.switch_gate),
                    self.mlx_weight(mlp.switch_up),
                    BufSlice::whole(&self.scratch.moe_inter),
                    d,
                    moe_inter,
                    top_k,
                    max_tiles,
                );
                encode_qwen4_switch_moe_dedup_down_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.moe_inter),
                    BufSlice::whole(&self.scratch.topk_weights),
                    BufSlice::whole(&self.scratch.moe_sorted_tok),
                    BufSlice::whole(&self.scratch.moe_sorted_slot),
                    BufSlice::whole(&self.scratch.moe_tile_meta),
                    BufSlice::whole(&self.scratch.moe_num_tiles),
                    self.mlx_weight(mlp.switch_down),
                    BufSlice::whole(&self.scratch.moe_down_partials),
                    moe_inter,
                    d,
                    top_k,
                    max_tiles,
                );
                encode_qwen4_shared_gate_up_silu_batch_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.x_mixed),
                    self.mlx_weight(mlp.shared_gate_proj),
                    self.mlx_weight(mlp.shared_up_proj),
                    self.mlx_weight(mlp.shared_expert_gate),
                    BufSlice::whole(&self.scratch.buf_512_a),
                    BufSlice::whole(&self.scratch.shared_gate),
                    d,
                    shared_inter,
                    s as u32,
                );
                encode_qwen4_matmul_mlx(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.buf_512_a),
                    self.mlx_weight(mlp.shared_down_proj),
                    BufSlice::whole(&self.scratch.shared_out),
                    shared_inter,
                    d,
                    s as u32,
                );
                encode_qwen4_moe_reduce_partials_and_shared_f32(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.moe_down_partials),
                    BufSlice::whole(&self.scratch.shared_out),
                    BufSlice::whole(&self.scratch.shared_gate),
                    BufSlice::whole(&self.scratch.branch_out),
                    d,
                    top_k,
                    s as u32,
                );
            } else if can_fuse_moe_and_shared {
                if can_fuse_router_topk_into_moe {
                    encode_qwen4_switch_and_shared_gate_up_silu_from_router_q4(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        BufSlice::whole(&self.scratch.router_logits),
                        self.mlx_weight(mlp.switch_gate),
                        self.mlx_weight(mlp.switch_up),
                        self.mlx_weight(mlp.shared_gate_proj),
                        self.mlx_weight(mlp.shared_up_proj),
                        self.mlx_weight(mlp.shared_expert_gate),
                        BufSlice::whole(&self.scratch.moe_inter),
                        BufSlice::whole(&self.scratch.buf_512_a),
                        BufSlice::whole(&self.scratch.shared_gate),
                        BufSlice::whole(&self.scratch.topk_ids),
                        BufSlice::whole(&self.scratch.topk_weights),
                        d,
                        moe_inter,
                        num_experts,
                        top_k,
                    );
                } else {
                    encode_qwen4_switch_and_shared_gate_up_silu_q4(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        BufSlice::whole(&self.scratch.topk_ids),
                        self.mlx_weight(mlp.switch_gate),
                        self.mlx_weight(mlp.switch_up),
                        self.mlx_weight(mlp.shared_gate_proj),
                        self.mlx_weight(mlp.shared_up_proj),
                        self.mlx_weight(mlp.shared_expert_gate),
                        BufSlice::whole(&self.scratch.moe_inter),
                        BufSlice::whole(&self.scratch.buf_512_a),
                        BufSlice::whole(&self.scratch.shared_gate),
                        d,
                        moe_inter,
                        top_k,
                        s as u32,
                    );
                }
                encode_qwen4_switch_and_shared_down_accum_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.moe_inter),
                    BufSlice::whole(&self.scratch.topk_ids),
                    BufSlice::whole(&self.scratch.topk_weights),
                    self.mlx_weight(mlp.switch_down),
                    BufSlice::whole(&self.scratch.buf_512_a),
                    BufSlice::whole(&self.scratch.shared_gate),
                    self.mlx_weight(mlp.shared_down_proj),
                    BufSlice::whole(&self.scratch.branch_out),
                    moe_inter,
                    d,
                    top_k,
                    s as u32,
                );
            } else {
                encode_qwen4_switch_moe_gate_up_silu_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.x_mixed),
                    BufSlice::whole(&self.scratch.topk_ids),
                    self.mlx_weight(mlp.switch_gate),
                    self.mlx_weight(mlp.switch_up),
                    BufSlice::whole(&self.scratch.moe_inter),
                    d,
                    moe_inter,
                    top_k,
                    s as u32,
                );
                encode_qwen4_switch_moe_down_accum_q4(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.moe_inter),
                    BufSlice::whole(&self.scratch.topk_ids),
                    BufSlice::whole(&self.scratch.topk_weights),
                    self.mlx_weight(mlp.switch_down),
                    BufSlice::whole(&self.scratch.branch_out),
                    moe_inter,
                    d,
                    top_k,
                    s as u32,
                );
                self.encode_shared_expert(&enc, mlp, d, shared_inter, s as u32);
            }

            // 4g. Inject MoE Branch into Hyper-Connections (fused with next layer's hc_norm when possible!)
            if d <= 2048 && l + 1 < num_layers && self.layers[l + 1].ple.is_none() {
                if Self::can_use_f16_hc(&self.layers[l + 1].attn_hc, s as u32, d, hc_dim, lowrank) {
                    encode_qwen4_hc_inject_and_group_rms_norm_f16(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.hyper),
                        BufSlice::whole(&self.scratch.branch_out),
                        BufSlice::whole(&self.scratch.hc_inject),
                        self.t_slice(self.layers[l + 1].attn_hc.hc_norm),
                        BufSlice::whole(&self.scratch.hyper_norm),
                        d,
                        hc_count,
                        eps,
                        fold_one,
                        s as u32,
                    );
                } else {
                    encode_qwen4_hc_inject_and_group_rms_norm(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.hyper),
                        BufSlice::whole(&self.scratch.branch_out),
                        BufSlice::whole(&self.scratch.hc_inject),
                        self.t_slice(self.layers[l + 1].attn_hc.hc_norm),
                        BufSlice::whole(&self.scratch.hyper_norm),
                        d,
                        hc_count,
                        eps,
                        fold_one,
                        s as u32,
                    );
                }
                hyper_norm_ready = true;
            } else if d <= 2048
                && l + 1 == num_layers
                && ((s == 1 && logits_mode == LogitsMode::LastTokenOnly)
                    || logits_mode == LogitsMode::All)
            {
                if Self::can_use_f16_hc(&self.final_hc, s as u32, d, hc_dim, lowrank) {
                    encode_qwen4_hc_inject_and_group_rms_norm_f16(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.hyper),
                        BufSlice::whole(&self.scratch.branch_out),
                        BufSlice::whole(&self.scratch.hc_inject),
                        self.t_slice(self.final_hc.hc_norm),
                        BufSlice::whole(&self.scratch.hyper_norm),
                        d,
                        hc_count,
                        eps,
                        fold_one,
                        s as u32,
                    );
                } else {
                    encode_qwen4_hc_inject_and_group_rms_norm(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.hyper),
                        BufSlice::whole(&self.scratch.branch_out),
                        BufSlice::whole(&self.scratch.hc_inject),
                        self.t_slice(self.final_hc.hc_norm),
                        BufSlice::whole(&self.scratch.hyper_norm),
                        d,
                        hc_count,
                        eps,
                        fold_one,
                        s as u32,
                    );
                }
                hyper_norm_ready = true;
            } else {
                encode_qwen4_hc_inject_residual(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.hyper),
                    BufSlice::whole(&self.scratch.branch_out),
                    BufSlice::whole(&self.scratch.hc_inject),
                    d,
                    hc_count,
                    s as u32,
                );
            }

            // 2-CB Pipelined Execution for B=1..=8 decode/verify: commit Layers 0..7 early so GPU starts
            // immediately (~0.2 ms) while CPU encodes Layers 8..39 + LM Head in parallel!
            if s <= MAX_SPEC_VERIFY && l == 7 && num_layers > 12 {
                enc.endEncoding();
                cb.commit();
                cb = self.ctx.new_command_buffer();
                enc = cb.computeCommandEncoder().context("computeCommandEncoder")?;
            }
        }

        // 5. Final Hyper-Connection Mixer (`use_combine = false`) + LM Head
        let vocab = tc.vocab_size;
        let out_logits = match logits_mode {
            LogitsMode::None => {
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                Vec::new()
            }
            LogitsMode::LastTokenOnly => {
                if hyper_norm_ready && s == 1 {
                    self.encode_hc_pre_from_normed(&enc, &self.final_hc, false, 1, d, hc_count, lowrank);
                } else {
                    // Only mix & project the LAST token `s - 1`!
                    let last_hyper_off = (s - 1) * (hc_dim as usize) * 4;
                    self.encode_hc_pre_at(
                        &enc,
                        &self.final_hc,
                        BufSlice::at(&self.scratch.hyper, last_hyper_off),
                        false,
                        1,
                        d,
                        hc_count,
                        lowrank,
                        eps,
                        fold_one,
                    );
                }
                encode_qwen4_matmul_mlx(
                    &self.ctx,
                    &enc,
                    BufSlice::whole(&self.scratch.x_mixed),
                    self.mlx_weight(self.lm_head),
                    BufSlice::whole(&self.scratch.logits),
                    d,
                    vocab as u32,
                    1,
                );
                if gpu_argmax {
                    encode_qwen4_argmax_f32(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.logits),
                        BufSlice::whole(&self.scratch.argmax_part_val),
                        BufSlice::whole(&self.scratch.argmax_part_id),
                        BufSlice::whole(&self.scratch.argmax_part_nan),
                        BufSlice::whole(&self.scratch.argmax_out),
                        vocab as u32,
                    );
                }
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                if copy_logits_vec {
                    self.scratch.logits.as_slice::<f32>()[..vocab].to_vec()
                } else {
                    Vec::new()
                }
            }
            LogitsMode::All => {
                if hyper_norm_ready {
                    self.encode_hc_pre_from_normed(&enc, &self.final_hc, false, s as u32, d, hc_count, lowrank);
                } else {
                    self.encode_hc_pre(
                        &enc,
                        &self.final_hc,
                        false,
                        s as u32,
                        d,
                        hc_count,
                        lowrank,
                        eps,
                        fold_one,
                    );
                }
                if s <= MAX_SPEC_VERIFY {
                    // Single-dispatch batched LM Head (reads 286 MB weights ONCE for all s tokens!)
                    encode_qwen4_matmul_mlx(
                        &self.ctx,
                        &enc,
                        BufSlice::whole(&self.scratch.x_mixed),
                        self.mlx_weight(self.lm_head),
                        BufSlice::whole(&self.scratch.logits),
                        d,
                        vocab as u32,
                        s as u32,
                    );
                    if gpu_argmax {
                        encode_qwen4_argmax_batch_f32(
                            &self.ctx,
                            &enc,
                            BufSlice::whole(&self.scratch.logits),
                            BufSlice::whole(&self.scratch.argmax_part_val),
                            BufSlice::whole(&self.scratch.argmax_part_id),
                            BufSlice::whole(&self.scratch.argmax_part_nan),
                            BufSlice::whole(&self.scratch.argmax_out),
                            vocab as u32,
                            s as u32,
                        );
                    }
                    enc.endEncoding();
                    cb.commit();
                    cb.waitUntilCompleted();
                    if copy_logits_vec {
                        self.scratch.logits.as_slice::<f32>()[..s * vocab].to_vec()
                    } else {
                        Vec::new()
                    }
                } else {
                    let mut all_logits = Vec::with_capacity(s * vocab);
                    for t in 0..s {
                        let x_off = t * (d as usize) * 4;
                        encode_qwen4_matmul_mlx(
                            &self.ctx,
                            &enc,
                            BufSlice::at(&self.scratch.x_mixed, x_off),
                            self.mlx_weight(self.lm_head),
                            BufSlice::whole(&self.scratch.logits),
                            d,
                            vocab as u32,
                            1,
                        );
                        enc.endEncoding();
                        cb.commit();
                        cb.waitUntilCompleted();
                        all_logits.extend_from_slice(&self.scratch.logits.as_slice::<f32>()[..vocab]);
                        if t + 1 < s {
                            cb = self.ctx.new_command_buffer();
                            enc = cb.computeCommandEncoder().context("computeCommandEncoder")?;
                        }
                    }
                    all_logits
                }
            }
        };

        self.state_arena.seq_pos = kv_len_after;

        // 6. Keep optional Qwen4 Neural MTP KV cache & pending target-hidden frontier lockstep-synced!
        if self.mtp.is_some() {
            let hc_elems = hc_dim as usize;
            if pos_start == 0 {
                if let Some(mtp) = self.mtp.as_mut() {
                    mtp.reset();
                }
            }
            if !save_spec_rollback && s >= 2 {
                // Prefill chunk: flush any prior pending frontier + ingest `(chunk[1..s], hyper[0..s-1])` in <=128-tok batches!
                let can_continue = self
                    .mtp
                    .as_ref()
                    .map(|mtp| {
                        pos_start == 0
                            || (mtp.pending_hiddens_len >= 1
                                && mtp.synced_pos + mtp.pending_hiddens_len == pos_start)
                    })
                    .unwrap_or(false);
                if can_continue {
                    // First flush any existing pending hiddens using `chunk[0]` as the look-ahead token
                    let flush_prev = self.mtp.as_ref().and_then(|mtp| {
                        if mtp.pending_hiddens_len >= 1 {
                            let mut toks = mtp.pending_tokens.clone();
                            toks.push(chunk[0]);
                            Some((mtp.synced_pos, toks))
                        } else {
                            None
                        }
                    });
                    if let Some((sp, toks)) = flush_prev {
                        let n_fl = toks.len();
                        self.mtp_forward_raw(&toks, true, None, sp, false, false)?;
                        if let Some(mtp) = self.mtp.as_mut() {
                            mtp.synced_pos = sp + n_fl;
                            mtp.pending_hiddens_len = 0;
                            mtp.pending_tokens.clear();
                        }
                    }
                    // Now ingest `chunk[1..s]` paired with `self.scratch.hyper[0..s-1]` in `MAX_MTP_CHUNK` chunks
                    let n_pairs = s - 1;
                    let mut off = 0usize;
                    while off < n_pairs {
                        let len = (n_pairs - off).min(MAX_MTP_CHUNK);
                        let h_byte_off = off * hc_elems * 4;
                        self.mtp_forward_raw(
                            &chunk[1 + off..1 + off + len],
                            false,
                            Some(h_byte_off),
                            pos_start + off,
                            false,
                            false,
                        )?;
                        off += len;
                    }
                    // Save final row `hyper[s - 1]` as the new 1-row pending frontier at `pos_start + s - 1`
                    if let Some(mtp) = self.mtp.as_mut() {
                        let src =
                            &self.scratch.hyper.as_slice::<f32>()[(s - 1) * hc_elems..s * hc_elems];
                        mtp.pending_hiddens.as_mut_slice::<f32>()[..hc_elems].copy_from_slice(src);
                        mtp.synced_pos = pos_start + s - 1;
                        mtp.pending_hiddens_len = 1;
                        mtp.pending_tokens.clear();
                    }
                } else if let Some(mtp) = self.mtp.as_mut() {
                    mtp.reset();
                }
            } else {
                // Small decode (`s == 1`) or speculative verify (`save_spec_rollback`, `s in 2..=8`):
                // append `s` target `multi_hidden` rows into `mtp.pending_hiddens` (<0.01 ms UMA memcpy!).
                let need_flush = self.mtp.as_ref().and_then(|mtp| {
                    let aligned =
                        (pos_start == 0 && mtp.synced_pos == 0 && mtp.pending_hiddens_len == 0)
                            || (mtp.synced_pos + mtp.pending_hiddens_len == pos_start);
                    if !aligned {
                        None
                    } else if mtp.pending_hiddens_len + s > MAX_MTP_PENDING
                        && mtp.pending_hiddens_len >= 1
                    {
                        let mut toks = mtp.pending_tokens.clone();
                        toks.push(chunk[0]);
                        Some((true, mtp.synced_pos, toks))
                    } else {
                        Some((false, 0, Vec::new()))
                    }
                });
                match need_flush {
                    None => {
                        if let Some(mtp) = self.mtp.as_mut() {
                            mtp.reset();
                        }
                    }
                    Some((do_flush, sp, toks)) => {
                        if do_flush {
                            let n_fl = toks.len();
                            self.mtp_forward_raw(&toks, true, None, sp, false, false)?;
                            if let Some(mtp) = self.mtp.as_mut() {
                                mtp.synced_pos = sp + n_fl;
                                mtp.pending_hiddens_len = 0;
                                mtp.pending_tokens.clear();
                            }
                        }
                        if let Some(mtp) = self.mtp.as_mut() {
                            let prev_len = mtp.pending_hiddens_len;
                            if prev_len > 0 {
                                mtp.pending_tokens.push(chunk[0]);
                            }
                            if s > 1 {
                                mtp.pending_tokens.extend_from_slice(&chunk[1..s]);
                            }
                            let dst_start = prev_len * hc_elems;
                            let src = &self.scratch.hyper.as_slice::<f32>()[..s * hc_elems];
                            mtp.pending_hiddens.as_mut_slice::<f32>()
                                [dst_start..dst_start + s * hc_elems]
                                .copy_from_slice(src);
                            mtp.pending_hiddens_len = prev_len + s;
                        }
                    }
                }
            }
        }

        Ok(out_logits)
    }

    /// Stage-by-stage GPU profiler for 1 decode token (`B=1`) at current `state_arena.seq_pos`.
    /// Note: commits each stage separately solely for exact per-stage attribution; compare against
    /// unprofiled `forward(&[tok], LastTokenOnly)` to also measure command-buffer/dispatch overhead!
    pub fn profile_decode_stages(&mut self, tok: u32) -> Result<Qwen4StageProfile> {
        use std::time::Instant;
        let saved = self.state_arena.capture_checkpoint();
        let pos_start = self.state_arena.seq_pos;
        let tc = self.files.config.text_config.clone();
        let d = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let hc_dim = (tc.hc_count * tc.hidden_size) as u32;
        let lowrank = tc.hc_lowrank as u32;
        let eps = tc.rms_norm_eps;
        let fold_one = self.files.norms_need_fold_one;
        let rope_theta = tc.effective_rope_theta();
        let rotary_dim = tc.rotary_dim() as u32;
        let gate_is_sigmoid = tc.output_gate_type == "sigmoid";
        let kv_len_after = pos_start + 1;
        let use_sparse_qsa = kv_len_after > tc.indexer_budget;
        let compress_ratio = tc.indexer_compress_ratio;
        let block_topk = tc.indexer_budget / compress_ratio;
        let prev_complete = pos_start / compress_ratio;
        let new_complete = kv_len_after / compress_ratio;
        let num_new_blocks = new_complete.saturating_sub(prev_complete);

        let mut prof = Qwen4StageProfile {
            seq_pos: pos_start,
            ..Default::default()
        };

        macro_rules! timed_gpu {
            ($acc:expr, $body:expr) => {{
                let cb = self.ctx.new_command_buffer();
                let enc = cb.computeCommandEncoder().context("enc")?;
                $body(&enc);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                let gpu_s = cb.GPUEndTime() - cb.GPUStartTime();
                $acc += gpu_s * 1000.0;
            }};
        }

        // Measure true end-to-end single-CB wall time first (warm 3-run median)
        let _ = self.forward(&[tok], LogitsMode::LastTokenOnly)?;
        self.state_arena.restore_checkpoint(&saved);
        let t_e2e = Instant::now();
        let _ = self.forward(&[tok], LogitsMode::LastTokenOnly)?;
        prof.total_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
        self.state_arena.restore_checkpoint(&saved);

        let t_no_logits = Instant::now();
        let _ = self.forward(&[tok], LogitsMode::None)?;
        let no_logits_ms = t_no_logits.elapsed().as_secs_f64() * 1000.0;
        self.state_arena.restore_checkpoint(&saved);

        let t_gpu_am = Instant::now();
        let _ = self.forward_decode_argmax_gpu(tok)?;
        let gpu_am_ms = t_gpu_am.elapsed().as_secs_f64() * 1000.0;
        self.state_arena.restore_checkpoint(&saved);

        // Fine-grained single-CB per-kernel family profiler (all real layer weights back-to-back in 1 CB!)
        macro_rules! single_cb_gpu {
            ($body:expr) => {{
                let t_enc = Instant::now();
                let cb = self.ctx.new_command_buffer();
                let enc = cb.computeCommandEncoder().context("enc")?;
                $body(&enc);
                enc.endEncoding();
                let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
                let t_wait = Instant::now();
                cb.commit();
                cb.waitUntilCompleted();
                let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1000.0;
                let wall_ms = t_wait.elapsed().as_secs_f64() * 1000.0;
                (gpu_ms, enc_ms, wall_ms)
            }};
        }
        let (hc_norm_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for layer in &self.layers {
                encode_qwen4_hc_inject_and_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.attn_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, 1);
                encode_qwen4_hc_inject_and_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.mlp_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, 1);
            }
        });
        let (hc_down_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for layer in &self.layers {
                encode_qwen4_hc_down_act_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.attn_hc.down), BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hc_inject), hc_dim, lowrank, hc_count, layer.attn_hc.block_inject.is_none(), 1);
                encode_qwen4_hc_down_act_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.mlp_hc.down), BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hc_inject), hc_dim, lowrank, hc_count, layer.mlp_hc.block_inject.is_none(), 1);
            }
            encode_qwen4_hc_down_act_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(self.final_hc.down), BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hc_inject), hc_dim, lowrank, hc_count, false, 1);
        });
        let (hc_up_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for layer in &self.layers {
                encode_qwen4_hc_up_mix_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.attn_hc.up), BufSlice::whole(&self.scratch.x_mixed), d, hc_count, lowrank, 1);
                encode_qwen4_hc_up_mix_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.mlp_hc.up), BufSlice::whole(&self.scratch.x_mixed), d, hc_count, lowrank, 1);
            }
            encode_qwen4_hc_up_mix_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(self.final_hc.up), BufSlice::whole(&self.scratch.x_mixed), d, hc_count, lowrank, 1);
        });
        let (dn_fused4_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            let conv_dim = (2 * tc.linear_num_key_heads * tc.linear_key_head_dim + tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
            let value_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
            let nv = tc.linear_num_value_heads as u32;
            for layer in &self.layers {
                if let AttnBranchWeights::Linear { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx_q4_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_qkv), BufSlice::whole(&self.scratch.qkv_a), conv_dim, self.mlx_weight(w.in_proj_z), BufSlice::whole(&self.scratch.buf_4k_a), value_dim, self.mlx_weight(w.in_proj_a), BufSlice::whole(&self.scratch.dn_a), nv, self.mlx_weight(w.in_proj_b), BufSlice::whole(&self.scratch.dn_b), nv, d, 1);
                }
            }
        });
        let (dn_out_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            let value_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
            for layer in &self.layers {
                if let AttnBranchWeights::Linear { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_b), self.mlx_weight(w.out_proj), BufSlice::whole(&self.scratch.branch_out), value_dim, d, 1);
                }
            }
        });
        let (qsa_fused4_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            let q_gate_dim = (tc.num_attention_heads * tc.head_dim * 2) as u32;
            let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u32;
            let idx_qk_dim = ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as u32;
            for layer in &self.layers {
                if let AttnBranchWeights::Full { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx_q4_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.q_proj), BufSlice::whole(&self.scratch.qkv_a), q_gate_dim, self.mlx_weight(w.k_proj), BufSlice::whole(&self.scratch.buf_512_a), kv_dim, self.mlx_weight(w.v_proj), BufSlice::whole(&self.scratch.buf_512_b), kv_dim, self.mlx_weight(w.indexer_qk_proj), BufSlice::whole(&self.scratch.idx_qk), idx_qk_dim, d, 1);
                }
            }
        });
        let (qsa_oproj_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            let q_out_dim = (tc.num_attention_heads * tc.head_dim) as u32;
            for layer in &self.layers {
                if let AttnBranchWeights::Full { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_c), self.mlx_weight(w.o_proj), BufSlice::whole(&self.scratch.branch_out), q_out_dim, d, 1);
                }
            }
        });
        let (rtr_gemv_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for layer in &self.layers {
                if let RouterGateWeight::Bf16(w) = layer.mlp.router_gate {
                    encode_qwen4_matmul_bf16(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.t_slice(w), BufSlice::whole(&self.scratch.router_logits), d, tc.num_experts as u32, 1);
                }
            }
        });
        let (rtr_topk_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for _ in &self.layers {
                encode_qwen4_moe_topk_softmax(&self.ctx, enc, BufSlice::whole(&self.scratch.router_logits), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), tc.num_experts as u32, tc.num_experts_per_tok as u32, 1);
            }
        });
        let (moe_gu_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for layer in &self.layers {
                let mlp = &layer.mlp;
                encode_qwen4_switch_and_shared_gate_up_silu_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), BufSlice::whole(&self.scratch.topk_ids), self.mlx_weight(mlp.switch_gate), self.mlx_weight(mlp.switch_up), self.mlx_weight(mlp.shared_gate_proj), self.mlx_weight(mlp.shared_up_proj), self.mlx_weight(mlp.shared_expert_gate), BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), d, tc.moe_intermediate_size as u32, tc.num_experts_per_tok as u32, 1);
            }
        });
        let (moe_dn_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            for layer in &self.layers {
                let mlp = &layer.mlp;
                encode_qwen4_switch_and_shared_down_accum_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), self.mlx_weight(mlp.switch_down), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), self.mlx_weight(mlp.shared_down_proj), BufSlice::whole(&self.scratch.branch_out), tc.moe_intermediate_size as u32, d, tc.num_experts_per_tok as u32, 1);
            }
        });
        let (lm_1x_ms, _, _) = single_cb_gpu!(|enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(self.lm_head), BufSlice::whole(&self.scratch.logits), d, tc.vocab_size as u32, 1);
        });
        println!(
            "  [X-RAY 1-CB] E2E={:.2} ms | GpuArgmax={:.2} ms ({:.1} tok/s) | NoLogits={:.2} ms | hc_norm={:.2} hc_down={:.2} ({:.0} GB/s) hc_up={:.2} ({:.0} GB/s)",
            prof.total_ms, gpu_am_ms, 1000.0 / gpu_am_ms.max(0.01), no_logits_ms,
            hc_norm_ms, hc_down_ms, 97.0 / hc_down_ms.max(0.01), hc_up_ms, 96.0 / hc_up_ms.max(0.01)
        );
        println!(
            "  [X-RAY 1-CB] dn_f4(30x)={:.2} ({:.0} GB/s) dn_out(30x)={:.2} ({:.0} GB/s) | qsa_f4(10x)={:.2} ({:.0} GB/s) qsa_o(10x)={:.2} ({:.0} GB/s)",
            dn_fused4_ms, 424.0 / dn_fused4_ms.max(0.01), dn_out_ms, 142.0 / dn_out_ms.max(0.01),
            qsa_fused4_ms, 113.0 / qsa_fused4_ms.max(0.01), qsa_oproj_ms, 47.0 / qsa_oproj_ms.max(0.01)
        );
        println!(
            "  [X-RAY 1-CB] rtr_gemv(40x)={:.2} ({:.0} GB/s) rtr_topk(40x)={:.2} | moe_gu(40x)={:.2} ({:.0} GB/s) moe_dn(40x)={:.2} ({:.0} GB/s) | lm(1x)={:.2} ({:.0} GB/s)",
            rtr_gemv_ms, 42.0 / rtr_gemv_ms.max(0.01), rtr_topk_ms,
            moe_gu_ms, 425.0 / moe_gu_ms.max(0.01), moe_dn_ms, 212.0 / moe_dn_ms.max(0.01),
            lm_1x_ms, 286.0 / lm_1x_ms.max(0.01)
        );
        self.state_arena.restore_checkpoint(&saved);

        // Now measure per-stage breakdown
        self.scratch.token_ids.as_mut_slice::<u32>()[0] = tok;
        let t_ple_cpu = Instant::now();
        if !self.files.ple_tables.is_empty() {
            let ple_out = &mut self.scratch.ple_emb.as_mut_slice::<f32>()[..tc.ple_embed_dim];
            self.files.lookup_ple_embeddings(0, &[tok], &mut self.state_arena.ple_prev_tokens, ple_out)?;
        }
        prof.embed_ple_ms += t_ple_cpu.elapsed().as_secs_f64() * 1000.0;

        timed_gpu!(prof.embed_ple_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            encode_qwen4_embed_hc(&self.ctx, enc, BufSlice::whole(&self.scratch.token_ids), self.mlx_weight(self.embed), BufSlice::whole(&self.scratch.hyper), d, hc_count, 1);
        });

        for l in 0..self.layers.len() {
            let layer = &self.layers[l];
            if let Some(ple) = &layer.ple {
                timed_gpu!(prof.embed_ple_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_emb), self.mlx_weight(ple.key_proj), BufSlice::whole(&self.scratch.hc_up), tc.ple_embed_dim as u32, hc_dim, 1);
                    encode_qwen4_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_up), self.t_slice(ple.norm_key), BufSlice::whole(&self.scratch.ple_buf_a), d, hc_count, eps, fold_one, 1);
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_emb), self.mlx_weight(ple.value_proj), BufSlice::whole(&self.scratch.ple_val), tc.ple_embed_dim as u32, d, 1);
                    encode_qwen4_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), self.t_slice(ple.norm_query), BufSlice::whole(&self.scratch.ple_buf_b), d, hc_count, eps, fold_one, 1);
                    encode_qwen4_ple_gate(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_buf_a), BufSlice::whole(&self.scratch.ple_buf_b), BufSlice::whole(&self.scratch.ple_val), BufSlice::whole(&self.scratch.hc_up), d, hc_count, 1);
                    encode_qwen4_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_up), self.t_slice(ple.norm_conv), BufSlice::whole(&self.scratch.ple_buf_b), d, hc_count, eps, fold_one, 1);
                    encode_qwen4_dilated_conv1d_silu(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_buf_b), BufSlice::whole(&self.state_arena.ple_conv_state), self.t_slice(ple.conv1d_w), BufSlice::whole(&self.scratch.hc_up), BufSlice::whole(&self.scratch.hyper), hc_dim, tc.ple_conv_kernel_size as u32, tc.ngram_size as u32, 1, true);
                    encode_qwen4_update_conv_state(&self.ctx, enc, BufSlice::whole(&self.state_arena.ple_conv_state), BufSlice::whole(&self.scratch.ple_buf_b), hc_dim, ((tc.ple_conv_kernel_size - 1) * tc.ngram_size) as u32, 1);
                });
            }

            timed_gpu!(prof.hc_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                self.encode_hc_pre(enc, &layer.attn_hc, true, 1, d, hc_count, lowrank, eps, fold_one);
            });

            match &layer.attn {
                AttnBranchWeights::Linear { linear_slot, w } => {
                    let conv_dim = (2 * tc.linear_num_key_heads * tc.linear_key_head_dim + tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
                    let value_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
                    let nv = tc.linear_num_value_heads as u32;
                    timed_gpu!(prof.deltanet_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_matmul_mlx_q4_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_qkv), BufSlice::whole(&self.scratch.qkv_a), conv_dim, self.mlx_weight(w.in_proj_z), BufSlice::whole(&self.scratch.buf_4k_a), value_dim, self.mlx_weight(w.in_proj_a), BufSlice::whole(&self.scratch.dn_a), nv, self.mlx_weight(w.in_proj_b), BufSlice::whole(&self.scratch.dn_b), nv, d, 1);
                    });
                    let conv_state_slice = BufSlice::at(&self.state_arena.deltanet_conv_states, linear_slot * self.state_arena.deltanet_conv_stride_bytes);
                    let dn_state_slice = BufSlice::at(&self.state_arena.deltanet_states, linear_slot * self.state_arena.deltanet_state_stride_bytes);
                    timed_gpu!(prof.deltanet_core_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_deltanet_conv1d_step(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_a), conv_state_slice, self.t_slice(w.conv1d_w), BufSlice::whole(&self.scratch.qkv_b), conv_dim);
                        encode_qwen4_deltanet_recurrence_decode(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_b), BufSlice::whole(&self.scratch.dn_a), BufSlice::whole(&self.scratch.dn_b), BufSlice::whole(&self.scratch.buf_4k_a), self.t_slice(w.a_log), self.t_slice(w.dt_bias), self.t_slice(w.norm_w), dn_state_slice, BufSlice::whole(&self.scratch.buf_4k_b), tc.linear_num_key_heads as u32, nv, tc.linear_key_head_dim as u32, eps, gate_is_sigmoid, 1);
                    });
                    timed_gpu!(prof.deltanet_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_b), self.mlx_weight(w.out_proj), BufSlice::whole(&self.scratch.branch_out), value_dim, d, 1);
                    });
                }
                AttnBranchWeights::Full { full_slot, w } => {
                    let q_gate_dim = (tc.num_attention_heads * tc.head_dim * 2) as u32;
                    let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u32;
                    let q_out_dim = (tc.num_attention_heads * tc.head_dim) as u32;
                    let idx_qk_dim = ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as u32;
                    timed_gpu!(prof.qsa_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_matmul_mlx_q4_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.q_proj), BufSlice::whole(&self.scratch.qkv_a), q_gate_dim, self.mlx_weight(w.k_proj), BufSlice::whole(&self.scratch.buf_512_a), kv_dim, self.mlx_weight(w.v_proj), BufSlice::whole(&self.scratch.buf_512_b), kv_dim, self.mlx_weight(w.indexer_qk_proj), BufSlice::whole(&self.scratch.idx_qk), idx_qk_dim, d, 1);
                    });
                    let kv_k_slice = BufSlice::at(&self.state_arena.kv_k, full_slot * self.state_arena.kv_k_stride_bytes);
                    let kv_v_slice = BufSlice::at(&self.state_arena.kv_v, full_slot * self.state_arena.kv_v_stride_bytes);
                    let idx_raw_k_slice = BufSlice::at(&self.state_arena.idx_raw_k, full_slot * self.state_arena.idx_raw_k_stride_bytes);
                    let idx_block_k_slice = BufSlice::at(&self.state_arena.idx_block_k, full_slot * self.state_arena.idx_block_k_stride_bytes);
                    timed_gpu!(prof.qsa_core_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_qsa_prep_all_decode(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_a), self.t_slice(w.q_norm), BufSlice::whole(&self.scratch.buf_4k_a), BufSlice::whole(&self.scratch.buf_4k_b), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.buf_512_b), self.t_slice(w.k_norm), kv_k_slice, kv_v_slice, BufSlice::whole(&self.scratch.idx_qk), self.t_slice(w.indexer_q_ln), BufSlice::whole(&self.scratch.idx_q), idx_raw_k_slice, tc.num_attention_heads as u32, tc.num_key_value_heads as u32, tc.head_dim as u32, tc.indexer_n_heads as u32, tc.indexer_head_dim as u32, rotary_dim, pos_start as u32, rope_theta, eps, fold_one);
                        if num_new_blocks > 0 {
                            encode_qwen4_qsa_indexer_compress_blocks(&self.ctx, enc, idx_raw_k_slice, self.t_slice(w.indexer_k_ln), idx_block_k_slice, prev_complete as u32, num_new_blocks as u32, compress_ratio as u32, tc.indexer_head_dim as u32, rotary_dim, rope_theta, eps, fold_one);
                        }
                        if !use_sparse_qsa {
                            let dense_splits = if kv_len_after >= 512 { 16u32 } else { 8u32 };
                            encode_qwen4_qsa_attention_dense_splitk_gqa4(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_a), kv_k_slice, kv_v_slice, BufSlice::whole(&self.scratch.qsa_splitk_out), BufSlice::whole(&self.scratch.qsa_splitk_ml), tc.num_attention_heads as u32, tc.num_key_value_heads as u32, tc.head_dim as u32, pos_start as u32, dense_splits);
                            encode_qwen4_qsa_splitk_reduce(&self.ctx, enc, BufSlice::whole(&self.scratch.qsa_splitk_out), BufSlice::whole(&self.scratch.qsa_splitk_ml), BufSlice::whole(&self.scratch.buf_4k_b), BufSlice::whole(&self.scratch.buf_4k_c), tc.num_attention_heads as u32, tc.head_dim as u32, dense_splits);
                        } else {
                            encode_qwen4_qsa_indexer_score_blocks(&self.ctx, enc, BufSlice::whole(&self.scratch.idx_q), idx_block_k_slice, BufSlice::whole(&self.scratch.idx_scores), new_complete as u32, pos_start as u32, compress_ratio as u32, tc.indexer_n_heads as u32, tc.indexer_head_dim as u32, 1);
                            encode_qwen4_qsa_select_topk_blocks(&self.ctx, enc, BufSlice::whole(&self.scratch.idx_scores), BufSlice::whole(&self.scratch.idx_selected_blocks), new_complete as u32, pos_start as u32, compress_ratio as u32, block_topk as u32, 1);
                            encode_qwen4_qsa_attention_sparse_splitk(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_a), kv_k_slice, kv_v_slice, BufSlice::whole(&self.scratch.idx_selected_blocks), BufSlice::whole(&self.scratch.qsa_splitk_out), BufSlice::whole(&self.scratch.qsa_splitk_ml), tc.num_attention_heads as u32, tc.num_key_value_heads as u32, tc.head_dim as u32, pos_start as u32, block_topk as u32, compress_ratio as u32, QSA_SPLITK_SPLITS);
                            encode_qwen4_qsa_splitk_reduce(&self.ctx, enc, BufSlice::whole(&self.scratch.qsa_splitk_out), BufSlice::whole(&self.scratch.qsa_splitk_ml), BufSlice::whole(&self.scratch.buf_4k_b), BufSlice::whole(&self.scratch.buf_4k_c), tc.num_attention_heads as u32, tc.head_dim as u32, QSA_SPLITK_SPLITS);
                        }
                    });
                    timed_gpu!(prof.qsa_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_c), self.mlx_weight(w.o_proj), BufSlice::whole(&self.scratch.branch_out), q_out_dim, d, 1);
                    });
                }
            }

            timed_gpu!(prof.hc_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                encode_qwen4_hc_inject_and_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.mlp_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, 1);
                self.encode_hc_pre_from_normed(enc, &layer.mlp_hc, true, 1, d, hc_count, lowrank);
            });

            let mlp = &layer.mlp;
            timed_gpu!(prof.moe_router_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                match mlp.router_gate {
                    RouterGateWeight::Bf16(w) => {
                        encode_qwen4_matmul_bf16(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.t_slice(w), BufSlice::whole(&self.scratch.router_logits), d, tc.num_experts as u32, 1);
                    }
                    RouterGateWeight::Mlx(w) => {
                        encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w), BufSlice::whole(&self.scratch.router_logits), d, tc.num_experts as u32, 1);
                    }
                }
                encode_qwen4_moe_topk_softmax(&self.ctx, enc, BufSlice::whole(&self.scratch.router_logits), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), tc.num_experts as u32, tc.num_experts_per_tok as u32, 1);
            });
            let can_fuse_moe_and_shared = tc.moe_intermediate_size == tc.shared_expert_intermediate_size
                && mlp.switch_gate.bits == 4
                && mlp.switch_up.bits == 4
                && mlp.switch_down.bits == 4
                && mlp.shared_gate_proj.bits == 4
                && mlp.shared_up_proj.bits == 4
                && mlp.shared_down_proj.bits == 4
                && mlp.shared_expert_gate.bits == 4
                && mlp.switch_gate.group_size == 64
                && mlp.shared_gate_proj.group_size == 64
                && (d % 64 == 0)
                && (tc.moe_intermediate_size % 64 == 0);
            if can_fuse_moe_and_shared {
                timed_gpu!(prof.moe_switch_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                    encode_qwen4_switch_and_shared_gate_up_silu_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), BufSlice::whole(&self.scratch.topk_ids), self.mlx_weight(mlp.switch_gate), self.mlx_weight(mlp.switch_up), self.mlx_weight(mlp.shared_gate_proj), self.mlx_weight(mlp.shared_up_proj), self.mlx_weight(mlp.shared_expert_gate), BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), d, tc.moe_intermediate_size as u32, tc.num_experts_per_tok as u32, 1);
                    encode_qwen4_switch_and_shared_down_accum_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), self.mlx_weight(mlp.switch_down), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), self.mlx_weight(mlp.shared_down_proj), BufSlice::whole(&self.scratch.branch_out), tc.moe_intermediate_size as u32, d, tc.num_experts_per_tok as u32, 1);
                });
            } else {
                timed_gpu!(prof.moe_switch_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                    encode_qwen4_switch_moe_gate_up_silu_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), BufSlice::whole(&self.scratch.topk_ids), self.mlx_weight(mlp.switch_gate), self.mlx_weight(mlp.switch_up), BufSlice::whole(&self.scratch.moe_inter), d, tc.moe_intermediate_size as u32, tc.num_experts_per_tok as u32, 1);
                    encode_qwen4_switch_moe_down_accum_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), self.mlx_weight(mlp.switch_down), BufSlice::whole(&self.scratch.branch_out), tc.moe_intermediate_size as u32, d, tc.num_experts_per_tok as u32, 1);
                });
                timed_gpu!(prof.moe_shared_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                    self.encode_shared_expert(enc, mlp, d, tc.shared_expert_intermediate_size as u32, 1);
                });
            }
            timed_gpu!(prof.hc_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                encode_qwen4_hc_inject_residual(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), d, hc_count, 1);
            });
        }

        timed_gpu!(prof.lm_head_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            self.encode_hc_pre(enc, &self.final_hc, false, 1, d, hc_count, lowrank, eps, fold_one);
            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(self.lm_head), BufSlice::whole(&self.scratch.logits), d, tc.vocab_size as u32, 1);
        });

        self.state_arena.restore_checkpoint(&saved);
        Ok(prof)
    }

    /// Hardware `MTLCounterSampleBuffer` per-kernel-family bandwidth ledger for B=1 decode (P0-2).
    pub fn profile_bandwidth_ledger(&mut self, tok: u32) -> Result<gallop_metal::BandwidthLedger> {
        let saved = self.state_arena.capture_checkpoint();
        let tc = self.files.config.text_config.clone();
        let d = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let hc_dim = (tc.hc_count * tc.hidden_size) as u32;
        let lowrank = tc.hc_lowrank as u32;
        let eps = tc.rms_norm_eps;
        let fold_one = self.files.norms_need_fold_one;
        let gate_is_sigmoid = tc.output_gate_type == "sigmoid";
        let conv_dim = (2 * tc.linear_num_key_heads * tc.linear_key_head_dim
            + tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
        let value_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
        let nv = tc.linear_num_value_heads as u32;
        let q_gate_dim = (tc.num_attention_heads * tc.head_dim * 2) as u32;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u32;
        let q_out_dim = (tc.num_attention_heads * tc.head_dim) as u32;
        let idx_qk_dim = ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as u32;

        // Warm once so GPU clocks & residency are settled.
        let _ = self.forward_decode_argmax_gpu(tok)?;
        self.state_arena.restore_checkpoint(&saved);

        let sampler = gallop_metal::HardwareTimestampSampler::new(&self.ctx, 16);
        let mut ledger = gallop_metal::BandwidthLedger::new(305.0);
        let mut used_hw = false;
        const MIB: u64 = 1024 * 1024;

        macro_rules! measure {
            ($name:expr, $disp:expr, $rd_bytes:expr, $wr_bytes:expr, $body:expr) => {{
                let (ms, hw) = sampler.time_compute_pass(&self.ctx, $body);
                used_hw |= hw;
                ledger.record($name, $disp, $rd_bytes, $wr_bytes, ms);
            }};
        }

        measure!("HC Inject+Norm", 80, 4 * MIB, 2 * MIB, |enc| {
            for layer in &self.layers {
                encode_qwen4_hc_inject_and_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.attn_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, 1);
                encode_qwen4_hc_inject_and_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.mlp_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, 1);
            }
        });
        measure!("HC Down Q4", 81, 96 * MIB, 1 * MIB, |enc| {
            for layer in &self.layers {
                encode_qwen4_hc_down_act_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.attn_hc.down), BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hc_inject), hc_dim, lowrank, hc_count, layer.attn_hc.block_inject.is_none(), 1);
                encode_qwen4_hc_down_act_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.mlp_hc.down), BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hc_inject), hc_dim, lowrank, hc_count, layer.mlp_hc.block_inject.is_none(), 1);
            }
            encode_qwen4_hc_down_act_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(self.final_hc.down), BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hc_inject), hc_dim, lowrank, hc_count, false, 1);
        });
        measure!("HC Up Q4", 81, 96 * MIB, 1 * MIB, |enc| {
            for layer in &self.layers {
                encode_qwen4_hc_up_mix_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.attn_hc.up), BufSlice::whole(&self.scratch.x_mixed), d, hc_count, lowrank, 1);
                encode_qwen4_hc_up_mix_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(layer.mlp_hc.up), BufSlice::whole(&self.scratch.x_mixed), d, hc_count, lowrank, 1);
            }
            encode_qwen4_hc_up_mix_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_w_low), BufSlice::whole(&self.scratch.hyper_norm), self.mlx_weight(self.final_hc.up), BufSlice::whole(&self.scratch.x_mixed), d, hc_count, lowrank, 1);
        });
        measure!("DeltaNet Fused4 (30L)", 30, 424 * MIB, 2 * MIB, |enc| {
            for layer in &self.layers {
                if let AttnBranchWeights::Linear { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx_q4_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_qkv), BufSlice::whole(&self.scratch.qkv_a), conv_dim, self.mlx_weight(w.in_proj_z), BufSlice::whole(&self.scratch.buf_4k_a), value_dim, self.mlx_weight(w.in_proj_a), BufSlice::whole(&self.scratch.dn_a), nv, self.mlx_weight(w.in_proj_b), BufSlice::whole(&self.scratch.dn_b), nv, d, 1);
                }
            }
        });
        measure!("DeltaNet Conv+Rec (30L)", 60, 65 * MIB, 65 * MIB, |enc| {
            for layer in &self.layers {
                if let AttnBranchWeights::Linear { linear_slot, w } = &layer.attn {
                    let conv_state_slice = BufSlice::at(&self.state_arena.deltanet_conv_states, linear_slot * self.state_arena.deltanet_conv_stride_bytes);
                    let dn_state_slice = BufSlice::at(&self.state_arena.deltanet_states, linear_slot * self.state_arena.deltanet_state_stride_bytes);
                    encode_qwen4_deltanet_conv1d_step(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_a), conv_state_slice, self.t_slice(w.conv1d_w), BufSlice::whole(&self.scratch.qkv_b), conv_dim);
                    encode_qwen4_deltanet_recurrence_decode(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_b), BufSlice::whole(&self.scratch.dn_a), BufSlice::whole(&self.scratch.dn_b), BufSlice::whole(&self.scratch.buf_4k_a), self.t_slice(w.a_log), self.t_slice(w.dt_bias), self.t_slice(w.norm_w), dn_state_slice, BufSlice::whole(&self.scratch.buf_4k_b), tc.linear_num_key_heads as u32, nv, tc.linear_key_head_dim as u32, eps, gate_is_sigmoid, 1);
                }
            }
        });
        measure!("DeltaNet Out (30L)", 30, 146 * MIB, 1 * MIB, |enc| {
            for layer in &self.layers {
                if let AttnBranchWeights::Linear { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_b), self.mlx_weight(w.out_proj), BufSlice::whole(&self.scratch.branch_out), value_dim, d, 1);
                }
            }
        });
        measure!("QSA Fused4 (10L)", 10, 113 * MIB, 1 * MIB, |enc| {
            for layer in &self.layers {
                if let AttnBranchWeights::Full { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx_q4_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.q_proj), BufSlice::whole(&self.scratch.qkv_a), q_gate_dim, self.mlx_weight(w.k_proj), BufSlice::whole(&self.scratch.buf_512_a), kv_dim, self.mlx_weight(w.v_proj), BufSlice::whole(&self.scratch.buf_512_b), kv_dim, self.mlx_weight(w.indexer_qk_proj), BufSlice::whole(&self.scratch.idx_qk), idx_qk_dim, d, 1);
                }
            }
        });
        measure!("QSA Out (10L)", 10, 48 * MIB, 1 * MIB, |enc| {
            for layer in &self.layers {
                if let AttnBranchWeights::Full { w, .. } = &layer.attn {
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_c), self.mlx_weight(w.o_proj), BufSlice::whole(&self.scratch.branch_out), q_out_dim, d, 1);
                }
            }
        });
        measure!("MoE Router GEMV (40L)", 40, 42 * MIB, 0, |enc| {
            for layer in &self.layers {
                if let RouterGateWeight::Bf16(w) = layer.mlp.router_gate {
                    encode_qwen4_matmul_bf16(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.t_slice(w), BufSlice::whole(&self.scratch.router_logits), d, tc.num_experts as u32, 1);
                }
            }
        });
        measure!("MoE Router TopK (40L)", 40, 64 * 1024, 16 * 1024, |enc| {
            for _ in &self.layers {
                encode_qwen4_moe_topk_softmax(&self.ctx, enc, BufSlice::whole(&self.scratch.router_logits), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), tc.num_experts as u32, tc.num_experts_per_tok as u32, 1);
            }
        });
        measure!("MoE Switch+Shared GU", 40, 425 * MIB, 2 * MIB, |enc| {
            for layer in &self.layers {
                let mlp = &layer.mlp;
                encode_qwen4_switch_and_shared_gate_up_silu_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), BufSlice::whole(&self.scratch.topk_ids), self.mlx_weight(mlp.switch_gate), self.mlx_weight(mlp.switch_up), self.mlx_weight(mlp.shared_gate_proj), self.mlx_weight(mlp.shared_up_proj), self.mlx_weight(mlp.shared_expert_gate), BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), d, tc.moe_intermediate_size as u32, tc.num_experts_per_tok as u32, 1);
            }
        });
        measure!("MoE Switch+Shared DN", 40, 212 * MIB, 1 * MIB, |enc| {
            for layer in &self.layers {
                let mlp = &layer.mlp;
                encode_qwen4_switch_and_shared_down_accum_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), self.mlx_weight(mlp.switch_down), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), self.mlx_weight(mlp.shared_down_proj), BufSlice::whole(&self.scratch.branch_out), tc.moe_intermediate_size as u32, d, tc.num_experts_per_tok as u32, 1);
            }
        });
        measure!("LM Head (248K)", 1, 286 * MIB, 1 * MIB, |enc| {
            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(self.lm_head), BufSlice::whole(&self.scratch.logits), d, tc.vocab_size as u32, 1);
        });

        ledger.hardware_counters_used = used_hw;
        self.state_arena.restore_checkpoint(&saved);
        Ok(ledger)
    }

    /// Stage-by-stage GPU profiler for one prefill chunk (`chunk.len() <= MAX_PREFILL_CHUNK`)
    /// at the current `state_arena.seq_pos` (restores state cleanly afterward).
    pub fn profile_prefill_stages(&mut self, chunk: &[u32]) -> Result<Qwen4PrefillStageProfile> {
        use std::time::Instant;
        let s = chunk.len().min(MAX_PREFILL_CHUNK);
        let chunk = &chunk[..s];
        let saved = self.state_arena.capture_checkpoint();
        let pos_start = self.state_arena.seq_pos;
        let tc = self.files.config.text_config.clone();
        let d = tc.hidden_size as u32;
        let hc_count = tc.hc_count as u32;
        let hc_dim = (tc.hc_count * tc.hidden_size) as u32;
        let lowrank = tc.hc_lowrank as u32;
        let eps = tc.rms_norm_eps;
        let fold_one = self.files.norms_need_fold_one;
        let rope_theta = tc.effective_rope_theta();
        let rotary_dim = tc.rotary_dim() as u32;
        let gate_is_sigmoid = tc.output_gate_type == "sigmoid";
        let kv_len_after = pos_start + s;
        let use_sparse_qsa = kv_len_after > tc.indexer_budget;
        let compress_ratio = tc.indexer_compress_ratio;
        let block_topk = tc.indexer_budget / compress_ratio;
        let prev_complete = pos_start / compress_ratio;
        let new_complete = kv_len_after / compress_ratio;
        let num_new_blocks = new_complete.saturating_sub(prev_complete);

        let mut prof = Qwen4PrefillStageProfile {
            seq_pos: pos_start,
            chunk_len: s,
            ..Default::default()
        };

        // 1. Measure true single-CB E2E (warm)
        let _ = self.forward_chunk(chunk, LogitsMode::None)?;
        self.state_arena.restore_checkpoint(&saved);
        let t_e2e = Instant::now();
        let _ = self.forward_chunk(chunk, LogitsMode::None)?;
        prof.total_single_cb_ms = t_e2e.elapsed().as_secs_f64() * 1000.0;
        self.state_arena.restore_checkpoint(&saved);

        // 2. Measure per-stage GPU breakdown
        macro_rules! timed_gpu {
            ($acc:expr, $body:expr) => {{
                let cb = self.ctx.new_command_buffer();
                let enc = cb.computeCommandEncoder().context("enc")?;
                let ts = Instant::now();
                ($body)(&enc);
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                $acc += ts.elapsed().as_secs_f64() * 1000.0;
            }};
        }

        self.scratch.token_ids.as_mut_slice::<u32>()[..s].copy_from_slice(chunk);
        if !self.files.ple_tables.is_empty() {
            let t_ple = Instant::now();
            let ple_out = &mut self.scratch.ple_emb.as_mut_slice::<f32>()[..s * tc.ple_embed_dim];
            self.files.lookup_ple_embeddings(
                0,
                chunk,
                &mut self.state_arena.ple_prev_tokens,
                ple_out,
            )?;
            prof.ple_cpu_ms = t_ple.elapsed().as_secs_f64() * 1000.0;
        }

        timed_gpu!(prof.embed_ple_gpu_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            encode_qwen4_embed_hc(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.token_ids),
                self.mlx_weight(self.embed),
                BufSlice::whole(&self.scratch.hyper),
                d,
                hc_count,
                s as u32,
            );
        });

        let num_layers = self.layers.len();
        for l in 0..num_layers {
            let layer = &self.layers[l];
            if let Some(ple) = layer.ple {
                timed_gpu!(prof.embed_ple_gpu_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_emb), self.mlx_weight(ple.key_proj), BufSlice::whole(&self.scratch.hc_up), tc.ple_embed_dim as u32, hc_dim, s as u32);
                    encode_qwen4_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_up), self.t_slice(ple.norm_key), BufSlice::whole(&self.scratch.ple_buf_a), d, hc_count, eps, fold_one, s as u32);
                    encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_emb), self.mlx_weight(ple.value_proj), BufSlice::whole(&self.scratch.ple_val), tc.ple_embed_dim as u32, d, s as u32);
                    encode_qwen4_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), self.t_slice(ple.norm_query), BufSlice::whole(&self.scratch.ple_buf_b), d, hc_count, eps, fold_one, s as u32);
                    encode_qwen4_ple_gate(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_buf_a), BufSlice::whole(&self.scratch.ple_buf_b), BufSlice::whole(&self.scratch.ple_val), BufSlice::whole(&self.scratch.hc_up), d, hc_count, s as u32);
                    encode_qwen4_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hc_up), self.t_slice(ple.norm_conv), BufSlice::whole(&self.scratch.ple_buf_b), d, hc_count, eps, fold_one, s as u32);
                    encode_qwen4_dilated_conv1d_silu(&self.ctx, enc, BufSlice::whole(&self.scratch.ple_buf_b), BufSlice::whole(&self.state_arena.ple_conv_state), self.t_slice(ple.conv1d_w), BufSlice::whole(&self.scratch.hc_up), BufSlice::whole(&self.scratch.hyper), hc_dim, tc.ple_conv_kernel_size as u32, tc.ngram_size as u32, s as u32, true);
                    let ple_state_len = ((tc.ple_conv_kernel_size - 1) * tc.ngram_size) as u32;
                    encode_qwen4_update_conv_state(&self.ctx, enc, BufSlice::whole(&self.state_arena.ple_conv_state), BufSlice::whole(&self.scratch.ple_buf_b), hc_dim, ple_state_len, s as u32);
                });
            }

            timed_gpu!(prof.hc_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                self.encode_hc_pre(enc, &layer.attn_hc, true, s as u32, d, hc_count, lowrank, eps, fold_one);
            });

            match &layer.attn {
                AttnBranchWeights::Linear { linear_slot, w } => {
                    let conv_dim = (2 * tc.linear_num_key_heads * tc.linear_key_head_dim
                        + tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
                    let value_dim = (tc.linear_num_value_heads * tc.linear_value_head_dim) as u32;
                    let nv = tc.linear_num_value_heads as u32;
                    timed_gpu!(prof.deltanet_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        if s >= 8 && w.in_proj_qkv.bits == 4 && w.in_proj_z.bits == 4 && w.in_proj_a.bits == 4 && w.in_proj_b.bits == 4 {
                            encode_qwen4_matmul_mlx_q4_mma32x64_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_qkv), BufSlice::whole(&self.scratch.qkv_a), conv_dim, self.mlx_weight(w.in_proj_z), BufSlice::whole(&self.scratch.buf_4k_a), value_dim, self.mlx_weight(w.in_proj_a), BufSlice::whole(&self.scratch.dn_a), nv, self.mlx_weight(w.in_proj_b), BufSlice::whole(&self.scratch.dn_b), nv, d, s as u32);
                        } else {
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_qkv), BufSlice::whole(&self.scratch.qkv_a), d, conv_dim, s as u32);
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_z), BufSlice::whole(&self.scratch.buf_4k_a), d, value_dim, s as u32);
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_a), BufSlice::whole(&self.scratch.dn_a), d, nv, s as u32);
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.in_proj_b), BufSlice::whole(&self.scratch.dn_b), d, nv, s as u32);
                        }
                    });
                    let conv_state_slice = BufSlice::at(&self.state_arena.deltanet_conv_states, linear_slot * self.state_arena.deltanet_conv_stride_bytes);
                    let dn_state_slice = BufSlice::at(&self.state_arena.deltanet_states, linear_slot * self.state_arena.deltanet_state_stride_bytes);
                    timed_gpu!(prof.deltanet_conv_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_dilated_conv1d_silu(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_a), conv_state_slice, self.t_slice(w.conv1d_w), BufSlice::whole(&self.scratch.qkv_a), BufSlice::whole(&self.scratch.qkv_b), conv_dim, tc.linear_conv_kernel_dim as u32, 1, s as u32, false);
                        encode_qwen4_update_conv_state(&self.ctx, enc, conv_state_slice, BufSlice::whole(&self.scratch.qkv_a), conv_dim, (tc.linear_conv_kernel_dim - 1) as u32, s as u32);
                    });
                    timed_gpu!(prof.deltanet_recur_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        if s >= 64 && tc.linear_key_head_dim == 128 && tc.linear_value_head_dim == 128 {
                            encode_qwen4_deltanet_chunk_wy(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_b), BufSlice::whole(&self.scratch.dn_a), BufSlice::whole(&self.scratch.dn_b), BufSlice::whole(&self.scratch.buf_4k_a), self.t_slice(w.a_log), self.t_slice(w.dt_bias), self.t_slice(w.norm_w), dn_state_slice, BufSlice::whole(&self.scratch.wy_qg), BufSlice::whole(&self.scratch.wy_kdecay), BufSlice::whole(&self.scratch.wy_w), BufSlice::whole(&self.scratch.wy_u_raw), BufSlice::whole(&self.scratch.wy_m), BufSlice::whole(&self.scratch.wy_g_end), BufSlice::whole(&self.scratch.qkv_a), BufSlice::whole(&self.scratch.buf_4k_b), tc.linear_num_key_heads as u32, nv, tc.linear_key_head_dim as u32, s as u32, eps, gate_is_sigmoid);
                        } else if s <= MAX_SPEC_VERIFY
                            && tc.linear_key_head_dim == 128
                            && tc.linear_value_head_dim == 128
                        {
                            encode_qwen4_deltanet_recurrence_decode(
                                &self.ctx,
                                enc,
                                BufSlice::whole(&self.scratch.qkv_b),
                                BufSlice::whole(&self.scratch.dn_a),
                                BufSlice::whole(&self.scratch.dn_b),
                                BufSlice::whole(&self.scratch.buf_4k_a),
                                self.t_slice(w.a_log),
                                self.t_slice(w.dt_bias),
                                self.t_slice(w.norm_w),
                                dn_state_slice,
                                BufSlice::whole(&self.scratch.buf_4k_b),
                                tc.linear_num_key_heads as u32,
                                nv,
                                tc.linear_key_head_dim as u32,
                                eps,
                                gate_is_sigmoid,
                                s as u32,
                            );
                        } else {
                            encode_qwen4_deltanet_recurrence(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_b), BufSlice::whole(&self.scratch.dn_a), BufSlice::whole(&self.scratch.dn_b), BufSlice::whole(&self.scratch.buf_4k_a), self.t_slice(w.a_log), self.t_slice(w.dt_bias), self.t_slice(w.norm_w), dn_state_slice, BufSlice::whole(&self.scratch.buf_4k_b), tc.linear_num_key_heads as u32, nv, tc.linear_key_head_dim as u32, s as u32, eps, gate_is_sigmoid);
                        }
                    });
                    timed_gpu!(prof.deltanet_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_b), self.mlx_weight(w.out_proj), BufSlice::whole(&self.scratch.branch_out), value_dim, d, s as u32);
                    });
                }
                AttnBranchWeights::Full { full_slot, w } => {
                    let q_gate_dim = (tc.num_attention_heads * tc.head_dim * 2) as u32;
                    let kv_dim = (tc.num_key_value_heads * tc.head_dim) as u32;
                    let q_out_dim = (tc.num_attention_heads * tc.head_dim) as u32;
                    let idx_qk_dim = ((tc.indexer_n_heads + tc.indexer_kv_heads) * tc.indexer_head_dim) as u32;
                    timed_gpu!(prof.qsa_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        if s >= 8 && w.q_proj.bits == 4 && w.k_proj.bits == 4 && w.v_proj.bits == 4 && w.indexer_qk_proj.bits == 4 {
                            encode_qwen4_matmul_mlx_q4_mma32x64_fused4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.q_proj), BufSlice::whole(&self.scratch.qkv_a), q_gate_dim, self.mlx_weight(w.k_proj), BufSlice::whole(&self.scratch.buf_512_a), kv_dim, self.mlx_weight(w.v_proj), BufSlice::whole(&self.scratch.buf_512_b), kv_dim, self.mlx_weight(w.indexer_qk_proj), BufSlice::whole(&self.scratch.idx_qk), idx_qk_dim, d, s as u32);
                        } else {
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.q_proj), BufSlice::whole(&self.scratch.qkv_a), d, q_gate_dim, s as u32);
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.k_proj), BufSlice::whole(&self.scratch.buf_512_a), d, kv_dim, s as u32);
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.v_proj), BufSlice::whole(&self.scratch.buf_512_b), d, kv_dim, s as u32);
                            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w.indexer_qk_proj), BufSlice::whole(&self.scratch.idx_qk), d, idx_qk_dim, s as u32);
                        }
                    });
                    let kv_k_slice = BufSlice::at(&self.state_arena.kv_k, full_slot * self.state_arena.kv_k_stride_bytes);
                    let kv_v_slice = BufSlice::at(&self.state_arena.kv_v, full_slot * self.state_arena.kv_v_stride_bytes);
                    let idx_raw_k_slice = BufSlice::at(&self.state_arena.idx_raw_k, full_slot * self.state_arena.idx_raw_k_stride_bytes);
                    let idx_block_k_slice = BufSlice::at(&self.state_arena.idx_block_k, full_slot * self.state_arena.idx_block_k_stride_bytes);
                    timed_gpu!(prof.qsa_prep_idx_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_qsa_prep_q_gate(&self.ctx, enc, BufSlice::whole(&self.scratch.qkv_a), self.t_slice(w.q_norm), BufSlice::whole(&self.scratch.buf_4k_a), BufSlice::whole(&self.scratch.buf_4k_b), tc.num_attention_heads as u32, tc.head_dim as u32, rotary_dim, pos_start as u32, rope_theta, eps, fold_one, s as u32);
                        encode_qwen4_qsa_prep_kv_store(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.buf_512_b), self.t_slice(w.k_norm), kv_k_slice, kv_v_slice, tc.num_key_value_heads as u32, tc.head_dim as u32, rotary_dim, pos_start as u32, rope_theta, eps, fold_one, s as u32);
                        encode_qwen4_qsa_indexer_prep(&self.ctx, enc, BufSlice::whole(&self.scratch.idx_qk), self.t_slice(w.indexer_q_ln), BufSlice::whole(&self.scratch.idx_q), idx_raw_k_slice, tc.indexer_n_heads as u32, tc.indexer_head_dim as u32, rotary_dim, pos_start as u32, rope_theta, eps, fold_one, s as u32);
                        if num_new_blocks > 0 {
                            encode_qwen4_qsa_indexer_compress_blocks(&self.ctx, enc, idx_raw_k_slice, self.t_slice(w.indexer_k_ln), idx_block_k_slice, prev_complete as u32, num_new_blocks as u32, compress_ratio as u32, tc.indexer_head_dim as u32, rotary_dim, rope_theta, eps, fold_one);
                        }
                        if use_sparse_qsa {
                            encode_qwen4_qsa_indexer_score_blocks(&self.ctx, enc, BufSlice::whole(&self.scratch.idx_q), idx_block_k_slice, BufSlice::whole(&self.scratch.idx_scores), new_complete as u32, pos_start as u32, compress_ratio as u32, tc.indexer_n_heads as u32, tc.indexer_head_dim as u32, s as u32);
                            encode_qwen4_qsa_select_topk_blocks(&self.ctx, enc, BufSlice::whole(&self.scratch.idx_scores), BufSlice::whole(&self.scratch.idx_selected_blocks), new_complete as u32, pos_start as u32, compress_ratio as u32, block_topk as u32, s as u32);
                        }
                    });
                    timed_gpu!(prof.qsa_attn_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        if !use_sparse_qsa {
                            encode_qwen4_qsa_attention_dense(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_a), BufSlice::whole(&self.scratch.buf_4k_b), kv_k_slice, kv_v_slice, BufSlice::whole(&self.scratch.buf_4k_c), tc.num_attention_heads as u32, tc.num_key_value_heads as u32, tc.head_dim as u32, pos_start as u32, s as u32);
                        } else {
                            encode_qwen4_qsa_attention_sparse(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_a), BufSlice::whole(&self.scratch.buf_4k_b), kv_k_slice, kv_v_slice, BufSlice::whole(&self.scratch.idx_selected_blocks), BufSlice::whole(&self.scratch.buf_4k_c), tc.num_attention_heads as u32, tc.num_key_value_heads as u32, tc.head_dim as u32, pos_start as u32, s as u32, block_topk as u32, compress_ratio as u32);
                        }
                    });
                    timed_gpu!(prof.qsa_proj_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                        encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_4k_c), self.mlx_weight(w.o_proj), BufSlice::whole(&self.scratch.branch_out), q_out_dim, d, s as u32);
                    });
                }
            }

            timed_gpu!(prof.hc_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                if Self::can_use_f16_hc(&layer.mlp_hc, s as u32, d, hc_dim, lowrank) {
                    encode_qwen4_hc_inject_and_group_rms_norm_f16(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.mlp_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, s as u32);
                } else {
                    encode_qwen4_hc_inject_and_group_rms_norm(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), self.t_slice(layer.mlp_hc.hc_norm), BufSlice::whole(&self.scratch.hyper_norm), d, hc_count, eps, fold_one, s as u32);
                }
                self.encode_hc_pre_from_normed(enc, &layer.mlp_hc, true, s as u32, d, hc_count, lowrank);
            });

            let mlp = &layer.mlp;
            let num_experts = tc.num_experts as u32;
            let top_k = tc.num_experts_per_tok as u32;
            let moe_inter = tc.moe_intermediate_size as u32;
            let shared_inter = tc.shared_expert_intermediate_size as u32;
            let total_items = (s as u32) * top_k;
            let use_bm64 = s >= 1536;
            let max_tiles = total_items.min(num_experts + total_items / if use_bm64 { 64 } else { 32 });

            timed_gpu!(prof.moe_router_tiles_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                match mlp.router_gate {
                    RouterGateWeight::Bf16(w) => {
                        encode_qwen4_matmul_bf16(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.t_slice(w), BufSlice::whole(&self.scratch.router_logits), d, num_experts, s as u32);
                    }
                    RouterGateWeight::Mlx(w) => {
                        encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(w), BufSlice::whole(&self.scratch.router_logits), d, num_experts, s as u32);
                    }
                }
                encode_qwen4_moe_topk_softmax(&self.ctx, enc, BufSlice::whole(&self.scratch.router_logits), BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.topk_weights), num_experts, top_k, s as u32);
                if use_bm64 {
                    encode_qwen4_moe_build_expert_tiles_bm64(&self.ctx, enc, BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.moe_sorted_tok), BufSlice::whole(&self.scratch.moe_sorted_slot), BufSlice::whole(&self.scratch.moe_tile_meta), BufSlice::whole(&self.scratch.moe_num_tiles), num_experts, top_k, s as u32);
                } else {
                    encode_qwen4_moe_build_expert_tiles(&self.ctx, enc, BufSlice::whole(&self.scratch.topk_ids), BufSlice::whole(&self.scratch.moe_sorted_tok), BufSlice::whole(&self.scratch.moe_sorted_slot), BufSlice::whole(&self.scratch.moe_tile_meta), BufSlice::whole(&self.scratch.moe_num_tiles), num_experts, top_k, s as u32);
                }
            });
            timed_gpu!(prof.moe_switch_gate_up_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                if use_bm64 {
                    encode_qwen4_switch_moe_gate_up_silu_grouped_bm64_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), BufSlice::whole(&self.scratch.moe_sorted_tok), BufSlice::whole(&self.scratch.moe_sorted_slot), BufSlice::whole(&self.scratch.moe_tile_meta), BufSlice::whole(&self.scratch.moe_num_tiles), self.mlx_weight(mlp.switch_gate), self.mlx_weight(mlp.switch_up), BufSlice::whole(&self.scratch.moe_inter), d, moe_inter, top_k, max_tiles);
                } else {
                    encode_qwen4_switch_moe_gate_up_silu_grouped_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), BufSlice::whole(&self.scratch.moe_sorted_tok), BufSlice::whole(&self.scratch.moe_sorted_slot), BufSlice::whole(&self.scratch.moe_tile_meta), BufSlice::whole(&self.scratch.moe_num_tiles), self.mlx_weight(mlp.switch_gate), self.mlx_weight(mlp.switch_up), BufSlice::whole(&self.scratch.moe_inter), d, moe_inter, top_k, max_tiles);
                }
            });
            timed_gpu!(prof.moe_switch_down_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                if use_bm64 {
                    encode_qwen4_switch_moe_down_grouped_bm64_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.topk_weights), BufSlice::whole(&self.scratch.moe_sorted_tok), BufSlice::whole(&self.scratch.moe_sorted_slot), BufSlice::whole(&self.scratch.moe_tile_meta), BufSlice::whole(&self.scratch.moe_num_tiles), self.mlx_weight(mlp.switch_down), BufSlice::whole(&self.scratch.moe_down_partials), moe_inter, d, top_k, max_tiles);
                } else {
                    encode_qwen4_switch_moe_down_grouped_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_inter), BufSlice::whole(&self.scratch.topk_weights), BufSlice::whole(&self.scratch.moe_sorted_tok), BufSlice::whole(&self.scratch.moe_sorted_slot), BufSlice::whole(&self.scratch.moe_tile_meta), BufSlice::whole(&self.scratch.moe_num_tiles), self.mlx_weight(mlp.switch_down), BufSlice::whole(&self.scratch.moe_down_partials), moe_inter, d, top_k, max_tiles);
                }
            });
            timed_gpu!(prof.moe_shared_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                encode_qwen4_shared_gate_up_silu_mma64x32_q4(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(mlp.shared_gate_proj), self.mlx_weight(mlp.shared_up_proj), self.mlx_weight(mlp.shared_expert_gate), BufSlice::whole(&self.scratch.buf_512_a), BufSlice::whole(&self.scratch.shared_gate), d, shared_inter, s as u32);
                encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.buf_512_a), self.mlx_weight(mlp.shared_down_proj), BufSlice::whole(&self.scratch.shared_out), shared_inter, d, s as u32);
                encode_qwen4_moe_reduce_partials_and_shared(&self.ctx, enc, BufSlice::whole(&self.scratch.moe_down_partials), BufSlice::whole(&self.scratch.shared_out), BufSlice::whole(&self.scratch.shared_gate), BufSlice::whole(&self.scratch.branch_out), d, top_k, s as u32);
            });
            timed_gpu!(prof.hc_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
                encode_qwen4_hc_inject_residual(&self.ctx, enc, BufSlice::whole(&self.scratch.hyper), BufSlice::whole(&self.scratch.branch_out), BufSlice::whole(&self.scratch.hc_inject), d, hc_count, s as u32);
            });
        }

        timed_gpu!(prof.lm_head_ms, |enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>| {
            let last_off = (s - 1) * (hc_dim as usize) * 4;
            self.encode_hc_pre_at(enc, &self.final_hc, BufSlice::at(&self.scratch.hyper, last_off), false, 1, d, hc_count, lowrank, eps, fold_one);
            encode_qwen4_matmul_mlx(&self.ctx, enc, BufSlice::whole(&self.scratch.x_mixed), self.mlx_weight(self.lm_head), BufSlice::whole(&self.scratch.logits), d, tc.vocab_size as u32, 1);
        });

        self.state_arena.restore_checkpoint(&saved);
        Ok(prof)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre(
        &self,
        enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
        hc: &HyperConnWeights,
        use_combine: bool,
        seq_len: u32,
        d: u32,
        hc_count: u32,
        lowrank: u32,
        eps: f32,
        fold_one: bool,
    ) {
        self.encode_hc_pre_at(
            enc,
            hc,
            BufSlice::whole(&self.scratch.hyper),
            use_combine,
            seq_len,
            d,
            hc_count,
            lowrank,
            eps,
            fold_one,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_at(
        &self,
        enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
        hc: &HyperConnWeights,
        hyper_in: BufSlice<'_>,
        use_combine: bool,
        seq_len: u32,
        d: u32,
        hc_count: u32,
        lowrank: u32,
        eps: f32,
        fold_one: bool,
    ) {
        let hc_dim = hc_count * d;
        if Self::can_use_f16_hc(hc, seq_len, d, hc_dim, lowrank) {
            encode_qwen4_group_rms_norm_f16(
                &self.ctx,
                enc,
                hyper_in,
                self.t_slice(hc.hc_norm),
                BufSlice::whole(&self.scratch.hyper_norm),
                d,
                hc_count,
                eps,
                fold_one,
                seq_len,
            );
        } else {
            encode_qwen4_group_rms_norm(
                &self.ctx,
                enc,
                hyper_in,
                self.t_slice(hc.hc_norm),
                BufSlice::whole(&self.scratch.hyper_norm),
                d,
                hc_count,
                eps,
                fold_one,
                seq_len,
            );
        }
        self.encode_hc_pre_from_normed(enc, hc, use_combine, seq_len, d, hc_count, lowrank);
    }

    #[inline]
    fn can_use_f16_hc(
        hc: &HyperConnWeights,
        seq_len: u32,
        d: u32,
        hc_dim: u32,
        lowrank: u32,
    ) -> bool {
        seq_len > MAX_SPEC_VERIFY as u32
            && hc.block_inject.is_none()
            && hc.down.bits == 4
            && hc.up.bits == 4
            && (hc.down.group_size == 64 || hc.down.group_size == 32)
            && (hc.up.group_size == 64 || hc.up.group_size == 32)
            && (hc_dim % 32 == 0)
            && (lowrank % 32 == 0)
            && (d % 16 == 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_hc_pre_from_normed(
        &self,
        enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
        hc: &HyperConnWeights,
        use_combine: bool,
        seq_len: u32,
        d: u32,
        hc_count: u32,
        lowrank: u32,
    ) {
        let hc_dim = hc_count * d;
        let fused_combine = use_combine && hc.block_inject.is_none();
        let can_fuse_q4_decode = seq_len <= MAX_SPEC_VERIFY as u32
            && hc.down.bits == 4
            && hc.up.bits == 4
            && lowrank == 256
            && (hc_dim % 256 == 0)
            && hc.down.group_size == 64
            && hc.up.group_size == 64;
        let can_fuse_q4_prefill = Self::can_use_f16_hc(hc, seq_len, d, hc_dim, lowrank);
        if can_fuse_q4_decode {
            encode_qwen4_hc_down_act_q4(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hyper_norm),
                self.mlx_weight(hc.down),
                BufSlice::whole(&self.scratch.hc_w_low),
                BufSlice::whole(&self.scratch.hc_inject),
                hc_dim,
                lowrank,
                hc_count,
                fused_combine,
                seq_len,
            );
            encode_qwen4_hc_up_mix_q4(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hc_w_low),
                BufSlice::whole(&self.scratch.hyper_norm),
                self.mlx_weight(hc.up),
                BufSlice::whole(&self.scratch.x_mixed),
                d,
                hc_count,
                lowrank,
                seq_len,
            );
        } else if can_fuse_q4_prefill {
            encode_qwen4_hc_down_act_mma32x64_q4(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hyper_norm),
                self.mlx_weight(hc.down),
                BufSlice::whole(&self.scratch.hc_w_low),
                BufSlice::whole(&self.scratch.hc_inject),
                hc_dim,
                lowrank,
                hc_count,
                fused_combine,
                seq_len,
            );
            encode_qwen4_hc_up_mix_mma32x64_q4(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hc_w_low),
                BufSlice::whole(&self.scratch.hyper_norm),
                self.mlx_weight(hc.up),
                BufSlice::whole(&self.scratch.x_mixed),
                d,
                hc_count,
                lowrank,
                seq_len,
            );
        } else {
            let down_out_dim = lowrank + if fused_combine { hc_count } else { 0 };
            encode_qwen4_matmul_mlx(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hyper_norm),
                self.mlx_weight(hc.down),
                BufSlice::whole(&self.scratch.hc_down),
                hc_dim,
                down_out_dim,
                seq_len,
            );
            encode_qwen4_hc_activate_down(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hc_down),
                BufSlice::whole(&self.scratch.hc_w_low),
                BufSlice::whole(&self.scratch.hc_inject),
                lowrank,
                hc_count,
                fused_combine,
                seq_len,
            );
            encode_qwen4_matmul_mlx(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hc_w_low),
                self.mlx_weight(hc.up),
                BufSlice::whole(&self.scratch.hc_up),
                lowrank,
                hc_dim,
                seq_len,
            );
            encode_qwen4_hc_mix_streams(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.hc_up),
                BufSlice::whole(&self.scratch.hyper_norm),
                BufSlice::whole(&self.scratch.x_mixed),
                d,
                hc_count,
                seq_len,
            );
        }
        // `mlx-vlm` stores `block_inject_weight [4, 8192]` separately from `input_mix_weight_down [256, 8192]`.
        if use_combine {
            if let Some(bi) = hc.block_inject {
                encode_qwen4_matmul_mlx(
                    &self.ctx,
                    enc,
                    BufSlice::whole(&self.scratch.hyper_norm),
                    self.mlx_weight(bi),
                    BufSlice::whole(&self.scratch.hc_down),
                    hc_dim,
                    hc_count,
                    seq_len,
                );
                encode_qwen4_hc_activate_down(
                    &self.ctx,
                    enc,
                    BufSlice::whole(&self.scratch.hc_down),
                    BufSlice::whole(&self.scratch.hc_w_low),
                    BufSlice::whole(&self.scratch.hc_inject),
                    0,
                    hc_count,
                    true,
                    seq_len,
                );
            }
        }
    }

    fn encode_shared_expert(
        &self,
        enc: &gallop_metal::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
        mlp: &MoeWeights,
        d: u32,
        shared_inter: u32,
        seq_len: u32,
    ) {
        let can_fuse_q4 = mlp.shared_gate_proj.bits == 4
            && mlp.shared_up_proj.bits == 4
            && mlp.shared_down_proj.bits == 4
            && mlp.shared_expert_gate.bits == 4
            && (d % 256 == 0)
            && (shared_inter % 256 == 0)
            && mlp.shared_gate_proj.group_size == 64
            && mlp.shared_up_proj.group_size == 64
            && mlp.shared_down_proj.group_size == 64
            && mlp.shared_expert_gate.group_size == 64;
        if can_fuse_q4 {
            encode_qwen4_shared_gate_up_silu_q4(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(mlp.shared_gate_proj),
                self.mlx_weight(mlp.shared_up_proj),
                self.mlx_weight(mlp.shared_expert_gate),
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                d,
                shared_inter,
                seq_len,
            );
            encode_qwen4_shared_down_gated_add_q4(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.shared_gate),
                self.mlx_weight(mlp.shared_down_proj),
                BufSlice::whole(&self.scratch.branch_out),
                shared_inter,
                d,
                seq_len,
            );
        } else {
            encode_qwen4_matmul_mlx(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(mlp.shared_gate_proj),
                BufSlice::whole(&self.scratch.buf_512_a),
                d,
                shared_inter,
                seq_len,
            );
            encode_qwen4_matmul_mlx(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(mlp.shared_up_proj),
                BufSlice::whole(&self.scratch.buf_512_b),
                d,
                shared_inter,
                seq_len,
            );
            encode_qwen4_silu_mul(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.buf_512_a),
                BufSlice::whole(&self.scratch.buf_512_b),
                BufSlice::whole(&self.scratch.buf_512_a),
                seq_len * shared_inter,
            );
            encode_qwen4_matmul_mlx(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.buf_512_a),
                self.mlx_weight(mlp.shared_down_proj),
                BufSlice::whole(&self.scratch.shared_out),
                shared_inter,
                d,
                seq_len,
            );
            encode_qwen4_matmul_mlx(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.x_mixed),
                self.mlx_weight(mlp.shared_expert_gate),
                BufSlice::whole(&self.scratch.shared_gate),
                d,
                1,
                seq_len,
            );
            encode_qwen4_add_sigmoid_gated(
                &self.ctx,
                enc,
                BufSlice::whole(&self.scratch.branch_out),
                BufSlice::whole(&self.scratch.shared_out),
                BufSlice::whole(&self.scratch.shared_gate),
                d,
                seq_len,
            );
        }
    }
}

/// Pick top-`block_topk` complete block indices per query token in `0..seq_len`.
/// Kept as CPU reference for unit testing against GPU `qwen4_qsa_select_topk_blocks`.
#[cfg(test)]
#[allow(dead_code)]
fn select_topk_qsa_blocks(
    scores: &[f32],
    out_blocks: &mut [i32],
    seq_len: usize,
    n_blocks: usize,
    pos_start: usize,
    compress_ratio: usize,
    block_topk: usize,
) {
    let mut pairs: Vec<(f32, i32)> = Vec::with_capacity(n_blocks);
    for s in 0..seq_len {
        let dst = &mut out_blocks[s * block_topk..(s + 1) * block_topk];
        dst.fill(-1);
        let n_complete = (pos_start + s + 1) / compress_ratio;
        let visible = n_complete.min(n_blocks);
        if visible == 0 {
            continue;
        }
        if visible <= block_topk {
            for b in 0..visible {
                dst[b] = b as i32;
            }
            continue;
        }
        let row = &scores[s * n_blocks..s * n_blocks + visible];
        pairs.clear();
        for (b, &sc) in row.iter().enumerate() {
            pairs.push((sc, b as i32));
        }
        let k = block_topk.min(pairs.len());
        pairs.select_nth_unstable_by(k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
        for i in 0..k {
            dst[i] = pairs[i].1;
        }
        // Sort selected block indices ascending for sequential KV cache memory access!
        dst[..k].sort_unstable();
    }
}
