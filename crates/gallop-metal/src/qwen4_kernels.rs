//! Metal 4 compute encoder wrappers for `Qwen/Qwen4-35B-A3B` (MLX affine 4/8-bit,
//! Hyper-Connections, PLE, Gated DeltaNet FP32, QSA + Indexer, and Switch-MoE).

use crate::context::{MetalBuffer, MetalContext};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};
use std::ptr::NonNull;

#[inline]
unsafe fn set_u32(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: u32, idx: usize) {
    unsafe {
        let ptr = NonNull::new_unchecked(&val as *const u32 as *mut std::ffi::c_void);
        enc.setBytes_length_atIndex(ptr, 4, idx);
    }
}

#[inline]
unsafe fn set_f32(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: f32, idx: usize) {
    unsafe {
        let ptr = NonNull::new_unchecked(&val as *const f32 as *mut std::ffi::c_void);
        enc.setBytes_length_atIndex(ptr, 4, idx);
    }
}

#[inline]
fn sz(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

/// A buffer + byte offset view into a memory-mapped or shared MetalBuffer.
#[derive(Clone, Copy)]
pub struct BufSlice<'a> {
    pub buf: &'a MetalBuffer,
    pub offset: usize,
}

impl<'a> BufSlice<'a> {
    #[inline]
    pub fn whole(buf: &'a MetalBuffer) -> Self {
        Self { buf, offset: 0 }
    }

    #[inline]
    pub fn at(buf: &'a MetalBuffer, offset: usize) -> Self {
        Self { buf, offset }
    }
}

/// MLX affine quantized linear/embedding view `(weight, scales, biases, bits, group_size)`.
#[derive(Clone, Copy)]
pub struct MlxAffineWeight<'a> {
    pub weight: BufSlice<'a>,
    pub scales: BufSlice<'a>,
    pub biases: BufSlice<'a>,
    pub bits: u32,
    pub group_size: u32,
}

#[inline]
unsafe fn bind_slice(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    s: BufSlice<'_>,
    idx: usize,
) {
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&*s.buf.raw), s.offset, idx);
    }
}

pub fn encode_qwen4_embed_hc(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    token_ids: BufSlice<'_>,
    embed: MlxAffineWeight<'_>,
    out_hyper: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_embed_mlx_affine_hc");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, token_ids, 0);
        bind_slice(enc, embed.weight, 1);
        bind_slice(enc, embed.scales, 2);
        bind_slice(enc, embed.biases, 3);
        bind_slice(enc, out_hyper, 4);
        set_u32(enc, hidden_size, 5);
        set_u32(enc, hc_count, 6);
        set_u32(enc, embed.bits, 7);
        set_u32(enc, embed.group_size, 8);
        set_u32(enc, seq_len, 9);
        let gx = (hidden_size as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(256, 1, 1));
    }
}

pub fn encode_qwen4_matmul_mlx(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    w: MlxAffineWeight<'_>,
    y: BufSlice<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    let is_q8 = w.bits == 8;
    // Prefill hardware tensor-core MMA path (`64x64` for seq_len >= 64 halves weight dequant; `32x64` for 8..63)
    if !is_q8
        && seq_len >= 12
        && (w.group_size == 64 || w.group_size == 32)
        && (in_dim % 32 == 0)
        && out_dim >= 32
    {
        let use_64 = seq_len >= 64 && out_dim >= 512;
        let pso = ctx.pipeline(if use_64 {
            "qwen4_matmul_mlx_q4_mma64x64_f32"
        } else {
            "qwen4_matmul_mlx_q4_mma32x64_f32"
        });
        unsafe {
            enc.setComputePipelineState(pso);
            bind_slice(enc, x, 0);
            bind_slice(enc, BufSlice::at(w.weight.buf, w.weight.offset & !3), 1);
            bind_slice(enc, w.scales, 2);
            bind_slice(enc, w.biases, 3);
            bind_slice(enc, y, 4);
            set_u32(enc, in_dim, 5);
            set_u32(enc, out_dim, 6);
            set_u32(enc, w.group_size, 7);
            set_u32(enc, seq_len, 8);
            set_u32(enc, ((w.weight.offset & 3) * 8) as u32, 9);
            let n_tiles = (out_dim as usize).div_ceil(64);
            if use_64 {
                // M-inner L2 swizzle + TG=128 (4 SGs x 32x32 zero-spill half8x8, 0x6400 2-lanes/row!)
                let m_tiles = (seq_len as usize).div_ceil(64);
                enc.dispatchThreadgroups_threadsPerThreadgroup(sz(m_tiles, n_tiles, 1), sz(128, 1, 1));
            } else {
                let m_tiles = (seq_len as usize).div_ceil(32);
                enc.dispatchThreadgroups_threadsPerThreadgroup(sz(n_tiles, m_tiles, 1), sz(128, 1, 1));
            }
        }
        return;
    }

    let use_u4 = !is_q8 && w.group_size == 64 && (in_dim % 64 == 0) && out_dim >= 16;
    if use_u4 {
        let use_batch = (2..=8).contains(&seq_len);
        let pso = ctx.pipeline(if use_batch {
            "qwen4_matmul_mlx_q4_u4_batch_f32"
        } else {
            "qwen4_matmul_mlx_q4_u4_2row_f32"
        });
        unsafe {
            enc.setComputePipelineState(pso);
            bind_slice(enc, x, 0);
            bind_slice(enc, BufSlice::at(w.weight.buf, w.weight.offset & !15), 1);
            bind_slice(enc, w.scales, 2);
            bind_slice(enc, w.biases, 3);
            bind_slice(enc, y, 4);
            set_u32(enc, in_dim, 5);
            set_u32(enc, out_dim, 6);
            set_u32(enc, seq_len, 7);
            set_u32(enc, (w.weight.offset & 15) as u32, 8);
            let gx = (out_dim as usize).div_ceil(16);
            let gy = if use_batch { 1 } else { seq_len as usize };
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, gy, 1), sz(64, 1, 1));
        }
        return;
    }

    let name = if is_q8 {
        "qwen4_matmul_mlx_q8_f32"
    } else {
        "qwen4_matmul_mlx_q4_f32"
    };
    let pso = ctx.pipeline(name);
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        if is_q8 {
            bind_slice(enc, w.weight, 1);
        } else {
            let aligned = BufSlice::at(w.weight.buf, w.weight.offset & !3);
            bind_slice(enc, aligned, 1);
        }
        bind_slice(enc, w.scales, 2);
        bind_slice(enc, w.biases, 3);
        bind_slice(enc, y, 4);
        set_u32(enc, in_dim, 5);
        set_u32(enc, out_dim, 6);
        set_u32(enc, w.group_size, 7);
        set_u32(enc, seq_len, 8);
        if !is_q8 {
            set_u32(enc, ((w.weight.offset & 3) * 8) as u32, 9);
        }
        let gx = (out_dim as usize).div_ceil(4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(128, 1, 1));
    }
}

pub fn encode_qwen4_matmul_bf16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    y: BufSlice<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    if seq_len >= 12 && (in_dim % 32 == 0) && out_dim >= 32 {
        let pso = ctx.pipeline("qwen4_matmul_bf16_mma32x64_f32");
        unsafe {
            enc.setComputePipelineState(pso);
            bind_slice(enc, x, 0);
            bind_slice(enc, BufSlice::at(w_bf16.buf, w_bf16.offset & !15), 1);
            bind_slice(enc, y, 2);
            set_u32(enc, in_dim, 3);
            set_u32(enc, out_dim, 4);
            set_u32(enc, seq_len, 5);
            set_u32(enc, (w_bf16.offset & 15) as u32, 6);
            let gx = (out_dim as usize).div_ceil(64);
            let gy = (seq_len as usize).div_ceil(32);
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, gy, 1), sz(128, 1, 1));
        }
        return;
    }

    let use_batch = (2..=8).contains(&seq_len);
    let pso = ctx.pipeline(if use_batch {
        "qwen4_matmul_bf16_batch_f32"
    } else {
        "qwen4_matmul_bf16_f32"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, BufSlice::at(w_bf16.buf, w_bf16.offset & !15), 1);
        bind_slice(enc, y, 2);
        set_u32(enc, in_dim, 3);
        set_u32(enc, out_dim, 4);
        set_u32(enc, seq_len, 5);
        set_u32(enc, (w_bf16.offset & 15) as u32, 6);
        let gy = if use_batch { 1 } else { seq_len as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(out_dim as usize, gy, 1), sz(128, 1, 1));
    }
}

pub fn encode_qwen4_group_rms_norm(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    out: BufSlice<'_>,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_group_rms_norm_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, w_bf16, 1);
        bind_slice(enc, out, 2);
        set_u32(enc, group_size, 3);
        set_u32(enc, num_groups, 4);
        set_f32(enc, eps, 5);
        set_u32(enc, u32::from(fold_one), 6);
        set_u32(enc, seq_len, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_groups as usize, seq_len as usize, 1),
            sz(256, 1, 1),
        );
    }
}

pub fn encode_qwen4_hc_activate_down(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    down_raw: BufSlice<'_>,
    w_low: BufSlice<'_>,
    inject_out: BufSlice<'_>,
    lowrank: u32,
    hc_count: u32,
    use_combine: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_activate_down");
    let down_dim = lowrank + if use_combine { hc_count } else { 0 };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, down_raw, 0);
        bind_slice(enc, w_low, 1);
        bind_slice(enc, inject_out, 2);
        set_u32(enc, lowrank, 3);
        set_u32(enc, hc_count, 4);
        set_u32(enc, u32::from(use_combine), 5);
        set_u32(enc, seq_len, 6);
        let gx = (down_dim as usize).div_ceil(64);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(64, 1, 1));
    }
}

pub fn encode_qwen4_hc_mix_streams(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    up_logits: BufSlice<'_>,
    hyper_normed: BufSlice<'_>,
    mixed_out: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_mix_streams");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, up_logits, 0);
        bind_slice(enc, hyper_normed, 1);
        bind_slice(enc, mixed_out, 2);
        set_u32(enc, hidden_size, 3);
        set_u32(enc, hc_count, 4);
        set_u32(enc, seq_len, 5);
        let gx = (hidden_size as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(256, 1, 1));
    }
}

pub fn encode_qwen4_hc_inject_residual(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hyper: BufSlice<'_>,
    branch: BufSlice<'_>,
    inject_w: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_inject_residual");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, hyper, 0);
        bind_slice(enc, branch, 1);
        bind_slice(enc, inject_w, 2);
        set_u32(enc, hidden_size, 3);
        set_u32(enc, hc_count, 4);
        set_u32(enc, seq_len, 5);
        let gx = (hidden_size as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(256, 1, 1));
    }
}

pub fn encode_qwen4_ple_gate(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    key_normed: BufSlice<'_>,
    query_normed: BufSlice<'_>,
    value: BufSlice<'_>,
    gated_out: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_ple_gate_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, key_normed, 0);
        bind_slice(enc, query_normed, 1);
        bind_slice(enc, value, 2);
        bind_slice(enc, gated_out, 3);
        set_u32(enc, hidden_size, 4);
        set_u32(enc, hc_count, 5);
        set_u32(enc, seq_len, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(hc_count as usize, seq_len as usize, 1),
            sz(256, 1, 1),
        );
    }
}

pub fn encode_qwen4_dilated_conv1d_silu(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x_in: BufSlice<'_>,
    conv_state: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    residual_opt: BufSlice<'_>,
    out: BufSlice<'_>,
    channels: u32,
    kernel_size: u32,
    dilation: u32,
    seq_len: u32,
    add_residual_to_out: bool,
) {
    let use_vec4 = (channels % 4 == 0) && kernel_size <= 8 && seq_len >= 4;
    let pso = ctx.pipeline(if use_vec4 {
        "qwen4_dilated_conv1d_silu_f32_vec4"
    } else {
        "qwen4_dilated_conv1d_silu_f32"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x_in, 0);
        bind_slice(enc, conv_state, 1);
        bind_slice(enc, w_bf16, 2);
        bind_slice(enc, residual_opt, 3);
        bind_slice(enc, out, 4);
        set_u32(enc, channels, 5);
        set_u32(enc, kernel_size, 6);
        set_u32(enc, dilation, 7);
        set_u32(enc, seq_len, 8);
        set_u32(enc, u32::from(add_residual_to_out), 9);
        if use_vec4 {
            let gx = ((channels / 4) as usize).div_ceil(256);
            let gy = (seq_len as usize).div_ceil(8);
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, gy, 1), sz(256, 1, 1));
        } else {
            let gx = (channels as usize).div_ceil(256);
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(256, 1, 1));
        }
    }
}

pub fn encode_qwen4_update_conv_state(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    conv_state: BufSlice<'_>,
    x_in: BufSlice<'_>,
    channels: u32,
    state_len: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_update_conv_state_inplace");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, conv_state, 0);
        bind_slice(enc, x_in, 1);
        set_u32(enc, channels, 2);
        set_u32(enc, state_len, 3);
        set_u32(enc, seq_len, 4);
        let gx = (channels as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_deltanet_recurrence(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    qkv_conv: BufSlice<'_>,
    a_in: BufSlice<'_>,
    b_in: BufSlice<'_>,
    z_in: BufSlice<'_>,
    a_log_bf16: BufSlice<'_>,
    dt_bias_bf16: BufSlice<'_>,
    norm_w_bf16: BufSlice<'_>,
    state: BufSlice<'_>,
    out: BufSlice<'_>,
    num_k_heads: u32,
    num_v_heads: u32,
    head_dim: u32,
    seq_len: u32,
    eps: f32,
    gate_is_sigmoid: bool,
) {
    let pso = ctx.pipeline("qwen4_deltanet_recurrence_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, qkv_conv, 0);
        bind_slice(enc, a_in, 1);
        bind_slice(enc, b_in, 2);
        bind_slice(enc, z_in, 3);
        bind_slice(enc, a_log_bf16, 4);
        bind_slice(enc, dt_bias_bf16, 5);
        bind_slice(enc, norm_w_bf16, 6);
        bind_slice(enc, state, 7);
        bind_slice(enc, out, 8);
        set_u32(enc, num_k_heads, 9);
        set_u32(enc, num_v_heads, 10);
        set_u32(enc, head_dim, 11);
        set_u32(enc, seq_len, 12);
        set_f32(enc, eps, 13);
        set_u32(enc, u32::from(gate_is_sigmoid), 14);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(num_v_heads as usize, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_prep_q_gate(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q_gate_in: BufSlice<'_>,
    q_norm_w: BufSlice<'_>,
    q_out: BufSlice<'_>,
    gate_out: BufSlice<'_>,
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_prep_q_gate");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, q_gate_in, 0);
        bind_slice(enc, q_norm_w, 1);
        bind_slice(enc, q_out, 2);
        bind_slice(enc, gate_out, 3);
        set_u32(enc, num_heads, 4);
        set_u32(enc, head_dim, 5);
        set_u32(enc, rotary_dim, 6);
        set_u32(enc, pos_start, 7);
        set_f32(enc, rope_theta, 8);
        set_f32(enc, eps, 9);
        set_u32(enc, u32::from(fold_one), 10);
        set_u32(enc, seq_len, 11);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_heads as usize, seq_len as usize, 1),
            sz(head_dim as usize, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_prep_kv_store(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    k_in: BufSlice<'_>,
    v_in: BufSlice<'_>,
    k_norm_w: BufSlice<'_>,
    kv_k_cache: BufSlice<'_>,
    kv_v_cache: BufSlice<'_>,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_prep_kv_store");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, k_in, 0);
        bind_slice(enc, v_in, 1);
        bind_slice(enc, k_norm_w, 2);
        bind_slice(enc, kv_k_cache, 3);
        bind_slice(enc, kv_v_cache, 4);
        set_u32(enc, num_kv_heads, 5);
        set_u32(enc, head_dim, 6);
        set_u32(enc, rotary_dim, 7);
        set_u32(enc, pos_start, 8);
        set_f32(enc, rope_theta, 9);
        set_f32(enc, eps, 10);
        set_u32(enc, u32::from(fold_one), 11);
        set_u32(enc, seq_len, 12);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_kv_heads as usize, seq_len as usize, 1),
            sz(head_dim as usize, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_indexer_prep(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    idx_qk: BufSlice<'_>,
    q_ln_w: BufSlice<'_>,
    idx_q_out: BufSlice<'_>,
    idx_raw_k_cache: BufSlice<'_>,
    idx_n_heads: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    pos_start: u32,
    rope_theta: f32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_indexer_prep");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, idx_qk, 0);
        bind_slice(enc, q_ln_w, 1);
        bind_slice(enc, idx_q_out, 2);
        bind_slice(enc, idx_raw_k_cache, 3);
        set_u32(enc, idx_n_heads, 4);
        set_u32(enc, idx_head_dim, 5);
        set_u32(enc, rotary_dim, 6);
        set_u32(enc, pos_start, 7);
        set_f32(enc, rope_theta, 8);
        set_f32(enc, eps, 9);
        set_u32(enc, u32::from(fold_one), 10);
        set_u32(enc, seq_len, 11);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz((idx_n_heads + 1) as usize, seq_len as usize, 1),
            sz(idx_head_dim as usize, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_indexer_compress_blocks(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    idx_raw_k_cache: BufSlice<'_>,
    k_ln_w: BufSlice<'_>,
    idx_block_k_cache: BufSlice<'_>,
    block_start: u32,
    num_new_blocks: u32,
    compress_ratio: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    rope_theta: f32,
    eps: f32,
    fold_one: bool,
) {
    if num_new_blocks == 0 {
        return;
    }
    let pso = ctx.pipeline("qwen4_qsa_indexer_compress_blocks");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, idx_raw_k_cache, 0);
        bind_slice(enc, k_ln_w, 1);
        bind_slice(enc, idx_block_k_cache, 2);
        set_u32(enc, block_start, 3);
        set_u32(enc, num_new_blocks, 4);
        set_u32(enc, compress_ratio, 5);
        set_u32(enc, idx_head_dim, 6);
        set_u32(enc, rotary_dim, 7);
        set_f32(enc, rope_theta, 8);
        set_f32(enc, eps, 9);
        set_u32(enc, u32::from(fold_one), 10);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_new_blocks as usize, 1, 1),
            sz(idx_head_dim as usize, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_indexer_score_blocks(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    idx_q: BufSlice<'_>,
    idx_block_k: BufSlice<'_>,
    scores_out: BufSlice<'_>,
    n_blocks: u32,
    pos_start: u32,
    compress_ratio: u32,
    idx_n_heads: u32,
    idx_head_dim: u32,
    seq_len: u32,
) {
    let use_mma = seq_len >= 8 && idx_n_heads == 4 && idx_head_dim == 128;
    let pso = ctx.pipeline(if use_mma {
        "qwen4_qsa_indexer_score_blocks_mma"
    } else {
        "qwen4_qsa_indexer_score_blocks"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, idx_q, 0);
        bind_slice(enc, idx_block_k, 1);
        bind_slice(enc, scores_out, 2);
        set_u32(enc, n_blocks, 3);
        set_u32(enc, pos_start, 4);
        set_u32(enc, compress_ratio, 5);
        set_u32(enc, idx_n_heads, 6);
        set_u32(enc, idx_head_dim, 7);
        set_u32(enc, seq_len, 8);
        if use_mma {
            let gx = (n_blocks as usize).div_ceil(64);
            let gy = (seq_len as usize).div_ceil(8);
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, gy, 1), sz(128, 1, 1));
        } else {
            let gx = (n_blocks as usize).div_ceil(4);
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(128, 1, 1));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_select_topk_blocks(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    scores: BufSlice<'_>,
    selected_blocks: BufSlice<'_>,
    n_blocks: u32,
    pos_start: u32,
    compress_ratio: u32,
    block_topk: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_select_topk_blocks");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, scores, 0);
        bind_slice(enc, selected_blocks, 1);
        set_u32(enc, n_blocks, 2);
        set_u32(enc, pos_start, 3);
        set_u32(enc, compress_ratio, 4);
        set_u32(enc, block_topk, 5);
        set_u32(enc, seq_len, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(seq_len as usize, 1, 1), sz(256, 1, 1));
    }
}

#[repr(C)]
struct QsaPrepAllParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    idx_n_heads: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    fold_one: u32,
    rope_theta: f32,
    eps: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_prep_all_decode(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q_gate_in: BufSlice<'_>,
    q_norm_w: BufSlice<'_>,
    q_out: BufSlice<'_>,
    gate_out: BufSlice<'_>,
    k_in: BufSlice<'_>,
    v_in: BufSlice<'_>,
    k_norm_w: BufSlice<'_>,
    kv_k_cache: BufSlice<'_>,
    kv_v_cache: BufSlice<'_>,
    idx_qk: BufSlice<'_>,
    idx_q_ln_w: BufSlice<'_>,
    idx_q_out: BufSlice<'_>,
    idx_raw_k_cache: BufSlice<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    idx_n_heads: u32,
    idx_head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    rope_theta: f32,
    eps: f32,
    fold_one: bool,
) {
    let pso = ctx.pipeline("qwen4_qsa_prep_all_decode");
    let params = QsaPrepAllParams {
        num_heads,
        num_kv_heads,
        head_dim,
        idx_n_heads,
        idx_head_dim,
        rotary_dim,
        pos,
        fold_one: u32::from(fold_one),
        rope_theta,
        eps,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, q_gate_in, 0);
        bind_slice(enc, q_norm_w, 1);
        bind_slice(enc, q_out, 2);
        bind_slice(enc, gate_out, 3);
        bind_slice(enc, k_in, 4);
        bind_slice(enc, v_in, 5);
        bind_slice(enc, k_norm_w, 6);
        bind_slice(enc, kv_k_cache, 7);
        bind_slice(enc, kv_v_cache, 8);
        bind_slice(enc, idx_qk, 9);
        bind_slice(enc, idx_q_ln_w, 10);
        bind_slice(enc, idx_q_out, 11);
        bind_slice(enc, idx_raw_k_cache, 12);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<QsaPrepAllParams>(),
            13,
        );
        let gx = (num_heads + num_kv_heads + idx_n_heads + 1) as usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_attention_dense_splitk_gqa4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q_in: BufSlice<'_>,
    kv_k_cache: BufSlice<'_>,
    kv_v_cache: BufSlice<'_>,
    partial_out: BufSlice<'_>,
    partial_ml: BufSlice<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    q_pos: u32,
    num_splits: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_attention_dense_splitk_gqa4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, q_in, 0);
        bind_slice(enc, kv_k_cache, 1);
        bind_slice(enc, kv_v_cache, 2);
        bind_slice(enc, partial_out, 3);
        bind_slice(enc, partial_ml, 4);
        set_u32(enc, num_heads, 5);
        set_u32(enc, num_kv_heads, 6);
        set_u32(enc, head_dim, 7);
        set_u32(enc, q_pos, 8);
        set_u32(enc, num_splits, 9);
        let gx = (num_heads as usize).div_ceil(8);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, num_splits as usize, 1),
            sz(256, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_attention_sparse_splitk(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q_in: BufSlice<'_>,
    kv_k_cache: BufSlice<'_>,
    kv_v_cache: BufSlice<'_>,
    selected_blocks: BufSlice<'_>,
    partial_out: BufSlice<'_>,
    partial_ml: BufSlice<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    q_pos: u32,
    block_topk: u32,
    compress_ratio: u32,
    num_splits: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_attention_sparse_splitk");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, q_in, 0);
        bind_slice(enc, kv_k_cache, 1);
        bind_slice(enc, kv_v_cache, 2);
        bind_slice(enc, selected_blocks, 3);
        bind_slice(enc, partial_out, 4);
        bind_slice(enc, partial_ml, 5);
        set_u32(enc, num_heads, 6);
        set_u32(enc, num_kv_heads, 7);
        set_u32(enc, head_dim, 8);
        set_u32(enc, q_pos, 9);
        set_u32(enc, block_topk, 10);
        set_u32(enc, compress_ratio, 11);
        set_u32(enc, num_splits, 12);
        let gx = (num_heads as usize).div_ceil(8);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, num_splits as usize, 1),
            sz(256, 1, 1),
        );
    }
}

pub fn encode_qwen4_qsa_splitk_reduce(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    partial_out: BufSlice<'_>,
    partial_ml: BufSlice<'_>,
    gate_in: BufSlice<'_>,
    attn_out: BufSlice<'_>,
    num_heads: u32,
    head_dim: u32,
    num_splits: u32,
) {
    let pso = ctx.pipeline("qwen4_qsa_splitk_reduce");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, partial_out, 0);
        bind_slice(enc, partial_ml, 1);
        bind_slice(enc, gate_in, 2);
        bind_slice(enc, attn_out, 3);
        set_u32(enc, num_heads, 4);
        set_u32(enc, head_dim, 5);
        set_u32(enc, num_splits, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(num_heads as usize, 1, 1), sz(128, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_attention_dense(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q_in: BufSlice<'_>,
    gate_in: BufSlice<'_>,
    kv_k_cache: BufSlice<'_>,
    kv_v_cache: BufSlice<'_>,
    attn_out: BufSlice<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    pos_start: u32,
    seq_len: u32,
) {
    let use_mma = seq_len >= 16 && num_kv_heads > 0 && (num_heads == num_kv_heads * 8) && head_dim == 256;
    let use_small_batch = !use_mma && (2..=15).contains(&seq_len) && head_dim == 256;
    let pso = ctx.pipeline(if use_mma {
        "qwen4_qsa_attention_dense_gqa8_mma"
    } else if use_small_batch {
        "qwen4_qsa_attention_dense_small_batch"
    } else {
        "qwen4_qsa_attention_dense"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, q_in, 0);
        bind_slice(enc, gate_in, 1);
        bind_slice(enc, kv_k_cache, 2);
        bind_slice(enc, kv_v_cache, 3);
        bind_slice(enc, attn_out, 4);
        set_u32(enc, num_heads, 5);
        set_u32(enc, num_kv_heads, 6);
        set_u32(enc, head_dim, 7);
        set_u32(enc, pos_start, 8);
        set_u32(enc, seq_len, 9);
        let gx = if use_mma { num_kv_heads as usize } else { num_heads as usize };
        let tg = if use_small_batch { 32 } else { 128 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, seq_len as usize, 1),
            sz(tg, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_qsa_attention_sparse(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q_in: BufSlice<'_>,
    gate_in: BufSlice<'_>,
    kv_k_cache: BufSlice<'_>,
    kv_v_cache: BufSlice<'_>,
    selected_blocks: BufSlice<'_>,
    attn_out: BufSlice<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    pos_start: u32,
    seq_len: u32,
    block_topk: u32,
    compress_ratio: u32,
) {
    let use_mma = seq_len >= 4
        && num_kv_heads > 0
        && (num_heads == num_kv_heads * 8)
        && head_dim == 256
        && compress_ratio > 0
        && (32 % compress_ratio == 0);
    let pso = ctx.pipeline(if use_mma {
        "qwen4_qsa_attention_sparse_gqa8_mma"
    } else {
        "qwen4_qsa_attention_sparse"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, q_in, 0);
        bind_slice(enc, gate_in, 1);
        bind_slice(enc, kv_k_cache, 2);
        bind_slice(enc, kv_v_cache, 3);
        bind_slice(enc, selected_blocks, 4);
        bind_slice(enc, attn_out, 5);
        set_u32(enc, num_heads, 6);
        set_u32(enc, num_kv_heads, 7);
        set_u32(enc, head_dim, 8);
        set_u32(enc, pos_start, 9);
        set_u32(enc, seq_len, 10);
        set_u32(enc, block_topk, 11);
        set_u32(enc, compress_ratio, 12);
        let gx = if use_mma { num_kv_heads as usize } else { num_heads as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, seq_len as usize, 1),
            sz(128, 1, 1),
        );
    }
}

pub fn encode_qwen4_moe_topk_softmax(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    router_logits: BufSlice<'_>,
    topk_ids: BufSlice<'_>,
    topk_weights: BufSlice<'_>,
    num_experts: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_moe_topk_softmax");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, router_logits, 0);
        bind_slice(enc, topk_ids, 1);
        bind_slice(enc, topk_weights, 2);
        set_u32(enc, num_experts, 3);
        set_u32(enc, top_k, 4);
        set_u32(enc, seq_len, 5);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(seq_len as usize, 1, 1), sz(32, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_gate_up_silu_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    topk_ids: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    inter_out: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_gate_up_silu_q4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, topk_ids, 1);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !15), 2);
        bind_slice(enc, gate.scales, 3);
        bind_slice(enc, gate.biases, 4);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !15), 5);
        bind_slice(enc, up.scales, 6);
        bind_slice(enc, up.biases, 7);
        bind_slice(enc, inter_out, 8);
        set_u32(enc, in_dim, 9);
        set_u32(enc, inter_dim, 10);
        set_u32(enc, gate.group_size, 11);
        set_u32(enc, top_k, 12);
        set_u32(enc, seq_len, 13);
        set_u32(enc, (gate.weight.offset & 15) as u32, 14);
        set_u32(enc, (up.weight.offset & 15) as u32, 15);
        let gx = (inter_dim as usize).div_ceil(8);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, top_k as usize, seq_len as usize),
            sz(64, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_down_accum_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    inter_in: BufSlice<'_>,
    topk_ids: BufSlice<'_>,
    topk_weights: BufSlice<'_>,
    down: MlxAffineWeight<'_>,
    out: BufSlice<'_>,
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_down_accum_q4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, inter_in, 0);
        bind_slice(enc, topk_ids, 1);
        bind_slice(enc, topk_weights, 2);
        bind_slice(enc, BufSlice::at(down.weight.buf, down.weight.offset & !15), 3);
        bind_slice(enc, down.scales, 4);
        bind_slice(enc, down.biases, 5);
        bind_slice(enc, out, 6);
        set_u32(enc, inter_dim, 7);
        set_u32(enc, out_dim, 8);
        set_u32(enc, down.group_size, 9);
        set_u32(enc, top_k, 10);
        set_u32(enc, seq_len, 11);
        set_u32(enc, (down.weight.offset & 15) as u32, 12);
        let gx = (out_dim as usize).div_ceil(16);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(64, 1, 1));
    }
}

pub fn encode_qwen4_silu_mul(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    gate: BufSlice<'_>,
    up: BufSlice<'_>,
    out: BufSlice<'_>,
    n: u32,
) {
    let pso = ctx.pipeline("qwen4_silu_mul_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, gate, 0);
        bind_slice(enc, up, 1);
        bind_slice(enc, out, 2);
        set_u32(enc, n, 3);
        let gx = (n as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(256, 1, 1));
    }
}

pub fn encode_qwen4_add_sigmoid_gated(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_out: BufSlice<'_>,
    shared_out: BufSlice<'_>,
    shared_gate: BufSlice<'_>,
    hidden_size: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_add_sigmoid_gated_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_out, 0);
        bind_slice(enc, shared_out, 1);
        bind_slice(enc, shared_gate, 2);
        set_u32(enc, hidden_size, 3);
        set_u32(enc, seq_len, 4);
        let gx = (hidden_size as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_hc_inject_and_group_rms_norm(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hyper: BufSlice<'_>,
    branch: BufSlice<'_>,
    inject_w: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    hyper_norm: BufSlice<'_>,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_inject_and_group_rms_norm");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, hyper, 0);
        bind_slice(enc, branch, 1);
        bind_slice(enc, inject_w, 2);
        bind_slice(enc, w_bf16, 3);
        bind_slice(enc, hyper_norm, 4);
        set_u32(enc, group_size, 5);
        set_u32(enc, num_groups, 6);
        set_f32(enc, eps, 7);
        set_u32(enc, u32::from(fold_one), 8);
        set_u32(enc, seq_len, 9);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_groups as usize, seq_len as usize, 1),
            sz(256, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_hc_down_act_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hyper_norm: BufSlice<'_>,
    w: MlxAffineWeight<'_>,
    w_low: BufSlice<'_>,
    inject_out: BufSlice<'_>,
    hc_dim: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: bool,
    seq_len: u32,
) {
    let use_batch = (2..=8).contains(&seq_len);
    let pso = ctx.pipeline(if use_batch {
        "qwen4_hc_down_act_batch_q4"
    } else {
        "qwen4_hc_down_act_q4"
    });
    let down_dim = lowrank + if use_combine { hc_count } else { 0 };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, hyper_norm, 0);
        bind_slice(enc, BufSlice::at(w.weight.buf, w.weight.offset & !15), 1);
        bind_slice(enc, w.scales, 2);
        bind_slice(enc, w.biases, 3);
        bind_slice(enc, w_low, 4);
        bind_slice(enc, inject_out, 5);
        set_u32(enc, hc_dim, 6);
        set_u32(enc, lowrank, 7);
        set_u32(enc, hc_count, 8);
        set_u32(enc, u32::from(use_combine), 9);
        set_u32(enc, seq_len, 10);
        set_u32(enc, (w.weight.offset & 15) as u32, 11);
        if use_batch {
            enc.dispatchThreadgroups_threadsPerThreadgroup(sz(down_dim as usize, 1, 1), sz(128, 1, 1));
        } else {
            let gx = (down_dim as usize).div_ceil(2);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                sz(gx, seq_len as usize, 1),
                sz(128, 1, 1),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_hc_up_mix_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    w_low: BufSlice<'_>,
    hyper_norm: BufSlice<'_>,
    w: MlxAffineWeight<'_>,
    mixed_out: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    lowrank: u32,
    seq_len: u32,
) {
    let use_batch = (2..=8).contains(&seq_len);
    let pso = ctx.pipeline(if use_batch {
        "qwen4_hc_up_mix_batch_q4"
    } else {
        "qwen4_hc_up_mix_q4"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, w_low, 0);
        bind_slice(enc, hyper_norm, 1);
        bind_slice(enc, BufSlice::at(w.weight.buf, w.weight.offset & !15), 2);
        bind_slice(enc, w.scales, 3);
        bind_slice(enc, w.biases, 4);
        bind_slice(enc, mixed_out, 5);
        set_u32(enc, hidden_size, 6);
        set_u32(enc, hc_count, 7);
        set_u32(enc, lowrank, 8);
        set_u32(enc, seq_len, 9);
        set_u32(enc, (w.weight.offset & 15) as u32, 10);
        let gx = (hidden_size as usize).div_ceil(4);
        let gy = if use_batch { 1 } else { seq_len as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, gy, 1), sz(64, 1, 1));
    }
}

pub fn encode_qwen4_deltanet_conv1d_step(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x_in: BufSlice<'_>,
    conv_state: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    out: BufSlice<'_>,
    channels: u32,
) {
    let pso = ctx.pipeline("qwen4_deltanet_conv1d_step_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x_in, 0);
        bind_slice(enc, conv_state, 1);
        bind_slice(enc, w_bf16, 2);
        bind_slice(enc, out, 3);
        set_u32(enc, channels, 4);
        let gx = (channels as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_deltanet_recurrence_decode(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    qkv_conv: BufSlice<'_>,
    a_in: BufSlice<'_>,
    b_in: BufSlice<'_>,
    z_in: BufSlice<'_>,
    a_log_bf16: BufSlice<'_>,
    dt_bias_bf16: BufSlice<'_>,
    norm_w_bf16: BufSlice<'_>,
    state: BufSlice<'_>,
    out: BufSlice<'_>,
    num_k_heads: u32,
    num_v_heads: u32,
    head_dim: u32,
    eps: f32,
    gate_is_sigmoid: bool,
    seq_len: u32,
) {
    let is_single = seq_len == 1;
    let pso = ctx.pipeline(if is_single {
        "qwen4_deltanet_recurrence_decode_f32"
    } else {
        "qwen4_deltanet_recurrence_small_batch_f32"
    });
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, qkv_conv, 0);
        bind_slice(enc, a_in, 1);
        bind_slice(enc, b_in, 2);
        bind_slice(enc, z_in, 3);
        bind_slice(enc, a_log_bf16, 4);
        bind_slice(enc, dt_bias_bf16, 5);
        bind_slice(enc, norm_w_bf16, 6);
        bind_slice(enc, state, 7);
        bind_slice(enc, out, 8);
        set_u32(enc, num_k_heads, 9);
        set_u32(enc, num_v_heads, 10);
        set_u32(enc, head_dim, 11);
        set_f32(enc, eps, 12);
        set_u32(enc, u32::from(gate_is_sigmoid), 13);
        if !is_single {
            set_u32(enc, seq_len, 14);
        }
        let tg = if is_single { 512 } else { 256 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_v_heads as usize, 1, 1),
            sz(tg, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_shared_gate_up_silu_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    sgate: MlxAffineWeight<'_>,
    inter_out: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_shared_gate_up_silu_q4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !15), 1);
        bind_slice(enc, gate.scales, 2);
        bind_slice(enc, gate.biases, 3);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !15), 4);
        bind_slice(enc, up.scales, 5);
        bind_slice(enc, up.biases, 6);
        bind_slice(enc, BufSlice::at(sgate.weight.buf, sgate.weight.offset & !15), 7);
        bind_slice(enc, sgate.scales, 8);
        bind_slice(enc, sgate.biases, 9);
        bind_slice(enc, inter_out, 10);
        bind_slice(enc, shared_gate_sig, 11);
        set_u32(enc, in_dim, 12);
        set_u32(enc, inter_dim, 13);
        set_u32(enc, seq_len, 14);
        set_u32(enc, (gate.weight.offset & 15) as u32, 15);
        set_u32(enc, (up.weight.offset & 15) as u32, 16);
        set_u32(enc, (sgate.weight.offset & 15) as u32, 17);
        let gx = (inter_dim as usize).div_ceil(8) + 1;
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(64, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_shared_down_gated_add_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    inter_in: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    down: MlxAffineWeight<'_>,
    branch_out: BufSlice<'_>,
    inter_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_shared_down_gated_add_q4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, inter_in, 0);
        bind_slice(enc, shared_gate_sig, 1);
        bind_slice(enc, BufSlice::at(down.weight.buf, down.weight.offset & !15), 2);
        bind_slice(enc, down.scales, 3);
        bind_slice(enc, down.biases, 4);
        bind_slice(enc, branch_out, 5);
        set_u32(enc, inter_dim, 6);
        set_u32(enc, out_dim, 7);
        set_u32(enc, seq_len, 8);
        set_u32(enc, (down.weight.offset & 15) as u32, 9);
        let gx = (out_dim as usize).div_ceil(16);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(64, 1, 1));
    }
}

#[repr(C)]
struct Fused4ProjParams {
    in_dim: u32,
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    seq_len: u32,
    rem0: u32,
    rem1: u32,
    rem2: u32,
    rem3: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_matmul_mlx_q4_fused4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    w0: MlxAffineWeight<'_>,
    y0: BufSlice<'_>,
    d0: u32,
    w1: MlxAffineWeight<'_>,
    y1: BufSlice<'_>,
    d1: u32,
    w2: MlxAffineWeight<'_>,
    y2: BufSlice<'_>,
    d2: u32,
    w3: MlxAffineWeight<'_>,
    y3: BufSlice<'_>,
    d3: u32,
    in_dim: u32,
    seq_len: u32,
) {
    let use_batch = (2..=8).contains(&seq_len);
    let pso = ctx.pipeline(if use_batch {
        "qwen4_matmul_mlx_q4_fused4_batch_f32"
    } else {
        "qwen4_matmul_mlx_q4_fused4_f32"
    });
    let params = Fused4ProjParams {
        in_dim,
        d0,
        d1,
        d2,
        d3,
        seq_len,
        rem0: (w0.weight.offset & 15) as u32,
        rem1: (w1.weight.offset & 15) as u32,
        rem2: (w2.weight.offset & 15) as u32,
        rem3: (w3.weight.offset & 15) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, BufSlice::at(w0.weight.buf, w0.weight.offset & !15), 1);
        bind_slice(enc, w0.scales, 2);
        bind_slice(enc, w0.biases, 3);
        bind_slice(enc, y0, 4);
        bind_slice(enc, BufSlice::at(w1.weight.buf, w1.weight.offset & !15), 5);
        bind_slice(enc, w1.scales, 6);
        bind_slice(enc, w1.biases, 7);
        bind_slice(enc, y1, 8);
        bind_slice(enc, BufSlice::at(w2.weight.buf, w2.weight.offset & !15), 9);
        bind_slice(enc, w2.scales, 10);
        bind_slice(enc, w2.biases, 11);
        bind_slice(enc, y2, 12);
        bind_slice(enc, BufSlice::at(w3.weight.buf, w3.weight.offset & !15), 13);
        bind_slice(enc, w3.scales, 14);
        bind_slice(enc, w3.biases, 15);
        bind_slice(enc, y3, 16);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<Fused4ProjParams>(),
            17,
        );
        let total = (d0 + d1 + d2 + d3) as usize;
        let gy = if use_batch { 1 } else { seq_len as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(total.div_ceil(16), gy, 1), sz(64, 1, 1));
    }
}

#[repr(C)]
struct FusedMoeGateUpParams {
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    seq_len: u32,
    sw_gate_rem: u32,
    sw_up_rem: u32,
    sh_gate_rem: u32,
    sh_up_rem: u32,
    sh_sgate_rem: u32,
}

#[repr(C)]
struct FusedMoeRouterGateUpParams {
    in_dim: u32,
    inter_dim: u32,
    num_experts: u32,
    top_k: u32,
    sw_gate_rem: u32,
    sw_up_rem: u32,
    sh_gate_rem: u32,
    sh_up_rem: u32,
    sh_sgate_rem: u32,
    gx_inter: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_and_shared_gate_up_silu_from_router_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    router_logits: BufSlice<'_>,
    sw_gate: MlxAffineWeight<'_>,
    sw_up: MlxAffineWeight<'_>,
    sh_gate: MlxAffineWeight<'_>,
    sh_up: MlxAffineWeight<'_>,
    sh_sgate: MlxAffineWeight<'_>,
    moe_inter: BufSlice<'_>,
    shared_inter: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    topk_ids_out: BufSlice<'_>,
    topk_weights_out: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    num_experts: u32,
    top_k: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_and_shared_gate_up_silu_from_router_q4");
    let gx_inter = inter_dim.div_ceil(8);
    let params = FusedMoeRouterGateUpParams {
        in_dim,
        inter_dim,
        num_experts,
        top_k,
        sw_gate_rem: (sw_gate.weight.offset & 15) as u32,
        sw_up_rem: (sw_up.weight.offset & 15) as u32,
        sh_gate_rem: (sh_gate.weight.offset & 15) as u32,
        sh_up_rem: (sh_up.weight.offset & 15) as u32,
        sh_sgate_rem: (sh_sgate.weight.offset & 15) as u32,
        gx_inter,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, router_logits, 1);
        bind_slice(enc, BufSlice::at(sw_gate.weight.buf, sw_gate.weight.offset & !15), 2);
        bind_slice(enc, sw_gate.scales, 3);
        bind_slice(enc, sw_gate.biases, 4);
        bind_slice(enc, BufSlice::at(sw_up.weight.buf, sw_up.weight.offset & !15), 5);
        bind_slice(enc, sw_up.scales, 6);
        bind_slice(enc, sw_up.biases, 7);
        bind_slice(enc, BufSlice::at(sh_gate.weight.buf, sh_gate.weight.offset & !15), 8);
        bind_slice(enc, sh_gate.scales, 9);
        bind_slice(enc, sh_gate.biases, 10);
        bind_slice(enc, BufSlice::at(sh_up.weight.buf, sh_up.weight.offset & !15), 11);
        bind_slice(enc, sh_up.scales, 12);
        bind_slice(enc, sh_up.biases, 13);
        bind_slice(enc, BufSlice::at(sh_sgate.weight.buf, sh_sgate.weight.offset & !15), 14);
        bind_slice(enc, sh_sgate.scales, 15);
        bind_slice(enc, sh_sgate.biases, 16);
        bind_slice(enc, moe_inter, 17);
        bind_slice(enc, shared_inter, 18);
        bind_slice(enc, shared_gate_sig, 19);
        bind_slice(enc, topk_ids_out, 20);
        bind_slice(enc, topk_weights_out, 21);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<FusedMoeRouterGateUpParams>(),
            22,
        );
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx_inter as usize + 1, top_k as usize + 1, 1),
            sz(64, 1, 1),
        );
    }
}

pub fn encode_qwen4_argmax_f32(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: BufSlice<'_>,
    part_val: BufSlice<'_>,
    part_id: BufSlice<'_>,
    part_nan: BufSlice<'_>,
    out_res: BufSlice<'_>,
    vocab_size: u32,
) {
    let pso1 = ctx.pipeline("qwen4_argmax_stage1_f32");
    let pso2 = ctx.pipeline("qwen4_argmax_stage2_f32");
    unsafe {
        enc.setComputePipelineState(pso1);
        bind_slice(enc, logits, 0);
        bind_slice(enc, part_val, 1);
        bind_slice(enc, part_id, 2);
        bind_slice(enc, part_nan, 3);
        set_u32(enc, vocab_size, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(256, 1, 1), sz(256, 1, 1));

        enc.setComputePipelineState(pso2);
        bind_slice(enc, part_val, 0);
        bind_slice(enc, part_id, 1);
        bind_slice(enc, part_nan, 2);
        bind_slice(enc, out_res, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(1, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_argmax_batch_f32(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: BufSlice<'_>,
    part_val: BufSlice<'_>,
    part_id: BufSlice<'_>,
    part_nan: BufSlice<'_>,
    out_res: BufSlice<'_>,
    vocab_size: u32,
    seq_len: u32,
) {
    let pso1 = ctx.pipeline("qwen4_argmax_stage1_batch_f32");
    let pso2 = ctx.pipeline("qwen4_argmax_stage2_batch_f32");
    unsafe {
        enc.setComputePipelineState(pso1);
        bind_slice(enc, logits, 0);
        bind_slice(enc, part_val, 1);
        bind_slice(enc, part_id, 2);
        bind_slice(enc, part_nan, 3);
        set_u32(enc, vocab_size, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(256, seq_len as usize, 1), sz(256, 1, 1));

        enc.setComputePipelineState(pso2);
        bind_slice(enc, part_val, 0);
        bind_slice(enc, part_id, 1);
        bind_slice(enc, part_nan, 2);
        bind_slice(enc, out_res, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(1, seq_len as usize, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_deltanet_state_replay(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    qkv_conv: BufSlice<'_>,
    a_in: BufSlice<'_>,
    b_in: BufSlice<'_>,
    a_log_bf16: BufSlice<'_>,
    dt_bias_bf16: BufSlice<'_>,
    shadow_state: BufSlice<'_>,
    state_out: BufSlice<'_>,
    num_k_heads: u32,
    num_v_heads: u32,
    head_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_deltanet_state_replay_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, qkv_conv, 0);
        bind_slice(enc, a_in, 1);
        bind_slice(enc, b_in, 2);
        bind_slice(enc, a_log_bf16, 3);
        bind_slice(enc, dt_bias_bf16, 4);
        bind_slice(enc, shadow_state, 5);
        bind_slice(enc, state_out, 6);
        set_u32(enc, num_k_heads, 7);
        set_u32(enc, num_v_heads, 8);
        set_u32(enc, head_dim, 9);
        set_u32(enc, seq_len, 10);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(num_v_heads as usize, 1, 1), sz(256, 1, 1));
    }
}

#[repr(C)]
struct DedupMoeGateUpParams {
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    gate_rem: u32,
    up_rem: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_dedup_gate_up_silu_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    moe_inter: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    max_tiles: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_dedup_gate_up_silu_q4");
    let params = DedupMoeGateUpParams {
        in_dim,
        inter_dim,
        top_k,
        gate_rem: (gate.weight.offset & 15) as u32,
        up_rem: (up.weight.offset & 15) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, sorted_tok, 1);
        bind_slice(enc, sorted_slot, 2);
        bind_slice(enc, tile_meta, 3);
        bind_slice(enc, num_tiles, 4);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !15), 5);
        bind_slice(enc, gate.scales, 6);
        bind_slice(enc, gate.biases, 7);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !15), 8);
        bind_slice(enc, up.scales, 9);
        bind_slice(enc, up.biases, 10);
        bind_slice(enc, moe_inter, 11);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<DedupMoeGateUpParams>(),
            12,
        );
        let gx = (inter_dim as usize).div_ceil(8);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, max_tiles as usize, 1), sz(64, 1, 1));
    }
}

#[repr(C)]
struct DedupMoeDownParams {
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    down_rem: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_dedup_down_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_inter: BufSlice<'_>,
    topk_weights: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles: BufSlice<'_>,
    down: MlxAffineWeight<'_>,
    moe_down_partials: BufSlice<'_>,
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    max_tiles: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_dedup_down_q4");
    let params = DedupMoeDownParams {
        inter_dim,
        out_dim,
        top_k,
        down_rem: (down.weight.offset & 15) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_inter, 0);
        bind_slice(enc, topk_weights, 1);
        bind_slice(enc, sorted_tok, 2);
        bind_slice(enc, sorted_slot, 3);
        bind_slice(enc, tile_meta, 4);
        bind_slice(enc, num_tiles, 5);
        bind_slice(enc, BufSlice::at(down.weight.buf, down.weight.offset & !15), 6);
        bind_slice(enc, down.scales, 7);
        bind_slice(enc, down.biases, 8);
        bind_slice(enc, moe_down_partials, 9);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<DedupMoeDownParams>(),
            10,
        );
        let gx = (out_dim as usize).div_ceil(16);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, max_tiles as usize, 1), sz(64, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_shared_gate_up_silu_batch_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    sgate: MlxAffineWeight<'_>,
    shared_inter: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_shared_gate_up_silu_batch_q4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !15), 1);
        bind_slice(enc, gate.scales, 2);
        bind_slice(enc, gate.biases, 3);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !15), 4);
        bind_slice(enc, up.scales, 5);
        bind_slice(enc, up.biases, 6);
        bind_slice(enc, BufSlice::at(sgate.weight.buf, sgate.weight.offset & !15), 7);
        bind_slice(enc, sgate.scales, 8);
        bind_slice(enc, sgate.biases, 9);
        bind_slice(enc, shared_inter, 10);
        bind_slice(enc, shared_gate_sig, 11);
        set_u32(enc, in_dim, 12);
        set_u32(enc, inter_dim, 13);
        set_u32(enc, seq_len, 14);
        set_u32(enc, (gate.weight.offset & 15) as u32, 15);
        set_u32(enc, (up.weight.offset & 15) as u32, 16);
        set_u32(enc, (sgate.weight.offset & 15) as u32, 17);
        let gx = (inter_dim as usize).div_ceil(8) + 1;
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(64, 1, 1));
    }
}

pub fn encode_qwen4_moe_reduce_partials_and_shared_f32(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_down_partials: BufSlice<'_>,
    shared_out: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    branch_out: BufSlice<'_>,
    hidden_size: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_moe_reduce_partials_f32_and_shared");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_down_partials, 0);
        bind_slice(enc, shared_out, 1);
        bind_slice(enc, shared_gate_sig, 2);
        bind_slice(enc, branch_out, 3);
        set_u32(enc, hidden_size, 4);
        set_u32(enc, top_k, 5);
        set_u32(enc, seq_len, 6);
        let gx = ((hidden_size / 4) as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(256, 1, 1));
    }
}

pub fn encode_qwen4_copy_f32(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    src: BufSlice<'_>,
    dst: BufSlice<'_>,
    n_floats: usize,
) {
    debug_assert_eq!(n_floats % 4, 0);
    let n_vec4 = (n_floats / 4) as u32;
    let pso = ctx.pipeline("qwen4_copy_f32_vec4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, src, 0);
        bind_slice(enc, dst, 1);
        set_u32(enc, n_vec4, 2);
        let gx = (n_vec4 as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(256, 1, 1));
    }
}

/// Encode embedding lookup directly from a GPU-resident token ID buffer (`argmax_out[0]`),
/// eliminating CPU readback between chained decode command buffers (P0-3).
#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_embed_hc_from_gpu_tok(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    gpu_tok_buf: BufSlice<'_>,
    w: MlxAffineWeight<'_>,
    out_hyper: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    vocab_size: u32,
) {
    let pso = ctx.pipeline("qwen4_embed_mlx_affine_hc_from_gpu_tok");
    // SAFETY: buffers remain live for command buffer execution; scalar args are stack values.
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, gpu_tok_buf, 0);
        bind_slice(enc, w.weight, 1);
        bind_slice(enc, w.scales, 2);
        bind_slice(enc, w.biases, 3);
        bind_slice(enc, out_hyper, 4);
        set_u32(enc, hidden_size, 5);
        set_u32(enc, hc_count, 6);
        set_u32(enc, w.bits, 7);
        set_u32(enc, w.group_size, 8);
        set_u32(enc, vocab_size, 9);
        let gx = (hidden_size as usize).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, 1, 1), sz(256, 1, 1));
    }
}

/// Encode 2-pass GPU softmax temperature sampling, writing `[token_id, prob_bits, has_nan, 0]`
/// into `out_u32` (16 bytes instead of CPU scanning 248K floats!) (P0-3 #3 & P2-1).
#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_sample_logits_f32(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: BufSlice<'_>,
    part_max: BufSlice<'_>,
    part_sum: BufSlice<'_>,
    part_nan: BufSlice<'_>,
    out_u32: BufSlice<'_>,
    vocab_size: u32,
    temperature: f32,
    uniform_u: f32,
) {
    let inv_temp = 1.0f32 / temperature.max(1e-6);
    let p1 = ctx.pipeline("qwen4_sample_logits_pass1_f32");
    let p2 = ctx.pipeline("qwen4_sample_logits_pass2_f32");
    // SAFETY: buffers remain live for command buffer execution; scalar args are stack values.
    unsafe {
        enc.setComputePipelineState(p1);
        bind_slice(enc, logits, 0);
        bind_slice(enc, part_max, 1);
        bind_slice(enc, part_sum, 2);
        bind_slice(enc, part_nan, 3);
        set_u32(enc, vocab_size, 4);
        set_f32(enc, inv_temp, 5);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(256, 1, 1), sz(256, 1, 1));

        enc.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);

        enc.setComputePipelineState(p2);
        bind_slice(enc, logits, 0);
        bind_slice(enc, part_max, 1);
        bind_slice(enc, part_sum, 2);
        bind_slice(enc, part_nan, 3);
        bind_slice(enc, out_u32, 4);
        set_u32(enc, vocab_size, 5);
        set_f32(enc, inv_temp, 6);
        set_f32(enc, uniform_u, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(1, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_and_shared_gate_up_silu_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    topk_ids: BufSlice<'_>,
    sw_gate: MlxAffineWeight<'_>,
    sw_up: MlxAffineWeight<'_>,
    sh_gate: MlxAffineWeight<'_>,
    sh_up: MlxAffineWeight<'_>,
    sh_sgate: MlxAffineWeight<'_>,
    moe_inter: BufSlice<'_>,
    shared_inter: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_and_shared_gate_up_silu_q4");
    let params = FusedMoeGateUpParams {
        in_dim,
        inter_dim,
        top_k,
        seq_len,
        sw_gate_rem: (sw_gate.weight.offset & 15) as u32,
        sw_up_rem: (sw_up.weight.offset & 15) as u32,
        sh_gate_rem: (sh_gate.weight.offset & 15) as u32,
        sh_up_rem: (sh_up.weight.offset & 15) as u32,
        sh_sgate_rem: (sh_sgate.weight.offset & 15) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, topk_ids, 1);
        bind_slice(enc, BufSlice::at(sw_gate.weight.buf, sw_gate.weight.offset & !15), 2);
        bind_slice(enc, sw_gate.scales, 3);
        bind_slice(enc, sw_gate.biases, 4);
        bind_slice(enc, BufSlice::at(sw_up.weight.buf, sw_up.weight.offset & !15), 5);
        bind_slice(enc, sw_up.scales, 6);
        bind_slice(enc, sw_up.biases, 7);
        bind_slice(enc, BufSlice::at(sh_gate.weight.buf, sh_gate.weight.offset & !15), 8);
        bind_slice(enc, sh_gate.scales, 9);
        bind_slice(enc, sh_gate.biases, 10);
        bind_slice(enc, BufSlice::at(sh_up.weight.buf, sh_up.weight.offset & !15), 11);
        bind_slice(enc, sh_up.scales, 12);
        bind_slice(enc, sh_up.biases, 13);
        bind_slice(enc, BufSlice::at(sh_sgate.weight.buf, sh_sgate.weight.offset & !15), 14);
        bind_slice(enc, sh_sgate.scales, 15);
        bind_slice(enc, sh_sgate.biases, 16);
        bind_slice(enc, moe_inter, 17);
        bind_slice(enc, shared_inter, 18);
        bind_slice(enc, shared_gate_sig, 19);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<FusedMoeGateUpParams>(),
            20,
        );
        let gx = (inter_dim as usize).div_ceil(8);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, (top_k + 2) as usize, seq_len as usize),
            sz(64, 1, 1),
        );
    }
}

#[repr(C)]
struct FusedMoeDownParams {
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    seq_len: u32,
    sw_down_rem: u32,
    sh_down_rem: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_and_shared_down_accum_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_inter: BufSlice<'_>,
    topk_ids: BufSlice<'_>,
    topk_weights: BufSlice<'_>,
    sw_down: MlxAffineWeight<'_>,
    shared_inter: BufSlice<'_>,
    shared_gate_sig: BufSlice<'_>,
    sh_down: MlxAffineWeight<'_>,
    branch_out: BufSlice<'_>,
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_and_shared_down_accum_q4");
    let params = FusedMoeDownParams {
        inter_dim,
        out_dim,
        top_k,
        seq_len,
        sw_down_rem: (sw_down.weight.offset & 15) as u32,
        sh_down_rem: (sh_down.weight.offset & 15) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_inter, 0);
        bind_slice(enc, topk_ids, 1);
        bind_slice(enc, topk_weights, 2);
        bind_slice(enc, BufSlice::at(sw_down.weight.buf, sw_down.weight.offset & !15), 3);
        bind_slice(enc, sw_down.scales, 4);
        bind_slice(enc, sw_down.biases, 5);
        bind_slice(enc, shared_inter, 6);
        bind_slice(enc, shared_gate_sig, 7);
        bind_slice(enc, BufSlice::at(sh_down.weight.buf, sh_down.weight.offset & !15), 8);
        bind_slice(enc, sh_down.scales, 9);
        bind_slice(enc, sh_down.biases, 10);
        bind_slice(enc, branch_out, 11);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<FusedMoeDownParams>(),
            12,
        );
        let gx = (out_dim as usize).div_ceil(4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(96, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_moe_build_expert_tiles(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    topk_ids: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles_out: BufSlice<'_>,
    num_experts: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_moe_build_expert_tiles");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, topk_ids, 0);
        bind_slice(enc, sorted_tok, 1);
        bind_slice(enc, sorted_slot, 2);
        bind_slice(enc, tile_meta, 3);
        bind_slice(enc, num_tiles_out, 4);
        set_u32(enc, num_experts, 5);
        set_u32(enc, top_k, 6);
        set_u32(enc, seq_len, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(1, 1, 1), sz(256, 1, 1));
    }
}

#[repr(C)]
struct GroupedMoeGateUpParams {
    in_dim: u32,
    inter_dim: u32,
    group_size: u32,
    top_k: u32,
    gate_bit_shift: u32,
    up_bit_shift: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_gate_up_silu_grouped_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    moe_inter: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    max_tiles: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_gate_up_silu_grouped_q4");
    let params = GroupedMoeGateUpParams {
        in_dim,
        inter_dim,
        group_size: gate.group_size,
        top_k,
        gate_bit_shift: ((gate.weight.offset & 3) * 8) as u32,
        up_bit_shift: ((up.weight.offset & 3) * 8) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, sorted_tok, 1);
        bind_slice(enc, sorted_slot, 2);
        bind_slice(enc, tile_meta, 3);
        bind_slice(enc, num_tiles, 4);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !3), 5);
        bind_slice(enc, gate.scales, 6);
        bind_slice(enc, gate.biases, 7);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !3), 8);
        bind_slice(enc, up.scales, 9);
        bind_slice(enc, up.biases, 10);
        bind_slice(enc, moe_inter, 11);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<GroupedMoeGateUpParams>(),
            12,
        );
        let gx = (inter_dim as usize).div_ceil(32);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, max_tiles as usize, 1),
            sz(128, 1, 1),
        );
    }
}

#[repr(C)]
struct Fused4MmaParams {
    in_dim: u32,
    seq_len: u32,
    group_size: u32,
    gx0: u32,
    gx1: u32,
    gx2: u32,
    gx3: u32,
    n0_dim: u32,
    n1_dim: u32,
    n2_dim: u32,
    n3_dim: u32,
    sh0: u32,
    sh1: u32,
    sh2: u32,
    sh3: u32,
    _pad: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_matmul_mlx_q4_mma32x64_fused4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    w0: MlxAffineWeight<'_>,
    y0: BufSlice<'_>,
    n0_dim: u32,
    w1: MlxAffineWeight<'_>,
    y1: BufSlice<'_>,
    n1_dim: u32,
    w2: MlxAffineWeight<'_>,
    y2: BufSlice<'_>,
    n2_dim: u32,
    w3: MlxAffineWeight<'_>,
    y3: BufSlice<'_>,
    n3_dim: u32,
    in_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_matmul_mlx_q4_mma32x64_fused4");
    let gx0 = n0_dim.div_ceil(64);
    let gx1 = n1_dim.div_ceil(64);
    let gx2 = n2_dim.div_ceil(64);
    let gx3 = n3_dim.div_ceil(64);
    let params = Fused4MmaParams {
        in_dim,
        seq_len,
        group_size: w0.group_size,
        gx0,
        gx1,
        gx2,
        gx3,
        n0_dim,
        n1_dim,
        n2_dim,
        n3_dim,
        sh0: ((w0.weight.offset & 3) * 8) as u32,
        sh1: ((w1.weight.offset & 3) * 8) as u32,
        sh2: ((w2.weight.offset & 3) * 8) as u32,
        sh3: ((w3.weight.offset & 3) * 8) as u32,
        _pad: 0,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, BufSlice::at(w0.weight.buf, w0.weight.offset & !3), 1);
        bind_slice(enc, w0.scales, 2);
        bind_slice(enc, w0.biases, 3);
        bind_slice(enc, y0, 4);
        bind_slice(enc, BufSlice::at(w1.weight.buf, w1.weight.offset & !3), 5);
        bind_slice(enc, w1.scales, 6);
        bind_slice(enc, w1.biases, 7);
        bind_slice(enc, y1, 8);
        bind_slice(enc, BufSlice::at(w2.weight.buf, w2.weight.offset & !3), 9);
        bind_slice(enc, w2.scales, 10);
        bind_slice(enc, w2.biases, 11);
        bind_slice(enc, y2, 12);
        bind_slice(enc, BufSlice::at(w3.weight.buf, w3.weight.offset & !3), 13);
        bind_slice(enc, w3.scales, 14);
        bind_slice(enc, w3.biases, 15);
        bind_slice(enc, y3, 16);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<Fused4MmaParams>(),
            17,
        );
        let n_tiles = (gx0 + gx1 + gx2 + gx3) as usize;
        let m_tiles = (seq_len as usize).div_ceil(64);
        // M-inner L2 swizzle + TG=128 (4 SGs x 32x32 zero-spill half8x8, 0x6400 2-lanes/row!)
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(m_tiles, n_tiles, 1), sz(128, 1, 1));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeltaNetWyParams {
    num_k_heads: u32,
    num_v_heads: u32,
    head_dim: u32,
    seq_len: u32,
    num_chunks: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_deltanet_chunk_wy(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    qkv_conv: BufSlice<'_>,
    a_in: BufSlice<'_>,
    b_in: BufSlice<'_>,
    z_in: BufSlice<'_>,
    a_log_bf16: BufSlice<'_>,
    dt_bias_bf16: BufSlice<'_>,
    norm_w_bf16: BufSlice<'_>,
    state: BufSlice<'_>,
    wy_qg: BufSlice<'_>,
    wy_kdecay: BufSlice<'_>,
    wy_w: BufSlice<'_>,
    wy_u_raw: BufSlice<'_>,
    wy_m: BufSlice<'_>,
    wy_g_end: BufSlice<'_>,
    o_raw: BufSlice<'_>,
    out: BufSlice<'_>,
    num_k_heads: u32,
    num_v_heads: u32,
    head_dim: u32,
    seq_len: u32,
    eps: f32,
    gate_is_sigmoid: bool,
) {
    debug_assert_eq!(head_dim, 128);
    let num_chunks = seq_len.div_ceil(32);
    let params = DeltaNetWyParams {
        num_k_heads,
        num_v_heads,
        head_dim,
        seq_len,
        num_chunks,
    };

    // 1. Parallel WY prep across `(num_chunks, num_v_heads)`
    let prep_pso = ctx.pipeline("qwen4_deltanet_chunk_wy_prep");
    unsafe {
        enc.setComputePipelineState(prep_pso);
        bind_slice(enc, qkv_conv, 0);
        bind_slice(enc, a_in, 1);
        bind_slice(enc, b_in, 2);
        bind_slice(enc, a_log_bf16, 3);
        bind_slice(enc, dt_bias_bf16, 4);
        bind_slice(enc, wy_qg, 5);
        bind_slice(enc, wy_kdecay, 6);
        bind_slice(enc, wy_w, 7);
        bind_slice(enc, wy_u_raw, 8);
        bind_slice(enc, wy_m, 9);
        bind_slice(enc, wy_g_end, 10);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<DeltaNetWyParams>(),
            11,
        );
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_chunks as usize, num_v_heads as usize, 1),
            sz(128, 1, 1),
        );
    }

    // 2. Tensor-core chunk scan across `(num_v_heads, 4)` keeping exact FP32 state on-chip
    let scan_pso = ctx.pipeline("qwen4_deltanet_chunk_wy_scan");
    unsafe {
        enc.setComputePipelineState(scan_pso);
        bind_slice(enc, wy_qg, 0);
        bind_slice(enc, wy_kdecay, 1);
        bind_slice(enc, wy_w, 2);
        bind_slice(enc, wy_u_raw, 3);
        bind_slice(enc, wy_m, 4);
        bind_slice(enc, wy_g_end, 5);
        bind_slice(enc, state, 6);
        bind_slice(enc, o_raw, 7);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<DeltaNetWyParams>(),
            8,
        );
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_v_heads as usize, 8, 1),
            sz(128, 1, 1),
        );
    }

    // 3. Vectorized RMSNormGated over `o_raw` -> `out`
    let norm_pso = ctx.pipeline("qwen4_deltanet_rmsnorm_gated_f32");
    unsafe {
        enc.setComputePipelineState(norm_pso);
        bind_slice(enc, o_raw, 0);
        bind_slice(enc, z_in, 1);
        bind_slice(enc, norm_w_bf16, 2);
        bind_slice(enc, out, 3);
        set_u32(enc, num_v_heads, 4);
        set_u32(enc, seq_len, 5);
        set_f32(enc, eps, 6);
        set_u32(enc, u32::from(gate_is_sigmoid), 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz((num_v_heads as usize).div_ceil(4), seq_len as usize, 1),
            sz(128, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_hc_down_act_mma32x64_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hyper_norm: BufSlice<'_>,
    down: MlxAffineWeight<'_>,
    w_low: BufSlice<'_>,
    inject_out: BufSlice<'_>,
    hc_dim: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_down_act_mma32x64_q4");
    let down_dim = lowrank + if use_combine { hc_count } else { 0 };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, hyper_norm, 0);
        bind_slice(enc, BufSlice::at(down.weight.buf, down.weight.offset & !3), 1);
        bind_slice(enc, down.scales, 2);
        bind_slice(enc, down.biases, 3);
        bind_slice(enc, w_low, 4);
        bind_slice(enc, inject_out, 5);
        set_u32(enc, hc_dim, 6);
        set_u32(enc, lowrank, 7);
        set_u32(enc, hc_count, 8);
        set_u32(enc, u32::from(use_combine), 9);
        set_u32(enc, down.group_size, 10);
        set_u32(enc, seq_len, 11);
        set_u32(enc, ((down.weight.offset & 3) * 8) as u32, 12);
        let n_tiles = (down_dim as usize).div_ceil(64);
        let m_tiles = (seq_len as usize).div_ceil(32);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(n_tiles, m_tiles, 1), sz(128, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_hc_up_mix_mma32x64_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    w_low: BufSlice<'_>,
    hyper_norm: BufSlice<'_>,
    up: MlxAffineWeight<'_>,
    x_mixed: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    lowrank: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_up_mix_mma32x64_q4");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, w_low, 0);
        bind_slice(enc, hyper_norm, 1);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !3), 2);
        bind_slice(enc, up.scales, 3);
        bind_slice(enc, up.biases, 4);
        bind_slice(enc, x_mixed, 5);
        set_u32(enc, hidden_size, 6);
        set_u32(enc, hc_count, 7);
        set_u32(enc, lowrank, 8);
        set_u32(enc, up.group_size, 9);
        set_u32(enc, seq_len, 10);
        set_u32(enc, ((up.weight.offset & 3) * 8) as u32, 11);
        let n_tiles = (hidden_size as usize).div_ceil(64);
        let m_tiles = (seq_len as usize).div_ceil(32);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(n_tiles, m_tiles, 1), sz(128, 1, 1));
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SharedGateUpMmaParams {
    in_dim: u32,
    inter_dim: u32,
    group_size: u32,
    seq_len: u32,
    gate_bit_shift: u32,
    up_bit_shift: u32,
    sgate_bit_shift: u32,
    n_tiles: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_shared_gate_up_silu_mma64x32_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    sgate: MlxAffineWeight<'_>,
    inter_out: BufSlice<'_>,
    shared_gate_raw: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_shared_gate_up_silu_mma64x32_q4");
    let n_tiles = inter_dim.div_ceil(32);
    let params = SharedGateUpMmaParams {
        in_dim,
        inter_dim,
        group_size: gate.group_size,
        seq_len,
        gate_bit_shift: ((gate.weight.offset & 3) * 8) as u32,
        up_bit_shift: ((up.weight.offset & 3) * 8) as u32,
        sgate_bit_shift: ((sgate.weight.offset & 3) * 8) as u32,
        n_tiles,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !3), 1);
        bind_slice(enc, gate.scales, 2);
        bind_slice(enc, gate.biases, 3);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !3), 4);
        bind_slice(enc, up.scales, 5);
        bind_slice(enc, up.biases, 6);
        bind_slice(enc, BufSlice::at(sgate.weight.buf, sgate.weight.offset & !3), 7);
        bind_slice(enc, sgate.scales, 8);
        bind_slice(enc, sgate.biases, 9);
        bind_slice(enc, inter_out, 10);
        bind_slice(enc, shared_gate_raw, 11);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<SharedGateUpMmaParams>(),
            12,
        );
        let m_tiles = (seq_len as usize).div_ceil(64);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(m_tiles, (n_tiles + 1) as usize, 1),
            sz(128, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_group_rms_norm_f16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    out_f16: BufSlice<'_>,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_group_rms_norm_f16");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, w_bf16, 1);
        bind_slice(enc, out_f16, 2);
        set_u32(enc, group_size, 3);
        set_u32(enc, num_groups, 4);
        set_f32(enc, eps, 5);
        set_u32(enc, u32::from(fold_one), 6);
        set_u32(enc, seq_len, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_groups as usize, seq_len as usize, 1),
            sz(256, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_hc_inject_and_group_rms_norm_f16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hyper: BufSlice<'_>,
    branch: BufSlice<'_>,
    inject_w: BufSlice<'_>,
    w_bf16: BufSlice<'_>,
    hyper_norm_f16: BufSlice<'_>,
    group_size: u32,
    num_groups: u32,
    eps: f32,
    fold_one: bool,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_hc_inject_and_group_rms_norm_f16");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, hyper, 0);
        bind_slice(enc, branch, 1);
        bind_slice(enc, inject_w, 2);
        bind_slice(enc, w_bf16, 3);
        bind_slice(enc, hyper_norm_f16, 4);
        set_u32(enc, group_size, 5);
        set_u32(enc, num_groups, 6);
        set_f32(enc, eps, 7);
        set_u32(enc, u32::from(fold_one), 8);
        set_u32(enc, seq_len, 9);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(num_groups as usize, seq_len as usize, 1),
            sz(256, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_moe_build_expert_tiles_bm64(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    topk_ids: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles_out: BufSlice<'_>,
    num_experts: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_moe_build_expert_tiles_bm64");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, topk_ids, 0);
        bind_slice(enc, sorted_tok, 1);
        bind_slice(enc, sorted_slot, 2);
        bind_slice(enc, tile_meta, 3);
        bind_slice(enc, num_tiles_out, 4);
        set_u32(enc, num_experts, 5);
        set_u32(enc, top_k, 6);
        set_u32(enc, seq_len, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(1, 1, 1), sz(256, 1, 1));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_gate_up_silu_grouped_bm64_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles: BufSlice<'_>,
    gate: MlxAffineWeight<'_>,
    up: MlxAffineWeight<'_>,
    moe_inter: BufSlice<'_>,
    in_dim: u32,
    inter_dim: u32,
    top_k: u32,
    max_tiles: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_gate_up_silu_grouped_bm64_q4");
    let params = GroupedMoeGateUpParams {
        in_dim,
        inter_dim,
        group_size: gate.group_size,
        top_k,
        gate_bit_shift: ((gate.weight.offset & 3) * 8) as u32,
        up_bit_shift: ((up.weight.offset & 3) * 8) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, x, 0);
        bind_slice(enc, sorted_tok, 1);
        bind_slice(enc, sorted_slot, 2);
        bind_slice(enc, tile_meta, 3);
        bind_slice(enc, num_tiles, 4);
        bind_slice(enc, BufSlice::at(gate.weight.buf, gate.weight.offset & !3), 5);
        bind_slice(enc, gate.scales, 6);
        bind_slice(enc, gate.biases, 7);
        bind_slice(enc, BufSlice::at(up.weight.buf, up.weight.offset & !3), 8);
        bind_slice(enc, up.scales, 9);
        bind_slice(enc, up.biases, 10);
        bind_slice(enc, moe_inter, 11);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<GroupedMoeGateUpParams>(),
            12,
        );
        let gx = (inter_dim as usize).div_ceil(32);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, max_tiles as usize, 1),
            sz(128, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_down_grouped_bm64_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_inter: BufSlice<'_>,
    topk_weights: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles: BufSlice<'_>,
    down: MlxAffineWeight<'_>,
    moe_down_partials: BufSlice<'_>,
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    max_tiles: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_down_grouped_bm64_q4");
    let params = GroupedMoeDownParams {
        inter_dim,
        out_dim,
        group_size: down.group_size,
        top_k,
        down_bit_shift: ((down.weight.offset & 3) * 8) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_inter, 0);
        bind_slice(enc, topk_weights, 1);
        bind_slice(enc, sorted_tok, 2);
        bind_slice(enc, sorted_slot, 3);
        bind_slice(enc, tile_meta, 4);
        bind_slice(enc, num_tiles, 5);
        bind_slice(enc, BufSlice::at(down.weight.buf, down.weight.offset & !3), 6);
        bind_slice(enc, down.scales, 7);
        bind_slice(enc, down.biases, 8);
        bind_slice(enc, moe_down_partials, 9);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<GroupedMoeDownParams>(),
            10,
        );
        let gx = (out_dim as usize).div_ceil(64);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, max_tiles as usize, 1),
            sz(128, 1, 1),
        );
    }
}

#[repr(C)]
struct GroupedMoeDownParams {
    inter_dim: u32,
    out_dim: u32,
    group_size: u32,
    top_k: u32,
    down_bit_shift: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_switch_moe_down_grouped_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_inter: BufSlice<'_>,
    topk_weights: BufSlice<'_>,
    sorted_tok: BufSlice<'_>,
    sorted_slot: BufSlice<'_>,
    tile_meta: BufSlice<'_>,
    num_tiles: BufSlice<'_>,
    down: MlxAffineWeight<'_>,
    moe_down_partials: BufSlice<'_>,
    inter_dim: u32,
    out_dim: u32,
    top_k: u32,
    max_tiles: u32,
) {
    let pso = ctx.pipeline("qwen4_switch_moe_down_grouped_q4");
    let params = GroupedMoeDownParams {
        inter_dim,
        out_dim,
        group_size: down.group_size,
        top_k,
        down_bit_shift: ((down.weight.offset & 3) * 8) as u32,
    };
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_inter, 0);
        bind_slice(enc, topk_weights, 1);
        bind_slice(enc, sorted_tok, 2);
        bind_slice(enc, sorted_slot, 3);
        bind_slice(enc, tile_meta, 4);
        bind_slice(enc, num_tiles, 5);
        bind_slice(enc, BufSlice::at(down.weight.buf, down.weight.offset & !3), 6);
        bind_slice(enc, down.scales, 7);
        bind_slice(enc, down.biases, 8);
        bind_slice(enc, moe_down_partials, 9);
        enc.setBytes_length_atIndex(
            NonNull::from(&params).cast(),
            std::mem::size_of::<GroupedMoeDownParams>(),
            10,
        );
        let gx = (out_dim as usize).div_ceil(64);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, max_tiles as usize, 1),
            sz(128, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_qwen4_moe_reduce_partials_and_shared(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    moe_down_partials: BufSlice<'_>,
    shared_out: BufSlice<'_>,
    shared_gate_raw: BufSlice<'_>,
    branch_out: BufSlice<'_>,
    out_dim: u32,
    top_k: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("qwen4_moe_reduce_partials_and_shared_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, moe_down_partials, 0);
        bind_slice(enc, shared_out, 1);
        bind_slice(enc, shared_gate_raw, 2);
        bind_slice(enc, branch_out, 3);
        set_u32(enc, out_dim, 4);
        set_u32(enc, top_k, 5);
        set_u32(enc, seq_len, 6);
        let gx = ((out_dim as usize) / 4).div_ceil(64);
        enc.dispatchThreadgroups_threadsPerThreadgroup(sz(gx, seq_len as usize, 1), sz(64, 1, 1));
    }
}

pub fn encode_qwen4_mtp_add_embed_broadcast(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hyper: BufSlice<'_>,
    emb: BufSlice<'_>,
    hidden_size: u32,
    hc_count: u32,
    seq_len: u32,
) {
    assert_eq!(hidden_size % 4, 0, "hidden_size must be divisible by 4 for float4 broadcast add");
    let pso = ctx.pipeline("qwen4_mtp_add_embed_broadcast_f32");
    unsafe {
        enc.setComputePipelineState(pso);
        bind_slice(enc, hyper, 0);
        bind_slice(enc, emb, 1);
        set_u32(enc, hidden_size, 2);
        set_u32(enc, hc_count, 3);
        set_u32(enc, seq_len, 4);
        let gx = ((hidden_size as usize) / 4).div_ceil(256);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            sz(gx, hc_count as usize, seq_len as usize),
            sz(256, 1, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    fn run_once(ctx: &MetalContext, f: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>)) {
        let cb = ctx.queue.commandBuffer().expect("commandBuffer");
        let enc = cb.computeCommandEncoder().expect("computeCommandEncoder");
        f(&enc);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
    }

    #[test]
    fn test_qwen4_mlx_q4_matmul_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let in_dim = 128usize;
        let out_dim = 12usize;
        let seq_len = 3usize;
        let gs = 64usize;

        let mut x_buf = ctx.alloc_buffer(seq_len * in_dim * 4).unwrap();
        let mut w_buf = ctx.alloc_buffer(out_dim * (in_dim / 8) * 4).unwrap();
        let mut s_buf = ctx.alloc_buffer(out_dim * (in_dim / gs) * 2).unwrap();
        let mut b_buf = ctx.alloc_buffer(out_dim * (in_dim / gs) * 2).unwrap();
        let y_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();

        let x = x_buf.as_mut_slice::<f32>();
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i % 19) as f32 - 9.0) * 0.13;
        }
        let w = w_buf.as_mut_slice::<u32>();
        for (i, v) in w.iter_mut().enumerate() {
            *v = 0x1234_5678u32.wrapping_add((i as u32).wrapping_mul(0x0102_0304));
        }
        let s = s_buf.as_mut_slice::<u16>();
        let b = b_buf.as_mut_slice::<u16>();
        for i in 0..s.len() {
            s[i] = bf16::from_f32(0.05 + (i % 5) as f32 * 0.02).to_bits();
            b[i] = bf16::from_f32(-0.4 + (i % 3) as f32 * 0.15).to_bits();
        }

        run_once(&ctx, |enc| {
            encode_qwen4_matmul_mlx(
                &ctx,
                enc,
                BufSlice::whole(&x_buf),
                MlxAffineWeight {
                    weight: BufSlice::whole(&w_buf),
                    scales: BufSlice::whole(&s_buf),
                    biases: BufSlice::whole(&b_buf),
                    bits: 4,
                    group_size: gs as u32,
                },
                BufSlice::whole(&y_buf),
                in_dim as u32,
                out_dim as u32,
                seq_len as u32,
            );
        });

        // CPU FP32 reference
        let x_ref = x_buf.as_slice::<f32>();
        let w_ref = w_buf.as_slice::<u32>();
        let s_ref = s_buf.as_slice::<u16>();
        let b_ref = b_buf.as_slice::<u16>();
        let y_gpu = y_buf.as_slice::<f32>();

        let mut max_err = 0.0f32;
        for t in 0..seq_len {
            for r in 0..out_dim {
                let mut acc = 0.0f32;
                for c in 0..in_dim {
                    let word = w_ref[r * (in_dim / 8) + c / 8];
                    let nib = ((word >> ((c % 8) * 4)) & 0xF) as f32;
                    let g = c / gs;
                    let sc = bf16::from_bits(s_ref[r * (in_dim / gs) + g]).to_f32();
                    let bi = bf16::from_bits(b_ref[r * (in_dim / gs) + g]).to_f32();
                    acc += x_ref[t * in_dim + c] * (nib * sc + bi);
                }
                max_err = max_err.max((acc - y_gpu[t * out_dim + r]).abs());
            }
        }
        assert!(max_err < 1e-4, "MLX Q4 matmul max_err={max_err}");
    }

    #[test]
    fn test_qwen4_deltanet_recurrence_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let nk = 2usize;
        let nv = 4usize;
        let hd = 128usize;
        let seq = 5usize;
        let kdim = nk * hd;
        let vdim = nv * hd;
        let cdim = 2 * kdim + vdim;

        let mut qkv_buf = ctx.alloc_buffer(seq * cdim * 4).unwrap();
        let mut a_buf = ctx.alloc_buffer(seq * nv * 4).unwrap();
        let mut b_buf = ctx.alloc_buffer(seq * nv * 4).unwrap();
        let mut z_buf = ctx.alloc_buffer(seq * vdim * 4).unwrap();
        let mut alog_buf = ctx.alloc_buffer(nv * 2).unwrap();
        let mut dt_buf = ctx.alloc_buffer(nv * 2).unwrap();
        let mut nw_buf = ctx.alloc_buffer(hd * 2).unwrap();
        let mut state_buf = ctx.alloc_buffer(nv * hd * hd * 4).unwrap();
        let out_buf = ctx.alloc_buffer(seq * vdim * 4).unwrap();

        for (i, v) in qkv_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 37 % 101) as f32 - 50.0) * 0.03;
        }
        for (i, v) in a_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = -0.5 + (i % 7) as f32 * 0.2;
        }
        for (i, v) in b_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = -0.3 + (i % 5) as f32 * 0.25;
        }
        for (i, v) in z_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 17 % 41) as f32 - 20.0) * 0.1;
        }
        for (i, v) in alog_buf.as_mut_slice::<u16>().iter_mut().enumerate() {
            *v = bf16::from_f32(-1.2 + i as f32 * 0.3).to_bits();
        }
        for (i, v) in dt_buf.as_mut_slice::<u16>().iter_mut().enumerate() {
            *v = bf16::from_f32(0.5 + i as f32 * 0.1).to_bits();
        }
        for (i, v) in nw_buf.as_mut_slice::<u16>().iter_mut().enumerate() {
            *v = bf16::from_f32(0.8 + (i % 9) as f32 * 0.05).to_bits();
        }
        state_buf.as_mut_slice::<f32>().fill(0.0);

        run_once(&ctx, |enc| {
            encode_qwen4_deltanet_recurrence(
                &ctx,
                enc,
                BufSlice::whole(&qkv_buf),
                BufSlice::whole(&a_buf),
                BufSlice::whole(&b_buf),
                BufSlice::whole(&z_buf),
                BufSlice::whole(&alog_buf),
                BufSlice::whole(&dt_buf),
                BufSlice::whole(&nw_buf),
                BufSlice::whole(&state_buf),
                BufSlice::whole(&out_buf),
                nk as u32,
                nv as u32,
                hd as u32,
                seq as u32,
                1e-6,
                true,
            );
        });

        // CPU FP32 reference
        let qkv = qkv_buf.as_slice::<f32>();
        let a_s = a_buf.as_slice::<f32>();
        let b_s = b_buf.as_slice::<f32>();
        let z_s = z_buf.as_slice::<f32>();
        let alog = alog_buf.as_slice::<u16>();
        let dtb = dt_buf.as_slice::<u16>();
        let nw = nw_buf.as_slice::<u16>();
        let out_gpu = out_buf.as_slice::<f32>();

        let mut max_err = 0.0f32;
        for hv in 0..nv {
            let hk = hv / (nv / nk);
            let mut st = vec![0.0f32; hd * hd];
            let a_exp = bf16::from_bits(alog[hv]).to_f32().exp();
            let dt = bf16::from_bits(dtb[hv]).to_f32();
            for t in 0..seq {
                let row = &qkv[t * cdim..(t + 1) * cdim];
                let q_raw = &row[hk * hd..(hk + 1) * hd];
                let k_raw = &row[kdim + hk * hd..kdim + (hk + 1) * hd];
                let v_raw = &row[2 * kdim + hv * hd..2 * kdim + (hv + 1) * hd];
                let qn = (q_raw.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let kn = (k_raw.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let q: Vec<f32> = q_raw.iter().map(|x| x / qn / (hd as f32).sqrt()).collect();
                let k: Vec<f32> = k_raw.iter().map(|x| x / kn).collect();

                let x_a = a_s[t * nv + hv] + dt;
                let sp = if x_a > 20.0 { x_a } else { (1.0 + x_a.exp()).ln() };
                let decay = (-a_exp * sp).exp();
                let beta = 1.0 / (1.0 + (-b_s[t * nv + hv]).exp());

                for s_el in &mut st {
                    *s_el *= decay;
                }
                let mut kv_mem = vec![0.0f32; hd];
                for dk in 0..hd {
                    for dv in 0..hd {
                        kv_mem[dv] += st[dk * hd + dv] * k[dk];
                    }
                }
                for dk in 0..hd {
                    for dv in 0..hd {
                        let delta = (v_raw[dv] - kv_mem[dv]) * beta;
                        st[dk * hd + dv] += k[dk] * delta;
                    }
                }
                let mut o = vec![0.0f32; hd];
                for dk in 0..hd {
                    for dv in 0..hd {
                        o[dv] += st[dk * hd + dv] * q[dk];
                    }
                }
                let rms = (o.iter().map(|x| x * x).sum::<f32>() / hd as f32 + 1e-6).sqrt();
                for dv in 0..hd {
                    let zv = z_s[t * vdim + hv * hd + dv];
                    let g = 1.0 / (1.0 + (-zv).exp());
                    let expected = (o[dv] / rms) * bf16::from_bits(nw[dv]).to_f32() * g;
                    let got = out_gpu[t * vdim + hv * hd + dv];
                    max_err = max_err.max((expected - got).abs());
                }
            }
        }
        assert!(max_err < 1e-4, "DeltaNet recurrence max_err={max_err}");
    }

    #[test]
    fn test_qwen4_dilated_conv1d_and_state_update_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let ch = 64usize;
        let k = 4usize;
        let dil = 3usize;
        let state_len = (k - 1) * dil; // 9
        let seq = 5usize;

        let mut x_buf = ctx.alloc_buffer(seq * ch * 4).unwrap();
        let mut st_buf = ctx.alloc_buffer(state_len * ch * 4).unwrap();
        let mut w_buf = ctx.alloc_buffer(ch * k * 2).unwrap();
        let res_buf = ctx.alloc_buffer(seq * ch * 4).unwrap();
        let out_buf = ctx.alloc_buffer(seq * ch * 4).unwrap();

        for (i, v) in x_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 13 % 29) as f32 - 14.0) * 0.1;
        }
        for (i, v) in st_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 7 % 19) as f32 - 9.0) * 0.05;
        }
        for (i, v) in w_buf.as_mut_slice::<u16>().iter_mut().enumerate() {
            *v = bf16::from_f32(0.1 + (i % 4) as f32 * 0.2).to_bits();
        }
        let orig_state = st_buf.as_slice::<f32>().to_vec();

        run_once(&ctx, |enc| {
            encode_qwen4_dilated_conv1d_silu(
                &ctx,
                enc,
                BufSlice::whole(&x_buf),
                BufSlice::whole(&st_buf),
                BufSlice::whole(&w_buf),
                BufSlice::whole(&res_buf),
                BufSlice::whole(&out_buf),
                ch as u32,
                k as u32,
                dil as u32,
                seq as u32,
                false,
            );
            encode_qwen4_update_conv_state(
                &ctx,
                enc,
                BufSlice::whole(&st_buf),
                BufSlice::whole(&x_buf),
                ch as u32,
                state_len as u32,
                seq as u32,
            );
        });

        let x = x_buf.as_slice::<f32>();
        let w = w_buf.as_slice::<u16>();
        let out = out_buf.as_slice::<f32>();
        let mut max_err = 0.0f32;
        for t in 0..seq {
            for c in 0..ch {
                let mut acc = 0.0f32;
                for tap in 0..k {
                    let h = state_len + t - (k - 1 - tap) * dil;
                    let val = if h < state_len {
                        orig_state[h * ch + c]
                    } else {
                        x[(h - state_len) * ch + c]
                    };
                    acc += val * bf16::from_bits(w[c * k + tap]).to_f32();
                }
                let expected = acc / (1.0 + (-acc).exp());
                max_err = max_err.max((expected - out[t * ch + c]).abs());
            }
        }
        assert!(max_err < 1e-4, "Dilated conv1d max_err={max_err}");

        // Verify state shifted properly: last `state_len` rows of [orig_state, x]
        let new_st = st_buf.as_slice::<f32>();
        for i in 0..state_len {
            let src_h = seq + i;
            for c in 0..ch {
                let expected = if src_h < state_len {
                    orig_state[src_h * ch + c]
                } else {
                    x[(src_h - state_len) * ch + c]
                };
                assert!((new_st[i * ch + c] - expected).abs() < 1e-6);
            }
        }

        // Also test fast dilation=1, k=4, seq=20 (multi-tile gy > 1!) AND dilation=3, mode=1 (residual add)!
        for &(test_dil, test_mode) in &[(1usize, false), (3usize, true)] {
            let s_len = (k - 1) * test_dil;
            let seq2 = 20usize;
            let mut x2 = ctx.alloc_buffer(seq2 * ch * 4).unwrap();
            let mut st2 = ctx.alloc_buffer(s_len * ch * 4).unwrap();
            let mut res2 = ctx.alloc_buffer(seq2 * ch * 4).unwrap();
            let mut out2 = ctx.alloc_buffer(seq2 * ch * 4).unwrap();
            for (i, v) in x2.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i * 17 % 31) as f32 - 15.0) * 0.1;
            }
            for (i, v) in st2.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i * 11 % 23) as f32 - 11.0) * 0.05;
            }
            for (i, v) in res2.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i * 5 % 13) as f32 - 6.0) * 0.1;
            }
            for (i, v) in out2.as_mut_slice::<f32>().iter_mut().enumerate() {
                *v = ((i * 3 % 11) as f32 - 5.0) * 0.1;
            }
            let orig_out2 = out2.as_slice::<f32>().to_vec();
            run_once(&ctx, |enc| {
                encode_qwen4_dilated_conv1d_silu(
                    &ctx,
                    enc,
                    BufSlice::whole(&x2),
                    BufSlice::whole(&st2),
                    BufSlice::whole(&w_buf),
                    BufSlice::whole(&res2),
                    BufSlice::whole(&out2),
                    ch as u32,
                    k as u32,
                    test_dil as u32,
                    seq2 as u32,
                    test_mode,
                );
            });
            let x2s = x2.as_slice::<f32>();
            let st2s = st2.as_slice::<f32>();
            let res2s = res2.as_slice::<f32>();
            let out2s = out2.as_slice::<f32>();
            let mut me = 0.0f32;
            for t in 0..seq2 {
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for tap in 0..k {
                        let h = s_len + t - (k - 1 - tap) * test_dil;
                        let val = if h < s_len { st2s[h * ch + c] } else { x2s[(h - s_len) * ch + c] };
                        acc += val * bf16::from_bits(w[c * k + tap]).to_f32();
                    }
                    let act = acc / (1.0 + (-acc).exp());
                    let exp = if test_mode { orig_out2[t * ch + c] + res2s[t * ch + c] + act } else { act };
                    me = me.max((exp - out2s[t * ch + c]).abs());
                }
            }
            assert!(me < 1e-4, "conv1d vec4 dil={test_dil} mode={test_mode} max_err={me}");
        }
    }

    #[test]
    fn test_qwen4_switch_moe_q4_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let num_experts = 16usize;
        let top_k = 4usize;
        let in_dim = 128usize;
        let inter_dim = 64usize;
        let seq = 2usize;
        let gs = 64usize;

        let mut x_buf = ctx.alloc_buffer(seq * in_dim * 4).unwrap();
        let mut ids_buf = ctx.alloc_buffer(seq * top_k * 4).unwrap();
        let mut rw_buf = ctx.alloc_buffer(seq * top_k * 4).unwrap();
        let mut gw_buf = ctx.alloc_buffer(num_experts * inter_dim * (in_dim / 8) * 4).unwrap();
        let mut gs_buf = ctx.alloc_buffer(num_experts * inter_dim * (in_dim / gs) * 2).unwrap();
        let mut gb_buf = ctx.alloc_buffer(num_experts * inter_dim * (in_dim / gs) * 2).unwrap();
        let mut uw_buf = ctx.alloc_buffer(num_experts * inter_dim * (in_dim / 8) * 4).unwrap();
        let mut us_buf = ctx.alloc_buffer(num_experts * inter_dim * (in_dim / gs) * 2).unwrap();
        let mut ub_buf = ctx.alloc_buffer(num_experts * inter_dim * (in_dim / gs) * 2).unwrap();
        let mut dw_buf = ctx.alloc_buffer(num_experts * in_dim * (inter_dim / 8) * 4).unwrap();
        let mut ds_buf = ctx.alloc_buffer(num_experts * in_dim * (inter_dim / gs) * 2).unwrap();
        let mut db_buf = ctx.alloc_buffer(num_experts * in_dim * (inter_dim / gs) * 2).unwrap();
        let inter_buf = ctx.alloc_buffer(seq * top_k * inter_dim * 4).unwrap();
        let out_buf = ctx.alloc_buffer(seq * in_dim * 4).unwrap();

        for (i, v) in x_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i % 13) as f32 - 6.0) * 0.11;
        }
        ids_buf.as_mut_slice::<u32>().copy_from_slice(&[1, 5, 11, 14, 0, 3, 7, 15]);
        rw_buf.as_mut_slice::<f32>().copy_from_slice(&[0.4, 0.3, 0.2, 0.1, 0.5, 0.25, 0.15, 0.1]);

        for (buf, seed) in [(&mut gw_buf, 0x1357_2468u32), (&mut uw_buf, 0x8642_7531), (&mut dw_buf, 0x55AA_33CC)] {
            for (i, v) in buf.as_mut_slice::<u32>().iter_mut().enumerate() {
                *v = seed.wrapping_add((i as u32).wrapping_mul(0x0103_0507));
            }
        }
        for (sb, bb, base) in [(&mut gs_buf, &mut gb_buf, 0.04f32), (&mut us_buf, &mut ub_buf, 0.03), (&mut ds_buf, &mut db_buf, 0.02)] {
            for i in 0..sb.as_slice::<u16>().len() {
                sb.as_mut_slice::<u16>()[i] = bf16::from_f32(base + (i % 4) as f32 * 0.01).to_bits();
                bb.as_mut_slice::<u16>()[i] = bf16::from_f32(-0.3 + (i % 3) as f32 * 0.1).to_bits();
            }
        }

        run_once(&ctx, |enc| {
            encode_qwen4_switch_moe_gate_up_silu_q4(
                &ctx,
                enc,
                BufSlice::whole(&x_buf),
                BufSlice::whole(&ids_buf),
                MlxAffineWeight {
                    weight: BufSlice::whole(&gw_buf),
                    scales: BufSlice::whole(&gs_buf),
                    biases: BufSlice::whole(&gb_buf),
                    bits: 4,
                    group_size: gs as u32,
                },
                MlxAffineWeight {
                    weight: BufSlice::whole(&uw_buf),
                    scales: BufSlice::whole(&us_buf),
                    biases: BufSlice::whole(&ub_buf),
                    bits: 4,
                    group_size: gs as u32,
                },
                BufSlice::whole(&inter_buf),
                in_dim as u32,
                inter_dim as u32,
                top_k as u32,
                seq as u32,
            );
            encode_qwen4_switch_moe_down_accum_q4(
                &ctx,
                enc,
                BufSlice::whole(&inter_buf),
                BufSlice::whole(&ids_buf),
                BufSlice::whole(&rw_buf),
                MlxAffineWeight {
                    weight: BufSlice::whole(&dw_buf),
                    scales: BufSlice::whole(&ds_buf),
                    biases: BufSlice::whole(&db_buf),
                    bits: 4,
                    group_size: gs as u32,
                },
                BufSlice::whole(&out_buf),
                inter_dim as u32,
                in_dim as u32,
                top_k as u32,
                seq as u32,
            );
        });

        let dequant_dot = |x: &[f32], w: &[u32], s: &[u16], b: &[u16], row: usize, k_dim: usize| -> f32 {
            let mut acc = 0.0f32;
            for c in 0..k_dim {
                let word = w[row * (k_dim / 8) + c / 8];
                let q = ((word >> ((c % 8) * 4)) & 0xF) as f32;
                let g = c / gs;
                let sc = bf16::from_bits(s[row * (k_dim / gs) + g]).to_f32();
                let bi = bf16::from_bits(b[row * (k_dim / gs) + g]).to_f32();
                acc += x[c] * (q * sc + bi);
            }
            acc
        };

        let x_s = x_buf.as_slice::<f32>();
        let ids_s = ids_buf.as_slice::<u32>();
        let rw_s = rw_buf.as_slice::<f32>();
        let out_gpu = out_buf.as_slice::<f32>();
        let mut max_err = 0.0f32;
        for t in 0..seq {
            let xt = &x_s[t * in_dim..(t + 1) * in_dim];
            let mut expected = vec![0.0f32; in_dim];
            for k in 0..top_k {
                let e = ids_s[t * top_k + k] as usize;
                let rw = rw_s[t * top_k + k];
                let mut h = vec![0.0f32; inter_dim];
                for r in 0..inter_dim {
                    let g = dequant_dot(xt, gw_buf.as_slice(), gs_buf.as_slice(), gb_buf.as_slice(), e * inter_dim + r, in_dim);
                    let u = dequant_dot(xt, uw_buf.as_slice(), us_buf.as_slice(), ub_buf.as_slice(), e * inter_dim + r, in_dim);
                    h[r] = (g / (1.0 + (-g).exp())) * u;
                }
                for r in 0..in_dim {
                    let d = dequant_dot(&h, dw_buf.as_slice(), ds_buf.as_slice(), db_buf.as_slice(), e * in_dim + r, inter_dim);
                    expected[r] += rw * d;
                }
            }
            for r in 0..in_dim {
                max_err = max_err.max((expected[r] - out_gpu[t * in_dim + r]).abs());
            }
        }
        assert!(max_err < 1e-4, "Switch-MoE Q4 max_err={max_err}");
    }

    #[test]
    fn test_qwen4_qsa_dense_and_sparse_indexer_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let n_heads = 16usize;
        let n_kv = 2usize;
        let hd = 256usize;
        let rot = 64usize;
        let seq = 80usize; // 20 complete blocks of 4 tokens (exercises 3 BKV=32 tiles + online rescale!)
        let idx_nh = 4usize;
        let idx_hd = 128usize;
        let ratio = 4usize;
        let theta = 10_000_000.0f32;

        let mut qg_buf = ctx.alloc_buffer(seq * n_heads * hd * 2 * 4).unwrap();
        let mut k_buf = ctx.alloc_buffer(seq * n_kv * hd * 4).unwrap();
        let mut v_buf = ctx.alloc_buffer(seq * n_kv * hd * 4).unwrap();
        let mut qnw_buf = ctx.alloc_buffer(hd * 2).unwrap();
        let mut knw_buf = ctx.alloc_buffer(hd * 2).unwrap();
        let q_buf = ctx.alloc_buffer(seq * n_heads * hd * 4).unwrap();
        let gate_buf = ctx.alloc_buffer(seq * n_heads * hd * 4).unwrap();
        let kv_k = ctx.alloc_buffer(seq * n_kv * hd * 2).unwrap();
        let kv_v = ctx.alloc_buffer(seq * n_kv * hd * 2).unwrap();
        let out_dense = ctx.alloc_buffer(seq * n_heads * hd * 4).unwrap();
        let out_sparse = ctx.alloc_buffer(seq * n_heads * hd * 4).unwrap();

        let mut idx_qk = ctx.alloc_buffer(seq * (idx_nh + 1) * idx_hd * 4).unwrap();
        let mut idx_qnw = ctx.alloc_buffer(idx_hd * 2).unwrap();
        let mut idx_knw = ctx.alloc_buffer(idx_hd * 2).unwrap();
        let idx_q = ctx.alloc_buffer(seq * idx_nh * idx_hd * 4).unwrap();
        let idx_raw_k = ctx.alloc_buffer(seq * idx_hd * 2).unwrap();
        let idx_block_k = ctx.alloc_buffer((seq / ratio) * idx_hd * 2).unwrap();
        let scores = ctx.alloc_buffer(seq * (seq / ratio) * 4).unwrap();
        let block_topk = 24usize;
        let mut sel_blocks = ctx.alloc_buffer(seq * block_topk * 4).unwrap(); // block_topk = 24 (all blocks!)

        for (i, v) in qg_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 23 % 53) as f32 - 26.0) * 0.04;
        }
        for (i, v) in k_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 19 % 47) as f32 - 23.0) * 0.04;
        }
        for (i, v) in v_buf.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 11 % 31) as f32 - 15.0) * 0.05;
        }
        for v in qnw_buf.as_mut_slice::<u16>().iter_mut() {
            *v = bf16::from_f32(1.0).to_bits();
        }
        for v in knw_buf.as_mut_slice::<u16>().iter_mut() {
            *v = bf16::from_f32(1.0).to_bits();
        }
        for (i, v) in idx_qk.as_mut_slice::<f32>().iter_mut().enumerate() {
            *v = ((i * 7 % 29) as f32 - 14.0) * 0.05;
        }
        for v in idx_qnw.as_mut_slice::<u16>().iter_mut() {
            *v = bf16::from_f32(1.0).to_bits();
        }
        for v in idx_knw.as_mut_slice::<u16>().iter_mut() {
            *v = bf16::from_f32(1.0).to_bits();
        }
        // Populate selected_blocks with ALL complete blocks for each query s -> sparse MUST equal dense!
        let sb = sel_blocks.as_mut_slice::<i32>();
        sb.fill(-1);
        for s in 0..seq {
            let n_complete = (s + 1) / ratio;
            for b in 0..n_complete {
                sb[s * block_topk + b] = b as i32;
            }
        }

        run_once(&ctx, |enc| {
            encode_qwen4_qsa_prep_q_gate(
                &ctx, enc, BufSlice::whole(&qg_buf), BufSlice::whole(&qnw_buf),
                BufSlice::whole(&q_buf), BufSlice::whole(&gate_buf),
                n_heads as u32, hd as u32, rot as u32, 0, theta, 1e-6, false, seq as u32,
            );
            encode_qwen4_qsa_prep_kv_store(
                &ctx, enc, BufSlice::whole(&k_buf), BufSlice::whole(&v_buf), BufSlice::whole(&knw_buf),
                BufSlice::whole(&kv_k), BufSlice::whole(&kv_v),
                n_kv as u32, hd as u32, rot as u32, 0, theta, 1e-6, false, seq as u32,
            );
            encode_qwen4_qsa_indexer_prep(
                &ctx, enc, BufSlice::whole(&idx_qk), BufSlice::whole(&idx_qnw),
                BufSlice::whole(&idx_q), BufSlice::whole(&idx_raw_k),
                idx_nh as u32, idx_hd as u32, rot as u32, 0, theta, 1e-6, false, seq as u32,
            );
            encode_qwen4_qsa_indexer_compress_blocks(
                &ctx, enc, BufSlice::whole(&idx_raw_k), BufSlice::whole(&idx_knw),
                BufSlice::whole(&idx_block_k), 0, (seq / ratio) as u32, ratio as u32,
                idx_hd as u32, rot as u32, theta, 1e-6, false,
            );
            encode_qwen4_qsa_indexer_score_blocks(
                &ctx, enc, BufSlice::whole(&idx_q), BufSlice::whole(&idx_block_k),
                BufSlice::whole(&scores), (seq / ratio) as u32, 0, ratio as u32,
                idx_nh as u32, idx_hd as u32, seq as u32,
            );
            encode_qwen4_qsa_attention_dense(
                &ctx, enc, BufSlice::whole(&q_buf), BufSlice::whole(&gate_buf),
                BufSlice::whole(&kv_k), BufSlice::whole(&kv_v), BufSlice::whole(&out_dense),
                n_heads as u32, n_kv as u32, hd as u32, 0, seq as u32,
            );
            encode_qwen4_qsa_attention_sparse(
                &ctx, enc, BufSlice::whole(&q_buf), BufSlice::whole(&gate_buf),
                BufSlice::whole(&kv_k), BufSlice::whole(&kv_v), BufSlice::whole(&sel_blocks),
                BufSlice::whole(&out_sparse),
                n_heads as u32, n_kv as u32, hd as u32, 0, seq as u32, block_topk as u32, ratio as u32,
            );
        });

        let od = out_dense.as_slice::<f32>();
        let os = out_sparse.as_slice::<f32>();
        // Exact CPU FP32 reference check for dense QSA attention!
        let q_cpu = q_buf.as_slice::<f32>();
        let g_cpu = gate_buf.as_slice::<f32>();
        let kk_cpu = kv_k.as_slice::<u16>();
        let kv_cpu = kv_v.as_slice::<u16>();
        let scale = (hd as f32).sqrt().recip();
        let mut max_cpu_diff = 0.0f32;
        for s in 0..seq {
            for h in 0..n_heads {
                let kh = h / (n_heads / n_kv);
                let mut scores_h = vec![0.0f32; s + 1];
                let mut m = f32::NEG_INFINITY;
                for pos in 0..=s {
                    let mut dp = 0.0f32;
                    for d in 0..hd {
                        let qv = q_cpu[(s * n_heads + h) * hd + d];
                        let kv = half::f16::from_bits(kk_cpu[(pos * n_kv + kh) * hd + d]).to_f32();
                        dp += qv * kv;
                    }
                    let sc = dp * scale;
                    scores_h[pos] = sc;
                    if sc > m { m = sc; }
                }
                let mut l = 0.0f32;
                let mut probs = vec![0.0f32; s + 1];
                for pos in 0..=s {
                    let p = (scores_h[pos] - m).exp();
                    probs[pos] = p;
                    l += p;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for pos in 0..=s {
                        let vv = half::f16::from_bits(kv_cpu[(pos * n_kv + kh) * hd + d]).to_f32();
                        acc += probs[pos] * vv;
                    }
                    let gv = g_cpu[(s * n_heads + h) * hd + d];
                    let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                    let expected = (acc / l) * sig;
                    let got = od[(s * n_heads + h) * hd + d];
                    max_cpu_diff = max_cpu_diff.max((got - expected).abs());
                }
            }
        }
        assert!(max_cpu_diff < 5e-4, "QSA dense GQA8 MMA vs CPU FP32 diff={max_cpu_diff}");

        let mut max_diff = 0.0f32;
        for (a, b) in od.iter().zip(os.iter()) {
            assert!(a.is_finite() && b.is_finite());
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 2e-4, "QSA dense vs full-budget sparse diff={max_diff}");

        // Verify causal masking in indexer scores: for s < 3, n_complete == 0 so all scores are -inf
        let sc = scores.as_slice::<f32>();
        for b in 0..(seq / ratio) {
            assert!(sc[0 * (seq / ratio) + b] == f32::NEG_INFINITY);
            assert!(sc[2 * (seq / ratio) + b] == f32::NEG_INFINITY);
        }
        // For s == 3 (4th token), block 0 is complete and finite, blocks 1,2 are -inf
        assert!(sc[3 * (seq / ratio) + 0].is_finite());
        assert!(sc[3 * (seq / ratio) + 1] == f32::NEG_INFINITY);
    }

    #[test]
    fn test_qwen4_deltanet_chunk_wy_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let num_k_heads: usize = 4;
        let num_v_heads: usize = 8;
        let head_dim: usize = 128;
        let key_dim = num_k_heads * head_dim;
        let value_dim = num_v_heads * head_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let eps = 1e-6f32;

        for &seq in &[192usize, 150usize] {
            let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ (seq as u64);
            let mut next_f32 = |scale: f32| -> f32 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            };

            let mut qkv_buf = ctx.alloc_buffer(seq * conv_dim * 4).unwrap();
            let mut a_buf = ctx.alloc_buffer(seq * num_v_heads * 4).unwrap();
            let mut b_buf = ctx.alloc_buffer(seq * num_v_heads * 4).unwrap();
            let mut z_buf = ctx.alloc_buffer(seq * value_dim * 4).unwrap();
            let mut a_log_buf = ctx.alloc_buffer(num_v_heads * 2).unwrap();
            let mut dt_bias_buf = ctx.alloc_buffer(num_v_heads * 2).unwrap();
            let mut norm_w_buf = ctx.alloc_buffer(head_dim * 2).unwrap();
            let mut state_seq = ctx.alloc_buffer(num_v_heads * head_dim * head_dim * 4).unwrap();
            let mut state_wy = ctx.alloc_buffer(num_v_heads * head_dim * head_dim * 4).unwrap();
            let out_seq = ctx.alloc_buffer(seq * value_dim * 4).unwrap();
            let out_wy = ctx.alloc_buffer(seq * value_dim * 4).unwrap();
            let o_raw = ctx.alloc_buffer(seq * value_dim * 4).unwrap();

            let num_chunks = seq.div_ceil(32);
            let wy_qg = ctx.alloc_buffer(num_v_heads * seq * head_dim * 2).unwrap();
            let wy_kdecay = ctx.alloc_buffer(num_v_heads * seq * head_dim * 2).unwrap();
            let wy_w = ctx.alloc_buffer(num_v_heads * seq * head_dim * 2).unwrap();
            let wy_u_raw = ctx.alloc_buffer(num_v_heads * seq * head_dim * 2).unwrap();
            let wy_m = ctx.alloc_buffer(num_v_heads * num_chunks * 32 * 32 * 2).unwrap();
            let wy_g_end = ctx.alloc_buffer(num_v_heads * num_chunks * 4).unwrap();

            for v in qkv_buf.as_mut_slice::<f32>() { *v = next_f32(1.2); }
            for v in a_buf.as_mut_slice::<f32>() { *v = next_f32(1.5) - 1.5; }
            for v in b_buf.as_mut_slice::<f32>() { *v = next_f32(2.0); }
            for v in z_buf.as_mut_slice::<f32>() { *v = next_f32(2.0); }
            let to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
            for v in a_log_buf.as_mut_slice::<u16>() { *v = to_bf16(next_f32(0.5) - 1.0); }
            for v in dt_bias_buf.as_mut_slice::<u16>() { *v = to_bf16(next_f32(0.5)); }
            for v in norm_w_buf.as_mut_slice::<u16>() { *v = to_bf16(1.0 + next_f32(0.3)); }
            for (s0, s1) in state_seq.as_mut_slice::<f32>().iter_mut().zip(state_wy.as_mut_slice::<f32>().iter_mut()) {
                let init = next_f32(0.25);
                *s0 = init;
                *s1 = init;
            }

            let cb = ctx.new_command_buffer();
            let enc = cb.computeCommandEncoder().unwrap();
            encode_qwen4_deltanet_recurrence(
                &ctx, &enc,
                BufSlice::whole(&qkv_buf), BufSlice::whole(&a_buf), BufSlice::whole(&b_buf), BufSlice::whole(&z_buf),
                BufSlice::whole(&a_log_buf), BufSlice::whole(&dt_bias_buf), BufSlice::whole(&norm_w_buf),
                BufSlice::whole(&state_seq), BufSlice::whole(&out_seq),
                num_k_heads as u32, num_v_heads as u32, head_dim as u32, seq as u32, eps, true,
            );
            encode_qwen4_deltanet_chunk_wy(
                &ctx, &enc,
                BufSlice::whole(&qkv_buf), BufSlice::whole(&a_buf), BufSlice::whole(&b_buf), BufSlice::whole(&z_buf),
                BufSlice::whole(&a_log_buf), BufSlice::whole(&dt_bias_buf), BufSlice::whole(&norm_w_buf),
                BufSlice::whole(&state_wy),
                BufSlice::whole(&wy_qg), BufSlice::whole(&wy_kdecay), BufSlice::whole(&wy_w),
                BufSlice::whole(&wy_u_raw), BufSlice::whole(&wy_m), BufSlice::whole(&wy_g_end),
                BufSlice::whole(&o_raw), BufSlice::whole(&out_wy),
                num_k_heads as u32, num_v_heads as u32, head_dim as u32, seq as u32, eps, true,
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let mut max_out_err = 0.0f32;
            for (&a, &b) in out_seq.as_slice::<f32>().iter().zip(out_wy.as_slice::<f32>().iter()) {
                assert!(b.is_finite(), "NaN/Inf in WY out (seq={seq})");
                max_out_err = max_out_err.max((a - b).abs());
            }
            let mut max_state_err = 0.0f32;
            for (&a, &b) in state_seq.as_slice::<f32>().iter().zip(state_wy.as_slice::<f32>().iter()) {
                assert!(b.is_finite(), "NaN/Inf in WY state (seq={seq})");
                max_state_err = max_state_err.max((a - b).abs());
            }
            assert!(
                max_out_err < 5e-3,
                "DeltaNet WY out max_err={max_out_err} too high for seq={seq}"
            );
            assert!(
                max_state_err < 5e-3,
                "DeltaNet WY state max_err={max_state_err} too high for seq={seq}"
            );
        }
    }

    #[test]
    fn test_qwen4_prefill_mma64x64_fused4_and_grouped_moe_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let to_bf16 = |x: f32| -> u16 { (x.to_bits() >> 16) as u16 };
        let from_bf16 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };

        let mut rng = 0x1234_5678_9abc_def0u64;
        fn next_u32(rng: &mut u64) -> u32 {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            (*rng >> 32) as u32
        }
        fn next_f32(rng: &mut u64, sc: f32) -> f32 {
            let u = ((next_u32(rng) >> 8) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * sc
        }

        // Helper to build a Q4 weight tensor at an arbitrary byte alignment offset (0, 2, etc.)
        let make_q4 = |rows: usize, cols: usize, gs: usize, byte_pad: usize, rng: &mut u64| {
            let words_per_row = cols / 8;
            let ng = cols / gs;
            let mut w_raw = vec![0u32; rows * words_per_row];
            for v in &mut w_raw { *v = next_u32(rng); }
            let mut w_buf = ctx.alloc_buffer(byte_pad + w_raw.len() * 4 + 16).unwrap();
            let w_bytes = unsafe {
                std::slice::from_raw_parts(w_raw.as_ptr() as *const u8, w_raw.len() * 4)
            };
            w_buf.as_mut_slice::<u8>()[byte_pad..byte_pad + w_bytes.len()].copy_from_slice(w_bytes);

            let mut s_buf = ctx.alloc_buffer(rows * ng * 2).unwrap();
            let mut b_buf = ctx.alloc_buffer(rows * ng * 2).unwrap();
            for v in s_buf.as_mut_slice::<u16>() { *v = to_bf16(0.05 + next_f32(rng, 0.03).abs()); }
            let s_copy: Vec<u16> = s_buf.as_slice::<u16>().to_vec();
            for (i, v) in b_buf.as_mut_slice::<u16>().iter_mut().enumerate() {
                let sc = from_bf16(s_copy[i]);
                *v = to_bf16(-7.5 * sc + next_f32(rng, 0.05));
            }

            // CPU dequantize for exact FP32 reference
            let mut w_f32 = vec![0.0f32; rows * cols];
            let s_sl = s_buf.as_slice::<u16>();
            let b_sl = b_buf.as_slice::<u16>();
            for r in 0..rows {
                for g in 0..ng {
                    let sc = from_bf16(s_sl[r * ng + g]);
                    let bi = from_bf16(b_sl[r * ng + g]);
                    for j in 0..gs {
                        let c = g * gs + j;
                        let word = w_raw[r * words_per_row + (c / 8)];
                        let nib = ((word >> ((c & 7) * 4)) & 0xF) as f32;
                        w_f32[r * cols + c] = nib * sc + bi;
                    }
                }
            }
            (w_buf, s_buf, b_buf, byte_pad, w_f32)
        };

        // 1. Test mma64x64_f32 with seq=130 (interior + boundary), in_dim=256, out_dim=320, byte_pad=2!
        let seq = 130usize;
        let in_dim = 256usize;
        let out_dim = 320usize;
        let mut x_buf = ctx.alloc_buffer(seq * in_dim * 4).unwrap();
        for v in x_buf.as_mut_slice::<f32>() { *v = next_f32(&mut rng, 1.0); }
        let (w_buf, s_buf, b_buf, pad, w_ref) = make_q4(out_dim, in_dim, 64, 2, &mut rng);
        let y_buf = ctx.alloc_buffer(seq * out_dim * 4).unwrap();

        let cb = ctx.new_command_buffer();
        let enc = cb.computeCommandEncoder().unwrap();
        let w_view = MlxAffineWeight {
            weight: BufSlice::at(&w_buf, pad),
            scales: BufSlice::whole(&s_buf),
            biases: BufSlice::whole(&b_buf),
            bits: 4,
            group_size: 64,
        };
        encode_qwen4_matmul_mlx(&ctx, &enc, BufSlice::whole(&x_buf), w_view, BufSlice::whole(&y_buf), in_dim as u32, out_dim as u32, seq as u32);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let x_sl = x_buf.as_slice::<f32>();
        let y_sl = y_buf.as_slice::<f32>();
        let mut max_err = 0.0f32;
        for m in 0..seq {
            for n in 0..out_dim {
                let mut acc = 0.0f32;
                for k in 0..in_dim { acc += x_sl[m * in_dim + k] * w_ref[n * in_dim + k]; }
                max_err = max_err.max((acc - y_sl[m * out_dim + n]).abs());
            }
        }
        assert!(max_err < 8e-2, "mma64x64_f32 (pad=2) max_err={max_err}");

        // 2. Test fused4 with out_dims = (128, 64, 32, 32), mixed pads (0, 2, 1, 3)
        let (w0, s0, b0, p0, r0) = make_q4(128, in_dim, 64, 0, &mut rng);
        let (w1, s1, b1, p1, r1) = make_q4(64, in_dim, 64, 2, &mut rng);
        let (w2, s2, b2, p2, r2) = make_q4(32, in_dim, 64, 1, &mut rng);
        let (w3, s3, b3, p3, r3) = make_q4(32, in_dim, 64, 3, &mut rng);
        let y0 = ctx.alloc_buffer(seq * 128 * 4).unwrap();
        let y1 = ctx.alloc_buffer(seq * 64 * 4).unwrap();
        let y2 = ctx.alloc_buffer(seq * 32 * 4).unwrap();
        let y3 = ctx.alloc_buffer(seq * 32 * 4).unwrap();

        let cb = ctx.new_command_buffer();
        let enc = cb.computeCommandEncoder().unwrap();
        encode_qwen4_matmul_mlx_q4_mma32x64_fused4(
            &ctx, &enc, BufSlice::whole(&x_buf),
            MlxAffineWeight { weight: BufSlice::at(&w0, p0), scales: BufSlice::whole(&s0), biases: BufSlice::whole(&b0), bits: 4, group_size: 64 },
            BufSlice::whole(&y0), 128,
            MlxAffineWeight { weight: BufSlice::at(&w1, p1), scales: BufSlice::whole(&s1), biases: BufSlice::whole(&b1), bits: 4, group_size: 64 },
            BufSlice::whole(&y1), 64,
            MlxAffineWeight { weight: BufSlice::at(&w2, p2), scales: BufSlice::whole(&s2), biases: BufSlice::whole(&b2), bits: 4, group_size: 64 },
            BufSlice::whole(&y2), 32,
            MlxAffineWeight { weight: BufSlice::at(&w3, p3), scales: BufSlice::whole(&s3), biases: BufSlice::whole(&b3), bits: 4, group_size: 64 },
            BufSlice::whole(&y3), 32,
            in_dim as u32, seq as u32,
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        for (tag, y_b, r_w, nd) in [("y0", &y0, &r0, 128usize), ("y1", &y1, &r1, 64), ("y2", &y2, &r2, 32), ("y3", &y3, &r3, 32)] {
            let ys = y_b.as_slice::<f32>();
            let mut me = 0.0f32;
            for m in 0..seq {
                for n in 0..nd {
                    let mut acc = 0.0f32;
                    for k in 0..in_dim { acc += x_sl[m * in_dim + k] * r_w[n * in_dim + k]; }
                    me = me.max((acc - ys[m * nd + n]).abs());
                }
            }
            assert!(me < 8e-2, "fused4 {tag} max_err={me}");
        }

        // 3. Test grouped Switch-MoE Gate+Up+SiLU + Down + Reduce (seq=90, E=8, K=4, D=128, I=128)
        let m_seq = 90usize;
        let num_e = 8usize;
        let top_k = 4usize;
        let d_dim = 128usize;
        let i_dim = 128usize;
        let mut mx = ctx.alloc_buffer(m_seq * d_dim * 4).unwrap();
        for v in mx.as_mut_slice::<f32>() { *v = next_f32(&mut rng, 1.0); }
        let mut topk_ids = ctx.alloc_buffer(m_seq * top_k * 4).unwrap();
        let mut topk_w = ctx.alloc_buffer(m_seq * top_k * 4).unwrap();
        for s in 0..m_seq {
            for k in 0..top_k {
                topk_ids.as_mut_slice::<u32>()[s * top_k + k] = ((s + k * 2) % num_e) as u32;
                topk_w.as_mut_slice::<f32>()[s * top_k + k] = 0.25;
            }
        }
        let (gw, gs, gb, gp, gref) = make_q4(num_e * i_dim, d_dim, 64, 2, &mut rng);
        let (uw, us, ub, up, uref) = make_q4(num_e * i_dim, d_dim, 64, 1, &mut rng);
        let (dw, ds, db, dp, dref) = make_q4(num_e * d_dim, i_dim, 64, 3, &mut rng);

        let sorted_tok = ctx.alloc_buffer(m_seq * top_k * 4).unwrap();
        let sorted_slot = ctx.alloc_buffer(m_seq * top_k * 4).unwrap();
        let tile_meta = ctx.alloc_buffer(m_seq * top_k * 16).unwrap();
        let num_tiles = ctx.alloc_buffer(16).unwrap();
        let moe_inter = ctx.alloc_buffer(m_seq * top_k * i_dim * 2).unwrap();
        let moe_partials = ctx.alloc_buffer(m_seq * top_k * d_dim * 2).unwrap();
        let mut shared_out = ctx.alloc_buffer(m_seq * d_dim * 4).unwrap();
        for v in shared_out.as_mut_slice::<f32>() { *v = 0.0; }
        let mut shared_gate = ctx.alloc_buffer(m_seq * 4).unwrap();
        for v in shared_gate.as_mut_slice::<f32>() { *v = 0.0; }
        let branch_out = ctx.alloc_buffer(m_seq * d_dim * 4).unwrap();

        let total_items = (m_seq * top_k) as u32;
        let max_tiles = total_items.min((num_e as u32) + total_items / 32);
        let cb = ctx.new_command_buffer();
        let enc = cb.computeCommandEncoder().unwrap();
        encode_qwen4_moe_build_expert_tiles(
            &ctx, &enc, BufSlice::whole(&topk_ids), BufSlice::whole(&sorted_tok), BufSlice::whole(&sorted_slot),
            BufSlice::whole(&tile_meta), BufSlice::whole(&num_tiles), num_e as u32, top_k as u32, m_seq as u32,
        );
        encode_qwen4_switch_moe_gate_up_silu_grouped_q4(
            &ctx, &enc, BufSlice::whole(&mx), BufSlice::whole(&sorted_tok), BufSlice::whole(&sorted_slot),
            BufSlice::whole(&tile_meta), BufSlice::whole(&num_tiles),
            MlxAffineWeight { weight: BufSlice::at(&gw, gp), scales: BufSlice::whole(&gs), biases: BufSlice::whole(&gb), bits: 4, group_size: 64 },
            MlxAffineWeight { weight: BufSlice::at(&uw, up), scales: BufSlice::whole(&us), biases: BufSlice::whole(&ub), bits: 4, group_size: 64 },
            BufSlice::whole(&moe_inter), d_dim as u32, i_dim as u32, top_k as u32, max_tiles,
        );
        encode_qwen4_switch_moe_down_grouped_q4(
            &ctx, &enc, BufSlice::whole(&moe_inter), BufSlice::whole(&topk_w), BufSlice::whole(&sorted_tok), BufSlice::whole(&sorted_slot),
            BufSlice::whole(&tile_meta), BufSlice::whole(&num_tiles),
            MlxAffineWeight { weight: BufSlice::at(&dw, dp), scales: BufSlice::whole(&ds), biases: BufSlice::whole(&db), bits: 4, group_size: 64 },
            BufSlice::whole(&moe_partials), i_dim as u32, d_dim as u32, top_k as u32, max_tiles,
        );
        encode_qwen4_moe_reduce_partials_and_shared(
            &ctx, &enc, BufSlice::whole(&moe_partials), BufSlice::whole(&shared_out), BufSlice::whole(&shared_gate),
            BufSlice::whole(&branch_out), d_dim as u32, top_k as u32, m_seq as u32,
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let mx_sl = mx.as_slice::<f32>();
        let bo_sl = branch_out.as_slice::<f32>();
        let ids_sl = topk_ids.as_slice::<u32>();
        let inter_sl = moe_inter.as_slice::<u16>();
        let part_sl = moe_partials.as_slice::<u16>();
        let f16_to_f32 = |h: u16| -> f32 {
            let s = ((h >> 15) as u32) << 31;
            let e = ((h >> 10) & 0x1F) as i32;
            let m = (h & 0x3FF) as u32;
            if e == 0 {
                if m == 0 { f32::from_bits(s) } else { f32::from_bits(s | 0) }
            } else {
                f32::from_bits(s | (((e + 112) as u32) << 23) | (m << 13))
            }
        };
        let mut inter_err = 0.0f32;
        let mut part_err = 0.0f32;
        let mut moe_err = 0.0f32;
        for s in 0..m_seq {
            let mut acc_out = vec![0.0f32; d_dim];
            for k in 0..top_k {
                let e = ids_sl[s * top_k + k] as usize;
                let mut inter = vec![0.0f32; i_dim];
                for i in 0..i_dim {
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for d in 0..d_dim {
                        let xv = mx_sl[s * d_dim + d];
                        g += xv * gref[(e * i_dim + i) * d_dim + d];
                        u += xv * uref[(e * i_dim + i) * d_dim + d];
                    }
                    inter[i] = (g / (1.0 + (-g).exp())) * u;
                    let gi = f16_to_f32(inter_sl[(s * top_k + k) * i_dim + i]);
                    inter_err = inter_err.max((inter[i] - gi).abs());
                }
                for d in 0..d_dim {
                    let mut dv = 0.0f32;
                    for i in 0..i_dim { dv += inter[i] * dref[(e * d_dim + d) * i_dim + i]; }
                    let gp_v = f16_to_f32(part_sl[(s * top_k + k) * d_dim + d]);
                    part_err = part_err.max((0.25 * dv - gp_v).abs());
                    acc_out[d] += 0.25 * dv;
                }
            }
            for d in 0..d_dim {
                moe_err = moe_err.max((acc_out[d] - bo_sl[s * d_dim + d]).abs());
            }
        }
        eprintln!("MoE errs (zero-mean): inter={inter_err:.6}, partials={part_err:.6}, final={moe_err:.6}, num_tiles={}", num_tiles.as_slice::<u32>()[0]);
        assert!(moe_err < 1e-1, "grouped Switch-MoE max_err={moe_err}");
    }

    #[test]
    fn test_qwen4_mtp_add_embed_broadcast_parity() {
        let ctx = MetalContext::new().expect("MetalContext");
        let hidden_size = 2048usize;
        let hc_count = 4usize;
        let seq_len = 5usize;

        let mut hyper_buf = ctx.alloc_buffer(seq_len * hc_count * hidden_size * 4).unwrap();
        let mut emb_buf = ctx.alloc_buffer(seq_len * hidden_size * 4).unwrap();

        let mut hyper_ref = vec![0.0f32; seq_len * hc_count * hidden_size];
        let mut emb_ref = vec![0.0f32; seq_len * hidden_size];
        for (i, v) in hyper_ref.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.07;
        }
        for (i, v) in emb_ref.iter_mut().enumerate() {
            *v = ((i % 23) as f32 - 11.0) * 0.11;
        }
        hyper_buf.as_mut_slice::<f32>().copy_from_slice(&hyper_ref);
        emb_buf.as_mut_slice::<f32>().copy_from_slice(&emb_ref);

        run_once(&ctx, |enc| {
            encode_qwen4_mtp_add_embed_broadcast(
                &ctx,
                enc,
                BufSlice::whole(&hyper_buf),
                BufSlice::whole(&emb_buf),
                hidden_size as u32,
                hc_count as u32,
                seq_len as u32,
            );
        });

        let got = hyper_buf.as_slice::<f32>();
        let mut max_err = 0.0f32;
        for s in 0..seq_len {
            for c in 0..hc_count {
                for d in 0..hidden_size {
                    let h_idx = (s * hc_count + c) * hidden_size + d;
                    let e_idx = s * hidden_size + d;
                    let expected = hyper_ref[h_idx] + emb_ref[e_idx];
                    max_err = max_err.max((got[h_idx] - expected).abs());
                }
            }
        }
        assert!(max_err < 1e-6, "MTP embed broadcast max_err={max_err}");
    }

    #[test]
    fn test_qwen4_gpu_sample_and_embed_from_gpu_tok_parity() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let vocab = 1024u32;
        let mut logits_host = vec![-20.0f32; vocab as usize];
        logits_host[17] = 5.0;
        logits_host[513] = 5.0;
        let logits_buf = ctx.alloc_from_slice(&logits_host).unwrap();
        let part_max = ctx.alloc_buffer(256 * 4).unwrap();
        let part_sum = ctx.alloc_buffer(256 * 4).unwrap();
        let part_nan = ctx.alloc_buffer(256 * 4).unwrap();
        let out_u32 = ctx.alloc_buffer(16).unwrap();

        run_once(&ctx, |enc| {
            encode_qwen4_sample_logits_f32(
                &ctx,
                enc,
                BufSlice::whole(&logits_buf),
                BufSlice::whole(&part_max),
                BufSlice::whole(&part_sum),
                BufSlice::whole(&part_nan),
                BufSlice::whole(&out_u32),
                vocab,
                1.0,
                0.25,
            );
        });
        let res = out_u32.as_slice::<u32>();
        assert_eq!(res[0], 17, "u=0.25 should pick first equal-peak token 17");
        assert!((f32::from_bits(res[1]) - 0.5).abs() < 0.05);
        assert_eq!(res[2], 0, "unexpected NaN flag");

        run_once(&ctx, |enc| {
            encode_qwen4_sample_logits_f32(
                &ctx,
                enc,
                BufSlice::whole(&logits_buf),
                BufSlice::whole(&part_max),
                BufSlice::whole(&part_sum),
                BufSlice::whole(&part_nan),
                BufSlice::whole(&out_u32),
                vocab,
                1.0,
                0.75,
            );
        });
        let res2 = out_u32.as_slice::<u32>();
        assert_eq!(res2[0], 513, "u=0.75 should pick second equal-peak token 513");
        assert_eq!(res2[2], 0);
    }
}
