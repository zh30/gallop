//! Metal encode helpers for Muse Glimmer 1.5 fractional_q4 W4A8/W4A16 paths
//! (high-bandwidth 128-bit GEMV, fused QKV+Gate & MLP Gate+Up+SiLU, MMA 32x64 / 64x64 GEMM,
//! fused QK-Norm + RoPE + GPU FP16 KV write, Split-K GQA decode, causal prefill, 2-pass Argmax).

use crate::context::{MetalBuffer, MetalContext};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};
use std::ptr::NonNull;

#[derive(Clone, Copy)]
pub struct GlimmerBuf<'a> {
    pub buf: &'a MetalBuffer,
    pub offset: usize,
}

#[derive(Clone, Copy)]
pub struct FracQ4Weight<'a> {
    pub packed: GlimmerBuf<'a>,
    pub scale: GlimmerBuf<'a>,
    pub offset: GlimmerBuf<'a>,
}

/// RMSNorm weight mode matching official `modeling_muse_glimmer.py`:
/// - `Weightless` (`0`): `MuseGlimmerRMSNorm(with_scale=False)` (embed_norm, qk_norm)
/// - `Standard` (`1`): `MuseGlimmerRMSNorm` (`* w`, final `model.language_model.norm`)
/// - `Centered` (`2`): `MuseGlimmerTextCenteredRMSNorm` (`* (1.0 + w)`, all 4 layer norms)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GlimmerNormMode {
    Weightless = 0,
    Standard = 1,
    Centered = 2,
}

#[inline]
fn set_u32(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: u32, idx: usize) {
    unsafe {
        let ptr = NonNull::new_unchecked(&val as *const u32 as *mut std::ffi::c_void);
        enc.setBytes_length_atIndex(ptr, 4, idx);
    }
}

#[inline]
fn set_u32x4(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: [u32; 4], idx: usize) {
    unsafe {
        let ptr = NonNull::new_unchecked(val.as_ptr() as *mut std::ffi::c_void);
        enc.setBytes_length_atIndex(ptr, 16, idx);
    }
}

#[inline]
fn set_f32(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: f32, idx: usize) {
    unsafe {
        let ptr = NonNull::new_unchecked(&val as *const f32 as *mut std::ffi::c_void);
        enc.setBytes_length_atIndex(ptr, 4, idx);
    }
}

#[inline]
fn bind(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, s: GlimmerBuf<'_>, idx: usize) {
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&*s.buf.raw), s.offset, idx);
    }
}

#[inline]
fn bind_u4_aligned(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    s: GlimmerBuf<'_>,
    idx: usize,
) -> u32 {
    let aligned_off = s.offset & !15usize;
    let byte_rem = (s.offset & 15usize) as u32;
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&*s.buf.raw), aligned_off, idx);
    }
    byte_rem
}

#[inline]
fn bind_u32_aligned(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    s: GlimmerBuf<'_>,
    idx: usize,
) -> u32 {
    let aligned_off = s.offset & !3usize;
    let bit_shift = ((s.offset & 3usize) * 8) as u32;
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&*s.buf.raw), aligned_off, idx);
    }
    bit_shift
}

#[inline]
fn grid(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

pub fn encode_glimmer_embed(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    token_ids: GlimmerBuf<'_>,
    embed: FracQ4Weight<'_>,
    out: GlimmerBuf<'_>,
    hidden: u32,
    seq_len: u32,
    eps: f32,
    apply_norm: bool,
) {
    let pso = ctx.pipeline("glimmer_embed_frac_q4_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, token_ids, 0);
    bind(enc, embed.packed, 1);
    bind(enc, embed.scale, 2);
    bind(enc, embed.offset, 3);
    bind(enc, out, 4);
    set_u32(enc, hidden, 5);
    set_u32(enc, seq_len, 6);
    set_f32(enc, eps, 7);
    set_u32(enc, u32::from(apply_norm), 8);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, seq_len as usize, 1), grid(256, 1, 1));
}

pub fn encode_glimmer_rmsnorm_quant(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    gamma_bf16: GlimmerBuf<'_>,
    y: GlimmerBuf<'_>,
    dim: u32,
    num_rows: u32,
    eps: f32,
    norm_mode: GlimmerNormMode,
    do_quant: bool,
) {
    let pso = ctx.pipeline("glimmer_rmsnorm_quant_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    bind(enc, gamma_bf16, 1);
    bind(enc, y, 2);
    set_u32(enc, dim, 3);
    set_u32(enc, num_rows, 4);
    set_f32(enc, eps, 5);
    set_u32(enc, norm_mode as u32, 6);
    set_u32(enc, u32::from(do_quant), 7);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}


#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_post_norm_add_pre_norm_quant(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hidden: GlimmerBuf<'_>,
    sub_out: GlimmerBuf<'_>,
    post_w_bf16: GlimmerBuf<'_>,
    pre_w_bf16: GlimmerBuf<'_>,
    next_in: GlimmerBuf<'_>,
    dim: u32,
    num_rows: u32,
    post_eps: f32,
    pre_eps: f32,
    do_quant: bool,
) {
    let pso = ctx.pipeline("glimmer_post_norm_add_pre_norm_quant_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, hidden, 0);
    bind(enc, sub_out, 1);
    bind(enc, post_w_bf16, 2);
    bind(enc, pre_w_bf16, 3);
    bind(enc, next_in, 4);
    set_u32(enc, dim, 5);
    set_u32(enc, num_rows, 6);
    set_f32(enc, post_eps, 7);
    set_f32(enc, pre_eps, 8);
    set_u32(enc, u32::from(do_quant), 9);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}


#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_post_norm_add(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    hidden: GlimmerBuf<'_>,
    sub_out: GlimmerBuf<'_>,
    post_w_bf16: GlimmerBuf<'_>,
    tap_out: GlimmerBuf<'_>,
    dim: u32,
    num_rows: u32,
    post_eps: f32,
    tap_slot: u32,
    num_taps: u32,
) {
    let pso = ctx.pipeline("glimmer_post_norm_add_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, hidden, 0);
    bind(enc, sub_out, 1);
    bind(enc, post_w_bf16, 2);
    bind(enc, tap_out, 3);
    set_u32(enc, dim, 4);
    set_u32(enc, num_rows, 5);
    set_f32(enc, post_eps, 6);
    set_u32(enc, tap_slot, 7);
    set_u32(enc, num_taps, 8);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}


pub fn encode_glimmer_dynamic_quant(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    x_eff: GlimmerBuf<'_>,
    dim: u32,
    num_rows: u32,
) {
    let pso = ctx.pipeline("glimmer_dynamic_quant_int8_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    bind(enc, x_eff, 1);
    set_u32(enc, dim, 2);
    set_u32(enc, num_rows, 3);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}


/// High-bandwidth 128-bit 8-lane dual-row fractional_q4 GEMV (`seq_len == 1`) or auto-dispatched MMA (`seq_len >= 2`).
pub fn encode_glimmer_matmul_frac_q4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    if seq_len == 1 || (seq_len == 2 && in_dim % 512 == 0 && (w.packed.offset & 7) == 0) {
        encode_glimmer_matmul_frac_q4_u4_2row(ctx, enc, x, w, y, in_dim, out_dim, seq_len);
    } else if seq_len <= 8 && (w.packed.offset & 7) == 0 {
        let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma8x32_a8_f32");
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, w.packed, 1);
        bind(enc, w.scale, 2);
        bind(enc, w.offset, 3);
        bind(enc, y, 4);
        set_u32(enc, in_dim, 5);
        set_u32(enc, out_dim, 6);
        set_u32(enc, seq_len, 7);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid((out_dim as usize).div_ceil(32), (seq_len as usize).div_ceil(8), 1),
            grid(64, 1, 1),
        );
    } else if seq_len <= 16 {
        encode_glimmer_matmul_frac_q4_mma16x32(ctx, enc, x, w, y, in_dim, out_dim, seq_len);
    } else if seq_len >= 48 {
        encode_glimmer_matmul_frac_q4_mma64x64(ctx, enc, x, w, y, in_dim, out_dim, seq_len);
    } else {
        encode_glimmer_matmul_frac_q4_mma32x64(ctx, enc, x, w, y, in_dim, out_dim, seq_len);
    }
}

/// Splits `rows` into `(first_row, row_count, tile)` dispatches for the `qmv_fast` family:
/// full tiles of 4, then at most one tile of 2 and one single row.
fn qmv_row_tiles(rows: u32) -> impl Iterator<Item = (u32, u32, u32)> {
    let quads = rows & !3;
    let pair = rows & 2;
    [(0, quads, 4), (quads, pair, 2), (quads + pair, rows & 1, 1)]
        .into_iter()
        .filter(|&(_, count, _)| count > 0)
}

fn row_offset(buf: GlimmerBuf<'_>, row: u32, width: u32) -> GlimmerBuf<'_> {
    GlimmerBuf {
        offset: buf.offset + row as usize * width as usize * 4,
        ..buf
    }
}

pub fn encode_glimmer_matmul_frac_q4_u4_2row(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    // The fast path consumes complete groups of four output rows.
    if in_dim.is_multiple_of(512) && out_dim.is_multiple_of(4) && (w.packed.offset & 7) == 0 {
        for (first, rows, tile) in qmv_row_tiles(seq_len) {
            let pso = ctx.pipeline(match tile {
                4 => "glimmer_qmv_batch4_f32",
                2 => "glimmer_qmv_batch2_f32",
                _ => "glimmer_matmul_frac_q4_qmv_fast_f32",
            });
            enc.setComputePipelineState(&pso);
            bind(enc, row_offset(x, first, in_dim), 0);
            bind(enc, w.packed, 1);
            bind(enc, w.scale, 2);
            bind(enc, w.offset, 3);
            bind(enc, row_offset(y, first, out_dim), 4);
            set_u32(enc, in_dim, 5);
            set_u32(enc, out_dim, 6);
            if tile == 1 {
                set_u32(enc, rows, 7);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                grid((out_dim as usize).div_ceil(8), (rows / tile) as usize, 1),
                grid(64, 1, 1),
            );
        }
        return;
    }
    let pso = ctx.pipeline("glimmer_matmul_frac_q4_u4_2row_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let byte_rem = bind_u4_aligned(enc, w.packed, 1);
    bind(enc, w.scale, 2);
    bind(enc, w.offset, 3);
    bind(enc, y, 4);
    set_u32(enc, in_dim, 5);
    set_u32(enc, out_dim, 6);
    set_u32(enc, seq_len, 7);
    set_u32(enc, byte_rem, 8);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid((out_dim as usize).div_ceil(16), seq_len as usize, 1),
        grid(64, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_matmul_frac_q4_fused4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w0: FracQ4Weight<'_>,
    w1: FracQ4Weight<'_>,
    w2: FracQ4Weight<'_>,
    w3: FracQ4Weight<'_>,
    y0: GlimmerBuf<'_>,
    y1: GlimmerBuf<'_>,
    y2: GlimmerBuf<'_>,
    y3: GlimmerBuf<'_>,
    in_dim: u32,
    out_dims: [u32; 4],
) {
    let total_out: usize = out_dims.iter().map(|&d| d as usize).sum();
    if in_dim % 512 == 0
        && out_dims.iter().all(|&d| d % 8 == 0)
        && ((w0.packed.offset | w1.packed.offset | w2.packed.offset | w3.packed.offset) & 7) == 0
    {
        let pso = ctx.pipeline("glimmer_matmul_frac_q4_fused4_qmv_fast_f32");
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, w0.packed, 1);
        bind(enc, w0.scale, 2);
        bind(enc, w0.offset, 3);
        bind(enc, w1.packed, 4);
        bind(enc, w1.scale, 5);
        bind(enc, w1.offset, 6);
        bind(enc, w2.packed, 7);
        bind(enc, w2.scale, 8);
        bind(enc, w2.offset, 9);
        bind(enc, w3.packed, 10);
        bind(enc, w3.scale, 11);
        bind(enc, w3.offset, 12);
        bind(enc, y0, 13);
        bind(enc, y1, 14);
        bind(enc, y2, 15);
        bind(enc, y3, 16);
        set_u32(enc, in_dim, 17);
        set_u32x4(enc, out_dims, 18);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(total_out.div_ceil(8), 1, 1), grid(64, 1, 1));
        return;
    }
    let pso = ctx.pipeline("glimmer_matmul_frac_q4_fused4_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let r0 = bind_u4_aligned(enc, w0.packed, 1);
    bind(enc, w0.scale, 2);
    bind(enc, w0.offset, 3);
    let r1 = bind_u4_aligned(enc, w1.packed, 4);
    bind(enc, w1.scale, 5);
    bind(enc, w1.offset, 6);
    let r2 = bind_u4_aligned(enc, w2.packed, 7);
    bind(enc, w2.scale, 8);
    bind(enc, w2.offset, 9);
    let r3 = bind_u4_aligned(enc, w3.packed, 10);
    bind(enc, w3.scale, 11);
    bind(enc, w3.offset, 12);
    bind(enc, y0, 13);
    bind(enc, y1, 14);
    bind(enc, y2, 15);
    bind(enc, y3, 16);
    set_u32(enc, in_dim, 17);
    set_u32x4(enc, out_dims, 18);
    set_u32x4(enc, [r0, r1, r2, r3], 19);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(total_out.div_ceil(16), 1, 1), grid(64, 1, 1));
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_matmul_frac_q4_fused2_silu(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w_gate: FracQ4Weight<'_>,
    w_up: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    inter_dim: u32,
) {
    encode_glimmer_decode_silu_rows(ctx, enc, x, w_gate, w_up, y, in_dim, inter_dim, 1);
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_decode_silu_rows(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w_gate: FracQ4Weight<'_>,
    w_up: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    inter_dim: u32,
    rows: u32,
) {
    // Each SIMD group reads two complete channels across gate and up.
    if in_dim.is_multiple_of(512) && inter_dim.is_multiple_of(2) && ((w_gate.packed.offset | w_up.packed.offset) & 7) == 0 {
        for (first, count, tile) in qmv_row_tiles(rows) {
            let pso = ctx.pipeline(match tile {
                4 => "glimmer_silu_batch4_f32",
                2 => "glimmer_silu_batch2_f32",
                _ => "glimmer_matmul_frac_q4_fused2_silu_qmv_fast_f32",
            });
            enc.setComputePipelineState(&pso);
            bind(enc, row_offset(x, first, in_dim), 0);
            bind(enc, w_gate.packed, 1);
            bind(enc, w_gate.scale, 2);
            bind(enc, w_gate.offset, 3);
            bind(enc, w_up.packed, 4);
            bind(enc, w_up.scale, 5);
            bind(enc, w_up.offset, 6);
            bind(enc, row_offset(y, first, inter_dim), 7);
            set_u32(enc, in_dim, 8);
            set_u32(enc, inter_dim, 9);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                grid((inter_dim as usize).div_ceil(4), (count / tile) as usize, 1),
                grid(64, 1, 1),
            );
        }
        return;
    }
    let pso = ctx.pipeline("glimmer_matmul_frac_q4_fused2_silu_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let rg = bind_u4_aligned(enc, w_gate.packed, 1);
    bind(enc, w_gate.scale, 2);
    bind(enc, w_gate.offset, 3);
    let ru = bind_u4_aligned(enc, w_up.packed, 4);
    bind(enc, w_up.scale, 5);
    bind(enc, w_up.offset, 6);
    bind(enc, y, 7);
    set_u32(enc, in_dim, 8);
    set_u32(enc, inter_dim, 9);
    set_u32(enc, rg, 10);
    set_u32(enc, ru, 11);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid((inter_dim as usize).div_ceil(8), rows as usize, 1),
        grid(64, 1, 1),
    );
}

pub fn encode_glimmer_matmul_frac_q4_mma16x32(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    if (w.packed.offset & 7) == 0 {
        let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma16x32_a8_f32");
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, w.packed, 1);
        bind(enc, w.scale, 2);
        bind(enc, w.offset, 3);
        bind(enc, y, 4);
        set_u32(enc, in_dim, 5);
        set_u32(enc, out_dim, 6);
        set_u32(enc, seq_len, 7);
    } else {
        let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma16x32_f32");
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        let byte_rem = bind_u4_aligned(enc, w.packed, 1);
        bind(enc, w.scale, 2);
        bind(enc, w.offset, 3);
        bind(enc, y, 4);
        set_u32(enc, in_dim, 5);
        set_u32(enc, out_dim, 6);
        set_u32(enc, seq_len, 7);
        set_u32(enc, byte_rem, 8);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(
            (out_dim as usize).div_ceil(32),
            (seq_len as usize).div_ceil(16),
            1,
        ),
        grid(64, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    wg: FracQ4Weight<'_>,
    wu: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    inter_dim: u32,
    seq_len: u32,
) {
    let pso = if seq_len <= 8 && ((wg.packed.offset | wu.packed.offset) & 7) == 0 {
        let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma8x16_fused2_silu_a8_f32");
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, wg.packed, 1);
        bind(enc, wg.scale, 2);
        bind(enc, wg.offset, 3);
        bind(enc, wu.packed, 4);
        bind(enc, wu.scale, 5);
        bind(enc, wu.offset, 6);
        bind(enc, y, 7);
        set_u32(enc, in_dim, 8);
        set_u32(enc, inter_dim, 9);
        set_u32(enc, seq_len, 10);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid((inter_dim as usize).div_ceil(16), (seq_len as usize).div_ceil(8), 1),
            grid(64, 1, 1),
        );
        return;
    } else {
        ctx.pipeline("glimmer_matmul_frac_q4_mma16x16_fused2_silu_f32")
    };
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let wg_rem = bind_u4_aligned(enc, wg.packed, 1);
    bind(enc, wg.scale, 2);
    bind(enc, wg.offset, 3);
    let wu_rem = bind_u4_aligned(enc, wu.packed, 4);
    bind(enc, wu.scale, 5);
    bind(enc, wu.offset, 6);
    bind(enc, y, 7);
    set_u32(enc, in_dim, 8);
    set_u32(enc, inter_dim, 9);
    set_u32(enc, seq_len, 10);
    set_u32(enc, wg_rem, 11);
    set_u32(enc, wu_rem, 12);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(
            (inter_dim as usize).div_ceil(16),
            (seq_len as usize).div_ceil(16),
            1,
        ),
        grid(64, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_matmul_frac_q4_mma16x32_fused4(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w0: FracQ4Weight<'_>,
    w1: FracQ4Weight<'_>,
    w2: FracQ4Weight<'_>,
    w3: FracQ4Weight<'_>,
    y0: GlimmerBuf<'_>,
    y1: GlimmerBuf<'_>,
    y2: GlimmerBuf<'_>,
    y3: GlimmerBuf<'_>,
    in_dim: u32,
    seq_len: u32,
    out_dims: [u32; 4],
) {
    debug_assert!(out_dims[0] % 32 == 0 && out_dims[1] % 32 == 0 && out_dims[2] % 32 == 0);
    let total_out = (out_dims[0] + out_dims[1] + out_dims[2] + out_dims[3]) as usize;
    if seq_len <= 8
        && ((w0.packed.offset | w1.packed.offset | w2.packed.offset | w3.packed.offset) & 7) == 0
    {
        let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma8x32_fused4_a8_f32");
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, w0.packed, 1);
        bind(enc, w0.scale, 2);
        bind(enc, w0.offset, 3);
        bind(enc, w1.packed, 4);
        bind(enc, w1.scale, 5);
        bind(enc, w1.offset, 6);
        bind(enc, w2.packed, 7);
        bind(enc, w2.scale, 8);
        bind(enc, w2.offset, 9);
        bind(enc, w3.packed, 10);
        bind(enc, w3.scale, 11);
        bind(enc, w3.offset, 12);
        bind(enc, y0, 13);
        bind(enc, y1, 14);
        bind(enc, y2, 15);
        bind(enc, y3, 16);
        set_u32(enc, in_dim, 17);
        set_u32(enc, seq_len, 18);
        set_u32x4(enc, out_dims, 19);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid(total_out.div_ceil(32), (seq_len as usize).div_ceil(8), 1),
            grid(64, 1, 1),
        );
        return;
    }
    let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma16x32_fused4_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let r0 = bind_u4_aligned(enc, w0.packed, 1);
    bind(enc, w0.scale, 2);
    bind(enc, w0.offset, 3);
    let r1 = bind_u4_aligned(enc, w1.packed, 4);
    bind(enc, w1.scale, 5);
    bind(enc, w1.offset, 6);
    let r2 = bind_u4_aligned(enc, w2.packed, 7);
    bind(enc, w2.scale, 8);
    bind(enc, w2.offset, 9);
    let r3 = bind_u4_aligned(enc, w3.packed, 10);
    bind(enc, w3.scale, 11);
    bind(enc, w3.offset, 12);
    bind(enc, y0, 13);
    bind(enc, y1, 14);
    bind(enc, y2, 15);
    bind(enc, y3, 16);
    set_u32(enc, in_dim, 17);
    set_u32(enc, seq_len, 18);
    set_u32x4(enc, out_dims, 19);
    set_u32x4(enc, [r0, r1, r2, r3], 20);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(total_out.div_ceil(32), (seq_len as usize).div_ceil(16), 1),
        grid(64, 1, 1),
    );
}

pub fn encode_glimmer_matmul_frac_q4_mma32x64(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("glimmer_matmul_frac_q4_mma32x64_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let bit_shift = bind_u32_aligned(enc, w.packed, 1);
    bind(enc, w.scale, 2);
    bind(enc, w.offset, 3);
    bind(enc, y, 4);
    set_u32(enc, in_dim, 5);
    set_u32(enc, out_dim, 6);
    set_u32(enc, seq_len, 7);
    set_u32(enc, bit_shift, 8);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(
            (out_dim as usize).div_ceil(64),
            (seq_len as usize).div_ceil(32),
            1,
        ),
        grid(128, 1, 1),
    );
}

pub fn encode_glimmer_matmul_frac_q4_mma64x64(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w: FracQ4Weight<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    let full = seq_len.is_multiple_of(64) && out_dim.is_multiple_of(64) && in_dim.is_multiple_of(256)
        && w.packed.offset.is_multiple_of(8);
    let pso = ctx.pipeline(if full {
        "glimmer_matmul_frac_q4_mma64x64_full_f32"
    } else {
        "glimmer_matmul_frac_q4_mma64x64_f32"
    });
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    let bit_shift = bind_u32_aligned(enc, w.packed, 1);
    bind(enc, w.scale, 2);
    bind(enc, w.offset, 3);
    bind(enc, y, 4);
    set_u32(enc, in_dim, 5);
    set_u32(enc, out_dim, 6);
    set_u32(enc, seq_len, 7);
    set_u32(enc, bit_shift, 8);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(
            (seq_len as usize).div_ceil(64),
            (out_dim as usize).div_ceil(64),
            1,
        ),
        grid(128, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_qk_norm_rope_kv_write_f16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_in: GlimmerBuf<'_>,
    v_in: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    seq_len: u32,
    rope_theta: f32,
    eps: f32,
    qk_scale_factor: f32,
    ring_mask: u32,
) {
    let pso = ctx.pipeline("glimmer_qk_norm_rope_kv_write_f16");
    enc.setComputePipelineState(&pso);
    bind(enc, q, 0);
    bind(enc, k_in, 1);
    bind(enc, v_in, 2);
    bind(enc, k_cache, 3);
    bind(enc, v_cache, 4);
    set_u32(enc, num_heads, 5);
    set_u32(enc, num_kv_heads, 6);
    set_u32(enc, head_dim, 7);
    set_u32(enc, start_pos, 8);
    set_u32(enc, seq_len, 9);
    set_f32(enc, rope_theta, 10);
    set_f32(enc, eps, 11);
    set_f32(enc, qk_scale_factor, 12);
    set_u32(enc, ring_mask, 13);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid((num_heads + num_kv_heads) as usize, seq_len as usize, 1),
        grid(head_dim as usize, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_gqa_decode_f16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    partial_out: GlimmerBuf<'_>,
    partial_ml: GlimmerBuf<'_>,
    total_seq_len: u32,
    window: u32,
    num_heads: u32,
    num_kv_heads: u32,
    attn_scale: f32,
    ring_mask: u32,
    max_splits: u32,
) {
    encode_glimmer_gqa_decode_rows_f16(
        ctx, enc, q, k_cache, v_cache, out, partial_out, partial_ml, total_seq_len, 1, window,
        num_heads, num_kv_heads, attn_scale, ring_mask, max_splits,
    );
}

/// Most rows one decode-order attention dispatch covers; sizes the split-K scratch.
pub const GLIMMER_ATTN_ROW_BATCH: u32 = 16;

fn decode_attn_splits(total_seq_len: u32, window: u32, max_splits: u32) -> u32 {
    let span = if window > 0 && total_seq_len > window {
        window
    } else {
        total_seq_len
    };
    if span <= 256 {
        1
    } else if span <= 1024 {
        4.min(max_splits)
    } else if span <= 4096 {
        8.min(max_splits)
    } else {
        16.min(max_splits)
    }
}

/// Decode-order attention for `rows` consecutive positions whose K/V are already cached.
/// Row `r` attends over `total_seq_len + r` positions. `q` and `out` hold one
/// `num_heads * 128` row each; `partial_out` / `partial_ml` must fit
/// `GLIMMER_ATTN_ROW_BATCH` rows of `max_splits` splits.
#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_gqa_decode_rows_f16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    partial_out: GlimmerBuf<'_>,
    partial_ml: GlimmerBuf<'_>,
    total_seq_len: u32,
    rows: u32,
    window: u32,
    num_heads: u32,
    num_kv_heads: u32,
    attn_scale: f32,
    ring_mask: u32,
    max_splits: u32,
) {
    let mut first = 0;
    while first < rows {
        // Consecutive rows that split the context the same way share a dispatch.
        let num_splits = decode_attn_splits(total_seq_len + first, window, max_splits);
        let mut count = 1;
        while first + count < rows
            && count < GLIMMER_ATTN_ROW_BATCH
            && decode_attn_splits(total_seq_len + first + count, window, max_splits) == num_splits
        {
            count += 1;
        }
        encode_decode_attn_group(
            ctx,
            enc,
            row_offset(q, first, num_heads * 128),
            k_cache,
            v_cache,
            row_offset(out, first, num_heads * 128),
            partial_out,
            partial_ml,
            total_seq_len + first,
            count,
            window,
            num_heads,
            num_kv_heads,
            attn_scale,
            ring_mask,
            num_splits,
        );
        first += count;
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_decode_attn_group(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    partial_out: GlimmerBuf<'_>,
    partial_ml: GlimmerBuf<'_>,
    total_seq_len: u32,
    rows: u32,
    window: u32,
    num_heads: u32,
    num_kv_heads: u32,
    attn_scale: f32,
    ring_mask: u32,
    num_splits: u32,
) {
    let pso = ctx.pipeline("glimmer_gqa_decode_splitk_f16");
    enc.setComputePipelineState(&pso);
    bind(enc, q, 0);
    bind(enc, k_cache, 1);
    bind(enc, v_cache, 2);
    bind(enc, if num_splits == 1 { out } else { partial_out }, 3);
    bind(enc, partial_ml, 4);
    set_u32(enc, total_seq_len, 5);
    set_u32(enc, window, 6);
    set_u32(enc, num_heads, 7);
    set_u32(enc, num_kv_heads, 8);
    set_f32(enc, attn_scale, 9);
    set_u32(enc, ring_mask, 10);
    set_u32(enc, num_splits, 11);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid((num_heads as usize).div_ceil(4), num_splits as usize, rows as usize),
        grid(128, 1, 1),
    );

    if num_splits > 1 {
        let pso_red = ctx.pipeline("glimmer_gqa_decode_reduce_f32");
        enc.setComputePipelineState(&pso_red);
        bind(enc, partial_out, 0);
        bind(enc, partial_ml, 1);
        bind(enc, out, 2);
        set_u32(enc, num_heads, 3);
        set_u32(enc, num_splits, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid(num_heads as usize, rows as usize, 1),
            grid(32, 1, 1),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_gqa_prefill_f16(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    partial_out: GlimmerBuf<'_>,
    partial_ml: GlimmerBuf<'_>,
    start_pos: u32,
    seq_len: u32,
    window: u32,
    num_heads: u32,
    num_kv_heads: u32,
    attn_scale: f32,
    ring_mask: u32,
) {
    let gqa = if num_kv_heads > 0 { num_heads / num_kv_heads } else { 0 };
    if seq_len >= 2 && num_heads % 4 == 0 && gqa >= 4 && gqa % 4 == 0 {
        if seq_len > 16 {
            let pso = ctx.pipeline("glimmer_gqa_flash_prefill_f16");
            enc.setComputePipelineState(&pso);
            bind(enc, q, 0);
            bind(enc, k_cache, 1);
            bind(enc, v_cache, 2);
            bind(enc, out, 3);
            set_u32(enc, start_pos, 4);
            set_u32(enc, seq_len, 5);
            set_u32(enc, window, 6);
            set_u32(enc, num_heads, 7);
            set_u32(enc, num_kv_heads, 8);
            set_f32(enc, attn_scale, 9);
            set_u32(enc, ring_mask, 10);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                grid((num_heads / 4) as usize, (seq_len as usize).div_ceil(8), 1),
                grid(128, 1, 1),
            );
            return;
        }
        let span = if window > 0 {
            (start_pos + seq_len).min(window + seq_len)
        } else {
            start_pos + seq_len
        };
        let num_splits: u32 = if span >= 8192 {
            16
        } else if span >= 1024 {
            8
        } else if span >= 256 {
            4
        } else {
            1
        };
        let pso = ctx.pipeline("glimmer_gqa_flash_verify_splitk_f16");
        enc.setComputePipelineState(&pso);
        bind(enc, q, 0);
        bind(enc, k_cache, 1);
        bind(enc, v_cache, 2);
        bind(enc, if num_splits == 1 { out } else { partial_out }, 3);
        bind(enc, partial_ml, 4);
        set_u32(enc, start_pos, 5);
        set_u32(enc, seq_len, 6);
        set_u32(enc, window, 7);
        set_u32(enc, num_heads, 8);
        set_u32(enc, num_kv_heads, 9);
        set_f32(enc, attn_scale, 10);
        set_u32(enc, ring_mask, 11);
        set_u32(enc, num_splits, 12);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid(
                (num_heads / 4) as usize,
                (seq_len as usize).div_ceil(8),
                num_splits as usize,
            ),
            grid(128, 1, 1),
        );
        if num_splits > 1 {
            let pso_red = ctx.pipeline("glimmer_gqa_flash_verify_reduce_f32");
            enc.setComputePipelineState(&pso_red);
            bind(enc, partial_out, 0);
            bind(enc, partial_ml, 1);
            bind(enc, out, 2);
            set_u32(enc, num_heads, 3);
            set_u32(enc, seq_len, 4);
            set_u32(enc, num_splits, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                grid(num_heads as usize, seq_len as usize, 1),
                grid(32, 1, 1),
            );
        }
        return;
    }

    let pso = ctx.pipeline("glimmer_gqa_prefill_f16");
    enc.setComputePipelineState(&pso);
    bind(enc, q, 0);
    bind(enc, k_cache, 1);
    bind(enc, v_cache, 2);
    bind(enc, out, 3);
    set_u32(enc, start_pos, 4);
    set_u32(enc, seq_len, 5);
    set_u32(enc, window, 6);
    set_u32(enc, num_heads, 7);
    set_u32(enc, num_kv_heads, 8);
    set_f32(enc, attn_scale, 9);
    set_u32(enc, ring_mask, 10);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(num_heads as usize, seq_len as usize, 1),
        grid(128, 1, 1),
    );
}

pub fn encode_glimmer_sigmoid_gate_mul_quant(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    attn: GlimmerBuf<'_>,
    gate_logits: GlimmerBuf<'_>,
    dim: u32,
    seq_len: u32,
    do_quant: bool,
) {
    let pso = ctx.pipeline("glimmer_sigmoid_gate_mul_quant_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, attn, 0);
    bind(enc, gate_logits, 1);
    set_u32(enc, dim, 2);
    set_u32(enc, seq_len, 3);
    set_u32(enc, u32::from(do_quant), 4);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, seq_len as usize, 1), grid(256, 1, 1));
}

pub fn encode_glimmer_silu_mul_quant(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    gate: GlimmerBuf<'_>,
    up: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    dim: u32,
    seq_len: u32,
    do_quant: bool,
) {
    let pso = ctx.pipeline("glimmer_silu_mul_quant_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, gate, 0);
    bind(enc, up, 1);
    bind(enc, out, 2);
    set_u32(enc, dim, 3);
    set_u32(enc, seq_len, 4);
    set_u32(enc, u32::from(do_quant), 5);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, seq_len as usize, 1), grid(256, 1, 1));
}

pub fn encode_glimmer_logit_softcapping(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: GlimmerBuf<'_>,
    vocab: u32,
    num_rows: u32,
    softcap: f32,
    output_mult: f32,
) {
    let pso = ctx.pipeline("glimmer_logit_softcapping_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, logits, 0);
    set_u32(enc, vocab, 1);
    set_u32(enc, num_rows, 2);
    set_f32(enc, softcap, 3);
    set_f32(enc, output_mult, 4);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid((vocab as usize).div_ceil(256), num_rows as usize, 1),
        grid(256, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_argmax_2pass(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: GlimmerBuf<'_>,
    block_vals: GlimmerBuf<'_>,
    block_idxs: GlimmerBuf<'_>,
    out_ids: GlimmerBuf<'_>,
    vocab: u32,
    num_rows: u32,
) {
    let p1 = ctx.pipeline("glimmer_argmax_pass1_f32");
    enc.setComputePipelineState(&p1);
    bind(enc, logits, 0);
    bind(enc, block_vals, 1);
    bind(enc, block_idxs, 2);
    set_u32(enc, vocab, 3);
    set_u32(enc, num_rows, 4);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(256, num_rows as usize, 1), grid(256, 1, 1));

    let p2 = ctx.pipeline("glimmer_argmax_pass2_f32");
    enc.setComputePipelineState(&p2);
    bind(enc, block_vals, 0);
    bind(enc, block_idxs, 1);
    bind(enc, out_ids, 2);
    set_u32(enc, num_rows, 3);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}

pub fn encode_glimmer_bf16_matmul_mma16x64(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w_bf16: GlimmerBuf<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("glimmer_bf16_matmul_mma16x64_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    bind(enc, w_bf16, 1);
    bind(enc, y, 2);
    set_u32(enc, in_dim, 3);
    set_u32(enc, out_dim, 4);
    set_u32(enc, seq_len, 5);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(
            (out_dim as usize).div_ceil(64),
            (seq_len as usize).div_ceil(16),
            1,
        ),
        grid(128, 1, 1),
    );
}

pub fn encode_glimmer_bf16_matmul_mma32x64(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    w_bf16: GlimmerBuf<'_>,
    y: GlimmerBuf<'_>,
    in_dim: u32,
    out_dim: u32,
    seq_len: u32,
) {
    let pso = ctx.pipeline("glimmer_bf16_matmul_mma32x64_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    bind(enc, w_bf16, 1);
    bind(enc, y, 2);
    set_u32(enc, in_dim, 3);
    set_u32(enc, out_dim, 4);
    set_u32(enc, seq_len, 5);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(
            (out_dim as usize).div_ceil(64),
            (seq_len as usize).div_ceil(32),
            1,
        ),
        grid(128, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_dflash2_grouped_conv(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    coeffs: GlimmerBuf<'_>,
    base_kernel_bf16: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    hidden_size: u32,
    block_size: u32,
    group_size: u32,
    side: u32,
    add_residual: bool,
) {
    let pso = ctx.pipeline("glimmer_dflash2_grouped_conv_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, x, 0);
    bind(enc, coeffs, 1);
    bind(enc, base_kernel_bf16, 2);
    bind(enc, out, 3);
    set_u32(enc, hidden_size, 4);
    set_u32(enc, block_size, 5);
    set_u32(enc, group_size, 6);
    set_u32(enc, side, 7);
    set_u32(enc, u32::from(add_residual), 8);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid((hidden_size as usize).div_ceil(256), block_size as usize, 1),
        grid(256, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_dflash2_qk_norm_rope(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k: GlimmerBuf<'_>,
    v: GlimmerBuf<'_>,
    q_norm_bf16: GlimmerBuf<'_>,
    k_norm_bf16: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    seq_len: u32,
    rope_theta: f32,
    eps: f32,
    ring_mask: u32,
    write_kv: bool,
) {
    let pso = ctx.pipeline("glimmer_dflash2_qk_norm_rope_f32");
    enc.setComputePipelineState(&pso);
    bind(enc, q, 0);
    bind(enc, k, 1);
    bind(enc, v, 2);
    bind(enc, q_norm_bf16, 3);
    bind(enc, k_norm_bf16, 4);
    bind(enc, k_cache, 5);
    bind(enc, v_cache, 6);
    set_u32(enc, num_heads, 7);
    set_u32(enc, num_kv_heads, 8);
    set_u32(enc, head_dim, 9);
    set_u32(enc, start_pos, 10);
    set_u32(enc, seq_len, 11);
    set_f32(enc, rope_theta, 12);
    set_f32(enc, eps, 13);
    set_u32(enc, ring_mask, 14);
    set_u32(enc, u32::from(write_kv), 15);
    let gx = if write_kv {
        num_kv_heads as usize
    } else {
        (num_heads + num_kv_heads) as usize
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(gx, seq_len as usize, 1),
        grid(head_dim as usize, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_dflash2_attn(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_ctx: GlimmerBuf<'_>,
    v_ctx: GlimmerBuf<'_>,
    k_blk: GlimmerBuf<'_>,
    v_blk: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    partial_out: GlimmerBuf<'_>,
    partial_ml: GlimmerBuf<'_>,
    ctx_len: u32,
    block_size: u32,
    window: u32,
    num_heads: u32,
    num_kv_heads: u32,
    attn_scale: f32,
    ring_mask: u32,
) {
    let gqa = if num_kv_heads > 0 { num_heads / num_kv_heads } else { 0 };
    if block_size <= 16 && num_heads % 2 == 0 && gqa >= 2 && gqa % 2 == 0 {
        let ctx_span = if window > 0 { ctx_len.min(window) } else { ctx_len };
        let num_splits: u32 = if ctx_span >= 512 { 4 } else { 1 };
        let pso = ctx.pipeline("glimmer_dflash2_flash_attn_f16");
        enc.setComputePipelineState(&pso);
        bind(enc, q, 0);
        bind(enc, k_ctx, 1);
        bind(enc, v_ctx, 2);
        bind(enc, k_blk, 3);
        bind(enc, v_blk, 4);
        bind(enc, if num_splits == 1 { out } else { partial_out }, 5);
        bind(enc, partial_ml, 6);
        set_u32(enc, ctx_len, 7);
        set_u32(enc, block_size, 8);
        set_u32(enc, window, 9);
        set_u32(enc, num_heads, 10);
        set_u32(enc, num_kv_heads, 11);
        set_f32(enc, attn_scale, 12);
        set_u32(enc, ring_mask, 13);
        set_u32(enc, num_splits, 14);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid((num_heads / 2) as usize, num_splits as usize, 1),
            grid(128, 1, 1),
        );
        if num_splits > 1 {
            let pso_red = ctx.pipeline("glimmer_gqa_flash_verify_reduce_f32");
            enc.setComputePipelineState(&pso_red);
            bind(enc, partial_out, 0);
            bind(enc, partial_ml, 1);
            bind(enc, out, 2);
            set_u32(enc, num_heads, 3);
            set_u32(enc, block_size, 4);
            set_u32(enc, num_splits, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                grid(num_heads as usize, block_size as usize, 1),
                grid(32, 1, 1),
            );
        }
        return;
    }

    let pso = ctx.pipeline("glimmer_dflash2_attn_f16");
    enc.setComputePipelineState(&pso);
    bind(enc, q, 0);
    bind(enc, k_ctx, 1);
    bind(enc, v_ctx, 2);
    bind(enc, k_blk, 3);
    bind(enc, v_blk, 4);
    bind(enc, out, 5);
    set_u32(enc, ctx_len, 6);
    set_u32(enc, block_size, 7);
    set_u32(enc, window, 8);
    set_u32(enc, num_heads, 9);
    set_u32(enc, num_kv_heads, 10);
    set_f32(enc, attn_scale, 11);
    set_u32(enc, ring_mask, 12);
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        grid(num_heads as usize, block_size as usize, 1),
        grid(128, 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_verify_softmax_stats(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: GlimmerBuf<'_>,
    block_m: GlimmerBuf<'_>,
    block_l: GlimmerBuf<'_>,
    row_ml: GlimmerBuf<'_>,
    vocab: u32,
    num_rows: u32,
    inv_t: f32,
) {
    let p1 = ctx.pipeline("glimmer_verify_softmax_stats_pass1_f32");
    enc.setComputePipelineState(&p1);
    bind(enc, logits, 0);
    bind(enc, block_m, 1);
    bind(enc, block_l, 2);
    set_u32(enc, vocab, 3);
    set_u32(enc, num_rows, 4);
    set_f32(enc, inv_t, 5);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(256, num_rows as usize, 1), grid(256, 1, 1));

    let p2 = ctx.pipeline("glimmer_verify_softmax_stats_pass2_f32");
    enc.setComputePipelineState(&p2);
    bind(enc, block_m, 0);
    bind(enc, block_l, 1);
    bind(enc, row_ml, 2);
    set_u32(enc, num_rows, 3);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_verify_sample_residual(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: GlimmerBuf<'_>,
    row_ml: GlimmerBuf<'_>,
    block_m: GlimmerBuf<'_>,
    block_l: GlimmerBuf<'_>,
    cand_ids: GlimmerBuf<'_>,
    q_probs: GlimmerBuf<'_>,
    block_rsum: GlimmerBuf<'_>,
    sampled_out: GlimmerBuf<'_>,
    vocab: u32,
    row: u32,
    inv_t: f32,
    u_bonus: f32,
) {
    let p1 = ctx.pipeline("glimmer_verify_sample_residual_pass1_f32");
    enc.setComputePipelineState(&p1);
    bind(enc, logits, 0);
    bind(enc, row_ml, 1);
    bind(enc, cand_ids, 2);
    bind(enc, q_probs, 3);
    bind(enc, block_rsum, 4);
    set_u32(enc, vocab, 5);
    set_u32(enc, row, 6);
    set_f32(enc, inv_t, 7);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(256, 1, 1), grid(256, 1, 1));

    let p2 = ctx.pipeline("glimmer_verify_sample_residual_pass2_f32");
    enc.setComputePipelineState(&p2);
    bind(enc, logits, 0);
    bind(enc, row_ml, 1);
    bind(enc, block_m, 2);
    bind(enc, block_l, 3);
    bind(enc, cand_ids, 4);
    bind(enc, q_probs, 5);
    bind(enc, block_rsum, 6);
    bind(enc, sampled_out, 7);
    set_u32(enc, vocab, 8);
    set_u32(enc, row, 9);
    set_f32(enc, inv_t, 10);
    set_f32(enc, u_bonus, 11);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1, 1), grid(256, 1, 1));
}

#[allow(clippy::too_many_arguments)]
pub fn encode_glimmer_topk16_2pass(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: GlimmerBuf<'_>,
    blk_vals: GlimmerBuf<'_>,
    blk_idxs: GlimmerBuf<'_>,
    out_vals: GlimmerBuf<'_>,
    out_idxs: GlimmerBuf<'_>,
    vocab: u32,
    num_rows: u32,
) {
    let p1 = ctx.pipeline("glimmer_topk16_pass1_f32");
    enc.setComputePipelineState(&p1);
    bind(enc, logits, 0);
    bind(enc, blk_vals, 1);
    bind(enc, blk_idxs, 2);
    set_u32(enc, vocab, 3);
    set_u32(enc, num_rows, 4);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(64, num_rows as usize, 1), grid(256, 1, 1));

    let p2 = ctx.pipeline("glimmer_topk16_pass2_f32");
    enc.setComputePipelineState(&p2);
    bind(enc, blk_vals, 0);
    bind(enc, blk_idxs, 1);
    bind(enc, out_vals, 2);
    bind(enc, out_idxs, 3);
    set_u32(enc, num_rows, 4);
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, num_rows as usize, 1), grid(256, 1, 1));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::MetalContext;
    use crate::kernels::KernelDispatcher;
    use gallop_weights::{dequantize_frac_q4_matrix_f32, matmul_frac_q4_w8a_f32, quantize_dynamic_int8_per_token};
    use half::{bf16, f16};
    use std::sync::Arc;

    fn make_frac_q4_fixture(out_dim: usize, in_dim: usize, seed: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut packed = vec![0u8; out_dim * in_dim / 2];
        for row in 0..out_dim {
            for b in 0..(in_dim / 2) {
                let lo = ((row * 7 + b * 3 + seed) % 16) as u8;
                let hi = ((row * 11 + b * 5 + seed + 3) % 16) as u8;
                packed[row * (in_dim / 2) + b] = lo | (hi << 4);
            }
        }
        let num_g = in_dim / 256;
        let mut scales = vec![0u8; out_dim * num_g * 2];
        let mut offsets = vec![0u8; out_dim * num_g * 2];
        for i in 0..out_dim * num_g {
            let sc = f16::from_f32(0.02 + ((i + seed) % 5) as f32 * 0.01)
                .to_bits()
                .to_le_bytes();
            let off = f16::from_f32(-7.5 + ((i + seed) % 3) as f32 * 0.25)
                .to_bits()
                .to_le_bytes();
            scales[i * 2..i * 2 + 2].copy_from_slice(&sc);
            offsets[i * 2..i * 2 + 2].copy_from_slice(&off);
        }
        (packed, scales, offsets)
    }

    #[test]
    fn glimmer_qmv_batch_matches_single_row() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let (in_dim, out_dim) = (3584u32, 64u32);
        let alloc = |seed| {
            let (p, s, o) = make_frac_q4_fixture(out_dim as usize, in_dim as usize, seed);
            (
                ctx.alloc_from_slice(&p).unwrap(),
                ctx.alloc_from_slice(&s).unwrap(),
                ctx.alloc_from_slice(&o).unwrap(),
            )
        };
        fn weight(b: &(MetalBuffer, MetalBuffer, MetalBuffer)) -> FracQ4Weight<'_> {
            FracQ4Weight {
                packed: GlimmerBuf { buf: &b.0, offset: 0 },
                scale: GlimmerBuf { buf: &b.1, offset: 0 },
                offset: GlimmerBuf { buf: &b.2, offset: 0 },
            }
        }
        let (gate, up) = (alloc(7), alloc(11));
        let max_rows = 17u32;
        // Irregular magnitudes so that a different summation order changes the bits.
        let mut state = 0x9E37_79B9u32;
        let input: Vec<f32> = (0..max_rows * in_dim)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state as f32 / u32::MAX as f32 - 0.5) * 6.0
            })
            .collect();
        let x = ctx.alloc_from_slice(&input).unwrap();

        // `first..first + rows` in one call exercises the tiling and its row offsets.
        let run = |silu: bool, first: u32, rows: u32| -> Vec<u32> {
            let y = ctx.alloc_buffer((rows * out_dim * 4) as usize).unwrap();
            let xb = GlimmerBuf { buf: &x, offset: (first * in_dim * 4) as usize };
            let yb = GlimmerBuf { buf: &y, offset: 0 };
            KernelDispatcher::new(&ctx).run_sync(|enc| {
                if silu {
                    encode_glimmer_decode_silu_rows(
                        &ctx, enc, xb, weight(&gate), weight(&up), yb, in_dim, out_dim, rows,
                    );
                } else {
                    encode_glimmer_matmul_frac_q4_u4_2row(
                        &ctx, enc, xb, weight(&gate), yb, in_dim, out_dim, rows,
                    );
                }
            });
            y.as_slice::<u32>()[..(rows * out_dim) as usize].to_vec()
        };

        for silu in [false, true] {
            let single: Vec<u32> = (0..max_rows).flat_map(|r| run(silu, r, 1)).collect();
            for rows in 2..=max_rows {
                let batched = run(silu, 0, rows);
                assert!(
                    batched == single[..(rows * out_dim) as usize],
                    "silu={silu} rows={rows}"
                );
            }
        }
    }

    #[test]
    fn glimmer_batched_decode_attention_matches_single_row() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let (heads, kv_heads, hd) = (32u32, 2u32, 128u32);
        let positions = 1100u32;
        let max_rows = 24u32;
        let mut state = 0x1234_5678u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as f32 / u32::MAX as f32 - 0.5
        };
        let kv = |next: &mut dyn FnMut() -> f32| -> Vec<u16> {
            (0..positions * kv_heads * hd).map(|_| f16::from_f32(next()).to_bits()).collect()
        };
        let k = ctx.alloc_from_slice(&kv(&mut next)).unwrap();
        let v = ctx.alloc_from_slice(&kv(&mut next)).unwrap();
        let q: Vec<f32> = (0..max_rows * heads * hd).map(|_| next()).collect();
        let q = ctx.alloc_from_slice(&q).unwrap();
        let scratch = (GLIMMER_ATTN_ROW_BATCH * heads * 16 * hd * 4) as usize;
        let partial_out = ctx.alloc_buffer(scratch).unwrap();
        let partial_ml = ctx.alloc_buffer(scratch / hd as usize * 2).unwrap();
        let row_len = (heads * hd) as usize;

        let run = |total: u32, window: u32, first: u32, rows: u32| -> Vec<u32> {
            let out = ctx.alloc_buffer(rows as usize * row_len * 4).unwrap();
            KernelDispatcher::new(&ctx).run_sync(|enc| {
                encode_glimmer_gqa_decode_rows_f16(
                    &ctx,
                    enc,
                    row_offset(GlimmerBuf { buf: &q, offset: 0 }, first, heads * hd),
                    GlimmerBuf { buf: &k, offset: 0 },
                    GlimmerBuf { buf: &v, offset: 0 },
                    GlimmerBuf { buf: &out, offset: 0 },
                    GlimmerBuf { buf: &partial_out, offset: 0 },
                    GlimmerBuf { buf: &partial_ml, offset: 0 },
                    total,
                    rows,
                    window,
                    heads,
                    kv_heads,
                    0.08838835,
                    0,
                    16,
                );
            });
            out.as_slice::<u32>()[..rows as usize * row_len].to_vec()
        };

        // Lengths straddling the 256 and 1024 split thresholds, with and without a window.
        for (total, window) in [(1, 0), (250, 0), (1015, 0), (600, 250)] {
            let single: Vec<u32> = (0..max_rows)
                .flat_map(|r| run(total + r, window, r, 1))
                .collect();
            let batched = run(total, window, 0, max_rows);
            assert!(batched == single, "total={total} window={window}");
        }
    }

    #[test]
    fn glimmer_full_tile_matches_masked_tile() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let (packed, scales, offsets) = make_frac_q4_fixture(128, 1536, 7);
        let packed = ctx.alloc_from_slice(&packed).unwrap();
        let scales = ctx.alloc_from_slice(&scales).unwrap();
        let offsets = ctx.alloc_from_slice(&offsets).unwrap();
        let weight = FracQ4Weight {
            packed: GlimmerBuf { buf: &packed, offset: 0 },
            scale: GlimmerBuf { buf: &scales, offset: 0 },
            offset: GlimmerBuf { buf: &offsets, offset: 0 },
        };
        let input: Vec<f32> = (0..65 * 1536).map(|i| (i % 53) as f32 / 17.0 - 1.5).collect();
        let x = ctx.alloc_from_slice(&input).unwrap();
        let run = |rows: u32| {
            let y = ctx.alloc_buffer(rows as usize * 128 * 4).unwrap();
            KernelDispatcher::new(&ctx).run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_mma64x64(
                    &ctx, enc, GlimmerBuf { buf: &x, offset: 0 }, weight,
                    GlimmerBuf { buf: &y, offset: 0 }, 1536, 128, rows,
                );
            });
            y
        };
        // Appending a row forces the generic kernel without changing rows 0..64.
        let full = run(64);
        let masked = run(65);
        assert!(full.as_slice::<f32>().iter().all(|x| x.is_finite()));
        assert_eq!(full.as_slice::<u32>(), &masked.as_slice::<u32>()[..64 * 128]);
    }

    #[test]
    fn glimmer_matmul_u4_2row_and_mma_unaligned_parity() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let in_dim = 1536usize; // 6 groups (not a multiple of 4 -> tests tail!)
        let out_dim = 134usize; // not a multiple of 8/64 -> tests bounds!
        let seq_len = 5usize;
        let (packed, scales, offsets) = make_frac_q4_fixture(out_dim, in_dim, 1);

        // Deliberate unaligned mod-16 byte offset (e.g. 7 bytes) like safetensors JSON headers!
        let unaligned_pad = 7usize;
        let w_buf = ctx
            .alloc_buffer(unaligned_pad + packed.len() + scales.len() + offsets.len() + 32)
            .unwrap();
        let x_vec: Vec<f32> = (0..seq_len * in_dim)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
            .collect();
        let mut x_eff = Vec::with_capacity(x_vec.len());
        for t in 0..seq_len {
            let (xq, xs) = quantize_dynamic_int8_per_token(&x_vec[t * in_dim..(t + 1) * in_dim]);
            for q in xq {
                x_eff.push(q as f32 * xs);
            }
        }
        let w_f32 = dequantize_frac_q4_matrix_f32(&packed, &scales, &offsets, out_dim, in_dim, 256);

        let x_buf = ctx.alloc_buffer(x_eff.len() * 4).unwrap();
        let y_u4_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        let y_qmv_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        let y_mma16_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        let y_mma16_a8_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        let y_mma32_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        let y_mma64_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        // Also test 8-byte aligned weight buffer for mma16x32_a8 fast-path!
        let a8_pad = 8usize;
        let w_a8_buf = ctx
            .alloc_buffer(a8_pad + packed.len() + scales.len() + offsets.len() + 32)
            .unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(packed.as_ptr(), w_a8_buf.contents_ptr().add(a8_pad), packed.len());
            std::ptr::copy_nonoverlapping(scales.as_ptr(), w_a8_buf.contents_ptr().add(a8_pad + packed.len()), scales.len());
            std::ptr::copy_nonoverlapping(offsets.as_ptr(), w_a8_buf.contents_ptr().add(a8_pad + packed.len() + scales.len()), offsets.len());
        }
        let weight_a8 = FracQ4Weight {
            packed: GlimmerBuf { buf: &w_a8_buf, offset: a8_pad },
            scale: GlimmerBuf { buf: &w_a8_buf, offset: a8_pad + packed.len() },
            offset: GlimmerBuf { buf: &w_a8_buf, offset: a8_pad + packed.len() + scales.len() },
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                packed.as_ptr(),
                w_buf.contents_ptr().add(unaligned_pad),
                packed.len(),
            );
            std::ptr::copy_nonoverlapping(
                scales.as_ptr(),
                w_buf.contents_ptr().add(unaligned_pad + packed.len()),
                scales.len(),
            );
            std::ptr::copy_nonoverlapping(
                offsets.as_ptr(),
                w_buf.contents_ptr().add(unaligned_pad + packed.len() + scales.len()),
                offsets.len(),
            );
            std::ptr::copy_nonoverlapping(
                x_eff.as_ptr(),
                x_buf.contents_ptr() as *mut f32,
                x_eff.len(),
            );
        }
        let weight = FracQ4Weight {
            packed: GlimmerBuf { buf: &w_buf, offset: unaligned_pad },
            scale: GlimmerBuf { buf: &w_buf, offset: unaligned_pad + packed.len() },
            offset: GlimmerBuf { buf: &w_buf, offset: unaligned_pad + packed.len() + scales.len() },
        };
        let disp = KernelDispatcher::new(&ctx);
        disp.run_sync(|enc| {
            encode_glimmer_matmul_frac_q4_u4_2row(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                weight,
                GlimmerBuf { buf: &y_u4_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
            encode_glimmer_matmul_frac_q4_u4_2row(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                weight_a8,
                GlimmerBuf { buf: &y_qmv_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
            encode_glimmer_matmul_frac_q4_mma16x32(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                weight,
                GlimmerBuf { buf: &y_mma16_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
            encode_glimmer_matmul_frac_q4_mma16x32(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                weight_a8,
                GlimmerBuf { buf: &y_mma16_a8_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
            encode_glimmer_matmul_frac_q4_mma32x64(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                weight,
                GlimmerBuf { buf: &y_mma32_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
            encode_glimmer_matmul_frac_q4_mma64x64(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                weight,
                GlimmerBuf { buf: &y_mma64_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
        });

        let mut cpu = vec![0.0f32; seq_len * out_dim];
        for t in 0..seq_len {
            let xr = &x_eff[t * in_dim..(t + 1) * in_dim];
            for o in 0..out_dim {
                let wr = &w_f32[o * in_dim..(o + 1) * in_dim];
                cpu[t * out_dim + o] = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
            }
        }
        // Also cross-check row 0 against `matmul_frac_q4_w8a_f32`
        let cpu0 = matmul_frac_q4_w8a_f32(&x_vec[..in_dim], &packed, &scales, &offsets, out_dim, in_dim);
        for o in 0..out_dim {
            assert!((cpu[o] - cpu0[o]).abs() < 1e-4);
        }

        let read_vec = |b: &MetalBuffer| -> Vec<f32> {
            let mut v = vec![0.0f32; seq_len * out_dim];
            unsafe { std::ptr::copy_nonoverlapping(b.contents_ptr() as *const f32, v.as_mut_ptr(), v.len()); }
            v
        };
        let u4 = read_vec(&y_u4_buf);
        let qmv = read_vec(&y_qmv_buf);
        let m16 = read_vec(&y_mma16_buf);
        let m16_a8 = read_vec(&y_mma16_a8_buf);
        let m32 = read_vec(&y_mma32_buf);
        let m64 = read_vec(&y_mma64_buf);
        let err_u4 = cpu.iter().zip(u4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_qmv = cpu.iter().zip(qmv.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_m16 = cpu.iter().zip(m16.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_m16_a8 = cpu.iter().zip(m16_a8.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_m32 = cpu.iter().zip(m32.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err_m64 = cpu.iter().zip(m64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err_u4 < 1e-3, "u4_2row max_err={err_u4}");
        assert!(err_qmv < 1e-3, "qmv_fast(pad=8) max_err={err_qmv}");
        assert!(err_m16 < 2e-2, "mma16x32 max_err={err_m16}");
        assert!(err_m16_a8 < 2e-2, "mma16x32_a8 max_err={err_m16_a8}");
        assert!(err_m32 < 2e-2, "mma32x64 max_err={err_m32}");
        assert!(err_m64 < 5e-2, "mma64x64 max_err={err_m64}");

        // Phase 2: MLX qmv_mma parity across seq_len = 5, 8, 15, 16 and pad = 0, 8
        for &sl in &[5usize, 8, 15, 16] {
            let xs: Vec<f32> = (0..sl * in_dim).map(|i| ((i % 31) as f32 - 15.0) * 0.04).collect();
            let xs_buf = ctx.alloc_buffer(xs.len() * 4).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(xs.as_ptr(), xs_buf.contents_ptr() as *mut f32, xs.len()); }
            let mut ref_y = vec![0.0f32; sl * out_dim];
            for t in 0..sl {
                let xr = &xs[t * in_dim..(t + 1) * in_dim];
                for o in 0..out_dim {
                    let wr = &w_f32[o * in_dim..(o + 1) * in_dim];
                    ref_y[t * out_dim + o] = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                }
            }
            for &pad in &[0usize, 8usize] {
                let wb = ctx.alloc_buffer(pad + packed.len() + scales.len() + offsets.len() + 32).unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(packed.as_ptr(), wb.contents_ptr().add(pad), packed.len());
                    std::ptr::copy_nonoverlapping(scales.as_ptr(), wb.contents_ptr().add(pad + packed.len()), scales.len());
                    std::ptr::copy_nonoverlapping(offsets.as_ptr(), wb.contents_ptr().add(pad + packed.len() + scales.len()), offsets.len());
                }
                let cases: &[(&str, usize, usize)] = if sl <= 8 {
                    &[("glimmer_matmul_frac_q4_mma8x32_a8_f32", 32, 64)]
                } else {
                    &[("glimmer_matmul_frac_q4_mma16x32_a8_f32", 32, 64)]
                };
                for &(name, bn, tg) in cases {
                    let yb = ctx.alloc_buffer(sl * out_dim * 4).unwrap();
                    let pso = ctx.pipeline(name);
                    disp.run_sync(|enc| {
                        enc.setComputePipelineState(&pso);
                        bind(enc, GlimmerBuf { buf: &xs_buf, offset: 0 }, 0);
                        bind(enc, GlimmerBuf { buf: &wb, offset: pad }, 1);
                        bind(enc, GlimmerBuf { buf: &wb, offset: pad + packed.len() }, 2);
                        bind(enc, GlimmerBuf { buf: &wb, offset: pad + packed.len() + scales.len() }, 3);
                        bind(enc, GlimmerBuf { buf: &yb, offset: 0 }, 4);
                        set_u32(enc, in_dim as u32, 5);
                        set_u32(enc, out_dim as u32, 6);
                        set_u32(enc, sl as u32, 7);
                        let gy = if name.contains("mma8x32") { sl.div_ceil(8) } else if name.contains("mma16x32") { sl.div_ceil(16) } else { 1 };
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            grid(out_dim.div_ceil(bn), gy, 1),
                            grid(tg, 1, 1),
                        );
                    });
                    let mut got = vec![0.0f32; sl * out_dim];
                    unsafe { std::ptr::copy_nonoverlapping(yb.contents_ptr() as *const f32, got.as_mut_ptr(), got.len()); }
                    let max_err = ref_y.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_err < 5e-2, "{name} sl={sl} pad={pad} max_err={max_err}");
                    println!("{name} sl={sl} pad={pad} max_err={max_err:.6}");
                }
            }
        }
    }

    #[test]
    fn glimmer_rmsnorm_centered_quant_and_argmax_parity() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let dim = 6656usize;
        let x: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) * 0.13).collect();
        let w_f32: Vec<f32> = (0..dim).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let w_bf16: Vec<u8> = w_f32
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();

        // CPU reference: CenteredRMSNorm (1.0 + w) + dynamic INT8 quant
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (mean_sq + 1e-5).sqrt();
        let normed: Vec<f32> = x
            .iter()
            .zip(w_f32.iter())
            .map(|(&xv, &wv)| xv * inv * (1.0 + bf16::from_f32(wv).to_f32()))
            .collect();
        let (q, sc) = quantize_dynamic_int8_per_token(&normed);
        let cpu_q: Vec<f32> = q.iter().map(|&qi| qi as f32 * sc).collect();

        let x_buf = ctx.alloc_buffer(dim * 4).unwrap();
        let w_buf = ctx.alloc_buffer(w_bf16.len()).unwrap();
        let y_buf = ctx.alloc_buffer(dim * 4).unwrap();
        let bvals = ctx.alloc_buffer(256 * 4).unwrap();
        let bidxs = ctx.alloc_buffer(256 * 4).unwrap();
        let out_id = ctx.alloc_buffer(4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), x_buf.contents_ptr() as *mut f32, dim);
            std::ptr::copy_nonoverlapping(w_bf16.as_ptr(), w_buf.contents_ptr(), w_bf16.len());
        }
        let disp = KernelDispatcher::new(&ctx);
        disp.run_sync(|enc| {
            encode_glimmer_rmsnorm_quant(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                GlimmerBuf { buf: &w_buf, offset: 0 },
                GlimmerBuf { buf: &y_buf, offset: 0 },
                dim as u32, 1, 1e-5, GlimmerNormMode::Centered, true,
            );
            encode_glimmer_argmax_2pass(
                &ctx, enc,
                GlimmerBuf { buf: &y_buf, offset: 0 },
                GlimmerBuf { buf: &bvals, offset: 0 },
                GlimmerBuf { buf: &bidxs, offset: 0 },
                GlimmerBuf { buf: &out_id, offset: 0 },
                dim as u32, 1,
            );
        });
        let mut gpu = vec![0.0f32; dim];
        let mut gpu_argmax = 0u32;
        unsafe {
            std::ptr::copy_nonoverlapping(y_buf.contents_ptr() as *const f32, gpu.as_mut_ptr(), dim);
            std::ptr::copy_nonoverlapping(out_id.contents_ptr() as *const u32, &mut gpu_argmax, 1);
        }
        let max_err = cpu_q.iter().zip(gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "centered rmsnorm+quant max_err={max_err}");
        let cpu_argmax = gpu
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0 as u32;
        assert_eq!(gpu_argmax, cpu_argmax, "2-pass argmax mismatch");
    }

    #[test]
    fn glimmer_fused4_and_fused2_silu_parity() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let in_dim = 1024usize;
        let d = [64usize, 32, 32, 64];
        let x: Vec<f32> = (0..in_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect();
        let x_buf = ctx.alloc_buffer(in_dim * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), x_buf.contents_ptr() as *mut f32, in_dim);
        }

        let mut bufs = Vec::new();
        let mut refs = Vec::new();
        for (idx, &od) in d.iter().enumerate() {
            let (p, s, o) = make_frac_q4_fixture(od, in_dim, idx + 10);
            let pad = (idx * 5) % 16; // unaligned offsets!
            let wb = ctx.alloc_buffer(pad + p.len() + s.len() + o.len() + 32).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(p.as_ptr(), wb.contents_ptr().add(pad), p.len());
                std::ptr::copy_nonoverlapping(s.as_ptr(), wb.contents_ptr().add(pad + p.len()), s.len());
                std::ptr::copy_nonoverlapping(o.as_ptr(), wb.contents_ptr().add(pad + p.len() + s.len()), o.len());
            }
            let wf = dequantize_frac_q4_matrix_f32(&p, &s, &o, od, in_dim, 256);
            let mut yr = vec![0.0f32; od];
            for r in 0..od {
                yr[r] = wf[r * in_dim..(r + 1) * in_dim].iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
            refs.push(yr);
            bufs.push((wb, pad, p.len(), s.len()));
        }
        // Also test 8-byte aligned fused4_qmv_fast & fused2_silu_qmv_fast (real safetensors alignment!)
        {
            let mut abufs = Vec::new();
            for (idx, &od) in d.iter().enumerate() {
                let (p, s, o) = make_frac_q4_fixture(od, in_dim, idx + 10);
                let pad = if idx % 2 == 0 { 0 } else { 8 };
                let wb = ctx.alloc_buffer(pad + p.len() + s.len() + o.len() + 32).unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(p.as_ptr(), wb.contents_ptr().add(pad), p.len());
                    std::ptr::copy_nonoverlapping(s.as_ptr(), wb.contents_ptr().add(pad + p.len()), s.len());
                    std::ptr::copy_nonoverlapping(o.as_ptr(), wb.contents_ptr().add(pad + p.len() + s.len()), o.len());
                }
                abufs.push((wb, pad, p.len(), s.len()));
            }
            let mk_a = |i: usize| FracQ4Weight {
                packed: GlimmerBuf { buf: &abufs[i].0, offset: abufs[i].1 },
                scale: GlimmerBuf { buf: &abufs[i].0, offset: abufs[i].1 + abufs[i].2 },
                offset: GlimmerBuf { buf: &abufs[i].0, offset: abufs[i].1 + abufs[i].2 + abufs[i].3 },
            };
            let ay0 = ctx.alloc_buffer(d[0] * 4).unwrap();
            let ay1 = ctx.alloc_buffer(d[1] * 4).unwrap();
            let ay2 = ctx.alloc_buffer(d[2] * 4).unwrap();
            let ay3 = ctx.alloc_buffer(d[3] * 4).unwrap();
            let ay_silu = ctx.alloc_buffer(d[0] * 4).unwrap();
            let disp = KernelDispatcher::new(&ctx);
            disp.run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_fused4(
                    &ctx, enc,
                    GlimmerBuf { buf: &x_buf, offset: 0 },
                    mk_a(0), mk_a(1), mk_a(2), mk_a(3),
                    GlimmerBuf { buf: &ay0, offset: 0 },
                    GlimmerBuf { buf: &ay1, offset: 0 },
                    GlimmerBuf { buf: &ay2, offset: 0 },
                    GlimmerBuf { buf: &ay3, offset: 0 },
                    in_dim as u32,
                    [d[0] as u32, d[1] as u32, d[2] as u32, d[3] as u32],
                );
                encode_glimmer_matmul_frac_q4_fused2_silu(
                    &ctx, enc,
                    GlimmerBuf { buf: &x_buf, offset: 0 },
                    mk_a(0), mk_a(3),
                    GlimmerBuf { buf: &ay_silu, offset: 0 },
                    in_dim as u32, d[0] as u32,
                );
            });
            // Also verify B=8 aligned mma8x32_fused4_a8_f32!
            {
                let b8 = 8usize;
                let xb8: Vec<f32> = (0..b8 * in_dim).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
                let xb8_buf = ctx.alloc_buffer(xb8.len() * 4).unwrap();
                unsafe { std::ptr::copy_nonoverlapping(xb8.as_ptr(), xb8_buf.contents_ptr() as *mut f32, xb8.len()); }
                let by0 = ctx.alloc_buffer(b8 * d[0] * 4).unwrap();
                let by1 = ctx.alloc_buffer(b8 * d[1] * 4).unwrap();
                let by2 = ctx.alloc_buffer(b8 * d[2] * 4).unwrap();
                let by3 = ctx.alloc_buffer(b8 * d[3] * 4).unwrap();
                let ry0 = ctx.alloc_buffer(b8 * d[0] * 4).unwrap();
                let ry1 = ctx.alloc_buffer(b8 * d[1] * 4).unwrap();
                let ry2 = ctx.alloc_buffer(b8 * d[2] * 4).unwrap();
                let ry3 = ctx.alloc_buffer(b8 * d[3] * 4).unwrap();
                let by_silu = ctx.alloc_buffer(b8 * d[0] * 4).unwrap();
                disp.run_sync(|enc| {
                    encode_glimmer_matmul_frac_q4_mma16x32_fused4(
                        &ctx, enc, GlimmerBuf { buf: &xb8_buf, offset: 0 },
                        mk_a(0), mk_a(1), mk_a(2), mk_a(3),
                        GlimmerBuf { buf: &by0, offset: 0 }, GlimmerBuf { buf: &by1, offset: 0 },
                        GlimmerBuf { buf: &by2, offset: 0 }, GlimmerBuf { buf: &by3, offset: 0 },
                        in_dim as u32, b8 as u32, [d[0] as u32, d[1] as u32, d[2] as u32, d[3] as u32],
                    );
                    encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu(
                        &ctx, enc, GlimmerBuf { buf: &xb8_buf, offset: 0 },
                        mk_a(0), mk_a(3), GlimmerBuf { buf: &by_silu, offset: 0 },
                        in_dim as u32, d[0] as u32, b8 as u32,
                    );
                    encode_glimmer_matmul_frac_q4(&ctx, enc, GlimmerBuf { buf: &xb8_buf, offset: 0 }, mk_a(0), GlimmerBuf { buf: &ry0, offset: 0 }, in_dim as u32, d[0] as u32, b8 as u32);
                    encode_glimmer_matmul_frac_q4(&ctx, enc, GlimmerBuf { buf: &xb8_buf, offset: 0 }, mk_a(1), GlimmerBuf { buf: &ry1, offset: 0 }, in_dim as u32, d[1] as u32, b8 as u32);
                    encode_glimmer_matmul_frac_q4(&ctx, enc, GlimmerBuf { buf: &xb8_buf, offset: 0 }, mk_a(2), GlimmerBuf { buf: &ry2, offset: 0 }, in_dim as u32, d[2] as u32, b8 as u32);
                    encode_glimmer_matmul_frac_q4(&ctx, enc, GlimmerBuf { buf: &xb8_buf, offset: 0 }, mk_a(3), GlimmerBuf { buf: &ry3, offset: 0 }, in_dim as u32, d[3] as u32, b8 as u32);
                });
                for (name, gb, rb, od) in [("y0", &by0, &ry0, d[0]), ("y1", &by1, &ry1, d[1]), ("y2", &by2, &ry2, d[2]), ("y3", &by3, &ry3, d[3])] {
                    let mut g = vec![0.0f32; b8 * od];
                    let mut r = vec![0.0f32; b8 * od];
                    unsafe {
                        std::ptr::copy_nonoverlapping(gb.contents_ptr() as *const f32, g.as_mut_ptr(), g.len());
                        std::ptr::copy_nonoverlapping(rb.contents_ptr() as *const f32, r.as_mut_ptr(), r.len());
                    }
                    let err = g.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(err < 1e-4, "mma8x32_fused4_a8 {name} err={err}");
                }
                let mut gs = vec![0.0f32; b8 * d[0]];
                let mut gg = vec![0.0f32; b8 * d[0]];
                let mut gu = vec![0.0f32; b8 * d[3]];
                unsafe {
                    std::ptr::copy_nonoverlapping(by_silu.contents_ptr() as *const f32, gs.as_mut_ptr(), gs.len());
                    std::ptr::copy_nonoverlapping(ry0.contents_ptr() as *const f32, gg.as_mut_ptr(), gg.len());
                    std::ptr::copy_nonoverlapping(ry3.contents_ptr() as *const f32, gu.as_mut_ptr(), gu.len());
                }
                for i in 0..b8 * d[0] {
                    let exp = (gg[i] / (1.0 + (-gg[i]).exp())) * gu[i];
                    assert!((gs[i] - exp).abs() < 1e-3, "mma8x16_fused2_silu_a8[{i}] err={}", (gs[i] - exp).abs());
                }
            }
            for (yb, r) in [(&ay0, &refs[0]), (&ay1, &refs[1]), (&ay2, &refs[2]), (&ay3, &refs[3])] {
                let mut g = vec![0.0f32; r.len()];
                unsafe { std::ptr::copy_nonoverlapping(yb.contents_ptr() as *const f32, g.as_mut_ptr(), r.len()); }
                let err = g.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-3, "fused4_qmv_fast err={err}");
            }
            let mut g_silu = vec![0.0f32; d[0]];
            unsafe { std::ptr::copy_nonoverlapping(ay_silu.contents_ptr() as *const f32, g_silu.as_mut_ptr(), d[0]); }
            for i in 0..d[0] {
                let g = refs[0][i];
                let expected = (g / (1.0 + (-g).exp())) * refs[3][i];
                assert!((g_silu[i] - expected).abs() < 1e-3, "fused2_silu_qmv_fast[{i}] mismatch");
            }
        }
        let y0 = ctx.alloc_buffer(d[0] * 4).unwrap();
        let y1 = ctx.alloc_buffer(d[1] * 4).unwrap();
        let y2 = ctx.alloc_buffer(d[2] * 4).unwrap();
        let y3 = ctx.alloc_buffer(d[3] * 4).unwrap();
        let y_silu = ctx.alloc_buffer(d[0] * 4).unwrap();

        let mk_w = |i: usize| FracQ4Weight {
            packed: GlimmerBuf { buf: &bufs[i].0, offset: bufs[i].1 },
            scale: GlimmerBuf { buf: &bufs[i].0, offset: bufs[i].1 + bufs[i].2 },
            offset: GlimmerBuf { buf: &bufs[i].0, offset: bufs[i].1 + bufs[i].2 + bufs[i].3 },
        };

        let disp = KernelDispatcher::new(&ctx);
        disp.run_sync(|enc| {
            encode_glimmer_matmul_frac_q4_fused4(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                mk_w(0), mk_w(1), mk_w(2), mk_w(3),
                GlimmerBuf { buf: &y0, offset: 0 },
                GlimmerBuf { buf: &y1, offset: 0 },
                GlimmerBuf { buf: &y2, offset: 0 },
                GlimmerBuf { buf: &y3, offset: 0 },
                in_dim as u32,
                [d[0] as u32, d[1] as u32, d[2] as u32, d[3] as u32],
            );
            encode_glimmer_matmul_frac_q4_fused2_silu(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                mk_w(0), mk_w(3),
                GlimmerBuf { buf: &y_silu, offset: 0 },
                in_dim as u32, d[0] as u32,
            );
        });

        for (yb, r) in [(&y0, &refs[0]), (&y1, &refs[1]), (&y2, &refs[2]), (&y3, &refs[3])] {
            let mut g = vec![0.0f32; r.len()];
            unsafe { std::ptr::copy_nonoverlapping(yb.contents_ptr() as *const f32, g.as_mut_ptr(), r.len()); }
            let err = g.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-3, "fused4 err={err}");
        }
        let mut g_silu = vec![0.0f32; d[0]];
        unsafe { std::ptr::copy_nonoverlapping(y_silu.contents_ptr() as *const f32, g_silu.as_mut_ptr(), d[0]); }
        for i in 0..d[0] {
            let g = refs[0][i];
            let expected = (g / (1.0 + (-g).exp())) * refs[3][i];
            assert!((g_silu[i] - expected).abs() < 1e-3, "fused2_silu[{i}] mismatch");
        }

        // Also verify batched B=5 and B=16 mma16x32_fused4 & mma16x16_fused2_silu parity (unaligned offsets!)
        for &bsz in &[5usize, 16usize] {
            let xb: Vec<f32> = (0..bsz * in_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();
            let xb_buf = ctx.alloc_buffer(xb.len() * 4).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(xb.as_ptr(), xb_buf.contents_ptr() as *mut f32, xb.len());
            }
            let yb0 = ctx.alloc_buffer(bsz * d[0] * 4).unwrap();
            let yb1 = ctx.alloc_buffer(bsz * d[1] * 4).unwrap();
            let yb2 = ctx.alloc_buffer(bsz * d[2] * 4).unwrap();
            let yb3 = ctx.alloc_buffer(bsz * d[3] * 4).unwrap();
            let yb_silu = ctx.alloc_buffer(bsz * d[0] * 4).unwrap();
            let yb_g_ref = ctx.alloc_buffer(bsz * d[0] * 4).unwrap();
            let yb_u_ref = ctx.alloc_buffer(bsz * d[3] * 4).unwrap();
            let yb1_ref = ctx.alloc_buffer(bsz * d[1] * 4).unwrap();
            let yb2_ref = ctx.alloc_buffer(bsz * d[2] * 4).unwrap();
            disp.run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_mma16x32_fused4(
                    &ctx, enc,
                    GlimmerBuf { buf: &xb_buf, offset: 0 },
                    mk_w(0), mk_w(1), mk_w(2), mk_w(3),
                    GlimmerBuf { buf: &yb0, offset: 0 },
                    GlimmerBuf { buf: &yb1, offset: 0 },
                    GlimmerBuf { buf: &yb2, offset: 0 },
                    GlimmerBuf { buf: &yb3, offset: 0 },
                    in_dim as u32, bsz as u32,
                    [d[0] as u32, d[1] as u32, d[2] as u32, d[3] as u32],
                );
                encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu(
                    &ctx, enc,
                    GlimmerBuf { buf: &xb_buf, offset: 0 },
                    mk_w(0), mk_w(3),
                    GlimmerBuf { buf: &yb_silu, offset: 0 },
                    in_dim as u32, d[0] as u32, bsz as u32,
                );
                // Cross-check against individual mma16x32 calls
                encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, GlimmerBuf { buf: &xb_buf, offset: 0 }, mk_w(0), GlimmerBuf { buf: &yb_g_ref, offset: 0 }, in_dim as u32, d[0] as u32, bsz as u32);
                encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, GlimmerBuf { buf: &xb_buf, offset: 0 }, mk_w(1), GlimmerBuf { buf: &yb1_ref, offset: 0 }, in_dim as u32, d[1] as u32, bsz as u32);
                encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, GlimmerBuf { buf: &xb_buf, offset: 0 }, mk_w(2), GlimmerBuf { buf: &yb2_ref, offset: 0 }, in_dim as u32, d[2] as u32, bsz as u32);
                encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, GlimmerBuf { buf: &xb_buf, offset: 0 }, mk_w(3), GlimmerBuf { buf: &yb_u_ref, offset: 0 }, in_dim as u32, d[3] as u32, bsz as u32);
            });
            let read = |b: &MetalBuffer, len: usize| -> Vec<f32> {
                let mut v = vec![0.0f32; len];
                unsafe { std::ptr::copy_nonoverlapping(b.contents_ptr() as *const f32, v.as_mut_ptr(), len); }
                v
            };
            for (name, got_b, ref_b, od) in [
                ("fused4_y0", &yb0, &yb_g_ref, d[0]),
                ("fused4_y1", &yb1, &yb1_ref, d[1]),
                ("fused4_y2", &yb2, &yb2_ref, d[2]),
                ("fused4_y3", &yb3, &yb_u_ref, d[3]),
            ] {
                let g = read(got_b, bsz * od);
                let r = read(ref_b, bsz * od);
                let err = g.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-4, "B={bsz} {name} err={err}");
            }
            let gs = read(&yb_silu, bsz * d[0]);
            let gg = read(&yb_g_ref, bsz * d[0]);
            let gu = read(&yb_u_ref, bsz * d[3]);
            let mut max_err = 0.0f32;
            for i in 0..bsz * d[0] {
                let exp = (gg[i] / (1.0 + (-gg[i]).exp())) * gu[i];
                max_err = max_err.max((gs[i] - exp).abs());
            }
            assert!(max_err < 1e-3, "B={bsz} mma16x16_fused2_silu err={max_err}");
        }
    }

    #[test]
    fn glimmer_dflash2_bf16_mma_conv_and_topk16_parity() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        // 1. BF16 MMA 32x64 parity
        let in_dim = 256usize;
        let out_dim = 128usize;
        let seq_len = 16usize;
        let x: Vec<f32> = (0..seq_len * in_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();
        let w_f32: Vec<f32> = (0..out_dim * in_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.04).collect();
        let w_bf16: Vec<u8> = w_f32.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect();
        let x_buf = ctx.alloc_buffer(x.len() * 4).unwrap();
        let w_buf = ctx.alloc_buffer(w_bf16.len()).unwrap();
        let y_buf = ctx.alloc_buffer(seq_len * out_dim * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr(), x_buf.contents_ptr() as *mut f32, x.len());
            std::ptr::copy_nonoverlapping(w_bf16.as_ptr(), w_buf.contents_ptr(), w_bf16.len());
        }

        // 2. Top-16 2-pass parity on 40000-vocab x 3 rows
        let vocab = 40_000usize;
        let rows = 3usize;
        let mut logits = vec![-10.0f32; rows * vocab];
        let mut expected_top = vec![Vec::<(usize, f32)>::new(); rows];
        for r in 0..rows {
            for k in 0..20usize {
                let idx = (r * 7919 + k * 1733 + 17) % vocab;
                let val = 5.0 + k as f32 * 0.75 + r as f32 * 0.1;
                logits[r * vocab + idx] = val;
                expected_top[r].push((idx, val));
            }
            expected_top[r].sort_by(|a, b| b.1.total_cmp(&a.1));
            expected_top[r].truncate(16);
        }
        let l_buf = ctx.alloc_buffer(logits.len() * 4).unwrap();
        let bv_buf = ctx.alloc_buffer(rows * 1024 * 4).unwrap();
        let bi_buf = ctx.alloc_buffer(rows * 1024 * 4).unwrap();
        let ov_buf = ctx.alloc_buffer(rows * 16 * 4).unwrap();
        let oi_buf = ctx.alloc_buffer(rows * 16 * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(logits.as_ptr(), l_buf.contents_ptr() as *mut f32, logits.len());
        }

        let disp = KernelDispatcher::new(&ctx);
        disp.run_sync(|enc| {
            encode_glimmer_bf16_matmul_mma16x64(
                &ctx, enc,
                GlimmerBuf { buf: &x_buf, offset: 0 },
                GlimmerBuf { buf: &w_buf, offset: 0 },
                GlimmerBuf { buf: &y_buf, offset: 0 },
                in_dim as u32, out_dim as u32, seq_len as u32,
            );
            encode_glimmer_topk16_2pass(
                &ctx, enc,
                GlimmerBuf { buf: &l_buf, offset: 0 },
                GlimmerBuf { buf: &bv_buf, offset: 0 },
                GlimmerBuf { buf: &bi_buf, offset: 0 },
                GlimmerBuf { buf: &ov_buf, offset: 0 },
                GlimmerBuf { buf: &oi_buf, offset: 0 },
                vocab as u32, rows as u32,
            );
        });

        let mut y_gpu = vec![0.0f32; seq_len * out_dim];
        let mut top_v = vec![0.0f32; rows * 16];
        let mut top_i = vec![0u32; rows * 16];
        unsafe {
            std::ptr::copy_nonoverlapping(y_buf.contents_ptr() as *const f32, y_gpu.as_mut_ptr(), y_gpu.len());
            std::ptr::copy_nonoverlapping(ov_buf.contents_ptr() as *const f32, top_v.as_mut_ptr(), top_v.len());
            std::ptr::copy_nonoverlapping(oi_buf.contents_ptr() as *const u32, top_i.as_mut_ptr(), top_i.len());
        }
        let mut max_err = 0.0f32;
        for t in 0..seq_len {
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for k in 0..in_dim {
                    acc += x[t * in_dim + k] * bf16::from_f32(w_f32[o * in_dim + k]).to_f32();
                }
                max_err = max_err.max((acc - y_gpu[t * out_dim + o]).abs());
            }
        }
        assert!(max_err < 1e-2, "bf16_mma32x64 max_err={max_err}");

        for r in 0..rows {
            for k in 0..16 {
                assert_eq!(top_i[r * 16 + k] as usize, expected_top[r][k].0, "topk16 idx mismatch row={r} k={k}");
                assert!((top_v[r * 16 + k] - expected_top[r][k].1).abs() < 1e-5);
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_glimmer_roofline_diag() {
        use std::time::Instant;
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let disp = KernelDispatcher::new(&ctx);
        let in_dim = 19968usize;
        let out_dim = 6656usize;
        let packed_bytes = out_dim * in_dim / 2; // 66.45 MB
        let sb_bytes = out_dim * (in_dim / 256) * 2; // 1.04 MB each
        let total_w = packed_bytes + 2 * sb_bytes; // 68.53 MB

        let w_buf = ctx.alloc_buffer(total_w + 64).unwrap();
        let x_buf = ctx.alloc_buffer(256 * in_dim * 4).unwrap();
        let y_buf = ctx.alloc_buffer(256 * out_dim * 4).unwrap();
        // Touch memory so pages are resident
        unsafe {
            std::ptr::write_bytes(w_buf.contents_ptr(), 0x55, total_w + 64);
            std::ptr::write_bytes(x_buf.contents_ptr(), 0x3C, 256 * in_dim * 4);
        }

        let x = GlimmerBuf { buf: &x_buf, offset: 0 };
        let y = GlimmerBuf { buf: &y_buf, offset: 0 };

        for &pad in &[0usize, 8usize] {
            let w = FracQ4Weight {
                packed: GlimmerBuf { buf: &w_buf, offset: pad },
                scale: GlimmerBuf { buf: &w_buf, offset: pad + packed_bytes },
                offset: GlimmerBuf { buf: &w_buf, offset: pad + packed_bytes + sb_bytes },
            };
            // Warmup
            disp.run_sync(|enc| {
                encode_glimmer_matmul_frac_q4_u4_2row(&ctx, enc, x, w, y, in_dim as u32, out_dim as u32, 1);
            });
            let iters = 30;
            let t0 = Instant::now();
            disp.run_sync(|enc| {
                for _ in 0..iters {
                    encode_glimmer_matmul_frac_q4_u4_2row(&ctx, enc, x, w, y, in_dim as u32, out_dim as u32, 1);
                }
            });
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!("qmv_fast (pad={pad}): {ms:.3} ms ({:.1} GB/s)", (total_w as f64 / 1e9) / (ms / 1000.0));

            let t_old = Instant::now();
            let pso_old = ctx.pipeline("glimmer_matmul_frac_q4_u4_2row_f32");
            let byte_rem_old = (w.packed.offset & 15) as u32;
            let base_off_old = w.packed.offset & !15;
            disp.run_sync(|enc| {
                for _ in 0..iters {
                    enc.setComputePipelineState(&pso_old);
                    bind(enc, x, 0);
                    bind(enc, GlimmerBuf { buf: w.packed.buf, offset: base_off_old }, 1);
                    bind(enc, w.scale, 2);
                    bind(enc, w.offset, 3);
                    bind(enc, y, 4);
                    set_u32(enc, in_dim as u32, 5);
                    set_u32(enc, out_dim as u32, 6);
                    set_u32(enc, 1, 7);
                    set_u32(enc, byte_rem_old, 8);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        grid(out_dim.div_ceil(16), 1, 1),
                        grid(64, 1, 1),
                    );
                }
            });
            let ms_old = t_old.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!("u4_2row  (pad={pad}): {ms_old:.3} ms ({:.1} GB/s)", (total_w as f64 / 1e9) / (ms_old / 1000.0));

            let t1 = Instant::now();
            disp.run_sync(|enc| {
                for _ in 0..iters {
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y, in_dim as u32, out_dim as u32, 16);
                }
            });
            let ms16 = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!(
                "mma16x32 B=16 (pad={pad}): {ms16:.3} ms ({:.1} GB/s, {:.2} TF/s)",
                (total_w as f64 / 1e9) / (ms16 / 1000.0),
                (2.0 * 16.0 * out_dim as f64 * in_dim as f64 / 1e12) / (ms16 / 1000.0)
            );

            let t1_gen = Instant::now();
            let pso_gen = ctx.pipeline("glimmer_matmul_frac_q4_mma16x32_f32");
            let byte_rem = (w.packed.offset & 15) as u32;
            let base_off = w.packed.offset & !15;
            disp.run_sync(|enc| {
                for _ in 0..iters {
                    enc.setComputePipelineState(&pso_gen);
                    bind(enc, x, 0);
                    bind(enc, GlimmerBuf { buf: w.packed.buf, offset: base_off }, 1);
                    bind(enc, w.scale, 2);
                    bind(enc, w.offset, 3);
                    bind(enc, y, 4);
                    set_u32(enc, in_dim as u32, 5);
                    set_u32(enc, out_dim as u32, 6);
                    set_u32(enc, 16, 7);
                    set_u32(enc, byte_rem, 8);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        grid(out_dim.div_ceil(32), 1, 1),
                        grid(64, 1, 1),
                    );
                }
            });
            let ms16_gen = t1_gen.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!(
                "mma16x32_gen B=16 (pad={pad}): {ms16_gen:.3} ms ({:.1} GB/s, {:.2} TF/s)",
                (total_w as f64 / 1e9) / (ms16_gen / 1000.0),
                (2.0 * 16.0 * out_dim as f64 * in_dim as f64 / 1e12) / (ms16_gen / 1000.0)
            );

            // Phase 2b winner timing: mma8x32_a8_f32 at B=8!
            for &(label, pso_name, bn, tg, bsz) in &[
                ("mma8x32_a8_f32", "glimmer_matmul_frac_q4_mma8x32_a8_f32", 32usize, 64usize, 8u32),
            ] {
                let pso = ctx.pipeline(pso_name);
                disp.run_sync(|enc| {
                    enc.setComputePipelineState(&pso);
                    bind(enc, x, 0); bind(enc, w.packed, 1); bind(enc, w.scale, 2); bind(enc, w.offset, 3); bind(enc, y, 4);
                    set_u32(enc, in_dim as u32, 5); set_u32(enc, out_dim as u32, 6); set_u32(enc, bsz, 7);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(out_dim.div_ceil(bn), 1, 1), grid(tg, 1, 1));
                });
                let tt = Instant::now();
                disp.run_sync(|enc| {
                    for _ in 0..iters {
                        enc.setComputePipelineState(&pso);
                        bind(enc, x, 0); bind(enc, w.packed, 1); bind(enc, w.scale, 2); bind(enc, w.offset, 3); bind(enc, y, 4);
                        set_u32(enc, in_dim as u32, 5); set_u32(enc, out_dim as u32, 6); set_u32(enc, bsz, 7);
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(out_dim.div_ceil(bn), 1, 1), grid(tg, 1, 1));
                    }
                });
                let msx = tt.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                println!(
                    "{label} B={bsz} (pad={pad}): {msx:.3} ms ({:.1} GB/s, {:.2} TF/s)",
                    (total_w as f64 / 1e9) / (msx / 1000.0),
                    (2.0 * bsz as f64 * out_dim as f64 * in_dim as f64 / 1e12) / (msx / 1000.0)
                );
            }

            // Benchmark fused2_silu vs 2x mma16x32 + silu_mul_quant on 6656 x 19968 (B=16)
            let y2_buf = ctx.alloc_buffer(256 * out_dim * 4).unwrap();
            let y2 = GlimmerBuf { buf: &y2_buf, offset: 0 };
            let iters_f = 15;
            let tu = Instant::now();
            disp.run_sync(|enc| {
                for _ in 0..iters_f {
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y, in_dim as u32, out_dim as u32, 16);
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y2, in_dim as u32, out_dim as u32, 16);
                    encode_glimmer_silu_mul_quant(&ctx, enc, y, y2, y, out_dim as u32, 16, false);
                }
            });
            let ms_unfused2 = tu.elapsed().as_secs_f64() * 1000.0 / iters_f as f64;
            let tf2 = Instant::now();
            disp.run_sync(|enc| {
                for _ in 0..iters_f {
                    encode_glimmer_matmul_frac_q4_mma16x16_fused2_silu(&ctx, enc, x, w, w, y, in_dim as u32, out_dim as u32, 16);
                }
            });
            let ms_fused2 = tf2.elapsed().as_secs_f64() * 1000.0 / iters_f as f64;
            println!(
                "MLP gate+up+silu B=16 (pad={pad}): unfused={ms_unfused2:.3} ms vs fused2={ms_fused2:.3} ms ({:.2}x)",
                ms_unfused2 / ms_fused2
            );

            // Benchmark fused4 QKVG [4096, 256, 256, 4096] vs 4x mma16x32 on in_dim=6656 (B=16)
            let tu4 = Instant::now();
            disp.run_sync(|enc| {
                for _ in 0..iters_f {
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y, in_dim as u32, 4096, 16);
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y, in_dim as u32, 256, 16);
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y, in_dim as u32, 256, 16);
                    encode_glimmer_matmul_frac_q4_mma16x32(&ctx, enc, x, w, y, in_dim as u32, 4096, 16);
                }
            });
            let ms_unfused4 = tu4.elapsed().as_secs_f64() * 1000.0 / iters_f as f64;
            let tf4 = Instant::now();
            disp.run_sync(|enc| {
                for _ in 0..iters_f {
                    encode_glimmer_matmul_frac_q4_mma16x32_fused4(&ctx, enc, x, w, w, w, w, y, y, y, y, in_dim as u32, 16, [4096, 256, 256, 4096]);
                }
            });
            let ms_fused4 = tf4.elapsed().as_secs_f64() * 1000.0 / iters_f as f64;
            println!(
                "QKVG fused4 B=16 (pad={pad}): unfused={ms_unfused4:.3} ms vs fused4={ms_fused4:.3} ms ({:.2}x)",
                ms_unfused4 / ms_fused4
            );

            for &b in &[64u32, 128, 256] {
                let t2 = Instant::now();
                disp.run_sync(|enc| {
                    for _ in 0..10 {
                        encode_glimmer_matmul_frac_q4_mma64x64(&ctx, enc, x, w, y, in_dim as u32, out_dim as u32, b);
                    }
                });
                let msb = t2.elapsed().as_secs_f64() * 1000.0 / 10.0;
                println!(
                    "mma64x64_h16acc B={b} (pad={pad}): {msb:.3} ms ({:.2} TF/s)",
                    (2.0 * b as f64 * out_dim as f64 * in_dim as f64 / 1e12) / (msb / 1000.0)
                );
            }
        }

        // Apples-to-apples calibration against champion Qwen4 kernels on the EXACT same 6656 x 19968 matrix!
        let q4_slice = crate::qwen4_kernels::MlxAffineWeight {
            weight: crate::qwen4_kernels::BufSlice { buf: &w_buf, offset: 0 },
            scales: crate::qwen4_kernels::BufSlice { buf: &w_buf, offset: packed_bytes },
            biases: crate::qwen4_kernels::BufSlice { buf: &w_buf, offset: packed_bytes + sb_bytes },
            bits: 4,
            group_size: 64,
        };
        let xb = crate::qwen4_kernels::BufSlice { buf: &x_buf, offset: 0 };
        let yb = crate::qwen4_kernels::BufSlice { buf: &y_buf, offset: 0 };
        let tq1 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..30 {
                crate::qwen4_kernels::encode_qwen4_matmul_mlx(&ctx, enc, xb, q4_slice, yb, in_dim as u32, out_dim as u32, 1);
            }
        });
        let msq1 = tq1.elapsed().as_secs_f64() * 1000.0 / 30.0;
        println!("QWEN4 B=1 u4_2row (pad=0, gs=64): {msq1:.3} ms ({:.1} GB/s)", (total_w as f64 / 1e9) / (msq1 / 1000.0));
        let tq8 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..20 {
                crate::qwen4_kernels::encode_qwen4_matmul_mlx(&ctx, enc, xb, q4_slice, yb, in_dim as u32, out_dim as u32, 8);
            }
        });
        let msq8 = tq8.elapsed().as_secs_f64() * 1000.0 / 20.0;
        println!("QWEN4 B=8 batch (pad=0, gs=64): {msq8:.3} ms ({:.1} GB/s)", (total_w as f64 / 1e9) / (msq8 / 1000.0));
        let tq128 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..10 {
                crate::qwen4_kernels::encode_qwen4_matmul_mlx(&ctx, enc, xb, q4_slice, yb, in_dim as u32, out_dim as u32, 128);
            }
        });
        let msq128 = tq128.elapsed().as_secs_f64() * 1000.0 / 10.0;
        println!("QWEN4 B=128 mma64x64 (pad=0, gs=64): {msq128:.3} ms ({:.2} TF/s)", (2.0 * 128.0 * out_dim as f64 * in_dim as f64 / 1e12) / (msq128 / 1000.0));

        // BF16 conv_proj [1664, 6656] B=16: mma32x64 vs mma16x64
        let conv_in = 6656u32;
        let conv_out = 1664u32;
        let conv_bytes = (conv_in as usize) * (conv_out as usize) * 2;
        let tb1 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..30 {
                encode_glimmer_bf16_matmul_mma32x64(&ctx, enc, x, GlimmerBuf { buf: &w_buf, offset: 0 }, y, conv_in, conv_out, 16);
            }
        });
        let msb32 = tb1.elapsed().as_secs_f64() * 1000.0 / 30.0;
        let tb2 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..30 {
                encode_glimmer_bf16_matmul_mma16x64(&ctx, enc, x, GlimmerBuf { buf: &w_buf, offset: 0 }, y, conv_in, conv_out, 16);
            }
        });
        let msb16 = tb2.elapsed().as_secs_f64() * 1000.0 / 30.0;
        println!("BF16 conv B=16 mma32x64: {msb32:.3} ms ({:.1} GB/s, 10x={:.2} ms)", (conv_bytes as f64 / 1e9) / (msb32 / 1000.0), msb32 * 10.0);
        println!("BF16 conv B=16 mma16x64: {msb16:.3} ms ({:.1} GB/s, 10x={:.2} ms)", (conv_bytes as f64 / 1e9) / (msb16 / 1000.0), msb16 * 10.0);
    }

    #[test]
    fn glimmer_qk_norm_rope_kv_and_gqa_decode_vs_prefill_parity() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let num_heads = 32usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let seq_len = 6usize;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let q_init: Vec<f32> = (0..seq_len * q_dim).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let k_init: Vec<f32> = (0..seq_len * kv_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.09).collect();
        let v_init: Vec<f32> = (0..seq_len * kv_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.11).collect();

        let q_buf = ctx.alloc_buffer(q_init.len() * 4).unwrap();
        let k_buf = ctx.alloc_buffer(k_init.len() * 4).unwrap();
        let v_buf = ctx.alloc_buffer(v_init.len() * 4).unwrap();
        let k_cache = ctx.alloc_buffer(64 * kv_dim * 2).unwrap();
        let v_cache = ctx.alloc_buffer(64 * kv_dim * 2).unwrap();
        let out_prefill = ctx.alloc_buffer(seq_len * q_dim * 4).unwrap();
        let out_decode = ctx.alloc_buffer(q_dim * 4).unwrap();
        let p_out = ctx.alloc_buffer(num_heads * 16 * head_dim * 4).unwrap();
        let p_ml = ctx.alloc_buffer(num_heads * 16 * 2 * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(q_init.as_ptr(), q_buf.contents_ptr() as *mut f32, q_init.len());
            std::ptr::copy_nonoverlapping(k_init.as_ptr(), k_buf.contents_ptr() as *mut f32, k_init.len());
            std::ptr::copy_nonoverlapping(v_init.as_ptr(), v_buf.contents_ptr() as *mut f32, v_init.len());
        }
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let disp = KernelDispatcher::new(&ctx);
        disp.run_sync(|enc| {
            encode_glimmer_qk_norm_rope_kv_write_f16(
                &ctx, enc,
                GlimmerBuf { buf: &q_buf, offset: 0 },
                GlimmerBuf { buf: &k_buf, offset: 0 },
                GlimmerBuf { buf: &v_buf, offset: 0 },
                GlimmerBuf { buf: &k_cache, offset: 0 },
                GlimmerBuf { buf: &v_cache, offset: 0 },
                num_heads as u32, num_kv_heads as u32, head_dim as u32,
                0, seq_len as u32, 500_000.0, 1e-5, 3.87, 63,
            );
            encode_glimmer_gqa_prefill_f16(
                &ctx, enc,
                GlimmerBuf { buf: &q_buf, offset: 0 },
                GlimmerBuf { buf: &k_cache, offset: 0 },
                GlimmerBuf { buf: &v_cache, offset: 0 },
                GlimmerBuf { buf: &out_prefill, offset: 0 },
                GlimmerBuf { buf: &p_out, offset: 0 },
                GlimmerBuf { buf: &p_ml, offset: 0 },
                0, seq_len as u32, 2048, num_heads as u32, num_kv_heads as u32, attn_scale, 63,
            );
            // Decode on last token q[seq_len - 1] MUST match prefill[seq_len - 1] bit-for-bit!
            encode_glimmer_gqa_decode_f16(
                &ctx, enc,
                GlimmerBuf { buf: &q_buf, offset: (seq_len - 1) * q_dim * 4 },
                GlimmerBuf { buf: &k_cache, offset: 0 },
                GlimmerBuf { buf: &v_cache, offset: 0 },
                GlimmerBuf { buf: &out_decode, offset: 0 },
                GlimmerBuf { buf: &p_out, offset: 0 },
                GlimmerBuf { buf: &p_ml, offset: 0 },
                seq_len as u32, 2048, num_heads as u32, num_kv_heads as u32, attn_scale, 63, 16,
            );
        });
        let mut pf = vec![0.0f32; seq_len * q_dim];
        let mut dc = vec![0.0f32; q_dim];
        unsafe {
            std::ptr::copy_nonoverlapping(out_prefill.contents_ptr() as *const f32, pf.as_mut_ptr(), pf.len());
            std::ptr::copy_nonoverlapping(out_decode.contents_ptr() as *const f32, dc.as_mut_ptr(), dc.len());
        }
        let last_pf = &pf[(seq_len - 1) * q_dim..];
        let max_err = last_pf.iter().zip(dc.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 2e-3, "prefill vs decode GQA mismatch max_err={max_err}");
    }

    #[test]
    fn glimmer_flash_prefill_and_verify_splitk_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let disp = KernelDispatcher::new(&ctx);
        let num_heads = 32usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let ring_cap = 4096usize;
        let ring_mask = (ring_cap - 1) as u32;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        // Populate a 4096-slot FP16 KV cache (covers both global and wrapped SWA ring!)
        let k_cache = ctx.alloc_buffer(ring_cap * kv_dim * 2).unwrap();
        let v_cache = ctx.alloc_buffer(ring_cap * kv_dim * 2).unwrap();
        unsafe {
            let kp = k_cache.contents_ptr() as *mut f16;
            let vp = v_cache.contents_ptr() as *mut f16;
            for t in 0..ring_cap {
                for d in 0..kv_dim {
                    let kv = (((t * 13 + d * 7) % 31) as f32 - 15.0) * 0.08;
                    let vv = (((t * 17 + d * 5) % 29) as f32 - 14.0) * 0.09;
                    *kp.add(t * kv_dim + d) = f16::from_f32(kv);
                    *vp.add(t * kv_dim + d) = f16::from_f32(vv);
                }
            }
        }

        let p_out = ctx.alloc_buffer(16 * num_heads * 16 * head_dim * 4).unwrap();
        let p_ml = ctx.alloc_buffer(16 * num_heads * 16 * 2 * 4).unwrap();

        for &(start_pos, seq_len, window, use_ring) in &[
            (0usize, 8usize, 0u32, false),
            (0, 16, 2048, true),
            (0, 48, 2048, true),
            (2500, 8, 2048, true),
            (2500, 16, 0, false),
            (2500, 48, 2048, true),
            (2500, 48, 0, false),
        ] {
            let q_init: Vec<f32> = (0..seq_len * q_dim)
                .map(|i| (((i * 11 + start_pos) % 23) as f32 - 11.0) * 0.12)
                .collect();
            let q_buf = ctx.alloc_from_slice(&q_init).unwrap();
            let out_flash = ctx.alloc_buffer(seq_len * q_dim * 4).unwrap();
            let out_ref = ctx.alloc_buffer(seq_len * q_dim * 4).unwrap();
            let rm = if use_ring { ring_mask } else { 0u32 };

            disp.run_sync(|enc| {
                encode_glimmer_gqa_prefill_f16(
                    &ctx,
                    enc,
                    GlimmerBuf { buf: &q_buf, offset: 0 },
                    GlimmerBuf { buf: &k_cache, offset: 0 },
                    GlimmerBuf { buf: &v_cache, offset: 0 },
                    GlimmerBuf { buf: &out_flash, offset: 0 },
                    GlimmerBuf { buf: &p_out, offset: 0 },
                    GlimmerBuf { buf: &p_ml, offset: 0 },
                    start_pos as u32,
                    seq_len as u32,
                    window,
                    num_heads as u32,
                    num_kv_heads as u32,
                    attn_scale,
                    rm,
                );
                // Direct scalar reference
                let pso = ctx.pipeline("glimmer_gqa_prefill_f16");
                enc.setComputePipelineState(&pso);
                bind(enc, GlimmerBuf { buf: &q_buf, offset: 0 }, 0);
                bind(enc, GlimmerBuf { buf: &k_cache, offset: 0 }, 1);
                bind(enc, GlimmerBuf { buf: &v_cache, offset: 0 }, 2);
                bind(enc, GlimmerBuf { buf: &out_ref, offset: 0 }, 3);
                set_u32(enc, start_pos as u32, 4);
                set_u32(enc, seq_len as u32, 5);
                set_u32(enc, window, 6);
                set_u32(enc, num_heads as u32, 7);
                set_u32(enc, num_kv_heads as u32, 8);
                set_f32(enc, attn_scale, 9);
                set_u32(enc, rm, 10);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    grid(num_heads, seq_len, 1),
                    grid(128, 1, 1),
                );
            });

            let mut got = vec![0.0f32; seq_len * q_dim];
            let mut want = vec![0.0f32; seq_len * q_dim];
            unsafe {
                std::ptr::copy_nonoverlapping(out_flash.contents_ptr() as *const f32, got.as_mut_ptr(), got.len());
                std::ptr::copy_nonoverlapping(out_ref.contents_ptr() as *const f32, want.as_mut_ptr(), want.len());
            }
            let max_err = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let nans = got.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(nans, 0, "NaNs in flash attn start={start_pos} seq={seq_len} win={window}");
            assert!(
                max_err < 2e-3,
                "flash attn parity fail start={start_pos} seq={seq_len} win={window} ring={use_ring}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn glimmer_dflash2_flash_attn_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let disp = KernelDispatcher::new(&ctx);
        let num_heads = 32usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let ring_cap = 4096usize;
        let ring_mask = (ring_cap - 1) as u32;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        let k_ctx = ctx.alloc_buffer(ring_cap * kv_dim * 2).unwrap();
        let v_ctx = ctx.alloc_buffer(ring_cap * kv_dim * 2).unwrap();
        unsafe {
            let kp = k_ctx.contents_ptr() as *mut f16;
            let vp = v_ctx.contents_ptr() as *mut f16;
            for t in 0..ring_cap {
                for d in 0..kv_dim {
                    *kp.add(t * kv_dim + d) = f16::from_f32((((t * 7 + d * 11) % 29) as f32 - 14.0) * 0.08);
                    *vp.add(t * kv_dim + d) = f16::from_f32((((t * 13 + d * 3) % 27) as f32 - 13.0) * 0.09);
                }
            }
        }
        let q_init: Vec<f32> = (0..block_size * q_dim).map(|i| (((i * 5) % 23) as f32 - 11.0) * 0.11).collect();
        let kb_init: Vec<f32> = (0..block_size * kv_dim).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.10).collect();
        let vb_init: Vec<f32> = (0..block_size * kv_dim).map(|i| (((i * 9) % 17) as f32 - 8.0) * 0.10).collect();
        let q_buf = ctx.alloc_from_slice(&q_init).unwrap();
        let kb_buf = ctx.alloc_from_slice(&kb_init).unwrap();
        let vb_buf = ctx.alloc_from_slice(&vb_init).unwrap();
        let p_out = ctx.alloc_buffer(block_size * num_heads * 4 * head_dim * 4).unwrap();
        let p_ml = ctx.alloc_buffer(block_size * num_heads * 4 * 2 * 4).unwrap();

        for &ctx_len in &[152usize, 2500usize, 4300usize] {
            let out_flash = ctx.alloc_buffer(block_size * q_dim * 4).unwrap();
            let out_ref = ctx.alloc_buffer(block_size * q_dim * 4).unwrap();
            disp.run_sync(|enc| {
                encode_glimmer_dflash2_attn(
                    &ctx,
                    enc,
                    GlimmerBuf { buf: &q_buf, offset: 0 },
                    GlimmerBuf { buf: &k_ctx, offset: 0 },
                    GlimmerBuf { buf: &v_ctx, offset: 0 },
                    GlimmerBuf { buf: &kb_buf, offset: 0 },
                    GlimmerBuf { buf: &vb_buf, offset: 0 },
                    GlimmerBuf { buf: &out_flash, offset: 0 },
                    GlimmerBuf { buf: &p_out, offset: 0 },
                    GlimmerBuf { buf: &p_ml, offset: 0 },
                    ctx_len as u32,
                    block_size as u32,
                    2048,
                    num_heads as u32,
                    num_kv_heads as u32,
                    attn_scale,
                    ring_mask,
                );
                let pso = ctx.pipeline("glimmer_dflash2_attn_f16");
                enc.setComputePipelineState(&pso);
                bind(enc, GlimmerBuf { buf: &q_buf, offset: 0 }, 0);
                bind(enc, GlimmerBuf { buf: &k_ctx, offset: 0 }, 1);
                bind(enc, GlimmerBuf { buf: &v_ctx, offset: 0 }, 2);
                bind(enc, GlimmerBuf { buf: &kb_buf, offset: 0 }, 3);
                bind(enc, GlimmerBuf { buf: &vb_buf, offset: 0 }, 4);
                bind(enc, GlimmerBuf { buf: &out_ref, offset: 0 }, 5);
                set_u32(enc, ctx_len as u32, 6);
                set_u32(enc, block_size as u32, 7);
                set_u32(enc, 2048, 8);
                set_u32(enc, num_heads as u32, 9);
                set_u32(enc, num_kv_heads as u32, 10);
                set_f32(enc, attn_scale, 11);
                set_u32(enc, ring_mask, 12);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    grid(num_heads, block_size, 1),
                    grid(128, 1, 1),
                );
            });
            let mut got = vec![0.0f32; block_size * q_dim];
            let mut want = vec![0.0f32; block_size * q_dim];
            unsafe {
                std::ptr::copy_nonoverlapping(out_flash.contents_ptr() as *const f32, got.as_mut_ptr(), got.len());
                std::ptr::copy_nonoverlapping(out_ref.contents_ptr() as *const f32, want.as_mut_ptr(), want.len());
            }
            let max_err = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                max_err < 2e-3,
                "dflash2 flash attn parity fail ctx_len={ctx_len}: max_err={max_err}"
            );
        }
    }

    #[test]
    fn glimmer_verify_sampled_gpu_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let disp = KernelDispatcher::new(&ctx);
        let vocab = 1024usize;
        let num_rows = 3usize;
        let temp = 0.6f32;
        let inv_t = 1.0f32 / temp;

        let mut logits = vec![0.0f32; num_rows * vocab];
        for r in 0..num_rows {
            for v in 0..vocab {
                logits[r * vocab + v] = (((r * 17 + v * 13) % 97) as f32 - 48.0) * 0.1;
            }
            // Give a few strong peaks
            logits[r * vocab + 10] = 6.0;
            logits[r * vocab + 20] = 5.5;
            logits[r * vocab + 30] = 4.8;
        }
        let logits_buf = ctx.alloc_from_slice(&logits).unwrap();
        let bm = ctx.alloc_buffer(num_rows * 256 * 4).unwrap();
        let bl = ctx.alloc_buffer(num_rows * 256 * 4).unwrap();
        let rml = ctx.alloc_buffer(num_rows * 2 * 4).unwrap();
        let brs = ctx.alloc_buffer(256 * 4).unwrap();
        let out_id = ctx.alloc_buffer(16).unwrap();

        disp.run_sync(|enc| {
            encode_glimmer_verify_softmax_stats(
                &ctx, enc,
                GlimmerBuf { buf: &logits_buf, offset: 0 },
                GlimmerBuf { buf: &bm, offset: 0 },
                GlimmerBuf { buf: &bl, offset: 0 },
                GlimmerBuf { buf: &rml, offset: 0 },
                vocab as u32, num_rows as u32, inv_t,
            );
        });
        for r in 0..num_rows {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let cpu_m = row.iter().map(|&x| x * inv_t).fold(f32::NEG_INFINITY, f32::max);
            let cpu_l: f32 = row.iter().map(|&x| (x * inv_t - cpu_m).exp()).sum();
            let (gpu_m, gpu_l) = unsafe {
                let ptr = rml.contents_ptr() as *const f32;
                (*ptr.add(r * 2), *ptr.add(r * 2 + 1))
            };
            assert!((cpu_m - gpu_m).abs() < 1e-5, "row_max mismatch {cpu_m} vs {gpu_m}");
            assert!((cpu_l - gpu_l).abs() / cpu_l < 1e-5, "row_sum mismatch {cpu_l} vs {gpu_l}");
        }

        // Check residual CDF sampling matches exact theoretical normalize(max(0, p - q))!
        let mut cids = [u32::MAX; 16];
        let mut qps = [0.0f32; 16];
        cids[0] = 10; qps[0] = 0.85; // over-predicted (suppressed in residual)
        cids[1] = 20; qps[1] = 0.15;
        let cids_buf = ctx.alloc_from_slice(&cids).unwrap();
        let qps_buf = ctx.alloc_from_slice(&qps).unwrap();

        let row0 = &logits[..vocab];
        let cpu_m = row0.iter().map(|&x| x * inv_t).fold(f32::NEG_INFINITY, f32::max);
        let cpu_l: f32 = row0.iter().map(|&x| (x * inv_t - cpu_m).exp()).sum();
        let mut expected = vec![0.0f32; vocab];
        let mut r_sum = 0.0f32;
        for v in 0..vocab {
            let p = (row0[v] * inv_t - cpu_m).exp() / cpu_l;
            let q = if v == 10 { 0.85 } else if v == 20 { 0.15 } else { 0.0 };
            let rv = (p - q).max(0.0);
            expected[v] = rv;
            r_sum += rv;
        }
        for v in &mut expected {
            *v /= r_sum;
        }

        // Deterministic stratified quantile sweep across 2000 draws -> tight TV check!
        let n_draws = 2000usize;
        let mut counts = vec![0usize; vocab];
        for i in 0..n_draws {
            let u = (i as f32 + 0.5) / n_draws as f32;
            disp.run_sync(|enc| {
                encode_glimmer_verify_sample_residual(
                    &ctx, enc,
                    GlimmerBuf { buf: &logits_buf, offset: 0 },
                    GlimmerBuf { buf: &rml, offset: 0 },
                    GlimmerBuf { buf: &bm, offset: 0 },
                    GlimmerBuf { buf: &bl, offset: 0 },
                    GlimmerBuf { buf: &cids_buf, offset: 0 },
                    GlimmerBuf { buf: &qps_buf, offset: 0 },
                    GlimmerBuf { buf: &brs, offset: 0 },
                    GlimmerBuf { buf: &out_id, offset: 0 },
                    vocab as u32, 0, inv_t, u,
                );
            });
            let tok = unsafe { *(out_id.contents_ptr() as *const u32) } as usize;
            counts[tok] += 1;
        }
        let max_tv = (0..vocab)
            .map(|v| ((counts[v] as f32 / n_draws as f32) - expected[v]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_tv < 0.01, "residual GPU sampling TV error={max_tv} (counts[10]={})", counts[10]);
        assert_eq!(counts[10], 0, "over-predicted token 10 must have 0 residual mass");
    }
}
