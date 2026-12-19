//! Metal encode helpers for Muse Glimmer 1.5 fractional_q4 W4A8 paths.

use crate::context::{MetalBuffer, MetalContext};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLSize};
use objc2_metal::MTLComputeCommandEncoder as _;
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

#[inline]
unsafe fn set_u32(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: u32, idx: usize) {
    let ptr = NonNull::new_unchecked(&val as *const u32 as *mut std::ffi::c_void);
    enc.setBytes_length_atIndex(ptr, 4, idx);
}

#[inline]
unsafe fn set_f32(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: f32, idx: usize) {
    let ptr = NonNull::new_unchecked(&val as *const f32 as *mut std::ffi::c_void);
    enc.setBytes_length_atIndex(ptr, 4, idx);
}

#[inline]
unsafe fn bind(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, s: GlimmerBuf<'_>, idx: usize) {
    enc.setBuffer_offset_atIndex(Some(&*s.buf.raw), s.offset, idx);
}

#[inline]
fn grid(w: usize, h: usize, d: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: d,
    }
}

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
    let pso = ctx.pipeline("glimmer_matmul_frac_q4_f32");
    unsafe {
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
            grid((out_dim as usize + 3) / 4, seq_len as usize, 1),
            grid(128, 1, 1),
        );
    }
}

pub fn encode_glimmer_dynamic_quant(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    x_eff: GlimmerBuf<'_>,
    scale_out: GlimmerBuf<'_>,
    dim: u32,
) {
    let pso = ctx.pipeline("glimmer_dynamic_quant_int8_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, x_eff, 1);
        bind(enc, scale_out, 2);
        set_u32(enc, dim, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1, 1), grid(256, 1, 1));
    }
}

pub fn encode_glimmer_rms_norm(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x: GlimmerBuf<'_>,
    gamma: GlimmerBuf<'_>,
    y: GlimmerBuf<'_>,
    dim: u32,
    num_rows: u32,
    eps: f32,
    has_gamma: bool,
) {
    let pso = ctx.pipeline("glimmer_rms_norm_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, x, 0);
        bind(enc, gamma, 1);
        bind(enc, y, 2);
        set_u32(enc, dim, 3);
        set_u32(enc, num_rows, 4);
        set_f32(enc, eps, 5);
        set_u32(enc, if has_gamma { 1 } else { 0 }, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(256, num_rows as usize, 1), grid(256, 1, 1));
    }
}

pub fn encode_glimmer_sigmoid_gate_mul(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    attn: GlimmerBuf<'_>,
    gate_logits: GlimmerBuf<'_>,
    dim: u32,
) {
    let pso = ctx.pipeline("glimmer_sigmoid_gate_mul_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, attn, 0);
        bind(enc, gate_logits, 1);
        set_u32(enc, dim, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid((dim as usize + 255) / 256, 1, 1), grid(256, 1, 1));
    }
}

pub fn encode_glimmer_silu_mul(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    gate: GlimmerBuf<'_>,
    up: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    dim: u32,
    rows: u32,
) {
    let pso = ctx.pipeline("glimmer_silu_mul_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, gate, 0);
        bind(enc, up, 1);
        bind(enc, out, 2);
        set_u32(enc, dim, 3);
        set_u32(enc, rows, 4);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid((dim as usize + 255) / 256, rows as usize, 1),
            grid(256, 1, 1),
        );
    }
}

pub fn encode_glimmer_add_inplace(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    a: GlimmerBuf<'_>,
    b: GlimmerBuf<'_>,
    n: u32,
) {
    let pso = ctx.pipeline("glimmer_add_inplace_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, a, 0);
        bind(enc, b, 1);
        set_u32(enc, n, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid((n as usize + 255) / 256, 1, 1), grid(256, 1, 1));
    }
}

pub fn encode_glimmer_rope(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k: GlimmerBuf<'_>,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    pos: u32,
    theta: f32,
) {
    let pso = ctx.pipeline("glimmer_rope_gqa_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, q, 0);
        bind(enc, k, 1);
        set_u32(enc, num_heads, 2);
        set_u32(enc, num_kv_heads, 3);
        set_u32(enc, head_dim, 4);
        set_u32(enc, pos, 5);
        set_f32(enc, theta, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid((head_dim as usize / 2 + 255) / 256, (num_heads + num_kv_heads) as usize, 1),
            grid(256, 1, 1),
        );
    }
}

pub fn encode_glimmer_gqa_decode(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    q: GlimmerBuf<'_>,
    k_cache: GlimmerBuf<'_>,
    v_cache: GlimmerBuf<'_>,
    out: GlimmerBuf<'_>,
    seq_len: u32,
    window: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    qk_scale: f32,
) {
    let pso = ctx.pipeline("glimmer_gqa_decode_attn_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, q, 0);
        bind(enc, k_cache, 1);
        bind(enc, v_cache, 2);
        bind(enc, out, 3);
        set_u32(enc, seq_len, 4);
        set_u32(enc, window, 5);
        set_u32(enc, num_heads, 6);
        set_u32(enc, num_kv_heads, 7);
        set_u32(enc, head_dim, 8);
        set_f32(enc, qk_scale, 9);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(num_heads as usize, 1, 1), grid(1, 1, 1));
    }
}

pub fn encode_glimmer_logit_softcapping(
    ctx: &MetalContext,
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    logits: GlimmerBuf<'_>,
    vocab: u32,
    softcap: f32,
    mult: f32,
) {
    let pso = ctx.pipeline("glimmer_logit_softcapping_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, logits, 0);
        set_u32(enc, vocab, 1);
        set_f32(enc, softcap, 2);
        set_f32(enc, mult, 3);
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid((vocab as usize + 255) / 256, 1, 1), grid(256, 1, 1));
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
) {
    let pso = ctx.pipeline("glimmer_embed_frac_q4_f32");
    unsafe {
        enc.setComputePipelineState(&pso);
        bind(enc, token_ids, 0);
        bind(enc, embed.packed, 1);
        bind(enc, embed.scale, 2);
        bind(enc, embed.offset, 3);
        bind(enc, out, 4);
        set_u32(enc, hidden, 5);
        set_u32(enc, seq_len, 6);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            grid(hidden as usize, seq_len as usize, 1),
            grid(256, 1, 1),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::MetalContext;
    use crate::kernels::KernelDispatcher;
    use gallop_weights::{matmul_frac_q4_w8a_f32, quantize_dynamic_int8_per_token};
    use std::sync::Arc;

    #[test]
    fn glimmer_matmul_frac_q4_parity_on_metal() {
        let ctx = Arc::new(MetalContext::new().expect("metal"));
        let in_dim = 256usize;
        let out_dim = 64usize;
        let mut packed = vec![0u8; out_dim * in_dim / 2];
        for row in 0..out_dim {
            for b in 0..(in_dim / 2) {
                packed[row * (in_dim / 2) + b] = ((row + b) % 16) as u8 | ((((row + b + 3) % 16) as u8) << 4);
            }
        }
        let mut scales = vec![0u8; out_dim * (in_dim / 256) * 2];
        let mut offsets = scales.clone();
        for i in 0..out_dim * (in_dim / 256) {
            let sc = half::bf16::from_f32(0.25).to_bits().to_le_bytes();
            let off = half::bf16::from_f32(0.5).to_bits().to_le_bytes();
            scales[i * 2] = sc[0];
            scales[i * 2 + 1] = sc[1];
            offsets[i * 2] = off[0];
            offsets[i * 2 + 1] = off[1];
        }
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32) * 0.01).collect();
        let (xq, xs) = quantize_dynamic_int8_per_token(&x);
        let x_eff_vec: Vec<f32> = xq.iter().map(|&q| q as f32 * xs).collect();
        let cpu = matmul_frac_q4_w8a_f32(&x, &packed, &scales, &offsets, out_dim, in_dim);

        let w_buf = ctx
            .alloc_buffer(packed.len() + scales.len() + offsets.len())
            .unwrap();
        let y_buf = ctx.alloc_buffer(out_dim * 4).unwrap();
        let x_eff_buf = ctx.alloc_buffer(in_dim * 4).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(packed.as_ptr(), w_buf.contents_ptr(), packed.len());
            std::ptr::copy_nonoverlapping(
                scales.as_ptr(),
                w_buf.contents_ptr().add(packed.len()),
                scales.len(),
            );
            std::ptr::copy_nonoverlapping(
                offsets.as_ptr(),
                w_buf.contents_ptr().add(packed.len() + scales.len()),
                offsets.len(),
            );
            std::ptr::copy_nonoverlapping(
                x_eff_vec.as_ptr(),
                x_eff_buf.contents_ptr() as *mut f32,
                in_dim,
            );
        }
        let disp = KernelDispatcher::new(&ctx);
        disp.run_sync(|enc| {
            encode_glimmer_matmul_frac_q4(
                &ctx,
                enc,
                GlimmerBuf {
                    buf: &x_eff_buf,
                    offset: 0,
                },
                FracQ4Weight {
                    packed: GlimmerBuf {
                        buf: &w_buf,
                        offset: 0,
                    },
                    scale: GlimmerBuf {
                        buf: &w_buf,
                        offset: packed.len(),
                    },
                    offset: GlimmerBuf {
                        buf: &w_buf,
                        offset: packed.len() + scales.len(),
                    },
                },
                GlimmerBuf {
                    buf: &y_buf,
                    offset: 0,
                },
                in_dim as u32,
                out_dim as u32,
                1,
            );
        });
        let mut gpu = vec![0f32; out_dim];
        unsafe {
            std::ptr::copy_nonoverlapping(
                y_buf.contents_ptr() as *const f32,
                gpu.as_mut_ptr(),
                out_dim,
            );
        }
        let mut max_err = 0.0f32;
        for (a, b) in cpu.iter().zip(gpu.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 0.05, "max_err={max_err}");
    }
}