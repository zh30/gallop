use crate::context::{MetalBuffer, MetalContext};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLSize,
};
use std::ptr::NonNull;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EmbedNormParams {
    pub hidden_size: u32,
    pub num_tokens: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormParams {
    pub dim: u32,
    pub num_rows: u32,
    pub eps: f32,
    pub has_gamma: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct L2ClipParams {
    pub head_dim: u32,
    pub num_heads: u32,
    pub num_tokens: u32,
    pub threshold: f32,
    pub has_scale: u32,
    pub apply_tau: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttnResParams {
    pub hidden_size: u32,
    pub num_states: u32,
    pub num_queries: u32,
    pub num_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FusedNormAttnResParams {
    pub hidden_size: u32,
    pub num_states: u32,
    pub num_queries: u32,
    pub num_tokens: u32,
    pub eps: f32,
    pub apply_out_norm: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoopCtrlParams {
    pub hidden_size: u32,
    pub rank: u32,
    pub num_tokens: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SconvParams {
    pub channels: u32,
    pub num_tokens: u32,
    pub num_heads: u32,
    pub has_dynamic: u32,
    pub static_flipped: u32,
    pub add_residual: u32,
    pub save_snaps: u32,
    pub snap_stride_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MatmulParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub has_bias: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuantQ8Params {
    pub n: u32,
    pub k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RouterParams {
    pub hidden_size: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub num_tokens: u32,
    pub route_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nvfp4MoeParams {
    pub hidden_size: u32,
    pub inter_size: u32,
    pub top_k: u32,
    pub num_tokens: u32,
    pub situ_beta: f32,
    pub situ_lin_beta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InklingAttnParams {
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub kv_capacity: u32,
    pub past_len: u32,
    pub num_tokens: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FlashDecodeSplitParams {
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub sliding_window: u32,
    pub is_swa: u32,
    pub kv_capacity: u32,
    pub past_len: u32,
    pub num_tokens: u32,
    pub num_splits: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvFusedStoreParams {
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub is_swa: u32,
    pub kv_capacity: u32,
    pub past_len: u32,
    pub num_tokens: u32,
    pub k_clip_threshold: f32,
    pub v_norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RopeParams {
    pub num_heads: u32,
    pub head_dim: u32,
    pub num_tokens: u32,
    pub start_pos: u32,
    pub theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkMixParams {
    pub hidden_size: u32,
    pub num_tokens: u32,
    pub tok_offset: u32,
    pub eps: f32,
    pub alpha0: f32,
    pub alpha1: f32,
    pub alpha2: f32,
    pub alpha3: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkEmbedBlockParams {
    pub anchor_token_id: u32,
    pub hidden_size: u32,
    pub block_size: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkAddNormParams {
    pub hidden_size: u32,
    pub num_tokens: u32,
    pub eps: f32,
    pub add_residual: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkCtxKvParams {
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub num_tokens: u32,
    pub start_pos: u32,
    pub is_swa: u32,
    pub kv_capacity: u32,
    pub eps: f32,
    pub rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkBlockQkParams {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub start_pos: u32,
    pub eps: f32,
    pub rope_theta: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkBlockAttnParams {
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub ctx_len: u32,
    pub is_swa: u32,
    pub sliding_window: u32,
    pub kv_capacity: u32,
    pub num_splits: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkMarkovCtxParams {
    pub hidden_size: u32,
    pub rank: u32,
    pub n_spec: u32,
    pub rnn_in_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkMarkovStepParams {
    pub rank: u32,
    pub rnn_in_dim: u32,
    pub step: u32,
    pub reset_state: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkFoldParams {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkMarkovLogitsParams {
    pub vocab_size: u32,
    pub rank: u32,
    pub step: u32,
    pub write_logits: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DsparkArgmaxParams {
    pub num_partials: u32,
    pub step: u32,
}

#[inline]
unsafe fn set_bytes<T>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    val: &T,
    index: usize,
) {
    let ptr = NonNull::from(val).cast::<std::ffi::c_void>();
    // SAFETY: `val` is a valid shared reference for the duration of `setBytes_length_atIndex`.
    unsafe {
        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
    }
}

#[inline]
unsafe fn set_buf(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    buf: &MetalBuffer,
    offset: usize,
    index: usize,
) {
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&*buf.raw), offset, index);
    }
}

/// Low-overhead command encoder facade for Inkling 2 Mini fused GPU dispatch.
pub struct KernelDispatcher<'a> {
    pub ctx: &'a MetalContext,
}

impl<'a> KernelDispatcher<'a> {
    pub fn new(ctx: &'a MetalContext) -> Self {
        Self { ctx }
    }

    /// Explicit buffer memory barrier for `MTLDispatchType::Concurrent` compute encoders.
    #[inline]
    pub fn barrier(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    pub fn encode_embed_rms_norm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        token_ids: &MetalBuffer,
        embed_table: (&MetalBuffer, usize),
        norm_weight: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: EmbedNormParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("embed_rms_norm_bf16"));
        unsafe {
            set_buf(enc, token_ids, 0, 0);
            set_buf(enc, embed_table.0, embed_table.1, 1);
            set_buf(enc, norm_weight.0, norm_weight.1, 2);
            set_buf(enc, out, 0, 3);
            set_bytes(enc, &params, 4);
        }
        let grid = MTLSize {
            width: params.num_tokens as usize,
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    pub fn encode_rms_norm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuffer, usize),
        gamma_bf16: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        params: RmsNormParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("rms_norm_f32"));
        unsafe {
            set_buf(enc, x.0, x.1, 0);
            set_buf(enc, gamma_bf16.0, gamma_bf16.1, 1);
            set_buf(enc, out.0, out.1, 2);
            set_bytes(enc, &params, 3);
        }
        let tg_w = if params.dim <= 128 { 128 } else { 256 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_rows as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_l2_clip_scale(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        scale_bf16: (&MetalBuffer, usize),
        tau: &MetalBuffer,
        params: L2ClipParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("l2_clip_scale_f32"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, scale_bf16.0, scale_bf16.1, 1);
            set_buf(enc, tau, 0, 2);
            set_bytes(enc, &params, 3);
        }
        let tg_w = params.head_dim.clamp(32, 128) as usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.num_tokens * params.num_heads) as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_attn_res_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        norm_states: &MetalBuffer,
        queries_f32: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: AttnResParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("fused_attn_res_mix"));
        unsafe {
            set_buf(enc, norm_states, 0, 0);
            set_buf(enc, queries_f32.0, queries_f32.1, 1);
            set_buf(enc, out, 0, 2);
            set_bytes(enc, &params, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.num_queries * params.num_tokens) as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_fused_norm_attn_res_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        raw_in: (&MetalBuffer, usize),
        norm_states: &MetalBuffer,
        queries_f32: (&MetalBuffer, usize),
        out_gamma_bf16: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: FusedNormAttnResParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("fused_norm_attn_res_mix"));
        unsafe {
            set_buf(enc, raw_in.0, raw_in.1, 0);
            set_buf(enc, norm_states, 0, 1);
            set_buf(enc, queries_f32.0, queries_f32.1, 2);
            set_buf(enc, out_gamma_bf16.0, out_gamma_bf16.1, 3);
            set_buf(enc, out, 0, 4);
            set_bytes(enc, &params, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_tokens as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_loop_ctrl_gate(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        cur: (&MetalBuffer, usize),
        msg: (&MetalBuffer, usize),
        inv_rms_scratch: (&MetalBuffer, usize),
        g_lat_scratch: (&MetalBuffer, usize),
        down_w: (&MetalBuffer, usize),
        gain_w: (&MetalBuffer, usize),
        forget_w: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        params: LoopCtrlParams,
    ) {
        // Stage 1: dual inv_rms
        enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_dual_inv_rms"));
        unsafe {
            set_buf(enc, cur.0, cur.1, 0);
            set_buf(enc, msg.0, msg.1, 1);
            set_buf(enc, inv_rms_scratch.0, inv_rms_scratch.1, 2);
            set_bytes(enc, &params, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: params.num_tokens as usize, height: 1, depth: 1 },
            MTLSize { width: 256, height: 1, depth: 1 },
        );
        Self::barrier(enc);

        // Stage 2: Batched simdgroup_half8x8 when num_tokens >= 16 (avoids 4x M-padding at B=8!)
        if params.num_tokens >= 16 {
            enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_down_batch_bf16"));
            unsafe {
                set_buf(enc, cur.0, cur.1, 0);
                set_buf(enc, msg.0, msg.1, 1);
                set_buf(enc, inv_rms_scratch.0, inv_rms_scratch.1, 2);
                set_buf(enc, down_w.0, down_w.1, 3);
                set_buf(enc, g_lat_scratch.0, g_lat_scratch.1, 4);
                set_bytes(enc, &params, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.rank as usize).div_ceil(32),
                    height: (params.num_tokens as usize).div_ceil(32),
                    depth: 1,
                },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            Self::barrier(enc);

            enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_expand_blend_batch"));
            unsafe {
                set_buf(enc, cur.0, cur.1, 0);
                set_buf(enc, msg.0, msg.1, 1);
                set_buf(enc, g_lat_scratch.0, g_lat_scratch.1, 2);
                set_buf(enc, gain_w.0, gain_w.1, 3);
                set_buf(enc, forget_w.0, forget_w.1, 4);
                set_buf(enc, out.0, out.1, 5);
                set_bytes(enc, &params, 6);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.hidden_size as usize).div_ceil(32),
                    height: (params.num_tokens as usize).div_ceil(32),
                    depth: 1,
                },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            return;
        }

        // Stage 2: 64 parallel SIMD groups across 38 GPU cores
        enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_down_bf16"));
        unsafe {
            set_buf(enc, cur.0, cur.1, 0);
            set_buf(enc, msg.0, msg.1, 1);
            set_buf(enc, inv_rms_scratch.0, inv_rms_scratch.1, 2);
            set_buf(enc, down_w.0, down_w.1, 3);
            set_buf(enc, g_lat_scratch.0, g_lat_scratch.1, 4);
            set_bytes(enc, &params, 5);
        }
        let sgs = 4usize;
        let h_down = if params.num_tokens >= 2 && params.num_tokens <= 8 { 1 } else { params.num_tokens as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.rank as usize).div_ceil(sgs),
                height: h_down,
                depth: 1,
            },
            MTLSize { width: sgs * 32, height: 1, depth: 1 },
        );
        Self::barrier(enc);

        // Stage 3: 2304 parallel threads across 38 GPU cores
        enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_expand_blend"));
        unsafe {
            set_buf(enc, cur.0, cur.1, 0);
            set_buf(enc, msg.0, msg.1, 1);
            set_buf(enc, g_lat_scratch.0, g_lat_scratch.1, 2);
            set_buf(enc, gain_w.0, gain_w.1, 3);
            set_buf(enc, forget_w.0, forget_w.1, 4);
            set_buf(enc, out.0, out.1, 5);
            set_bytes(enc, &params, 6);
        }
        let tg_w = 128usize;
        let h_eb = if params.num_tokens >= 2 && params.num_tokens <= 8 && params.rank <= 64 { 1 } else { params.num_tokens as usize };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(tg_w),
                height: h_eb,
                depth: 1,
            },
            MTLSize { width: tg_w, height: 1, depth: 1 },
        );
    }

    /// Launch 3 independent Rank-64 loop controllers [K, V, Q] in 3 concurrent waves (only 2 barriers instead of 9!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_loop_ctrl_triple_concurrent(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        items: [((&MetalBuffer, usize), (&MetalBuffer, usize), (&MetalBuffer, usize), (&MetalBuffer, usize), (&MetalBuffer, usize), (&MetalBuffer, usize)); 3],
        inv_rms_scratch: &MetalBuffer,
        g_lat_scratch: &MetalBuffer,
        inv_rms_stride: usize,
        g_lat_stride: usize,
        params: LoopCtrlParams,
    ) {
        // Wave 1: all 3 dual_inv_rms concurrently
        enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_dual_inv_rms"));
        for (idx, &(cur, msg, _, _, _, _)) in items.iter().enumerate() {
            unsafe {
                set_buf(enc, cur.0, cur.1, 0);
                set_buf(enc, msg.0, msg.1, 1);
                set_buf(enc, inv_rms_scratch, idx * inv_rms_stride, 2);
                set_bytes(enc, &params, 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: params.num_tokens as usize, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
        Self::barrier(enc);

        // Wave 2: all 3 down_bf16 concurrently (batched FP16 tensor cores when num_tokens >= 16!)
        if params.num_tokens >= 16 {
            enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_down_batch_bf16"));
            for (idx, &(cur, msg, down_w, _, _, _)) in items.iter().enumerate() {
                unsafe {
                    set_buf(enc, cur.0, cur.1, 0);
                    set_buf(enc, msg.0, msg.1, 1);
                    set_buf(enc, inv_rms_scratch, idx * inv_rms_stride, 2);
                    set_buf(enc, down_w.0, down_w.1, 3);
                    set_buf(enc, g_lat_scratch, idx * g_lat_stride, 4);
                    set_bytes(enc, &params, 5);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: (params.rank as usize).div_ceil(32),
                        height: (params.num_tokens as usize).div_ceil(32),
                        depth: 1,
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
            }
            Self::barrier(enc);

            enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_expand_blend_batch"));
            for (idx, &(cur, msg, _, gain_w, forget_w, out)) in items[..2].iter().enumerate() {
                unsafe {
                    set_buf(enc, cur.0, cur.1, 0);
                    set_buf(enc, msg.0, msg.1, 1);
                    set_buf(enc, g_lat_scratch, idx * g_lat_stride, 2);
                    set_buf(enc, gain_w.0, gain_w.1, 3);
                    set_buf(enc, forget_w.0, forget_w.1, 4);
                    set_buf(enc, out.0, out.1, 5);
                    set_bytes(enc, &params, 6);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: (params.hidden_size as usize).div_ceil(32),
                        height: (params.num_tokens as usize).div_ceil(32),
                        depth: 1,
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
            }
            Self::barrier(enc);
            let (cur, msg, _, gain_w, forget_w, out) = items[2];
            unsafe {
                set_buf(enc, cur.0, cur.1, 0);
                set_buf(enc, msg.0, msg.1, 1);
                set_buf(enc, g_lat_scratch, 2 * g_lat_stride, 2);
                set_buf(enc, gain_w.0, gain_w.1, 3);
                set_buf(enc, forget_w.0, forget_w.1, 4);
                set_buf(enc, out.0, out.1, 5);
                set_bytes(enc, &params, 6);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.hidden_size as usize).div_ceil(32),
                    height: (params.num_tokens as usize).div_ceil(32),
                    depth: 1,
                },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            return;
        }

        // Wave 2: all 3 down_bf16 concurrently
        enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_down_bf16"));
        let sgs = 4usize;
        let h_down = if params.num_tokens >= 2 && params.num_tokens <= 8 { 1 } else { params.num_tokens as usize };
        for (idx, &(cur, msg, down_w, _, _, _)) in items.iter().enumerate() {
            unsafe {
                set_buf(enc, cur.0, cur.1, 0);
                set_buf(enc, msg.0, msg.1, 1);
                set_buf(enc, inv_rms_scratch, idx * inv_rms_stride, 2);
                set_buf(enc, down_w.0, down_w.1, 3);
                set_buf(enc, g_lat_scratch, idx * g_lat_stride, 4);
                set_bytes(enc, &params, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.rank as usize).div_ceil(sgs),
                    height: h_down,
                    depth: 1,
                },
                MTLSize { width: sgs * 32, height: 1, depth: 1 },
            );
        }
        Self::barrier(enc);

        // Wave 3: K & V expand_blend first (so SWA slot 0 isn't overwritten while K/V read it!), then Q!
        // Note: on SWA, K and V read slot 0 and write slots 1 & 2; Q reads slot 0 and writes slot 0!
        // On non-SWA, all 3 slots are disjoint. Wait: if K/V & Q run concurrently on SWA, Q writing slot 0 could race with K/V reading slot 0!
        // So run K & V concurrently, barrier only if needed — even simpler: run K & V concurrently, then barrier, then Q (3 barriers total vs 9!).
        enc.setComputePipelineState(self.ctx.pipeline("loop_ctrl_expand_blend"));
        let tg_w = 128usize;
        let h_eb = if params.num_tokens >= 2 && params.num_tokens <= 8 && params.rank <= 64 { 1 } else { params.num_tokens as usize };
        for (idx, &(cur, msg, _, gain_w, forget_w, out)) in items[..2].iter().enumerate() {
            unsafe {
                set_buf(enc, cur.0, cur.1, 0);
                set_buf(enc, msg.0, msg.1, 1);
                set_buf(enc, g_lat_scratch, idx * g_lat_stride, 2);
                set_buf(enc, gain_w.0, gain_w.1, 3);
                set_buf(enc, forget_w.0, forget_w.1, 4);
                set_buf(enc, out.0, out.1, 5);
                set_bytes(enc, &params, 6);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.hidden_size as usize).div_ceil(tg_w),
                    height: h_eb,
                    depth: 1,
                },
                MTLSize { width: tg_w, height: 1, depth: 1 },
            );
        }
        Self::barrier(enc);
        let (cur, msg, _, gain_w, forget_w, out) = items[2];
        unsafe {
            set_buf(enc, cur.0, cur.1, 0);
            set_buf(enc, msg.0, msg.1, 1);
            set_buf(enc, g_lat_scratch, 2 * g_lat_stride, 2);
            set_buf(enc, gain_w.0, gain_w.1, 3);
            set_buf(enc, forget_w.0, forget_w.1, 4);
            set_buf(enc, out.0, out.1, 5);
            set_bytes(enc, &params, 6);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(tg_w),
                height: h_eb,
                depth: 1,
            },
            MTLSize { width: tg_w, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_sconv_k4(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        static_w: (&MetalBuffer, usize),
        dyn_taps: &MetalBuffer,
        conv_state: (&MetalBuffer, usize),
        out: &MetalBuffer,
        residual_in: &MetalBuffer,
        conv_snaps: (&MetalBuffer, usize),
        params: SconvParams,
    ) {
        if params.num_tokens >= 4 && params.save_snaps == 0 {
            enc.setComputePipelineState(self.ctx.pipeline("sconv_causal_k4_batch"));
            unsafe {
                set_buf(enc, x, 0, 0);
                set_buf(enc, static_w.0, static_w.1, 1);
                set_buf(enc, dyn_taps, 0, 2);
                set_buf(enc, conv_state.0, conv_state.1, 3);
                set_buf(enc, out, 0, 4);
                set_buf(enc, residual_in, 0, 5);
                set_bytes(enc, &params, 6);
            }
            let tg = 128usize;
            let groups = (params.channels as usize).div_ceil(tg);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: groups,
                    height: params.num_tokens as usize,
                    depth: 1,
                },
                MTLSize { width: tg, height: 1, depth: 1 },
            );
            Self::barrier(enc);
            enc.setComputePipelineState(self.ctx.pipeline("sconv_update_state"));
            unsafe {
                set_buf(enc, x, 0, 0);
                set_buf(enc, conv_state.0, conv_state.1, 1);
                set_bytes(enc, &params, 2);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: groups, height: 1, depth: 1 },
                MTLSize { width: tg, height: 1, depth: 1 },
            );
            return;
        }

        enc.setComputePipelineState(self.ctx.pipeline("sconv_causal_k4"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, static_w.0, static_w.1, 1);
            set_buf(enc, dyn_taps, 0, 2);
            set_buf(enc, conv_state.0, conv_state.1, 3);
            set_buf(enc, out, 0, 4);
            set_buf(enc, residual_in, 0, 5);
            set_buf(enc, conv_snaps.0, conv_snaps.1, 6);
            set_bytes(enc, &params, 7);
        }
        let tg = 128usize;
        let groups = (params.channels as usize).div_ceil(tg);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_matmul_bf16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuffer, usize),
        w_bf16: (&MetalBuffer, usize),
        bias_f32: (&MetalBuffer, usize),
        y: (&MetalBuffer, usize),
        params: MatmulParams,
    ) {
        if params.m >= 2 {
            // Prefill / multi-token batch: M2 Max hardware simdgroup_float8x8 32x32 tiled BF16 GEMM!
            enc.setComputePipelineState(self.ctx.pipeline("matmul_bf16_batch8_f32"));
            unsafe {
                set_buf(enc, x.0, x.1, 0);
                set_buf(enc, w_bf16.0, w_bf16.1, 1);
                set_buf(enc, bias_f32.0, bias_f32.1, 2);
                set_buf(enc, y.0, y.1, 3);
                set_bytes(enc, &params, 4);
            }
            let grid_x = (params.n as usize).div_ceil(32);
            let grid_y = (params.m as usize).div_ceil(32);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: grid_x,
                    height: grid_y,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }

        enc.setComputePipelineState(self.ctx.pipeline("matmul_bf16_f32"));
        unsafe {
            set_buf(enc, x.0, x.1, 0);
            set_buf(enc, w_bf16.0, w_bf16.1, 1);
            set_buf(enc, bias_f32.0, bias_f32.1, 2);
            set_buf(enc, y.0, y.1, 3);
            set_bytes(enc, &params, 4);
        }
        // 8 simdgroups (256 threads) per threadgroup x 2 output rows/simdgroup -> 16 output rows/threadgroup
        let sgs_per_tg = 8usize;
        let rows_per_tg = sgs_per_tg * 2;
        let grid_x = (params.n as usize).div_ceil(rows_per_tg);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: grid_x,
                height: params.m as usize,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_quantize_bf16_to_q8_0(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_bf16: (&MetalBuffer, usize),
        dst_q8: (&MetalBuffer, usize),
        dst_scales: (&MetalBuffer, usize),
        params: QuantQ8Params,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("quantize_bf16_to_q8_0"));
        unsafe {
            set_buf(enc, src_bf16.0, src_bf16.1, 0);
            set_buf(enc, dst_q8.0, dst_q8.1, 1);
            set_buf(enc, dst_scales.0, dst_scales.1, 2);
            set_bytes(enc, &params, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.k as usize) / 32,
                height: params.n as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_matmul_q8_0(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuffer, usize),
        w_q8: (&MetalBuffer, usize),
        w_scales: (&MetalBuffer, usize),
        bias_f32: (&MetalBuffer, usize),
        y: (&MetalBuffer, usize),
        params: MatmulParams,
    ) {
        if params.m >= 9 {
            // Prefill (B>=9): hardware simdgroup_float8x8 32x32 tiled Q8_0 GEMM!
            enc.setComputePipelineState(self.ctx.pipeline("matmul_q8_0_batch_f32"));
            unsafe {
                set_buf(enc, x.0, x.1, 0);
                set_buf(enc, w_q8.0, w_q8.1, 1);
                set_buf(enc, w_scales.0, w_scales.1, 2);
                set_buf(enc, bias_f32.0, bias_f32.1, 3);
                set_buf(enc, y.0, y.1, 4);
                set_bytes(enc, &params, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.n as usize).div_ceil(32),
                    height: (params.m as usize).div_ceil(32),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        if params.m >= 2 {
            // Verify & DSpark Draft (B=2..8):
            //   - N <= 16384 (DSpark layers): 1-SG 8x16 MMA (1.92 KB SRAM, zero TG barrier, full 38-core saturation!)
            //   - N > 16384  (200K Unembed):  4-SG 8x64 MMA (5.76 KB SRAM -> 275 GB/s = 1.78ms!)
            let (pipe, n_tile, tg_w) = if params.n <= 16384 {
                ("matmul_q8_0_mma8_n16_f32", 16usize, 32usize)
            } else {
                ("matmul_q8_0_mma8_f32", 64usize, 128usize)
            };
            enc.setComputePipelineState(self.ctx.pipeline(pipe));
            unsafe {
                set_buf(enc, x.0, x.1, 0);
                set_buf(enc, w_q8.0, w_q8.1, 1);
                set_buf(enc, w_scales.0, w_scales.1, 2);
                set_buf(enc, bias_f32.0, bias_f32.1, 3);
                set_buf(enc, y.0, y.1, 4);
                set_bytes(enc, &params, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.n as usize).div_ceil(n_tile),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }

        // B=1..3 Decode: adaptive row blocking for maximum 38-core occupancy + activation reuse:
        //   - N >= 2048 (Unembed 201K, wq/gate 3072, wo 2304): 4-row/SG x 2-SG/TG = 8 rows/TG
        //   - N < 2048  (wk/wv 1024, wr 384):                  2-row/SG x 2-SG/TG = 4 rows/TG
        let (pipe_name, rows_per_sg) = if params.n >= 2048 {
            ("matmul_q8_0_f32", 4usize)
        } else {
            ("matmul_q8_0_2row_f32", 2usize)
        };
        enc.setComputePipelineState(self.ctx.pipeline(pipe_name));
        unsafe {
            set_buf(enc, x.0, x.1, 0);
            set_buf(enc, w_q8.0, w_q8.1, 1);
            set_buf(enc, w_scales.0, w_scales.1, 2);
            set_buf(enc, bias_f32.0, bias_f32.1, 3);
            set_buf(enc, y.0, y.1, 4);
            set_bytes(enc, &params, 5);
        }
        let sgs_per_tg = 2usize;
        let rows_per_tg = sgs_per_tg * rows_per_sg;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.n as usize).div_ceil(rows_per_tg),
                height: params.m as usize,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_quantize_bf16_to_q4_0(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src_bf16: (&MetalBuffer, usize),
        dst_q4: (&MetalBuffer, usize),
        dst_scales: (&MetalBuffer, usize),
        params: QuantQ8Params,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("quantize_bf16_to_q4_0"));
        unsafe {
            set_buf(enc, src_bf16.0, src_bf16.1, 0);
            set_buf(enc, dst_q4.0, dst_q4.1, 1);
            set_buf(enc, dst_scales.0, dst_scales.1, 2);
            set_bytes(enc, &params, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: (params.k as usize) / 32, height: params.n as usize, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_matmul_q4_0(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: (&MetalBuffer, usize),
        w_q4: (&MetalBuffer, usize),
        w_scales: (&MetalBuffer, usize),
        bias_f32: (&MetalBuffer, usize),
        y: (&MetalBuffer, usize),
        params: MatmulParams,
    ) {
        if params.m >= 9 {
            enc.setComputePipelineState(self.ctx.pipeline("matmul_q4_0_batch_f32"));
            unsafe {
                set_buf(enc, x.0, x.1, 0);
                set_buf(enc, w_q4.0, w_q4.1, 1);
                set_buf(enc, w_scales.0, w_scales.1, 2);
                set_buf(enc, bias_f32.0, bias_f32.1, 3);
                set_buf(enc, y.0, y.1, 4);
                set_bytes(enc, &params, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: (params.n as usize).div_ceil(64), height: (params.m as usize).div_ceil(32), depth: 1 },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            return;
        }
        if params.m >= 2 {
            let (pipe, n_tile, tg_w) = if params.n <= 16384 {
                ("matmul_q4_0_mma8_n16_f32", 16usize, 64usize)
            } else {
                ("matmul_q4_0_mma8_f32", 64usize, 128usize)
            };
            enc.setComputePipelineState(self.ctx.pipeline(pipe));
            unsafe {
                set_buf(enc, x.0, x.1, 0);
                set_buf(enc, w_q4.0, w_q4.1, 1);
                set_buf(enc, w_scales.0, w_scales.1, 2);
                set_buf(enc, bias_f32.0, bias_f32.1, 3);
                set_buf(enc, y.0, y.1, 4);
                set_bytes(enc, &params, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: (params.n as usize).div_ceil(n_tile), height: 1, depth: 1 },
                MTLSize { width: tg_w, height: 1, depth: 1 },
            );
            return;
        }

        // B=1 Decode: 8 lanes/row (exact divisor of 2304 & 3072!), 8 rows/SG x 2-SG/TG = 16 rows/TG (for N>=2048) or 8 rows/TG!
        enc.setComputePipelineState(self.ctx.pipeline("matmul_q4_0_f32"));
        unsafe {
            set_buf(enc, x.0, x.1, 0);
            set_buf(enc, w_q4.0, w_q4.1, 1);
            set_buf(enc, w_scales.0, w_scales.1, 2);
            set_buf(enc, bias_f32.0, bias_f32.1, 3);
            set_buf(enc, y.0, y.1, 4);
            set_bytes(enc, &params, 5);
        }
        let sgs_per_tg = 1usize;
        let rows_per_tg = sgs_per_tg * 8;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: (params.n as usize).div_ceil(rows_per_tg), height: params.m as usize, depth: 1 },
            MTLSize { width: sgs_per_tg * 32, height: 1, depth: 1 },
        );
    }

    pub fn encode_sigmoid_mul_inplace(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        a: &MetalBuffer,
        gate_logits: &MetalBuffer,
        count: u32,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("sigmoid_mul_inplace"));
        unsafe {
            set_buf(enc, a, 0, 0);
            set_buf(enc, gate_logits, 0, 1);
            set_bytes(enc, &count, 2);
        }
        let tg = 256usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (count as usize).div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_add_inplace(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        dst: &MetalBuffer,
        src: &MetalBuffer,
        count: u32,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("add_inplace_f32"));
        unsafe {
            set_buf(enc, dst, 0, 0);
            set_buf(enc, src, 0, 1);
            set_bytes(enc, &count, 2);
        }
        let tg = 256usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (count as usize).div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_copy(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: (&MetalBuffer, usize),
        dst: (&MetalBuffer, usize),
        count: u32,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("copy_f32"));
        unsafe {
            set_buf(enc, src.0, src.1, 0);
            set_buf(enc, dst.0, dst.1, 1);
            set_bytes(enc, &count, 2);
        }
        let tg = 256usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (count as usize).div_ceil(tg),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_moe_router_topk8(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        gate_w: (&MetalBuffer, usize),
        gate_bias: (&MetalBuffer, usize),
        scores_scratch: &MetalBuffer,
        out_indices: &MetalBuffer,
        out_weights: &MetalBuffer,
        params: RouterParams,
    ) {
        // Stage 1: Batched FP16 tensor-core router when num_tokens >= 16 (avoids 4x M-padding at B=8!)
        if params.num_tokens >= 16 {
            enc.setComputePipelineState(self.ctx.pipeline("moe_router_scores_batch_bf16"));
            unsafe {
                set_buf(enc, x, 0, 0);
                set_buf(enc, gate_w.0, gate_w.1, 1);
                set_buf(enc, scores_scratch, 0, 2);
                set_bytes(enc, &params, 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.n_experts as usize).div_ceil(32),
                    height: (params.num_tokens as usize).div_ceil(32),
                    depth: 1,
                },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
        } else {
            enc.setComputePipelineState(self.ctx.pipeline("moe_router_scores_bf16"));
            unsafe {
                set_buf(enc, x, 0, 0);
                set_buf(enc, gate_w.0, gate_w.1, 1);
                set_buf(enc, scores_scratch, 0, 2);
                set_bytes(enc, &params, 3);
            }
            let sgs = 4usize;
            let h_rtr = if params.num_tokens >= 2 && params.num_tokens <= 8 { 1 } else { params.num_tokens as usize };
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.n_experts as usize).div_ceil(sgs),
                    height: h_rtr,
                    depth: 1,
                },
                MTLSize { width: sgs * 32, height: 1, depth: 1 },
            );
        }
        Self::barrier(enc);

        // Stage 2: 32-lane SIMD-parallel Top-8 selection with bias + scale
        enc.setComputePipelineState(self.ctx.pipeline("moe_router_select_topk8"));
        unsafe {
            set_buf(enc, scores_scratch, 0, 0);
            set_buf(enc, gate_bias.0, gate_bias.1, 1);
            set_buf(enc, out_indices, 0, 2);
            set_buf(enc, out_weights, 0, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: params.num_tokens as usize, height: 1, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_nvfp4_moe_w13_situ(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        w13_packed: (&MetalBuffer, usize),
        w13_scales: (&MetalBuffer, usize),
        w13_amax: (&MetalBuffer, usize),
        w13_denom: (&MetalBuffer, usize),
        inter_out: &MetalBuffer,
        params: Nvfp4MoeParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("nvfp4_moe_w13_situ"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, topk_ids, 0, 1);
            set_buf(enc, w13_packed.0, w13_packed.1, 2);
            set_buf(enc, w13_scales.0, w13_scales.1, 3);
            set_buf(enc, w13_amax.0, w13_amax.1, 4);
            set_buf(enc, w13_denom.0, w13_denom.1, 5);
            set_buf(enc, inter_out, 0, 6);
            set_bytes(enc, &params, 7);
        }
        let sgs_per_tg = 2usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.inter_size as usize).div_ceil(sgs_per_tg * 4),
                height: params.top_k as usize,
                depth: params.num_tokens as usize,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_nvfp4_moe_w2_reduce(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        inter_in: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        w2_packed: (&MetalBuffer, usize),
        w2_scales: (&MetalBuffer, usize),
        w2_amax: (&MetalBuffer, usize),
        w2_denom: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: Nvfp4MoeParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("nvfp4_moe_w2_reduce"));
        unsafe {
            set_buf(enc, inter_in, 0, 0);
            set_buf(enc, topk_ids, 0, 1);
            set_buf(enc, topk_weights, 0, 2);
            set_buf(enc, w2_packed.0, w2_packed.1, 3);
            set_buf(enc, w2_scales.0, w2_scales.1, 4);
            set_buf(enc, w2_amax.0, w2_amax.1, 5);
            set_buf(enc, w2_denom.0, w2_denom.1, 6);
            set_buf(enc, out, 0, 7);
            set_bytes(enc, &params, 8);
        }
        let sgs_per_tg = 2usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(sgs_per_tg * 4),
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_mxfp8_moe_w13_situ(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        topk_ids: &MetalBuffer,
        w13_fp8: (&MetalBuffer, usize),
        w13_ue8m0: (&MetalBuffer, usize),
        inter_out: &MetalBuffer,
        params: Nvfp4MoeParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("mxfp8_moe_w13_situ"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, topk_ids, 0, 1);
            set_buf(enc, w13_fp8.0, w13_fp8.1, 2);
            set_buf(enc, w13_ue8m0.0, w13_ue8m0.1, 3);
            set_buf(enc, inter_out, 0, 4);
            set_bytes(enc, &params, 5);
        }
        let sgs_per_tg = 4usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.inter_size as usize).div_ceil(sgs_per_tg * 4),
                height: params.top_k as usize,
                depth: params.num_tokens as usize,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mxfp8_moe_w2_reduce(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        inter_in: &MetalBuffer,
        topk_ids: &MetalBuffer,
        topk_weights: &MetalBuffer,
        w2_fp8: (&MetalBuffer, usize),
        w2_ue8m0: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: Nvfp4MoeParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("mxfp8_moe_w2_reduce"));
        unsafe {
            set_buf(enc, inter_in, 0, 0);
            set_buf(enc, topk_ids, 0, 1);
            set_buf(enc, topk_weights, 0, 2);
            set_buf(enc, w2_fp8.0, w2_fp8.1, 3);
            set_buf(enc, w2_ue8m0.0, w2_ue8m0.1, 4);
            set_buf(enc, out, 0, 5);
            set_bytes(enc, &params, 6);
        }
        let sgs_per_tg = 4usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(sgs_per_tg * 8),
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_moe_build_expert_tiles(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        topk_ids: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles_out: &MetalBuffer,
        params: RouterParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("moe_build_expert_tiles"));
        unsafe {
            set_buf(enc, topk_ids, 0, 0);
            set_buf(enc, sorted_tok, 0, 1);
            set_buf(enc, sorted_slot, 0, 2);
            set_buf(enc, tile_meta, 0, 3);
            set_buf(enc, num_tiles_out, 0, 4);
            set_bytes(enc, &params, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_nvfp4_moe_w13_situ_grouped(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w13_packed: (&MetalBuffer, usize),
        w13_scales: (&MetalBuffer, usize),
        w13_amax: (&MetalBuffer, usize),
        w13_denom: (&MetalBuffer, usize),
        inter_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        let use_bm64 = false;
        enc.setComputePipelineState(self.ctx.pipeline(if use_bm64 {
            "nvfp4_moe_w13_situ_grouped_bm64"
        } else {
            "nvfp4_moe_w13_situ_grouped"
        }));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, sorted_tok, 0, 1);
            set_buf(enc, sorted_slot, 0, 2);
            set_buf(enc, tile_meta, 0, 3);
            set_buf(enc, num_tiles, 0, 4);
            set_buf(enc, w13_packed.0, w13_packed.1, 5);
            set_buf(enc, w13_scales.0, w13_scales.1, 6);
            set_buf(enc, w13_amax.0, w13_amax.1, 7);
            set_buf(enc, w13_denom.0, w13_denom.1, 8);
            set_buf(enc, inter_out, 0, 9);
            set_bytes(enc, &params, 10);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.inter_size as usize).div_ceil(32),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: if use_bm64 { 256 } else { 128 },
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_nvfp4_moe_w2_grouped(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        inter_in: &MetalBuffer,
        topk_weights: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w2_packed: (&MetalBuffer, usize),
        w2_scales: (&MetalBuffer, usize),
        w2_amax: (&MetalBuffer, usize),
        w2_denom: (&MetalBuffer, usize),
        w2_slots_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        let use_bm64 = false;
        enc.setComputePipelineState(self.ctx.pipeline(if use_bm64 {
            "nvfp4_moe_w2_grouped_bm64"
        } else {
            "nvfp4_moe_w2_grouped"
        }));
        unsafe {
            set_buf(enc, inter_in, 0, 0);
            set_buf(enc, topk_weights, 0, 1);
            set_buf(enc, sorted_tok, 0, 2);
            set_buf(enc, sorted_slot, 0, 3);
            set_buf(enc, tile_meta, 0, 4);
            set_buf(enc, num_tiles, 0, 5);
            set_buf(enc, w2_packed.0, w2_packed.1, 6);
            set_buf(enc, w2_scales.0, w2_scales.1, 7);
            set_buf(enc, w2_amax.0, w2_amax.1, 8);
            set_buf(enc, w2_denom.0, w2_denom.1, 9);
            set_buf(enc, w2_slots_out, 0, 10);
            set_bytes(enc, &params, 11);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(64),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: if use_bm64 { 256 } else { 128 },
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mxfp8_moe_w13_situ_grouped(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w13_fp8: (&MetalBuffer, usize),
        w13_ue8m0: (&MetalBuffer, usize),
        inter_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        let use_bm64 = false;
        enc.setComputePipelineState(self.ctx.pipeline(if use_bm64 {
            "mxfp8_moe_w13_situ_grouped_bm64"
        } else {
            "mxfp8_moe_w13_situ_grouped"
        }));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, sorted_tok, 0, 1);
            set_buf(enc, sorted_slot, 0, 2);
            set_buf(enc, tile_meta, 0, 3);
            set_buf(enc, num_tiles, 0, 4);
            set_buf(enc, w13_fp8.0, w13_fp8.1, 5);
            set_buf(enc, w13_ue8m0.0, w13_ue8m0.1, 6);
            set_buf(enc, inter_out, 0, 7);
            set_bytes(enc, &params, 8);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.inter_size as usize).div_ceil(32),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: if use_bm64 { 256 } else { 128 },
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mxfp8_moe_w2_grouped(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        inter_in: &MetalBuffer,
        topk_weights: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w2_fp8: (&MetalBuffer, usize),
        w2_ue8m0: (&MetalBuffer, usize),
        w2_slots_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        let use_bm64 = false;
        enc.setComputePipelineState(self.ctx.pipeline(if use_bm64 {
            "mxfp8_moe_w2_grouped_bm64"
        } else {
            "mxfp8_moe_w2_grouped"
        }));
        unsafe {
            set_buf(enc, inter_in, 0, 0);
            set_buf(enc, topk_weights, 0, 1);
            set_buf(enc, sorted_tok, 0, 2);
            set_buf(enc, sorted_slot, 0, 3);
            set_buf(enc, tile_meta, 0, 4);
            set_buf(enc, num_tiles, 0, 5);
            set_buf(enc, w2_fp8.0, w2_fp8.1, 6);
            set_buf(enc, w2_ue8m0.0, w2_ue8m0.1, 7);
            set_buf(enc, w2_slots_out, 0, 8);
            set_bytes(enc, &params, 9);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(64),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: if use_bm64 { 256 } else { 128 },
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_nvfp4_moe_w13_situ_dedup(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w13_packed: (&MetalBuffer, usize),
        w13_scales: (&MetalBuffer, usize),
        w13_amax: (&MetalBuffer, usize),
        w13_denom: (&MetalBuffer, usize),
        inter_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        if params.num_tokens <= 8 {
            enc.setComputePipelineState(self.ctx.pipeline("nvfp4_moe_w13_situ_mma8"));
            unsafe {
                set_buf(enc, x, 0, 0);
                set_buf(enc, sorted_tok, 0, 1);
                set_buf(enc, sorted_slot, 0, 2);
                set_buf(enc, tile_meta, 0, 3);
                set_buf(enc, num_tiles, 0, 4);
                set_buf(enc, w13_packed.0, w13_packed.1, 5);
                set_buf(enc, w13_scales.0, w13_scales.1, 6);
                set_buf(enc, w13_amax.0, w13_amax.1, 7);
                set_buf(enc, w13_denom.0, w13_denom.1, 8);
                set_buf(enc, inter_out, 0, 9);
                set_bytes(enc, &params, 10);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.inter_size as usize).div_ceil(8),
                    height: max_tiles,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        enc.setComputePipelineState(self.ctx.pipeline("nvfp4_moe_w13_situ_dedup"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, sorted_tok, 0, 1);
            set_buf(enc, sorted_slot, 0, 2);
            set_buf(enc, tile_meta, 0, 3);
            set_buf(enc, num_tiles, 0, 4);
            set_buf(enc, w13_packed.0, w13_packed.1, 5);
            set_buf(enc, w13_scales.0, w13_scales.1, 6);
            set_buf(enc, w13_amax.0, w13_amax.1, 7);
            set_buf(enc, w13_denom.0, w13_denom.1, 8);
            set_buf(enc, inter_out, 0, 9);
            set_bytes(enc, &params, 10);
        }
        let sgs_per_tg = 2usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.inter_size as usize).div_ceil(sgs_per_tg * 4),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_nvfp4_moe_w2_dedup(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        inter_in: &MetalBuffer,
        topk_weights: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w2_packed: (&MetalBuffer, usize),
        w2_scales: (&MetalBuffer, usize),
        w2_amax: (&MetalBuffer, usize),
        w2_denom: (&MetalBuffer, usize),
        w2_slots_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        if params.num_tokens <= 8 {
            enc.setComputePipelineState(self.ctx.pipeline("nvfp4_moe_w2_mma8"));
            unsafe {
                set_buf(enc, inter_in, 0, 0);
                set_buf(enc, topk_weights, 0, 1);
                set_buf(enc, sorted_tok, 0, 2);
                set_buf(enc, sorted_slot, 0, 3);
                set_buf(enc, tile_meta, 0, 4);
                set_buf(enc, num_tiles, 0, 5);
                set_buf(enc, w2_packed.0, w2_packed.1, 6);
                set_buf(enc, w2_scales.0, w2_scales.1, 7);
                set_buf(enc, w2_amax.0, w2_amax.1, 8);
                set_buf(enc, w2_denom.0, w2_denom.1, 9);
                set_buf(enc, w2_slots_out, 0, 10);
                set_bytes(enc, &params, 11);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.hidden_size as usize).div_ceil(32),
                    height: max_tiles,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        enc.setComputePipelineState(self.ctx.pipeline("nvfp4_moe_w2_dedup"));
        unsafe {
            set_buf(enc, inter_in, 0, 0);
            set_buf(enc, topk_weights, 0, 1);
            set_buf(enc, sorted_tok, 0, 2);
            set_buf(enc, sorted_slot, 0, 3);
            set_buf(enc, tile_meta, 0, 4);
            set_buf(enc, num_tiles, 0, 5);
            set_buf(enc, w2_packed.0, w2_packed.1, 6);
            set_buf(enc, w2_scales.0, w2_scales.1, 7);
            set_buf(enc, w2_amax.0, w2_amax.1, 8);
            set_buf(enc, w2_denom.0, w2_denom.1, 9);
            set_buf(enc, w2_slots_out, 0, 10);
            set_bytes(enc, &params, 11);
        }
        let sgs_per_tg = 2usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(sgs_per_tg * 8),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mxfp8_moe_w13_situ_dedup(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w13_fp8: (&MetalBuffer, usize),
        w13_ue8m0: (&MetalBuffer, usize),
        inter_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        if params.num_tokens <= 8 {
            enc.setComputePipelineState(self.ctx.pipeline("mxfp8_moe_w13_situ_mma8"));
            unsafe {
                set_buf(enc, x, 0, 0);
                set_buf(enc, sorted_tok, 0, 1);
                set_buf(enc, sorted_slot, 0, 2);
                set_buf(enc, tile_meta, 0, 3);
                set_buf(enc, num_tiles, 0, 4);
                set_buf(enc, w13_fp8.0, w13_fp8.1, 5);
                set_buf(enc, w13_ue8m0.0, w13_ue8m0.1, 6);
                set_buf(enc, inter_out, 0, 7);
                set_bytes(enc, &params, 8);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.inter_size as usize).div_ceil(16),
                    height: max_tiles,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        enc.setComputePipelineState(self.ctx.pipeline("mxfp8_moe_w13_situ_dedup"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, sorted_tok, 0, 1);
            set_buf(enc, sorted_slot, 0, 2);
            set_buf(enc, tile_meta, 0, 3);
            set_buf(enc, num_tiles, 0, 4);
            set_buf(enc, w13_fp8.0, w13_fp8.1, 5);
            set_buf(enc, w13_ue8m0.0, w13_ue8m0.1, 6);
            set_buf(enc, inter_out, 0, 7);
            set_bytes(enc, &params, 8);
        }
        let sgs_per_tg = 2usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.inter_size as usize).div_ceil(sgs_per_tg * 4),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_mxfp8_moe_w2_dedup(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        inter_in: &MetalBuffer,
        topk_weights: &MetalBuffer,
        sorted_tok: &MetalBuffer,
        sorted_slot: &MetalBuffer,
        tile_meta: &MetalBuffer,
        num_tiles: &MetalBuffer,
        w2_fp8: (&MetalBuffer, usize),
        w2_ue8m0: (&MetalBuffer, usize),
        w2_slots_out: &MetalBuffer,
        max_tiles: usize,
        params: Nvfp4MoeParams,
    ) {
        if params.num_tokens <= 8 {
            enc.setComputePipelineState(self.ctx.pipeline("mxfp8_moe_w2_mma8"));
            unsafe {
                set_buf(enc, inter_in, 0, 0);
                set_buf(enc, topk_weights, 0, 1);
                set_buf(enc, sorted_tok, 0, 2);
                set_buf(enc, sorted_slot, 0, 3);
                set_buf(enc, tile_meta, 0, 4);
                set_buf(enc, num_tiles, 0, 5);
                set_buf(enc, w2_fp8.0, w2_fp8.1, 6);
                set_buf(enc, w2_ue8m0.0, w2_ue8m0.1, 7);
                set_buf(enc, w2_slots_out, 0, 8);
                set_bytes(enc, &params, 9);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: (params.hidden_size as usize).div_ceil(32),
                    height: max_tiles,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        enc.setComputePipelineState(self.ctx.pipeline("mxfp8_moe_w2_dedup"));
        unsafe {
            set_buf(enc, inter_in, 0, 0);
            set_buf(enc, topk_weights, 0, 1);
            set_buf(enc, sorted_tok, 0, 2);
            set_buf(enc, sorted_slot, 0, 3);
            set_buf(enc, tile_meta, 0, 4);
            set_buf(enc, num_tiles, 0, 5);
            set_buf(enc, w2_fp8.0, w2_fp8.1, 6);
            set_buf(enc, w2_ue8m0.0, w2_ue8m0.1, 7);
            set_buf(enc, w2_slots_out, 0, 8);
            set_bytes(enc, &params, 9);
        }
        let sgs_per_tg = 2usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize).div_ceil(sgs_per_tg * 8),
                height: max_tiles,
                depth: 1,
            },
            MTLSize {
                width: sgs_per_tg * 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_moe_w2_sum_slots(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w2_slots_in: &MetalBuffer,
        out: &MetalBuffer,
        params: Nvfp4MoeParams,
    ) {
        let pipe = if params.num_tokens >= 16 {
            "moe_w2_sum_slots_fp16"
        } else {
            "moe_w2_sum_slots"
        };
        enc.setComputePipelineState(self.ctx.pipeline(pipe));
        unsafe {
            set_buf(enc, w2_slots_in, 0, 0);
            set_buf(enc, out, 0, 1);
            set_bytes(enc, &params, 2);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: (params.hidden_size as usize) / 4,
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_kv_store_fp16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        params: InklingAttnParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("kv_cache_store_fp16"));
        unsafe {
            set_buf(enc, k_in, 0, 0);
            set_buf(enc, v_in, 0, 1);
            set_buf(enc, k_cache.0, k_cache.1, 2);
            set_buf(enc, v_cache.0, v_cache.1, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: params.head_dim as usize,
                height: params.num_kv_heads as usize,
                depth: params.num_tokens as usize,
            },
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
        );
    }

    pub fn encode_kv_clip_norm_store_fp16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        params: KvFusedStoreParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("kv_clip_norm_store_fp16"));
        unsafe {
            set_buf(enc, k_in, 0, 0);
            set_buf(enc, v_in, 0, 1);
            set_buf(enc, k_cache.0, k_cache.1, 2);
            set_buf(enc, v_cache.0, v_cache.1, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_kv_heads as usize,
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_kv_clip_norm_store_q8(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache_q8: (&MetalBuffer, usize),
        k_scales: (&MetalBuffer, usize),
        v_cache_q8: (&MetalBuffer, usize),
        v_scales: (&MetalBuffer, usize),
        params: KvFusedStoreParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("kv_clip_norm_store_q8"));
        unsafe {
            set_buf(enc, k_in, 0, 0);
            set_buf(enc, v_in, 0, 1);
            set_buf(enc, k_cache_q8.0, k_cache_q8.1, 2);
            set_buf(enc, k_scales.0, k_scales.1, 3);
            set_buf(enc, v_cache_q8.0, v_cache_q8.1, 4);
            set_buf(enc, v_scales.0, v_scales.1, 5);
            set_bytes(enc, &params, 6);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_kv_heads as usize,
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Complete Q8_0 KV Cache GQA Attention (Short-KV, Split-K B=1, Batch Split-K B=2..8, FlashPrefill Q8)
    /// with 100% fused `sigmoid(attn_gate)` across ALL paths (eliminates all 48 sigmoid_mul barriers!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_inkling_gqa_attention_q8_gated(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_in: &MetalBuffer,
        r_in: &MetalBuffer,
        sinks_in: &MetalBuffer,
        rel_proj: (&MetalBuffer, usize),
        k_cache_q8: (&MetalBuffer, usize),
        k_scales: (&MetalBuffer, usize),
        v_cache_q8: (&MetalBuffer, usize),
        v_scales: (&MetalBuffer, usize),
        split_out: &MetalBuffer,
        split_lse: &MetalBuffer,
        attn_gate: Option<&MetalBuffer>,
        dummy_buf: &MetalBuffer,
        out: &MetalBuffer,
        params: InklingAttnParams,
    ) {
        let max_q_pos = params.past_len + params.num_tokens.saturating_sub(1);
        let active_kv = if params.is_swa != 0 {
            (max_q_pos + 1).min(params.sliding_window)
        } else {
            max_q_pos + 1
        };
        let (gate_buf, apply_gate): (&MetalBuffer, u32) = match attn_gate {
            Some(g) => (g, 1u32),
            None => (dummy_buf, 0u32),
        };

        if params.num_tokens > 8 {
            if params.num_heads == params.num_kv_heads * 3 && params.head_dim == 128 {
                enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa3_flash_prefill_gated_q8"));
                unsafe {
                    set_buf(enc, q_in, 0, 0);
                    set_buf(enc, r_in, 0, 1);
                    set_buf(enc, sinks_in, 0, 2);
                    set_buf(enc, rel_proj.0, rel_proj.1, 3);
                    set_buf(enc, k_cache_q8.0, k_cache_q8.1, 4);
                    set_buf(enc, k_scales.0, k_scales.1, 5);
                    set_buf(enc, v_cache_q8.0, v_cache_q8.1, 6);
                    set_buf(enc, v_scales.0, v_scales.1, 7);
                    set_buf(enc, gate_buf, 0, 8);
                    set_buf(enc, out, 0, 9);
                    set_bytes(enc, &params, 10);
                    set_bytes(enc, &apply_gate, 11);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: params.num_kv_heads as usize,
                        height: (params.num_tokens as usize).div_ceil(16),
                        depth: 1,
                    },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );
                return;
            }
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_prefill_q8"));
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache_q8.0, k_cache_q8.1, 4);
                set_buf(enc, k_scales.0, k_scales.1, 5);
                set_buf(enc, v_cache_q8.0, v_cache_q8.1, 6);
                set_buf(enc, v_scales.0, v_scales.1, 7);
                set_buf(enc, gate_buf, 0, 8);
                set_buf(enc, out, 0, 9);
                set_bytes(enc, &params, 10);
                set_bytes(enc, &apply_gate, 11);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_heads as usize,
                    height: (params.num_tokens as usize).div_ceil(16),
                    depth: 1,
                },
                MTLSize { width: 128, height: 1, depth: 1 },
            );
            return;
        }
        if active_kv <= 256 {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_attention_q8"));
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache_q8.0, k_cache_q8.1, 4);
                set_buf(enc, k_scales.0, k_scales.1, 5);
                set_buf(enc, v_cache_q8.0, v_cache_q8.1, 6);
                set_buf(enc, v_scales.0, v_scales.1, 7);
                set_buf(enc, gate_buf, 0, 8);
                set_buf(enc, out, 0, 9);
                set_bytes(enc, &params, 10);
                set_bytes(enc, &apply_gate, 11);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_heads as usize,
                    height: params.num_tokens as usize,
                    depth: 1,
                },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
            return;
        }

        let num_splits: u32 = if params.num_tokens >= 2 {
            if active_kv >= 131_072 {
                256
            } else if active_kv >= 32_768 {
                128
            } else if active_kv >= 8192 {
                64
            } else if active_kv >= 2048 {
                32
            } else {
                16
            }
        } else if active_kv >= 12288 {
            256
        } else if active_kv >= 4096 {
            128
        } else if active_kv >= 1536 {
            64
        } else {
            32
        };

        let sp = FlashDecodeSplitParams {
            num_heads: params.num_heads,
            num_kv_heads: params.num_kv_heads,
            head_dim: params.head_dim,
            d_rel: params.d_rel,
            rel_extent: params.rel_extent,
            sliding_window: params.sliding_window,
            is_swa: params.is_swa,
            kv_capacity: params.kv_capacity,
            past_len: params.past_len,
            num_tokens: params.num_tokens,
            num_splits,
            scale: params.scale,
        };

        if params.num_tokens >= 2 {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_splitk_batch_q8"));
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache_q8.0, k_cache_q8.1, 4);
                set_buf(enc, k_scales.0, k_scales.1, 5);
                set_buf(enc, v_cache_q8.0, v_cache_q8.1, 6);
                set_buf(enc, v_scales.0, v_scales.1, 7);
                set_buf(enc, split_out, 0, 8);
                set_buf(enc, split_lse, 0, 9);
                set_bytes(enc, &sp, 10);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: params.num_kv_heads as usize, height: num_splits as usize, depth: 1 },
                MTLSize { width: (params.num_tokens as usize) * 32, height: 1, depth: 1 },
            );
        } else {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_splitk_q8"));
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache_q8.0, k_cache_q8.1, 4);
                set_buf(enc, k_scales.0, k_scales.1, 5);
                set_buf(enc, v_cache_q8.0, v_cache_q8.1, 6);
                set_buf(enc, v_scales.0, v_scales.1, 7);
                set_buf(enc, split_out, 0, 8);
                set_buf(enc, split_lse, 0, 9);
                set_bytes(enc, &sp, 10);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: params.num_kv_heads as usize, height: num_splits as usize, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );
        }
        Self::barrier(enc);

        if let Some(g) = attn_gate {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_reduce_gated_fp16"));
            unsafe {
                set_buf(enc, split_out, 0, 0);
                set_buf(enc, split_lse, 0, 1);
                set_buf(enc, g, 0, 2);
                set_buf(enc, out, 0, 3);
                set_bytes(enc, &sp, 4);
            }
        } else {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_reduce_fp16"));
            unsafe {
                set_buf(enc, split_out, 0, 0);
                set_buf(enc, split_lse, 0, 1);
                set_buf(enc, out, 0, 2);
                set_bytes(enc, &sp, 3);
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: params.num_heads as usize, height: params.num_tokens as usize, depth: 1 },
            MTLSize { width: 32, height: 1, depth: 1 },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_inkling_gqa_attention(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_in: &MetalBuffer,
        r_in: &MetalBuffer,
        sinks_in: &MetalBuffer,
        rel_proj: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: InklingAttnParams,
    ) {
        if params.num_tokens >= 8 {
            if params.num_heads == params.num_kv_heads * 3 {
                // 3:1 GQA Shared-KV Pure-FP16 FlashPrefill (loads K/V/RelW ONCE for all 3 GQA heads!)
                enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa3_flash_prefill_fp16"));
                unsafe {
                    set_buf(enc, q_in, 0, 0);
                    set_buf(enc, r_in, 0, 1);
                    set_buf(enc, sinks_in, 0, 2);
                    set_buf(enc, rel_proj.0, rel_proj.1, 3);
                    set_buf(enc, k_cache.0, k_cache.1, 4);
                    set_buf(enc, v_cache.0, v_cache.1, 5);
                    set_buf(enc, out, 0, 6);
                    set_bytes(enc, &params, 7);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: params.num_kv_heads as usize,
                        height: (params.num_tokens as usize).div_ceil(16),
                        depth: 1,
                    },
                    MTLSize { width: 256, height: 1, depth: 1 },
                );
                return;
            }
            // Fallback single-head FlashAttention-2 Prefill
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_prefill_fp16"));
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache.0, k_cache.1, 4);
                set_buf(enc, v_cache.0, v_cache.1, 5);
                set_buf(enc, out, 0, 6);
                set_bytes(enc, &params, 7);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_heads as usize,
                    height: (params.num_tokens as usize).div_ceil(32),
                    depth: 1,
                },
                MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }

        enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_attention_fp16"));
        unsafe {
            set_buf(enc, q_in, 0, 0);
            set_buf(enc, r_in, 0, 1);
            set_buf(enc, sinks_in, 0, 2);
            set_buf(enc, rel_proj.0, rel_proj.1, 3);
            set_buf(enc, k_cache.0, k_cache.1, 4);
            set_buf(enc, v_cache.0, v_cache.1, 5);
            set_buf(enc, out, 0, 6);
            set_bytes(enc, &params, 7);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_heads as usize,
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_inkling_gqa_attention_splitk(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_in: &MetalBuffer,
        r_in: &MetalBuffer,
        sinks_in: &MetalBuffer,
        rel_proj: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        split_out: &MetalBuffer,
        split_lse: &MetalBuffer,
        out: &MetalBuffer,
        params: InklingAttnParams,
    ) {
        let _ = self.encode_inkling_gqa_attention_splitk_gated(
            enc, q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, split_out, split_lse, None, out, params,
        );
    }

    /// Split-K FlashDecoding with optional fused `sigmoid(attn_gate)` multiply in the reduce pass.
    /// Returns `true` if `attn_gate` was fused inside attention (caller can skip `sigmoid_mul_inplace` + barrier!).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_inkling_gqa_attention_splitk_gated(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_in: &MetalBuffer,
        r_in: &MetalBuffer,
        sinks_in: &MetalBuffer,
        rel_proj: (&MetalBuffer, usize),
        k_cache: (&MetalBuffer, usize),
        v_cache: (&MetalBuffer, usize),
        split_out: &MetalBuffer,
        split_lse: &MetalBuffer,
        attn_gate: Option<&MetalBuffer>,
        out: &MetalBuffer,
        params: InklingAttnParams,
    ) -> bool {
        let max_q_pos = params.past_len + params.num_tokens.saturating_sub(1);
        let active_kv = if params.is_swa != 0 {
            (max_q_pos + 1).min(params.sliding_window)
        } else {
            max_q_pos + 1
        };
        // Use FlashPrefill only for true prefill batches (>8 tokens);
        // for B=1..8 (decode & DSpark verify!) on KV > 256, Split-K saturates all 38 cores!
        if params.num_tokens > 8 {
            if let Some(gate_buf) = attn_gate {
                if params.num_heads == params.num_kv_heads * 3 {
                    enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa3_flash_prefill_gated_fp16"));
                    unsafe {
                        set_buf(enc, q_in, 0, 0);
                        set_buf(enc, r_in, 0, 1);
                        set_buf(enc, sinks_in, 0, 2);
                        set_buf(enc, rel_proj.0, rel_proj.1, 3);
                        set_buf(enc, k_cache.0, k_cache.1, 4);
                        set_buf(enc, v_cache.0, v_cache.1, 5);
                        set_buf(enc, out, 0, 6);
                        set_bytes(enc, &params, 7);
                        set_buf(enc, gate_buf, 0, 8);
                    }
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize {
                            width: params.num_kv_heads as usize,
                            height: (params.num_tokens as usize).div_ceil(16),
                            depth: 1,
                        },
                        MTLSize { width: 256, height: 1, depth: 1 },
                    );
                    return true;
                }
                enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_prefill_gated_fp16"));
                unsafe {
                    set_buf(enc, q_in, 0, 0);
                    set_buf(enc, r_in, 0, 1);
                    set_buf(enc, sinks_in, 0, 2);
                    set_buf(enc, rel_proj.0, rel_proj.1, 3);
                    set_buf(enc, k_cache.0, k_cache.1, 4);
                    set_buf(enc, v_cache.0, v_cache.1, 5);
                    set_buf(enc, out, 0, 6);
                    set_bytes(enc, &params, 7);
                    set_buf(enc, gate_buf, 0, 8);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: params.num_heads as usize,
                        height: (params.num_tokens as usize).div_ceil(32),
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
                return true;
            }
            self.encode_inkling_gqa_attention(
                enc, q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, out, params,
            );
            return false;
        }
        if active_kv <= 256 {
            self.encode_inkling_gqa_attention(
                enc, q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, out, params,
            );
            return false;
        }

        // GQA-fused split count:
        //   - B=1:    256 splits @ 19K, 32 splits @ SWA (256..2,048 TGs x 32 threads)
        //   - B=2..8: 64 splits @ 19K, 16 splits @ SWA (128..512 TGs x B*32 threads -> 4x less reduce & TG overhead!)
        let num_splits: u32 = if params.num_tokens >= 2 {
            if active_kv >= 131_072 {
                256
            } else if active_kv >= 32_768 {
                128
            } else if active_kv >= 8192 {
                64
            } else if active_kv >= 2048 {
                32
            } else {
                16
            }
        } else if active_kv >= 12288 {
            256
        } else if active_kv >= 4096 {
            128
        } else if active_kv >= 1536 {
            64
        } else {
            32
        };

        let sp = FlashDecodeSplitParams {
            num_heads: params.num_heads,
            num_kv_heads: params.num_kv_heads,
            head_dim: params.head_dim,
            d_rel: params.d_rel,
            rel_extent: params.rel_extent,
            sliding_window: params.sliding_window,
            is_swa: params.is_swa,
            kv_capacity: params.kv_capacity,
            past_len: params.past_len,
            num_tokens: params.num_tokens,
            num_splits,
            scale: params.scale,
        };

        // For B=2..8 with GQA-3: dispatch our zero-spill shared-KV cooperative Split-K kernel
        // (loads 0.79 GB of KV cache ONCE across all B verify tokens instead of B times!)
        if params.num_tokens >= 2 && params.num_tokens <= 8 && params.num_heads == params.num_kv_heads * 3 {
            enc.setComputePipelineState(
                self.ctx.pipeline("inkling_gqa_flash_decode_splitk_batch_fp16"),
            );
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache.0, k_cache.1, 4);
                set_buf(enc, v_cache.0, v_cache.1, 5);
                set_buf(enc, split_out, 0, 6);
                set_buf(enc, split_lse, 0, 7);
                set_bytes(enc, &sp, 8);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_kv_heads as usize,
                    height: num_splits as usize,
                    depth: 1,
                },
                MTLSize {
                    width: (params.num_tokens as usize) * 32,
                    height: 1,
                    depth: 1,
                },
            );
        } else {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_splitk_fp16"));
            unsafe {
                set_buf(enc, q_in, 0, 0);
                set_buf(enc, r_in, 0, 1);
                set_buf(enc, sinks_in, 0, 2);
                set_buf(enc, rel_proj.0, rel_proj.1, 3);
                set_buf(enc, k_cache.0, k_cache.1, 4);
                set_buf(enc, v_cache.0, v_cache.1, 5);
                set_buf(enc, split_out, 0, 6);
                set_buf(enc, split_lse, 0, 7);
                set_bytes(enc, &sp, 8);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_kv_heads as usize,
                    height: num_splits as usize,
                    depth: params.num_tokens as usize,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Self::barrier(enc);

        if let Some(gate_buf) = attn_gate {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_reduce_gated_fp16"));
            unsafe {
                set_buf(enc, split_out, 0, 0);
                set_buf(enc, split_lse, 0, 1);
                set_buf(enc, gate_buf, 0, 2);
                set_buf(enc, out, 0, 3);
                set_bytes(enc, &sp, 4);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_heads as usize,
                    height: params.num_tokens as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            true
        } else {
            enc.setComputePipelineState(self.ctx.pipeline("inkling_gqa_flash_decode_reduce_fp16"));
            unsafe {
                set_buf(enc, split_out, 0, 0);
                set_buf(enc, split_lse, 0, 1);
                set_buf(enc, out, 0, 2);
                set_bytes(enc, &sp, 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: params.num_heads as usize,
                    height: params.num_tokens as usize,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            false
        }
    }

    pub fn encode_dspark_rope(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        params: RopeParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_apply_rope_f32"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_bytes(enc, &params, 1);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: (params.head_dim / 2) as usize,
                height: params.num_heads as usize,
                depth: params.num_tokens as usize,
            },
            MTLSize {
                width: 32,
                height: 2,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_rnn_step(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        joint_out: &MetalBuffer,
        state: &MetalBuffer,
        markov_out: &MetalBuffer,
        rank: u32,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_rnn_cell_step"));
        unsafe {
            set_buf(enc, joint_out, 0, 0);
            set_buf(enc, state, 0, 1);
            set_buf(enc, markov_out, 0, 2);
            set_bytes(enc, &rank, 3);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: rank as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: rank.min(256) as usize,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_mix_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        tap0: &MetalBuffer,
        tap1: &MetalBuffer,
        tap2: &MetalBuffer,
        tap3: &MetalBuffer,
        gamma_bf16: (&MetalBuffer, usize),
        out: (&MetalBuffer, usize),
        params: DsparkMixParams,
    ) {
        if params.num_tokens == 0 {
            return;
        }
        enc.setComputePipelineState(self.ctx.pipeline("dspark_mix_rmsnorm"));
        unsafe {
            set_buf(enc, tap0, 0, 0);
            set_buf(enc, tap1, 0, 1);
            set_buf(enc, tap2, 0, 2);
            set_buf(enc, tap3, 0, 3);
            set_buf(enc, gamma_bf16.0, gamma_bf16.1, 4);
            set_buf(enc, out.0, out.1, 5);
            set_bytes(enc, &params, 6);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_tokens as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_embed_block(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        embed_table: (&MetalBuffer, usize),
        embed_norm: (&MetalBuffer, usize),
        mask_embed: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: DsparkEmbedBlockParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_embed_block"));
        unsafe {
            set_buf(enc, embed_table.0, embed_table.1, 0);
            set_buf(enc, embed_norm.0, embed_norm.1, 1);
            set_buf(enc, mask_embed.0, mask_embed.1, 2);
            set_buf(enc, out, 0, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.block_size as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_add_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MetalBuffer,
        residual: &MetalBuffer,
        gamma_bf16: (&MetalBuffer, usize),
        out: &MetalBuffer,
        params: DsparkAddNormParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_add_rmsnorm"));
        unsafe {
            set_buf(enc, x, 0, 0);
            set_buf(enc, residual, 0, 1);
            set_buf(enc, gamma_bf16.0, gamma_bf16.1, 2);
            set_buf(enc, out, 0, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_tokens as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_ctx_kv_norm_rope_store_fp16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_norm_bf16: (&MetalBuffer, usize),
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        params: DsparkCtxKvParams,
    ) {
        if params.num_tokens == 0 {
            return;
        }
        enc.setComputePipelineState(self.ctx.pipeline("dspark_ctx_kv_norm_rope_store_fp16"));
        unsafe {
            set_buf(enc, k_in, 0, 0);
            set_buf(enc, v_in, 0, 1);
            set_buf(enc, k_norm_bf16.0, k_norm_bf16.1, 2);
            set_buf(enc, k_cache, 0, 3);
            set_buf(enc, v_cache, 0, 4);
            set_bytes(enc, &params, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_kv_heads as usize,
                height: params.num_tokens as usize,
                depth: 1,
            },
            MTLSize {
                width: params.head_dim as usize,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_block_qk_norm_rope(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_buf: &MetalBuffer,
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        q_norm_bf16: (&MetalBuffer, usize),
        k_norm_bf16: (&MetalBuffer, usize),
        block_k_fp16: &MetalBuffer,
        block_v_fp16: &MetalBuffer,
        params: DsparkBlockQkParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_block_qk_norm_rope"));
        unsafe {
            set_buf(enc, q_buf, 0, 0);
            set_buf(enc, k_buf, 0, 1);
            set_buf(enc, v_buf, 0, 2);
            set_buf(enc, q_norm_bf16.0, q_norm_bf16.1, 3);
            set_buf(enc, k_norm_bf16.0, k_norm_bf16.1, 4);
            set_buf(enc, block_k_fp16, 0, 5);
            set_buf(enc, block_v_fp16, 0, 6);
            set_bytes(enc, &params, 7);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.num_q_heads + params.num_kv_heads) as usize,
                height: params.block_size as usize,
                depth: 1,
            },
            MTLSize {
                width: params.head_dim as usize,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_block_attn_fp16(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        q_buf: &MetalBuffer,
        ctx_k: &MetalBuffer,
        ctx_v: &MetalBuffer,
        blk_k: &MetalBuffer,
        blk_v: &MetalBuffer,
        split_out: &MetalBuffer,
        split_lse: &MetalBuffer,
        out: &MetalBuffer,
        params: DsparkBlockAttnParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_block_attn_fp16_splitk"));
        unsafe {
            set_buf(enc, q_buf, 0, 0);
            set_buf(enc, ctx_k, 0, 1);
            set_buf(enc, ctx_v, 0, 2);
            set_buf(enc, blk_k, 0, 3);
            set_buf(enc, blk_v, 0, 4);
            set_buf(enc, split_out, 0, 5);
            set_buf(enc, split_lse, 0, 6);
            set_bytes(enc, &params, 7);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_kv_heads as usize,
                height: params.num_splits as usize,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Self::barrier(enc);
        enc.setComputePipelineState(self.ctx.pipeline("dspark_block_attn_reduce"));
        unsafe {
            set_buf(enc, split_out, 0, 0);
            set_buf(enc, split_lse, 0, 1);
            set_buf(enc, out, 0, 2);
            set_bytes(enc, &params, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: params.num_q_heads as usize,
                height: params.block_size as usize,
                depth: 1,
            },
            MTLSize {
                width: params.head_dim as usize,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_silu_mul(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        count: u32,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_silu_mul"));
        unsafe {
            set_buf(enc, gate, 0, 0);
            set_buf(enc, up, 0, 1);
            set_buf(enc, out, 0, 2);
            set_bytes(enc, &count, 3);
        }
        enc.dispatchThreads_threadsPerThreadgroup(
            MTLSize {
                width: count as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_markov_context(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        head_hidden: &MetalBuffer,
        f_rnn: &MetalBuffer,
        rnn_w_bf16: (&MetalBuffer, usize),
        rnn_b_bf16: (&MetalBuffer, usize),
        ctx_out: &MetalBuffer,
        params: DsparkMarkovCtxParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_markov_context"));
        unsafe {
            set_buf(enc, head_hidden, 0, 0);
            set_buf(enc, f_rnn, 0, 1);
            set_buf(enc, rnn_w_bf16.0, rnn_w_bf16.1, 2);
            set_buf(enc, rnn_b_bf16.0, rnn_b_bf16.1, 3);
            set_buf(enc, ctx_out, 0, 4);
            set_bytes(enc, &params, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (3 * params.rank) as usize,
                height: params.n_spec as usize,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_markov_rnn_step(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        ctx_all: &MetalBuffer,
        prev_tok_buf: &MetalBuffer,
        markov_w1: (&MetalBuffer, usize),
        rnn_w_bf16: (&MetalBuffer, usize),
        state: &MetalBuffer,
        latent: &MetalBuffer,
        params: DsparkMarkovStepParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_markov_rnn_step"));
        unsafe {
            set_buf(enc, ctx_all, 0, 0);
            set_buf(enc, prev_tok_buf, 0, 1);
            set_buf(enc, markov_w1.0, markov_w1.1, 2);
            set_buf(enc, rnn_w_bf16.0, rnn_w_bf16.1, 3);
            set_buf(enc, state, 0, 4);
            set_buf(enc, latent, 0, 5);
            set_bytes(enc, &params, 6);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: params.rank as usize,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_fold_lm_head_to_q8(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        lm_head_bf16: (&MetalBuffer, usize),
        hout_w_bf16: (&MetalBuffer, usize),
        fold_q8_data: &MetalBuffer,
        fold_q8_scales: &MetalBuffer,
        params: DsparkFoldParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_fold_lm_head_to_q8"));
        unsafe {
            set_buf(enc, lm_head_bf16.0, lm_head_bf16.1, 0);
            set_buf(enc, hout_w_bf16.0, hout_w_bf16.1, 1);
            set_buf(enc, fold_q8_data, 0, 2);
            set_buf(enc, fold_q8_scales, 0, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (params.vocab_size as usize).div_ceil(32),
                height: (params.rank as usize).div_ceil(32),
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    pub fn encode_dspark_markov_fold_logits_q8_0(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        base_logits: &MetalBuffer,
        fold_bias: &MetalBuffer,
        fold_q8_data: &MetalBuffer,
        fold_q8_scales: &MetalBuffer,
        latent: &MetalBuffer,
        out_logits: &MetalBuffer,
        partial_max_val: &MetalBuffer,
        partial_max_idx: &MetalBuffer,
        params: DsparkMarkovLogitsParams,
    ) -> u32 {
        let num_tgs = (params.vocab_size as usize).div_ceil(64) as u32;
        enc.setComputePipelineState(self.ctx.pipeline("dspark_markov_fold_logits_q8_0"));
        unsafe {
            set_buf(enc, base_logits, 0, 0);
            set_buf(enc, fold_bias, 0, 1);
            set_buf(enc, fold_q8_data, 0, 2);
            set_buf(enc, fold_q8_scales, 0, 3);
            set_buf(enc, latent, 0, 4);
            set_buf(enc, out_logits, 0, 5);
            set_buf(enc, partial_max_val, 0, 6);
            set_buf(enc, partial_max_idx, 0, 7);
            set_bytes(enc, &params, 8);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_tgs as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        num_tgs
    }

    pub fn encode_dspark_argmax_finalize(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        partial_max_val: &MetalBuffer,
        partial_max_idx: &MetalBuffer,
        prev_tok_buf: &MetalBuffer,
        draft_tokens: &MetalBuffer,
        params: DsparkArgmaxParams,
    ) {
        enc.setComputePipelineState(self.ctx.pipeline("dspark_argmax_finalize"));
        unsafe {
            set_buf(enc, partial_max_val, 0, 0);
            set_buf(enc, partial_max_idx, 0, 1);
            set_buf(enc, prev_tok_buf, 0, 2);
            set_buf(enc, draft_tokens, 0, 3);
            set_bytes(enc, &params, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    /// Encode 2-pass GPU softmax temperature sampling for Inkling-2-Mini (P0-3 #3 & P2-1).
    /// Writes `[token_id, prob_bits, has_nan, 0]` to `out_u32` (16 bytes instead of CPU scan).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_inkling_sample_logits_f32(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        logits: &MetalBuffer,
        part_max: &MetalBuffer,
        part_sum: &MetalBuffer,
        part_nan: &MetalBuffer,
        out_u32: &MetalBuffer,
        vocab_size: u32,
        temperature: f32,
        uniform_u: f32,
    ) {
        let inv_temp = 1.0f32 / temperature.max(1e-6);
        let p1 = self.ctx.pipeline("inkling_sample_logits_pass1_f32");
        let p2 = self.ctx.pipeline("inkling_sample_logits_pass2_f32");
        // SAFETY: buffers remain live for command buffer execution; scalar args are stack values.
        unsafe {
            enc.setComputePipelineState(p1);
            set_buf(enc, logits, 0, 0);
            set_buf(enc, part_max, 0, 1);
            set_buf(enc, part_sum, 0, 2);
            set_buf(enc, part_nan, 0, 3);
            set_bytes(enc, &vocab_size, 4);
            set_bytes(enc, &inv_temp, 5);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: 256, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
            enc.memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);

            enc.setComputePipelineState(p2);
            set_buf(enc, logits, 0, 0);
            set_buf(enc, part_max, 0, 1);
            set_buf(enc, part_sum, 0, 2);
            set_buf(enc, part_nan, 0, 3);
            set_buf(enc, out_u32, 0, 4);
            set_bytes(enc, &vocab_size, 5);
            set_bytes(enc, &inv_temp, 6);
            set_bytes(enc, &uniform_u, 7);
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: 1, height: 1, depth: 1 },
                MTLSize { width: 256, height: 1, depth: 1 },
            );
        }
    }

    /// Execute a closure recording Metal compute dispatches into a single command buffer and wait.
    pub fn run_sync<F>(&self, record: F)
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        let cb = self.ctx.new_command_buffer();
        let Some(enc) = cb.computeCommandEncoder() else {
            return;
        };
        record(&enc);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// Execute a closure recording concurrent Metal compute dispatches into a single command buffer and wait.
    pub fn run_sync_concurrent<F>(&self, record: F)
    where
        F: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        let cb = self.ctx.new_command_buffer();
        let Some(enc) =
            cb.computeCommandEncoderWithDispatchType(objc2_metal::MTLDispatchType::Concurrent)
        else {
            return;
        };
        record(&enc);
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
    }

    /// Execute two back-to-back Metal command buffers with CPU/GPU overlap:
    /// commits CB1 immediately so the GPU starts executing while the CPU encodes CB2,
    /// then waits for CB2 completion (Metal FIFO guarantees CB1 finishes before CB2 starts).
    pub fn run_2cb_sync<F1, F2>(&self, first: F1, second: F2)
    where
        F1: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
        F2: FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>),
    {
        let cb1 = self.ctx.new_command_buffer();
        let Some(enc1) = cb1.computeCommandEncoder() else {
            return;
        };
        first(&enc1);
        enc1.endEncoding();
        cb1.commit();

        let cb2 = self.ctx.new_command_buffer();
        let Some(enc2) = cb2.computeCommandEncoder() else {
            return;
        };
        second(&enc2);
        enc2.endEncoding();
        cb2.commit();
        cb2.waitUntilCompleted();
    }
}

/// Reusable Metal-vs-CPU parity assertion helper for kernel test suites (P0-5).
#[cfg(test)]
pub fn assert_metal_parity_f32(label: &str, actual: &[f32], expected: &[f32], max_abs_tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let mut max_err = 0.0f32;
    let mut worst_idx = 0usize;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}[{i}]: non-finite GPU output {a}");
        let err = (a - e).abs();
        if err > max_err {
            max_err = err;
            worst_idx = i;
        }
    }
    assert!(
        max_err <= max_abs_tol,
        "{label}: max abs error {max_err:.6} at index {worst_idx} (got {}, expected {}, tol {max_abs_tol:.6})",
        actual[worst_idx],
        expected[worst_idx]
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use gallop_weights::{
        dequant_mxfp8_row, dequant_nvfp4_row, encode_fp8_e4m3fn, f32_to_bf16_bytes,
        situ_activation,
    };

    #[test]
    fn test_metal_device_and_all_pipelines_compile() {
        let ctx = MetalContext::new().expect("MetalContext init on M2 Max");
        let mut total = 0usize;
        for fam in [
            crate::ShaderFamily::Common,
            crate::ShaderFamily::Inkling2,
            crate::ShaderFamily::Qwen4,
            crate::ShaderFamily::Glimmer,
        ] {
            let (ms, arch, lib) = ctx.ensure_family(fam).expect("compile shader family");
            println!(
                "  family {:<8}: {:6.1} ms | archive={arch} | metallib={lib} | kernels={}",
                fam.slug(),
                ms,
                fam.kernel_names().len()
            );
            total += fam.kernel_names().len();
        }
        println!(
            "Metal Device: {} | Max Working Set: {} MiB | Total Kernels: {total}",
            ctx.device_name,
            ctx.recommended_max_working_set_bytes / (1024 * 1024)
        );
        assert!(total >= 59);
    }

    #[test]
    fn test_nvfp4_moe_w13_and_w2_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let hidden = 64usize;
        let inter = 32usize;
        let n_experts = 4usize;
        let top_k = 2usize;

        let x_host: Vec<f32> = (0..hidden).map(|i| ((i as f32) - 32.0) * 0.05).collect();
        let topk_ids_host: Vec<u32> = vec![1, 3];
        let topk_w_host: Vec<f32> = vec![4.8, 3.2];

        // Pack synthetic NVFP4 w13 [4, 64, 32] + scales [4, 64, 4] + amax [4] + denom [1]
        let w13_packed_host: Vec<u8> = (0..(n_experts * 2 * inter * (hidden / 2)))
            .map(|i| (((i * 7 + 3) & 0x0F) | (((i * 5 + 1) & 0x0F) << 4)) as u8)
            .collect();
        let sc_one = encode_fp8_e4m3fn(0.75);
        let w13_scales_host = vec![sc_one; n_experts * 2 * inter * (hidden / 16)];
        let w13_amax_host = vec![1.2f32, 0.8, 1.5, 0.6];
        let w13_denom_host = vec![448.0f32];

        // Pack synthetic NVFP4 w2 [4, 64, 16] + scales [4, 64, 2]
        let w2_packed_host: Vec<u8> = (0..(n_experts * hidden * (inter / 2)))
            .map(|i| (((i * 11 + 2) & 0x0F) | (((i * 3 + 9) & 0x0F) << 4)) as u8)
            .collect();
        let w2_scales_host = vec![encode_fp8_e4m3fn(1.25); n_experts * hidden * (inter / 16)];
        let w2_amax_host = vec![2.0f32, 1.0, 1.5, 0.9];
        let w2_denom_host = vec![448.0f32];

        // CPU reference
        let mut inter_ref = vec![0.0f32; top_k * inter];
        for slot in 0..top_k {
            let e = topk_ids_host[slot] as usize;
            let outer = w13_amax_host[e] / w13_denom_host[0];
            for j in 0..inter {
                let mut g_row = vec![0.0f32; hidden];
                let mut u_row = vec![0.0f32; hidden];
                let rg = e * (2 * inter) + 2 * j;
                let ru = rg + 1;
                dequant_nvfp4_row(
                    &w13_packed_host[rg * (hidden / 2)..(rg + 1) * (hidden / 2)],
                    &w13_scales_host[rg * (hidden / 16)..(rg + 1) * (hidden / 16)],
                    outer,
                    &mut g_row,
                );
                dequant_nvfp4_row(
                    &w13_packed_host[ru * (hidden / 2)..(ru + 1) * (hidden / 2)],
                    &w13_scales_host[ru * (hidden / 16)..(ru + 1) * (hidden / 16)],
                    outer,
                    &mut u_row,
                );
                let g: f32 = g_row.iter().zip(&x_host).map(|(a, b)| a * b).sum();
                let u: f32 = u_row.iter().zip(&x_host).map(|(a, b)| a * b).sum();
                inter_ref[slot * inter + j] = situ_activation(g, u, 4.0, 25.0);
            }
        }
        let mut out_ref = vec![0.0f32; hidden];
        for row in 0..hidden {
            let mut sum = 0.0f32;
            for slot in 0..top_k {
                let e = topk_ids_host[slot] as usize;
                let outer = w2_amax_host[e] / w2_denom_host[0];
                let mut d_row = vec![0.0f32; inter];
                let r = e * hidden + row;
                dequant_nvfp4_row(
                    &w2_packed_host[r * (inter / 2)..(r + 1) * (inter / 2)],
                    &w2_scales_host[r * (inter / 16)..(r + 1) * (inter / 16)],
                    outer,
                    &mut d_row,
                );
                let dot: f32 = d_row
                    .iter()
                    .zip(&inter_ref[slot * inter..(slot + 1) * inter])
                    .map(|(a, b)| a * b)
                    .sum();
                sum += dot * topk_w_host[slot];
            }
            out_ref[row] = sum;
        }

        // GPU execution
        let x_buf = ctx.alloc_from_slice(&x_host).unwrap();
        let ids_buf = ctx.alloc_from_slice(&topk_ids_host).unwrap();
        let w_buf = ctx.alloc_from_slice(&topk_w_host).unwrap();
        let w13_p = ctx.alloc_from_slice(&w13_packed_host).unwrap();
        let w13_s = ctx.alloc_from_slice(&w13_scales_host).unwrap();
        let w13_a = ctx.alloc_from_slice(&w13_amax_host).unwrap();
        let w13_d = ctx.alloc_from_slice(&w13_denom_host).unwrap();
        let w2_p = ctx.alloc_from_slice(&w2_packed_host).unwrap();
        let w2_s = ctx.alloc_from_slice(&w2_scales_host).unwrap();
        let w2_a = ctx.alloc_from_slice(&w2_amax_host).unwrap();
        let w2_d = ctx.alloc_from_slice(&w2_denom_host).unwrap();
        let inter_gpu = ctx.alloc_buffer(top_k * inter * 4).unwrap();
        let out_gpu = ctx.alloc_buffer(hidden * 4).unwrap();

        let params = Nvfp4MoeParams {
            hidden_size: hidden as u32,
            inter_size: inter as u32,
            top_k: top_k as u32,
            num_tokens: 1,
            situ_beta: 4.0,
            situ_lin_beta: 25.0,
        };

        disp.run_sync(|enc| {
            disp.encode_nvfp4_moe_w13_situ(
                enc,
                &x_buf,
                &ids_buf,
                (&w13_p, 0),
                (&w13_s, 0),
                (&w13_a, 0),
                (&w13_d, 0),
                &inter_gpu,
                params,
            );
            disp.encode_nvfp4_moe_w2_reduce(
                enc,
                &inter_gpu,
                &ids_buf,
                &w_buf,
                (&w2_p, 0),
                (&w2_s, 0),
                (&w2_a, 0),
                (&w2_d, 0),
                &out_gpu,
                params,
            );
        });

        let gpu_out = out_gpu.as_slice::<f32>();
        let max_err = gpu_out
            .iter()
            .zip(&out_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "NVFP4 MoE max_err={max_err}");
    }

    #[test]
    fn test_mxfp8_moe_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let hidden = 64usize;
        let inter = 32usize;
        let x_host: Vec<f32> = (0..hidden).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let topk_ids_host = vec![0u32];
        let topk_w_host = vec![8.0f32];
        let w13_fp8: Vec<u8> = (0..(2 * inter * hidden))
            .map(|i| encode_fp8_e4m3fn(((i % 13) as f32 - 6.0) * 0.25))
            .collect();
        let w13_ue8m0 = vec![126u8; 2 * inter * (hidden / 32)]; // 0.5
        let w2_fp8: Vec<u8> = (0..(hidden * inter))
            .map(|i| encode_fp8_e4m3fn(((i % 11) as f32 - 5.0) * 0.25))
            .collect();
        let w2_ue8m0 = vec![127u8; hidden * (inter / 32)]; // 1.0

        let mut inter_ref = vec![0.0f32; inter];
        for j in 0..inter {
            let mut gr = vec![0.0f32; hidden];
            let mut ur = vec![0.0f32; hidden];
            let rg = 2 * j;
            dequant_mxfp8_row(
                &w13_fp8[rg * hidden..(rg + 1) * hidden],
                &w13_ue8m0[rg * (hidden / 32)..(rg + 1) * (hidden / 32)],
                &mut gr,
            );
            dequant_mxfp8_row(
                &w13_fp8[(rg + 1) * hidden..(rg + 2) * hidden],
                &w13_ue8m0[(rg + 1) * (hidden / 32)..(rg + 2) * (hidden / 32)],
                &mut ur,
            );
            let g: f32 = gr.iter().zip(&x_host).map(|(a, b)| a * b).sum();
            let u: f32 = ur.iter().zip(&x_host).map(|(a, b)| a * b).sum();
            inter_ref[j] = situ_activation(g, u, 4.0, 25.0);
        }

        let x_buf = ctx.alloc_from_slice(&x_host).unwrap();
        let ids_buf = ctx.alloc_from_slice(&topk_ids_host).unwrap();
        let w_buf = ctx.alloc_from_slice(&topk_w_host).unwrap();
        let w13_b = ctx.alloc_from_slice(&w13_fp8).unwrap();
        let w13_s = ctx.alloc_from_slice(&w13_ue8m0).unwrap();
        let w2_b = ctx.alloc_from_slice(&w2_fp8).unwrap();
        let w2_s = ctx.alloc_from_slice(&w2_ue8m0).unwrap();
        let inter_gpu = ctx.alloc_buffer(inter * 4).unwrap();
        let out_gpu = ctx.alloc_buffer(hidden * 4).unwrap();

        let params = Nvfp4MoeParams {
            hidden_size: hidden as u32,
            inter_size: inter as u32,
            top_k: 1,
            num_tokens: 1,
            situ_beta: 4.0,
            situ_lin_beta: 25.0,
        };
        disp.run_sync(|enc| {
            disp.encode_mxfp8_moe_w13_situ(
                enc,
                &x_buf,
                &ids_buf,
                (&w13_b, 0),
                (&w13_s, 0),
                &inter_gpu,
                params,
            );
            disp.encode_mxfp8_moe_w2_reduce(
                enc,
                &inter_gpu,
                &ids_buf,
                &w_buf,
                (&w2_b, 0),
                (&w2_s, 0),
                &out_gpu,
                params,
            );
        });
        let gpu_inter = inter_gpu.as_slice::<f32>();
        let err = gpu_inter
            .iter()
            .zip(&inter_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-4, "MXFP8 MoE max_err={err}");
    }

    #[test]
    fn test_bf16_matmul_and_sconv_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        // BF16 matmul with softcap=30.0
        let k = 128usize;
        let n = 16usize;
        let x: Vec<f32> = (0..k).map(|i| (i as f32) * 0.01).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let w_bf16 = f32_to_bf16_bytes(&w_f32);
        let dummy = vec![0.0f32; n];

        let x_buf = ctx.alloc_from_slice(&x).unwrap();
        let w_buf = ctx.alloc_from_slice(&w_bf16).unwrap();
        let b_buf = ctx.alloc_from_slice(&dummy).unwrap();
        let y_buf = ctx.alloc_buffer(n * 4).unwrap();

        disp.run_sync(|enc| {
            disp.encode_matmul_bf16(
                enc,
                (&x_buf, 0),
                (&w_buf, 0),
                (&b_buf, 0),
                (&y_buf, 0),
                MatmulParams {
                    m: 1,
                    n: n as u32,
                    k: k as u32,
                    has_bias: 0,
                    softcap: 30.0,
                },
            );
        });

        let y_gpu = y_buf.as_slice::<f32>();
        for r in 0..n {
            let dot: f32 = (0..k)
                .map(|c| {
                    let wq = half::bf16::from_f32(w_f32[r * k + c]).to_f32();
                    x[c] * wq
                })
                .sum();
            let expected = 30.0 * (dot / 30.0).tanh();
            assert!((y_gpu[r] - expected).abs() < 1e-4, "row {r}");
        }
    }

    #[test]
    fn test_bf16_matmul_batch8_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        // Test m=19 (full 16-token tile + 3-token partial tail) with bias + softcap=0
        let m = 19usize;
        let k = 128usize;
        let n = 24usize;
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let w_bf16 = f32_to_bf16_bytes(&w_f32);
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 12.0) * 0.04).collect();

        let x_buf = ctx.alloc_from_slice(&x).unwrap();
        let w_buf = ctx.alloc_from_slice(&w_bf16).unwrap();
        let b_buf = ctx.alloc_from_slice(&bias).unwrap();
        let y_buf = ctx.alloc_buffer(m * n * 4).unwrap();

        disp.run_sync(|enc| {
            disp.encode_matmul_bf16(
                enc,
                (&x_buf, 0),
                (&w_buf, 0),
                (&b_buf, 0),
                (&y_buf, 0),
                MatmulParams {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    has_bias: 1,
                    softcap: 0.0,
                },
            );
        });

        let y_gpu = y_buf.as_slice::<f32>();
        let mut max_err = 0.0f32;
        for row in 0..m {
            for col in 0..n {
                let dot: f32 = (0..k)
                    .map(|c| {
                        let wq = half::bf16::from_f32(w_f32[col * k + c]).to_f32();
                        x[row * k + c] * wq
                    })
                    .sum();
                let expected = dot + bias[col];
                let err = (y_gpu[row * n + col] - expected).abs();
                max_err = max_err.max(err);
                assert!(
                    err < 1e-4,
                    "batch8 mismatch at ({row}, {col}): gpu={} expected={expected}",
                    y_gpu[row * n + col]
                );
            }
        }
        println!("matmul_bf16_batch8_f32 (m={m}, n={n}, k={k}) max_err={max_err:.2e}");
    }

    #[test]
    fn test_nvfp4_moe_grouped_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let hidden = 64usize;
        let inter = 32usize;
        let n_experts = 128usize;
        let top_k = 8usize;
        let num_tokens = 24usize; // Exercises full 16-token BM=16 tiles + partial tiles on shared experts

        let x_host: Vec<f32> = (0..num_tokens * hidden)
            .map(|i| (((i * 11 + 7) % 31) as f32 - 15.0) * 0.04)
            .collect();
        // Force heavy expert sharing (all tokens route within experts 0..11) so expert tiles fill >8 items!
        let mut topk_ids_host = Vec::with_capacity(num_tokens * top_k);
        let mut topk_w_host = Vec::with_capacity(num_tokens * top_k);
        for t in 0..num_tokens {
            for s in 0..top_k {
                topk_ids_host.push(((t + s) % 10) as u32);
                topk_w_host.push(0.5 + (s as f32) * 0.15);
            }
        }

        let w13_packed_host: Vec<u8> = (0..(n_experts * 2 * inter * (hidden / 2)))
            .map(|i| (((i * 7 + 3) & 0x0F) | (((i * 5 + 1) & 0x0F) << 4)) as u8)
            .collect();
        let w13_scales_host = vec![encode_fp8_e4m3fn(0.75); n_experts * 2 * inter * (hidden / 16)];
        let w13_amax_host: Vec<f32> = (0..n_experts).map(|e| 0.5 + (e as f32) * 0.01).collect();
        let w13_denom_host = vec![448.0f32];

        let w2_packed_host: Vec<u8> = (0..(n_experts * hidden * (inter / 2)))
            .map(|i| (((i * 13 + 2) & 0x0F) | (((i * 3 + 9) & 0x0F) << 4)) as u8)
            .collect();
        let w2_scales_host = vec![encode_fp8_e4m3fn(1.25); n_experts * hidden * (inter / 16)];
        let w2_amax_host: Vec<f32> = (0..n_experts).map(|e| 0.8 + (e as f32) * 0.01).collect();
        let w2_denom_host = vec![448.0f32];

        let x_buf = ctx.alloc_from_slice(&x_host).unwrap();
        let ids_buf = ctx.alloc_from_slice(&topk_ids_host).unwrap();
        let w_buf = ctx.alloc_from_slice(&topk_w_host).unwrap();
        let w13_p = ctx.alloc_from_slice(&w13_packed_host).unwrap();
        let w13_s = ctx.alloc_from_slice(&w13_scales_host).unwrap();
        let w13_a = ctx.alloc_from_slice(&w13_amax_host).unwrap();
        let w13_d = ctx.alloc_from_slice(&w13_denom_host).unwrap();
        let w2_p = ctx.alloc_from_slice(&w2_packed_host).unwrap();
        let w2_s = ctx.alloc_from_slice(&w2_scales_host).unwrap();
        let w2_a = ctx.alloc_from_slice(&w2_amax_host).unwrap();
        let w2_d = ctx.alloc_from_slice(&w2_denom_host).unwrap();

        let inter_ref = ctx.alloc_buffer(num_tokens * top_k * inter * 4).unwrap();
        let out_ref = ctx.alloc_buffer(num_tokens * hidden * 4).unwrap();

        let inter_grp = ctx.alloc_buffer(num_tokens * top_k * inter * 4).unwrap();
        let w2_slots = ctx.alloc_buffer(num_tokens * top_k * hidden * 4).unwrap();
        let out_grp = ctx.alloc_buffer(num_tokens * hidden * 4).unwrap();
        let sorted_tok = ctx.alloc_buffer(num_tokens * top_k * 4).unwrap();
        let sorted_slot = ctx.alloc_buffer(num_tokens * top_k * 4).unwrap();
        let max_tiles = (num_tokens * top_k).min(n_experts + (num_tokens * top_k) / 8);
        let tile_meta = ctx.alloc_buffer(max_tiles * 16).unwrap();
        let num_tiles = ctx.alloc_buffer(4).unwrap();

        let moe_params = Nvfp4MoeParams {
            hidden_size: hidden as u32,
            inter_size: inter as u32,
            top_k: top_k as u32,
            num_tokens: num_tokens as u32,
            situ_beta: 4.0,
            situ_lin_beta: 25.0,
        };
        let router_params = RouterParams {
            hidden_size: hidden as u32,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            num_tokens: num_tokens as u32,
            route_scale: 8.0,
        };

        disp.run_sync(|enc| {
            // Ungrouped reference
            disp.encode_nvfp4_moe_w13_situ(
                enc, &x_buf, &ids_buf, (&w13_p, 0), (&w13_s, 0), (&w13_a, 0), (&w13_d, 0), &inter_ref, moe_params,
            );
            disp.encode_nvfp4_moe_w2_reduce(
                enc, &inter_ref, &ids_buf, &w_buf, (&w2_p, 0), (&w2_s, 0), (&w2_a, 0), (&w2_d, 0), &out_ref, moe_params,
            );
            // Expert-grouped batched
            disp.encode_moe_build_expert_tiles(
                enc, &ids_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles, router_params,
            );
            disp.encode_nvfp4_moe_w13_situ_grouped(
                enc, &x_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                (&w13_p, 0), (&w13_s, 0), (&w13_a, 0), (&w13_d, 0), &inter_grp, max_tiles, moe_params,
            );
            disp.encode_nvfp4_moe_w2_grouped(
                enc, &inter_grp, &w_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                (&w2_p, 0), (&w2_s, 0), (&w2_a, 0), (&w2_d, 0), &w2_slots, max_tiles, moe_params,
            );
            disp.encode_moe_w2_sum_slots(enc, &w2_slots, &out_grp, moe_params);
        });

        let a = out_ref.as_slice::<f32>();
        let b = out_grp.as_slice::<f32>();
        let max_err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "NVFP4 grouped MoE max_err={max_err}");
        println!("nvfp4_moe_grouped parity (num_tokens={num_tokens}, tiles={}) max_err={max_err:.2e}", num_tiles.as_slice::<u32>()[0]);
    }

    #[test]
    fn test_inkling_flash_prefill_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let num_heads = 6usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let d_rel = 16usize;
        let rel_extent = 64usize;
        let past_len = 40usize;
        let num_tokens = 21usize; // Full 16-query tile + 5-query tail
        let kv_cap = 128usize;

        let q_host: Vec<f32> = (0..num_tokens * num_heads * head_dim)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let r_host: Vec<f32> = (0..num_tokens * num_heads * d_rel)
            .map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.06)
            .collect();
        let sinks_host: Vec<f32> = (0..num_tokens * num_heads)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let rel_proj_f32: Vec<f32> = (0..d_rel * rel_extent)
            .map(|i| (((i * 11 + 2) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let rel_proj_bf16 = f32_to_bf16_bytes(&rel_proj_f32);

        let k_cache_f16: Vec<u16> = (0..kv_cap * num_kv_heads * head_dim)
            .map(|i| half::f16::from_f32((((i * 13 + 1) % 29) as f32 - 14.0) * 0.07).to_bits())
            .collect();
        let v_cache_f16: Vec<u16> = (0..kv_cap * num_kv_heads * head_dim)
            .map(|i| half::f16::from_f32((((i * 5 + 9) % 31) as f32 - 15.0) * 0.07).to_bits())
            .collect();

        let q_buf = ctx.alloc_from_slice(&q_host).unwrap();
        let r_buf = ctx.alloc_from_slice(&r_host).unwrap();
        let s_buf = ctx.alloc_from_slice(&sinks_host).unwrap();
        let rp_buf = ctx.alloc_from_slice(&rel_proj_bf16).unwrap();
        let kc_buf = ctx.alloc_from_slice(&k_cache_f16).unwrap();
        let vc_buf = ctx.alloc_from_slice(&v_cache_f16).unwrap();
        let out_ref = ctx.alloc_buffer(num_tokens * num_heads * head_dim * 4).unwrap();
        let out_flash = ctx.alloc_buffer(num_tokens * num_heads * head_dim * 4).unwrap();

        let params = InklingAttnParams {
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            d_rel: d_rel as u32,
            rel_extent: rel_extent as u32,
            sliding_window: 32,
            is_swa: 1,
            kv_capacity: kv_cap as u32,
            past_len: past_len as u32,
            num_tokens: num_tokens as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };

        disp.run_sync(|enc| {
            // Direct dispatch of reference single-SIMD kernel
            enc.setComputePipelineState(ctx.pipeline("inkling_gqa_attention_fp16"));
            unsafe {
                set_buf(enc, &q_buf, 0, 0);
                set_buf(enc, &r_buf, 0, 1);
                set_buf(enc, &s_buf, 0, 2);
                set_buf(enc, &rp_buf, 0, 3);
                set_buf(enc, &kc_buf, 0, 4);
                set_buf(enc, &vc_buf, 0, 5);
                set_buf(enc, &out_ref, 0, 6);
                set_bytes(enc, &params, 7);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: num_heads, height: num_tokens, depth: 1 },
                MTLSize { width: 32, height: 1, depth: 1 },
            );

            // FlashAttention-2 simdgroup_half8x8 prefill kernel
            disp.encode_inkling_gqa_attention(
                enc, &q_buf, &r_buf, &s_buf, (&rp_buf, 0), (&kc_buf, 0), (&vc_buf, 0), &out_flash, params,
            );
        });

        let a = out_ref.as_slice::<f32>();
        let b = out_flash.as_slice::<f32>();
        let max_err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 2e-3, "FlashAttention-2 prefill max_err={max_err}");
        println!("inkling_gqa_flash_prefill_fp16 parity (SWA, n_tok={num_tokens}) max_err={max_err:.2e}");
    }

    #[test]
    fn test_inkling_flash_decode_splitk_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let num_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let past_len = 5000usize; // Tests both rel_proj near splits and fast far splits!
        let kv_cap = 5100usize;

        let q_host: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.08)
            .collect();
        let r_host: Vec<f32> = (0..num_heads * d_rel)
            .map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.06)
            .collect();
        let sinks_host: Vec<f32> = (0..num_heads).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let rel_proj_f32: Vec<f32> = (0..d_rel * rel_extent)
            .map(|i| (((i * 11 + 2) % 17) as f32 - 8.0) * 0.05)
            .collect();
        let rel_proj_bf16 = f32_to_bf16_bytes(&rel_proj_f32);
        let k_cache_f16: Vec<u16> = (0..kv_cap * num_kv_heads * head_dim)
            .map(|i| half::f16::from_f32((((i * 13 + 1) % 29) as f32 - 14.0) * 0.05).to_bits())
            .collect();
        let v_cache_f16: Vec<u16> = (0..kv_cap * num_kv_heads * head_dim)
            .map(|i| half::f16::from_f32((((i * 5 + 9) % 31) as f32 - 15.0) * 0.05).to_bits())
            .collect();

        let q_buf = ctx.alloc_from_slice(&q_host).unwrap();
        let r_buf = ctx.alloc_from_slice(&r_host).unwrap();
        let s_buf = ctx.alloc_from_slice(&sinks_host).unwrap();
        let rp_buf = ctx.alloc_from_slice(&rel_proj_bf16).unwrap();
        let kc_buf = ctx.alloc_from_slice(&k_cache_f16).unwrap();
        let vc_buf = ctx.alloc_from_slice(&v_cache_f16).unwrap();
        let split_out = ctx.alloc_buffer(num_heads * 128 * head_dim * 4).unwrap();
        let split_lse = ctx.alloc_buffer(num_heads * 128 * 8).unwrap();
        let out_ref = ctx.alloc_buffer(num_heads * head_dim * 4).unwrap();
        let out_split = ctx.alloc_buffer(num_heads * head_dim * 4).unwrap();

        let params = InklingAttnParams {
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            d_rel: d_rel as u32,
            rel_extent: rel_extent as u32,
            sliding_window: 1024,
            is_swa: 0,
            kv_capacity: kv_cap as u32,
            past_len: past_len as u32,
            num_tokens: 1,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };

        disp.run_sync(|enc| {
            disp.encode_inkling_gqa_attention(
                enc, &q_buf, &r_buf, &s_buf, (&rp_buf, 0), (&kc_buf, 0), (&vc_buf, 0), &out_ref, params,
            );
            disp.encode_inkling_gqa_attention_splitk(
                enc, &q_buf, &r_buf, &s_buf, (&rp_buf, 0), (&kc_buf, 0), (&vc_buf, 0),
                &split_out, &split_lse, &out_split, params,
            );
        });

        let a = out_ref.as_slice::<f32>();
        let b = out_split.as_slice::<f32>();
        let max_err = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "Split-K FlashDecoding max_err={max_err}");
        println!("inkling_gqa_flash_decode_splitk parity (Full seq=5000, splits=64) max_err={max_err:.2e}");
    }

    #[test]
    fn test_inkling_q8_kv_all_kernels_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let num_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let kv_cap = 5200usize;
        let max_b = 32usize;

        let q_host: Vec<f32> = (0..max_b * num_heads * head_dim)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.22)
            .collect();
        let r_host: Vec<f32> = (0..max_b * num_heads * d_rel)
            .map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.15)
            .collect();
        let sinks_host: Vec<f32> = (0..max_b * num_heads)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.4)
            .collect();
        let gate_host: Vec<f32> = (0..max_b * num_heads * head_dim)
            .map(|i| (((i * 11 + 1) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let rel_proj_f32: Vec<f32> = (0..d_rel * rel_extent)
            .map(|i| (((i * 11 + 2) % 17) as f32 - 8.0) * 0.1)
            .collect();
        let rel_proj_bf16 = f32_to_bf16_bytes(&rel_proj_f32);
        let k_q8: Vec<i8> = (0..kv_cap * num_kv_heads * head_dim)
            .map(|i| (((i * 13 + 7) % 253) as i32 - 126) as i8)
            .collect();
        let v_q8: Vec<i8> = (0..kv_cap * num_kv_heads * head_dim)
            .map(|i| (((i * 5 + 11) % 253) as i32 - 126) as i8)
            .collect();
        let k_scales: Vec<u16> = (0..kv_cap * num_kv_heads)
            .map(|i| half::f16::from_f32(0.02 + ((i % 11) as f32) * 0.003).to_bits())
            .collect();
        let v_scales: Vec<u16> = (0..kv_cap * num_kv_heads)
            .map(|i| half::f16::from_f32(0.012 + ((i % 9) as f32) * 0.002).to_bits())
            .collect();

        let q_buf = ctx.alloc_from_slice(&q_host).unwrap();
        let r_buf = ctx.alloc_from_slice(&r_host).unwrap();
        let s_buf = ctx.alloc_from_slice(&sinks_host).unwrap();
        let g_buf = ctx.alloc_from_slice(&gate_host).unwrap();
        let rp_buf = ctx.alloc_from_slice(&rel_proj_bf16).unwrap();
        let kc_buf = ctx.alloc_from_slice(&k_q8).unwrap();
        let vc_buf = ctx.alloc_from_slice(&v_q8).unwrap();
        let ks_buf = ctx.alloc_from_slice(&k_scales).unwrap();
        let vs_buf = ctx.alloc_from_slice(&v_scales).unwrap();
        let dummy = ctx.alloc_buffer(64).unwrap();
        let split_out = ctx.alloc_buffer(8 * 256 * num_heads * head_dim * 4).unwrap();
        let split_lse = ctx.alloc_buffer(8 * 256 * num_heads * 8).unwrap();
        let out_got = ctx.alloc_buffer(max_b * num_heads * head_dim * 4).unwrap();

        for &past_len in &[350usize, 5000usize] {
            for &ntok in &[1usize, 8usize, 32usize] {
                let params = InklingAttnParams {
                    num_heads: num_heads as u32,
                    num_kv_heads: num_kv_heads as u32,
                    head_dim: head_dim as u32,
                    d_rel: d_rel as u32,
                    rel_extent: rel_extent as u32,
                    sliding_window: 1024,
                    is_swa: 0,
                    kv_capacity: kv_cap as u32,
                    past_len: past_len as u32,
                    num_tokens: ntok as u32,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                };
                disp.run_sync(|enc| {
                    disp.encode_inkling_gqa_attention_q8_gated(
                        enc, &q_buf, &r_buf, &s_buf, (&rp_buf, 0),
                        (&kc_buf, 0), (&ks_buf, 0), (&vc_buf, 0), (&vs_buf, 0),
                        &split_out, &split_lse, Some(&g_buf), &dummy, &out_got, params,
                    );
                });
                // Exact FP32 CPU ground truth on Q8_0 KV (check all tokens & all 24 heads!)
                let got = &out_got.as_slice::<f32>()[..ntok * num_heads * head_dim];
                let mut max_err = 0.0f32;
                let mut worst = (0usize, 0usize);
                for t in 0..ntok {
                    let q_pos = past_len + t;
                    for h in 0..num_heads {
                        let kvh = h / 3;
                        let qb = (t * num_heads + h) * head_dim;
                        let rb = (t * num_heads + h) * d_rel;
                        let sink = sinks_host[t * num_heads + h];
                        let mut rmax = 0.0f32;
                        let mut rsum = 1.0f32;
                        let mut acc = [0.0f32; 128];
                        for pos in 0..=q_pos {
                            let sc_idx = pos * num_kv_heads + kvh;
                            let ks = half::f16::from_bits(k_scales[sc_idx]).to_f32() * params.scale;
                            let vs = half::f16::from_bits(v_scales[sc_idx]).to_f32();
                            let kvb = sc_idx * head_dim;
                            let mut qk = 0.0f32;
                            for d in 0..head_dim {
                                qk += q_host[qb + d] * (k_q8[kvb + d] as f32);
                            }
                            qk *= ks;
                            let dist = q_pos - pos;
                            let mut rel_b = 0.0f32;
                            if dist < rel_extent {
                                for r in 0..d_rel {
                                    // rel_proj is BF16 stored in rel_proj_bf16
                                    let bidx = (r * rel_extent + dist) * 2;
                                    let bits = u16::from_le_bytes([rel_proj_bf16[bidx], rel_proj_bf16[bidx + 1]]);
                                    let rpv = f32::from_bits((bits as u32) << 16);
                                    rel_b += r_host[rb + r] * rpv;
                                }
                            }
                            let logit = qk + rel_b - sink;
                            let nm = rmax.max(logit);
                            let alpha = (rmax - nm).exp();
                            let w = (logit - nm).exp();
                            rsum = rsum * alpha + w;
                            let wv = w * vs;
                            for d in 0..head_dim {
                                acc[d] = acc[d] * alpha + wv * (v_q8[kvb + d] as f32);
                            }
                            rmax = nm;
                        }
                        for d in 0..head_dim {
                            let sig = 1.0f32 / (1.0f32 + (-gate_host[qb + d]).exp());
                            let exp_v = (acc[d] / rsum) * sig;
                            let err = (exp_v - got[qb + d]).abs();
                            if err > max_err {
                                max_err = err;
                                worst = (t, h);
                            }
                        }
                    }
                }
                println!("Q8_0 KERNEL PARITY vs CPU FP32 past_len={past_len} B={ntok}: max_err={max_err:.6} (worst t={}, h={})", worst.0, worst.1);
                let tol = if ntok > 8 { 2e-2 } else { 1e-4 };
                assert!(max_err < tol, "Q8_0 kernel mismatch at past_len={past_len} B={ntok}: {max_err} >= {tol}");
            }
        }
    }

    #[test]
    fn test_q8_0_quant_and_matmul_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let n = 48usize;
        let k = 256usize;
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let w_bf16 = f32_to_bf16_bytes(&w_f32);
        let x1: Vec<f32> = (0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
        let x8: Vec<f32> = (0..8 * k)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let dummy = vec![0.0f32; n];

        let w_bf16_buf = ctx.alloc_from_slice(&w_bf16).unwrap();
        let w_q8_buf = ctx.alloc_buffer(n * k).unwrap();
        let w_sc_buf = ctx.alloc_buffer(n * (k / 32) * 2).unwrap();
        let x1_buf = ctx.alloc_from_slice(&x1).unwrap();
        let x8_buf = ctx.alloc_from_slice(&x8).unwrap();
        let b_buf = ctx.alloc_from_slice(&dummy).unwrap();
        let y1_bf16 = ctx.alloc_buffer(n * 4).unwrap();
        let y1_q8 = ctx.alloc_buffer(n * 4).unwrap();
        let y8_bf16 = ctx.alloc_buffer(8 * n * 4).unwrap();
        let y8_q8 = ctx.alloc_buffer(8 * n * 4).unwrap();

        disp.run_sync(|enc| {
            disp.encode_quantize_bf16_to_q8_0(
                enc, (&w_bf16_buf, 0), (&w_q8_buf, 0), (&w_sc_buf, 0),
                QuantQ8Params { n: n as u32, k: k as u32 },
            );
            disp.encode_matmul_bf16(
                enc, (&x1_buf, 0), (&w_bf16_buf, 0), (&b_buf, 0), (&y1_bf16, 0),
                MatmulParams { m: 1, n: n as u32, k: k as u32, has_bias: 0, softcap: 0.0 },
            );
            disp.encode_matmul_q8_0(
                enc, (&x1_buf, 0), (&w_q8_buf, 0), (&w_sc_buf, 0), (&b_buf, 0), (&y1_q8, 0),
                MatmulParams { m: 1, n: n as u32, k: k as u32, has_bias: 0, softcap: 0.0 },
            );
            disp.encode_matmul_bf16(
                enc, (&x8_buf, 0), (&w_bf16_buf, 0), (&b_buf, 0), (&y8_bf16, 0),
                MatmulParams { m: 8, n: n as u32, k: k as u32, has_bias: 0, softcap: 0.0 },
            );
            disp.encode_matmul_q8_0(
                enc, (&x8_buf, 0), (&w_q8_buf, 0), (&w_sc_buf, 0), (&b_buf, 0), (&y8_q8, 0),
                MatmulParams { m: 8, n: n as u32, k: k as u32, has_bias: 0, softcap: 0.0 },
            );
        });

        let err1 = y1_bf16.as_slice::<f32>().iter().zip(y1_q8.as_slice::<f32>())
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let err8 = y8_bf16.as_slice::<f32>().iter().zip(y8_q8.as_slice::<f32>())
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err1 < 0.05 && err8 < 0.05, "Q8_0 matmul err1={err1}, err8={err8}");
        println!("Q8_0 quant + matmul parity: B=1 max_err={err1:.4}, B=8 max_err={err8:.4}");
    }

    #[test]
    #[ignore]
    fn bench_prefill_128_breakdown_on_m2_max() {
        use std::time::Instant;
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        let m = 128usize;
        let h = 2304usize;
        let q_dim = 3072usize;
        let inter = 1152usize;
        let n_experts = 128usize;
        let top_k = 8usize;

        let x = ctx.alloc_buffer(m * h * 4).unwrap();
        let w_bf16 = ctx.alloc_buffer(q_dim * h * 2).unwrap();
        let bias = ctx.alloc_buffer(q_dim * 4).unwrap();
        let y_q = ctx.alloc_buffer(m * q_dim * 4).unwrap();

        // Warmup & time 48 x 4 BF16 Attention matmuls (equivalent to 2.58 GB of BF16 weights)
        let t0 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..192 {
                disp.encode_matmul_bf16(
                    enc, (&x, 0), (&w_bf16, 0), (&bias, 0), (&y_q, 0),
                    MatmulParams { m: m as u32, n: q_dim as u32, k: h as u32, has_bias: 0, softcap: 0.0 },
                );
            }
        });
        let bf16_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Time 40 x NVFP4 grouped MoE (realistic 128 tokens -> ~180 tiles across 128 experts)
        let mut ids = Vec::with_capacity(m * top_k);
        let mut wts = vec![1.0f32; m * top_k];
        for t in 0..m {
            for s in 0..top_k {
                ids.push(((t * 7 + s * 13) % n_experts) as u32);
            }
        }
        wts[0] = 1.0;
        let ids_buf = ctx.alloc_from_slice(&ids).unwrap();
        let wts_buf = ctx.alloc_from_slice(&wts).unwrap();
        let sorted_tok = ctx.alloc_buffer(m * top_k * 4).unwrap();
        let sorted_slot = ctx.alloc_buffer(m * top_k * 4).unwrap();
        let max_tiles = (m * top_k).min(n_experts + (m * top_k) / 8);
        let tile_meta = ctx.alloc_buffer(max_tiles * 16).unwrap();
        let num_tiles = ctx.alloc_buffer(4).unwrap();
        let w13_p = ctx.alloc_buffer(n_experts * 2 * inter * (h / 2)).unwrap();
        let w13_s = ctx.alloc_buffer(n_experts * 2 * inter * (h / 16)).unwrap();
        let w13_a = ctx.alloc_from_slice(&vec![1.0f32; n_experts]).unwrap();
        let w13_d = ctx.alloc_from_slice(&[448.0f32]).unwrap();
        let w2_p = ctx.alloc_buffer(n_experts * h * (inter / 2)).unwrap();
        let w2_s = ctx.alloc_buffer(n_experts * h * (inter / 16)).unwrap();
        let moe_inter = ctx.alloc_buffer(m * top_k * inter * 4).unwrap();
        let w2_slots = ctx.alloc_buffer(m * top_k * h * 4).unwrap();
        let moe_out = ctx.alloc_buffer(m * h * 4).unwrap();

        let router_p = RouterParams { hidden_size: h as u32, n_experts: n_experts as u32, top_k: top_k as u32, num_tokens: m as u32, route_scale: 8.0 };
        let moe_p = Nvfp4MoeParams { hidden_size: h as u32, inter_size: inter as u32, top_k: top_k as u32, num_tokens: m as u32, situ_beta: 4.0, situ_lin_beta: 25.0 };

        let t1 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..40 {
                disp.encode_moe_build_expert_tiles(enc, &ids_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles, router_p);
                disp.encode_nvfp4_moe_w13_situ_grouped(
                    enc, &x, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                    (&w13_p, 0), (&w13_s, 0), (&w13_a, 0), (&w13_d, 0), &moe_inter, max_tiles, moe_p,
                );
            }
        });
        let nvfp4_w13_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..40 {
                disp.encode_nvfp4_moe_w2_grouped(
                    enc, &moe_inter, &wts_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                    (&w2_p, 0), (&w2_s, 0), (&w13_a, 0), (&w13_d, 0), &w2_slots, max_tiles, moe_p,
                );
                disp.encode_moe_w2_sum_slots(enc, &w2_slots, &moe_out, moe_p);
            }
        });
        let nvfp4_w2_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // Time 4 x MXFP8 grouped MoE
        let mxfp8_w13_p = ctx.alloc_buffer(n_experts * 2 * inter * h).unwrap();
        let mxfp8_w13_s = ctx.alloc_buffer(n_experts * 2 * inter * (h / 32)).unwrap();
        let mxfp8_w2_p = ctx.alloc_buffer(n_experts * h * inter).unwrap();
        let mxfp8_w2_s = ctx.alloc_buffer(n_experts * h * (inter / 32)).unwrap();
        let t3 = Instant::now();
        disp.run_sync(|enc| {
            for _ in 0..4 {
                disp.encode_mxfp8_moe_w13_situ_grouped(
                    enc, &x, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                    (&mxfp8_w13_p, 0), (&mxfp8_w13_s, 0), &moe_inter, max_tiles, moe_p,
                );
                disp.encode_mxfp8_moe_w2_grouped(
                    enc, &moe_inter, &wts_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                    (&mxfp8_w2_p, 0), (&mxfp8_w2_s, 0), &w2_slots, max_tiles, moe_p,
                );
            }
        });
        let mxfp8_ms = t3.elapsed().as_secs_f64() * 1000.0;

        println!("=== M2 MAX 128-TOKEN PREFILL KERNEL BREAKDOWN ===");
        println!("  192x BF16 batch16 matmul (2.71 GB): {bf16_ms:7.1} ms");
        println!("   40x NVFP4 grouped w13  (tiles={:3}): {nvfp4_w13_ms:7.1} ms", num_tiles.as_slice::<u32>()[0]);
        println!("   40x NVFP4 grouped w2             : {nvfp4_w2_ms:7.1} ms");
        println!("    4x MXFP8 grouped w13+w2         : {mxfp8_ms:7.1} ms");
        println!("  SUM                               : {:7.1} ms ({:.1} tok/s)",
            bf16_ms + nvfp4_w13_ms + nvfp4_w2_ms + mxfp8_ms,
            128_000.0 / (bf16_ms + nvfp4_w13_ms + nvfp4_w2_ms + mxfp8_ms));
    }

    #[test]
    fn test_verify_mma8_kernels_parity_on_m2_max() {
        let ctx = MetalContext::new().unwrap();
        let disp = KernelDispatcher::new(&ctx);

        // 1. Test matmul_q4_0_mma8_n16_f32 (m=5, n=64, k=256) vs B=1 matmul_q4_0_f32
        let m = 5usize;
        let n = 64usize;
        let k = 256usize;
        let x_vec: Vec<f32> = (0..m * k).map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.03).collect();
        let w_bf16_f32: Vec<f32> = (0..n * k).map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.02).collect();
        let w_bf16 = ctx.alloc_from_slice(&f32_to_bf16_bytes(&w_bf16_f32)).unwrap();
        let w_q4 = ctx.alloc_buffer(n * (k / 2)).unwrap();
        let w_sc = ctx.alloc_buffer(n * (k / 32) * 2).unwrap();
        let x_buf = ctx.alloc_from_slice(&x_vec).unwrap();
        let bias = ctx.alloc_buffer(n * 4).unwrap();
        let y_mma = ctx.alloc_buffer(m * n * 4).unwrap();
        let y_ref = ctx.alloc_buffer(m * n * 4).unwrap();
        disp.run_sync(|enc| {
            disp.encode_quantize_bf16_to_q4_0(enc, (&w_bf16, 0), (&w_q4, 0), (&w_sc, 0), QuantQ8Params { n: n as u32, k: k as u32 });
            KernelDispatcher::barrier(enc);
            disp.encode_matmul_q4_0(enc, (&x_buf, 0), (&w_q4, 0), (&w_sc, 0), (&bias, 0), (&y_mma, 0),
                MatmulParams { m: m as u32, n: n as u32, k: k as u32, has_bias: 0, softcap: 0.0 });
            for r in 0..m {
                disp.encode_matmul_q4_0(enc, (&x_buf, r * k * 4), (&w_q4, 0), (&w_sc, 0), (&bias, 0), (&y_ref, r * n * 4),
                    MatmulParams { m: 1, n: n as u32, k: k as u32, has_bias: 0, softcap: 0.0 });
            }
        });
        let q4_err = y_mma.as_slice::<f32>().iter().zip(y_ref.as_slice::<f32>())
            .map(|(a, b)| if a.is_nan() { 9999.0 } else { (a - b).abs() })
            .fold(0.0f32, f32::max);
        println!("Q4_0 MMA8 max_err = {q4_err:.6}");

        // 2. Test nvfp4_moe_w13_situ_mma8 & nvfp4_moe_w2_mma8 vs B=1 nvfp4_moe_w13_situ / w2_reduce
        let h = 256usize;
        let inter = 128usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let x_moe: Vec<f32> = (0..m * h).map(|i| ((i * 13 % 71) as f32 - 35.0) * 0.04).collect();
        let ids: Vec<u32> = (0..m * top_k).map(|i| (i % n_exp) as u32).collect();
        let wts: Vec<f32> = vec![0.5; m * top_k];
        let w13_p_vec: Vec<u8> = (0..n_exp * 2 * inter * (h / 2)).map(|i| ((i * 37) % 256) as u8).collect();
        let w13_s_vec: Vec<u8> = vec![0x38u8; n_exp * 2 * inter * (h / 16)]; // 1.0 in FP8 E4M3FN
        let w2_p_vec: Vec<u8> = (0..n_exp * h * (inter / 2)).map(|i| ((i * 53) % 256) as u8).collect();
        let w2_s_vec: Vec<u8> = vec![0x38u8; n_exp * h * (inter / 16)];
        let amax_vec = vec![2.0f32; n_exp];
        let denom_vec = vec![448.0f32];

        let xm_buf = ctx.alloc_from_slice(&x_moe).unwrap();
        let ids_buf = ctx.alloc_from_slice(&ids).unwrap();
        let wts_buf = ctx.alloc_from_slice(&wts).unwrap();
        let w13_p = ctx.alloc_from_slice(&w13_p_vec).unwrap();
        let w13_s = ctx.alloc_from_slice(&w13_s_vec).unwrap();
        let w2_p = ctx.alloc_from_slice(&w2_p_vec).unwrap();
        let w2_s = ctx.alloc_from_slice(&w2_s_vec).unwrap();
        let amax = ctx.alloc_from_slice(&amax_vec).unwrap();
        let denom = ctx.alloc_from_slice(&denom_vec).unwrap();
        let sorted_tok = ctx.alloc_buffer(m * top_k * 4).unwrap();
        let sorted_slot = ctx.alloc_buffer(m * top_k * 4).unwrap();
        let tile_meta = ctx.alloc_buffer(16 * 16).unwrap();
        let num_tiles = ctx.alloc_buffer(4).unwrap();
        let inter_mma = ctx.alloc_buffer(m * top_k * inter * 4).unwrap();
        let inter_ref = ctx.alloc_buffer(m * top_k * inter * 4).unwrap();
        let slots_mma = ctx.alloc_buffer(m * top_k * h * 4).unwrap();
        let out_mma = ctx.alloc_buffer(m * h * 4).unwrap();
        let out_ref = ctx.alloc_buffer(m * h * 4).unwrap();

        let rp = RouterParams { hidden_size: h as u32, n_experts: n_exp as u32, top_k: top_k as u32, num_tokens: m as u32, route_scale: 1.0 };
        let mp = Nvfp4MoeParams { hidden_size: h as u32, inter_size: inter as u32, top_k: top_k as u32, num_tokens: m as u32, situ_beta: 4.0, situ_lin_beta: 25.0 };

        disp.run_sync(|enc| {
            disp.encode_moe_build_expert_tiles(enc, &ids_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles, rp);
            KernelDispatcher::barrier(enc);
            disp.encode_nvfp4_moe_w13_situ_dedup(enc, &xm_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                (&w13_p, 0), (&w13_s, 0), (&amax, 0), (&denom, 0), &inter_mma, 16, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_nvfp4_moe_w2_dedup(enc, &inter_mma, &wts_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                (&w2_p, 0), (&w2_s, 0), (&amax, 0), (&denom, 0), &slots_mma, 16, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_moe_w2_sum_slots(enc, &slots_mma, &out_mma, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_nvfp4_moe_w13_situ(enc, &xm_buf, &ids_buf, (&w13_p, 0), (&w13_s, 0), (&amax, 0), (&denom, 0), &inter_ref, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_nvfp4_moe_w2_reduce(enc, &inter_ref, &ids_buf, &wts_buf, (&w2_p, 0), (&w2_s, 0), (&amax, 0), (&denom, 0), &out_ref, mp);
        });
        let w13_err = inter_mma.as_slice::<f32>().iter().zip(inter_ref.as_slice::<f32>())
            .map(|(a, b)| if a.is_nan() { 9999.0 } else { (a - b).abs() }).fold(0.0f32, f32::max);
        let w2_err = out_mma.as_slice::<f32>().iter().zip(out_ref.as_slice::<f32>())
            .map(|(a, b)| if a.is_nan() { 9999.0 } else { (a - b).abs() }).fold(0.0f32, f32::max);
        println!("NVFP4 MMA8 w13 max_err = {w13_err:.6}, w2 max_err = {w2_err:.6}");

        // 3. Test mxfp8_moe_w13_situ_mma8 & mxfp8_moe_w2_mma8
        let mx13_p = ctx.alloc_from_slice(&vec![0x38u8; n_exp * 2 * inter * h]).unwrap();
        let mx13_s = ctx.alloc_from_slice(&vec![125u8; n_exp * 2 * inter * (h / 32)]).unwrap();
        let mx2_p = ctx.alloc_from_slice(&vec![0x38u8; n_exp * h * inter]).unwrap();
        let mx2_s = ctx.alloc_from_slice(&vec![125u8; n_exp * h * (inter / 32)]).unwrap();
        disp.run_sync(|enc| {
            disp.encode_mxfp8_moe_w13_situ_dedup(enc, &xm_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                (&mx13_p, 0), (&mx13_s, 0), &inter_mma, 16, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_mxfp8_moe_w2_dedup(enc, &inter_mma, &wts_buf, &sorted_tok, &sorted_slot, &tile_meta, &num_tiles,
                (&mx2_p, 0), (&mx2_s, 0), &slots_mma, 16, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_moe_w2_sum_slots(enc, &slots_mma, &out_mma, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_mxfp8_moe_w13_situ(enc, &xm_buf, &ids_buf, (&mx13_p, 0), (&mx13_s, 0), &inter_ref, mp);
            KernelDispatcher::barrier(enc);
            disp.encode_mxfp8_moe_w2_reduce(enc, &inter_ref, &ids_buf, &wts_buf, (&mx2_p, 0), (&mx2_s, 0), &out_ref, mp);
        });
        let mx13_err = inter_mma.as_slice::<f32>().iter().zip(inter_ref.as_slice::<f32>())
            .map(|(a, b)| if a.is_nan() { 9999.0 } else { (a - b).abs() }).fold(0.0f32, f32::max);
        let mx2_err = out_mma.as_slice::<f32>().iter().zip(out_ref.as_slice::<f32>())
            .map(|(a, b)| if a.is_nan() { 9999.0 } else { (a - b).abs() }).fold(0.0f32, f32::max);
        println!("MXFP8 MMA8 w13 max_err = {mx13_err:.6}, w2 max_err = {mx2_err:.6}");

        assert!(q4_err < 0.05, "q4_err={q4_err}");
        assert!(w13_err < 0.05, "w13_err={w13_err}");
        assert!(w2_err < 0.05, "w2_err={w2_err}");
        assert!(mx13_err < 0.05, "mx13_err={mx13_err}");
        assert!(mx2_err < 0.05, "mx2_err={mx2_err}");
    }
}
