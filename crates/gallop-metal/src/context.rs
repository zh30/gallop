use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLCompileOptions, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions,
};
use std::collections::HashMap;
use std::ptr::NonNull;
use thiserror::Error;

const INKLING2_MSL_SOURCE: &str = include_str!("../shaders/inkling2_kernels.metal");
const QWEN4_MSL_SOURCE: &str = include_str!("../shaders/qwen4_kernels.metal");
const GLIMMER_MSL_SOURCE: &str = include_str!("../shaders/glimmer_kernels.metal");

#[derive(Debug, Error)]
pub enum MetalError {
    #[error("no Metal GPU device available on this Mac")]
    NoDevice,
    #[error("failed to create Metal command queue")]
    CommandQueueFailed,
    #[error("failed to compile MSL shader library: {0}")]
    ShaderCompile(String),
    #[error("shader function not found: {0}")]
    MissingFunction(String),
    #[error("failed to create compute pipeline for {0}: {1}")]
    PipelineCreation(String, String),
    #[error("failed to allocate Metal buffer of {0} bytes")]
    BufferAlloc(usize),
    #[error("Metal command buffer failed: {0}")]
    CommandBufferFailed(String),
}

/// Owned Metal buffer in Apple Silicon Unified Memory (`MTLResourceStorageModeShared`).
pub struct MetalBuffer {
    pub raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len: usize,
}

// Safety: Apple Silicon shared MTLBuffers are thread-safe to transfer when synchronized via command buffers.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn contents_ptr(&self) -> *mut u8 {
        self.raw.contents().as_ptr() as *mut u8
    }

    pub fn as_slice<T: bytemuck::Pod>(&self) -> &[T] {
        let count = self.len / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(self.contents_ptr() as *const T, count) }
    }

    pub fn as_mut_slice<T: bytemuck::Pod>(&mut self) -> &mut [T] {
        let count = self.len / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(self.contents_ptr() as *mut T, count) }
    }

    /// Zeroize unified memory contents securely (used for private project session purge).
    pub fn zeroize(&mut self) {
        let ptr = self.contents_ptr();
        unsafe {
            std::ptr::write_bytes(ptr, 0, self.len);
        }
    }
}

/// Core Metal runtime owning the M2 Max device, command queue, compiled shader pipelines,
/// and optional `MTLResidencySet` for zero-overhead resource pinning.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub pipelines: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub residency_set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    pub device_name: String,
    pub recommended_max_working_set_bytes: u64,
}

unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    pub fn new() -> Result<Self, MetalError> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let device_name = device.name().to_string();
        let recommended_max_working_set_bytes = device.recommendedMaxWorkingSetSize();

        let queue = device
            .newCommandQueue()
            .ok_or(MetalError::CommandQueueFailed)?;

        let src = NSString::from_str(INKLING2_MSL_SOURCE);
        let opts = MTLCompileOptions::new();
        let library = device
            .newLibraryWithSource_options_error(&src, Some(&opts))
            .map_err(|e| MetalError::ShaderCompile(e.localizedDescription().to_string()))?;

        let kernel_names = [
            "embed_rms_norm_bf16",
            "rms_norm_f32",
            "l2_clip_scale_f32",
            "fused_attn_res_mix",
            "fused_norm_attn_res_mix",
            "loop_ctrl_dual_inv_rms",
            "loop_ctrl_down_bf16",
            "loop_ctrl_down_batch_bf16",
            "loop_ctrl_expand_blend",
            "loop_ctrl_expand_blend_batch",
            "sconv_causal_k4",
            "sconv_causal_k4_batch",
            "sconv_update_state",
            "matmul_bf16_f32",
            "matmul_bf16_batch8_f32",
            "quantize_bf16_to_q8_0",
            "matmul_q8_0_f32",
            "matmul_q8_0_2row_f32",
            "matmul_q8_0_small_batch_f32",
            "matmul_q8_0_mma8_n16_f32",
            "matmul_q8_0_mma8_f32",
            "matmul_q8_0_batch_f32",
            "quantize_bf16_to_q4_0",
            "matmul_q4_0_f32",
            "matmul_q4_0_small_batch_f32",
            "matmul_q4_0_mma8_n16_f32",
            "matmul_q4_0_mma8_f32",
            "matmul_q4_0_batch_f32",
            "sigmoid_mul_inplace",
            "add_inplace_f32",
            "copy_f32",
            "moe_router_scores_bf16",
            "moe_router_scores_batch_bf16",
            "moe_router_select_topk8",
            "nvfp4_moe_w13_situ",
            "nvfp4_moe_w2_reduce",
            "mxfp8_moe_w13_situ",
            "mxfp8_moe_w2_reduce",
            "moe_build_expert_tiles",
            "nvfp4_moe_w13_situ_dedup",
            "nvfp4_moe_w2_dedup",
            "mxfp8_moe_w13_situ_dedup",
            "mxfp8_moe_w2_dedup",
            "nvfp4_moe_w13_situ_mma8",
            "nvfp4_moe_w2_mma8",
            "mxfp8_moe_w13_situ_mma8",
            "mxfp8_moe_w2_mma8",
            "nvfp4_moe_w13_situ_grouped",
            "nvfp4_moe_w13_situ_grouped_bm64",
            "nvfp4_moe_w2_grouped",
            "nvfp4_moe_w2_grouped_bm64",
            "mxfp8_moe_w13_situ_grouped",
            "mxfp8_moe_w13_situ_grouped_bm64",
            "mxfp8_moe_w2_grouped",
            "mxfp8_moe_w2_grouped_bm64",
            "moe_w2_sum_slots",
            "moe_w2_sum_slots_fp16",
            "kv_cache_store_fp16",
            "kv_clip_norm_store_fp16",
            "kv_clip_norm_store_q8",
            "inkling_gqa_attention_fp16",
            "inkling_gqa_attention_q8",
            "inkling_gqa_flash_decode_splitk_fp16",
            "inkling_gqa_flash_decode_splitk_q8",
            "inkling_gqa_flash_decode_splitk_batch_fp16",
            "inkling_gqa_flash_decode_splitk_batch_q8",
            "inkling_gqa_flash_decode_reduce_fp16",
            "inkling_gqa_flash_decode_reduce_gated_fp16",
            "inkling_gqa_flash_prefill_fp16",
            "inkling_gqa_flash_prefill_gated_fp16",
            "inkling_gqa3_flash_prefill_fp16",
            "inkling_gqa3_flash_prefill_gated_fp16",
            "inkling_gqa3_flash_prefill_gated_q8",
            "inkling_gqa_flash_prefill_q8",
            "dspark_apply_rope_f32",
            "dspark_rnn_cell_step",
            "dspark_mix_rmsnorm",
            "dspark_embed_block",
            "dspark_add_rmsnorm",
            "dspark_ctx_kv_norm_rope_store_fp16",
            "dspark_block_qk_norm_rope",
            "dspark_block_attn_fp16_splitk",
            "dspark_block_attn_reduce",
            "dspark_silu_mul",
            "dspark_markov_context",
            "dspark_markov_rnn_step",
            "dspark_fold_lm_head_to_q8",
            "dspark_markov_fold_logits_q8_0",
            "dspark_argmax_finalize",
        ];

        let mut pipelines = HashMap::with_capacity(kernel_names.len());
        for name in kernel_names {
            let fn_name = NSString::from_str(name);
            let func = library
                .newFunctionWithName(&fn_name)
                .ok_or_else(|| MetalError::MissingFunction(name.to_string()))?;
            let pso = device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| {
                    MetalError::PipelineCreation(
                        name.to_string(),
                        e.localizedDescription().to_string(),
                    )
                })?;
            pipelines.insert(name.to_string(), pso);
        }

        // Compile separate Qwen4-35B-A3B Metal 4 shader library (zero intrusion on Inkling-2)
        let qwen4_src = NSString::from_str(QWEN4_MSL_SOURCE);
        let qwen4_opts = MTLCompileOptions::new();
        let qwen4_library = device
            .newLibraryWithSource_options_error(&qwen4_src, Some(&qwen4_opts))
            .map_err(|e| MetalError::ShaderCompile(format!("qwen4: {}", e.localizedDescription())))?;

        let qwen4_kernel_names = [
            "qwen4_embed_mlx_affine_hc",
            "qwen4_matmul_mlx_q4_f32",
            "qwen4_matmul_mlx_q4_u4_2row_f32",
            "qwen4_matmul_mlx_q4_u4_2row_32lane_f32",
            "qwen4_matmul_mlx_q4_fused4_f32",
            "qwen4_matmul_mlx_q4_mma32x64_f32",
            "qwen4_matmul_mlx_q4_mma64x64_f32",
            "qwen4_matmul_mlx_q4_mma32x64_fused4",
            "qwen4_matmul_mlx_q8_f32",
            "qwen4_matmul_bf16_f32",
            "qwen4_matmul_bf16_mma32x64_f32",
            "qwen4_group_rms_norm_f32",
            "qwen4_hc_activate_down",
            "qwen4_hc_mix_streams",
            "qwen4_hc_inject_residual",
            "qwen4_hc_inject_and_group_rms_norm",
            "qwen4_hc_down_act_q4",
            "qwen4_hc_up_mix_q4",
            "qwen4_hc_down_act_mma32x64_q4",
            "qwen4_hc_up_mix_mma32x64_q4",
            "qwen4_ple_gate_f32",
            "qwen4_dilated_conv1d_silu_f32",
            "qwen4_dilated_conv1d_silu_f32_vec4",
            "qwen4_update_conv_state_inplace",
            "qwen4_deltanet_conv1d_step_f32",
            "qwen4_deltanet_recurrence_f32",
            "qwen4_deltanet_recurrence_decode_f32",
            "qwen4_deltanet_recurrence_small_batch_f32",
            "qwen4_deltanet_chunk_wy_prep",
            "qwen4_deltanet_chunk_wy_scan",
            "qwen4_deltanet_rmsnorm_gated_f32",
            "qwen4_shared_gate_up_silu_mma64x32_q4",
            "qwen4_group_rms_norm_f16",
            "qwen4_hc_inject_and_group_rms_norm_f16",
            "qwen4_moe_build_expert_tiles_bm64",
            "qwen4_switch_moe_gate_up_silu_grouped_bm64_q4",
            "qwen4_switch_moe_down_grouped_bm64_q4",
            "qwen4_qsa_prep_q_gate",
            "qwen4_qsa_prep_kv_store",
            "qwen4_qsa_indexer_prep",
            "qwen4_qsa_prep_all_decode",
            "qwen4_qsa_indexer_compress_blocks",
            "qwen4_qsa_indexer_score_blocks",
            "qwen4_qsa_indexer_score_blocks_mma",
            "qwen4_qsa_select_topk_blocks",
            "qwen4_qsa_attention_dense",
            "qwen4_qsa_attention_dense_splitk_gqa4",
            "qwen4_qsa_attention_dense_gqa8_mma",
            "qwen4_qsa_attention_sparse",
            "qwen4_qsa_attention_sparse_gqa8_mma",
            "qwen4_qsa_attention_sparse_splitk",
            "qwen4_qsa_splitk_reduce",
            "qwen4_moe_topk_softmax",
            "qwen4_switch_moe_gate_up_silu_q4",
            "qwen4_switch_moe_down_accum_q4",
            "qwen4_switch_and_shared_gate_up_silu_q4",
            "qwen4_switch_and_shared_gate_up_silu_from_router_q4",
            "qwen4_switch_and_shared_down_accum_q4",
            "qwen4_argmax_stage1_f32",
            "qwen4_argmax_stage2_f32",
            "qwen4_matmul_mlx_q4_u4_batch_f32",
            "qwen4_matmul_mlx_q4_fused4_batch_f32",
            "qwen4_matmul_bf16_batch_f32",
            "qwen4_hc_down_act_batch_q4",
            "qwen4_hc_up_mix_batch_q4",
            "qwen4_deltanet_state_replay_f32",
            "qwen4_argmax_stage1_batch_f32",
            "qwen4_argmax_stage2_batch_f32",
            "qwen4_copy_f32_vec4",
            "qwen4_qsa_attention_dense_small_batch",
            "qwen4_switch_moe_dedup_gate_up_silu_q4",
            "qwen4_switch_moe_dedup_down_q4",
            "qwen4_shared_gate_up_silu_batch_q4",
            "qwen4_moe_reduce_partials_f32_and_shared",
            "qwen4_shared_gate_up_silu_q4",
            "qwen4_shared_down_gated_add_q4",
            "qwen4_silu_mul_f32",
            "qwen4_add_sigmoid_gated_f32",
            "qwen4_moe_build_expert_tiles",
            "qwen4_switch_moe_gate_up_silu_grouped_q4",
            "qwen4_switch_moe_down_grouped_q4",
            "qwen4_moe_reduce_partials_and_shared_f32",
            "qwen4_mtp_add_embed_broadcast_f32",
        ];

        for name in qwen4_kernel_names {
            let fn_name = NSString::from_str(name);
            let func = qwen4_library
                .newFunctionWithName(&fn_name)
                .ok_or_else(|| MetalError::MissingFunction(name.to_string()))?;
            let pso = device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| {
                    MetalError::PipelineCreation(
                        name.to_string(),
                        e.localizedDescription().to_string(),
                    )
                })?;
            pipelines.insert(name.to_string(), pso);
        }

        let glimmer_src = NSString::from_str(GLIMMER_MSL_SOURCE);
        let glimmer_opts = MTLCompileOptions::new();
        let glimmer_library = device
            .newLibraryWithSource_options_error(&glimmer_src, Some(&glimmer_opts))
            .map_err(|e| {
                MetalError::ShaderCompile(format!("glimmer: {}", e.localizedDescription()))
            })?;
        let glimmer_kernel_names = [
            "glimmer_embed_frac_q4_f32",
            "glimmer_rmsnorm_quant_f32",
            "glimmer_post_norm_add_pre_norm_quant_f32",
            "glimmer_post_norm_add_f32",
            "glimmer_dynamic_quant_int8_f32",
            "glimmer_matmul_frac_q4_qmv_fast_f32",
            "glimmer_matmul_frac_q4_fused4_qmv_fast_f32",
            "glimmer_matmul_frac_q4_fused2_silu_qmv_fast_f32",
            "glimmer_matmul_frac_q4_mma8x32_a8_f32",
            "glimmer_matmul_frac_q4_mma8x32_fused4_a8_f32",
            "glimmer_matmul_frac_q4_mma8x16_fused2_silu_a8_f32",
            "glimmer_matmul_frac_q4_u4_2row_f32",
            "glimmer_matmul_frac_q4_fused4_f32",
            "glimmer_matmul_frac_q4_fused2_silu_f32",
            "glimmer_matmul_frac_q4_mma16x32_f32",
            "glimmer_matmul_frac_q4_mma16x32_a8_f32",
            "glimmer_matmul_frac_q4_mma16x16_fused2_silu_f32",
            "glimmer_matmul_frac_q4_mma16x32_fused4_f32",
            "glimmer_matmul_frac_q4_mma32x64_f32",
            "glimmer_matmul_frac_q4_mma64x64_f32",
            "glimmer_qk_norm_rope_kv_write_f16",
            "glimmer_gqa_decode_splitk_f16",
            "glimmer_gqa_decode_reduce_f32",
            "glimmer_gqa_prefill_f16",
            "glimmer_sigmoid_gate_mul_quant_f32",
            "glimmer_silu_mul_quant_f32",
            "glimmer_logit_softcapping_f32",
            "glimmer_argmax_pass1_f32",
            "glimmer_argmax_pass2_f32",
            "glimmer_bf16_matmul_mma32x64_f32",
            "glimmer_bf16_matmul_mma16x64_f32",
            "glimmer_dflash2_grouped_conv_f32",
            "glimmer_dflash2_qk_norm_rope_f32",
            "glimmer_dflash2_attn_f16",
            "glimmer_topk16_pass1_f32",
            "glimmer_topk16_pass2_f32",
            "glimmer_gqa_flash_prefill_f16",
            "glimmer_gqa_flash_verify_splitk_f16",
            "glimmer_gqa_flash_verify_reduce_f32",
            "glimmer_dflash2_flash_attn_f16",
            "glimmer_verify_softmax_stats_pass1_f32",
            "glimmer_verify_softmax_stats_pass2_f32",
            "glimmer_verify_sample_residual_pass1_f32",
            "glimmer_verify_sample_residual_pass2_f32",
        ];
        for name in glimmer_kernel_names {
            let fn_name = NSString::from_str(name);
            let func = glimmer_library
                .newFunctionWithName(&fn_name)
                .ok_or_else(|| MetalError::MissingFunction(name.to_string()))?;
            let pso = device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| {
                    MetalError::PipelineCreation(
                        name.to_string(),
                        e.localizedDescription().to_string(),
                    )
                })?;
            pipelines.insert(name.to_string(), pso);
        }

        // Initialize Metal ResidencySet for zero per-dispatch resource residency overhead
        let residency_set = {
            let desc = MTLResidencySetDescriptor::new();
            unsafe {
                desc.setInitialCapacity(64);
            }
            device.newResidencySetWithDescriptor_error(&desc).ok()
        };

        Ok(Self {
            device,
            queue,
            library,
            pipelines,
            residency_set,
            device_name,
            recommended_max_working_set_bytes,
        })
    }

    pub fn pipeline(&self, name: &str) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipelines
            .get(name)
            .unwrap_or_else(|| panic!("missing precompiled Metal pipeline: {name}"))
    }

    /// Allocate a shared UMA buffer initialized to zero.
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<MetalBuffer, MetalError> {
        let len = byte_len.max(16);
        let buf = self
            .device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAlloc(len))?;
        let mut mb = MetalBuffer { raw: buf, len };
        mb.zeroize();
        Ok(mb)
    }

    /// Allocate a shared UMA buffer populated from a typed Pod slice.
    pub fn alloc_from_slice<T: bytemuck::Pod>(&self, data: &[T]) -> Result<MetalBuffer, MetalError> {
        let bytes = bytemuck::cast_slice(data);
        let len = bytes.len().max(16);
        let buf = self.alloc_buffer(len)?;
        if !bytes.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.contents_ptr(), bytes.len());
            }
        }
        Ok(buf)
    }

    /// Wrap a page-aligned memory-mapped safetensors file with ZERO COPY on Apple Silicon UMA!
    ///
    /// # Safety
    /// Caller must ensure `ptr` remains valid and mapped for the entire lifetime of the returned `MetalBuffer`,
    /// and `ptr` is page-aligned (16 KiB on Apple Silicon; guaranteed by `mmap`).
    pub unsafe fn wrap_mmap_no_copy(
        &self,
        ptr: *const u8,
        byte_len: usize,
    ) -> Result<MetalBuffer, MetalError> {
        let page_size = 16384usize;
        let aligned_len = (byte_len + page_size - 1) & !(page_size - 1);
        let nn = NonNull::new(ptr as *mut std::ffi::c_void)
            .ok_or(MetalError::BufferAlloc(aligned_len))?;
        let raw = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                aligned_len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or(MetalError::BufferAlloc(aligned_len))?;

        Ok(MetalBuffer {
            raw,
            len: aligned_len,
        })
    }

    pub fn new_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        self.queue
            .commandBuffer()
            .expect("Metal command buffer allocation failed")
    }
}
