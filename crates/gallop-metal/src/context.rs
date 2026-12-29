use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBuffer, MTLCommandBuffer, MTLCommandQueue,
    MTLCompileOptions, MTLComputePipelineDescriptor, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDataType, MTLDevice, MTLFunctionConstantValues,
    MTLGPUFamily, MTLLibrary, MTLPipelineOption, MTLResidencySet, MTLResidencySetDescriptor,
    MTLResourceOptions,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::time::Instant;
use thiserror::Error;

const COMMON_MSL_SOURCE: &str = include_str!("../shaders/common.metal");
const INKLING2_MSL_SOURCE: &str = include_str!("../shaders/inkling2_kernels.metal");
const QWEN4_MSL_SOURCE: &str = include_str!("../shaders/qwen4_kernels.metal");
const GLIMMER_MSL_SOURCE: &str = include_str!("../shaders/glimmer_kernels.metal");

const COMMON_KERNELS: &[&str] = &["gallop_apply_vocab_bitmask_f32"];

const INKLING2_KERNELS: &[&str] = &[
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
    "inkling_sample_logits_pass1_f32",
    "inkling_sample_logits_pass2_f32",
];

const QWEN4_KERNELS: &[&str] = &[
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
    "qwen4_embed_mlx_affine_hc_from_gpu_tok",
    "qwen4_sample_logits_pass1_f32",
    "qwen4_sample_logits_pass2_f32",
];

const GLIMMER_KERNELS: &[&str] = &[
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
    "glimmer_matmul_frac_q4_mma64x64_full_f32",
    "glimmer_qmv_batch2_f32",
    "glimmer_qmv_batch4_f32",
    "glimmer_silu_batch2_f32",
    "glimmer_silu_batch4_f32",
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderFamily {
    Common,
    Inkling2,
    Qwen4,
    Glimmer,
}

impl ShaderFamily {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Common => "common",
            Self::Inkling2 => "inkling2",
            Self::Qwen4 => "qwen4",
            Self::Glimmer => "glimmer",
        }
    }

    pub fn source(self) -> &'static str {
        match self {
            Self::Common => COMMON_MSL_SOURCE,
            Self::Inkling2 => INKLING2_MSL_SOURCE,
            Self::Qwen4 => QWEN4_MSL_SOURCE,
            Self::Glimmer => GLIMMER_MSL_SOURCE,
        }
    }

    pub fn kernel_names(self) -> &'static [&'static str] {
        match self {
            Self::Common => COMMON_KERNELS,
            Self::Inkling2 => INKLING2_KERNELS,
            Self::Qwen4 => QWEN4_KERNELS,
            Self::Glimmer => GLIMMER_KERNELS,
        }
    }

    pub fn for_kernel(name: &str) -> Self {
        if name.starts_with("qwen4_") {
            Self::Qwen4
        } else if name.starts_with("glimmer_") {
            Self::Glimmer
        } else if name.starts_with("gallop_") {
            Self::Common
        } else {
            Self::Inkling2
        }
    }
}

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

// SAFETY: Apple Silicon shared MTLBuffers are thread-safe to transfer when synchronized via command buffers.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn contents_ptr(&self) -> *mut u8 {
        self.raw.contents().as_ptr() as *mut u8
    }

    pub fn as_slice<T: bytemuck::Pod>(&self) -> &[T] {
        let count = self.len / std::mem::size_of::<T>();
        // SAFETY: `self.raw` is a valid shared UMA buffer of `self.len` bytes.
        unsafe { std::slice::from_raw_parts(self.contents_ptr() as *const T, count) }
    }

    pub fn as_mut_slice<T: bytemuck::Pod>(&mut self) -> &mut [T] {
        let count = self.len / std::mem::size_of::<T>();
        // SAFETY: exclusive `&mut self` guarantees unique access to `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.contents_ptr() as *mut T, count) }
    }

    /// Zeroize unified memory contents securely (used for private project session purge).
    pub fn zeroize(&mut self) {
        let ptr = self.contents_ptr();
        // SAFETY: exclusive `&mut self` covers `self.len` writable bytes.
        unsafe {
            std::ptr::write_bytes(ptr, 0, self.len);
        }
    }
}

struct CompiledFamily {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    compile_ms: f64,
    used_binary_archive: bool,
    used_metallib: bool,
}

// SAFETY: Compiled MTLLibrary and MTLComputePipelineState objects are immutable and thread-safe.
unsafe impl Send for CompiledFamily {}
unsafe impl Sync for CompiledFamily {}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn cache_root_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".gallop/cache")
}

fn metallib_search_paths(family: ShaderFamily) -> Vec<PathBuf> {
    let file = format!("{}.metallib", family.slug());
    let mut paths = Vec::new();
    if let Some(dir) = std::env::var_os("GALLOP_METALLIB_DIR") {
        paths.push(PathBuf::from(dir).join(&file));
    }
    paths.push(cache_root_dir().join("metallib").join(file));
    paths
}

fn binary_archive_path(device_name: &str, family: ShaderFamily, source_hash: u64) -> PathBuf {
    let dev_slug: String = device_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    cache_root_dir().join("metal-archives").join(format!(
        "{dev_slug}_{}_{source_hash:016x}.metallib",
        family.slug()
    ))
}

/// Core Metal runtime owning the Apple Silicon device, command queue, lazily compiled shader
/// families (with optional `.metallib` + `MTLBinaryArchive` disk caching), and optional
/// `MTLResidencySet` for zero-overhead resource pinning.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub residency_set: Option<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    pub device_name: String,
    pub recommended_max_working_set_bytes: u64,
    common_family: OnceLock<Result<CompiledFamily, String>>,
    inkling2_family: OnceLock<Result<CompiledFamily, String>>,
    qwen4_family: OnceLock<Result<CompiledFamily, String>>,
    glimmer_family: OnceLock<Result<CompiledFamily, String>>,
    spec_pipelines: parking_lot::RwLock<
        HashMap<(ShaderFamily, String, Vec<(usize, u32)>), Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    >,
}

// SAFETY: Metal device, queue, residency set, and OnceLock/RwLock caches are safe to share across threads.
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

        let residency_set = {
            let desc = MTLResidencySetDescriptor::new();
            // SAFETY: capacity 64 is valid on Apple Silicon Metal 3+ residency sets.
            unsafe {
                desc.setInitialCapacity(64);
            }
            device.newResidencySetWithDescriptor_error(&desc).ok()
        };

        Ok(Self {
            device,
            queue,
            residency_set,
            device_name,
            recommended_max_working_set_bytes,
            common_family: OnceLock::new(),
            inkling2_family: OnceLock::new(),
            qwen4_family: OnceLock::new(),
            glimmer_family: OnceLock::new(),
            spec_pipelines: parking_lot::RwLock::new(HashMap::new()),
        })
    }

    /// Returns `true` on Apple Silicon GPUs supporting Metal 4 Tensor APIs (`mpp::tensor_ops`, e.g., M5+).
    /// Returns `false` on M1–M4 where MSL 3.2 `simdgroup_matrix` is the optimal path.
    pub fn supports_metal4_tensor_ops(&self) -> bool {
        self.device.supportsFamily(MTLGPUFamily::Metal4)
            && self.device.supportsFamily(MTLGPUFamily::Apple10)
    }

    fn slot(&self, family: ShaderFamily) -> &OnceLock<Result<CompiledFamily, String>> {
        match family {
            ShaderFamily::Common => &self.common_family,
            ShaderFamily::Inkling2 => &self.inkling2_family,
            ShaderFamily::Qwen4 => &self.qwen4_family,
            ShaderFamily::Glimmer => &self.glimmer_family,
        }
    }

    fn compile_family(&self, family: ShaderFamily) -> Result<CompiledFamily, String> {
        let t0 = Instant::now();
        let src_str = family.source();
        let src_hash = fnv1a_bytes(src_str.as_bytes());

        // 1. Prefer precompiled `.metallib` when available (built via `scripts/compile_metallib.sh`)
        let mut used_metallib = false;
        let mut library: Option<Retained<ProtocolObject<dyn MTLLibrary>>> = None;
        for path in metallib_search_paths(family) {
            if path.is_file() {
                if let Some(p_str) = path.to_str() {
                    let url = NSURL::fileURLWithPath(&NSString::from_str(p_str));
                    if let Ok(lib) = self.device.newLibraryWithURL_error(&url) {
                        // Earlier Glimmer libraries lack the batched kernels and use
                        // fast-math decode kernels that verification cannot match.
                        if family == ShaderFamily::Glimmer
                            && lib.newFunctionWithName(&NSString::from_str(
                                "glimmer_qmv_batch4_f32",
                            )).is_none()
                        {
                            continue;
                        }
                        library = Some(lib);
                        used_metallib = true;
                        break;
                    }
                }
            }
        }

        // 2. Fallback: runtime-compile embedded MSL source (zero Xcode dependency)
        let library = match library {
            Some(lib) => lib,
            None => {
                let ns_src = NSString::from_str(src_str);
                let opts = MTLCompileOptions::new();
                self.device
                    .newLibraryWithSource_options_error(&ns_src, Some(&opts))
                    .map_err(|e| format!("{}: {}", family.slug(), e.localizedDescription()))?
            }
        };

        // 3. Load or initialize `MTLBinaryArchive` disk cache to skip repeated backend compilation
        let archive_path = binary_archive_path(&self.device_name, family, src_hash);
        let archive_exists = archive_path.is_file();
        let archive_url = archive_path
            .to_str()
            .map(|s| NSURL::fileURLWithPath(&NSString::from_str(s)));
        let archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> = if archive_exists {
            if let Some(ref url) = archive_url {
                let desc = MTLBinaryArchiveDescriptor::new();
                desc.setUrl(Some(url));
                self.device.newBinaryArchiveWithDescriptor_error(&desc).ok()
            } else {
                None
            }
        } else {
            let desc = MTLBinaryArchiveDescriptor::new();
            self.device.newBinaryArchiveWithDescriptor_error(&desc).ok()
        };

        let names = family.kernel_names();
        let mut pipelines = HashMap::with_capacity(names.len());
        let mut need_save_archive = !archive_exists && archive.is_some();

        for &name in names {
            let fn_name = NSString::from_str(name);
            let func = library
                .newFunctionWithName(&fn_name)
                .ok_or_else(|| format!("missing shader function: {name}"))?;

            let pso = if let Some(ref arch) = archive {
                let desc = MTLComputePipelineDescriptor::new();
                desc.setComputeFunction(Some(&func));
                let arch_slice = [arch.as_ref()];
                let arch_arr = NSArray::from_slice(&arch_slice);
                desc.setBinaryArchives(Some(&arch_arr));
                match self
                    .device
                    .newComputePipelineStateWithDescriptor_options_reflection_error(
                        &desc,
                        MTLPipelineOption::None,
                        None,
                    ) {
                    Ok(p) => p,
                    Err(_) => {
                        need_save_archive = true;
                        let _ = arch.addComputePipelineFunctionsWithDescriptor_error(&desc);
                        self.device
                            .newComputePipelineStateWithFunction_error(&func)
                            .map_err(|e| format!("{name}: {}", e.localizedDescription()))?
                    }
                }
            } else {
                self.device
                    .newComputePipelineStateWithFunction_error(&func)
                    .map_err(|e| format!("{name}: {}", e.localizedDescription()))?
            };

            if !archive_exists {
                if let Some(ref arch) = archive {
                    let desc = MTLComputePipelineDescriptor::new();
                    desc.setComputeFunction(Some(&func));
                    let _ = arch.addComputePipelineFunctionsWithDescriptor_error(&desc);
                }
            }
            pipelines.insert(name.to_string(), pso);
        }

        if need_save_archive {
            if let (Some(arch), Some(url)) = (&archive, &archive_url) {
                if let Some(parent) = archive_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = arch.serializeToURL_error(url);
            }
        }

        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(CompiledFamily {
            library,
            pipelines,
            compile_ms,
            used_binary_archive: archive_exists && archive.is_some(),
            used_metallib,
        })
    }

    /// Ensure a shader family is compiled and cached (idempotent, lock-free after first load).
    /// Returns `(compile_ms, used_binary_archive, used_metallib)`.
    pub fn ensure_family(&self, family: ShaderFamily) -> Result<(f64, bool, bool), MetalError> {
        let res = self
            .slot(family)
            .get_or_init(|| self.compile_family(family));
        match res {
            Ok(f) => Ok((f.compile_ms, f.used_binary_archive, f.used_metallib)),
            Err(e) => Err(MetalError::ShaderCompile(e.clone())),
        }
    }

    pub fn is_family_loaded(&self, family: ShaderFamily) -> bool {
        self.slot(family).get().is_some()
    }

    /// Checked pipeline lookup that compiles the owning shader family lazily if needed.
    pub fn try_pipeline(
        &self,
        name: &str,
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, MetalError> {
        let family = ShaderFamily::for_kernel(name);
        let res = self
            .slot(family)
            .get_or_init(|| self.compile_family(family));
        let fam = res
            .as_ref()
            .map_err(|e| MetalError::ShaderCompile(e.clone()))?;
        fam.pipelines
            .get(name)
            .map(|r| r.as_ref())
            .ok_or_else(|| MetalError::MissingFunction(name.to_string()))
    }

    /// Hot-path pipeline accessor backed by lock-free `OnceLock` per shader family.
    /// Prefer `try_pipeline` in fallible setup paths.
    pub fn pipeline(&self, name: &str) -> &ProtocolObject<dyn MTLComputePipelineState> {
        match self.try_pipeline(name) {
            Ok(pso) => pso,
            Err(e) => panic!("missing or uncompilable Metal pipeline '{name}': {e}"),
        }
    }

    /// Create or fetch a compute pipeline specialized via `MTLFunctionConstantValues`
    /// (`constant uint` slots at `(index, value)`).
    pub fn pipeline_with_constants(
        &self,
        family: ShaderFamily,
        fn_name: &str,
        constants: &[(usize, u32)],
    ) -> Result<&ProtocolObject<dyn MTLComputePipelineState>, MetalError> {
        self.ensure_family(family)?;
        let key = (family, fn_name.to_string(), constants.to_vec());
        if let Some(existing) = self.spec_pipelines.read().get(&key) {
            // SAFETY: entries are never removed from `spec_pipelines` for the lifetime of `self`.
            let ptr: *const ProtocolObject<dyn MTLComputePipelineState> = existing.as_ref();
            return Ok(unsafe { &*ptr });
        }

        let fam = self
            .slot(family)
            .get()
            .and_then(|r| r.as_ref().ok())
            .ok_or_else(|| MetalError::ShaderCompile(family.slug().into()))?;

        let fc = MTLFunctionConstantValues::new();
        for &(idx, val) in constants {
            // SAFETY: `val` is a stack `u32` live across the synchronous `setConstantValue` call.
            unsafe {
                fc.setConstantValue_type_atIndex(
                    NonNull::from(&val).cast(),
                    MTLDataType::UInt,
                    idx,
                );
            }
        }
        let ns_name = NSString::from_str(fn_name);
        let func = fam
            .library
            .newFunctionWithName_constantValues_error(&ns_name, &fc)
            .map_err(|e| {
                MetalError::MissingFunction(format!("{fn_name}: {}", e.localizedDescription()))
            })?;
        let pso_desc = MTLComputePipelineDescriptor::new();
        pso_desc.setComputeFunction(Some(&func));
        pso_desc.setSupportIndirectCommandBuffers(true);
        let pso = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &pso_desc,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| {
                MetalError::PipelineCreation(
                    fn_name.to_string(),
                    e.localizedDescription().to_string(),
                )
            })?;

        let mut map = self.spec_pipelines.write();
        let entry = map.entry(key).or_insert(pso);
        // SAFETY: entries are never removed from `spec_pipelines` for the lifetime of `self`.
        let ptr: *const ProtocolObject<dyn MTLComputePipelineState> = entry.as_ref();
        Ok(unsafe { &*ptr })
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
            // SAFETY: `bytes.len() <= buf.len` and regions do not overlap.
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
        // SAFETY: caller guarantees `ptr` is page-aligned and valid for `aligned_len` bytes.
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

    pub fn try_new_command_buffer(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, MetalError> {
        self.queue
            .commandBuffer()
            .ok_or_else(|| MetalError::CommandBufferFailed("commandBuffer() returned nil".into()))
    }

    pub fn new_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        match self.try_new_command_buffer() {
            Ok(cb) => cb,
            Err(e) => panic!("Metal command buffer allocation failed: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lazy_context_init_compiles_zero_families() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        assert!(!ctx.is_family_loaded(ShaderFamily::Inkling2));
        assert!(!ctx.is_family_loaded(ShaderFamily::Qwen4));
        assert!(!ctx.is_family_loaded(ShaderFamily::Glimmer));
        assert!(!ctx.is_family_loaded(ShaderFamily::Common));
        // On M2 Max, Metal 4 Tensor APIs should report false cleanly
        let _ = ctx.supports_metal4_tensor_ops();
    }

    use objc2_metal::{MTLCommandEncoder, MTLComputeCommandEncoder};

    #[test]
    fn test_function_constant_specialization_and_vocab_bitmask() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let pso = ctx
            .pipeline_with_constants(
                ShaderFamily::Common,
                "gallop_spec_scale_f32",
                &[(0, 2), (1, 1)],
            )
            .unwrap();
        let inp = ctx.alloc_from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let out = ctx.alloc_buffer(16).unwrap();
        let cb = ctx.new_command_buffer();
        let enc = cb.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&inp.raw), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out.raw), 0, 1);
            let n: u32 = 4;
            let scale: f32 = 2.0;
            let cap: f32 = 3.0;
            enc.setBytes_length_atIndex(NonNull::from(&n).cast(), 4, 2);
            enc.setBytes_length_atIndex(NonNull::from(&scale).cast(), 4, 3);
            enc.setBytes_length_atIndex(NonNull::from(&cap).cast(), 4, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            objc2_metal::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 2,
                height: 1,
                depth: 1,
            },
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        let res = out.as_slice::<f32>();
        let exp0 = 3.0 * (2.0f32 / 3.0).tanh();
        assert!((res[0] - exp0).abs() < 1e-4);
        assert!(res[3] > 0.0 && res[3] < 3.0);
    }
}
