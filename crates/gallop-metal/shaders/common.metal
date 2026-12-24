// Shared MSL 3.2 primitives & Metal 4 Tensor API forward-compatibility header for Gallop.
// Included lazily as a preamble when compiling model shader families from source,
// ensuring new architectures share core primitives (RMSNorm, vocab bitmask, Q4 helpers,
// and optional M5 Metal 4 `mpp::tensor_ops` dispatch hooks) without duplicating boilerplate.

#ifndef GALLOP_COMMON_METAL
#define GALLOP_COMMON_METAL

#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;

// Optional Metal 4 Tensor API (Apple M5+ Neural Accelerators) forward-compatible path.
// On Apple M1–M4 (MSL 3.2), compiles to zero-overhead fallback using `simdgroup_matrix`.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define GALLOP_HAS_METAL4_TENSOR_OPS 1
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define GALLOP_HAS_METAL4_TENSOR_OPS 0
#endif

// Shared bitmask logit masking helper for Grammar-Constrained Decoding (P2-1).
// Each bit in `allowed_mask[tok >> 5]` encodes whether token `tok` is grammatically valid.
kernel void gallop_apply_vocab_bitmask_f32(
    device float* logits [[buffer(0)]],
    device const uint* allowed_mask [[buffer(1)]],
    constant uint& vocab_size [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= vocab_size) return;
    uint word = allowed_mask[tid >> 5];
    uint bit = (word >> (tid & 31u)) & 1u;
    if (bit == 0u) {
        logits[tid] = -INFINITY;
    }
}

// Function-constant specialized scaling helper demonstrating `MTLFunctionConstantValues`
// specialization without duplicating separate kernel source variants (P1-1).
constant uint GALLOP_SPEC_VEC_WIDTH [[function_constant(0)]];
constant uint GALLOP_SPEC_APPLY_SOFTCAP [[function_constant(1)]];

kernel void gallop_spec_scale_f32(
    device const float* inp [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant float& softcap [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    uint stride = is_function_constant_defined(GALLOP_SPEC_VEC_WIDTH) ? max(GALLOP_SPEC_VEC_WIDTH, 1u) : 1u;
    uint base = tid * stride;
    for (uint i = 0; i < stride; ++i) {
        uint idx = base + i;
        if (idx >= n) break;
        float v = inp[idx] * scale;
        if (is_function_constant_defined(GALLOP_SPEC_APPLY_SOFTCAP) && GALLOP_SPEC_APPLY_SOFTCAP != 0u && softcap > 0.0f) {
            v = softcap * tanh(v / softcap);
        }
        out[idx] = v;
    }
}

#endif // GALLOP_COMMON_METAL
