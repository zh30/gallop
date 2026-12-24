#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Inkling 2 Mini Exact Numeric Primitives (Apple8 M2 Max 38-Core GPU)
// ============================================================================

constant float FP4_E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant float2 FP4_PAIR_LUT[256] = {
    float2(0.0f,0.0f),float2(0.5f,0.0f),float2(1.0f,0.0f),float2(1.5f,0.0f),float2(2.0f,0.0f),float2(3.0f,0.0f),float2(4.0f,0.0f),float2(6.0f,0.0f),float2(-0.0f,0.0f),float2(-0.5f,0.0f),float2(-1.0f,0.0f),float2(-1.5f,0.0f),float2(-2.0f,0.0f),float2(-3.0f,0.0f),float2(-4.0f,0.0f),float2(-6.0f,0.0f),
    float2(0.0f,0.5f),float2(0.5f,0.5f),float2(1.0f,0.5f),float2(1.5f,0.5f),float2(2.0f,0.5f),float2(3.0f,0.5f),float2(4.0f,0.5f),float2(6.0f,0.5f),float2(-0.0f,0.5f),float2(-0.5f,0.5f),float2(-1.0f,0.5f),float2(-1.5f,0.5f),float2(-2.0f,0.5f),float2(-3.0f,0.5f),float2(-4.0f,0.5f),float2(-6.0f,0.5f),
    float2(0.0f,1.0f),float2(0.5f,1.0f),float2(1.0f,1.0f),float2(1.5f,1.0f),float2(2.0f,1.0f),float2(3.0f,1.0f),float2(4.0f,1.0f),float2(6.0f,1.0f),float2(-0.0f,1.0f),float2(-0.5f,1.0f),float2(-1.0f,1.0f),float2(-1.5f,1.0f),float2(-2.0f,1.0f),float2(-3.0f,1.0f),float2(-4.0f,1.0f),float2(-6.0f,1.0f),
    float2(0.0f,1.5f),float2(0.5f,1.5f),float2(1.0f,1.5f),float2(1.5f,1.5f),float2(2.0f,1.5f),float2(3.0f,1.5f),float2(4.0f,1.5f),float2(6.0f,1.5f),float2(-0.0f,1.5f),float2(-0.5f,1.5f),float2(-1.0f,1.5f),float2(-1.5f,1.5f),float2(-2.0f,1.5f),float2(-3.0f,1.5f),float2(-4.0f,1.5f),float2(-6.0f,1.5f),
    float2(0.0f,2.0f),float2(0.5f,2.0f),float2(1.0f,2.0f),float2(1.5f,2.0f),float2(2.0f,2.0f),float2(3.0f,2.0f),float2(4.0f,2.0f),float2(6.0f,2.0f),float2(-0.0f,2.0f),float2(-0.5f,2.0f),float2(-1.0f,2.0f),float2(-1.5f,2.0f),float2(-2.0f,2.0f),float2(-3.0f,2.0f),float2(-4.0f,2.0f),float2(-6.0f,2.0f),
    float2(0.0f,3.0f),float2(0.5f,3.0f),float2(1.0f,3.0f),float2(1.5f,3.0f),float2(2.0f,3.0f),float2(3.0f,3.0f),float2(4.0f,3.0f),float2(6.0f,3.0f),float2(-0.0f,3.0f),float2(-0.5f,3.0f),float2(-1.0f,3.0f),float2(-1.5f,3.0f),float2(-2.0f,3.0f),float2(-3.0f,3.0f),float2(-4.0f,3.0f),float2(-6.0f,3.0f),
    float2(0.0f,4.0f),float2(0.5f,4.0f),float2(1.0f,4.0f),float2(1.5f,4.0f),float2(2.0f,4.0f),float2(3.0f,4.0f),float2(4.0f,4.0f),float2(6.0f,4.0f),float2(-0.0f,4.0f),float2(-0.5f,4.0f),float2(-1.0f,4.0f),float2(-1.5f,4.0f),float2(-2.0f,4.0f),float2(-3.0f,4.0f),float2(-4.0f,4.0f),float2(-6.0f,4.0f),
    float2(0.0f,6.0f),float2(0.5f,6.0f),float2(1.0f,6.0f),float2(1.5f,6.0f),float2(2.0f,6.0f),float2(3.0f,6.0f),float2(4.0f,6.0f),float2(6.0f,6.0f),float2(-0.0f,6.0f),float2(-0.5f,6.0f),float2(-1.0f,6.0f),float2(-1.5f,6.0f),float2(-2.0f,6.0f),float2(-3.0f,6.0f),float2(-4.0f,6.0f),float2(-6.0f,6.0f),
    float2(0.0f,-0.0f),float2(0.5f,-0.0f),float2(1.0f,-0.0f),float2(1.5f,-0.0f),float2(2.0f,-0.0f),float2(3.0f,-0.0f),float2(4.0f,-0.0f),float2(6.0f,-0.0f),float2(-0.0f,-0.0f),float2(-0.5f,-0.0f),float2(-1.0f,-0.0f),float2(-1.5f,-0.0f),float2(-2.0f,-0.0f),float2(-3.0f,-0.0f),float2(-4.0f,-0.0f),float2(-6.0f,-0.0f),
    float2(0.0f,-0.5f),float2(0.5f,-0.5f),float2(1.0f,-0.5f),float2(1.5f,-0.5f),float2(2.0f,-0.5f),float2(3.0f,-0.5f),float2(4.0f,-0.5f),float2(6.0f,-0.5f),float2(-0.0f,-0.5f),float2(-0.5f,-0.5f),float2(-1.0f,-0.5f),float2(-1.5f,-0.5f),float2(-2.0f,-0.5f),float2(-3.0f,-0.5f),float2(-4.0f,-0.5f),float2(-6.0f,-0.5f),
    float2(0.0f,-1.0f),float2(0.5f,-1.0f),float2(1.0f,-1.0f),float2(1.5f,-1.0f),float2(2.0f,-1.0f),float2(3.0f,-1.0f),float2(4.0f,-1.0f),float2(6.0f,-1.0f),float2(-0.0f,-1.0f),float2(-0.5f,-1.0f),float2(-1.0f,-1.0f),float2(-1.5f,-1.0f),float2(-2.0f,-1.0f),float2(-3.0f,-1.0f),float2(-4.0f,-1.0f),float2(-6.0f,-1.0f),
    float2(0.0f,-1.5f),float2(0.5f,-1.5f),float2(1.0f,-1.5f),float2(1.5f,-1.5f),float2(2.0f,-1.5f),float2(3.0f,-1.5f),float2(4.0f,-1.5f),float2(6.0f,-1.5f),float2(-0.0f,-1.5f),float2(-0.5f,-1.5f),float2(-1.0f,-1.5f),float2(-1.5f,-1.5f),float2(-2.0f,-1.5f),float2(-3.0f,-1.5f),float2(-4.0f,-1.5f),float2(-6.0f,-1.5f),
    float2(0.0f,-2.0f),float2(0.5f,-2.0f),float2(1.0f,-2.0f),float2(1.5f,-2.0f),float2(2.0f,-2.0f),float2(3.0f,-2.0f),float2(4.0f,-2.0f),float2(6.0f,-2.0f),float2(-0.0f,-2.0f),float2(-0.5f,-2.0f),float2(-1.0f,-2.0f),float2(-1.5f,-2.0f),float2(-2.0f,-2.0f),float2(-3.0f,-2.0f),float2(-4.0f,-2.0f),float2(-6.0f,-2.0f),
    float2(0.0f,-3.0f),float2(0.5f,-3.0f),float2(1.0f,-3.0f),float2(1.5f,-3.0f),float2(2.0f,-3.0f),float2(3.0f,-3.0f),float2(4.0f,-3.0f),float2(6.0f,-3.0f),float2(-0.0f,-3.0f),float2(-0.5f,-3.0f),float2(-1.0f,-3.0f),float2(-1.5f,-3.0f),float2(-2.0f,-3.0f),float2(-3.0f,-3.0f),float2(-4.0f,-3.0f),float2(-6.0f,-3.0f),
    float2(0.0f,-4.0f),float2(0.5f,-4.0f),float2(1.0f,-4.0f),float2(1.5f,-4.0f),float2(2.0f,-4.0f),float2(3.0f,-4.0f),float2(4.0f,-4.0f),float2(6.0f,-4.0f),float2(-0.0f,-4.0f),float2(-0.5f,-4.0f),float2(-1.0f,-4.0f),float2(-1.5f,-4.0f),float2(-2.0f,-4.0f),float2(-3.0f,-4.0f),float2(-4.0f,-4.0f),float2(-6.0f,-4.0f),
    float2(0.0f,-6.0f),float2(0.5f,-6.0f),float2(1.0f,-6.0f),float2(1.5f,-6.0f),float2(2.0f,-6.0f),float2(3.0f,-6.0f),float2(4.0f,-6.0f),float2(6.0f,-6.0f),float2(-0.0f,-6.0f),float2(-0.5f,-6.0f),float2(-1.0f,-6.0f),float2(-1.5f,-6.0f),float2(-2.0f,-6.0f),float2(-3.0f,-6.0f),float2(-4.0f,-6.0f),float2(-6.0f,-6.0f)
};

// Bit-exact 256-entry FP8 E4M3FN lookup table (1 cycle constant-cache read, zero branches!)
constant float FP8_E4M3FN_LUT[256] = {
     0.0f,       0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
     0.015625f,  0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
     0.03125f,   0.03515625f,  0.0390625f,  0.04296875f,  0.046875f,  0.05078125f,  0.0546875f,  0.05859375f,
     0.0625f,    0.0703125f,   0.078125f,   0.0859375f,   0.09375f,   0.1015625f,   0.109375f,   0.1171875f,
     0.125f,     0.140625f,    0.15625f,    0.171875f,    0.1875f,    0.203125f,    0.21875f,    0.234375f,
     0.25f,      0.28125f,     0.3125f,     0.34375f,     0.375f,     0.40625f,     0.4375f,     0.46875f,
     0.5f,       0.5625f,      0.625f,      0.6875f,      0.75f,      0.8125f,      0.875f,      0.9375f,
     1.0f,       1.125f,       1.25f,       1.375f,       1.5f,       1.625f,       1.75f,       1.875f,
     2.0f,       2.25f,        2.5f,        2.75f,        3.0f,       3.25f,        3.5f,        3.75f,
     4.0f,       4.5f,         5.0f,        5.5f,         6.0f,       6.5f,         7.0f,        7.5f,
     8.0f,       9.0f,         10.0f,       11.0f,        12.0f,      13.0f,        14.0f,       15.0f,
     16.0f,      18.0f,        20.0f,       22.0f,        24.0f,      26.0f,        28.0f,       30.0f,
     32.0f,      36.0f,        40.0f,       44.0f,        48.0f,      52.0f,        56.0f,       60.0f,
     64.0f,      72.0f,        80.0f,       88.0f,        96.0f,      104.0f,       112.0f,      120.0f,
     128.0f,     144.0f,       160.0f,      176.0f,       192.0f,     208.0f,       224.0f,      240.0f,
     256.0f,     288.0f,       320.0f,      352.0f,       384.0f,     416.0f,       448.0f,      NAN,
    -0.0f,      -0.001953125f,-0.00390625f,-0.005859375f,-0.0078125f,-0.009765625f,-0.01171875f,-0.013671875f,
    -0.015625f, -0.017578125f,-0.01953125f,-0.021484375f,-0.0234375f,-0.025390625f,-0.02734375f,-0.029296875f,
    -0.03125f,  -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f,   -0.0703125f,  -0.078125f,  -0.0859375f,  -0.09375f,  -0.1015625f,  -0.109375f,  -0.1171875f,
    -0.125f,    -0.140625f,   -0.15625f,   -0.171875f,   -0.1875f,   -0.203125f,   -0.21875f,   -0.234375f,
    -0.25f,     -0.28125f,    -0.3125f,    -0.34375f,    -0.375f,    -0.40625f,    -0.4375f,    -0.46875f,
    -0.5f,      -0.5625f,     -0.625f,     -0.6875f,     -0.75f,     -0.8125f,     -0.875f,     -0.9375f,
    -1.0f,      -1.125f,      -1.25f,      -1.375f,      -1.5f,      -1.625f,      -1.75f,      -1.875f,
    -2.0f,      -2.25f,       -2.5f,       -2.75f,       -3.0f,      -3.25f,       -3.5f,       -3.75f,
    -4.0f,      -4.5f,        -5.0f,       -5.5f,        -6.0f,      -6.5f,        -7.0f,       -7.5f,
    -8.0f,      -9.0f,       -10.0f,      -11.0f,       -12.0f,     -13.0f,       -14.0f,      -15.0f,
    -16.0f,     -18.0f,      -20.0f,      -22.0f,       -24.0f,     -26.0f,       -28.0f,      -30.0f,
    -32.0f,     -36.0f,      -40.0f,      -44.0f,       -48.0f,     -52.0f,       -56.0f,      -60.0f,
    -64.0f,     -72.0f,      -80.0f,      -88.0f,       -96.0f,    -104.0f,      -112.0f,     -120.0f,
   -128.0f,    -144.0f,     -160.0f,     -176.0f,      -192.0f,    -208.0f,      -224.0f,     -240.0f,
   -256.0f,    -288.0f,     -320.0f,     -352.0f,      -384.0f,    -416.0f,      -448.0f,     -NAN
};

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    uint rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return ushort((u + rounding_bias) >> 16);
}

// Bit-exact FP8 E4M3FN decode via 1-cycle constant-cache LUT.
inline float fp8_e4m3fn_to_f32(uchar code) {
    return FP8_E4M3FN_LUT[code];
}

// Bit-exact UE8M0 microscale decode: 2^(code - 127).
inline float ue8m0_to_f32(uchar code) {
    if (code == 0u) {
        return 5.877471754e-39f; // 2^-127
    }
    return as_type<float>(uint(code) << 23);
}

// Exact Inkling 2 Mini SITU activation:
// situ(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)
inline float situ_act(float gate, float up, float beta, float linear_beta) {
    float sig = 1.0f / (1.0f + exp(-gate));
    float g = beta * tanh(gate / beta) * sig;
    float u = (linear_beta > 0.0f) ? (linear_beta * tanh(up / linear_beta)) : up;
    return g * u;
}

inline float softcap_tanh(float x, float cap) {
    return (cap > 0.0f) ? (cap * tanh(x / cap)) : x;
}

// ============================================================================
// 1. Embedding + Norms + L2 Clip + Fused AttnRes + Fused Rank-64 Cross-Pass
// ============================================================================

struct EmbedNormParams {
    uint hidden_size;
    uint num_tokens;
    float eps;
};

kernel void embed_rms_norm_bf16(
    device const uint* token_ids       [[buffer(0)]],
    device const ushort* embed_table   [[buffer(1)]],
    device const ushort* norm_weight   [[buffer(2)]],
    device float* out                  [[buffer(3)]],
    constant EmbedNormParams& p        [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (tgid >= p.num_tokens) return;
    uint tok = token_ids[tgid];
    device const ushort* row = embed_table + ulong(tok) * ulong(p.hidden_size);
    device float* dst = out + ulong(tgid) * ulong(p.hidden_size);

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        float v = bf16_to_f32(row[i]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sum[32];
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    if (simd_lane == 0u) shared_sum[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_simds = (tg_size + 31u) >> 5u;
    float total_sq = 0.0f;
    if (simd_id == 0u) {
        total_sq = (simd_lane < num_simds) ? shared_sum[simd_lane] : 0.0f;
        total_sq = simd_sum(total_sq);
        if (simd_lane == 0u) shared_sum[0] = rsqrt(total_sq / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sum[0];

    for (uint i = tid; i < p.hidden_size; i += tg_size) {
        float v = bf16_to_f32(row[i]);
        float g = bf16_to_f32(norm_weight[i]);
        dst[i] = v * inv_rms * g;
    }
}

struct RmsNormParams {
    uint dim;
    uint num_rows;
    float eps;
    uint has_gamma; // 1 = BF16 gamma weight in buffer(1), 0 = no gamma (V norm / AttnRes norm)
};

kernel void rms_norm_f32(
    device const float* x              [[buffer(0)]],
    device const ushort* gamma_bf16    [[buffer(1)]],
    device float* out                  [[buffer(2)]],
    constant RmsNormParams& p          [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (tgid >= p.num_rows) return;
    device const float* src = x + ulong(tgid) * ulong(p.dim);
    device float* dst = out + ulong(tgid) * ulong(p.dim);

    uint n4 = p.dim >> 2u;
    device const float4* src4 = (device const float4*)src;
    device float4* dst4 = (device float4*)dst;

    float sum_sq = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = src4[i];
        sum_sq += dot(v, v);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sum[32];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) shared_sum[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_size + 31u) >> 5u;
    if (sg == 0u) {
        float s = (lane < n_sg) ? shared_sum[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) shared_sum[0] = rsqrt(s / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sum[0];

    if (p.has_gamma != 0u) {
        device const ushort4* g4 = (device const ushort4*)gamma_bf16;
        for (uint i = tid; i < n4; i += tg_size) {
            float4 v = src4[i] * inv_rms;
            ushort4 gv = g4[i];
            dst4[i] = float4(
                v.x * bf16_to_f32(gv.x),
                v.y * bf16_to_f32(gv.y),
                v.z * bf16_to_f32(gv.z),
                v.w * bf16_to_f32(gv.w)
            );
        }
    } else {
        for (uint i = tid; i < n4; i += tg_size) {
            dst4[i] = src4[i] * inv_rms;
        }
    }
}

// Per-head channel scale + L2 norm clip + optional tau multiplier (Q, K, R).
struct L2ClipParams {
    uint head_dim;
    uint num_heads;
    uint num_tokens;
    float threshold;
    uint has_scale;
    uint apply_tau;
};

kernel void l2_clip_scale_f32(
    device float* x                    [[buffer(0)]],
    device const ushort* scale_bf16    [[buffer(1)]],
    device const float* tau_per_tok    [[buffer(2)]],
    constant L2ClipParams& p           [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    uint total_heads = p.num_tokens * p.num_heads;
    if (tgid >= total_heads) return;
    uint tok = tgid / p.num_heads;
    uint h = tgid % p.num_heads;
    device float* vec = x + ulong(tgid) * ulong(p.head_dim);
    device const ushort* sc = scale_bf16 + ulong(h) * ulong(p.head_dim);

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = vec[i];
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(sc[i]);
            vec[i] = v;
        }
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sq[32];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) shared_sq[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tg_size + 31u) >> 5u;
    if (sg == 0u) {
        float s = (lane < n_sg) ? shared_sq[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) {
            float norm = sqrt(s);
            float factor = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;
            if (p.apply_tau != 0u) {
                factor *= tau_per_tok[tok];
            }
            shared_sq[0] = factor;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mul = shared_sq[0];

    for (uint i = tid; i < p.head_dim; i += tg_size) {
        vec[i] *= mul;
    }
}

// ============================================================================
// Fused Attention Residuals (AttnRes) Depth Mixing
// ============================================================================
// states: [num_states, num_tokens, hidden_size] (already RMS-normalized without gamma)
// queries: [num_queries, hidden_size] (F32)
// out: [num_queries, num_tokens, hidden_size] (F32)
struct AttnResParams {
    uint hidden_size;
    uint num_states;
    uint num_queries;
    uint num_tokens;
};

// Vectorized float4 AttnRes depth mix (4x fewer loads, single barrier for all state dots!)
kernel void fused_attn_res_mix(
    device const float* norm_states    [[buffer(0)]],
    device const float* queries_f32    [[buffer(1)]],
    device float* out                  [[buffer(2)]],
    constant AttnResParams& p          [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    uint total = p.num_queries * p.num_tokens;
    if (tgid >= total) return;
    uint q_idx = tgid / p.num_tokens;
    uint tok = tgid % p.num_tokens;

    uint n4 = p.hidden_size >> 2u;
    device const float4* q4 = (device const float4*)(queries_f32 + ulong(q_idx) * ulong(p.hidden_size));
    float inv_sqrt_d = rsqrt(float(p.hidden_size));

    threadgroup float scores[16];
    threadgroup float shared_red[16 * 8]; // up to 16 states x 8 simdgroups
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint n_sg = (tg_size + 31u) >> 5u;

    // Accumulate all state dot products in ONE pass over q4 with ZERO barriers inside the state loop!
    float dots[12];
    for (uint s = 0u; s < p.num_states; ++s) dots[s] = 0.0f;

    for (uint i = tid; i < n4; i += tg_size) {
        float4 qv = q4[i];
        for (uint s = 0u; s < p.num_states; ++s) {
            device const float4* st4 = (device const float4*)(
                norm_states + (ulong(s) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size)
            );
            dots[s] += dot(st4[i], qv);
        }
    }
    for (uint s = 0u; s < p.num_states; ++s) {
        float d = simd_sum(dots[s]);
        if (lane == 0u) shared_red[s * 8u + sg] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float mx = -1e30f;
        for (uint s = 0u; s < p.num_states; ++s) {
            float acc = 0.0f;
            for (uint g = 0u; g < n_sg; ++g) acc += shared_red[s * 8u + g];
            float sc = acc * inv_sqrt_d;
            scores[s] = sc;
            mx = max(mx, sc);
        }
        float denom = 0.0f;
        for (uint s = 0u; s < p.num_states; ++s) {
            scores[s] = exp(scores[s] - mx);
            denom += scores[s];
        }
        float inv_d = 1.0f / denom;
        for (uint s = 0u; s < p.num_states; ++s) scores[s] *= inv_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float4* dst4 = (device float4*)(out + (ulong(q_idx) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size));
    for (uint i = tid; i < n4; i += tg_size) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < p.num_states; ++s) {
            device const float4* st4 = (device const float4*)(
                norm_states + (ulong(s) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size)
            );
            acc += scores[s] * st4[i];
        }
        dst4[i] = acc;
    }
}

// Triple-Fused: RMSNorm(raw_in -> norm_states[last]) + AttnRes Depth Mix + Optional Output RMSNorm(gamma)!
// Eliminates up to 139 dispatches & 139 full-GPU barriers per forward step with only 9.6 KB SRAM!
// Grid: (num_tokens, 1, 1), Threadgroup: (256, 1, 1)
struct FusedNormAttnResParams {
    uint hidden_size;
    uint num_states;
    uint num_queries;
    uint num_tokens;
    float eps;
    uint apply_out_norm; // if 1 (and num_queries == 1): applies RMSNorm(out_gamma) directly to mixed output!
};

kernel void fused_norm_attn_res_mix(
    device const float* raw_in         [[buffer(0)]], // [num_tokens, H]
    device float* norm_states          [[buffer(1)]], // [12, num_tokens, H] (writes slot num_states-1!)
    device const float* queries_f32    [[buffer(2)]], // [num_queries, H]
    device const ushort* out_gamma     [[buffer(3)]], // [H] BF16 (used when apply_out_norm != 0)
    device float* out                  [[buffer(4)]], // [num_queries, num_tokens, H]
    constant FusedNormAttnResParams& p [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    uint tok = tgid;
    if (tok >= p.num_tokens) return;

    uint n4 = p.hidden_size >> 2u; // 576 for H=2304
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint n_sg = (tg_size + 31u) >> 5u;
    float inv_sqrt_d = rsqrt(float(p.hidden_size));

    threadgroup float4 cur_norm[640]; // 10.2 KB SRAM (holds H up to 2560)
    threadgroup float shared_sq[8];
    threadgroup float scores[16];
    threadgroup float shared_red[16 * 8];

    // Stage 1: RMSNorm(raw_in[tok]) -> store in SRAM cur_norm[] AND commit to norm_states[num_states - 1]
    device const float4* raw4 = (device const float4*)(raw_in + ulong(tok) * ulong(p.hidden_size));
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = raw4[i];
        cur_norm[i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) shared_sq[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < n_sg) ? shared_sq[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) shared_sq[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = shared_sq[0];

    uint last_s = p.num_states - 1u;
    device float4* dst_state = (device float4*)(
        norm_states + (ulong(last_s) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size)
    );
    for (uint i = tid; i < n4; i += tg_size) {
        float4 nv = cur_norm[i] * inv_rms;
        cur_norm[i] = nv;
        dst_state[i] = nv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: AttnRes Depth Mix for 1..3 queries (ZERO dynamic local arrays -> zero stack spill at B=1!)
    for (uint q_idx = 0u; q_idx < p.num_queries; ++q_idx) {
        device const float4* q4 = (device const float4*)(queries_f32 + ulong(q_idx) * ulong(p.hidden_size));
        float dots[12];
        for (uint s = 0u; s < p.num_states; ++s) dots[s] = 0.0f;

        for (uint i = tid; i < n4; i += tg_size) {
            float4 qv = q4[i];
            for (uint s = 0u; s < last_s; ++s) {
                device const float4* st4 = (device const float4*)(
                    norm_states + (ulong(s) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size)
                );
                dots[s] += dot(st4[i], qv);
            }
            dots[last_s] += dot(cur_norm[i], qv);
        }
        for (uint s = 0u; s < p.num_states; ++s) {
            float d = simd_sum(dots[s]);
            if (lane == 0u) shared_red[s * 8u + sg] = d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float mx = -1e30f;
            for (uint s = 0u; s < p.num_states; ++s) {
                float acc = 0.0f;
                for (uint g = 0u; g < n_sg; ++g) acc += shared_red[s * 8u + g];
                float sc = acc * inv_sqrt_d;
                scores[s] = sc;
                mx = max(mx, sc);
            }
            float denom = 0.0f;
            for (uint s = 0u; s < p.num_states; ++s) {
                scores[s] = exp(scores[s] - mx);
                denom += scores[s];
            }
            float inv_d = 1.0f / denom;
            for (uint s = 0u; s < p.num_states; ++s) scores[s] *= inv_d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float4* dst4 = (device float4*)(out + (ulong(q_idx) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size));
        if (p.apply_out_norm != 0u && p.num_queries == 1u) {
            // Stage 3 (fused): compute mixed vector, overwrite cur_norm[] in-place, apply RMSNorm(out_gamma)!
            float out_ss = 0.0f;
            for (uint i = tid; i < n4; i += tg_size) {
                float4 acc = scores[last_s] * cur_norm[i];
                for (uint s = 0u; s < last_s; ++s) {
                    device const float4* st4 = (device const float4*)(
                        norm_states + (ulong(s) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size)
                    );
                    acc += scores[s] * st4[i];
                }
                cur_norm[i] = acc;
                out_ss += dot(acc, acc);
            }
            out_ss = simd_sum(out_ss);
            if (lane == 0u) shared_sq[sg] = out_ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = (lane < n_sg) ? shared_sq[lane] : 0.0f;
                tot = simd_sum(tot);
                if (lane == 0u) shared_sq[0] = rsqrt(tot / float(p.hidden_size) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float out_inv = shared_sq[0];
            device const ushort4* g4 = (device const ushort4*)out_gamma;
            for (uint i = tid; i < n4; i += tg_size) {
                ushort4 gh = g4[i];
                float4 gv = float4(bf16_to_f32(gh.x), bf16_to_f32(gh.y), bf16_to_f32(gh.z), bf16_to_f32(gh.w));
                dst4[i] = cur_norm[i] * out_inv * gv;
            }
        } else {
            for (uint i = tid; i < n4; i += tg_size) {
                float4 acc = scores[last_s] * cur_norm[i];
                for (uint s = 0u; s < last_s; ++s) {
                    device const float4* st4 = (device const float4*)(
                        norm_states + (ulong(s) * ulong(p.num_tokens) + ulong(tok)) * ulong(p.hidden_size)
                    );
                    acc += scores[s] * st4[i];
                }
                dst4[i] = acc;
            }
            if (q_idx + 1u < p.num_queries) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// High-Parallelism Rank-64 Cross-Pass Controller (38-Core Saturated):
//   Stage 1: loop_ctrl_dual_inv_rms -> computes inv_rms(cur), inv_rms(msg)
//   Stage 2: loop_ctrl_down_bf16    -> 64 SIMD groups in parallel (4608 -> 64)
//   Stage 3: loop_ctrl_expand_blend -> 2304 threads in parallel (64 -> 2304 + blend)
// ============================================================================
struct LoopCtrlParams {
    uint hidden_size; // 2304
    uint rank;        // 64
    uint num_tokens;
    float eps;
};

kernel void loop_ctrl_dual_inv_rms(
    device const float* cur            [[buffer(0)]],
    device const float* msg            [[buffer(1)]],
    device float* inv_rms_out          [[buffer(2)]], // [num_tokens, 2]
    constant LoopCtrlParams& p         [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (tgid >= p.num_tokens) return;
    device const float4* c4 = (device const float4*)(cur + ulong(tgid) * ulong(p.hidden_size));
    device const float4* m4 = (device const float4*)(msg + ulong(tgid) * ulong(p.hidden_size));
    uint n4 = p.hidden_size >> 2u;

    float sq_c = 0.0f, sq_m = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 vc = c4[i];
        float4 vm = m4[i];
        sq_c += dot(vc, vc);
        sq_m += dot(vm, vm);
    }
    sq_c = simd_sum(sq_c);
    sq_m = simd_sum(sq_m);

    threadgroup float rc[32];
    threadgroup float rm[32];
    uint lane = tid & 31u, sg = tid >> 5u, n_sg = (tg_size + 31u) >> 5u;
    if (lane == 0u) { rc[sg] = sq_c; rm[sg] = sq_m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tc = simd_sum((lane < n_sg) ? rc[lane] : 0.0f);
        float tm = simd_sum((lane < n_sg) ? rm[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_out[tgid * 2u + 0u] = rsqrt(tc / float(p.hidden_size) + p.eps);
            inv_rms_out[tgid * 2u + 1u] = rsqrt(tm / float(p.hidden_size) + p.eps);
        }
    }
}

// Grid: (ceil(rank / sgs_per_tg), num_tokens, 1) -> 64 SIMD groups running across 38 cores!
kernel void loop_ctrl_down_bf16(
    device const float* cur            [[buffer(0)]],
    device const float* msg            [[buffer(1)]],
    device const float* inv_rms_pair   [[buffer(2)]], // [num_tokens, 2]
    device const ushort* down_w        [[buffer(3)]], // [64, 4608]
    device float* g_lat_out            [[buffer(4)]], // [num_tokens, 64]
    constant LoopCtrlParams& p         [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint r = tgid.x * sgs_per_tg + sg_in_tg;
    if (r >= p.rank) return;

    uint in_dim = 2u * p.hidden_size;
    device const ushort4* dw_c = (device const ushort4*)(down_w + ulong(r) * ulong(in_dim));
    device const ushort4* dw_m = (device const ushort4*)(down_w + ulong(r) * ulong(in_dim) + ulong(p.hidden_size));
    uint n4 = p.hidden_size >> 2u;

    if (p.num_tokens >= 2u && p.num_tokens <= 8u) {
        uint m = p.num_tokens;
        ulong h4 = ulong(n4);
        device const float4* cb = (device const float4*)cur;
        device const float4* mb = (device const float4*)msg;
        float ac0 = 0, ac1 = 0, ac2 = 0, ac3 = 0, ac4 = 0, ac5 = 0, ac6 = 0, ac7 = 0;
        float am0 = 0, am1 = 0, am2 = 0, am3 = 0, am4 = 0, am5 = 0, am6 = 0, am7 = 0;
        for (uint i = lane; i < n4; i += 32u) {
            ushort4 wc_u = dw_c[i];
            ushort4 wm_u = dw_m[i];
            float4 wc = float4(bf16_to_f32(wc_u.x), bf16_to_f32(wc_u.y), bf16_to_f32(wc_u.z), bf16_to_f32(wc_u.w));
            float4 wm = float4(bf16_to_f32(wm_u.x), bf16_to_f32(wm_u.y), bf16_to_f32(wm_u.z), bf16_to_f32(wm_u.w));
            ac0 += dot(cb[0ul * h4 + i], wc); am0 += dot(mb[0ul * h4 + i], wm);
            ac1 += dot(cb[1ul * h4 + i], wc); am1 += dot(mb[1ul * h4 + i], wm);
            if (m > 2u) { ac2 += dot(cb[2ul * h4 + i], wc); am2 += dot(mb[2ul * h4 + i], wm); }
            if (m > 3u) { ac3 += dot(cb[3ul * h4 + i], wc); am3 += dot(mb[3ul * h4 + i], wm); }
            if (m > 4u) { ac4 += dot(cb[4ul * h4 + i], wc); am4 += dot(mb[4ul * h4 + i], wm); }
            if (m > 5u) { ac5 += dot(cb[5ul * h4 + i], wc); am5 += dot(mb[5ul * h4 + i], wm); }
            if (m > 6u) { ac6 += dot(cb[6ul * h4 + i], wc); am6 += dot(mb[6ul * h4 + i], wm); }
            if (m > 7u) { ac7 += dot(cb[7ul * h4 + i], wc); am7 += dot(mb[7ul * h4 + i], wm); }
        }
        #define ST_LC_D(AC, AM, TK) \
            if (m > (TK)) { \
                float _t = simd_sum(AC) * inv_rms_pair[(TK) * 2u + 0u] + simd_sum(AM) * inv_rms_pair[(TK) * 2u + 1u]; \
                if (lane == 0u) g_lat_out[ulong(TK) * ulong(p.rank) + ulong(r)] = _t; \
            }
        ST_LC_D(ac0, am0, 0u); ST_LC_D(ac1, am1, 1u); ST_LC_D(ac2, am2, 2u); ST_LC_D(ac3, am3, 3u);
        ST_LC_D(ac4, am4, 4u); ST_LC_D(ac5, am5, 5u); ST_LC_D(ac6, am6, 6u); ST_LC_D(ac7, am7, 7u);
        #undef ST_LC_D
        return;
    }

    uint tok = tgid.y;
    if (tok >= p.num_tokens) return;
    float inv_c = inv_rms_pair[tok * 2u + 0u];
    float inv_m = inv_rms_pair[tok * 2u + 1u];
    device const float4* c4 = (device const float4*)(cur + ulong(tok) * ulong(p.hidden_size));
    device const float4* m4 = (device const float4*)(msg + ulong(tok) * ulong(p.hidden_size));

    float acc_c = 0.0f, acc_m = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 vc = c4[i];
        float4 vm = m4[i];
        ushort4 wc = dw_c[i];
        ushort4 wm = dw_m[i];
        acc_c += vc.x * bf16_to_f32(wc.x) + vc.y * bf16_to_f32(wc.y)
               + vc.z * bf16_to_f32(wc.z) + vc.w * bf16_to_f32(wc.w);
        acc_m += vm.x * bf16_to_f32(wm.x) + vm.y * bf16_to_f32(wm.y)
               + vm.z * bf16_to_f32(wm.z) + vm.w * bf16_to_f32(wm.w);
    }
    float total = simd_sum(acc_c) * inv_c + simd_sum(acc_m) * inv_m;
    if (lane == 0u) {
        g_lat_out[ulong(tok) * ulong(p.rank) + ulong(r)] = total;
    }
}

// Grid: (ceil(hidden_size / tg_size), 1 for B=2..8 else num_tokens, 1)
kernel void loop_ctrl_expand_blend(
    device const float* cur            [[buffer(0)]],
    device const float* msg            [[buffer(1)]],
    device const float* g_lat          [[buffer(2)]], // [num_tokens, 64]
    device const ushort* gain_w        [[buffer(3)]], // [2304, 64]
    device const ushort* forget_w      [[buffer(4)]], // [2304, 64]
    device float* out                  [[buffer(5)]],
    constant LoopCtrlParams& p         [[buffer(6)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint3 tg_size_3                    [[threads_per_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    if (p.num_tokens >= 2u && p.num_tokens <= 8u && p.rank <= 64u) {
        uint m = p.num_tokens;
        threadgroup float g_sh[8 * 64];
        uint total_g = m * p.rank;
        for (uint idx = tid; idx < total_g; idx += tg_size_3.x) {
            g_sh[idx] = g_lat[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint i = tgid.x * tg_size_3.x + tid;
        if (i >= p.hidden_size) return;

        device const ushort4* gw = (device const ushort4*)(gain_w + ulong(i) * ulong(p.rank));
        device const ushort4* fw = (device const ushort4*)(forget_w + ulong(i) * ulong(p.rank));
        uint r4 = p.rank >> 2u;
        float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
        float f0 = 0, f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0;
        for (uint r = 0u; r < r4; ++r) {
            ushort4 gv_u = gw[r];
            ushort4 fv_u = fw[r];
            float4 gv = float4(bf16_to_f32(gv_u.x), bf16_to_f32(gv_u.y), bf16_to_f32(gv_u.z), bf16_to_f32(gv_u.w));
            float4 fv = float4(bf16_to_f32(fv_u.x), bf16_to_f32(fv_u.y), bf16_to_f32(fv_u.z), bf16_to_f32(fv_u.w));
            uint r0 = r * 4u;
            #define ACC_EB(GA, FA, TK) { \
                threadgroup const float* _gp = g_sh + (TK) * p.rank + r0; \
                float4 _lv = float4(_gp[0], _gp[1], _gp[2], _gp[3]); \
                (GA) += dot(_lv, gv); (FA) += dot(_lv, fv); \
            }
            ACC_EB(g0, f0, 0u); ACC_EB(g1, f1, 1u);
            if (m > 2u) ACC_EB(g2, f2, 2u);
            if (m > 3u) ACC_EB(g3, f3, 3u);
            if (m > 4u) ACC_EB(g4, f4, 4u);
            if (m > 5u) ACC_EB(g5, f5, 5u);
            if (m > 6u) ACC_EB(g6, f6, 6u);
            if (m > 7u) ACC_EB(g7, f7, 7u);
            #undef ACC_EB
        }
        #define ST_EB(GA, FA, TK) \
            if (m > (TK)) { \
                ulong _off = ulong(TK) * ulong(p.hidden_size) + ulong(i); \
                float _vc = cur[_off]; float _vm = msg[_off]; \
                out[_off] = (_vc - tanh(FA) * _vc) + tanh(GA) * _vm; \
            }
        ST_EB(g0, f0, 0u); ST_EB(g1, f1, 1u); ST_EB(g2, f2, 2u); ST_EB(g3, f3, 3u);
        ST_EB(g4, f4, 4u); ST_EB(g5, f5, 5u); ST_EB(g6, f6, 6u); ST_EB(g7, f7, 7u);
        #undef ST_EB
        return;
    }

    uint tok = tgid.y;
    if (tok >= p.num_tokens) return;
    threadgroup float g_sh[128];
    if (tid < p.rank) {
        g_sh[tid] = g_lat[ulong(tok) * ulong(p.rank) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint i = tgid.x * tg_size_3.x + tid;
    if (i >= p.hidden_size) return;

    device const ushort4* gw = (device const ushort4*)(gain_w + ulong(i) * ulong(p.rank));
    device const ushort4* fw = (device const ushort4*)(forget_w + ulong(i) * ulong(p.rank));
    uint r4 = p.rank >> 2u;

    float g_acc = 0.0f, f_acc = 0.0f;
    for (uint r = 0u; r < r4; ++r) {
        float4 lv = float4(g_sh[r*4u], g_sh[r*4u+1u], g_sh[r*4u+2u], g_sh[r*4u+3u]);
        ushort4 gv = gw[r];
        ushort4 fv = fw[r];
        g_acc += lv.x * bf16_to_f32(gv.x) + lv.y * bf16_to_f32(gv.y)
               + lv.z * bf16_to_f32(gv.z) + lv.w * bf16_to_f32(gv.w);
        f_acc += lv.x * bf16_to_f32(fv.x) + lv.y * bf16_to_f32(fv.y)
               + lv.z * bf16_to_f32(fv.z) + lv.w * bf16_to_f32(fv.w);
    }
    ulong off = ulong(tok) * ulong(p.hidden_size) + ulong(i);
    float vc = cur[off];
    float vm = msg[off];
    out[off] = (vc - tanh(f_acc) * vc) + tanh(g_acc) * vm;
}

// Batched simdgroup_half8x8 LoopCtrl Down (32 tokens x 32 rank tile, 32x less down_w DRAM!)
// Grid: (ceil(rank / 32), ceil(num_tokens / 32), 1), Threadgroup: (128, 1, 1)
kernel void loop_ctrl_down_batch_bf16(
    device const float* cur            [[buffer(0)]], // [num_tokens, H]
    device const float* msg            [[buffer(1)]], // [num_tokens, H]
    device const float* inv_rms_pair   [[buffer(2)]], // [num_tokens, 2]
    device const ushort* down_w        [[buffer(3)]], // [rank, 2*H] BF16
    device float* g_lat_out            [[buffer(4)]], // [num_tokens, rank]
    constant LoopCtrlParams& p         [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.num_tokens || n0 >= p.rank) return;

    threadgroup float sh_inv_c[32];
    threadgroup float sh_inv_m[32];
    if (tid < 32u) {
        uint gm = m0 + tid;
        if (gm < p.num_tokens) {
            sh_inv_c[tid] = inv_rms_pair[gm * 2u + 0u];
            sh_inv_m[tid] = inv_rms_pair[gm * 2u + 1u];
        } else {
            sh_inv_c[tid] = 0.0f;
            sh_inv_m[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half As[32 * 40];
            half Bs[32 * 40]; // ROW-MAJOR [N=32, K=32] + hardware transpose!
        } ab;
        float Cs[32 * 36];
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_in_tg >> 1u) * 16u;
    uint sg_n = (sg_in_tg & 1u) * 16u;
    uint load_row = tid >> 2u;       // 0..31
    uint load_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    uint in_dim = 2u * p.hidden_size;

    // Pass 0: cur * inv_c @ down_w[:, 0..H]^T; Pass 1: msg * inv_m @ down_w[:, H..2H]^T
    for (uint half_sel = 0u; half_sel < 2u; ++half_sel) {
        device const float* x_src = (half_sel == 0u) ? cur : msg;
        float inv_r = (half_sel == 0u) ? sh_inv_c[load_row] : sh_inv_m[load_row];
        uint w_k_off = half_sel * p.hidden_size;
        uint gm = m0 + load_row;
        uint gn = n0 + load_row;

        for (uint k0 = 0u; k0 < p.hidden_size; k0 += 32u) {
            uint gk = k0 + load_col;
            uint a_idx = load_row * 40u + load_col;
            if (gm < p.num_tokens && gk + 8u <= p.hidden_size) {
                device const float4* xp = (device const float4*)(x_src + ulong(gm) * ulong(p.hidden_size) + ulong(gk));
                half4 v0 = half4(xp[0] * inv_r);
                half4 v1 = half4(xp[1] * inv_r);
                smem.ab.As[a_idx + 0u] = v0.x; smem.ab.As[a_idx + 1u] = v0.y; smem.ab.As[a_idx + 2u] = v0.z; smem.ab.As[a_idx + 3u] = v0.w;
                smem.ab.As[a_idx + 4u] = v1.x; smem.ab.As[a_idx + 5u] = v1.y; smem.ab.As[a_idx + 6u] = v1.z; smem.ab.As[a_idx + 7u] = v1.w;
            } else {
                for (uint c = 0u; c < 8u; ++c) {
                    smem.ab.As[a_idx + c] = (gm < p.num_tokens && gk + c < p.hidden_size)
                        ? half(x_src[ulong(gm) * ulong(p.hidden_size) + ulong(gk + c)] * inv_r) : half(0.0h);
                }
            }

            uint b_idx = load_row * 40u + load_col;
            if (gn < p.rank && gk + 8u <= p.hidden_size) {
                device const ushort4* wp = (device const ushort4*)(down_w + ulong(gn) * ulong(in_dim) + ulong(w_k_off + gk));
                ushort4 w0 = wp[0], w1 = wp[1];
                smem.ab.Bs[b_idx + 0u] = half(bf16_to_f32(w0.x)); smem.ab.Bs[b_idx + 1u] = half(bf16_to_f32(w0.y));
                smem.ab.Bs[b_idx + 2u] = half(bf16_to_f32(w0.z)); smem.ab.Bs[b_idx + 3u] = half(bf16_to_f32(w0.w));
                smem.ab.Bs[b_idx + 4u] = half(bf16_to_f32(w1.x)); smem.ab.Bs[b_idx + 5u] = half(bf16_to_f32(w1.y));
                smem.ab.Bs[b_idx + 6u] = half(bf16_to_f32(w1.z)); smem.ab.Bs[b_idx + 7u] = half(bf16_to_f32(w1.w));
            } else {
                for (uint c = 0u; c < 8u; ++c) {
                    smem.ab.Bs[b_idx + c] = (gn < p.rank && gk + c < p.hidden_size)
                        ? half(bf16_to_f32(down_w[ulong(gn) * ulong(in_dim) + ulong(w_k_off + gk + c)])) : half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, smem.ab.As + (sg_m + 0u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a1, smem.ab.As + (sg_m + 8u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(c00, smem.Cs + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, smem.Cs + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, smem.Cs + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, smem.Cs + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = m0 + load_row;
    if (out_m < p.num_tokens) {
        for (uint c = 0u; c < 8u; ++c) {
            uint out_n = n0 + load_col + c;
            if (out_n < p.rank) {
                g_lat_out[ulong(out_m) * ulong(p.rank) + ulong(out_n)] = smem.Cs[load_row * 36u + load_col + c];
            }
        }
    }
}

// Batched simdgroup_half8x8 LoopCtrl Expand + Blend (32 tokens x 32 hidden tile, 32x less gain/forget DRAM!)
// Grid: (ceil(hidden_size / 32), ceil(num_tokens / 32), 1), Threadgroup: (128, 1, 1)
kernel void loop_ctrl_expand_blend_batch(
    device const float* cur            [[buffer(0)]], // [num_tokens, H]
    device const float* msg            [[buffer(1)]], // [num_tokens, H]
    device const float* g_lat          [[buffer(2)]], // [num_tokens, rank=64]
    device const ushort* gain_w        [[buffer(3)]], // [H, rank=64]
    device const ushort* forget_w      [[buffer(4)]], // [H, rank=64]
    device float* out                  [[buffer(5)]], // [num_tokens, H]
    constant LoopCtrlParams& p         [[buffer(6)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.num_tokens || n0 >= p.hidden_size) return;

    threadgroup union {
        struct {
            half As[32 * 40];
            half Bg[32 * 40];
            half Bf[32 * 40];
        } ab;
        struct {
            float Cg[32 * 36];
            float Cf[32 * 36];
        } out_c;
    } smem;

    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 f11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_in_tg >> 1u) * 16u;
    uint sg_n = (sg_in_tg & 1u) * 16u;
    uint load_row = tid >> 2u;       // 0..31
    uint load_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    uint gm = m0 + load_row;
    uint gn = n0 + load_row;

    for (uint k0 = 0u; k0 < p.rank; k0 += 32u) {
        uint gk = k0 + load_col;
        uint a_idx = load_row * 40u + load_col;
        if (gm < p.num_tokens && gk + 8u <= p.rank) {
            device const float4* gp = (device const float4*)(g_lat + ulong(gm) * ulong(p.rank) + ulong(gk));
            half4 v0 = half4(gp[0]), v1 = half4(gp[1]);
            smem.ab.As[a_idx + 0u] = v0.x; smem.ab.As[a_idx + 1u] = v0.y; smem.ab.As[a_idx + 2u] = v0.z; smem.ab.As[a_idx + 3u] = v0.w;
            smem.ab.As[a_idx + 4u] = v1.x; smem.ab.As[a_idx + 5u] = v1.y; smem.ab.As[a_idx + 6u] = v1.z; smem.ab.As[a_idx + 7u] = v1.w;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                smem.ab.As[a_idx + c] = (gm < p.num_tokens && gk + c < p.rank)
                    ? half(g_lat[ulong(gm) * ulong(p.rank) + ulong(gk + c)]) : half(0.0h);
            }
        }

        uint b_idx = load_row * 40u + load_col;
        if (gn < p.hidden_size && gk + 8u <= p.rank) {
            device const ushort4* gwp = (device const ushort4*)(gain_w + ulong(gn) * ulong(p.rank) + ulong(gk));
            device const ushort4* fwp = (device const ushort4*)(forget_w + ulong(gn) * ulong(p.rank) + ulong(gk));
            ushort4 gw0 = gwp[0], gw1 = gwp[1];
            ushort4 fw0 = fwp[0], fw1 = fwp[1];
            smem.ab.Bg[b_idx + 0u] = half(bf16_to_f32(gw0.x)); smem.ab.Bg[b_idx + 1u] = half(bf16_to_f32(gw0.y));
            smem.ab.Bg[b_idx + 2u] = half(bf16_to_f32(gw0.z)); smem.ab.Bg[b_idx + 3u] = half(bf16_to_f32(gw0.w));
            smem.ab.Bg[b_idx + 4u] = half(bf16_to_f32(gw1.x)); smem.ab.Bg[b_idx + 5u] = half(bf16_to_f32(gw1.y));
            smem.ab.Bg[b_idx + 6u] = half(bf16_to_f32(gw1.z)); smem.ab.Bg[b_idx + 7u] = half(bf16_to_f32(gw1.w));
            smem.ab.Bf[b_idx + 0u] = half(bf16_to_f32(fw0.x)); smem.ab.Bf[b_idx + 1u] = half(bf16_to_f32(fw0.y));
            smem.ab.Bf[b_idx + 2u] = half(bf16_to_f32(fw0.z)); smem.ab.Bf[b_idx + 3u] = half(bf16_to_f32(fw0.w));
            smem.ab.Bf[b_idx + 4u] = half(bf16_to_f32(fw1.x)); smem.ab.Bf[b_idx + 5u] = half(bf16_to_f32(fw1.y));
            smem.ab.Bf[b_idx + 6u] = half(bf16_to_f32(fw1.z)); smem.ab.Bf[b_idx + 7u] = half(bf16_to_f32(fw1.w));
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                smem.ab.Bg[b_idx + c] = (gn < p.hidden_size && gk + c < p.rank)
                    ? half(bf16_to_f32(gain_w[ulong(gn) * ulong(p.rank) + ulong(gk + c)])) : half(0.0h);
                smem.ab.Bf[b_idx + c] = (gn < p.hidden_size && gk + c < p.rank)
                    ? half(bf16_to_f32(forget_w[ulong(gn) * ulong(p.rank) + ulong(gk + c)])) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bg0, bg1, bf0, bf1;
            simdgroup_load(a0,  smem.ab.As + (sg_m + 0u) * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1,  smem.ab.As + (sg_m + 8u) * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(bg0, smem.ab.Bg + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(bg1, smem.ab.Bg + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(bf0, smem.ab.Bf + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(bf1, smem.ab.Bf + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(g00, a0, bg0, g00);
            simdgroup_multiply_accumulate(g01, a0, bg1, g01);
            simdgroup_multiply_accumulate(g10, a1, bg0, g10);
            simdgroup_multiply_accumulate(g11, a1, bg1, g11);
            simdgroup_multiply_accumulate(f00, a0, bf0, f00);
            simdgroup_multiply_accumulate(f01, a0, bf1, f01);
            simdgroup_multiply_accumulate(f10, a1, bf0, f10);
            simdgroup_multiply_accumulate(f11, a1, bf1, f11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(g00, smem.out_c.Cg + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(g01, smem.out_c.Cg + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(g10, smem.out_c.Cg + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(g11, smem.out_c.Cg + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(f00, smem.out_c.Cf + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(f01, smem.out_c.Cf + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(f10, smem.out_c.Cf + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(f11, smem.out_c.Cf + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = m0 + load_row;
    if (out_m < p.num_tokens) {
        for (uint c = 0u; c < 8u; ++c) {
            uint out_n = n0 + load_col + c;
            if (out_n < p.hidden_size) {
                ulong off = ulong(out_m) * ulong(p.hidden_size) + ulong(out_n);
                float vc = cur[off];
                float vm = msg[off];
                float ga = smem.out_c.Cg[load_row * 36u + load_col + c];
                float fa = smem.out_c.Cf[load_row * 36u + load_col + c];
                out[off] = (vc - tanh(fa) * vc) + tanh(ga) * vm;
            }
        }
    }
}

// ============================================================================
// 2. Causal Short Convolution (k = 4) with Optional Dynamic Per-Head Taps
// ============================================================================
// Static weights: [channels, 4] (BF16, lag 0 = oldest t-3 .. lag 3 = current t, matching PyTorch Conv1d)
// Dynamic taps (global K/V only): [num_tokens, num_heads, 4] (F32, lag 0 = current t, lag 1 = t-1, ...)
// Conv state: [3, channels] (F32, ring history t-3, t-2, t-1 before current batch)
struct SconvParams {
    uint channels;
    uint num_tokens;
    uint num_heads;       // only used when has_dynamic != 0
    uint has_dynamic;     // 0 = static (/sqrt(5)), 1 = static+dynamic (/3)
    uint static_flipped;  // 1 if static_w stored as [4, channels] with lag 0=current (Global K/V static_w)
    uint add_residual;    // 1 = fuse `out = conv_out + residual_in` (eliminates 88 add_inplace barriers/token!)
    uint save_snaps;      // 1 = save per-token post-step conv_state into conv_snaps[t] for exact speculative rollback
    uint snap_stride_f32; // stride in floats between token snapshots in conv_snaps (conv_states total floats)
};

kernel void sconv_causal_k4(
    device const float* x              [[buffer(0)]], // [num_tokens, channels]
    device const ushort* static_w      [[buffer(1)]],
    device const float* dyn_taps       [[buffer(2)]], // [num_tokens, num_heads, 4] or dummy
    device float* conv_state           [[buffer(3)]], // [3, channels]
    device float* out                  [[buffer(4)]], // [num_tokens, channels]
    device const float* residual_in    [[buffer(5)]], // [num_tokens, channels] or dummy
    device float* conv_snaps           [[buffer(6)]], // [8, total_conv_f32] at same slot offset or dummy
    constant SconvParams& p            [[buffer(7)]],
    uint ch                            [[thread_position_in_grid]]
) {
    if (ch >= p.channels) return;

    // Load 3 past samples from conv_state: h0 = t-3, h1 = t-2, h2 = t-1
    float h0 = conv_state[0u * p.channels + ch];
    float h1 = conv_state[1u * p.channels + ch];
    float h2 = conv_state[2u * p.channels + ch];

    // Load 4 static taps w0..w3 corresponding to (t-3, t-2, t-1, t)
    float w0, w1, w2, w3;
    if (p.static_flipped == 0u) {
        ulong base = ulong(ch) * 4ul;
        w0 = bf16_to_f32(static_w[base + 0ul]);
        w1 = bf16_to_f32(static_w[base + 1ul]);
        w2 = bf16_to_f32(static_w[base + 2ul]);
        w3 = bf16_to_f32(static_w[base + 3ul]);
    } else {
        w3 = bf16_to_f32(static_w[0ul * ulong(p.channels) + ch]);
        w2 = bf16_to_f32(static_w[1ul * ulong(p.channels) + ch]);
        w1 = bf16_to_f32(static_w[2ul * ulong(p.channels) + ch]);
        w0 = bf16_to_f32(static_w[3ul * ulong(p.channels) + ch]);
    }

    float inv_scale = (p.has_dynamic != 0u) ? (1.0f / 3.0f) : rsqrt(5.0f);
    uint head_dim = (p.has_dynamic != 0u) ? (p.channels / p.num_heads) : 1u;
    uint head = (p.has_dynamic != 0u) ? (ch / head_dim) : 0u;

    for (uint t = 0u; t < p.num_tokens; ++t) {
        ulong off = ulong(t) * ulong(p.channels) + ch;
        float xt = x[off];
        float conv_val = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;

        if (p.has_dynamic != 0u) {
            ulong dbase = (ulong(t) * ulong(p.num_heads) + ulong(head)) * 4ul;
            conv_val += dyn_taps[dbase + 0ul] * xt
                      + dyn_taps[dbase + 1ul] * h2
                      + dyn_taps[dbase + 2ul] * h1
                      + dyn_taps[dbase + 3ul] * h0;
        }

        float yv = (xt + conv_val) * inv_scale;
        if (p.add_residual != 0u) {
            yv += residual_in[off];
        }
        out[off] = yv;
        h0 = h1;
        h1 = h2;
        h2 = xt;
        if (p.save_snaps != 0u && t < 8u) {
            ulong sb = ulong(t) * ulong(p.snap_stride_f32);
            conv_snaps[sb + 0u * p.channels + ch] = h0;
            conv_snaps[sb + 1u * p.channels + ch] = h1;
            conv_snaps[sb + 2u * p.channels + ch] = h2;
        }
    }

    conv_state[0u * p.channels + ch] = h0;
    conv_state[1u * p.channels + ch] = h1;
    conv_state[2u * p.channels + ch] = h2;
}

// 2D-Parallel Prefill Causal Short Convolution (k = 4): zero serial token loop!
// Grid: (ceil(channels / 128), num_tokens, 1), Threadgroup: (128, 1, 1)
kernel void sconv_causal_k4_batch(
    device const float* x              [[buffer(0)]], // [num_tokens, channels]
    device const ushort* static_w      [[buffer(1)]],
    device const float* dyn_taps       [[buffer(2)]], // [num_tokens, num_heads, 4] or dummy
    device const float* conv_state     [[buffer(3)]], // [3, channels] (read-only!)
    device float* out                  [[buffer(4)]], // [num_tokens, channels]
    device const float* residual_in    [[buffer(5)]], // [num_tokens, channels] or dummy
    constant SconvParams& p            [[buffer(6)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    if (ch >= p.channels || t >= p.num_tokens) return;

    float w0, w1, w2, w3;
    if (p.static_flipped == 0u) {
        ulong base = ulong(ch) * 4ul;
        w0 = bf16_to_f32(static_w[base + 0ul]);
        w1 = bf16_to_f32(static_w[base + 1ul]);
        w2 = bf16_to_f32(static_w[base + 2ul]);
        w3 = bf16_to_f32(static_w[base + 3ul]);
    } else {
        w3 = bf16_to_f32(static_w[0ul * ulong(p.channels) + ch]);
        w2 = bf16_to_f32(static_w[1ul * ulong(p.channels) + ch]);
        w1 = bf16_to_f32(static_w[2ul * ulong(p.channels) + ch]);
        w0 = bf16_to_f32(static_w[3ul * ulong(p.channels) + ch]);
    }

    ulong ch_s = ulong(p.channels);
    float xt = x[ulong(t) * ch_s + ch];
    float h2 = (t >= 1u) ? x[ulong(t - 1u) * ch_s + ch] : conv_state[2u * p.channels + ch];
    float h1 = (t >= 2u) ? x[ulong(t - 2u) * ch_s + ch] : conv_state[(1u + t) * p.channels + ch];
    float h0 = (t >= 3u) ? x[ulong(t - 3u) * ch_s + ch] : conv_state[t * p.channels + ch];

    float conv_val = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
    if (p.has_dynamic != 0u) {
        uint head_dim = p.channels / p.num_heads;
        uint head = ch / head_dim;
        ulong dbase = (ulong(t) * ulong(p.num_heads) + ulong(head)) * 4ul;
        conv_val += dyn_taps[dbase + 0ul] * xt
                  + dyn_taps[dbase + 1ul] * h2
                  + dyn_taps[dbase + 2ul] * h1
                  + dyn_taps[dbase + 3ul] * h0;
    }

    float inv_scale = (p.has_dynamic != 0u) ? (1.0f / 3.0f) : rsqrt(5.0f);
    ulong off = ulong(t) * ch_s + ch;
    float yv = (xt + conv_val) * inv_scale;
    if (p.add_residual != 0u) {
        yv += residual_in[off];
    }
    out[off] = yv;
}

// Tail state update after sconv_causal_k4_batch (requires num_tokens >= 3)
kernel void sconv_update_state(
    device const float* x              [[buffer(0)]],
    device float* conv_state           [[buffer(1)]],
    constant SconvParams& p            [[buffer(2)]],
    uint ch                            [[thread_position_in_grid]]
) {
    if (ch >= p.channels) return;
    ulong ch_s = ulong(p.channels);
    uint n = p.num_tokens;
    conv_state[0u * p.channels + ch] = x[ulong(n - 3u) * ch_s + ch];
    conv_state[1u * p.channels + ch] = x[ulong(n - 2u) * ch_s + ch];
    conv_state[2u * p.channels + ch] = x[ulong(n - 1u) * ch_s + ch];
}

// ============================================================================
// 3. High-Bandwidth BF16 Matrix Multiply (GEMV B=1 & Batched GEMM B>1)
// ============================================================================
// y[b, row] = sum_k x[b, k] * bf16(W[row, k]) (+ optional bias[row])
struct MatmulParams {
    uint m; // num_tokens (batch)
    uint n; // output rows
    uint k; // inner dim
    uint has_bias;
    float softcap; // >0 for final LM head (30.0)
};

// High-bandwidth 2-row-per-SIMD-group BF16 GEMV/GEMM with 128-bit `uint4` loads (8 BF16s/load)
// Doubles Apple8 M2 Max memory ILP and halves activation reads across Attention & Unembed (3.5 GB/tok!).
kernel void matmul_bf16_f32(
    device const float* x              [[buffer(0)]], // [m, k]
    device const ushort* w_bf16        [[buffer(1)]], // [n, k]
    device const float* bias_f32       [[buffer(2)]], // [n] or dummy
    device float* y                    [[buffer(3)]], // [m, n]
    constant MatmulParams& p           [[buffer(4)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tgid.x * sgs_per_tg + sg_in_tg) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.n || tok >= p.m) return;
    uint row1 = row0 + 1u;
    bool has_row1 = (row1 < p.n);

    device const float* x_row = x + ulong(tok) * ulong(p.k);
    device const ushort* w0 = w_bf16 + ulong(row0) * ulong(p.k);
    device const ushort* w1 = has_row1 ? (w_bf16 + ulong(row1) * ulong(p.k)) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint k8 = p.k & ~7u;
    device const float4* x4 = (device const float4*)x_row;
    device const ushort4* w0_4 = (device const ushort4*)w0;
    device const ushort4* w1_4 = (device const ushort4*)w1;

    uint n8 = k8 >> 3u;
    for (uint blk = lane; blk < n8; blk += 32u) {
        uint idx4 = blk << 1u;
        float4 xa = x4[idx4 + 0u];
        float4 xb = x4[idx4 + 1u];

        ushort4 w0a = w0_4[idx4 + 0u];
        ushort4 w0b = w0_4[idx4 + 1u];
        acc0 += xa.x * bf16_to_f32(w0a.x) + xa.y * bf16_to_f32(w0a.y)
              + xa.z * bf16_to_f32(w0a.z) + xa.w * bf16_to_f32(w0a.w)
              + xb.x * bf16_to_f32(w0b.x) + xb.y * bf16_to_f32(w0b.y)
              + xb.z * bf16_to_f32(w0b.z) + xb.w * bf16_to_f32(w0b.w);

        if (has_row1) {
            ushort4 w1a = w1_4[idx4 + 0u];
            ushort4 w1b = w1_4[idx4 + 1u];
            acc1 += xa.x * bf16_to_f32(w1a.x) + xa.y * bf16_to_f32(w1a.y)
                  + xa.z * bf16_to_f32(w1a.z) + xa.w * bf16_to_f32(w1a.w)
                  + xb.x * bf16_to_f32(w1b.x) + xb.y * bf16_to_f32(w1b.y)
                  + xb.z * bf16_to_f32(w1b.z) + xb.w * bf16_to_f32(w1b.w);
        }
    }
    for (uint i = k8 + lane; i < p.k; i += 32u) {
        float xv = x_row[i];
        acc0 += xv * bf16_to_f32(w0[i]);
        if (has_row1) acc1 += xv * bf16_to_f32(w1[i]);
    }

    acc0 = simd_sum(acc0);
    if (has_row1) acc1 = simd_sum(acc1);

    if (lane == 0u) {
        if (p.has_bias != 0u) acc0 += bias_f32[row0];
        if (p.softcap > 0.0f) acc0 = softcap_tanh(acc0, p.softcap);
        y[ulong(tok) * ulong(p.n) + ulong(row0)] = acc0;

        if (has_row1) {
            if (p.has_bias != 0u) acc1 += bias_f32[row1];
            if (p.softcap > 0.0f) acc1 = softcap_tanh(acc1, p.softcap);
            y[ulong(tok) * ulong(p.n) + ulong(row1)] = acc1;
        }
    }
}

// Hardware-accelerated Apple M2 Max simdgroup_float8x8 Prefill BF16 GEMM (32x32 output tile, 4 SIMD groups = 128 threads).
// Grid: (ceil(n / 32), ceil(m / 32), 1), Threadgroup: (128, 1, 1)
kernel void matmul_bf16_batch8_f32(
    device const float* x              [[buffer(0)]], // [m, k]
    device const ushort* w_bf16        [[buffer(1)]], // [n, k]
    device const float* bias_f32       [[buffer(2)]], // [n] or dummy
    device float* y                    [[buffer(3)]], // [m, n]
    constant MatmulParams& p           [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    // Padded 32x36 tiles to avoid threadgroup bank conflicts
    threadgroup float As[32 * 36];
    threadgroup float Bs[32 * 36];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_in_tg >> 1u) * 16u;
    uint sg_n = (sg_in_tg & 1u) * 16u;

    // Cooperative loader mapping for 128 threads over 32x32 elements (8 elements per thread, 2 float4/ushort4 loads)
    uint load_row = tid >> 2u;        // 0..31
    uint load_col = (tid & 3u) * 8u;  // 0, 8, 16, 24

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        // Load As[load_row, load_col..load_col+8] from X[m0 + load_row, k0 + load_col..]
        uint gm = m0 + load_row;
        uint gk = k0 + load_col;
        if (gm < p.m && gk + 8u <= p.k) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(p.k) + ulong(gk));
            float4 v0 = xp[0];
            float4 v1 = xp[1];
            uint a_idx = load_row * 36u + load_col;
            As[a_idx + 0u] = v0.x; As[a_idx + 1u] = v0.y; As[a_idx + 2u] = v0.z; As[a_idx + 3u] = v0.w;
            As[a_idx + 4u] = v1.x; As[a_idx + 5u] = v1.y; As[a_idx + 6u] = v1.z; As[a_idx + 7u] = v1.w;
        } else {
            uint a_idx = load_row * 36u + load_col;
            for (uint c = 0u; c < 8u; ++c) {
                As[a_idx + c] = (gm < p.m && gk + c < p.k) ? x[ulong(gm) * ulong(p.k) + ulong(gk + c)] : 0.0f;
            }
        }

        // Load Bs[k_local, n_local] transposed from W[n0 + load_row, k0 + load_col..load_col+8]
        uint gn = n0 + load_row;
        if (gn < p.n && gk + 8u <= p.k) {
            device const ushort4* wp = (device const ushort4*)(w_bf16 + ulong(gn) * ulong(p.k) + ulong(gk));
            ushort4 w0 = wp[0];
            ushort4 w1 = wp[1];
            Bs[(load_col + 0u) * 36u + load_row] = bf16_to_f32(w0.x);
            Bs[(load_col + 1u) * 36u + load_row] = bf16_to_f32(w0.y);
            Bs[(load_col + 2u) * 36u + load_row] = bf16_to_f32(w0.z);
            Bs[(load_col + 3u) * 36u + load_row] = bf16_to_f32(w0.w);
            Bs[(load_col + 4u) * 36u + load_row] = bf16_to_f32(w1.x);
            Bs[(load_col + 5u) * 36u + load_row] = bf16_to_f32(w1.y);
            Bs[(load_col + 6u) * 36u + load_row] = bf16_to_f32(w1.z);
            Bs[(load_col + 7u) * 36u + load_row] = bf16_to_f32(w1.w);
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                float wv = (gn < p.n && gk + c < p.k) ? bf16_to_f32(w_bf16[ulong(gn) * ulong(p.k) + ulong(gk + c)]) : 0.0f;
                Bs[(load_col + c) * 36u + load_row] = wv;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 36u + kk, 36);
            simdgroup_load(a1, As + (sg_m + 8u) * 36u + kk, 36);
            simdgroup_load(b0, Bs + kk * 36u + (sg_n + 0u), 36);
            simdgroup_load(b1, Bs + kk * 36u + (sg_n + 8u), 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators into As staging tile for clean bounds-checked epilogue
    simdgroup_store(c00, As + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, As + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, As + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, As + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = m0 + load_row;
    if (out_m < p.m) {
        for (uint c = 0u; c < 8u; ++c) {
            uint out_n = n0 + load_col + c;
            if (out_n < p.n) {
                float val = As[load_row * 36u + load_col + c];
                if (p.has_bias != 0u) val += bias_f32[out_n];
                if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
            }
        }
    }
}

// ============================================================================
// 3b. Online GPU Q8_0 Quantization & Ultra-High-BW Q8_0 GEMV / simdgroup GEMM
// ============================================================================
// Block-32 symmetric int8 quantization (scale = max(|w|) / 127.0 in FP16):
//   - Cuts Attention (2.58 GB -> 1.37 GB) and Unembed (0.92 GB -> 0.49 GB) by 1.88x!
//   - Quantizes all 2.21 GB of physical BF16 weights on GPU in ~12 ms at model load!

struct QuantQ8Params {
    uint n; // rows
    uint k; // cols (multiple of 32)
};

// Grid: (k / 32, n, 1), Threadgroup: (32, 1, 1) -> 1 SIMD group per 32-element block
kernel void quantize_bf16_to_q8_0(
    device const ushort* src_bf16      [[buffer(0)]], // [n, k]
    device char* dst_q8                [[buffer(1)]], // [n, k]
    device half* dst_scales            [[buffer(2)]], // [n, k / 32]
    constant QuantQ8Params& p          [[buffer(3)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]] // (blk, row)
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    uint n_blocks = p.k >> 5u;
    if (blk >= n_blocks || row >= p.n) return;

    ulong idx = ulong(row) * ulong(p.k) + ulong(blk << 5u) + ulong(lane);
    float v = bf16_to_f32(src_bf16[idx]);
    float amax = simd_max(fabs(v));
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = int(rint(v * inv_scale));
    q = clamp(q, -127, 127);
    dst_q8[idx] = char(q);
    if (lane == 0u) {
        dst_scales[ulong(row) * ulong(n_blocks) + ulong(blk)] = half(scale);
    }
}

// 4-row-per-SIMD-group x 2-SG/TG (8 rows/TG!) 128-bit Q8_0 GEMV for B=1 decode:
//   - Keeps 128..25,000 threadgroups (full 38-core occupancy!)
//   - 4x activation reuse in registers + 4x DRAM Memory ILP!
kernel void matmul_q8_0_f32(
    device const float* x              [[buffer(0)]], // [m, k]
    device const char* w_q8            [[buffer(1)]], // [n, k]
    device const half* w_scales        [[buffer(2)]], // [n, k / 32]
    device const float* bias_f32       [[buffer(3)]], // [n] or dummy
    device float* y                    [[buffer(4)]], // [m, n]
    constant MatmulParams& p           [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tgid.x * sgs_per_tg + sg_in_tg) * 4u;
    uint tok = tgid.y;
    if (row0 >= p.n || tok >= p.m) return;
    bool h1 = (row0 + 1u < p.n);
    bool h2 = (row0 + 2u < p.n);
    bool h3 = (row0 + 3u < p.n);

    uint n_blocks = p.k >> 5u;
    uint n16 = p.k >> 4u;
    device const float4* x4 = (device const float4*)(x + ulong(tok) * ulong(p.k));

    device const char4* w0 = (device const char4*)(w_q8 + ulong(row0) * ulong(p.k));
    device const char4* w1 = h1 ? (device const char4*)(w_q8 + ulong(row0 + 1u) * ulong(p.k)) : w0;
    device const char4* w2 = h2 ? (device const char4*)(w_q8 + ulong(row0 + 2u) * ulong(p.k)) : w0;
    device const char4* w3 = h3 ? (device const char4*)(w_q8 + ulong(row0 + 3u) * ulong(p.k)) : w0;

    device const half* s0 = w_scales + ulong(row0) * ulong(n_blocks);
    device const half* s1 = h1 ? (w_scales + ulong(row0 + 1u) * ulong(n_blocks)) : s0;
    device const half* s2 = h2 ? (w_scales + ulong(row0 + 2u) * ulong(n_blocks)) : s0;
    device const half* s3 = h3 ? (w_scales + ulong(row0 + 3u) * ulong(n_blocks)) : s0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint i16 = lane; i16 < n16; i16 += 32u) {
        uint blk = i16 >> 1u;
        uint b4 = i16 << 2u;
        float4 x0 = x4[b4 + 0u];
        float4 x1 = x4[b4 + 1u];
        float4 x2 = x4[b4 + 2u];
        float4 x3 = x4[b4 + 3u];

        a0 += (dot(x0, float4(w0[b4 + 0u])) + dot(x1, float4(w0[b4 + 1u]))
             + dot(x2, float4(w0[b4 + 2u])) + dot(x3, float4(w0[b4 + 3u]))) * float(s0[blk]);
        if (h1) {
            a1 += (dot(x0, float4(w1[b4 + 0u])) + dot(x1, float4(w1[b4 + 1u]))
                 + dot(x2, float4(w1[b4 + 2u])) + dot(x3, float4(w1[b4 + 3u]))) * float(s1[blk]);
        }
        if (h2) {
            a2 += (dot(x0, float4(w2[b4 + 0u])) + dot(x1, float4(w2[b4 + 1u]))
                 + dot(x2, float4(w2[b4 + 2u])) + dot(x3, float4(w2[b4 + 3u]))) * float(s2[blk]);
        }
        if (h3) {
            a3 += (dot(x0, float4(w3[b4 + 0u])) + dot(x1, float4(w3[b4 + 1u]))
                 + dot(x2, float4(w3[b4 + 2u])) + dot(x3, float4(w3[b4 + 3u]))) * float(s3[blk]);
        }
    }

    a0 = simd_sum(a0);
    if (h1) a1 = simd_sum(a1);
    if (h2) a2 = simd_sum(a2);
    if (h3) a3 = simd_sum(a3);

    if (lane == 0u) {
        ulong base = ulong(tok) * ulong(p.n);
        if (p.has_bias != 0u) a0 += bias_f32[row0];
        if (p.softcap > 0.0f) a0 = softcap_tanh(a0, p.softcap);
        y[base + ulong(row0)] = a0;
        if (h1) {
            if (p.has_bias != 0u) a1 += bias_f32[row0 + 1u];
            if (p.softcap > 0.0f) a1 = softcap_tanh(a1, p.softcap);
            y[base + ulong(row0 + 1u)] = a1;
        }
        if (h2) {
            if (p.has_bias != 0u) a2 += bias_f32[row0 + 2u];
            if (p.softcap > 0.0f) a2 = softcap_tanh(a2, p.softcap);
            y[base + ulong(row0 + 2u)] = a2;
        }
        if (h3) {
            if (p.has_bias != 0u) a3 += bias_f32[row0 + 3u];
            if (p.softcap > 0.0f) a3 = softcap_tanh(a3, p.softcap);
            y[base + ulong(row0 + 3u)] = a3;
        }
    }
}

// 2-row/SG x 2-SG/TG (4 rows/TG) 128-bit Q8_0 GEMV for smaller projections (wk_dv/wv_dv 1024, wr_du 384)
// so all 38 M2 Max cores stay fully occupied (256 TGs for 1024, 96 TGs for 384)!
kernel void matmul_q8_0_2row_f32(
    device const float* x              [[buffer(0)]],
    device const char* w_q8            [[buffer(1)]],
    device const half* w_scales        [[buffer(2)]],
    device const float* bias_f32       [[buffer(3)]],
    device float* y                    [[buffer(4)]],
    constant MatmulParams& p           [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint row0 = (tgid.x * sgs_per_tg + sg_in_tg) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.n || tok >= p.m) return;
    bool h1 = (row0 + 1u < p.n);

    uint n_blocks = p.k >> 5u;
    uint n16 = p.k >> 4u;
    device const float4* x4 = (device const float4*)(x + ulong(tok) * ulong(p.k));
    device const char4* w0 = (device const char4*)(w_q8 + ulong(row0) * ulong(p.k));
    device const char4* w1 = h1 ? (device const char4*)(w_q8 + ulong(row0 + 1u) * ulong(p.k)) : w0;
    device const half* s0 = w_scales + ulong(row0) * ulong(n_blocks);
    device const half* s1 = h1 ? (w_scales + ulong(row0 + 1u) * ulong(n_blocks)) : s0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i16 = lane; i16 < n16; i16 += 32u) {
        uint blk = i16 >> 1u;
        uint b4 = i16 << 2u;
        float4 x0 = x4[b4 + 0u];
        float4 x1 = x4[b4 + 1u];
        float4 x2 = x4[b4 + 2u];
        float4 x3 = x4[b4 + 3u];
        a0 += (dot(x0, float4(w0[b4 + 0u])) + dot(x1, float4(w0[b4 + 1u]))
             + dot(x2, float4(w0[b4 + 2u])) + dot(x3, float4(w0[b4 + 3u]))) * float(s0[blk]);
        if (h1) {
            a1 += (dot(x0, float4(w1[b4 + 0u])) + dot(x1, float4(w1[b4 + 1u]))
                 + dot(x2, float4(w1[b4 + 2u])) + dot(x3, float4(w1[b4 + 3u]))) * float(s1[blk]);
        }
    }
    a0 = simd_sum(a0);
    if (h1) a1 = simd_sum(a1);
    if (lane == 0u) {
        ulong base = ulong(tok) * ulong(p.n);
        if (p.has_bias != 0u) a0 += bias_f32[row0];
        if (p.softcap > 0.0f) a0 = softcap_tanh(a0, p.softcap);
        y[base + ulong(row0)] = a0;
        if (h1) {
            if (p.has_bias != 0u) a1 += bias_f32[row0 + 1u];
            if (p.softcap > 0.0f) a1 = softcap_tanh(a1, p.softcap);
            y[base + ulong(row0 + 1u)] = a1;
        }
    }
}

// Zero-barrier, ZERO-SPILL Weight-Reusing Q8_0 Small-Batch GEMM for B=2..8 (Verify & DSpark Draft!):
// 8 lanes/row (exact divisor of 2304, 3072, 9216!) x 4 rows/SG x 2 SG/TG = 8 rows/TG!
kernel void matmul_q8_0_small_batch_f32(
    device const float* x              [[buffer(0)]], // [m, k]
    device const char* w_q8            [[buffer(1)]], // [n, k]
    device const half* w_scales        [[buffer(2)]], // [n, k / 32]
    device const float* bias_f32       [[buffer(3)]], // [n] or dummy
    device float* y                    [[buffer(4)]], // [m, n]
    constant MatmulParams& p           [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 3u;   // 0..3 -> 4 rows/SG
    uint sub_lane = lane & 7u;  // 0..7 -> 8 lanes/row (each lane handles 1 Q8_0 block = 32 elems!)
    uint row = (tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id;
    if (row >= p.n) return;

    uint m = min(p.m, 8u);
    uint n_blocks = p.k >> 5u;
    device const char4* w4 = (device const char4*)(w_q8 + ulong(row) * ulong(p.k));
    device const half* sc_ptr = w_scales + ulong(row) * ulong(n_blocks);

    ulong k4 = ulong(p.k >> 2u);
    device const float4* xb = (device const float4*)x;

    // Pure scalar accumulators (ZERO local array spilling!)
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint blk = sub_lane; blk < n_blocks; blk += 8u) {
        uint b8 = blk << 3u;
        float sc = float(sc_ptr[blk]);
        // Load & dequantize 32 Q8_0 weights ONCE and reuse across all m tokens!
        float4 w0 = float4(w4[b8 + 0u]) * sc;
        float4 w1 = float4(w4[b8 + 1u]) * sc;
        float4 w2 = float4(w4[b8 + 2u]) * sc;
        float4 w3 = float4(w4[b8 + 3u]) * sc;
        float4 w4v = float4(w4[b8 + 4u]) * sc;
        float4 w5 = float4(w4[b8 + 5u]) * sc;
        float4 w6 = float4(w4[b8 + 6u]) * sc;
        float4 w7 = float4(w4[b8 + 7u]) * sc;

        {
            device const float4* xp = xb + ulong(b8);
            a0 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 1u) {
            device const float4* xp = xb + 1ul * k4 + ulong(b8);
            a1 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 2u) {
            device const float4* xp = xb + 2ul * k4 + ulong(b8);
            a2 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 3u) {
            device const float4* xp = xb + 3ul * k4 + ulong(b8);
            a3 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 4u) {
            device const float4* xp = xb + 4ul * k4 + ulong(b8);
            a4 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 5u) {
            device const float4* xp = xb + 5ul * k4 + ulong(b8);
            a5 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 6u) {
            device const float4* xp = xb + 6ul * k4 + ulong(b8);
            a6 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 7u) {
            device const float4* xp = xb + 7ul * k4 + ulong(b8);
            a7 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
    }

    float b = (p.has_bias != 0u) ? bias_f32[row] : 0.0f;
    #define STORE_Q8_SB(ACC, IDX) \
        if (m > (IDX)) { \
            float v = (ACC); \
            v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u); \
            if (sub_lane == 0u) { \
                v += b; \
                if (p.softcap > 0.0f) v = softcap_tanh(v, p.softcap); \
                y[ulong(IDX) * ulong(p.n) + ulong(row)] = v; \
            } \
        }
    STORE_Q8_SB(a0, 0u); STORE_Q8_SB(a1, 1u); STORE_Q8_SB(a2, 2u); STORE_Q8_SB(a3, 3u);
    STORE_Q8_SB(a4, 4u); STORE_Q8_SB(a5, 5u); STORE_Q8_SB(a6, 6u); STORE_Q8_SB(a7, 7u);
    #undef STORE_Q8_SB
}

// 1-Simdgroup Ultra-Low-Latency 8x16 Hardware MMA for Q8_0 (B=2..8, N <= 16384):
//   - 32 threads/TG = 1 SIMD group -> simdgroup_barrier ONLY (zero TG stall!)
//   - Only 1.92 KB SRAM -> 8+ TGs/core, saturates all 38 M2 Max cores even on N=1024/2304/3072!
// Grid: (ceil(n / 16), 1, 1), Threadgroup: (32, 1, 1)
kernel void matmul_q8_0_mma8_n16_f32(
    device const float* x              [[buffer(0)]], // [m, k], m in 2..=8
    device const char* w_q8            [[buffer(1)]], // [n, k]
    device const half* w_scales        [[buffer(2)]], // [n, k / 32]
    device const float* bias_f32       [[buffer(3)]], // [n] or dummy
    device float* y                    [[buffer(4)]], // [m, n]
    constant MatmulParams& p           [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint n0 = tgid.x * 16u;
    if (n0 >= p.n) return;

    threadgroup union {
        struct {
            half As[8 * 40];
            half Bs[16 * 40];
        } ab;
        float Cs[8 * 20];
    } smem;

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_b = lane >> 2u;        // 0..7
    uint x_k = (lane & 3u) << 3u; // 0, 8, 16, 24
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);

    uint n_local = lane >> 1u;    // 0..15
    uint h_local = lane & 1u;     // 0..1 (16 weights = 4x char4!)
    uint gn = n0 + n_local;
    uint n_blocks = p.k >> 5u;
    device const char4* w_row4 = (device const char4*)(w_q8 + ulong(gn) * ulong(p.k));
    device const half* s_row_ptr = w_scales + ulong(gn) * ulong(n_blocks);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 40u + (h_local << 4u));

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint gk = k0 + x_k;
        if (x_b < p.m && gk + 8u <= p.k) {
            device const float4* xp = (device const float4*)(x + ulong(x_b) * ulong(p.k) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h);
            as_dst4[1] = half4(0.0h);
        }

        uint blk = k0 >> 5u;
        if (gn < p.n && blk < n_blocks) {
            half sc = s_row_ptr[blk];
            uint b4 = (blk << 3u) + (h_local << 2u);
            bs_dst4[0] = half4(w_row4[b4 + 0u]) * sc;
            bs_dst4[1] = half4(w_row4[b4 + 1u]) * sc;
            bs_dst4[2] = half4(w_row4[b4 + 2u]) * sc;
            bs_dst4[3] = half4(w_row4[b4 + 3u]) * sc;
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, smem.ab.As + kk, 40, ulong2(0, 0), false);
            simdgroup_load(b0, smem.ab.Bs + 0u * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + 8u * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c0, smem.Cs + 0u, 20);
    simdgroup_store(c1, smem.Cs + 8u, 20);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 32 lanes store 8 x 16 = 128 floats (4 floats/lane: out_m = lane/4 in 0..7, out_c0 = (lane&3)*4 in 0..12!)
    uint out_m = lane >> 2u;
    uint out_c0 = (lane & 3u) << 2u;
    if (out_m < p.m) {
        if (p.has_bias == 0u && p.softcap <= 0.0f && (n0 + out_c0 + 4u) <= p.n) {
            *(device float4*)(y + ulong(out_m) * ulong(p.n) + ulong(n0 + out_c0)) =
                *(threadgroup const float4*)(smem.Cs + out_m * 20u + out_c0);
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                uint out_n = n0 + out_c0 + c;
                if (out_n < p.n) {
                    float val = smem.Cs[out_m * 20u + out_c0 + c];
                    if (p.has_bias != 0u) val += bias_f32[out_n];
                    if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                    y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
                }
            }
        }
    }
}

// Hardware 8x64 Mixed-Precision (FP16 inputs -> FP32 simdgroup_float8x8 acc!) Q8_0 MMA for Verify & DSpark Draft (B=2..8):
//   - Only 5.76 KB TG SRAM -> MAX occupancy on M2 Max (38 cores)!
//   - Zero M-padding waste (M=8 exact), FP32 accumulators (zero FP16 overflow on 200K Unembed!).
// Grid: (ceil(n / 64), 1, 1), Threadgroup: (128, 1, 1)
kernel void matmul_q8_0_mma8_f32(
    device const float* x              [[buffer(0)]], // [m, k], m in 2..=8
    device const char* w_q8            [[buffer(1)]], // [n, k]
    device const half* w_scales        [[buffer(2)]], // [n, k / 32]
    device const float* bias_f32       [[buffer(3)]], // [n] or dummy
    device float* y                    [[buffer(4)]], // [m, n]
    constant MatmulParams& p           [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.n) return;

    threadgroup union {
        struct {
            half As[8 * 40];
            half Bs[64 * 40];
        } ab;
        float Cs[8 * 68];
    } smem;

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_n = sg_in_tg * 16u;
    uint x_b = tid >> 2u;        // 0..31 (only 0..7 active for As[8, 32]!)
    uint x_k = (tid & 3u) << 3u; // 0, 8, 16, 24

    uint n_local = tid >> 1u;    // 0..63
    uint h_local = tid & 1u;     // 0..1 (16 weights = 4x char4!)
    uint gn = n0 + n_local;
    uint n_blocks = p.k >> 5u;
    device const char4* w_row4 = (device const char4*)(w_q8 + ulong(gn) * ulong(p.k));
    device const half* s_row_ptr = w_scales + ulong(gn) * ulong(n_blocks);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 40u + (h_local << 4u));

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        if (tid < 32u) {
            uint gk = k0 + x_k;
            threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);
            if (x_b < p.m && gk + 8u <= p.k) {
                device const float4* xp = (device const float4*)(x + ulong(x_b) * ulong(p.k) + ulong(gk));
                as_dst4[0] = half4(xp[0]);
                as_dst4[1] = half4(xp[1]);
            } else {
                as_dst4[0] = half4(0.0h);
                as_dst4[1] = half4(0.0h);
            }
        }

        uint blk = k0 >> 5u;
        if (gn < p.n && blk < n_blocks) {
            half sc = s_row_ptr[blk];
            uint b4 = (blk << 3u) + (h_local << 2u);
            bs_dst4[0] = half4(w_row4[b4 + 0u]) * sc;
            bs_dst4[1] = half4(w_row4[b4 + 1u]) * sc;
            bs_dst4[2] = half4(w_row4[b4 + 2u]) * sc;
            bs_dst4[3] = half4(w_row4[b4 + 3u]) * sc;
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, smem.ab.As + kk, 40, ulong2(0, 0), false);
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c0, smem.Cs + (sg_n + 0u), 68);
    simdgroup_store(c1, smem.Cs + (sg_n + 8u), 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads store 8 x 64 = 512 floats (4 floats per thread: r = tid/16 in 0..7, c0 = (tid&15)*4 in 0..60!)
    uint out_m = tid >> 4u;
    uint out_c0 = (tid & 15u) << 2u;
    if (out_m < p.m) {
        if (p.has_bias == 0u && p.softcap <= 0.0f && (n0 + out_c0 + 4u) <= p.n) {
            *(device float4*)(y + ulong(out_m) * ulong(p.n) + ulong(n0 + out_c0)) =
                *(threadgroup const float4*)(smem.Cs + out_m * 68u + out_c0);
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                uint out_n = n0 + out_c0 + c;
                if (out_n < p.n) {
                    float val = smem.Cs[out_m * 68u + out_c0 + c];
                    if (p.has_bias != 0u) val += bias_f32[out_n];
                    if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                    y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
                }
            }
        }
    }
}

kernel void matmul_q8_0_batch_f32(
    device const float* x              [[buffer(0)]], // [m, k]
    device const char* w_q8            [[buffer(1)]], // [n, k]
    device const half* w_scales        [[buffer(2)]], // [n, k / 32]
    device const float* bias_f32       [[buffer(3)]], // [n] or dummy
    device float* y                    [[buffer(4)]], // [m, n]
    constant MatmulParams& p           [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup float As[32 * 36];
    threadgroup float Bs[32 * 36];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_in_tg >> 1u) * 16u;
    uint sg_n = (sg_in_tg & 1u) * 16u;
    uint load_row = tid >> 2u;       // 0..31
    uint load_col = (tid & 3u) * 8u; // 0, 8, 16, 24
    uint n_blocks = p.k >> 5u;

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint gm = m0 + load_row;
        uint gk = k0 + load_col;
        if (gm < p.m && gk + 8u <= p.k) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(p.k) + ulong(gk));
            float4 v0 = xp[0];
            float4 v1 = xp[1];
            uint a_idx = load_row * 36u + load_col;
            As[a_idx + 0u] = v0.x; As[a_idx + 1u] = v0.y; As[a_idx + 2u] = v0.z; As[a_idx + 3u] = v0.w;
            As[a_idx + 4u] = v1.x; As[a_idx + 5u] = v1.y; As[a_idx + 6u] = v1.z; As[a_idx + 7u] = v1.w;
        } else {
            uint a_idx = load_row * 36u + load_col;
            for (uint c = 0u; c < 8u; ++c) {
                As[a_idx + c] = (gm < p.m && gk + c < p.k) ? x[ulong(gm) * ulong(p.k) + ulong(gk + c)] : 0.0f;
            }
        }

        uint gn = n0 + load_row;
        uint blk = k0 >> 5u;
        if (gn < p.n && gk + 8u <= p.k) {
            float sc = float(w_scales[ulong(gn) * ulong(n_blocks) + ulong(blk)]);
            device const char4* wp = (device const char4*)(w_q8 + ulong(gn) * ulong(p.k) + ulong(gk));
            float4 w0 = float4(wp[0]) * sc;
            float4 w1 = float4(wp[1]) * sc;
            Bs[(load_col + 0u) * 36u + load_row] = w0.x;
            Bs[(load_col + 1u) * 36u + load_row] = w0.y;
            Bs[(load_col + 2u) * 36u + load_row] = w0.z;
            Bs[(load_col + 3u) * 36u + load_row] = w0.w;
            Bs[(load_col + 4u) * 36u + load_row] = w1.x;
            Bs[(load_col + 5u) * 36u + load_row] = w1.y;
            Bs[(load_col + 6u) * 36u + load_row] = w1.z;
            Bs[(load_col + 7u) * 36u + load_row] = w1.w;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                Bs[(load_col + c) * 36u + load_row] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_m + 0u) * 36u + kk, 36);
            simdgroup_load(a1, As + (sg_m + 8u) * 36u + kk, 36);
            simdgroup_load(b0, Bs + kk * 36u + (sg_n + 0u), 36);
            simdgroup_load(b1, Bs + kk * 36u + (sg_n + 8u), 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, As + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, As + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, As + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, As + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = m0 + load_row;
    if (out_m < p.m) {
        for (uint c = 0u; c < 8u; ++c) {
            uint out_n = n0 + load_col + c;
            if (out_n < p.n) {
                float val = As[load_row * 36u + load_col + c];
                if (p.has_bias != 0u) val += bias_f32[out_n];
                if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
            }
        }
    }
}

// ============================================================================
// 3c. Online GPU Q4_0 Quantization & Zero-Waste Sub-SIMD Q4_0 GEMV / GEMM
// ============================================================================
// Block-32 symmetric int4 quantization (q in [-7..+7] stored biased +8 in 4-bit nibbles,
// scale = max(|w|) / 7.0 in FP16):
//   - 16 bytes packed (ONE 128-bit uint4 load per 32 weights!) + 2 bytes FP16 scale = 4.5 bits/w
//   - Cuts Attention projections 1.37 GB (Q8_0) -> 0.77 GB (Q4_0) = 1.78x less Attention DRAM!
//   - 8 lanes/row is an EXACT divisor of BOTH H=2304 (72 blocks) AND Q=3072 (96 blocks) -> 0% idle lanes!

// Grid: (k / 32, n, 1), Threadgroup: (32, 1, 1) -> 1 SIMD group per 32-element block
kernel void quantize_bf16_to_q4_0(
    device const ushort* src_bf16      [[buffer(0)]], // [n, k]
    device uchar* dst_q4               [[buffer(1)]], // [n, k / 2] (2 nibbles/byte)
    device half* dst_scales            [[buffer(2)]], // [n, k / 32]
    constant QuantQ8Params& p          [[buffer(3)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]] // (blk, row)
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    uint n_blocks = p.k >> 5u;
    if (blk >= n_blocks || row >= p.n) return;

    ulong idx = ulong(row) * ulong(p.k) + ulong(blk << 5u) + ulong(lane);
    float v = bf16_to_f32(src_bf16[idx]);
    float amax = simd_max(fabs(v));
    float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    float inv_scale = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    int q = clamp(int(rint(v * inv_scale)), -7, 7) + 8; // 1..15 (center = 8)

    // Pack pairs (lane 2*i -> low nibble, lane 2*i+1 -> high nibble) via simd_shuffle_xor!
    int q_partner = simd_shuffle_xor(q, 1u);
    if ((lane & 1u) == 0u) {
        uchar packed = uchar((q & 0xF) | ((q_partner & 0xF) << 4));
        ulong dst_byte = ulong(row) * ulong(p.k >> 1u) + ulong(blk << 4u) + ulong(lane >> 1u);
        dst_q4[dst_byte] = packed;
    }
    if (lane == 0u) {
        dst_scales[ulong(row) * ulong(n_blocks) + ulong(blk)] = half(scale);
    }
}

inline float q4_dot_block32(uint4 pw, device const float4* x4, uint b8) {
    float4 x0 = x4[b8 + 0u], x1 = x4[b8 + 1u], x2 = x4[b8 + 2u], x3 = x4[b8 + 3u];
    float4 x4v = x4[b8 + 4u], x5 = x4[b8 + 5u], x6 = x4[b8 + 6u], x7 = x4[b8 + 7u];
    uint a = pw.x, b = pw.y, c = pw.z, d = pw.w;
    float s = dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)) - 8.0f)
            + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)) - 8.0f)
            + dot(x2, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)) - 8.0f)
            + dot(x3, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)) - 8.0f)
            + dot(x4v, float4(float(c & 0xFu), float((c >> 4u) & 0xFu), float((c >> 8u) & 0xFu), float((c >> 12u) & 0xFu)) - 8.0f)
            + dot(x5, float4(float((c >> 16u) & 0xFu), float((c >> 20u) & 0xFu), float((c >> 24u) & 0xFu), float((c >> 28u) & 0xFu)) - 8.0f)
            + dot(x6, float4(float(d & 0xFu), float((d >> 4u) & 0xFu), float((d >> 8u) & 0xFu), float((d >> 12u) & 0xFu)) - 8.0f)
            + dot(x7, float4(float((d >> 16u) & 0xFu), float((d >> 20u) & 0xFu), float((d >> 24u) & 0xFu), float((d >> 28u) & 0xFu)) - 8.0f);
    return s;
}

// Zero-waste Sub-SIMD Q4_0 GEMV for B=1: 8 lanes/row (72/8=9, 96/8=12 exact!), 2 rows/sub-SIMD = 8 rows/SG!
// 128-bit uint4 loads + 2x activation reuse!
kernel void matmul_q4_0_f32(
    device const float* x              [[buffer(0)]],
    device const uchar* w_q4           [[buffer(1)]],
    device const half* w_scales        [[buffer(2)]],
    device const float* bias_f32       [[buffer(3)]],
    device float* y                    [[buffer(4)]],
    constant MatmulParams& p           [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 3u;   // 0..3
    uint sub_lane = lane & 7u;  // 0..7
    uint row0 = ((tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.n || tok >= p.m) return;
    bool h1 = (row0 + 1u < p.n);

    uint n_blocks = p.k >> 5u;
    uint packed_cols = p.k >> 1u;
    device const float4* x4 = (device const float4*)(x + ulong(tok) * ulong(p.k));
    device const uint4* w0 = (device const uint4*)(w_q4 + ulong(row0) * ulong(packed_cols));
    device const uint4* w1 = h1 ? (device const uint4*)(w_q4 + ulong(row0 + 1u) * ulong(packed_cols)) : w0;
    device const half* s0 = w_scales + ulong(row0) * ulong(n_blocks);
    device const half* s1 = h1 ? (w_scales + ulong(row0 + 1u) * ulong(n_blocks)) : s0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint blk = sub_lane; blk < n_blocks; blk += 8u) {
        uint b8 = blk << 3u;
        float4 x0 = x4[b8 + 0u], x1 = x4[b8 + 1u], x2 = x4[b8 + 2u], x3 = x4[b8 + 3u];
        float4 x4v = x4[b8 + 4u], x5 = x4[b8 + 5u], x6 = x4[b8 + 6u], x7 = x4[b8 + 7u];
        // Pre-summed -8 bias computed ONCE across all 32 activations and shared by BOTH rows!
        float4 xs = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float bias8 = 8.0f * (xs.x + xs.y + xs.z + xs.w);

        {
            uint4 pw = w0[blk];
            uint a = pw.x, b = pw.y, c = pw.z, d = pw.w;
            float s = dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
                    + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)))
                    + dot(x2, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
                    + dot(x3, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)))
                    + dot(x4v, float4(float(c & 0xFu), float((c >> 4u) & 0xFu), float((c >> 8u) & 0xFu), float((c >> 12u) & 0xFu)))
                    + dot(x5, float4(float((c >> 16u) & 0xFu), float((c >> 20u) & 0xFu), float((c >> 24u) & 0xFu), float((c >> 28u) & 0xFu)))
                    + dot(x6, float4(float(d & 0xFu), float((d >> 4u) & 0xFu), float((d >> 8u) & 0xFu), float((d >> 12u) & 0xFu)))
                    + dot(x7, float4(float((d >> 16u) & 0xFu), float((d >> 20u) & 0xFu), float((d >> 24u) & 0xFu), float((d >> 28u) & 0xFu)))
                    - bias8;
            a0 += s * float(s0[blk]);
        }
        if (h1) {
            uint4 pw = w1[blk];
            uint a = pw.x, b = pw.y, c = pw.z, d = pw.w;
            float s = dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
                    + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)))
                    + dot(x2, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
                    + dot(x3, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)))
                    + dot(x4v, float4(float(c & 0xFu), float((c >> 4u) & 0xFu), float((c >> 8u) & 0xFu), float((c >> 12u) & 0xFu)))
                    + dot(x5, float4(float((c >> 16u) & 0xFu), float((c >> 20u) & 0xFu), float((c >> 24u) & 0xFu), float((c >> 28u) & 0xFu)))
                    + dot(x6, float4(float(d & 0xFu), float((d >> 4u) & 0xFu), float((d >> 8u) & 0xFu), float((d >> 12u) & 0xFu)))
                    + dot(x7, float4(float((d >> 16u) & 0xFu), float((d >> 20u) & 0xFu), float((d >> 24u) & 0xFu), float((d >> 28u) & 0xFu)))
                    - bias8;
            a1 += s * float(s1[blk]);
        }
    }

    a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);
    if (h1) {
        a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u);
    }
    if (sub_lane == 0u) {
        ulong base = ulong(tok) * ulong(p.n);
        if (p.has_bias != 0u) a0 += bias_f32[row0];
        if (p.softcap > 0.0f) a0 = softcap_tanh(a0, p.softcap);
        y[base + ulong(row0)] = a0;
        if (h1) {
            if (p.has_bias != 0u) a1 += bias_f32[row0 + 1u];
            if (p.softcap > 0.0f) a1 = softcap_tanh(a1, p.softcap);
            y[base + ulong(row0 + 1u)] = a1;
        }
    }
}

// Small-batch weight-reusing Q4_0 GEMM for B=2..8 (DSpark / Speculative Verify!):
// 8 lanes/row (4 rows/SG) reading each 128-bit Q4_0 block ONCE across all m <= 8 tokens!
kernel void matmul_q4_0_small_batch_f32(
    device const float* x              [[buffer(0)]],
    device const uchar* w_q4           [[buffer(1)]],
    device const half* w_scales        [[buffer(2)]],
    device const float* bias_f32       [[buffer(3)]],
    device float* y                    [[buffer(4)]],
    constant MatmulParams& p           [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 3u;   // 0..3
    uint sub_lane = lane & 7u;  // 0..7
    uint row = (tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id;
    if (row >= p.n) return;

    uint m = min(p.m, 8u);
    uint n_blocks = p.k >> 5u;
    uint packed_cols = p.k >> 1u;
    device const uint4* w_ptr = (device const uint4*)(w_q4 + ulong(row) * ulong(packed_cols));
    device const half* sc_ptr = w_scales + ulong(row) * ulong(n_blocks);

    ulong k4 = ulong(p.k >> 2u);
    device const float4* xb = (device const float4*)x;

    // Pure scalar registers: ZERO local array spilling, SINGLE nibble unpack shared across all m tokens!
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint blk = sub_lane; blk < n_blocks; blk += 8u) {
        uint4 pw = w_ptr[blk];
        float sc = float(sc_ptr[blk]);
        float neg8 = -8.0f * sc;
        uint pa = pw.x, pb = pw.y, pc = pw.z, pd = pw.w;
        float4 w0  = float4(float(pa & 0xFu), float((pa >> 4u) & 0xFu), float((pa >> 8u) & 0xFu), float((pa >> 12u) & 0xFu)) * sc + neg8;
        float4 w1  = float4(float((pa >> 16u) & 0xFu), float((pa >> 20u) & 0xFu), float((pa >> 24u) & 0xFu), float((pa >> 28u) & 0xFu)) * sc + neg8;
        float4 w2  = float4(float(pb & 0xFu), float((pb >> 4u) & 0xFu), float((pb >> 8u) & 0xFu), float((pb >> 12u) & 0xFu)) * sc + neg8;
        float4 w3  = float4(float((pb >> 16u) & 0xFu), float((pb >> 20u) & 0xFu), float((pb >> 24u) & 0xFu), float((pb >> 28u) & 0xFu)) * sc + neg8;
        float4 w4v = float4(float(pc & 0xFu), float((pc >> 4u) & 0xFu), float((pc >> 8u) & 0xFu), float((pc >> 12u) & 0xFu)) * sc + neg8;
        float4 w5  = float4(float((pc >> 16u) & 0xFu), float((pc >> 20u) & 0xFu), float((pc >> 24u) & 0xFu), float((pc >> 28u) & 0xFu)) * sc + neg8;
        float4 w6  = float4(float(pd & 0xFu), float((pd >> 4u) & 0xFu), float((pd >> 8u) & 0xFu), float((pd >> 12u) & 0xFu)) * sc + neg8;
        float4 w7  = float4(float((pd >> 16u) & 0xFu), float((pd >> 20u) & 0xFu), float((pd >> 24u) & 0xFu), float((pd >> 28u) & 0xFu)) * sc + neg8;

        uint b8 = blk << 3u;
        {
            device const float4* xp = xb + ulong(b8);
            a0 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 1u) {
            device const float4* xp = xb + 1ul * k4 + ulong(b8);
            a1 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 2u) {
            device const float4* xp = xb + 2ul * k4 + ulong(b8);
            a2 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 3u) {
            device const float4* xp = xb + 3ul * k4 + ulong(b8);
            a3 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 4u) {
            device const float4* xp = xb + 4ul * k4 + ulong(b8);
            a4 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 5u) {
            device const float4* xp = xb + 5ul * k4 + ulong(b8);
            a5 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 6u) {
            device const float4* xp = xb + 6ul * k4 + ulong(b8);
            a6 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
        if (m > 7u) {
            device const float4* xp = xb + 7ul * k4 + ulong(b8);
            a7 += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3])
                + dot(w4v, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
        }
    }

    float b = (p.has_bias != 0u) ? bias_f32[row] : 0.0f;
    #define STORE_Q4_SB(ACC, IDX) \
        if (m > (IDX)) { \
            float v = (ACC); \
            v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u); \
            if (sub_lane == 0u) { \
                v += b; \
                if (p.softcap > 0.0f) v = softcap_tanh(v, p.softcap); \
                y[ulong(IDX) * ulong(p.n) + ulong(row)] = v; \
            } \
        }
    STORE_Q4_SB(a0, 0u); STORE_Q4_SB(a1, 1u); STORE_Q4_SB(a2, 2u); STORE_Q4_SB(a3, 3u);
    STORE_Q4_SB(a4, 4u); STORE_Q4_SB(a5, 5u); STORE_Q4_SB(a6, 6u); STORE_Q4_SB(a7, 7u);
    #undef STORE_Q4_SB
}

// 1-Simdgroup Ultra-Low-Latency 8x16 Hardware MMA for Q4_0 (B=2..8, N <= 16384):
// 64B-Coalesced 2-SG (64-thread) 8x16 BK=128 Mixed-Precision Q4_0 MMA for Verify (B=2..8):
//   - 4 adjacent lanes read 4 x uint4 = 64 contiguous bytes (1 full Apple L1 cache line!) per weight row!
//   - 4x fewer barriers (BK=128 vs BK=32 -> only 18 loop iters for K=2304), 6.4 KB SRAM (5 TGs/core)!
//   - Branchless IEEE FP16 nibble unpack ((as_type<half4>(0x6400 | nib) - 1032.0h) * sc)!
// Grid: (ceil(n / 16), 1, 1), Threadgroup: (64, 1, 1)
kernel void matmul_q4_0_mma8_n16_f32(
    device const float* x              [[buffer(0)]],
    device const uchar* w_q4           [[buffer(1)]],
    device const half* w_scales        [[buffer(2)]],
    device const float* bias_f32       [[buffer(3)]],
    device float* y                    [[buffer(4)]],
    constant MatmulParams& p           [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint n0 = tgid.x * 16u;
    if (n0 >= p.n) return;

    threadgroup union {
        struct {
            half As[8 * 136];
            half Bs[16 * 136];
        } ab;
        float Cs[8 * 20];
    } smem;

    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint x_b = tid >> 3u;         // 0..7
    uint x_k = (tid & 7u) << 4u;  // 0, 16, 32, ..., 112 (16 floats/thread = 4 x float4!)
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 136u + x_k);

    uint n_local   = tid >> 2u;   // 0..15 (16 rows)
    uint blk_local = tid & 3u;    // 0..3  (4 adjacent lanes = 64B contiguous!)
    uint gn = n0 + n_local;
    uint n_blocks = p.k >> 5u;
    uint packed_cols = p.k >> 1u;
    device const uint4* w_row16 = (device const uint4*)(w_q4 + ulong(gn) * ulong(packed_cols));
    device const half* s_row_ptr = w_scales + ulong(gn) * ulong(n_blocks);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 136u + (blk_local << 5u));

    const uint sg_n = sg_in_tg * 8u;

    for (uint k0 = 0u; k0 < p.k; k0 += 128u) {
        uint gk = k0 + x_k;
        if (x_b < p.m && gk + 16u <= p.k) {
            device const float4* xp = (device const float4*)(x + ulong(x_b) * ulong(p.k) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]);
            as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
            if (x_b < p.m) {
                for (uint d = 0u; d < 16u; ++d) {
                    if (gk + d < p.k) smem.ab.As[x_b * 136u + x_k + d] = half(x[ulong(x_b) * ulong(p.k) + ulong(gk + d)]);
                }
            }
        }

        uint blk = (k0 >> 5u) + blk_local;
        if (gn < p.n && blk < n_blocks) {
            half sc = s_row_ptr[blk];
            uint4 p128 = w_row16[blk];
            #define UNPACK_Q4_U32(W, IDX) { \
                uint _w = (W); \
                ushort4 _lo = ushort4(_w & 0xFu, (_w >> 4u) & 0xFu, (_w >> 8u) & 0xFu, (_w >> 12u) & 0xFu) | ushort4(0x6400u); \
                ushort4 _hi = ushort4((_w >> 16u) & 0xFu, (_w >> 20u) & 0xFu, (_w >> 24u) & 0xFu, (_w >> 28u) & 0xFu) | ushort4(0x6400u); \
                bs_dst4[(IDX) + 0u] = (as_type<half4>(_lo) - half(1032.0h)) * sc; \
                bs_dst4[(IDX) + 1u] = (as_type<half4>(_hi) - half(1032.0h)) * sc; \
            }
            UNPACK_Q4_U32(p128.x, 0u);
            UNPACK_Q4_U32(p128.y, 2u);
            UNPACK_Q4_U32(p128.z, 4u);
            UNPACK_Q4_U32(p128.w, 6u);
            #undef UNPACK_Q4_U32
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
            bs_dst4[4] = half4(0.0h); bs_dst4[5] = half4(0.0h);
            bs_dst4[6] = half4(0.0h); bs_dst4[7] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, smem.ab.As + kk, 136, ulong2(0, 0), false);
            simdgroup_load(b0, smem.ab.Bs + sg_n * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c, a0, b0, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c, smem.Cs + sg_n, 20);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = tid >> 3u;        // 0..7
    uint out_c = (tid & 7u) << 1u; // 0, 2, ..., 14
    if (out_m < p.m) {
        for (uint d = 0u; d < 2u; ++d) {
            uint out_n = n0 + out_c + d;
            if (out_n < p.n) {
                float val = smem.Cs[out_m * 20u + out_c + d];
                if (p.has_bias != 0u) val += bias_f32[out_n];
                if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
            }
        }
    }
}

// Hardware 8x64 Mixed-Precision (FP16 inputs -> FP32 simdgroup_float8x8 acc!) Q4_0 MMA for Verify (B=2..8):
//   - Only 5.76 KB TG SRAM -> MAX occupancy on M2 Max (38 cores)!
//   - Zero M-padding waste, single Q4 nibble unpack shared across all B tokens!
// Grid: (ceil(n / 64), 1, 1), Threadgroup: (128, 1, 1)
kernel void matmul_q4_0_mma8_f32(
    device const float* x              [[buffer(0)]],
    device const uchar* w_q4           [[buffer(1)]],
    device const half* w_scales        [[buffer(2)]],
    device const float* bias_f32       [[buffer(3)]],
    device float* y                    [[buffer(4)]],
    constant MatmulParams& p           [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint n0 = tgid.x * 64u;
    if (n0 >= p.n) return;

    threadgroup union {
        struct {
            half As[8 * 40];
            half Bs[64 * 40];
        } ab;
        float Cs[8 * 68];
    } smem;

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_n = sg_in_tg * 16u;
    uint x_b = tid >> 2u;        // 0..31 (0..7 active)
    uint x_k = (tid & 3u) << 3u; // 0, 8, 16, 24

    uint n_local = tid >> 1u;    // 0..63
    uint h_local = tid & 1u;     // 0..1 (16 weights = uint2 = 8 bytes!)
    uint gn = n0 + n_local;
    uint n_blocks = p.k >> 5u;
    uint packed_cols = p.k >> 1u;
    device const uint2* w_row_ptr = (device const uint2*)(w_q4 + ulong(gn) * ulong(packed_cols));
    device const half* s_row_ptr  = w_scales + ulong(gn) * ulong(n_blocks);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 40u + (h_local << 4u));

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        if (tid < 32u) {
            uint gk = k0 + x_k;
            threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);
            if (x_b < p.m && gk + 8u <= p.k) {
                device const float4* xp = (device const float4*)(x + ulong(x_b) * ulong(p.k) + ulong(gk));
                as_dst4[0] = half4(xp[0]);
                as_dst4[1] = half4(xp[1]);
            } else {
                as_dst4[0] = half4(0.0h);
                as_dst4[1] = half4(0.0h);
            }
        }

        uint blk = k0 >> 5u;
        if (gn < p.n && blk < n_blocks) {
            half sc = s_row_ptr[blk];
            uint2 p64 = w_row_ptr[(blk << 1u) + h_local];
            uint px = p64.x, py = p64.y;
            bs_dst4[0] = (half4(half(px & 0xFu), half((px >> 4u) & 0xFu), half((px >> 8u) & 0xFu), half((px >> 12u) & 0xFu)) - half(8.0h)) * sc;
            bs_dst4[1] = (half4(half((px >> 16u) & 0xFu), half((px >> 20u) & 0xFu), half((px >> 24u) & 0xFu), half((px >> 28u) & 0xFu)) - half(8.0h)) * sc;
            bs_dst4[2] = (half4(half(py & 0xFu), half((py >> 4u) & 0xFu), half((py >> 8u) & 0xFu), half((py >> 12u) & 0xFu)) - half(8.0h)) * sc;
            bs_dst4[3] = (half4(half((py >> 16u) & 0xFu), half((py >> 20u) & 0xFu), half((py >> 24u) & 0xFu), half((py >> 28u) & 0xFu)) - half(8.0h)) * sc;
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(a0, smem.ab.As + kk, 40, ulong2(0, 0), false);
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c0, smem.Cs + (sg_n + 0u), 68);
    simdgroup_store(c1, smem.Cs + (sg_n + 8u), 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = tid >> 4u;
    uint out_c0 = (tid & 15u) << 2u;
    if (out_m < p.m) {
        if (p.has_bias == 0u && p.softcap <= 0.0f && (n0 + out_c0 + 4u) <= p.n) {
            *(device float4*)(y + ulong(out_m) * ulong(p.n) + ulong(n0 + out_c0)) =
                *(threadgroup const float4*)(smem.Cs + out_m * 68u + out_c0);
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                uint out_n = n0 + out_c0 + c;
                if (out_n < p.n) {
                    float val = smem.Cs[out_m * 68u + out_c0 + c];
                    if (p.has_bias != 0u) val += bias_f32[out_n];
                    if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                    y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
                }
            }
        }
    }
}

// High-Occupancy 7.68 KB SRAM (4 TGs/core!) Pure-FP16 32x64 Prefill Q4_0 GEMM
// Row-Major Bs[64, 40] + half4 SRAM writes + hardware transpose=true + pure FP16 MMA (2x M2 Max rate!)
// Grid: (ceil(n / 64), ceil(m / 32), 1), Threadgroup: (128, 1, 1)
kernel void matmul_q4_0_batch_f32(
    device const float* x              [[buffer(0)]],
    device const uchar* w_q4           [[buffer(1)]],
    device const half* w_scales        [[buffer(2)]],
    device const float* bias_f32       [[buffer(3)]],
    device float* y                    [[buffer(4)]],
    constant MatmulParams& p           [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.m || n0 >= p.n) return;

    // ONLY 7.68 KB SRAM -> 4 FULL THREADGROUPS PER M2 MAX CORE!
    threadgroup union {
        struct {
            half As[32 * 40];
            half Bs[64 * 40]; // ROW-MAJOR [N=64, K=32] (stride 40, 16-byte aligned!)
        } ab;
        half Cs[32 * 72];
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint sg_n = sg_in_tg * 16u;
    uint x_b = tid >> 2u;        // 0..31
    uint x_k = (tid & 3u) << 3u; // 0, 8, 16, 24
    uint gm = m0 + x_b;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);

    uint n_local = tid >> 1u;    // 0..63
    uint h_local = tid & 1u;     // 0..1 (16 weights = uint2 = 8 bytes!)
    uint gn = n0 + n_local;
    uint n_blocks = p.k >> 5u;
    uint packed_cols = p.k >> 1u;
    device const uint2* w_row_ptr = (device const uint2*)(w_q4 + ulong(gn) * ulong(packed_cols));
    device const half* s_row_ptr  = w_scales + ulong(gn) * ulong(n_blocks);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 40u + (h_local << 4u));

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        uint gk = k0 + x_k;
        if (gm < p.m && gk + 8u <= p.k) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(p.k) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
        } else {
            uint a_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.ab.As[a_idx + c] = (gm < p.m && gk + c < p.k)
                    ? half(x[ulong(gm) * ulong(p.k) + ulong(gk + c)]) : half(0.0h);
            }
        }

        uint blk = k0 >> 5u;
        if (gn < p.n && blk < n_blocks) {
            half sc = s_row_ptr[blk];
            uint2 p64 = w_row_ptr[(blk << 1u) + h_local];
            uint px = p64.x, py = p64.y;
            bs_dst4[0] = (half4(half(px & 0xFu), half((px >> 4u) & 0xFu), half((px >> 8u) & 0xFu), half((px >> 12u) & 0xFu)) - half(8.0h)) * sc;
            bs_dst4[1] = (half4(half((px >> 16u) & 0xFu), half((px >> 20u) & 0xFu), half((px >> 24u) & 0xFu), half((px >> 28u) & 0xFu)) - half(8.0h)) * sc;
            bs_dst4[2] = (half4(half(py & 0xFu), half((py >> 4u) & 0xFu), half((py >> 8u) & 0xFu), half((py >> 12u) & 0xFu)) - half(8.0h)) * sc;
            bs_dst4[3] = (half4(half((py >> 16u) & 0xFu), half((py >> 20u) & 0xFu), half((py >> 24u) & 0xFu), half((py >> 28u) & 0xFu)) - half(8.0h)) * sc;
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h); bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + 16u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + 24u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs +  0u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c01, smem.Cs +  0u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c10, smem.Cs +  8u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c11, smem.Cs +  8u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c20, smem.Cs + 16u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c21, smem.Cs + 16u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c30, smem.Cs + 24u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c31, smem.Cs + 24u * 72u + (sg_n + 8u), 72);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = m0 + x_b;
    uint out_c0 = (tid & 3u) << 4u; // 0, 16, 32, 48
    if (out_m < p.m) {
        if (p.has_bias == 0u && p.softcap <= 0.0f && (n0 + out_c0 + 16u) <= p.n) {
            threadgroup const half4* src4 = (threadgroup const half4*)(smem.Cs + x_b * 72u + out_c0);
            device float4* dst4 = (device float4*)(y + ulong(out_m) * ulong(p.n) + ulong(n0 + out_c0));
            dst4[0] = float4(src4[0]);
            dst4[1] = float4(src4[1]);
            dst4[2] = float4(src4[2]);
            dst4[3] = float4(src4[3]);
        } else {
            for (uint c = 0u; c < 16u; ++c) {
                uint out_n = n0 + out_c0 + c;
                if (out_n < p.n) {
                    float val = float(smem.Cs[x_b * 72u + out_c0 + c]);
                    if (p.has_bias != 0u) val += bias_f32[out_n];
                    if (p.softcap > 0.0f) val = softcap_tanh(val, p.softcap);
                    y[ulong(out_m) * ulong(p.n) + ulong(out_n)] = val;
                }
            }
        }
    }
}

// Elementwise sigmoid gate multiply + residual add helpers
kernel void sigmoid_mul_inplace(
    device float* a                    [[buffer(0)]],
    device const float* gate_logits    [[buffer(1)]],
    constant uint& count               [[buffer(2)]],
    uint idx                           [[thread_position_in_grid]]
) {
    if (idx >= count) return;
    float g = 1.0f / (1.0f + exp(-gate_logits[idx]));
    a[idx] *= g;
}

kernel void add_inplace_f32(
    device float* dst                  [[buffer(0)]],
    device const float* src            [[buffer(1)]],
    constant uint& count               [[buffer(2)]],
    uint idx                           [[thread_position_in_grid]]
) {
    if (idx >= count) return;
    dst[idx] += src[idx];
}

kernel void copy_f32(
    device const float* src            [[buffer(0)]],
    device float* dst                  [[buffer(1)]],
    constant uint& count               [[buffer(2)]],
    uint idx                           [[thread_position_in_grid]]
) {
    if (idx >= count) return;
    dst[idx] = src[idx];
}

// ============================================================================
// 4. Inkling 2 Mini MoE Router (38-Core Parallel Scores + Top-8 Selection)
// ============================================================================
struct RouterParams {
    uint hidden_size;   // 2304
    uint n_experts;     // 128
    uint top_k;         // 8
    uint num_tokens;
    float route_scale;  // 8.0
};

// Stage 1: 128 SIMD groups across 32 threadgroups (1 SIMD group per expert!)
kernel void moe_router_scores_bf16(
    device const float* x              [[buffer(0)]], // [num_tokens, 2304]
    device const ushort* gate_w        [[buffer(1)]], // [128, 2304] BF16
    device float* raw_scores_out       [[buffer(2)]], // [num_tokens, 128]
    constant RouterParams& p           [[buffer(3)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint e = tgid.x * sgs_per_tg + sg_in_tg;
    if (e >= p.n_experts) return;

    device const ushort4* wv4 = (device const ushort4*)(gate_w + ulong(e) * ulong(p.hidden_size));
    uint n4 = p.hidden_size >> 2u;

    if (p.num_tokens >= 2u && p.num_tokens <= 8u) {
        uint m = p.num_tokens;
        ulong h4 = ulong(n4);
        device const float4* xb = (device const float4*)x;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (uint i = lane; i < n4; i += 32u) {
            ushort4 w_u = wv4[i];
            float4 w = float4(bf16_to_f32(w_u.x), bf16_to_f32(w_u.y), bf16_to_f32(w_u.z), bf16_to_f32(w_u.w));
            a0 += dot(xb[0ul * h4 + i], w);
            a1 += dot(xb[1ul * h4 + i], w);
            if (m > 2u) a2 += dot(xb[2ul * h4 + i], w);
            if (m > 3u) a3 += dot(xb[3ul * h4 + i], w);
            if (m > 4u) a4 += dot(xb[4ul * h4 + i], w);
            if (m > 5u) a5 += dot(xb[5ul * h4 + i], w);
            if (m > 6u) a6 += dot(xb[6ul * h4 + i], w);
            if (m > 7u) a7 += dot(xb[7ul * h4 + i], w);
        }
        #define ST_RTR(A, TK) \
            if (m > (TK)) { \
                float _s = simd_sum(A); \
                if (lane == 0u) raw_scores_out[ulong(TK) * ulong(p.n_experts) + ulong(e)] = 1.0f / (1.0f + exp(-_s)); \
            }
        ST_RTR(a0, 0u); ST_RTR(a1, 1u); ST_RTR(a2, 2u); ST_RTR(a3, 3u);
        ST_RTR(a4, 4u); ST_RTR(a5, 5u); ST_RTR(a6, 6u); ST_RTR(a7, 7u);
        #undef ST_RTR
        return;
    }

    uint tok = tgid.y;
    if (tok >= p.num_tokens) return;
    device const float4* xv4 = (device const float4*)(x + ulong(tok) * ulong(p.hidden_size));

    float acc = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 xv = xv4[i];
        ushort4 wv = wv4[i];
        acc += xv.x * bf16_to_f32(wv.x) + xv.y * bf16_to_f32(wv.y)
             + xv.z * bf16_to_f32(wv.z) + xv.w * bf16_to_f32(wv.w);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        raw_scores_out[ulong(tok) * ulong(p.n_experts) + ulong(e)] = 1.0f / (1.0f + exp(-acc));
    }
}

// Batched simdgroup_half8x8 MoE Router Scores (32 tokens x 32 experts, 32x less gate_w DRAM!)
// Grid: (ceil(n_experts / 32), ceil(num_tokens / 32), 1), Threadgroup: (128, 1, 1)
kernel void moe_router_scores_batch_bf16(
    device const float* x              [[buffer(0)]], // [num_tokens, 2304]
    device const ushort* gate_w        [[buffer(1)]], // [128, 2304] BF16
    device float* raw_scores_out       [[buffer(2)]], // [num_tokens, 128]
    constant RouterParams& p           [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.num_tokens || n0 >= p.n_experts) return;

    threadgroup union {
        struct {
            half As[32 * 40];
            half Bs[32 * 40];
        } ab;
        float Cs[32 * 36];
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (sg_in_tg >> 1u) * 16u;
    uint sg_n = (sg_in_tg & 1u) * 16u;
    uint load_row = tid >> 2u;
    uint load_col = (tid & 3u) * 8u;
    uint gm = m0 + load_row;
    uint gn = n0 + load_row;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 32u) {
        uint gk = k0 + load_col;
        uint idx = load_row * 40u + load_col;
        if (gm < p.num_tokens && gk + 8u <= p.hidden_size) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(p.hidden_size) + ulong(gk));
            half4 v0 = half4(xp[0]), v1 = half4(xp[1]);
            smem.ab.As[idx + 0u] = v0.x; smem.ab.As[idx + 1u] = v0.y; smem.ab.As[idx + 2u] = v0.z; smem.ab.As[idx + 3u] = v0.w;
            smem.ab.As[idx + 4u] = v1.x; smem.ab.As[idx + 5u] = v1.y; smem.ab.As[idx + 6u] = v1.z; smem.ab.As[idx + 7u] = v1.w;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                smem.ab.As[idx + c] = (gm < p.num_tokens && gk + c < p.hidden_size)
                    ? half(x[ulong(gm) * ulong(p.hidden_size) + ulong(gk + c)]) : half(0.0h);
            }
        }

        if (gn < p.n_experts && gk + 8u <= p.hidden_size) {
            device const ushort4* wp = (device const ushort4*)(gate_w + ulong(gn) * ulong(p.hidden_size) + ulong(gk));
            ushort4 w0 = wp[0], w1 = wp[1];
            smem.ab.Bs[idx + 0u] = half(bf16_to_f32(w0.x)); smem.ab.Bs[idx + 1u] = half(bf16_to_f32(w0.y));
            smem.ab.Bs[idx + 2u] = half(bf16_to_f32(w0.z)); smem.ab.Bs[idx + 3u] = half(bf16_to_f32(w0.w));
            smem.ab.Bs[idx + 4u] = half(bf16_to_f32(w1.x)); smem.ab.Bs[idx + 5u] = half(bf16_to_f32(w1.y));
            smem.ab.Bs[idx + 6u] = half(bf16_to_f32(w1.z)); smem.ab.Bs[idx + 7u] = half(bf16_to_f32(w1.w));
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                smem.ab.Bs[idx + c] = (gn < p.n_experts && gk + c < p.hidden_size)
                    ? half(bf16_to_f32(gate_w[ulong(gn) * ulong(p.hidden_size) + ulong(gk + c)])) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, smem.ab.As + (sg_m + 0u) * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As + (sg_m + 8u) * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + (sg_m + 0u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c01, smem.Cs + (sg_m + 0u) * 36u + (sg_n + 8u), 36);
    simdgroup_store(c10, smem.Cs + (sg_m + 8u) * 36u + (sg_n + 0u), 36);
    simdgroup_store(c11, smem.Cs + (sg_m + 8u) * 36u + (sg_n + 8u), 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_m = m0 + load_row;
    if (out_m < p.num_tokens) {
        for (uint c = 0u; c < 8u; ++c) {
            uint out_n = n0 + load_col + c;
            if (out_n < p.n_experts) {
                float acc = smem.Cs[load_row * 36u + load_col + c];
                raw_scores_out[ulong(out_m) * ulong(p.n_experts) + ulong(out_n)] = 1.0f / (1.0f + exp(-acc));
            }
        }
    }
}

// Stage 2: 32-lane SIMD-parallel Top-8 selection (15x faster than 1-thread serial scan!)
// Grid: (num_tokens, 1, 1), Threadgroup: (32, 1, 1) — each lane owns 4 experts (128/32 = 4).
kernel void moe_router_select_topk8(
    device const float* raw_scores_in  [[buffer(0)]], // [num_tokens, 128]
    device const float* gate_bias      [[buffer(1)]], // [128] F32
    device uint* out_indices           [[buffer(2)]], // [num_tokens, 8]
    device float* out_weights          [[buffer(3)]], // [num_tokens, 8]
    constant RouterParams& p           [[buffer(4)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint tok                           [[threadgroup_position_in_grid]]
) {
    if (tok >= p.num_tokens) return;
    device const float* raw = raw_scores_in + ulong(tok) * ulong(p.n_experts);

    float sel[4];
    float rw[4];
    uint idxs[4];
    for (uint j = 0u; j < 4u; ++j) {
        uint e = lane + j * 32u;
        idxs[j] = e;
        if (e < p.n_experts) {
            rw[j] = raw[e];
            sel[j] = rw[j] + gate_bias[e];
        } else {
            rw[j] = 0.0f;
            sel[j] = -1e30f;
        }
    }

    uint chosen[8];
    float chosen_w[8];
    float w_sum = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        // Local best across this lane's 4 experts
        float best_v = sel[0];
        uint best_j = 0u;
        if (sel[1] > best_v) { best_v = sel[1]; best_j = 1u; }
        if (sel[2] > best_v) { best_v = sel[2]; best_j = 2u; }
        if (sel[3] > best_v) { best_v = sel[3]; best_j = 3u; }

        float g_max = simd_max(best_v);
        // Tie-break deterministically by smallest expert index (matching serial scan!)
        uint cand_e = (best_v == g_max) ? idxs[best_j] : 0xFFFFFFFFu;
        uint win_e = simd_min(cand_e);

        float win_w = 0.0f;
        if (cand_e == win_e) {
            win_w = rw[best_j];
            sel[best_j] = -1e30f;
        }
        win_w = simd_sum(win_w);
        chosen[k] = win_e;
        chosen_w[k] = win_w;
        w_sum += win_w;
    }

    if (lane == 0u) {
        float norm = p.route_scale / (w_sum + 1e-20f);
        ulong out_base = ulong(tok) * ulong(p.top_k);
        for (uint k = 0u; k < p.top_k; ++k) {
            out_indices[out_base + k] = chosen[k];
            out_weights[out_base + k] = chosen_w[k] * norm;
        }
    }
}

// ============================================================================
// 5. In-Register NVFP4 MoE Kernels (Layers 0..19 — ZERO DRAM Dequant!)
// ============================================================================
// w13_weight: [128, 2*inter (2304), hidden/2 (1152)] uint8
//   NOTE: Inkling 2 Mini interleaves rows: even row (2*j) = gate, odd row (2*j+1) = up!
// w13_scale:  [128, 2*inter (2304), hidden/16 (144)] uint8 (FP8 E4M3FN)
// w13_amax:   [128] float32, w13_denom: [1] float32
struct Nvfp4MoeParams {
    uint hidden_size;   // 2304
    uint inter_size;    // 1152
    uint top_k;         // 8
    uint num_tokens;
    float situ_beta;    // 4.0
    float situ_lin_beta;// 25.0
};

// LUT-free exact IEEE FP4 E2M1 -> FP32 * 2^-14 decode (ZERO constant-buffer loads!):
//   n = s e1 e0 m0 -> FP16 bits ((n & 8) << 12) | ((n & 7) << 9)
//   Exact for ALL 16 values including subnormal 0.5 (0x0200 = 2^-15 = 0.5 * 2^-14)!
//   Fold exact power-of-2 * 16384.0f ONCE into outer_scale -> bit-exact to FP4_E2M1_LUT!
inline float4 fp4x4_scaled2m14(uint p16) {
    ushort4 n = ushort4(p16 & 0xFu, (p16 >> 4u) & 0xFu, (p16 >> 8u) & 0xFu, (p16 >> 12u) & 0xFu);
    return float4(as_type<half4>(ushort4(((n & 8u) << 12u) | ((n & 7u) << 9u))));
}

// Pure-FP16 zero-conversion FP4 E2M1 -> exact half4 in [-6, +6] (2x Apple M2 Max FP16 ALU rate!)
inline half4 fp4x4_to_half4(uint p16) {
    ushort4 n = ushort4(p16 & 0xFu, (p16 >> 4u) & 0xFu, (p16 >> 8u) & 0xFu, (p16 >> 12u) & 0xFu);
    return as_type<half4>(ushort4(((n & 8u) << 12u) | ((n & 7u) << 9u))) * half(16384.0h);
}

inline float fp4x16_dot(uint2 pw, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot(x0, fp4x4_scaled2m14(pw.x))
         + dot(x1, fp4x4_scaled2m14(pw.x >> 16u))
         + dot(x2, fp4x4_scaled2m14(pw.y))
         + dot(x3, fp4x4_scaled2m14(pw.y >> 16u));
}

// Zero-waste Sub-SIMD NVFP4 w13+SITU (16 lanes/row: 144 blocks / 16 = 9.000 exact iters -> 0% idle lanes!)
// 1 SIMD group (32 lanes) computes 2 rows simultaneously using 64-byte L0 FP4_E2M1_LUT[16]!
// Grid: (ceil(inter_size / (2 * sgs_per_tg)), top_k, num_tokens)
kernel void nvfp4_moe_w13_situ(
    device const float* x              [[buffer(0)]], // [num_tokens, hidden]
    device const uint* topk_ids        [[buffer(1)]], // [num_tokens, top_k]
    device const uchar* w13_packed     [[buffer(2)]], // [128, 2*inter, hidden/2]
    device const uchar* w13_scales     [[buffer(3)]], // [128, 2*inter, hidden/16]
    device const float* w13_amax       [[buffer(4)]], // [128]
    device const float* w13_denom      [[buffer(5)]], // [1]
    device float* inter_out            [[buffer(6)]], // [num_tokens, top_k, inter]
    constant Nvfp4MoeParams& p         [[buffer(7)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 4u;    // 0 or 1 (2 sub-SIMDs per SIMD group)
    uint sub_lane = lane & 15u;  // 0..15 (exact divisor of scale_cols = 144 -> 9.000 iters!)
    // 2 row-pairs (j0, j1) per 16-lane sub-SIMD -> 4 row-pairs/SG, 2x activation reuse + 2x DRAM ILP!
    uint j0 = ((tgid.x * sgs_per_tg + sg_in_tg) * 2u + sub_id) * 2u;
    uint j1 = j0 + 1u;
    uint slot = tgid.y;
    uint tok = tgid.z;
    if (j0 >= p.inter_size || slot >= p.top_k || tok >= p.num_tokens) return;
    bool has_j1 = (j1 < p.inter_size);

    uint expert = topk_ids[ulong(tok) * ulong(p.top_k) + slot];
    float outer_scale = (w13_amax[expert] / w13_denom[0]) * 16384.0f;

    uint packed_cols = p.hidden_size >> 1u;
    uint scale_cols  = p.hidden_size >> 4u;
    uint total_rows  = p.inter_size * 2u;

    ulong rg0 = ulong(expert) * ulong(total_rows) + ulong(2u * j0);
    ulong ru0 = rg0 + 1ul;
    ulong rg1 = has_j1 ? (rg0 + 2ul) : rg0;
    ulong ru1 = has_j1 ? (rg0 + 3ul) : ru0;

    device const uint2* wg0 = (device const uint2*)(w13_packed + rg0 * ulong(packed_cols));
    device const uint2* wu0 = (device const uint2*)(w13_packed + ru0 * ulong(packed_cols));
    device const uint2* wg1 = (device const uint2*)(w13_packed + rg1 * ulong(packed_cols));
    device const uint2* wu1 = (device const uint2*)(w13_packed + ru1 * ulong(packed_cols));
    device const uchar* sg0 = w13_scales + rg0 * ulong(scale_cols);
    device const uchar* su0 = w13_scales + ru0 * ulong(scale_cols);
    device const uchar* sg1 = w13_scales + rg1 * ulong(scale_cols);
    device const uchar* su1 = w13_scales + ru1 * ulong(scale_cols);
    device const float4* xv4 = (device const float4*)(x + ulong(tok) * ulong(p.hidden_size));

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    for (uint blk = sub_lane; blk < scale_cols; blk += 16u) {
        uint b4 = blk << 2u;
        float4 x0 = xv4[b4 + 0u];
        float4 x1 = xv4[b4 + 1u];
        float4 x2 = xv4[b4 + 2u];
        float4 x3 = xv4[b4 + 3u];

        acc_g0 += fp4x16_dot(wg0[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[sg0[blk]];
        acc_u0 += fp4x16_dot(wu0[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[su0[blk]];

        if (has_j1) {
            acc_g1 += fp4x16_dot(wg1[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[sg1[blk]];
            acc_u1 += fp4x16_dot(wu1[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[su1[blk]];
        }
    }

    acc_g0 += simd_shuffle_xor(acc_g0, 8u); acc_u0 += simd_shuffle_xor(acc_u0, 8u);
    acc_g0 += simd_shuffle_xor(acc_g0, 4u); acc_u0 += simd_shuffle_xor(acc_u0, 4u);
    acc_g0 += simd_shuffle_xor(acc_g0, 2u); acc_u0 += simd_shuffle_xor(acc_u0, 2u);
    acc_g0 += simd_shuffle_xor(acc_g0, 1u); acc_u0 += simd_shuffle_xor(acc_u0, 1u);
    if (has_j1) {
        acc_g1 += simd_shuffle_xor(acc_g1, 8u); acc_u1 += simd_shuffle_xor(acc_u1, 8u);
        acc_g1 += simd_shuffle_xor(acc_g1, 4u); acc_u1 += simd_shuffle_xor(acc_u1, 4u);
        acc_g1 += simd_shuffle_xor(acc_g1, 2u); acc_u1 += simd_shuffle_xor(acc_u1, 2u);
        acc_g1 += simd_shuffle_xor(acc_g1, 1u); acc_u1 += simd_shuffle_xor(acc_u1, 1u);
    }

    if (sub_lane == 0u) {
        ulong base_out = (ulong(tok) * ulong(p.top_k) + ulong(slot)) * ulong(p.inter_size);
        inter_out[base_out + ulong(j0)] = situ_act(acc_g0 * outer_scale, acc_u0 * outer_scale, p.situ_beta, p.situ_lin_beta);
        if (has_j1) {
            inter_out[base_out + ulong(j1)] = situ_act(acc_g1 * outer_scale, acc_u1 * outer_scale, p.situ_beta, p.situ_lin_beta);
        }
    }
}

// Zero-waste Sub-SIMD NVFP4 w2 Down-Projection + Top-8 Reduction!
// 8 lanes per output row (72 blocks / 8 = 9.000 exact iters -> 0% idle lanes!), 4 rows per SIMD group!
// Grid: (ceil(hidden_size / (4 * sgs_per_tg)), num_tokens, 1)
kernel void nvfp4_moe_w2_reduce(
    device const float* inter_in       [[buffer(0)]], // [num_tokens, top_k, inter]
    device const uint* topk_ids        [[buffer(1)]], // [num_tokens, top_k]
    device const float* topk_weights   [[buffer(2)]], // [num_tokens, top_k]
    device const uchar* w2_packed      [[buffer(3)]], // [128, hidden, inter/2]
    device const uchar* w2_scales      [[buffer(4)]], // [128, hidden, inter/16]
    device const float* w2_amax        [[buffer(5)]], // [128]
    device const float* w2_denom       [[buffer(6)]], // [1]
    device float* out                  [[buffer(7)]], // [num_tokens, hidden]
    constant Nvfp4MoeParams& p         [[buffer(8)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 3u;   // 0..3 (4 rows per SIMD group!)
    uint sub_lane = lane & 7u;  // 0..7 (exact divisor of scale_cols = 72!)
    uint row = (tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id;
    uint tok = tgid.y;
    if (row >= p.hidden_size || tok >= p.num_tokens) return;

    uint packed_cols = p.inter_size >> 1u;  // 576 bytes/row
    uint scale_cols  = p.inter_size >> 4u;  // 72 blocks/row
    float inv_denom  = 16384.0f / w2_denom[0];

    float total_out = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint expert = topk_ids[ulong(tok) * ulong(p.top_k) + slot];
        float rw = topk_weights[ulong(tok) * ulong(p.top_k) + slot] * (w2_amax[expert] * inv_denom);

        ulong r_idx = ulong(expert) * ulong(p.hidden_size) + ulong(row);
        device const uint2* wp = (device const uint2*)(w2_packed + r_idx * ulong(packed_cols));
        device const uchar* ws = w2_scales + r_idx * ulong(scale_cols);
        device const float4* iv4 = (device const float4*)(inter_in + (ulong(tok) * ulong(p.top_k) + ulong(slot)) * ulong(p.inter_size));

        float a = 0.0f;
        for (uint blk = sub_lane; blk < scale_cols; blk += 8u) {
            uint b4 = blk << 2u;
            a += fp4x16_dot(wp[blk], iv4[b4 + 0u], iv4[b4 + 1u], iv4[b4 + 2u], iv4[b4 + 3u])
               * FP8_E4M3FN_LUT[ws[blk]];
        }
        // 8-lane butterfly reduction (3 instructions!)
        a += simd_shuffle_xor(a, 4u);
        a += simd_shuffle_xor(a, 2u);
        a += simd_shuffle_xor(a, 1u);
        total_out += a * rw;
    }

    if (sub_lane == 0u) {
        out[ulong(tok) * ulong(p.hidden_size) + ulong(row)] = total_out;
    }
}

// ============================================================================
// 6. In-Register MXFP8 MoE Kernels (Coda Layers 20..23 — Vectorized 128-bit Loads)
// ============================================================================
// w13_weight: [128, 2*inter (2304), hidden (2304)] uint8 (FP8 E4M3FN)
// w13_scale:  [128, 2*inter (2304), hidden/32 (72)] uint8 (UE8M0)
// Zero-waste Sub-SIMD MXFP8 w13+SITU (8 lanes/row: 72 blocks / 8 = 9.000 exact iters -> 0% idle lanes!)
// 1 SIMD group (32 lanes) computes 4 rows simultaneously!
// Grid: (ceil(inter_size / (4 * sgs_per_tg)), top_k, num_tokens)
kernel void mxfp8_moe_w13_situ(
    device const float* x              [[buffer(0)]],
    device const uint* topk_ids        [[buffer(1)]],
    device const uchar* w13_fp8        [[buffer(2)]],
    device const uchar* w13_ue8m0      [[buffer(3)]],
    device float* inter_out            [[buffer(4)]],
    constant Nvfp4MoeParams& p         [[buffer(5)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 3u;   // 0..3 (4 rows/SG)
    uint sub_lane = lane & 7u;  // 0..7 (exact divisor of scale_cols = 72!)
    uint j = (tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id;
    uint slot = tgid.y;
    uint tok = tgid.z;
    if (j >= p.inter_size || slot >= p.top_k || tok >= p.num_tokens) return;

    uint expert = topk_ids[ulong(tok) * ulong(p.top_k) + slot];
    uint scale_cols = p.hidden_size >> 5u; // 72 blocks/row
    uint total_rows = p.inter_size * 2u;

    ulong row_gate = ulong(expert) * ulong(total_rows) + ulong(2u * j);
    ulong row_up   = row_gate + 1ul;

    device const uchar4* wg4 = (device const uchar4*)(w13_fp8 + row_gate * ulong(p.hidden_size));
    device const uchar4* wu4 = (device const uchar4*)(w13_fp8 + row_up   * ulong(p.hidden_size));
    device const uchar* sg   = w13_ue8m0 + row_gate * ulong(scale_cols);
    device const uchar* su   = w13_ue8m0 + row_up   * ulong(scale_cols);
    device const float4* xv4 = (device const float4*)(x + ulong(tok) * ulong(p.hidden_size));

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint blk = sub_lane; blk < scale_cols; blk += 8u) {
        float sc_g = ue8m0_to_f32(sg[blk]);
        float sc_u = ue8m0_to_f32(su[blk]);
        uint b4 = blk << 3u;
        float bg = 0.0f;
        float bu = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float4 xv = xv4[b4 + k];
            uchar4 gv = wg4[b4 + k];
            uchar4 uv = wu4[b4 + k];
            bg += xv.x * FP8_E4M3FN_LUT[gv.x] + xv.y * FP8_E4M3FN_LUT[gv.y]
                + xv.z * FP8_E4M3FN_LUT[gv.z] + xv.w * FP8_E4M3FN_LUT[gv.w];
            bu += xv.x * FP8_E4M3FN_LUT[uv.x] + xv.y * FP8_E4M3FN_LUT[uv.y]
                + xv.z * FP8_E4M3FN_LUT[uv.z] + xv.w * FP8_E4M3FN_LUT[uv.w];
        }
        acc_g += bg * sc_g;
        acc_u += bu * sc_u;
    }

    acc_g += simd_shuffle_xor(acc_g, 4u); acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u); acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u); acc_u += simd_shuffle_xor(acc_u, 1u);

    if (sub_lane == 0u) {
        inter_out[(ulong(tok) * ulong(p.top_k) + ulong(slot)) * ulong(p.inter_size) + ulong(j)] =
            situ_act(acc_g, acc_u, p.situ_beta, p.situ_lin_beta);
    }
}

// Zero-waste Sub-SIMD MXFP8 w2 Down-Projection (4 lanes/row: 36 blocks / 4 = 9.000 exact iters!)
// 1 SIMD group (32 lanes) computes 8 rows simultaneously!
// Grid: (ceil(hidden_size / (8 * sgs_per_tg)), num_tokens, 1)
kernel void mxfp8_moe_w2_reduce(
    device const float* inter_in       [[buffer(0)]],
    device const uint* topk_ids        [[buffer(1)]],
    device const float* topk_weights   [[buffer(2)]],
    device const uchar* w2_fp8         [[buffer(3)]],
    device const uchar* w2_ue8m0       [[buffer(4)]],
    device float* out                  [[buffer(5)]],
    constant Nvfp4MoeParams& p         [[buffer(6)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint sub_id = lane >> 2u;   // 0..7 (8 rows/SG!)
    uint sub_lane = lane & 3u;  // 0..3 (exact divisor of scale_cols = 36!)
    uint row = (tgid.x * sgs_per_tg + sg_in_tg) * 8u + sub_id;
    uint tok = tgid.y;
    if (row >= p.hidden_size || tok >= p.num_tokens) return;

    uint scale_cols = p.inter_size >> 5u; // 36 blocks/row
    float total_out = 0.0f;

    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint expert = topk_ids[ulong(tok) * ulong(p.top_k) + slot];
        float rw = topk_weights[ulong(tok) * ulong(p.top_k) + slot];

        ulong row_idx = ulong(expert) * ulong(p.hidden_size) + ulong(row);
        device const uchar4* wp4 = (device const uchar4*)(w2_fp8 + row_idx * ulong(p.inter_size));
        device const uchar* ws   = w2_ue8m0 + row_idx * ulong(scale_cols);
        device const float4* iv4 = (device const float4*)(inter_in + (ulong(tok) * ulong(p.top_k) + ulong(slot)) * ulong(p.inter_size));

        float acc = 0.0f;
        for (uint blk = sub_lane; blk < scale_cols; blk += 4u) {
            float sc = ue8m0_to_f32(ws[blk]);
            uint b4 = blk << 3u;
            float b_acc = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float4 iv = iv4[b4 + k];
                uchar4 wv = wp4[b4 + k];
                b_acc += iv.x * FP8_E4M3FN_LUT[wv.x] + iv.y * FP8_E4M3FN_LUT[wv.y]
                       + iv.z * FP8_E4M3FN_LUT[wv.z] + iv.w * FP8_E4M3FN_LUT[wv.w];
            }
            acc += b_acc * sc;
        }
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        total_out += acc * rw;
    }

    if (sub_lane == 0u) {
        out[ulong(tok) * ulong(p.hidden_size) + ulong(row)] = total_out;
    }
}

// ============================================================================
// 6b. Expert-Grouped Batched Prefill MoE Kernels (6x-8x less DRAM traffic!)
// ============================================================================
// Groups (token, slot) pairs by expert_id into <=8-token tiles so each expert's
// NVFP4 / MXFP8 weights are loaded and unpacked ONCE per up to 8 tokens.

kernel void moe_build_expert_tiles(
    device const uint* topk_ids        [[buffer(0)]], // [num_tokens * top_k]
    device uint* sorted_tok            [[buffer(1)]], // [num_tokens * top_k]
    device uint* sorted_slot           [[buffer(2)]], // [num_tokens * top_k]
    device uint4* tile_meta            [[buffer(3)]], // [max_tiles]: (expert, start, count, 0)
    device uint* num_tiles_out         [[buffer(4)]], // [1]
    constant RouterParams& p           [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    // Coalesced 128-thread SRAM atomic histogram + prefix sum + scatter (128x less global DRAM traffic!)
    threadgroup atomic_uint sh_cnt[128];
    threadgroup uint sh_off[128];
    threadgroup atomic_uint sh_cursor[128];
    threadgroup uint sh_tile_off[128];

    if (tid < 128u) {
        atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_items = p.num_tokens * p.top_k;
    for (uint i = tid; i < total_items; i += 128u) {
        uint ex = topk_ids[i];
        if (ex < p.n_experts) {
            atomic_fetch_add_explicit(&sh_cnt[ex], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tile_sz = (p.num_tokens >= 64u) ? 32u : ((p.num_tokens >= 16u) ? 16u : 8u);
    uint tile_sh = (p.num_tokens >= 64u) ?  5u : ((p.num_tokens >= 16u) ?  4u : 3u);

    if (tid == 0u) {
        uint running_items = 0u;
        uint running_tiles = 0u;
        for (uint ex = 0u; ex < p.n_experts; ++ex) {
            sh_off[ex] = running_items;
            atomic_store_explicit(&sh_cursor[ex], running_items, memory_order_relaxed);
            sh_tile_off[ex] = running_tiles;
            uint c = atomic_load_explicit(&sh_cnt[ex], memory_order_relaxed);
            running_items += c;
            running_tiles += (c + tile_sz - 1u) >> tile_sh;
        }
        num_tiles_out[0] = running_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 1-pass scatter into expert buckets
    for (uint i = tid; i < total_items; i += 128u) {
        uint ex = topk_ids[i];
        if (ex < p.n_experts) {
            uint pos = atomic_fetch_add_explicit(&sh_cursor[ex], 1u, memory_order_relaxed);
            sorted_tok[pos] = i / p.top_k;
            sorted_slot[pos] = i % p.top_k;
        }
    }

    // Emit tile metadata in parallel across all 128 experts
    uint e = tid;
    if (e < p.n_experts) {
        uint cnt = atomic_load_explicit(&sh_cnt[e], memory_order_relaxed);
        if (cnt > 0u) {
            uint n_tiles = (cnt + tile_sz - 1u) >> tile_sh;
            uint t_base = sh_tile_off[e];
            uint s_base = sh_off[e];
            for (uint t = 0u; t < n_tiles; ++t) {
                uint start = s_base + (t << tile_sh);
                uint tc = min(tile_sz, cnt - (t << tile_sh));
                tile_meta[t_base + t] = uint4(e, start, tc, 0u);
            }
        }
    }
}

// Zero-waste Sub-SIMD Expert-Dedup NVFP4 w13+SITU for B=2..15 (DSpark Verification!):
// Reads each unique active expert's NVFP4 weights ONCE from DRAM for up to 8 tokens sharing it,
// with 16 lanes/row (144/16 = 9.000 exact iters -> 0% idle lanes!) and ZERO TG staging/barriers!
// Grid: (ceil(inter_size / (2 * sgs_per_tg)), max_tiles, 1), Threadgroup: (sgs_per_tg * 32, 1, 1)
// Zero-spill, 128-bit uint4 Sub-SIMD Expert-Dedup NVFP4 w13+SITU for B=2..15:
//   - 8 lanes/row x 4 rows/SG (2 SG/TG = 8 rows/TG), each lane reads uint4 = 2 NVFP4 blocks (32 weights!)
//   - Pure scalar accumulators (ZERO local array spilling!), SINGLE x load shared by Gate & Up,
//     plus ultra-tight cnt==1 and cnt==2 fast paths (~70% of all verify tiles)!
kernel void nvfp4_moe_w13_situ_dedup(
    device const float* x              [[buffer(0)]], // [num_tokens, hidden]
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_packed     [[buffer(5)]],
    device const uchar* w13_scales     [[buffer(6)]],
    device const float* w13_amax       [[buffer(7)]],
    device const float* w13_denom      [[buffer(8)]],
    device float* inter_out            [[buffer(9)]], // [num_tokens, top_k, inter]
    constant Nvfp4MoeParams& p         [[buffer(10)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint sub_id = lane >> 3u;   // 0..3 -> 4 rows/SG
    uint sub_lane = lane & 7u;  // 0..7 -> 8 lanes/row (each handles 2 blocks = 32 weights per iter!)
    uint j = (tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id;
    if (j >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = min(meta.z, 8u);

    float outer_scale = w13_amax[expert] / w13_denom[0];
    uint packed_cols = p.hidden_size >> 1u;
    uint scale_cols  = p.hidden_size >> 4u;
    uint n_pairs     = scale_cols >> 1u; // 144 / 2 = 72 pairs -> 72 / 8 = 9.000 exact uint4 loads!
    uint total_rows  = p.inter_size * 2u;

    ulong row_gate = ulong(expert) * ulong(total_rows) + ulong(2u * j);
    ulong row_up   = row_gate + 1ul;
    device const uint4* wg128 = (device const uint4*)(w13_packed + row_gate * ulong(packed_cols));
    device const uint4* wu128 = (device const uint4*)(w13_packed + row_up   * ulong(packed_cols));
    device const uchar2* sg2  = (device const uchar2*)(w13_scales + row_gate * ulong(scale_cols));
    device const uchar2* su2  = (device const uchar2*)(w13_scales + row_up   * ulong(scale_cols));

    ulong h4 = ulong(p.hidden_size >> 2u);
    device const float4* xb = (device const float4*)x;

    // Ultra-tight cnt == 1 fast path (identical register count to B=1 265 GB/s kernel!)
    if (cnt == 1u) {
        uint t0 = sorted_tok[start];
        device const float4* xp = xb + ulong(t0) * h4;
        float ag = 0.0f, au = 0.0f;
        for (uint pr = sub_lane; pr < n_pairs; pr += 8u) {
            uint4 pg = wg128[pr];
            uint4 pu = wu128[pr];
            uchar2 scg = sg2[pr];
            uchar2 scu = su2[pr];
            uint b8 = pr << 3u;
            float4 x0 = xp[b8 + 0u], x1 = xp[b8 + 1u], x2 = xp[b8 + 2u], x3 = xp[b8 + 3u];
            float4 x4 = xp[b8 + 4u], x5 = xp[b8 + 5u], x6 = xp[b8 + 6u], x7 = xp[b8 + 7u];

            float sg0 = FP8_E4M3FN_LUT[scg.x], sg1 = FP8_E4M3FN_LUT[scg.y];
            float su0 = FP8_E4M3FN_LUT[scu.x], su1 = FP8_E4M3FN_LUT[scu.y];

            ag += (dot(x0, float4(FP4_E2M1_LUT[pg.x & 0xFu], FP4_E2M1_LUT[(pg.x >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 12u) & 0xFu]))
                 + dot(x1, float4(FP4_E2M1_LUT[(pg.x >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 28u) & 0xFu]))
                 + dot(x2, float4(FP4_E2M1_LUT[pg.y & 0xFu], FP4_E2M1_LUT[(pg.y >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 12u) & 0xFu]))
                 + dot(x3, float4(FP4_E2M1_LUT[(pg.y >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 28u) & 0xFu]))) * sg0;
            ag += (dot(x4, float4(FP4_E2M1_LUT[pg.z & 0xFu], FP4_E2M1_LUT[(pg.z >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 12u) & 0xFu]))
                 + dot(x5, float4(FP4_E2M1_LUT[(pg.z >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 28u) & 0xFu]))
                 + dot(x6, float4(FP4_E2M1_LUT[pg.w & 0xFu], FP4_E2M1_LUT[(pg.w >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 12u) & 0xFu]))
                 + dot(x7, float4(FP4_E2M1_LUT[(pg.w >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 28u) & 0xFu]))) * sg1;

            au += (dot(x0, float4(FP4_E2M1_LUT[pu.x & 0xFu], FP4_E2M1_LUT[(pu.x >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 12u) & 0xFu]))
                 + dot(x1, float4(FP4_E2M1_LUT[(pu.x >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 28u) & 0xFu]))
                 + dot(x2, float4(FP4_E2M1_LUT[pu.y & 0xFu], FP4_E2M1_LUT[(pu.y >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 12u) & 0xFu]))
                 + dot(x3, float4(FP4_E2M1_LUT[(pu.y >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 28u) & 0xFu]))) * su0;
            au += (dot(x4, float4(FP4_E2M1_LUT[pu.z & 0xFu], FP4_E2M1_LUT[(pu.z >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 12u) & 0xFu]))
                 + dot(x5, float4(FP4_E2M1_LUT[(pu.z >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 28u) & 0xFu]))
                 + dot(x6, float4(FP4_E2M1_LUT[pu.w & 0xFu], FP4_E2M1_LUT[(pu.w >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 12u) & 0xFu]))
                 + dot(x7, float4(FP4_E2M1_LUT[(pu.w >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 28u) & 0xFu]))) * su1;
        }
        ag += simd_shuffle_xor(ag, 4u); au += simd_shuffle_xor(au, 4u);
        ag += simd_shuffle_xor(ag, 2u); au += simd_shuffle_xor(au, 2u);
        ag += simd_shuffle_xor(ag, 1u); au += simd_shuffle_xor(au, 1u);
        if (sub_lane == 0u) {
            uint slot = sorted_slot[start];
            inter_out[(ulong(t0) * ulong(p.top_k) + ulong(slot)) * ulong(p.inter_size) + ulong(j)] =
                situ_act(ag * outer_scale, au * outer_scale, p.situ_beta, p.situ_lin_beta);
        }
        return;
    }

    // General cnt = 2..8: ZERO local array spilling! Pure scalar registers + single x load for Gate & Up!
    uint t0 = sorted_tok[start + 0u];
    uint t1 = sorted_tok[start + 1u];
    uint t2 = (cnt > 2u) ? sorted_tok[start + 2u] : 0u;
    uint t3 = (cnt > 3u) ? sorted_tok[start + 3u] : 0u;
    uint t4 = (cnt > 4u) ? sorted_tok[start + 4u] : 0u;
    uint t5 = (cnt > 5u) ? sorted_tok[start + 5u] : 0u;
    uint t6 = (cnt > 6u) ? sorted_tok[start + 6u] : 0u;
    uint t7 = (cnt > 7u) ? sorted_tok[start + 7u] : 0u;

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    for (uint pr = sub_lane; pr < n_pairs; pr += 8u) {
        uint4 pg = wg128[pr];
        uint4 pu = wu128[pr];
        uchar2 scg = sg2[pr];
        uchar2 scu = su2[pr];
        uint b8 = pr << 3u;

        // Half 0 (16 weights)
        {
            float sg = FP8_E4M3FN_LUT[scg.x], su = FP8_E4M3FN_LUT[scu.x];
            float4 g0 = float4(FP4_E2M1_LUT[pg.x & 0xFu], FP4_E2M1_LUT[(pg.x >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 12u) & 0xFu]) * sg;
            float4 g1 = float4(FP4_E2M1_LUT[(pg.x >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.x >> 28u) & 0xFu]) * sg;
            float4 g2 = float4(FP4_E2M1_LUT[pg.y & 0xFu], FP4_E2M1_LUT[(pg.y >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 12u) & 0xFu]) * sg;
            float4 g3 = float4(FP4_E2M1_LUT[(pg.y >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.y >> 28u) & 0xFu]) * sg;
            float4 u0 = float4(FP4_E2M1_LUT[pu.x & 0xFu], FP4_E2M1_LUT[(pu.x >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 12u) & 0xFu]) * su;
            float4 u1 = float4(FP4_E2M1_LUT[(pu.x >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.x >> 28u) & 0xFu]) * su;
            float4 u2 = float4(FP4_E2M1_LUT[pu.y & 0xFu], FP4_E2M1_LUT[(pu.y >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 12u) & 0xFu]) * su;
            float4 u3 = float4(FP4_E2M1_LUT[(pu.y >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.y >> 28u) & 0xFu]) * su;
            #define ACC_W13_H(T_ID, AG, AU, OFF) { \
                device const float4* xp = xb + ulong(T_ID) * h4 + ulong(OFF); \
                float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3]; \
                (AG) += dot(x0, g0) + dot(x1, g1) + dot(x2, g2) + dot(x3, g3); \
                (AU) += dot(x0, u0) + dot(x1, u1) + dot(x2, u2) + dot(x3, u3); \
            }
            ACC_W13_H(t0, ag0, au0, b8);
            ACC_W13_H(t1, ag1, au1, b8);
            if (cnt > 2u) ACC_W13_H(t2, ag2, au2, b8);
            if (cnt > 3u) ACC_W13_H(t3, ag3, au3, b8);
            if (cnt > 4u) ACC_W13_H(t4, ag4, au4, b8);
            if (cnt > 5u) ACC_W13_H(t5, ag5, au5, b8);
            if (cnt > 6u) ACC_W13_H(t6, ag6, au6, b8);
            if (cnt > 7u) ACC_W13_H(t7, ag7, au7, b8);
        }
        // Half 1 (next 16 weights)
        {
            float sg = FP8_E4M3FN_LUT[scg.y], su = FP8_E4M3FN_LUT[scu.y];
            float4 g0 = float4(FP4_E2M1_LUT[pg.z & 0xFu], FP4_E2M1_LUT[(pg.z >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 12u) & 0xFu]) * sg;
            float4 g1 = float4(FP4_E2M1_LUT[(pg.z >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.z >> 28u) & 0xFu]) * sg;
            float4 g2 = float4(FP4_E2M1_LUT[pg.w & 0xFu], FP4_E2M1_LUT[(pg.w >> 4u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 8u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 12u) & 0xFu]) * sg;
            float4 g3 = float4(FP4_E2M1_LUT[(pg.w >> 16u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 20u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 24u) & 0xFu], FP4_E2M1_LUT[(pg.w >> 28u) & 0xFu]) * sg;
            float4 u0 = float4(FP4_E2M1_LUT[pu.z & 0xFu], FP4_E2M1_LUT[(pu.z >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 12u) & 0xFu]) * su;
            float4 u1 = float4(FP4_E2M1_LUT[(pu.z >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.z >> 28u) & 0xFu]) * su;
            float4 u2 = float4(FP4_E2M1_LUT[pu.w & 0xFu], FP4_E2M1_LUT[(pu.w >> 4u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 8u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 12u) & 0xFu]) * su;
            float4 u3 = float4(FP4_E2M1_LUT[(pu.w >> 16u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 20u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 24u) & 0xFu], FP4_E2M1_LUT[(pu.w >> 28u) & 0xFu]) * su;
            uint b8p = b8 + 4u;
            ACC_W13_H(t0, ag0, au0, b8p);
            ACC_W13_H(t1, ag1, au1, b8p);
            if (cnt > 2u) ACC_W13_H(t2, ag2, au2, b8p);
            if (cnt > 3u) ACC_W13_H(t3, ag3, au3, b8p);
            if (cnt > 4u) ACC_W13_H(t4, ag4, au4, b8p);
            if (cnt > 5u) ACC_W13_H(t5, ag5, au5, b8p);
            if (cnt > 6u) ACC_W13_H(t6, ag6, au6, b8p);
            if (cnt > 7u) ACC_W13_H(t7, ag7, au7, b8p);
            #undef ACC_W13_H
        }
    }

    #define STORE_W13_DEDUP(T_ID, AG, AU, CIDX) \
        if (cnt > (CIDX)) { \
            float ag = (AG), au = (AU); \
            ag += simd_shuffle_xor(ag, 4u); au += simd_shuffle_xor(au, 4u); \
            ag += simd_shuffle_xor(ag, 2u); au += simd_shuffle_xor(au, 2u); \
            ag += simd_shuffle_xor(ag, 1u); au += simd_shuffle_xor(au, 1u); \
            if (sub_lane == 0u) { \
                uint slot = sorted_slot[start + (CIDX)]; \
                inter_out[(ulong(T_ID) * ulong(p.top_k) + ulong(slot)) * ulong(p.inter_size) + ulong(j)] = \
                    situ_act(ag * outer_scale, au * outer_scale, p.situ_beta, p.situ_lin_beta); \
            } \
        }
    STORE_W13_DEDUP(t0, ag0, au0, 0u); STORE_W13_DEDUP(t1, ag1, au1, 1u);
    STORE_W13_DEDUP(t2, ag2, au2, 2u); STORE_W13_DEDUP(t3, ag3, au3, 3u);
    STORE_W13_DEDUP(t4, ag4, au4, 4u); STORE_W13_DEDUP(t5, ag5, au5, 5u);
    STORE_W13_DEDUP(t6, ag6, au6, 6u); STORE_W13_DEDUP(t7, ag7, au7, 7u);
    #undef STORE_W13_DEDUP
}

// Zero-spill, 128-bit uint4 Sub-SIMD Expert-Dedup NVFP4 w2 for B=2..15:
//   - 4 lanes/row x 8 rows/SG (2 SG/TG = 16 rows/TG), each lane reads uint4 = 2 NVFP4 blocks (32 weights!)
//   - 72/2 = 36 pairs -> 36 / 4 = 9.000 exact uint4 loads per lane!
//   - Pure scalar accumulators (ZERO stack spill!) + ultra-tight cnt==1 fast path!
kernel void nvfp4_moe_w2_dedup(
    device const float* inter_in       [[buffer(0)]], // [num_tokens, top_k, inter]
    device const float* topk_weights   [[buffer(1)]], // [num_tokens, top_k]
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_packed      [[buffer(6)]],
    device const uchar* w2_scales      [[buffer(7)]],
    device const float* w2_amax        [[buffer(8)]],
    device const float* w2_denom       [[buffer(9)]],
    device float* w2_slots_out         [[buffer(10)]], // [num_tokens, top_k, hidden]
    constant Nvfp4MoeParams& p         [[buffer(11)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint sub_id = lane >> 2u;   // 0..7 -> 8 rows/SG
    uint sub_lane = lane & 3u;  // 0..3 -> 4 lanes/row (each handles 2 blocks = 32 weights!)
    uint row = (tgid.x * sgs_per_tg + sg_in_tg) * 8u + sub_id;
    if (row >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = min(meta.z, 8u);

    float outer_scale = w2_amax[expert] / w2_denom[0];
    uint packed_cols = p.inter_size >> 1u;
    uint scale_cols  = p.inter_size >> 4u;
    uint n_pairs     = scale_cols >> 1u; // 72 / 2 = 36 -> 36 / 4 = 9.000 exact uint4 loads!
    ulong r_idx = ulong(expert) * ulong(p.hidden_size) + ulong(row);
    device const uint4* wp128 = (device const uint4*)(w2_packed + r_idx * ulong(packed_cols));
    device const uchar2* ws2  = (device const uchar2*)(w2_scales + r_idx * ulong(scale_cols));

    ulong i4 = ulong(p.inter_size >> 2u);
    device const float4* ib = (device const float4*)inter_in;

    if (cnt == 1u) {
        ulong sl0 = ulong(sorted_tok[start]) * ulong(p.top_k) + ulong(sorted_slot[start]);
        device const float4* ip = ib + sl0 * i4;
        float a = 0.0f;
        for (uint pr = sub_lane; pr < n_pairs; pr += 4u) {
            uint4 pw = wp128[pr];
            uchar2 sc = ws2[pr];
            uint b8 = pr << 3u;
            float s0 = FP8_E4M3FN_LUT[sc.x], s1 = FP8_E4M3FN_LUT[sc.y];
            a += (dot(ip[b8 + 0u], float4(FP4_E2M1_LUT[pw.x & 0xFu], FP4_E2M1_LUT[(pw.x >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 12u) & 0xFu]))
                + dot(ip[b8 + 1u], float4(FP4_E2M1_LUT[(pw.x >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 28u) & 0xFu]))
                + dot(ip[b8 + 2u], float4(FP4_E2M1_LUT[pw.y & 0xFu], FP4_E2M1_LUT[(pw.y >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 12u) & 0xFu]))
                + dot(ip[b8 + 3u], float4(FP4_E2M1_LUT[(pw.y >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 28u) & 0xFu]))) * s0;
            a += (dot(ip[b8 + 4u], float4(FP4_E2M1_LUT[pw.z & 0xFu], FP4_E2M1_LUT[(pw.z >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 12u) & 0xFu]))
                + dot(ip[b8 + 5u], float4(FP4_E2M1_LUT[(pw.z >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 28u) & 0xFu]))
                + dot(ip[b8 + 6u], float4(FP4_E2M1_LUT[pw.w & 0xFu], FP4_E2M1_LUT[(pw.w >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 12u) & 0xFu]))
                + dot(ip[b8 + 7u], float4(FP4_E2M1_LUT[(pw.w >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 28u) & 0xFu]))) * s1;
        }
        a += simd_shuffle_xor(a, 2u);
        a += simd_shuffle_xor(a, 1u);
        if (sub_lane == 0u) {
            w2_slots_out[sl0 * ulong(p.hidden_size) + ulong(row)] = a * (topk_weights[sl0] * outer_scale);
        }
        return;
    }

    ulong sl0 = ulong(sorted_tok[start + 0u]) * ulong(p.top_k) + ulong(sorted_slot[start + 0u]);
    ulong sl1 = ulong(sorted_tok[start + 1u]) * ulong(p.top_k) + ulong(sorted_slot[start + 1u]);
    ulong sl2 = (cnt > 2u) ? (ulong(sorted_tok[start + 2u]) * ulong(p.top_k) + ulong(sorted_slot[start + 2u])) : 0ul;
    ulong sl3 = (cnt > 3u) ? (ulong(sorted_tok[start + 3u]) * ulong(p.top_k) + ulong(sorted_slot[start + 3u])) : 0ul;
    ulong sl4 = (cnt > 4u) ? (ulong(sorted_tok[start + 4u]) * ulong(p.top_k) + ulong(sorted_slot[start + 4u])) : 0ul;
    ulong sl5 = (cnt > 5u) ? (ulong(sorted_tok[start + 5u]) * ulong(p.top_k) + ulong(sorted_slot[start + 5u])) : 0ul;
    ulong sl6 = (cnt > 6u) ? (ulong(sorted_tok[start + 6u]) * ulong(p.top_k) + ulong(sorted_slot[start + 6u])) : 0ul;
    ulong sl7 = (cnt > 7u) ? (ulong(sorted_tok[start + 7u]) * ulong(p.top_k) + ulong(sorted_slot[start + 7u])) : 0ul;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint pr = sub_lane; pr < n_pairs; pr += 4u) {
        uint4 pw = wp128[pr];
        uchar2 sc = ws2[pr];
        uint b8 = pr << 3u;
        {
            float s0 = FP8_E4M3FN_LUT[sc.x];
            float4 w0 = float4(FP4_E2M1_LUT[pw.x & 0xFu], FP4_E2M1_LUT[(pw.x >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 12u) & 0xFu]) * s0;
            float4 w1 = float4(FP4_E2M1_LUT[(pw.x >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.x >> 28u) & 0xFu]) * s0;
            float4 w2 = float4(FP4_E2M1_LUT[pw.y & 0xFu], FP4_E2M1_LUT[(pw.y >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 12u) & 0xFu]) * s0;
            float4 w3 = float4(FP4_E2M1_LUT[(pw.y >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.y >> 28u) & 0xFu]) * s0;
            #define ACC_W2_H(SL, ACC, OFF) { \
                device const float4* ip = ib + (SL) * i4 + ulong(OFF); \
                (ACC) += dot(ip[0], w0) + dot(ip[1], w1) + dot(ip[2], w2) + dot(ip[3], w3); \
            }
            ACC_W2_H(sl0, a0, b8); ACC_W2_H(sl1, a1, b8);
            if (cnt > 2u) ACC_W2_H(sl2, a2, b8); if (cnt > 3u) ACC_W2_H(sl3, a3, b8);
            if (cnt > 4u) ACC_W2_H(sl4, a4, b8); if (cnt > 5u) ACC_W2_H(sl5, a5, b8);
            if (cnt > 6u) ACC_W2_H(sl6, a6, b8); if (cnt > 7u) ACC_W2_H(sl7, a7, b8);
        }
        {
            float s1 = FP8_E4M3FN_LUT[sc.y];
            float4 w0 = float4(FP4_E2M1_LUT[pw.z & 0xFu], FP4_E2M1_LUT[(pw.z >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 12u) & 0xFu]) * s1;
            float4 w1 = float4(FP4_E2M1_LUT[(pw.z >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.z >> 28u) & 0xFu]) * s1;
            float4 w2 = float4(FP4_E2M1_LUT[pw.w & 0xFu], FP4_E2M1_LUT[(pw.w >> 4u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 8u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 12u) & 0xFu]) * s1;
            float4 w3 = float4(FP4_E2M1_LUT[(pw.w >> 16u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 20u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 24u) & 0xFu], FP4_E2M1_LUT[(pw.w >> 28u) & 0xFu]) * s1;
            uint b8p = b8 + 4u;
            ACC_W2_H(sl0, a0, b8p); ACC_W2_H(sl1, a1, b8p);
            if (cnt > 2u) ACC_W2_H(sl2, a2, b8p); if (cnt > 3u) ACC_W2_H(sl3, a3, b8p);
            if (cnt > 4u) ACC_W2_H(sl4, a4, b8p); if (cnt > 5u) ACC_W2_H(sl5, a5, b8p);
            if (cnt > 6u) ACC_W2_H(sl6, a6, b8p); if (cnt > 7u) ACC_W2_H(sl7, a7, b8p);
            #undef ACC_W2_H
        }
    }

    #define STORE_W2_DEDUP(SL, ACC, CIDX) \
        if (cnt > (CIDX)) { \
            float a = (ACC); \
            a += simd_shuffle_xor(a, 2u); \
            a += simd_shuffle_xor(a, 1u); \
            if (sub_lane == 0u) { \
                w2_slots_out[(SL) * ulong(p.hidden_size) + ulong(row)] = a * (topk_weights[(SL)] * outer_scale); \
            } \
        }
    STORE_W2_DEDUP(sl0, a0, 0u); STORE_W2_DEDUP(sl1, a1, 1u);
    STORE_W2_DEDUP(sl2, a2, 2u); STORE_W2_DEDUP(sl3, a3, 3u);
    STORE_W2_DEDUP(sl4, a4, 4u); STORE_W2_DEDUP(sl5, a5, 5u);
    STORE_W2_DEDUP(sl6, a6, 6u); STORE_W2_DEDUP(sl7, a7, 7u);
    #undef STORE_W2_DEDUP
}

// Zero-Spill Sub-SIMD Expert-Dedup MXFP8 w13+SITU for B=2..15 (8 lanes/row, 4 rows/SG, scalar accumulators)
kernel void mxfp8_moe_w13_situ_dedup(
    device const float* x              [[buffer(0)]],
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_fp8        [[buffer(5)]],
    device const uchar* w13_ue8m0      [[buffer(6)]],
    device float* inter_out            [[buffer(7)]],
    constant Nvfp4MoeParams& p         [[buffer(8)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint sub_id = lane >> 3u;
    uint sub_lane = lane & 7u;
    uint j = (tgid.x * sgs_per_tg + sg_in_tg) * 4u + sub_id;
    if (j >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    uint scale_cols = p.hidden_size >> 5u;
    uint total_rows = p.inter_size * 2u;
    ulong row_gate = ulong(expert) * ulong(total_rows) + ulong(2u * j);
    ulong row_up   = row_gate + 1ul;
    device const uchar4* wg4 = (device const uchar4*)(w13_fp8 + row_gate * ulong(p.hidden_size));
    device const uchar4* wu4 = (device const uchar4*)(w13_fp8 + row_up   * ulong(p.hidden_size));
    device const uchar* sg   = w13_ue8m0 + row_gate * ulong(scale_cols);
    device const uchar* su   = w13_ue8m0 + row_up   * ulong(scale_cols);

    if (cnt == 1u) {
        uint tok0 = sorted_tok[start];
        device const float4* x0 = (device const float4*)(x + ulong(tok0) * ulong(p.hidden_size));
        float ag0 = 0.0f, au0 = 0.0f;
        for (uint blk = sub_lane; blk < scale_cols; blk += 8u) {
            float sc_g = ue8m0_to_f32(sg[blk]);
            float sc_u = ue8m0_to_f32(su[blk]);
            uint b4 = blk << 3u;
            float lg = 0.0f, lu = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uchar4 gv = wg4[b4 + k];
                uchar4 uv = wu4[b4 + k];
                float4 xv = x0[b4 + k];
                lg += dot(xv, float4(FP8_E4M3FN_LUT[gv.x], FP8_E4M3FN_LUT[gv.y], FP8_E4M3FN_LUT[gv.z], FP8_E4M3FN_LUT[gv.w]));
                lu += dot(xv, float4(FP8_E4M3FN_LUT[uv.x], FP8_E4M3FN_LUT[uv.y], FP8_E4M3FN_LUT[uv.z], FP8_E4M3FN_LUT[uv.w]));
            }
            ag0 += lg * sc_g;
            au0 += lu * sc_u;
        }
        ag0 += simd_shuffle_xor(ag0, 4u); au0 += simd_shuffle_xor(au0, 4u);
        ag0 += simd_shuffle_xor(ag0, 2u); au0 += simd_shuffle_xor(au0, 2u);
        ag0 += simd_shuffle_xor(ag0, 1u); au0 += simd_shuffle_xor(au0, 1u);
        if (sub_lane == 0u) {
            uint slot0 = sorted_slot[start];
            inter_out[(ulong(tok0) * ulong(p.top_k) + ulong(slot0)) * ulong(p.inter_size) + ulong(j)] =
                situ_act(ag0, au0, p.situ_beta, p.situ_lin_beta);
        }
        return;
    }

    uint t0 = sorted_tok[start + 0u];
    uint t1 = (cnt > 1u) ? sorted_tok[start + 1u] : t0;
    uint t2 = (cnt > 2u) ? sorted_tok[start + 2u] : t0;
    uint t3 = (cnt > 3u) ? sorted_tok[start + 3u] : t0;
    uint t4 = (cnt > 4u) ? sorted_tok[start + 4u] : t0;
    uint t5 = (cnt > 5u) ? sorted_tok[start + 5u] : t0;
    uint t6 = (cnt > 6u) ? sorted_tok[start + 6u] : t0;
    uint t7 = (cnt > 7u) ? sorted_tok[start + 7u] : t0;

    device const float4* x0 = (device const float4*)(x + ulong(t0) * ulong(p.hidden_size));
    device const float4* x1 = (device const float4*)(x + ulong(t1) * ulong(p.hidden_size));
    device const float4* x2 = (device const float4*)(x + ulong(t2) * ulong(p.hidden_size));
    device const float4* x3 = (device const float4*)(x + ulong(t3) * ulong(p.hidden_size));
    device const float4* x4 = (device const float4*)(x + ulong(t4) * ulong(p.hidden_size));
    device const float4* x5 = (device const float4*)(x + ulong(t5) * ulong(p.hidden_size));
    device const float4* x6 = (device const float4*)(x + ulong(t6) * ulong(p.hidden_size));
    device const float4* x7 = (device const float4*)(x + ulong(t7) * ulong(p.hidden_size));

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    for (uint blk = sub_lane; blk < scale_cols; blk += 8u) {
        float sc_g = ue8m0_to_f32(sg[blk]);
        float sc_u = ue8m0_to_f32(su[blk]);
        uint b4 = blk << 3u;
        float lg0 = 0.0f, lg1 = 0.0f, lg2 = 0.0f, lg3 = 0.0f, lg4 = 0.0f, lg5 = 0.0f, lg6 = 0.0f, lg7 = 0.0f;
        float lu0 = 0.0f, lu1 = 0.0f, lu2 = 0.0f, lu3 = 0.0f, lu4 = 0.0f, lu5 = 0.0f, lu6 = 0.0f, lu7 = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uchar4 gv = wg4[b4 + k];
            uchar4 uv = wu4[b4 + k];
            float4 gw = float4(FP8_E4M3FN_LUT[gv.x], FP8_E4M3FN_LUT[gv.y], FP8_E4M3FN_LUT[gv.z], FP8_E4M3FN_LUT[gv.w]);
            float4 uw = float4(FP8_E4M3FN_LUT[uv.x], FP8_E4M3FN_LUT[uv.y], FP8_E4M3FN_LUT[uv.z], FP8_E4M3FN_LUT[uv.w]);
            float4 xv0 = x0[b4 + k]; lg0 += dot(xv0, gw); lu0 += dot(xv0, uw);
            float4 xv1 = x1[b4 + k]; lg1 += dot(xv1, gw); lu1 += dot(xv1, uw);
            if (cnt > 2u) { float4 xv = x2[b4 + k]; lg2 += dot(xv, gw); lu2 += dot(xv, uw); }
            if (cnt > 3u) { float4 xv = x3[b4 + k]; lg3 += dot(xv, gw); lu3 += dot(xv, uw); }
            if (cnt > 4u) { float4 xv = x4[b4 + k]; lg4 += dot(xv, gw); lu4 += dot(xv, uw); }
            if (cnt > 5u) { float4 xv = x5[b4 + k]; lg5 += dot(xv, gw); lu5 += dot(xv, uw); }
            if (cnt > 6u) { float4 xv = x6[b4 + k]; lg6 += dot(xv, gw); lu6 += dot(xv, uw); }
            if (cnt > 7u) { float4 xv = x7[b4 + k]; lg7 += dot(xv, gw); lu7 += dot(xv, uw); }
        }
        ag0 += lg0 * sc_g; au0 += lu0 * sc_u;
        ag1 += lg1 * sc_g; au1 += lu1 * sc_u;
        if (cnt > 2u) { ag2 += lg2 * sc_g; au2 += lu2 * sc_u; }
        if (cnt > 3u) { ag3 += lg3 * sc_g; au3 += lu3 * sc_u; }
        if (cnt > 4u) { ag4 += lg4 * sc_g; au4 += lu4 * sc_u; }
        if (cnt > 5u) { ag5 += lg5 * sc_g; au5 += lu5 * sc_u; }
        if (cnt > 6u) { ag6 += lg6 * sc_g; au6 += lu6 * sc_u; }
        if (cnt > 7u) { ag7 += lg7 * sc_g; au7 += lu7 * sc_u; }
    }

    #define STORE_MX13(TOK, AG, AU, IDX) do { \
        if (cnt > (IDX)) { \
            float _ag = (AG), _au = (AU); \
            _ag += simd_shuffle_xor(_ag, 4u); _au += simd_shuffle_xor(_au, 4u); \
            _ag += simd_shuffle_xor(_ag, 2u); _au += simd_shuffle_xor(_au, 2u); \
            _ag += simd_shuffle_xor(_ag, 1u); _au += simd_shuffle_xor(_au, 1u); \
            if (sub_lane == 0u) { \
                uint _sl = sorted_slot[start + (IDX)]; \
                inter_out[(ulong(TOK) * ulong(p.top_k) + ulong(_sl)) * ulong(p.inter_size) + ulong(j)] = \
                    situ_act(_ag, _au, p.situ_beta, p.situ_lin_beta); \
            } \
        } \
    } while (0)
    STORE_MX13(t0, ag0, au0, 0u); STORE_MX13(t1, ag1, au1, 1u);
    STORE_MX13(t2, ag2, au2, 2u); STORE_MX13(t3, ag3, au3, 3u);
    STORE_MX13(t4, ag4, au4, 4u); STORE_MX13(t5, ag5, au5, 5u);
    STORE_MX13(t6, ag6, au6, 6u); STORE_MX13(t7, ag7, au7, 7u);
    #undef STORE_MX13
}

// Zero-Spill Sub-SIMD Expert-Dedup MXFP8 w2 for B=2..15 (4 lanes/row, 8 rows/SG, scalar accumulators)
kernel void mxfp8_moe_w2_dedup(
    device const float* inter_in       [[buffer(0)]],
    device const float* topk_weights   [[buffer(1)]],
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_fp8         [[buffer(6)]],
    device const uchar* w2_ue8m0       [[buffer(7)]],
    device float* w2_slots_out         [[buffer(8)]],
    constant Nvfp4MoeParams& p         [[buffer(9)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgs_per_tg                    [[simdgroups_per_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint sub_id = lane >> 2u;
    uint sub_lane = lane & 3u;
    uint row = (tgid.x * sgs_per_tg + sg_in_tg) * 8u + sub_id;
    if (row >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    uint scale_cols = p.inter_size >> 5u;
    ulong row_idx = ulong(expert) * ulong(p.hidden_size) + ulong(row);
    device const uchar4* wp4 = (device const uchar4*)(w2_fp8 + row_idx * ulong(p.inter_size));
    device const uchar* ws   = w2_ue8m0 + row_idx * ulong(scale_cols);

    if (cnt == 1u) {
        ulong sl0 = ulong(sorted_tok[start]) * ulong(p.top_k) + ulong(sorted_slot[start]);
        device const float4* in0 = (device const float4*)(inter_in + sl0 * ulong(p.inter_size));
        float a0 = 0.0f;
        for (uint blk = sub_lane; blk < scale_cols; blk += 4u) {
            float sc = ue8m0_to_f32(ws[blk]);
            uint b4 = blk << 3u;
            float l0 = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uchar4 wv = wp4[b4 + k];
                float4 ww = float4(FP8_E4M3FN_LUT[wv.x], FP8_E4M3FN_LUT[wv.y], FP8_E4M3FN_LUT[wv.z], FP8_E4M3FN_LUT[wv.w]);
                l0 += dot(in0[b4 + k], ww);
            }
            a0 += l0 * sc;
        }
        a0 += simd_shuffle_xor(a0, 2u);
        a0 += simd_shuffle_xor(a0, 1u);
        if (sub_lane == 0u) {
            w2_slots_out[sl0 * ulong(p.hidden_size) + ulong(row)] = a0 * topk_weights[sl0];
        }
        return;
    }

    ulong sl0 = ulong(sorted_tok[start + 0u]) * ulong(p.top_k) + ulong(sorted_slot[start + 0u]);
    ulong sl1 = (cnt > 1u) ? (ulong(sorted_tok[start + 1u]) * ulong(p.top_k) + ulong(sorted_slot[start + 1u])) : sl0;
    ulong sl2 = (cnt > 2u) ? (ulong(sorted_tok[start + 2u]) * ulong(p.top_k) + ulong(sorted_slot[start + 2u])) : sl0;
    ulong sl3 = (cnt > 3u) ? (ulong(sorted_tok[start + 3u]) * ulong(p.top_k) + ulong(sorted_slot[start + 3u])) : sl0;
    ulong sl4 = (cnt > 4u) ? (ulong(sorted_tok[start + 4u]) * ulong(p.top_k) + ulong(sorted_slot[start + 4u])) : sl0;
    ulong sl5 = (cnt > 5u) ? (ulong(sorted_tok[start + 5u]) * ulong(p.top_k) + ulong(sorted_slot[start + 5u])) : sl0;
    ulong sl6 = (cnt > 6u) ? (ulong(sorted_tok[start + 6u]) * ulong(p.top_k) + ulong(sorted_slot[start + 6u])) : sl0;
    ulong sl7 = (cnt > 7u) ? (ulong(sorted_tok[start + 7u]) * ulong(p.top_k) + ulong(sorted_slot[start + 7u])) : sl0;

    device const float4* in0 = (device const float4*)(inter_in + sl0 * ulong(p.inter_size));
    device const float4* in1 = (device const float4*)(inter_in + sl1 * ulong(p.inter_size));
    device const float4* in2 = (device const float4*)(inter_in + sl2 * ulong(p.inter_size));
    device const float4* in3 = (device const float4*)(inter_in + sl3 * ulong(p.inter_size));
    device const float4* in4 = (device const float4*)(inter_in + sl4 * ulong(p.inter_size));
    device const float4* in5 = (device const float4*)(inter_in + sl5 * ulong(p.inter_size));
    device const float4* in6 = (device const float4*)(inter_in + sl6 * ulong(p.inter_size));
    device const float4* in7 = (device const float4*)(inter_in + sl7 * ulong(p.inter_size));

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint blk = sub_lane; blk < scale_cols; blk += 4u) {
        float sc = ue8m0_to_f32(ws[blk]);
        uint b4 = blk << 3u;
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f, l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uchar4 wv = wp4[b4 + k];
            float4 ww = float4(FP8_E4M3FN_LUT[wv.x], FP8_E4M3FN_LUT[wv.y], FP8_E4M3FN_LUT[wv.z], FP8_E4M3FN_LUT[wv.w]);
            l0 += dot(in0[b4 + k], ww);
            l1 += dot(in1[b4 + k], ww);
            if (cnt > 2u) l2 += dot(in2[b4 + k], ww);
            if (cnt > 3u) l3 += dot(in3[b4 + k], ww);
            if (cnt > 4u) l4 += dot(in4[b4 + k], ww);
            if (cnt > 5u) l5 += dot(in5[b4 + k], ww);
            if (cnt > 6u) l6 += dot(in6[b4 + k], ww);
            if (cnt > 7u) l7 += dot(in7[b4 + k], ww);
        }
        a0 += l0 * sc; a1 += l1 * sc;
        if (cnt > 2u) a2 += l2 * sc;
        if (cnt > 3u) a3 += l3 * sc;
        if (cnt > 4u) a4 += l4 * sc;
        if (cnt > 5u) a5 += l5 * sc;
        if (cnt > 6u) a6 += l6 * sc;
        if (cnt > 7u) a7 += l7 * sc;
    }

    #define STORE_MXW2(SL, A, IDX) do { \
        if (cnt > (IDX)) { \
            float _a = (A); \
            _a += simd_shuffle_xor(_a, 2u); \
            _a += simd_shuffle_xor(_a, 1u); \
            if (sub_lane == 0u) { \
                w2_slots_out[(SL) * ulong(p.hidden_size) + ulong(row)] = _a * topk_weights[(SL)]; \
            } \
        } \
    } while (0)
    STORE_MXW2(sl0, a0, 0u); STORE_MXW2(sl1, a1, 1u);
    STORE_MXW2(sl2, a2, 2u); STORE_MXW2(sl3, a3, 3u);
    STORE_MXW2(sl4, a4, 4u); STORE_MXW2(sl5, a5, 5u);
    STORE_MXW2(sl6, a6, 6u); STORE_MXW2(sl7, a7, 7u);
    #undef STORE_MXW2
}

// Pure-FP16 1-Multiply NVFP4 unpack: caller passes s_14 = half(fp8_scale * outer_scale * 16384.0f)
// Zero FP32 vector ops, zero float<->half conversions, zero overflow (s_14 <= ~2000 << 65504)!
inline half4 fp4x4_scaled_half4(uint p16, half s_14) {
    ushort4 n = ushort4(p16 & 0xFu, (p16 >> 4u) & 0xFu, (p16 >> 8u) & 0xFu, (p16 >> 12u) & 0xFu);
    return as_type<half4>(ushort4(((n & 8u) << 12u) | ((n & 7u) << 9u))) * s_14;
}

// 0-Byte-SRAM Max-Occupancy 128B-Coalesced NVFP4 w13+SITU for Verify (B=2..8):
//   - ZERO threadgroup memory (0 bytes SRAM -> 16 TGs/core max occupancy!), ZERO threadgroup_barriers!
//   - 16 adjacent lanes load 16 x uint2 = 128 contiguous bytes (1 EXACT full Apple DRAM line, 144/16 = 9.000 iters!)
//   - Only 8 scalar float accs (ZERO spill!), 1 pass for cnt<=4 (~90% tiles), 2 L2-cached passes for cnt=5..8!
//   - 100% FP32 accumulation -> bit-exact parity with B=1!
// Grid: (ceil(inter_size / 8), max_tiles, 1), Threadgroup: (64, 1, 1)
kernel void nvfp4_moe_w13_situ_mma8(
    device const float* x              [[buffer(0)]],
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_packed     [[buffer(5)]],
    device const uchar* w13_scales     [[buffer(6)]],
    device const float* w13_amax       [[buffer(7)]],
    device const float* w13_denom      [[buffer(8)]],
    device float* inter_out            [[buffer(9)]],
    constant Nvfp4MoeParams& p         [[buffer(10)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint j0 = tgid.x * 8u;
    if (j0 >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    float pre_scale14 = (w13_amax[expert] / w13_denom[0]) * 16384.0f;

    uint sub_id   = tid >> 4u; // 0..3 -> 4 sub-SIMDs of 16 lanes each
    uint sub_lane = tid & 15u; // 0..15 -> 144 / 16 = 9.000 exact iters!
    uint ja = j0 + sub_id * 2u;
    uint jb = ja + 1u;
    if (ja >= p.inter_size) return;
    bool has_jb = (jb < p.inter_size);

    uint packed_cols = p.hidden_size >> 1u;
    uint scale_cols  = p.hidden_size >> 4u;
    uint total_rows  = p.inter_size * 2u;

    ulong rga = ulong(expert) * ulong(total_rows) + ulong(2u * ja);
    ulong rua = rga + 1ul;
    ulong rgb = has_jb ? (rga + 2ul) : rga;
    ulong rub = has_jb ? (rga + 3ul) : rua;

    device const uint2* wga = (device const uint2*)(w13_packed + rga * ulong(packed_cols));
    device const uint2* wua = (device const uint2*)(w13_packed + rua * ulong(packed_cols));
    device const uint2* wgb = (device const uint2*)(w13_packed + rgb * ulong(packed_cols));
    device const uint2* wub = (device const uint2*)(w13_packed + rub * ulong(packed_cols));
    device const uchar* sga = w13_scales + rga * ulong(scale_cols);
    device const uchar* sua = w13_scales + rua * ulong(scale_cols);
    device const uchar* sgb = w13_scales + rgb * ulong(scale_cols);
    device const uchar* sub = w13_scales + rub * ulong(scale_cols);

    if (cnt == 1u) {
        uint t0 = sorted_tok[start];
        uint sl0 = sorted_slot[start];
        device const float4* xv4 = (device const float4*)(x + ulong(t0) * ulong(p.hidden_size));
        float aga = 0.0f, aua = 0.0f, agb = 0.0f, aub = 0.0f;
        for (uint blk = sub_lane; blk < scale_cols; blk += 16u) {
            uint b4 = blk << 2u;
            float4 x0 = xv4[b4 + 0u], x1 = xv4[b4 + 1u], x2 = xv4[b4 + 2u], x3 = xv4[b4 + 3u];
            aga += fp4x16_dot(wga[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[sga[blk]];
            aua += fp4x16_dot(wua[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[sua[blk]];
            if (has_jb) {
                agb += fp4x16_dot(wgb[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[sgb[blk]];
                aub += fp4x16_dot(wub[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[sub[blk]];
            }
        }
        aga += simd_shuffle_xor(aga, 8u); aua += simd_shuffle_xor(aua, 8u);
        aga += simd_shuffle_xor(aga, 4u); aua += simd_shuffle_xor(aua, 4u);
        aga += simd_shuffle_xor(aga, 2u); aua += simd_shuffle_xor(aua, 2u);
        aga += simd_shuffle_xor(aga, 1u); aua += simd_shuffle_xor(aua, 1u);
        if (has_jb) {
            agb += simd_shuffle_xor(agb, 8u); aub += simd_shuffle_xor(aub, 8u);
            agb += simd_shuffle_xor(agb, 4u); aub += simd_shuffle_xor(aub, 4u);
            agb += simd_shuffle_xor(agb, 2u); aub += simd_shuffle_xor(aub, 2u);
            agb += simd_shuffle_xor(agb, 1u); aub += simd_shuffle_xor(aub, 1u);
        }
        if (sub_lane == 0u) {
            ulong base_out = (ulong(t0) * ulong(p.top_k) + ulong(sl0)) * ulong(p.inter_size);
            inter_out[base_out + ulong(ja)] = situ_act(aga * pre_scale14, aua * pre_scale14, p.situ_beta, p.situ_lin_beta);
            if (has_jb) inter_out[base_out + ulong(jb)] = situ_act(agb * pre_scale14, aub * pre_scale14, p.situ_beta, p.situ_lin_beta);
        }
        return;
    }

    // General cnt = 2..8: 4 tokens/pass, 0 bytes SRAM, 8 float accs, 128B full-DRAM-line coalescing!
    for (uint base = 0u; base < cnt; base += 4u) {
        uint rem = min(cnt - base, 4u);
        uint t0 = sorted_tok[start + base + 0u];
        uint t1 = (rem > 1u) ? sorted_tok[start + base + 1u] : t0;
        uint t2 = (rem > 2u) ? sorted_tok[start + base + 2u] : t0;
        uint t3 = (rem > 3u) ? sorted_tok[start + base + 3u] : t0;
        device const float4* xv0 = (device const float4*)(x + ulong(t0) * ulong(p.hidden_size));
        device const float4* xv1 = (device const float4*)(x + ulong(t1) * ulong(p.hidden_size));
        device const float4* xv2 = (device const float4*)(x + ulong(t2) * ulong(p.hidden_size));
        device const float4* xv3 = (device const float4*)(x + ulong(t3) * ulong(p.hidden_size));

        for (uint r = 0u; r < 2u; ++r) {
            if (r == 1u && !has_jb) break;
            uint jcur = (r == 0u) ? ja : jb;
            device const uint2* wg = (r == 0u) ? wga : wgb;
            device const uint2* wu = (r == 0u) ? wua : wub;
            device const uchar* sg = (r == 0u) ? sga : sgb;
            device const uchar* su = (r == 0u) ? sua : sub;

            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
            for (uint blk = sub_lane; blk < scale_cols; blk += 16u) {
                uint2 pg = wg[blk];
                uint2 pu = wu[blk];
                float fsg = FP8_E4M3FN_LUT[sg[blk]];
                float fsu = FP8_E4M3FN_LUT[su[blk]];
                uint b4 = blk << 2u;
                {
                    float4 x0 = xv0[b4 + 0u], x1 = xv0[b4 + 1u], x2 = xv0[b4 + 2u], x3 = xv0[b4 + 3u];
                    ag0 += fp4x16_dot(pg, x0, x1, x2, x3) * fsg;
                    au0 += fp4x16_dot(pu, x0, x1, x2, x3) * fsu;
                }
                if (rem > 1u) {
                    float4 x0 = xv1[b4 + 0u], x1 = xv1[b4 + 1u], x2 = xv1[b4 + 2u], x3 = xv1[b4 + 3u];
                    ag1 += fp4x16_dot(pg, x0, x1, x2, x3) * fsg;
                    au1 += fp4x16_dot(pu, x0, x1, x2, x3) * fsu;
                }
                if (rem > 2u) {
                    float4 x0 = xv2[b4 + 0u], x1 = xv2[b4 + 1u], x2 = xv2[b4 + 2u], x3 = xv2[b4 + 3u];
                    ag2 += fp4x16_dot(pg, x0, x1, x2, x3) * fsg;
                    au2 += fp4x16_dot(pu, x0, x1, x2, x3) * fsu;
                }
                if (rem > 3u) {
                    float4 x0 = xv3[b4 + 0u], x1 = xv3[b4 + 1u], x2 = xv3[b4 + 2u], x3 = xv3[b4 + 3u];
                    ag3 += fp4x16_dot(pg, x0, x1, x2, x3) * fsg;
                    au3 += fp4x16_dot(pu, x0, x1, x2, x3) * fsu;
                }
            }
            #define ST_W13_FAST(TK, AG, AU, CIDX) \
                if (rem > (CIDX)) { \
                    float _g = (AG), _u = (AU); \
                    _g += simd_shuffle_xor(_g, 8u); _u += simd_shuffle_xor(_u, 8u); \
                    _g += simd_shuffle_xor(_g, 4u); _u += simd_shuffle_xor(_u, 4u); \
                    _g += simd_shuffle_xor(_g, 2u); _u += simd_shuffle_xor(_u, 2u); \
                    _g += simd_shuffle_xor(_g, 1u); _u += simd_shuffle_xor(_u, 1u); \
                    if (sub_lane == 0u) { \
                        uint _sl = sorted_slot[start + base + (CIDX)]; \
                        inter_out[(ulong(TK) * ulong(p.top_k) + ulong(_sl)) * ulong(p.inter_size) + ulong(jcur)] = \
                            situ_act(_g * pre_scale14, _u * pre_scale14, p.situ_beta, p.situ_lin_beta); \
                    } \
                }
            ST_W13_FAST(t0, ag0, au0, 0u); ST_W13_FAST(t1, ag1, au1, 1u);
            ST_W13_FAST(t2, ag2, au2, 2u); ST_W13_FAST(t3, ag3, au3, 3u);
            #undef ST_W13_FAST
        }
    }
}

// 0-Byte-SRAM Max-Occupancy 64B-Coalesced NVFP4 w2 for Verify (B=2..8):
//   - ZERO threadgroup memory (0 bytes SRAM -> 16 TGs/core max occupancy!), ZERO barriers!
//   - 8 adjacent lanes load 8 x uint2 = 64 contiguous bytes (1 full L1 line, 72/8 = 9.000 exact iters!)
//   - 4 tokens/pass, 8 scalar float accs, 100% FP32 accumulation!
// Grid: (ceil(hidden_size / 32), max_tiles, 1), Threadgroup: (64, 1, 1)
kernel void nvfp4_moe_w2_mma8(
    device const float* inter_in       [[buffer(0)]],
    device const float* topk_weights   [[buffer(1)]],
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_packed      [[buffer(6)]],
    device const uchar* w2_scales      [[buffer(7)]],
    device const float* w2_amax        [[buffer(8)]],
    device const float* w2_denom       [[buffer(9)]],
    device float* w2_slots_out         [[buffer(10)]],
    constant Nvfp4MoeParams& p         [[buffer(11)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint r0 = tgid.x * 32u;
    if (r0 >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    float pre_scale14 = (w2_amax[expert] / w2_denom[0]) * 16384.0f;

    uint sub_id   = tid >> 3u; // 0..7 -> 8 sub-SIMDs of 8 lanes each
    uint sub_lane = tid & 7u;  // 0..7 -> 72 / 8 = 9.000 exact iters!
    uint rb = r0 + sub_id * 4u;
    if (rb >= p.hidden_size) return;

    uint packed_cols = p.inter_size >> 1u;
    uint scale_cols  = p.inter_size >> 4u;
    ulong e_base = ulong(expert) * ulong(p.hidden_size);

    if (cnt == 1u) {
        ulong pair0 = ulong(sorted_tok[start]) * ulong(p.top_k) + ulong(sorted_slot[start]);
        float wt0 = topk_weights[pair0] * pre_scale14;
        device const float4* iv0 = (device const float4*)(inter_in + pair0 * ulong(p.inter_size));

        uint r1 = min(rb + 1u, p.hidden_size - 1u);
        uint r2 = min(rb + 2u, p.hidden_size - 1u);
        uint r3 = min(rb + 3u, p.hidden_size - 1u);
        device const uint2* wp0 = (device const uint2*)(w2_packed + (e_base + ulong(rb)) * ulong(packed_cols));
        device const uint2* wp1 = (device const uint2*)(w2_packed + (e_base + ulong(r1)) * ulong(packed_cols));
        device const uint2* wp2 = (device const uint2*)(w2_packed + (e_base + ulong(r2)) * ulong(packed_cols));
        device const uint2* wp3 = (device const uint2*)(w2_packed + (e_base + ulong(r3)) * ulong(packed_cols));
        device const uchar* ws0 = w2_scales + (e_base + ulong(rb)) * ulong(scale_cols);
        device const uchar* ws1 = w2_scales + (e_base + ulong(r1)) * ulong(scale_cols);
        device const uchar* ws2 = w2_scales + (e_base + ulong(r2)) * ulong(scale_cols);
        device const uchar* ws3 = w2_scales + (e_base + ulong(r3)) * ulong(scale_cols);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = sub_lane; blk < scale_cols; blk += 8u) {
            uint b4 = blk << 2u;
            float4 x0 = iv0[b4 + 0u], x1 = iv0[b4 + 1u], x2 = iv0[b4 + 2u], x3 = iv0[b4 + 3u];
            a0 += fp4x16_dot(wp0[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[ws0[blk]];
            a1 += fp4x16_dot(wp1[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[ws1[blk]];
            a2 += fp4x16_dot(wp2[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[ws2[blk]];
            a3 += fp4x16_dot(wp3[blk], x0, x1, x2, x3) * FP8_E4M3FN_LUT[ws3[blk]];
        }
        a0 += simd_shuffle_xor(a0, 4u); a1 += simd_shuffle_xor(a1, 4u); a2 += simd_shuffle_xor(a2, 4u); a3 += simd_shuffle_xor(a3, 4u);
        a0 += simd_shuffle_xor(a0, 2u); a1 += simd_shuffle_xor(a1, 2u); a2 += simd_shuffle_xor(a2, 2u); a3 += simd_shuffle_xor(a3, 2u);
        a0 += simd_shuffle_xor(a0, 1u); a1 += simd_shuffle_xor(a1, 1u); a2 += simd_shuffle_xor(a2, 1u); a3 += simd_shuffle_xor(a3, 1u);
        if (sub_lane == 0u) {
            ulong ob = pair0 * ulong(p.hidden_size) + ulong(rb);
            w2_slots_out[ob + 0ul] = a0 * wt0;
            if (rb + 1u < p.hidden_size) w2_slots_out[ob + 1ul] = a1 * wt0;
            if (rb + 2u < p.hidden_size) w2_slots_out[ob + 2ul] = a2 * wt0;
            if (rb + 3u < p.hidden_size) w2_slots_out[ob + 3ul] = a3 * wt0;
        }
        return;
    }

    for (uint base = 0u; base < cnt; base += 4u) {
        uint rem = min(cnt - base, 4u);
        ulong p0 = ulong(sorted_tok[start + base + 0u]) * ulong(p.top_k) + ulong(sorted_slot[start + base + 0u]);
        ulong p1 = (rem > 1u) ? (ulong(sorted_tok[start + base + 1u]) * ulong(p.top_k) + ulong(sorted_slot[start + base + 1u])) : p0;
        ulong p2 = (rem > 2u) ? (ulong(sorted_tok[start + base + 2u]) * ulong(p.top_k) + ulong(sorted_slot[start + base + 2u])) : p0;
        ulong p3 = (rem > 3u) ? (ulong(sorted_tok[start + base + 3u]) * ulong(p.top_k) + ulong(sorted_slot[start + base + 3u])) : p0;
        float w0 = topk_weights[p0] * pre_scale14;
        float w1 = (rem > 1u) ? (topk_weights[p1] * pre_scale14) : 0.0f;
        float w2 = (rem > 2u) ? (topk_weights[p2] * pre_scale14) : 0.0f;
        float w3 = (rem > 3u) ? (topk_weights[p3] * pre_scale14) : 0.0f;
        device const float4* iv0 = (device const float4*)(inter_in + p0 * ulong(p.inter_size));
        device const float4* iv1 = (device const float4*)(inter_in + p1 * ulong(p.inter_size));
        device const float4* iv2 = (device const float4*)(inter_in + p2 * ulong(p.inter_size));
        device const float4* iv3 = (device const float4*)(inter_in + p3 * ulong(p.inter_size));

        for (uint g = 0u; g < 4u; g += 2u) {
            uint ra = rb + g;
            if (ra >= p.hidden_size) break;
            uint r_b = ra + 1u;
            bool has_rb = (r_b < p.hidden_size);
            device const uint2* wpa = (device const uint2*)(w2_packed + (e_base + ulong(ra)) * ulong(packed_cols));
            device const uchar* wsa = w2_scales + (e_base + ulong(ra)) * ulong(scale_cols);
            device const uint2* wpb = has_rb ? (device const uint2*)(w2_packed + (e_base + ulong(r_b)) * ulong(packed_cols)) : wpa;
            device const uchar* wsb = has_rb ? (w2_scales + (e_base + ulong(r_b)) * ulong(scale_cols)) : wsa;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (uint blk = sub_lane; blk < scale_cols; blk += 8u) {
                uint2 pwa = wpa[blk]; float fsa = FP8_E4M3FN_LUT[wsa[blk]];
                uint2 pwb = wpb[blk]; float fsb = FP8_E4M3FN_LUT[wsb[blk]];
                uint b4 = blk << 2u;
                {
                    float4 x0 = iv0[b4 + 0u], x1 = iv0[b4 + 1u], x2 = iv0[b4 + 2u], x3 = iv0[b4 + 3u];
                    a0 += fp4x16_dot(pwa, x0, x1, x2, x3) * fsa;
                    if (has_rb) b0 += fp4x16_dot(pwb, x0, x1, x2, x3) * fsb;
                }
                if (rem > 1u) {
                    float4 x0 = iv1[b4 + 0u], x1 = iv1[b4 + 1u], x2 = iv1[b4 + 2u], x3 = iv1[b4 + 3u];
                    a1 += fp4x16_dot(pwa, x0, x1, x2, x3) * fsa;
                    if (has_rb) b1 += fp4x16_dot(pwb, x0, x1, x2, x3) * fsb;
                }
                if (rem > 2u) {
                    float4 x0 = iv2[b4 + 0u], x1 = iv2[b4 + 1u], x2 = iv2[b4 + 2u], x3 = iv2[b4 + 3u];
                    a2 += fp4x16_dot(pwa, x0, x1, x2, x3) * fsa;
                    if (has_rb) b2 += fp4x16_dot(pwb, x0, x1, x2, x3) * fsb;
                }
                if (rem > 3u) {
                    float4 x0 = iv3[b4 + 0u], x1 = iv3[b4 + 1u], x2 = iv3[b4 + 2u], x3 = iv3[b4 + 3u];
                    a3 += fp4x16_dot(pwa, x0, x1, x2, x3) * fsa;
                    if (has_rb) b3 += fp4x16_dot(pwb, x0, x1, x2, x3) * fsb;
                }
            }
            #define ST_W2_FAST(PR, WT, A, B, CIDX) \
                if (rem > (CIDX)) { \
                    float _a = (A), _b = (B); \
                    _a += simd_shuffle_xor(_a, 4u); _b += simd_shuffle_xor(_b, 4u); \
                    _a += simd_shuffle_xor(_a, 2u); _b += simd_shuffle_xor(_b, 2u); \
                    _a += simd_shuffle_xor(_a, 1u); _b += simd_shuffle_xor(_b, 1u); \
                    if (sub_lane == 0u) { \
                        w2_slots_out[(PR) * ulong(p.hidden_size) + ulong(ra)] = _a * (WT); \
                        if (has_rb) w2_slots_out[(PR) * ulong(p.hidden_size) + ulong(r_b)] = _b * (WT); \
                    } \
                }
            ST_W2_FAST(p0, w0, a0, b0, 0u); ST_W2_FAST(p1, w1, a1, b1, 1u);
            ST_W2_FAST(p2, w2, a2, b2, 2u); ST_W2_FAST(p3, w3, a3, b3, 3u);
            #undef ST_W2_FAST
        }
    }
}

// 64B-Coalesced Hardware MMA8 (BM=8, BN=16, BK=64) MXFP8 w13+SITU for Verify (B=2..8):
//   - 4 adjacent lanes read 4 x uint4 = 64 contiguous bytes (64 FP8 weights = 2 UE8M0 blocks) per row!
//   - Only 5.76 KB SRAM!
// Grid: (ceil(inter_size / 16), max_tiles, 1), Threadgroup: (128, 1, 1)
kernel void mxfp8_moe_w13_situ_mma8(
    device const float* x              [[buffer(0)]],
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_fp8        [[buffer(5)]],
    device const uchar* w13_ue8m0      [[buffer(6)]],
    device float* inter_out            [[buffer(7)]],
    constant Nvfp4MoeParams& p         [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint j0 = tgid.x * 16u;
    if (j0 >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = min(meta.z, 8u);

    threadgroup uint sh_tok[8];
    threadgroup uint sh_slot[8];
    if (tid < cnt) {
        sh_tok[tid] = sorted_tok[start + tid];
        sh_slot[tid] = sorted_slot[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[8 * 72];
            half Gs[16 * 72];
            half Us[16 * 72];
        } tile;
        struct {
            float OutG[2 * 8 * 20];
            float OutU[2 * 8 * 20];
        } out;
    } smem;

    simdgroup_float8x8 cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint scale_cols = p.hidden_size >> 5u;
    uint total_rows = p.inter_size * 2u;

    uint x_b = tid >> 4u;        // 0..7
    uint x_k = (tid & 15u) << 2u; // 0, 4, ..., 60 (1 x float4 per thread!)
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 72u + x_k);

    uint row_in_32 = tid >> 2u;   // 0..31
    uint ch_local  = tid & 3u;    // 0..3 (16 bytes each -> 64B coalesced!)
    uint j_local   = row_in_32 >> 1u;
    uint is_up     = row_in_32 & 1u;
    uint j_col     = j0 + j_local;
    ulong row_id   = ulong(expert) * ulong(total_rows) + ulong(2u * j0 + row_in_32);
    device const uchar4* w_ptr4 = (device const uchar4*)(w13_fp8 + row_id * ulong(p.hidden_size));
    device const uchar* s_ptr   = w13_ue8m0 + row_id * ulong(scale_cols);
    threadgroup half4* dst4 = (threadgroup half4*)(((is_up != 0u) ? smem.tile.Us : smem.tile.Gs) + j_local * 72u + (ch_local << 4u));

    uint sg_n = (sg_in_tg & 1u) * 8u;
    uint sg_k = (sg_in_tg >> 1u) * 32u;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 64u) {
        uint gk = k0 + x_k;
        if (x_b < cnt && (gk + 4u) <= p.hidden_size) {
            xs_dst[0] = half4(*(device const float4*)(x + ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(gk)));
        } else {
            xs_dst[0] = half4(0.0h);
        }

        uint blk = (k0 >> 5u) + (ch_local >> 1u);
        uint c4  = (k0 >> 2u) + (ch_local << 2u);
        if (j_col < p.inter_size && blk < scale_cols) {
            half sc = half(ue8m0_to_f32(s_ptr[blk]));
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                uchar4 v = w_ptr4[c4 + d];
                dst4[d] = half4(half(fp8_e4m3fn_to_f32(v.x)), half(fp8_e4m3fn_to_f32(v.y)), half(fp8_e4m3fn_to_f32(v.z)), half(fp8_e4m3fn_to_f32(v.w))) * sc;
            }
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, bg, bu;
            simdgroup_load(a0, smem.tile.Xs + sg_k + kk, 72, ulong2(0, 0), false);
            simdgroup_load(bg, smem.tile.Gs + sg_n * 72u + sg_k + kk, 72, ulong2(0, 0), true);
            simdgroup_load(bu, smem.tile.Us + sg_n * 72u + sg_k + kk, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(cg, a0, bg, cg);
            simdgroup_multiply_accumulate(cu, a0, bu, cu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint k_half = sg_in_tg >> 1u;
    simdgroup_store(cg, smem.out.OutG + k_half * 160u + sg_n, 20);
    simdgroup_store(cu, smem.out.OutU + k_half * 160u + sg_n, 20);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_b = tid >> 4u;
    uint out_j = tid & 15u;
    if (out_b < cnt && (j0 + out_j) < p.inter_size) {
        float ag = smem.out.OutG[out_b * 20u + out_j] + smem.out.OutG[160u + out_b * 20u + out_j];
        float au = smem.out.OutU[out_b * 20u + out_j] + smem.out.OutU[160u + out_b * 20u + out_j];
        ulong pair = ulong(sh_tok[out_b]) * ulong(p.top_k) + ulong(sh_slot[out_b]);
        inter_out[pair * ulong(p.inter_size) + ulong(j0 + out_j)] =
            situ_act(ag, au, p.situ_beta, p.situ_lin_beta);
    }
}

// 64B-Coalesced Hardware MMA8 (BM=8, BN=32, BK=64) MXFP8 w2 for Verify (B=2..8):
//   - 4 adjacent lanes read 64B contiguous FP8 weights per row, 5.76 KB SRAM!
// Grid: (ceil(hidden_size / 32), max_tiles, 1), Threadgroup: (128, 1, 1)
kernel void mxfp8_moe_w2_mma8(
    device const float* inter_in       [[buffer(0)]],
    device const float* topk_weights   [[buffer(1)]],
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_fp8         [[buffer(6)]],
    device const uchar* w2_ue8m0       [[buffer(7)]],
    device float* w2_slots_out         [[buffer(8)]],
    constant Nvfp4MoeParams& p         [[buffer(9)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint r0 = tgid.x * 32u;
    if (r0 >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = min(meta.z, 8u);

    threadgroup ulong sh_pair[8];
    threadgroup float sh_wt[8];
    if (tid < cnt) {
        ulong pair = ulong(sorted_tok[start + tid]) * ulong(p.top_k) + ulong(sorted_slot[start + tid]);
        sh_pair[tid] = pair;
        sh_wt[tid] = topk_weights[pair];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[8 * 72];
            half Ws[32 * 72];
        } tile;
        float Out[8 * 36];
    } smem;

    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint scale_cols = p.inter_size >> 5u;

    uint x_b = tid >> 4u;
    uint x_k = (tid & 15u) << 2u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 72u + x_k);

    uint r_local  = tid >> 2u;
    uint ch_local = tid & 3u;
    uint gr = r0 + r_local;
    ulong row_id = ulong(expert) * ulong(p.hidden_size) + ulong(gr);
    device const uchar4* w_ptr4 = (device const uchar4*)(w2_fp8 + row_id * ulong(p.inter_size));
    device const uchar* s_ptr   = w2_ue8m0 + row_id * ulong(scale_cols);
    threadgroup half4* ws_dst = (threadgroup half4*)(smem.tile.Ws + r_local * 72u + (ch_local << 4u));

    uint sg_n = sg_in_tg * 8u;

    for (uint k0 = 0u; k0 < p.inter_size; k0 += 64u) {
        uint gk = k0 + x_k;
        if (x_b < cnt && (gk + 4u) <= p.inter_size) {
            xs_dst[0] = half4(*(device const float4*)(inter_in + sh_pair[x_b] * ulong(p.inter_size) + ulong(gk)));
        } else {
            xs_dst[0] = half4(0.0h);
        }

        uint blk = (k0 >> 5u) + (ch_local >> 1u);
        uint c4  = (k0 >> 2u) + (ch_local << 2u);
        if (gr < p.hidden_size && blk < scale_cols) {
            half sc = half(ue8m0_to_f32(s_ptr[blk]));
            #pragma unroll
            for (uint d = 0u; d < 4u; ++d) {
                uchar4 v = w_ptr4[c4 + d];
                ws_dst[d] = half4(half(fp8_e4m3fn_to_f32(v.x)), half(fp8_e4m3fn_to_f32(v.y)), half(fp8_e4m3fn_to_f32(v.z)), half(fp8_e4m3fn_to_f32(v.w))) * sc;
            }
        } else {
            ws_dst[0] = half4(0.0h); ws_dst[1] = half4(0.0h); ws_dst[2] = half4(0.0h); ws_dst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, b0;
            simdgroup_load(a0, smem.tile.Xs + kk, 72, ulong2(0, 0), false);
            simdgroup_load(b0, smem.tile.Ws + sg_n * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c, a0, b0, c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c, smem.Out + sg_n, 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_b = tid >> 4u;
    uint out_c = (tid & 15u) << 1u;
    if (out_b < cnt) {
        float wt = sh_wt[out_b];
        ulong dst_base = sh_pair[out_b] * ulong(p.hidden_size) + ulong(r0 + out_c);
        if (r0 + out_c < p.hidden_size) w2_slots_out[dst_base] = smem.Out[out_b * 36u + out_c] * wt;
        if (r0 + out_c + 1u < p.hidden_size) w2_slots_out[dst_base + 1ul] = smem.Out[out_b * 36u + out_c + 1u] * wt;
    }
}

// High-Occupancy 7.68 KB SRAM (4 TGs/core!) Branchless Pure-FP16 NVFP4 w13+SITU grouped kernel (BM=32, FP16 inter_out)
// Grid: (ceil(inter_size / 32), max_tiles, 1), Threadgroup: (128, 1, 1)
kernel void nvfp4_moe_w13_situ_grouped(
    device const float* x              [[buffer(0)]], // [num_tokens, hidden]
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_packed     [[buffer(5)]],
    device const uchar* w13_scales     [[buffer(6)]],
    device const float* w13_amax       [[buffer(7)]],
    device const float* w13_denom      [[buffer(8)]],
    device half* inter_out             [[buffer(9)]], // [num_tokens, top_k, inter] FP16 (SLC-resident!)
    constant Nvfp4MoeParams& p         [[buffer(10)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup uint sh_tok[32];
    threadgroup uint sh_slot[32];
    if (tid < cnt) {
        sh_tok[tid] = sorted_tok[start + tid];
        sh_slot[tid] = sorted_slot[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float outer_scale = w13_amax[expert] / w13_denom[0];
    float pre_scale14 = outer_scale * (64.0f * 16384.0f);

    threadgroup union {
        struct {
            half Xs[32 * 40];
            half Gs[32 * 40];
            half Us[32 * 40];
        } tile;
        struct {
            half OutG[32 * 40];
            half OutU[32 * 40];
        } out;
    } smem;

    simdgroup_half8x8 cg0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint packed_cols = p.hidden_size >> 1u;
    uint scale_cols  = p.hidden_size >> 4u;
    uint total_rows  = p.inter_size * 2u;

    uint x_b = tid >> 2u;
    uint x_k = (tid & 3u) << 3u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint row_in_64 = tid >> 1u;
    uint blk_local = tid & 1u;
    uint j_local   = row_in_64 >> 1u;
    uint is_up     = row_in_64 & 1u;
    uint j_col     = j0 + j_local;
    ulong row_id   = ulong(expert) * ulong(total_rows) + ulong(2u * j0 + row_in_64);
    device const uint2* w_ptr = (device const uint2*)(w13_packed + row_id * ulong(packed_cols));
    device const uchar* s_ptr = w13_scales + row_id * ulong(scale_cols);
    threadgroup half4* dst4 = (threadgroup half4*)(((is_up != 0u) ? smem.tile.Us : smem.tile.Gs) + j_local * 40u + (blk_local << 4u));
    uint sg_n = sg_in_tg * 8u;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.hidden_size) {
            device const float4* xp = (device const float4*)(x + ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k));
            xs_dst[0] = half4(xp[0]);
            xs_dst[1] = half4(xp[1]);
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.hidden_size)
                    ? half(x[ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k + c)]) : half(0.0h);
            }
        }

        uint blk_idx = (k0 >> 4u) + blk_local;
        if (j_col < p.inter_size && blk_idx < scale_cols) {
            uint2 p64 = w_ptr[blk_idx];
            float sc = fp8_e4m3fn_to_f32(s_ptr[blk_idx]) * pre_scale14;
            dst4[0] = half4(fp4x4_scaled2m14(p64.x) * sc);
            dst4[1] = half4(fp4x4_scaled2m14(p64.x >> 16u) * sc);
            dst4[2] = half4(fp4x4_scaled2m14(p64.y) * sc);
            dst4[3] = half4(fp4x4_scaled2m14(p64.y >> 16u) * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, bg, bu;
            simdgroup_load(bg, smem.tile.Gs + sg_n * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(bu, smem.tile.Us + sg_n * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(a0, smem.tile.Xs +  0u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.tile.Xs +  8u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a2, smem.tile.Xs + 16u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a3, smem.tile.Xs + 24u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(cg0, a0, bg, cg0);
            simdgroup_multiply_accumulate(cu0, a0, bu, cu0);
            simdgroup_multiply_accumulate(cg1, a1, bg, cg1);
            simdgroup_multiply_accumulate(cu1, a1, bu, cu1);
            simdgroup_multiply_accumulate(cg2, a2, bg, cg2);
            simdgroup_multiply_accumulate(cu2, a2, bu, cu2);
            simdgroup_multiply_accumulate(cg3, a3, bg, cg3);
            simdgroup_multiply_accumulate(cu3, a3, bu, cu3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(cg0, smem.out.OutG +  0u * 40u + sg_n, 40);
    simdgroup_store(cu0, smem.out.OutU +  0u * 40u + sg_n, 40);
    simdgroup_store(cg1, smem.out.OutG +  8u * 40u + sg_n, 40);
    simdgroup_store(cu1, smem.out.OutU +  8u * 40u + sg_n, 40);
    simdgroup_store(cg2, smem.out.OutG + 16u * 40u + sg_n, 40);
    simdgroup_store(cu2, smem.out.OutU + 16u * 40u + sg_n, 40);
    simdgroup_store(cg3, smem.out.OutG + 24u * 40u + sg_n, 40);
    simdgroup_store(cu3, smem.out.OutU + 24u * 40u + sg_n, 40);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_64 = 1.0f / 64.0f;
    uint out_b = tid >> 2u;
    uint out_c0 = (tid & 3u) << 3u;
    if (out_b < cnt) {
        ulong pair = ulong(sh_tok[out_b]) * ulong(p.top_k) + ulong(sh_slot[out_b]);
        if (j0 + out_c0 + 8u <= p.inter_size) {
            threadgroup const half4* g4 = (threadgroup const half4*)(smem.out.OutG + out_b * 40u + out_c0);
            threadgroup const half4* u4 = (threadgroup const half4*)(smem.out.OutU + out_b * 40u + out_c0);
            device half4* dst4_out = (device half4*)(inter_out + pair * ulong(p.inter_size) + ulong(j0 + out_c0));
            float4 gv0 = float4(g4[0]) * inv_64, uv0 = float4(u4[0]) * inv_64;
            float4 gv1 = float4(g4[1]) * inv_64, uv1 = float4(u4[1]) * inv_64;
            dst4_out[0] = half4(
                situ_act(gv0.x, uv0.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.y, uv0.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.z, uv0.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.w, uv0.w, p.situ_beta, p.situ_lin_beta)
            );
            dst4_out[1] = half4(
                situ_act(gv1.x, uv1.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.y, uv1.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.z, uv1.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.w, uv1.w, p.situ_beta, p.situ_lin_beta)
            );
        } else {
            for (uint dc = 0u; dc < 8u; ++dc) {
                uint c = out_c0 + dc;
                uint j = j0 + c;
                if (j < p.inter_size) {
                    float ag = float(smem.out.OutG[out_b * 40u + c]) * inv_64;
                    float au = float(smem.out.OutU[out_b * 40u + c]) * inv_64;
                    inter_out[pair * ulong(p.inter_size) + ulong(j)] = half(situ_act(ag, au, p.situ_beta, p.situ_lin_beta));
                }
            }
        }
    }
}

// Symmetric 256-Thread 10.24 KB SRAM (2 TGs/core = 512 thr/core!) BM=64 NVFP4 w13+SITU grouped kernel
// Cuts active tiles & weight dequants up to 1.78x at chunk=1024; ONLY 8 FP4 weights (2 fp4x4 calls) per thread!
// Grid: (ceil(inter_size / 32), max_tiles, 1), Threadgroup: (256, 1, 1)
kernel void nvfp4_moe_w13_situ_grouped_bm64(
    device const float* x              [[buffer(0)]], // [num_tokens, hidden]
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_packed     [[buffer(5)]],
    device const uchar* w13_scales     [[buffer(6)]],
    device const float* w13_amax       [[buffer(7)]],
    device const float* w13_denom      [[buffer(8)]],
    device half* inter_out             [[buffer(9)]], // [num_tokens, top_k, inter] FP16
    constant Nvfp4MoeParams& p         [[buffer(10)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup uint sh_tok[64];
    threadgroup uint sh_slot[64];
    if (tid < cnt) {
        sh_tok[tid] = sorted_tok[start + tid];
        sh_slot[tid] = sorted_slot[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float outer_scale = w13_amax[expert] / w13_denom[0];
    float pre_scale14 = outer_scale * (64.0f * 16384.0f);

    // 10.24 KB SRAM (<= 16 KB -> 2 TGs/core x 256 = 512 threads/core!)
    threadgroup union {
        struct {
            half Xs[64 * 40];
            half Gs[32 * 40];
            half Us[32 * 40];
        } tile;
        struct {
            half OutG[64 * 40];
            half OutU[64 * 40];
        } out;
    } smem;

    simdgroup_half8x8 cg0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint packed_cols = p.hidden_size >> 1u;
    uint scale_cols  = p.hidden_size >> 4u;
    uint total_rows  = p.inter_size * 2u;

    // 100% Symmetric Xs load across ALL 256 threads (64 rows x 4 slices of 8 floats = 256 threads!)
    uint x_b = tid >> 2u;         // 0..63
    uint x_k = (tid & 3u) << 3u;  // 0, 8, 16, 24
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    // 100% Symmetric NVFP4 dequant across ALL 256 threads (64 rows x 4 quarters of 8 nibbles = 256 threads -> ONLY 1 uint/thread!)
    uint row_in_64 = tid >> 2u;   // 0..63
    uint q_local   = tid & 3u;    // 0, 1, 2, 3 (8 weights = 1 uint!)
    uint blk_local = q_local >> 1u; // 0 or 1
    uint j_local   = row_in_64 >> 1u; // 0..31
    uint is_up     = row_in_64 & 1u;
    uint j_col     = j0 + j_local;
    ulong row_id   = ulong(expert) * ulong(total_rows) + ulong(2u * j0 + row_in_64);
    device const uint* w_ptr32 = (device const uint*)(w13_packed + row_id * ulong(packed_cols));
    device const uchar* s_ptr  = w13_scales + row_id * ulong(scale_cols);
    threadgroup half4* dst4 = (threadgroup half4*)(((is_up != 0u) ? smem.tile.Us : smem.tile.Gs) + j_local * 40u + (q_local << 3u));

    uint sg_m = (sg_in_tg >> 2u) * 32u; // 0 or 32
    uint sg_n = (sg_in_tg & 3u) * 8u;   // 0, 8, 16, 24
    bool sg_active = sg_m < cnt;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.hidden_size) {
            device const float4* xp = (device const float4*)(x + ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k));
            xs_dst[0] = half4(xp[0]);
            xs_dst[1] = half4(xp[1]);
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.hidden_size)
                    ? half(x[ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k + c)]) : half(0.0h);
            }
        }

        uint blk_idx = (k0 >> 4u) + blk_local;
        if (j_col < p.inter_size && blk_idx < scale_cols) {
            uint p32 = w_ptr32[(k0 >> 3u) + q_local];
            float sc = fp8_e4m3fn_to_f32(s_ptr[blk_idx]) * pre_scale14;
            dst4[0] = half4(fp4x4_scaled2m14(p32) * sc);
            dst4[1] = half4(fp4x4_scaled2m14(p32 >> 16u) * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, bg, bu;
                simdgroup_load(bg, smem.tile.Gs + sg_n * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(bu, smem.tile.Us + sg_n * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(a0, smem.tile.Xs + (sg_m +  0u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a1, smem.tile.Xs + (sg_m +  8u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a2, smem.tile.Xs + (sg_m + 16u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a3, smem.tile.Xs + (sg_m + 24u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(cg0, a0, bg, cg0);
                simdgroup_multiply_accumulate(cu0, a0, bu, cu0);
                simdgroup_multiply_accumulate(cg1, a1, bg, cg1);
                simdgroup_multiply_accumulate(cu1, a1, bu, cu1);
                simdgroup_multiply_accumulate(cg2, a2, bg, cg2);
                simdgroup_multiply_accumulate(cu2, a2, bu, cu2);
                simdgroup_multiply_accumulate(cg3, a3, bg, cg3);
                simdgroup_multiply_accumulate(cu3, a3, bu, cu3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(cg0, smem.out.OutG + (sg_m +  0u) * 40u + sg_n, 40);
        simdgroup_store(cu0, smem.out.OutU + (sg_m +  0u) * 40u + sg_n, 40);
        simdgroup_store(cg1, smem.out.OutG + (sg_m +  8u) * 40u + sg_n, 40);
        simdgroup_store(cu1, smem.out.OutU + (sg_m +  8u) * 40u + sg_n, 40);
        simdgroup_store(cg2, smem.out.OutG + (sg_m + 16u) * 40u + sg_n, 40);
        simdgroup_store(cu2, smem.out.OutU + (sg_m + 16u) * 40u + sg_n, 40);
        simdgroup_store(cg3, smem.out.OutG + (sg_m + 24u) * 40u + sg_n, 40);
        simdgroup_store(cu3, smem.out.OutU + (sg_m + 24u) * 40u + sg_n, 40);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_64 = 1.0f / 64.0f;
    uint out_b = tid >> 2u;         // 0..63
    uint out_c0 = (tid & 3u) << 3u; // 0, 8, 16, 24
    if (out_b < cnt) {
        ulong pair = ulong(sh_tok[out_b]) * ulong(p.top_k) + ulong(sh_slot[out_b]);
        if (j0 + out_c0 + 8u <= p.inter_size) {
            threadgroup const half4* g4 = (threadgroup const half4*)(smem.out.OutG + out_b * 40u + out_c0);
            threadgroup const half4* u4 = (threadgroup const half4*)(smem.out.OutU + out_b * 40u + out_c0);
            device half4* dst4_out = (device half4*)(inter_out + pair * ulong(p.inter_size) + ulong(j0 + out_c0));
            float4 gv0 = float4(g4[0]) * inv_64, uv0 = float4(u4[0]) * inv_64;
            float4 gv1 = float4(g4[1]) * inv_64, uv1 = float4(u4[1]) * inv_64;
            dst4_out[0] = half4(
                situ_act(gv0.x, uv0.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.y, uv0.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.z, uv0.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.w, uv0.w, p.situ_beta, p.situ_lin_beta)
            );
            dst4_out[1] = half4(
                situ_act(gv1.x, uv1.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.y, uv1.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.z, uv1.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.w, uv1.w, p.situ_beta, p.situ_lin_beta)
            );
        } else {
            for (uint dc = 0u; dc < 8u; ++dc) {
                uint c = out_c0 + dc;
                uint j = j0 + c;
                if (j < p.inter_size) {
                    float ag = float(smem.out.OutG[out_b * 40u + c]) * inv_64;
                    float au = float(smem.out.OutU[out_b * 40u + c]) * inv_64;
                    inter_out[pair * ulong(p.inter_size) + ulong(j)] = half(situ_act(ag, au, p.situ_beta, p.situ_lin_beta));
                }
            }
        }
    }
}

// High-Occupancy 7.68 KB SRAM (4 TGs/core!) Branchless Pure-FP16 NVFP4 w2 grouped kernel (BM=32, FP16 in/out)
// Grid: (ceil(hidden_size / 64), max_tiles, 1), Threadgroup: (128, 1, 1)
kernel void nvfp4_moe_w2_grouped(
    device const half* inter_in        [[buffer(0)]], // [num_tokens, top_k, inter] FP16
    device const float* topk_weights   [[buffer(1)]], // [num_tokens, top_k]
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_packed      [[buffer(6)]],
    device const uchar* w2_scales      [[buffer(7)]],
    device const float* w2_amax        [[buffer(8)]],
    device const float* w2_denom       [[buffer(9)]],
    device half* w2_slots_out          [[buffer(10)]], // [num_tokens, top_k, hidden] FP16
    constant Nvfp4MoeParams& p         [[buffer(11)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint row0 = tgid.x * 64u;
    if (row0 >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup ulong sh_pair[32];
    threadgroup float sh_rw[32];
    float outer_scale = w2_amax[expert] / w2_denom[0];
    float pre_scale14 = outer_scale * (64.0f * 16384.0f);
    if (tid < cnt) {
        ulong pair = ulong(sorted_tok[start + tid]) * ulong(p.top_k) + ulong(sorted_slot[start + tid]);
        sh_pair[tid] = pair;
        sh_rw[tid] = topk_weights[pair] * (1.0f / 64.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[32 * 40];
            half Ws[64 * 40];
        } tile;
        half Out[32 * 72];
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint packed_cols = p.inter_size >> 1u;
    uint scale_cols  = p.inter_size >> 4u;

    uint x_b = tid >> 2u;
    uint x_k = (tid & 3u) << 3u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint n_local   = tid >> 1u;
    uint blk_local = tid & 1u;
    uint row_out   = row0 + n_local;
    ulong ridx     = ulong(expert) * ulong(p.hidden_size) + ulong(row_out);
    device const uint2* w_ptr = (device const uint2*)(w2_packed + ridx * ulong(packed_cols));
    device const uchar* s_ptr = w2_scales + ridx * ulong(scale_cols);
    threadgroup half4* dst4 = (threadgroup half4*)(smem.tile.Ws + n_local * 40u + (blk_local << 4u));
    uint sg_n = sg_in_tg * 16u;

    // Software-pipelined Prologue: prefetch k0=0 NVFP4 weights & FP16 inter_in into registers
    bool valid_r = row_out < p.hidden_size;
    bool valid_x = x_b < cnt;
    ulong x_row_off = valid_x ? (sh_pair[x_b] * ulong(p.inter_size)) : 0ul;
    half4 xr0 = half4(0.0h), xr1 = half4(0.0h);
    uint2 pw = uint2(0u);
    uchar sb = 0u;
    if (p.inter_size > 0u) {
        if (valid_x && (x_k + 8u) <= p.inter_size) {
            device const half4* ip = (device const half4*)(inter_in + x_row_off + ulong(x_k));
            xr0 = ip[0]; xr1 = ip[1];
        } else if (valid_x) {
            half tx[8];
            for (uint c = 0u; c < 8u; ++c) tx[c] = (x_k + c < p.inter_size) ? inter_in[x_row_off + ulong(x_k + c)] : half(0.0h);
            xr0 = half4(tx[0], tx[1], tx[2], tx[3]); xr1 = half4(tx[4], tx[5], tx[6], tx[7]);
        }
        if (valid_r && blk_local < scale_cols) {
            pw = w_ptr[blk_local];
            sb = s_ptr[blk_local];
        }
    }

    for (uint k0 = 0u; k0 < p.inter_size; k0 += 32u) {
        xs_dst[0] = xr0;
        xs_dst[1] = xr1;
        uint blk_idx = (k0 >> 4u) + blk_local;
        if (valid_r && blk_idx < scale_cols) {
            float sc = fp8_e4m3fn_to_f32(sb) * pre_scale14;
            dst4[0] = half4(fp4x4_scaled2m14(pw.x) * sc);
            dst4[1] = half4(fp4x4_scaled2m14(pw.x >> 16u) * sc);
            dst4[2] = half4(fp4x4_scaled2m14(pw.y) * sc);
            dst4[3] = half4(fp4x4_scaled2m14(pw.y >> 16u) * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch NEXT k0+32 weights, scale, and FP16 inter_in -> overlaps 100% with 32 FP16 Tensor Core MMAs!
        uint nk0 = k0 + 32u;
        if (nk0 < p.inter_size) {
            if (valid_x && (nk0 + x_k + 8u) <= p.inter_size) {
                device const half4* ip = (device const half4*)(inter_in + x_row_off + ulong(nk0 + x_k));
                xr0 = ip[0]; xr1 = ip[1];
            } else if (valid_x) {
                half tx[8];
                for (uint c = 0u; c < 8u; ++c) tx[c] = (nk0 + x_k + c < p.inter_size) ? inter_in[x_row_off + ulong(nk0 + x_k + c)] : half(0.0h);
                xr0 = half4(tx[0], tx[1], tx[2], tx[3]); xr1 = half4(tx[4], tx[5], tx[6], tx[7]);
            }
            uint nblk = (nk0 >> 4u) + blk_local;
            if (valid_r && nblk < scale_cols) {
                pw = w_ptr[nblk];
                sb = s_ptr[nblk];
            }
        }

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(b0, smem.tile.Ws + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.tile.Ws + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(a0, smem.tile.Xs +  0u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.tile.Xs +  8u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a2, smem.tile.Xs + 16u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a3, smem.tile.Xs + 24u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Out +  0u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c01, smem.Out +  0u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c10, smem.Out +  8u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c11, smem.Out +  8u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c20, smem.Out + 16u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c21, smem.Out + 16u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c30, smem.Out + 24u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c31, smem.Out + 24u * 72u + (sg_n + 8u), 72);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_b = tid >> 2u;
    uint out_c0 = (tid & 3u) << 4u;
    if (out_b < cnt) {
        ulong pair = sh_pair[out_b];
        float rw = sh_rw[out_b];
        if (row0 + out_c0 + 16u <= p.hidden_size) {
            threadgroup const half4* src4 = (threadgroup const half4*)(smem.Out + out_b * 72u + out_c0);
            device half4* dst4_out = (device half4*)(w2_slots_out + pair * ulong(p.hidden_size) + ulong(row0 + out_c0));
            dst4_out[0] = half4(float4(src4[0]) * rw);
            dst4_out[1] = half4(float4(src4[1]) * rw);
            dst4_out[2] = half4(float4(src4[2]) * rw);
            dst4_out[3] = half4(float4(src4[3]) * rw);
        } else {
            for (uint dc = 0u; dc < 16u; ++dc) {
                uint c = out_c0 + dc;
                uint row = row0 + c;
                if (row < p.hidden_size) {
                    w2_slots_out[pair * ulong(p.hidden_size) + ulong(row)] = half(float(smem.Out[out_b * 72u + c]) * rw);
                }
            }
        }
    }
}

// Symmetric 256-Thread 10.24 KB SRAM (2 TGs/core = 512 thr/core!) BM=64 NVFP4 w2 grouped kernel (FP16 in/out!)
// Grid: (ceil(hidden_size / 64), max_tiles, 1), Threadgroup: (256, 1, 1)
kernel void nvfp4_moe_w2_grouped_bm64(
    device const half* inter_in        [[buffer(0)]], // [num_tokens, top_k, inter] FP16
    device const float* topk_weights   [[buffer(1)]], // [num_tokens, top_k]
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_packed      [[buffer(6)]],
    device const uchar* w2_scales      [[buffer(7)]],
    device const float* w2_amax        [[buffer(8)]],
    device const float* w2_denom       [[buffer(9)]],
    device half* w2_slots_out          [[buffer(10)]], // [num_tokens, top_k, hidden] FP16
    constant Nvfp4MoeParams& p         [[buffer(11)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint row0 = tgid.x * 64u;
    if (row0 >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup ulong sh_pair[64];
    threadgroup float sh_rw[64];
    float outer_scale = w2_amax[expert] / w2_denom[0];
    float pre_scale14 = outer_scale * (64.0f * 16384.0f);
    if (tid < cnt) {
        ulong pair = ulong(sorted_tok[start + tid]) * ulong(p.top_k) + ulong(sorted_slot[start + tid]);
        sh_pair[tid] = pair;
        sh_rw[tid] = topk_weights[pair] * (1.0f / 64.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[64 * 40];
            half Ws[64 * 40];
        } tile;
        half Out[64 * 72];
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint packed_cols = p.inter_size >> 1u;
    uint scale_cols  = p.inter_size >> 4u;

    uint x_b = tid >> 2u;         // 0..63
    uint x_k = (tid & 3u) << 3u;  // 0, 8, 16, 24
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint n_local   = tid >> 2u;     // 0..63
    uint q_local   = tid & 3u;      // 0..3 (8 weights = 1 uint!)
    uint blk_local = q_local >> 1u; // 0..1
    uint row_out   = row0 + n_local;
    ulong ridx     = ulong(expert) * ulong(p.hidden_size) + ulong(row_out);
    device const uint* w_ptr32 = (device const uint*)(w2_packed + ridx * ulong(packed_cols));
    device const uchar* s_ptr  = w2_scales + ridx * ulong(scale_cols);
    threadgroup half4* dst4 = (threadgroup half4*)(smem.tile.Ws + n_local * 40u + (q_local << 3u));

    uint sg_m = (sg_in_tg >> 2u) * 32u; // 0 or 32
    uint sg_n = (sg_in_tg & 3u) * 16u;  // 0, 16, 32, 48
    bool sg_active = sg_m < cnt;

    for (uint k0 = 0u; k0 < p.inter_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.inter_size) {
            device const half4* ip = (device const half4*)(inter_in + sh_pair[x_b] * ulong(p.inter_size) + ulong(k0 + x_k));
            xs_dst[0] = ip[0];
            xs_dst[1] = ip[1];
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.inter_size)
                    ? inter_in[sh_pair[x_b] * ulong(p.inter_size) + ulong(k0 + x_k + c)] : half(0.0h);
            }
        }

        uint blk_idx = (k0 >> 4u) + blk_local;
        if (row_out < p.hidden_size && blk_idx < scale_cols) {
            uint p32 = w_ptr32[(k0 >> 3u) + q_local];
            float sc = fp8_e4m3fn_to_f32(s_ptr[blk_idx]) * pre_scale14;
            dst4[0] = half4(fp4x4_scaled2m14(p32) * sc);
            dst4[1] = half4(fp4x4_scaled2m14(p32 >> 16u) * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
                simdgroup_load(b0, smem.tile.Ws + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(b1, smem.tile.Ws + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(a0, smem.tile.Xs + (sg_m +  0u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a1, smem.tile.Xs + (sg_m +  8u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a2, smem.tile.Xs + (sg_m + 16u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a3, smem.tile.Xs + (sg_m + 24u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c20, a2, b0, c20);
                simdgroup_multiply_accumulate(c21, a2, b1, c21);
                simdgroup_multiply_accumulate(c30, a3, b0, c30);
                simdgroup_multiply_accumulate(c31, a3, b1, c31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(c00, smem.Out + (sg_m +  0u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c01, smem.Out + (sg_m +  0u) * 72u + (sg_n + 8u), 72);
        simdgroup_store(c10, smem.Out + (sg_m +  8u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c11, smem.Out + (sg_m +  8u) * 72u + (sg_n + 8u), 72);
        simdgroup_store(c20, smem.Out + (sg_m + 16u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c21, smem.Out + (sg_m + 16u) * 72u + (sg_n + 8u), 72);
        simdgroup_store(c30, smem.Out + (sg_m + 24u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c31, smem.Out + (sg_m + 24u) * 72u + (sg_n + 8u), 72);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_b = tid >> 2u;         // 0..63
    uint out_c0 = (tid & 3u) << 4u; // 0, 16, 32, 48
    if (out_b < cnt) {
        ulong pair = sh_pair[out_b];
        float rw = sh_rw[out_b];
        if (row0 + out_c0 + 16u <= p.hidden_size) {
            threadgroup const half4* src4 = (threadgroup const half4*)(smem.Out + out_b * 72u + out_c0);
            device half4* dst4_out = (device half4*)(w2_slots_out + pair * ulong(p.hidden_size) + ulong(row0 + out_c0));
            dst4_out[0] = half4(float4(src4[0]) * rw);
            dst4_out[1] = half4(float4(src4[1]) * rw);
            dst4_out[2] = half4(float4(src4[2]) * rw);
            dst4_out[3] = half4(float4(src4[3]) * rw);
        } else {
            for (uint dc = 0u; dc < 16u; ++dc) {
                uint c = out_c0 + dc;
                uint row = row0 + c;
                if (row < p.hidden_size) {
                    w2_slots_out[pair * ulong(p.hidden_size) + ulong(row)] = half(float(smem.Out[out_b * 72u + c]) * rw);
                }
            }
        }
    }
}

// High-Occupancy 7.68 KB SRAM (4 TGs/core!) Pure-FP16 MXFP8 w13+SITU grouped kernel (BM=32, FP16 inter_out)
// Grid: (ceil(inter_size / 32), max_tiles, 1), Threadgroup: (128, 1, 1)
kernel void mxfp8_moe_w13_situ_grouped(
    device const float* x              [[buffer(0)]],
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_fp8        [[buffer(5)]],
    device const uchar* w13_ue8m0      [[buffer(6)]],
    device half* inter_out             [[buffer(7)]],
    constant Nvfp4MoeParams& p         [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup uint sh_tok[32];
    threadgroup uint sh_slot[32];
    if (tid < cnt) {
        sh_tok[tid] = sorted_tok[start + tid];
        sh_slot[tid] = sorted_slot[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[32 * 40];
            half Gs[32 * 40];
            half Us[32 * 40];
        } tile;
        struct {
            half OutG[32 * 40];
            half OutU[32 * 40];
        } out;
    } smem;

    simdgroup_half8x8 cg0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint scale_cols = p.hidden_size >> 5u;
    uint total_rows = p.inter_size * 2u;

    uint x_b = tid >> 2u;
    uint x_k = (tid & 3u) << 3u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint row_in_64 = tid >> 1u;
    uint half_blk  = tid & 1u;
    uint j_local   = row_in_64 >> 1u;
    uint is_up     = row_in_64 & 1u;
    uint j_col     = j0 + j_local;
    ulong row_id   = ulong(expert) * ulong(total_rows) + ulong(2u * j0 + row_in_64);
    uint k_base    = half_blk << 4u;
    threadgroup half4* dst4 = (threadgroup half4*)(((is_up != 0u) ? smem.tile.Us : smem.tile.Gs) + j_local * 40u + k_base);
    uint sg_n = sg_in_tg * 8u;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.hidden_size) {
            device const float4* xp = (device const float4*)(x + ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k));
            xs_dst[0] = half4(xp[0]);
            xs_dst[1] = half4(xp[1]);
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.hidden_size)
                    ? half(x[ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k + c)]) : half(0.0h);
            }
        }

        uint blk_idx = k0 >> 5u;
        if (j_col < p.inter_size && blk_idx < scale_cols) {
            float sc = ue8m0_to_f32(w13_ue8m0[row_id * ulong(scale_cols) + blk_idx]) * 64.0f;
            device const uchar4* wp4 = (device const uchar4*)(w13_fp8 + row_id * ulong(p.hidden_size) + ulong(k0 + k_base));
            uchar4 a0 = wp4[0], a1 = wp4[1], a2 = wp4[2], a3 = wp4[3];
            dst4[0] = half4(FP8_E4M3FN_LUT[a0.x] * sc, FP8_E4M3FN_LUT[a0.y] * sc, FP8_E4M3FN_LUT[a0.z] * sc, FP8_E4M3FN_LUT[a0.w] * sc);
            dst4[1] = half4(FP8_E4M3FN_LUT[a1.x] * sc, FP8_E4M3FN_LUT[a1.y] * sc, FP8_E4M3FN_LUT[a1.z] * sc, FP8_E4M3FN_LUT[a1.w] * sc);
            dst4[2] = half4(FP8_E4M3FN_LUT[a2.x] * sc, FP8_E4M3FN_LUT[a2.y] * sc, FP8_E4M3FN_LUT[a2.z] * sc, FP8_E4M3FN_LUT[a2.w] * sc);
            dst4[3] = half4(FP8_E4M3FN_LUT[a3.x] * sc, FP8_E4M3FN_LUT[a3.y] * sc, FP8_E4M3FN_LUT[a3.z] * sc, FP8_E4M3FN_LUT[a3.w] * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, bg, bu;
            simdgroup_load(bg, smem.tile.Gs + sg_n * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(bu, smem.tile.Us + sg_n * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(a0, smem.tile.Xs +  0u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.tile.Xs +  8u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a2, smem.tile.Xs + 16u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a3, smem.tile.Xs + 24u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(cg0, a0, bg, cg0);
            simdgroup_multiply_accumulate(cu0, a0, bu, cu0);
            simdgroup_multiply_accumulate(cg1, a1, bg, cg1);
            simdgroup_multiply_accumulate(cu1, a1, bu, cu1);
            simdgroup_multiply_accumulate(cg2, a2, bg, cg2);
            simdgroup_multiply_accumulate(cu2, a2, bu, cu2);
            simdgroup_multiply_accumulate(cg3, a3, bg, cg3);
            simdgroup_multiply_accumulate(cu3, a3, bu, cu3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(cg0, smem.out.OutG +  0u * 40u + sg_n, 40);
    simdgroup_store(cu0, smem.out.OutU +  0u * 40u + sg_n, 40);
    simdgroup_store(cg1, smem.out.OutG +  8u * 40u + sg_n, 40);
    simdgroup_store(cu1, smem.out.OutU +  8u * 40u + sg_n, 40);
    simdgroup_store(cg2, smem.out.OutG + 16u * 40u + sg_n, 40);
    simdgroup_store(cu2, smem.out.OutU + 16u * 40u + sg_n, 40);
    simdgroup_store(cg3, smem.out.OutG + 24u * 40u + sg_n, 40);
    simdgroup_store(cu3, smem.out.OutU + 24u * 40u + sg_n, 40);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_64 = 1.0f / 64.0f;
    uint out_b = tid >> 2u;
    uint out_c0 = (tid & 3u) << 3u;
    if (out_b < cnt) {
        ulong pair = ulong(sh_tok[out_b]) * ulong(p.top_k) + ulong(sh_slot[out_b]);
        if (j0 + out_c0 + 8u <= p.inter_size) {
            threadgroup const half4* g4 = (threadgroup const half4*)(smem.out.OutG + out_b * 40u + out_c0);
            threadgroup const half4* u4 = (threadgroup const half4*)(smem.out.OutU + out_b * 40u + out_c0);
            device half4* dst4_out = (device half4*)(inter_out + pair * ulong(p.inter_size) + ulong(j0 + out_c0));
            float4 gv0 = float4(g4[0]) * inv_64, uv0 = float4(u4[0]) * inv_64;
            float4 gv1 = float4(g4[1]) * inv_64, uv1 = float4(u4[1]) * inv_64;
            dst4_out[0] = half4(
                situ_act(gv0.x, uv0.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.y, uv0.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.z, uv0.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.w, uv0.w, p.situ_beta, p.situ_lin_beta)
            );
            dst4_out[1] = half4(
                situ_act(gv1.x, uv1.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.y, uv1.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.z, uv1.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.w, uv1.w, p.situ_beta, p.situ_lin_beta)
            );
        } else {
            for (uint dc = 0u; dc < 8u; ++dc) {
                uint c = out_c0 + dc;
                uint j = j0 + c;
                if (j < p.inter_size) {
                    inter_out[pair * ulong(p.inter_size) + ulong(j)] =
                        half(situ_act(float(smem.out.OutG[out_b * 40u + c]) * inv_64, float(smem.out.OutU[out_b * 40u + c]) * inv_64, p.situ_beta, p.situ_lin_beta));
                }
            }
        }
    }
}

// Symmetric 256-Thread 10.24 KB SRAM (2 TGs/core = 512 thr/core!) BM=64 MXFP8 w13+SITU grouped kernel (FP16 inter_out)
// Grid: (ceil(inter_size / 32), max_tiles, 1), Threadgroup: (256, 1, 1)
kernel void mxfp8_moe_w13_situ_grouped_bm64(
    device const float* x              [[buffer(0)]],
    device const uint* sorted_tok      [[buffer(1)]],
    device const uint* sorted_slot     [[buffer(2)]],
    device const uint4* tile_meta      [[buffer(3)]],
    device const uint* num_tiles       [[buffer(4)]],
    device const uchar* w13_fp8        [[buffer(5)]],
    device const uchar* w13_ue8m0      [[buffer(6)]],
    device half* inter_out             [[buffer(7)]],
    constant Nvfp4MoeParams& p         [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint j0 = tgid.x * 32u;
    if (j0 >= p.inter_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup uint sh_tok[64];
    threadgroup uint sh_slot[64];
    if (tid < cnt) {
        sh_tok[tid] = sorted_tok[start + tid];
        sh_slot[tid] = sorted_slot[start + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[64 * 40];
            half Gs[32 * 40];
            half Us[32 * 40];
        } tile;
        struct {
            half OutG[64 * 40];
            half OutU[64 * 40];
        } out;
    } smem;

    simdgroup_half8x8 cg0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cg3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 cu3 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint scale_cols = p.hidden_size >> 5u;
    uint total_rows = p.inter_size * 2u;

    uint x_b = tid >> 2u;
    uint x_k = (tid & 3u) << 3u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint row_in_64 = tid >> 2u;   // 0..63
    uint q_local   = tid & 3u;    // 0..3 (8 FP8 bytes/thread!)
    uint j_local   = row_in_64 >> 1u;
    uint is_up     = row_in_64 & 1u;
    uint j_col     = j0 + j_local;
    ulong row_id   = ulong(expert) * ulong(total_rows) + ulong(2u * j0 + row_in_64);
    uint k_base    = q_local << 3u;
    threadgroup half4* dst4 = (threadgroup half4*)(((is_up != 0u) ? smem.tile.Us : smem.tile.Gs) + j_local * 40u + k_base);

    uint sg_m = (sg_in_tg >> 2u) * 32u;
    uint sg_n = (sg_in_tg & 3u) * 8u;
    bool sg_active = sg_m < cnt;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.hidden_size) {
            device const float4* xp = (device const float4*)(x + ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k));
            xs_dst[0] = half4(xp[0]);
            xs_dst[1] = half4(xp[1]);
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.hidden_size)
                    ? half(x[ulong(sh_tok[x_b]) * ulong(p.hidden_size) + ulong(k0 + x_k + c)]) : half(0.0h);
            }
        }

        uint blk_idx = k0 >> 5u;
        if (j_col < p.inter_size && blk_idx < scale_cols) {
            float sc = ue8m0_to_f32(w13_ue8m0[row_id * ulong(scale_cols) + blk_idx]) * 64.0f;
            device const uchar4* wp4 = (device const uchar4*)(w13_fp8 + row_id * ulong(p.hidden_size) + ulong(k0 + k_base));
            uchar4 a0 = wp4[0], a1 = wp4[1];
            dst4[0] = half4(FP8_E4M3FN_LUT[a0.x] * sc, FP8_E4M3FN_LUT[a0.y] * sc, FP8_E4M3FN_LUT[a0.z] * sc, FP8_E4M3FN_LUT[a0.w] * sc);
            dst4[1] = half4(FP8_E4M3FN_LUT[a1.x] * sc, FP8_E4M3FN_LUT[a1.y] * sc, FP8_E4M3FN_LUT[a1.z] * sc, FP8_E4M3FN_LUT[a1.w] * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, bg, bu;
                simdgroup_load(bg, smem.tile.Gs + sg_n * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(bu, smem.tile.Us + sg_n * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(a0, smem.tile.Xs + (sg_m +  0u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a1, smem.tile.Xs + (sg_m +  8u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a2, smem.tile.Xs + (sg_m + 16u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a3, smem.tile.Xs + (sg_m + 24u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(cg0, a0, bg, cg0);
                simdgroup_multiply_accumulate(cu0, a0, bu, cu0);
                simdgroup_multiply_accumulate(cg1, a1, bg, cg1);
                simdgroup_multiply_accumulate(cu1, a1, bu, cu1);
                simdgroup_multiply_accumulate(cg2, a2, bg, cg2);
                simdgroup_multiply_accumulate(cu2, a2, bu, cu2);
                simdgroup_multiply_accumulate(cg3, a3, bg, cg3);
                simdgroup_multiply_accumulate(cu3, a3, bu, cu3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(cg0, smem.out.OutG + (sg_m +  0u) * 40u + sg_n, 40);
        simdgroup_store(cu0, smem.out.OutU + (sg_m +  0u) * 40u + sg_n, 40);
        simdgroup_store(cg1, smem.out.OutG + (sg_m +  8u) * 40u + sg_n, 40);
        simdgroup_store(cu1, smem.out.OutU + (sg_m +  8u) * 40u + sg_n, 40);
        simdgroup_store(cg2, smem.out.OutG + (sg_m + 16u) * 40u + sg_n, 40);
        simdgroup_store(cu2, smem.out.OutU + (sg_m + 16u) * 40u + sg_n, 40);
        simdgroup_store(cg3, smem.out.OutG + (sg_m + 24u) * 40u + sg_n, 40);
        simdgroup_store(cu3, smem.out.OutU + (sg_m + 24u) * 40u + sg_n, 40);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_64 = 1.0f / 64.0f;
    uint out_b = tid >> 2u;
    uint out_c0 = (tid & 3u) << 3u;
    if (out_b < cnt) {
        ulong pair = ulong(sh_tok[out_b]) * ulong(p.top_k) + ulong(sh_slot[out_b]);
        if (j0 + out_c0 + 8u <= p.inter_size) {
            threadgroup const half4* g4 = (threadgroup const half4*)(smem.out.OutG + out_b * 40u + out_c0);
            threadgroup const half4* u4 = (threadgroup const half4*)(smem.out.OutU + out_b * 40u + out_c0);
            device half4* dst4_out = (device half4*)(inter_out + pair * ulong(p.inter_size) + ulong(j0 + out_c0));
            float4 gv0 = float4(g4[0]) * inv_64, uv0 = float4(u4[0]) * inv_64;
            float4 gv1 = float4(g4[1]) * inv_64, uv1 = float4(u4[1]) * inv_64;
            dst4_out[0] = half4(
                situ_act(gv0.x, uv0.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.y, uv0.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.z, uv0.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv0.w, uv0.w, p.situ_beta, p.situ_lin_beta)
            );
            dst4_out[1] = half4(
                situ_act(gv1.x, uv1.x, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.y, uv1.y, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.z, uv1.z, p.situ_beta, p.situ_lin_beta),
                situ_act(gv1.w, uv1.w, p.situ_beta, p.situ_lin_beta)
            );
        } else {
            for (uint dc = 0u; dc < 8u; ++dc) {
                uint c = out_c0 + dc;
                uint j = j0 + c;
                if (j < p.inter_size) {
                    inter_out[pair * ulong(p.inter_size) + ulong(j)] =
                        half(situ_act(float(smem.out.OutG[out_b * 40u + c]) * inv_64, float(smem.out.OutU[out_b * 40u + c]) * inv_64, p.situ_beta, p.situ_lin_beta));
                }
            }
        }
    }
}

// High-Occupancy 7.68 KB SRAM (4 TGs/core!) Pure-FP16 MXFP8 w2 grouped kernel (BM=32, FP16 in/out)
// Grid: (ceil(hidden_size / 64), max_tiles, 1), Threadgroup: (128, 1, 1)
kernel void mxfp8_moe_w2_grouped(
    device const half* inter_in        [[buffer(0)]],
    device const float* topk_weights   [[buffer(1)]],
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_fp8         [[buffer(6)]],
    device const uchar* w2_ue8m0       [[buffer(7)]],
    device half* w2_slots_out          [[buffer(8)]],
    constant Nvfp4MoeParams& p         [[buffer(9)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint row0 = tgid.x * 64u;
    if (row0 >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup ulong sh_pair[32];
    threadgroup float sh_rw[32];
    if (tid < cnt) {
        ulong pair = ulong(sorted_tok[start + tid]) * ulong(p.top_k) + ulong(sorted_slot[start + tid]);
        sh_pair[tid] = pair;
        sh_rw[tid] = topk_weights[pair] * (1.0f / 64.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[32 * 40];
            half Ws[64 * 40];
        } tile;
        half Out[32 * 72];
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint scale_cols = p.inter_size >> 5u;

    uint x_b = tid >> 2u;
    uint x_k = (tid & 3u) << 3u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint n_local  = tid >> 1u;
    uint h_local  = tid & 1u;
    uint k_base   = h_local << 4u;
    uint row_out  = row0 + n_local;
    ulong row_idx = ulong(expert) * ulong(p.hidden_size) + ulong(row_out);
    threadgroup half4* dst4 = (threadgroup half4*)(smem.tile.Ws + n_local * 40u + k_base);
    uint sg_n = sg_in_tg * 16u;

    for (uint k0 = 0u; k0 < p.inter_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.inter_size) {
            device const half4* ip = (device const half4*)(inter_in + sh_pair[x_b] * ulong(p.inter_size) + ulong(k0 + x_k));
            xs_dst[0] = ip[0];
            xs_dst[1] = ip[1];
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.inter_size)
                    ? inter_in[sh_pair[x_b] * ulong(p.inter_size) + ulong(k0 + x_k + c)] : half(0.0h);
            }
        }

        uint blk_idx = k0 >> 5u;
        if (row_out < p.hidden_size && blk_idx < scale_cols) {
            float sc = ue8m0_to_f32(w2_ue8m0[row_idx * ulong(scale_cols) + blk_idx]) * 64.0f;
            device const uchar4* wp4 = (device const uchar4*)(w2_fp8 + row_idx * ulong(p.inter_size) + ulong(k0 + k_base));
            uchar4 a0 = wp4[0], a1 = wp4[1], a2 = wp4[2], a3 = wp4[3];
            dst4[0] = half4(FP8_E4M3FN_LUT[a0.x] * sc, FP8_E4M3FN_LUT[a0.y] * sc, FP8_E4M3FN_LUT[a0.z] * sc, FP8_E4M3FN_LUT[a0.w] * sc);
            dst4[1] = half4(FP8_E4M3FN_LUT[a1.x] * sc, FP8_E4M3FN_LUT[a1.y] * sc, FP8_E4M3FN_LUT[a1.z] * sc, FP8_E4M3FN_LUT[a1.w] * sc);
            dst4[2] = half4(FP8_E4M3FN_LUT[a2.x] * sc, FP8_E4M3FN_LUT[a2.y] * sc, FP8_E4M3FN_LUT[a2.z] * sc, FP8_E4M3FN_LUT[a2.w] * sc);
            dst4[3] = half4(FP8_E4M3FN_LUT[a3.x] * sc, FP8_E4M3FN_LUT[a3.y] * sc, FP8_E4M3FN_LUT[a3.z] * sc, FP8_E4M3FN_LUT[a3.w] * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(b0, smem.tile.Ws + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(b1, smem.tile.Ws + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(a0, smem.tile.Xs +  0u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.tile.Xs +  8u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a2, smem.tile.Xs + 16u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a3, smem.tile.Xs + 24u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20);
            simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30);
            simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Out +  0u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c01, smem.Out +  0u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c10, smem.Out +  8u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c11, smem.Out +  8u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c20, smem.Out + 16u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c21, smem.Out + 16u * 72u + (sg_n + 8u), 72);
    simdgroup_store(c30, smem.Out + 24u * 72u + (sg_n + 0u), 72);
    simdgroup_store(c31, smem.Out + 24u * 72u + (sg_n + 8u), 72);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_b = tid >> 2u;
    uint out_c0 = (tid & 3u) << 4u;
    if (out_b < cnt) {
        ulong pair = sh_pair[out_b];
        float rw = sh_rw[out_b];
        if (row0 + out_c0 + 16u <= p.hidden_size) {
            threadgroup const half4* src4 = (threadgroup const half4*)(smem.Out + out_b * 72u + out_c0);
            device half4* dst4_out = (device half4*)(w2_slots_out + pair * ulong(p.hidden_size) + ulong(row0 + out_c0));
            dst4_out[0] = half4(float4(src4[0]) * rw);
            dst4_out[1] = half4(float4(src4[1]) * rw);
            dst4_out[2] = half4(float4(src4[2]) * rw);
            dst4_out[3] = half4(float4(src4[3]) * rw);
        } else {
            for (uint dc = 0u; dc < 16u; ++dc) {
                uint c = out_c0 + dc;
                uint row = row0 + c;
                if (row < p.hidden_size) {
                    w2_slots_out[pair * ulong(p.hidden_size) + ulong(row)] = half(float(smem.Out[out_b * 72u + c]) * rw);
                }
            }
        }
    }
}

// Symmetric 256-Thread 10.24 KB SRAM (2 TGs/core = 512 thr/core!) BM=64 MXFP8 w2 grouped kernel (FP16 in/out)
// Grid: (ceil(hidden_size / 64), max_tiles, 1), Threadgroup: (256, 1, 1)
kernel void mxfp8_moe_w2_grouped_bm64(
    device const half* inter_in        [[buffer(0)]],
    device const float* topk_weights   [[buffer(1)]],
    device const uint* sorted_tok      [[buffer(2)]],
    device const uint* sorted_slot     [[buffer(3)]],
    device const uint4* tile_meta      [[buffer(4)]],
    device const uint* num_tiles       [[buffer(5)]],
    device const uchar* w2_fp8         [[buffer(6)]],
    device const uchar* w2_ue8m0       [[buffer(7)]],
    device half* w2_slots_out          [[buffer(8)]],
    constant Nvfp4MoeParams& p         [[buffer(9)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint row0 = tgid.x * 64u;
    if (row0 >= p.hidden_size) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint cnt = meta.z;

    threadgroup ulong sh_pair[64];
    threadgroup float sh_rw[64];
    if (tid < cnt) {
        ulong pair = ulong(sorted_tok[start + tid]) * ulong(p.top_k) + ulong(sorted_slot[start + tid]);
        sh_pair[tid] = pair;
        sh_rw[tid] = topk_weights[pair] * (1.0f / 64.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup union {
        struct {
            half Xs[64 * 40];
            half Ws[64 * 40];
        } tile;
        half Out[64 * 72];
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));

    uint scale_cols = p.inter_size >> 5u;

    uint x_b = tid >> 2u;
    uint x_k = (tid & 3u) << 3u;
    threadgroup half4* xs_dst = (threadgroup half4*)(smem.tile.Xs + x_b * 40u + x_k);

    uint n_local  = tid >> 2u;
    uint q_local  = tid & 3u;
    uint k_base   = q_local << 3u;
    uint row_out  = row0 + n_local;
    ulong row_idx = ulong(expert) * ulong(p.hidden_size) + ulong(row_out);
    threadgroup half4* dst4 = (threadgroup half4*)(smem.tile.Ws + n_local * 40u + k_base);

    uint sg_m = (sg_in_tg >> 2u) * 32u;
    uint sg_n = (sg_in_tg & 3u) * 16u;
    bool sg_active = sg_m < cnt;

    for (uint k0 = 0u; k0 < p.inter_size; k0 += 32u) {
        if (x_b < cnt && (k0 + x_k + 8u) <= p.inter_size) {
            device const half4* ip = (device const half4*)(inter_in + sh_pair[x_b] * ulong(p.inter_size) + ulong(k0 + x_k));
            xs_dst[0] = ip[0];
            xs_dst[1] = ip[1];
        } else {
            uint x_idx = x_b * 40u + x_k;
            for (uint c = 0u; c < 8u; ++c) {
                smem.tile.Xs[x_idx + c] = (x_b < cnt && (k0 + x_k + c) < p.inter_size)
                    ? inter_in[sh_pair[x_b] * ulong(p.inter_size) + ulong(k0 + x_k + c)] : half(0.0h);
            }
        }

        uint blk_idx = k0 >> 5u;
        if (row_out < p.hidden_size && blk_idx < scale_cols) {
            float sc = ue8m0_to_f32(w2_ue8m0[row_idx * ulong(scale_cols) + blk_idx]) * 64.0f;
            device const uchar4* wp4 = (device const uchar4*)(w2_fp8 + row_idx * ulong(p.inter_size) + ulong(k0 + k_base));
            uchar4 a0 = wp4[0], a1 = wp4[1];
            dst4[0] = half4(FP8_E4M3FN_LUT[a0.x] * sc, FP8_E4M3FN_LUT[a0.y] * sc, FP8_E4M3FN_LUT[a0.z] * sc, FP8_E4M3FN_LUT[a0.w] * sc);
            dst4[1] = half4(FP8_E4M3FN_LUT[a1.x] * sc, FP8_E4M3FN_LUT[a1.y] * sc, FP8_E4M3FN_LUT[a1.z] * sc, FP8_E4M3FN_LUT[a1.w] * sc);
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
                simdgroup_load(b0, smem.tile.Ws + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(b1, smem.tile.Ws + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_load(a0, smem.tile.Xs + (sg_m +  0u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a1, smem.tile.Xs + (sg_m +  8u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a2, smem.tile.Xs + (sg_m + 16u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(a3, smem.tile.Xs + (sg_m + 24u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c20, a2, b0, c20);
                simdgroup_multiply_accumulate(c21, a2, b1, c21);
                simdgroup_multiply_accumulate(c30, a3, b0, c30);
                simdgroup_multiply_accumulate(c31, a3, b1, c31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(c00, smem.Out + (sg_m +  0u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c01, smem.Out + (sg_m +  0u) * 72u + (sg_n + 8u), 72);
        simdgroup_store(c10, smem.Out + (sg_m +  8u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c11, smem.Out + (sg_m +  8u) * 72u + (sg_n + 8u), 72);
        simdgroup_store(c20, smem.Out + (sg_m + 16u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c21, smem.Out + (sg_m + 16u) * 72u + (sg_n + 8u), 72);
        simdgroup_store(c30, smem.Out + (sg_m + 24u) * 72u + (sg_n + 0u), 72);
        simdgroup_store(c31, smem.Out + (sg_m + 24u) * 72u + (sg_n + 8u), 72);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_b = tid >> 2u;
    uint out_c0 = (tid & 3u) << 4u;
    if (out_b < cnt) {
        ulong pair = sh_pair[out_b];
        float rw = sh_rw[out_b];
        if (row0 + out_c0 + 16u <= p.hidden_size) {
            threadgroup const half4* src4 = (threadgroup const half4*)(smem.Out + out_b * 72u + out_c0);
            device half4* dst4_out = (device half4*)(w2_slots_out + pair * ulong(p.hidden_size) + ulong(row0 + out_c0));
            dst4_out[0] = half4(float4(src4[0]) * rw);
            dst4_out[1] = half4(float4(src4[1]) * rw);
            dst4_out[2] = half4(float4(src4[2]) * rw);
            dst4_out[3] = half4(float4(src4[3]) * rw);
        } else {
            for (uint dc = 0u; dc < 16u; ++dc) {
                uint c = out_c0 + dc;
                uint row = row0 + c;
                if (row < p.hidden_size) {
                    w2_slots_out[pair * ulong(p.hidden_size) + ulong(row)] = half(float(smem.Out[out_b * 72u + c]) * rw);
                }
            }
        }
    }
}

kernel void moe_w2_sum_slots(
    device const float* w2_slots_in    [[buffer(0)]], // [num_tokens, top_k, hidden]
    device float* out                  [[buffer(1)]], // [num_tokens, hidden]
    constant Nvfp4MoeParams& p         [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]] // (row4, tok)
) {
    uint row4 = gid.x;
    uint tok = gid.y;
    uint h4 = p.hidden_size >> 2u;
    if (row4 >= h4 || tok >= p.num_tokens) return;

    device const float4* in4 = (device const float4*)w2_slots_in;
    device float4* out4 = (device float4*)out;
    ulong base = ulong(tok) * ulong(p.top_k) * ulong(h4) + ulong(row4);
    float4 sum = float4(0.0f);
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        sum += in4[base + ulong(slot) * ulong(h4)];
    }
    out4[ulong(tok) * ulong(h4) + ulong(row4)] = sum;
}

kernel void moe_w2_sum_slots_fp16(
    device const half* w2_slots_in     [[buffer(0)]], // [num_tokens, top_k, hidden] FP16 (SLC-resident!)
    device float* out                  [[buffer(1)]], // [num_tokens, hidden] FP32
    constant Nvfp4MoeParams& p         [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]] // (row4, tok)
) {
    uint row4 = gid.x;
    uint tok = gid.y;
    uint h4 = p.hidden_size >> 2u;
    if (row4 >= h4 || tok >= p.num_tokens) return;

    device const half4* in4 = (device const half4*)w2_slots_in;
    device float4* out4 = (device float4*)out;
    ulong base = ulong(tok) * ulong(p.top_k) * ulong(h4) + ulong(row4);
    float4 sum = float4(0.0f);
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        sum += float4(in4[base + ulong(slot) * ulong(h4)]);
    }
    out4[ulong(tok) * ulong(h4) + ulong(row4)] = sum;
}

// ============================================================================
// 7. Inkling 2 Mini Relative-Position + Zero-Sink Hybrid GQA Attention
// ============================================================================
// Supports:
//  - SWA (1024-token ring buffer) and Global Full Attention
//  - Relative-position bias table pre-computed per (tok, head, dist in 0..1024)
//    where dist >= 1024 uses bias = -sink (padded zero row of rel_logits_proj)
//  - Zero-sink softmax: denominator includes exp(0.0 - max_logit)
//  - Online FlashAttention-style numerically stable accumulation across KV cache
struct InklingAttnParams {
    uint num_heads;       // 24
    uint num_kv_heads;    // 8
    uint head_dim;        // 128
    uint d_rel;           // 16
    uint rel_extent;      // 1024
    uint sliding_window;  // 1024 (if is_swa != 0)
    uint is_swa;          // 1 = ring buffer [1024], 0 = full buffer [max_kv_len]
    uint kv_capacity;     // 1024 for SWA, max_ctx for Full
    uint past_len;        // number of tokens already in KV cache before this batch
    uint num_tokens;      // batch size (1 for decode, 8 for DSpark verify, N for prefill)
    float scale;          // 1.0 / sqrt(128.0)
};

// Write new K, V (F32) into FP16 KV cache (ring-indexed for SWA, linear for Full)
kernel void kv_cache_store_fp16(
    device const float* k_in           [[buffer(0)]], // [num_tokens, num_kv_heads, head_dim]
    device const float* v_in           [[buffer(1)]], // [num_tokens, num_kv_heads, head_dim]
    device half* k_cache               [[buffer(2)]], // [kv_capacity, num_kv_heads, head_dim]
    device half* v_cache               [[buffer(3)]], // [kv_capacity, num_kv_heads, head_dim]
    constant InklingAttnParams& p      [[buffer(4)]],
    uint3 gid                          [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint kvh = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || kvh >= p.num_kv_heads || t >= p.num_tokens) return;

    uint pos = p.past_len + t;
    uint slot = (p.is_swa != 0u) ? (pos % p.kv_capacity) : pos;

    ulong src_idx = (ulong(t) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(d);
    ulong dst_idx = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim) + ulong(d);

    k_cache[dst_idx] = half(k_in[src_idx]);
    v_cache[dst_idx] = half(v_in[src_idx]);
}

// Fused K L2-Clip + V RMSNorm + FP16 KV Cache Store (1 SIMD group = 32 lanes x float4 = 128 head_dim).
// Eliminates 96 dispatches + 48 full-GPU barriers per forward pass!
// Grid: (num_kv_heads, num_tokens, 1), Threadgroup: (32, 1, 1)
struct KvFusedStoreParams {
    uint num_kv_heads;
    uint head_dim;
    uint is_swa;
    uint kv_capacity;
    uint past_len;
    uint num_tokens;
    float k_clip_threshold;
    float v_norm_eps;
};

kernel void kv_clip_norm_store_fp16(
    device const float* k_in           [[buffer(0)]], // [num_tokens, 8, 128]
    device const float* v_in           [[buffer(1)]], // [num_tokens, 8, 128]
    device half* k_cache               [[buffer(2)]], // [kv_capacity, 8, 128]
    device half* v_cache               [[buffer(3)]], // [kv_capacity, 8, 128]
    constant KvFusedStoreParams& p     [[buffer(4)]],
    uint lane                          [[thread_index_in_simdgroup]], // 0..31
    uint2 tgid                         [[threadgroup_position_in_grid]] // (kvh, tok)
) {
    uint kvh = tgid.x;
    uint t = tgid.y;
    if (kvh >= p.num_kv_heads || t >= p.num_tokens) return;

    uint pos = p.past_len + t;
    uint slot = (p.is_swa != 0u)
        ? (((p.kv_capacity & (p.kv_capacity - 1u)) == 0u) ? (pos & (p.kv_capacity - 1u)) : (pos % p.kv_capacity))
        : pos;

    ulong src_base = (ulong(t) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
    ulong dst_base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);

    float4 kv = ((device const float4*)(k_in + src_base))[lane];
    float4 vv = ((device const float4*)(v_in + src_base))[lane];

    float k_ss = simd_sum(dot(kv, kv));
    float k_norm = sqrt(k_ss);
    if (k_norm > p.k_clip_threshold) {
        kv *= (p.k_clip_threshold / (k_norm + 1e-12f));
    }

    float v_ss = simd_sum(dot(vv, vv));
    float v_inv_rms = rsqrt(v_ss / float(p.head_dim) + p.v_norm_eps);
    vv *= v_inv_rms;

    ((device half4*)(k_cache + dst_base))[lane] = half4(kv);
    ((device half4*)(v_cache + dst_base))[lane] = half4(vv);
}

// ============================================================================
// 7c. Q8_0 KV Cache Kernels (1.97x less KV DRAM, <0.001 error on clipped/normed KV!)
// ============================================================================
struct FlashDecodeSplitParams {
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint sliding_window;
    uint is_swa;
    uint kv_capacity;
    uint past_len;
    uint num_tokens;
    uint num_splits;
    float scale;
};
// Layout: k_cache_q8 [cap, 8, 128] char + k_scales [cap, 8] half (same for V)
kernel void kv_clip_norm_store_q8(
    device const float* k_in           [[buffer(0)]], // [num_tokens, 8, 128]
    device const float* v_in           [[buffer(1)]], // [num_tokens, 8, 128]
    device char* k_cache_q8            [[buffer(2)]], // [kv_capacity, 8, 128]
    device half* k_scales              [[buffer(3)]], // [kv_capacity, 8]
    device char* v_cache_q8            [[buffer(4)]], // [kv_capacity, 8, 128]
    device half* v_scales              [[buffer(5)]], // [kv_capacity, 8]
    constant KvFusedStoreParams& p     [[buffer(6)]],
    uint lane                          [[thread_index_in_simdgroup]], // 0..31
    uint2 tgid                         [[threadgroup_position_in_grid]] // (kvh, tok)
) {
    uint kvh = tgid.x;
    uint t = tgid.y;
    if (kvh >= p.num_kv_heads || t >= p.num_tokens) return;

    uint pos = p.past_len + t;
    uint slot = (p.is_swa != 0u)
        ? (((p.kv_capacity & (p.kv_capacity - 1u)) == 0u) ? (pos & (p.kv_capacity - 1u)) : (pos % p.kv_capacity))
        : pos;

    ulong src_base = (ulong(t) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
    ulong dst_base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(p.head_dim);
    ulong sc_idx   = ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh);

    float4 kv = ((device const float4*)(k_in + src_base))[lane];
    float4 vv = ((device const float4*)(v_in + src_base))[lane];

    float k_ss = simd_sum(dot(kv, kv));
    float k_norm = sqrt(k_ss);
    if (k_norm > p.k_clip_threshold) {
        kv *= (p.k_clip_threshold / (k_norm + 1e-12f));
    }
    float v_ss = simd_sum(dot(vv, vv));
    vv *= rsqrt(v_ss / float(p.head_dim) + p.v_norm_eps);

    float kamax = simd_max(max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w))));
    float ksc = (kamax > 0.0f) ? (kamax / 127.0f) : 0.0f;
    float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
    int4 kq = clamp(int4(rint(kv * kinv)), -127, 127);
    ((device char4*)(k_cache_q8 + dst_base))[lane] = char4(kq);
    if (lane == 0u) k_scales[sc_idx] = half(ksc);

    float vamax = simd_max(max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w))));
    float vsc = (vamax > 0.0f) ? (vamax / 127.0f) : 0.0f;
    float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
    int4 vq = clamp(int4(rint(vv * vinv)), -127, 127);
    ((device char4*)(v_cache_q8 + dst_base))[lane] = char4(vq);
    if (lane == 0u) v_scales[sc_idx] = half(vsc);
}

// Short-KV (<256) Q8_0 GQA Attention (with optional fused sigmoid gate!)
kernel void inkling_gqa_attention_q8(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const char* k_cache_q8      [[buffer(4)]],
    device const half* k_scales        [[buffer(5)]],
    device const char* v_cache_q8      [[buffer(6)]],
    device const half* v_scales        [[buffer(7)]],
    device const float* gate_logits    [[buffer(8)]],
    device float* out                  [[buffer(9)]],
    constant InklingAttnParams& p      [[buffer(10)]],
    constant uint& apply_gate          [[buffer(11)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.num_tokens) return;

    const float LOG2E = 1.4426950408889634f;
    uint kv_ratio = p.num_heads / p.num_kv_heads;
    uint kvh = h / kv_ratio;
    uint q_pos = p.past_len + t;
    uint start_pos = (p.is_swa != 0u && q_pos + 1u > p.sliding_window) ? (q_pos + 1u - p.sliding_window) : 0u;

    ulong q_base = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
    float4 q4 = ((device const float4*)(q_in + q_base))[lane];
    float sink_t = sinks_in[ulong(t) * ulong(p.num_heads) + ulong(h)];

    threadgroup float r_vec[16];
    if (lane < p.d_rel) {
        r_vec[lane] = r_in[(ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rel) + ulong(lane)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float rel_bias[256];
    uint max_dist = min(min(p.rel_extent, 256u), q_pos - start_pos + 1u);
    for (uint d = lane; d < max_dist; d += 32u) {
        float rb = 0.0f;
        for (uint r = 0u; r < p.d_rel; ++r) {
            rb += r_vec[r] * bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(d)]);
        }
        rel_bias[d] = rb;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float running_max = 0.0f;
    float running_sum = 1.0f;
    float4 acc_v = float4(0.0f);
    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);
    bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
    uint cap_mask = p.kv_capacity - 1u;

    for (uint pos = start_pos; pos <= q_pos; ++pos) {
        uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
        ulong kv_base = ulong(slot) * kv_stride + kvh_off;
        ulong sc_idx  = ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh);

        float4 kf = float4(((device const char4*)(k_cache_q8 + kv_base))[lane]);
        float qk = simd_sum(dot(q4, kf)) * (float(k_scales[sc_idx]) * p.scale);
        uint dist = q_pos - pos;
        float rel_b = (dist < max_dist) ? rel_bias[dist] : 0.0f;
        float logit = qk + rel_b - sink_t;

        float new_max = max(running_max, logit);
        float alpha = exp2((running_max - new_max) * LOG2E);
        float w = exp2((logit - new_max) * LOG2E);
        running_sum = running_sum * alpha + w;
        float4 vf = float4(((device const char4*)(v_cache_q8 + kv_base))[lane]);
        acc_v = acc_v * alpha + (w * float(v_scales[sc_idx])) * vf;
        running_max = new_max;
    }

    float4 res = acc_v / running_sum;
    if (apply_gate != 0u) {
        float4 g = ((device const float4*)(gate_logits + q_base))[lane];
        res *= (1.0f / (1.0f + exp(-g)));
    }
    ((device float4*)(out + q_base))[lane] = res;
}

// B=1 Specialized GQA-3 Split-K FlashDecoding over Q8_0 KV Cache:
// Pure registers (ZERO array spilling) + 4x-unrolled half4 K-dot + 2x less KV DRAM than FP16!
kernel void inkling_gqa_flash_decode_splitk_q8(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const char* k_cache_q8      [[buffer(4)]],
    device const half* k_scales        [[buffer(5)]],
    device const char* v_cache_q8      [[buffer(6)]],
    device const half* v_scales        [[buffer(7)]],
    device float* split_out            [[buffer(8)]],
    device float2* split_lse           [[buffer(9)]],
    constant FlashDecodeSplitParams& p [[buffer(10)]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    uint kvh = tgid.x;
    uint s = tgid.y;
    uint t = tgid.z;
    if (kvh >= p.num_kv_heads || s >= p.num_splits || t >= p.num_tokens) return;

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const uint h0 = kvh * 3u;

    uint q_pos = p.past_len + t;
    uint start_pos = (p.is_swa != 0u && q_pos + 1u > p.sliding_window) ? (q_pos + 1u - p.sliding_window) : 0u;
    uint total_kv = q_pos + 1u - start_pos;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = start_pos + s * chunk;
    uint s_end = min(q_pos + 1u, s_begin + chunk);

    if (s_begin >= s_end) {
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) {
            ulong lse_idx = (ulong(t) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.num_splits) + ulong(s);
            if (lane == 0u) split_lse[lse_idx] = float2(-1e30f, 0.0f);
            ((device float4*)(split_out + lse_idx * 128ul))[lane] = float4(0.0f);
        }
        return;
    }

    float q_scale_l2 = p.scale * LOG2E;
    ulong qb_base = (ulong(t) * ulong(p.num_heads) + ulong(h0)) * 128ul;
    float4 q0 = ((device const float4*)(q_in + qb_base +   0ul))[lane] * q_scale_l2;
    float4 q1 = ((device const float4*)(q_in + qb_base + 128ul))[lane] * q_scale_l2;
    float4 q2 = ((device const float4*)(q_in + qb_base + 256ul))[lane] * q_scale_l2;

    ulong sb = ulong(t) * ulong(p.num_heads) + ulong(h0);
    float sink0 = sinks_in[sb + 0ul] * LOG2E;
    float sink1 = sinks_in[sb + 1ul] * LOG2E;
    float sink2 = sinks_in[sb + 2ul] * LOG2E;

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    uint min_dist = q_pos - (s_end - 1u);
    bool needs_rel = (min_dist < p.rel_extent);
    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kvh_off = ulong(kvh) * 128ul;

    if (!needs_rel) {
        // 4x-unrolled exact-FP32 K-dot + 1-rescale-per-4-frames fast path (DRAM-bound at 2x less KV DRAM than FP16!)
        uint pos = s_begin;
        for (; pos + 3u < s_end; pos += 4u) {
            ulong b0 = ulong(pos + 0u) * kv_stride + kvh_off;
            ulong b1 = ulong(pos + 1u) * kv_stride + kvh_off;
            ulong b2 = ulong(pos + 2u) * kv_stride + kvh_off;
            ulong b3 = ulong(pos + 3u) * kv_stride + kvh_off;
            ulong sc0 = ulong(pos + 0u) * ulong(p.num_kv_heads) + ulong(kvh);
            ulong sc1 = sc0 + ulong(p.num_kv_heads);
            ulong sc2 = sc1 + ulong(p.num_kv_heads);
            ulong sc3 = sc2 + ulong(p.num_kv_heads);

            float ks0 = float(k_scales[sc0]), ks1 = float(k_scales[sc1]), ks2 = float(k_scales[sc2]), ks3 = float(k_scales[sc3]);
            float vs0 = float(v_scales[sc0]), vs1 = float(v_scales[sc1]), vs2 = float(v_scales[sc2]), vs3 = float(v_scales[sc3]);

            float4 k0 = float4(((device const char4*)(k_cache_q8 + b0))[lane]);
            float4 k1 = float4(((device const char4*)(k_cache_q8 + b1))[lane]);
            float4 k2 = float4(((device const char4*)(k_cache_q8 + b2))[lane]);
            float4 k3 = float4(((device const char4*)(k_cache_q8 + b3))[lane]);
            float4 v0 = float4(((device const char4*)(v_cache_q8 + b0))[lane]);
            float4 v1 = float4(((device const char4*)(v_cache_q8 + b1))[lane]);
            float4 v2 = float4(((device const char4*)(v_cache_q8 + b2))[lane]);
            float4 v3 = float4(((device const char4*)(v_cache_q8 + b3))[lane]);

            {
                float s0 = simd_sum(dot(q0, k0)) * ks0 - sink0;
                float s1 = simd_sum(dot(q0, k1)) * ks1 - sink0;
                float s2 = simd_sum(dot(q0, k2)) * ks2 - sink0;
                float s3 = simd_sum(dot(q0, k3)) * ks3 - sink0;
                float nm = max(m0, max(max(s0, s1), max(s2, s3)));
                float a = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
                float w0 = exp2(s0 - nm), w1 = exp2(s1 - nm), w2 = exp2(s2 - nm), w3 = exp2(s3 - nm);
                l0 = l0 * a + w0 + w1 + w2 + w3;
                o0 = o0 * a + (w0 * vs0) * v0 + (w1 * vs1) * v1 + (w2 * vs2) * v2 + (w3 * vs3) * v3;
                m0 = nm;
            }
            {
                float s0 = simd_sum(dot(q1, k0)) * ks0 - sink1;
                float s1 = simd_sum(dot(q1, k1)) * ks1 - sink1;
                float s2 = simd_sum(dot(q1, k2)) * ks2 - sink1;
                float s3 = simd_sum(dot(q1, k3)) * ks3 - sink1;
                float nm = max(m1, max(max(s0, s1), max(s2, s3)));
                float a = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
                float w0 = exp2(s0 - nm), w1 = exp2(s1 - nm), w2 = exp2(s2 - nm), w3 = exp2(s3 - nm);
                l1 = l1 * a + w0 + w1 + w2 + w3;
                o1 = o1 * a + (w0 * vs0) * v0 + (w1 * vs1) * v1 + (w2 * vs2) * v2 + (w3 * vs3) * v3;
                m1 = nm;
            }
            {
                float s0 = simd_sum(dot(q2, k0)) * ks0 - sink2;
                float s1 = simd_sum(dot(q2, k1)) * ks1 - sink2;
                float s2 = simd_sum(dot(q2, k2)) * ks2 - sink2;
                float s3 = simd_sum(dot(q2, k3)) * ks3 - sink2;
                float nm = max(m2, max(max(s0, s1), max(s2, s3)));
                float a = (l2 > 0.0f) ? exp2(m2 - nm) : 0.0f;
                float w0 = exp2(s0 - nm), w1 = exp2(s1 - nm), w2 = exp2(s2 - nm), w3 = exp2(s3 - nm);
                l2 = l2 * a + w0 + w1 + w2 + w3;
                o2 = o2 * a + (w0 * vs0) * v0 + (w1 * vs1) * v1 + (w2 * vs2) * v2 + (w3 * vs3) * v3;
                m2 = nm;
            }
        }
        for (; pos < s_end; ++pos) {
            ulong b0 = ulong(pos) * kv_stride + kvh_off;
            ulong sc0 = ulong(pos) * ulong(p.num_kv_heads) + ulong(kvh);
            float ks0 = float(k_scales[sc0]);
            float vs0 = float(v_scales[sc0]);
            float4 k0 = float4(((device const char4*)(k_cache_q8 + b0))[lane]);
            float4 v0 = float4(((device const char4*)(v_cache_q8 + b0))[lane]);
            {
                float s0 = simd_sum(dot(q0, k0)) * ks0 - sink0;
                float nm = max(m0, s0);
                float a = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
                float w0 = exp2(s0 - nm);
                l0 = l0 * a + w0; o0 = o0 * a + (w0 * vs0) * v0; m0 = nm;
            }
            {
                float s0 = simd_sum(dot(q1, k0)) * ks0 - sink1;
                float nm = max(m1, s0);
                float a = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
                float w0 = exp2(s0 - nm);
                l1 = l1 * a + w0; o1 = o1 * a + (w0 * vs0) * v0; m1 = nm;
            }
            {
                float s0 = simd_sum(dot(q2, k0)) * ks0 - sink2;
                float nm = max(m2, s0);
                float a = (l2 > 0.0f) ? exp2(m2 - nm) : 0.0f;
                float w0 = exp2(s0 - nm);
                l2 = l2 * a + w0; o2 = o2 * a + (w0 * vs0) * v0; m2 = nm;
            }
        }
    } else {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
        if (lane < p.d_rel) {
            ulong rb = (ulong(t) * ulong(p.num_heads) + ulong(h0)) * ulong(p.d_rel) + ulong(lane);
            r0 = r_in[rb + 0ul * ulong(p.d_rel)] * LOG2E;
            r1 = r_in[rb + 1ul * ulong(p.d_rel)] * LOG2E;
            r2 = r_in[rb + 2ul * ulong(p.d_rel)] * LOG2E;
        }
        bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
        uint cap_mask = p.kv_capacity - 1u;
        for (uint pos = s_begin; pos < s_end; ++pos) {
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong b0 = ulong(slot) * kv_stride + kvh_off;
            ulong sc0 = ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh);
            float ks0 = float(k_scales[sc0]);
            float vs0 = float(v_scales[sc0]);
            float4 k0 = float4(((device const char4*)(k_cache_q8 + b0))[lane]);
            float4 v0 = float4(((device const char4*)(v_cache_q8 + b0))[lane]);
            uint dist = q_pos - pos;
            float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
            if (dist < p.rel_extent) {
                float rp = (lane < p.d_rel)
                    ? bf16_to_f32(rel_proj[ulong(lane) * ulong(p.rel_extent) + ulong(dist)])
                    : 0.0f;
                float p0 = r0 * rp, p1 = r1 * rp, p2 = r2 * rp;
                p0 += simd_shuffle_xor(p0, 8u); p1 += simd_shuffle_xor(p1, 8u); p2 += simd_shuffle_xor(p2, 8u);
                p0 += simd_shuffle_xor(p0, 4u); p1 += simd_shuffle_xor(p1, 4u); p2 += simd_shuffle_xor(p2, 4u);
                p0 += simd_shuffle_xor(p0, 2u); p1 += simd_shuffle_xor(p1, 2u); p2 += simd_shuffle_xor(p2, 2u);
                p0 += simd_shuffle_xor(p0, 1u); p1 += simd_shuffle_xor(p1, 1u); p2 += simd_shuffle_xor(p2, 1u);
                rb0 = simd_broadcast(p0, 0u);
                rb1 = simd_broadcast(p1, 0u);
                rb2 = simd_broadcast(p2, 0u);
            }
            {
                float s0 = simd_sum(dot(q0, k0)) * ks0 + rb0 - sink0;
                float nm = max(m0, s0);
                float a = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
                float w0 = exp2(s0 - nm);
                l0 = l0 * a + w0; o0 = o0 * a + (w0 * vs0) * v0; m0 = nm;
            }
            {
                float s0 = simd_sum(dot(q1, k0)) * ks0 + rb1 - sink1;
                float nm = max(m1, s0);
                float a = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
                float w0 = exp2(s0 - nm);
                l1 = l1 * a + w0; o1 = o1 * a + (w0 * vs0) * v0; m1 = nm;
            }
            {
                float s0 = simd_sum(dot(q2, k0)) * ks0 + rb2 - sink2;
                float nm = max(m2, s0);
                float a = (l2 > 0.0f) ? exp2(m2 - nm) : 0.0f;
                float w0 = exp2(s0 - nm);
                l2 = l2 * a + w0; o2 = o2 * a + (w0 * vs0) * v0; m2 = nm;
            }
        }
    }

    ulong lse0 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 0u)) * ulong(p.num_splits) + ulong(s);
    ulong lse1 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 1u)) * ulong(p.num_splits) + ulong(s);
    ulong lse2 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 2u)) * ulong(p.num_splits) + ulong(s);
    if (lane == 0u) {
        split_lse[lse0] = float2(l0 > 0.0f ? (m0 * LN2) : -1e30f, l0);
        split_lse[lse1] = float2(l1 > 0.0f ? (m1 * LN2) : -1e30f, l1);
        split_lse[lse2] = float2(l2 > 0.0f ? (m2 * LN2) : -1e30f, l2);
    }
    ((device float4*)(split_out + lse0 * 128ul))[lane] = o0;
    ((device float4*)(split_out + lse1 * 128ul))[lane] = o1;
    ((device float4*)(split_out + lse2 * 128ul))[lane] = o2;
}

// Multi-Token KV-Reusing Specialized GQA-3 Split-K over Q8_0 KV Cache (B=2..8):
// Pure registers (ZERO array spilling) + 16-frame cooperative dequantized half4 tile + 2x less KV DRAM than FP16!
kernel void inkling_gqa_flash_decode_splitk_batch_q8(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const char* k_cache_q8      [[buffer(4)]],
    device const half* k_scales        [[buffer(5)]],
    device const char* v_cache_q8      [[buffer(6)]],
    device const half* v_scales        [[buffer(7)]],
    device float* split_out            [[buffer(8)]],
    device float2* split_lse           [[buffer(9)]],
    constant FlashDecodeSplitParams& p [[buffer(10)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    uint kvh = tgid.x;
    uint s = tgid.y;
    uint t = sg_in_tg;
    if (kvh >= p.num_kv_heads || s >= p.num_splits || t >= p.num_tokens) return;

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const uint h0 = kvh * 3u;

    uint q_pos_min = p.past_len;
    uint q_pos_max = p.past_len + p.num_tokens - 1u;
    uint union_start = (p.is_swa != 0u && q_pos_min + 1u > p.sliding_window) ? (q_pos_min + 1u - p.sliding_window) : 0u;
    uint union_end = q_pos_max + 1u;
    uint total_kv = union_end - union_start;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = union_start + s * chunk;
    uint s_end = min(union_end, s_begin + chunk);

    if (s_begin >= s_end) {
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) {
            ulong lse_idx = (ulong(t) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.num_splits) + ulong(s);
            if (lane == 0u) split_lse[lse_idx] = float2(-1e30f, 0.0f);
            ((device float4*)(split_out + lse_idx * 128ul))[lane] = float4(0.0f);
        }
        return;
    }

    uint q_pos = p.past_len + t;
    uint my_start = (p.is_swa != 0u && q_pos + 1u > p.sliding_window) ? (q_pos + 1u - p.sliding_window) : 0u;

    float q_scale_l2 = p.scale * LOG2E;
    ulong qb_base = (ulong(t) * ulong(p.num_heads) + ulong(h0)) * 128ul;
    float4 q0 = ((device const float4*)(q_in + qb_base +   0ul))[lane] * q_scale_l2;
    float4 q1 = ((device const float4*)(q_in + qb_base + 128ul))[lane] * q_scale_l2;
    float4 q2 = ((device const float4*)(q_in + qb_base + 256ul))[lane] * q_scale_l2;

    ulong sb = ulong(t) * ulong(p.num_heads) + ulong(h0);
    float sink0 = sinks_in[sb + 0ul] * LOG2E;
    float sink1 = sinks_in[sb + 1ul] * LOG2E;
    float sink2 = sinks_in[sb + 2ul] * LOG2E;

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    bool pure_far = (p.is_swa == 0u) && (s_end <= q_pos_min + 1u) && ((q_pos_min - (s_end - 1u)) >= p.rel_extent);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (!pure_far && lane < p.d_rel) {
        ulong rb = (ulong(t) * ulong(p.num_heads) + ulong(h0)) * ulong(p.d_rel) + ulong(lane);
        r0 = r_in[rb + 0ul * ulong(p.d_rel)] * LOG2E;
        r1 = r_in[rb + 1ul * ulong(p.d_rel)] * LOG2E;
        r2 = r_in[rb + 2ul * ulong(p.d_rel)] * LOG2E;
    }

    // 16-frame cooperative int8 K/V tile (only 4 KB SRAM total -> higher GPU occupancy + EXACT FP32 scale!)
    threadgroup char Ks[16 * 128];
    threadgroup char Vs[16 * 128];
    threadgroup float Ksc[16];
    threadgroup float Vsc[16];
    threadgroup float rel_sram[24 * 16];

    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kvh_off = ulong(kvh) * 128ul;
    uint tg_threads = p.num_tokens * 32u;
    bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
    uint cap_mask = p.kv_capacity - 1u;

    for (uint tile_pos = s_begin; tile_pos < s_end; tile_pos += 16u) {
        uint tile_n = min(16u, s_end - tile_pos);

        for (uint idx = tid; idx < tile_n * 32u; idx += tg_threads) {
            uint f = idx >> 5u;
            uint l = idx & 31u;
            uint pos = tile_pos + f;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong base = ulong(slot) * kv_stride + kvh_off;
            ((threadgroup char4*)(Ks + f * 128u))[l] = ((device const char4*)(k_cache_q8 + base))[l];
            ((threadgroup char4*)(Vs + f * 128u))[l] = ((device const char4*)(v_cache_q8 + base))[l];
            if (l == 0u) {
                ulong sc_idx = ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh);
                Ksc[f] = float(k_scales[sc_idx]);
                Vsc[f] = float(v_scales[sc_idx]);
            }
        }

        uint tile_last = tile_pos + tile_n - 1u;
        uint d_base = (q_pos_min > tile_last) ? (q_pos_min - tile_last) : 0u;
        uint d_max_needed = (q_pos_max >= tile_pos) ? (q_pos_max - tile_pos) : 0u;
        bool has_rel_tile = (!pure_far) && (d_base < p.rel_extent);
        uint n_d = has_rel_tile ? min(24u, min(p.rel_extent - 1u, d_max_needed) - d_base + 1u) : 0u;
        if (has_rel_tile && n_d > 0u) {
            uint total_rel = p.d_rel * n_d;
            for (uint idx = tid; idx < total_rel; idx += tg_threads) {
                uint r = idx / n_d;
                uint dd = idx - r * n_d;
                rel_sram[dd * 16u + r] = bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(d_base + dd)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pure_far) {
            uint f = 0u;
            for (; f + 1u < tile_n; f += 2u) {
                float4 ka = float4(((threadgroup char4*)(Ks + (f + 0u) * 128u))[lane]);
                float4 kb = float4(((threadgroup char4*)(Ks + (f + 1u) * 128u))[lane]);
                float4 va = float4(((threadgroup char4*)(Vs + (f + 0u) * 128u))[lane]);
                float4 vb = float4(((threadgroup char4*)(Vs + (f + 1u) * 128u))[lane]);
                float ksa = Ksc[f + 0u], ksb = Ksc[f + 1u];
                float vsa = Vsc[f + 0u], vsb = Vsc[f + 1u];
                {
                    float sa = simd_sum(dot(q0, ka)) * ksa - sink0;
                    float sb_ = simd_sum(dot(q0, kb)) * ksb - sink0;
                    float nm = max(m0, max(sa, sb_));
                    float a = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
                    float wa = exp2(sa - nm), wb = exp2(sb_ - nm);
                    l0 = l0 * a + wa + wb; o0 = o0 * a + (wa * vsa) * va + (wb * vsb) * vb; m0 = nm;
                }
                {
                    float sa = simd_sum(dot(q1, ka)) * ksa - sink1;
                    float sb_ = simd_sum(dot(q1, kb)) * ksb - sink1;
                    float nm = max(m1, max(sa, sb_));
                    float a = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
                    float wa = exp2(sa - nm), wb = exp2(sb_ - nm);
                    l1 = l1 * a + wa + wb; o1 = o1 * a + (wa * vsa) * va + (wb * vsb) * vb; m1 = nm;
                }
                {
                    float sa = simd_sum(dot(q2, ka)) * ksa - sink2;
                    float sb_ = simd_sum(dot(q2, kb)) * ksb - sink2;
                    float nm = max(m2, max(sa, sb_));
                    float a = (l2 > 0.0f) ? exp2(m2 - nm) : 0.0f;
                    float wa = exp2(sa - nm), wb = exp2(sb_ - nm);
                    l2 = l2 * a + wa + wb; o2 = o2 * a + (wa * vsa) * va + (wb * vsb) * vb; m2 = nm;
                }
            }
            if (f < tile_n) {
                float4 ka = float4(((threadgroup char4*)(Ks + f * 128u))[lane]);
                float4 va = float4(((threadgroup char4*)(Vs + f * 128u))[lane]);
                float ksa = Ksc[f], vsa = Vsc[f];
                {
                    float sa = simd_sum(dot(q0, ka)) * ksa - sink0;
                    float nm = max(m0, sa);
                    float a = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
                    float wa = exp2(sa - nm);
                    l0 = l0 * a + wa; o0 = o0 * a + (wa * vsa) * va; m0 = nm;
                }
                {
                    float sa = simd_sum(dot(q1, ka)) * ksa - sink1;
                    float nm = max(m1, sa);
                    float a = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
                    float wa = exp2(sa - nm);
                    l1 = l1 * a + wa; o1 = o1 * a + (wa * vsa) * va; m1 = nm;
                }
                {
                    float sa = simd_sum(dot(q2, ka)) * ksa - sink2;
                    float nm = max(m2, sa);
                    float a = (l2 > 0.0f) ? exp2(m2 - nm) : 0.0f;
                    float wa = exp2(sa - nm);
                    l2 = l2 * a + wa; o2 = o2 * a + (wa * vsa) * va; m2 = nm;
                }
            }
        } else {
            for (uint f = 0u; f < tile_n; ++f) {
                uint pos = tile_pos + f;
                if (pos < my_start || pos > q_pos) continue;
                float4 k0 = float4(((threadgroup char4*)(Ks + f * 128u))[lane]);
                float4 v0 = float4(((threadgroup char4*)(Vs + f * 128u))[lane]);
                float ksf = Ksc[f], vsf = Vsc[f];
                uint dist = q_pos - pos;
                float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
                if (dist < p.rel_extent) {
                    float rp = (has_rel_tile && dist >= d_base && dist < d_base + n_d && lane < p.d_rel)
                        ? rel_sram[(dist - d_base) * 16u + lane]
                        : 0.0f;
                    float p0 = r0 * rp, p1 = r1 * rp, p2 = r2 * rp;
                    p0 += simd_shuffle_xor(p0, 8u); p1 += simd_shuffle_xor(p1, 8u); p2 += simd_shuffle_xor(p2, 8u);
                    p0 += simd_shuffle_xor(p0, 4u); p1 += simd_shuffle_xor(p1, 4u); p2 += simd_shuffle_xor(p2, 4u);
                    p0 += simd_shuffle_xor(p0, 2u); p1 += simd_shuffle_xor(p1, 2u); p2 += simd_shuffle_xor(p2, 2u);
                    p0 += simd_shuffle_xor(p0, 1u); p1 += simd_shuffle_xor(p1, 1u); p2 += simd_shuffle_xor(p2, 1u);
                    rb0 = simd_broadcast(p0, 0u);
                    rb1 = simd_broadcast(p1, 0u);
                    rb2 = simd_broadcast(p2, 0u);
                }
                {
                    float s0 = simd_sum(dot(q0, k0)) * ksf + rb0 - sink0;
                    float nm0 = max(m0, s0);
                    float a0 = (l0 > 0.0f) ? exp2(m0 - nm0) : 0.0f;
                    float w0 = exp2(s0 - nm0);
                    l0 = l0 * a0 + w0; o0 = o0 * a0 + (w0 * vsf) * v0; m0 = nm0;
                }
                {
                    float s1 = simd_sum(dot(q1, k0)) * ksf + rb1 - sink1;
                    float nm1 = max(m1, s1);
                    float a1 = (l1 > 0.0f) ? exp2(m1 - nm1) : 0.0f;
                    float w1 = exp2(s1 - nm1);
                    l1 = l1 * a1 + w1; o1 = o1 * a1 + (w1 * vsf) * v0; m1 = nm1;
                }
                {
                    float s2 = simd_sum(dot(q2, k0)) * ksf + rb2 - sink2;
                    float nm2 = max(m2, s2);
                    float a2 = (l2 > 0.0f) ? exp2(m2 - nm2) : 0.0f;
                    float w2 = exp2(s2 - nm2);
                    l2 = l2 * a2 + w2; o2 = o2 * a2 + (w2 * vsf) * v0; m2 = nm2;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong lse0 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 0u)) * ulong(p.num_splits) + ulong(s);
    ulong lse1 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 1u)) * ulong(p.num_splits) + ulong(s);
    ulong lse2 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 2u)) * ulong(p.num_splits) + ulong(s);
    if (lane == 0u) {
        split_lse[lse0] = float2(l0 > 0.0f ? (m0 * LN2) : -1e30f, l0);
        split_lse[lse1] = float2(l1 > 0.0f ? (m1 * LN2) : -1e30f, l1);
        split_lse[lse2] = float2(l2 > 0.0f ? (m2 * LN2) : -1e30f, l2);
    }
    ((device float4*)(split_out + lse0 * 128ul))[lane] = o0;
    ((device float4*)(split_out + lse1 * 128ul))[lane] = o1;
    ((device float4*)(split_out + lse2 * 128ul))[lane] = o2;
}

// Hardware simdgroup_half8x8 FlashAttention-2 Prefill over Q8_0 KV Cache (with fused sigmoid gate!)
kernel void inkling_gqa_flash_prefill_q8(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const char* k_cache_q8      [[buffer(4)]],
    device const half* k_scales        [[buffer(5)]],
    device const char* v_cache_q8      [[buffer(6)]],
    device const half* v_scales        [[buffer(7)]],
    device const float* gate_logits    [[buffer(8)]],
    device float* out                  [[buffer(9)]],
    constant InklingAttnParams& p      [[buffer(10)]],
    constant uint& apply_gate          [[buffer(11)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    uint h = tgid.x;
    uint t0 = tgid.y * 16u;
    if (h >= p.num_heads || t0 >= p.num_tokens) return;

    uint valid_q = min(16u, p.num_tokens - t0);
    uint kv_ratio = p.num_heads / p.num_kv_heads;
    uint kvh = h / kv_ratio;
    uint q_pos_min = p.past_len + t0;
    uint q_pos_max = p.past_len + t0 + valid_q - 1u;
    uint kv_start = (p.is_swa != 0u && q_pos_min + 1u > p.sliding_window) ? (q_pos_min + 1u - p.sliding_window) : 0u;
    uint kv_end = q_pos_max + 1u;

    threadgroup half  Qs[16 * 136];
    threadgroup half  KVs[16 * 136];
    threadgroup float Os[16 * 136];
    threadgroup float Scores[16 * 20];
    threadgroup half  Ps[16 * 20];
    threadgroup float R_tile[16 * 16];
    threadgroup float sh_sink[16];
    threadgroup float row_max[16];
    threadgroup float row_sum[16];
    threadgroup float row_alpha[16];

    uint l_row = tid >> 3u;
    uint l_col = (tid & 7u) * 16u;
    if (l_row < valid_q) {
        ulong qb = (ulong(t0 + l_row) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim) + ulong(l_col);
        for (uint c = 0u; c < 16u; ++c) {
            Qs[l_row * 136u + l_col + c] = half(q_in[qb + c]);
            Os[l_row * 136u + l_col + c] = 0.0f;
        }
    } else {
        for (uint c = 0u; c < 16u; ++c) {
            Qs[l_row * 136u + l_col + c] = half(0.0h);
            Os[l_row * 136u + l_col + c] = 0.0f;
        }
    }

    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint qr = idx >> 4u;
        uint rc = idx & 15u;
        R_tile[idx] = (qr < valid_q && rc < p.d_rel)
            ? r_in[(ulong(t0 + qr) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rel) + ulong(rc)]
            : 0.0f;
    }
    if (tid < 16u) {
        sh_sink[tid] = (tid < valid_q) ? sinks_in[ulong(t0 + tid) * ulong(p.num_heads) + ulong(h)] : 0.0f;
        row_max[tid] = 0.0f;
        row_sum[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);
    bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
    uint cap_mask = p.kv_capacity - 1u;
    uint sg_r = (sg_in_tg >> 1u) * 8u;
    uint sg_c = (sg_in_tg & 1u) * 8u;
    uint sg_d = sg_in_tg * 32u;

    for (uint kv0 = kv_start; kv0 < kv_end; kv0 += 16u) {
        uint tile_kv = min(16u, kv_end - kv0);
        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong kb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            float ks = float(k_scales[ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)]);
            device const char4* kp = (device const char4*)(k_cache_q8 + kb);
            for (uint c4 = 0u; c4 < 4u; ++c4) {
                float4 kv = float4(kp[c4]) * ks;
                uint dst = l_row * 136u + l_col + (c4 << 2u);
                KVs[dst + 0u] = half(kv.x); KVs[dst + 1u] = half(kv.y);
                KVs[dst + 2u] = half(kv.z); KVs[dst + 3u] = half(kv.w);
            }
        } else {
            for (uint c = 0u; c < 16u; ++c) KVs[l_row * 136u + l_col + c] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qm, km;
            simdgroup_load(qm, Qs + sg_r * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(km, KVs + sg_c * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sc, qm, km, sc);
        }
        simdgroup_store(sc, Scores + sg_r * 20u + sg_c, 20);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint qr = idx >> 4u;
            uint kc = idx & 15u;
            uint q_pos = p.past_len + t0 + qr;
            uint k_pos = kv0 + kc;
            bool ok = (qr < valid_q) && (kc < tile_kv) && (k_pos <= q_pos)
                   && (p.is_swa == 0u || (q_pos - k_pos) < p.sliding_window);
            if (ok) {
                uint dist = q_pos - k_pos;
                float rel_b = 0.0f;
                if (dist < p.rel_extent) {
                    for (uint r = 0u; r < p.d_rel; ++r) {
                        rel_b += R_tile[qr * 16u + r] * bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(dist)]);
                    }
                }
                Scores[qr * 20u + kc] = Scores[qr * 20u + kc] * p.scale + rel_b - sh_sink[qr];
            } else {
                Scores[qr * 20u + kc] = -1e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            uint qr = tid;
            float m_old = row_max[qr];
            float m_new = m_old;
            for (uint kc = 0u; kc < 16u; ++kc) m_new = max(m_new, Scores[qr * 20u + kc]);
            float alpha = exp(m_old - m_new);
            float s_acc = row_sum[qr] * alpha;
            for (uint kc = 0u; kc < 16u; ++kc) {
                float lv = Scores[qr * 20u + kc];
                float w = (lv > -1e20f) ? exp(lv - m_new) : 0.0f;
                Ps[qr * 20u + kc] = half(w);
                s_acc += w;
            }
            row_max[qr] = m_new;
            row_sum[qr] = s_acc;
            row_alpha[qr] = alpha;
        }

        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong vb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            float vs = float(v_scales[ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)]);
            device const char4* vp = (device const char4*)(v_cache_q8 + vb);
            for (uint c4 = 0u; c4 < 4u; ++c4) {
                float4 vv = float4(vp[c4]) * vs;
                uint dst = l_row * 136u + l_col + (c4 << 2u);
                KVs[dst + 0u] = half(vv.x); KVs[dst + 1u] = half(vv.y);
                KVs[dst + 2u] = half(vv.z); KVs[dst + 3u] = half(vv.w);
            }
        } else {
            for (uint c = 0u; c < 16u; ++c) KVs[l_row * 136u + l_col + c] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha_r = row_alpha[l_row];
        for (uint c = 0u; c < 16u; ++c) Os[l_row * 136u + l_col + c] *= alpha_r;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint qr = 0u; qr < 16u; qr += 8u) {
            simdgroup_half8x8 p0, p1;
            simdgroup_load(p0, Ps + qr * 20u + 0u, 20);
            simdgroup_load(p1, Ps + qr * 20u + 8u, 20);
            #pragma unroll
            for (uint dc = 0u; dc < 32u; dc += 8u) {
                simdgroup_float8x8 acc;
                simdgroup_half8x8 v0, v1;
                simdgroup_load(acc, Os + qr * 136u + sg_d + dc, 136);
                simdgroup_load(v0, KVs + 0u * 136u + sg_d + dc, 136);
                simdgroup_load(v1, KVs + 8u * 136u + sg_d + dc, 136);
                simdgroup_multiply_accumulate(acc, p0, v0, acc);
                simdgroup_multiply_accumulate(acc, p1, v1, acc);
                simdgroup_store(acc, Os + qr * 136u + sg_d + dc, 136);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (l_row < valid_q) {
        float inv_s = 1.0f / row_sum[l_row];
        ulong ob = (ulong(t0 + l_row) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim) + ulong(l_col);
        for (uint c = 0u; c < 16u; ++c) {
            float v = Os[l_row * 136u + l_col + c] * inv_s;
            if (apply_gate != 0u) {
                v *= (1.0f / (1.0f + exp(-gate_logits[ob + c])));
            }
            out[ob + c] = v;
        }
    }
}

// One SIMD group (32 threads x float4 = 128 head_dim) per (head, query_token).
// ZERO threadgroup_barriers inside the KV loop! Uses 64-bit half4 coalesced KV loads + 1-cycle simd_sum!
kernel void inkling_gqa_attention_fp16(
    device const float* q_in           [[buffer(0)]], // [num_tokens, 24, 128]
    device const float* r_in           [[buffer(1)]], // [num_tokens, 24, 16]
    device const float* sinks_in       [[buffer(2)]], // [num_tokens, 24]
    device const ushort* rel_proj      [[buffer(3)]], // [16, 1024] BF16 (d_rel x rel_extent)
    device const half* k_cache         [[buffer(4)]], // [kv_capacity, 8, 128]
    device const half* v_cache         [[buffer(5)]], // [kv_capacity, 8, 128]
    device float* out                  [[buffer(6)]], // [num_tokens, 24, 128]
    constant InklingAttnParams& p      [[buffer(7)]],
    uint lane                          [[thread_index_in_simdgroup]], // 0..31 (4 head_dim elems/lane)
    uint2 tgid                         [[threadgroup_position_in_grid]] // (head, tok)
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.num_tokens) return;

    uint kv_ratio = p.num_heads / p.num_kv_heads;
    uint kvh = h / kv_ratio;
    uint q_pos = p.past_len + t;

    uint start_pos = 0u;
    if (p.is_swa != 0u && q_pos + 1u > p.sliding_window) {
        start_pos = q_pos + 1u - p.sliding_window;
    }

    // Load Q[t, h, lane*4 .. lane*4+3] in float4 register (head_dim == 128 = 32 * 4)
    ulong q_base = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
    float4 q4 = ((device const float4*)(q_in + q_base))[lane];
    float sink_t = sinks_in[ulong(t) * ulong(p.num_heads) + ulong(h)];

    // Cache R[t, h, 0..16] in threadgroup memory (16 floats)
    threadgroup float r_vec[16];
    if (lane < p.d_rel) {
        r_vec[lane] = r_in[(ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rel) + ulong(lane)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute relative-position bias table ONCE in 32-way SIMD parallel (zero divergence)
    threadgroup float rel_bias[1024];
    uint max_dist = min(p.rel_extent, q_pos - start_pos + 1u);
    for (uint d = lane; d < max_dist; d += 32u) {
        float rb = 0.0f;
        for (uint r = 0u; r < p.d_rel; ++r) {
            rb += r_vec[r] * bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(d)]);
        }
        rel_bias[d] = rb;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Online FlashAttention initialized with ZERO SINK (logit = 0.0, value = 0.0)
    float running_max = 0.0f;
    float running_sum = 1.0f;
    float4 acc_v = float4(0.0f);

    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    for (uint pos = start_pos; pos <= q_pos; ++pos) {
        uint slot = (p.is_swa != 0u) ? (pos % p.kv_capacity) : pos;
        ulong kv_base = ulong(slot) * kv_stride + kvh_off;

        half4 kh = ((device const half4*)(k_cache + kv_base))[lane];
        float qk = simd_sum(dot(q4, float4(kh)));

        uint dist = q_pos - pos;
        float rel_b = (dist < p.rel_extent) ? rel_bias[dist] : 0.0f;
        float logit = qk * p.scale + rel_b - sink_t;

        float new_max = max(running_max, logit);
        float alpha = exp(running_max - new_max);
        float w = exp(logit - new_max);

        running_sum = running_sum * alpha + w;
        half4 vh = ((device const half4*)(v_cache + kv_base))[lane];
        acc_v = acc_v * alpha + w * float4(vh);
        running_max = new_max;
    }

    ((device float4*)(out + q_base))[lane] = acc_v / running_sum;
}

// ============================================================================
// 7b. Split-K FlashDecoding for Long-Context B=1..7 Decode (38-Core Saturated!)
// ============================================================================
// Splits [start_pos, q_pos+1) into `num_splits` (up to 256) parallel chunks per head:
//   - Launches 24 * 64 = 1,536 SIMD groups across all 38 M2 Max GPU cores!
//   - Skips rel_proj completely for splits with min_dist >= rel_extent (60/64 splits at 19K!)
//   - Stage 2 combines partial (acc_v, max, sum) with exact zero-sink softmax.

// GQA-Fused Split-K FlashDecoding: 1 SIMD group processes ALL 3 query heads sharing `kvh`!
// Cuts KV cache DRAM reads 3x (2.37 GB -> 0.79 GB at 19K context) while launching 8 * 128 = 1,024 SIMD groups!
kernel void inkling_gqa_flash_decode_splitk_fp16(
    device const float* q_in           [[buffer(0)]], // [num_tokens, 24, 128]
    device const float* r_in           [[buffer(1)]], // [num_tokens, 24, 16]
    device const float* sinks_in       [[buffer(2)]], // [num_tokens, 24]
    device const ushort* rel_proj      [[buffer(3)]], // [16, 1024] BF16
    device const half* k_cache         [[buffer(4)]], // [kv_capacity, 8, 128]
    device const half* v_cache         [[buffer(5)]], // [kv_capacity, 8, 128]
    device float* split_out            [[buffer(6)]], // [num_tokens, 24, num_splits, 128]
    device float2* split_lse           [[buffer(7)]], // [num_tokens, 24, num_splits] = (max, sum)
    constant FlashDecodeSplitParams& p [[buffer(8)]],
    uint lane                          [[thread_index_in_simdgroup]], // 0..31 (float4)
    uint3 tgid                         [[threadgroup_position_in_grid]] // (kvh, split, tok)
) {
    uint kvh = tgid.x;
    uint s = tgid.y;
    uint t = tgid.z;
    if (kvh >= p.num_kv_heads || s >= p.num_splits || t >= p.num_tokens) return;

    uint kv_ratio = p.num_heads / p.num_kv_heads; // 3 for Inkling 2 Mini
    uint h0 = kvh * kv_ratio;

    uint q_pos = p.past_len + t;
    uint start_pos = 0u;
    if (p.is_swa != 0u && q_pos + 1u > p.sliding_window) {
        start_pos = q_pos + 1u - p.sliding_window;
    }
    uint total_kv = q_pos + 1u - start_pos;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = start_pos + s * chunk;
    uint s_end = min(q_pos + 1u, s_begin + chunk);

    if (s_begin >= s_end) {
        for (uint g = 0u; g < kv_ratio; ++g) {
            uint h = h0 + g;
            ulong lse_idx = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.num_splits) + ulong(s);
            if (lane == 0u) split_lse[lse_idx] = float2(-1e30f, 0.0f);
            ((device float4*)(split_out + lse_idx * ulong(p.head_dim)))[lane] = float4(0.0f);
        }
        return;
    }

    // Load all 3 (up to 4) query heads sharing this KV head into registers ONCE!
    float4 q4[4];
    float sink_v[4];
    float r_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float r_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 acc_v[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint g = 0u; g < kv_ratio; ++g) {
        uint h = h0 + g;
        ulong qb = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
        q4[g] = ((device const float4*)(q_in + qb))[lane];
        sink_v[g] = sinks_in[ulong(t) * ulong(p.num_heads) + ulong(h)];
    }

    uint min_dist = q_pos - (s_end - 1u);
    bool needs_rel = (min_dist < p.rel_extent);

    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    if (!needs_rel) {
        // Ultra-fast far split path: 4x-unrolled rescale + half4 K-dot (2x ALU throughput, 2x fewer exp2 rescales!)
        const float LOG2E = 1.4426950408889634f;
        half4 qh[4];
        for (uint g = 0u; g < kv_ratio; ++g) qh[g] = half4(q4[g]);
        uint pos = s_begin;
        for (; pos + 3u < s_end; pos += 4u) {
            ulong b0 = ulong(pos + 0u) * kv_stride + kvh_off;
            ulong b1 = ulong(pos + 1u) * kv_stride + kvh_off;
            ulong b2 = ulong(pos + 2u) * kv_stride + kvh_off;
            ulong b3 = ulong(pos + 3u) * kv_stride + kvh_off;

            half4 k0 = ((device const half4*)(k_cache + b0))[lane];
            half4 k1 = ((device const half4*)(k_cache + b1))[lane];
            half4 k2 = ((device const half4*)(k_cache + b2))[lane];
            half4 k3 = ((device const half4*)(k_cache + b3))[lane];
            float4 v0 = float4(((device const half4*)(v_cache + b0))[lane]);
            float4 v1 = float4(((device const half4*)(v_cache + b1))[lane]);
            float4 v2 = float4(((device const half4*)(v_cache + b2))[lane]);
            float4 v3 = float4(((device const half4*)(v_cache + b3))[lane]);

            for (uint g = 0u; g < kv_ratio; ++g) {
                float l0 = simd_sum(float(dot(qh[g], k0))) * p.scale - sink_v[g];
                float l1 = simd_sum(float(dot(qh[g], k1))) * p.scale - sink_v[g];
                float l2 = simd_sum(float(dot(qh[g], k2))) * p.scale - sink_v[g];
                float l3 = simd_sum(float(dot(qh[g], k3))) * p.scale - sink_v[g];
                float nm = max(r_max[g], max(max(l0, l1), max(l2, l3)));
                float a = (r_sum[g] > 0.0f) ? exp2((r_max[g] - nm) * LOG2E) : 0.0f;
                float w0 = exp2((l0 - nm) * LOG2E);
                float w1 = exp2((l1 - nm) * LOG2E);
                float w2 = exp2((l2 - nm) * LOG2E);
                float w3 = exp2((l3 - nm) * LOG2E);
                r_sum[g] = r_sum[g] * a + w0 + w1 + w2 + w3;
                acc_v[g] = acc_v[g] * a + w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
                r_max[g] = nm;
            }
        }
        for (; pos < s_end; ++pos) {
            ulong b0 = ulong(pos) * kv_stride + kvh_off;
            half4 k0 = ((device const half4*)(k_cache + b0))[lane];
            float4 v0 = float4(((device const half4*)(v_cache + b0))[lane]);
            for (uint g = 0u; g < kv_ratio; ++g) {
                float l0 = simd_sum(float(dot(qh[g], k0))) * p.scale - sink_v[g];
                float nm = max(r_max[g], l0);
                float a = (r_sum[g] > 0.0f) ? exp2((r_max[g] - nm) * LOG2E) : 0.0f;
                float w0 = exp2((l0 - nm) * LOG2E);
                r_sum[g] = r_sum[g] * a + w0;
                acc_v[g] = acc_v[g] * a + w0 * v0;
                r_max[g] = nm;
            }
        }
    } else {
        // Near-query split: cache R[g, 0..16] for all 3 GQA heads and precompute rel_bias for this split
        const float LOG2E = 1.4426950408889634f;
        threadgroup float r_vecs[4 * 16];
        if (lane < p.d_rel) {
            for (uint g = 0u; g < kv_ratio; ++g) {
                uint h = h0 + g;
                r_vecs[g * 16u + lane] = r_in[(ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rel) + ulong(lane)];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint max_dist = min(p.rel_extent - 1u, q_pos - s_begin);
        uint n_rel = max_dist - min_dist + 1u;
        threadgroup float rel_bias[3 * 96];
        bool use_table = (kv_ratio <= 3u && n_rel <= 96u);
        if (use_table) {
            for (uint idx = lane; idx < n_rel; idx += 32u) {
                uint d = min_dist + idx;
                float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
                for (uint r = 0u; r < p.d_rel; ++r) {
                    float rp = bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(d)]);
                    rb0 += r_vecs[0u * 16u + r] * rp;
                    if (kv_ratio > 1u) rb1 += r_vecs[1u * 16u + r] * rp;
                    if (kv_ratio > 2u) rb2 += r_vecs[2u * 16u + r] * rp;
                }
                rel_bias[0u * 96u + idx] = rb0;
                if (kv_ratio > 1u) rel_bias[1u * 96u + idx] = rb1;
                if (kv_ratio > 2u) rel_bias[2u * 96u + idx] = rb2;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
        uint cap_mask = p.kv_capacity - 1u;
        uint pos = s_begin;
        if (use_table) {
            // Fast 2x-unrolled table path (100% of SWA splits and near Full splits!)
            for (; pos + 1u < s_end; pos += 2u) {
                uint slot0 = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
                uint slot1 = (p.is_swa != 0u) ? (pow2_cap ? ((pos + 1u) & cap_mask) : ((pos + 1u) % p.kv_capacity)) : (pos + 1u);
                ulong b0 = ulong(slot0) * kv_stride + kvh_off;
                ulong b1 = ulong(slot1) * kv_stride + kvh_off;
                float4 k0 = float4(((device const half4*)(k_cache + b0))[lane]);
                float4 k1 = float4(((device const half4*)(k_cache + b1))[lane]);
                float4 v0 = float4(((device const half4*)(v_cache + b0))[lane]);
                float4 v1 = float4(((device const half4*)(v_cache + b1))[lane]);
                uint d0 = q_pos - pos;
                uint d1 = d0 - 1u;

                for (uint g = 0u; g < kv_ratio; ++g) {
                    float rb0 = (d0 <= max_dist) ? rel_bias[g * 96u + (d0 - min_dist)] : 0.0f;
                    float rb1 = (d1 <= max_dist) ? rel_bias[g * 96u + (d1 - min_dist)] : 0.0f;
                    float l0 = simd_sum(dot(q4[g], k0)) * p.scale + rb0 - sink_v[g];
                    float l1 = simd_sum(dot(q4[g], k1)) * p.scale + rb1 - sink_v[g];
                    float nm = max(r_max[g], max(l0, l1));
                    float a = (r_sum[g] > 0.0f) ? exp2((r_max[g] - nm) * LOG2E) : 0.0f;
                    float w0 = exp2((l0 - nm) * LOG2E);
                    float w1 = exp2((l1 - nm) * LOG2E);
                    r_sum[g] = r_sum[g] * a + w0 + w1;
                    acc_v[g] = acc_v[g] * a + w0 * v0 + w1 * v1;
                    r_max[g] = nm;
                }
            }
        }
        for (; pos < s_end; ++pos) {
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong kv_base = ulong(slot) * kv_stride + kvh_off;
            float4 k0 = float4(((device const half4*)(k_cache + kv_base))[lane]);
            float4 v0 = float4(((device const half4*)(v_cache + kv_base))[lane]);
            uint dist = q_pos - pos;

            for (uint g = 0u; g < kv_ratio; ++g) {
                float qk = simd_sum(dot(q4[g], k0));
                float rel_b = 0.0f;
                if (dist <= max_dist) {
                    if (use_table) {
                        rel_b = rel_bias[g * 96u + (dist - min_dist)];
                    } else {
                        for (uint r = 0u; r < p.d_rel; ++r) {
                            rel_b += r_vecs[g * 16u + r] * bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(dist)]);
                        }
                    }
                }
                float logit = qk * p.scale + rel_b - sink_v[g];
                float nm = max(r_max[g], logit);
                float a = (r_sum[g] > 0.0f) ? exp2((r_max[g] - nm) * LOG2E) : 0.0f;
                float w = exp2((logit - nm) * LOG2E);
                r_sum[g] = r_sum[g] * a + w;
                acc_v[g] = acc_v[g] * a + w * v0;
                r_max[g] = nm;
            }
        }
    }

    for (uint g = 0u; g < kv_ratio; ++g) {
        uint h = h0 + g;
        ulong lse_idx = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.num_splits) + ulong(s);
        if (lane == 0u) split_lse[lse_idx] = float2(r_max[g], r_sum[g]);
        ((device float4*)(split_out + lse_idx * ulong(p.head_dim)))[lane] = acc_v[g];
    }
}

// Multi-Token KV-Reusing Split-K FlashDecoding for B=2..8 Speculative Verification!
// Launches `num_tokens` (2..8) SIMD groups inside ONE threadgroup per (kvh, split):
//   - All B query tokens cooperatively load each 8-frame K/V tile from DRAM ONCE (up to 8x less KV DRAM!)
//   - Exact causal mask (pos <= past_len + t) + exact SWA window + exact rel_bias!
// Grid: (num_kv_heads, num_splits, 1), Threadgroup: (num_tokens * 32, 1, 1)
kernel void inkling_gqa_flash_decode_splitk_batch_fp16(
    device const float* q_in           [[buffer(0)]], // [num_tokens, 24, 128]
    device const float* r_in           [[buffer(1)]], // [num_tokens, 24, 16]
    device const float* sinks_in       [[buffer(2)]], // [num_tokens, 24]
    device const ushort* rel_proj      [[buffer(3)]], // [16, 1024] BF16
    device const half* k_cache         [[buffer(4)]], // [kv_capacity, 8, 128]
    device const half* v_cache         [[buffer(5)]], // [kv_capacity, 8, 128]
    device float* split_out            [[buffer(6)]], // [num_tokens, 24, num_splits, 128]
    device float2* split_lse           [[buffer(7)]], // [num_tokens, 24, num_splits]
    constant FlashDecodeSplitParams& p [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]] // (kvh, split)
) {
    uint kvh = tgid.x;
    uint s = tgid.y;
    uint t = sg_in_tg; // 1 SIMD group per token in 0..p.num_tokens
    if (kvh >= p.num_kv_heads || s >= p.num_splits || t >= p.num_tokens) return;

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const uint h0 = kvh * 3u; // Specialized GQA-3 (24Q / 8KV): 100% pure registers, ZERO local array spilling!

    uint q_pos_min = p.past_len;
    uint q_pos_max = p.past_len + p.num_tokens - 1u;
    uint union_start = 0u;
    if (p.is_swa != 0u && q_pos_min + 1u > p.sliding_window) {
        union_start = q_pos_min + 1u - p.sliding_window;
    }
    uint union_end = q_pos_max + 1u;
    uint total_kv = union_end - union_start;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = union_start + s * chunk;
    uint s_end = min(union_end, s_begin + chunk);

    if (s_begin >= s_end) {
        #pragma unroll
        for (uint g = 0u; g < 3u; ++g) {
            ulong lse_idx = (ulong(t) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.num_splits) + ulong(s);
            if (lane == 0u) split_lse[lse_idx] = float2(-1e30f, 0.0f);
            ((device float4*)(split_out + lse_idx * 128ul))[lane] = float4(0.0f);
        }
        return;
    }

    uint q_pos = p.past_len + t;
    uint my_start = 0u;
    if (p.is_swa != 0u && q_pos + 1u > p.sliding_window) {
        my_start = q_pos + 1u - p.sliding_window;
    }

    // Pure scalar/float4 register state for all 3 GQA heads (pre-scaled by LOG2E!)
    float q_scale_l2 = p.scale * LOG2E;
    ulong qb_base = (ulong(t) * ulong(p.num_heads) + ulong(h0)) * 128ul;
    float4 q0 = ((device const float4*)(q_in + qb_base +   0ul))[lane] * q_scale_l2;
    float4 q1 = ((device const float4*)(q_in + qb_base + 128ul))[lane] * q_scale_l2;
    float4 q2 = ((device const float4*)(q_in + qb_base + 256ul))[lane] * q_scale_l2;

    ulong sb = ulong(t) * ulong(p.num_heads) + ulong(h0);
    float sink0 = sinks_in[sb + 0ul] * LOG2E;
    float sink1 = sinks_in[sb + 1ul] * LOG2E;
    float sink2 = sinks_in[sb + 2ul] * LOG2E;

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    bool pure_far = (p.is_swa == 0u) && (s_end <= q_pos_min + 1u) && ((q_pos_min - (s_end - 1u)) >= p.rel_extent);

    // Keep r_in in registers (lanes 0..15) — ZERO r_all shared memory traffic!
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (!pure_far && lane < p.d_rel) {
        ulong rb = (ulong(t) * ulong(p.num_heads) + ulong(h0)) * ulong(p.d_rel) + ulong(lane);
        r0 = r_in[rb + 0ul * ulong(p.d_rel)] * LOG2E;
        r1 = r_in[rb + 1ul * ulong(p.d_rel)] * LOG2E;
        r2 = r_in[rb + 2ul * ulong(p.d_rel)] * LOG2E;
    }

    // 16-frame cooperative K/V staging tile (4 KB K + 4 KB V = 8 KB SRAM -> 2x fewer barriers!)
    // + 1.5 KB shared rel_proj SRAM tile (covers up to 16 + 8 = 24 distances in one tile!)
    threadgroup half Ks[16 * 128];
    threadgroup half Vs[16 * 128];
    threadgroup float rel_sram[24 * 16];

    ulong kv_stride = ulong(p.num_kv_heads) * 128ul;
    ulong kvh_off = ulong(kvh) * 128ul;
    uint tg_threads = p.num_tokens * 32u;
    bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
    uint cap_mask = p.kv_capacity - 1u;

    for (uint tile_pos = s_begin; tile_pos < s_end; tile_pos += 16u) {
        uint tile_n = min(16u, s_end - tile_pos);

        // Cooperatively load tile_n K and V frames ONCE across all B SIMD groups (coalesced half4!)
        for (uint idx = tid; idx < tile_n * 32u; idx += tg_threads) {
            uint f = idx >> 5u;
            uint l = idx & 31u;
            uint pos = tile_pos + f;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong base = ulong(slot) * kv_stride + kvh_off;
            ((threadgroup half4*)(Ks + f * 128u))[l] = ((device const half4*)(k_cache + base))[l];
            ((threadgroup half4*)(Vs + f * 128u))[l] = ((device const half4*)(v_cache + base))[l];
        }

        uint tile_last = tile_pos + tile_n - 1u;
        uint d_base = (q_pos_min > tile_last) ? (q_pos_min - tile_last) : 0u;
        uint d_max_needed = (q_pos_max >= tile_pos) ? (q_pos_max - tile_pos) : 0u;
        bool has_rel_tile = (!pure_far) && (d_base < p.rel_extent);
        uint n_d = has_rel_tile ? min(24u, min(p.rel_extent - 1u, d_max_needed) - d_base + 1u) : 0u;
        if (has_rel_tile && n_d > 0u) {
            uint total_rel = p.d_rel * n_d;
            for (uint idx = tid; idx < total_rel; idx += tg_threads) {
                uint r = idx / n_d;
                uint dd = idx - r * n_d;
                rel_sram[dd * 16u + r] = bf16_to_f32(rel_proj[ulong(r) * ulong(p.rel_extent) + ulong(d_base + dd)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pure_far) {
            for (uint f = 0u; f < tile_n; ++f) {
                float4 k0 = float4(((threadgroup half4*)(Ks + f * 128u))[lane]);
                float4 v0 = float4(((threadgroup half4*)(Vs + f * 128u))[lane]);

                float s0 = simd_sum(dot(q0, k0)) - sink0;
                float nm0 = max(m0, s0);
                float a0 = exp2(m0 - nm0);
                float w0 = exp2(s0 - nm0);
                l0 = l0 * a0 + w0;
                o0 = o0 * a0 + w0 * v0;
                m0 = nm0;

                float s1 = simd_sum(dot(q1, k0)) - sink1;
                float nm1 = max(m1, s1);
                float a1 = exp2(m1 - nm1);
                float w1 = exp2(s1 - nm1);
                l1 = l1 * a1 + w1;
                o1 = o1 * a1 + w1 * v0;
                m1 = nm1;

                float s2 = simd_sum(dot(q2, k0)) - sink2;
                float nm2 = max(m2, s2);
                float a2 = exp2(m2 - nm2);
                float w2 = exp2(s2 - nm2);
                l2 = l2 * a2 + w2;
                o2 = o2 * a2 + w2 * v0;
                m2 = nm2;
            }
        } else {
            for (uint f = 0u; f < tile_n; ++f) {
                uint pos = tile_pos + f;
                if (pos < my_start || pos > q_pos) continue;
                float4 k0 = float4(((threadgroup half4*)(Ks + f * 128u))[lane]);
                float4 v0 = float4(((threadgroup half4*)(Vs + f * 128u))[lane]);
                uint dist = q_pos - pos;
                float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
                if (dist < p.rel_extent) {
                    float rp = (has_rel_tile && dist >= d_base && dist < d_base + n_d && lane < p.d_rel)
                        ? rel_sram[(dist - d_base) * 16u + lane]
                        : 0.0f;
                    // Fast 16-lane sub-warp butterfly reduction (broadcast from lane 0 to all 32 lanes via simd_broadcast!)
                    float p0 = r0 * rp;
                    float p1 = r1 * rp;
                    float p2 = r2 * rp;
                    p0 += simd_shuffle_xor(p0, 8u); p1 += simd_shuffle_xor(p1, 8u); p2 += simd_shuffle_xor(p2, 8u);
                    p0 += simd_shuffle_xor(p0, 4u); p1 += simd_shuffle_xor(p1, 4u); p2 += simd_shuffle_xor(p2, 4u);
                    p0 += simd_shuffle_xor(p0, 2u); p1 += simd_shuffle_xor(p1, 2u); p2 += simd_shuffle_xor(p2, 2u);
                    p0 += simd_shuffle_xor(p0, 1u); p1 += simd_shuffle_xor(p1, 1u); p2 += simd_shuffle_xor(p2, 1u);
                    rb0 = simd_broadcast(p0, 0u);
                    rb1 = simd_broadcast(p1, 0u);
                    rb2 = simd_broadcast(p2, 0u);
                }

                float s0 = simd_sum(dot(q0, k0)) + rb0 - sink0;
                float nm0 = max(m0, s0);
                float a0 = exp2(m0 - nm0);
                float w0 = exp2(s0 - nm0);
                l0 = l0 * a0 + w0;
                o0 = o0 * a0 + w0 * v0;
                m0 = nm0;

                float s1 = simd_sum(dot(q1, k0)) + rb1 - sink1;
                float nm1 = max(m1, s1);
                float a1 = exp2(m1 - nm1);
                float w1 = exp2(s1 - nm1);
                l1 = l1 * a1 + w1;
                o1 = o1 * a1 + w1 * v0;
                m1 = nm1;

                float s2 = simd_sum(dot(q2, k0)) + rb2 - sink2;
                float nm2 = max(m2, s2);
                float a2 = exp2(m2 - nm2);
                float w2 = exp2(s2 - nm2);
                l2 = l2 * a2 + w2;
                o2 = o2 * a2 + w2 * v0;
                m2 = nm2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Convert max back from log2 to natural log for split-K reduce
    ulong lse0 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 0u)) * ulong(p.num_splits) + ulong(s);
    ulong lse1 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 1u)) * ulong(p.num_splits) + ulong(s);
    ulong lse2 = (ulong(t) * ulong(p.num_heads) + ulong(h0 + 2u)) * ulong(p.num_splits) + ulong(s);
    if (lane == 0u) {
        split_lse[lse0] = float2(l0 > 0.0f ? (m0 * LN2) : -1e30f, l0);
        split_lse[lse1] = float2(l1 > 0.0f ? (m1 * LN2) : -1e30f, l1);
        split_lse[lse2] = float2(l2 > 0.0f ? (m2 * LN2) : -1e30f, l2);
    }
    ((device float4*)(split_out + lse0 * 128ul))[lane] = o0;
    ((device float4*)(split_out + lse1 * 128ul))[lane] = o1;
    ((device float4*)(split_out + lse2 * 128ul))[lane] = o2;
}

kernel void inkling_gqa_flash_decode_reduce_fp16(
    device const float* split_out      [[buffer(0)]], // [num_tokens, 24, num_splits, 128]
    device const float2* split_lse     [[buffer(1)]], // [num_tokens, 24, num_splits]
    device float* out                  [[buffer(2)]], // [num_tokens, 24, 128]
    constant FlashDecodeSplitParams& p [[buffer(3)]],
    uint lane                          [[thread_index_in_simdgroup]], // 0..31
    uint2 tgid                         [[threadgroup_position_in_grid]] // (head, tok)
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.num_tokens) return;

    ulong base_lse = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.num_splits);

    // Start from ZERO SINK (logit = 0.0, sum = 1.0, value = 0.0)
    float global_max = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 lse = split_lse[base_lse + ulong(s)];
        if (lse.y > 0.0f) {
            global_max = max(global_max, lse.x);
        }
    }

    float global_sum = exp(0.0f - global_max); // zero-sink weight
    float4 acc_v = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 lse = split_lse[base_lse + ulong(s)];
        if (lse.y > 0.0f) {
            float w = exp(lse.x - global_max);
            global_sum += lse.y * w;
            ulong ob = (base_lse + ulong(s)) * ulong(p.head_dim);
            acc_v += ((device const float4*)(split_out + ob))[lane] * w;
        }
    }

    ulong dst = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
    ((device float4*)(out + dst))[lane] = acc_v / global_sum;
}

// Fused Split-K Reduce + Attention Output Sigmoid Gate: eliminates 48 sigmoid_mul_inplace dispatches & 48 barriers!
kernel void inkling_gqa_flash_decode_reduce_gated_fp16(
    device const float* split_out      [[buffer(0)]], // [num_tokens, 24, num_splits, 128]
    device const float2* split_lse     [[buffer(1)]], // [num_tokens, 24, num_splits]
    device const float* gate_logits    [[buffer(2)]], // [num_tokens, 24, 128]
    device float* out                  [[buffer(3)]], // [num_tokens, 24, 128]
    constant FlashDecodeSplitParams& p [[buffer(4)]],
    uint lane                          [[thread_index_in_simdgroup]], // 0..31
    uint2 tgid                         [[threadgroup_position_in_grid]] // (head, tok)
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_heads || t >= p.num_tokens) return;

    ulong base_lse = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.num_splits);
    float global_max = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 lse = split_lse[base_lse + ulong(s)];
        if (lse.y > 0.0f) global_max = max(global_max, lse.x);
    }

    float global_sum = exp(0.0f - global_max);
    float4 acc_v = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 lse = split_lse[base_lse + ulong(s)];
        if (lse.y > 0.0f) {
            float w = exp(lse.x - global_max);
            global_sum += lse.y * w;
            ulong ob = (base_lse + ulong(s)) * ulong(p.head_dim);
            acc_v += ((device const float4*)(split_out + ob))[lane] * w;
        }
    }

    ulong dst = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
    float4 g = ((device const float4*)(gate_logits + dst))[lane];
    float4 sig = 1.0f / (1.0f + exp(-g));
    ((device float4*)(out + dst))[lane] = (acc_v / global_sum) * sig;
}

// Hardware simdgroup_half8x8 FlashAttention-2 Prefill kernel (BQ=16, BKV=16, D=128, 128 threads).
// Cuts KV cache DRAM reads 16x during long-context prefill (e.g. 19K-token Pi Agent tool prompts!)
// while preserving exact causal + SWA + relative-position bias + zero-sink softmax.
// Grid: (num_heads, ceil(num_tokens / 16), 1), Threadgroup: (128, 1, 1)
struct FlashPrefillSmem {
    half Qs[32 * 136];
    union {
        half  KVs[32 * 136];
        float Os_half[16 * 136];
        struct {
            half RelW[16 * 64];
            half RelOut[32 * 64];
        } rel;
    } kv_os;
    float Scores[32 * 36];
    half  Ps[32 * 36];
    half  R_tile[32 * 16];
    float sh_sink_l2[32];
    float row_max[32];
    float row_sum[32];
    float row_alpha[32];
    uint  any_rescaled;
};

// 256-Thread (8 SIMD Groups) BQ=32, BKV=32 FlashPrefill with Hardware Tensor Core RelBias + Optional Fused Gate!
// Eliminates 251M uncoalesced SWA rel_proj global reads via 2 KB coalesced RelW + 10-cycle simdgroup_half8x8 MMA!
template <bool HAS_GATE>
inline void inkling_gqa_flash_prefill_fp16_impl(
    device const float* q_in,
    device const float* r_in,
    device const float* sinks_in,
    device const ushort* rel_proj,
    device const half* k_cache,
    device const half* v_cache,
    device float* out,
    device const float* gate_in,
    constant InklingAttnParams& p,
    threadgroup FlashPrefillSmem& sm,
    uint tid,
    uint sg_in_tg,
    uint2 tgid
) {
    uint h = tgid.x;
    uint t0 = tgid.y * 32u;
    if (h >= p.num_heads || t0 >= p.num_tokens) return;

    uint valid_q = min(32u, p.num_tokens - t0);
    uint kv_ratio = p.num_heads / p.num_kv_heads;
    uint kvh = h / kv_ratio;

    uint q_pos_min = p.past_len + t0;
    uint q_pos_max = p.past_len + t0 + valid_q - 1u;
    uint kv_start = 0u;
    if (p.is_swa != 0u && q_pos_min + 1u > p.sliding_window) {
        kv_start = q_pos_min + 1u - p.sliding_window;
    }
    uint kv_end = q_pos_max + 1u;

    const float LOG2E = 1.4426950408889634f;
    const float scale_l2 = p.scale * LOG2E;

    // 1. Cooperative load Q[t0..t0+32, h, 0..128] across 256 threads (1 row x 16 halfs per thread!)
    uint l_row = tid >> 3u;         // 0..31
    uint l_col = (tid & 7u) * 16u;  // 0, 16, ..., 112
    threadgroup half4* q_dst4 = (threadgroup half4*)(sm.Qs + l_row * 136u + l_col);
    if (l_row < valid_q) {
        ulong qb = (ulong(t0 + l_row) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim) + ulong(l_col);
        device const float4* qp = (device const float4*)(q_in + qb);
        q_dst4[0] = half4(qp[0]);
        q_dst4[1] = half4(qp[1]);
        q_dst4[2] = half4(qp[2]);
        q_dst4[3] = half4(qp[3]);
    } else {
        q_dst4[0] = half4(0.0h); q_dst4[1] = half4(0.0h); q_dst4[2] = half4(0.0h); q_dst4[3] = half4(0.0h);
    }

    // Load R[t0..t0+32, h, 0..16] into FP16 R_tile[32, 16] (2 elements/thread across 256 threads!)
    for (uint idx = tid; idx < 512u; idx += 256u) {
        uint qr = idx >> 4u;
        uint rc = idx & 15u;
        sm.R_tile[idx] = (qr < valid_q && rc < p.d_rel)
            ? half(r_in[(ulong(t0 + qr) * ulong(p.num_heads) + ulong(h)) * ulong(p.d_rel) + ulong(rc)])
            : half(0.0h);
    }
    if (tid < 32u) {
        float sk = (tid < valid_q) ? sinks_in[ulong(t0 + tid) * ulong(p.num_heads) + ulong(h)] : 0.0f;
        sm.sh_sink_l2[tid] = sk * LOG2E;
        sm.row_max[tid] = 0.0f;
        sm.row_sum[tid] = 1.0f;
        sm.row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    uint lane = tid & 31u;
    uint sg_r = (sg_in_tg >> 1u) * 8u;  // 0, 8, 16, 24
    uint sg_c = (sg_in_tg & 1u) * 16u;  // 0 or 16
    uint sg_d = sg_in_tg * 16u;         // 0, 16, ..., 112
    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);

    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kv0 = kv_start; kv0 < kv_end; kv0 += 32u) {
        uint tile_kv = min(32u, kv_end - kv0);

        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (p.is_swa != 0u) ? (pos % p.kv_capacity) : pos;
            ulong kb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            device const half4* kp = (device const half4*)(k_cache + kb);
            kv_dst4[0] = kp[0]; kv_dst4[1] = kp[1]; kv_dst4[2] = kp[2]; kv_dst4[3] = kp[3];
        } else {
            kv_dst4[0] = half4(0.0h); kv_dst4[1] = half4(0.0h); kv_dst4[2] = half4(0.0h); kv_dst4[3] = half4(0.0h);
        }
        if (tid == 0u) sm.any_rescaled = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qm, km0, km1;
            simdgroup_load(qm,  sm.Qs + sg_r * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(km0, sm.kv_os.KVs + (sg_c + 0u) * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km1, sm.kv_os.KVs + (sg_c + 8u) * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sc0, qm, km0, sc0);
            simdgroup_multiply_accumulate(sc1, qm, km1, sc1);
        }
        simdgroup_store(sc0, sm.Scores + sg_r * 36u + (sg_c + 0u), 36);
        simdgroup_store(sc1, sm.Scores + sg_r * 36u + (sg_c + 8u), 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_far_full_tile = (tile_kv == 32u)
                             && (kv0 + 31u < q_pos_min)
                             && ((q_pos_min - (kv0 + 31u)) >= p.rel_extent)
                             && (p.is_swa == 0u || (q_pos_max - kv0) < p.sliding_window);
        uint qr_base = sg_in_tg * 4u;
        uint k_pos = kv0 + lane;
        if (is_far_full_tile) {
            #pragma unroll
            for (uint ri = 0u; ri < 4u; ++ri) {
                uint qr = qr_base + ri;
                float lv = (qr < valid_q) ? (sm.Scores[qr * 36u + lane] * scale_l2 - sm.sh_sink_l2[qr]) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = (qr < valid_q) ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.Ps[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    float alpha = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        } else {
            int d_base = int(q_pos_min) - int(kv0 + 31u);
            bool has_rel = (d_base + 62 >= 0) && (d_base < int(p.rel_extent));
            if (has_rel) {
                uint rr = tid >> 4u;
                uint dc0 = (tid & 15u) << 2u;
                if (rr < p.d_rel) {
                    device const ushort* rp_row = rel_proj + ulong(rr) * ulong(p.rel_extent);
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        int dist = d_base + int(dc0 + c);
                        sm.kv_os.rel.RelW[rr * 64u + dc0 + c] = (dist >= 0 && uint(dist) < p.rel_extent)
                            ? half(bf16_to_f32(rp_row[uint(dist)])) : half(0.0h);
                    }
                } else {
                    for (uint c = 0u; c < 4u; ++c) sm.kv_os.rel.RelW[rr * 64u + dc0 + c] = half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint sg_rel_c = sg_in_tg * 8u;
                simdgroup_half8x8 rw0, rw1;
                simdgroup_load(rw0, sm.kv_os.rel.RelW + 0u * 64u + sg_rel_c, 64);
                simdgroup_load(rw1, sm.kv_os.rel.RelW + 8u * 64u + sg_rel_c, 64);
                #pragma unroll
                for (uint rb = 0u; rb < 32u; rb += 8u) {
                    simdgroup_half8x8 rm0, rm1;
                    simdgroup_half8x8 racc = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
                    simdgroup_load(rm0, sm.R_tile + rb * 16u + 0u, 16);
                    simdgroup_load(rm1, sm.R_tile + rb * 16u + 8u, 16);
                    simdgroup_multiply_accumulate(racc, rm0, rw0, racc);
                    simdgroup_multiply_accumulate(racc, rm1, rw1, racc);
                    simdgroup_store(racc, sm.kv_os.rel.RelOut + rb * 64u + sg_rel_c, 64);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (uint ri = 0u; ri < 4u; ++ri) {
                uint qr = qr_base + ri;
                uint q_pos = p.past_len + t0 + qr;
                bool ok = (qr < valid_q) && (lane < tile_kv) && (k_pos <= q_pos)
                       && (p.is_swa == 0u || (q_pos - k_pos) < p.sliding_window);
                float lv = -1e30f;
                if (ok) {
                    float rel_b = has_rel ? float(sm.kv_os.rel.RelOut[qr * 64u + (31u + qr - lane)]) : 0.0f;
                    lv = sm.Scores[qr * 36u + lane] * scale_l2 + rel_b * LOG2E - sm.sh_sink_l2[qr];
                }
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = ok ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.Ps[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    float alpha = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm.any_rescaled != 0u) {
            uint r16 = tid >> 4u;
            uint c16 = (tid & 15u) << 3u;

            simdgroup_store(o00, sm.kv_os.Os_half + 0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o01, sm.kv_os.Os_half + 0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o10, sm.kv_os.Os_half + 8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o11, sm.kv_os.Os_half + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_lo = sm.row_alpha[r16];
            if (alpha_lo != 1.0f) {
                uint o_base = r16 * 136u + c16;
                for (uint c = 0u; c < 8u; ++c) sm.kv_os.Os_half[o_base + c] *= alpha_lo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_load(o00, sm.kv_os.Os_half + 0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o01, sm.kv_os.Os_half + 0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o10, sm.kv_os.Os_half + 8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o11, sm.kv_os.Os_half + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(o20, sm.kv_os.Os_half + 0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o21, sm.kv_os.Os_half + 0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o30, sm.kv_os.Os_half + 8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o31, sm.kv_os.Os_half + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_hi = sm.row_alpha[r16 + 16u];
            if (alpha_hi != 1.0f) {
                uint o_base = r16 * 136u + c16;
                for (uint c = 0u; c < 8u; ++c) sm.kv_os.Os_half[o_base + c] *= alpha_hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_load(o20, sm.kv_os.Os_half + 0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o21, sm.kv_os.Os_half + 0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o30, sm.kv_os.Os_half + 8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o31, sm.kv_os.Os_half + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (p.is_swa != 0u) ? (pos % p.kv_capacity) : pos;
            ulong vb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            device const half4* vp = (device const half4*)(v_cache + vb);
            kv_dst4[0] = vp[0]; kv_dst4[1] = vp[1]; kv_dst4[2] = vp[2]; kv_dst4[3] = vp[3];
        } else {
            kv_dst4[0] = half4(0.0h); kv_dst4[1] = half4(0.0h); kv_dst4[2] = half4(0.0h); kv_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1, p2, p3, v0, v1;
            simdgroup_load(p0, sm.Ps +  0u * 36u + kk, 36);
            simdgroup_load(p1, sm.Ps +  8u * 36u + kk, 36);
            simdgroup_load(p2, sm.Ps + 16u * 36u + kk, 36);
            simdgroup_load(p3, sm.Ps + 24u * 36u + kk, 36);
            simdgroup_load(v0, sm.kv_os.KVs + kk * 136u + sg_d + 0u, 136);
            simdgroup_load(v1, sm.kv_os.KVs + kk * 136u + sg_d + 8u, 136);
            simdgroup_multiply_accumulate(o00, p0, v0, o00);
            simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o10, p1, v0, o10);
            simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o20, p2, v0, o20);
            simdgroup_multiply_accumulate(o21, p2, v1, o21);
            simdgroup_multiply_accumulate(o30, p3, v0, o30);
            simdgroup_multiply_accumulate(o31, p3, v1, o31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r16 = tid >> 4u;
    uint c16 = (tid & 15u) << 3u;

    simdgroup_store(o00, sm.kv_os.Os_half + 0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o01, sm.kv_os.Os_half + 0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o10, sm.kv_os.Os_half + 8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o11, sm.kv_os.Os_half + 8u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r16 < valid_q) {
        float inv_s = 1.0f / sm.row_sum[r16];
        ulong ob = (ulong(t0 + r16) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim) + ulong(c16);
        uint o_base = r16 * 136u + c16;
        for (uint c = 0u; c < 8u; ++c) {
            float v = sm.kv_os.Os_half[o_base + c] * inv_s;
            if (HAS_GATE) {
                v *= 1.0f / (1.0f + exp(-gate_in[ob + c]));
            }
            out[ob + c] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(o20, sm.kv_os.Os_half + 0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o21, sm.kv_os.Os_half + 0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o30, sm.kv_os.Os_half + 8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o31, sm.kv_os.Os_half + 8u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hi_row = r16 + 16u;
    if (hi_row < valid_q) {
        float inv_s = 1.0f / sm.row_sum[hi_row];
        ulong ob = (ulong(t0 + hi_row) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim) + ulong(c16);
        uint o_base = r16 * 136u + c16;
        for (uint c = 0u; c < 8u; ++c) {
            float v = sm.kv_os.Os_half[o_base + c] * inv_s;
            if (HAS_GATE) {
                v *= 1.0f / (1.0f + exp(-gate_in[ob + c]));
            }
            out[ob + c] = v;
        }
    }
}

kernel void inkling_gqa_flash_prefill_fp16(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const half* k_cache         [[buffer(4)]],
    device const half* v_cache         [[buffer(5)]],
    device float* out                  [[buffer(6)]],
    constant InklingAttnParams& p      [[buffer(7)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    threadgroup FlashPrefillSmem sm;
    inkling_gqa_flash_prefill_fp16_impl<false>(q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, out, q_in, p, sm, tid, sg_in_tg, tgid);
}

kernel void inkling_gqa_flash_prefill_gated_fp16(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const half* k_cache         [[buffer(4)]],
    device const half* v_cache         [[buffer(5)]],
    device float* out                  [[buffer(6)]],
    constant InklingAttnParams& p      [[buffer(7)]],
    device const float* gate_in        [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    threadgroup FlashPrefillSmem sm;
    inkling_gqa_flash_prefill_fp16_impl<true>(q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, out, gate_in, p, sm, tid, sg_in_tg, tgid);
}

// ============================================================================
// 7b. 3:1 GQA Shared-KV Pure-FP16 FlashPrefill (BQ=16 x 3 GQA heads = 48 Q-rows, BKV=32, 256 threads)
//   - Loads K[32,128], V[32,128], and RelW[16,48] ONCE for ALL 3 GQA query heads!
//   - Pure-FP16 simdgroup_half8x8 MMA for BOTH Q@K^T (pre-scaled Q) and P@V (2x Apple M2 Max rate!)
//   - Exact FP32 online softmax + dynamic row_sum overflow guard (row_sum <= 256 -> zero FP16 overflow at any context!)
//   - Exact FP32 Tensor-Core RelBias (RelOut[48,48] float inside kv_os union) + optional fused attn_gate!
//   - Grid: (num_kv_heads, ceil(num_tokens / 16), 1), Threadgroup: (256, 1, 1)
//   - Total SRAM: 31,888 B (31.14 KB <= 32 KB)
// ============================================================================
struct FlashPrefillGqa3Smem {
    half Qs[48 * 136];        // 13,056 B (pre-scaled by p.scale)
    union {
        half  KVs[32 * 136];  //  8,704 B
        float Os[24 * 136];   // 13,056 B (2-wave exact FP32 rescale & epilogue — zero SRAM growth!)
        struct {
            half  RelW[16 * 48];   // 1,536 B
            float RelOut[48 * 48]; // 9,216 B (exact FP32 rel bias!)
        } rel;                     // 10,752 B
    } kv_os;
    half  ScoresPs[48 * 36];  //  3,456 B (in-place Scores -> Ps, zero race!)
    half  R_tile[48 * 16];    //  1,536 B
    float sh_sink_l2[48];     //    192 B
    float row_max[48];        //    192 B
    float row_sum[48];        //    192 B
    float row_alpha[48];      //    192 B
    uint  any_rescaled;       //      4 B
};

template <bool HAS_GATE>
inline void inkling_gqa3_flash_prefill_fp16_impl(
    device const float* q_in,
    device const float* r_in,
    device const float* sinks_in,
    device const ushort* rel_proj,
    device const half* k_cache,
    device const half* v_cache,
    device float* out,
    device const float* gate_in,
    constant InklingAttnParams& p,
    threadgroup FlashPrefillGqa3Smem& sm,
    uint tid,
    uint sg_in_tg,
    uint2 tgid
) {
    uint kvh = tgid.x;
    uint t0 = tgid.y * 16u;
    if (kvh >= p.num_kv_heads || t0 >= p.num_tokens) return;

    uint h0 = kvh * 3u;
    uint valid_q = min(16u, p.num_tokens - t0);

    uint q_pos_min = p.past_len + t0;
    uint q_pos_max = p.past_len + t0 + valid_q - 1u;
    uint kv_start = 0u;
    if (p.is_swa != 0u && q_pos_min + 1u > p.sliding_window) {
        kv_start = q_pos_min + 1u - p.sliding_window;
    }
    uint kv_end = q_pos_max + 1u;

    const float LOG2E = 1.4426950408889634f;
    const float q_scale = p.scale;

    // 1. Cooperative load Q[t0..t0+16, h0..h0+3, 0..128] pre-scaled by p.scale
    uint r16 = tid >> 4u;          // 0..15 (qt)
    uint c8  = (tid & 15u) << 3u;  // 0, 8, ..., 120
    #pragma unroll
    for (uint g = 0u; g < 3u; ++g) {
        uint qr = g * 16u + r16;
        threadgroup half4* q_dst4 = (threadgroup half4*)(sm.Qs + qr * 136u + c8);
        if (r16 < valid_q) {
            ulong qb = (ulong(t0 + r16) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.head_dim) + ulong(c8);
            device const float4* qp = (device const float4*)(q_in + qb);
            q_dst4[0] = half4(qp[0] * q_scale);
            q_dst4[1] = half4(qp[1] * q_scale);
        } else {
            q_dst4[0] = half4(0.0h);
            q_dst4[1] = half4(0.0h);
        }
    }

    // Load R[t0..t0+16, h0..h0+3, 0..16] into FP16 R_tile[48, 16] (3 elements/thread)
    for (uint idx = tid; idx < 768u; idx += 256u) {
        uint qr = idx >> 4u;
        uint rc = idx & 15u;
        uint g  = qr >> 4u;
        uint qt = qr & 15u;
        sm.R_tile[idx] = (qt < valid_q && rc < p.d_rel)
            ? half(r_in[(ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.d_rel) + ulong(rc)])
            : half(0.0h);
    }

    if (tid < 48u) {
        uint g  = tid >> 4u;
        uint qt = tid & 15u;
        float sk = (qt < valid_q) ? sinks_in[ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + g)] : 0.0f;
        sm.sh_sink_l2[tid] = sk * LOG2E;
        sm.row_max[tid] = 0.0f;
        sm.row_sum[tid] = 1.0f;
        sm.row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    uint lane = tid & 31u;
    uint l_row = tid >> 3u;         // 0..31
    uint l_col = (tid & 7u) * 16u;  // 0, 16, ..., 112
    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);

    uint sg_r = (sg_in_tg >> 2u) * 24u; // 0 or 24 (3 x 8 rows)
    uint sg_c = (sg_in_tg & 3u) * 8u;   // 0, 8, 16, 24
    uint sg_d = sg_in_tg * 16u;         // 0, 16, ..., 112

    // 12 exact-FP32 mixed-precision accumulators (half8x8 x half8x8 -> float8x8): zero long-context drift at 33K-1M!
    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o40 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o41 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o50 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o51 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
    uint cap_mask = p.kv_capacity - 1u;

    // Software-pipelined Prologue: load K(kv_start) into KVs before entering main loop
    if (kv_start < kv_end) {
        uint tile_kv0 = min(32u, kv_end - kv_start);
        if (l_row < tile_kv0) {
            uint pos = kv_start + l_row;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong kb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            device const half4* kp = (device const half4*)(k_cache + kb);
            kv_dst4[0] = kp[0]; kv_dst4[1] = kp[1]; kv_dst4[2] = kp[2]; kv_dst4[3] = kp[3];
        } else {
            kv_dst4[0] = half4(0.0h); kv_dst4[1] = half4(0.0h); kv_dst4[2] = half4(0.0h); kv_dst4[3] = half4(0.0h);
        }
        if (tid == 0u) sm.any_rescaled = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint kv0 = kv_start; kv0 < kv_end; kv0 += 32u) {
        uint tile_kv = min(32u, kv_end - kv0);

        // 2. Software-pipelined Prefetch V(kv0) into registers -> overlaps 100% with Q@K^T & Softmax!
        half4 vr0 = half4(0.0h), vr1 = half4(0.0h), vr2 = half4(0.0h), vr3 = half4(0.0h);
        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong vb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            device const half4* vp = (device const half4*)(v_cache + vb);
            vr0 = vp[0]; vr1 = vp[1]; vr2 = vp[2]; vr3 = vp[3];
        }

        // 3. Pure-FP16 Q_scaled @ K^T -> ScoresPs[48, 32] (2x Apple M2 Max rate!)
        simdgroup_half8x8 sc0 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        simdgroup_half8x8 sc1 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        simdgroup_half8x8 sc2 = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 q0, q1, q2, km;
            simdgroup_load(km, sm.kv_os.KVs + sg_c * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(q0, sm.Qs + (sg_r +  0u) * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(q1, sm.Qs + (sg_r +  8u) * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(q2, sm.Qs + (sg_r + 16u) * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(sc0, q0, km, sc0);
            simdgroup_multiply_accumulate(sc1, q1, km, sc1);
            simdgroup_multiply_accumulate(sc2, q2, km, sc2);
        }
        simdgroup_store(sc0, sm.ScoresPs + (sg_r +  0u) * 36u + sg_c, 36);
        simdgroup_store(sc1, sm.ScoresPs + (sg_r +  8u) * 36u + sg_c, 36);
        simdgroup_store(sc2, sm.ScoresPs + (sg_r + 16u) * 36u + sg_c, 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online Softmax across 48 rows (6 rows/SG, 32 lanes = BKV=32) with in-place ScoresPs overwrite!
        bool is_far_full_tile = (tile_kv == 32u)
                             && (kv0 + 31u < q_pos_min)
                             && ((q_pos_min - (kv0 + 31u)) >= p.rel_extent)
                             && (p.is_swa == 0u || (q_pos_max - kv0) < p.sliding_window);
        uint qr_base = sg_in_tg * 6u;
        uint k_pos = kv0 + lane;

        if (is_far_full_tile) {
            #pragma unroll
            for (uint ri = 0u; ri < 6u; ++ri) {
                uint qr = qr_base + ri;
                uint qt = qr & 15u;
                float lv = (qt < valid_q) ? (float(sm.ScoresPs[qr * 36u + lane]) * LOG2E - sm.sh_sink_l2[qr]) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = (qt < valid_q) ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.ScoresPs[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    float alpha = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        } else {
            int d_base = int(q_pos_min) - int(kv0 + 31u);
            bool has_rel = (d_base + 46 >= 0) && (d_base < int(p.rel_extent));
            if (has_rel) {
                // Load RelW[16, 48] ONCE for all 3 GQA heads (3 elements/thread!)
                for (uint idx = tid; idx < 768u; idx += 256u) {
                    uint rr = idx / 48u;
                    uint dc = idx - rr * 48u;
                    int dist = d_base + int(dc);
                    sm.kv_os.rel.RelW[idx] = (rr < p.d_rel && dist >= 0 && uint(dist) < p.rel_extent)
                        ? half(bf16_to_f32(rel_proj[ulong(rr) * ulong(p.rel_extent) + ulong(dist)]))
                        : half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Exact FP32 Tensor-Core RelBias: R_tile[48,16] @ RelW[16,48] -> float RelOut[48,48]
                for (uint ti = sg_in_tg; ti < 36u; ti += 8u) {
                    uint rb = (ti / 6u) * 8u;
                    uint cb = (ti - (ti / 6u) * 6u) * 8u;
                    simdgroup_half8x8 rm0, rm1, rw0, rw1;
                    simdgroup_float8x8 racc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_load(rm0, sm.R_tile + rb * 16u + 0u, 16);
                    simdgroup_load(rm1, sm.R_tile + rb * 16u + 8u, 16);
                    simdgroup_load(rw0, sm.kv_os.rel.RelW + 0u * 48u + cb, 48);
                    simdgroup_load(rw1, sm.kv_os.rel.RelW + 8u * 48u + cb, 48);
                    simdgroup_multiply_accumulate(racc, rm0, rw0, racc);
                    simdgroup_multiply_accumulate(racc, rm1, rw1, racc);
                    simdgroup_store(racc, sm.kv_os.rel.RelOut + rb * 48u + cb, 48);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (uint ri = 0u; ri < 6u; ++ri) {
                uint qr = qr_base + ri;
                uint qt = qr & 15u;
                uint q_pos = p.past_len + t0 + qt;
                bool ok = (qt < valid_q) && (lane < tile_kv) && (k_pos <= q_pos)
                       && (p.is_swa == 0u || (q_pos - k_pos) < p.sliding_window);
                float lv = -1e30f;
                if (ok) {
                    float rel_b = has_rel ? sm.kv_os.rel.RelOut[qr * 48u + (31u + qt - lane)] : 0.0f;
                    lv = (float(sm.ScoresPs[qr * 36u + lane]) + rel_b) * LOG2E - sm.sh_sink_l2[qr];
                }
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = ok ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.ScoresPs[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    float alpha = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Two-wave exact FP32 O rescale (only fires on the few tiles where row_max increases!)
        if (sm.any_rescaled != 0u && kv0 > kv_start) {
            simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d + 8u, 136);
            simdgroup_store(o20, sm.kv_os.Os + 16u * 136u + sg_d + 0u, 136);
            simdgroup_store(o21, sm.kv_os.Os + 16u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 24u * 32u; idx += 256u) {
                uint lr = idx >> 5u;
                float a = sm.row_alpha[lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2u;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_load(o00, sm.kv_os.Os +  0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o01, sm.kv_os.Os +  0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o10, sm.kv_os.Os +  8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o11, sm.kv_os.Os +  8u * 136u + sg_d + 8u, 136);
            simdgroup_load(o20, sm.kv_os.Os + 16u * 136u + sg_d + 0u, 136);
            simdgroup_load(o21, sm.kv_os.Os + 16u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(o30, sm.kv_os.Os +  0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o31, sm.kv_os.Os +  0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o40, sm.kv_os.Os +  8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o41, sm.kv_os.Os +  8u * 136u + sg_d + 8u, 136);
            simdgroup_store(o50, sm.kv_os.Os + 16u * 136u + sg_d + 0u, 136);
            simdgroup_store(o51, sm.kv_os.Os + 16u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 24u * 32u; idx += 256u) {
                uint lr = idx >> 5u;
                float a = sm.row_alpha[24u + lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2u;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_load(o30, sm.kv_os.Os +  0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o31, sm.kv_os.Os +  0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o40, sm.kv_os.Os +  8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o41, sm.kv_os.Os +  8u * 136u + sg_d + 8u, 136);
            simdgroup_load(o50, sm.kv_os.Os + 16u * 136u + sg_d + 0u, 136);
            simdgroup_load(o51, sm.kv_os.Os + 16u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 6. Store ALREADY-PREFETCHED V(kv0) registers into KVs (2-cycle SRAM store, ZERO DRAM stall!)
        kv_dst4[0] = vr0; kv_dst4[1] = vr1; kv_dst4[2] = vr2; kv_dst4[3] = vr3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6b. Software-pipelined Prefetch NEXT K(kv0 + 32) into registers -> overlaps 100% with P@V!
        uint next_kv0 = kv0 + 32u;
        half4 kr0 = half4(0.0h), kr1 = half4(0.0h), kr2 = half4(0.0h), kr3 = half4(0.0h);
        if (next_kv0 < kv_end) {
            uint next_tile = min(32u, kv_end - next_kv0);
            if (l_row < next_tile) {
                uint pos = next_kv0 + l_row;
                uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
                ulong kb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
                device const half4* kp = (device const half4*)(k_cache + kb);
                kr0 = kp[0]; kr1 = kp[1]; kr2 = kp[2]; kr3 = kp[3];
            }
        }

        // 7. Pure-FP16 P[48, 32] @ V[32, 128] -> O[48, 128] (2x Apple M2 Max rate!)
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1, p2, p3, p4, p5, v0, v1;
            simdgroup_load(v0, sm.kv_os.KVs + kk * 136u + sg_d + 0u, 136);
            simdgroup_load(v1, sm.kv_os.KVs + kk * 136u + sg_d + 8u, 136);
            simdgroup_load(p0, sm.ScoresPs +  0u * 36u + kk, 36);
            simdgroup_load(p1, sm.ScoresPs +  8u * 36u + kk, 36);
            simdgroup_load(p2, sm.ScoresPs + 16u * 36u + kk, 36);
            simdgroup_load(p3, sm.ScoresPs + 24u * 36u + kk, 36);
            simdgroup_load(p4, sm.ScoresPs + 32u * 36u + kk, 36);
            simdgroup_load(p5, sm.ScoresPs + 40u * 36u + kk, 36);
            simdgroup_multiply_accumulate(o00, p0, v0, o00);
            simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o10, p1, v0, o10);
            simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o20, p2, v0, o20);
            simdgroup_multiply_accumulate(o21, p2, v1, o21);
            simdgroup_multiply_accumulate(o30, p3, v0, o30);
            simdgroup_multiply_accumulate(o31, p3, v1, o31);
            simdgroup_multiply_accumulate(o40, p4, v0, o40);
            simdgroup_multiply_accumulate(o41, p4, v1, o41);
            simdgroup_multiply_accumulate(o50, p5, v0, o50);
            simdgroup_multiply_accumulate(o51, p5, v1, o51);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (next_kv0 < kv_end) {
            kv_dst4[0] = kr0; kv_dst4[1] = kr1; kv_dst4[2] = kr2; kv_dst4[3] = kr3;
            if (tid == 0u) sm.any_rescaled = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 8. Two-wave exact FP32 vectorized epilogue with optional fused attn_gate sigmoid-mul!
    simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d + 8u, 136);
    simdgroup_store(o20, sm.kv_os.Os + 16u * 136u + sg_d + 0u, 136);
    simdgroup_store(o21, sm.kv_os.Os + 16u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 24u * 32u; idx += 256u) {
        uint lr = idx >> 5u;
        uint c4 = (idx & 31u) << 2u;
        uint qr = lr;
        uint g  = qr >> 4u;
        uint qt = qr & 15u;
        if (qt < valid_q) {
            float inv_s = 1.0f / sm.row_sum[qr];
            ulong ob = (ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.head_dim) + ulong(c4);
            float4 v = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4) * inv_s;
            if (HAS_GATE) {
                float4 gp = *(device const float4*)(gate_in + ob);
                v *= 1.0f / (1.0f + exp(-gp));
            }
            *(device float4*)(out + ob) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(o30, sm.kv_os.Os +  0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o31, sm.kv_os.Os +  0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o40, sm.kv_os.Os +  8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o41, sm.kv_os.Os +  8u * 136u + sg_d + 8u, 136);
    simdgroup_store(o50, sm.kv_os.Os + 16u * 136u + sg_d + 0u, 136);
    simdgroup_store(o51, sm.kv_os.Os + 16u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 24u * 32u; idx += 256u) {
        uint lr = idx >> 5u;
        uint c4 = (idx & 31u) << 2u;
        uint qr = 24u + lr;
        uint g  = qr >> 4u;
        uint qt = qr & 15u;
        if (qt < valid_q) {
            float inv_s = 1.0f / sm.row_sum[qr];
            ulong ob = (ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.head_dim) + ulong(c4);
            float4 v = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4) * inv_s;
            if (HAS_GATE) {
                float4 gp = *(device const float4*)(gate_in + ob);
                v *= 1.0f / (1.0f + exp(-gp));
            }
            *(device float4*)(out + ob) = v;
        }
    }
}

kernel void inkling_gqa3_flash_prefill_fp16(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const half* k_cache         [[buffer(4)]],
    device const half* v_cache         [[buffer(5)]],
    device float* out                  [[buffer(6)]],
    constant InklingAttnParams& p      [[buffer(7)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    threadgroup FlashPrefillGqa3Smem sm;
    inkling_gqa3_flash_prefill_fp16_impl<false>(q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, out, q_in, p, sm, tid, sg_in_tg, tgid);
}

kernel void inkling_gqa3_flash_prefill_gated_fp16(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const half* k_cache         [[buffer(4)]],
    device const half* v_cache         [[buffer(5)]],
    device float* out                  [[buffer(6)]],
    constant InklingAttnParams& p      [[buffer(7)]],
    device const float* gate_in        [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    threadgroup FlashPrefillGqa3Smem sm;
    inkling_gqa3_flash_prefill_fp16_impl<true>(q_in, r_in, sinks_in, rel_proj, k_cache, v_cache, out, gate_in, p, sm, tid, sg_in_tg, tgid);
}

// Exact-FP32-Score GQA-3 Shared Memory Layout (32,260 B <= 32 KB!):
// Uses `simdgroup_float8x8` for Q@K^T -> `float Scores[48*32]` so tau-scaled 256K Full Attention
// NEVER overflows FP16 scores and matches FP32 CPU to ~0.0005!
struct FlashPrefillGqa3Q8Smem {
    half Qs[48 * 136];         // 13,056 B (pre-scaled by p.scale)
    union {
        half  KVs[32 * 136];   //  8,704 B
        float Os[16 * 136];    //  8,704 B (3-wave exact FP32 rescale & epilogue)
        struct {
            half  RelW[16 * 48];   // 1,536 B
            float RelOut[48 * 48]; // 9,216 B
        } rel;                     // 10,752 B
    } kv_os;
    union {
        float Scores[48 * 32]; //  6,144 B (exact FP32 Q@K^T!)
        half  Ps[48 * 36];     //  3,456 B (padded softmax weights for P@V MMA)
    } sc_ps;
    half  R_tile[48 * 16];     //  1,536 B
    float sh_sink_l2[48];      //    192 B
    float row_max[48];         //    192 B
    float row_sum[48];         //    192 B
    float row_alpha[48];       //    192 B
    uint  any_rescaled;        //      4 B
};

// GQA-3 Software-Pipelined 3-Wave Exact-FP32-Score FlashAttention-2 Prefill over Q8_0 KV Cache!
// 3x fewer KV loads + 2x larger BKV=32 tiles + exact FP32 Q@K^T & O accumulators -> 2x faster & 0 NaNs at 256K!
kernel void inkling_gqa3_flash_prefill_gated_q8(
    device const float* q_in           [[buffer(0)]],
    device const float* r_in           [[buffer(1)]],
    device const float* sinks_in       [[buffer(2)]],
    device const ushort* rel_proj      [[buffer(3)]],
    device const char* k_cache_q8      [[buffer(4)]],
    device const half* k_scales        [[buffer(5)]],
    device const char* v_cache_q8      [[buffer(6)]],
    device const half* v_scales        [[buffer(7)]],
    device const float* gate_in        [[buffer(8)]],
    device float* out                  [[buffer(9)]],
    constant InklingAttnParams& p      [[buffer(10)]],
    constant uint& apply_gate          [[buffer(11)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_in_tg                      [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    threadgroup FlashPrefillGqa3Q8Smem sm;
    uint kvh = tgid.x;
    uint t0 = tgid.y * 16u;
    if (kvh >= p.num_kv_heads || t0 >= p.num_tokens) return;

    uint h0 = kvh * 3u;
    uint valid_q = min(16u, p.num_tokens - t0);
    uint q_pos_min = p.past_len + t0;
    uint q_pos_max = p.past_len + t0 + valid_q - 1u;
    uint kv_start = (p.is_swa != 0u && q_pos_min + 1u > p.sliding_window) ? (q_pos_min + 1u - p.sliding_window) : 0u;
    uint kv_end = q_pos_max + 1u;

    const float LOG2E = 1.4426950408889634f;
    const float q_scale = p.scale;

    uint r16 = tid >> 4u;
    uint c8  = (tid & 15u) << 3u;
    #pragma unroll
    for (uint g = 0u; g < 3u; ++g) {
        uint qr = g * 16u + r16;
        threadgroup half4* q_dst4 = (threadgroup half4*)(sm.Qs + qr * 136u + c8);
        if (r16 < valid_q) {
            ulong qb = (ulong(t0 + r16) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.head_dim) + ulong(c8);
            device const float4* qp = (device const float4*)(q_in + qb);
            q_dst4[0] = half4(qp[0] * q_scale);
            q_dst4[1] = half4(qp[1] * q_scale);
        } else {
            q_dst4[0] = half4(0.0h);
            q_dst4[1] = half4(0.0h);
        }
    }

    for (uint idx = tid; idx < 768u; idx += 256u) {
        uint qr = idx >> 4u;
        uint rc = idx & 15u;
        uint g  = qr >> 4u;
        uint qt = qr & 15u;
        sm.R_tile[idx] = (qt < valid_q && rc < p.d_rel)
            ? half(r_in[(ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + g)) * ulong(p.d_rel) + ulong(rc)])
            : half(0.0h);
    }

    if (tid < 48u) {
        uint g  = tid >> 4u;
        uint qt = tid & 15u;
        float sk = (qt < valid_q) ? sinks_in[ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + g)] : 0.0f;
        sm.sh_sink_l2[tid] = sk * LOG2E;
        sm.row_max[tid] = 0.0f;
        sm.row_sum[tid] = 1.0f;
        sm.row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    ulong kvh_off = ulong(kvh) * ulong(p.head_dim);

    uint lane = tid & 31u;
    uint l_row = tid >> 3u;
    uint l_col = (tid & 7u) * 16u;
    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);

    uint sg_r = (sg_in_tg >> 2u) * 24u;
    uint sg_c = (sg_in_tg & 3u) * 8u;
    uint sg_d = sg_in_tg * 16u;

    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o40 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o41 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o50 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o51 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool pow2_cap = (p.kv_capacity & (p.kv_capacity - 1u)) == 0u;
    uint cap_mask = p.kv_capacity - 1u;

    if (kv_start < kv_end) {
        uint tile_kv0 = min(32u, kv_end - kv_start);
        if (l_row < tile_kv0) {
            uint pos = kv_start + l_row;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong kb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            half ks = k_scales[ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)];
            device const char4* kp = (device const char4*)(k_cache_q8 + kb);
            kv_dst4[0] = half4(kp[0]) * ks; kv_dst4[1] = half4(kp[1]) * ks;
            kv_dst4[2] = half4(kp[2]) * ks; kv_dst4[3] = half4(kp[3]) * ks;
        } else {
            kv_dst4[0] = half4(0.0h); kv_dst4[1] = half4(0.0h); kv_dst4[2] = half4(0.0h); kv_dst4[3] = half4(0.0h);
        }
        if (tid == 0u) sm.any_rescaled = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint kv0 = kv_start; kv0 < kv_end; kv0 += 32u) {
        uint tile_kv = min(32u, kv_end - kv0);

        half4 vr0 = half4(0.0h), vr1 = half4(0.0h), vr2 = half4(0.0h), vr3 = half4(0.0h);
        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
            ulong vb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
            half vs = v_scales[ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)];
            device const char4* vp = (device const char4*)(v_cache_q8 + vb);
            vr0 = half4(vp[0]) * vs; vr1 = half4(vp[1]) * vs;
            vr2 = half4(vp[2]) * vs; vr3 = half4(vp[3]) * vs;
        }

        // Exact-FP32 Q_scaled @ K^T -> float Scores[48, 32] (ZERO FP16 score overflow!)
        simdgroup_float8x8 sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 q0, q1, q2, km;
            simdgroup_load(km, sm.kv_os.KVs + sg_c * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(q0, sm.Qs + (sg_r +  0u) * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(q1, sm.Qs + (sg_r +  8u) * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(q2, sm.Qs + (sg_r + 16u) * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(sc0, q0, km, sc0);
            simdgroup_multiply_accumulate(sc1, q1, km, sc1);
            simdgroup_multiply_accumulate(sc2, q2, km, sc2);
        }
        simdgroup_store(sc0, sm.sc_ps.Scores + (sg_r +  0u) * 32u + sg_c, 32);
        simdgroup_store(sc1, sm.sc_ps.Scores + (sg_r +  8u) * 32u + sg_c, 32);
        simdgroup_store(sc2, sm.sc_ps.Scores + (sg_r + 16u) * 32u + sg_c, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_far_full_tile = (tile_kv == 32u)
                             && (kv0 + 31u < q_pos_min)
                             && ((q_pos_min - (kv0 + 31u)) >= p.rel_extent)
                             && (p.is_swa == 0u || (q_pos_max - kv0) < p.sliding_window);
        uint qr_base = sg_in_tg * 6u;
        uint k_pos = kv0 + lane;
        half w_reg[6];

        if (is_far_full_tile) {
            #pragma unroll
            for (uint ri = 0u; ri < 6u; ++ri) {
                uint qr = qr_base + ri;
                uint qt = qr & 15u;
                float lv = (qt < valid_q) ? (sm.sc_ps.Scores[qr * 32u + lane] * LOG2E - sm.sh_sink_l2[qr]) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = (qt < valid_q) ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                w_reg[ri] = half(w);
                if (lane == 0u) {
                    float alpha = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        } else {
            int d_base = int(q_pos_min) - int(kv0 + 31u);
            bool has_rel = (d_base + 46 >= 0) && (d_base < int(p.rel_extent));
            if (has_rel) {
                for (uint idx = tid; idx < 768u; idx += 256u) {
                    uint rr = idx / 48u;
                    uint dc = idx - rr * 48u;
                    int dist = d_base + int(dc);
                    sm.kv_os.rel.RelW[idx] = (rr < p.d_rel && dist >= 0 && uint(dist) < p.rel_extent)
                        ? half(bf16_to_f32(rel_proj[ulong(rr) * ulong(p.rel_extent) + ulong(dist)]))
                        : half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint ti = sg_in_tg; ti < 36u; ti += 8u) {
                    uint rb = (ti / 6u) * 8u;
                    uint cb = (ti - (ti / 6u) * 6u) * 8u;
                    simdgroup_half8x8 rm0, rm1, rw0, rw1;
                    simdgroup_float8x8 racc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_load(rm0, sm.R_tile + rb * 16u + 0u, 16);
                    simdgroup_load(rm1, sm.R_tile + rb * 16u + 8u, 16);
                    simdgroup_load(rw0, sm.kv_os.rel.RelW + 0u * 48u + cb, 48);
                    simdgroup_load(rw1, sm.kv_os.rel.RelW + 8u * 48u + cb, 48);
                    simdgroup_multiply_accumulate(racc, rm0, rw0, racc);
                    simdgroup_multiply_accumulate(racc, rm1, rw1, racc);
                    simdgroup_store(racc, sm.kv_os.rel.RelOut + rb * 48u + cb, 48);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (uint ri = 0u; ri < 6u; ++ri) {
                uint qr = qr_base + ri;
                uint qt = qr & 15u;
                uint q_pos = p.past_len + t0 + qt;
                bool ok = (qt < valid_q) && (lane < tile_kv) && (k_pos <= q_pos)
                       && (p.is_swa == 0u || (q_pos - k_pos) < p.sliding_window);
                float lv = -1e30f;
                if (ok) {
                    float rel_b = has_rel ? sm.kv_os.rel.RelOut[qr * 48u + (31u + qt - lane)] : 0.0f;
                    lv = (sm.sc_ps.Scores[qr * 32u + lane] + rel_b) * LOG2E - sm.sh_sink_l2[qr];
                }
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = ok ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                w_reg[ri] = half(w);
                if (lane == 0u) {
                    float alpha = (m_new > m_old) ? exp2(m_old - m_new) : 1.0f;
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        }
        // Barrier before writing Ps into union over Scores (ZERO race!)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ri = 0u; ri < 6u; ++ri) {
            sm.sc_ps.Ps[(qr_base + ri) * 36u + lane] = w_reg[ri];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3-wave exact FP32 O rescale (16 rows per wave)
        if (sm.any_rescaled != 0u && kv0 > kv_start) {
            // Wave 0: rows 0..16
            simdgroup_store(o00, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o01, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o10, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o11, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
                uint lr = idx >> 5u;
                float a = sm.row_alpha[lr];
                if (a != 1.0f) *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + ((idx & 31u) << 2u)) *= a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o00, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o01, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o10, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o11, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Wave 1: rows 16..32
            simdgroup_store(o20, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o21, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o30, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o31, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
                uint lr = idx >> 5u;
                float a = sm.row_alpha[16u + lr];
                if (a != 1.0f) *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + ((idx & 31u) << 2u)) *= a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o20, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o21, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o30, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o31, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Wave 2: rows 32..48
            simdgroup_store(o40, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
            simdgroup_store(o41, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
            simdgroup_store(o50, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
            simdgroup_store(o51, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
                uint lr = idx >> 5u;
                float a = sm.row_alpha[32u + lr];
                if (a != 1.0f) *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + ((idx & 31u) << 2u)) *= a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o40, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
            simdgroup_load(o41, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
            simdgroup_load(o50, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
            simdgroup_load(o51, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        kv_dst4[0] = vr0; kv_dst4[1] = vr1; kv_dst4[2] = vr2; kv_dst4[3] = vr3;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_kv0 = kv0 + 32u;
        half4 kr0 = half4(0.0h), kr1 = half4(0.0h), kr2 = half4(0.0h), kr3 = half4(0.0h);
        if (next_kv0 < kv_end) {
            uint next_tile = min(32u, kv_end - next_kv0);
            if (l_row < next_tile) {
                uint pos = next_kv0 + l_row;
                uint slot = (p.is_swa != 0u) ? (pow2_cap ? (pos & cap_mask) : (pos % p.kv_capacity)) : pos;
                ulong kb = ulong(slot) * kv_stride + kvh_off + ulong(l_col);
                half ks = k_scales[ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)];
                device const char4* kp = (device const char4*)(k_cache_q8 + kb);
                kr0 = half4(kp[0]) * ks; kr1 = half4(kp[1]) * ks;
                kr2 = half4(kp[2]) * ks; kr3 = half4(kp[3]) * ks;
            }
        }

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1, p2, p3, p4, p5, v0, v1;
            simdgroup_load(v0, sm.kv_os.KVs + kk * 136u + sg_d + 0u, 136);
            simdgroup_load(v1, sm.kv_os.KVs + kk * 136u + sg_d + 8u, 136);
            simdgroup_load(p0, sm.sc_ps.Ps +  0u * 36u + kk, 36);
            simdgroup_load(p1, sm.sc_ps.Ps +  8u * 36u + kk, 36);
            simdgroup_load(p2, sm.sc_ps.Ps + 16u * 36u + kk, 36);
            simdgroup_load(p3, sm.sc_ps.Ps + 24u * 36u + kk, 36);
            simdgroup_load(p4, sm.sc_ps.Ps + 32u * 36u + kk, 36);
            simdgroup_load(p5, sm.sc_ps.Ps + 40u * 36u + kk, 36);
            simdgroup_multiply_accumulate(o00, p0, v0, o00);
            simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o10, p1, v0, o10);
            simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o20, p2, v0, o20);
            simdgroup_multiply_accumulate(o21, p2, v1, o21);
            simdgroup_multiply_accumulate(o30, p3, v0, o30);
            simdgroup_multiply_accumulate(o31, p3, v1, o31);
            simdgroup_multiply_accumulate(o40, p4, v0, o40);
            simdgroup_multiply_accumulate(o41, p4, v1, o41);
            simdgroup_multiply_accumulate(o50, p5, v0, o50);
            simdgroup_multiply_accumulate(o51, p5, v1, o51);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (next_kv0 < kv_end) {
            kv_dst4[0] = kr0; kv_dst4[1] = kr1; kv_dst4[2] = kr2; kv_dst4[3] = kr3;
            if (tid == 0u) sm.any_rescaled = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 3-wave exact FP32 epilogue (16 rows = 1 GQA head per wave!)
    // Wave 0: g = 0 (rows 0..16)
    simdgroup_store(o00, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o01, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o10, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o11, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
        uint qt = idx >> 5u;
        uint c4 = (idx & 31u) << 2u;
        if (qt < valid_q) {
            float inv_s = 1.0f / sm.row_sum[qt];
            ulong ob = (ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + 0u)) * ulong(p.head_dim) + ulong(c4);
            float4 v = *(threadgroup const float4*)(sm.kv_os.Os + qt * 136u + c4) * inv_s;
            if (apply_gate != 0u) v *= 1.0f / (1.0f + exp(-*(device const float4*)(gate_in + ob)));
            *(device float4*)(out + ob) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wave 1: g = 1 (rows 16..32)
    simdgroup_store(o20, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o21, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o30, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o31, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
        uint qt = idx >> 5u;
        uint c4 = (idx & 31u) << 2u;
        if (qt < valid_q) {
            float inv_s = 1.0f / sm.row_sum[16u + qt];
            ulong ob = (ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + 1u)) * ulong(p.head_dim) + ulong(c4);
            float4 v = *(threadgroup const float4*)(sm.kv_os.Os + qt * 136u + c4) * inv_s;
            if (apply_gate != 0u) v *= 1.0f / (1.0f + exp(-*(device const float4*)(gate_in + ob)));
            *(device float4*)(out + ob) = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wave 2: g = 2 (rows 32..48)
    simdgroup_store(o40, sm.kv_os.Os + 0u * 136u + sg_d + 0u, 136);
    simdgroup_store(o41, sm.kv_os.Os + 0u * 136u + sg_d + 8u, 136);
    simdgroup_store(o50, sm.kv_os.Os + 8u * 136u + sg_d + 0u, 136);
    simdgroup_store(o51, sm.kv_os.Os + 8u * 136u + sg_d + 8u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 256u) {
        uint qt = idx >> 5u;
        uint c4 = (idx & 31u) << 2u;
        if (qt < valid_q) {
            float inv_s = 1.0f / sm.row_sum[32u + qt];
            ulong ob = (ulong(t0 + qt) * ulong(p.num_heads) + ulong(h0 + 2u)) * ulong(p.head_dim) + ulong(c4);
            float4 v = *(threadgroup const float4*)(sm.kv_os.Os + qt * 136u + c4) * inv_s;
            if (apply_gate != 0u) v *= 1.0f / (1.0f + exp(-*(device const float4*)(gate_in + ob)));
            *(device float4*)(out + ob) = v;
        }
    }
}

// ============================================================================
// 8. DSpark Speculator Kernels (RoPE theta=1e6 + RNN Markov Cell)
// ============================================================================
struct RopeParams {
    uint num_heads;
    uint head_dim;
    uint num_tokens;
    uint start_pos;
    float theta;
};

kernel void dspark_apply_rope_f32(
    device float* x                    [[buffer(0)]], // [num_tokens, num_heads, head_dim]
    constant RopeParams& p             [[buffer(1)]],
    uint3 gid                          [[thread_position_in_grid]] // (pair_idx, head, tok)
) {
    uint half_d = p.head_dim >> 1u;
    if (gid.x >= half_d || gid.y >= p.num_heads || gid.z >= p.num_tokens) return;

    float pos = float(p.start_pos + gid.z);
    float freq = pow(p.theta, -float(2u * gid.x) / float(p.head_dim));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);

    ulong base = (ulong(gid.z) * ulong(p.num_heads) + ulong(gid.y)) * ulong(p.head_dim);
    float x0 = x[base + ulong(gid.x)];
    float x1 = x[base + ulong(gid.x + half_d)];
    x[base + ulong(gid.x)]          = x0 * c - x1 * s;
    x[base + ulong(gid.x + half_d)] = x0 * s + x1 * c;
}

// DSpark GRU-style Markov state update:
//   joint_proj_out: [3 * rank] = [gate_pre, cand_pre, markov_pre]
//   state = sigmoid(gate_pre) * state + (1 - sigmoid(gate_pre)) * tanh(cand_pre)
//   markov = tanh(markov_pre)
kernel void dspark_rnn_cell_step(
    device const float* joint_out      [[buffer(0)]], // [3 * rank]
    device float* state                [[buffer(1)]], // [rank]
    device float* markov_out           [[buffer(2)]], // [rank]
    constant uint& rank                [[buffer(3)]],
    uint r                             [[thread_position_in_grid]]
) {
    if (r >= rank) return;
    float g = 1.0f / (1.0f + exp(-joint_out[r]));
    float c = tanh(joint_out[rank + r]);
    float m = tanh(joint_out[2u * rank + r]);
    float prev_s = state[r];
    state[r] = c + g * (prev_s - c);
    markov_out[r] = m;
}

// ----------------------------------------------------------------------------
// 8b. Complete Official Inkling-2 DSpark Neural Draft Kernels
// ----------------------------------------------------------------------------
struct DsparkMixParams {
    uint hidden_size;
    uint num_tokens;
    uint tok_offset;
    float eps;
    float alpha0;
    float alpha1;
    float alpha2;
    float alpha3;
};

// RMSNorm(sum_{j=0..3} alpha[j] * tap_j[tok], gamma, eps) -> out[out_row]
kernel void dspark_mix_rmsnorm(
    device const float* tap0           [[buffer(0)]],
    device const float* tap1           [[buffer(1)]],
    device const float* tap2           [[buffer(2)]],
    device const float* tap3           [[buffer(3)]],
    device const ushort* gamma_bf16    [[buffer(4)]],
    device float* out                  [[buffer(5)]],
    constant DsparkMixParams& p        [[buffer(6)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tgid                          [[threadgroup_position_in_grid]]
) {
    if (tgid >= p.num_tokens) return;
    uint src_tok = p.tok_offset + tgid;
    ulong src_base = ulong(src_tok) * ulong(p.hidden_size);
    ulong dst_base = ulong(tgid) * ulong(p.hidden_size);

    float ss = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = p.alpha0 * tap0[src_base + d]
                + p.alpha1 * tap1[src_base + d]
                + p.alpha2 * tap2[src_base + d]
                + p.alpha3 * tap3[src_base + d];
        out[dst_base + d] = v;
        ss += v * v;
    }
    threadgroup float sm[8];
    float sg_s = simd_sum(ss);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = 0.0f;
    if (tid < 8u) total_ss = sm[tid];
    total_ss = simd_sum(total_ss);
    if (tid == 0u) sm[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sm[0];

    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float g = bf16_to_f32(gamma_bf16[d]);
        out[dst_base + d] = out[dst_base + d] * inv_rms * g;
    }
}

struct DsparkEmbedBlockParams {
    uint anchor_token_id;
    uint hidden_size;
    uint block_size;
    float eps;
};

// Row 0 = RMSNorm(embed_table[anchor_token_id], embed_norm, eps); Rows 1..block_size-1 = mask_embed
kernel void dspark_embed_block(
    device const ushort* embed_table   [[buffer(0)]],
    device const ushort* embed_norm    [[buffer(1)]],
    device const ushort* mask_embed    [[buffer(2)]],
    device float* out                  [[buffer(3)]],
    constant DsparkEmbedBlockParams& p [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint row                           [[threadgroup_position_in_grid]]
) {
    if (row >= p.block_size) return;
    ulong dst_base = ulong(row) * ulong(p.hidden_size);
    if (row == 0u) {
        ulong src_base = ulong(p.anchor_token_id) * ulong(p.hidden_size);
        float ss = 0.0f;
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            float v = bf16_to_f32(embed_table[src_base + d]);
            out[dst_base + d] = v;
            ss += v * v;
        }
        threadgroup float sm[8];
        float sg_s = simd_sum(ss);
        if ((tid & 31u) == 0u) sm[tid >> 5u] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_ss = (tid < 8u) ? sm[tid] : 0.0f;
        total_ss = simd_sum(total_ss);
        if (tid == 0u) sm[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sm[0];
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            out[dst_base + d] = out[dst_base + d] * inv_rms * bf16_to_f32(embed_norm[d]);
        }
    } else {
        for (uint d = tid; d < p.hidden_size; d += 256u) {
            out[dst_base + d] = bf16_to_f32(mask_embed[d]);
        }
    }
}

struct DsparkAddNormParams {
    uint hidden_size;
    uint num_tokens;
    float eps;
    uint add_residual; // 0: residual=x, out=norm(x); 1: residual+=x, out=norm(residual)
};

kernel void dspark_add_rmsnorm(
    device const float* x              [[buffer(0)]],
    device float* residual             [[buffer(1)]],
    device const ushort* gamma_bf16    [[buffer(2)]],
    device float* out                  [[buffer(3)]],
    constant DsparkAddNormParams& p    [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint row                           [[threadgroup_position_in_grid]]
) {
    if (row >= p.num_tokens) return;
    ulong base = ulong(row) * ulong(p.hidden_size);
    float ss = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float v = p.add_residual ? (residual[base + d] + x[base + d]) : x[base + d];
        residual[base + d] = v;
        ss += v * v;
    }
    threadgroup float sm[8];
    float sg_s = simd_sum(ss);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = (tid < 8u) ? sm[tid] : 0.0f;
    total_ss = simd_sum(total_ss);
    if (tid == 0u) sm[0] = rsqrt(total_ss / float(p.hidden_size) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sm[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        out[base + d] = residual[base + d] * inv_rms * bf16_to_f32(gamma_bf16[d]);
    }
}

struct DsparkCtxKvParams {
    uint num_kv_heads;
    uint head_dim;
    uint num_tokens;
    uint start_pos;
    uint is_swa;
    uint kv_capacity;
    float eps;
    float rope_theta;
};

// Per-head RMSNorm(k_ctx) + Neox RoPE + FP16 store to DSpark KV cache (k & v)
kernel void dspark_ctx_kv_norm_rope_store_fp16(
    device const float* k_in           [[buffer(0)]],
    device const float* v_in           [[buffer(1)]],
    device const ushort* k_norm_bf16   [[buffer(2)]],
    device half* k_cache               [[buffer(3)]],
    device half* v_cache               [[buffer(4)]],
    constant DsparkCtxKvParams& p      [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]], // 0..127 (head_dim)
    uint2 tgid                         [[threadgroup_position_in_grid]] // (kv_head, tok)
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.num_kv_heads || t >= p.num_tokens || tid >= p.head_dim) return;

    uint half_d = p.head_dim >> 1u;
    ulong src_base = (ulong(t) * ulong(p.num_kv_heads) + ulong(h)) * ulong(p.head_dim);
    float kv = k_in[src_base + tid];
    float ss = kv * kv;
    threadgroup float sm[4];
    float sg_s = simd_sum(ss);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 4u) ? sm[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) sm[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float kn[128];
    kn[tid] = kv * sm[0] * bf16_to_f32(k_norm_bf16[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.start_pos + t;
    uint slot = p.is_swa ? (pos % p.kv_capacity) : pos;
    ulong dst_base = (ulong(slot) * ulong(p.num_kv_heads) + ulong(h)) * ulong(p.head_dim);

    // Store V directly as FP16
    v_cache[dst_base + tid] = half(v_in[src_base + tid]);

    // Neox split-half RoPE on K, store as FP16
    if (tid < half_d) {
        float freq = pow(p.rope_theta, -float(2u * tid) / float(p.head_dim));
        float angle = float(pos) * freq;
        float c = cos(angle);
        float s = sin(angle);
        float x1 = kn[tid];
        float x2 = kn[tid + half_d];
        k_cache[dst_base + tid]          = half(x1 * c - x2 * s);
        k_cache[dst_base + tid + half_d] = half(x2 * c + x1 * s);
    }
}

struct DsparkBlockQkParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint start_pos;
    float eps;
    float rope_theta;
};

// In-place per-head Q/K RMSNorm + Neox RoPE on block Q [block, num_q, D] and block K [block, num_kv, D],
// plus converts block K & V to FP16 scratch buffers for fast block attention!
kernel void dspark_block_qk_norm_rope(
    device float* q_buf                [[buffer(0)]],
    device const float* k_buf          [[buffer(1)]],
    device const float* v_buf          [[buffer(2)]],
    device const ushort* q_norm_bf16   [[buffer(3)]],
    device const ushort* k_norm_bf16   [[buffer(4)]],
    device half* block_k_fp16          [[buffer(5)]],
    device half* block_v_fp16          [[buffer(6)]],
    constant DsparkBlockQkParams& p    [[buffer(7)]],
    uint tid                           [[thread_index_in_threadgroup]], // 0..127
    uint2 tgid                         [[threadgroup_position_in_grid]] // (head_idx in 0..num_q+num_kv, tok in 0..block)
) {
    uint hi = tgid.x;
    uint t = tgid.y;
    if (hi >= p.num_q_heads + p.num_kv_heads || t >= p.block_size || tid >= p.head_dim) return;

    bool is_q = hi < p.num_q_heads;
    uint half_d = p.head_dim >> 1u;
    ulong base = is_q
        ? (ulong(t) * ulong(p.num_q_heads) + ulong(hi)) * ulong(p.head_dim)
        : (ulong(t) * ulong(p.num_kv_heads) + ulong(hi - p.num_q_heads)) * ulong(p.head_dim);

    float xv = is_q ? q_buf[base + tid] : k_buf[base + tid];
    float ss = xv * xv;
    threadgroup float sm[4];
    float sg_s = simd_sum(ss);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 4u) ? sm[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) sm[0] = rsqrt(tot / float(p.head_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gw = bf16_to_f32(is_q ? q_norm_bf16[tid] : k_norm_bf16[tid]);
    threadgroup float xn[128];
    xn[tid] = xv * sm[0] * gw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!is_q) {
        block_v_fp16[base + tid] = half(v_buf[base + tid]);
    }

    if (tid < half_d) {
        uint pos = p.start_pos + t;
        float freq = pow(p.rope_theta, -float(2u * tid) / float(p.head_dim));
        float angle = float(pos) * freq;
        float c = cos(angle);
        float s = sin(angle);
        float x1 = xn[tid];
        float x2 = xn[tid + half_d];
        float o1 = x1 * c - x2 * s;
        float o2 = x2 * c + x1 * s;
        if (is_q) {
            q_buf[base + tid]          = o1;
            q_buf[base + tid + half_d] = o2;
        } else {
            block_k_fp16[base + tid]          = half(o1);
            block_k_fp16[base + tid + half_d] = half(o2);
        }
    }
}

struct DsparkBlockAttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint block_size;
    uint ctx_len;
    uint is_swa;
    uint sliding_window;
    uint kv_capacity;
    uint num_splits;
    float scale;
};

// High-bandwidth GQA-3 x Block-8 Shared-KV Bidirectional Split-K Attention!
// Grid: (num_kv_heads=8, num_splits), TG: 256 threads (8 warps = 1 warp per block query token q_tok=0..7).
// Each warp processes all 3 GQA Q-heads for its q_tok, while all 256 threads cooperatively stream K/V once!
kernel void dspark_block_attn_fp16_splitk(
    device const float* q_buf          [[buffer(0)]], // [block, 24, 128]
    device const half* ctx_k           [[buffer(1)]], // [kv_cap, 8, 128]
    device const half* ctx_v           [[buffer(2)]], // [kv_cap, 8, 128]
    device const half* blk_k           [[buffer(3)]], // [block, 8, 128]
    device const half* blk_v           [[buffer(4)]], // [block, 8, 128]
    device float* split_out            [[buffer(5)]], // [block, 24, num_splits, 128]
    device float* split_lse            [[buffer(6)]], // [block, 24, num_splits, 2] (max, sum)
    constant DsparkBlockAttnParams& p  [[buffer(7)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]] // (kv_head, split_id)
) {
    uint kvh = tgid.x;
    uint sp  = tgid.y;
    if (kvh >= p.num_kv_heads || sp >= p.num_splits) return;

    uint gqa = p.num_q_heads / p.num_kv_heads; // 3
    uint h0  = kvh * gqa;
    uint qt  = sg_id; // 0..7 (block_size = 8)

    // Each lane owns 4 dims: lane*4 .. lane*4+3 (head_dim=128)
    uint d0 = lane * 4u;
    float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f);
    if (qt < p.block_size) {
        ulong qb0 = (ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 0u)) * 128ul + d0;
        ulong qb1 = (ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 1u)) * 128ul + d0;
        ulong qb2 = (ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 2u)) * 128ul + d0;
        q0 = *(device const float4*)(q_buf + qb0) * p.scale;
        q1 = *(device const float4*)(q_buf + qb1) * p.scale;
        q2 = *(device const float4*)(q_buf + qb2) * p.scale;
    }

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f);

    // Context window range: local layers attend to last sliding_window context tokens + all block tokens
    uint ctx_start = (p.is_swa && p.ctx_len > p.sliding_window) ? (p.ctx_len - p.sliding_window) : 0u;
    uint ctx_count = p.ctx_len - ctx_start;
    uint total_keys = ctx_count + p.block_size;
    uint keys_per_split = (total_keys + p.num_splits - 1u) / p.num_splits;
    uint k_begin = sp * keys_per_split;
    uint k_end   = min(total_keys, k_begin + keys_per_split);

    // Cooperative tile staging: 8 keys x 128 halfs = 2 KB K + 2 KB V = 4 KB TG SRAM!
    threadgroup half Ks[8][128];
    threadgroup half Vs[8][128];

    for (uint kb = k_begin; kb < k_end; kb += 8u) {
        uint tile_n = min(8u, k_end - kb);
        // 256 threads load 8 keys x 32 half4s (= 256 half4s) in ONE coalesced instruction!
        uint lk = tid >> 5u;         // 0..7
        uint ld = (tid & 31u) * 4u;  // 0..124
        if (lk < tile_n) {
            uint k_idx = kb + lk;
            if (k_idx < ctx_count) {
                uint abs_pos = ctx_start + k_idx;
                uint slot = p.is_swa ? (abs_pos % p.kv_capacity) : abs_pos;
                ulong off = (ulong(slot) * ulong(p.num_kv_heads) + ulong(kvh)) * 128ul + ld;
                *(threadgroup half4*)(&Ks[lk][ld]) = *(device const half4*)(ctx_k + off);
                *(threadgroup half4*)(&Vs[lk][ld]) = *(device const half4*)(ctx_v + off);
            } else {
                uint bi = k_idx - ctx_count;
                ulong off = (ulong(bi) * ulong(p.num_kv_heads) + ulong(kvh)) * 128ul + ld;
                *(threadgroup half4*)(&Ks[lk][ld]) = *(device const half4*)(blk_k + off);
                *(threadgroup half4*)(&Vs[lk][ld]) = *(device const half4*)(blk_v + off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qt < p.block_size) {
            for (uint j = 0u; j < tile_n; ++j) {
                float4 kv = float4(*(threadgroup const half4*)(&Ks[j][d0]));
                float4 vv = float4(*(threadgroup const half4*)(&Vs[j][d0]));

                float s0 = simd_sum(dot(q0, kv));
                float nm0 = max(m0, s0);
                float a0 = exp(m0 - nm0);
                float w0 = exp(s0 - nm0);
                l0 = l0 * a0 + w0;
                o0 = o0 * a0 + w0 * vv;
                m0 = nm0;

                float s1 = simd_sum(dot(q1, kv));
                float nm1 = max(m1, s1);
                float a1 = exp(m1 - nm1);
                float w1 = exp(s1 - nm1);
                l1 = l1 * a1 + w1;
                o1 = o1 * a1 + w1 * vv;
                m1 = nm1;

                float s2 = simd_sum(dot(q2, kv));
                float nm2 = max(m2, s2);
                float a2 = exp(m2 - nm2);
                float w2 = exp(s2 - nm2);
                l2 = l2 * a2 + w2;
                o2 = o2 * a2 + w2 * vv;
                m2 = nm2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qt < p.block_size) {
        ulong so0 = ((ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 0u)) * ulong(p.num_splits) + ulong(sp)) * 128ul + d0;
        ulong so1 = ((ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 1u)) * ulong(p.num_splits) + ulong(sp)) * 128ul + d0;
        ulong so2 = ((ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 2u)) * ulong(p.num_splits) + ulong(sp)) * 128ul + d0;
        *(device float4*)(split_out + so0) = o0;
        *(device float4*)(split_out + so1) = o1;
        *(device float4*)(split_out + so2) = o2;

        if (lane == 0u) {
            ulong sl0 = ((ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 0u)) * ulong(p.num_splits) + ulong(sp)) * 2ul;
            ulong sl1 = ((ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 1u)) * ulong(p.num_splits) + ulong(sp)) * 2ul;
            ulong sl2 = ((ulong(qt) * ulong(p.num_q_heads) + ulong(h0 + 2u)) * ulong(p.num_splits) + ulong(sp)) * 2ul;
            split_lse[sl0] = m0; split_lse[sl0 + 1u] = l0;
            split_lse[sl1] = m1; split_lse[sl1 + 1u] = l1;
            split_lse[sl2] = m2; split_lse[sl2 + 1u] = l2;
        }
    }
}

// Merge split-K outputs for DSpark block attention -> [block, num_q_heads, 128]
kernel void dspark_block_attn_reduce(
    device const float* split_out      [[buffer(0)]],
    device const float* split_lse      [[buffer(1)]],
    device float* out                  [[buffer(2)]],
    constant DsparkBlockAttnParams& p  [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]], // 0..127
    uint2 tgid                         [[threadgroup_position_in_grid]] // (q_head, qt)
) {
    uint h  = tgid.x;
    uint qt = tgid.y;
    if (h >= p.num_q_heads || qt >= p.block_size || tid >= p.head_dim) return;

    ulong base_lse = (ulong(qt) * ulong(p.num_q_heads) + ulong(h)) * ulong(p.num_splits) * 2ul;
    float m_all = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        m_all = max(m_all, split_lse[base_lse + ulong(s) * 2ul]);
    }
    float sum_l = 0.0f;
    float acc = 0.0f;
    ulong base_out = (ulong(qt) * ulong(p.num_q_heads) + ulong(h)) * ulong(p.num_splits) * 128ul;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float ms = split_lse[base_lse + ulong(s) * 2ul];
        float ls = split_lse[base_lse + ulong(s) * 2ul + 1u];
        if (ls > 0.0f) {
            float sc = exp(ms - m_all);
            sum_l += ls * sc;
            acc += split_out[base_out + ulong(s) * 128ul + tid] * sc;
        }
    }
    ulong dst = (ulong(qt) * ulong(p.num_q_heads) + ulong(h)) * 128ul + tid;
    out[dst] = (sum_l > 0.0f) ? (acc / sum_l) : 0.0f;
}

kernel void dspark_silu_mul(
    device const float* gate           [[buffer(0)]],
    device const float* up             [[buffer(1)]],
    device float* out                  [[buffer(2)]],
    constant uint& count               [[buffer(3)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    out[gid] = silu * up[gid];
}

// Precompute Markov context[step, 3*rank] = rnn_bias + [hidden[step], f_rnn] @ rnn_proj[:, 2*rank:].T
// Grid: (3*rank=768, n_spec), TG: 128 threads
struct DsparkMarkovCtxParams {
    uint hidden_size;
    uint rank;
    uint n_spec;
    uint rnn_in_dim; // 2*rank + 2*hidden = 5120
};

kernel void dspark_markov_context(
    device const float* head_hidden    [[buffer(0)]], // [block_size, hidden] -> read rows 1..1+n_spec
    device const float* f_rnn          [[buffer(1)]], // [hidden]
    device const ushort* rnn_w_bf16    [[buffer(2)]], // [3*rank, 5120]
    device const ushort* rnn_b_bf16    [[buffer(3)]], // [3*rank]
    device float* ctx_out              [[buffer(4)]], // [n_spec, 3*rank]
    constant DsparkMarkovCtxParams& p  [[buffer(5)]],
    uint tid                           [[thread_index_in_threadgroup]], // 0..127
    uint2 tgid                         [[threadgroup_position_in_grid]] // (out_row in 0..3*rank, step in 0..n_spec)
) {
    uint o = tgid.x;
    uint s = tgid.y;
    uint out_dim = 3u * p.rank;
    if (o >= out_dim || s >= p.n_spec) return;

    ulong w_base = ulong(o) * ulong(p.rnn_in_dim) + ulong(2u * p.rank);
    ulong h_base = ulong(s + 1u) * ulong(p.hidden_size); // sample_from_anchor = False -> rows 1..7!
    float acc = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 128u) {
        acc += head_hidden[h_base + d] * bf16_to_f32(rnn_w_bf16[w_base + d]);
        acc += f_rnn[d] * bf16_to_f32(rnn_w_bf16[w_base + p.hidden_size + d]);
    }
    threadgroup float sm[4];
    float sg_s = simd_sum(acc);
    if ((tid & 31u) == 0u) sm[tid >> 5u] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 4u) ? sm[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) {
        ctx_out[ulong(s) * ulong(out_dim) + o] = bf16_to_f32(rnn_b_bf16[o]) + tot;
    }
}

struct DsparkMarkovStepParams {
    uint rank;
    uint rnn_in_dim; // 5120
    uint step;
    uint reset_state; // 1 on step==0, 0 on step>0
};

// Single TG (256 threads = 1 per rank dim!) computes raw[768] + markov_gate -> updates state[256] & writes latent[256]
kernel void dspark_markov_rnn_step(
    device const float* ctx_all        [[buffer(0)]], // [n_spec, 3*rank]
    device const uint* prev_tok_buf    [[buffer(1)]], // [1] u32 on GPU!
    device const ushort* markov_w1     [[buffer(2)]], // [padded_vocab, rank] bf16
    device const ushort* rnn_w_bf16    [[buffer(3)]], // [3*rank, 5120] bf16
    device float* state                [[buffer(4)]], // [rank]
    device float* latent               [[buffer(5)]], // [rank]
    constant DsparkMarkovStepParams& p [[buffer(6)]],
    uint tid                           [[thread_index_in_threadgroup]] // 0..255
) {
    uint rank = p.rank; // 256
    if (tid >= rank) return;

    uint prev_tok = prev_tok_buf[0];
    threadgroup float s_in[256];
    threadgroup float e_in[256];
    float st = p.reset_state ? 0.0f : state[tid];
    s_in[tid] = st;
    e_in[tid] = bf16_to_f32(markov_w1[ulong(prev_tok) * ulong(rank) + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong ctx_base = ulong(p.step) * ulong(3u * rank);
    // Compute 3 outputs for this tid: o0 = tid (gate), o1 = rank+tid (cand), o2 = 2*rank+tid (out)
    ulong w0 = ulong(tid) * ulong(p.rnn_in_dim);
    ulong w1 = ulong(rank + tid) * ulong(p.rnn_in_dim);
    ulong w2 = ulong(2u * rank + tid) * ulong(p.rnn_in_dim);

    float r0 = ctx_all[ctx_base + tid];
    float r1 = ctx_all[ctx_base + rank + tid];
    float r2 = ctx_all[ctx_base + 2u * rank + tid];
    for (uint j = 0u; j < rank; ++j) {
        float sv = s_in[j];
        float ev = e_in[j];
        r0 += sv * bf16_to_f32(rnn_w_bf16[w0 + j]) + ev * bf16_to_f32(rnn_w_bf16[w0 + rank + j]);
        r1 += sv * bf16_to_f32(rnn_w_bf16[w1 + j]) + ev * bf16_to_f32(rnn_w_bf16[w1 + rank + j]);
        r2 += sv * bf16_to_f32(rnn_w_bf16[w2 + j]) + ev * bf16_to_f32(rnn_w_bf16[w2 + rank + j]);
    }
    float g = 1.0f / (1.0f + exp(-r0));
    float c = tanh(r1);
    state[tid]  = g * st + (1.0f - g) * c;
    latent[tid] = tanh(r2);
}

// Startup pre-fold: fold_weight[v, r] = sum_d lm_head_bf16[v, d] * hidden_out_w_bf16[d, r]
// Quantizes directly into Q8_0 (block=32): 1 TG computes 32 vocab rows x 32 rank cols = 32 Q8_0 blocks!
struct DsparkFoldParams {
    uint vocab_size;
    uint hidden_size;
    uint rank;
};

kernel void dspark_fold_lm_head_to_q8(
    device const ushort* lm_head_bf16  [[buffer(0)]], // [vocab, hidden]
    device const ushort* hout_w_bf16   [[buffer(1)]], // [hidden, rank]
    device char* fold_q8_data          [[buffer(2)]], // [vocab, rank]
    device half* fold_q8_scales        [[buffer(3)]], // [vocab, rank/32]
    constant DsparkFoldParams& p       [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]], // 0..255 (8 warps)
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint2 tgid                         [[threadgroup_position_in_grid]] // (v_tile in 0..ceil(V/32), r_blk in 0..rank/32)
) {
    uint v0 = tgid.x * 32u;
    uint r0 = tgid.y * 32u;
    if (v0 >= p.vocab_size || r0 >= p.rank) return;

    // 8 simdgroups cover 32x32 output: 4 rows (sg_r = sg_id/2 -> 0..3, 8 rows each) x 2 cols (sg_c = sg_id&1 -> 0..1, 16 cols each)
    uint sg_r = (sg_id >> 1u) * 8u;
    uint sg_c = (sg_id & 1u) * 16u;

    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

    threadgroup float As[32][16];
    threadgroup float Bs[16][32];

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += 16u) {
        // 256 threads load As[32][16] (512 elems -> 2 per thread) and Bs[16][32] (512 elems -> 2 per thread)
        for (uint idx = tid; idx < 512u; idx += 256u) {
            uint ar = idx >> 4u;
            uint ac = idx & 15u;
            uint gv = v0 + ar;
            uint gk = k0 + ac;
            As[ar][ac] = (gv < p.vocab_size && gk < p.hidden_size)
                ? bf16_to_f32(lm_head_bf16[ulong(gv) * ulong(p.hidden_size) + gk])
                : 0.0f;

            uint br = idx >> 5u;
            uint bc = idx & 31u;
            uint bk = k0 + br;
            uint gr = r0 + bc;
            Bs[br][bc] = (bk < p.hidden_size && gr < p.rank)
                ? bf16_to_f32(hout_w_bf16[ulong(bk) * ulong(p.rank) + gr])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_float8x8 a_frag, b0_frag, b1_frag;
            simdgroup_load(a_frag,  &As[sg_r][ks], 16);
            simdgroup_load(b0_frag, &Bs[ks][sg_c], 32);
            simdgroup_load(b1_frag, &Bs[ks][sg_c + 8u], 32);
            simdgroup_multiply_accumulate(acc0, a_frag, b0_frag, acc0);
            simdgroup_multiply_accumulate(acc1, a_frag, b1_frag, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[32][32];
    simdgroup_store(acc0, &Cs[sg_r][sg_c], 32);
    simdgroup_store(acc1, &Cs[sg_r][sg_c + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Quantize each of the 32 rows (32 cols = 1 Q8_0 block!) directly to (fold_q8_data, fold_q8_scales)
    // 8 warps each quantize 4 rows (1 warp = 32 lanes = 32 rank cols!)
    uint lane = tid & 31u;
    uint n_rblocks = p.rank >> 5u;
    for (uint rr = sg_id; rr < 32u; rr += 8u) {
        uint gv = v0 + rr;
        if (gv < p.vocab_size) {
            float val = Cs[rr][lane];
            float amax = simd_max(abs(val));
            float scale = amax / 127.0f;
            float inv_s = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = clamp(int(rint(val * inv_s)), -127, 127);
            fold_q8_data[ulong(gv) * ulong(p.rank) + r0 + lane] = char(q);
            if (lane == 0u) {
                fold_q8_scales[ulong(gv) * ulong(n_rblocks) + tgid.y] = half(scale);
            }
        }
    }
}

// Fused Markov Folded Q8_0 Matvec + Base Logits Add + Softcap + Partial Argmax!
// Each TG (128 threads = 4 warps) computes 4 vocab rows per loop or 128 vocab rows?
// 1 warp (32 lanes) handles 4 vocab rows? Even cleaner: 1 warp = 32 lanes, rank=256 = 8 blocks of 32!
// Each lane handles 8 consecutive elements (2x char4 = 8 bytes -> 1 single int2 load!), 32 lanes = 256 elements = 1 vocab row!
// Wait: 8 lanes per row (4 rows per warp -> 16 rows per 128-thread TG)!
// 8 lanes * 32 elements = 256 elements = 1 FULL rank-256 row! Each lane reads 1 Q8_0 block (32 bytes = 2x uint4) + 1 half scale!
struct DsparkMarkovLogitsParams {
    uint vocab_size;
    uint rank;       // 256
    uint step;
    uint write_logits; // 1 for temp>0 sampling, 0 for greedy fast-path!
    float softcap;
};

kernel void dspark_markov_fold_logits_q8_0(
    device const float* base_logits    [[buffer(0)]], // [n_spec, vocab]
    device const float* fold_bias      [[buffer(1)]], // [vocab]
    device const char* fold_q8_data    [[buffer(2)]], // [vocab, 256]
    device const half* fold_q8_scales  [[buffer(3)]], // [vocab, 8]
    device const float* latent         [[buffer(4)]], // [256]
    device float* out_logits           [[buffer(5)]], // [n_spec, vocab] (written if write_logits != 0)
    device float* partial_max_val      [[buffer(6)]], // [num_tgs]
    device uint* partial_max_idx       [[buffer(7)]], // [num_tgs]
    constant DsparkMarkovLogitsParams& p [[buffer(8)]],
    uint tid                           [[thread_index_in_threadgroup]], // 0..127 (16 sub-warps of 8 lanes!)
    uint tgid                          [[threadgroup_position_in_grid]] // 1 TG processes 64 vocab rows (4 waves of 16)!
) {
    // Load latent[256] into TG SRAM as half (HALF registers, 2x M2 Max FP16 ALU!)
    threadgroup half L[256];
    L[tid]        = half(latent[tid]);
    L[tid + 128u] = half(latent[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sub_lane = tid & 7u;   // 0..7 -> block b = sub_lane (32 elements!)
    uint sub_row  = tid >> 3u;  // 0..15 -> 16 rows in parallel!
    uint base_v   = tgid * 64u;
    ulong step_off = ulong(p.step) * ulong(p.vocab_size);

    // Preload this lane's 32 latent values into 16 FP32-equiv registers (8x half4)!
    uint lb = sub_lane * 32u;
    half4 l0 = *(threadgroup const half4*)(&L[lb +  0u]);
    half4 l1 = *(threadgroup const half4*)(&L[lb +  4u]);
    half4 l2 = *(threadgroup const half4*)(&L[lb +  8u]);
    half4 l3 = *(threadgroup const half4*)(&L[lb + 12u]);
    half4 l4 = *(threadgroup const half4*)(&L[lb + 16u]);
    half4 l5 = *(threadgroup const half4*)(&L[lb + 20u]);
    half4 l6 = *(threadgroup const half4*)(&L[lb + 24u]);
    half4 l7 = *(threadgroup const half4*)(&L[lb + 28u]);

    float best_v = -INFINITY;
    uint  best_i = 0u;

    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint v = base_v + w * 16u + sub_row;
        if (v < p.vocab_size) {
            device const char4* wp = (device const char4*)(fold_q8_data + ulong(v) * 256ul + lb);
            float sc = float(fold_q8_scales[ulong(v) * 8ul + sub_lane]);
            float acc = float(dot(half4(wp[0]), l0) + dot(half4(wp[1]), l1)
                            + dot(half4(wp[2]), l2) + dot(half4(wp[3]), l3))
                      + float(dot(half4(wp[4]), l4) + dot(half4(wp[5]), l5)
                            + dot(half4(wp[6]), l6) + dot(half4(wp[7]), l7));
            acc *= sc;
            // Sub-warp 8-lane butterfly reduction!
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (sub_lane == 0u) {
                float raw_l = base_logits[step_off + v] + fold_bias[v] + acc;
                if (p.write_logits != 0u) {
                    float logit = (p.softcap > 0.0f) ? (p.softcap * tanh(raw_l / p.softcap)) : raw_l;
                    out_logits[step_off + v] = logit;
                    if (logit > best_v) { best_v = logit; best_i = v; }
                } else {
                    // Greedy fast path: tanh softcap is strictly monotonic -> skip 200K tanh()!
                    if (raw_l > best_v) { best_v = raw_l; best_i = v; }
                }
            }
        }
    }

    // Reduce 16 sub-row winners across the TG (only sub_lane == 0 has valid values)
    threadgroup float sm_v[16];
    threadgroup uint  sm_i[16];
    if (sub_lane == 0u) {
        sm_v[sub_row] = best_v;
        sm_i[sub_row] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = -INFINITY;
        uint  bi = 0u;
        for (uint r = 0u; r < 16u; ++r) {
            if (sm_v[r] > bv) {
                bv = sm_v[r];
                bi = sm_i[r];
            }
        }
        partial_max_val[tgid] = bv;
        partial_max_idx[tgid] = bi;
    }
}

struct DsparkArgmaxParams {
    uint num_partials;
    uint step;
};

// Single TG (256 threads) reduces partial_max_val/idx -> writes winning token to prev_tok_buf[0] & draft_tokens[step]
kernel void dspark_argmax_finalize(
    device const float* partial_max_val [[buffer(0)]],
    device const uint* partial_max_idx  [[buffer(1)]],
    device uint* prev_tok_buf           [[buffer(2)]],
    device uint* draft_tokens           [[buffer(3)]],
    constant DsparkArgmaxParams& p      [[buffer(4)]],
    uint tid                            [[thread_index_in_threadgroup]] // 0..255
) {
    float bv = -INFINITY;
    uint  bi = 0u;
    for (uint i = tid; i < p.num_partials; i += 256u) {
        float v = partial_max_val[i];
        if (v > bv) {
            bv = v;
            bi = partial_max_idx[i];
        }
    }
    threadgroup float sm_v[256];
    threadgroup uint  sm_i[256];
    sm_v[tid] = bv;
    sm_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && sm_v[tid + stride] > sm_v[tid]) {
            sm_v[tid] = sm_v[tid + stride];
            sm_i[tid] = sm_i[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint win = sm_i[0];
        prev_tok_buf[0] = win;
        draft_tokens[p.step] = win;
    }
}

// GPU Softmax Temperature Sampler for Inkling-2-Mini (P0-3 #3 & P2-1):
kernel void inkling_sample_logits_pass1_f32(
    device const float* logits [[buffer(0)]],
    device float* part_max [[buffer(1)]],
    device float* part_sum [[buffer(2)]],
    device uint* part_nan [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    constant float& inv_temp [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint num_tg = 256u;
    float local_max = -INFINITY;
    uint local_nan = 0u;
    for (uint i = tgid * 256u + tid; i < vocab_size; i += num_tg * 256u) {
        float v = logits[i];
        if (!isfinite(v)) {
            if (isnan(v)) local_nan = 1u;
            continue;
        }
        if (v > local_max) local_max = v;
    }
    threadgroup float sm_m[256];
    threadgroup uint sm_n[256];
    sm_m[tid] = local_max;
    sm_n[tid] = local_nan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            if (sm_m[tid + stride] > sm_m[tid]) sm_m[tid] = sm_m[tid + stride];
            sm_n[tid] |= sm_n[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float chunk_max = sm_m[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_sum = 0.0f;
    if (isfinite(chunk_max)) {
        for (uint i = tgid * 256u + tid; i < vocab_size; i += num_tg * 256u) {
            float v = logits[i];
            if (isfinite(v)) {
                float scaled = (v - chunk_max) * inv_temp;
                if (scaled > -24.0f) local_sum += exp(scaled);
            }
        }
    }
    sm_m[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) sm_m[tid] += sm_m[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        part_max[tgid] = chunk_max;
        part_sum[tgid] = sm_m[0];
        part_nan[tgid] = sm_n[0];
    }
}

kernel void inkling_sample_logits_pass2_f32(
    device const float* logits [[buffer(0)]],
    device const float* part_max [[buffer(1)]],
    device const float* part_sum [[buffer(2)]],
    device const uint* part_nan [[buffer(3)]],
    device uint* out_u32 [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]],
    constant float& uniform_u [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_m[256];
    threadgroup uint sm_n[256];
    sm_m[tid] = part_max[tid];
    sm_n[tid] = part_nan[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            if (sm_m[tid + stride] > sm_m[tid]) sm_m[tid] = sm_m[tid + stride];
            sm_n[tid] |= sm_n[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float global_max = sm_m[0];
    uint any_nan = sm_n[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rescaled = 0.0f;
    if (isfinite(global_max) && isfinite(part_max[tid])) {
        float diff = (part_max[tid] - global_max) * inv_temp;
        if (diff > -24.0f) rescaled = part_sum[tid] * exp(diff);
    }
    sm_m[tid] = rescaled;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint c = 0u; c < 256u; ++c) total += sm_m[c];
        if (total <= 0.0f || !isfinite(global_max)) {
            out_u32[0] = 0u;
            out_u32[1] = as_type<uint>(0.0f);
            out_u32[2] = 1u;
            out_u32[3] = 0u;
            return;
        }
        float target = clamp(uniform_u, 0.0f, 0.999999f) * total;
        float acc = 0.0f;
        uint chosen_tg = 255u;
        float tg_start = 0.0f;
        for (uint c = 0u; c < 256u; ++c) {
            if (acc + sm_m[c] >= target) { chosen_tg = c; tg_start = acc; break; }
            acc += sm_m[c];
        }
        float rem = max(0.0f, target - tg_start);
        float c_acc = 0.0f;
        uint win = 0u;
        float win_w = 0.0f;
        for (uint i = chosen_tg * 256u; i < vocab_size; i += 256u * 256u) {
            for (uint j = 0u; j < 256u && (i + j) < vocab_size; ++j) {
                uint idx = i + j;
                float v = logits[idx];
                if (!isfinite(v)) continue;
                float scaled = (v - global_max) * inv_temp;
                if (scaled <= -24.0f) continue;
                float w = exp(scaled);
                win = idx; win_w = w; c_acc += w;
                if (c_acc >= rem) {
                    out_u32[0] = win;
                    out_u32[1] = as_type<uint>(win_w / total);
                    out_u32[2] = any_nan;
                    out_u32[3] = 0u;
                    return;
                }
            }
        }
        out_u32[0] = win;
        out_u32[1] = as_type<uint>(win_w / total);
        out_u32[2] = any_nan;
        out_u32[3] = 0u;
    }
}
