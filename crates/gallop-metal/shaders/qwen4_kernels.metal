#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Gallop Qwen4-35B-A3B Metal 4 / MSL 3.2 Compute Kernels
// =============================================================================
// Covers:
//   1. MLX Affine 4-bit & 8-bit Embedding + Hyper-Connection Broadcast
//   2. MLX Affine 4-bit & 8-bit High-Bandwidth Matrix-Vector / Matrix-Matrix (BF16 scales/biases)
//   3. BF16 Matrix-Vector / Matrix-Matrix (MoE Router)
//   4. Grouped & Flat RMSNorm (optional 1+w fold)
//   5. Hyper-Connections (hc_count=4, hc_lowrank=256)
//   6. PLE Gating + General Dilated Depthwise Causal Conv1d
//   7. Fused FP32 Gated DeltaNet Recurrence + RMSNormGated (sigmoid/silu)
//   8. QSA Full Attention (Q/gate split, QK-Norm, Partial RoPE, Dense & Sparse Top-K, Indexer)
//   9. Sparse MoE Router Top-K Softmax + Switch-MoE 4-bit/8-bit Fused Gate+Up SiLU & Down Accum
// =============================================================================

inline float bf16_to_f32(ushort bits) {
    uint u = uint(bits) << 16;
    return as_type<float>(u);
}

// Alignment-safe unaligned byte loaders for zero-copy safetensors shards whose JSON
// header end `8 + header_len` may have any mod-4 alignment (e.g. 306, 2903, 41170).
inline ushort load_u16_u8(device const uchar* base, ulong elem_idx) {
    device const uchar* p = base + (elem_idx << 1);
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline float load_bf16_u8(device const uchar* base, ulong elem_idx) {
    return bf16_to_f32(load_u16_u8(base, elem_idx));
}

inline uint load_u32_u8(device const uchar* base, ulong elem_idx) {
    device const uchar* p = base + (elem_idx << 2);
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

// Fast 4-byte-aligned loader supporting arbitrary mod-4 tensor offsets via (offset & !3) + bit_shift.
inline uint load_u32_shifted(device const uint* base, ulong elem_idx, uint bit_shift) {
    uint lo = base[elem_idx];
    if (bit_shift == 0u) return lo;
    uint hi = base[elem_idx + 1ul];
    return (lo >> bit_shift) | (hi << (32u - bit_shift));
}

// Convergent 32-lane simdgroup aligned+shifted uint loader:
// Eliminates 31/32 (97%) of extra global loads when bit_shift != 0 via 1-cycle register shuffle!
// Caller MUST guarantee all 32 lanes execute this with consecutive `elem_idx` (`base + word_base + lane`).
inline uint load_u32_sg(device const uint* base, ulong elem_idx, uint bit_shift, uint lane) {
    uint lo = base[elem_idx];
    if (bit_shift == 0u) return lo;
    uint hi = simd_shuffle_down(lo, 1);
    if (lane == 31u) {
        hi = base[elem_idx + 1ul];
    }
    return (lo >> bit_shift) | (hi << (32u - bit_shift));
}

// Group-leader BF16 scale & bias loader for MLX Q4 (gs=64 -> 8 words/group, gs=32 -> 4 words/group):
// Cuts scale/bias memory traffic by 8x (or 4x) and eliminates integer division!
inline void load_sb_q4_sg(
    device const uchar* scales_bf16,
    device const uchar* biases_bf16,
    ulong sb_row_base,
    uint word,
    uint group_size,
    uint lane,
    thread float& sc,
    thread float& bi
) {
    sc = 0.0f;
    bi = 0.0f;
    if (group_size == 64u) {
        if ((lane & 7u) == 0u) {
            ulong sb = sb_row_base + ulong(word >> 3);
            sc = load_bf16_u8(scales_bf16, sb);
            bi = load_bf16_u8(biases_bf16, sb);
        }
        uint leader = lane & ~7u;
        sc = simd_shuffle(sc, leader);
        bi = simd_shuffle(bi, leader);
    } else {
        if ((lane & 3u) == 0u) {
            ulong sb = sb_row_base + ulong(word >> 2);
            sc = load_bf16_u8(scales_bf16, sb);
            bi = load_bf16_u8(biases_bf16, sb);
        }
        uint leader = lane & ~3u;
        sc = simd_shuffle(sc, leader);
        bi = simd_shuffle(bi, leader);
    }
}

// Extract 4 packed uint words from two adjacent 16-byte-aligned uint4s given `byte_rem = offset & 15`.
inline uint4 extract_u4_pair(uint4 v0, uint4 v1, uint byte_rem) {
    if (byte_rem == 0u) return v0;
    uint u32_off = byte_rem >> 2;
    uint bit_shift = (byte_rem & 3u) << 3;
    uint r0, r1, r2, r3, r4;
    if (u32_off == 0u) {
        r0 = v0.x; r1 = v0.y; r2 = v0.z; r3 = v0.w; r4 = v1.x;
    } else if (u32_off == 1u) {
        r0 = v0.y; r1 = v0.z; r2 = v0.w; r3 = v1.x; r4 = v1.y;
    } else if (u32_off == 2u) {
        r0 = v0.z; r1 = v0.w; r2 = v1.x; r3 = v1.y; r4 = v1.z;
    } else {
        r0 = v0.w; r1 = v1.x; r2 = v1.y; r3 = v1.z; r4 = v1.w;
    }
    if (bit_shift == 0u) return uint4(r0, r1, r2, r3);
    uint rs = 32u - bit_shift;
    return uint4(
        (r0 >> bit_shift) | (r1 << rs),
        (r1 >> bit_shift) | (r2 << rs),
        (r2 >> bit_shift) | (r3 << rs),
        (r3 >> bit_shift) | (r4 << rs)
    );
}

// 16-byte-aligned 128-bit `uint4` loader supporting arbitrary mod-16 safetensors offsets.
inline uint4 load_u4_unaligned(device const uint4* w_u4, ulong u4_idx, uint byte_rem) {
    uint4 v0 = w_u4[u4_idx];
    if (byte_rem == 0u) return v0;
    uint4 v1 = w_u4[u4_idx + 1ul];
    return extract_u4_pair(v0, v1, byte_rem);
}

// Load a full group of 64 Q4 weights (2 uint4s = 32 bytes) with ZERO duplicate load of `v1`!
inline void load_q4_group64_u4(
    device const uint4* w_u4,
    ulong u4_idx,
    uint byte_rem,
    thread uint4& pw0,
    thread uint4& pw1
) {
    uint4 v0 = w_u4[u4_idx];
    uint4 v1 = w_u4[u4_idx + 1ul];
    if (byte_rem == 0u) {
        pw0 = v0;
        pw1 = v1;
        return;
    }
    uint4 v2 = w_u4[u4_idx + 2ul];
    pw0 = extract_u4_pair(v0, v1, byte_rem);
    pw1 = extract_u4_pair(v1, v2, byte_rem);
}

// Convergent zero-overfetch group64 Q4 loader: eliminates 75%-97% of unaligned 3rd `uint4` loads
// via 1-cycle `simd_shuffle_down(v0, 1)` when consecutive lanes read consecutive 32-byte groups!
inline void load_q4_group64_u4_sg(
    device const uint4* w_u4,
    ulong u4_idx,
    uint byte_rem,
    bool is_last_lane,
    thread uint4& pw0,
    thread uint4& pw1
) {
    uint4 v0 = w_u4[u4_idx];
    uint4 v1 = w_u4[u4_idx + 1ul];
    if (byte_rem == 0u) {
        pw0 = v0;
        pw1 = v1;
        return;
    }
    uint4 v2 = uint4(
        simd_shuffle_down(v0.x, 1),
        simd_shuffle_down(v0.y, 1),
        simd_shuffle_down(v0.z, 1),
        simd_shuffle_down(v0.w, 1)
    );
    if (is_last_lane) {
        v2 = w_u4[u4_idx + 2ul];
    }
    pw0 = extract_u4_pair(v0, v1, byte_rem);
    pw1 = extract_u4_pair(v1, v2, byte_rem);
}

// Low-register 32-element Q4 dot + sum_x directly from L1-cached float4 activations (holds only 2 float4s at a time!)
inline float q4_u4_dot32_x4(
    uint4 pw,
    device const float4* x4,
    uint x_base,
    thread float& sum_x
) {
    float4 x0 = x4[x_base + 0u];
    float4 x1 = x4[x_base + 1u];
    float4 s = x0 + x1;
    uint a = pw.x;
    float dq = dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
             + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));

    x0 = x4[x_base + 2u]; x1 = x4[x_base + 3u];
    s += x0 + x1;
    a = pw.y;
    dq += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
        + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));

    x0 = x4[x_base + 4u]; x1 = x4[x_base + 5u];
    s += x0 + x1;
    a = pw.z;
    dq += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
        + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));

    x0 = x4[x_base + 6u]; x1 = x4[x_base + 7u];
    s += x0 + x1;
    a = pw.w;
    dq += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
        + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));

    sum_x += (s.x + s.y) + (s.z + s.w);
    return dq;
}

// Low-register DUAL-ROW 32-element Q4 dot + sum_x: reads `x4` ONCE for two rows/matrices, holding only 2 float4s!
inline void q4_u4_dot32_x4_dual(
    uint4 p0,
    uint4 p1,
    device const float4* x4,
    uint x_base,
    thread float& sum_x,
    thread float& dq0,
    thread float& dq1
) {
    float4 x0 = x4[x_base + 0u];
    float4 x1 = x4[x_base + 1u];
    float4 s = x0 + x1;
    uint a = p0.x, b = p1.x;
    dq0 += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
         + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));
    dq1 += dot(x0, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
         + dot(x1, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)));

    x0 = x4[x_base + 2u]; x1 = x4[x_base + 3u];
    s += x0 + x1;
    a = p0.y; b = p1.y;
    dq0 += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
         + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));
    dq1 += dot(x0, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
         + dot(x1, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)));

    x0 = x4[x_base + 4u]; x1 = x4[x_base + 5u];
    s += x0 + x1;
    a = p0.z; b = p1.z;
    dq0 += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
         + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));
    dq1 += dot(x0, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
         + dot(x1, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)));

    x0 = x4[x_base + 6u]; x1 = x4[x_base + 7u];
    s += x0 + x1;
    a = p0.w; b = p1.w;
    dq0 += dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
         + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)));
    dq1 += dot(x0, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
         + dot(x1, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)));

    sum_x += (s.x + s.y) + (s.z + s.w);
}

// Compute dot product of 32 packed 4-bit weights (1 uint4 = 4 u32 words) with 8 float4 activations.
inline float q4_u4_dot32(
    uint4 pw,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float4 x4, float4 x5, float4 x6, float4 x7
) {
    uint a = pw.x, b = pw.y, c = pw.z, d = pw.w;
    return dot(x0, float4(float(a & 0xFu), float((a >> 4u) & 0xFu), float((a >> 8u) & 0xFu), float((a >> 12u) & 0xFu)))
         + dot(x1, float4(float((a >> 16u) & 0xFu), float((a >> 20u) & 0xFu), float((a >> 24u) & 0xFu), float((a >> 28u) & 0xFu)))
         + dot(x2, float4(float(b & 0xFu), float((b >> 4u) & 0xFu), float((b >> 8u) & 0xFu), float((b >> 12u) & 0xFu)))
         + dot(x3, float4(float((b >> 16u) & 0xFu), float((b >> 20u) & 0xFu), float((b >> 24u) & 0xFu), float((b >> 28u) & 0xFu)))
         + dot(x4, float4(float(c & 0xFu), float((c >> 4u) & 0xFu), float((c >> 8u) & 0xFu), float((c >> 12u) & 0xFu)))
         + dot(x5, float4(float((c >> 16u) & 0xFu), float((c >> 20u) & 0xFu), float((c >> 24u) & 0xFu), float((c >> 28u) & 0xFu)))
         + dot(x6, float4(float(d & 0xFu), float((d >> 4u) & 0xFu), float((d >> 8u) & 0xFu), float((d >> 12u) & 0xFu)))
         + dot(x7, float4(float((d >> 16u) & 0xFu), float((d >> 20u) & 0xFu), float((d >> 24u) & 0xFu), float((d >> 28u) & 0xFu)));
}

inline float q4_word_dot(uint p, float4 x0, float4 x1) {
    float4 q0 = float4(
        float(p & 0xFu),
        float((p >> 4) & 0xFu),
        float((p >> 8) & 0xFu),
        float((p >> 12) & 0xFu)
    );
    float4 q1 = float4(
        float((p >> 16) & 0xFu),
        float((p >> 20) & 0xFu),
        float((p >> 24) & 0xFu),
        float((p >> 28) & 0xFu)
    );
    return dot(x0, q0) + dot(x1, q1);
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// =============================================================================
// 1. MLX Affine Embedding -> Broadcast to hc_count Hyper-Connection Streams
// =============================================================================
// Grid: (ceil(hidden_size / 256), seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_embed_mlx_affine_hc(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* out_hyper [[buffer(4)]],
    constant uint& hidden_size [[buffer(5)]],
    constant uint& hc_count [[buffer(6)]],
    constant uint& bits [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint s = gid.y;
    if (col >= hidden_size || s >= seq_len) return;

    uint tok = token_ids[s];
    uint vals_per_u32 = 32u / bits;
    uint words_per_row = hidden_size / vals_per_u32;
    uint groups_per_row = hidden_size / group_size;

    uint word_idx = col / vals_per_u32;
    uint lane = col % vals_per_u32;
    uint mask = (1u << bits) - 1u;
    uint packed = load_u32_u8(w_packed, ulong(tok) * ulong(words_per_row) + ulong(word_idx));
    float q = float((packed >> (lane * bits)) & mask);

    uint g = col / group_size;
    ulong sb_idx = ulong(tok) * ulong(groups_per_row) + ulong(g);
    float scale = load_bf16_u8(scales_bf16, sb_idx);
    float bias = load_bf16_u8(biases_bf16, sb_idx);
    float val = q * scale + bias;

    uint base = s * hc_count * hidden_size + col;
    for (uint c = 0; c < hc_count; ++c) {
        out_hyper[base + c * hidden_size] = val;
    }
}

// =============================================================================
// 2. MLX Affine 4-bit Matrix Multiply (B=1 decode & batched S>=1)
// =============================================================================
// 4 output rows per threadgroup, 1 simdgroup (32 threads) per row -> 128 threads/TG.
// Grid: (ceil(out_dim / 4), seq_len, 1), TG: (128, 1, 1)
// Supports group_size = 64 (8 u32 words per group) and group_size = 32 (4 u32 words per group).
kernel void qwen4_matmul_mlx_q4_f32(
    device const float* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    constant uint& w_bit_shift [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;       // 0..3
    uint lane = tid & 31u;    // 0..31
    uint row = tgid.x * 4u + sg;
    uint s = tgid.y;
    if (row >= out_dim || s >= seq_len) return;

    device const float* x_row = x + s * in_dim;
    uint words_per_row = in_dim >> 3;        // 8 nibbles per u32
    uint num_groups = in_dim / group_size;
    uint words_per_group = group_size >> 3;  // 8 for gs=64, 4 for gs=32

    ulong w_row_base = ulong(row) * ulong(words_per_row);
    ulong sb_row_base = ulong(row) * ulong(num_groups);

    float acc = 0.0f;
    if ((words_per_row & 31u) == 0u && (group_size == 64u || group_size == 32u)) {
        for (uint word = lane; word < words_per_row; word += 32u) {
            float sc, bi;
            load_sb_q4_sg(scales_bf16, biases_bf16, sb_row_base, word, group_size, lane, sc, bi);
            uint p = load_u32_sg(w_packed, w_row_base + ulong(word), w_bit_shift, lane);
            uint col = word << 3;
            float4 x0 = *(device const float4*)(x_row + col);
            float4 x1 = *(device const float4*)(x_row + col + 4u);
            float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            acc += sc * q4_word_dot(p, x0, x1) + bi * sum_x;
        }
    } else {
        for (uint word = lane; word < words_per_row; word += 32u) {
            uint g = word / words_per_group;
            float sc = load_bf16_u8(scales_bf16, sb_row_base + ulong(g));
            float bi = load_bf16_u8(biases_bf16, sb_row_base + ulong(g));
            uint p = load_u32_shifted(w_packed, w_row_base + ulong(word), w_bit_shift);
            uint col = word << 3;
            float4 x0 = *(device const float4*)(x_row + col);
            float4 x1 = *(device const float4*)(x_row + col + 4u);
            float sum_x = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
            acc += sc * q4_word_dot(p, x0, x1) + bi * sum_x;
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[s * out_dim + row] = acc;
    }
}

// High-Bandwidth 128-bit `uint4` Zero-Shuffle MLX Q4 Matmul (matching Inkling-2's 313 GB/s architecture!):
//   - 8 lanes/row, 2 rows/sub-SIMD, 2 SGs/TG (`TG = 64`) = 16 rows/TG (hits 276+ GB/s on M2 Max!).
//   - Grid: (ceil(out_dim / 16), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_matmul_mlx_q4_u4_2row_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& w_byte_rem [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;     // 0..3
    uint sub_lane = lane & 7u;   // 0..7
    uint row0 = (tgid.x * 8u + sg * 4u + sub_id) * 2u;
    uint s = tgid.y;
    if (row0 >= out_dim || s >= seq_len) return;
    bool h1 = (row0 + 1u) < out_dim;

    uint num_groups = in_dim >> 6;     // group_size = 64
    uint u4_per_row = num_groups << 1; // 2 uint4s (32 bytes) per group of 64
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(in_dim));

    ulong w0_base = ulong(row0) * ulong(u4_per_row);
    ulong w1_base = w0_base + ulong(u4_per_row);
    ulong sb0_base = ulong(row0) * ulong(num_groups);
    ulong sb1_base = sb0_base + ulong(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 p0a, p0b, p1a, p1b;
        load_q4_group64_u4_sg(w_u4, w0_base + u4_off, w_byte_rem, is_last, p0a, p0b);
        if (h1) load_q4_group64_u4_sg(w_u4, w1_base + u4_off, w_byte_rem, is_last, p1a, p1b);

        float sum_x = 0.0f;
        float dq0 = 0.0f;
        float dq1 = 0.0f;
        if (h1) {
            q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
            q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);
            acc0 += load_bf16_u8(scales_bf16, sb0_base + ulong(g)) * dq0
                  + load_bf16_u8(biases_bf16, sb0_base + ulong(g)) * sum_x;
            acc1 += load_bf16_u8(scales_bf16, sb1_base + ulong(g)) * dq1
                  + load_bf16_u8(biases_bf16, sb1_base + ulong(g)) * sum_x;
        } else {
            dq0 = q4_u4_dot32_x4(p0a, x4, x_base, sum_x);
            dq0 += q4_u4_dot32_x4(p0b, x4, x_base + 8u, sum_x);
            acc0 += load_bf16_u8(scales_bf16, sb0_base + ulong(g)) * dq0
                  + load_bf16_u8(biases_bf16, sb0_base + ulong(g)) * sum_x;
        }
    }

    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (h1) {
        acc1 += simd_shuffle_xor(acc1, 4u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
    }
    if (sub_lane == 0u) {
        ulong y_base = ulong(s) * ulong(out_dim) + ulong(row0);
        y[y_base] = acc0;
        if (h1) y[y_base + 1ul] = acc1;
    }
}

// High-Occupancy 32-lane/2-row Q4 GEMV for medium `out_dim <= 2048` (`dn_out` 30L, `qsa_o` 10L):
//   1 full SG (32 lanes) collaborates on 2 consecutive rows sharing `x4` -> TG=64 = 4 rows/TG -> 512 TGs = 1,024 SGs (27 SGs/core!)
//   Eliminates 97% of unaligned 3rd `uint4` loads via `load_q4_group64_u4_sg`!
//   Grid: (ceil(out_dim / 4), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_matmul_mlx_q4_u4_2row_32lane_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& w_byte_rem [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = (tgid.x * 2u + sg) * 2u;
    uint s = tgid.y;
    if (row0 >= out_dim || s >= seq_len) return;
    bool h1 = (row0 + 1u) < out_dim;

    uint num_groups = in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(in_dim));

    ulong w0_base = ulong(row0) * ulong(u4_per_row);
    ulong w1_base = w0_base + ulong(u4_per_row);
    ulong sb0_base = ulong(row0) * ulong(num_groups);
    ulong sb1_base = sb0_base + ulong(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g = lane; g < num_groups; g += 32u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (lane == 31u) || (g + 1u >= num_groups);

        uint4 p0a, p0b, p1a, p1b;
        load_q4_group64_u4_sg(w_u4, w0_base + u4_off, w_byte_rem, is_last, p0a, p0b);
        if (h1) load_q4_group64_u4_sg(w_u4, w1_base + u4_off, w_byte_rem, is_last, p1a, p1b);

        float sum_x = 0.0f;
        float dq0 = 0.0f;
        float dq1 = 0.0f;
        if (h1) {
            q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
            q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);
            acc0 += load_bf16_u8(scales_bf16, sb0_base + ulong(g)) * dq0
                  + load_bf16_u8(biases_bf16, sb0_base + ulong(g)) * sum_x;
            acc1 += load_bf16_u8(scales_bf16, sb1_base + ulong(g)) * dq1
                  + load_bf16_u8(biases_bf16, sb1_base + ulong(g)) * sum_x;
        } else {
            dq0 = q4_u4_dot32_x4(p0a, x4, x_base, sum_x);
            dq0 += q4_u4_dot32_x4(p0b, x4, x_base + 8u, sum_x);
            acc0 += load_bf16_u8(scales_bf16, sb0_base + ulong(g)) * dq0
                  + load_bf16_u8(biases_bf16, sb0_base + ulong(g)) * sum_x;
        }
    }

    acc0 = simd_sum(acc0);
    if (h1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        ulong y_base = ulong(s) * ulong(out_dim) + ulong(row0);
        y[y_base] = acc0;
        if (h1) y[y_base + 1ul] = acc1;
    }
}

// Fused 4-Way Input Projection (`TG = 64` -> 2 SGs/TG = 16 rows/TG for peak M2 Max occupancy!):
// All 4 output dims MUST be exact multiples of 16 (true for 8192, 4096, 32, 32 and 8192, 512, 512, 640!).
// Grid: ((d0 + d1 + d2 + d3) / 16, seq_len, 1), TG: (64, 1, 1)
struct Fused4ProjParams {
    uint in_dim;
    uint d0;
    uint d1;
    uint d2;
    uint d3;
    uint seq_len;
    uint rem0;
    uint rem1;
    uint rem2;
    uint rem3;
};

kernel void qwen4_matmul_mlx_q4_fused4_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w0 [[buffer(1)]],
    device const uchar* s0 [[buffer(2)]],
    device const uchar* b0 [[buffer(3)]],
    device float* y0 [[buffer(4)]],
    device const uint4* w1 [[buffer(5)]],
    device const uchar* s1 [[buffer(6)]],
    device const uchar* b1 [[buffer(7)]],
    device float* y1 [[buffer(8)]],
    device const uint4* w2 [[buffer(9)]],
    device const uchar* s2 [[buffer(10)]],
    device const uchar* b2 [[buffer(11)]],
    device float* y2 [[buffer(12)]],
    device const uint4* w3 [[buffer(13)]],
    device const uchar* s3 [[buffer(14)]],
    device const uchar* b3 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant Fused4ProjParams& p [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.y;
    if (s >= p.seq_len) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint g_row0 = (tgid.x * 8u + sg * 4u + sub_id) * 2u;

    device const uint4* wu;
    device const uchar* sc_buf;
    device const uchar* bi_buf;
    device float* y_dst;
    uint out_dim;
    uint row0;
    uint byte_rem;

    uint c1 = p.d0;
    uint c2 = c1 + p.d1;
    uint c3 = c2 + p.d2;
    if (g_row0 < c1) {
        wu = w0; sc_buf = s0; bi_buf = b0; y_dst = y0; out_dim = p.d0; row0 = g_row0; byte_rem = p.rem0;
    } else if (g_row0 < c2) {
        wu = w1; sc_buf = s1; bi_buf = b1; y_dst = y1; out_dim = p.d1; row0 = g_row0 - c1; byte_rem = p.rem1;
    } else if (g_row0 < c3) {
        wu = w2; sc_buf = s2; bi_buf = b2; y_dst = y2; out_dim = p.d2; row0 = g_row0 - c2; byte_rem = p.rem2;
    } else {
        wu = w3; sc_buf = s3; bi_buf = b3; y_dst = y3; out_dim = p.d3; row0 = g_row0 - c3; byte_rem = p.rem3;
    }
    if (row0 >= out_dim) return;

    uint num_groups = p.in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(p.in_dim));

    ulong wb0 = ulong(row0) * ulong(u4_per_row);
    ulong wb1 = wb0 + ulong(u4_per_row);
    ulong sb0 = ulong(row0) * ulong(num_groups);
    ulong sb1 = sb0 + ulong(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 p0a, p0b, p1a, p1b;
        load_q4_group64_u4_sg(wu, wb0 + u4_off, byte_rem, is_last, p0a, p0b);
        load_q4_group64_u4_sg(wu, wb1 + u4_off, byte_rem, is_last, p1a, p1b);

        float sum_x = 0.0f;
        float dq0 = 0.0f;
        float dq1 = 0.0f;
        q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
        q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);

        acc0 += load_bf16_u8(sc_buf, sb0 + ulong(g)) * dq0 + load_bf16_u8(bi_buf, sb0 + ulong(g)) * sum_x;
        acc1 += load_bf16_u8(sc_buf, sb1 + ulong(g)) * dq1 + load_bf16_u8(bi_buf, sb1 + ulong(g)) * sum_x;
    }

    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 4u);
    acc1 += simd_shuffle_xor(acc1, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    if (sub_lane == 0u) {
        ulong y_base = ulong(s) * ulong(out_dim) + ulong(row0);
        y_dst[y_base] = acc0;
        y_dst[y_base + 1ul] = acc1;
    }
}

// General MLX Affine 8-bit Matrix Multiply (for any 8-bit quantized layers)
// Grid: (ceil(out_dim / 4), seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_matmul_mlx_q8_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid.x * 4u + sg;
    uint s = tgid.y;
    if (row >= out_dim || s >= seq_len) return;

    device const float* x_row = x + s * in_dim;
    uint words_per_row = in_dim >> 2;        // 4 bytes per u32
    uint num_groups = in_dim / group_size;
    uint words_per_group = group_size >> 2;

    ulong w_row_base = ulong(row) * ulong(words_per_row);
    ulong sb_row_base = ulong(row) * ulong(num_groups);

    float acc = 0.0f;
    for (uint word = lane; word < words_per_row; word += 32u) {
        uint g = word / words_per_group;
        float sc = load_bf16_u8(scales_bf16, sb_row_base + ulong(g));
        float bi = load_bf16_u8(biases_bf16, sb_row_base + ulong(g));
        uint p = load_u32_u8(w_packed, w_row_base + ulong(word));
        uint col = word << 2;

        float4 xv = *(device const float4*)(x_row + col);
        float4 qv = float4(
            float(p & 0xFFu),
            float((p >> 8) & 0xFFu),
            float((p >> 16) & 0xFFu),
            float((p >> 24) & 0xFFu)
        );
        acc += sc * dot(xv, qv) + bi * (xv.x + xv.y + xv.z + xv.w);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[s * out_dim + row] = acc;
    }
}

// =============================================================================
// 3. Unquantized BF16 Matrix Multiply (e.g. MoE Router `mlp.gate.weight [256, 2048]`)
// =============================================================================
// High-occupancy 128-bit `uint4` BF16 GEMV (`TG = 128` = 4 SGs/TG, 1 row/TG -> 256 TGs = 1024 SGs = 27 SGs/core!)
// Uses convergent `simd_shuffle_down(v0, 1)` to eliminate 97% of unaligned 2nd `uint4` loads!
// Grid: (out_dim, seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_matmul_bf16_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& w_byte_rem [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.x;
    uint s = tgid.y;
    if (row >= out_dim || s >= seq_len) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(in_dim));
    uint u4_per_row = in_dim >> 3;
    ulong w_row_base = ulong(row) * ulong(u4_per_row);

    float acc = 0.0f;
    for (uint base = 0u; base < u4_per_row; base += 128u) {
        uint i = base + tid;
        if (i < u4_per_row) {
            uint4 v0 = w_u4[w_row_base + ulong(i)];
            uint4 pw = v0;
            if (w_byte_rem != 0u) {
                uint4 v1 = uint4(
                    simd_shuffle_down(v0.x, 1),
                    simd_shuffle_down(v0.y, 1),
                    simd_shuffle_down(v0.z, 1),
                    simd_shuffle_down(v0.w, 1)
                );
                if (lane == 31u || (i + 1u) >= u4_per_row) {
                    v1 = w_u4[w_row_base + ulong(i) + 1ul];
                }
                pw = extract_u4_pair(v0, v1, w_byte_rem);
            }
            float4 x0 = x4[i * 2u];
            float4 x1 = x4[i * 2u + 1u];
            float4 w0 = float4(
                as_type<float>((pw.x & 0xFFFFu) << 16),
                as_type<float>(pw.x & 0xFFFF0000u),
                as_type<float>((pw.y & 0xFFFFu) << 16),
                as_type<float>(pw.y & 0xFFFF0000u)
            );
            float4 w1 = float4(
                as_type<float>((pw.z & 0xFFFFu) << 16),
                as_type<float>(pw.z & 0xFFFF0000u),
                as_type<float>((pw.w & 0xFFFFu) << 16),
                as_type<float>(pw.w & 0xFFFF0000u)
            );
            acc += dot(x0, w0) + dot(x1, w1);
        }
    }
    acc = simd_sum(acc);
    threadgroup float sg_sums[4];
    if (lane == 0u) sg_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        y[s * out_dim + row] = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    }
}

// =============================================================================
// 4. Grouped RMSNorm (handles flat RMSNorm when num_groups=1 & group_size=D,
//    or Hyper-Connection / PLE grouped RMSNorm when num_groups=4 & group_size=2048)
// =============================================================================
// Grid: (num_groups, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_group_rms_norm_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w_bf16 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& group_size [[buffer(3)]],
    constant uint& num_groups [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& fold_one [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    if (g >= num_groups || s >= seq_len) return;

    uint total_dim = num_groups * group_size;
    uint base = s * total_dim + g * group_size;
    uint w_base = g * group_size;

    float sum_sq = 0.0f;
    for (uint i = tid; i < group_size; i += 256u) {
        float v = x[base + i];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (tid < 8u) total_sq = sg_sums[tid];
    total_sq = simd_sum(total_sq);
    threadgroup float inv_rms_sh;
    if (tid == 0u) {
        inv_rms_sh = rsqrt(total_sq / float(group_size) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = inv_rms_sh;
    float add_one = fold_one ? 1.0f : 0.0f;
    for (uint i = tid; i < group_size; i += 256u) {
        float w = add_one + load_bf16_u8(w_bf16, ulong(w_base + i));
        out[base + i] = x[base + i] * inv_rms * w;
    }
}

// =============================================================================
// 5. Hyper-Connections Helpers (hc_count=4, hc_lowrank=256)
// =============================================================================
// Takes `down_raw [S, down_dim]` (down_dim = 260 when use_combine=1, 256 when 0):
//   - writes `w_low[s, i] = silu(down_raw[s, i] / hc_count)` for i in 0..lowrank
//   - if use_combine: writes `inject[s, c] = 2.0 * sigmoid(down_raw[s, lowrank + c] / hc_count)`
// Grid: (ceil(down_dim / 64), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_hc_activate_down(
    device const float* down_raw [[buffer(0)]],
    device float* w_low [[buffer(1)]],
    device float* inject_out [[buffer(2)]],
    constant uint& lowrank [[buffer(3)]],
    constant uint& hc_count [[buffer(4)]],
    constant uint& use_combine [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint idx = gid.x;
    uint s = gid.y;
    uint down_dim = lowrank + (use_combine ? hc_count : 0u);
    if (idx >= down_dim || s >= seq_len) return;

    float v = down_raw[s * down_dim + idx] / float(hc_count);
    if (idx < lowrank) {
        w_low[s * lowrank + idx] = silu_f32(v);
    } else if (use_combine) {
        uint c = idx - lowrank;
        inject_out[s * hc_count + c] = 2.0f * sigmoid_f32(v);
    }
}

// Mixes `hc_count` normalized streams with `sigmoid(up_logits)` and averages over `hc_count`:
// Grid: (ceil(hidden_size / 256), seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_hc_mix_streams(
    device const float* up_logits [[buffer(0)]],
    device const float* hyper_normed [[buffer(1)]],
    device float* mixed_out [[buffer(2)]],
    constant uint& hidden_size [[buffer(3)]],
    constant uint& hc_count [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= hidden_size || s >= seq_len) return;

    uint base = s * hc_count * hidden_size + d;
    float acc = 0.0f;
    for (uint c = 0; c < hc_count; ++c) {
        uint off = base + c * hidden_size;
        acc += sigmoid_f32(up_logits[off]) * hyper_normed[off];
    }
    mixed_out[s * hidden_size + d] = acc / float(hc_count);
}

// Injects branch output [S, D] into all hc_count streams of `hyper [S, hc_count * D]` in-place:
// Grid: (ceil(hidden_size / 256), seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_hc_inject_residual(
    device float* hyper [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    constant uint& hidden_size [[buffer(3)]],
    constant uint& hc_count [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= hidden_size || s >= seq_len) return;

    float b = branch[s * hidden_size + d];
    uint h_base = s * hc_count * hidden_size + d;
    uint i_base = s * hc_count;
    for (uint c = 0; c < hc_count; ++c) {
        hyper[h_base + c * hidden_size] += b * inject_w[i_base + c];
    }
}

// Fused HC Residual Inject + Next Grouped RMSNorm (vectorized float4 fast path for group_size <= 2048!):
//   hyper[s, g, i] += branch[s, i] * inject_w[s, g]
//   hyper_norm[s, g, i] = rms_norm(hyper[s, g, :]) * (fold_one + w_bf16[g, i])
// Grid: (num_groups=4, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_hc_inject_and_group_rms_norm(
    device float* hyper [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const uchar* w_bf16 [[buffer(3)]],
    device float* hyper_norm [[buffer(4)]],
    constant uint& group_size [[buffer(5)]],
    constant uint& num_groups [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& fold_one [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    if (g >= num_groups || s >= seq_len) return;

    uint total_dim = num_groups * group_size;
    uint base = s * total_dim + g * group_size;
    uint w_base = g * group_size;
    uint b_base = s * group_size;
    float iw = inject_w[s * num_groups + g];

    threadgroup float sg_sums[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if ((group_size & 3u) == 0u && group_size <= 2048u) {
        uint vec_n = group_size >> 2;
        device float4* h4 = (device float4*)(hyper + base);
        device const float4* b4 = (device const float4*)(branch + b_base);
        device float4* hn4 = (device float4*)(hyper_norm + base);

        float4 vals[2];
        float sum_sq = 0.0f;
        uint n_it = (vec_n + 255u) >> 8;
        for (uint it = 0; it < n_it; ++it) {
            uint vi = it * 256u + tid;
            if (vi < vec_n) {
                float4 v = h4[vi] + b4[vi] * iw;
                h4[vi] = v;
                vals[it] = v;
                sum_sq += dot(v, v);
            }
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) sg_sums[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total_sq = (tid < 8u) ? sg_sums[tid] : 0.0f;
        total_sq = simd_sum(total_sq);
        threadgroup float inv_rms_sh;
        if (tid == 0u) inv_rms_sh = rsqrt(total_sq / float(group_size) + eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = inv_rms_sh;
        float add_one = fold_one ? 1.0f : 0.0f;
        for (uint it = 0; it < n_it; ++it) {
            uint vi = it * 256u + tid;
            if (vi < vec_n) {
                ulong wi = ulong(w_base + vi * 4u);
                float4 wv = float4(
                    add_one + load_bf16_u8(w_bf16, wi + 0ul),
                    add_one + load_bf16_u8(w_bf16, wi + 1ul),
                    add_one + load_bf16_u8(w_bf16, wi + 2ul),
                    add_one + load_bf16_u8(w_bf16, wi + 3ul)
                );
                hn4[vi] = vals[it] * inv_rms * wv;
            }
        }
        return;
    }

    float vals[8];
    float sum_sq = 0.0f;
    uint n_iters = (group_size + 255u) >> 8;
    for (uint it = 0; it < n_iters; ++it) {
        uint i = it * 256u + tid;
        if (i < group_size) {
            float v = hyper[base + i] + branch[b_base + i] * iw;
            hyper[base + i] = v;
            vals[it] = v;
            sum_sq += v * v;
        }
    }
    sum_sq = simd_sum(sum_sq);

    if (lane == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (tid < 8u) ? sg_sums[tid] : 0.0f;
    total_sq = simd_sum(total_sq);
    threadgroup float inv_rms_sh;
    if (tid == 0u) {
        inv_rms_sh = rsqrt(total_sq / float(group_size) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = inv_rms_sh;
    float add_one = fold_one ? 1.0f : 0.0f;
    for (uint it = 0; it < n_iters; ++it) {
        uint i = it * 256u + tid;
        if (i < group_size) {
            float w = add_one + load_bf16_u8(w_bf16, ulong(w_base + i));
            hyper_norm[base + i] = vals[it] * inv_rms * w;
        }
    }
}

// High-Occupancy Dual-Row Fused HC Down Q4 Matmul + Activate Down:
//   TG=128 (4 SGs/TG), 2 rows/TG sharing `hyper_norm` (cuts L2 activation traffic 2x!) -> Grid = (130, seq_len, 1) = 520 SGs!
//   Grid: (ceil(down_dim / 2), seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_hc_down_act_q4(
    device const float* hyper_norm [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* w_low [[buffer(4)]],
    device float* inject_out [[buffer(5)]],
    constant uint& hc_dim [[buffer(6)]],      // 8192
    constant uint& lowrank [[buffer(7)]],     // 256
    constant uint& hc_count [[buffer(8)]],    // 4
    constant uint& use_combine [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    constant uint& w_byte_rem [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Best measured M2 Max layout (1.087 ms / 93.6 GB/s vs 1.207 ms 1-row vs 1.370 ms TG=32):
    // 2 rows/TG, TG=128 -> all 128 groups in parallel in 1 wave, sharing x4 across both rows.
    uint row0 = tgid.x * 2u;
    uint s = tgid.y;
    uint down_dim = lowrank + (use_combine ? hc_count : 0u);
    if (row0 >= down_dim || s >= seq_len) return;
    bool h1 = (row0 + 1u) < down_dim;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    device const float4* x4 = (device const float4*)(hyper_norm + ulong(s) * ulong(hc_dim));
    uint num_groups = hc_dim >> 6;     // 128 for hc_dim=8192
    uint u4_per_row = num_groups << 1; // 256
    ulong w0 = ulong(row0) * ulong(u4_per_row);
    ulong w1 = w0 + ulong(u4_per_row);
    ulong sb0 = ulong(row0) * ulong(num_groups);
    ulong sb1 = sb0 + ulong(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint base = 0u; base < num_groups; base += 128u) {
        uint g = base + tid;
        if (g < num_groups) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;
            bool is_last = (lane == 31u) || (g + 1u >= num_groups);
            uint4 p0a, p0b, p1a, p1b;
            load_q4_group64_u4_sg(w_u4, w0 + u4_off, w_byte_rem, is_last, p0a, p0b);
            if (h1) load_q4_group64_u4_sg(w_u4, w1 + u4_off, w_byte_rem, is_last, p1a, p1b);

            float sum_x = 0.0f;
            float dq0 = 0.0f;
            float dq1 = 0.0f;
            if (h1) {
                q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
                q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);
                acc0 += load_bf16_u8(scales_bf16, sb0 + ulong(g)) * dq0
                      + load_bf16_u8(biases_bf16, sb0 + ulong(g)) * sum_x;
                acc1 += load_bf16_u8(scales_bf16, sb1 + ulong(g)) * dq1
                      + load_bf16_u8(biases_bf16, sb1 + ulong(g)) * sum_x;
            } else {
                dq0 = q4_u4_dot32_x4(p0a, x4, x_base, sum_x);
                dq0 += q4_u4_dot32_x4(p0b, x4, x_base + 8u, sum_x);
                acc0 += load_bf16_u8(scales_bf16, sb0 + ulong(g)) * dq0
                      + load_bf16_u8(biases_bf16, sb0 + ulong(g)) * sum_x;
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (h1) acc1 = simd_sum(acc1);
    threadgroup float sg_sums0[4];
    threadgroup float sg_sums1[4];
    if (lane == 0u) {
        sg_sums0[sg] = acc0;
        sg_sums1[sg] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float inv_hc = 1.0f / float(hc_count);
        float v0 = ((sg_sums0[0] + sg_sums0[1]) + (sg_sums0[2] + sg_sums0[3])) * inv_hc;
        if (row0 < lowrank) {
            w_low[s * lowrank + row0] = silu_f32(v0);
        } else if (use_combine) {
            inject_out[s * hc_count + (row0 - lowrank)] = 2.0f * sigmoid_f32(v0);
        }
        if (h1) {
            uint row1 = row0 + 1u;
            float v1 = ((sg_sums1[0] + sg_sums1[1]) + (sg_sums1[2] + sg_sums1[3])) * inv_hc;
            if (row1 < lowrank) {
                w_low[s * lowrank + row1] = silu_f32(v1);
            } else if (use_combine) {
                inject_out[s * hc_count + (row1 - lowrank)] = 2.0f * sigmoid_f32(v1);
            }
        }
    }
}

// High-Occupancy 4-Stream-Parallel Zero-Barrier Fused HC Up Q4 Matmul + Mix Streams:
//   16 lanes/d-dim (c = (lane>>2)&3, g = lane&3 -> all 4 streams & 4 groups in parallel, ZERO loops, ZERO barriers!)
//   TG = 64 (2 SGs = 4 d-dims/TG) -> Grid = (ceil(2048/4), seq_len, 1) = 512 TGs = 1,024 SGs (27 SGs/core!)
//   Grid: (ceil(hidden_size / 4), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_hc_up_mix_q4(
    device const float* w_low [[buffer(0)]],
    device const float* hyper_norm [[buffer(1)]],
    device const uint4* w_u4 [[buffer(2)]],
    device const uchar* scales_bf16 [[buffer(3)]],
    device const uchar* biases_bf16 [[buffer(4)]],
    device float* mixed_out [[buffer(5)]],
    constant uint& hidden_size [[buffer(6)]], // 2048
    constant uint& hc_count [[buffer(7)]],    // 4
    constant uint& lowrank [[buffer(8)]],     // 256
    constant uint& seq_len [[buffer(9)]],
    constant uint& w_byte_rem [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.y;
    if (s >= seq_len) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 4;        // 0..1 (2 d-dims per SG)
    uint c = (lane >> 2) & 3u;      // 0..3 (stream index)
    uint g = lane & 3u;             // 0..3 (group index for lowrank=256)
    uint d = tgid.x * 4u + sg * 2u + sub_id;
    if (d >= hidden_size) return;

    device const float4* wl4 = (device const float4*)(w_low + ulong(s) * ulong(lowrank));
    uint x_base = g << 4;
    uint num_groups = 4u;
    uint u4_per_row = 8u;

    ulong row = ulong(c) * ulong(hidden_size) + ulong(d);
    ulong w_base = row * ulong(u4_per_row);
    ulong sb_idx = row * ulong(num_groups) + ulong(g);

    uint4 pa, pb;
    load_q4_group64_u4_sg(w_u4, w_base + (ulong(g) << 1), w_byte_rem, g == 3u, pa, pb);
    float sum_x = 0.0f;
    float dq = q4_u4_dot32_x4(pa, wl4, x_base, sum_x);
    dq += q4_u4_dot32_x4(pb, wl4, x_base + 8u, sum_x);

    float val = load_bf16_u8(scales_bf16, sb_idx) * dq + load_bf16_u8(biases_bf16, sb_idx) * sum_x;
    val += simd_shuffle_xor(val, 2u);
    val += simd_shuffle_xor(val, 1u);

    ulong h_base = ulong(s) * ulong(hc_count * hidden_size) + ulong(d);
    float contrib = (g == 0u) ? (sigmoid_f32(val) * hyper_norm[h_base + ulong(c) * ulong(hidden_size)]) : 0.0f;
    contrib += simd_shuffle_xor(contrib, 8u);
    contrib += simd_shuffle_xor(contrib, 4u);
    if ((lane & 15u) == 0u) {
        mixed_out[ulong(s) * ulong(hidden_size) + ulong(d)] = contrib / float(hc_count);
    }
}

// =============================================================================
// 6. PLE Gating + General Dilated Depthwise Causal Conv1d
// =============================================================================
// Computes PLE gate per (s, hc_stream):
//   g = dot(key_normed[s, c], query_normed[s, c]) / sqrt(hidden_size)
//   g = sign(g) * sqrt(max(|g|, 1e-6))
//   gated[s, c, d] = sigmoid(g) * value[s, d]
// Grid: (hc_count, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_ple_gate_f32(
    device const float* key_normed [[buffer(0)]],
    device const float* query_normed [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* gated_out [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant uint& hc_count [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint s = tgid.y;
    if (c >= hc_count || s >= seq_len) return;

    uint base = (s * hc_count + c) * hidden_size;
    float acc = 0.0f;
    for (uint d = tid; d < hidden_size; d += 256u) {
        acc += key_normed[base + d] * query_normed[base + d];
    }
    acc = simd_sum(acc);

    threadgroup float sg_sums[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid < 8u) total = sg_sums[tid];
    total = simd_sum(total);
    threadgroup float sig_g_sh;
    if (tid == 0u) {
        float g = total * rsqrt(float(hidden_size));
        float sign_g = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float shaped = sign_g * sqrt(max(fabs(g), 1e-6f));
        sig_g_sh = sigmoid_f32(shaped);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sig_g = sig_g_sh;
    uint v_base = s * hidden_size;
    for (uint d = tid; d < hidden_size; d += 256u) {
        gated_out[base + d] = sig_g * value[v_base + d];
    }
}

// General Dilated Depthwise Causal Conv1d + SiLU (+ optional residual add to `hyper_out`!):
//   conv_state: [state_len, C] where state_len = (kernel_size - 1) * dilation
//   x_in: [S, C]
//   w_bf16: [C, kernel_size] (MLX layout [C, K, 1])
//   For each output position t in 0..S:
//     tap k in 0..K reads history index `h = state_len + t - (K - 1 - k) * dilation`
//     if h < state_len -> conv_state[h, c], else x_in[h - state_len, c]
//   If `add_residual != 0`: `out[t, c] = residual[t, c] + silu(conv)` (or `out[t, c] += residual[t, c] + silu(conv)` when `accum_out != 0`)
// Grid: (ceil(C / 256), seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_dilated_conv1d_silu_f32(
    device const float* x_in [[buffer(0)]],
    device const float* conv_state [[buffer(1)]],
    device const uchar* w_bf16 [[buffer(2)]],
    device const float* residual_opt [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& dilation [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    constant uint& mode [[buffer(9)]], // 0: out = silu(conv); 1: out += residual + silu(conv)
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= seq_len) return;

    uint state_len = (kernel_size - 1u) * dilation;
    ulong w_base = ulong(c) * ulong(kernel_size);
    float acc = 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        uint offset_back = (kernel_size - 1u - k) * dilation;
        uint h = state_len + t - offset_back;
        float val = (h < state_len)
            ? conv_state[h * channels + c]
            : x_in[(h - state_len) * channels + c];
        acc += val * load_bf16_u8(w_bf16, w_base + ulong(k));
    }
    float activated = silu_f32(acc);
    uint idx = t * channels + c;
    if (mode == 0u) {
        out[idx] = activated;
    } else {
        out[idx] += residual_opt[idx] + activated;
    }
}

// Vectorized float4 x 8-timestep Dilated Conv1d + SiLU (channels % 4 == 0, kernel_size <= 8):
// Fast sliding-window path for dilation==1 && kernel_size==4 (all 30 DeltaNet layers: 2.9x fewer x_in reads!)
// Grid: (ceil((C/4) / 256), ceil(seq_len / 8), 1), TG: (256, 1, 1)
kernel void qwen4_dilated_conv1d_silu_f32_vec4(
    device const float* x_in [[buffer(0)]],
    device const float* conv_state [[buffer(1)]],
    device const uchar* w_bf16 [[buffer(2)]],
    device const float* residual_opt [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& dilation [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    constant uint& mode [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c0 = gid.x << 2;
    uint t0 = gid.y << 3;
    if (c0 >= channels || t0 >= seq_len) return;

    float4 w[8];
    for (uint k = 0u; k < kernel_size; ++k) {
        w[k] = float4(
            load_bf16_u8(w_bf16, ulong(c0 + 0u) * ulong(kernel_size) + ulong(k)),
            load_bf16_u8(w_bf16, ulong(c0 + 1u) * ulong(kernel_size) + ulong(k)),
            load_bf16_u8(w_bf16, ulong(c0 + 2u) * ulong(kernel_size) + ulong(k)),
            load_bf16_u8(w_bf16, ulong(c0 + 3u) * ulong(kernel_size) + ulong(k))
        );
    }

    if (dilation == 1u && kernel_size == 4u) {
        float4 v0, v1, v2;
        if (t0 >= 3u) {
            v0 = *(device const float4*)(x_in + ulong(t0 - 3u) * ulong(channels) + ulong(c0));
            v1 = *(device const float4*)(x_in + ulong(t0 - 2u) * ulong(channels) + ulong(c0));
            v2 = *(device const float4*)(x_in + ulong(t0 - 1u) * ulong(channels) + ulong(c0));
        } else {
            // t0 is a multiple of 8, so t0 < 3 implies t0 == 0.
            v0 = *(device const float4*)(conv_state + 0ul * ulong(channels) + ulong(c0));
            v1 = *(device const float4*)(conv_state + 1ul * ulong(channels) + ulong(c0));
            v2 = *(device const float4*)(conv_state + 2ul * ulong(channels) + ulong(c0));
        }
        float4 w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        uint t_end = min(t0 + 8u, seq_len);
        for (uint t = t0; t < t_end; ++t) {
            ulong row_off = ulong(t) * ulong(channels) + ulong(c0);
            float4 v3 = *(device const float4*)(x_in + row_off);
            float4 acc = 0.0f;
            acc += v0 * w0;
            acc += v1 * w1;
            acc += v2 * w2;
            acc += v3 * w3;
            float4 act = float4(silu_f32(acc.x), silu_f32(acc.y), silu_f32(acc.z), silu_f32(acc.w));
            if (mode == 0u) {
                *(device float4*)(out + row_off) = act;
            } else {
                float4 res = *(device const float4*)(residual_opt + row_off);
                *(device float4*)(out + row_off) += res + act;
            }
            v0 = v1; v1 = v2; v2 = v3;
        }
        return;
    }

    uint state_len = (kernel_size - 1u) * dilation;
    uint t_end = min(t0 + 8u, seq_len);
    for (uint t = t0; t < t_end; ++t) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < kernel_size; ++k) {
            uint offset_back = (kernel_size - 1u - k) * dilation;
            uint h = state_len + t - offset_back;
            float4 val = (h < state_len)
                ? *(device const float4*)(conv_state + ulong(h) * ulong(channels) + ulong(c0))
                : *(device const float4*)(x_in + ulong(h - state_len) * ulong(channels) + ulong(c0));
            acc = fma(val, w[k], acc);
        }
        float4 act = float4(silu_f32(acc.x), silu_f32(acc.y), silu_f32(acc.z), silu_f32(acc.w));
        ulong row_off = ulong(t) * ulong(channels) + ulong(c0);
        if (mode == 0u) {
            *(device float4*)(out + row_off) = act;
        } else {
            float4 res = *(device const float4*)(residual_opt + row_off);
            *(device float4*)(out + row_off) += res + act;
        }
    }
}

// Race-free Conv State Shift/Update: writes last `state_len` rows of `[old_state, x_in]` into `new_state`.
// Wait: because `seq_len` can be < `state_len`, write into `state_dst` (can be in-place if we shift from oldest to newest?
// No, parallel threads would race if in-place when S < state_len! So copy to temp OR do sequential loop per channel!).
// Doing a 1-thread-per-channel loop updates `conv_state` IN-PLACE with ZERO races and ZERO temp buffer!
// Grid: (ceil(C / 256), 1, 1), TG: (256, 1, 1)
kernel void qwen4_update_conv_state_inplace(
    device float* conv_state [[buffer(0)]],
    device const float* x_in [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& state_len [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= channels || state_len == 0u || seq_len == 0u) return;

    if (seq_len >= state_len) {
        uint src_start = seq_len - state_len;
        for (uint i = 0; i < state_len; ++i) {
            conv_state[i * channels + c] = x_in[(src_start + i) * channels + c];
        }
    } else {
        uint keep = state_len - seq_len;
        // Shift left from oldest (0) to newest (keep - 1): safe in-place because each thread owns column `c`!
        for (uint i = 0; i < keep; ++i) {
            conv_state[i * channels + c] = conv_state[(i + seq_len) * channels + c];
        }
        for (uint i = 0; i < seq_len; ++i) {
            conv_state[(keep + i) * channels + c] = x_in[i * channels + c];
        }
    }
}

// =============================================================================
// 7. Fused FP32 Gated DeltaNet Recurrence + RMSNormGated (sigmoid/silu)
// =============================================================================
// Exact Qwen4 Gated DeltaNet:
//   num_k_heads = 16, head_k_dim = 128 (key_dim = 2048)
//   num_v_heads = 32, head_v_dim = 128 (value_dim = 4096)
//   qkv_conv: [S, 8192] = [Q(2048), K(2048), V(4096)]
//   state:    [32, 128, 128] FP32 (updated in-place!)
//   out:      [S, 4096] FP32 (already RMSNormGated with `z`!)
//
// Threadgroup design:
//   Grid: (num_v_heads = 32, 1, 1), TG: (256, 1, 1)
//   Each TG owns 1 value head `hv` (using `hk = hv / (num_v_heads / num_k_heads)`).
//   256 threads = 2 halves (`half_id = tid / 128`, `dv = tid % 128`).
//   Each thread holds 64 FP32 state elements `s_reg[64]` in registers -> `state` is read ONCE
//   before the token loop and written ONCE after all `S` tokens! Zero DRAM bottleneck during prefill!
kernel void qwen4_deltanet_recurrence_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* z_in [[buffer(3)]],
    device const uchar* a_log_bf16 [[buffer(4)]],
    device const uchar* dt_bias_bf16 [[buffer(5)]],
    device const uchar* norm_w_bf16 [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint& num_k_heads [[buffer(9)]],
    constant uint& num_v_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],      // 128
    constant uint& seq_len [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    constant uint& gate_is_sigmoid [[buffer(14)]], // 1 for Qwen4 ("sigmoid"), 0 for silu
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint hv = tgid;
    if (hv >= num_v_heads) return;

    uint heads_per_k = num_v_heads / num_k_heads;
    uint hk = hv / heads_per_k;
    uint key_dim = num_k_heads * head_dim;     // 2048
    uint value_dim = num_v_heads * head_dim;   // 4096
    uint conv_dim = key_dim * 2u + value_dim;  // 8192

    uint half_id = tid >> 7;    // 0 or 1
    uint dv = tid & 127u;       // 0..127
    uint k_start = half_id * 64u;

    // Load 64 elements of S[hv, k_start..k_start+64, dv] into thread registers once
    device float* state_head = state + hv * (head_dim * head_dim);
    float s_reg[64];
    for (uint i = 0; i < 64u; ++i) {
        s_reg[i] = state_head[(k_start + i) * head_dim + dv];
    }

    float a_log_exp = exp(load_bf16_u8(a_log_bf16, ulong(hv)));
    float dt_bias = load_bf16_u8(dt_bias_bf16, ulong(hv));
    float norm_w = load_bf16_u8(norm_w_bf16, ulong(dv));
    float q_scale = rsqrt(float(head_dim));

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float half_kv[2][128];
    threadgroup float half_out[2][128];
    threadgroup float sg_buf[8];
    threadgroup float scalar_sh[2]; // [decay, beta]
    threadgroup float norm_inv_rms_sh;

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    for (uint t = 0; t < seq_len; ++t) {
        device const float* row_qkv = qkv_conv + t * conv_dim;

        // 1. Load & L2-normalize Q and K into shared memory (first 128 threads)
        float q_val = 0.0f;
        float k_val = 0.0f;
        if (half_id == 0u) {
            q_val = row_qkv[hk * head_dim + dv];
            k_val = row_qkv[key_dim + hk * head_dim + dv];
        }
        float q_sq = simd_sum(q_val * q_val);
        float k_sq = simd_sum(k_val * k_val);
        if (lane == 0u && half_id == 0u) {
            sg_buf[sg] = q_sq;
            sg_buf[4u + sg] = k_sq;
        }
        if (tid == 0u) {
            float g_val = -a_log_exp * softplus_f32(a_in[t * num_v_heads + hv] + dt_bias);
            scalar_sh[0] = exp(g_val);
            scalar_sh[1] = sigmoid_f32(b_in[t * num_v_heads + hv]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (half_id == 0u) {
            float total_q_sq = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3];
            float total_k_sq = sg_buf[4] + sg_buf[5] + sg_buf[6] + sg_buf[7];
            q_sh[dv] = q_val * rsqrt(total_q_sq + 1e-6f) * q_scale;
            k_sh[dv] = k_val * rsqrt(total_k_sq + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = scalar_sh[0];
        float beta = scalar_sh[1];

        // 2. Decay state & compute kv_mem = sum_dk (S_decayed[dk, dv] * k[dk])
        float kv_part = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
            float sv = s_reg[i] * decay;
            s_reg[i] = sv;
            kv_part += sv * k_sh[k_start + i];
        }
        half_kv[half_id][dv] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = half_kv[0][dv] + half_kv[1][dv];
        float v_val = row_qkv[2u * key_dim + hv * head_dim + dv];
        float delta = (v_val - kv_mem) * beta;

        // 3. Delta update S += k * delta AND compute out = sum_dk (S[dk, dv] * q[dk])
        float out_part = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
            float sv = s_reg[i] + k_sh[k_start + i] * delta;
            s_reg[i] = sv;
            out_part += sv * q_sh[k_start + i];
        }
        half_out[half_id][dv] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. RMSNormGated (over head_dim=128) + gate(z) -> write out[t, hv, dv]
        float o_val = 0.0f;
        if (half_id == 0u) {
            o_val = half_out[0][dv] + half_out[1][dv];
        }
        float o_sq = simd_sum(o_val * o_val);
        if (lane == 0u && half_id == 0u) {
            sg_buf[sg] = o_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float total_o_sq = sg_buf[0] + sg_buf[1] + sg_buf[2] + sg_buf[3];
            norm_inv_rms_sh = rsqrt(total_o_sq / float(head_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (half_id == 0u) {
            float normed = o_val * norm_inv_rms_sh * norm_w;
            float z_val = z_in[t * value_dim + hv * head_dim + dv];
            float g_act = gate_is_sigmoid ? sigmoid_f32(z_val) : silu_f32(z_val);
            out[t * value_dim + hv * head_dim + dv] = normed * g_act;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write updated state back to device memory once
    for (uint i = 0; i < 64u; ++i) {
        state_head[(k_start + i) * head_dim + dv] = s_reg[i];
    }
}

// Fused DeltaNet B=1 Decode Conv1d(k=4, dilation=1) + SiLU + In-Place State Shift:
// Eliminates 30 dispatches + 30 full reads of conv_state per decode token!
// Grid: (ceil(channels / 256), 1, 1), TG: (256, 1, 1)
kernel void qwen4_deltanet_conv1d_step_f32(
    device const float* x_in [[buffer(0)]],
    device float* conv_state [[buffer(1)]], // [3, C]
    device const uchar* w_bf16 [[buffer(2)]], // [C, 4]
    device float* out [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= channels) return;

    float s0 = conv_state[c];
    float s1 = conv_state[channels + c];
    float s2 = conv_state[2u * channels + c];
    float x0 = x_in[c];

    ulong wb = ulong(c) * 4ul;
    float acc = s0 * load_bf16_u8(w_bf16, wb)
              + s1 * load_bf16_u8(w_bf16, wb + 1ul)
              + s2 * load_bf16_u8(w_bf16, wb + 2ul)
              + x0 * load_bf16_u8(w_bf16, wb + 3ul);

    out[c] = silu_f32(acc);
    conv_state[c] = s1;
    conv_state[channels + c] = s2;
    conv_state[2u * channels + c] = x0;
}

// Single-Pass Zero-Spill Vectorized float4 DeltaNet B=1 Decode Kernel (`seq_len == 1, head_dim == 128`):
// Grid: (num_v_heads=32, 1, 1), TG: (512, 1, 1) -> 16 simdgroups x 32 lanes (<=64 regs, proven 0.58 ms!)
kernel void qwen4_deltanet_recurrence_decode_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* z_in [[buffer(3)]],
    device const uchar* a_log_bf16 [[buffer(4)]],
    device const uchar* dt_bias_bf16 [[buffer(5)]],
    device const uchar* norm_w_bf16 [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint& num_k_heads [[buffer(9)]],
    constant uint& num_v_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],      // 128
    constant float& eps [[buffer(12)]],
    constant uint& gate_is_sigmoid [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint hv = tgid;
    if (hv >= num_v_heads) return;

    uint sg = tid >> 5;   // 0..15 (each sg owns 8 dk rows!)
    uint lane = tid & 31u; // 0..31 (each lane owns float4 at dv = lane * 4!)
    uint hk = hv / (num_v_heads / num_k_heads);
    uint key_dim = num_k_heads * head_dim; // 2048

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float4 sg_buf[16][32]; // 8 KB: reused for kv_part and out_part!
    threadgroup float scalar_sh[2];    // [decay, beta]

    if (sg == 0u) {
        float4 q4 = *(device const float4*)(qkv_conv + hk * head_dim + lane * 4u);
        float q_sq = simd_sum(dot(q4, q4));
        float q_sc = rsqrt(q_sq + 1e-6f) * rsqrt(float(head_dim));
        *(threadgroup float4*)(q_sh + lane * 4u) = q4 * q_sc;
        if (lane == 0u) {
            float a_log_exp = exp(load_bf16_u8(a_log_bf16, ulong(hv)));
            float dt_bias = load_bf16_u8(dt_bias_bf16, ulong(hv));
            float g_val = -a_log_exp * softplus_f32(a_in[hv] + dt_bias);
            scalar_sh[0] = exp(g_val);
            scalar_sh[1] = sigmoid_f32(b_in[hv]);
        }
    } else if (sg == 1u) {
        float4 k4 = *(device const float4*)(qkv_conv + key_dim + hk * head_dim + lane * 4u);
        float k_sq = simd_sum(dot(k4, k4));
        float k_sc = rsqrt(k_sq + 1e-6f);
        *(threadgroup float4*)(k_sh + lane * 4u) = k4 * k_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float decay = scalar_sh[0];
    float beta = scalar_sh[1];
    device float4* state_head4 = (device float4*)(state + hv * (head_dim * head_dim));
    uint k_start = sg * 8u;

    float4 s_reg[8];
    float4 kv_part = float4(0.0f);
    for (uint i = 0; i < 8u; ++i) {
        uint dk = k_start + i;
        float4 s4 = state_head4[dk * 32u + lane] * decay;
        s_reg[i] = s4;
        kv_part += s4 * k_sh[dk];
    }
    sg_buf[sg][lane] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 kv_mem = ((sg_buf[0][lane] + sg_buf[1][lane]) + (sg_buf[2][lane] + sg_buf[3][lane]))
                  + ((sg_buf[4][lane] + sg_buf[5][lane]) + (sg_buf[6][lane] + sg_buf[7][lane]))
                  + ((sg_buf[8][lane] + sg_buf[9][lane]) + (sg_buf[10][lane] + sg_buf[11][lane]))
                  + ((sg_buf[12][lane] + sg_buf[13][lane]) + (sg_buf[14][lane] + sg_buf[15][lane]));
    float4 v4 = *(device const float4*)(qkv_conv + 2u * key_dim + hv * head_dim + lane * 4u);
    float4 delta = (v4 - kv_mem) * beta;

    float4 out_part = float4(0.0f);
    for (uint i = 0; i < 8u; ++i) {
        uint dk = k_start + i;
        float4 s4 = s_reg[i] + delta * k_sh[dk];
        state_head4[dk * 32u + lane] = s4;
        out_part += s4 * q_sh[dk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sg_buf[sg][lane] = out_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 o4 = ((sg_buf[0][lane] + sg_buf[1][lane]) + (sg_buf[2][lane] + sg_buf[3][lane]))
                  + ((sg_buf[4][lane] + sg_buf[5][lane]) + (sg_buf[6][lane] + sg_buf[7][lane]))
                  + ((sg_buf[8][lane] + sg_buf[9][lane]) + (sg_buf[10][lane] + sg_buf[11][lane]))
                  + ((sg_buf[12][lane] + sg_buf[13][lane]) + (sg_buf[14][lane] + sg_buf[15][lane]));
        float o_sq = simd_sum(dot(o4, o4));
        float inv_rms = rsqrt(o_sq / float(head_dim) + eps);
        uint dv0 = lane * 4u;
        float4 nw = float4(
            load_bf16_u8(norm_w_bf16, ulong(dv0)),
            load_bf16_u8(norm_w_bf16, ulong(dv0 + 1u)),
            load_bf16_u8(norm_w_bf16, ulong(dv0 + 2u)),
            load_bf16_u8(norm_w_bf16, ulong(dv0 + 3u))
        );
        float4 z4 = *(device const float4*)(z_in + hv * head_dim + dv0);
        float4 g4 = gate_is_sigmoid
            ? float4(sigmoid_f32(z4.x), sigmoid_f32(z4.y), sigmoid_f32(z4.z), sigmoid_f32(z4.w))
            : float4(silu_f32(z4.x), silu_f32(z4.y), silu_f32(z4.z), silu_f32(z4.w));
        *(device float4*)(out + hv * head_dim + dv0) = (o4 * inv_rms * nw) * g4;
    }
}

// Safe TG=256 Vectorized float4 DeltaNet Small-Batch Kernel (`seq_len in 2..=8, head_dim == 128`):
// TG=256 (8 SGs x 32 lanes) is ALWAYS <= maxTotalThreadsPerThreadgroup on Apple8 GPU!
// Reads `state` ONCE into `float4 s_reg[16]` (or 2-pass L1-cached), writes `state` ONCE!
kernel void qwen4_deltanet_recurrence_small_batch_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const float* z_in [[buffer(3)]],
    device const uchar* a_log_bf16 [[buffer(4)]],
    device const uchar* dt_bias_bf16 [[buffer(5)]],
    device const uchar* norm_w_bf16 [[buffer(6)]],
    device float* state [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint& num_k_heads [[buffer(9)]],
    constant uint& num_v_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],
    constant float& eps [[buffer(12)]],
    constant uint& gate_is_sigmoid [[buffer(13)]],
    constant uint& seq_len [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint hv = tgid;
    if (hv >= num_v_heads) return;

    uint sg = tid >> 5;   // 0..7 (each sg owns 16 dk rows!)
    uint lane = tid & 31u; // 0..31 (each lane owns float4 at dv = lane * 4!)
    uint hk = hv / (num_v_heads / num_k_heads);
    uint key_dim = num_k_heads * head_dim;
    uint value_dim = num_v_heads * head_dim;
    uint conv_dim = key_dim * 2u + value_dim;
    uint dv0 = lane * 4u;
    uint k_start = sg * 16u;

    device float4* state_head4 = (device float4*)(state + hv * (head_dim * head_dim));
    float4 s_reg[16];
    for (uint i = 0u; i < 16u; ++i) {
        s_reg[i] = state_head4[(k_start + i) * 32u + lane];
    }

    float a_log_exp = (sg == 0u && lane == 0u) ? exp(load_bf16_u8(a_log_bf16, ulong(hv))) : 0.0f;
    float dt_bias = (sg == 0u && lane == 0u) ? load_bf16_u8(dt_bias_bf16, ulong(hv)) : 0.0f;
    float4 nw = float4(0.0f);
    if (sg == 0u) {
        nw = float4(
            load_bf16_u8(norm_w_bf16, ulong(dv0)),
            load_bf16_u8(norm_w_bf16, ulong(dv0 + 1u)),
            load_bf16_u8(norm_w_bf16, ulong(dv0 + 2u)),
            load_bf16_u8(norm_w_bf16, ulong(dv0 + 3u))
        );
    }

    threadgroup float q_sh[128];
    threadgroup float k_sh[128];
    threadgroup float4 sg_buf[8][32];
    threadgroup float scalar_sh[2];

    for (uint t = 0u; t < seq_len; ++t) {
        device const float* row_qkv = qkv_conv + ulong(t) * ulong(conv_dim);
        if (sg == 0u) {
            float4 q4 = *(device const float4*)(row_qkv + hk * head_dim + dv0);
            float q_sq = simd_sum(dot(q4, q4));
            float q_sc = rsqrt(q_sq + 1e-6f) * rsqrt(float(head_dim));
            *(threadgroup float4*)(q_sh + dv0) = q4 * q_sc;
            if (lane == 0u) {
                float g_val = -a_log_exp * softplus_f32(a_in[t * num_v_heads + hv] + dt_bias);
                scalar_sh[0] = exp(g_val);
                scalar_sh[1] = sigmoid_f32(b_in[t * num_v_heads + hv]);
            }
        } else if (sg == 1u) {
            float4 k4 = *(device const float4*)(row_qkv + key_dim + hk * head_dim + dv0);
            float k_sq = simd_sum(dot(k4, k4));
            float k_sc = rsqrt(k_sq + 1e-6f);
            *(threadgroup float4*)(k_sh + dv0) = k4 * k_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = scalar_sh[0];
        float beta = scalar_sh[1];
        float4 kv_part = float4(0.0f);
        for (uint i = 0u; i < 16u; ++i) {
            float4 s4 = s_reg[i] * decay;
            s_reg[i] = s4;
            kv_part += s4 * k_sh[k_start + i];
        }
        sg_buf[sg][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 kv_mem = ((sg_buf[0][lane] + sg_buf[1][lane]) + (sg_buf[2][lane] + sg_buf[3][lane]))
                      + ((sg_buf[4][lane] + sg_buf[5][lane]) + (sg_buf[6][lane] + sg_buf[7][lane]));
        float4 v4 = *(device const float4*)(row_qkv + 2u * key_dim + hv * head_dim + dv0);
        float4 delta = (v4 - kv_mem) * beta;

        float4 out_part = float4(0.0f);
        for (uint i = 0u; i < 16u; ++i) {
            float4 s4 = s_reg[i] + delta * k_sh[k_start + i];
            s_reg[i] = s4;
            out_part += s4 * q_sh[k_start + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sg_buf[sg][lane] = out_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float4 o4 = ((sg_buf[0][lane] + sg_buf[1][lane]) + (sg_buf[2][lane] + sg_buf[3][lane]))
                      + ((sg_buf[4][lane] + sg_buf[5][lane]) + (sg_buf[6][lane] + sg_buf[7][lane]));
            float o_sq = simd_sum(dot(o4, o4));
            float inv_rms = rsqrt(o_sq / float(head_dim) + eps);
            float4 z4 = *(device const float4*)(z_in + ulong(t) * ulong(value_dim) + hv * head_dim + dv0);
            float4 g4 = gate_is_sigmoid
                ? float4(sigmoid_f32(z4.x), sigmoid_f32(z4.y), sigmoid_f32(z4.z), sigmoid_f32(z4.w))
                : float4(silu_f32(z4.x), silu_f32(z4.y), silu_f32(z4.z), silu_f32(z4.w));
            *(device float4*)(out + ulong(t) * ulong(value_dim) + hv * head_dim + dv0) = (o4 * inv_rms * nw) * g4;
        }
        if (t + 1u < seq_len) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0u; i < 16u; ++i) {
        state_head4[(k_start + i) * 32u + lane] = s_reg[i];
    }
}

// =============================================================================
// 8. QSA Full Attention (Q/gate split, QK-Norm, Partial RoPE, Dense & Sparse, Indexer)
// =============================================================================
// Split `q_gate [S, 16, 512]` -> `q_out [S, 16, 256]` (RMSNorm + Partial RoPE) & `gate_out [S, 16, 256]`.
// Grid: (num_heads, seq_len, 1), TG: (256, 1, 1) (1 thread per head_dim=256!)
kernel void qwen4_qsa_prep_q_gate(
    device const float* q_gate_in [[buffer(0)]],
    device const uchar* q_norm_w [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],     // 256
    constant uint& rotary_dim [[buffer(6)]],   // 64
    constant uint& pos_start [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant uint& fold_one [[buffer(10)]],
    constant uint& seq_len [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h >= num_heads || s >= seq_len || tid >= head_dim) return;

    uint src_base = (s * num_heads + h) * (head_dim * 2u);
    uint dst_base = (s * num_heads + h) * head_dim;

    float qv = q_gate_in[src_base + tid];
    float gv = q_gate_in[src_base + head_dim + tid];
    gate_out[dst_base + tid] = gv;

    // RMSNorm over head_dim=256
    float sq = simd_sum(qv * qv);
    threadgroup float sg_sums[8];
    threadgroup float q_normed_sh[256];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tid < 8u) ? sg_sums[tid] : 0.0f;
    tot = simd_sum(tot);
    threadgroup float inv_rms_sh;
    if (tid == 0u) inv_rms_sh = rsqrt(tot / float(head_dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = (fold_one ? 1.0f : 0.0f) + load_bf16_u8(q_norm_w, ulong(tid));
    float qn = qv * inv_rms_sh * w;
    q_normed_sh[tid] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Partial RoPE (rotate_half on 0..rotary_dim, untouched rotary_dim..head_dim)
    uint half_rot = rotary_dim >> 1;
    if (tid < rotary_dim) {
        uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
        float freq = 1.0f / pow(rope_theta, float(pair_idx * 2u) / float(rotary_dim));
        float angle = float(pos_start + s) * freq;
        float c = cos(angle);
        float sn = sin(angle);
        float x1 = q_normed_sh[pair_idx];
        float x2 = q_normed_sh[pair_idx + half_rot];
        q_out[dst_base + tid] = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    } else {
        q_out[dst_base + tid] = qn;
    }
}

// K-Norm + Partial RoPE + store K & V into FP16 KV Cache `[max_ctx, num_kv_heads, head_dim]`.
// Grid: (num_kv_heads, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_qsa_prep_kv_store(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const uchar* k_norm_w [[buffer(2)]],
    device half* kv_k_cache [[buffer(3)]],
    device half* kv_v_cache [[buffer(4)]],
    constant uint& num_kv_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],     // 256
    constant uint& rotary_dim [[buffer(7)]],   // 64
    constant uint& pos_start [[buffer(8)]],
    constant float& rope_theta [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    constant uint& fold_one [[buffer(11)]],
    constant uint& seq_len [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint kh = tgid.x;
    uint s = tgid.y;
    if (kh >= num_kv_heads || s >= seq_len || tid >= head_dim) return;

    uint src_base = (s * num_kv_heads + kh) * head_dim;
    uint pos = pos_start + s;
    uint cache_base = (pos * num_kv_heads + kh) * head_dim;

    // Store V directly into FP16 KV cache
    kv_v_cache[cache_base + tid] = half(v_in[src_base + tid]);

    float kv = k_in[src_base + tid];
    float sq = simd_sum(kv * kv);
    threadgroup float sg_sums[8];
    threadgroup float k_normed_sh[256];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tid < 8u) ? sg_sums[tid] : 0.0f;
    tot = simd_sum(tot);
    threadgroup float inv_rms_sh;
    if (tid == 0u) inv_rms_sh = rsqrt(tot / float(head_dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = (fold_one ? 1.0f : 0.0f) + load_bf16_u8(k_norm_w, ulong(tid));
    float kn = kv * inv_rms_sh * w;
    k_normed_sh[tid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rotary_dim >> 1;
    float k_rot = kn;
    if (tid < rotary_dim) {
        uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
        float freq = 1.0f / pow(rope_theta, float(pair_idx * 2u) / float(rotary_dim));
        float angle = float(pos) * freq;
        float c = cos(angle);
        float sn = sin(angle);
        float x1 = k_normed_sh[pair_idx];
        float x2 = k_normed_sh[pair_idx + half_rot];
        k_rot = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    }
    kv_k_cache[cache_base + tid] = half(k_rot);
}

// QSA Indexer Step 1: Process `idx_qk [S, (4+1)*128]`:
//   - Stores raw_k [S, 128] into `idx_raw_k[pos_start + s, 128]` (FP16)
//   - Writes normalized + rotated `idx_q [S, 4, 128]` (FP32)
// Grid: (5, seq_len, 1), TG: (128, 1, 1) — h in 0..4 does Q, h == 4 stores raw_k!
kernel void qwen4_qsa_indexer_prep(
    device const float* idx_qk [[buffer(0)]],
    device const uchar* q_ln_w [[buffer(1)]],
    device float* idx_q_out [[buffer(2)]],
    device half* idx_raw_k_cache [[buffer(3)]],
    constant uint& idx_n_heads [[buffer(4)]],  // 4
    constant uint& idx_head_dim [[buffer(5)]], // 128
    constant uint& rotary_dim [[buffer(6)]],   // 64
    constant uint& pos_start [[buffer(7)]],
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant uint& fold_one [[buffer(10)]],
    constant uint& seq_len [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h > idx_n_heads || s >= seq_len || tid >= idx_head_dim) return;

    uint stride = (idx_n_heads + 1u) * idx_head_dim;
    float v = idx_qk[s * stride + h * idx_head_dim + tid];
    uint pos = pos_start + s;

    if (h == idx_n_heads) {
        idx_raw_k_cache[pos * idx_head_dim + tid] = half(v);
        return;
    }

    // Q layernorm + partial RoPE
    float sq = simd_sum(v * v);
    threadgroup float sg_sums[4];
    threadgroup float q_sh[128];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tid < 4u) ? sg_sums[tid] : 0.0f;
    tot = simd_sum(tot);
    threadgroup float inv_rms_sh;
    if (tid == 0u) inv_rms_sh = rsqrt(tot / float(idx_head_dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = (fold_one ? 1.0f : 0.0f) + load_bf16_u8(q_ln_w, ulong(tid));
    float qn = v * inv_rms_sh * w;
    q_sh[tid] = qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rotary_dim >> 1;
    float q_rot = qn;
    if (tid < rotary_dim) {
        uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
        float freq = 1.0f / pow(rope_theta, float(pair_idx * 2u) / float(rotary_dim));
        float angle = float(pos) * freq;
        float c = cos(angle);
        float sn = sin(angle);
        float x1 = q_sh[pair_idx];
        float x2 = q_sh[pair_idx + half_rot];
        q_rot = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    }
    idx_q_out[(s * idx_n_heads + h) * idx_head_dim + tid] = q_rot;
}

// QSA Indexer Step 2: Build compressed 4-token block keys for blocks `[block_start .. block_end)`.
// Mean in FP32 -> k_layernorm -> partial RoPE at `pos = block_id * compress_ratio`.
// Grid: (num_new_blocks, 1, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_compress_blocks(
    device const half* idx_raw_k_cache [[buffer(0)]],
    device const uchar* k_ln_w [[buffer(1)]],
    device half* idx_block_k_cache [[buffer(2)]],
    constant uint& block_start [[buffer(3)]],
    constant uint& num_new_blocks [[buffer(4)]],
    constant uint& compress_ratio [[buffer(5)]], // 4
    constant uint& idx_head_dim [[buffer(6)]],   // 128
    constant uint& rotary_dim [[buffer(7)]],     // 64
    constant float& rope_theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant uint& fold_one [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= num_new_blocks || tid >= idx_head_dim) return;
    uint b = block_start + tgid;
    uint tok_base = b * compress_ratio;

    float mean_v = 0.0f;
    for (uint r = 0; r < compress_ratio; ++r) {
        mean_v += float(idx_raw_k_cache[(tok_base + r) * idx_head_dim + tid]);
    }
    mean_v /= float(compress_ratio);

    float sq = simd_sum(mean_v * mean_v);
    threadgroup float sg_sums[4];
    threadgroup float k_sh[128];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tid < 4u) ? sg_sums[tid] : 0.0f;
    tot = simd_sum(tot);
    threadgroup float inv_rms_sh;
    if (tid == 0u) inv_rms_sh = rsqrt(tot / float(idx_head_dim) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w = (fold_one ? 1.0f : 0.0f) + load_bf16_u8(k_ln_w, ulong(tid));
    float kn = mean_v * inv_rms_sh * w;
    k_sh[tid] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rotary_dim >> 1;
    float k_rot = kn;
    if (tid < rotary_dim) {
        uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
        float freq = 1.0f / pow(rope_theta, float(pair_idx * 2u) / float(rotary_dim));
        float angle = float(tok_base) * freq;
        float c = cos(angle);
        float sn = sin(angle);
        float x1 = k_sh[pair_idx];
        float x2 = k_sh[pair_idx + half_rot];
        k_rot = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
    }
    idx_block_k_cache[b * idx_head_dim + tid] = half(k_rot);
}

// QSA Indexer Step 3 (only when kv_len > budget=2048):
// Score all blocks `b in 0..n_blocks` for each query `s in 0..seq_len`:
//   score[s, b] = sum_{h=0..3} max(0, dot(idx_q[s, h], idx_block_k[b])) / sqrt(128)
//   masked to -INFINITY for `b >= (pos_start + s + 1) / compress_ratio`.
// Grid: (ceil(n_blocks / 4), seq_len, 1), TG: (128, 1, 1) (1 simdgroup per block!)
kernel void qwen4_qsa_indexer_score_blocks(
    device const float* idx_q [[buffer(0)]],
    device const half* idx_block_k [[buffer(1)]],
    device float* scores_out [[buffer(2)]],
    constant uint& n_blocks [[buffer(3)]],
    constant uint& pos_start [[buffer(4)]],
    constant uint& compress_ratio [[buffer(5)]],
    constant uint& idx_n_heads [[buffer(6)]],
    constant uint& idx_head_dim [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint b = tgid.x * 4u + sg;
    uint s = tgid.y;
    if (b >= n_blocks || s >= seq_len) return;

    uint n_complete = (pos_start + s + 1u) / compress_ratio;
    if (b >= n_complete) {
        if (lane == 0u) scores_out[s * n_blocks + b] = -INFINITY;
        return;
    }

    device const half* bk = idx_block_k + b * idx_head_dim;
    // Load 4 dims per lane via coalesced half4 (32 * 4 = 128)
    uint d0 = lane * 4u;
    float4 kv = float4(*(device const half4*)(bk + d0));

    float total_relu = 0.0f;
    for (uint h = 0; h < idx_n_heads; ++h) {
        device const float* qh = idx_q + (s * idx_n_heads + h) * idx_head_dim;
        float4 qv = *(device const float4*)(qh + d0);
        float dp = simd_sum(dot(qv, kv));
        total_relu += max(dp, 0.0f);
    }
    if (lane == 0u) {
        scores_out[s * n_blocks + b] = total_relu * rsqrt(float(idx_head_dim));
    }
}

// Pure-GPU 3-Pass Radix Top-K Block Selector (eliminates ALL CPU syncs when kv_len > 2048!)
// Scores are non-negative finite floats (sum of ReLU dot products) or -INFINITY for masked blocks.
// For f >= 0.0, `as_type<uint>(f)` is strictly order-preserving (MSB 0, 31-bit unsigned)!
// Pass 1: 8-bit histogram on bits [30..23] (exponent) -> finds exact cutoff exponent bucket.
// Pass 2: 8-bit histogram on bits [22..15] (top 8 mantissa bits) inside that exponent -> exact 16-bit cutoff.
// Pass 3: Compact all blocks with key > cutoff, then fill remainder with key == cutoff up to `block_topk`.
// Grid: (seq_len, 1, 1), TG: (256, 1, 1)
kernel void qwen4_qsa_select_topk_blocks(
    device const float* scores [[buffer(0)]],
    device int* selected_blocks [[buffer(1)]],
    constant uint& n_blocks [[buffer(2)]],
    constant uint& pos_start [[buffer(3)]],
    constant uint& compress_ratio [[buffer(4)]],
    constant uint& block_topk [[buffer(5)]], // 512
    constant uint& seq_len [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= seq_len) return;

    device int* dst = selected_blocks + s * block_topk;
    uint n_complete = (pos_start + s + 1u) / compress_ratio;
    uint visible = min(n_complete, n_blocks);

    // Fast path: all visible blocks fit within budget
    if (visible <= block_topk) {
        for (uint i = tid; i < block_topk; i += 256u) {
            dst[i] = (i < visible) ? int(i) : -1;
        }
        return;
    }

    device const float* row = scores + s * n_blocks;
    threadgroup atomic_uint hist[256];
    threadgroup uint cut_hi_sh;
    threadgroup uint rem_after_hi_sh;
    threadgroup uint cut_lo_sh;
    threadgroup atomic_uint out_cnt;

    // Pass 1: Histogram of top 8 bits `hi = (bits >> 23) & 0xFF` (non-negative float exponent 0..255)
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < visible; b += 256u) {
        float sc = row[b];
        uint key = (sc >= 0.0f && isfinite(sc)) ? as_type<uint>(sc) : 0u;
        uint hi = (key >> 23) & 0xFFu;
        atomic_fetch_add_explicit(&hist[hi], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cum = 0u;
        uint cut_hi = 0u;
        uint rem = block_topk;
        for (int b = 255; b >= 0; --b) {
            uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (cum + c >= block_topk) {
                cut_hi = uint(b);
                rem = block_topk - cum;
                break;
            }
            cum += c;
        }
        cut_hi_sh = cut_hi;
        rem_after_hi_sh = rem;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cut_hi = cut_hi_sh;
    uint rem_hi = rem_after_hi_sh;

    // Pass 2: Histogram of next 8 bits `lo = (bits >> 15) & 0xFF` for blocks with `hi == cut_hi`
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < visible; b += 256u) {
        float sc = row[b];
        uint key = (sc >= 0.0f && isfinite(sc)) ? as_type<uint>(sc) : 0u;
        if (((key >> 23) & 0xFFu) == cut_hi) {
            uint lo = (key >> 15) & 0xFFu;
            atomic_fetch_add_explicit(&hist[lo], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cum = 0u;
        uint cut_lo = 0u;
        for (int b = 255; b >= 0; --b) {
            uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (cum + c >= rem_hi) {
                cut_lo = uint(b);
                break;
            }
            cum += c;
        }
        cut_lo_sh = cut_lo;
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint thresh16 = (cut_hi << 8) | cut_lo_sh;

    // Pass 3a: Emit all blocks strictly above 16-bit threshold
    for (uint b = tid; b < visible; b += 256u) {
        float sc = row[b];
        uint key = (sc >= 0.0f && isfinite(sc)) ? as_type<uint>(sc) : 0u;
        uint k16 = (key >> 15) & 0xFFFFu;
        if (k16 > thresh16) {
            uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (slot < block_topk) {
                dst[slot] = int(b);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3b: Fill remaining slots up to `block_topk` with blocks at exact threshold
    for (uint b = tid; b < visible; b += 256u) {
        if (atomic_load_explicit(&out_cnt, memory_order_relaxed) >= block_topk) break;
        float sc = row[b];
        uint key = (sc >= 0.0f && isfinite(sc)) ? as_type<uint>(sc) : 0u;
        uint k16 = (key >> 15) & 0xFFFFu;
        if (k16 == thresh16) {
            uint slot = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (slot < block_topk) {
                dst[slot] = int(b);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint filled = atomic_load_explicit(&out_cnt, memory_order_relaxed);
    for (uint i = filled + tid; i < block_topk; i += 256u) {
        dst[i] = -1;
    }
}

// Fused Single-Dispatch QSA Decode Prep (`s == 1`): runs Q/gate split+norm+RoPE (`0..16`),
// KV norm+RoPE+store (`16..18`), and Indexer Q/K prep (`18..23`) concurrently in ONE dispatch!
// Eliminates 20 serial dispatches per decode token across the 10 QSA layers!
// Grid: (num_heads + num_kv_heads + idx_n_heads + 1, 1, 1), TG: (256, 1, 1)
struct QsaPrepAllParams {
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint idx_n_heads;
    uint idx_head_dim;
    uint rotary_dim;
    uint pos;
    uint fold_one;
    float rope_theta;
    float eps;
};

kernel void qwen4_qsa_prep_all_decode(
    device const float* q_gate_in [[buffer(0)]],
    device const uchar* q_norm_w [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* gate_out [[buffer(3)]],
    device const float* k_in [[buffer(4)]],
    device const float* v_in [[buffer(5)]],
    device const uchar* k_norm_w [[buffer(6)]],
    device half* kv_k_cache [[buffer(7)]],
    device half* kv_v_cache [[buffer(8)]],
    device const float* idx_qk [[buffer(9)]],
    device const uchar* idx_q_ln_w [[buffer(10)]],
    device float* idx_q_out [[buffer(11)]],
    device half* idx_raw_k_cache [[buffer(12)]],
    constant QsaPrepAllParams& p [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint half_rot = p.rotary_dim >> 1;
    float add_one = p.fold_one ? 1.0f : 0.0f;

    threadgroup float sg_sums[8];
    threadgroup float normed_sh[256];
    threadgroup float inv_rms_sh;

    if (tgid < p.num_heads) {
        uint h = tgid;
        if (tid >= p.head_dim) return;
        uint src_base = h * (p.head_dim * 2u);
        uint dst_base = h * p.head_dim;
        float qv = q_gate_in[src_base + tid];
        gate_out[dst_base + tid] = q_gate_in[src_base + p.head_dim + tid];

        float sq = simd_sum(qv * qv);
        if (lane == 0u) sg_sums[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 8u) ? sg_sums[tid] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) inv_rms_sh = rsqrt(tot / float(p.head_dim) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qn = qv * inv_rms_sh * (add_one + load_bf16_u8(q_norm_w, ulong(tid)));
        normed_sh[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.rotary_dim) {
            uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / pow(p.rope_theta, float(pair_idx * 2u) / float(p.rotary_dim));
            float angle = float(p.pos) * freq;
            float c = cos(angle);
            float sn = sin(angle);
            float x1 = normed_sh[pair_idx];
            float x2 = normed_sh[pair_idx + half_rot];
            q_out[dst_base + tid] = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
        } else {
            q_out[dst_base + tid] = qn;
        }
        return;
    }

    uint kv_end = p.num_heads + p.num_kv_heads;
    if (tgid < kv_end) {
        uint kh = tgid - p.num_heads;
        if (tid >= p.head_dim) return;
        uint src_base = kh * p.head_dim;
        uint cache_base = (p.pos * p.num_kv_heads + kh) * p.head_dim;
        kv_v_cache[cache_base + tid] = half(v_in[src_base + tid]);

        float kv = k_in[src_base + tid];
        float sq = simd_sum(kv * kv);
        if (lane == 0u) sg_sums[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (tid < 8u) ? sg_sums[tid] : 0.0f;
        tot = simd_sum(tot);
        if (tid == 0u) inv_rms_sh = rsqrt(tot / float(p.head_dim) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kn = kv * inv_rms_sh * (add_one + load_bf16_u8(k_norm_w, ulong(tid)));
        normed_sh[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float k_rot = kn;
        if (tid < p.rotary_dim) {
            uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / pow(p.rope_theta, float(pair_idx * 2u) / float(p.rotary_dim));
            float angle = float(p.pos) * freq;
            float c = cos(angle);
            float sn = sin(angle);
            float x1 = normed_sh[pair_idx];
            float x2 = normed_sh[pair_idx + half_rot];
            k_rot = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
        }
        kv_k_cache[cache_base + tid] = half(k_rot);
        return;
    }

    uint ih = tgid - kv_end;
    if (ih > p.idx_n_heads) return;
    if (ih == p.idx_n_heads) {
        if (tid < p.idx_head_dim) {
            idx_raw_k_cache[p.pos * p.idx_head_dim + tid] = half(idx_qk[ih * p.idx_head_dim + tid]);
        }
        return;
    }

    float v = (tid < p.idx_head_dim) ? idx_qk[ih * p.idx_head_dim + tid] : 0.0f;
    float sq = simd_sum(v * v);
    if (lane == 0u) sg_sums[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 4u) ? sg_sums[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) inv_rms_sh = rsqrt(tot / float(p.idx_head_dim) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qn = 0.0f;
    if (tid < p.idx_head_dim) {
        qn = v * inv_rms_sh * (add_one + load_bf16_u8(idx_q_ln_w, ulong(tid)));
        normed_sh[tid] = qn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.idx_head_dim) {
        float q_rot = qn;
        if (tid < p.rotary_dim) {
            uint pair_idx = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / pow(p.rope_theta, float(pair_idx * 2u) / float(p.rotary_dim));
            float angle = float(p.pos) * freq;
            float c = cos(angle);
            float sn = sin(angle);
            float x1 = normed_sh[pair_idx];
            float x2 = normed_sh[pair_idx + half_rot];
            q_rot = (tid < half_rot) ? (x1 * c - x2 * sn) : (x2 * c + x1 * sn);
        }
        idx_q_out[ih * p.idx_head_dim + tid] = q_rot;
    }
}

// ZERO-BARRIER GQA-4 Split-K Flash Dense Attention for B=1 decode (`kv_len <= 2048, head_dim == 256`):
//   4 SGs/TG = 4 query heads sharing the SAME KV head in L1, 1 SG/head, 8 dims/lane (`half4 x 2`) -> ZERO barriers!
//   Grid: (num_heads / 4, num_splits, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_attention_dense_splitk_gqa4(
    device const float* q_in [[buffer(0)]],
    device const half* kv_k_cache [[buffer(1)]],
    device const half* kv_v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]], // [num_heads, num_splits, head_dim]
    device float* partial_ml [[buffer(4)]],  // [num_heads, num_splits, 2]
    constant uint& num_heads [[buffer(5)]],
    constant uint& num_kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& q_pos [[buffer(8)]],
    constant uint& num_splits [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint h = tgid.x * 8u + sg;
    uint sp = tgid.y;
    if (h >= num_heads || sp >= num_splits) return;

    uint kh = h / (num_heads / num_kv_heads);
    uint d0 = lane * 8u;
    float4 q_lo = *(device const float4*)(q_in + h * head_dim + d0);
    float4 q_hi = *(device const float4*)(q_in + h * head_dim + d0 + 4u);
    float scale = rsqrt(float(head_dim));

    uint kv_end = q_pos + 1u;
    uint chunk = (kv_end + num_splits - 1u) / num_splits;
    uint pos_start = sp * chunk;
    uint pos_end = min(pos_start + chunk, kv_end);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    for (uint pos = pos_start; pos < pos_end; ++pos) {
        uint k_base = (pos * num_kv_heads + kh) * head_dim + d0;
        half4 k_lo = *(device const half4*)(kv_k_cache + k_base);
        half4 k_hi = *(device const half4*)(kv_k_cache + k_base + 4u);
        float score = simd_sum(dot(q_lo, float4(k_lo)) + dot(q_hi, float4(k_hi))) * scale;
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        half4 v_lo = *(device const half4*)(kv_v_cache + k_base);
        half4 v_hi = *(device const half4*)(kv_v_cache + k_base + 4u);
        acc_lo = acc_lo * alpha + p * float4(v_lo);
        acc_hi = acc_hi * alpha + p * float4(v_hi);
        m_i = m_new;
    }

    uint out_base = (h * num_splits + sp) * head_dim + d0;
    *(device float4*)(partial_out + out_base) = acc_lo;
    *(device float4*)(partial_out + out_base + 4u) = acc_hi;
    if (lane == 0u) {
        uint ml_base = (h * num_splits + sp) * 2u;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1u] = l_i;
    }
}

// ZERO-BARRIER GQA-8 Split-K Flash Sparse Attention for B=1 decode (`kv_len > 2048, head_dim == 256`):
//   ALL 8 query heads of ONE KV head share the same TG (`TG = 256 = 8 SGs`) -> 8x L1 KV sharing, 2x fewer KV loads!
//   Grid: (num_kv_heads = 2, num_splits = 16, 1), TG: (256, 1, 1)
kernel void qwen4_qsa_attention_sparse_splitk(
    device const float* q_in [[buffer(0)]],
    device const half* kv_k_cache [[buffer(1)]],
    device const half* kv_v_cache [[buffer(2)]],
    device const int* selected_blocks [[buffer(3)]],
    device float* partial_out [[buffer(4)]], // [num_heads, num_splits, head_dim]
    device float* partial_ml [[buffer(5)]],  // [num_heads, num_splits, 2] (m_i, l_i)
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant uint& q_pos [[buffer(9)]],
    constant uint& block_topk [[buffer(10)]],
    constant uint& compress_ratio [[buffer(11)]],
    constant uint& num_splits [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint h = tgid.x * 8u + sg;
    uint sp = tgid.y;
    if (h >= num_heads || sp >= num_splits) return;

    uint kh = h / (num_heads / num_kv_heads);
    uint d0 = lane * 8u;
    float4 q_lo = *(device const float4*)(q_in + h * head_dim + d0);
    float4 q_hi = *(device const float4*)(q_in + h * head_dim + d0 + 4u);
    float scale = rsqrt(float(head_dim));
    uint n_complete = (q_pos + 1u) / compress_ratio;

    uint blocks_per_split = (block_topk + num_splits - 1u) / num_splits;
    uint b_start = sp * blocks_per_split;
    uint b_end = min(b_start + blocks_per_split, block_topk);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    for (uint bi = b_start; bi < b_end; ++bi) {
        int b = selected_blocks[bi];
        if (b < 0) continue;
        uint tok_base = uint(b) * compress_ratio;
        for (uint r = 0; r < compress_ratio; ++r) {
            uint pos = tok_base + r;
            if (pos > q_pos) continue;
            uint k_base = (pos * num_kv_heads + kh) * head_dim + d0;
            half4 k_lo = *(device const half4*)(kv_k_cache + k_base);
            half4 k_hi = *(device const half4*)(kv_k_cache + k_base + 4u);
            float score = simd_sum(dot(q_lo, float4(k_lo)) + dot(q_hi, float4(k_hi))) * scale;
            float m_new = max(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            float p = exp(score - m_new);
            l_i = l_i * alpha + p;
            half4 v_lo = *(device const half4*)(kv_v_cache + k_base);
            half4 v_hi = *(device const half4*)(kv_v_cache + k_base + 4u);
            acc_lo = acc_lo * alpha + p * float4(v_lo);
            acc_hi = acc_hi * alpha + p * float4(v_hi);
            m_i = m_new;
        }
    }

    if (sp == num_splits - 1u) {
        uint tail_start = n_complete * compress_ratio;
        for (uint pos = tail_start; pos <= q_pos; ++pos) {
            uint k_base = (pos * num_kv_heads + kh) * head_dim + d0;
            half4 k_lo = *(device const half4*)(kv_k_cache + k_base);
            half4 k_hi = *(device const half4*)(kv_k_cache + k_base + 4u);
            float score = simd_sum(dot(q_lo, float4(k_lo)) + dot(q_hi, float4(k_hi))) * scale;
            float m_new = max(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            float p = exp(score - m_new);
            l_i = l_i * alpha + p;
            half4 v_lo = *(device const half4*)(kv_v_cache + k_base);
            half4 v_hi = *(device const half4*)(kv_v_cache + k_base + 4u);
            acc_lo = acc_lo * alpha + p * float4(v_lo);
            acc_hi = acc_hi * alpha + p * float4(v_hi);
            m_i = m_new;
        }
    }

    uint out_base = (h * num_splits + sp) * head_dim + d0;
    *(device float4*)(partial_out + out_base) = acc_lo;
    *(device float4*)(partial_out + out_base + 4u) = acc_hi;
    if (lane == 0u) {
        uint ml_base = (h * num_splits + sp) * 2u;
        partial_ml[ml_base] = m_i;
        partial_ml[ml_base + 1u] = l_i;
    }
}

// Split-K Reduce + Sigmoid Output Gate for QSA B=1 decode:
// Grid: (num_heads=16, 1, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_splitk_reduce(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device const float* gate_in [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& num_splits [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid;
    if (h >= num_heads || tid >= 128u) return;

    float m_max = -INFINITY;
    for (uint sp = 0; sp < num_splits; ++sp) {
        float m_s = partial_ml[(h * num_splits + sp) * 2u];
        m_max = max(m_max, m_s);
    }

    float l_tot = 0.0f;
    float2 acc = float2(0.0f);
    for (uint sp = 0; sp < num_splits; ++sp) {
        uint ml_base = (h * num_splits + sp) * 2u;
        float m_s = partial_ml[ml_base];
        float l_s = partial_ml[ml_base + 1u];
        if (l_s <= 0.0f || m_s == -INFINITY) continue;
        float w = exp(m_s - m_max);
        l_tot += l_s * w;
        uint p_base = (h * num_splits + sp) * head_dim + tid * 2u;
        acc += *(device const float2*)(partial_out + p_base) * w;
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint o_base = h * head_dim + tid * 2u;
    float2 g2 = *(device const float2*)(gate_in + o_base);
    *(device float2*)(attn_out + o_base) = float2(
        (acc.x * inv_l) * sigmoid_f32(g2.x),
        (acc.y * inv_l) * sigmoid_f32(g2.y)
    );
}

// QSA Dense Causal Attention + Sigmoid Output Gate (used when kv_len <= 2048; coalesced half2 loads!)
// Grid: (num_heads=16, seq_len, 1), TG: (128, 1, 1) — each thread owns contiguous half2 at tid*2!
kernel void qwen4_qsa_attention_dense(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* kv_k_cache [[buffer(2)]],
    device const half* kv_v_cache [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],      // 16
    constant uint& num_kv_heads [[buffer(6)]],   // 2
    constant uint& head_dim [[buffer(7)]],       // 256
    constant uint& pos_start [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h >= num_heads || s >= seq_len || tid >= 128u) return;

    uint kh = h / (num_heads / num_kv_heads);
    uint q_base = (s * num_heads + h) * head_dim + tid * 2u;
    float2 q2 = *(device const float2*)(q_in + q_base);
    float scale = rsqrt(float(head_dim));
    uint kv_end = pos_start + s + 1u;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float2 acc = float2(0.0f);

    threadgroup float sg_dots[4];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    for (uint pos = 0; pos < kv_end; ++pos) {
        uint k_base = (pos * num_kv_heads + kh) * head_dim + tid * 2u;
        half2 k2 = *(device const half2*)(kv_k_cache + k_base);
        float dp = simd_sum(q2.x * float(k2.x) + q2.y * float(k2.y));
        if (lane == 0u) sg_dots[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = (sg_dots[0] + sg_dots[1] + sg_dots[2] + sg_dots[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        half2 v2 = *(device const half2*)(kv_v_cache + k_base);
        acc = acc * alpha + p * float2(float(v2.x), float(v2.y));
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float2 g2 = *(device const float2*)(gate_in + q_base);
    *(device float2*)(attn_out + q_base) = float2(
        (acc.x * inv_l) * sigmoid_f32(g2.x),
        (acc.y * inv_l) * sigmoid_f32(g2.y)
    );
}

// QSA Sparse Block-Indexed Attention + Sigmoid Output Gate (used when kv_len > 2048; coalesced half2 loads!)
// Grid: (num_heads=16, seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_attention_sparse(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* kv_k_cache [[buffer(2)]],
    device const half* kv_v_cache [[buffer(3)]],
    device const int* selected_blocks [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant uint& pos_start [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    constant uint& block_topk [[buffer(11)]],     // 512
    constant uint& compress_ratio [[buffer(12)]], // 4
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h >= num_heads || s >= seq_len || tid >= 128u) return;

    uint kh = h / (num_heads / num_kv_heads);
    uint q_base = (s * num_heads + h) * head_dim + tid * 2u;
    float2 q2 = *(device const float2*)(q_in + q_base);
    float scale = rsqrt(float(head_dim));
    uint q_pos = pos_start + s;
    uint n_complete = (q_pos + 1u) / compress_ratio;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float2 acc = float2(0.0f);

    threadgroup float sg_dots[4];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    device const int* blocks_row = selected_blocks + s * block_topk;

    for (uint bi = 0; bi < block_topk; ++bi) {
        int b = blocks_row[bi];
        if (b < 0) continue;
        uint tok_base = uint(b) * compress_ratio;
        for (uint r = 0; r < compress_ratio; ++r) {
            uint pos = tok_base + r;
            if (pos > q_pos) continue;
            uint k_base = (pos * num_kv_heads + kh) * head_dim + tid * 2u;
            half2 k2 = *(device const half2*)(kv_k_cache + k_base);
            float dp = simd_sum(q2.x * float(k2.x) + q2.y * float(k2.y));
            if (lane == 0u) sg_dots[sg] = dp;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float score = (sg_dots[0] + sg_dots[1] + sg_dots[2] + sg_dots[3]) * scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float m_new = max(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
            float p = exp(score - m_new);
            l_i = l_i * alpha + p;
            half2 v2 = *(device const half2*)(kv_v_cache + k_base);
            acc = acc * alpha + p * float2(float(v2.x), float(v2.y));
            m_i = m_new;
        }
    }

    uint tail_start = n_complete * compress_ratio;
    for (uint pos = tail_start; pos <= q_pos; ++pos) {
        uint k_base = (pos * num_kv_heads + kh) * head_dim + tid * 2u;
        half2 k2 = *(device const half2*)(kv_k_cache + k_base);
        float dp = simd_sum(q2.x * float(k2.x) + q2.y * float(k2.y));
        if (lane == 0u) sg_dots[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = (sg_dots[0] + sg_dots[1] + sg_dots[2] + sg_dots[3]) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        half2 v2 = *(device const half2*)(kv_v_cache + k_base);
        acc = acc * alpha + p * float2(float(v2.x), float(v2.y));
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float2 g2 = *(device const float2*)(gate_in + q_base);
    *(device float2*)(attn_out + q_base) = float2(
        (acc.x * inv_l) * sigmoid_f32(g2.x),
        (acc.y * inv_l) * sigmoid_f32(g2.y)
    );
}

// =============================================================================
// 9. Sparse MoE Router Top-K Softmax + Switch-MoE 4-bit Fused Kernels
// =============================================================================
// ZERO-BARRIER 1-Simdgroup (`TG = 32`) Register Top-K Softmax (`num_experts <= 256, top_k <= 16`):
// Each of the 32 lanes holds 8 contiguous experts in registers -> 8 `simd_max` rounds, ZERO barriers!
// Exact deterministic tie-breaking (lowest expert ID wins).
// Grid: (seq_len, 1, 1), TG: (32, 1, 1)
kernel void qwen4_moe_topk_softmax(
    device const float* router_logits [[buffer(0)]],
    device uint* topk_ids [[buffer(1)]],
    device float* topk_weights [[buffer(2)]],
    constant uint& num_experts [[buffer(3)]], // 256
    constant uint& top_k [[buffer(4)]],       // 8
    constant uint& seq_len [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid;
    if (s >= seq_len) return;

    device const float* row = router_logits + s * num_experts;
    float v[8];
    uint base_e = tid * 8u;
    for (uint i = 0; i < 8u; ++i) {
        uint e = base_e + i;
        v[i] = (e < num_experts) ? row[e] : -INFINITY;
    }

    float best_vals[16];
    uint best_ids[16];

    for (uint k = 0; k < top_k; ++k) {
        float lmax = v[0];
        uint lidx = 0u;
        for (uint i = 1; i < 8u; ++i) {
            if (v[i] > lmax) {
                lmax = v[i];
                lidx = i;
            }
        }
        float gmax = simd_max(lmax);
        uint mask = (lmax == gmax) ? (1u << tid) : 0u;
        uint win_lane = ctz(simd_or(mask));
        uint win_expert = simd_broadcast(base_e + lidx, win_lane);
        if (tid == win_lane) {
            v[lidx] = -INFINITY;
        }
        best_vals[k] = gmax;
        best_ids[k] = win_expert;
    }

    if (tid == 0u) {
        float max_v = best_vals[0];
        float sum_e = 0.0f;
        for (uint k = 0; k < top_k; ++k) {
            best_vals[k] = exp(best_vals[k] - max_v);
            sum_e += best_vals[k];
        }
        float inv_sum = 1.0f / max(sum_e, 1e-20f);
        for (uint k = 0; k < top_k; ++k) {
            topk_ids[s * top_k + k] = best_ids[k];
            topk_weights[s * top_k + k] = best_vals[k] * inv_sum;
        }
    }
}

// Switch-MoE 4-bit Fused Gate + Up + SiLU (128-bit uint4 zero-shuffle group-64!):
//   8 lanes/row, 4 rows/SG, 2 SGs/TG = 8 rows/TG -> 64 * 8 = 512 TGs for inter_dim=512, top_k=8!
//   Grid: (ceil(inter_dim / 8), top_k, seq_len), TG: (64, 1, 1)
kernel void qwen4_switch_moe_gate_up_silu_q4(
    device const float* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uint4* gate_w [[buffer(2)]],
    device const uchar* gate_s [[buffer(3)]],
    device const uchar* gate_b [[buffer(4)]],
    device const uint4* up_w [[buffer(5)]],
    device const uchar* up_s [[buffer(6)]],
    device const uchar* up_b [[buffer(7)]],
    device float* inter_out [[buffer(8)]],
    constant uint& in_dim [[buffer(9)]],
    constant uint& inter_dim [[buffer(10)]],
    constant uint& group_size [[buffer(11)]],
    constant uint& top_k [[buffer(12)]],
    constant uint& seq_len [[buffer(13)]],
    constant uint& gate_byte_rem [[buffer(14)]],
    constant uint& up_byte_rem [[buffer(15)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;   // 0..3
    uint sub_lane = lane & 7u; // 0..7
    uint row = tgid.x * 8u + sg * 4u + sub_id;
    uint k_idx = tgid.y;
    uint s = tgid.z;
    if (row >= inter_dim || k_idx >= top_k || s >= seq_len) return;

    uint e = topk_ids[s * top_k + k_idx];
    uint num_groups = in_dim >> 6; // group_size == 64
    uint u4_per_row = num_groups << 1;

    ulong row_global = ulong(e) * ulong(inter_dim) + ulong(row);
    ulong w_base = row_global * ulong(u4_per_row);
    ulong sb_base = row_global * ulong(num_groups);
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(in_dim));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;

        float4 x0 = x4[x_base + 0u], x1 = x4[x_base + 1u], x2 = x4[x_base + 2u], x3 = x4[x_base + 3u];
        float4 x4v = x4[x_base + 4u], x5 = x4[x_base + 5u], x6 = x4[x_base + 6u], x7 = x4[x_base + 7u];
        float4 xs0 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sum_x = xs0.x + xs0.y + xs0.z + xs0.w;

        float dqg = q4_u4_dot32(load_u4_unaligned(gate_w, w_base + u4_off, gate_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
        float dqu = q4_u4_dot32(load_u4_unaligned(up_w, w_base + u4_off, up_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);

        x0 = x4[x_base + 8u];  x1 = x4[x_base + 9u];  x2 = x4[x_base + 10u]; x3 = x4[x_base + 11u];
        x4v = x4[x_base + 12u]; x5 = x4[x_base + 13u]; x6 = x4[x_base + 14u]; x7 = x4[x_base + 15u];
        float4 xs1 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        sum_x += xs1.x + xs1.y + xs1.z + xs1.w;

        dqg += q4_u4_dot32(load_u4_unaligned(gate_w, w_base + u4_off + 1ul, gate_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
        dqu += q4_u4_dot32(load_u4_unaligned(up_w, w_base + u4_off + 1ul, up_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);

        ulong sb = sb_base + ulong(g);
        acc_g += load_bf16_u8(gate_s, sb) * dqg + load_bf16_u8(gate_b, sb) * sum_x;
        acc_u += load_bf16_u8(up_s, sb) * dqu + load_bf16_u8(up_b, sb) * sum_x;
    }

    acc_g += simd_shuffle_xor(acc_g, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u);
    acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_u += simd_shuffle_xor(acc_u, 1u);
    if (sub_lane == 0u) {
        inter_out[(s * top_k + k_idx) * inter_dim + row] = silu_f32(acc_g) * acc_u;
    }
}

// Switch-MoE 4-bit Weighted Down-Projection Accumulate (128-bit uint4 zero-shuffle, 2 rows/sub-SIMD!):
//   8 lanes/row, 2 rows/sub-SIMD, 2 SGs/TG = 16 rows/TG -> 128 TGs for out_dim=2048!
//   For inter_dim=512 (8 groups of 64), each lane does EXACTLY 1 group per expert!
//   Grid: (ceil(out_dim / 16), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_switch_moe_down_accum_q4(
    device const float* inter_in [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uint4* down_w [[buffer(3)]],
    device const uchar* down_s [[buffer(4)]],
    device const uchar* down_b [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant uint& inter_dim [[buffer(7)]],
    constant uint& out_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& top_k [[buffer(10)]],
    constant uint& seq_len [[buffer(11)]],
    constant uint& down_byte_rem [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row0 = (tgid.x * 8u + sg * 4u + sub_id) * 2u;
    uint s = tgid.y;
    if (row0 >= out_dim || s >= seq_len) return;
    bool h1 = (row0 + 1u) < out_dim;

    uint num_groups = inter_dim >> 6; // 8 for inter_dim=512
    uint u4_per_row = num_groups << 1;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint k_idx = 0; k_idx < top_k; ++k_idx) {
        uint e = topk_ids[s * top_k + k_idx];
        float rw = topk_weights[s * top_k + k_idx];
        device const float4* x4 = (device const float4*)(inter_in + ulong(s * top_k + k_idx) * ulong(inter_dim));
        ulong rg0 = ulong(e) * ulong(out_dim) + ulong(row0);
        ulong w0 = rg0 * ulong(u4_per_row);
        ulong w1 = w0 + ulong(u4_per_row);
        ulong sb0 = rg0 * ulong(num_groups);
        ulong sb1 = sb0 + ulong(num_groups);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint g = sub_lane; g < num_groups; g += 8u) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;

            float4 x0 = x4[x_base + 0u], x1 = x4[x_base + 1u], x2 = x4[x_base + 2u], x3 = x4[x_base + 3u];
            float4 x4v = x4[x_base + 4u], x5 = x4[x_base + 5u], x6 = x4[x_base + 6u], x7 = x4[x_base + 7u];
            float4 xs0 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            float sum_x = xs0.x + xs0.y + xs0.z + xs0.w;

            float dq0 = q4_u4_dot32(load_u4_unaligned(down_w, w0 + u4_off, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
            float dq1 = h1 ? q4_u4_dot32(load_u4_unaligned(down_w, w1 + u4_off, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7) : 0.0f;

            x0 = x4[x_base + 8u];  x1 = x4[x_base + 9u];  x2 = x4[x_base + 10u]; x3 = x4[x_base + 11u];
            x4v = x4[x_base + 12u]; x5 = x4[x_base + 13u]; x6 = x4[x_base + 14u]; x7 = x4[x_base + 15u];
            float4 xs1 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            sum_x += xs1.x + xs1.y + xs1.z + xs1.w;

            dq0 += q4_u4_dot32(load_u4_unaligned(down_w, w0 + u4_off + 1ul, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
            acc0 += load_bf16_u8(down_s, sb0 + ulong(g)) * dq0 + load_bf16_u8(down_b, sb0 + ulong(g)) * sum_x;

            if (h1) {
                dq1 += q4_u4_dot32(load_u4_unaligned(down_w, w1 + u4_off + 1ul, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
                acc1 += load_bf16_u8(down_s, sb1 + ulong(g)) * dq1 + load_bf16_u8(down_b, sb1 + ulong(g)) * sum_x;
            }
        }
        total0 += rw * acc0;
        if (h1) total1 += rw * acc1;
    }

    total0 += simd_shuffle_xor(total0, 4u);
    total0 += simd_shuffle_xor(total0, 2u);
    total0 += simd_shuffle_xor(total0, 1u);
    if (h1) {
        total1 += simd_shuffle_xor(total1, 4u);
        total1 += simd_shuffle_xor(total1, 2u);
        total1 += simd_shuffle_xor(total1, 1u);
    }
    if (sub_lane == 0u) {
        ulong o_base = ulong(s) * ulong(out_dim) + ulong(row0);
        out[o_base] = total0;
        if (h1) out[o_base + 1ul] = total1;
    }
}

// Fused Shared Expert Gate + Up + SiLU + Scalar Expert Gate Sigmoid (128-bit uint4 zero-shuffle!):
//   Grid: (ceil(inter_dim / 8) + 1, seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_shared_gate_up_silu_q4(
    device const float* x [[buffer(0)]],
    device const uint4* gate_w [[buffer(1)]],
    device const uchar* gate_s [[buffer(2)]],
    device const uchar* gate_b [[buffer(3)]],
    device const uint4* up_w [[buffer(4)]],
    device const uchar* up_s [[buffer(5)]],
    device const uchar* up_b [[buffer(6)]],
    device const uint4* sgate_w [[buffer(7)]],
    device const uchar* sgate_s [[buffer(8)]],
    device const uchar* sgate_b [[buffer(9)]],
    device float* inter_out [[buffer(10)]],
    device float* shared_gate_sig [[buffer(11)]],
    constant uint& in_dim [[buffer(12)]],
    constant uint& inter_dim [[buffer(13)]],
    constant uint& seq_len [[buffer(14)]],
    constant uint& gate_byte_rem [[buffer(15)]],
    constant uint& up_byte_rem [[buffer(16)]],
    constant uint& sgate_byte_rem [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint s = tgid.y;
    if (s >= seq_len) return;

    uint inter_tgs = (inter_dim + 7u) >> 3;
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(in_dim));
    uint num_groups = in_dim >> 6; // 32
    uint u4_per_row = num_groups << 1;

    if (tgid.x == inter_tgs) {
        if (sg != 0u) return;
        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;
            float4 x0 = x4[x_base + 0u], x1 = x4[x_base + 1u], x2 = x4[x_base + 2u], x3 = x4[x_base + 3u];
            float4 x4v = x4[x_base + 4u], x5 = x4[x_base + 5u], x6 = x4[x_base + 6u], x7 = x4[x_base + 7u];
            float4 xs0 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            float sum_x = xs0.x + xs0.y + xs0.z + xs0.w;
            float dq = q4_u4_dot32(load_u4_unaligned(sgate_w, u4_off, sgate_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);

            x0 = x4[x_base + 8u];  x1 = x4[x_base + 9u];  x2 = x4[x_base + 10u]; x3 = x4[x_base + 11u];
            x4v = x4[x_base + 12u]; x5 = x4[x_base + 13u]; x6 = x4[x_base + 14u]; x7 = x4[x_base + 15u];
            float4 xs1 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
            sum_x += xs1.x + xs1.y + xs1.z + xs1.w;
            dq += q4_u4_dot32(load_u4_unaligned(sgate_w, u4_off + 1ul, sgate_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
            acc += load_bf16_u8(sgate_s, ulong(g)) * dq + load_bf16_u8(sgate_b, ulong(g)) * sum_x;
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            shared_gate_sig[s] = sigmoid_f32(acc);
        }
        return;
    }

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = tgid.x * 8u + sg * 4u + sub_id;
    if (row >= inter_dim) return;
    ulong w_base = ulong(row) * ulong(u4_per_row);
    ulong sb_base = ulong(row) * ulong(num_groups);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;

        float4 x0 = x4[x_base + 0u], x1 = x4[x_base + 1u], x2 = x4[x_base + 2u], x3 = x4[x_base + 3u];
        float4 x4v = x4[x_base + 4u], x5 = x4[x_base + 5u], x6 = x4[x_base + 6u], x7 = x4[x_base + 7u];
        float4 xs0 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sum_x = xs0.x + xs0.y + xs0.z + xs0.w;

        float dqg = q4_u4_dot32(load_u4_unaligned(gate_w, w_base + u4_off, gate_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
        float dqu = q4_u4_dot32(load_u4_unaligned(up_w, w_base + u4_off, up_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);

        x0 = x4[x_base + 8u];  x1 = x4[x_base + 9u];  x2 = x4[x_base + 10u]; x3 = x4[x_base + 11u];
        x4v = x4[x_base + 12u]; x5 = x4[x_base + 13u]; x6 = x4[x_base + 14u]; x7 = x4[x_base + 15u];
        float4 xs1 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        sum_x += xs1.x + xs1.y + xs1.z + xs1.w;

        dqg += q4_u4_dot32(load_u4_unaligned(gate_w, w_base + u4_off + 1ul, gate_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
        dqu += q4_u4_dot32(load_u4_unaligned(up_w, w_base + u4_off + 1ul, up_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);

        ulong sb = sb_base + ulong(g);
        acc_g += load_bf16_u8(gate_s, sb) * dqg + load_bf16_u8(gate_b, sb) * sum_x;
        acc_u += load_bf16_u8(up_s, sb) * dqu + load_bf16_u8(up_b, sb) * sum_x;
    }
    acc_g += simd_shuffle_xor(acc_g, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u);
    acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_u += simd_shuffle_xor(acc_u, 1u);
    if (sub_lane == 0u) {
        inter_out[s * inter_dim + row] = silu_f32(acc_g) * acc_u;
    }
}

// Fused Shared Expert Down-Projection + In-Place Sigmoid-Gated Add (128-bit uint4 zero-shuffle!):
//   8 lanes/row, 2 rows/sub-SIMD, 2 SGs/TG = 16 rows/TG -> 128 TGs for out_dim=2048!
//   Grid: (ceil(out_dim / 16), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_shared_down_gated_add_q4(
    device const float* inter_in [[buffer(0)]],
    device const float* shared_gate_sig [[buffer(1)]],
    device const uint4* down_w [[buffer(2)]],
    device const uchar* down_s [[buffer(3)]],
    device const uchar* down_b [[buffer(4)]],
    device float* branch_out [[buffer(5)]],
    constant uint& inter_dim [[buffer(6)]],
    constant uint& out_dim [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    constant uint& down_byte_rem [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row0 = (tgid.x * 8u + sg * 4u + sub_id) * 2u;
    uint s = tgid.y;
    if (row0 >= out_dim || s >= seq_len) return;
    bool h1 = (row0 + 1u) < out_dim;

    device const float4* x4 = (device const float4*)(inter_in + ulong(s) * ulong(inter_dim));
    uint num_groups = inter_dim >> 6; // 8
    uint u4_per_row = num_groups << 1;
    float g_sig = shared_gate_sig[s];

    ulong w0 = ulong(row0) * ulong(u4_per_row);
    ulong w1 = w0 + ulong(u4_per_row);
    ulong sb0 = ulong(row0) * ulong(num_groups);
    ulong sb1 = sb0 + ulong(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;

        float4 x0 = x4[x_base + 0u], x1 = x4[x_base + 1u], x2 = x4[x_base + 2u], x3 = x4[x_base + 3u];
        float4 x4v = x4[x_base + 4u], x5 = x4[x_base + 5u], x6 = x4[x_base + 6u], x7 = x4[x_base + 7u];
        float4 xs0 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        float sum_x = xs0.x + xs0.y + xs0.z + xs0.w;

        float dq0 = q4_u4_dot32(load_u4_unaligned(down_w, w0 + u4_off, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
        float dq1 = h1 ? q4_u4_dot32(load_u4_unaligned(down_w, w1 + u4_off, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7) : 0.0f;

        x0 = x4[x_base + 8u];  x1 = x4[x_base + 9u];  x2 = x4[x_base + 10u]; x3 = x4[x_base + 11u];
        x4v = x4[x_base + 12u]; x5 = x4[x_base + 13u]; x6 = x4[x_base + 14u]; x7 = x4[x_base + 15u];
        float4 xs1 = (x0 + x1) + (x2 + x3) + (x4v + x5) + (x6 + x7);
        sum_x += xs1.x + xs1.y + xs1.z + xs1.w;

        dq0 += q4_u4_dot32(load_u4_unaligned(down_w, w0 + u4_off + 1ul, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
        acc0 += load_bf16_u8(down_s, sb0 + ulong(g)) * dq0 + load_bf16_u8(down_b, sb0 + ulong(g)) * sum_x;

        if (h1) {
            dq1 += q4_u4_dot32(load_u4_unaligned(down_w, w1 + u4_off + 1ul, down_byte_rem), x0, x1, x2, x3, x4v, x5, x6, x7);
            acc1 += load_bf16_u8(down_s, sb1 + ulong(g)) * dq1 + load_bf16_u8(down_b, sb1 + ulong(g)) * sum_x;
        }
    }
    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (h1) {
        acc1 += simd_shuffle_xor(acc1, 4u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
    }
    if (sub_lane == 0u) {
        ulong base_o = ulong(s) * ulong(out_dim) + ulong(row0);
        branch_out[base_o] += g_sig * acc0;
        if (h1) branch_out[base_o + 1ul] += g_sig * acc1;
    }
}

// Elementwise `out[i] = silu(gate[i]) * up[i]` (for Shared Expert)
kernel void qwen4_silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = silu_f32(gate[gid]) * up[gid];
}

// Add sigmoid-gated shared expert output into `moe_out [S, D]` in-place:
//   moe_out[s, d] += sigmoid(shared_gate[s]) * shared_out[s, d]
kernel void qwen4_add_sigmoid_gated_f32(
    device float* moe_out [[buffer(0)]],
    device const float* shared_out [[buffer(1)]],
    device const float* shared_gate [[buffer(2)]],
    constant uint& hidden_size [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= hidden_size || s >= seq_len) return;
    float g = sigmoid_f32(shared_gate[s]);
    moe_out[s * hidden_size + d] += g * shared_out[s * hidden_size + d];
}

struct FusedMoeRouterGateUpParams {
    uint in_dim;
    uint inter_dim;
    uint num_experts;
    uint top_k;
    uint sw_gate_rem;
    uint sw_up_rem;
    uint sh_gate_rem;
    uint sh_up_rem;
    uint sh_sgate_rem;
    uint gx_inter; // ceil(inter_dim / 8)
};

// Ultra-Fused B=1 Decode MoE Top-K Softmax + Switch Gate/Up/SiLU + Shared Expert + Shared Scalar Gate!
// Eliminates ALL 40 `qwen4_moe_topk_softmax` serial dispatches/tok + eliminates 55/63 wasted TGs!
// Grid: (ceil(inter_dim / 8) + 1, top_k + 1, 1), TG: (64, 1, 1)
kernel void qwen4_switch_and_shared_gate_up_silu_from_router_q4(
    device const float* x [[buffer(0)]],
    device const float* router_logits [[buffer(1)]],
    device const uint4* sw_gate_w [[buffer(2)]],
    device const uchar* sw_gate_s [[buffer(3)]],
    device const uchar* sw_gate_b [[buffer(4)]],
    device const uint4* sw_up_w [[buffer(5)]],
    device const uchar* sw_up_s [[buffer(6)]],
    device const uchar* sw_up_b [[buffer(7)]],
    device const uint4* sh_gate_w [[buffer(8)]],
    device const uchar* sh_gate_s [[buffer(9)]],
    device const uchar* sh_gate_b [[buffer(10)]],
    device const uint4* sh_up_w [[buffer(11)]],
    device const uchar* sh_up_s [[buffer(12)]],
    device const uchar* sh_up_b [[buffer(13)]],
    device const uint4* sh_sgate_w [[buffer(14)]],
    device const uchar* sh_sgate_s [[buffer(15)]],
    device const uchar* sh_sgate_b [[buffer(16)]],
    device float* moe_inter [[buffer(17)]],
    device float* shared_inter [[buffer(18)]],
    device float* shared_gate_sig [[buffer(19)]],
    device uint* topk_ids_out [[buffer(20)]],
    device float* topk_weights_out [[buffer(21)]],
    constant FusedMoeRouterGateUpParams& p [[buffer(22)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint num_groups = p.in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    device const float4* x4 = (device const float4*)x;
    uint ky = tgid.y;

    // Extra 1 TG at (gx_inter, top_k) handles shared scalar gate sigmoid!
    if (tgid.x == p.gx_inter) {
        if (ky != p.top_k || sg != 0u) return;
        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;
            uint4 pa, pb;
            load_q4_group64_u4_sg(sh_sgate_w, u4_off, p.sh_sgate_rem, (lane == 31u) || (g + 1u >= num_groups), pa, pb);
            float sum_x = 0.0f;
            float dq = q4_u4_dot32_x4(pa, x4, x_base, sum_x);
            dq += q4_u4_dot32_x4(pb, x4, x_base + 8u, sum_x);
            acc += load_bf16_u8(sh_sgate_s, ulong(g)) * dq + load_bf16_u8(sh_sgate_b, ulong(g)) * sum_x;
        }
        acc = simd_sum(acc);
        if (lane == 0u) shared_gate_sig[0] = sigmoid_f32(acc);
        return;
    }

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = tgid.x * 8u + sg * 4u + sub_id;
    if (row >= p.inter_dim) return;

    device const uint4* gw;
    device const uchar* gs;
    device const uchar* gb;
    device const uint4* uw;
    device const uchar* us;
    device const uchar* ub;
    ulong row_global;
    uint g_rem, u_rem;

    if (ky < p.top_k) {
        // Zero-barrier in-register Top-K over 1 KB L1-hot `router_logits` (exact lowest-ID tie-break!)
        float v[8];
        uint base_e = lane * 8u;
        for (uint i = 0; i < 8u; ++i) {
            uint ei = base_e + i;
            v[i] = (ei < p.num_experts) ? router_logits[ei] : -INFINITY;
        }
        bool write_topk = (tgid.x == 0u && ky == 0u && sg == 0u);
        uint needed = write_topk ? p.top_k : (ky + 1u);
        float best_vals[16];
        uint best_ids[16];
        uint chosen_e = 0u;
        for (uint k = 0; k < needed; ++k) {
            float lmax = v[0];
            uint lidx = 0u;
            for (uint i = 1; i < 8u; ++i) {
                if (v[i] > lmax) {
                    lmax = v[i];
                    lidx = i;
                }
            }
            float gmax = simd_max(lmax);
            uint mask = (lmax == gmax) ? (1u << lane) : 0u;
            uint win_lane = ctz(simd_or(mask));
            uint win_expert = simd_broadcast(base_e + lidx, win_lane);
            if (lane == win_lane) {
                v[lidx] = -INFINITY;
            }
            if (write_topk) {
                best_vals[k] = gmax;
                best_ids[k] = win_expert;
            }
            if (k == ky) {
                chosen_e = win_expert;
            }
        }
        if (write_topk && lane == 0u) {
            float max_v = best_vals[0];
            float sum_e = 0.0f;
            for (uint k = 0; k < p.top_k; ++k) {
                best_vals[k] = exp(best_vals[k] - max_v);
                sum_e += best_vals[k];
            }
            float inv_sum = 1.0f / max(sum_e, 1e-20f);
            for (uint k = 0; k < p.top_k; ++k) {
                topk_ids_out[k] = best_ids[k];
                topk_weights_out[k] = best_vals[k] * inv_sum;
            }
        }
        gw = sw_gate_w; gs = sw_gate_s; gb = sw_gate_b; g_rem = p.sw_gate_rem;
        uw = sw_up_w;   us = sw_up_s;   ub = sw_up_b;   u_rem = p.sw_up_rem;
        row_global = ulong(chosen_e) * ulong(p.inter_dim) + ulong(row);
    } else {
        gw = sh_gate_w; gs = sh_gate_s; gb = sh_gate_b; g_rem = p.sh_gate_rem;
        uw = sh_up_w;   us = sh_up_s;   ub = sh_up_b;   u_rem = p.sh_up_rem;
        row_global = ulong(row);
    }

    ulong w_base = row_global * ulong(u4_per_row);
    ulong sb_base = row_global * ulong(num_groups);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 pga, pgb, pua, pub;
        load_q4_group64_u4_sg(gw, w_base + u4_off, g_rem, is_last, pga, pgb);
        load_q4_group64_u4_sg(uw, w_base + u4_off, u_rem, is_last, pua, pub);

        float sum_x = 0.0f;
        float dqg = 0.0f;
        float dqu = 0.0f;
        q4_u4_dot32_x4_dual(pga, pua, x4, x_base, sum_x, dqg, dqu);
        q4_u4_dot32_x4_dual(pgb, pub, x4, x_base + 8u, sum_x, dqg, dqu);

        ulong sb = sb_base + ulong(g);
        acc_g += load_bf16_u8(gs, sb) * dqg + load_bf16_u8(gb, sb) * sum_x;
        acc_u += load_bf16_u8(us, sb) * dqu + load_bf16_u8(ub, sb) * sum_x;
    }
    acc_g += simd_shuffle_xor(acc_g, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u);
    acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_u += simd_shuffle_xor(acc_u, 1u);
    if (sub_lane == 0u) {
        float val = silu_f32(acc_g) * acc_u;
        if (ky < p.top_k) {
            moe_inter[ky * p.inter_dim + row] = val;
        } else {
            shared_inter[row] = val;
        }
    }
}

// =============================================================================
// 10b. Ultra-Fast 2-Pass GPU Argmax + NaN Check (eliminates 1 MB logits copy & CPU scan!)
// =============================================================================
// Stage 1: Grid: (256, 1, 1), TG: (256, 1, 1) -> scans 248,320 logits right in GPU L2!
kernel void qwen4_argmax_stage1_f32(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_id [[buffer(2)]],
    device uint* part_nan [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint gid = tgid * 256u + tid;
    uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    uint has_nan = 0u;

    for (uint i = gid; i < vocab_size; i += stride) {
        float v = logits[i];
        if (!isfinite(v)) {
            has_nan = 1u;
        } else if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint mask = (best_v == sg_max) ? (1u << lane) : 0u;
    uint win_lane = ctz(simd_or(mask));
    uint sg_id = simd_broadcast(best_i, win_lane);
    uint sg_nan = simd_or(has_nan);

    threadgroup float sh_val[8];
    threadgroup uint sh_id[8];
    threadgroup uint sh_nan[8];
    if (lane == 0u) {
        sh_val[sg] = sg_max;
        sh_id[sg] = sg_id;
        sh_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sh_val[0];
        uint bi = sh_id[0];
        uint bn = sh_nan[0];
        for (uint s = 1u; s < 8u; ++s) {
            bn |= sh_nan[s];
            if (sh_val[s] > bv || (sh_val[s] == bv && sh_id[s] < bi)) {
                bv = sh_val[s];
                bi = sh_id[s];
            }
        }
        part_val[tgid] = bv;
        part_id[tgid] = bi;
        part_nan[tgid] = bn;
    }
}

// Stage 2: Grid: (1, 1, 1), TG: (256, 1, 1) -> writes 12 bytes `[best_id, as_uint(best_val), has_nan]`!
kernel void qwen4_argmax_stage2_f32(
    device const float* part_val [[buffer(0)]],
    device const uint* part_id [[buffer(1)]],
    device const uint* part_nan [[buffer(2)]],
    device uint* out_res [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float best_v = part_val[tid];
    uint best_i = part_id[tid];
    uint has_nan = part_nan[tid];

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint mask = (best_v == sg_max) ? (1u << lane) : 0u;
    uint win_lane = ctz(simd_or(mask));
    uint sg_id = simd_broadcast(best_i, win_lane);
    uint sg_nan = simd_or(has_nan);

    threadgroup float sh_val[8];
    threadgroup uint sh_id[8];
    threadgroup uint sh_nan[8];
    if (lane == 0u) {
        sh_val[sg] = sg_max;
        sh_id[sg] = sg_id;
        sh_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sh_val[0];
        uint bi = sh_id[0];
        uint bn = sh_nan[0];
        for (uint s = 1u; s < 8u; ++s) {
            bn |= sh_nan[s];
            if (sh_val[s] > bv || (sh_val[s] == bv && sh_id[s] < bi)) {
                bv = sh_val[s];
                bi = sh_id[s];
            }
        }
        out_res[0] = bi;
        out_res[1] = as_type<uint>(bv);
        out_res[2] = bn;
    }
}

// =============================================================================
// 10. Fused Switch-MoE + Shared Expert Kernels (2 dispatches total per layer!)
// =============================================================================
struct FusedMoeGateUpParams {
    uint in_dim;
    uint inter_dim;
    uint top_k;
    uint seq_len;
    uint sw_gate_rem;
    uint sw_up_rem;
    uint sh_gate_rem;
    uint sh_up_rem;
    uint sh_sgate_rem;
};

// Computes ALL 8 Switch-MoE experts (`tgid.y < top_k`) + Shared Expert (`tgid.y == top_k`)
// + Shared Expert Gate Sigmoid (`tgid.y == top_k + 1, tgid.x == 0`) in ONE single dispatch (`TG = 64` = 2 SGs/TG)!
// Grid: (ceil(inter_dim / 8), top_k + 2, seq_len), TG: (64, 1, 1)
kernel void qwen4_switch_and_shared_gate_up_silu_q4(
    device const float* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uint4* sw_gate_w [[buffer(2)]],
    device const uchar* sw_gate_s [[buffer(3)]],
    device const uchar* sw_gate_b [[buffer(4)]],
    device const uint4* sw_up_w [[buffer(5)]],
    device const uchar* sw_up_s [[buffer(6)]],
    device const uchar* sw_up_b [[buffer(7)]],
    device const uint4* sh_gate_w [[buffer(8)]],
    device const uchar* sh_gate_s [[buffer(9)]],
    device const uchar* sh_gate_b [[buffer(10)]],
    device const uint4* sh_up_w [[buffer(11)]],
    device const uchar* sh_up_s [[buffer(12)]],
    device const uchar* sh_up_b [[buffer(13)]],
    device const uint4* sh_sgate_w [[buffer(14)]],
    device const uchar* sh_sgate_s [[buffer(15)]],
    device const uchar* sh_sgate_b [[buffer(16)]],
    device float* moe_inter [[buffer(17)]],
    device float* shared_inter [[buffer(18)]],
    device float* shared_gate_sig [[buffer(19)]],
    constant FusedMoeGateUpParams& p [[buffer(20)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.z;
    if (s >= p.seq_len) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint num_groups = p.in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    device const float4* x4 = (device const float4*)(x + ulong(s) * ulong(p.in_dim));
    uint ky = tgid.y;

    if (ky == p.top_k + 1u) {
        if (tgid.x != 0u || sg != 0u) return;
        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;
            uint4 pa, pb;
            load_q4_group64_u4_sg(sh_sgate_w, u4_off, p.sh_sgate_rem, (lane == 31u) || (g + 1u >= num_groups), pa, pb);
            float sum_x = 0.0f;
            float dq = q4_u4_dot32_x4(pa, x4, x_base, sum_x);
            dq += q4_u4_dot32_x4(pb, x4, x_base + 8u, sum_x);
            acc += load_bf16_u8(sh_sgate_s, ulong(g)) * dq + load_bf16_u8(sh_sgate_b, ulong(g)) * sum_x;
        }
        acc = simd_sum(acc);
        if (lane == 0u) shared_gate_sig[s] = sigmoid_f32(acc);
        return;
    }

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = tgid.x * 8u + sg * 4u + sub_id;
    if (row >= p.inter_dim) return;

    device const uint4* gw;
    device const uchar* gs;
    device const uchar* gb;
    device const uint4* uw;
    device const uchar* us;
    device const uchar* ub;
    ulong row_global;
    uint g_rem, u_rem;
    if (ky < p.top_k) {
        uint e = topk_ids[s * p.top_k + ky];
        gw = sw_gate_w; gs = sw_gate_s; gb = sw_gate_b; g_rem = p.sw_gate_rem;
        uw = sw_up_w;   us = sw_up_s;   ub = sw_up_b;   u_rem = p.sw_up_rem;
        row_global = ulong(e) * ulong(p.inter_dim) + ulong(row);
    } else {
        gw = sh_gate_w; gs = sh_gate_s; gb = sh_gate_b; g_rem = p.sh_gate_rem;
        uw = sh_up_w;   us = sh_up_s;   ub = sh_up_b;   u_rem = p.sh_up_rem;
        row_global = ulong(row);
    }

    ulong w_base = row_global * ulong(u4_per_row);
    ulong sb_base = row_global * ulong(num_groups);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 pga, pgb, pua, pub;
        load_q4_group64_u4_sg(gw, w_base + u4_off, g_rem, is_last, pga, pgb);
        load_q4_group64_u4_sg(uw, w_base + u4_off, u_rem, is_last, pua, pub);

        float sum_x = 0.0f;
        float dqg = 0.0f;
        float dqu = 0.0f;
        q4_u4_dot32_x4_dual(pga, pua, x4, x_base, sum_x, dqg, dqu);
        q4_u4_dot32_x4_dual(pgb, pub, x4, x_base + 8u, sum_x, dqg, dqu);

        ulong sb = sb_base + ulong(g);
        acc_g += load_bf16_u8(gs, sb) * dqg + load_bf16_u8(gb, sb) * sum_x;
        acc_u += load_bf16_u8(us, sb) * dqu + load_bf16_u8(ub, sb) * sum_x;
    }
    acc_g += simd_shuffle_xor(acc_g, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u);
    acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_u += simd_shuffle_xor(acc_u, 1u);
    if (sub_lane == 0u) {
        float val = silu_f32(acc_g) * acc_u;
        if (ky < p.top_k) {
            moe_inter[(s * p.top_k + ky) * p.inter_dim + row] = val;
        } else {
            shared_inter[s * p.inter_dim + row] = val;
        }
    }
}

struct FusedMoeDownParams {
    uint inter_dim;
    uint out_dim;
    uint top_k;
    uint seq_len;
    uint sw_down_rem;
    uint sh_down_rem;
};

// 3-SG Perfectly-Balanced Split-Expert High-Occupancy Fused Switch-MoE + Shared Expert Down Accumulate:
//   Grid: (ceil(out_dim / 4), seq_len, 1) = 512 TGs, TG: (96, 1, 1) = 3 SGs/TG -> 1,536 SGs (40.4 SGs/core!!)!
//   EXACT 3-3-3 load balance across 9 experts (`sg0: 0,1,2`, `sg1: 3,4,5`, `sg2: 6,7,shared`) -> ZERO idle simdgroups!
//   Eliminates 87.5% of 3rd `uint4` loads via `load_q4_group64_u4_sg` + low register pressure!
kernel void qwen4_switch_and_shared_down_accum_q4(
    device const float* moe_inter [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uint4* sw_down_w [[buffer(3)]],
    device const uchar* sw_down_s [[buffer(4)]],
    device const uchar* sw_down_b [[buffer(5)]],
    device const float* shared_inter [[buffer(6)]],
    device const float* shared_gate_sig [[buffer(7)]],
    device const uint4* sh_down_w [[buffer(8)]],
    device const uchar* sh_down_s [[buffer(9)]],
    device const uchar* sh_down_b [[buffer(10)]],
    device float* branch_out [[buffer(11)]],
    constant FusedMoeDownParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;          // 0..2 (perfectly balanced 3-3-3 across 8 switch + 1 shared!)
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;     // 0..3 (4 rows per TG!)
    uint sub_lane = lane & 7u;   // 0..7 (exact group index for inter_dim=512!)
    uint row = tgid.x * 4u + sub_id;
    uint s = tgid.y;
    if (s >= p.seq_len) return;

    uint num_groups = p.inter_dim >> 6; // 8 for inter_dim=512
    uint u4_per_row = num_groups << 1;

    float total = 0.0f;
    if (row < p.out_dim) {
        for (uint k_idx = sg; k_idx < p.top_k; k_idx += 3u) {
            uint e = topk_ids[s * p.top_k + k_idx];
            float rw = topk_weights[s * p.top_k + k_idx];
            device const float4* x4 = (device const float4*)(moe_inter + ulong(s * p.top_k + k_idx) * ulong(p.inter_dim));
            ulong rg = ulong(e) * ulong(p.out_dim) + ulong(row);
            ulong w0 = rg * ulong(u4_per_row);
            ulong sb0 = rg * ulong(num_groups);

            float acc = 0.0f;
            for (uint g = sub_lane; g < num_groups; g += 8u) {
                uint x_base = g << 4;
                ulong u4_off = ulong(g) << 1;
                uint4 pa, pb;
                load_q4_group64_u4_sg(sw_down_w, w0 + u4_off, p.sw_down_rem, (sub_lane == 7u) || (g + 1u >= num_groups), pa, pb);
                float sum_x = 0.0f;
                float dq = q4_u4_dot32_x4(pa, x4, x_base, sum_x);
                dq += q4_u4_dot32_x4(pb, x4, x_base + 8u, sum_x);
                acc += load_bf16_u8(sw_down_s, sb0 + ulong(g)) * dq
                     + load_bf16_u8(sw_down_b, sb0 + ulong(g)) * sum_x;
            }
            total += rw * acc;
        }

        // Shared Expert (expert #9 handled by sg == 2 so sg0/sg1/sg2 each process EXACTLY 3 experts!)
        if (sg == 2u) {
            float g_sig = shared_gate_sig[s];
            device const float4* x4 = (device const float4*)(shared_inter + ulong(s) * ulong(p.inter_dim));
            ulong w0 = ulong(row) * ulong(u4_per_row);
            ulong sb0 = ulong(row) * ulong(num_groups);
            float acc = 0.0f;
            for (uint g = sub_lane; g < num_groups; g += 8u) {
                uint x_base = g << 4;
                ulong u4_off = ulong(g) << 1;
                uint4 pa, pb;
                load_q4_group64_u4_sg(sh_down_w, w0 + u4_off, p.sh_down_rem, (sub_lane == 7u) || (g + 1u >= num_groups), pa, pb);
                float sum_x = 0.0f;
                float dq = q4_u4_dot32_x4(pa, x4, x_base, sum_x);
                dq += q4_u4_dot32_x4(pb, x4, x_base + 8u, sum_x);
                acc += load_bf16_u8(sh_down_s, sb0 + ulong(g)) * dq
                     + load_bf16_u8(sh_down_b, sb0 + ulong(g)) * sum_x;
            }
            total += g_sig * acc;
        }
    }

    total += simd_shuffle_xor(total, 4u);
    total += simd_shuffle_xor(total, 2u);
    total += simd_shuffle_xor(total, 1u);

    threadgroup float sg_partials[3][4];
    if (sub_lane == 0u) {
        sg_partials[sg][sub_id] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && sub_lane == 0u && row < p.out_dim) {
        float sum = (sg_partials[0][sub_id] + sg_partials[1][sub_id]) + sg_partials[2][sub_id];
        branch_out[ulong(s) * ulong(p.out_dim) + ulong(row)] = sum;
    }
}

// =============================================================================
// 11. Opt #3: Hardware `simdgroup_matrix` Prefill GEMM & Grouped Switch-MoE
// =============================================================================
inline half4 unpack_u16_q4_fast(uint u16, half4 sc4, half4 bi4) {
    uint lo = u16 & 0x00FFu;
    uint hi = u16 >> 8u;
    half4 q = half4(ushort4(lo & 0xFu, lo & 0xF0u, hi & 0xFu, hi & 0xF0u));
    return fma(q, sc4, bi4);
}

inline void unpack_mlx_q4_8_fast(
    device const uint* w_packed,
    ulong u32_idx,
    uint bit_shift,
    half4 sc4,
    half4 bi4,
    threadgroup half4* dst4
) {
    uint px = w_packed[u32_idx];
    if (bit_shift != 0u) {
        uint w1 = w_packed[u32_idx + 1ul];
        px = (px >> bit_shift) | (w1 << (32u - bit_shift));
    }
    dst4[0] = unpack_u16_q4_fast(px, sc4, bi4);
    dst4[1] = unpack_u16_q4_fast(px >> 16u, sc4, bi4);
}

inline half4 unpack_u16_q4_to_half4(uint u16, half sc, half bi) {
    ushort4 q = ushort4(
        ushort(0x6400u | (u16 & 0xFu)),
        ushort(0x6400u | ((u16 >> 4u) & 0xFu)),
        ushort(0x6400u | ((u16 >> 8u) & 0xFu)),
        ushort(0x6400u | ((u16 >> 12u) & 0xFu))
    );
    return (as_type<half4>(q) - half4(1024.0h)) * sc + bi;
}

// Helper: unpack 16 MLX affine 4-bit weights (2 packed uints) into 4 half4s in TG SRAM.
inline void unpack_mlx_q4_16_to_half4(
    device const uint* w_packed,
    ulong u32_idx,
    uint bit_shift,
    half sc,
    half bi,
    threadgroup half4* dst4
) {
    uint w0 = w_packed[u32_idx];
    uint w1 = w_packed[u32_idx + 1ul];
    uint px, py;
    if (bit_shift == 0u) {
        px = w0;
        py = w1;
    } else {
        uint w2 = w_packed[u32_idx + 2ul];
        uint rs = 32u - bit_shift;
        px = (w0 >> bit_shift) | (w1 << rs);
        py = (w1 >> bit_shift) | (w2 << rs);
    }
    dst4[0] = unpack_u16_q4_to_half4(px, sc, bi);
    dst4[1] = unpack_u16_q4_to_half4(px >> 16u, sc, bi);
    dst4[2] = unpack_u16_q4_to_half4(py, sc, bi);
    dst4[3] = unpack_u16_q4_to_half4(py >> 16u, sc, bi);
}

// Helper: unpack 8 MLX affine 4-bit weights (1 packed uint) into 2 half4s in TG SRAM.
inline void unpack_mlx_q4_8_to_half4(
    device const uint* w_packed,
    ulong u32_idx,
    uint bit_shift,
    half sc,
    half bi,
    threadgroup half4* dst4
) {
    uint px = w_packed[u32_idx];
    if (bit_shift != 0u) {
        uint w1 = w_packed[u32_idx + 1ul];
        px = (px >> bit_shift) | (w1 << (32u - bit_shift));
    }
    dst4[0] = unpack_u16_q4_to_half4(px, sc, bi);
    dst4[1] = unpack_u16_q4_to_half4(px >> 16u, sc, bi);
}

// High-Occupancy 7.68 KB SRAM (4 TGs/core!) Exact-FP32 `32x64` MLX Q4 GEMM (2-wave 4 KB Cs epilogue).
// Grid: (ceil(out_dim / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1)
kernel void qwen4_matmul_mlx_q4_mma32x64_f32(
    device const float* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    constant uint& w_bit_shift [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[32 * 40]; // 2,560 B
            half Bs[64 * 40]; // 5,120 B  -> total = 7,680 B (exact 4-TG/core cliff!)
        } ab;
        float Cs[16 * 64];    // 4,096 B  (2-wave exact FP32 epilogue!)
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint sg_n = sg * 16u;

    uint x_b = tid >> 2;          // 0..31
    uint x_k = (tid & 3u) << 3;   // 0, 8, 16, 24
    uint gm = m0 + x_b;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);

    uint n_local = tid >> 1;      // 0..63
    uint h_local = tid & 1u;      // 0..1
    uint gn = n0 + n_local;
    uint words_per_row = in_dim >> 3;
    uint num_groups = in_dim / group_size;
    uint g_shift = (group_size == 64u) ? 6u : 5u;
    uint g_mask = group_size - 1u;
    ulong w_row = ulong(gn) * ulong(words_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 40u + (h_local << 4));

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 8u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h);
            as_dst4[1] = half4(0.0h);
        }

        if (gn < out_dim) {
            if ((k0 & g_mask) == 0u) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(scales_bf16, sb_row + ulong(g)));
                bi = half(load_bf16_u8(biases_bf16, sb_row + ulong(g)));
            }
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            unpack_mlx_q4_16_to_half4(w_packed, u32_idx, w_bit_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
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

    // 2-wave exact FP32 epilogue inside 4 KB Cs (keeps TG SRAM at 7.68 KB = 4 TGs/core!)
    uint er = tid >> 3;           // 0..15
    uint ec0 = (tid & 7u) << 3;   // 0, 8, ..., 56
    simdgroup_store(c00, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c01, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c10, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c11, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 64u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0]; dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(c20, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c21, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c30, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c31, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 16u + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 64u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + 16u + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0]; dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) y[ulong(m0 + 16u + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
            }
        }
    }
}

// Ultra-High-Throughput Zero-Spill `64x64` MLX Q4 GEMM (`0x6400` unpack, 2 lanes/row, 1-wave epilogue):
//   - `TG = 128` (4 SGs x `32x32` = 16 `simdgroup_half8x8` -> 2.0 MMAs/SRAM-load, ZERO register spill!)
// Ultra-High-Throughput Zero-Spill `64x64` Q4 GEMM (`TG=128`, 4 SGs x 32x32 `half8x8`, `0x6400` 2-lanes/row):
//   - M-inner L2 swizzle: Grid = (ceil(seq_len / 64), ceil(out_dim / 64), 1), TG = (128, 1, 1)
//   - `9.0 KB` AB SRAM (`3 TGs/core`), single-wave `8 KB` FP16 `Cs` epilogue (1 barrier!)
kernel void qwen4_matmul_mlx_q4_mma64x64_f32(
    device const float* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& seq_len [[buffer(8)]],
    constant uint& w_bit_shift [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = tgid.x * 64u;
    const uint n0 = tgid.y * 64u;
    if (m0 >= seq_len || n0 >= out_dim) return;

    threadgroup union {
        struct {
            half As[64 * 36]; // 4,608 B
            half Bs[64 * 36]; // 4,608 B -> total = 9,216 B (3 TGs/core!)
        } ab;
        half Cs[64 * 64];     // 8,192 B (single-wave epilogue!)
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c02 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c03 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c12 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c13 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c22 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c23 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c32 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c33 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;

    uint row_local = tid >> 1;    // 0..63
    uint h_local = tid & 1u;      // 0 or 1
    uint x_h = h_local << 4;      // 0 or 16
    uint gm = m0 + row_local;
    uint gn = n0 + row_local;
    uint words_per_row = in_dim >> 3;
    uint num_groups = in_dim / group_size;
    uint g_shift = (group_size == 64u) ? 6u : 5u;
    uint g_mask = group_size - 1u;
    ulong w_row = ulong(gn) * ulong(words_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + row_local * 36u + x_h);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + row_local * 36u + x_h);

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        uint gk = k0 + x_h;
        if (gm < seq_len && gk + 16u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]); as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(scales_bf16, sb_row + ulong(g)));
                bi = half(load_bf16_u8(biases_bf16, sb_row + ulong(g)));
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < out_dim) {
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            unpack_mlx_q4_16_to_half4(w_packed, u32_idx, w_bit_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
            simdgroup_load(b0, smem.ab.Bs + (sg_n +  0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n +  8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b2, smem.ab.Bs + (sg_n + 16u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b3, smem.ab.Bs + (sg_n + 24u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + (sg_m +  0u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As + (sg_m +  8u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + (sg_m + 16u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + (sg_m + 24u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
            simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c22, a2, b2, c22); simdgroup_multiply_accumulate(c23, a2, b3, c23);
            simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
            simdgroup_multiply_accumulate(c32, a3, b2, c32); simdgroup_multiply_accumulate(c33, a3, b3, c33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + (sg_m +  0u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c01, smem.Cs + (sg_m +  0u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c02, smem.Cs + (sg_m +  0u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c03, smem.Cs + (sg_m +  0u) * 64u + (sg_n + 24u), 64);
    simdgroup_store(c10, smem.Cs + (sg_m +  8u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c11, smem.Cs + (sg_m +  8u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c12, smem.Cs + (sg_m +  8u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c13, smem.Cs + (sg_m +  8u) * 64u + (sg_n + 24u), 64);
    simdgroup_store(c20, smem.Cs + (sg_m + 16u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c21, smem.Cs + (sg_m + 16u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c22, smem.Cs + (sg_m + 16u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c23, smem.Cs + (sg_m + 16u) * 64u + (sg_n + 24u), 64);
    simdgroup_store(c30, smem.Cs + (sg_m + 24u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c31, smem.Cs + (sg_m + 24u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c32, smem.Cs + (sg_m + 24u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c33, smem.Cs + (sg_m + 24u) * 64u + (sg_n + 24u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er0 = tid >> 3;
    uint ec0 = (tid & 7u) << 3;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint row = er0 + w * 16u;
        if (m0 + row < seq_len) {
            if (n0 + ec0 + 8u <= out_dim) {
                threadgroup const half4* src4 = (threadgroup const half4*)(smem.Cs + row * 64u + ec0);
                device float4* dst4 = (device float4*)(y + ulong(m0 + row) * ulong(out_dim) + ulong(n0 + ec0));
                dst4[0] = float4(src4[0]); dst4[1] = float4(src4[1]);
            } else {
                for (uint c = 0u; c < 8u; ++c) {
                    if (n0 + ec0 + c < out_dim) y[ulong(m0 + row) * ulong(out_dim) + ulong(n0 + ec0 + c)] = float(smem.Cs[row * 64u + ec0 + c]);
                }
            }
        }
    }
}

// Group `(tok, k_slot)` pairs by `expert_id` (0..255) into `<=16`-token tiles on GPU (zero CPU sync!).
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void qwen4_moe_build_expert_tiles(
    device const uint* topk_ids [[buffer(0)]],   // [seq_len * top_k]
    device uint* sorted_tok [[buffer(1)]],       // [seq_len * top_k]
    device uint* sorted_slot [[buffer(2)]],      // [seq_len * top_k]
    device uint4* tile_meta [[buffer(3)]],       // [max_tiles]: (expert, start, count, 0)
    device uint* num_tiles_out [[buffer(4)]],    // [1]
    constant uint& num_experts [[buffer(5)]],    // 256
    constant uint& top_k [[buffer(6)]],          // 8
    constant uint& seq_len [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sh_cnt[256];
    threadgroup uint sh_off[256];
    threadgroup atomic_uint sh_cursor[256];
    threadgroup uint sh_tile_off[256];

    atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_items = seq_len * top_k;
    for (uint i = tid; i < total_items; i += 256u) {
        uint ex = topk_ids[i];
        if (ex < num_experts) {
            atomic_fetch_add_explicit(&sh_cnt[ex], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running_items = 0u;
        uint running_tiles = 0u;
        for (uint ex = 0u; ex < num_experts; ++ex) {
            sh_off[ex] = running_items;
            atomic_store_explicit(&sh_cursor[ex], running_items, memory_order_relaxed);
            sh_tile_off[ex] = running_tiles;
            uint c = atomic_load_explicit(&sh_cnt[ex], memory_order_relaxed);
            running_items += c;
            running_tiles += (c + 31u) >> 5; // tile_sz = 32 (7.0 KB 4-TG/core peak occupancy!)
        }
        num_tiles_out[0] = running_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_items; i += 256u) {
        uint ex = topk_ids[i];
        if (ex < num_experts) {
            uint pos = atomic_fetch_add_explicit(&sh_cursor[ex], 1u, memory_order_relaxed);
            sorted_tok[pos] = i / top_k;
            sorted_slot[pos] = i % top_k;
        }
    }

    if (tid < num_experts) {
        uint cnt = atomic_load_explicit(&sh_cnt[tid], memory_order_relaxed);
        uint base_item = sh_off[tid];
        uint base_tile = sh_tile_off[tid];
        uint n_t = (cnt + 31u) >> 5;
        for (uint t = 0u; t < n_t; ++t) {
            uint st = base_item + (t << 5);
            uint rem = min(32u, cnt - (t << 5));
            tile_meta[base_tile + t] = uint4(tid, st, rem, 0u);
        }
    }
}

struct GroupedMoeGateUpParams {
    uint in_dim;
    uint inter_dim;
    uint group_size;
    uint top_k;
    uint gate_bit_shift;
    uint up_bit_shift;
};

// High-Occupancy 7.0 KB (4 TGs/core!) Split-N Simultaneous Gate+Up Switch-MoE (2 barriers/K-step, 0 spill):
// Grid: (ceil(inter_dim / 32), max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_switch_moe_gate_up_silu_grouped_q4(
    device const float* x [[buffer(0)]],
    device const uint* sorted_tok [[buffer(1)]],
    device const uint* sorted_slot [[buffer(2)]],
    device const uint4* tile_meta [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    device const uint* gate_w [[buffer(5)]],
    device const uchar* gate_s [[buffer(6)]],
    device const uchar* gate_b [[buffer(7)]],
    device const uint* up_w [[buffer(8)]],
    device const uchar* up_s [[buffer(9)]],
    device const uchar* up_b [[buffer(10)]],
    device half* moe_inter [[buffer(11)]],
    constant GroupedMoeGateUpParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter_dim) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint count = meta.z;

    threadgroup uint tok_sh[32];
    threadgroup uint slot_sh[32];
    if (tid < 32u) {
        tok_sh[tid] = (tid < count) ? sorted_tok[start + tid] : 0u;
        slot_sh[tid] = (tid < count) ? sorted_slot[start + tid] : 0u;
    }

    threadgroup union {
        struct {
            half As[32 * 36]; // 2,304 B
            half Bs[64 * 36]; // 4,608 B (rows 0..31 = Gate, 32..63 = Up) -> total 7,168 B (4 TGs/core!)
        } ab;
        struct {
            half Cg[32 * 32]; // 2,048 B
            half Cu[32 * 32]; // 2,048 B -> single-wave epilogue (4,096 B!)
        } out;
    } smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_bs = sg * 16u;

    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 3;
    uint is_up = tid >> 6;
    uint n_local = (tid >> 1) & 31u;
    uint h_local = tid & 1u;
    uint bs_row = tid >> 1;
    uint gn = n0 + n_local;

    device const uint* my_w = is_up ? up_w : gate_w;
    device const uchar* my_s = is_up ? up_s : gate_s;
    device const uchar* my_b = is_up ? up_b : gate_b;
    uint my_shift = is_up ? p.up_bit_shift : p.gate_bit_shift;

    uint words_per_row = p.in_dim >> 3;
    uint num_groups = p.in_dim / p.group_size;
    uint g_shift = (p.group_size == 64u) ? 6u : 5u;
    uint g_mask = p.group_size - 1u;
    ulong row_global = ulong(expert) * ulong(p.inter_dim) + ulong(gn);
    ulong w_row = row_global * ulong(words_per_row);
    ulong sb_row = row_global * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 36u + x_k);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + bs_row * 36u + (h_local << 4));

    half sc = 0.0h, bi = 0.0h;

    for (uint k0 = 0u; k0 < p.in_dim; k0 += 32u) {
        if (x_m < count) {
            device const float4* xp = (device const float4*)(x + ulong(tok_sh[x_m]) * ulong(p.in_dim) + ulong(k0 + x_k));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < p.inter_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(my_s, sb_row + ulong(g)));
                bi = half(load_bf16_u8(my_b, sb_row + ulong(g)));
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < p.inter_dim) {
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            unpack_mlx_q4_16_to_half4(my_w, u32_idx, my_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_bs + 0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_bs + 8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + 16u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + 24u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half* dst_c = (sg < 2u) ? smem.out.Cg : smem.out.Cu;
    uint dst_col = (sg & 1u) * 16u;
    simdgroup_store(c00, dst_c +  0u * 32u + dst_col + 0u, 32);
    simdgroup_store(c01, dst_c +  0u * 32u + dst_col + 8u, 32);
    simdgroup_store(c10, dst_c +  8u * 32u + dst_col + 0u, 32);
    simdgroup_store(c11, dst_c +  8u * 32u + dst_col + 8u, 32);
    simdgroup_store(c20, dst_c + 16u * 32u + dst_col + 0u, 32);
    simdgroup_store(c21, dst_c + 16u * 32u + dst_col + 8u, 32);
    simdgroup_store(c30, dst_c + 24u * 32u + dst_col + 0u, 32);
    simdgroup_store(c31, dst_c + 24u * 32u + dst_col + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om = tid >> 2;
    uint oc0 = (tid & 3u) << 3;
    if (om < count && n0 + oc0 + 8u <= p.inter_dim) {
        ulong dst_row = ulong(tok_sh[om] * p.top_k + slot_sh[om]) * ulong(p.inter_dim) + ulong(n0 + oc0);
        threadgroup const half4* gp4 = (threadgroup const half4*)(smem.out.Cg + om * 32u + oc0);
        threadgroup const half4* up4 = (threadgroup const half4*)(smem.out.Cu + om * 32u + oc0);
        float4 g0 = float4(gp4[0]), u0 = float4(up4[0]);
        float4 g1 = float4(gp4[1]), u1 = float4(up4[1]);
        device half4* out4 = (device half4*)(moe_inter + dst_row);
        out4[0] = half4((g0 / (1.0f + exp(-g0))) * u0);
        out4[1] = half4((g1 / (1.0f + exp(-g1))) * u1);
    }
}

struct GroupedMoeDownParams {
    uint inter_dim;
    uint out_dim;
    uint group_size;
    uint top_k;
    uint down_bit_shift;
};

// High-Occupancy 7.23 KB (4 TGs/core!) Grouped Switch-MoE `32x64` Down (FP16 -> FP16, single-wave epilogue):
// Grid: (ceil(out_dim / 64), max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_switch_moe_down_grouped_q4(
    device const half* moe_inter [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device const uint* sorted_tok [[buffer(2)]],
    device const uint* sorted_slot [[buffer(3)]],
    device const uint4* tile_meta [[buffer(4)]],
    device const uint* num_tiles [[buffer(5)]],
    device const uint* down_w [[buffer(6)]],
    device const uchar* down_s [[buffer(7)]],
    device const uchar* down_b [[buffer(8)]],
    device half* moe_down_partials [[buffer(9)]],
    constant GroupedMoeDownParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.out_dim) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint count = meta.z;

    threadgroup uint tok_sh[32];
    threadgroup uint slot_sh[32];
    threadgroup half rw_sh[32];
    if (tid < 32u) {
        if (tid < count) {
            uint tk = sorted_tok[start + tid];
            uint sl = sorted_slot[start + tid];
            tok_sh[tid] = tk;
            slot_sh[tid] = sl;
            rw_sh[tid] = half(topk_weights[tk * p.top_k + sl]);
        } else {
            tok_sh[tid] = 0u;
            slot_sh[tid] = 0u;
            rw_sh[tid] = half(0.0h);
        }
    }

    threadgroup union {
        struct {
            half As[32 * 36]; // 2,304 B
            half Bs[64 * 36]; // 4,608 B -> total 7,232 B <= 7.68 KB = 4 TGs/core!
        } ab;
        half Cs[32 * 64];     // 4,096 B (single-wave FP16 epilogue!)
    } smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;

    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 3;
    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;

    uint words_per_row = p.inter_dim >> 3;
    uint num_groups = p.inter_dim / p.group_size;
    uint g_shift = (p.group_size == 64u) ? 6u : 5u;
    uint g_mask = p.group_size - 1u;
    ulong row_global = ulong(expert) * ulong(p.out_dim) + ulong(gn);
    ulong w_row = row_global * ulong(words_per_row);
    ulong sb_row = row_global * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 36u + x_k);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 36u + (h_local << 4));

    half sc = 0.0h, bi = 0.0h;

    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 32u) {
        if (x_m < count) {
            ulong src_row = ulong(tok_sh[x_m] * p.top_k + slot_sh[x_m]) * ulong(p.inter_dim);
            device const half4* xp = (device const half4*)(moe_inter + src_row + ulong(k0 + x_k));
            half rw = rw_sh[x_m];
            as_dst4[0] = xp[0] * rw; as_dst4[1] = xp[1] * rw;
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < p.out_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(down_s, sb_row + ulong(g)));
                bi = half(load_bf16_u8(down_b, sb_row + ulong(g)));
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < p.out_dim) {
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            unpack_mlx_q4_16_to_half4(down_w, u32_idx, p.down_bit_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + 16u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + 24u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs +  0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c01, smem.Cs +  0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c10, smem.Cs +  8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c11, smem.Cs +  8u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c20, smem.Cs + 16u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c21, smem.Cs + 16u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c30, smem.Cs + 24u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c31, smem.Cs + 24u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er = tid >> 2;
    uint ec0 = (tid & 3u) << 4;
    if (er < count && n0 + ec0 + 16u <= p.out_dim) {
        ulong dst_row = ulong(tok_sh[er] * p.top_k + slot_sh[er]) * ulong(p.out_dim) + ulong(n0 + ec0);
        threadgroup const half4* src4 = (threadgroup const half4*)(smem.Cs + er * 64u + ec0);
        device half4* dst4 = (device half4*)(moe_down_partials + dst_row);
        dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
    }
}

// Vectorized `half4` deterministic reduction of FP16 grouped Switch-MoE partials `[S, top_k, D]` + sigmoid-gated Shared Expert!
// Grid: (ceil((out_dim/4) / 64), seq_len, 1), TG: (64, 1, 1)
kernel void qwen4_moe_reduce_partials_and_shared_f32(
    device const half* moe_down_partials [[buffer(0)]],
    device const float* shared_out [[buffer(1)]],
    device const float* shared_gate_raw [[buffer(2)]],
    device float* branch_out [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& top_k [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d4 = gid.x * 4u;
    uint s = gid.y;
    if (d4 >= out_dim || s >= seq_len) return;

    float4 acc = float4(0.0f);
    ulong base_s = ulong(s * top_k) * ulong(out_dim) + ulong(d4);
    for (uint k = 0u; k < top_k; ++k) {
        acc += float4(*(device const half4*)(moe_down_partials + base_s + ulong(k) * ulong(out_dim)));
    }
    float g = sigmoid_f32(shared_gate_raw[s]);
    ulong out_off = ulong(s) * ulong(out_dim) + ulong(d4);
    float4 sh = *(device const float4*)(shared_out + out_off);
    *(device float4*)(branch_out + out_off) = acc + g * sh;
}

// High-Occupancy 7.68 KB SRAM Exact-FP32 `32x64` BF16 GEMM for MoE Router during Prefill:
// Grid: (ceil(out_dim / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1)
kernel void qwen4_matmul_bf16_mma32x64_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& w_byte_rem [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[32 * 40];
            half Bs[64 * 40];
        } ab;
        float Cs[16 * 64];
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint sg_n = sg * 16u;
    uint x_b = tid >> 2;
    uint x_k = (tid & 3u) << 3;
    uint gm = m0 + x_b;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);

    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;
    uint u4_per_row = in_dim >> 3;
    ulong w_row = ulong(gn) * ulong(u4_per_row);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 40u + (h_local << 4));

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 8u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h);
            as_dst4[1] = half4(0.0h);
        }

        if (gn < out_dim) {
            ulong u4_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            uint4 pa, pb;
            load_q4_group64_u4(w_u4, u4_idx, w_byte_rem, pa, pb);
            bs_dst4[0] = half4(
                half(as_type<float>((pa.x & 0xFFFFu) << 16)),
                half(as_type<float>(pa.x & 0xFFFF0000u)),
                half(as_type<float>((pa.y & 0xFFFFu) << 16)),
                half(as_type<float>(pa.y & 0xFFFF0000u))
            );
            bs_dst4[1] = half4(
                half(as_type<float>((pa.z & 0xFFFFu) << 16)),
                half(as_type<float>(pa.z & 0xFFFF0000u)),
                half(as_type<float>((pa.w & 0xFFFFu) << 16)),
                half(as_type<float>(pa.w & 0xFFFF0000u))
            );
            bs_dst4[2] = half4(
                half(as_type<float>((pb.x & 0xFFFFu) << 16)),
                half(as_type<float>(pb.x & 0xFFFF0000u)),
                half(as_type<float>((pb.y & 0xFFFFu) << 16)),
                half(as_type<float>(pb.y & 0xFFFF0000u))
            );
            bs_dst4[3] = half4(
                half(as_type<float>((pb.z & 0xFFFFu) << 16)),
                half(as_type<float>(pb.z & 0xFFFF0000u)),
                half(as_type<float>((pb.w & 0xFFFFu) << 16)),
                half(as_type<float>(pb.w & 0xFFFF0000u))
            );
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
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

    uint er = tid >> 3;
    uint ec0 = (tid & 7u) << 3;
    simdgroup_store(c00, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c01, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c10, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c11, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 64u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0]; dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(c20, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c21, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c30, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c31, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 16u + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 64u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + 16u + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0]; dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) y[ulong(m0 + 16u + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
            }
        }
    }
}

// =============================================================================
// 12. Prefill RSI Round Q1B: Exact-FP32 `64x64` Fused 4-Way Q4 GEMM + Fused HC
// =============================================================================

struct Fused4MmaParams {
    uint in_dim;
    uint seq_len;
    uint group_size;
    uint gx0;
    uint gx1;
    uint gx2;
    uint gx3;
    uint n0_dim;
    uint n1_dim;
    uint n2_dim;
    uint n3_dim;
    uint sh0;
    uint sh1;
    uint sh2;
    uint sh3;
    uint _pad;
};

// Ultra-High-Throughput Zero-Spill Exact-FP32 `64x64` Fused 4-Projection Q4 GEMM (`TG=256`, 8 SGs x 16x32!):
//   - Parallel Split-Load: SG 0..3 load As[64*32], SG 4..7 dequantize Bs[64*32] (`0x6400` 2-lanes/row!)
//   - M-inner L2 swizzle: Grid = (ceil(seq_len / 64), gx0 + gx1 + gx2 + gx3, 1), TG = (256, 1, 1)
kernel void qwen4_matmul_mlx_q4_mma32x64_fused4(
    device const float* x [[buffer(0)]],
    device const uint* w0 [[buffer(1)]],
    device const uchar* s0 [[buffer(2)]],
    device const uchar* b0 [[buffer(3)]],
    device float* y0 [[buffer(4)]],
    device const uint* w1 [[buffer(5)]],
    device const uchar* s1 [[buffer(6)]],
    device const uchar* b1 [[buffer(7)]],
    device float* y1 [[buffer(8)]],
    device const uint* w2 [[buffer(9)]],
    device const uchar* s2 [[buffer(10)]],
    device const uchar* b2 [[buffer(11)]],
    device float* y2 [[buffer(12)]],
    device const uint* w3 [[buffer(13)]],
    device const uchar* s3 [[buffer(14)]],
    device const uchar* b3 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant Fused4MmaParams& p [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = tgid.x * 64u;
    if (m0 >= p.seq_len) return;

    device const uint* w_packed;
    device const uchar* scales_bf16;
    device const uchar* biases_bf16;
    device float* y;
    uint n0;
    uint out_dim;
    uint w_bit_shift;

    uint tx = tgid.y;
    if (tx < p.gx0) {
        w_packed = w0; scales_bf16 = s0; biases_bf16 = b0; y = y0;
        n0 = tx * 64u; out_dim = p.n0_dim; w_bit_shift = p.sh0;
    } else if (tx < p.gx0 + p.gx1) {
        w_packed = w1; scales_bf16 = s1; biases_bf16 = b1; y = y1;
        n0 = (tx - p.gx0) * 64u; out_dim = p.n1_dim; w_bit_shift = p.sh1;
    } else if (tx < p.gx0 + p.gx1 + p.gx2) {
        w_packed = w2; scales_bf16 = s2; biases_bf16 = b2; y = y2;
        n0 = (tx - p.gx0 - p.gx1) * 64u; out_dim = p.n2_dim; w_bit_shift = p.sh2;
    } else {
        w_packed = w3; scales_bf16 = s3; biases_bf16 = b3; y = y3;
        n0 = (tx - p.gx0 - p.gx1 - p.gx2) * 64u; out_dim = p.n3_dim; w_bit_shift = p.sh3;
    }
    if (n0 >= out_dim) return;

    threadgroup union {
        struct {
            half As[64 * 36]; // 4,608 B
            half Bs[64 * 36]; // 4,608 B -> 9,216 B (3 TGs/core!)
        } ab;
        half Cs[64 * 64];     // 8,192 B (single-wave epilogue!)
    } smem;

    simdgroup_half8x8 c00 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c01 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c02 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c03 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c10 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c11 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c12 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c13 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c20 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c21 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c22 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c23 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c30 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c31 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c32 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
    simdgroup_half8x8 c33 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;

    uint row_local = tid >> 1;
    uint h_local = tid & 1u;
    uint x_h = h_local << 4;
    uint gm = m0 + row_local;
    uint gn = n0 + row_local;

    uint words_per_row = p.in_dim >> 3;
    uint num_groups = p.in_dim / p.group_size;
    uint g_shift = (p.group_size == 64u) ? 6u : 5u;
    uint g_mask = p.group_size - 1u;
    ulong w_row = ulong(gn) * ulong(words_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + row_local * 36u + x_h);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + row_local * 36u + x_h);

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < p.in_dim; k0 += 32u) {
        uint gk = k0 + x_h;
        if (gm < p.seq_len && gk + 16u <= p.in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(p.in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]); as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(scales_bf16, sb_row + ulong(g)));
                bi = half(load_bf16_u8(biases_bf16, sb_row + ulong(g)));
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < out_dim) {
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            unpack_mlx_q4_16_to_half4(w_packed, u32_idx, w_bit_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, bm0, bm1, bm2, bm3;
            simdgroup_load(bm0, smem.ab.Bs + (sg_n +  0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(bm1, smem.ab.Bs + (sg_n +  8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(bm2, smem.ab.Bs + (sg_n + 16u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(bm3, smem.ab.Bs + (sg_n + 24u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + (sg_m +  0u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As + (sg_m +  8u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + (sg_m + 16u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + (sg_m + 24u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, bm0, c00); simdgroup_multiply_accumulate(c01, a0, bm1, c01);
            simdgroup_multiply_accumulate(c02, a0, bm2, c02); simdgroup_multiply_accumulate(c03, a0, bm3, c03);
            simdgroup_multiply_accumulate(c10, a1, bm0, c10); simdgroup_multiply_accumulate(c11, a1, bm1, c11);
            simdgroup_multiply_accumulate(c12, a1, bm2, c12); simdgroup_multiply_accumulate(c13, a1, bm3, c13);
            simdgroup_multiply_accumulate(c20, a2, bm0, c20); simdgroup_multiply_accumulate(c21, a2, bm1, c21);
            simdgroup_multiply_accumulate(c22, a2, bm2, c22); simdgroup_multiply_accumulate(c23, a2, bm3, c23);
            simdgroup_multiply_accumulate(c30, a3, bm0, c30); simdgroup_multiply_accumulate(c31, a3, bm1, c31);
            simdgroup_multiply_accumulate(c32, a3, bm2, c32); simdgroup_multiply_accumulate(c33, a3, bm3, c33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + (sg_m +  0u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c01, smem.Cs + (sg_m +  0u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c02, smem.Cs + (sg_m +  0u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c03, smem.Cs + (sg_m +  0u) * 64u + (sg_n + 24u), 64);
    simdgroup_store(c10, smem.Cs + (sg_m +  8u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c11, smem.Cs + (sg_m +  8u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c12, smem.Cs + (sg_m +  8u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c13, smem.Cs + (sg_m +  8u) * 64u + (sg_n + 24u), 64);
    simdgroup_store(c20, smem.Cs + (sg_m + 16u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c21, smem.Cs + (sg_m + 16u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c22, smem.Cs + (sg_m + 16u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c23, smem.Cs + (sg_m + 16u) * 64u + (sg_n + 24u), 64);
    simdgroup_store(c30, smem.Cs + (sg_m + 24u) * 64u + (sg_n +  0u), 64);
    simdgroup_store(c31, smem.Cs + (sg_m + 24u) * 64u + (sg_n +  8u), 64);
    simdgroup_store(c32, smem.Cs + (sg_m + 24u) * 64u + (sg_n + 16u), 64);
    simdgroup_store(c33, smem.Cs + (sg_m + 24u) * 64u + (sg_n + 24u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er0 = tid >> 3;
    uint ec0 = (tid & 7u) << 3;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint row = er0 + w * 16u;
        if (m0 + row < p.seq_len) {
            if (n0 + ec0 + 8u <= out_dim) {
                threadgroup const half4* src4 = (threadgroup const half4*)(smem.Cs + row * 64u + ec0);
                device float4* dst4 = (device float4*)(y + ulong(m0 + row) * ulong(out_dim) + ulong(n0 + ec0));
                dst4[0] = float4(src4[0]); dst4[1] = float4(src4[1]);
            } else {
                for (uint c = 0u; c < 8u; ++c) {
                    if (n0 + ec0 + c < out_dim) y[ulong(m0 + row) * ulong(out_dim) + ulong(n0 + ec0 + c)] = float(smem.Cs[row * 64u + ec0 + c]);
                }
            }
        }
    }
}

// Fused Prefill HC Down + Activate (`6.9 KB` 4-TG/core `TG=128` `32x64` `half8x8`, FP16 hyper_norm, N-inner L2 reuse + tail-SG skip!):
// N-inner (n_tiles, m_tiles) shares each 512 KB slice of 32 MB hyper_norm across all 5 N-tiles in L2!
// Grid: (ceil(down_dim / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1)
kernel void qwen4_hc_down_act_mma32x64_q4(
    device const half* hyper_norm [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* w_low [[buffer(4)]],
    device float* inject_out [[buffer(5)]],
    constant uint& hc_dim [[buffer(6)]],
    constant uint& lowrank [[buffer(7)]],
    constant uint& hc_count [[buffer(8)]],
    constant uint& use_combine [[buffer(9)]],
    constant uint& group_size [[buffer(10)]],
    constant uint& seq_len [[buffer(11)]],
    constant uint& w_bit_shift [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint down_dim = lowrank + (use_combine ? hc_count : 0u);
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= down_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[32 * 36]; // 2,304 B
            half Bs[64 * 36]; // 4,608 B -> 6,912 B (4 TGs/core!)
        } ab;
        half Cs[32 * 64];     // 4,096 B (single-wave epilogue!)
    } smem;

    simdgroup_half8x8 c00=make_filled_simdgroup_matrix<half,8,8>(0.0h), c01=c00;
    simdgroup_half8x8 c10=c00, c11=c00, c20=c00, c21=c00, c30=c00, c31=c00;

    const float inv_hc = 1.0f / float(hc_count);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;
    const bool sg_active = (n0 + sg_n < down_dim);
    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 3;
    uint gm = m0 + x_m;
    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;
    uint words_per_row = hc_dim >> 3;
    uint num_groups = hc_dim / group_size;
    uint g_shift = (group_size == 64u) ? 6u : 5u;
    uint g_mask = group_size - 1u;
    ulong w_row = ulong(gn) * ulong(words_per_row);
    ulong s_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* ad = (threadgroup half4*)(smem.ab.As + x_m * 36u + x_k);
    threadgroup half4* bd = (threadgroup half4*)(smem.ab.Bs + n_local * 36u + (h_local << 4));

    half sc = 0.0h, bi = 0.0h;

    for (uint k0 = 0u; k0 < hc_dim; k0 += 32u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 8u <= hc_dim) {
            device const half4* xp = (device const half4*)(hyper_norm + ulong(gm) * ulong(hc_dim) + ulong(gk));
            ad[0] = xp[0]; ad[1] = xp[1];
        } else {
            ad[0] = half4(0.0h); ad[1] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < down_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(scales_bf16, s_row + ulong(g)));
                bi = half(load_bf16_u8(biases_bf16, s_row + ulong(g)));
            }
            uint ldr = lane & ~1u;
            sc = simd_shuffle(sc, ldr);
            bi = simd_shuffle(bi, ldr);
        }
        if (gn < down_dim) {
            unpack_mlx_q4_16_to_half4(w_packed, w_row + ulong((k0 >> 3) + (h_local << 1)), w_bit_shift, sc, bi, bd);
        } else {
            bd[0] = half4(0.0h); bd[1] = half4(0.0h); bd[2] = half4(0.0h); bd[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
                simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(a0, smem.ab.As +  0u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, smem.ab.As +  8u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a2, smem.ab.As + 16u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a3, smem.ab.As + 24u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
        simdgroup_store(c00, smem.Cs +  0u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c01, smem.Cs +  0u * 64u + (sg_n + 8u), 64);
        simdgroup_store(c10, smem.Cs +  8u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c11, smem.Cs +  8u * 64u + (sg_n + 8u), 64);
        simdgroup_store(c20, smem.Cs + 16u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c21, smem.Cs + 16u * 64u + (sg_n + 8u), 64);
        simdgroup_store(c30, smem.Cs + 24u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c31, smem.Cs + 24u * 64u + (sg_n + 8u), 64);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er = tid >> 2;           // 0..31
    uint ec0 = (tid & 3u) << 4;   // 0, 16, 32, 48
    if (m0 + er < seq_len) {
        for (uint c = 0u; c < 16u; ++c) {
            uint out_n = n0 + ec0 + c;
            if (out_n >= down_dim) break;
            float v = float(smem.Cs[er * 64u + ec0 + c]) * inv_hc;
            if (out_n < lowrank) {
                w_low[ulong(m0 + er) * ulong(lowrank) + ulong(out_n)] = silu_f32(v);
            } else if (use_combine) {
                inject_out[ulong(m0 + er) * ulong(hc_count) + ulong(out_n - lowrank)] = 2.0f * sigmoid_f32(v);
            }
        }
    }
}

// Fused Prefill HC Up + Sigmoid + Stream Mix (`6.9 KB` 4-TG/core `TG=128` `32x64` `half8x8`, FP16 hyper_norm, N-inner L2 reuse!):
// N-inner (n_tiles, m_tiles) shares 32 KB w_low + streams contiguous 512 KB hyper_norm across all 32 N-tiles!
// Grid: (ceil(hidden_size / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1)
kernel void qwen4_hc_up_mix_mma32x64_q4(
    device const float* w_low [[buffer(0)]],
    device const half* hyper_norm [[buffer(1)]],
    device const uint* w_packed [[buffer(2)]],
    device const uchar* scales_bf16 [[buffer(3)]],
    device const uchar* biases_bf16 [[buffer(4)]],
    device float* x_mixed [[buffer(5)]],
    constant uint& hidden_size [[buffer(6)]],
    constant uint& hc_count [[buffer(7)]],
    constant uint& lowrank [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    constant uint& w_bit_shift [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint d0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (d0 >= hidden_size || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[32 * 36]; // 2,304 B
            half Bs[64 * 36]; // 4,608 B -> 6,912 B (4 TGs/core!)
        } ab;
        half Cs[32 * 64];     // 4,096 B (single-wave epilogue!)
    } smem;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;
    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 3;
    uint gm = m0 + x_m;
    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 36u + x_k);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 36u + (h_local << 4));

    uint words_per_row = lowrank >> 3;
    uint num_groups = lowrank / group_size;
    uint g_shift = (group_size == 64u) ? 6u : 5u;
    uint g_mask = group_size - 1u;
    uint hc_dim = hc_count * hidden_size;

    uint er = tid >> 2;           // 0..31
    uint ec0 = (tid & 3u) << 4;   // 0, 16, 32, 48

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint stream = 0u; stream < hc_count; ++stream) {
        simdgroup_half8x8 c00=make_filled_simdgroup_matrix<half,8,8>(0.0h), c01=c00;
        simdgroup_half8x8 c10=c00, c11=c00, c20=c00, c21=c00, c30=c00, c31=c00;

        uint gd = d0 + n_local;
        ulong gn = ulong(stream) * ulong(hidden_size) + ulong(gd);
        ulong w_row = gn * ulong(words_per_row);
        ulong sb_row = gn * ulong(num_groups);
        half sc = 0.0h, bi = 0.0h;

        for (uint k0 = 0u; k0 < lowrank; k0 += 32u) {
            uint gk = k0 + x_k;
            if (gm < seq_len && gk + 8u <= lowrank) {
                device const float4* xp = (device const float4*)(w_low + ulong(gm) * ulong(lowrank) + ulong(gk));
                as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
            } else {
                as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            }

            if ((k0 & g_mask) == 0u) {
                if (h_local == 0u && gd < hidden_size) {
                    uint g = k0 >> g_shift;
                    sc = half(load_bf16_u8(scales_bf16, sb_row + ulong(g)));
                    bi = half(load_bf16_u8(biases_bf16, sb_row + ulong(g)));
                }
                uint ldr = lane & ~1u;
                sc = simd_shuffle(sc, ldr);
                bi = simd_shuffle(bi, ldr);
            }
            if (gd < hidden_size) {
                unpack_mlx_q4_16_to_half4(w_packed, w_row + ulong((k0 >> 3) + (h_local << 1)), w_bit_shift, sc, bi, bs_dst4);
            } else {
                bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
                bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
                simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(a0, smem.ab.As +  0u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, smem.ab.As +  8u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a2, smem.ab.As + 16u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a3, smem.ab.As + 24u * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c00, smem.Cs +  0u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c01, smem.Cs +  0u * 64u + (sg_n + 8u), 64);
        simdgroup_store(c10, smem.Cs +  8u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c11, smem.Cs +  8u * 64u + (sg_n + 8u), 64);
        simdgroup_store(c20, smem.Cs + 16u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c21, smem.Cs + 16u * 64u + (sg_n + 8u), 64);
        simdgroup_store(c30, smem.Cs + 24u * 64u + (sg_n + 0u), 64);
        simdgroup_store(c31, smem.Cs + 24u * 64u + (sg_n + 8u), 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m0 + er < seq_len && d0 + ec0 + 16u <= hidden_size) {
            threadgroup const half4* s4 = (threadgroup const half4*)(smem.Cs + er * 64u + ec0);
            device const half4* hn = (device const half4*)(hyper_norm + ulong(m0 + er) * ulong(hc_dim) + ulong(stream * hidden_size + d0 + ec0));
            acc0 += (1.0f / (1.0f + exp(-float4(s4[0])))) * float4(hn[0]);
            acc1 += (1.0f / (1.0f + exp(-float4(s4[1])))) * float4(hn[1]);
            acc2 += (1.0f / (1.0f + exp(-float4(s4[2])))) * float4(hn[2]);
            acc3 += (1.0f / (1.0f + exp(-float4(s4[3])))) * float4(hn[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_hc = 1.0f / float(hc_count);
    if (m0 + er < seq_len && d0 + ec0 + 16u <= hidden_size) {
        device float4* dst4 = (device float4*)(x_mixed + ulong(m0 + er) * ulong(hidden_size) + ulong(d0 + ec0));
        dst4[0] = acc0 * inv_hc; dst4[1] = acc1 * inv_hc;
        dst4[2] = acc2 * inv_hc; dst4[3] = acc3 * inv_hc;
    }
}

// =============================================================================
// 13. Prefill RSI Round Q2: 8:1 GQA Shared-KV Tensor-Core QSA (Dense & Sparse)
//     + 7.68 KB 4-TG/core Batched MMA Indexer Block Scorer
// =============================================================================

// Batched 7.68 KB 4-TG/core Tensor-Core QSA Indexer Scorer (`seq_len >= 8, idx_n_heads == 4, idx_head_dim == 128`):
// Computes `score[s, b] = sum_{h=0..3} max(0, dot(idx_q[s, h], idx_block_k[b])) * rsqrt(128)`
// using 32x64 MMA (`8` queries x `4` heads = 32 Q-rows vs 64 blocks) -> 8x less K-block traffic!
// Grid: (ceil(n_blocks / 64), ceil(seq_len / 8), 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_score_blocks_mma(
    device const float* idx_q [[buffer(0)]],
    device const half* idx_block_k [[buffer(1)]],
    device float* scores_out [[buffer(2)]],
    constant uint& n_blocks [[buffer(3)]],
    constant uint& pos_start [[buffer(4)]],
    constant uint& compress_ratio [[buffer(5)]],
    constant uint& idx_n_heads [[buffer(6)]],   // 4
    constant uint& idx_head_dim [[buffer(7)]],  // 128
    constant uint& seq_len [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint b0 = tgid.x * 64u;
    const uint s0 = tgid.y * 8u;
    if (b0 >= n_blocks || s0 >= seq_len) return;

    // Causal early-out: if even the newest query in this 8-token tile cannot see block `b0`, fill -INF!
    uint max_s = min(s0 + 7u, seq_len - 1u);
    uint max_complete = (pos_start + max_s + 1u) / compress_ratio;
    if (b0 >= max_complete) {
        for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
            uint ls = idx >> 6;
            uint lb = idx & 63u;
            uint gs = s0 + ls;
            uint gb = b0 + lb;
            if (gs < seq_len && gb < n_blocks) {
                scores_out[ulong(gs) * ulong(n_blocks) + ulong(gb)] = -INFINITY;
            }
        }
        return;
    }

    threadgroup union {
        struct {
            half As[32 * 40]; // 2,560 B (8 queries x 4 heads = 32 rows, 32 dims/step)
            half Bs[64 * 40]; // 5,120 B (64 blocks, 32 dims/step) -> total 7,680 B (4 TGs/core!)
        } ab;
        float Cs[16 * 64];    // 4,096 B (2-wave exact FP32 epilogue: 4 queries/wave!)
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint sg_n = sg * 16u;
    uint q_row = tid >> 2;        // 0..31 (= ls * 4 + h)
    uint q_k = (tid & 3u) << 3;   // 0, 8, 16, 24
    uint q_gs = s0 + (q_row >> 2);
    uint q_h = q_row & 3u;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + q_row * 40u + q_k);

    uint b_local = tid >> 1;      // 0..63
    uint b_half = tid & 1u;       // 0..1 (16 halves per thread)
    uint gb = b0 + b_local;
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + b_local * 40u + (b_half << 4));

    for (uint k0 = 0u; k0 < idx_head_dim; k0 += 32u) {
        if (q_gs < seq_len) {
            device const float4* qp = (device const float4*)(idx_q + ulong(q_gs * idx_n_heads + q_h) * ulong(idx_head_dim) + ulong(k0 + q_k));
            as_dst4[0] = half4(qp[0]);
            as_dst4[1] = half4(qp[1]);
        } else {
            as_dst4[0] = half4(0.0h);
            as_dst4[1] = half4(0.0h);
        }

        if (gb < n_blocks) {
            device const half4* kp = (device const half4*)(idx_block_k + ulong(gb) * ulong(idx_head_dim) + ulong(k0 + (b_half << 4)));
            bs_dst4[0] = kp[0];
            bs_dst4[1] = kp[1];
            bs_dst4[2] = kp[2];
            bs_dst4[3] = kp[3];
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, bm0, bm1;
            simdgroup_load(bm0, smem.ab.Bs + (sg_n + 0u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(bm1, smem.ab.Bs + (sg_n + 8u) * 40u + kk, 40, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + 16u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + 24u * 40u + kk, 40, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, bm0, c00);
            simdgroup_multiply_accumulate(c01, a0, bm1, c01);
            simdgroup_multiply_accumulate(c10, a1, bm0, c10);
            simdgroup_multiply_accumulate(c11, a1, bm1, c11);
            simdgroup_multiply_accumulate(c20, a2, bm0, c20);
            simdgroup_multiply_accumulate(c21, a2, bm1, c21);
            simdgroup_multiply_accumulate(c30, a3, bm0, c30);
            simdgroup_multiply_accumulate(c31, a3, bm1, c31);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float scale = rsqrt(float(idx_head_dim));
    // Wave 0: queries s0 + 0..3 (16 rows = 4 queries x 4 heads -> 4*64 = 256 outputs, 2 outputs/thread)
    simdgroup_store(c00, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c01, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c10, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c11, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint ls = idx >> 6;
        uint lb = idx & 63u;
        uint gs = s0 + ls;
        uint ob = b0 + lb;
        if (gs < seq_len && ob < n_blocks) {
            uint n_complete = (pos_start + gs + 1u) / compress_ratio;
            if (ob >= n_complete) {
                scores_out[ulong(gs) * ulong(n_blocks) + ulong(ob)] = -INFINITY;
            } else {
                uint r0 = ls * 4u;
                float sum_relu = max(smem.Cs[(r0 + 0u) * 64u + lb], 0.0f)
                               + max(smem.Cs[(r0 + 1u) * 64u + lb], 0.0f)
                               + max(smem.Cs[(r0 + 2u) * 64u + lb], 0.0f)
                               + max(smem.Cs[(r0 + 3u) * 64u + lb], 0.0f);
                scores_out[ulong(gs) * ulong(n_blocks) + ulong(ob)] = sum_relu * scale;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wave 1: queries s0 + 4..7
    simdgroup_store(c20, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c21, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c30, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c31, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 256u; idx += 128u) {
        uint ls = idx >> 6;
        uint lb = idx & 63u;
        uint gs = s0 + 4u + ls;
        uint ob = b0 + lb;
        if (gs < seq_len && ob < n_blocks) {
            uint n_complete = (pos_start + gs + 1u) / compress_ratio;
            if (ob >= n_complete) {
                scores_out[ulong(gs) * ulong(n_blocks) + ulong(ob)] = -INFINITY;
            } else {
                uint r0 = ls * 4u;
                float sum_relu = max(smem.Cs[(r0 + 0u) * 64u + lb], 0.0f)
                               + max(smem.Cs[(r0 + 1u) * 64u + lb], 0.0f)
                               + max(smem.Cs[(r0 + 2u) * 64u + lb], 0.0f)
                               + max(smem.Cs[(r0 + 3u) * 64u + lb], 0.0f);
                scores_out[ulong(gs) * ulong(n_blocks) + ulong(ob)] = sum_relu * scale;
            }
        }
    }
}

struct QsaGqa8Smem {
    half Qs[8 * 264];             // 4,224 B (8 query heads x 256 dims, pre-scaled)
    union {
        half  KVs[32 * 136];      // 8,704 B (32 KV tokens x 128 dims half-chunk)
        float Os[8 * 264];        // 8,448 B (exact FP32 rescale & epilogue)
    } kv_os;
    union {
        float Ss[8 * 32];         // 1,024 B (scores [8, 32])
        half  Ps[8 * 36];         //   576 B (softmax probs [8, 32], padded stride 36)
    } sp;
    int   pos_sh[32];             //   128 B
    float row_max[8];             //    32 B
    float row_sum[8];             //    32 B
    float row_alpha[8];           //    32 B
    uint  any_valid;              //     4 B
    uint  any_rescaled;           //     4 B
}; // Total = 14,184 B (13.85 KB -> 2 TGs/core on M2 Max!)

inline void qsa_gqa8_process_kv_tile(
    device const half* kv_k_cache,
    device const half* kv_v_cache,
    threadgroup QsaGqa8Smem& sm,
    thread simdgroup_float8x8 o_lo[4],
    thread simdgroup_float8x8 o_hi[4],
    ulong kv_stride,
    ulong kh_off,
    bool is_first_valid,
    uint tid,
    uint sg,
    uint lane
) {
    // 128 threads load 32 rows x 128 cols of half = 32 halves/thread (8 half4s = 4 rows? No: row=tid>>2 (0..31), c=(tid&3)*32 -> 8 half4s!)
    uint l_row = tid >> 2;          // 0..31
    uint l_col = (tid & 3u) << 5;   // 0, 32, 64, 96
    int kv_pos = sm.pos_sh[l_row];
    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);

    // 1a. Load K[32, 0..128] -> Q[8, 0..128] @ K^T
    if (kv_pos >= 0) {
        device const half4* kp = (device const half4*)(kv_k_cache + ulong(kv_pos) * kv_stride + kh_off + ulong(l_col));
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = kp[i];
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg_kv = sg * 8u;
    #pragma unroll
    for (uint kk = 0u; kk < 128u; kk += 8u) {
        simdgroup_half8x8 qm, km;
        simdgroup_load(qm, sm.Qs + kk, 264, ulong2(0, 0), false);
        simdgroup_load(km, sm.kv_os.KVs + sg_kv * 136u + kk, 136, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_acc, qm, km, s_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1b. Load K[32, 128..256] -> accumulate Q[8, 128..256] @ K^T
    if (kv_pos >= 0) {
        device const half4* kp = (device const half4*)(kv_k_cache + ulong(kv_pos) * kv_stride + kh_off + 128ul + ulong(l_col));
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = kp[i];
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < 128u; kk += 8u) {
        simdgroup_half8x8 qm, km;
        simdgroup_load(qm, sm.Qs + 128u + kk, 264, ulong2(0, 0), false);
        simdgroup_load(km, sm.kv_os.KVs + sg_kv * 136u + kk, 136, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_acc, qm, km, s_acc);
    }
    simdgroup_store(s_acc, sm.sp.Ss + sg_kv, 32);
    if (tid == 0u) sm.any_rescaled = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact FP32 Online Softmax across 8 heads (2 heads per SG, 32 lanes = 32 KV tokens!)
    //    Compute both heads' probs into registers BEFORE overwriting sm.sp.Ss with sm.sp.Ps!
    uint h0 = sg * 2u;
    uint h1 = h0 + 1u;
    bool ok_lane = (sm.pos_sh[lane] >= 0);

    float sc0 = ok_lane ? sm.sp.Ss[h0 * 32u + lane] : -INFINITY;
    float sc1 = ok_lane ? sm.sp.Ss[h1 * 32u + lane] : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0_tile = simd_max(sc0);
    float m0_old = sm.row_max[h0];
    float m0_new = max(m0_old, m0_tile);
    float p0 = (ok_lane && m0_new > -INFINITY) ? exp(sc0 - m0_new) : 0.0f;
    float s0_tile = simd_sum(p0);
    sm.sp.Ps[h0 * 36u + lane] = half(p0);
    if (lane == 0u) {
        float a0 = (m0_old == -INFINITY) ? 0.0f : ((m0_new > m0_old) ? exp(m0_old - m0_new) : 1.0f);
        sm.row_max[h0] = m0_new;
        sm.row_sum[h0] = (m0_old == -INFINITY) ? s0_tile : (sm.row_sum[h0] * a0 + s0_tile);
        sm.row_alpha[h0] = a0;
        if (!is_first_valid && a0 != 1.0f) sm.any_rescaled = 1u;
    }

    float m1_tile = simd_max(sc1);
    float m1_old = sm.row_max[h1];
    float m1_new = max(m1_old, m1_tile);
    float p1 = (ok_lane && m1_new > -INFINITY) ? exp(sc1 - m1_new) : 0.0f;
    float s1_tile = simd_sum(p1);
    sm.sp.Ps[h1 * 36u + lane] = half(p1);
    if (lane == 0u) {
        float a1 = (m1_old == -INFINITY) ? 0.0f : ((m1_new > m1_old) ? exp(m1_old - m1_new) : 1.0f);
        sm.row_max[h1] = m1_new;
        sm.row_sum[h1] = (m1_old == -INFINITY) ? s1_tile : (sm.row_sum[h1] * a1 + s1_tile);
        sm.row_alpha[h1] = a1;
        if (!is_first_valid && a1 != 1.0f) sm.any_rescaled = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact FP32 O rescale (only when row_max increased on a non-first tile!)
    uint sg_d32 = sg * 32u;
    if (sm.any_rescaled != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(o_lo[j], sm.kv_os.Os + sg_d32 + j * 8u, 264);
            simdgroup_store(o_hi[j], sm.kv_os.Os + 128u + sg_d32 + j * 8u, 264);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 128 threads scale 8 x 256 = 2048 floats (4 float4s per thread!)
        for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
            uint rh = idx >> 6;
            float a = sm.row_alpha[rh];
            if (a != 1.0f) {
                uint c4 = (idx & 63u) << 2;
                *(threadgroup float4*)(sm.kv_os.Os + rh * 264u + c4) *= a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_load(o_lo[j], sm.kv_os.Os + sg_d32 + j * 8u, 264);
            simdgroup_load(o_hi[j], sm.kv_os.Os + 128u + sg_d32 + j * 8u, 264);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4a. Load V[32, 0..128] -> o_lo += P[8, 32] @ V[32, 0..128]
    if (kv_pos >= 0) {
        device const half4* vp = (device const half4*)(kv_v_cache + ulong(kv_pos) * kv_stride + kh_off + ulong(l_col));
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = vp[i];
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 pm;
        simdgroup_load(pm, sm.sp.Ps + kk, 36, ulong2(0, 0), false);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, sm.kv_os.KVs + kk * 136u + sg_d32 + j * 8u, 136, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o_lo[j], pm, vm, o_lo[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4b. Load V[32, 128..256] -> o_hi += P[8, 32] @ V[32, 128..256]
    if (kv_pos >= 0) {
        device const half4* vp = (device const half4*)(kv_v_cache + ulong(kv_pos) * kv_stride + kh_off + 128ul + ulong(l_col));
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = vp[i];
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 pm;
        simdgroup_load(pm, sm.sp.Ps + kk, 36, ulong2(0, 0), false);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, sm.kv_os.KVs + kk * 136u + sg_d32 + j * 8u, 136, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o_hi[j], pm, vm, o_hi[j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void qsa_gqa8_epilogue(
    device const float* gate_in,
    device float* attn_out,
    threadgroup QsaGqa8Smem& sm,
    thread simdgroup_float8x8 o_lo[4],
    thread simdgroup_float8x8 o_hi[4],
    uint s,
    uint h_base,
    uint num_heads,
    uint head_dim,
    uint tid,
    uint sg
) {
    uint sg_d32 = sg * 32u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(o_lo[j], sm.kv_os.Os + sg_d32 + j * 8u, 264);
        simdgroup_store(o_hi[j], sm.kv_os.Os + 128u + sg_d32 + j * 8u, 264);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
        uint rh = idx >> 6;
        uint c4 = (idx & 63u) << 2;
        float inv_l = (sm.row_sum[rh] > 0.0f) ? (1.0f / sm.row_sum[rh]) : 0.0f;
        float4 ov = *(threadgroup const float4*)(sm.kv_os.Os + rh * 264u + c4);
        ulong out_off = ulong(s * num_heads + (h_base + rh)) * ulong(head_dim) + ulong(c4);
        float4 gv = *(device const float4*)(gate_in + out_off);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        *(device float4*)(attn_out + out_off) = (ov * inv_l) * sig;
    }
}

// 8:1 GQA Shared-KV Tensor-Core Sparse QSA Attention (`num_heads=16, num_kv_heads=2, head_dim=256`):
// Loads every K & V block ONCE across all 8 query heads (8x less KV cache traffic, 64x fewer barriers!).
// Grid: (num_kv_heads=2, seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_attention_sparse_gqa8_mma(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* kv_k_cache [[buffer(2)]],
    device const half* kv_v_cache [[buffer(3)]],
    device const int* selected_blocks [[buffer(4)]],
    device float* attn_out [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],      // 16
    constant uint& num_kv_heads [[buffer(7)]],   // 2
    constant uint& head_dim [[buffer(8)]],       // 256
    constant uint& pos_start [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    constant uint& block_topk [[buffer(11)]],     // 512
    constant uint& compress_ratio [[buffer(12)]], // 4
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint kh = tgid.x;
    uint s = tgid.y;
    if (kh >= num_kv_heads || s >= seq_len) return;

    threadgroup QsaGqa8Smem sm;
    uint h_base = kh * 8u;
    float q_scale = rsqrt(float(head_dim));

    // Cooperative load Q[s, h_base..h_base+8, 0..256] pre-scaled by rsqrt(head_dim)
    for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
        uint rh = idx >> 6;
        uint c4 = (idx & 63u) << 2;
        ulong qb = ulong(s * num_heads + (h_base + rh)) * ulong(head_dim) + ulong(c4);
        float4 qv = *(device const float4*)(q_in + qb);
        *(threadgroup half4*)(sm.Qs + rh * 264u + c4) = half4(qv * q_scale);
    }
    if (tid < 8u) {
        sm.row_max[tid] = -INFINITY;
        sm.row_sum[tid] = 0.0f;
        sm.row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_lo[4];
    simdgroup_float8x8 o_hi[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        o_lo[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o_hi[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint q_pos = pos_start + s;
    uint n_complete = (q_pos + 1u) / compress_ratio;
    ulong kv_stride = ulong(num_kv_heads) * ulong(head_dim);
    ulong kh_off = ulong(kh) * ulong(head_dim);
    device const int* blocks_row = selected_blocks + ulong(s) * ulong(block_topk);

    bool first_valid = true;
    uint blocks_per_tile = 32u / compress_ratio; // 8 blocks = 32 KV tokens
    for (uint b0 = 0u; b0 < block_topk; b0 += blocks_per_tile) {
        if (tid == 0u) sm.any_valid = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            uint bi = b0 + (tid / compress_ratio);
            uint r = tid % compress_ratio;
            int b = (bi < block_topk) ? blocks_row[bi] : -1;
            int p = (b >= 0) ? (b * int(compress_ratio) + int(r)) : -1;
            if (p > int(q_pos)) p = -1;
            sm.pos_sh[tid] = p;
            if (p >= 0) sm.any_valid = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.any_valid == 0u) continue;

        qsa_gqa8_process_kv_tile(
            kv_k_cache, kv_v_cache, sm, o_lo, o_hi,
            kv_stride, kh_off, first_valid, tid, sg, lane
        );
        first_valid = false;
    }

    // Tail tokens `(n_complete * compress_ratio)..=q_pos` (0..3 tokens)
    uint tail_start = n_complete * compress_ratio;
    if (tail_start <= q_pos) {
        if (tid < 32u) {
            uint p = tail_start + tid;
            sm.pos_sh[tid] = (p <= q_pos) ? int(p) : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_gqa8_process_kv_tile(
            kv_k_cache, kv_v_cache, sm, o_lo, o_hi,
            kv_stride, kh_off, first_valid, tid, sg, lane
        );
    }

    qsa_gqa8_epilogue(gate_in, attn_out, sm, o_lo, o_hi, s, h_base, num_heads, head_dim, tid, sg);
}

// 8:1 GQA Shared-KV Tensor-Core Dense Causal QSA Attention (`kv_len <= 2048`):
// Grid: (num_kv_heads=2, seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_attention_dense_gqa8_mma(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* kv_k_cache [[buffer(2)]],
    device const half* kv_v_cache [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& num_kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& pos_start [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint kh = tgid.x;
    uint s = tgid.y;
    if (kh >= num_kv_heads || s >= seq_len) return;

    threadgroup QsaGqa8Smem sm;
    uint h_base = kh * 8u;
    float q_scale = rsqrt(float(head_dim));

    for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
        uint rh = idx >> 6;
        uint c4 = (idx & 63u) << 2;
        ulong qb = ulong(s * num_heads + (h_base + rh)) * ulong(head_dim) + ulong(c4);
        float4 qv = *(device const float4*)(q_in + qb);
        *(threadgroup half4*)(sm.Qs + rh * 264u + c4) = half4(qv * q_scale);
    }
    if (tid < 8u) {
        sm.row_max[tid] = -INFINITY;
        sm.row_sum[tid] = 0.0f;
        sm.row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_lo[4];
    simdgroup_float8x8 o_hi[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        o_lo[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o_hi[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint kv_end = pos_start + s + 1u;
    ulong kv_stride = ulong(num_kv_heads) * ulong(head_dim);
    ulong kh_off = ulong(kh) * ulong(head_dim);

    for (uint kv0 = 0u; kv0 < kv_end; kv0 += 32u) {
        if (tid < 32u) {
            uint p = kv0 + tid;
            sm.pos_sh[tid] = (p < kv_end) ? int(p) : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qsa_gqa8_process_kv_tile(
            kv_k_cache, kv_v_cache, sm, o_lo, o_hi,
            kv_stride, kh_off, kv0 == 0u, tid, sg, lane
        );
    }

    qsa_gqa8_epilogue(gate_in, attn_out, sm, o_lo, o_hi, s, h_base, num_heads, head_dim, tid, sg);
}

// =============================================================================
// 14. Prefill RSI Round Q5B: High-Occupancy Chunkwise Parallel WY Gated DeltaNet
//     (`C = 32`, 4-TG/core Prep + 1-SG Zero-TG-Barrier Inversion + 256-TG Scan!)
// =============================================================================

struct DeltaNetWyParams {
    uint num_k_heads;  // 16
    uint num_v_heads;  // 32
    uint head_dim;     // 128
    uint seq_len;
    uint num_chunks;   // ceil(seq_len / 32)
};

// Kernel 1: High-Occupancy `7.25 KB` (4 TGs/core!) Parallel Chunk WY Prep (`C = 32`):
// Grid: (num_chunks, num_v_heads, 1), TG: (128, 1, 1)
kernel void qwen4_deltanet_chunk_wy_prep(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const uchar* a_log_bf16 [[buffer(3)]],
    device const uchar* dt_bias_bf16 [[buffer(4)]],
    device half* qg_out [[buffer(5)]],       // [num_v_heads, S, 128]
    device half* kdecay_out [[buffer(6)]],   // [num_v_heads, S, 128]
    device half* w_out [[buffer(7)]],        // [num_v_heads, S, 128]
    device half* uraw_out [[buffer(8)]],     // [num_v_heads, S, 128]
    device half* m_out [[buffer(9)]],        // [num_v_heads, num_chunks, 32, 32]
    device float* g_end_out [[buffer(10)]],  // [num_v_heads, num_chunks]
    constant DeltaNetWyParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c_idx = tgid.x;
    const uint hv = tgid.y;
    if (c_idx >= p.num_chunks || hv >= p.num_v_heads) return;

    const uint c0 = c_idx * 32u;
    const uint L = min(32u, p.seq_len - c0);
    const uint heads_per_k = p.num_v_heads / p.num_k_heads;
    const uint hk = hv / heads_per_k;
    const uint key_dim = p.num_k_heads * 128u;
    const uint value_dim = p.num_v_heads * 128u;
    const uint conv_dim = key_dim * 2u + value_dim;

    threadgroup float q_inv[32];
    threadgroup float k_inv[32];
    threadgroup float g_cum[32];
    threadgroup float beta_sh[32];
    threadgroup half  T_h[32 * 36]; // 2,304 B
    threadgroup union {
        struct {
            half A[32 * 36]; // 2,304 B
            half B[32 * 36]; // 2,304 B -> 4,608 B
        } ab;
        float T_f32[32 * 32]; // 4,096 B
        half  X_h[32 * 68];   // 4,352 B
        float Cs[16 * 64];    // 4,096 B
    } sm; // Total = 7,424 B (4 TGs/core!)

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    // 1. Compute g_cum[0..31] (1-SG prefix sum via simd_prefix_inclusive_sum!) & beta_sh[0..31]
    if (sg == 0u) {
        float g_val = 0.0f;
        float b_val = 0.0f;
        if (lane < L) {
            float a_log_exp = exp(load_bf16_u8(a_log_bf16, ulong(hv)));
            float dt_bias = load_bf16_u8(dt_bias_bf16, ulong(hv));
            uint gt = c0 + lane;
            g_val = -a_log_exp * softplus_f32(a_in[gt * p.num_v_heads + hv] + dt_bias);
            b_val = sigmoid_f32(b_in[gt * p.num_v_heads + hv]);
        }
        float gc = simd_prefix_inclusive_sum(g_val);
        g_cum[lane] = gc;
        beta_sh[lane] = b_val;
        if (lane == L - 1u) {
            g_end_out[hv * p.num_chunks + c_idx] = exp(gc);
        }
    }

    // 2. Compute L2 inverse norms q_inv[0..31] & k_inv[0..31] (4 threads/row -> 32 floats/thread!)
    uint r32 = tid >> 2;          // 0..31
    uint q4_id = tid & 3u;        // 0..3
    uint d_off = q4_id * 32u;     // 0, 32, 64, 96
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    if (r32 < L) {
        device const float4* qp = (device const float4*)(qkv_conv + ulong(c0 + r32) * ulong(conv_dim) + ulong(hk * 128u + d_off));
        device const float4* kp = (device const float4*)(qkv_conv + ulong(c0 + r32) * ulong(conv_dim) + ulong(key_dim + hk * 128u + d_off));
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float4 qv = qp[j];
            float4 kv = kp[j];
            q_sq += dot(qv, qv);
            k_sq += dot(kv, kv);
        }
    }
    q_sq += simd_shuffle_xor(q_sq, 2u);
    q_sq += simd_shuffle_xor(q_sq, 1u);
    k_sq += simd_shuffle_xor(k_sq, 2u);
    k_sq += simd_shuffle_xor(k_sq, 1u);
    if (q4_id == 0u) {
        q_inv[r32] = (r32 < L) ? (rsqrt(q_sq + 1e-6f) * rsqrt(128.0f)) : 0.0f;
        k_inv[r32] = (r32 < L) ? rsqrt(k_sq + 1e-6f) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Emit Q_G and K_decay once (coalesced half4!)
    float g_last = g_cum[L - 1u];
    if (r32 < L) {
        float q_sc = q_inv[r32] * exp(g_cum[r32]);
        float k_sc = k_inv[r32] * exp(g_last - g_cum[r32]);
        device const float4* qp = (device const float4*)(qkv_conv + ulong(c0 + r32) * ulong(conv_dim) + ulong(hk * 128u + d_off));
        device const float4* kp = (device const float4*)(qkv_conv + ulong(c0 + r32) * ulong(conv_dim) + ulong(key_dim + hk * 128u + d_off));
        ulong dst_row = (ulong(hv) * ulong(p.seq_len) + ulong(c0 + r32)) * 128ul + ulong(d_off);
        device half4* qgd = (device half4*)(qg_out + dst_row);
        device half4* kdd = (device half4*)(kdecay_out + dst_row);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            qgd[j] = half4(qp[j] * q_sc);
            kdd[j] = half4(kp[j] * k_sc);
        }
    }

    uint sg_m = (sg >> 1) * 16u;  // 0, 16
    uint sg_n = (sg & 1u) * 16u;  // 0, 16
    uint l_c = q4_id << 3;        // 0, 8, 16, 24 (8 floats/thread = 2 float4s!)
    threadgroup half4* qd = (threadgroup half4*)(sm.ab.A + r32 * 36u + l_c);
    threadgroup half4* kd = (threadgroup half4*)(sm.ab.B + r32 * 36u + l_c);
    float qi = q_inv[r32];
    float ki = k_inv[r32];

    // 3. Compute M = lower(exp(G_i - G_j) * (Q_norm @ K_norm^T)) (32x32, 4 float8x8 accs/SG!)
    {
        simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0.0f), c01=c00, c10=c00, c11=c00;
        for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
            if (r32 < L) {
                ulong row_off = ulong(c0 + r32) * ulong(conv_dim) + ulong(hk * 128u + d0 + l_c);
                device const float4* qp = (device const float4*)(qkv_conv + row_off);
                device const float4* kp = (device const float4*)(qkv_conv + ulong(key_dim) + row_off);
                qd[0] = half4(qp[0] * qi); qd[1] = half4(qp[1] * qi);
                kd[0] = half4(kp[0] * ki); kd[1] = half4(kp[1] * ki);
            } else {
                qd[0] = half4(0.0h); qd[1] = half4(0.0h);
                kd[0] = half4(0.0h); kd[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(b0, sm.ab.B + (sg_n + 0u) * 36u + kk, 36, ulong2(0,0), true);
                simdgroup_load(b1, sm.ab.B + (sg_n + 8u) * 36u + kk, 36, ulong2(0,0), true);
                simdgroup_load(a0, sm.ab.A + (sg_m + 0u) * 36u + kk, 36, ulong2(0,0), false);
                simdgroup_load(a1, sm.ab.A + (sg_m + 8u) * 36u + kk, 36, ulong2(0,0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c00, sm.T_f32 + (sg_m + 0u) * 32u + (sg_n + 0u), 32);
        simdgroup_store(c01, sm.T_f32 + (sg_m + 0u) * 32u + (sg_n + 8u), 32);
        simdgroup_store(c10, sm.T_f32 + (sg_m + 8u) * 32u + (sg_n + 0u), 32);
        simdgroup_store(c11, sm.T_f32 + (sg_m + 8u) * 32u + (sg_n + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong m_base = (ulong(hv) * ulong(p.num_chunks) + ulong(c_idx)) * 1024ul;
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint ri = idx >> 5;
            uint cj = idx & 31u;
            float val = (ri < L && cj <= ri) ? (sm.T_f32[idx] * exp(g_cum[ri] - g_cum[cj])) : 0.0f;
            m_out[m_base + ulong(idx)] = half(val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Compute KK = K_norm @ K_norm^T -> A -> 1-SG Zero-TG-Barrier Inversion T = (I + A)^{-1}!
    {
        simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0.0f), c01=c00, c10=c00, c11=c00;
        for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
            if (r32 < L) {
                ulong row_off = ulong(c0 + r32) * ulong(conv_dim) + ulong(key_dim + hk * 128u + d0 + l_c);
                device const float4* kp = (device const float4*)(qkv_conv + row_off);
                qd[0] = half4(kp[0] * ki); qd[1] = half4(kp[1] * ki);
            } else {
                qd[0] = half4(0.0h); qd[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(b0, sm.ab.A + (sg_n + 0u) * 36u + kk, 36, ulong2(0,0), true);
                simdgroup_load(b1, sm.ab.A + (sg_n + 8u) * 36u + kk, 36, ulong2(0,0), true);
                simdgroup_load(a0, sm.ab.A + (sg_m + 0u) * 36u + kk, 36, ulong2(0,0), false);
                simdgroup_load(a1, sm.ab.A + (sg_m + 8u) * 36u + kk, 36, ulong2(0,0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(c00, sm.T_f32 + (sg_m + 0u) * 32u + (sg_n + 0u), 32);
        simdgroup_store(c01, sm.T_f32 + (sg_m + 0u) * 32u + (sg_n + 8u), 32);
        simdgroup_store(c10, sm.T_f32 + (sg_m + 8u) * 32u + (sg_n + 0u), 32);
        simdgroup_store(c11, sm.T_f32 + (sg_m + 8u) * 32u + (sg_n + 8u), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint ri = idx >> 5;
            uint cj = idx & 31u;
            if (cj < ri && ri < L) {
                sm.T_f32[idx] = beta_sh[ri] * exp(g_cum[ri] - g_cum[cj]) * sm.T_f32[idx];
            } else {
                sm.T_f32[idx] = (ri == cj) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1-Simdgroup Exact FP32 Inversion T = (I + A)^{-1} (ZERO threadgroup barriers!)
        if (sg == 0u) {
            for (uint i = 1u; i < L; ++i) {
                float a_val = (lane < i) ? sm.T_f32[i * 32u + lane] : 0.0f;
                float acc = -a_val;
                for (uint m = 1u; m < i; ++m) {
                    float a_im = simd_broadcast(a_val, m);
                    if (lane < m) {
                        acc -= a_im * sm.T_f32[m * 32u + lane];
                    }
                }
                if (lane < i) {
                    sm.T_f32[i * 32u + lane] = acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint ri = idx >> 5;
            uint cj = idx & 31u;
            T_h[ri * 36u + cj] = half(sm.T_f32[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Compute W = T @ (beta * exp(G) * K_norm) and U_raw = T @ (beta * V) in 4 passes of 32x64!
    uint sg_n64 = (sg & 1u) * 32u; // 0 or 32
    uint er = tid >> 3;            // 0..15
    uint ec0 = (tid & 7u) << 3;    // 0, 8, ..., 56
    uint x_c = q4_id << 4;         // 0, 16, 32, 48 (16 floats/thread = 4 float4s!)
    for (uint pass = 0u; pass < 4u; ++pass) {
        bool is_v = (pass >= 2u);
        uint d_half = (pass & 1u) * 64u;
        device half* dst_buf = is_v ? uraw_out : w_out;

        threadgroup half4* xd = (threadgroup half4*)(sm.X_h + r32 * 68u + x_c);
        if (r32 < L) {
            float sc = is_v ? beta_sh[r32] : (beta_sh[r32] * exp(g_cum[r32]) * k_inv[r32]);
            ulong src_off = is_v
                ? (ulong(c0 + r32) * ulong(conv_dim) + ulong(2u * key_dim + hv * 128u + d_half + x_c))
                : (ulong(c0 + r32) * ulong(conv_dim) + ulong(key_dim + hk * 128u + d_half + x_c));
            device const float4* xp = (device const float4*)(qkv_conv + src_off);
            xd[0]=half4(xp[0]*sc); xd[1]=half4(xp[1]*sc); xd[2]=half4(xp[2]*sc); xd[3]=half4(xp[3]*sc);
        } else {
            xd[0]=half4(0.0h); xd[1]=half4(0.0h); xd[2]=half4(0.0h); xd[3]=half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0.0f), c01=c00, c02=c00, c03=c00;
        simdgroup_float8x8 c10=c00, c11=c00, c12=c00, c13=c00;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(b0, sm.X_h + kk * 68u + (sg_n64 +  0u), 68, ulong2(0,0), false);
            simdgroup_load(b1, sm.X_h + kk * 68u + (sg_n64 +  8u), 68, ulong2(0,0), false);
            simdgroup_load(b2, sm.X_h + kk * 68u + (sg_n64 + 16u), 68, ulong2(0,0), false);
            simdgroup_load(b3, sm.X_h + kk * 68u + (sg_n64 + 24u), 68, ulong2(0,0), false);
            simdgroup_load(a0, T_h + (sg_m + 0u) * 36u + kk, 36, ulong2(0,0), false);
            simdgroup_load(a1, T_h + (sg_m + 8u) * 36u + kk, 36, ulong2(0,0), false);
            simdgroup_multiply_accumulate(c00,a0,b0,c00); simdgroup_multiply_accumulate(c01,a0,b1,c01);
            simdgroup_multiply_accumulate(c02,a0,b2,c02); simdgroup_multiply_accumulate(c03,a0,b3,c03);
            simdgroup_multiply_accumulate(c10,a1,b0,c10); simdgroup_multiply_accumulate(c11,a1,b1,c11);
            simdgroup_multiply_accumulate(c12,a1,b2,c12); simdgroup_multiply_accumulate(c13,a1,b3,c13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2-wave exact FP32 -> coalesced half4 store into dst_buf[hv, c0..c0+L, d_half..d_half+64]
        if (sg < 2u) {
            simdgroup_store(c00, sm.Cs + 0u * 64u + (sg_n64 +  0u), 64);
            simdgroup_store(c01, sm.Cs + 0u * 64u + (sg_n64 +  8u), 64);
            simdgroup_store(c02, sm.Cs + 0u * 64u + (sg_n64 + 16u), 64);
            simdgroup_store(c03, sm.Cs + 0u * 64u + (sg_n64 + 24u), 64);
            simdgroup_store(c10, sm.Cs + 8u * 64u + (sg_n64 +  0u), 64);
            simdgroup_store(c11, sm.Cs + 8u * 64u + (sg_n64 +  8u), 64);
            simdgroup_store(c12, sm.Cs + 8u * 64u + (sg_n64 + 16u), 64);
            simdgroup_store(c13, sm.Cs + 8u * 64u + (sg_n64 + 24u), 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (er < L) {
            ulong row_dst = (ulong(hv) * ulong(p.seq_len) + ulong(c0 + er)) * 128ul + ulong(d_half + ec0);
            threadgroup const float4* s4 = (threadgroup const float4*)(sm.Cs + er * 64u + ec0);
            device half4* d4 = (device half4*)(dst_buf + row_dst);
            d4[0] = half4(s4[0]); d4[1] = half4(s4[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (16u < L) {
            if (sg >= 2u) {
                simdgroup_store(c00, sm.Cs + 0u * 64u + (sg_n64 +  0u), 64);
                simdgroup_store(c01, sm.Cs + 0u * 64u + (sg_n64 +  8u), 64);
                simdgroup_store(c02, sm.Cs + 0u * 64u + (sg_n64 + 16u), 64);
                simdgroup_store(c03, sm.Cs + 0u * 64u + (sg_n64 + 24u), 64);
                simdgroup_store(c10, sm.Cs + 8u * 64u + (sg_n64 +  0u), 64);
                simdgroup_store(c11, sm.Cs + 8u * 64u + (sg_n64 +  8u), 64);
                simdgroup_store(c12, sm.Cs + 8u * 64u + (sg_n64 + 16u), 64);
                simdgroup_store(c13, sm.Cs + 8u * 64u + (sg_n64 + 24u), 64);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (16u + er < L) {
                ulong row_dst = (ulong(hv) * ulong(p.seq_len) + ulong(c0 + 16u + er)) * 128ul + ulong(d_half + ec0);
                threadgroup const float4* s4 = (threadgroup const float4*)(sm.Cs + er * 64u + ec0);
                device half4* d4 = (device half4*)(dst_buf + row_dst);
                d4[0] = half4(s4[0]); d4[1] = half4(s4[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Kernel 2: High-Occupancy `13.5 KB` (2 TGs/core!) Tensor-Core Chunk Scan (`C = 32`, 256 TGs!):
// Grid: (num_v_heads=32, 8, 1), TG: (128, 1, 1) -> each TG owns `16` dv columns (`S_f32[128, 16] = 8 KB`!)
kernel void qwen4_deltanet_chunk_wy_scan(
    device const half* qg_in [[buffer(0)]],      // [num_v_heads, S, 128]
    device const half* kdecay_in [[buffer(1)]],  // [num_v_heads, S, 128]
    device const half* w_in [[buffer(2)]],       // [num_v_heads, S, 128]
    device const half* uraw_in [[buffer(3)]],    // [num_v_heads, S, 128]
    device const half* m_in [[buffer(4)]],       // [num_v_heads, num_chunks, 32, 32]
    device const float* g_end_in [[buffer(5)]],  // [num_v_heads, num_chunks]
    device float* state [[buffer(6)]],           // [num_v_heads, 128, 128] (in-place!)
    device float* o_raw_out [[buffer(7)]],       // [S, num_v_heads * 128] FP32
    constant DeltaNetWyParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint hv = tgid.x;
    const uint dv_e = tgid.y; // 0..7 -> 16 dv columns each!
    if (hv >= p.num_v_heads || dv_e >= 8u) return;

    const uint dv0 = dv_e * 16u;
    const uint value_dim = p.num_v_heads * 128u;
    const ulong head_tok_base = ulong(hv) * ulong(p.seq_len);

    threadgroup float S_f32[128 * 16]; // 8,192 B (exact FP32 state on-chip!)
    threadgroup half  U_sh[32 * 20];   // 1,280 B
    threadgroup union {
        struct {
            half W[32 * 36];           // 2,304 B
            half Q[32 * 36];           // 2,304 B
            half B[32 * 20];           // 1,280 B -> 5,888 B (fuses W@S + Q_G@S in 1 pass!)
        } ab;
        half  K_t[32 * 68];            // 4,352 B
        float Cs[64 * 16];             // 4,096 B (1-wave epilogue for ALL steps!)
    } sm; // Total = 15,360 B (2 TGs/core = 76 concurrent TGs across M2 Max!)

    // Load S[hv, 0..127, dv0..dv0+15] ONCE from device memory!
    device float* state_head = state + ulong(hv) * 16384ul;
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint dk = idx >> 2;           // 0..127
        uint c4 = (idx & 3u) << 2;    // 0, 4, 8, 12
        *(threadgroup float4*)(S_f32 + dk * 16u + c4) = *(device const float4*)(state_head + dk * 128u + dv0 + c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg = tid >> 5;           // 0..3
    uint sg_m8 = sg * 8u;         // 0, 8, 16, 24 (for 32x16 Steps A & B)
    uint sg_m16 = sg * 16u;       // 0, 16, 32, 48 (for 64x16 Step C)
    uint lr32 = tid >> 2;         // 0..31 (4 threads/row)
    uint lc8 = (tid & 3u) << 3;   // 0, 8, 16, 24 (8 halves = 2 half4s!)
    uint sr32 = tid >> 2;         // 0..31 (4 threads/row)
    uint sc4 = (tid & 3u) << 2;   // 0, 4, 8, 12 (4 floats/halves = 1 float4/half4!)
    uint kc16 = (tid & 3u) << 4;  // 0, 16, 32, 48 (16 halves = 4 half4s!)

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint c0 = c * 32u;
        uint L = min(32u, p.seq_len - c0);

        // --- Fused Step A+B: compute W@S AND Q_G@S in ONE pass over S_f32 (halves barriers & S reads!) ---
        {
            simdgroup_float8x8 w00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 w01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint dk = 0u; dk < 128u; dk += 32u) {
                threadgroup half4* wd = (threadgroup half4*)(sm.ab.W + lr32 * 36u + lc8);
                threadgroup half4* qd = (threadgroup half4*)(sm.ab.Q + lr32 * 36u + lc8);
                if (lr32 < L) {
                    ulong tok_off = (head_tok_base + ulong(c0 + lr32)) * 128ul + ulong(dk + lc8);
                    device const half4* wp = (device const half4*)(w_in + tok_off);
                    device const half4* qp = (device const half4*)(qg_in + tok_off);
                    wd[0] = wp[0]; wd[1] = wp[1];
                    qd[0] = qp[0]; qd[1] = qp[1];
                } else {
                    wd[0] = half4(0.0h); wd[1] = half4(0.0h);
                    qd[0] = half4(0.0h); qd[1] = half4(0.0h);
                }
                *(threadgroup half4*)(sm.ab.B + sr32 * 20u + sc4) = half4(*(threadgroup const float4*)(S_f32 + (dk + sr32) * 16u + sc4));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 aw, aq, b0, b1;
                    simdgroup_load(b0, sm.ab.B + kk * 20u + 0u, 20, ulong2(0,0), false);
                    simdgroup_load(b1, sm.ab.B + kk * 20u + 8u, 20, ulong2(0,0), false);
                    simdgroup_load(aw, sm.ab.W + sg_m8 * 36u + kk, 36, ulong2(0,0), false);
                    simdgroup_load(aq, sm.ab.Q + sg_m8 * 36u + kk, 36, ulong2(0,0), false);
                    simdgroup_multiply_accumulate(w00, aw, b0, w00);
                    simdgroup_multiply_accumulate(w01, aw, b1, w01);
                    simdgroup_multiply_accumulate(o00, aq, b0, o00);
                    simdgroup_multiply_accumulate(o01, aq, b1, o01);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // 1-wave exact FP32 U = U_raw - WS -> U_sh[32 * 20]
            simdgroup_store(w00, sm.Cs + sg_m8 * 16u + 0u, 16);
            simdgroup_store(w01, sm.Cs + sg_m8 * 16u + 8u, 16);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half4* ud = (threadgroup half4*)(U_sh + sr32 * 20u + sc4);
            if (sr32 < L) {
                half4 ur = *(device const half4*)(uraw_in + (head_tok_base + ulong(c0 + sr32)) * 128ul + ulong(dv0 + sc4));
                float4 ws = *(threadgroup const float4*)(sm.Cs + sr32 * 16u + sc4);
                ud[0] = half4(float4(ur) - ws);
            } else {
                ud[0] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // + M[32, 32] @ U_sh[32, 16] (single 32-step!)
            ulong m_base = (ulong(hv) * ulong(p.num_chunks) + ulong(c)) * 1024ul;
            device const half4* mp = (device const half4*)(m_in + m_base + ulong(lr32) * 32ul + ulong(lc8));
            threadgroup half4* md = (threadgroup half4*)(sm.ab.W + lr32 * 36u + lc8);
            md[0] = mp[0]; md[1] = mp[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sm.ab.W + sg_m8 * 36u + kk, 36, ulong2(0,0), false);
                simdgroup_load(b0, U_sh + kk * 20u + 0u, 20, ulong2(0,0), false);
                simdgroup_load(b1, U_sh + kk * 20u + 8u, 20, ulong2(0,0), false);
                simdgroup_multiply_accumulate(o00, a0, b0, o00);
                simdgroup_multiply_accumulate(o01, a0, b1, o01);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (L == 32u) {
                device float* op = o_raw_out + ulong(c0 + sg_m8) * ulong(value_dim) + ulong(hv * 128u + dv0);
                simdgroup_store(o00, op + 0u, value_dim);
                simdgroup_store(o01, op + 8u, value_dim);
            } else {
                simdgroup_store(o00, sm.Cs + sg_m8 * 16u + 0u, 16);
                simdgroup_store(o01, sm.Cs + sg_m8 * 16u + 8u, 16);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sr32 < L) {
                    *(device float4*)(o_raw_out + ulong(c0 + sr32) * ulong(value_dim) + ulong(hv * 128u + dv0 + sc4))
                        = *(threadgroup const float4*)(sm.Cs + sr32 * 16u + sc4);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // --- Step C: S_f32 = g_end * S_f32 + K_decay^T @ U ([128, 16], 1-wave Cs!) ---
        float g_end = g_end_in[hv * p.num_chunks + c];
        for (uint dk_half = 0u; dk_half < 128u; dk_half += 64u) {
            threadgroup half4* kd = (threadgroup half4*)(sm.K_t + lr32 * 68u + kc16);
            if (lr32 < L) {
                device const half4* kp = (device const half4*)(kdecay_in + (head_tok_base + ulong(c0 + lr32)) * 128ul + ulong(dk_half + kc16));
                kd[0]=kp[0]; kd[1]=kp[1]; kd[2]=kp[2]; kd[3]=kp[3];
            } else {
                kd[0]=half4(0.0h); kd[1]=half4(0.0h); kd[2]=half4(0.0h); kd[3]=half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0.0f), c01=c00, c10=c00, c11=c00;
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sm.K_t + kk * 68u + (sg_m16 + 0u), 68, ulong2(0,0), true);
                simdgroup_load(a1, sm.K_t + kk * 68u + (sg_m16 + 8u), 68, ulong2(0,0), true);
                simdgroup_load(b0, U_sh + kk * 20u + 0u, 20, ulong2(0,0), false);
                simdgroup_load(b1, U_sh + kk * 20u + 8u, 20, ulong2(0,0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(c00, sm.Cs + (sg_m16 + 0u) * 16u + 0u, 16);
            simdgroup_store(c01, sm.Cs + (sg_m16 + 0u) * 16u + 8u, 16);
            simdgroup_store(c10, sm.Cs + (sg_m16 + 8u) * 16u + 0u, 16);
            simdgroup_store(c11, sm.Cs + (sg_m16 + 8u) * 16u + 8u, 16);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Single-wave 64x16 FP32 state update (128 threads x 2 float4s = 256 float4s = 1024 floats!)
            {
                threadgroup float4* sp0 = (threadgroup float4*)(S_f32 + (dk_half + sr32) * 16u + sc4);
                threadgroup float4* sp1 = (threadgroup float4*)(S_f32 + (dk_half + 32u + sr32) * 16u + sc4);
                sp0[0] = sp0[0] * g_end + *(threadgroup const float4*)(sm.Cs + sr32 * 16u + sc4);
                sp1[0] = sp1[0] * g_end + *(threadgroup const float4*)(sm.Cs + (32u + sr32) * 16u + sc4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write updated FP32 state back to device memory ONCE!
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint dk = idx >> 2;
        uint c4 = (idx & 3u) << 2;
        *(device float4*)(state_head + dk * 128u + dv0 + c4) = *(threadgroup const float4*)(S_f32 + dk * 16u + c4);
    }
}

// Kernel 3: Vectorized RMSNormGated over `o_raw [S, num_v_heads, 128]` with `z [S, num_v_heads, 128]`:
// 1 simdgroup (32 lanes x float4 = 128!) per (hv, s) -> ZERO threadgroup barriers, 4 heads/TG!
// Grid: (ceil(num_v_heads / 4), seq_len, 1), TG: (128, 1, 1)
kernel void qwen4_deltanet_rmsnorm_gated_f32(
    device const float* o_raw [[buffer(0)]],
    device const float* z_in [[buffer(1)]],
    device const uchar* norm_w_bf16 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& num_v_heads [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& gate_is_sigmoid [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint hv = tgid.x * 4u + sg;
    uint s = tgid.y;
    if (hv >= num_v_heads || s >= seq_len) return;

    uint dv0 = lane * 4u;
    ulong off = (ulong(s) * ulong(num_v_heads) + ulong(hv)) * 128ul + ulong(dv0);
    float4 o4 = *(device const float4*)(o_raw + off);
    float o_sq = simd_sum(dot(o4, o4));
    float inv_rms = rsqrt(o_sq * (1.0f / 128.0f) + eps);

    float4 nw = float4(
        load_bf16_u8(norm_w_bf16, ulong(dv0 + 0u)),
        load_bf16_u8(norm_w_bf16, ulong(dv0 + 1u)),
        load_bf16_u8(norm_w_bf16, ulong(dv0 + 2u)),
        load_bf16_u8(norm_w_bf16, ulong(dv0 + 3u))
    );
    float4 z4 = *(device const float4*)(z_in + off);
    float4 g4 = gate_is_sigmoid
        ? float4(sigmoid_f32(z4.x), sigmoid_f32(z4.y), sigmoid_f32(z4.z), sigmoid_f32(z4.w))
        : float4(silu_f32(z4.x), silu_f32(z4.y), silu_f32(z4.z), silu_f32(z4.w));
    *(device float4*)(out + off) = (o4 * inv_rms * nw) * g4;
}

// =============================================================================
// 15. Prefill RSI Round Q6A: Fused Shared Expert Gate+Up+SiLU + Scalar Gate!
//     Eliminates 3 of 5 dispatches per layer (-120 dispatches/chunk) & 3x x_mixed reads!
// =============================================================================
struct SharedGateUpMmaParams {
    uint in_dim;
    uint inter_dim;
    uint group_size;
    uint seq_len;
    uint gate_bit_shift;
    uint up_bit_shift;
    uint sgate_bit_shift;
    uint n_tiles;
};

// Grid: (ceil(seq_len / 64), ceil(inter_dim / 32) + 1, 1), TG: (128, 1, 1) -> 3-TG/core `half8x8`, 1-wave epilogue!
kernel void qwen4_shared_gate_up_silu_mma64x32_q4(
    device const float* x [[buffer(0)]],
    device const uint* gate_w [[buffer(1)]],
    device const uchar* gate_s [[buffer(2)]],
    device const uchar* gate_b [[buffer(3)]],
    device const uint* up_w [[buffer(4)]],
    device const uchar* up_s [[buffer(5)]],
    device const uchar* up_b [[buffer(6)]],
    device const uint* sgate_w [[buffer(7)]],
    device const uchar* sgate_s [[buffer(8)]],
    device const uchar* sgate_b [[buffer(9)]],
    device float* inter_out [[buffer(10)]],
    device float* shared_gate_raw [[buffer(11)]],
    constant SharedGateUpMmaParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = tgid.x * 64u;
    if (m0 >= p.seq_len) return;

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    // Extra tile `tgid.y == p.n_tiles`: compute `shared_gate_raw[m0..m0+63]` (4 SGs x 16 tokens, ZERO barriers!)
    if (tgid.y == p.n_tiles) {
        uint g_shift = (p.group_size == 64u) ? 6u : 5u;
        uint words_per_row = p.in_dim >> 3;
        for (uint sub = 0u; sub < 16u; ++sub) {
            uint tok = m0 + sg * 16u + sub;
            if (tok >= p.seq_len) break;
            device const float* x_row = x + ulong(tok) * ulong(p.in_dim);
            float acc = 0.0f;
            for (uint w_idx = lane; w_idx < words_per_row; w_idx += 32u) {
                uint k_base = w_idx << 3;
                uint g = k_base >> g_shift;
                float sc = load_bf16_u8(sgate_s, ulong(g));
                float bi = load_bf16_u8(sgate_b, ulong(g));
                uint px = sgate_w[w_idx];
                if (p.sgate_bit_shift != 0u) {
                    uint w1 = sgate_w[w_idx + 1u];
                    px = (px >> p.sgate_bit_shift) | (w1 << (32u - p.sgate_bit_shift));
                }
                float4 x0 = *(device const float4*)(x_row + k_base + 0u);
                float4 x1 = *(device const float4*)(x_row + k_base + 4u);
                float4 q0 = float4(float(px & 0xFu), float((px >> 4) & 0xFu), float((px >> 8) & 0xFu), float((px >> 12) & 0xFu));
                float4 q1 = float4(float((px >> 16) & 0xFu), float((px >> 20) & 0xFu), float((px >> 24) & 0xFu), float((px >> 28) & 0xFu));
                acc += dot(x0, q0 * sc + bi) + dot(x1, q1 * sc + bi);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                shared_gate_raw[tok] = acc;
            }
        }
        return;
    }

    const uint n0 = tgid.y * 32u;
    if (n0 >= p.inter_dim) return;

    threadgroup union {
        struct {
            half As[64 * 36]; // 4,608 B
            half Bs[64 * 36]; // 4,608 B (rows 0..31 = Gate, 32..63 = Up) -> 9,216 B (3 TGs/core!)
        } ab;
        struct {
            half Cg[64 * 32]; // 4,096 B
            half Cu[64 * 32]; // 4,096 B -> 8,192 B (SINGLE-WAVE epilogue!)
        } out;
    } smem;

    simdgroup_half8x8 c00=make_filled_simdgroup_matrix<half,8,8>(0.0h), c01=c00, c02=c00, c03=c00;
    simdgroup_half8x8 c10=c00, c11=c00, c12=c00, c13=c00;
    simdgroup_half8x8 c20=c00, c21=c00, c22=c00, c23=c00;
    simdgroup_half8x8 c30=c00, c31=c00, c32=c00, c33=c00;

    uint sg_m = (sg >> 1) * 32u;       // 0 or 32
    uint sg_bs = (sg & 1u) * 32u;      // 0 (Gate) or 32 (Up)

    uint row_local = tid >> 1;         // 0..63
    uint h_local = tid & 1u;           // 0 or 1
    uint x_h = h_local << 4;           // 0 or 16
    uint gm = m0 + row_local;

    uint is_up = row_local >> 5;       // 0 or 1
    uint n_local = row_local & 31u;    // 0..31
    uint gn = n0 + n_local;

    device const uint* my_w = is_up ? up_w : gate_w;
    device const uchar* my_s = is_up ? up_s : gate_s;
    device const uchar* my_b = is_up ? up_b : gate_b;
    uint my_shift = is_up ? p.up_bit_shift : p.gate_bit_shift;

    uint words_per_row = p.in_dim >> 3;
    uint num_groups = p.in_dim / p.group_size;
    uint g_shift = (p.group_size == 64u) ? 6u : 5u;
    uint g_mask = p.group_size - 1u;
    ulong w_row = ulong(gn) * ulong(words_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + row_local * 36u + x_h);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + row_local * 36u + x_h);

    half sc = 0.0h, bi = 0.0h;

    for (uint k0 = 0u; k0 < p.in_dim; k0 += 32u) {
        uint gk = k0 + x_h;
        if (gm < p.seq_len && gk + 16u <= p.in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(p.in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]); as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < p.inter_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(my_s, sb_row + ulong(g)));
                bi = half(load_bf16_u8(my_b, sb_row + ulong(g)));
            }
            uint ldr = lane & ~1u;
            sc = simd_shuffle(sc, ldr);
            bi = simd_shuffle(bi, ldr);
        }
        if (gn < p.inter_dim) {
            unpack_mlx_q4_16_to_half4(my_w, w_row + ulong((k0 >> 3) + (h_local << 1)), my_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
            simdgroup_load(b0, smem.ab.Bs + (sg_bs +  0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_bs +  8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b2, smem.ab.Bs + (sg_bs + 16u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b3, smem.ab.Bs + (sg_bs + 24u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + (sg_m +  0u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As + (sg_m +  8u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + (sg_m + 16u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + (sg_m + 24u) * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
            simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
            simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
            simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
            simdgroup_multiply_accumulate(c22, a2, b2, c22); simdgroup_multiply_accumulate(c23, a2, b3, c23);
            simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
            simdgroup_multiply_accumulate(c32, a3, b2, c32); simdgroup_multiply_accumulate(c33, a3, b3, c33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half* dst_c = ((sg & 1u) == 0u) ? smem.out.Cg : smem.out.Cu;
    simdgroup_store(c00, dst_c + (sg_m +  0u) * 32u +  0u, 32);
    simdgroup_store(c01, dst_c + (sg_m +  0u) * 32u +  8u, 32);
    simdgroup_store(c02, dst_c + (sg_m +  0u) * 32u + 16u, 32);
    simdgroup_store(c03, dst_c + (sg_m +  0u) * 32u + 24u, 32);
    simdgroup_store(c10, dst_c + (sg_m +  8u) * 32u +  0u, 32);
    simdgroup_store(c11, dst_c + (sg_m +  8u) * 32u +  8u, 32);
    simdgroup_store(c12, dst_c + (sg_m +  8u) * 32u + 16u, 32);
    simdgroup_store(c13, dst_c + (sg_m +  8u) * 32u + 24u, 32);
    simdgroup_store(c20, dst_c + (sg_m + 16u) * 32u +  0u, 32);
    simdgroup_store(c21, dst_c + (sg_m + 16u) * 32u +  8u, 32);
    simdgroup_store(c22, dst_c + (sg_m + 16u) * 32u + 16u, 32);
    simdgroup_store(c23, dst_c + (sg_m + 16u) * 32u + 24u, 32);
    simdgroup_store(c30, dst_c + (sg_m + 24u) * 32u +  0u, 32);
    simdgroup_store(c31, dst_c + (sg_m + 24u) * 32u +  8u, 32);
    simdgroup_store(c32, dst_c + (sg_m + 24u) * 32u + 16u, 32);
    simdgroup_store(c33, dst_c + (sg_m + 24u) * 32u + 24u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om0 = tid >> 2;          // 0..31
    uint oc0 = (tid & 3u) << 3;   // 0, 8, 16, 24
    #pragma unroll
    for (uint w = 0u; w < 2u; ++w) {
        uint row = om0 + w * 32u;
        if (m0 + row < p.seq_len && n0 + oc0 + 8u <= p.inter_dim) {
            threadgroup const half4* gp4 = (threadgroup const half4*)(smem.out.Cg + row * 32u + oc0);
            threadgroup const half4* up4 = (threadgroup const half4*)(smem.out.Cu + row * 32u + oc0);
            float4 g0 = float4(gp4[0]), u0 = float4(up4[0]);
            float4 g1 = float4(gp4[1]), u1 = float4(up4[1]);
            device float4* dst4 = (device float4*)(inter_out + ulong(m0 + row) * ulong(p.inter_dim) + ulong(n0 + oc0));
            dst4[0] = (g0 / (1.0f + exp(-g0))) * u0;
            dst4[1] = (g1 / (1.0f + exp(-g1))) * u1;
        }
    }
}

// =============================================================================
// 16. Prefill RSI Round Q6B: Vectorized FP16 hyper_norm + BM=64 Switch-MoE!
//     - Halves 7.75 GB/1K hyper_norm DRAM traffic across 81 HC layers!
//     - Halves Switch-MoE weight loads & dequant at chunk=2048 (BM=64, 3 TGs/core)!
// =============================================================================

// Vectorized float4 -> half4 Group RMSNorm (for prefill `hyper_norm`, group_size % 4 == 0):
// Grid: (num_groups, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_group_rms_norm_f16(
    device const float* x [[buffer(0)]],
    device const uchar* w_bf16 [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& group_size [[buffer(3)]],
    constant uint& num_groups [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& fold_one [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    if (g >= num_groups || s >= seq_len) return;

    uint total_dim = num_groups * group_size;
    ulong base = ulong(s) * ulong(total_dim) + ulong(g * group_size);
    uint w_base = g * group_size;
    uint n4 = group_size >> 2;

    float4 vals[4];
    float sum_sq = 0.0f;
    uint cnt = 0u;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        float4 v = *(device const float4*)(x + base + ulong(i4 << 2));
        vals[cnt++] = v;
        sum_sq += dot(v, v);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (tid < 8u) ? sg_sums[tid] : 0.0f;
    total_sq = simd_sum(total_sq);
    threadgroup float inv_rms_sh;
    if (tid == 0u) inv_rms_sh = rsqrt(total_sq / float(group_size) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = inv_rms_sh;
    float add_one = fold_one ? 1.0f : 0.0f;
    uint idx = 0u;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        uint c0 = i4 << 2;
        float4 wv = float4(
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 0u)),
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 1u)),
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 2u)),
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 3u))
        );
        *(device half4*)(out + base + ulong(c0)) = half4(vals[idx++] * inv_rms * wv);
    }
}

// Vectorized float4 Fused HC Residual Inject (FP32 hyper!) + Group RMSNorm -> FP16 hyper_norm:
// Grid: (num_groups, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_hc_inject_and_group_rms_norm_f16(
    device float* hyper [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const uchar* w_bf16 [[buffer(3)]],
    device half* hyper_norm [[buffer(4)]],
    constant uint& group_size [[buffer(5)]],
    constant uint& num_groups [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& fold_one [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint g = tgid.x;
    uint s = tgid.y;
    if (g >= num_groups || s >= seq_len) return;

    uint total_dim = num_groups * group_size;
    ulong base = ulong(s) * ulong(total_dim) + ulong(g * group_size);
    ulong b_base = ulong(s) * ulong(group_size);
    uint w_base = g * group_size;
    float iw = inject_w[s * num_groups + g];
    uint n4 = group_size >> 2;

    float4 vals[4];
    float sum_sq = 0.0f;
    uint cnt = 0u;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        ulong off = ulong(i4 << 2);
        device float4* hp = (device float4*)(hyper + base + off);
        float4 bv = *(device const float4*)(branch + b_base + off);
        float4 v = hp[0] + bv * iw;
        hp[0] = v;
        vals[cnt++] = v;
        sum_sq += dot(v, v);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) sg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (tid < 8u) ? sg_sums[tid] : 0.0f;
    total_sq = simd_sum(total_sq);
    threadgroup float inv_rms_sh;
    if (tid == 0u) inv_rms_sh = rsqrt(total_sq / float(group_size) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = inv_rms_sh;
    float add_one = fold_one ? 1.0f : 0.0f;
    uint idx = 0u;
    for (uint i4 = tid; i4 < n4; i4 += 256u) {
        uint c0 = i4 << 2;
        float4 wv = float4(
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 0u)),
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 1u)),
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 2u)),
            add_one + load_bf16_u8(w_bf16, ulong(w_base + c0 + 3u))
        );
        *(device half4*)(hyper_norm + base + ulong(c0)) = half4(vals[idx++] * inv_rms * wv);
    }
}

// GPU Expert Tile Builder for `BM = 64` (used when `seq_len >= 1024` -> halves Switch-MoE weight loads at chunk=2048!):
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void qwen4_moe_build_expert_tiles_bm64(
    device const uint* topk_ids [[buffer(0)]],
    device uint* sorted_tok [[buffer(1)]],
    device uint* sorted_slot [[buffer(2)]],
    device uint4* tile_meta [[buffer(3)]],
    device uint* num_tiles_out [[buffer(4)]],
    constant uint& num_experts [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sh_cnt[256];
    threadgroup uint sh_off[256];
    threadgroup atomic_uint sh_cursor[256];
    threadgroup uint sh_tile_off[256];

    atomic_store_explicit(&sh_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_items = seq_len * top_k;
    for (uint i = tid; i < total_items; i += 256u) {
        uint ex = topk_ids[i];
        if (ex < num_experts) atomic_fetch_add_explicit(&sh_cnt[ex], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running_items = 0u;
        uint running_tiles = 0u;
        for (uint ex = 0u; ex < num_experts; ++ex) {
            sh_off[ex] = running_items;
            atomic_store_explicit(&sh_cursor[ex], running_items, memory_order_relaxed);
            sh_tile_off[ex] = running_tiles;
            uint c = atomic_load_explicit(&sh_cnt[ex], memory_order_relaxed);
            running_items += c;
            running_tiles += (c + 63u) >> 6; // tile_sz = 64!
        }
        num_tiles_out[0] = running_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total_items; i += 256u) {
        uint ex = topk_ids[i];
        if (ex < num_experts) {
            uint pos = atomic_fetch_add_explicit(&sh_cursor[ex], 1u, memory_order_relaxed);
            sorted_tok[pos] = i / top_k;
            sorted_slot[pos] = i % top_k;
        }
    }

    if (tid < num_experts) {
        uint cnt = atomic_load_explicit(&sh_cnt[tid], memory_order_relaxed);
        uint base_item = sh_off[tid];
        uint base_tile = sh_tile_off[tid];
        uint n_t = (cnt + 63u) >> 6;
        for (uint t = 0u; t < n_t; ++t) {
            uint st = base_item + (t << 6);
            uint rem = min(64u, cnt - (t << 6));
            tile_meta[base_tile + t] = uint4(tid, st, rem, 0u);
        }
    }
}

// Dedicated Zero-Branch `BM = 64` Split-N Simultaneous Gate+Up Switch-MoE (`9.7 KB`, 3 TGs/core, `TG=128` `half8x8`):
// Grid: (ceil(inter_dim / 32), max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_switch_moe_gate_up_silu_grouped_bm64_q4(
    device const float* x [[buffer(0)]],
    device const uint* sorted_tok [[buffer(1)]],
    device const uint* sorted_slot [[buffer(2)]],
    device const uint4* tile_meta [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    device const uint* gate_w [[buffer(5)]],
    device const uchar* gate_s [[buffer(6)]],
    device const uchar* gate_b [[buffer(7)]],
    device const uint* up_w [[buffer(8)]],
    device const uchar* up_s [[buffer(9)]],
    device const uchar* up_b [[buffer(10)]],
    device half* moe_inter [[buffer(11)]],
    constant GroupedMoeGateUpParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint n0 = tgid.x * 32u;
    if (n0 >= p.inter_dim) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint count = meta.z;

    threadgroup uint tok_sh[64];
    threadgroup uint slot_sh[64];
    if (tid < 64u) {
        tok_sh[tid] = (tid < count) ? sorted_tok[start + tid] : 0u;
        slot_sh[tid] = (tid < count) ? sorted_slot[start + tid] : 0u;
    }

    threadgroup union {
        struct {
            half As[64 * 36]; // 4,608 B
            half Bs[64 * 36]; // 4,608 B (rows 0..31 = Gate, 32..63 = Up) -> total 9,728 B (3 TGs/core!)
        } ab;
        struct {
            half Cg[64 * 32]; // 4,096 B
            half Cu[64 * 32]; // 4,096 B -> single-wave epilogue (8,192 B!)
        } out;
    } smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 c00=make_filled_simdgroup_matrix<half,8,8>(0.0h), c01=c00, c02=c00, c03=c00;
    simdgroup_half8x8 c10=c00, c11=c00, c12=c00, c13=c00;
    simdgroup_half8x8 c20=c00, c21=c00, c22=c00, c23=c00;
    simdgroup_half8x8 c30=c00, c31=c00, c32=c00, c33=c00;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_m = (sg >> 1) * 32u;   // 0 or 32
    uint sg_bs = (sg & 1u) * 32u;  // 0 (Gate) or 32 (Up)

    uint row_local = tid >> 1;     // 0..63
    uint h_local = tid & 1u;       // 0 or 1
    uint x_h = h_local << 4;       // 0 or 16
    uint is_up = row_local >> 5;   // 0 or 1
    uint n_local = row_local & 31u;
    uint gn = n0 + n_local;

    device const uint* my_w = is_up ? up_w : gate_w;
    device const uchar* my_s = is_up ? up_s : gate_s;
    device const uchar* my_b = is_up ? up_b : gate_b;
    uint my_shift = is_up ? p.up_bit_shift : p.gate_bit_shift;

    uint words_per_row = p.in_dim >> 3;
    uint num_groups = p.in_dim / p.group_size;
    uint g_shift = (p.group_size == 64u) ? 6u : 5u;
    uint g_mask = p.group_size - 1u;
    ulong row_global = ulong(expert) * ulong(p.inter_dim) + ulong(gn);
    ulong w_row = row_global * ulong(words_per_row);
    ulong sb_row = row_global * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + row_local * 36u + x_h);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + row_local * 36u + x_h);
    uint my_tok = tok_sh[row_local];

    half sc = 0.0h, bi = 0.0h;

    for (uint k0 = 0u; k0 < p.in_dim; k0 += 32u) {
        if (row_local < count) {
            device const float4* xp = (device const float4*)(x + ulong(my_tok) * ulong(p.in_dim) + ulong(k0 + x_h));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]); as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < p.inter_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(my_s, sb_row + ulong(g)));
                bi = half(load_bf16_u8(my_b, sb_row + ulong(g)));
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < p.inter_dim) {
            unpack_mlx_q4_16_to_half4(my_w, w_row + ulong((k0 >> 3) + (h_local << 1)), my_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_m < count) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(b0, smem.ab.Bs + (sg_bs +  0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, smem.ab.Bs + (sg_bs +  8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b2, smem.ab.Bs + (sg_bs + 16u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b3, smem.ab.Bs + (sg_bs + 24u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(a0, smem.ab.As + (sg_m +  0u) * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, smem.ab.As + (sg_m +  8u) * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
                if (sg_m + 16u < count) {
                    simdgroup_half8x8 a2, a3;
                    simdgroup_load(a2, smem.ab.As + (sg_m + 16u) * 36u + kk, 36, ulong2(0, 0), false);
                    simdgroup_load(a3, smem.ab.As + (sg_m + 24u) * 36u + kk, 36, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                    simdgroup_multiply_accumulate(c22, a2, b2, c22); simdgroup_multiply_accumulate(c23, a2, b3, c23);
                    simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
                    simdgroup_multiply_accumulate(c32, a3, b2, c32); simdgroup_multiply_accumulate(c33, a3, b3, c33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half* dst_c = ((sg & 1u) == 0u) ? smem.out.Cg : smem.out.Cu;
    if (sg_m < count) {
        simdgroup_store(c00, dst_c + (sg_m +  0u) * 32u +  0u, 32);
        simdgroup_store(c01, dst_c + (sg_m +  0u) * 32u +  8u, 32);
        simdgroup_store(c02, dst_c + (sg_m +  0u) * 32u + 16u, 32);
        simdgroup_store(c03, dst_c + (sg_m +  0u) * 32u + 24u, 32);
        simdgroup_store(c10, dst_c + (sg_m +  8u) * 32u +  0u, 32);
        simdgroup_store(c11, dst_c + (sg_m +  8u) * 32u +  8u, 32);
        simdgroup_store(c12, dst_c + (sg_m +  8u) * 32u + 16u, 32);
        simdgroup_store(c13, dst_c + (sg_m +  8u) * 32u + 24u, 32);
        if (sg_m + 16u < count) {
            simdgroup_store(c20, dst_c + (sg_m + 16u) * 32u +  0u, 32);
            simdgroup_store(c21, dst_c + (sg_m + 16u) * 32u +  8u, 32);
            simdgroup_store(c22, dst_c + (sg_m + 16u) * 32u + 16u, 32);
            simdgroup_store(c23, dst_c + (sg_m + 16u) * 32u + 24u, 32);
            simdgroup_store(c30, dst_c + (sg_m + 24u) * 32u +  0u, 32);
            simdgroup_store(c31, dst_c + (sg_m + 24u) * 32u +  8u, 32);
            simdgroup_store(c32, dst_c + (sg_m + 24u) * 32u + 16u, 32);
            simdgroup_store(c33, dst_c + (sg_m + 24u) * 32u + 24u, 32);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint om0 = tid >> 2;          // 0..31
    uint oc0 = (tid & 3u) << 3;   // 0, 8, 16, 24
    #pragma unroll
    for (uint w = 0u; w < 2u; ++w) {
        uint om = om0 + w * 32u;
        if (om < count && n0 + oc0 + 8u <= p.inter_dim) {
            ulong dst_row = ulong(tok_sh[om] * p.top_k + slot_sh[om]) * ulong(p.inter_dim) + ulong(n0 + oc0);
            threadgroup const half4* gp4 = (threadgroup const half4*)(smem.out.Cg + om * 32u + oc0);
            threadgroup const half4* up4 = (threadgroup const half4*)(smem.out.Cu + om * 32u + oc0);
            float4 g0 = float4(gp4[0]), u0 = float4(up4[0]);
            float4 g1 = float4(gp4[1]), u1 = float4(up4[1]);
            device half4* out4 = (device half4*)(moe_inter + dst_row);
            out4[0] = half4((g0 / (1.0f + exp(-g0))) * u0);
            out4[1] = half4((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

// Dedicated Zero-Branch `BM = 64` Grouped Switch-MoE Down (`9.85 KB`, 3 TGs/core, `TG=128` `half8x8`):
// Grid: (ceil(out_dim / 64), max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_switch_moe_down_grouped_bm64_q4(
    device const half* moe_inter [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device const uint* sorted_tok [[buffer(2)]],
    device const uint* sorted_slot [[buffer(3)]],
    device const uint4* tile_meta [[buffer(4)]],
    device const uint* num_tiles [[buffer(5)]],
    device const uint* down_w [[buffer(6)]],
    device const uchar* down_s [[buffer(7)]],
    device const uchar* down_b [[buffer(8)]],
    device half* moe_down_partials [[buffer(9)]],
    constant GroupedMoeDownParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.out_dim) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint count = meta.z;

    threadgroup uint tok_sh[64];
    threadgroup uint slot_sh[64];
    threadgroup half rw_sh[64];
    if (tid < 64u) {
        if (tid < count) {
            uint tk = sorted_tok[start + tid];
            uint sl = sorted_slot[start + tid];
            tok_sh[tid] = tk;
            slot_sh[tid] = sl;
            rw_sh[tid] = half(topk_weights[tk * p.top_k + sl]);
        } else {
            tok_sh[tid] = 0u;
            slot_sh[tid] = 0u;
            rw_sh[tid] = half(0.0h);
        }
    }

    threadgroup union {
        struct {
            half As[64 * 36]; // 4,608 B
            half Bs[64 * 36]; // 4,608 B -> total 9,856 B (3 TGs/core!)
        } ab;
        half Cs[64 * 64];     // 8,192 B (single-wave FP16 epilogue!)
    } smem;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 c00=make_filled_simdgroup_matrix<half,8,8>(0.0h), c01=c00, c02=c00, c03=c00;
    simdgroup_half8x8 c10=c00, c11=c00, c12=c00, c13=c00;
    simdgroup_half8x8 c20=c00, c21=c00, c22=c00, c23=c00;
    simdgroup_half8x8 c30=c00, c31=c00, c32=c00, c33=c00;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;

    uint row_local = tid >> 1;
    uint h_local = tid & 1u;
    uint x_h = h_local << 4;
    uint gn = n0 + row_local;

    uint words_per_row = p.inter_dim >> 3;
    uint num_groups = p.inter_dim / p.group_size;
    uint g_shift = (p.group_size == 64u) ? 6u : 5u;
    uint g_mask = p.group_size - 1u;
    ulong row_global = ulong(expert) * ulong(p.out_dim) + ulong(gn);
    ulong w_row = row_global * ulong(words_per_row);
    ulong sb_row = row_global * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + row_local * 36u + x_h);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + row_local * 36u + x_h);
    ulong src_item_row = ulong(tok_sh[row_local] * p.top_k + slot_sh[row_local]) * ulong(p.inter_dim);
    half my_rw = rw_sh[row_local];

    half sc = 0.0h, bi = 0.0h;

    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 32u) {
        if (row_local < count) {
            device const half4* xp = (device const half4*)(moe_inter + src_item_row + ulong(k0 + x_h));
            as_dst4[0] = xp[0] * my_rw; as_dst4[1] = xp[1] * my_rw;
            as_dst4[2] = xp[2] * my_rw; as_dst4[3] = xp[3] * my_rw;
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & g_mask) == 0u) {
            if (h_local == 0u && gn < p.out_dim) {
                uint g = k0 >> g_shift;
                sc = half(load_bf16_u8(down_s, sb_row + ulong(g)));
                bi = half(load_bf16_u8(down_b, sb_row + ulong(g)));
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < p.out_dim) {
            unpack_mlx_q4_16_to_half4(down_w, w_row + ulong((k0 >> 3) + (h_local << 1)), p.down_bit_shift, sc, bi, bs_dst4);
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_m < count) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(b0, smem.ab.Bs + (sg_n +  0u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b1, smem.ab.Bs + (sg_n +  8u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b2, smem.ab.Bs + (sg_n + 16u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(b3, smem.ab.Bs + (sg_n + 24u) * 36u + kk, 36, ulong2(0, 0), true);
                simdgroup_load(a0, smem.ab.As + (sg_m +  0u) * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_load(a1, smem.ab.As + (sg_m +  8u) * 36u + kk, 36, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);
                simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);
                simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);
                if (sg_m + 16u < count) {
                    simdgroup_half8x8 a2, a3;
                    simdgroup_load(a2, smem.ab.As + (sg_m + 16u) * 36u + kk, 36, ulong2(0, 0), false);
                    simdgroup_load(a3, smem.ab.As + (sg_m + 24u) * 36u + kk, 36, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);
                    simdgroup_multiply_accumulate(c22, a2, b2, c22); simdgroup_multiply_accumulate(c23, a2, b3, c23);
                    simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);
                    simdgroup_multiply_accumulate(c32, a3, b2, c32); simdgroup_multiply_accumulate(c33, a3, b3, c33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_m < count) {
        simdgroup_store(c00, smem.Cs + (sg_m +  0u) * 64u + (sg_n +  0u), 64);
        simdgroup_store(c01, smem.Cs + (sg_m +  0u) * 64u + (sg_n +  8u), 64);
        simdgroup_store(c02, smem.Cs + (sg_m +  0u) * 64u + (sg_n + 16u), 64);
        simdgroup_store(c03, smem.Cs + (sg_m +  0u) * 64u + (sg_n + 24u), 64);
        simdgroup_store(c10, smem.Cs + (sg_m +  8u) * 64u + (sg_n +  0u), 64);
        simdgroup_store(c11, smem.Cs + (sg_m +  8u) * 64u + (sg_n +  8u), 64);
        simdgroup_store(c12, smem.Cs + (sg_m +  8u) * 64u + (sg_n + 16u), 64);
        simdgroup_store(c13, smem.Cs + (sg_m +  8u) * 64u + (sg_n + 24u), 64);
        if (sg_m + 16u < count) {
            simdgroup_store(c20, smem.Cs + (sg_m + 16u) * 64u + (sg_n +  0u), 64);
            simdgroup_store(c21, smem.Cs + (sg_m + 16u) * 64u + (sg_n +  8u), 64);
            simdgroup_store(c22, smem.Cs + (sg_m + 16u) * 64u + (sg_n + 16u), 64);
            simdgroup_store(c23, smem.Cs + (sg_m + 16u) * 64u + (sg_n + 24u), 64);
            simdgroup_store(c30, smem.Cs + (sg_m + 24u) * 64u + (sg_n +  0u), 64);
            simdgroup_store(c31, smem.Cs + (sg_m + 24u) * 64u + (sg_n +  8u), 64);
            simdgroup_store(c32, smem.Cs + (sg_m + 24u) * 64u + (sg_n + 16u), 64);
            simdgroup_store(c33, smem.Cs + (sg_m + 24u) * 64u + (sg_n + 24u), 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er0 = tid >> 2;          // 0..31
    uint ec0 = (tid & 3u) << 4;   // 0, 16, 32, 48
    #pragma unroll
    for (uint w = 0u; w < 2u; ++w) {
        uint er = er0 + w * 32u;
        if (er < count && n0 + ec0 + 16u <= p.out_dim) {
            ulong dst_row = ulong(tok_sh[er] * p.top_k + slot_sh[er]) * ulong(p.out_dim) + ulong(n0 + ec0);
            threadgroup const half4* src4 = (threadgroup const half4*)(smem.Cs + er * 64u + ec0);
            device half4* dst4 = (device half4*)(moe_down_partials + dst_row);
            dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
        }
    }
}

// =============================================================================
// 12. Batched B=2..8 Weight-Sharing Speculative Verify Kernels & Bit-Exact Rollback
// =============================================================================
// Reads weights ONCE across `seq_len in 2..=8` tokens -> ~1.0x weight DRAM traffic for up to 8 tokens!

// Batched Q4 GEMV (`seq_len in 2..=8`, compact high-occupancy loop):
// Grid: (ceil(out_dim / 16), 1, 1), TG: (64, 1, 1)
kernel void qwen4_matmul_mlx_q4_u4_batch_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]], // 2..=8
    constant uint& w_byte_rem [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row0 = (tgid * 8u + sg * 4u + sub_id) * 2u;
    if (row0 >= out_dim) return;
    bool h1 = (row0 + 1u) < out_dim;

    uint num_groups = in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    ulong w0_base = ulong(row0) * ulong(u4_per_row);
    ulong w1_base = w0_base + ulong(u4_per_row);
    ulong sb0_base = ulong(row0) * ulong(num_groups);
    ulong sb1_base = sb0_base + ulong(num_groups);

    float acc0[8];
    float acc1[8];
    for (uint t = 0u; t < seq_len; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 p0a, p0b, p1a, p1b;
        load_q4_group64_u4_sg(w_u4, w0_base + u4_off, w_byte_rem, is_last, p0a, p0b);
        if (h1) load_q4_group64_u4_sg(w_u4, w1_base + u4_off, w_byte_rem, is_last, p1a, p1b);

        float sc0 = load_bf16_u8(scales_bf16, sb0_base + ulong(g));
        float bi0 = load_bf16_u8(biases_bf16, sb0_base + ulong(g));
        float sc1 = h1 ? load_bf16_u8(scales_bf16, sb1_base + ulong(g)) : 0.0f;
        float bi1 = h1 ? load_bf16_u8(biases_bf16, sb1_base + ulong(g)) : 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
            device const float4* x4 = (device const float4*)(x + ulong(t) * ulong(in_dim));
            float sum_x = 0.0f, dq0 = 0.0f, dq1 = 0.0f;
            if (h1) {
                q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
                q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);
                acc0[t] += sc0 * dq0 + bi0 * sum_x;
                acc1[t] += sc1 * dq1 + bi1 * sum_x;
            } else {
                dq0 = q4_u4_dot32_x4(p0a, x4, x_base, sum_x);
                dq0 += q4_u4_dot32_x4(p0b, x4, x_base + 8u, sum_x);
                acc0[t] += sc0 * dq0 + bi0 * sum_x;
            }
        }
    }

    for (uint t = 0u; t < seq_len; ++t) {
        float v0 = acc0[t];
        v0 += simd_shuffle_xor(v0, 4u);
        v0 += simd_shuffle_xor(v0, 2u);
        v0 += simd_shuffle_xor(v0, 1u);
        float v1 = acc1[t];
        if (h1) {
            v1 += simd_shuffle_xor(v1, 4u);
            v1 += simd_shuffle_xor(v1, 2u);
            v1 += simd_shuffle_xor(v1, 1u);
        }
        if (sub_lane == 0u) {
            ulong y_base = ulong(t) * ulong(out_dim) + ulong(row0);
            y[y_base] = v0;
            if (h1) y[y_base + 1ul] = v1;
        }
    }
}

// Batched Fused 4-Way Input Projection (`seq_len in 2..=8`, compact high-occupancy loop):
// Grid: ((d0 + d1 + d2 + d3) / 16, 1, 1), TG: (64, 1, 1)
kernel void qwen4_matmul_mlx_q4_fused4_batch_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w0 [[buffer(1)]],
    device const uchar* s0 [[buffer(2)]],
    device const uchar* b0 [[buffer(3)]],
    device float* y0 [[buffer(4)]],
    device const uint4* w1 [[buffer(5)]],
    device const uchar* s1 [[buffer(6)]],
    device const uchar* b1 [[buffer(7)]],
    device float* y1 [[buffer(8)]],
    device const uint4* w2 [[buffer(9)]],
    device const uchar* s2 [[buffer(10)]],
    device const uchar* b2 [[buffer(11)]],
    device float* y2 [[buffer(12)]],
    device const uint4* w3 [[buffer(13)]],
    device const uchar* s3 [[buffer(14)]],
    device const uchar* b3 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant Fused4ProjParams& p [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint g_row0 = (tgid * 8u + sg * 4u + sub_id) * 2u;

    device const uint4* wu;
    device const uchar* sc_buf;
    device const uchar* bi_buf;
    device float* y_dst;
    uint out_dim;
    uint row0;
    uint byte_rem;

    uint c1 = p.d0;
    uint c2 = c1 + p.d1;
    uint c3 = c2 + p.d2;
    if (g_row0 < c1) {
        wu = w0; sc_buf = s0; bi_buf = b0; y_dst = y0; out_dim = p.d0; row0 = g_row0; byte_rem = p.rem0;
    } else if (g_row0 < c2) {
        wu = w1; sc_buf = s1; bi_buf = b1; y_dst = y1; out_dim = p.d1; row0 = g_row0 - c1; byte_rem = p.rem1;
    } else if (g_row0 < c3) {
        wu = w2; sc_buf = s2; bi_buf = b2; y_dst = y2; out_dim = p.d2; row0 = g_row0 - c2; byte_rem = p.rem2;
    } else {
        wu = w3; sc_buf = s3; bi_buf = b3; y_dst = y3; out_dim = p.d3; row0 = g_row0 - c3; byte_rem = p.rem3;
    }
    if (row0 >= out_dim) return;

    uint num_groups = p.in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    ulong wb0 = ulong(row0) * ulong(u4_per_row);
    ulong wb1 = wb0 + ulong(u4_per_row);
    ulong sb0 = ulong(row0) * ulong(num_groups);
    ulong sb1 = sb0 + ulong(num_groups);

    float acc0[8];
    float acc1[8];
    for (uint t = 0u; t < p.seq_len; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 p0a, p0b, p1a, p1b;
        load_q4_group64_u4_sg(wu, wb0 + u4_off, byte_rem, is_last, p0a, p0b);
        load_q4_group64_u4_sg(wu, wb1 + u4_off, byte_rem, is_last, p1a, p1b);

        float sc0 = load_bf16_u8(sc_buf, sb0 + ulong(g));
        float bi0 = load_bf16_u8(bi_buf, sb0 + ulong(g));
        float sc1 = load_bf16_u8(sc_buf, sb1 + ulong(g));
        float bi1 = load_bf16_u8(bi_buf, sb1 + ulong(g));

        for (uint t = 0u; t < p.seq_len; ++t) {
            device const float4* x4 = (device const float4*)(x + ulong(t) * ulong(p.in_dim));
            float sum_x = 0.0f, dq0 = 0.0f, dq1 = 0.0f;
            q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
            q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);
            acc0[t] += sc0 * dq0 + bi0 * sum_x;
            acc1[t] += sc1 * dq1 + bi1 * sum_x;
        }
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        float v0 = acc0[t];
        v0 += simd_shuffle_xor(v0, 4u);
        v0 += simd_shuffle_xor(v0, 2u);
        v0 += simd_shuffle_xor(v0, 1u);
        float v1 = acc1[t];
        v1 += simd_shuffle_xor(v1, 4u);
        v1 += simd_shuffle_xor(v1, 2u);
        v1 += simd_shuffle_xor(v1, 1u);
        if (sub_lane == 0u) {
            ulong y_base = ulong(t) * ulong(out_dim) + ulong(row0);
            y_dst[y_base] = v0;
            y_dst[y_base + 1ul] = v1;
        }
    }
}

// Batched BF16 GEMV (`seq_len in 2..=8`, compact high-occupancy loop):
// Grid: (out_dim, 1, 1), TG: (128, 1, 1)
kernel void qwen4_matmul_bf16_batch_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& w_byte_rem [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid;
    if (row >= out_dim) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint u4_per_row = in_dim >> 3;
    ulong w_row_base = ulong(row) * ulong(u4_per_row);

    float acc[8];
    for (uint t = 0u; t < seq_len; ++t) acc[t] = 0.0f;

    for (uint base = 0u; base < u4_per_row; base += 128u) {
        uint i = base + tid;
        if (i < u4_per_row) {
            uint4 v0 = w_u4[w_row_base + ulong(i)];
            uint4 pw = v0;
            if (w_byte_rem != 0u) {
                uint4 v1 = uint4(
                    simd_shuffle_down(v0.x, 1),
                    simd_shuffle_down(v0.y, 1),
                    simd_shuffle_down(v0.z, 1),
                    simd_shuffle_down(v0.w, 1)
                );
                if (lane == 31u || (i + 1u) >= u4_per_row) {
                    v1 = w_u4[w_row_base + ulong(i) + 1ul];
                }
                pw = extract_u4_pair(v0, v1, w_byte_rem);
            }
            float4 w0 = float4(
                as_type<float>((pw.x & 0xFFFFu) << 16),
                as_type<float>(pw.x & 0xFFFF0000u),
                as_type<float>((pw.y & 0xFFFFu) << 16),
                as_type<float>(pw.y & 0xFFFF0000u)
            );
            float4 w1 = float4(
                as_type<float>((pw.z & 0xFFFFu) << 16),
                as_type<float>(pw.z & 0xFFFF0000u),
                as_type<float>((pw.w & 0xFFFFu) << 16),
                as_type<float>(pw.w & 0xFFFF0000u)
            );
            for (uint t = 0u; t < seq_len; ++t) {
                device const float4* x4 = (device const float4*)(x + ulong(t) * ulong(in_dim));
                acc[t] += dot(x4[i * 2u], w0) + dot(x4[i * 2u + 1u], w1);
            }
        }
    }

    threadgroup float sg_sums[4][8];
    for (uint t = 0u; t < seq_len; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) sg_sums[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < seq_len) {
        y[tid * out_dim + row] = (sg_sums[0][tid] + sg_sums[1][tid]) + (sg_sums[2][tid] + sg_sums[3][tid]);
    }
}

// Batched HC Down Q4 Matmul + Activate (`seq_len in 2..=8`, compact high-occupancy loop):
// Grid: (down_dim, 1, 1), TG: (128, 1, 1)
kernel void qwen4_hc_down_act_batch_q4(
    device const float* hyper_norm [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* w_low [[buffer(4)]],
    device float* inject_out [[buffer(5)]],
    constant uint& hc_dim [[buffer(6)]],
    constant uint& lowrank [[buffer(7)]],
    constant uint& hc_count [[buffer(8)]],
    constant uint& use_combine [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    constant uint& w_byte_rem [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid;
    uint down_dim = lowrank + (use_combine ? hc_count : 0u);
    if (row >= down_dim) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint num_groups = hc_dim >> 6;
    uint u4_per_row = num_groups << 1;
    ulong w0 = ulong(row) * ulong(u4_per_row);
    ulong sb0 = ulong(row) * ulong(num_groups);

    float acc[8];
    for (uint t = 0u; t < seq_len; ++t) acc[t] = 0.0f;

    for (uint base = 0u; base < num_groups; base += 128u) {
        uint g = base + tid;
        if (g < num_groups) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;
            uint4 pa, pb;
            load_q4_group64_u4_sg(w_u4, w0 + u4_off, w_byte_rem, (lane == 31u) || (g + 1u >= num_groups), pa, pb);
            float sc = load_bf16_u8(scales_bf16, sb0 + ulong(g));
            float bi = load_bf16_u8(biases_bf16, sb0 + ulong(g));
            for (uint t = 0u; t < seq_len; ++t) {
                device const float4* x4 = (device const float4*)(hyper_norm + ulong(t) * ulong(hc_dim));
                float sum_x = 0.0f;
                float dq = q4_u4_dot32_x4(pa, x4, x_base, sum_x);
                dq += q4_u4_dot32_x4(pb, x4, x_base + 8u, sum_x);
                acc[t] += sc * dq + bi * sum_x;
            }
        }
    }

    threadgroup float sg_sums[4][8];
    for (uint t = 0u; t < seq_len; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) sg_sums[sg][t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < seq_len) {
        float v = ((sg_sums[0][tid] + sg_sums[1][tid]) + (sg_sums[2][tid] + sg_sums[3][tid])) / float(hc_count);
        if (row < lowrank) {
            w_low[tid * lowrank + row] = silu_f32(v);
        } else if (use_combine) {
            inject_out[tid * hc_count + (row - lowrank)] = 2.0f * sigmoid_f32(v);
        }
    }
}

// Batched HC Up Q4 Matmul + Mix Streams (`seq_len in 2..=8`): reads HC Up weights ONCE across all tokens!
// Grid: (ceil(hidden_size / 4), 1, 1), TG: (64, 1, 1)
kernel void qwen4_hc_up_mix_batch_q4(
    device const float* w_low [[buffer(0)]],
    device const float* hyper_norm [[buffer(1)]],
    device const uint4* w_u4 [[buffer(2)]],
    device const uchar* scales_bf16 [[buffer(3)]],
    device const uchar* biases_bf16 [[buffer(4)]],
    device float* mixed_out [[buffer(5)]],
    constant uint& hidden_size [[buffer(6)]],
    constant uint& hc_count [[buffer(7)]],
    constant uint& lowrank [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    constant uint& w_byte_rem [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 4;
    uint c = (lane >> 2) & 3u;
    uint g = lane & 3u;
    uint d = tgid * 4u + sg * 2u + sub_id;
    if (d >= hidden_size) return;

    uint x_base = g << 4;
    uint num_groups = 4u;
    uint u4_per_row = 8u;
    ulong row = ulong(c) * ulong(hidden_size) + ulong(d);
    ulong w_base = row * ulong(u4_per_row);
    ulong sb_idx = row * ulong(num_groups) + ulong(g);

    uint4 pa, pb;
    load_q4_group64_u4_sg(w_u4, w_base + (ulong(g) << 1), w_byte_rem, g == 3u, pa, pb);
    float sc = load_bf16_u8(scales_bf16, sb_idx);
    float bi = load_bf16_u8(biases_bf16, sb_idx);

    for (uint t = 0u; t < seq_len; ++t) {
        device const float4* wl4 = (device const float4*)(w_low + ulong(t) * ulong(lowrank));
        float sum_x = 0.0f;
        float dq = q4_u4_dot32_x4(pa, wl4, x_base, sum_x);
        dq += q4_u4_dot32_x4(pb, wl4, x_base + 8u, sum_x);
        float val = sc * dq + bi * sum_x;
        val += simd_shuffle_xor(val, 2u);
        val += simd_shuffle_xor(val, 1u);

        ulong h_base = ulong(t) * ulong(hc_count * hidden_size) + ulong(d);
        float contrib = (g == 0u) ? (sigmoid_f32(val) * hyper_norm[h_base + ulong(c) * ulong(hidden_size)]) : 0.0f;
        contrib += simd_shuffle_xor(contrib, 8u);
        contrib += simd_shuffle_xor(contrib, 4u);
        if ((lane & 15u) == 0u) {
            mixed_out[ulong(t) * ulong(hidden_size) + ulong(d)] = contrib / float(hc_count);
        }
    }
}

// Safe TG=256 Vectorized float4 DeltaNet State-Only Replay for Sub-ms Speculative Rollback:
// TG=256 (8 SGs x 32 lanes) is ALWAYS <= maxTotalThreadsPerThreadgroup on Apple8 GPU!
// Grid: (num_v_heads=32, 1, 1), TG: (256, 1, 1)
kernel void qwen4_deltanet_state_replay_f32(
    device const float* qkv_conv [[buffer(0)]],
    device const float* a_in [[buffer(1)]],
    device const float* b_in [[buffer(2)]],
    device const uchar* a_log_bf16 [[buffer(3)]],
    device const uchar* dt_bias_bf16 [[buffer(4)]],
    device const float* shadow_state [[buffer(5)]],
    device float* state_out [[buffer(6)]],
    constant uint& num_k_heads [[buffer(7)]],
    constant uint& num_v_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint hv = tgid;
    if (hv >= num_v_heads) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint hk = hv / (num_v_heads / num_k_heads);
    uint key_dim = num_k_heads * head_dim;
    uint value_dim = num_v_heads * head_dim;
    uint conv_dim = key_dim * 2u + value_dim;
    uint dv0 = lane * 4u;
    uint k_start = sg * 16u;

    device const float4* src4 = (device const float4*)(shadow_state + hv * (head_dim * head_dim));
    device float4* dst4 = (device float4*)(state_out + hv * (head_dim * head_dim));
    float4 s_reg[16];
    for (uint i = 0u; i < 16u; ++i) {
        s_reg[i] = src4[(k_start + i) * 32u + lane];
    }

    float a_log_exp = (sg == 0u && lane == 0u) ? exp(load_bf16_u8(a_log_bf16, ulong(hv))) : 0.0f;
    float dt_bias = (sg == 0u && lane == 0u) ? load_bf16_u8(dt_bias_bf16, ulong(hv)) : 0.0f;

    threadgroup float k_sh[128];
    threadgroup float4 sg_buf[8][32];
    threadgroup float scalar_sh[2];

    for (uint t = 0u; t < seq_len; ++t) {
        device const float* row_qkv = qkv_conv + ulong(t) * ulong(conv_dim);
        if (sg == 0u) {
            if (lane == 0u) {
                float g_val = -a_log_exp * softplus_f32(a_in[t * num_v_heads + hv] + dt_bias);
                scalar_sh[0] = exp(g_val);
                scalar_sh[1] = sigmoid_f32(b_in[t * num_v_heads + hv]);
            }
        } else if (sg == 1u) {
            float4 k4 = *(device const float4*)(row_qkv + key_dim + hk * head_dim + dv0);
            float k_sq = simd_sum(dot(k4, k4));
            float k_sc = rsqrt(k_sq + 1e-6f);
            *(threadgroup float4*)(k_sh + dv0) = k4 * k_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = scalar_sh[0];
        float beta = scalar_sh[1];
        float4 kv_part = float4(0.0f);
        for (uint i = 0u; i < 16u; ++i) {
            float4 s4 = s_reg[i] * decay;
            s_reg[i] = s4;
            kv_part += s4 * k_sh[k_start + i];
        }
        sg_buf[sg][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 kv_mem = ((sg_buf[0][lane] + sg_buf[1][lane]) + (sg_buf[2][lane] + sg_buf[3][lane]))
                      + ((sg_buf[4][lane] + sg_buf[5][lane]) + (sg_buf[6][lane] + sg_buf[7][lane]));
        float4 v4 = *(device const float4*)(row_qkv + 2u * key_dim + hv * head_dim + dv0);
        float4 delta = (v4 - kv_mem) * beta;

        for (uint i = 0u; i < 16u; ++i) {
            s_reg[i] = s_reg[i] + delta * k_sh[k_start + i];
        }
        if (t + 1u < seq_len) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0u; i < 16u; ++i) {
        dst4[(k_start + i) * 32u + lane] = s_reg[i];
    }
}

// Batched 2-Pass GPU Argmax (`seq_len in 1..=8`): reduces `[seq_len, vocab]` -> `seq_len * 3` uints!
// Stage 1: Grid: (256, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_argmax_stage1_batch_f32(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint* part_id [[buffer(2)]],
    device uint* part_nan [[buffer(3)]],
    constant uint& vocab_size [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.y;
    device const float* row = logits + ulong(s) * ulong(vocab_size);
    uint gid = tgid.x * 256u + tid;
    uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    uint has_nan = 0u;

    for (uint i = gid; i < vocab_size; i += stride) {
        float v = row[i];
        if (!isfinite(v)) {
            has_nan = 1u;
        } else if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint mask = (best_v == sg_max) ? (1u << lane) : 0u;
    uint win_lane = ctz(simd_or(mask));
    uint sg_id = simd_broadcast(best_i, win_lane);
    uint sg_nan = simd_or(has_nan);

    threadgroup float sh_val[8];
    threadgroup uint sh_id[8];
    threadgroup uint sh_nan[8];
    if (lane == 0u) {
        sh_val[sg] = sg_max;
        sh_id[sg] = sg_id;
        sh_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sh_val[0];
        uint bi = sh_id[0];
        uint bn = sh_nan[0];
        for (uint k = 1u; k < 8u; ++k) {
            bn |= sh_nan[k];
            if (sh_val[k] > bv || (sh_val[k] == bv && sh_id[k] < bi)) {
                bv = sh_val[k];
                bi = sh_id[k];
            }
        }
        uint out_idx = s * 256u + tgid.x;
        part_val[out_idx] = bv;
        part_id[out_idx] = bi;
        part_nan[out_idx] = bn;
    }
}

// Stage 2: Grid: (1, seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_argmax_stage2_batch_f32(
    device const float* part_val [[buffer(0)]],
    device const uint* part_id [[buffer(1)]],
    device const uint* part_nan [[buffer(2)]],
    device uint* out_res [[buffer(3)]], // [seq_len, 4] u32
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.y;
    uint idx = s * 256u + tid;
    float best_v = part_val[idx];
    uint best_i = part_id[idx];
    uint has_nan = part_nan[idx];

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float sg_max = simd_max(best_v);
    uint mask = (best_v == sg_max) ? (1u << lane) : 0u;
    uint win_lane = ctz(simd_or(mask));
    uint sg_id = simd_broadcast(best_i, win_lane);
    uint sg_nan = simd_or(has_nan);

    threadgroup float sh_val[8];
    threadgroup uint sh_id[8];
    threadgroup uint sh_nan[8];
    if (lane == 0u) {
        sh_val[sg] = sg_max;
        sh_id[sg] = sg_id;
        sh_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sh_val[0];
        uint bi = sh_id[0];
        uint bn = sh_nan[0];
        for (uint k = 1u; k < 8u; ++k) {
            bn |= sh_nan[k];
            if (sh_val[k] > bv || (sh_val[k] == bv && sh_id[k] < bi)) {
                bv = sh_val[k];
                bi = sh_id[k];
            }
        }
        out_res[s * 4u + 0u] = bi;
        out_res[s * 4u + 1u] = as_type<uint>(bv);
        out_res[s * 4u + 2u] = bn;
    }
}

// High-bandwidth 128-bit float4 copy inside the active compute encoder (for speculative shadow/input snapshots).
// Grid: (ceil((n / 4) / 256), 1, 1), TG: (256, 1, 1)
kernel void qwen4_copy_f32_vec4(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint& n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n_vec4) {
        dst[gid] = src[gid];
    }
}

// ZERO-BARRIER Single-Pass Dense QSA for Small Batches (`seq_len in 2..=8, head_dim == 256`):
// Grid: (num_heads = 16, seq_len, 1), TG: (32, 1, 1) -> 80 TGs for s=5, ZERO barriers, 128-bit half4!
kernel void qwen4_qsa_attention_dense_small_batch(
    device const float* q_in [[buffer(0)]],
    device const float* gate_in [[buffer(1)]],
    device const half* kv_k_cache [[buffer(2)]],
    device const half* kv_v_cache [[buffer(3)]],
    device float* attn_out [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& num_kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& pos_start [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint s = tgid.y;
    if (h >= num_heads || s >= seq_len) return;

    uint kh = h / (num_heads / num_kv_heads);
    uint d0 = tid * 8u;
    uint q_base = (s * num_heads + h) * head_dim + d0;
    float4 q_lo = *(device const float4*)(q_in + q_base);
    float4 q_hi = *(device const float4*)(q_in + q_base + 4u);
    float scale = rsqrt(float(head_dim));
    uint kv_end = pos_start + s + 1u;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);

    for (uint pos = 0u; pos < kv_end; ++pos) {
        uint k_base = (pos * num_kv_heads + kh) * head_dim + d0;
        half4 k_lo = *(device const half4*)(kv_k_cache + k_base);
        half4 k_hi = *(device const half4*)(kv_k_cache + k_base + 4u);
        float score = simd_sum(dot(q_lo, float4(k_lo)) + dot(q_hi, float4(k_hi))) * scale;
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        float p = exp(score - m_new);
        l_i = l_i * alpha + p;
        half4 v_lo = *(device const half4*)(kv_v_cache + k_base);
        half4 v_hi = *(device const half4*)(kv_v_cache + k_base + 4u);
        acc_lo = acc_lo * alpha + p * float4(v_lo);
        acc_hi = acc_hi * alpha + p * float4(v_hi);
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float4 g_lo = *(device const float4*)(gate_in + q_base);
    float4 g_hi = *(device const float4*)(gate_in + q_base + 4u);
    float4 out_lo = (acc_lo * inv_l) * float4(sigmoid_f32(g_lo.x), sigmoid_f32(g_lo.y), sigmoid_f32(g_lo.z), sigmoid_f32(g_lo.w));
    float4 out_hi = (acc_hi * inv_l) * float4(sigmoid_f32(g_hi.x), sigmoid_f32(g_hi.y), sigmoid_f32(g_hi.z), sigmoid_f32(g_hi.w));
    *(device float4*)(attn_out + q_base) = out_lo;
    *(device float4*)(attn_out + q_base + 4u) = out_hi;
}

// Deduplicated Weight-Sharing Switch-MoE Gate+Up+SiLU for B=2..=8 (`qwen4_moe_build_expert_tiles`):
// Reads EACH UNIQUE expert's Q4 weights ONCE across all tokens routed to it (`count <= 8`)!
// Grid: (ceil(inter_dim / 8), max_tiles, 1), TG: (64, 1, 1)
struct DedupMoeGateUpParams {
    uint in_dim;
    uint inter_dim;
    uint top_k;
    uint gate_rem;
    uint up_rem;
};

kernel void qwen4_switch_moe_dedup_gate_up_silu_q4(
    device const float* x [[buffer(0)]],
    device const uint* sorted_tok [[buffer(1)]],
    device const uint* sorted_slot [[buffer(2)]],
    device const uint4* tile_meta [[buffer(3)]],
    device const uint* num_tiles [[buffer(4)]],
    device const uint4* gate_w [[buffer(5)]],
    device const uchar* gate_s [[buffer(6)]],
    device const uchar* gate_b [[buffer(7)]],
    device const uint4* up_w [[buffer(8)]],
    device const uchar* up_s [[buffer(9)]],
    device const uchar* up_b [[buffer(10)]],
    device float* moe_inter [[buffer(11)]],
    constant DedupMoeGateUpParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint count = min(meta.z, 8u);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = tgid.x * 8u + sg * 4u + sub_id;
    if (row >= p.inter_dim) return;

    uint toks[8];
    uint slots[8];
    for (uint i = 0u; i < count; ++i) {
        toks[i] = sorted_tok[start + i];
        slots[i] = sorted_slot[start + i];
    }

    uint num_groups = p.in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    ulong row_global = ulong(expert) * ulong(p.inter_dim) + ulong(row);
    ulong w_base = row_global * ulong(u4_per_row);
    ulong sb_base = row_global * ulong(num_groups);

    float acc_g[8];
    float acc_u[8];
    for (uint i = 0u; i < count; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 pga, pgb, pua, pub;
        load_q4_group64_u4_sg(gate_w, w_base + u4_off, p.gate_rem, is_last, pga, pgb);
        load_q4_group64_u4_sg(up_w, w_base + u4_off, p.up_rem, is_last, pua, pub);

        ulong sb = sb_base + ulong(g);
        float sg_s = load_bf16_u8(gate_s, sb);
        float sg_b = load_bf16_u8(gate_b, sb);
        float su_s = load_bf16_u8(up_s, sb);
        float su_b = load_bf16_u8(up_b, sb);

        for (uint i = 0u; i < count; ++i) {
            device const float4* x4 = (device const float4*)(x + ulong(toks[i]) * ulong(p.in_dim));
            float sum_x = 0.0f;
            float dqg = 0.0f;
            float dqu = 0.0f;
            q4_u4_dot32_x4_dual(pga, pua, x4, x_base, sum_x, dqg, dqu);
            q4_u4_dot32_x4_dual(pgb, pub, x4, x_base + 8u, sum_x, dqg, dqu);
            acc_g[i] += sg_s * dqg + sg_b * sum_x;
            acc_u[i] += su_s * dqu + su_b * sum_x;
        }
    }

    for (uint i = 0u; i < count; ++i) {
        float vg = acc_g[i];
        vg += simd_shuffle_xor(vg, 4u);
        vg += simd_shuffle_xor(vg, 2u);
        vg += simd_shuffle_xor(vg, 1u);
        float vu = acc_u[i];
        vu += simd_shuffle_xor(vu, 4u);
        vu += simd_shuffle_xor(vu, 2u);
        vu += simd_shuffle_xor(vu, 1u);
        if (sub_lane == 0u) {
            moe_inter[(toks[i] * p.top_k + slots[i]) * p.inter_dim + row] = silu_f32(vg) * vu;
        }
    }
}

// Deduplicated Weight-Sharing Switch-MoE Down Projection for B=2..=8:
// Reads EACH UNIQUE expert's down weights ONCE across all tokens routed to it (`count <= 8`),
// writes FP32 weighted partials into `moe_down_partials [(tok * top_k + slot), out_dim]` (zero atomics!).
// Grid: (ceil(out_dim / 16), max_tiles, 1), TG: (64, 1, 1)
struct DedupMoeDownParams {
    uint inter_dim;
    uint out_dim;
    uint top_k;
    uint down_rem;
};

kernel void qwen4_switch_moe_dedup_down_q4(
    device const float* moe_inter [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device const uint* sorted_tok [[buffer(2)]],
    device const uint* sorted_slot [[buffer(3)]],
    device const uint4* tile_meta [[buffer(4)]],
    device const uint* num_tiles [[buffer(5)]],
    device const uint4* down_w [[buffer(6)]],
    device const uchar* down_s [[buffer(7)]],
    device const uchar* down_b [[buffer(8)]],
    device float* moe_down_partials [[buffer(9)]],
    constant DedupMoeDownParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= num_tiles[0]) return;

    uint4 meta = tile_meta[tile_idx];
    uint expert = meta.x;
    uint start = meta.y;
    uint count = min(meta.z, 8u);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row0 = (tgid.x * 8u + sg * 4u + sub_id) * 2u;
    if (row0 >= p.out_dim) return;
    bool h1 = (row0 + 1u) < p.out_dim;

    uint flat_idx[8];
    float rws[8];
    for (uint i = 0u; i < count; ++i) {
        uint fi = sorted_tok[start + i] * p.top_k + sorted_slot[start + i];
        flat_idx[i] = fi;
        rws[i] = topk_weights[fi];
    }

    uint num_groups = p.inter_dim >> 6;
    uint u4_per_row = num_groups << 1;
    ulong rg0 = ulong(expert) * ulong(p.out_dim) + ulong(row0);
    ulong w0 = rg0 * ulong(u4_per_row);
    ulong w1 = w0 + ulong(u4_per_row);
    ulong sb0 = rg0 * ulong(num_groups);
    ulong sb1 = sb0 + ulong(num_groups);

    float acc0[8];
    float acc1[8];
    for (uint i = 0u; i < count; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 p0a, p0b, p1a, p1b;
        load_q4_group64_u4_sg(down_w, w0 + u4_off, p.down_rem, is_last, p0a, p0b);
        if (h1) load_q4_group64_u4_sg(down_w, w1 + u4_off, p.down_rem, is_last, p1a, p1b);

        float sc0 = load_bf16_u8(down_s, sb0 + ulong(g));
        float bi0 = load_bf16_u8(down_b, sb0 + ulong(g));
        float sc1 = h1 ? load_bf16_u8(down_s, sb1 + ulong(g)) : 0.0f;
        float bi1 = h1 ? load_bf16_u8(down_b, sb1 + ulong(g)) : 0.0f;

        for (uint i = 0u; i < count; ++i) {
            device const float4* x4 = (device const float4*)(moe_inter + ulong(flat_idx[i]) * ulong(p.inter_dim));
            float sum_x = 0.0f;
            float dq0 = 0.0f;
            float dq1 = 0.0f;
            if (h1) {
                q4_u4_dot32_x4_dual(p0a, p1a, x4, x_base, sum_x, dq0, dq1);
                q4_u4_dot32_x4_dual(p0b, p1b, x4, x_base + 8u, sum_x, dq0, dq1);
                acc0[i] += sc0 * dq0 + bi0 * sum_x;
                acc1[i] += sc1 * dq1 + bi1 * sum_x;
            } else {
                dq0 = q4_u4_dot32_x4(p0a, x4, x_base, sum_x);
                dq0 += q4_u4_dot32_x4(p0b, x4, x_base + 8u, sum_x);
                acc0[i] += sc0 * dq0 + bi0 * sum_x;
            }
        }
    }

    for (uint i = 0u; i < count; ++i) {
        float v0 = acc0[i];
        v0 += simd_shuffle_xor(v0, 4u);
        v0 += simd_shuffle_xor(v0, 2u);
        v0 += simd_shuffle_xor(v0, 1u);
        float v1 = acc1[i];
        if (h1) {
            v1 += simd_shuffle_xor(v1, 4u);
            v1 += simd_shuffle_xor(v1, 2u);
            v1 += simd_shuffle_xor(v1, 1u);
        }
        if (sub_lane == 0u) {
            ulong dst = ulong(flat_idx[i]) * ulong(p.out_dim) + ulong(row0);
            moe_down_partials[dst] = rws[i] * v0;
            if (h1) moe_down_partials[dst + 1ul] = rws[i] * v1;
        }
    }
}

// Batched Shared Expert Gate + Up + SiLU + Scalar Gate for B=2..=8 (reads shared weights ONCE!)
// Grid: (ceil(inter_dim / 8) + 1, 1, 1), TG: (64, 1, 1)
kernel void qwen4_shared_gate_up_silu_batch_q4(
    device const float* x [[buffer(0)]],
    device const uint4* gate_w [[buffer(1)]],
    device const uchar* gate_s [[buffer(2)]],
    device const uchar* gate_b [[buffer(3)]],
    device const uint4* up_w [[buffer(4)]],
    device const uchar* up_s [[buffer(5)]],
    device const uchar* up_b [[buffer(6)]],
    device const uint4* sgate_w [[buffer(7)]],
    device const uchar* sgate_s [[buffer(8)]],
    device const uchar* sgate_b [[buffer(9)]],
    device float* shared_inter [[buffer(10)]],
    device float* shared_gate_sig [[buffer(11)]],
    constant uint& in_dim [[buffer(12)]],
    constant uint& inter_dim [[buffer(13)]],
    constant uint& seq_len [[buffer(14)]],
    constant uint& gate_rem [[buffer(15)]],
    constant uint& up_rem [[buffer(16)]],
    constant uint& sgate_rem [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint num_groups = in_dim >> 6;
    uint u4_per_row = num_groups << 1;
    uint gx_inter = (inter_dim + 7u) >> 3;

    if (tgid == gx_inter) {
        if (sg != 0u) return;
        float acc[8];
        for (uint t = 0u; t < seq_len; ++t) acc[t] = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            uint x_base = g << 4;
            ulong u4_off = ulong(g) << 1;
            uint4 pa, pb;
            load_q4_group64_u4_sg(sgate_w, u4_off, sgate_rem, (lane == 31u) || (g + 1u >= num_groups), pa, pb);
            float sc = load_bf16_u8(sgate_s, ulong(g));
            float bi = load_bf16_u8(sgate_b, ulong(g));
            for (uint t = 0u; t < seq_len; ++t) {
                device const float4* x4 = (device const float4*)(x + ulong(t) * ulong(in_dim));
                float sum_x = 0.0f;
                float dq = q4_u4_dot32_x4(pa, x4, x_base, sum_x);
                dq += q4_u4_dot32_x4(pb, x4, x_base + 8u, sum_x);
                acc[t] += sc * dq + bi * sum_x;
            }
        }
        for (uint t = 0u; t < seq_len; ++t) {
            float v = simd_sum(acc[t]);
            if (lane == 0u) shared_gate_sig[t] = sigmoid_f32(v);
        }
        return;
    }

    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint row = tgid * 8u + sg * 4u + sub_id;
    if (row >= inter_dim) return;

    ulong w_base = ulong(row) * ulong(u4_per_row);
    ulong sb_base = ulong(row) * ulong(num_groups);
    float acc_g[8];
    float acc_u[8];
    for (uint t = 0u; t < seq_len; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    for (uint g = sub_lane; g < num_groups; g += 8u) {
        uint x_base = g << 4;
        ulong u4_off = ulong(g) << 1;
        bool is_last = (sub_lane == 7u) || (g + 1u >= num_groups);

        uint4 pga, pgb, pua, pub;
        load_q4_group64_u4_sg(gate_w, w_base + u4_off, gate_rem, is_last, pga, pgb);
        load_q4_group64_u4_sg(up_w, w_base + u4_off, up_rem, is_last, pua, pub);

        ulong sb = sb_base + ulong(g);
        float sg_s = load_bf16_u8(gate_s, sb);
        float sg_b = load_bf16_u8(gate_b, sb);
        float su_s = load_bf16_u8(up_s, sb);
        float su_b = load_bf16_u8(up_b, sb);

        for (uint t = 0u; t < seq_len; ++t) {
            device const float4* x4 = (device const float4*)(x + ulong(t) * ulong(in_dim));
            float sum_x = 0.0f;
            float dqg = 0.0f;
            float dqu = 0.0f;
            q4_u4_dot32_x4_dual(pga, pua, x4, x_base, sum_x, dqg, dqu);
            q4_u4_dot32_x4_dual(pgb, pub, x4, x_base + 8u, sum_x, dqg, dqu);
            acc_g[t] += sg_s * dqg + sg_b * sum_x;
            acc_u[t] += su_s * dqu + su_b * sum_x;
        }
    }

    for (uint t = 0u; t < seq_len; ++t) {
        float vg = acc_g[t];
        vg += simd_shuffle_xor(vg, 4u);
        vg += simd_shuffle_xor(vg, 2u);
        vg += simd_shuffle_xor(vg, 1u);
        float vu = acc_u[t];
        vu += simd_shuffle_xor(vu, 4u);
        vu += simd_shuffle_xor(vu, 2u);
        vu += simd_shuffle_xor(vu, 1u);
        if (sub_lane == 0u) {
            shared_inter[ulong(t) * ulong(inter_dim) + ulong(row)] = silu_f32(vg) * vu;
        }
    }
}

// FP32 deterministic reduction of `moe_down_partials [S, top_k, D]` + sigmoid-gated `shared_out [S, D]` -> `branch_out [S, D]`!
// Grid: (ceil((D / 4) / 256), seq_len, 1), TG: (256, 1, 1)
kernel void qwen4_moe_reduce_partials_f32_and_shared(
    device const float4* moe_down_partials [[buffer(0)]],
    device const float4* shared_out [[buffer(1)]],
    device const float* shared_gate_sig [[buffer(2)]],
    device float4* branch_out [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant uint& top_k [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v_dim = hidden_size >> 2;
    uint vi = gid.x;
    uint s = gid.y;
    if (vi >= v_dim || s >= seq_len) return;

    float4 acc = shared_out[ulong(s) * ulong(v_dim) + ulong(vi)] * shared_gate_sig[s];
    for (uint k = 0u; k < top_k; ++k) {
        acc += moe_down_partials[ulong(s * top_k + k) * ulong(v_dim) + ulong(vi)];
    }
    branch_out[ulong(s) * ulong(v_dim) + ulong(vi)] = acc;
}

// MTP Fusion Broadcast Add: `hyper[s, c, d] += emb[s, d]` for `c in 0..hc_count` (vectorized float4!)
// Grid: (ceil((hidden_size / 4) / 256), hc_count, seq_len), TG: (256, 1, 1)
kernel void qwen4_mtp_add_embed_broadcast_f32(
    device float4* hyper [[buffer(0)]],
    device const float4* emb [[buffer(1)]],
    constant uint& hidden_size [[buffer(2)]],
    constant uint& hc_count [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint v_dim = hidden_size >> 2;
    uint vi = gid.x;
    uint c = gid.y;
    uint s = gid.z;
    if (vi >= v_dim || c >= hc_count || s >= seq_len) return;
    ulong h_idx = (ulong(s) * ulong(hc_count) + ulong(c)) * ulong(v_dim) + ulong(vi);
    ulong e_idx = ulong(s) * ulong(v_dim) + ulong(vi);
    hyper[h_idx] += emb[e_idx];
}

// Cross-token chaining embedding kernel: reads winning token ID directly from GPU UMA `argmax_out[0]`
// with ZERO CPU round-trip! (P0-3)
kernel void qwen4_embed_mlx_affine_hc_from_gpu_tok(
    device const uint* gpu_tok_buf [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* scales_bf16 [[buffer(2)]],
    device const uchar* biases_bf16 [[buffer(3)]],
    device float* out_hyper [[buffer(4)]],
    constant uint& hidden_size [[buffer(5)]],
    constant uint& hc_count [[buffer(6)]],
    constant uint& bits [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& vocab_size [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= hidden_size) return;
    uint tok = gpu_tok_buf[0];
    if (tok >= vocab_size) tok = 0u;
    uint vals_per_u32 = 32u / bits;
    uint words_per_row = hidden_size / vals_per_u32;
    uint groups_per_row = hidden_size / group_size;
    uint word_idx = gid / vals_per_u32;
    uint lane = gid % vals_per_u32;
    uint mask = (1u << bits) - 1u;
    uint packed = load_u32_u8(w_packed, ulong(tok) * ulong(words_per_row) + ulong(word_idx));
    float q = float((packed >> (lane * bits)) & mask);
    uint g = gid / group_size;
    ulong sb_idx = ulong(tok) * ulong(groups_per_row) + ulong(g);
    float val = q * load_bf16_u8(scales_bf16, sb_idx) + load_bf16_u8(biases_bf16, sb_idx);
    for (uint c = 0u; c < hc_count; ++c) {
        out_hyper[ulong(c) * ulong(hidden_size) + ulong(gid)] = val;
    }
}

// GPU Temperature / Top-K / Thresholded Softmax Sampler for Qwen4 (P0-3 #3 & P2-1):
// Pass 1: 256 TGs find chunk max, exp-sum (over shifted logits), and NaN flag.
kernel void qwen4_sample_logits_pass1_f32(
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
                if (scaled > -24.0f) {
                    local_sum += exp(scaled);
                }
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

// Pass 2: single TG computes exact global CDF bucket + deterministic Gumbel/CDF sample in 16 bytes!
// Writes `[token_id, f32_bits(prob), has_nan, 0]` to `out_u32[0..4]`.
kernel void qwen4_sample_logits_pass2_f32(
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

    float rescaled_chunk = 0.0f;
    if (isfinite(global_max) && isfinite(part_max[tid])) {
        float diff = (part_max[tid] - global_max) * inv_temp;
        if (diff > -24.0f) {
            rescaled_chunk = part_sum[tid] * exp(diff);
        }
    }
    sm_m[tid] = rescaled_chunk;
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
            if (acc + sm_m[c] >= target) {
                chosen_tg = c;
                tg_start = acc;
                break;
            }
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
                win = idx;
                win_w = w;
                c_acc += w;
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
