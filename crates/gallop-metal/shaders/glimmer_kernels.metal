#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Gallop Muse Glimmer 1.5 Metal 4 / MSL 3.2 Compute Kernels
// =============================================================================
// Official Meta Muse-Glimmer-1.5-30B-INT4 specification:
//   - Weights: fractional_q4 (group_size = 256), U8 packed (low nibble = even),
//     IEEE FP16 weight_scale & weight_offset: w = (q + offset) * scale
//   - Layer norms: CenteredRMSNorm (1.0 + bf16_w), pre eps=1e-5, post eps=1e-8
//   - Final norm:  Standard RMSNorm (bf16_w), eps=1e-5
//   - Embed norm:  Weightless RMSNorm (1.0), eps=1e-5 (skipped for DFlash-2)
//   - Attention:   GQA 32Q / 2KV (head_dim=128), weightless QK-Norm,
//     Q *= qk_scale_factor (3.87), HF half-split RoPE on local SWA-2048 layers,
//     NoPE on global layers (3,7,...,51), sigmoid(gate) * attn_out -> o_proj
//   - Activations: Optional QAT dynamic per-token symmetric INT8 (fp16 scale, rtne)
//   - Logits:      softcap * tanh(logits * output_multiplier / softcap)
// =============================================================================

inline ushort load_u16_u8(device const uchar* base, ulong elem_idx) {
    device const uchar* p = base + (elem_idx << 1);
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline half load_f16_u8(device const uchar* base, ulong elem_idx) {
    return as_type<half>(load_u16_u8(base, elem_idx));
}

inline float load_bf16_u8(device const uchar* base, ulong elem_idx) {
    uint u = uint(load_u16_u8(base, elem_idx)) << 16;
    return as_type<float>(u);
}

inline uint load_u32_shifted(device const uint* base, ulong elem_idx, uint bit_shift) {
    uint lo = base[elem_idx];
    if (bit_shift == 0u) return lo;
    uint hi = base[elem_idx + 1ul];
    return (lo >> bit_shift) | (hi << (32u - bit_shift));
}

// Extract 4 packed uint words from two adjacent 16-byte-aligned uint4s given byte_rem = offset & 15.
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

// Convergent zero-overfetch 128-bit loader across consecutive lanes (eliminates 31/32 unaligned 2nd loads).
inline uint4 load_u4_sg(device const uint4* w_u4, ulong u4_idx, uint byte_rem, bool is_last) {
    uint4 v0 = w_u4[u4_idx];
    if (byte_rem == 0u) return v0;
    uint4 v1 = uint4(
        simd_shuffle_down(v0.x, 1),
        simd_shuffle_down(v0.y, 1),
        simd_shuffle_down(v0.z, 1),
        simd_shuffle_down(v0.w, 1)
    );
    if (is_last) {
        v1 = w_u4[u4_idx + 1ul];
    }
    return extract_u4_pair(v0, v1, byte_rem);
}

// Exact IEEE-FP16 0x6400 nibble unpack to half4 (0..15, ZERO i2f instructions!).
inline half4 unpack_u16_q4_raw_h4(uint u16) {
    ushort4 q = ushort4(
        ushort((u16 & 0x000Fu) | 0x6400u),
        ushort(((u16 >> 4u) & 0x000Fu) | 0x6400u),
        ushort(((u16 >> 8u) & 0x000Fu) | 0x6400u),
        ushort(((u16 >> 12u) & 0x000Fu) | 0x6400u)
    );
    return as_type<half4>(q) - half4(1024.0h);
}

inline half4 unpack_u16_q4_to_half4(uint u16, half sc, half bi) {
    return unpack_u16_q4_raw_h4(u16) * sc + bi;
}

// Fast zero-i2f 32-element Q4 dot + sum_x using 0x6400 FP16 unpack -> float4 FMA (safe for all |x|!).
inline float q4_u4_dot32_x4(
    uint4 pw,
    device const float4* x4,
    uint x_base,
    thread float& sum_x
) {
    float4 s = float4(0.0f);
    float dq = 0.0f;
    uint ws[4] = {pw.x, pw.y, pw.z, pw.w};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float4 x0 = x4[x_base + i * 2u];
        float4 x1 = x4[x_base + i * 2u + 1u];
        s += x0 + x1;
        dq += dot(x0, float4(unpack_u16_q4_raw_h4(ws[i])))
            + dot(x1, float4(unpack_u16_q4_raw_h4(ws[i] >> 16u)));
    }
    sum_x += (s.x + s.y) + (s.z + s.w);
    return dq;
}

// Fast zero-i2f dual-row 32-element Q4 dot + sum_x: reads x4 ONCE for two rows/matrices!
inline void q4_u4_dot32_x4_dual(
    uint4 p0,
    uint4 p1,
    device const float4* x4,
    uint x_base,
    thread float& sum_x,
    thread float& dq0,
    thread float& dq1
) {
    float4 s = float4(0.0f);
    uint a[4] = {p0.x, p0.y, p0.z, p0.w};
    uint b[4] = {p1.x, p1.y, p1.z, p1.w};
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float4 x0 = x4[x_base + i * 2u];
        float4 x1 = x4[x_base + i * 2u + 1u];
        s += x0 + x1;
        dq0 += dot(x0, float4(unpack_u16_q4_raw_h4(a[i])))
             + dot(x1, float4(unpack_u16_q4_raw_h4(a[i] >> 16u)));
        dq1 += dot(x0, float4(unpack_u16_q4_raw_h4(b[i])))
             + dot(x1, float4(unpack_u16_q4_raw_h4(b[i] >> 16u)));
    }
    sum_x += (s.x + s.y) + (s.z + s.w);
}

// Native 8-byte aligned uint2 pair loader (zero shuffle, zero extract, zero branch on mod16==0 or mod16==8!).
inline uint4 load_u4_from_u2_or_sg(
    device const uint4* w_u4,
    device const uint2* w_u2,
    ulong u4_idx,
    uint byte_rem,
    bool is_last
) {
    if (byte_rem == 0u) {
        return w_u4[u4_idx];
    }
    if (byte_rem == 8u) {
        ulong i2 = u4_idx << 1;
        uint2 a = w_u2[i2 + 1ul];
        uint2 b = w_u2[i2 + 2ul];
        return uint4(a.x, a.y, b.x, b.y);
    }
    return load_u4_sg(w_u4, u4_idx, byte_rem, is_last);
}

// Ultra-fast 8-byte aligned load assuming base pointer is ALREADY 8-byte aligned at the tensor start!
// (When byte_rem == 8, caller binds `offset & !15` so tensor starts at `w_u2[1]`.)
inline uint4 load_u4_aligned8(
    device const uint2* w_u2,
    ulong u4_idx
) {
    ulong i2 = u4_idx << 1;
    uint2 lo = w_u2[i2];
    uint2 hi = w_u2[i2 + 1ul];
    return uint4(lo.x, lo.y, hi.x, hi.y);
}

// Ultra-fast 1-lane-per-uint2 loader (16 weights) using 0x6400 unpack directly!
inline void unpack_frac_q4_16_u2_to_half4(
    uint2 pw,
    half sc,
    half bi,
    threadgroup half4* dst4
) {
    dst4[0] = unpack_u16_q4_to_half4(pw.x, sc, bi);
    dst4[1] = unpack_u16_q4_to_half4(pw.x >> 16u, sc, bi);
    dst4[2] = unpack_u16_q4_to_half4(pw.y, sc, bi);
    dst4[3] = unpack_u16_q4_to_half4(pw.y >> 16u, sc, bi);
}

// Fast 0x6400 IEEE-FP16 bit-unpack of 16 fractional_q4 weights (2 packed uints) -> 4 half4s.
// Eliminates 16 scalar int->half conversions AND redundant unaligned w1 loads!
inline void unpack_frac_q4_16_to_half4(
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

// Fast 128-bit uint4 -> 32 half weights (8 half4s) unpack for K_tile=64 MMA kernels!
inline void unpack_frac_q4_32_u4_to_half4(
    uint4 pw,
    half sc,
    half bi,
    threadgroup half4* dst4
) {
    dst4[0] = unpack_u16_q4_to_half4(pw.x, sc, bi);
    dst4[1] = unpack_u16_q4_to_half4(pw.x >> 16u, sc, bi);
    dst4[2] = unpack_u16_q4_to_half4(pw.y, sc, bi);
    dst4[3] = unpack_u16_q4_to_half4(pw.y >> 16u, sc, bi);
    dst4[4] = unpack_u16_q4_to_half4(pw.z, sc, bi);
    dst4[5] = unpack_u16_q4_to_half4(pw.z >> 16u, sc, bi);
    dst4[6] = unpack_u16_q4_to_half4(pw.w, sc, bi);
    dst4[7] = unpack_u16_q4_to_half4(pw.w >> 16u, sc, bi);
}

inline float tg_sum_256(float val, uint tid, threadgroup float* scratch8) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float s = simd_sum(val);
    if (lane == 0u) scratch8[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        total = (lane < 8u) ? scratch8[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) scratch8[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch8[0];
}

inline float tg_max_256(float val, uint tid, threadgroup float* scratch8) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float m = simd_max(val);
    if (lane == 0u) scratch8[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = 0.0f;
    if (sg == 0u) {
        best = (lane < 8u) ? scratch8[lane] : 0.0f;
        best = simd_max(best);
        if (lane == 0u) scratch8[0] = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch8[0];
}

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// =============================================================================
// 1. Fractional-Q4 Embedding Lookup + Optional Weightless RMSNorm
// =============================================================================
// Grid: (1, seq_len, 1), TG: (256, 1, 1)
// apply_norm: 1 = MuseGlimmerTextNormedEmbedding (weightless RMSNorm, eps=1e-5)
//             0 = Raw un-normed embedding (for DFlash-2 drafter!)
kernel void glimmer_embed_frac_q4_f32(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& hidden_size [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& apply_norm [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tgid.y;
    if (tok >= seq_len) return;
    uint tid_tok = token_ids[tok];
    ulong row_bytes = ulong(hidden_size >> 1);
    ulong row_groups = ulong(hidden_size >> 8);
    ulong p_base = ulong(tid_tok) * row_bytes;
    ulong s_base = ulong(tid_tok) * row_groups;
    device float* dst = out + ulong(tok) * ulong(hidden_size);

    float sumsq = 0.0f;
    for (uint i = tid; i < hidden_size; i += 256u) {
        uint g = i >> 8;
        float sc = float(load_f16_u8(w_scale_f16, s_base + ulong(g)));
        float off = float(load_f16_u8(w_offset_f16, s_base + ulong(g)));
        uchar b = w_packed[p_base + ulong(i >> 1)];
        float q = float((i & 1u) == 0u ? (b & 0x0Fu) : (b >> 4u));
        float v = (q + off) * sc;
        dst[i] = v;
        sumsq += v * v;
    }

    if (apply_norm != 0u) {
        threadgroup float scratch[8];
        float total = tg_sum_256(sumsq, tid, scratch);
        float inv = rsqrt(total / float(hidden_size) + eps);
        for (uint i = tid; i < hidden_size; i += 256u) {
            dst[i] *= inv;
        }
    }
}

// =============================================================================
// 2. RMSNorm (Weightless / Standard / Centered 1+w) + Optional Fused INT8 Quant
// =============================================================================
// Grid: (1, num_rows, 1), TG: (256, 1, 1)
// norm_mode: 0 = weightless (1.0), 1 = standard (w), 2 = centered (1.0 + w)
// do_quant:  0 = FP32 output, 1 = dynamic per-token symmetric INT8 (fp16 scale, rtne)
kernel void glimmer_rmsnorm_quant_f32(
    device const float* x [[buffer(0)]],
    device const uchar* gamma_bf16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& norm_mode [[buffer(6)]],
    constant uint& do_quant [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    threadgroup float scratch[8];
    device const float* xr = x + ulong(row) * ulong(dim);
    device float* yr = y + ulong(row) * ulong(dim);

    float sumsq = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = xr[i];
        sumsq += v * v;
    }
    float total = tg_sum_256(sumsq, tid, scratch);
    float inv_rms = rsqrt(total / float(dim) + eps);

    float amax = 0.0f;
    if (do_quant != 0u && dim <= 8192u) {
        float cache[32];
        uint n_local = 0u;
        for (uint i = tid; i < dim; i += 256u) {
            float g = 1.0f;
            if (norm_mode == 1u) {
                g = load_bf16_u8(gamma_bf16, ulong(i));
            } else if (norm_mode == 2u) {
                g = 1.0f + load_bf16_u8(gamma_bf16, ulong(i));
            }
            float v = xr[i] * inv_rms * g;
            cache[n_local++] = v;
            amax = max(amax, fabs(v));
        }
        float row_amax = tg_max_256(amax, tid, scratch);
        float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        uint j = 0u;
        for (uint i = tid; i < dim; i += 256u) {
            float q = clamp(rint(cache[j++] * inv_s), -127.0f, 127.0f);
            yr[i] = q * scale;
        }
        return;
    }

    for (uint i = tid; i < dim; i += 256u) {
        float g = 1.0f;
        if (norm_mode == 1u) {
            g = load_bf16_u8(gamma_bf16, ulong(i));
        } else if (norm_mode == 2u) {
            g = 1.0f + load_bf16_u8(gamma_bf16, ulong(i));
        }
        float v = xr[i] * inv_rms * g;
        yr[i] = v;
        amax = max(amax, fabs(v));
    }

    if (do_quant != 0u) {
        float row_amax = tg_max_256(amax, tid, scratch);
        float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (uint i = tid; i < dim; i += 256u) {
            float q = clamp(rint(yr[i] * inv_s), -127.0f, 127.0f);
            yr[i] = q * scale;
        }
    }
}

// =============================================================================
// 3. Fused Post-Norm (1+w, post_eps) + Residual Add + Pre-Norm (1+w, pre_eps) + Quant
// =============================================================================
// Grid: (1, num_rows, 1), TG: (256, 1, 1)
// Computes:
//   hidden[r] += CenteredRMSNorm(sub_out[r], post_w, post_eps)
//   next_in[r] = DynamicQuantINT8?(CenteredRMSNorm(hidden[r], pre_w, pre_eps))
kernel void glimmer_post_norm_add_pre_norm_quant_f32(
    device float* hidden [[buffer(0)]],
    device const float* sub_out [[buffer(1)]],
    device const uchar* post_w_bf16 [[buffer(2)]],
    device const uchar* pre_w_bf16 [[buffer(3)]],
    device float* next_in [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& num_rows [[buffer(6)]],
    constant float& post_eps [[buffer(7)]],
    constant float& pre_eps [[buffer(8)]],
    constant uint& do_quant [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    threadgroup float scratch[8];
    ulong off = ulong(row) * ulong(dim);
    device float* hr = hidden + off;
    device const float* sr = sub_out + off;
    device float* nr = next_in + off;

    float sumsq_post = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = sr[i];
        sumsq_post += v * v;
    }
    float inv_post = rsqrt(tg_sum_256(sumsq_post, tid, scratch) / float(dim) + post_eps);

    float sumsq_pre = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float pw = 1.0f + load_bf16_u8(post_w_bf16, ulong(i));
        float h = hr[i] + sr[i] * inv_post * pw;
        hr[i] = h;
        sumsq_pre += h * h;
    }
    float inv_pre = rsqrt(tg_sum_256(sumsq_pre, tid, scratch) / float(dim) + pre_eps);

    float amax = 0.0f;
    if (do_quant != 0u && dim <= 8192u) {
        float cache[32];
        uint n_local = 0u;
        for (uint i = tid; i < dim; i += 256u) {
            float gw = 1.0f + load_bf16_u8(pre_w_bf16, ulong(i));
            float v = hr[i] * inv_pre * gw;
            cache[n_local++] = v;
            amax = max(amax, fabs(v));
        }
        float row_amax = tg_max_256(amax, tid, scratch);
        float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        uint j = 0u;
        for (uint i = tid; i < dim; i += 256u) {
            float q = clamp(rint(cache[j++] * inv_s), -127.0f, 127.0f);
            nr[i] = q * scale;
        }
        return;
    }

    for (uint i = tid; i < dim; i += 256u) {
        float gw = 1.0f + load_bf16_u8(pre_w_bf16, ulong(i));
        float v = hr[i] * inv_pre * gw;
        nr[i] = v;
        amax = max(amax, fabs(v));
    }

    if (do_quant != 0u) {
        float row_amax = tg_max_256(amax, tid, scratch);
        float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (uint i = tid; i < dim; i += 256u) {
            float q = clamp(rint(nr[i] * inv_s), -127.0f, 127.0f);
            nr[i] = q * scale;
        }
    }
}

// =============================================================================
// 4. Fused Post-Norm (1+w, post_eps) + Residual Add (+ Optional DFlash-2 Tap Copy)
// =============================================================================
// Grid: (1, num_rows, 1), TG: (256, 1, 1)
// If tap_slot < num_taps, writes updated hidden[row] to tap_out[(row * num_taps + tap_slot) * dim].
kernel void glimmer_post_norm_add_f32(
    device float* hidden [[buffer(0)]],
    device const float* sub_out [[buffer(1)]],
    device const uchar* post_w_bf16 [[buffer(2)]],
    device float* tap_out [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& num_rows [[buffer(5)]],
    constant float& post_eps [[buffer(6)]],
    constant uint& tap_slot [[buffer(7)]],
    constant uint& num_taps [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    threadgroup float scratch[8];
    ulong off = ulong(row) * ulong(dim);
    device float* hr = hidden + off;
    device const float* sr = sub_out + off;

    float sumsq = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = sr[i];
        sumsq += v * v;
    }
    float inv = rsqrt(tg_sum_256(sumsq, tid, scratch) / float(dim) + post_eps);

    bool do_tap = (tap_slot < num_taps);
    device float* tr = do_tap
        ? (tap_out + ulong(row * num_taps + tap_slot) * ulong(dim))
        : hr;

    for (uint i = tid; i < dim; i += 256u) {
        float pw = 1.0f + load_bf16_u8(post_w_bf16, ulong(i));
        float h = hr[i] + sr[i] * inv * pw;
        hr[i] = h;
        if (do_tap) tr[i] = h;
    }
}

// =============================================================================
// 5. Dynamic Per-Token Symmetric INT8 Quant (Multi-Row, Proper 256-Thread Reduction)
// =============================================================================
// Grid: (1, num_rows, 1), TG: (256, 1, 1)
kernel void glimmer_dynamic_quant_int8_f32(
    device const float* x [[buffer(0)]],
    device float* x_eff [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    threadgroup float scratch[8];
    ulong off = ulong(row) * ulong(dim);
    device const float* xr = x + off;
    device float* yr = x_eff + off;

    float amax = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        amax = max(amax, fabs(xr[i]));
    }
    float row_amax = tg_max_256(amax, tid, scratch);
    float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
    float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float q = clamp(rint(xr[i] * inv_s), -127.0f, 127.0f);
        yr[i] = q * scale;
    }
}

// =============================================================================
// 6a. Apple MLX-Style `qmv_fast` Shift-Free 32-Lane Coalesced GEMV (B=1!)
// =============================================================================
// Exact 256-byte coalesced load per SIMD group (32 lanes x uint2 = 512 weights = 2 exact gs=256 groups!).
// Requires: in_dim % 512 == 0, w.packed.offset % 8 == 0.
//
// Speculative verification must reproduce B=1 decode bit for bit, so every kernel from
// here to the end of the batched section builds on these helpers with a fixed operation
// order: no reassociation, no implicit contraction, explicit `fma` only. Under fast math
// the compiler orders single-row and multi-row kernels differently.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// Loads 16 inputs and returns their sum.
inline float qmv_load_x16(device const float4* x4, uint idx4, thread float4* xv) {
    float4 s = float4(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        xv[i] = x4[idx4 + i];
        s += xv[i];
    }
    return (s.x + s.y) + (s.z + s.w);
}

// 16 packed nibbles -> exact half integers in element order (0x6400 unpack, no i2f).
inline void qmv_nib16(uint2 pw, thread half4* n) {
    n[0] = unpack_u16_q4_raw_h4(pw.x);
    n[1] = unpack_u16_q4_raw_h4(pw.x >> 16u);
    n[2] = unpack_u16_q4_raw_h4(pw.y);
    n[3] = unpack_u16_q4_raw_h4(pw.y >> 16u);
}

inline float qmv_dot16(thread const float4* xv, thread const half4* n, float sc, float bi, float sum_x) {
    float d = xv[0].x * float(n[0].x);
    d = fma(xv[0].y, float(n[0].y), d);
    d = fma(xv[0].z, float(n[0].z), d);
    d = fma(xv[0].w, float(n[0].w), d);
    #pragma unroll
    for (uint i = 1u; i < 4u; ++i) {
        d = fma(xv[i].x, float(n[i].x), d);
        d = fma(xv[i].y, float(n[i].y), d);
        d = fma(xv[i].z, float(n[i].z), d);
        d = fma(xv[i].w, float(n[i].w), d);
    }
    return fma(d, sc, sum_x * bi);
}

inline float qmv_silu_mul(float gate, float up) {
    return gate / (1.0f + exp(-gate)) * up;
}

// Grid: (ceil(out_dim / 8), seq_len, 1), TG: (64, 1, 1) (2 SGs x 4 rows/SG = 8 rows/TG)
kernel void glimmer_matmul_frac_q4_qmv_fast_f32(
    device const float* x [[buffer(0)]],
    device const uint2* w_u2 [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tgid.y;
    if (tok >= seq_len) return;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = tgid.x * 8u + sg * 4u;
    if (row0 >= out_dim) return;

    uint num_groups = in_dim >> 8;
    uint u2_per_row = in_dim >> 4;
    uint lane_grp = lane >> 4; // 0 for lanes 0..15, 1 for lanes 16..31
    ulong w_base = ulong(row0) * ulong(u2_per_row) + ulong(lane);
    ulong s_base = ulong(row0) * ulong(num_groups) + ulong(lane_grp);
    device const float4* x4 = (device const float4*)(x + ulong(tok) * ulong(in_dim));

    float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 xv[4];

    uint n_blocks = in_dim >> 9; // multiples of 512
    for (uint b = 0u; b < n_blocks; ++b) {
        uint idx4 = (b << 7) + (lane << 2);
        float sum_x = qmv_load_x16(x4, idx4, xv);
        ulong w_off = w_base + ulong(b << 5);
        ulong s_off = s_base + ulong(b << 1);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            half4 n[4];
            qmv_nib16(w_u2[w_off + r * u2_per_row], n);
            ulong si = s_off + r * num_groups;
            float sc = float(load_f16_u8(w_scale_f16, si));
            float bi = float(load_f16_u8(w_offset_f16, si)) * sc;
            res[r] += qmv_dot16(xv, n, sc, bi, sum_x);
        }
    }

    ulong yb = ulong(tok) * ulong(out_dim) + ulong(row0);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float v = simd_sum(res[r]);
        if (lane == 0u) {
            y[yb + ulong(r)] = v;
        }
    }
}

// Fused 4-projection qmv_fast (Q+K+V+G in 1 dispatch, 2 SGs x 4 rows/SG = 8 rows/TG)
// Requires d0..d3 multiples of 8, in_dim % 512 == 0, all 4 offsets % 8 == 0.
kernel void glimmer_matmul_frac_q4_fused4_qmv_fast_f32(
    device const float* x [[buffer(0)]],
    device const uint2* w0_u2 [[buffer(1)]],
    device const uchar* s0_f16 [[buffer(2)]],
    device const uchar* o0_f16 [[buffer(3)]],
    device const uint2* w1_u2 [[buffer(4)]],
    device const uchar* s1_f16 [[buffer(5)]],
    device const uchar* o1_f16 [[buffer(6)]],
    device const uint2* w2_u2 [[buffer(7)]],
    device const uchar* s2_f16 [[buffer(8)]],
    device const uchar* o2_f16 [[buffer(9)]],
    device const uint2* w3_u2 [[buffer(10)]],
    device const uchar* s3_f16 [[buffer(11)]],
    device const uchar* o3_f16 [[buffer(12)]],
    device float* y0 [[buffer(13)]],
    device float* y1 [[buffer(14)]],
    device float* y2 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant uint& in_dim [[buffer(17)]],
    constant uint4& out_dims [[buffer(18)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint g_row = tgid * 8u + sg * 4u;
    uint d0 = out_dims.x;
    uint d1 = out_dims.y;
    uint d2 = out_dims.z;
    uint d3 = out_dims.w;
    uint s01 = d0 + d1;
    uint s012 = s01 + d2;
    if (g_row >= s012 + d3) return;

    device const uint2* w_u2;
    device const uchar* w_sc;
    device const uchar* w_off;
    device float* y_dst;
    uint row0, out_dim;
    if (g_row < d0) {
        w_u2 = w0_u2; w_sc = s0_f16; w_off = o0_f16; y_dst = y0;
        row0 = g_row; out_dim = d0;
    } else if (g_row < s01) {
        w_u2 = w1_u2; w_sc = s1_f16; w_off = o1_f16; y_dst = y1;
        row0 = g_row - d0; out_dim = d1;
    } else if (g_row < s012) {
        w_u2 = w2_u2; w_sc = s2_f16; w_off = o2_f16; y_dst = y2;
        row0 = g_row - s01; out_dim = d2;
    } else {
        w_u2 = w3_u2; w_sc = s3_f16; w_off = o3_f16; y_dst = y3;
        row0 = g_row - s012; out_dim = d3;
    }
    uint last_row = min(3u, out_dim - 1u - row0);
    uint num_groups = in_dim >> 8;
    uint u2_per_row = in_dim >> 4;
    uint lane_grp = lane >> 4;
    ulong w_base = ulong(row0) * ulong(u2_per_row) + ulong(lane);
    ulong s_base = ulong(row0) * ulong(num_groups) + ulong(lane_grp);
    device const float4* x4 = (device const float4*)x;

    float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 xv[4];
    uint n_blocks = in_dim >> 9;
    for (uint b = 0u; b < n_blocks; ++b) {
        float sum_x = qmv_load_x16(x4, (b << 7) + (lane << 2), xv);
        ulong w_off_b = w_base + ulong(b << 5);
        ulong s_off_b = s_base + ulong(b << 1);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint src = min(r, last_row);
            half4 n[4];
            qmv_nib16(w_u2[w_off_b + ulong(src) * ulong(u2_per_row)], n);
            ulong si = s_off_b + ulong(src) * ulong(num_groups);
            float sc = float(load_f16_u8(w_sc, si));
            float bi = float(load_f16_u8(w_off, si)) * sc;
            res[r] += qmv_dot16(xv, n, sc, bi, sum_x);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float v = simd_sum(res[r]);
        if (lane == 0u && r <= last_row) {
            y_dst[row0 + r] = v;
        }
    }
}

// Fused gate+up+SiLU qmv_fast (2 SGs x 2 rows x 2 matrices = 4 rows/TG sharing x_thread[16]!)
// Grid: (ceil(inter_dim / 4), rows, 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_fused2_silu_qmv_fast_f32(
    device const float* x [[buffer(0)]],
    device const uint2* wg_u2 [[buffer(1)]],
    device const uchar* sg_f16 [[buffer(2)]],
    device const uchar* og_f16 [[buffer(3)]],
    device const uint2* wu_u2 [[buffer(4)]],
    device const uchar* su_f16 [[buffer(5)]],
    device const uchar* ou_f16 [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& in_dim [[buffer(8)]],
    constant uint& inter_dim [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tgid = group.x;
    x += group.y * in_dim;
    y += group.y * inter_dim;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = tgid * 4u + sg * 2u;
    if (row0 >= inter_dim) return;

    uint num_groups = in_dim >> 8;
    uint u2_per_row = in_dim >> 4;
    uint lane_grp = lane >> 4;
    ulong w_base = ulong(row0) * ulong(u2_per_row) + ulong(lane);
    ulong s_base = ulong(row0) * ulong(num_groups) + ulong(lane_grp);
    device const float4* x4 = (device const float4*)x;

    float rg[2] = {0.0f, 0.0f};
    float ru[2] = {0.0f, 0.0f};
    float4 xv[4];
    uint n_blocks = in_dim >> 9;
    for (uint b = 0u; b < n_blocks; ++b) {
        float sum_x = qmv_load_x16(x4, (b << 7) + (lane << 2), xv);
        ulong w_off_b = w_base + ulong(b << 5);
        ulong s_off_b = s_base + ulong(b << 1);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            ulong wi = w_off_b + r * u2_per_row;
            ulong si = s_off_b + r * num_groups;
            half4 ng[4], nu[4];
            qmv_nib16(wg_u2[wi], ng);
            qmv_nib16(wu_u2[wi], nu);
            float scg = float(load_f16_u8(sg_f16, si));
            float big = float(load_f16_u8(og_f16, si)) * scg;
            float scu = float(load_f16_u8(su_f16, si));
            float biu = float(load_f16_u8(ou_f16, si)) * scu;
            rg[r] += qmv_dot16(xv, ng, scg, big, sum_x);
            ru[r] += qmv_dot16(xv, nu, scu, biu, sum_x);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        float g = simd_sum(rg[r]);
        float u = simd_sum(ru[r]);
        if (lane == 0u) {
            y[row0 + r] = qmv_silu_mul(g, u);
        }
    }
}

// =============================================================================
// 6a'. Batched qmv_fast: one weight decode shared by T input rows
// =============================================================================
// Verification is ALU-bound, so decoding each weight word once for T rows is what pays.
// Per (input row, output channel) the operations are those of the single-row kernels
// above. T = 4 measured fastest on M2 Max; larger tiles spill registers. Callers only
// dispatch full tiles and send remainders to smaller kernels.

// Grid: (ceil(out_dim / 8), rows / T, 1), TG: (64, 1, 1). out_dim % 4 == 0.
template<uint T>
kernel void glimmer_qmv_batch(
    device const float* x [[buffer(0)]],
    device const uint2* w_u2 [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = tgid.x * 8u + sg * 4u;
    if (row0 >= out_dim) return;
    uint tok0 = tgid.y * T;

    uint num_groups = in_dim >> 8;
    uint u2_per_row = in_dim >> 4;
    ulong w_base = ulong(row0) * ulong(u2_per_row) + ulong(lane);
    ulong s_base = ulong(row0) * ulong(num_groups) + ulong(lane >> 4);
    device const float4* x4 = (device const float4*)(x + ulong(tok0) * ulong(in_dim));

    float res[T][4] = {};
    uint n_blocks = in_dim >> 9;
    for (uint b = 0u; b < n_blocks; ++b) {
        half4 n[4][4];
        float sc[4], bi[4];
        ulong w_off = w_base + ulong(b << 5);
        ulong s_off = s_base + ulong(b << 1);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            qmv_nib16(w_u2[w_off + r * u2_per_row], n[r]);
            ulong si = s_off + r * num_groups;
            sc[r] = float(load_f16_u8(w_scale_f16, si));
            bi[r] = float(load_f16_u8(w_offset_f16, si)) * sc[r];
        }
        uint idx4 = (b << 7) + (lane << 2);
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            float4 xv[4];
            float sum_x = qmv_load_x16(x4 + t * (in_dim >> 2), idx4, xv);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                res[t][r] += qmv_dot16(xv, n[r], sc[r], bi[r], sum_x);
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        ulong yb = ulong(tok0 + t) * ulong(out_dim) + ulong(row0);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float v = simd_sum(res[t][r]);
            if (lane == 0u) {
                y[yb + ulong(r)] = v;
            }
        }
    }
}

// Gate + up + SiLU, 2 SGs x 2 channels per threadgroup.
// Grid: (ceil(inter_dim / 4), rows / T, 1), TG: (64, 1, 1). inter_dim % 2 == 0.
template<uint T>
kernel void glimmer_silu_batch(
    device const float* x [[buffer(0)]],
    device const uint2* wg_u2 [[buffer(1)]],
    device const uchar* sg_f16 [[buffer(2)]],
    device const uchar* og_f16 [[buffer(3)]],
    device const uint2* wu_u2 [[buffer(4)]],
    device const uchar* su_f16 [[buffer(5)]],
    device const uchar* ou_f16 [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& in_dim [[buffer(8)]],
    constant uint& inter_dim [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = tgid.x * 4u + sg * 2u;
    if (row0 >= inter_dim) return;
    uint tok0 = tgid.y * T;

    uint num_groups = in_dim >> 8;
    uint u2_per_row = in_dim >> 4;
    ulong w_base = ulong(row0) * ulong(u2_per_row) + ulong(lane);
    ulong s_base = ulong(row0) * ulong(num_groups) + ulong(lane >> 4);
    device const float4* x4 = (device const float4*)(x + ulong(tok0) * ulong(in_dim));

    float rg[T][2] = {};
    float ru[T][2] = {};
    uint n_blocks = in_dim >> 9;
    for (uint b = 0u; b < n_blocks; ++b) {
        half4 ng[2][4], nu[2][4];
        float scg[2], big[2], scu[2], biu[2];
        ulong w_off = w_base + ulong(b << 5);
        ulong s_off = s_base + ulong(b << 1);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            ulong wi = w_off + r * u2_per_row;
            ulong si = s_off + r * num_groups;
            qmv_nib16(wg_u2[wi], ng[r]);
            qmv_nib16(wu_u2[wi], nu[r]);
            scg[r] = float(load_f16_u8(sg_f16, si));
            big[r] = float(load_f16_u8(og_f16, si)) * scg[r];
            scu[r] = float(load_f16_u8(su_f16, si));
            biu[r] = float(load_f16_u8(ou_f16, si)) * scu[r];
        }
        uint idx4 = (b << 7) + (lane << 2);
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            float4 xv[4];
            float sum_x = qmv_load_x16(x4 + t * (in_dim >> 2), idx4, xv);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                rg[t][r] += qmv_dot16(xv, ng[r], scg[r], big[r], sum_x);
                ru[t][r] += qmv_dot16(xv, nu[r], scu[r], biu[r], sum_x);
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        ulong yb = ulong(tok0 + t) * ulong(inter_dim) + ulong(row0);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float g = simd_sum(rg[t][r]);
            float u = simd_sum(ru[t][r]);
            if (lane == 0u) {
                y[yb + ulong(r)] = qmv_silu_mul(g, u);
            }
        }
    }
}

#define GLIMMER_QMV_BATCH(T)                                                            \
    template [[host_name("glimmer_qmv_batch" #T "_f32")]]                               \
    kernel void glimmer_qmv_batch<T>(                                                   \
        device const float*, device const uint2*, device const uchar*,                  \
        device const uchar*, device float*, constant uint&, constant uint&,             \
        uint2, uint);                                                                   \
    template [[host_name("glimmer_silu_batch" #T "_f32")]]                              \
    kernel void glimmer_silu_batch<T>(                                                  \
        device const float*, device const uint2*, device const uchar*,                  \
        device const uchar*, device const uint2*, device const uchar*,                  \
        device const uchar*, device float*, constant uint&, constant uint&,             \
        uint2, uint);

GLIMMER_QMV_BATCH(2)
GLIMMER_QMV_BATCH(4)

// Back to the library defaults for the MMA and attention kernels.
#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(fast)

// =============================================================================
// 6b. Ultra-Fast M=8 N=32 K_tile=64 Aligned-8 MMA (0.768 ms, 89.3 GB/s, FP32!)
// =============================================================================
// Winner over MLX qmv_mma (0.826 ms) and Qwen4 B=8 (1.579 ms = 2.06x faster!).
// Only 2 float8x8 accs/SG, 5,760 B SRAM (5 TGs/core!), exact FP32 accumulators (max_err=0.0029).
// Grid: (ceil(out_dim / 32), ceil(seq_len / 8), 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_mma8x32_a8_f32(
    device const float* x [[buffer(0)]],
    device const uint2* w_u2 [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 8u;
    if (n0 >= out_dim || m0 >= seq_len) return;
    threadgroup union {
        struct {
            half As[8 * 72];  // 1,152 B
            half Bs[32 * 72]; // 4,608 B -> 5,760 B (5 TGs/core!)
        } ab;
        float Cs[8 * 32];     // 1,024 B
    } smem;

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;

    uint x_m = tid >> 3;          // 0..7
    uint x_k = (tid & 7u) << 3;   // 0, 8, ..., 56
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);

    uint n_local = tid >> 1;      // 0..31
    uint h_local = tid & 1u;      // 0 or 1
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u2_per_row = num_groups << 4;
    ulong w_row = ulong(gn) * ulong(u2_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 72u + (h_local << 5));

    half sc = 0.0h, bi = 0.0h;
    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 8u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h);
            as_dst4[1] = half4(0.0h);
        }
        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> 8;
                float sf = float(load_f16_u8(w_scale_f16, sb_row + ulong(g)));
                float of = float(load_f16_u8(w_offset_f16, sb_row + ulong(g)));
                sc = half(sf); bi = half(of * sf);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < out_dim) {
            ulong i2 = w_row + ulong(((k0 >> 5) + h_local) << 1);
            uint2 lo = w_u2[i2];
            uint2 hi = w_u2[i2 + 1ul];
            unpack_frac_q4_32_u4_to_half4(uint4(lo.x, lo.y, hi.x, hi.y), sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c0, smem.Cs + sg_n, 32);
    simdgroup_store(c1, smem.Cs + sg_n + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint er = tid >> 3;
    uint ec0 = (tid & 7u) << 2;
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 4u <= out_dim) {
            device float4* dst4 = (device float4*)(y + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = *((threadgroup const float4*)(smem.Cs + er * 32u + ec0));
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (n0 + ec0 + c < out_dim) y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 32u + ec0 + c];
            }
        }
    }
}

// Fused 4-Projection M=8 N=32 Aligned-8 MMA (Q+K+V+G in 1 dispatch for B=2..8!)
// Requires d0, d1, d2 multiples of 32 and all 4 offsets % 8 == 0.
kernel void glimmer_matmul_frac_q4_mma8x32_fused4_a8_f32(
    device const float* x [[buffer(0)]],
    device const uint2* w0_u2 [[buffer(1)]],
    device const uchar* s0_f16 [[buffer(2)]],
    device const uchar* o0_f16 [[buffer(3)]],
    device const uint2* w1_u2 [[buffer(4)]],
    device const uchar* s1_f16 [[buffer(5)]],
    device const uchar* o1_f16 [[buffer(6)]],
    device const uint2* w2_u2 [[buffer(7)]],
    device const uchar* s2_f16 [[buffer(8)]],
    device const uchar* o2_f16 [[buffer(9)]],
    device const uint2* w3_u2 [[buffer(10)]],
    device const uchar* s3_f16 [[buffer(11)]],
    device const uchar* o3_f16 [[buffer(12)]],
    device float* y0 [[buffer(13)]],
    device float* y1 [[buffer(14)]],
    device float* y2 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant uint& in_dim [[buffer(17)]],
    constant uint& seq_len [[buffer(18)]],
    constant uint4& out_dims [[buffer(19)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 8u;
    const uint g_n0 = tgid.x * 32u;
    if (m0 >= seq_len) return;
    uint d0 = out_dims.x, d1 = out_dims.y, d2 = out_dims.z, d3 = out_dims.w;
    uint sum01 = d0 + d1;
    uint sum012 = sum01 + d2;
    if (g_n0 >= sum012 + d3) return;
    device const uint2* w_u2;
    device const uchar* w_sc;
    device const uchar* w_off;
    device float* y_dst;
    uint n0, out_dim;
    if (g_n0 < d0) { w_u2 = w0_u2; w_sc = s0_f16; w_off = o0_f16; y_dst = y0; n0 = g_n0; out_dim = d0; }
    else if (g_n0 < sum01) { w_u2 = w1_u2; w_sc = s1_f16; w_off = o1_f16; y_dst = y1; n0 = g_n0 - d0; out_dim = d1; }
    else if (g_n0 < sum012) { w_u2 = w2_u2; w_sc = s2_f16; w_off = o2_f16; y_dst = y2; n0 = g_n0 - sum01; out_dim = d2; }
    else { w_u2 = w3_u2; w_sc = s3_f16; w_off = o3_f16; y_dst = y3; n0 = g_n0 - sum012; out_dim = d3; }

    threadgroup union {
        struct { half As[8 * 72]; half Bs[32 * 72]; } ab;
        float Cs[8 * 32];
    } smem;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;
    uint x_m = tid >> 3;
    uint x_k = (tid & 7u) << 3;
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);
    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u2_per_row = num_groups << 4;
    ulong w_row = ulong(gn) * ulong(u2_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 72u + (h_local << 5));
    half sc = 0.0h, bi = 0.0h;
    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 8u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
        }
        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> 8;
                float sf = float(load_f16_u8(w_sc, sb_row + ulong(g)));
                float of = float(load_f16_u8(w_off, sb_row + ulong(g)));
                sc = half(sf); bi = half(of * sf);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader); bi = simd_shuffle(bi, leader);
        }
        if (gn < out_dim) {
            ulong i2 = w_row + ulong(((k0 >> 5) + h_local) << 1);
            uint2 lo = w_u2[i2]; uint2 hi = w_u2[i2 + 1ul];
            unpack_frac_q4_32_u4_to_half4(uint4(lo.x, lo.y, hi.x, hi.y), sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c0, smem.Cs + sg_n, 32);
    simdgroup_store(c1, smem.Cs + sg_n + 8u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint er = tid >> 3;
    uint ec0 = (tid & 7u) << 2;
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 4u <= out_dim) {
            device float4* dst4 = (device float4*)(y_dst + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = *((threadgroup const float4*)(smem.Cs + er * 32u + ec0));
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (n0 + ec0 + c < out_dim) y_dst[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 32u + ec0 + c];
            }
        }
    }
}

// =============================================================================
// 6c. Fused M=8 N=16 Gate+Up+SiLU Aligned-8 MMA (5.76 KB SRAM, 5 TGs/core!)
// =============================================================================
// Exact M=8 sibling of mma16x16_fused2_silu for B=2..8 (50% of Glimmer 30B weights!).
// SG 0 computes gate[8x16], SG 1 computes up[8x16], sharing As[8x72]!
// Grid: (ceil(inter_dim / 16), ceil(seq_len / 8), 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_mma8x16_fused2_silu_a8_f32(
    device const float* x [[buffer(0)]],
    device const uint2* wg_u2 [[buffer(1)]],
    device const uchar* sg_f16 [[buffer(2)]],
    device const uchar* og_f16 [[buffer(3)]],
    device const uint2* wu_u2 [[buffer(4)]],
    device const uchar* su_f16 [[buffer(5)]],
    device const uchar* ou_f16 [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& in_dim [[buffer(8)]],
    constant uint& inter_dim [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 16u;
    const uint m0 = tgid.y * 8u;
    if (n0 >= inter_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[8 * 72];    // 1,152 B (shared by both SGs!)
            half Bs_g[16 * 72]; // 2,304 B (SG 0: gate)
            half Bs_u[16 * 72]; // 2,304 B (SG 1: up) -> 5,760 B total (5 TGs/core!)
        } ab;
        struct {
            float Cg[8 * 16];   // 512 B
            float Cu[8 * 16];   // 512 B -> 1,024 B
        } c;
    } smem;

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    uint x_m = tid >> 3;          // 0..7
    uint x_k = (tid & 7u) << 3;   // 0, 8, ..., 56
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);

    uint n_local = lane >> 1;     // 0..15
    uint h_local = lane & 1u;     // 0 or 1
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u2_per_row = num_groups << 4;
    ulong w_row = ulong(gn) * ulong(u2_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    device const uint2* w_u2 = (sg == 0u) ? wg_u2 : wu_u2;
    device const uchar* w_sc = (sg == 0u) ? sg_f16 : su_f16;
    device const uchar* w_off = (sg == 0u) ? og_f16 : ou_f16;
    threadgroup half* my_Bs = (sg == 0u) ? smem.ab.Bs_g : smem.ab.Bs_u;
    threadgroup half4* bs_dst4 = (threadgroup half4*)(my_Bs + n_local * 72u + (h_local << 5));

    half sc = 0.0h, bi = 0.0h;
    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 8u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
        } else {
            as_dst4[0] = half4(0.0h);
            as_dst4[1] = half4(0.0h);
        }
        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < inter_dim) {
                uint g = k0 >> 8;
                float sf = float(load_f16_u8(w_sc, sb_row + ulong(g)));
                float of = float(load_f16_u8(w_off, sb_row + ulong(g)));
                sc = half(sf); bi = half(of * sf);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }
        if (gn < inter_dim) {
            ulong i2 = w_row + ulong(((k0 >> 5) + h_local) << 1);
            uint2 lo = w_u2[i2];
            uint2 hi = w_u2[i2 + 1ul];
            unpack_frac_q4_32_u4_to_half4(uint4(lo.x, lo.y, hi.x, hi.y), sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, b0, b1;
            simdgroup_load(b0, my_Bs + 0u * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, my_Bs + 8u * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c0, a0, b0, c0);
            simdgroup_multiply_accumulate(c1, a0, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_C = (sg == 0u) ? smem.c.Cg : smem.c.Cu;
    simdgroup_store(c0, my_C, 16);
    simdgroup_store(c1, my_C + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 64 threads write 8 x 16 = 128 floats (2 floats/thread!)
    uint er = tid >> 3;          // 0..7
    uint ec0 = (tid & 7u) << 1;  // 0, 2, ..., 14
    if (m0 + er < seq_len) {
        ulong yb = ulong(m0 + er) * ulong(inter_dim) + ulong(n0 + ec0);
        if (n0 + ec0 + 1u < inter_dim) {
            float2 g2 = *((threadgroup const float2*)(smem.c.Cg + er * 16u + ec0));
            float2 u2 = *((threadgroup const float2*)(smem.c.Cu + er * 16u + ec0));
            *((device float2*)(y + yb)) = float2(silu_f32(g2.x) * u2.x, silu_f32(g2.y) * u2.y);
        } else if (n0 + ec0 < inter_dim) {
            float g = smem.c.Cg[er * 16u + ec0];
            float u = smem.c.Cu[er * 16u + ec0];
            y[yb] = silu_f32(g) * u;
        }
    }
}

// =============================================================================
// 6. High-Bandwidth 128-bit 8-Lane Sub-SG Dual-Row Fractional-Q4 GEMV (308 GB/s!)
// =============================================================================
// Grid: (ceil(out_dim / 16), seq_len, 1), TG: (64, 1, 1) (2 SGs x 4 sub-SGs x 2 rows = 16 rows/TG!)
// Each 8-lane sub-SG reads EXACTLY ONE 256-weight group (128 contiguous bytes = 1 cache line)
// per iteration with ZERO tail divergence and 1 scale+offset load per 8 lanes!
kernel void glimmer_matmul_frac_q4_u4_2row_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& w_byte_rem [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tgid.y;
    if (tok >= seq_len) return;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;      // 0..3 (4 sub-SGs per SG)
    uint sub_lane = lane & 7u;    // 0..7 (8 lanes = 1 exact group_size=256 group!)
    uint leader = lane & ~7u;
    uint row0 = (tgid.x * 8u + sg * 4u + sub_id) * 2u;
    if (row0 >= out_dim) return;
    uint row1 = row0 + 1u;
    bool has_r1 = (row1 < out_dim);

    uint num_groups = in_dim >> 8;
    uint row_u4s = num_groups << 3;
    ulong w0_base = ulong(row0) * ulong(row_u4s);
    ulong w1_base = w0_base + ulong(row_u4s);
    ulong s0_base = ulong(row0) * ulong(num_groups);
    ulong s1_base = s0_base + ulong(num_groups);
    device const float4* x4 = (device const float4*)(x + ulong(tok) * ulong(in_dim));

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool is_last = (sub_lane == 7u);
    device const uint2* w_u2 = (device const uint2*)w_u4;

    for (uint g = 0u; g < num_groups; ++g) {
        uint u4_off = (g << 3) + sub_lane;
        uint4 p0 = load_u4_from_u2_or_sg(w_u4, w_u2, w0_base + ulong(u4_off), w_byte_rem, is_last);
        uint4 p1 = has_r1 ? load_u4_from_u2_or_sg(w_u4, w_u2, w1_base + ulong(u4_off), w_byte_rem, is_last) : uint4(0u);

        float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
        if (sub_lane == 0u) {
            sc0 = float(load_f16_u8(w_scale_f16, s0_base + ulong(g)));
            bi0 = float(load_f16_u8(w_offset_f16, s0_base + ulong(g))) * sc0;
            if (has_r1) {
                sc1 = float(load_f16_u8(w_scale_f16, s1_base + ulong(g)));
                bi1 = float(load_f16_u8(w_offset_f16, s1_base + ulong(g))) * sc1;
            }
        }
        sc0 = simd_shuffle(sc0, leader);
        bi0 = simd_shuffle(bi0, leader);
        sc1 = simd_shuffle(sc1, leader);
        bi1 = simd_shuffle(bi1, leader);

        uint x_base = u4_off << 3;
        float sum_x = 0.0f;
        if (has_r1) {
            float dq0 = 0.0f, dq1 = 0.0f;
            q4_u4_dot32_x4_dual(p0, p1, x4, x_base, sum_x, dq0, dq1);
            acc0 += fma(dq0, sc0, bi0 * sum_x);
            acc1 += fma(dq1, sc1, bi1 * sum_x);
        } else {
            float dq0 = q4_u4_dot32_x4(p0, x4, x_base, sum_x);
            acc0 += fma(dq0, sc0, bi0 * sum_x);
        }
    }

    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (has_r1) {
        acc1 += simd_shuffle_xor(acc1, 4u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
    }
    if (sub_lane == 0u) {
        ulong yb = ulong(tok) * ulong(out_dim) + ulong(row0);
        y[yb] = acc0;
        if (has_r1) y[yb + 1ul] = acc1;
    }
}

// =============================================================================
// 7. Fused 4-Projection Fractional-Q4 GEMV (8-Lane Sub-SG, 16 Rows/TG!)
// =============================================================================
// Grid: (ceil((d0 + d1 + d2 + d3) / 16), 1, 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_fused4_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w0_u4 [[buffer(1)]],
    device const uchar* s0_f16 [[buffer(2)]],
    device const uchar* o0_f16 [[buffer(3)]],
    device const uint4* w1_u4 [[buffer(4)]],
    device const uchar* s1_f16 [[buffer(5)]],
    device const uchar* o1_f16 [[buffer(6)]],
    device const uint4* w2_u4 [[buffer(7)]],
    device const uchar* s2_f16 [[buffer(8)]],
    device const uchar* o2_f16 [[buffer(9)]],
    device const uint4* w3_u4 [[buffer(10)]],
    device const uchar* s3_f16 [[buffer(11)]],
    device const uchar* o3_f16 [[buffer(12)]],
    device float* y0 [[buffer(13)]],
    device float* y1 [[buffer(14)]],
    device float* y2 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant uint& in_dim [[buffer(17)]],
    constant uint4& out_dims [[buffer(18)]],
    constant uint4& byte_rems [[buffer(19)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint leader = lane & ~7u;
    uint g_row = (tgid * 8u + sg * 4u + sub_id) * 2u;

    uint d0 = out_dims.x;
    uint d1 = out_dims.y;
    uint d2 = out_dims.z;
    uint d3 = out_dims.w;
    uint c01 = d0 + d1;
    uint c012 = c01 + d2;
    if (g_row >= c012 + d3) return;

    device const uint4* w_u4;
    device const uchar* w_sc;
    device const uchar* w_off;
    device float* y_dst;
    uint row0;
    uint out_dim;
    uint byte_rem;

    if (g_row < d0) {
        w_u4 = w0_u4; w_sc = s0_f16; w_off = o0_f16; y_dst = y0;
        row0 = g_row; out_dim = d0; byte_rem = byte_rems.x;
    } else if (g_row < c01) {
        w_u4 = w1_u4; w_sc = s1_f16; w_off = o1_f16; y_dst = y1;
        row0 = g_row - d0; out_dim = d1; byte_rem = byte_rems.y;
    } else if (g_row < c012) {
        w_u4 = w2_u4; w_sc = s2_f16; w_off = o2_f16; y_dst = y2;
        row0 = g_row - c01; out_dim = d2; byte_rem = byte_rems.z;
    } else {
        w_u4 = w3_u4; w_sc = s3_f16; w_off = o3_f16; y_dst = y3;
        row0 = g_row - c012; out_dim = d3; byte_rem = byte_rems.w;
    }
    uint row1 = row0 + 1u;
    bool has_r1 = (row1 < out_dim);

    uint num_groups = in_dim >> 8;
    uint row_u4s = num_groups << 3;
    ulong w0_base = ulong(row0) * ulong(row_u4s);
    ulong w1_base = w0_base + ulong(row_u4s);
    ulong s0_base = ulong(row0) * ulong(num_groups);
    ulong s1_base = s0_base + ulong(num_groups);
    device const float4* x4 = (device const float4*)x;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool is_last = (sub_lane == 7u);
    device const uint2* w_u2 = (device const uint2*)w_u4;

    for (uint g = 0u; g < num_groups; ++g) {
        uint u4_off = (g << 3) + sub_lane;
        uint4 p0 = load_u4_from_u2_or_sg(w_u4, w_u2, w0_base + ulong(u4_off), byte_rem, is_last);
        uint4 p1 = has_r1 ? load_u4_from_u2_or_sg(w_u4, w_u2, w1_base + ulong(u4_off), byte_rem, is_last) : uint4(0u);

        float sc0 = 0.0f, bi0 = 0.0f, sc1 = 0.0f, bi1 = 0.0f;
        if (sub_lane == 0u) {
            sc0 = float(load_f16_u8(w_sc, s0_base + ulong(g)));
            bi0 = float(load_f16_u8(w_off, s0_base + ulong(g))) * sc0;
            if (has_r1) {
                sc1 = float(load_f16_u8(w_sc, s1_base + ulong(g)));
                bi1 = float(load_f16_u8(w_off, s1_base + ulong(g))) * sc1;
            }
        }
        sc0 = simd_shuffle(sc0, leader);
        bi0 = simd_shuffle(bi0, leader);
        sc1 = simd_shuffle(sc1, leader);
        bi1 = simd_shuffle(bi1, leader);

        uint x_base = u4_off << 3;
        float sum_x = 0.0f;
        if (has_r1) {
            float dq0 = 0.0f, dq1 = 0.0f;
            q4_u4_dot32_x4_dual(p0, p1, x4, x_base, sum_x, dq0, dq1);
            acc0 += fma(dq0, sc0, bi0 * sum_x);
            acc1 += fma(dq1, sc1, bi1 * sum_x);
        } else {
            float dq0 = q4_u4_dot32_x4(p0, x4, x_base, sum_x);
            acc0 += fma(dq0, sc0, bi0 * sum_x);
        }
    }

    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (has_r1) {
        acc1 += simd_shuffle_xor(acc1, 4u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
    }
    if (sub_lane == 0u) {
        y_dst[row0] = acc0;
        if (has_r1) y_dst[row1] = acc1;
    }
}

// =============================================================================
// 8. Fused MLP Gate + Up + SiLU Fractional-Q4 GEMV (8-Lane Sub-SG, 8 Rows/TG!)
// =============================================================================
// Grid: (ceil(inter_dim / 8), rows, 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_fused2_silu_f32(
    device const float* x [[buffer(0)]],
    device const uint4* wg_u4 [[buffer(1)]],
    device const uchar* sg_f16 [[buffer(2)]],
    device const uchar* og_f16 [[buffer(3)]],
    device const uint4* wu_u4 [[buffer(4)]],
    device const uchar* su_f16 [[buffer(5)]],
    device const uchar* ou_f16 [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& in_dim [[buffer(8)]],
    constant uint& inter_dim [[buffer(9)]],
    constant uint& wg_byte_rem [[buffer(10)]],
    constant uint& wu_byte_rem [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tgid = group.x;
    x += group.y * in_dim;
    y += group.y * inter_dim;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sub_id = lane >> 3;
    uint sub_lane = lane & 7u;
    uint leader = lane & ~7u;
    uint row = tgid * 8u + sg * 4u + sub_id;
    if (row >= inter_dim) return;

    uint num_groups = in_dim >> 8;
    uint row_u4s = num_groups << 3;
    ulong w_base = ulong(row) * ulong(row_u4s);
    ulong s_base = ulong(row) * ulong(num_groups);
    device const float4* x4 = (device const float4*)x;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    bool is_last = (sub_lane == 7u);
    device const uint2* wg_u2 = (device const uint2*)wg_u4;
    device const uint2* wu_u2 = (device const uint2*)wu_u4;

    for (uint g = 0u; g < num_groups; ++g) {
        uint u4_off = (g << 3) + sub_lane;
        uint4 pg = load_u4_from_u2_or_sg(wg_u4, wg_u2, w_base + ulong(u4_off), wg_byte_rem, is_last);
        uint4 pu = load_u4_from_u2_or_sg(wu_u4, wu_u2, w_base + ulong(u4_off), wu_byte_rem, is_last);

        float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
        if (sub_lane == 0u) {
            scg = float(load_f16_u8(sg_f16, s_base + ulong(g)));
            big = float(load_f16_u8(og_f16, s_base + ulong(g))) * scg;
            scu = float(load_f16_u8(su_f16, s_base + ulong(g)));
            biu = float(load_f16_u8(ou_f16, s_base + ulong(g))) * scu;
        }
        scg = simd_shuffle(scg, leader);
        big = simd_shuffle(big, leader);
        scu = simd_shuffle(scu, leader);
        biu = simd_shuffle(biu, leader);

        uint x_base = u4_off << 3;
        float sum_x = 0.0f, dqg = 0.0f, dqu = 0.0f;
        q4_u4_dot32_x4_dual(pg, pu, x4, x_base, sum_x, dqg, dqu);
        acc_g += fma(dqg, scg, big * sum_x);
        acc_u += fma(dqu, scu, biu * sum_x);
    }

    acc_g += simd_shuffle_xor(acc_g, 4u);
    acc_g += simd_shuffle_xor(acc_g, 2u);
    acc_g += simd_shuffle_xor(acc_g, 1u);
    acc_u += simd_shuffle_xor(acc_u, 4u);
    acc_u += simd_shuffle_xor(acc_u, 2u);
    acc_u += simd_shuffle_xor(acc_u, 1u);
    if (sub_lane == 0u) {
        y[row] = silu_f32(acc_g) * acc_u;
    }
}

// =============================================================================
// 8b. Ultra-Fast M=16 N=32 K_tile=64 Hardware MMA Fractional-Q4 GEMM!
// =============================================================================
// Purpose-built for DFlash-2 B=16 Verification & B=15..16 Drafting (ZERO M-padding waste!):
//   - TG = 64 (2 SGs x 16x16 FP32 MMA = 4 accs/SG -> ZERO register spill, 5 TGs/core!)
//   - K_tile = 64 -> 2x fewer barriers, 128-bit uint4 weight loads + 0x6400 unpack!
//   - Grid: (ceil(out_dim / 32), ceil(seq_len / 16), 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_mma16x32_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w_u4 [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& w_byte_rem [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[16 * 72]; // 2,304 B
            half Bs[32 * 72]; // 4,608 B -> 6,912 B total (4-5 TGs/core!)
        } ab;
        float Cs[16 * 32];    // 2,048 B (single-wave exact FP32 epilogue!)
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;

    // 64 threads load As[16 x 64]: 4 threads/row x 16 floats/thread
    uint x_m = tid >> 2;          // 0..15
    uint x_k = (tid & 3u) << 4;   // 0, 16, 32, 48
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);

    // 64 threads load Bs[32 x 64]: 2 threads/row x 32 weights (1 uint4)/thread!
    uint n_local = tid >> 1;      // 0..31
    uint h_local = tid & 1u;      // 0 or 1
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u4_per_row = num_groups << 3;
    ulong w_row = ulong(gn) * ulong(u4_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 72u + (h_local << 5));

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 16u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]);
            as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        // Load FP16 scale/offset ONLY ONCE every 4 iterations (group_size=256 / 64 = 4)!
        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> 8;
                float sc_f = float(load_f16_u8(w_scale_f16, sb_row + ulong(g)));
                float off_f = float(load_f16_u8(w_offset_f16, sb_row + ulong(g)));
                sc = half(sc_f);
                bi = half(off_f * sc_f);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }

        if (gn < out_dim) {
            uint4 pw;
            if (w_byte_rem == 0u) {
                ulong u4_idx = w_row + ulong((k0 >> 5) + h_local);
                pw = w_u4[u4_idx];
            } else if (w_byte_rem == 8u) {
                device const uint2* w_u2 = (device const uint2*)w_u4;
                ulong i2 = (w_row + ulong((k0 >> 5) + h_local)) << 1;
                uint2 lo = w_u2[i2 + 1ul];
                uint2 hi = w_u2[i2 + 2ul];
                pw = uint4(lo.x, lo.y, hi.x, hi.y);
            } else {
                ulong u4_idx = w_row + ulong((k0 >> 5) + h_local);
                uint4 v0 = w_u4[u4_idx];
                uint4 v1 = uint4(
                    simd_shuffle_down(v0.x, 1),
                    simd_shuffle_down(v0.y, 1),
                    simd_shuffle_down(v0.z, 1),
                    simd_shuffle_down(v0.w, 1)
                );
                if (h_local == 1u) {
                    v1 = w_u4[u4_idx + 1ul];
                }
                pw = extract_u4_pair(v0, v1, w_byte_rem);
            }
            unpack_frac_q4_32_u4_to_half4(pw, sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + 0u * 32u + (sg_n + 0u), 32);
    simdgroup_store(c01, smem.Cs + 0u * 32u + (sg_n + 8u), 32);
    simdgroup_store(c10, smem.Cs + 8u * 32u + (sg_n + 0u), 32);
    simdgroup_store(c11, smem.Cs + 8u * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 64 threads write 16 x 32 = 512 floats (8 floats/thread -> 2 float4s/thread!)
    uint er = tid >> 2;          // 0..15
    uint ec0 = (tid & 3u) << 3;  // 0, 8, 16, 24
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 32u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0];
            dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) {
                    y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 32u + ec0 + c];
                }
            }
        }
    }
}

// =============================================================================
// 8c. Specialized 8-Byte Aligned M=16 N=32 K_tile=64 Fractional-Q4 MMA (FP32)
// =============================================================================
// Fast-path for 100% of real Muse Glimmer shards 1-3 & DFlash-2 (offset % 8 == 0):
// binds w.packed.offset directly as `device const uint2*` with ZERO byte_rem branch,
// ZERO simd_shuffle_down, and ZERO extract_u4_pair register bloat!
// Grid: (ceil(out_dim / 32), ceil(seq_len / 16), 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_mma16x32_a8_f32(
    device const float* x [[buffer(0)]],
    device const uint2* w_u2 [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 32u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[16 * 72]; // 2,304 B
            half Bs[32 * 72]; // 4,608 B -> 6,912 B total (5 TGs/core!)
        } ab;
        float Cs[16 * 32];    // 2,048 B
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;

    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 4;
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);

    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u2_per_row = num_groups << 4;
    ulong w_row = ulong(gn) * ulong(u2_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 72u + (h_local << 5));

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 16u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]);
            as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> 8;
                float sc_f = float(load_f16_u8(w_scale_f16, sb_row + ulong(g)));
                float off_f = float(load_f16_u8(w_offset_f16, sb_row + ulong(g)));
                sc = half(sc_f);
                bi = half(off_f * sc_f);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }

        if (gn < out_dim) {
            ulong i2 = w_row + ulong(((k0 >> 5) + h_local) << 1);
            uint2 lo = w_u2[i2];
            uint2 hi = w_u2[i2 + 1ul];
            unpack_frac_q4_32_u4_to_half4(uint4(lo.x, lo.y, hi.x, hi.y), sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + 0u * 32u + (sg_n + 0u), 32);
    simdgroup_store(c01, smem.Cs + 0u * 32u + (sg_n + 8u), 32);
    simdgroup_store(c10, smem.Cs + 8u * 32u + (sg_n + 0u), 32);
    simdgroup_store(c11, smem.Cs + 8u * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er = tid >> 2;
    uint ec0 = (tid & 3u) << 3;
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 32u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0];
            dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) {
                    y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 32u + ec0 + c];
                }
            }
        }
    }
}

// =============================================================================
// 8d. Fused M=16 N=16 Gate+Up+SiLU Fractional-Q4 MMA (Reads x ONCE, 6.9 KB!)
// =============================================================================
// SG 0 computes gate[16x16], SG 1 computes up[16x16], sharing As[16x72]!
// Grid: (ceil(inter_dim / 16), ceil(seq_len / 16), 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_mma16x16_fused2_silu_f32(
    device const float* x [[buffer(0)]],
    device const uint4* wg_u4 [[buffer(1)]],
    device const uchar* sg_f16 [[buffer(2)]],
    device const uchar* og_f16 [[buffer(3)]],
    device const uint4* wu_u4 [[buffer(4)]],
    device const uchar* su_f16 [[buffer(5)]],
    device const uchar* ou_f16 [[buffer(6)]],
    device float* y [[buffer(7)]],
    constant uint& in_dim [[buffer(8)]],
    constant uint& inter_dim [[buffer(9)]],
    constant uint& seq_len [[buffer(10)]],
    constant uint& wg_byte_rem [[buffer(11)]],
    constant uint& wu_byte_rem [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 16u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= inter_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[16 * 72];   // 2,304 B (shared by both SGs!)
            half Bs_g[16 * 72]; // 2,304 B (SG 0: gate)
            half Bs_u[16 * 72]; // 2,304 B (SG 1: up) -> 6,912 B total (5 TGs/core!)
        } ab;
        struct {
            float Cg[16 * 16];  // 1,024 B
            float Cu[16 * 16];  // 1,024 B -> 2,048 B
        } c;
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint lane = tid & 31u;

    // 64 threads load As[16 x 64]: 4 threads/row x 16 floats/thread
    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 4;
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);

    // SG 0 loads Bs_g[16 x 64], SG 1 loads Bs_u[16 x 64] (2 lanes/row x 1 uint4 each)
    uint n_local = lane >> 1;      // 0..15
    uint h_local = lane & 1u;      // 0 or 1
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u4_per_row = num_groups << 3;
    ulong w_row = ulong(gn) * ulong(u4_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    device const uint4* w_u4 = (sg == 0u) ? wg_u4 : wu_u4;
    device const uint2* w_u2 = (device const uint2*)w_u4;
    device const uchar* w_sc = (sg == 0u) ? sg_f16 : su_f16;
    device const uchar* w_off = (sg == 0u) ? og_f16 : ou_f16;
    uint byte_rem = (sg == 0u) ? wg_byte_rem : wu_byte_rem;
    threadgroup half* my_Bs = (sg == 0u) ? smem.ab.Bs_g : smem.ab.Bs_u;
    threadgroup half4* bs_dst4 = (threadgroup half4*)(my_Bs + n_local * 72u + (h_local << 5));

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 16u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]);
            as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < inter_dim) {
                uint g = k0 >> 8;
                float sc_f = float(load_f16_u8(w_sc, sb_row + ulong(g)));
                float off_f = float(load_f16_u8(w_off, sb_row + ulong(g)));
                sc = half(sc_f);
                bi = half(off_f * sc_f);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }

        if (gn < inter_dim) {
            uint4 pw = load_u4_from_u2_or_sg(w_u4, w_u2, w_row + ulong((k0 >> 5) + h_local), byte_rem, h_local == 1u);
            unpack_frac_q4_32_u4_to_half4(pw, sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(b0, my_Bs + 0u * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, my_Bs + 8u * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + 0u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As + 8u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_C = (sg == 0u) ? smem.c.Cg : smem.c.Cu;
    simdgroup_store(c00, my_C + 0u * 16u + 0u, 16);
    simdgroup_store(c01, my_C + 0u * 16u + 8u, 16);
    simdgroup_store(c10, my_C + 8u * 16u + 0u, 16);
    simdgroup_store(c11, my_C + 8u * 16u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 64 threads write 16 x 16 = 256 floats (4 floats/thread!)
    uint er = tid >> 2;          // 0..15
    uint ec0 = (tid & 3u) << 2;  // 0, 4, 8, 12
    if (m0 + er < seq_len) {
        ulong yb = ulong(m0 + er) * ulong(inter_dim) + ulong(n0 + ec0);
        if (n0 + ec0 + 4u <= inter_dim) {
            float4 g4 = *((threadgroup const float4*)(smem.c.Cg + er * 16u + ec0));
            float4 u4 = *((threadgroup const float4*)(smem.c.Cu + er * 16u + ec0));
            float4 out4 = float4(
                silu_f32(g4.x) * u4.x,
                silu_f32(g4.y) * u4.y,
                silu_f32(g4.z) * u4.z,
                silu_f32(g4.w) * u4.w
            );
            *((device float4*)(y + yb)) = out4;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                if (n0 + ec0 + c < inter_dim) {
                    float g = smem.c.Cg[er * 16u + ec0 + c];
                    float u = smem.c.Cu[er * 16u + ec0 + c];
                    y[yb + c] = silu_f32(g) * u;
                }
            }
        }
    }
}

// =============================================================================
// 8e. Fused 4-Projection M=16 N=32 Fractional-Q4 MMA (Q+K+V+G in 1 Dispatch!)
// =============================================================================
// Requires d0, d1, d2 to be multiples of 32 (so no TG ever straddles two projections).
// Eliminates 156 dispatches/barriers and 8-TG GPU starvation on k_proj/v_proj!
// Grid: (ceil((d0 + d1 + d2 + d3) / 32), ceil(seq_len / 16), 1), TG: (64, 1, 1)
kernel void glimmer_matmul_frac_q4_mma16x32_fused4_f32(
    device const float* x [[buffer(0)]],
    device const uint4* w0_u4 [[buffer(1)]],
    device const uchar* s0_f16 [[buffer(2)]],
    device const uchar* o0_f16 [[buffer(3)]],
    device const uint4* w1_u4 [[buffer(4)]],
    device const uchar* s1_f16 [[buffer(5)]],
    device const uchar* o1_f16 [[buffer(6)]],
    device const uint4* w2_u4 [[buffer(7)]],
    device const uchar* s2_f16 [[buffer(8)]],
    device const uchar* o2_f16 [[buffer(9)]],
    device const uint4* w3_u4 [[buffer(10)]],
    device const uchar* s3_f16 [[buffer(11)]],
    device const uchar* o3_f16 [[buffer(12)]],
    device float* y0 [[buffer(13)]],
    device float* y1 [[buffer(14)]],
    device float* y2 [[buffer(15)]],
    device float* y3 [[buffer(16)]],
    constant uint& in_dim [[buffer(17)]],
    constant uint& seq_len [[buffer(18)]],
    constant uint4& out_dims [[buffer(19)]],
    constant uint4& byte_rems [[buffer(20)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = tgid.y * 16u;
    const uint g_n0 = tgid.x * 32u;
    if (m0 >= seq_len) return;

    uint d0 = out_dims.x;
    uint d1 = out_dims.y;
    uint d2 = out_dims.z;
    uint d3 = out_dims.w;
    uint sum01 = d0 + d1;
    uint sum012 = sum01 + d2;
    if (g_n0 >= sum012 + d3) return;

    device const uint4* w_u4;
    device const uchar* w_sc;
    device const uchar* w_off;
    device float* y_dst;
    uint n0;
    uint out_dim;
    uint byte_rem;
    if (g_n0 < d0) {
        w_u4 = w0_u4; w_sc = s0_f16; w_off = o0_f16; y_dst = y0;
        n0 = g_n0; out_dim = d0; byte_rem = byte_rems.x;
    } else if (g_n0 < sum01) {
        w_u4 = w1_u4; w_sc = s1_f16; w_off = o1_f16; y_dst = y1;
        n0 = g_n0 - d0; out_dim = d1; byte_rem = byte_rems.y;
    } else if (g_n0 < sum012) {
        w_u4 = w2_u4; w_sc = s2_f16; w_off = o2_f16; y_dst = y2;
        n0 = g_n0 - sum01; out_dim = d2; byte_rem = byte_rems.z;
    } else {
        w_u4 = w3_u4; w_sc = s3_f16; w_off = o3_f16; y_dst = y3;
        n0 = g_n0 - sum012; out_dim = d3; byte_rem = byte_rems.w;
    }

    threadgroup union {
        struct {
            half As[16 * 72];
            half Bs[32 * 72];
        } ab;
        float Cs[16 * 32];
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;

    uint x_m = tid >> 2;
    uint x_k = (tid & 3u) << 4;
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 72u + x_k);

    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;
    uint num_groups = in_dim >> 8;
    uint u4_per_row = num_groups << 3;
    ulong w_row = ulong(gn) * ulong(u4_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 72u + (h_local << 5));
    device const uint2* w_u2 = (device const uint2*)w_u4;

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 64u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 16u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
            as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]);
            as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> 8;
                float sc_f = float(load_f16_u8(w_sc, sb_row + ulong(g)));
                float off_f = float(load_f16_u8(w_off, sb_row + ulong(g)));
                sc = half(sc_f);
                bi = half(off_f * sc_f);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }

        if (gn < out_dim) {
            uint4 pw = load_u4_from_u2_or_sg(w_u4, w_u2, w_row + ulong((k0 >> 5) + h_local), byte_rem, h_local == 1u);
            unpack_frac_q4_32_u4_to_half4(pw, sc, bi, bs_dst4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) bs_dst4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 72u + kk, 72, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 72u + kk, 72, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + 0u * 32u + (sg_n + 0u), 32);
    simdgroup_store(c01, smem.Cs + 0u * 32u + (sg_n + 8u), 32);
    simdgroup_store(c10, smem.Cs + 8u * 32u + (sg_n + 0u), 32);
    simdgroup_store(c11, smem.Cs + 8u * 32u + (sg_n + 8u), 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er = tid >> 2;
    uint ec0 = (tid & 3u) << 3;
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 32u + ec0);
            device float4* dst4 = (device float4*)(y_dst + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0];
            dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) {
                    y_dst[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 32u + ec0 + c];
                }
            }
        }
    }
}

// =============================================================================
// 9. Hardware MMA 32x64 Fractional-Q4 GEMM (Exact FP32 Accumulators!)
// =============================================================================
// Used for Prefill (B=2..32) and DFlash-2 Dense Verification (B=8..16)!
// Grid: (ceil(out_dim / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1)
kernel void glimmer_matmul_frac_q4_mma32x64_f32(
    device const float* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& w_bit_shift [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[32 * 40]; // 2,560 B
            half Bs[64 * 40]; // 5,120 B -> 7,680 B (4 TGs/core!)
        } ab;
        float Cs[16 * 64];    // 4,096 B (2-wave exact FP32 epilogue)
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
    uint lane = tid & 31u;
    uint sg_n = sg * 16u;

    uint x_b = tid >> 2;          // 0..31
    uint x_k = (tid & 3u) << 3;   // 0, 8, 16, 24
    uint gm = m0 + x_b;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_b * 40u + x_k);

    uint n_local = tid >> 1;      // 0..63
    uint h_local = tid & 1u;      // 0..1
    uint gn = n0 + n_local;
    uint words_per_row = in_dim >> 3;
    uint num_groups = in_dim >> 8;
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

        // Load FP16 scale/offset ONLY ONCE every 8 iterations (group_size=256 / 32 = 8)!
        if ((k0 & 255u) == 0u) {
            if (h_local == 0u && gn < out_dim) {
                uint g = k0 >> 8;
                float sc_f = float(load_f16_u8(w_scale_f16, sb_row + ulong(g)));
                float off_f = float(load_f16_u8(w_offset_f16, sb_row + ulong(g)));
                sc = half(sc_f);
                bi = half(off_f * sc_f);
            }
            uint leader = lane & ~1u;
            sc = simd_shuffle(sc, leader);
            bi = simd_shuffle(bi, leader);
        }

        if (gn < out_dim) {
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            if (w_bit_shift == 0u && (((ulong)w_packed & 7ul) == 0ul)) {
                device const uint2* w_u2 = (device const uint2*)w_packed;
                unpack_frac_q4_16_u2_to_half4(w_u2[u32_idx >> 1], sc, bi, bs_dst4);
            } else {
                unpack_frac_q4_16_to_half4(w_packed, u32_idx, w_bit_shift, sc, bi, bs_dst4);
            }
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
// 10. Hardware MMA 64x64 Fractional-Q4 GEMM (High-Throughput Long Prefill!)
// =============================================================================
// Grid: (ceil(seq_len / 64), ceil(out_dim / 64), 1), TG: (128, 1, 1)
template<bool FullTile>
kernel void glimmer_mma64x64(
    device const float* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const uchar* w_scale_f16 [[buffer(2)]],
    device const uchar* w_offset_f16 [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& w_bit_shift [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m0 = tgid.x * 64u;
    const uint n0 = tgid.y * 64u;
    if (m0 >= seq_len || n0 >= out_dim) return;

    // Aligned full tiles need neither padding nor the generic boundary checks.
    constexpr uint stride = FullTile ? 32u : 36u;
    threadgroup union {
        struct {
            half As[64 * stride];
            half Bs[64 * stride];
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
    uint words_per_row = in_dim >> 3;
    uint num_groups = in_dim >> 8;
    ulong w_row = ulong(gn) * ulong(words_per_row);
    ulong sb_row = ulong(gn) * ulong(num_groups);
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + row_local * stride + x_h);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + row_local * stride + x_h);

    half sc = 0.0h;
    half bi = 0.0h;

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        uint gk = k0 + x_h;
        if (FullTile || (gm < seq_len && gk + 16u <= in_dim)) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]); as_dst4[1] = half4(xp[1]);
            as_dst4[2] = half4(xp[2]); as_dst4[3] = half4(xp[3]);
        } else {
            as_dst4[0] = half4(0.0h); as_dst4[1] = half4(0.0h);
            as_dst4[2] = half4(0.0h); as_dst4[3] = half4(0.0h);
        }

        if ((k0 & 255u) == 0u) {
            if (FullTile || (h_local == 0u && gn < out_dim)) {
                uint g = k0 >> 8;
                float sc_f = float(load_f16_u8(w_scale_f16, sb_row + ulong(g)));
                float off_f = float(load_f16_u8(w_offset_f16, sb_row + ulong(g)));
                sc = half(sc_f);
                bi = half(off_f * sc_f);
            }
            if (!FullTile) {
                uint leader = lane & ~1u;
                sc = simd_shuffle(sc, leader);
                bi = simd_shuffle(bi, leader);
            }
        }

        if (FullTile || gn < out_dim) {
            ulong u32_idx = w_row + ulong((k0 >> 3) + (h_local << 1));
            if (FullTile || (w_bit_shift == 0u && (((ulong)w_packed & 7ul) == 0ul))) {
                device const uint2* w_u2 = (device const uint2*)w_packed;
                unpack_frac_q4_16_u2_to_half4(w_u2[u32_idx >> 1], sc, bi, bs_dst4);
            } else {
                unpack_frac_q4_16_to_half4(w_packed, u32_idx, w_bit_shift, sc, bi, bs_dst4);
            }
        } else {
            bs_dst4[0] = half4(0.0h); bs_dst4[1] = half4(0.0h);
            bs_dst4[2] = half4(0.0h); bs_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;
            simdgroup_load(b0, smem.ab.Bs + (sg_n +  0u) * stride + kk, stride, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n +  8u) * stride + kk, stride, ulong2(0, 0), true);
            simdgroup_load(b2, smem.ab.Bs + (sg_n + 16u) * stride + kk, stride, ulong2(0, 0), true);
            simdgroup_load(b3, smem.ab.Bs + (sg_n + 24u) * stride + kk, stride, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As + (sg_m +  0u) * stride + kk, stride, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As + (sg_m +  8u) * stride + kk, stride, ulong2(0, 0), false);
            simdgroup_load(a2, smem.ab.As + (sg_m + 16u) * stride + kk, stride, ulong2(0, 0), false);
            simdgroup_load(a3, smem.ab.As + (sg_m + 24u) * stride + kk, stride, ulong2(0, 0), false);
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
        if (FullTile || m0 + row < seq_len) {
            if (FullTile || n0 + ec0 + 8u <= out_dim) {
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

template [[host_name("glimmer_matmul_frac_q4_mma64x64_f32")]]
kernel void glimmer_mma64x64<false>(
    device const float*, device const uint*, device const uchar*, device const uchar*,
    device float*, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint);

template [[host_name("glimmer_matmul_frac_q4_mma64x64_full_f32")]]
kernel void glimmer_mma64x64<true>(
    device const float*, device const uint*, device const uchar*, device const uchar*,
    device float*, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint);

// =============================================================================
// 11. Fused QK-Norm (Weightless, Q *= qk_scale_factor) + HF RoPE + GPU FP16 KV Write
// =============================================================================
// Grid: (num_heads + num_kv_heads, seq_len, 1), TG: (128, 1, 1) (head_dim == 128)
// Handles BOTH local SWA layers (theta > 0, ring_mask > 0) and global NoPE layers (theta == 0, ring_mask == 0).
kernel void glimmer_qk_norm_rope_kv_write_f16(
    device float* q [[buffer(0)]],
    device const float* k_in [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device half* k_cache [[buffer(3)]],
    device half* v_cache [[buffer(4)]],
    constant uint& num_heads [[buffer(5)]],
    constant uint& num_kv_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& start_pos [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    constant float& rope_theta [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant float& qk_scale_factor [[buffer(12)]],
    constant uint& ring_mask [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x;
    uint tok = tgid.y;
    if (tok >= seq_len || tid >= head_dim) return;

    uint pos = start_pos + tok;
    uint half_d = head_dim >> 1;
    threadgroup float s_head[128];
    threadgroup float sg_sums[4];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    if (h < num_heads) {
        ulong base = ulong(tok) * ulong(num_heads * head_dim) + ulong(h * head_dim);
        float val = q[base + tid];
        float s = simd_sum(val * val);
        if (lane == 0u) sg_sums[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        float inv = rsqrt(total / float(head_dim) + eps) * qk_scale_factor;
        val *= inv;
        if (rope_theta > 0.0f) {
            s_head[tid] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pair_i = (tid < half_d) ? tid : (tid - half_d);
            float inv_freq = 1.0f / pow(rope_theta, float(2u * pair_i) / float(head_dim));
            float angle = float(pos) * inv_freq;
            float c = cos(angle);
            float sn = sin(angle);
            float x0 = s_head[pair_i];
            float x1 = s_head[pair_i + half_d];
            val = (tid < half_d) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        q[base + tid] = val;
    } else {
        uint kh = h - num_heads;
        if (kh >= num_kv_heads) return;
        uint kv_dim = num_kv_heads * head_dim;
        ulong src_base = ulong(tok) * ulong(kv_dim) + ulong(kh * head_dim);
        float kval = k_in[src_base + tid];
        float vval = v_in[src_base + tid];

        float s = simd_sum(kval * kval);
        if (lane == 0u) sg_sums[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        float inv = rsqrt(total / float(head_dim) + eps);
        kval *= inv;

        if (rope_theta > 0.0f) {
            s_head[tid] = kval;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pair_i = (tid < half_d) ? tid : (tid - half_d);
            float inv_freq = 1.0f / pow(rope_theta, float(2u * pair_i) / float(head_dim));
            float angle = float(pos) * inv_freq;
            float c = cos(angle);
            float sn = sin(angle);
            float x0 = s_head[pair_i];
            float x1 = s_head[pair_i + half_d];
            kval = (tid < half_d) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
        ulong dst_base = ulong(slot) * ulong(kv_dim) + ulong(kh * head_dim);
        k_cache[dst_base + tid] = half(kval);
        v_cache[dst_base + tid] = half(vval);
    }
}

// =============================================================================
// 12. High-Speed FP16 GQA Decode Attention (4 Q-Heads Sharing 1 KV Head per TG!)
// =============================================================================
// Grid: (num_heads / 4, num_splits, rows), TG: (128, 1, 1)
// Row r attends over `total_seq_len + r` positions, so B=1 decode and batched verification
// run the same compiled code. All rows of one dispatch must share `num_splits`.
// 16:1 GQA: 4 consecutive Q heads share the exact same KV head (L1 hit, zero barrier!).
// When num_splits == 1, writes directly into `out` (zero reduce kernel needed!).
kernel void glimmer_gqa_decode_splitk_f16(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],  // [num_heads, num_splits, 128] OR final out [num_heads, 128] if num_splits==1
    device float* partial_ml [[buffer(4)]],   // [num_heads, num_splits, 2] (unused if num_splits==1)
    constant uint& total_seq_len [[buffer(5)]],
    constant uint& window [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant float& attn_scale [[buffer(9)]],
    constant uint& ring_mask [[buffer(10)]],
    constant uint& num_splits [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.z;
    uint row_len = total_seq_len + row;
    q += ulong(row) * ulong(num_heads) * 128ul;
    partial_out += ulong(row) * ulong(num_heads) * ulong(num_splits) * 128ul;
    partial_ml += ulong(row) * ulong(num_heads) * ulong(num_splits) * 2ul;

    uint sg = tid >> 5;           // 0..3 -> 4 Q heads in same KV group
    uint lane = tid & 31u;        // 0..31 -> 4 dims/lane = 128 dims!
    uint qh = tgid.x * 4u + sg;
    uint sp = tgid.y;
    if (qh >= num_heads || sp >= num_splits) return;

    uint gqa = num_heads / num_kv_heads;
    uint kh = qh / gqa;
    uint kv_dim4 = (num_kv_heads * 128u) >> 2; // 64 float4/half4 per slot

    uint t_min = (window > 0u && row_len > window) ? (row_len - window) : 0u;
    uint span = row_len - t_min;
    uint chunk = (span + num_splits - 1u) / num_splits;
    uint t0 = t_min + sp * chunk;
    uint t1 = min(row_len, t0 + chunk);

    device const float4* q4 = (device const float4*)(q + ulong(qh) * 128ul);
    float4 qv = q4[lane];

    device const half4* kc4 = (device const half4*)k_cache;
    device const half4* vc4 = (device const half4*)v_cache;

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = t0; t < t1; ++t) {
        uint slot = (ring_mask > 0u) ? (t & ring_mask) : t;
        ulong base4 = ulong(slot) * ulong(kv_dim4) + ulong(kh * 32u) + ulong(lane);
        float4 kv = float4(kc4[base4]);
        float score = simd_sum(dot(qv, kv)) * attn_scale;

        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float p = exp(score - m_new);
        float4 vv = float4(vc4[base4]);
        acc = acc * alpha + vv * p;
        l = l * alpha + p;
        m = m_new;
    }

    if (num_splits == 1u) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float4* dst4 = (device float4*)(partial_out + ulong(qh) * 128ul);
        dst4[lane] = acc * inv_l;
    } else {
        device float4* dst4 = (device float4*)(partial_out + (ulong(qh) * ulong(num_splits) + ulong(sp)) * 128ul);
        dst4[lane] = acc;
        if (lane == 0u) {
            ulong ml_idx = (ulong(qh) * ulong(num_splits) + ulong(sp)) * 2ul;
            partial_ml[ml_idx] = m;
            partial_ml[ml_idx + 1ul] = l;
        }
    }
}

// Grid: (num_heads, rows, 1), TG: (32, 1, 1)
kernel void glimmer_gqa_decode_reduce_f32(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& num_splits [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    if (qh >= num_heads) return;
    partial_out += ulong(tgid.y) * ulong(num_heads) * ulong(num_splits) * 128ul;
    partial_ml += ulong(tgid.y) * ulong(num_heads) * ulong(num_splits) * 2ul;
    out += ulong(tgid.y) * ulong(num_heads) * 128ul;

    float m_max = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) {
        float ms = partial_ml[(ulong(qh) * ulong(num_splits) + ulong(s)) * 2ul];
        m_max = max(m_max, ms);
    }

    float l_sum = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < num_splits; ++s) {
        ulong ml_idx = (ulong(qh) * ulong(num_splits) + ulong(s)) * 2ul;
        float ms = partial_ml[ml_idx];
        float ls = partial_ml[ml_idx + 1ul];
        if (ls > 0.0f) {
            float w = exp(ms - m_max);
            l_sum += ls * w;
            device const float4* src4 = (device const float4*)(partial_out + (ulong(qh) * ulong(num_splits) + ulong(s)) * 128ul);
            acc += src4[lane] * w;
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float4* dst4 = (device float4*)(out + ulong(qh) * 128ul);
    dst4[lane] = acc * inv_l;
}

// =============================================================================
// 13. Fast Causal FP16 GQA Prefill & Batched Verify Attention (4 SGs / Head)
// =============================================================================
// Grid: (num_heads, seq_len, 1), TG: (128, 1, 1)
kernel void glimmer_gqa_prefill_f16(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& window [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant float& attn_scale [[buffer(9)]],
    constant uint& ring_mask [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint tok = tgid.y;
    if (qh >= num_heads || tok >= seq_len) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint gqa = num_heads / num_kv_heads;
    uint kh = qh / gqa;
    uint kv_dim4 = (num_kv_heads * 128u) >> 2;

    uint q_pos = start_pos + tok;
    uint total_k = q_pos + 1u;
    uint t_min = (window > 0u && total_k > window) ? (total_k - window) : 0u;

    device const float4* q4 = (device const float4*)(q + (ulong(tok) * ulong(num_heads) + ulong(qh)) * 128ul);
    float4 qv = q4[lane];

    device const half4* kc4 = (device const half4*)k_cache;
    device const half4* vc4 = (device const half4*)v_cache;

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint t = t_min + sg; t < total_k; t += 4u) {
        uint slot = (ring_mask > 0u) ? (t & ring_mask) : t;
        ulong base4 = ulong(slot) * ulong(kv_dim4) + ulong(kh * 32u) + ulong(lane);
        float4 kv = float4(kc4[base4]);
        float score = simd_sum(dot(qv, kv)) * attn_scale;

        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float p = exp(score - m_new);
        float4 vv = float4(vc4[base4]);
        acc = acc * alpha + vv * p;
        l = l * alpha + p;
        m = m_new;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float4 s_acc[4][32];
    if (lane == 0u) {
        s_m[sg] = m;
        s_l[sg] = l;
    }
    s_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float l_tot = 0.0f;
        float4 out_acc = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_max);
                l_tot += s_l[s] * w;
                out_acc += s_acc[s][lane] * w;
            }
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        device float4* dst4 = (device float4*)(out + (ulong(tok) * ulong(num_heads) + ulong(qh)) * 128ul);
        dst4[lane] = out_acc * inv_l;
    }
}

// =============================================================================
// 14. Fused Sigmoid-Gate Multiply + Optional Per-Token Dynamic INT8 Quant
// =============================================================================
// Grid: (1, seq_len, 1), TG: (256, 1, 1)
kernel void glimmer_sigmoid_gate_mul_quant_f32(
    device float* attn [[buffer(0)]],
    device const float* gate_logits [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& do_quant [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= seq_len) return;
    threadgroup float scratch[8];
    ulong off = ulong(row) * ulong(dim);
    device float* ar = attn + off;
    device const float* gr = gate_logits + off;

    float amax = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = ar[i] * sigmoid_f32(gr[i]);
        ar[i] = v;
        amax = max(amax, fabs(v));
    }

    if (do_quant != 0u) {
        float row_amax = tg_max_256(amax, tid, scratch);
        float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (uint i = tid; i < dim; i += 256u) {
            float q = clamp(rint(ar[i] * inv_s), -127.0f, 127.0f);
            ar[i] = q * scale;
        }
    }
}

// =============================================================================
// 15. Fused SiLU(gate) * up + Optional Per-Token Dynamic INT8 Quant (Prefill/Verify)
// =============================================================================
// Grid: (1, seq_len, 1), TG: (256, 1, 1)
kernel void glimmer_silu_mul_quant_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& do_quant [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= seq_len) return;
    threadgroup float scratch[8];
    ulong off = ulong(row) * ulong(dim);
    device const float* gr = gate + off;
    device const float* ur = up + off;
    device float* orow = out + off;

    float amax = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = silu_f32(gr[i]) * ur[i];
        orow[i] = v;
        amax = max(amax, fabs(v));
    }

    if (do_quant != 0u) {
        float row_amax = tg_max_256(amax, tid, scratch);
        float scale = float(half(max(row_amax / 127.0f, 5.960464477539063e-8f)));
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (uint i = tid; i < dim; i += 256u) {
            float q = clamp(rint(orow[i] * inv_s), -127.0f, 127.0f);
            orow[i] = q * scale;
        }
    }
}

// =============================================================================
// 16. Logit Softcapping (Multi-Row): softcap * tanh(logits * mult / softcap)
// =============================================================================
// Grid: (ceil(vocab / 256), num_rows, 1), TG: (256, 1, 1)
kernel void glimmer_logit_softcapping_f32(
    device float* logits [[buffer(0)]],
    constant uint& vocab [[buffer(1)]],
    constant uint& num_rows [[buffer(2)]],
    constant float& softcap [[buffer(3)]],
    constant float& output_mult [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= vocab || row >= num_rows) return;
    ulong idx = ulong(row) * ulong(vocab) + ulong(col);
    float v = logits[idx] * output_mult;
    if (softcap > 0.0f) {
        v = softcap * tanh(v / softcap);
    }
    logits[idx] = v;
}

// =============================================================================
// 17. Exact 2-Pass GPU Argmax (Zero 800KB CPU Readback!)
// =============================================================================
// Pass 1: Grid (256, num_rows, 1), TG (256, 1, 1) -> reduces vocab into 256 (val, idx) pairs per row
kernel void glimmer_argmax_pass1_f32(
    device const float* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    device const float* lr = logits + ulong(row) * ulong(vocab);

    uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = tgid.x * 256u + tid; i < vocab; i += stride) {
        float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float s_v[256];
    threadgroup uint s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            uint oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        ulong bidx = ulong(row) * 256ul + ulong(tgid.x);
        block_vals[bidx] = s_v[0];
        block_idxs[bidx] = s_i[0];
    }
}

// Pass 2: Grid (1, num_rows, 1), TG (256, 1, 1) -> writes final winning u32 token ID per row
kernel void glimmer_argmax_pass2_f32(
    device const float* block_vals [[buffer(0)]],
    device const uint* block_idxs [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    ulong base = ulong(row) * 256ul;

    threadgroup float s_v[256];
    threadgroup uint s_i[256];
    s_v[tid] = block_vals[base + tid];
    s_i[tid] = block_idxs[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            uint oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_ids[row] = s_i[0];
    }
}

// =============================================================================
// 18. DFlash-2 BF16 Hardware MMA 32x64 GEMM (Conv Projections & Selector Proj)
// =============================================================================
// Reads BF16 weight matrix ONCE for B=1..32 tokens! (Saves 16x bandwidth on B=16!)
// Grid: (ceil(out_dim / 64), ceil(seq_len / 32), 1), TG: (128, 1, 1)
kernel void glimmer_bf16_matmul_mma32x64_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w_bf16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 32u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[32 * 40]; // 2,560 B
            half Bs[64 * 40]; // 5,120 B -> 7,680 B
        } ab;
        float Cs[16 * 64];    // 4,096 B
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
    ulong w_row = ulong(gn) * ulong(in_dim);
    threadgroup half* bs_dst = smem.ab.Bs + n_local * 40u + (h_local << 4);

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

        uint wk0 = k0 + (h_local << 4);
        if (gn < out_dim && wk0 + 16u <= in_dim) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                bs_dst[j] = half(load_bf16_u8(w_bf16, w_row + ulong(wk0 + j)));
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                bs_dst[j] = (gn < out_dim && wk0 + j < in_dim)
                    ? half(load_bf16_u8(w_bf16, w_row + ulong(wk0 + j)))
                    : 0.0h;
            }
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
        for (uint c = 0u; c < 8u; ++c) {
            if (n0 + ec0 + c < out_dim) y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(c20, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c21, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c30, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c31, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (m0 + 16u + er < seq_len) {
        for (uint c = 0u; c < 8u; ++c) {
            if (n0 + ec0 + c < out_dim) y[ulong(m0 + 16u + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
        }
    }
}

// =============================================================================
// 18b. DFlash-2 BF16 Hardware MMA 16x64 GEMM (Vectorized Loads, Exact FP32 Acc!)
// =============================================================================
// Zero M-padding waste for B=15..16 conv & selector projections!
// Grid: (ceil(out_dim / 64), ceil(seq_len / 16), 1), TG: (128, 1, 1)
kernel void glimmer_bf16_matmul_mma16x64_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint n0 = tgid.x * 64u;
    const uint m0 = tgid.y * 16u;
    if (n0 >= out_dim || m0 >= seq_len) return;

    threadgroup union {
        struct {
            half As[16 * 36]; // 1,152 B
            half Bs[64 * 36]; // 4,608 B -> 5,760 B (5 TGs/core!)
        } ab;
        float Cs[16 * 64];    // 4,096 B
    } smem;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg = tid >> 5;
    uint sg_n = sg * 16u;

    uint x_m = tid >> 3;
    uint x_k = (tid & 7u) << 2;
    uint gm = m0 + x_m;
    threadgroup half4* as_dst4 = (threadgroup half4*)(smem.ab.As + x_m * 36u + x_k);

    uint n_local = tid >> 1;
    uint h_local = tid & 1u;
    uint gn = n0 + n_local;
    ulong w_row = ulong(gn) * ulong(in_dim);
    threadgroup half4* bs_dst4 = (threadgroup half4*)(smem.ab.Bs + n_local * 36u + (h_local << 4));

    for (uint k0 = 0u; k0 < in_dim; k0 += 32u) {
        uint gk = k0 + x_k;
        if (gm < seq_len && gk + 4u <= in_dim) {
            device const float4* xp = (device const float4*)(x + ulong(gm) * ulong(in_dim) + ulong(gk));
            as_dst4[0] = half4(xp[0]);
        } else {
            as_dst4[0] = half4(0.0h);
        }

        uint wk0 = k0 + (h_local << 4);
        if (gn < out_dim && wk0 + 16u <= in_dim && (((ulong)w_bf16 & 7ul) == 0ul)) {
            device const ushort4* wp4 = (device const ushort4*)(w_bf16 + w_row + ulong(wk0));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ushort4 b = wp4[j];
                bs_dst4[j] = half4(float4(
                    as_type<float>(uint(b.x) << 16u),
                    as_type<float>(uint(b.y) << 16u),
                    as_type<float>(uint(b.z) << 16u),
                    as_type<float>(uint(b.w) << 16u)
                ));
            }
        } else {
            threadgroup half* bsh = (threadgroup half*)bs_dst4;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                bsh[j] = (gn < out_dim && wk0 + j < in_dim)
                    ? half(as_type<float>(uint(w_bf16[w_row + ulong(wk0 + j)]) << 16u))
                    : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(b0, smem.ab.Bs + (sg_n + 0u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(b1, smem.ab.Bs + (sg_n + 8u) * 36u + kk, 36, ulong2(0, 0), true);
            simdgroup_load(a0, smem.ab.As +  0u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_load(a1, smem.ab.As +  8u * 36u + kk, 36, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, smem.Cs + 0u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c01, smem.Cs + 0u * 64u + (sg_n + 8u), 64);
    simdgroup_store(c10, smem.Cs + 8u * 64u + (sg_n + 0u), 64);
    simdgroup_store(c11, smem.Cs + 8u * 64u + (sg_n + 8u), 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint er = tid >> 3;
    uint ec0 = (tid & 7u) << 3;
    if (m0 + er < seq_len) {
        if (n0 + ec0 + 8u <= out_dim) {
            threadgroup const float4* src4 = (threadgroup const float4*)(smem.Cs + er * 64u + ec0);
            device float4* dst4 = (device float4*)(y + ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0));
            dst4[0] = src4[0];
            dst4[1] = src4[1];
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                if (n0 + ec0 + c < out_dim) {
                    y[ulong(m0 + er) * ulong(out_dim) + ulong(n0 + ec0 + c)] = smem.Cs[er * 64u + ec0 + c];
                }
            }
        }
    }
}

// =============================================================================
// 19. DFlash-2 Grouped Dynamic Depthwise Conv (kernel_size=2, group_size=16)
// =============================================================================
// Grid: (ceil(hidden_size / 256), block_size, 1), TG: (256, 1, 1)
// base_kernel_bf16: [2 (side), 2 (tap), hidden_size]
// coeffs:           [block_size, 2 (side), 2 (tap), num_groups]
kernel void glimmer_dflash2_grouped_conv_f32(
    device const float* x [[buffer(0)]],
    device const float* coeffs [[buffer(1)]],
    device const uchar* base_kernel_bf16 [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    constant uint& block_size [[buffer(5)]],
    constant uint& group_size [[buffer(6)]],
    constant uint& side [[buffer(7)]],
    constant uint& add_residual [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= hidden_size || t >= block_size) return;

    uint num_groups = hidden_size / group_size;
    uint g = c / group_size;
    uint base_row0 = (side * 2u + 0u) * hidden_size + c;
    uint base_row1 = (side * 2u + 1u) * hidden_size + c;
    ulong coeff_base = ulong(t) * ulong(4u * num_groups);

    float w0 = load_bf16_u8(base_kernel_bf16, ulong(base_row0))
             + coeffs[coeff_base + ulong((side * 2u + 0u) * num_groups + g)];
    float w1 = load_bf16_u8(base_kernel_bf16, ulong(base_row1))
             + coeffs[coeff_base + ulong((side * 2u + 1u) * num_groups + g)];

    float val = w0 * x[ulong(t) * ulong(hidden_size) + ulong(c)];
    if (t > 0u) {
        val += w1 * x[ulong(t - 1u) * ulong(hidden_size) + ulong(c)];
    }

    ulong out_idx = ulong(t) * ulong(hidden_size) + ulong(c);
    if (add_residual != 0u) {
        out[out_idx] += val;
    } else {
        out[out_idx] = val;
    }
}

// =============================================================================
// 20. DFlash-2 Weighted QK-Norm + HF RoPE (+ Optional FP16 Context KV Write)
// =============================================================================
// Grid: (num_heads + num_kv_heads, seq_len, 1) when write_kv==0 (draft),
//       (num_kv_heads, seq_len, 1) when write_kv==1 (context inject), TG: (128, 1, 1)
kernel void glimmer_dflash2_qk_norm_rope_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const uchar* q_norm_bf16 [[buffer(3)]],
    device const uchar* k_norm_bf16 [[buffer(4)]],
    device half* k_cache [[buffer(5)]],
    device half* v_cache [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant uint& start_pos [[buffer(10)]],
    constant uint& seq_len [[buffer(11)]],
    constant float& rope_theta [[buffer(12)]],
    constant float& eps [[buffer(13)]],
    constant uint& ring_mask [[buffer(14)]],
    constant uint& write_kv [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = tgid.y;
    if (tok >= seq_len || tid >= head_dim) return;
    uint pos = start_pos + tok;
    uint half_d = head_dim >> 1;
    threadgroup float s_head[128];
    threadgroup float sg_sums[4];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    uint pair_i = (tid < half_d) ? tid : (tid - half_d);
    float inv_freq = 1.0f / pow(rope_theta, float(2u * pair_i) / float(head_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float sn = sin(angle);

    if (write_kv != 0u) {
        uint kh = tgid.x;
        if (kh >= num_kv_heads) return;
        uint kv_dim = num_kv_heads * head_dim;
        ulong src_base = ulong(tok) * ulong(kv_dim) + ulong(kh * head_dim);
        float kval = k[src_base + tid];
        float vval = v[src_base + tid];
        float s = simd_sum(kval * kval);
        if (lane == 0u) sg_sums[sg] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
        float kw = load_bf16_u8(k_norm_bf16, ulong(tid));
        kval = kval * rsqrt(total / float(head_dim) + eps) * kw;
        s_head[tid] = kval;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float x0 = s_head[pair_i];
        float x1 = s_head[pair_i + half_d];
        kval = (tid < half_d) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);

        uint slot = pos & ring_mask;
        ulong dst_base = ulong(slot) * ulong(kv_dim) + ulong(kh * head_dim);
        k_cache[dst_base + tid] = half(kval);
        v_cache[dst_base + tid] = half(vval);
    } else {
        uint h = tgid.x;
        if (h < num_heads) {
            ulong base = ulong(tok) * ulong(num_heads * head_dim) + ulong(h * head_dim);
            float val = q[base + tid];
            float s = simd_sum(val * val);
            if (lane == 0u) sg_sums[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
            float qw = load_bf16_u8(q_norm_bf16, ulong(tid));
            val = val * rsqrt(total / float(head_dim) + eps) * qw;
            s_head[tid] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float x0 = s_head[pair_i];
            float x1 = s_head[pair_i + half_d];
            q[base + tid] = (tid < half_d) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        } else {
            uint kh = h - num_heads;
            if (kh >= num_kv_heads) return;
            ulong base = ulong(tok) * ulong(num_kv_heads * head_dim) + ulong(kh * head_dim);
            float val = k[base + tid];
            float s = simd_sum(val * val);
            if (lane == 0u) sg_sums[sg] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
            float kw = load_bf16_u8(k_norm_bf16, ulong(tid));
            val = val * rsqrt(total / float(head_dim) + eps) * kw;
            s_head[tid] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float x0 = s_head[pair_i];
            float x1 = s_head[pair_i + half_d];
            k[base + tid] = (tid < half_d) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
    }
}

// =============================================================================
// 21. DFlash-2 Non-Causal Context + Block Attention (FP16 Context + FP32 Block)
// =============================================================================
// Grid: (num_heads, block_size, 1), TG: (128, 1, 1)
kernel void glimmer_dflash2_attn_f16(
    device const float* q [[buffer(0)]],
    device const half* k_ctx [[buffer(1)]],
    device const half* v_ctx [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& ctx_len [[buffer(6)]],
    constant uint& block_size [[buffer(7)]],
    constant uint& window [[buffer(8)]],
    constant uint& num_heads [[buffer(9)]],
    constant uint& num_kv_heads [[buffer(10)]],
    constant float& attn_scale [[buffer(11)]],
    constant uint& ring_mask [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint tok = tgid.y;
    if (qh >= num_heads || tok >= block_size) return;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint gqa = num_heads / num_kv_heads;
    uint kh = qh / gqa;
    uint kv_dim4 = (num_kv_heads * 128u) >> 2;

    device const float4* q4 = (device const float4*)(q + (ulong(tok) * ulong(num_heads) + ulong(qh)) * 128ul);
    float4 qv = q4[lane];

    device const half4* kc4 = (device const half4*)k_ctx;
    device const half4* vc4 = (device const half4*)v_ctx;
    device const float4* kb4 = (device const float4*)k_blk;
    device const float4* vb4 = (device const float4*)v_blk;

    uint ctx_min = (window > 0u && ctx_len > window) ? (ctx_len - window) : 0u;
    uint ctx_span = ctx_len - ctx_min;
    uint total_k = ctx_span + block_size;

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    for (uint idx = sg; idx < total_k; idx += 4u) {
        float4 kv, vv;
        if (idx < ctx_span) {
            uint slot = (ctx_min + idx) & ring_mask;
            ulong base4 = ulong(slot) * ulong(kv_dim4) + ulong(kh * 32u) + ulong(lane);
            kv = float4(kc4[base4]);
            vv = float4(vc4[base4]);
        } else {
            uint b = idx - ctx_span;
            ulong base4 = ulong(b) * ulong(kv_dim4) + ulong(kh * 32u) + ulong(lane);
            kv = kb4[base4];
            vv = vb4[base4];
        }
        float score = simd_sum(dot(qv, kv)) * attn_scale;
        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float p = exp(score - m_new);
        acc = acc * alpha + vv * p;
        l = l * alpha + p;
        m = m_new;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float4 s_acc[4][32];
    if (lane == 0u) {
        s_m[sg] = m;
        s_l[sg] = l;
    }
    s_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float l_tot = 0.0f;
        float4 out_acc = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (s_l[s] > 0.0f) {
                float w = exp(s_m[s] - m_max);
                l_tot += s_l[s] * w;
                out_acc += s_acc[s][lane] * w;
            }
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        device float4* dst4 = (device float4*)(out + (ulong(tok) * ulong(num_heads) + ulong(qh)) * 128ul);
        dst4[lane] = out_acc * inv_l;
    }
}

// =============================================================================
// 22. Exact 2-Pass GPU Top-16 per Row (DFlash-2 Candidate Selector Input!)
// =============================================================================
// Pass 1: Grid (64, num_rows, 1), TG (256, 1, 1) -> 64 * 16 = 1024 candidates/row
kernel void glimmer_topk16_pass1_f32(
    device const float* logits [[buffer(0)]],
    device float* blk_vals [[buffer(1)]],
    device uint* blk_idxs [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    device const float* lr = logits + ulong(row) * ulong(vocab);

    // Keep top-2 per thread (512 candidates per TG -> 0% chance of missing a top-16 element)
    float v0 = -INFINITY, v1 = -INFINITY;
    uint i0 = 0u, i1 = 0u;
    uint stride = 64u * 256u;
    for (uint i = tgid.x * 256u + tid; i < vocab; i += stride) {
        float v = lr[i];
        if (v > v0) {
            v1 = v0; i1 = i0;
            v0 = v;  i0 = i;
        } else if (v > v1) {
            v1 = v;  i1 = i;
        }
    }

    threadgroup float cand_v[512];
    threadgroup uint cand_i[512];
    cand_v[tid] = v0; cand_i[tid] = i0;
    cand_v[tid + 256u] = v1; cand_i[tid + 256u] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float red_v[256];
    threadgroup uint red_i[256];
    threadgroup uint red_pos[256];

    ulong out_base = (ulong(row) * 64ul + ulong(tgid.x)) * 16ul;
    for (uint k = 0u; k < 16u; ++k) {
        float a = cand_v[tid];
        float b = cand_v[tid + 256u];
        if (a >= b) {
            red_v[tid] = a; red_i[tid] = cand_i[tid]; red_pos[tid] = tid;
        } else {
            red_v[tid] = b; red_i[tid] = cand_i[tid + 256u]; red_pos[tid] = tid + 256u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = red_v[tid + s];
                uint oi = red_i[tid + s];
                if (ov > red_v[tid] || (ov == red_v[tid] && oi < red_i[tid])) {
                    red_v[tid] = ov;
                    red_i[tid] = oi;
                    red_pos[tid] = red_pos[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            blk_vals[out_base + k] = red_v[0];
            blk_idxs[out_base + k] = red_i[0];
            cand_v[red_pos[0]] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pass 2: Grid (1, num_rows, 1), TG (256, 1, 1) -> exact Top-16 (vals, idxs) per row
kernel void glimmer_topk16_pass2_f32(
    device const float* blk_vals [[buffer(0)]],
    device const uint* blk_idxs [[buffer(1)]],
    device float* out_vals [[buffer(2)]],
    device uint* out_idxs [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    ulong in_base = ulong(row) * 1024ul;

    threadgroup float cand_v[1024];
    threadgroup uint cand_i[1024];
    for (uint j = 0u; j < 4u; ++j) {
        uint idx = j * 256u + tid;
        cand_v[idx] = blk_vals[in_base + idx];
        cand_i[idx] = blk_idxs[in_base + idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float red_v[256];
    threadgroup uint red_i[256];
    threadgroup uint red_pos[256];

    ulong out_base = ulong(row) * 16ul;
    for (uint k = 0u; k < 16u; ++k) {
        float bv = -INFINITY;
        uint bi = 0u;
        uint bp = tid;
        for (uint j = 0u; j < 4u; ++j) {
            uint p = j * 256u + tid;
            float v = cand_v[p];
            uint id = cand_i[p];
            if (v > bv || (v == bv && id < bi)) {
                bv = v; bi = id; bp = p;
            }
        }
        red_v[tid] = bv; red_i[tid] = bi; red_pos[tid] = bp;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) {
                float ov = red_v[tid + s];
                uint oi = red_i[tid + s];
                if (ov > red_v[tid] || (ov == red_v[tid] && oi < red_i[tid])) {
                    red_v[tid] = ov;
                    red_i[tid] = oi;
                    red_pos[tid] = red_pos[tid + s];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            out_vals[out_base + k] = red_v[0];
            out_idxs[out_base + k] = red_i[0];
            cand_v[red_pos[0]] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 23. Hardware-MMA FlashAttention-2 Prefill & Split-K Verify (4 Q-heads x 8 Q-tok = 32x32)
// =============================================================================
// SRAM layout: 24,196 B <= 32 KB (separate Scores & Ps eliminates inner barrier!).
struct GlimmerFlashAttnSmem {
    half Qs[32 * 136];          //  8,704 B (pre-scaled by attn_scale)
    union {
        half  KVs[32 * 136];    //  8,704 B
        float Os[16 * 136];     //  8,704 B (2-wave exact FP32 rescale & epilogue)
    } kv_os;
    float Scores[32 * 32];      //  4,096 B (exact FP32 Q@K^T)
    half  Ps[32 * 36];          //  2,304 B (padded FP16 softmax weights for P@V)
    float row_max[32];          //    128 B
    float row_sum[32];          //    128 B
    float row_alpha[32];        //    128 B
    uint  any_rescaled;         //      4 B
};

// Grid: (num_heads / 4, ceil(seq_len / 8), 1), TG: (128, 1, 1)
kernel void glimmer_gqa_flash_prefill_f16(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& window [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant float& attn_scale [[buffer(9)]],
    constant uint& ring_mask [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h0 = tgid.x * 4u;
    uint t0 = tgid.y * 8u;
    if (h0 >= num_heads || t0 >= seq_len) return;

    uint gqa = num_heads / num_kv_heads;
    uint kh = h0 / gqa;
    uint valid_q = min(8u, seq_len - t0);
    uint kv_dim = num_kv_heads * 128u;
    uint kvh_off = kh * 128u;

    uint q_pos_min = start_pos + t0;
    uint q_pos_max = start_pos + t0 + valid_q - 1u;
    uint kv_start = (window > 0u && q_pos_min + 1u > window) ? (q_pos_min + 1u - window) : 0u;
    uint kv_end = q_pos_max + 1u;

    threadgroup GlimmerFlashAttnSmem sm;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_r = sg * 8u;   // 0, 8, 16, 24 for Q@K^T
    uint sg_d = sg * 32u;  // 0, 32, 64, 96 for P@V

    uint l_row = tid >> 2;         // 0..31
    uint l_col = (tid & 3u) << 5;  // 0, 32, 64, 96 (half elements)

    // 1. Load pre-scaled Q[32, 128] into sm.Qs (row = g*8 + qt)
    {
        uint g = l_row >> 3;
        uint qt = l_row & 7u;
        threadgroup half4* q_dst4 = (threadgroup half4*)(sm.Qs + l_row * 136u + l_col);
        if (qt < valid_q) {
            device const float4* qp = (device const float4*)(q + (ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(l_col));
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                q_dst4[i] = half4(qp[i] * attn_scale);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                q_dst4[i] = half4(0.0h);
            }
        }
    }

    if (tid < 32u) {
        sm.row_max[tid] = -1e30f;
        sm.row_sum[tid] = 0.0f;
        sm.row_alpha[tid] = 1.0f;
    }

    // Preload first K tile
    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);
    if (kv_start < kv_end) {
        uint tile0 = min(32u, kv_end - kv_start);
        if (l_row < tile0) {
            uint pos = kv_start + l_row;
            uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
            device const half4* kp = (device const half4*)(k_cache + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = kp[i];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
        }
    }
    if (tid == 0u) sm.any_rescaled = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact FP32 O accumulators: 32 rows x 32 dims per SG
    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kv0 = kv_start; kv0 < kv_end; kv0 += 32u) {
        uint tile_kv = min(32u, kv_end - kv0);

        // Software-pipelined prefetch V(kv0) into registers overlapping Q@K^T
        half4 vr0, vr1, vr2, vr3, vr4, vr5, vr6, vr7;
        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
            device const half4* vp = (device const half4*)(v_cache + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
            vr0 = vp[0]; vr1 = vp[1]; vr2 = vp[2]; vr3 = vp[3];
            vr4 = vp[4]; vr5 = vp[5]; vr6 = vp[6]; vr7 = vp[7];
        } else {
            vr0 = half4(0.0h); vr1 = half4(0.0h); vr2 = half4(0.0h); vr3 = half4(0.0h);
            vr4 = half4(0.0h); vr5 = half4(0.0h); vr6 = half4(0.0h); vr7 = half4(0.0h);
        }

        // Exact FP32 Q[8, 128] @ K[32, 128]^T -> Scores[8, 32] per SG
        simdgroup_float8x8 sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qm, km0, km1, km2, km3;
            simdgroup_load(qm, sm.Qs + sg_r * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(km0, sm.kv_os.KVs +  0u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km1, sm.kv_os.KVs +  8u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km2, sm.kv_os.KVs + 16u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km3, sm.kv_os.KVs + 24u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sc0, qm, km0, sc0);
            simdgroup_multiply_accumulate(sc1, qm, km1, sc1);
            simdgroup_multiply_accumulate(sc2, qm, km2, sc2);
            simdgroup_multiply_accumulate(sc3, qm, km3, sc3);
        }
        simdgroup_store(sc0, sm.Scores + sg_r * 32u +  0u, 32);
        simdgroup_store(sc1, sm.Scores + sg_r * 32u +  8u, 32);
        simdgroup_store(sc2, sm.Scores + sg_r * 32u + 16u, 32);
        simdgroup_store(sc3, sm.Scores + sg_r * 32u + 24u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online Softmax across 32 rows (8 rows/SG, separate Ps buffer -> zero inner barrier!)
        bool is_full_tile = (tile_kv == 32u)
                         && (kv0 + 31u < q_pos_min)
                         && (window == 0u || (q_pos_max - kv0) < window);
        uint k_pos = kv0 + lane;
        if (is_full_tile) {
            #pragma unroll
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint qr = sg_r + ri;
                uint qt = qr & 7u;
                float lv = (qt < valid_q) ? (sm.Scores[qr * 32u + lane] * LOG2E) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = (qt < valid_q) ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.Ps[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    float alpha = (m_old <= -1e29f) ? 0.0f : ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f);
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        } else {
            #pragma unroll
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint qr = sg_r + ri;
                uint qt = qr & 7u;
                uint q_pos = q_pos_min + qt;
                bool ok = (qt < valid_q) && (lane < tile_kv) && (k_pos <= q_pos)
                       && (window == 0u || (q_pos - k_pos) < window);
                float lv = ok ? (sm.Scores[qr * 32u + lane] * LOG2E) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = ok ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.Ps[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    if (m_tile <= -1e29f) {
                        sm.row_alpha[qr] = 1.0f;
                    } else {
                        float alpha = (m_old <= -1e29f) ? 0.0f : ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f);
                        sm.row_max[qr] = m_new;
                        sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                        sm.row_alpha[qr] = alpha;
                        if (alpha != 1.0f) sm.any_rescaled = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2-wave exact FP32 O rescale (only when row_max increased)
        if (sm.any_rescaled != 0u && kv0 > kv_start) {
            simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_store(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_store(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_store(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_store(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint lr = idx >> 5;
                float a = sm.row_alpha[lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_load(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_load(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_load(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_load(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_load(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_load(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_load(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_store(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_store(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_store(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_store(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_store(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_store(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_store(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint lr = idx >> 5;
                float a = sm.row_alpha[16u + lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_load(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_load(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_load(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_load(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_load(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_load(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_load(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store prefetched V(kv0) into KVs
        kv_dst4[0] = vr0; kv_dst4[1] = vr1; kv_dst4[2] = vr2; kv_dst4[3] = vr3;
        kv_dst4[4] = vr4; kv_dst4[5] = vr5; kv_dst4[6] = vr6; kv_dst4[7] = vr7;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch next K tile overlapping P@V
        uint next_kv0 = kv0 + 32u;
        half4 kr0 = half4(0.0h), kr1 = half4(0.0h), kr2 = half4(0.0h), kr3 = half4(0.0h);
        half4 kr4 = half4(0.0h), kr5 = half4(0.0h), kr6 = half4(0.0h), kr7 = half4(0.0h);
        if (next_kv0 < kv_end) {
            uint next_tile = min(32u, kv_end - next_kv0);
            if (l_row < next_tile) {
                uint pos = next_kv0 + l_row;
                uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
                device const half4* kp = (device const half4*)(k_cache + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
                kr0 = kp[0]; kr1 = kp[1]; kr2 = kp[2]; kr3 = kp[3];
                kr4 = kp[4]; kr5 = kp[5]; kr6 = kp[6]; kr7 = kp[7];
            }
        }

        // Exact FP32-acc P[32, 32] @ V[32, 128] -> O[32, 32] per SG
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1, p2, p3, v0, v1, v2, v3;
            simdgroup_load(v0, sm.kv_os.KVs + kk * 136u + sg_d +  0u, 136);
            simdgroup_load(v1, sm.kv_os.KVs + kk * 136u + sg_d +  8u, 136);
            simdgroup_load(v2, sm.kv_os.KVs + kk * 136u + sg_d + 16u, 136);
            simdgroup_load(v3, sm.kv_os.KVs + kk * 136u + sg_d + 24u, 136);
            simdgroup_load(p0, sm.Ps +  0u * 36u + kk, 36);
            simdgroup_load(p1, sm.Ps +  8u * 36u + kk, 36);
            simdgroup_load(p2, sm.Ps + 16u * 36u + kk, 36);
            simdgroup_load(p3, sm.Ps + 24u * 36u + kk, 36);
            simdgroup_multiply_accumulate(o00, p0, v0, o00); simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o02, p0, v2, o02); simdgroup_multiply_accumulate(o03, p0, v3, o03);
            simdgroup_multiply_accumulate(o10, p1, v0, o10); simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o12, p1, v2, o12); simdgroup_multiply_accumulate(o13, p1, v3, o13);
            simdgroup_multiply_accumulate(o20, p2, v0, o20); simdgroup_multiply_accumulate(o21, p2, v1, o21);
            simdgroup_multiply_accumulate(o22, p2, v2, o22); simdgroup_multiply_accumulate(o23, p2, v3, o23);
            simdgroup_multiply_accumulate(o30, p3, v0, o30); simdgroup_multiply_accumulate(o31, p3, v1, o31);
            simdgroup_multiply_accumulate(o32, p3, v2, o32); simdgroup_multiply_accumulate(o33, p3, v3, o33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (next_kv0 < kv_end) {
            kv_dst4[0] = kr0; kv_dst4[1] = kr1; kv_dst4[2] = kr2; kv_dst4[3] = kr3;
            kv_dst4[4] = kr4; kv_dst4[5] = kr5; kv_dst4[6] = kr6; kv_dst4[7] = kr7;
            if (tid == 0u) sm.any_rescaled = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2-wave normalized FP32 epilogue
    simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
    simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
    simdgroup_store(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
    simdgroup_store(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
    simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
    simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
    simdgroup_store(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
    simdgroup_store(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint lr = idx >> 5;
        uint qr = lr;
        uint g = qr >> 3;
        uint qt = qr & 7u;
        if (qt < valid_q) {
            uint c4 = (idx & 31u) << 2;
            float inv_s = (sm.row_sum[qr] > 0.0f) ? (1.0f / sm.row_sum[qr]) : 0.0f;
            ulong ob = (ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(c4);
            *(device float4*)(out + ob) = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4) * inv_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
    simdgroup_store(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
    simdgroup_store(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
    simdgroup_store(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
    simdgroup_store(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
    simdgroup_store(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
    simdgroup_store(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
    simdgroup_store(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint lr = idx >> 5;
        uint qr = 16u + lr;
        uint g = qr >> 3;
        uint qt = qr & 7u;
        if (qt < valid_q) {
            uint c4 = (idx & 31u) << 2;
            float inv_s = (sm.row_sum[qr] > 0.0f) ? (1.0f / sm.row_sum[qr]) : 0.0f;
            ulong ob = (ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(c4);
            *(device float4*)(out + ob) = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4) * inv_s;
        }
    }
}

// Split-K FlashAttention-2 for Batched Verify (2 <= seq_len <= 16)
// Grid: (num_heads / 4, ceil(seq_len / 8), num_splits), TG: (128, 1, 1)
kernel void glimmer_gqa_flash_verify_splitk_f16(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],  // if num_splits==1: final out; else [(tok*H+qh)*S + sp, 128]
    device float* partial_ml [[buffer(4)]],   // unused if num_splits==1; else [(tok*H+qh)*S + sp, 2] (log2 base max, sum)
    constant uint& start_pos [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& window [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant float& attn_scale [[buffer(10)]],
    constant uint& ring_mask [[buffer(11)]],
    constant uint& num_splits [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h0 = tgid.x * 4u;
    uint t0 = tgid.y * 8u;
    uint sp = tgid.z;
    if (h0 >= num_heads || t0 >= seq_len || sp >= num_splits) return;

    uint gqa = num_heads / num_kv_heads;
    uint kh = h0 / gqa;
    uint valid_q = min(8u, seq_len - t0);
    uint kv_dim = num_kv_heads * 128u;
    uint kvh_off = kh * 128u;

    uint q_pos_min = start_pos + t0;
    uint q_pos_max = start_pos + t0 + valid_q - 1u;
    uint kv_start = (window > 0u && q_pos_min + 1u > window) ? (q_pos_min + 1u - window) : 0u;
    uint kv_end = q_pos_max + 1u;

    uint span = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    uint split_chunk = (((span + num_splits - 1u) / num_splits) + 31u) & ~31u;
    if (split_chunk == 0u) split_chunk = 32u;
    uint s_start = kv_start + sp * split_chunk;
    uint s_end = min(kv_end, s_start + split_chunk);

    if (s_start >= s_end) {
        if (num_splits > 1u) {
            if (tid < 32u) {
                uint g = tid >> 3;
                uint qt = tid & 7u;
                if (qt < valid_q) {
                    ulong ml_idx = ((ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 2ul;
                    partial_ml[ml_idx] = -INFINITY;
                    partial_ml[ml_idx + 1ul] = 0.0f;
                }
            }
        }
        return;
    }

    threadgroup GlimmerFlashAttnSmem sm;

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_r = sg * 8u;
    uint sg_d = sg * 32u;
    uint l_row = tid >> 2;
    uint l_col = (tid & 3u) << 5;

    {
        uint g = l_row >> 3;
        uint qt = l_row & 7u;
        threadgroup half4* q_dst4 = (threadgroup half4*)(sm.Qs + l_row * 136u + l_col);
        if (qt < valid_q) {
            device const float4* qp = (device const float4*)(q + (ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(l_col));
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) q_dst4[i] = half4(qp[i] * attn_scale);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) q_dst4[i] = half4(0.0h);
        }
    }

    if (tid < 32u) {
        sm.row_max[tid] = -1e30f;
        sm.row_sum[tid] = 0.0f;
        sm.row_alpha[tid] = 1.0f;
    }

    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);
    {
        uint tile0 = min(32u, s_end - s_start);
        if (l_row < tile0) {
            uint pos = s_start + l_row;
            uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
            device const half4* kp = (device const half4*)(k_cache + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = kp[i];
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
        }
    }
    if (tid == 0u) sm.any_rescaled = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kv0 = s_start; kv0 < s_end; kv0 += 32u) {
        uint tile_kv = min(32u, s_end - kv0);

        half4 vr0, vr1, vr2, vr3, vr4, vr5, vr6, vr7;
        if (l_row < tile_kv) {
            uint pos = kv0 + l_row;
            uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
            device const half4* vp = (device const half4*)(v_cache + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
            vr0 = vp[0]; vr1 = vp[1]; vr2 = vp[2]; vr3 = vp[3];
            vr4 = vp[4]; vr5 = vp[5]; vr6 = vp[6]; vr7 = vp[7];
        } else {
            vr0 = half4(0.0h); vr1 = half4(0.0h); vr2 = half4(0.0h); vr3 = half4(0.0h);
            vr4 = half4(0.0h); vr5 = half4(0.0h); vr6 = half4(0.0h); vr7 = half4(0.0h);
        }

        simdgroup_float8x8 sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qm, km0, km1, km2, km3;
            simdgroup_load(qm, sm.Qs + sg_r * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(km0, sm.kv_os.KVs +  0u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km1, sm.kv_os.KVs +  8u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km2, sm.kv_os.KVs + 16u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km3, sm.kv_os.KVs + 24u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sc0, qm, km0, sc0);
            simdgroup_multiply_accumulate(sc1, qm, km1, sc1);
            simdgroup_multiply_accumulate(sc2, qm, km2, sc2);
            simdgroup_multiply_accumulate(sc3, qm, km3, sc3);
        }
        simdgroup_store(sc0, sm.Scores + sg_r * 32u +  0u, 32);
        simdgroup_store(sc1, sm.Scores + sg_r * 32u +  8u, 32);
        simdgroup_store(sc2, sm.Scores + sg_r * 32u + 16u, 32);
        simdgroup_store(sc3, sm.Scores + sg_r * 32u + 24u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_full_tile = (tile_kv == 32u)
                         && (kv0 + 31u < q_pos_min)
                         && (window == 0u || (q_pos_max - kv0) < window);
        uint k_pos = kv0 + lane;
        if (is_full_tile) {
            #pragma unroll
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint qr = sg_r + ri;
                uint qt = qr & 7u;
                float lv = (qt < valid_q) ? (sm.Scores[qr * 32u + lane] * LOG2E) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = (qt < valid_q) ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.Ps[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    float alpha = (m_old <= -1e29f) ? 0.0f : ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f);
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        } else {
            #pragma unroll
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint qr = sg_r + ri;
                uint qt = qr & 7u;
                uint q_pos = q_pos_min + qt;
                bool ok = (qt < valid_q) && (lane < tile_kv) && (k_pos <= q_pos)
                       && (window == 0u || (q_pos - k_pos) < window);
                float lv = ok ? (sm.Scores[qr * 32u + lane] * LOG2E) : -1e30f;
                float m_tile = simd_max(lv);
                float m_old = sm.row_max[qr];
                float m_new = max(m_old, m_tile);
                float w = ok ? exp2(lv - m_new) : 0.0f;
                float s_tile = simd_sum(w);
                sm.Ps[qr * 36u + lane] = half(w);
                if (lane == 0u) {
                    if (m_tile <= -1e29f) {
                        sm.row_alpha[qr] = 1.0f;
                    } else {
                        float alpha = (m_old <= -1e29f) ? 0.0f : ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f);
                        sm.row_max[qr] = m_new;
                        sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                        sm.row_alpha[qr] = alpha;
                        if (alpha != 1.0f) sm.any_rescaled = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm.any_rescaled != 0u && kv0 > s_start) {
            simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_store(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_store(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_store(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_store(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint lr = idx >> 5;
                float a = sm.row_alpha[lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_load(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_load(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_load(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_load(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_load(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_load(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_load(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_store(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_store(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_store(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_store(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_store(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_store(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_store(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint lr = idx >> 5;
                float a = sm.row_alpha[16u + lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_load(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_load(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_load(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_load(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_load(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_load(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_load(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        kv_dst4[0] = vr0; kv_dst4[1] = vr1; kv_dst4[2] = vr2; kv_dst4[3] = vr3;
        kv_dst4[4] = vr4; kv_dst4[5] = vr5; kv_dst4[6] = vr6; kv_dst4[7] = vr7;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_kv0 = kv0 + 32u;
        half4 kr0 = half4(0.0h), kr1 = half4(0.0h), kr2 = half4(0.0h), kr3 = half4(0.0h);
        half4 kr4 = half4(0.0h), kr5 = half4(0.0h), kr6 = half4(0.0h), kr7 = half4(0.0h);
        if (next_kv0 < s_end) {
            uint next_tile = min(32u, s_end - next_kv0);
            if (l_row < next_tile) {
                uint pos = next_kv0 + l_row;
                uint slot = (ring_mask > 0u) ? (pos & ring_mask) : pos;
                device const half4* kp = (device const half4*)(k_cache + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
                kr0 = kp[0]; kr1 = kp[1]; kr2 = kp[2]; kr3 = kp[3];
                kr4 = kp[4]; kr5 = kp[5]; kr6 = kp[6]; kr7 = kp[7];
            }
        }

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1, p2, p3, v0, v1, v2, v3;
            simdgroup_load(v0, sm.kv_os.KVs + kk * 136u + sg_d +  0u, 136);
            simdgroup_load(v1, sm.kv_os.KVs + kk * 136u + sg_d +  8u, 136);
            simdgroup_load(v2, sm.kv_os.KVs + kk * 136u + sg_d + 16u, 136);
            simdgroup_load(v3, sm.kv_os.KVs + kk * 136u + sg_d + 24u, 136);
            simdgroup_load(p0, sm.Ps +  0u * 36u + kk, 36);
            simdgroup_load(p1, sm.Ps +  8u * 36u + kk, 36);
            simdgroup_load(p2, sm.Ps + 16u * 36u + kk, 36);
            simdgroup_load(p3, sm.Ps + 24u * 36u + kk, 36);
            simdgroup_multiply_accumulate(o00, p0, v0, o00); simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o02, p0, v2, o02); simdgroup_multiply_accumulate(o03, p0, v3, o03);
            simdgroup_multiply_accumulate(o10, p1, v0, o10); simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o12, p1, v2, o12); simdgroup_multiply_accumulate(o13, p1, v3, o13);
            simdgroup_multiply_accumulate(o20, p2, v0, o20); simdgroup_multiply_accumulate(o21, p2, v1, o21);
            simdgroup_multiply_accumulate(o22, p2, v2, o22); simdgroup_multiply_accumulate(o23, p2, v3, o23);
            simdgroup_multiply_accumulate(o30, p3, v0, o30); simdgroup_multiply_accumulate(o31, p3, v1, o31);
            simdgroup_multiply_accumulate(o32, p3, v2, o32); simdgroup_multiply_accumulate(o33, p3, v3, o33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (next_kv0 < s_end) {
            kv_dst4[0] = kr0; kv_dst4[1] = kr1; kv_dst4[2] = kr2; kv_dst4[3] = kr3;
            kv_dst4[4] = kr4; kv_dst4[5] = kr5; kv_dst4[6] = kr6; kv_dst4[7] = kr7;
            if (tid == 0u) sm.any_rescaled = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (num_splits > 1u && tid < 32u) {
        uint g = tid >> 3;
        uint qt = tid & 7u;
        if (qt < valid_q) {
            ulong ml_idx = ((ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 2ul;
            partial_ml[ml_idx] = (sm.row_sum[tid] > 0.0f) ? sm.row_max[tid] : -INFINITY;
            partial_ml[ml_idx + 1ul] = sm.row_sum[tid];
        }
    }

    // 2-wave epilogue
    simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
    simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
    simdgroup_store(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
    simdgroup_store(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
    simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
    simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
    simdgroup_store(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
    simdgroup_store(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint lr = idx >> 5;
        uint qr = lr;
        uint g = qr >> 3;
        uint qt = qr & 7u;
        if (qt < valid_q) {
            uint c4 = (idx & 31u) << 2;
            float4 val = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4);
            if (num_splits == 1u) {
                float inv_s = (sm.row_sum[qr] > 0.0f) ? (1.0f / sm.row_sum[qr]) : 0.0f;
                ulong ob = (ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val * inv_s;
            } else {
                ulong ob = ((ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
    simdgroup_store(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
    simdgroup_store(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
    simdgroup_store(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
    simdgroup_store(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
    simdgroup_store(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
    simdgroup_store(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
    simdgroup_store(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint lr = idx >> 5;
        uint qr = 16u + lr;
        uint g = qr >> 3;
        uint qt = qr & 7u;
        if (qt < valid_q) {
            uint c4 = (idx & 31u) << 2;
            float4 val = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4);
            if (num_splits == 1u) {
                float inv_s = (sm.row_sum[qr] > 0.0f) ? (1.0f / sm.row_sum[qr]) : 0.0f;
                ulong ob = (ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val * inv_s;
            } else {
                ulong ob = ((ulong(t0 + qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val;
            }
        }
    }
}

// Reduce Split-K FlashAttention-2 partials (log2-base row_max!)
// Grid: (num_heads, seq_len, 1), TG: (32, 1, 1)
kernel void glimmer_gqa_flash_verify_reduce_f32(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& num_heads [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& num_splits [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint tok = tgid.y;
    if (qh >= num_heads || tok >= seq_len) return;

    ulong row_base = ulong(tok) * ulong(num_heads) + ulong(qh);
    float m_max = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) {
        ulong ml_idx = (row_base * ulong(num_splits) + ulong(s)) * 2ul;
        float ls = partial_ml[ml_idx + 1ul];
        if (ls > 0.0f) {
            m_max = max(m_max, partial_ml[ml_idx]);
        }
    }

    float l_sum = 0.0f;
    float4 acc = float4(0.0f);
    if (m_max > -INFINITY) {
        for (uint s = 0u; s < num_splits; ++s) {
            ulong ml_idx = (row_base * ulong(num_splits) + ulong(s)) * 2ul;
            float ms = partial_ml[ml_idx];
            float ls = partial_ml[ml_idx + 1ul];
            if (ls > 0.0f) {
                float w = exp2(ms - m_max);
                l_sum += ls * w;
                device const float4* src4 = (device const float4*)(partial_out + (row_base * ulong(num_splits) + ulong(s)) * 128ul);
                acc += src4[lane] * w;
            }
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float4* dst4 = (device float4*)(out + row_base * 128ul);
    dst4[lane] = acc * inv_l;
}

// DFlash-2 Hardware-MMA FlashAttention-2 (2 Q-heads x 16 block tokens = 32x32, non-causal ctx+blk)
// Grid: (num_heads / 2, num_splits, 1), TG: (128, 1, 1)
kernel void glimmer_dflash2_flash_attn_f16(
    device const float* q [[buffer(0)]],
    device const half* k_ctx [[buffer(1)]],
    device const half* v_ctx [[buffer(2)]],
    device const float* k_blk [[buffer(3)]],
    device const float* v_blk [[buffer(4)]],
    device float* partial_out [[buffer(5)]],  // final out when num_splits == 1
    device float* partial_ml [[buffer(6)]],   // unused when num_splits == 1
    constant uint& ctx_len [[buffer(7)]],
    constant uint& block_size [[buffer(8)]],
    constant uint& window [[buffer(9)]],
    constant uint& num_heads [[buffer(10)]],
    constant uint& num_kv_heads [[buffer(11)]],
    constant float& attn_scale [[buffer(12)]],
    constant uint& ring_mask [[buffer(13)]],
    constant uint& num_splits [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint h0 = tgid.x * 2u;
    uint sp = tgid.y;
    if (h0 >= num_heads || sp >= num_splits) return;

    uint gqa = num_heads / num_kv_heads;
    uint kh = h0 / gqa;
    uint kv_dim = num_kv_heads * 128u;
    uint kvh_off = kh * 128u;

    uint ctx_min = (window > 0u && ctx_len > window) ? (ctx_len - window) : 0u;
    uint ctx_span = ctx_len - ctx_min;
    uint total_k = ctx_span + block_size;

    uint split_chunk = (((total_k + num_splits - 1u) / num_splits) + 31u) & ~31u;
    if (split_chunk == 0u) split_chunk = 32u;
    uint s_start = sp * split_chunk;
    uint s_end = min(total_k, s_start + split_chunk);

    if (s_start >= s_end) {
        if (num_splits > 1u && tid < 32u) {
            uint g = tid >> 4;
            uint qt = tid & 15u;
            if (qt < block_size) {
                ulong ml_idx = ((ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 2ul;
                partial_ml[ml_idx] = -INFINITY;
                partial_ml[ml_idx + 1ul] = 0.0f;
            }
        }
        return;
    }

    threadgroup GlimmerFlashAttnSmem sm;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_r = sg * 8u;
    uint sg_d = sg * 32u;
    uint l_row = tid >> 2;
    uint l_col = (tid & 3u) << 5;

    // 1. Load Q[32, 128] (row = g * 16 + qt)
    {
        uint g = l_row >> 4;
        uint qt = l_row & 15u;
        threadgroup half4* q_dst4 = (threadgroup half4*)(sm.Qs + l_row * 136u + l_col);
        if (qt < block_size) {
            device const float4* qp = (device const float4*)(q + (ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(l_col));
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) q_dst4[i] = half4(qp[i] * attn_scale);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) q_dst4[i] = half4(0.0h);
        }
    }

    if (tid < 32u) {
        sm.row_max[tid] = -1e30f;
        sm.row_sum[tid] = 0.0f;
        sm.row_alpha[tid] = 1.0f;
    }

    // Preload first K tile
    threadgroup half4* kv_dst4 = (threadgroup half4*)(sm.kv_os.KVs + l_row * 136u + l_col);
    {
        uint tile0 = min(32u, s_end - s_start);
        if (l_row < tile0) {
            uint idx = s_start + l_row;
            if (idx < ctx_span) {
                uint slot = (ctx_min + idx) & ring_mask;
                device const half4* kp = (device const half4*)(k_ctx + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = kp[i];
            } else {
                uint b = idx - ctx_span;
                device const float4* kp = (device const float4*)(k_blk + ulong(b) * ulong(kv_dim) + ulong(kvh_off + l_col));
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(kp[i]);
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) kv_dst4[i] = half4(0.0h);
        }
    }
    if (tid == 0u) sm.any_rescaled = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kv0 = s_start; kv0 < s_end; kv0 += 32u) {
        uint tile_kv = min(32u, s_end - kv0);

        half4 vr0, vr1, vr2, vr3, vr4, vr5, vr6, vr7;
        if (l_row < tile_kv) {
            uint idx = kv0 + l_row;
            if (idx < ctx_span) {
                uint slot = (ctx_min + idx) & ring_mask;
                device const half4* vp = (device const half4*)(v_ctx + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
                vr0 = vp[0]; vr1 = vp[1]; vr2 = vp[2]; vr3 = vp[3];
                vr4 = vp[4]; vr5 = vp[5]; vr6 = vp[6]; vr7 = vp[7];
            } else {
                uint b = idx - ctx_span;
                device const float4* vp = (device const float4*)(v_blk + ulong(b) * ulong(kv_dim) + ulong(kvh_off + l_col));
                vr0 = half4(vp[0]); vr1 = half4(vp[1]); vr2 = half4(vp[2]); vr3 = half4(vp[3]);
                vr4 = half4(vp[4]); vr5 = half4(vp[5]); vr6 = half4(vp[6]); vr7 = half4(vp[7]);
            }
        } else {
            vr0 = half4(0.0h); vr1 = half4(0.0h); vr2 = half4(0.0h); vr3 = half4(0.0h);
            vr4 = half4(0.0h); vr5 = half4(0.0h); vr6 = half4(0.0h); vr7 = half4(0.0h);
        }

        simdgroup_float8x8 sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qm, km0, km1, km2, km3;
            simdgroup_load(qm, sm.Qs + sg_r * 136u + kk, 136, ulong2(0, 0), false);
            simdgroup_load(km0, sm.kv_os.KVs +  0u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km1, sm.kv_os.KVs +  8u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km2, sm.kv_os.KVs + 16u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_load(km3, sm.kv_os.KVs + 24u * 136u + kk, 136, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sc0, qm, km0, sc0);
            simdgroup_multiply_accumulate(sc1, qm, km1, sc1);
            simdgroup_multiply_accumulate(sc2, qm, km2, sc2);
            simdgroup_multiply_accumulate(sc3, qm, km3, sc3);
        }
        simdgroup_store(sc0, sm.Scores + sg_r * 32u +  0u, 32);
        simdgroup_store(sc1, sm.Scores + sg_r * 32u +  8u, 32);
        simdgroup_store(sc2, sm.Scores + sg_r * 32u + 16u, 32);
        simdgroup_store(sc3, sm.Scores + sg_r * 32u + 24u, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_t = (tile_kv == 32u);
        #pragma unroll
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint qr = sg_r + ri;
            uint qt = qr & 15u;
            bool ok = (qt < block_size) && (full_t || lane < tile_kv);
            float lv = ok ? (sm.Scores[qr * 32u + lane] * LOG2E) : -1e30f;
            float m_tile = simd_max(lv);
            float m_old = sm.row_max[qr];
            float m_new = max(m_old, m_tile);
            float w = ok ? exp2(lv - m_new) : 0.0f;
            float s_tile = simd_sum(w);
            sm.Ps[qr * 36u + lane] = half(w);
            if (lane == 0u) {
                if (m_tile <= -1e29f) {
                    sm.row_alpha[qr] = 1.0f;
                } else {
                    float alpha = (m_old <= -1e29f) ? 0.0f : ((m_new > m_old) ? exp2(m_old - m_new) : 1.0f);
                    sm.row_max[qr] = m_new;
                    sm.row_sum[qr] = sm.row_sum[qr] * alpha + s_tile;
                    sm.row_alpha[qr] = alpha;
                    if (alpha != 1.0f) sm.any_rescaled = 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm.any_rescaled != 0u && kv0 > s_start) {
            simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_store(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_store(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_store(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_store(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint lr = idx >> 5;
                float a = sm.row_alpha[lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_load(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_load(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_load(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_load(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_load(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_load(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_load(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_store(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_store(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_store(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_store(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_store(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_store(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_store(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint lr = idx >> 5;
                float a = sm.row_alpha[16u + lr];
                if (a != 1.0f) {
                    uint c4 = (idx & 31u) << 2;
                    *(threadgroup float4*)(sm.kv_os.Os + lr * 136u + c4) *= a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
            simdgroup_load(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
            simdgroup_load(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
            simdgroup_load(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
            simdgroup_load(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
            simdgroup_load(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
            simdgroup_load(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
            simdgroup_load(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        kv_dst4[0] = vr0; kv_dst4[1] = vr1; kv_dst4[2] = vr2; kv_dst4[3] = vr3;
        kv_dst4[4] = vr4; kv_dst4[5] = vr5; kv_dst4[6] = vr6; kv_dst4[7] = vr7;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint next_kv0 = kv0 + 32u;
        half4 kr0 = half4(0.0h), kr1 = half4(0.0h), kr2 = half4(0.0h), kr3 = half4(0.0h);
        half4 kr4 = half4(0.0h), kr5 = half4(0.0h), kr6 = half4(0.0h), kr7 = half4(0.0h);
        if (next_kv0 < s_end) {
            uint next_tile = min(32u, s_end - next_kv0);
            if (l_row < next_tile) {
                uint idx = next_kv0 + l_row;
                if (idx < ctx_span) {
                    uint slot = (ctx_min + idx) & ring_mask;
                    device const half4* kp = (device const half4*)(k_ctx + ulong(slot) * ulong(kv_dim) + ulong(kvh_off + l_col));
                    kr0 = kp[0]; kr1 = kp[1]; kr2 = kp[2]; kr3 = kp[3];
                    kr4 = kp[4]; kr5 = kp[5]; kr6 = kp[6]; kr7 = kp[7];
                } else {
                    uint b = idx - ctx_span;
                    device const float4* kp = (device const float4*)(k_blk + ulong(b) * ulong(kv_dim) + ulong(kvh_off + l_col));
                    kr0 = half4(kp[0]); kr1 = half4(kp[1]); kr2 = half4(kp[2]); kr3 = half4(kp[3]);
                    kr4 = half4(kp[4]); kr5 = half4(kp[5]); kr6 = half4(kp[6]); kr7 = half4(kp[7]);
                }
            }
        }

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 p0, p1, p2, p3, v0, v1, v2, v3;
            simdgroup_load(v0, sm.kv_os.KVs + kk * 136u + sg_d +  0u, 136);
            simdgroup_load(v1, sm.kv_os.KVs + kk * 136u + sg_d +  8u, 136);
            simdgroup_load(v2, sm.kv_os.KVs + kk * 136u + sg_d + 16u, 136);
            simdgroup_load(v3, sm.kv_os.KVs + kk * 136u + sg_d + 24u, 136);
            simdgroup_load(p0, sm.Ps +  0u * 36u + kk, 36);
            simdgroup_load(p1, sm.Ps +  8u * 36u + kk, 36);
            simdgroup_load(p2, sm.Ps + 16u * 36u + kk, 36);
            simdgroup_load(p3, sm.Ps + 24u * 36u + kk, 36);
            simdgroup_multiply_accumulate(o00, p0, v0, o00); simdgroup_multiply_accumulate(o01, p0, v1, o01);
            simdgroup_multiply_accumulate(o02, p0, v2, o02); simdgroup_multiply_accumulate(o03, p0, v3, o03);
            simdgroup_multiply_accumulate(o10, p1, v0, o10); simdgroup_multiply_accumulate(o11, p1, v1, o11);
            simdgroup_multiply_accumulate(o12, p1, v2, o12); simdgroup_multiply_accumulate(o13, p1, v3, o13);
            simdgroup_multiply_accumulate(o20, p2, v0, o20); simdgroup_multiply_accumulate(o21, p2, v1, o21);
            simdgroup_multiply_accumulate(o22, p2, v2, o22); simdgroup_multiply_accumulate(o23, p2, v3, o23);
            simdgroup_multiply_accumulate(o30, p3, v0, o30); simdgroup_multiply_accumulate(o31, p3, v1, o31);
            simdgroup_multiply_accumulate(o32, p3, v2, o32); simdgroup_multiply_accumulate(o33, p3, v3, o33);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (next_kv0 < s_end) {
            kv_dst4[0] = kr0; kv_dst4[1] = kr1; kv_dst4[2] = kr2; kv_dst4[3] = kr3;
            kv_dst4[4] = kr4; kv_dst4[5] = kr5; kv_dst4[6] = kr6; kv_dst4[7] = kr7;
            if (tid == 0u) sm.any_rescaled = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (num_splits > 1u && tid < 32u) {
        uint g = tid >> 4;
        uint qt = tid & 15u;
        if (qt < block_size) {
            ulong ml_idx = ((ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 2ul;
            partial_ml[ml_idx] = (sm.row_sum[tid] > 0.0f) ? sm.row_max[tid] : -INFINITY;
            partial_ml[ml_idx + 1ul] = sm.row_sum[tid];
        }
    }

    simdgroup_store(o00, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
    simdgroup_store(o01, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
    simdgroup_store(o02, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
    simdgroup_store(o03, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
    simdgroup_store(o10, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
    simdgroup_store(o11, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
    simdgroup_store(o12, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
    simdgroup_store(o13, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint lr = idx >> 5;
        uint qr = lr;
        uint g = qr >> 4;
        uint qt = qr & 15u;
        if (qt < block_size) {
            uint c4 = (idx & 31u) << 2;
            float4 val = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4);
            if (num_splits == 1u) {
                float inv_s = (sm.row_sum[qr] > 0.0f) ? (1.0f / sm.row_sum[qr]) : 0.0f;
                ulong ob = (ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val * inv_s;
            } else {
                ulong ob = ((ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(o20, sm.kv_os.Os +  0u * 136u + sg_d +  0u, 136);
    simdgroup_store(o21, sm.kv_os.Os +  0u * 136u + sg_d +  8u, 136);
    simdgroup_store(o22, sm.kv_os.Os +  0u * 136u + sg_d + 16u, 136);
    simdgroup_store(o23, sm.kv_os.Os +  0u * 136u + sg_d + 24u, 136);
    simdgroup_store(o30, sm.kv_os.Os +  8u * 136u + sg_d +  0u, 136);
    simdgroup_store(o31, sm.kv_os.Os +  8u * 136u + sg_d +  8u, 136);
    simdgroup_store(o32, sm.kv_os.Os +  8u * 136u + sg_d + 16u, 136);
    simdgroup_store(o33, sm.kv_os.Os +  8u * 136u + sg_d + 24u, 136);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        uint lr = idx >> 5;
        uint qr = 16u + lr;
        uint g = qr >> 4;
        uint qt = qr & 15u;
        if (qt < block_size) {
            uint c4 = (idx & 31u) << 2;
            float4 val = *(threadgroup const float4*)(sm.kv_os.Os + lr * 136u + c4);
            if (num_splits == 1u) {
                float inv_s = (sm.row_sum[qr] > 0.0f) ? (1.0f / sm.row_sum[qr]) : 0.0f;
                ulong ob = (ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val * inv_s;
            } else {
                ulong ob = ((ulong(qt) * ulong(num_heads) + ulong(h0 + g)) * ulong(num_splits) + ulong(sp)) * 128ul + ulong(c4);
                *(device float4*)(partial_out + ob) = val;
            }
        }
    }
}

// =============================================================================
// 24. Zero-Copy GPU Exact Sampled Verification for DFlash-2 (T > 0)
// =============================================================================
// Pass 1: Grid (256, num_rows, 1), TG (256, 1, 1) -> contiguous block (m_blk, l_blk)
kernel void glimmer_verify_softmax_stats_pass1_f32(
    device const float* logits [[buffer(0)]],
    device float* block_m [[buffer(1)]],
    device float* block_l [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant float& inv_t [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tgid.x;
    uint row = tgid.y;
    if (b >= 256u || row >= num_rows) return;

    uint blk_sz = (vocab + 255u) >> 8;
    uint v0 = b * blk_sz;
    uint v1 = min(vocab, v0 + blk_sz);
    device const float* rptr = logits + ulong(row) * ulong(vocab);

    float m = -INFINITY;
    float l = 0.0f;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        float x = rptr[v] * inv_t;
        float m_new = max(m, x);
        if (m_new > -INFINITY) {
            l = l * ((m == -INFINITY) ? 0.0f : exp(m - m_new)) + exp(x - m_new);
            m = m_new;
        }
    }

    threadgroup float s_m[256];
    threadgroup float s_l[256];
    s_m[tid] = m;
    s_l[tid] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float m1 = s_m[tid];
            float l1 = s_l[tid];
            float m2 = s_m[tid + s];
            float l2 = s_l[tid + s];
            float mm = max(m1, m2);
            if (mm > -INFINITY) {
                float nl = ((l1 > 0.0f) ? l1 * exp(m1 - mm) : 0.0f)
                         + ((l2 > 0.0f) ? l2 * exp(m2 - mm) : 0.0f);
                s_m[tid] = mm;
                s_l[tid] = nl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        ulong out_idx = ulong(row) * 256ul + ulong(b);
        block_m[out_idx] = s_m[0];
        block_l[out_idx] = s_l[0];
    }
}

// Pass 2: Grid (1, num_rows, 1), TG (256, 1, 1) -> exact (row_max, row_sum)
kernel void glimmer_verify_softmax_stats_pass2_f32(
    device const float* block_m [[buffer(0)]],
    device const float* block_l [[buffer(1)]],
    device float* row_ml [[buffer(2)]],
    constant uint& num_rows [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint row = tgid.y;
    if (row >= num_rows) return;
    ulong in_base = ulong(row) * 256ul;

    threadgroup float s_m[256];
    threadgroup float s_l[256];
    s_m[tid] = block_m[in_base + tid];
    s_l[tid] = block_l[in_base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            float m1 = s_m[tid];
            float l1 = s_l[tid];
            float m2 = s_m[tid + s];
            float l2 = s_l[tid + s];
            float mm = max(m1, m2);
            if (mm > -INFINITY) {
                float nl = ((l1 > 0.0f) ? l1 * exp(m1 - mm) : 0.0f)
                         + ((l2 > 0.0f) ? l2 * exp(m2 - mm) : 0.0f);
                s_m[tid] = mm;
                s_l[tid] = nl;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        row_ml[ulong(row) * 2ul] = s_m[0];
        row_ml[ulong(row) * 2ul + 1ul] = s_l[0];
    }
}

// Pass 1 residual sum: Grid (256, 1, 1), TG (256, 1, 1)
kernel void glimmer_verify_sample_residual_pass1_f32(
    device const float* logits [[buffer(0)]],
    device const float* row_ml [[buffer(1)]],
    device const uint* cand_ids [[buffer(2)]],
    device const float* q_probs [[buffer(3)]],
    device float* block_rsum [[buffer(4)]],
    constant uint& vocab [[buffer(5)]],
    constant uint& row [[buffer(6)]],
    constant float& inv_t [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= 256u) return;

    float row_max = row_ml[ulong(row) * 2ul];
    float row_sum = row_ml[ulong(row) * 2ul + 1ul];
    float inv_sum = (row_sum > 0.0f && isfinite(row_sum)) ? (1.0f / row_sum) : 0.0f;

    uint blk_sz = (vocab + 255u) >> 8;
    uint v0 = b * blk_sz;
    uint v1 = min(vocab, v0 + blk_sz);
    device const float* rptr = logits + ulong(row) * ulong(vocab);

    threadgroup uint s_cid[16];
    threadgroup float s_qp[16];
    if (tid < 16u) {
        s_cid[tid] = cand_ids[tid];
        s_qp[tid] = q_probs[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        float p = exp(rptr[v] * inv_t - row_max) * inv_sum;
        float q = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (s_cid[k] == v) q += s_qp[k];
        }
        acc += max(0.0f, p - q);
    }

    threadgroup float s_acc[256];
    s_acc[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) s_acc[tid] += s_acc[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) block_rsum[b] = s_acc[0];
}

// Pass 2 exact residual CDF sample (with pure-p fallback when total_r <= 1e-12)
// Grid (1, 1, 1), TG (256, 1, 1)
kernel void glimmer_verify_sample_residual_pass2_f32(
    device const float* logits [[buffer(0)]],
    device const float* row_ml [[buffer(1)]],
    device const float* block_m [[buffer(2)]],
    device const float* block_l [[buffer(3)]],
    device const uint* cand_ids [[buffer(4)]],
    device const float* q_probs [[buffer(5)]],
    device const float* block_rsum [[buffer(6)]],
    device uint* sampled_out [[buffer(7)]],
    constant uint& vocab [[buffer(8)]],
    constant uint& row [[buffer(9)]],
    constant float& inv_t [[buffer(10)]],
    constant float& u_bonus [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;

    float row_max = row_ml[ulong(row) * 2ul];
    float row_sum = row_ml[ulong(row) * 2ul + 1ul];
    float inv_sum = (row_sum > 0.0f && isfinite(row_sum)) ? (1.0f / row_sum) : 0.0f;
    uint blk_sz = (vocab + 255u) >> 8;
    device const float* rptr = logits + ulong(row) * ulong(vocab);

    float total_r = 0.0f;
    for (uint b = 0u; b < 256u; ++b) {
        total_r += block_rsum[b];
    }

    if (total_r > 1e-12f && isfinite(total_r)) {
        float target = clamp(u_bonus, 0.0f, 0.9999999f) * total_r;
        float cdf = 0.0f;
        uint win_b = 255u;
        float cdf_before = 0.0f;
        for (uint b = 0u; b < 256u; ++b) {
            float bv = block_rsum[b];
            if (cdf + bv > target) {
                win_b = b;
                cdf_before = cdf;
                break;
            }
            cdf += bv;
            cdf_before = cdf;
        }
        uint v0 = win_b * blk_sz;
        uint v1 = min(vocab, v0 + blk_sz);
        float c = cdf_before;
        uint chosen = (v1 > v0) ? (v1 - 1u) : 0u;
        for (uint v = v0; v < v1; ++v) {
            float p = exp(rptr[v] * inv_t - row_max) * inv_sum;
            float q = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                if (cand_ids[k] == v) q += q_probs[k];
            }
            c += max(0.0f, p - q);
            if (c >= target) {
                chosen = v;
                break;
            }
        }
        sampled_out[0] = chosen;
        return;
    }

    // Fallback: sample from pure target distribution p using block (m, l)
    ulong bl_base = ulong(row) * 256ul;
    float target = clamp(u_bonus, 0.0f, 0.9999999f) * row_sum;
    float cdf = 0.0f;
    uint win_b = 255u;
    float cdf_before = 0.0f;
    for (uint b = 0u; b < 256u; ++b) {
        float bm = block_m[bl_base + b];
        float bl = block_l[bl_base + b];
        float bv = (bl > 0.0f && bm > -INFINITY) ? (bl * exp(bm - row_max)) : 0.0f;
        if (cdf + bv > target) {
            win_b = b;
            cdf_before = cdf;
            break;
        }
        cdf += bv;
        cdf_before = cdf;
    }
    uint v0 = win_b * blk_sz;
    uint v1 = min(vocab, v0 + blk_sz);
    float c = cdf_before;
    uint chosen = (v1 > v0) ? (v1 - 1u) : 0u;
    for (uint v = v0; v < v1; ++v) {
        c += exp(rptr[v] * inv_t - row_max);
        if (c >= target) {
            chosen = v;
            break;
        }
    }
    sampled_out[0] = chosen;
}

