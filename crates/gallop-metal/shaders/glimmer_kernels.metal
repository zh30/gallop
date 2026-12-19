#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(ushort bits) { return as_type<float>(uint(bits) << 16); }
inline ushort load_bf16_u8(device const uchar* p, ulong idx) {
    ushort lo = ushort(p[idx * 2]);
    ushort hi = ushort(p[idx * 2 + 1]);
    return ushort(lo | (hi << 8));
}
inline float load_bf16_f32(device const uchar* p, ulong idx) {
    return bf16_to_f32(load_bf16_u8(p, idx));
}

inline float4 q4_word_dot(uint packed, float4 x0, float4 x1) {
    float4 w0 = float4(float(packed & 0xFu), float((packed >> 4) & 0xFu),
                       float((packed >> 8) & 0xFu), float((packed >> 12) & 0xFu));
    float4 w1 = float4(float((packed >> 16) & 0xFu), float((packed >> 20) & 0xFu),
                       float((packed >> 24) & 0xFu), float((packed >> 28) & 0xFu));
    return w0 * x0 + w1 * x1;
}

// Dynamic per-token INT8 symmetric quant -> effective float row in scratch.
kernel void glimmer_embed_frac_q4_f32(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* embed_packed [[buffer(1)]],
    device const uchar* embed_scale [[buffer(2)]],
    device const uchar* embed_offset [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint s = gid.y;
    uint col = gid.x;
    if (s >= seq_len || col >= hidden) return;
    uint tok = token_ids[s];
    uint nbytes = hidden >> 1;
    uint num_groups = hidden >> 8;
    ulong row_base = ulong(tok) * ulong(nbytes);
    ulong sc_base = ulong(tok) * ulong(num_groups);
    uint g = col >> 8;
    float sc = load_bf16_f32(embed_scale, sc_base + ulong(g));
    float off = load_bf16_f32(embed_offset, sc_base + ulong(g));
    uint b = col >> 1;
    uchar packed = embed_packed[row_base + ulong(b)];
    uint q = (col & 1u) == 0u ? (packed & 0xFu) : (packed >> 4);
    out[s * hidden + col] = (float(q) + off) * sc;
}

kernel void glimmer_dynamic_quant_int8_f32(
    device const float* x [[buffer(0)]],
    device float* x_eff [[buffer(1)]],
    device float* out_scale [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= dim) return;
    float amax = 0.0f;
    for (uint i = tid; i < dim; i += 256) {
        amax = max(amax, fabs(x[i]));
    }
    amax = simd_max(amax);
    float scale = max(amax / 127.0f, 0x1.0p-24f);
    if (tid == 0) *out_scale = scale;
    float inv = 1.0f / scale;
    for (uint i = tid; i < dim; i += 256) {
        float q = floor(x[i] * inv + 0.5f);
        q = clamp(q, -127.0f, 127.0f);
        x_eff[i] = q * scale;
    }
}

// Muse fractional_q4 (gs=256) matmul: y = W @ x_eff, one output row per simdgroup lane group.
kernel void glimmer_matmul_frac_q4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scale [[buffer(2)]],
    device const uchar* w_offset [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid.x * 4u + sg;
    uint s = tgid.y;
    if (row >= out_dim || s >= seq_len) return;
    device const float* x_row = x + s * in_dim;
    uint nbytes_per_row = in_dim >> 1;
    uint num_groups = in_dim >> 8;
    ulong wb = ulong(row) * ulong(nbytes_per_row);
    ulong sb = ulong(row) * ulong(num_groups);
    float acc = 0.0f;
    for (uint b = lane; b < nbytes_per_row; b += 32u) {
        uint g = b / 128u;
        float sc = load_bf16_f32(w_scale, sb + ulong(g));
        float off = load_bf16_f32(w_offset, sb + ulong(g));
        uchar packed = w_packed[wb + ulong(b)];
        uint col = b << 1;
        acc += (float(packed & 0xFu) + off) * sc * x_row[col];
        acc += (float(packed >> 4) + off) * sc * x_row[col + 1];
    }
    acc = simd_sum(acc);
    if (lane == 0) y[s * out_dim + row] = acc;
}

kernel void glimmer_rms_norm_f32(
    device const float* x [[buffer(0)]],
    device const uchar* gamma_bf16 [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& has_gamma [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    if (row >= num_rows) return;
    device const float* xr = x + row * dim;
    device float* yr = y + row * dim;
    float sumsq = 0.0f;
    for (uint i = gid.x; i < dim; i += 256) sumsq += xr[i] * xr[i];
    sumsq = simd_sum(sumsq);
    float inv = rsqrt(sumsq / float(dim) + eps);
    for (uint i = gid.x; i < dim; i += 256) {
        float g = has_gamma ? load_bf16_f32(gamma_bf16, i) : 1.0f;
        yr[i] = xr[i] * inv * g;
    }
}

kernel void glimmer_silu_mul_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = gid.y;
    if (row >= num_rows) return;
    uint i = gid.x;
    if (i >= dim) return;
    ulong idx = ulong(row) * dim + i;
    float g = gate[idx];
    float u = up[idx];
    out[idx] = (g / (1.0f + exp(-g))) * u;
}

kernel void glimmer_add_inplace_f32(
    device float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) a[i] += b[i];
}

kernel void glimmer_sigmoid_gate_mul_f32(
    device float* attn [[buffer(0)]],
    device const float* gate_logits [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dim) return;
    float g = 1.0f / (1.0f + exp(-gate_logits[i]));
    attn[i] *= g;
}

kernel void glimmer_rope_gqa_f32(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& num_kv_heads [[buffer(3)]],
    constant uint& head_dim [[buffer(4)]],
    constant uint& pos [[buffer(5)]],
    constant float& theta [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (theta <= 0.0f) return;
    uint h = gid.y;
    uint d2 = gid.x;
    if (h >= num_heads + num_kv_heads || d2 >= head_dim / 2) return;
    bool is_q = h < num_heads;
    device float* vec = is_q ? q : k;
    uint head_idx = is_q ? h : (h - num_heads);
    uint heads_total = is_q ? num_heads : num_kv_heads;
    ulong base = ulong(head_idx) * head_dim + d2 * 2;
    float inv_freq = pow(theta, -float(2 * d2) / float(head_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);
    float x0 = vec[base];
    float x1 = vec[base + 1];
    vec[base] = x0 * c - x1 * s;
    vec[base + 1] = x0 * s + x1 * c;
    (void)heads_total;
}

kernel void glimmer_gqa_decode_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& window [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& qk_scale [[buffer(9)]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= num_heads) return;
    uint kv_head = head / (num_heads / num_kv_heads);
    uint start = 0u;
    if (window > 0 && seq_len > window) start = seq_len - window;
    device const float* qh = q + head * head_dim;
    float m = -1e30f;
    float denom = 0.0f;
    const uint HD = 128;
    float acc[HD];
    for (uint i = 0; i < head_dim; ++i) acc[i] = 0.0f;
    for (uint t = start; t < seq_len; ++t) {
        ulong t_store = (window > 0) ? ulong(t % window) : ulong(t);
        device const float* kh = k_cache + (t_store * num_kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
        for (uint i = 0; i < head_dim; ++i) dot += qh[i] * kh[i];
        dot *= qk_scale;
        float new_m = max(m, dot);
        float scale = exp(m - new_m);
        float ew = exp(dot - new_m);
        denom = denom * scale + ew;
        for (uint i = 0; i < head_dim; ++i) {
            acc[i] = acc[i] * scale + ew * v_cache[(t_store * num_kv_heads + kv_head) * head_dim + i];
        }
        m = new_m;
    }
    for (uint i = 0; i < head_dim; ++i) {
        out[head * head_dim + i] = acc[i] / max(denom, 1e-6f);
    }
}

kernel void glimmer_logit_softcapping_f32(
    device float* logits [[buffer(0)]],
    constant uint& vocab [[buffer(1)]],
    constant float& softcap [[buffer(2)]],
    constant float& mult [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= vocab) return;
    float x = logits[i] * mult;
    logits[i] = softcap * tanh(x / softcap);
}

kernel void glimmer_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_tok [[buffer(1)]],
    device float* out_val [[buffer(2)]],
    constant uint& vocab [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    float best = -1e30f;
    uint best_i = 0;
    for (uint i = lid; i < vocab; i += 256) {
        float v = logits[i];
        if (v > best) { best = v; best_i = i; }
    }
    best = simd_max(best);
    if (lid == 0) {
        *out_tok = best_i;
        *out_val = best;
    }
}