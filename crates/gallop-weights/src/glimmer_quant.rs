//! Muse Glimmer 1.5 fractional_q4 (group size 256) and dynamic per-token INT8 activation math.

use half::bf16;

pub const FRAC_Q4_GROUP_SIZE: usize = 256;
pub const FRAC_Q4_KV_GROUP_SIZE: usize = 32;
pub const ACT_INT8_CLAMP: i32 = 127;

#[inline]
pub fn unpack_frac_q4_codes(packed: &[u8], k: usize) -> Vec<u8> {
    let mut codes = Vec::with_capacity(k);
    for &b in packed.iter().take(k / 2) {
        codes.push(b & 0x0F);
        codes.push(b >> 4);
    }
    codes
}

/// Dequantize one output row of fractional_q4 weights to f32 (`N=1` row slice).
pub fn dequantize_frac_q4_row_f32(
    packed: &[u8],
    scales_bf16: &[u8],
    offsets_bf16: &[u8],
    k: usize,
    group_size: usize,
) -> Vec<f32> {
    let codes = unpack_frac_q4_codes(packed, k);
    let num_groups = k / group_size;
    let mut out = Vec::with_capacity(k);
    for g in 0..num_groups {
        let sc = bf16_bytes_to_f32(scales_bf16[g * 2], scales_bf16[g * 2 + 1]);
        let off = bf16_bytes_to_f32(offsets_bf16[g * 2], offsets_bf16[g * 2 + 1]);
        let base = g * group_size;
        for i in 0..group_size {
            let q = codes[base + i] as f32;
            out.push((q + off) * sc);
        }
    }
    out
}

fn bf16_bytes_to_f32(lo: u8, hi: u8) -> f32 {
    bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32()
}

/// Dequantize a full `[out_dim, in_dim]` fractional_q4 matrix (row-major).
pub fn dequantize_frac_q4_matrix_f32(
    packed: &[u8],
    scales: &[u8],
    offsets: &[u8],
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> Vec<f32> {
    let row_packed = in_dim / 2;
    let row_groups = in_dim / group_size;
    let mut mat = vec![0.0f32; out_dim * in_dim];
    for row in 0..out_dim {
        let p0 = row * row_packed;
        let s0 = row * row_groups * 2;
        let row_w =
            dequantize_frac_q4_row_f32(&packed[p0..p0 + row_packed], &scales[s0..], &offsets[s0..], in_dim, group_size);
        mat[row * in_dim..(row + 1) * in_dim].copy_from_slice(&row_w);
    }
    mat
}

/// Dynamic per-token symmetric INT8 quant (Muse QAT spec).
pub fn quantize_dynamic_int8_per_token(x: &[f32]) -> (Vec<i8>, f32) {
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let scale = (amax / ACT_INT8_CLAMP as f32).max(2f32.powi(-24));
    let inv = 1.0 / scale;
    let mut q = Vec::with_capacity(x.len());
    for &v in x {
        let r = (v * inv).round().clamp(-127.0, 127.0) as i32;
        q.push(r as i8);
    }
    (q, scale)
}

/// `y = W @ x` with QAT placement: quantize `x` once, matmul with dequantized fractional_q4 `W`.
pub fn matmul_frac_q4_w8a_f32(
    x: &[f32],
    packed: &[u8],
    scales: &[u8],
    offsets: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let (xq, xs) = quantize_dynamic_int8_per_token(x);
    let mut x_eff = vec![0.0f32; in_dim];
    for (i, &q) in xq.iter().enumerate() {
        x_eff[i] = q as f32 * xs;
    }
    let w = dequantize_frac_q4_matrix_f32(packed, scales, offsets, out_dim, in_dim, FRAC_Q4_GROUP_SIZE);
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let mut acc = 0.0f32;
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += row[i] * x_eff[i];
        }
        y[o] = acc;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frac_q4_roundtrip_layout() {
        let k = 256usize;
        let mut packed = vec![0u8; k / 2];
        for i in 0..k {
            let code = (i % 16) as u8;
            if i % 2 == 0 {
                packed[i / 2] = code;
            } else {
                packed[i / 2] |= code << 4;
            }
        }
        let scale = bf16::from_f32(0.5).to_bits().to_le_bytes();
        let offset = bf16::from_f32(1.0).to_bits().to_le_bytes();
        let scales = vec![scale[0], scale[1]];
        let offsets = vec![offset[0], offset[1]];
        let row = dequantize_frac_q4_row_f32(&packed, &scales, &offsets, k, 256);
        assert_eq!(row.len(), k);
        assert!((row[0] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn int8_quant_clamps() {
        let (q, s) = quantize_dynamic_int8_per_token(&[2.0, -4.0, 0.0]);
        assert_eq!(q.len(), 3);
        assert!(s > 0.0);
        assert_eq!(q[0], 64);
        assert_eq!(q[1], -127);
    }
}