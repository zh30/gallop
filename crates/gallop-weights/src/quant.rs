//! Bit-accurate quantization codecs for Inkling 2 Mini native weights:
//! - NVFP4 (FP4 E2M1 packed u8 + FP8 E4M3FN block-16 scale + per-expert `amax / denom`)
//! - MXFP8 (FP8 E4M3FN weight + UE8M0 block-32 scale `2^(e - 127)`)
//! - BF16 <-> F32 conversion
//!
//! Matches `thinkingmachines/Inkling-2-Mini` and `hf_quant_config.json` bit-for-bit.

use half::bf16;

/// Exact 16-entry FP4 E2M1 lookup table (low nibble = even element, high nibble = odd element).
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact FP8 E4M3FN (finite-only, no infinities; 0x7F and 0xFF are NaN) decode to f32.
#[inline]
pub fn decode_fp8_e4m3fn(code: u8) -> f32 {
    if (code & 0x7F) == 0x7F {
        return f32::NAN;
    }
    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((code & 0x7F) >> 3) as i32;
    let mant = (code & 0x07) as f32;
    let val = if exp == 0 {
        // Subnormal: mant * 2^(-9)
        mant * (1.0f32 / 512.0f32)
    } else {
        // Normal: (1 + mant / 8) * 2^(exp - 7)
        (1.0f32 + mant * 0.125f32) * f32::from_bits(((exp - 7 + 127) as u32) << 23)
    };
    sign * val
}

/// Exact UE8M0 microscaling decode: `2^(code - 127)` (`255` is NaN).
#[inline]
pub fn decode_ue8m0(code: u8) -> f32 {
    if code == 255 {
        return f32::NAN;
    }
    if code == 0 {
        return f32::from_bits(0x0000_0000); // subnormal floor -> handled via ldexp
    }
    f32::from_bits((code as u32) << 23)
}

/// Exact UE8M0 scale including code == 0 (`2^-127`).
#[inline]
pub fn decode_ue8m0_exact(code: u8) -> f32 {
    if code == 255 {
        return f32::NAN;
    }
    let exp = (code as i32) - 127;
    (2.0f32).powi(exp)
}

/// Dequantize one NVFP4 row of logical length `cols` (`cols` must be a multiple of 16).
///
/// Layout matches `thinkingmachines/Inkling-2-Mini`:
/// - `packed`: `cols / 2` bytes (`low nibble` = `2*i`, `high nibble` = `2*i + 1`)
/// - `block_scales`: `cols / 16` FP8 E4M3FN bytes
/// - `outer_scale`: `amax[expert] / outer_scale_denominator[0]`
pub fn dequant_nvfp4_row(
    packed: &[u8],
    block_scales: &[u8],
    outer_scale: f32,
    out: &mut [f32],
) {
    let cols = out.len();
    debug_assert_eq!(cols % 16, 0);
    debug_assert_eq!(packed.len(), cols / 2);
    debug_assert_eq!(block_scales.len(), cols / 16);

    for (blk, &sc_byte) in block_scales.iter().enumerate() {
        let s = decode_fp8_e4m3fn(sc_byte) * outer_scale;
        let p_base = blk * 8;
        let o_base = blk * 16;
        for j in 0..8 {
            let byte = packed[p_base + j];
            out[o_base + 2 * j] = FP4_E2M1_LUT[(byte & 0x0F) as usize] * s;
            out[o_base + 2 * j + 1] = FP4_E2M1_LUT[(byte >> 4) as usize] * s;
        }
    }
}

/// Dequantize one MXFP8 row of logical length `cols` (`cols` must be a multiple of 32).
///
/// Layout matches `thinkingmachines/Inkling-2-Mini` layers 20..=23:
/// - `weights`: `cols` FP8 E4M3FN bytes
/// - `block_scales`: `cols / 32` UE8M0 exponent bytes
pub fn dequant_mxfp8_row(weights: &[u8], block_scales: &[u8], out: &mut [f32]) {
    let cols = out.len();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(weights.len(), cols);
    debug_assert_eq!(block_scales.len(), cols / 32);

    for (blk, &sc_byte) in block_scales.iter().enumerate() {
        let s = decode_ue8m0_exact(sc_byte);
        let base = blk * 32;
        for j in 0..32 {
            out[base + j] = decode_fp8_e4m3fn(weights[base + j]) * s;
        }
    }
}

/// Exact SITU activation used in Inkling 2 Mini MoE FFN:
/// `situ(gate, up) = beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)`
/// where `beta = mlp_gate_softcap (4.0)` and `lb = mlp_up_softcap (25.0)`.
#[inline]
pub fn situ_activation(gate: f32, up: f32, beta: f32, linear_beta: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + (-gate).exp());
    let g_cap = beta * (gate / beta).tanh() * sig;
    let u_cap = if linear_beta > 0.0 {
        linear_beta * (up / linear_beta).tanh()
    } else {
        up
    };
    g_cap * u_cap
}

/// Convert raw little-endian BF16 bytes into F32 slice.
pub fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    raw.chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// Encode F32 slice into raw little-endian BF16 bytes (useful for unit tests and kernel verification).
pub fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

/// Encode an f32 into the nearest FP8 E4M3FN byte (used for deterministic GPU kernel tests).
pub fn encode_fp8_e4m3fn(val: f32) -> u8 {
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=254 {
        if (code & 0x7F) == 0x7F {
            continue;
        }
        let dec = decode_fp8_e4m3fn(code);
        let err = (dec - val).abs();
        if err < best_err {
            best_err = err;
            best_code = code;
        }
    }
    best_code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3fn_values() {
        assert_eq!(decode_fp8_e4m3fn(0x00), 0.0);
        // exp=7 (0x38), mant=0 -> 1.0 * 2^0 = 1.0
        assert_eq!(decode_fp8_e4m3fn(0x38), 1.0);
        // negative 1.0 -> 0xB8
        assert_eq!(decode_fp8_e4m3fn(0xB8), -1.0);
        // max finite: exp=15 (0x78), mant=6 (0x06) -> 0x7E = (1 + 6/8)*2^8 = 448.0
        assert_eq!(decode_fp8_e4m3fn(0x7E), 448.0);
        // NaN
        assert!(decode_fp8_e4m3fn(0x7F).is_nan());
        assert!(decode_fp8_e4m3fn(0xFF).is_nan());
    }

    #[test]
    fn test_ue8m0_scales() {
        assert_eq!(decode_ue8m0_exact(127), 1.0);
        assert_eq!(decode_ue8m0_exact(128), 2.0);
        assert_eq!(decode_ue8m0_exact(126), 0.5);
        assert!(decode_ue8m0_exact(255).is_nan());
    }

    #[test]
    fn test_nvfp4_row_dequant() {
        // 16 elements = 8 packed bytes: nibble i = i (0..16)
        let packed: Vec<u8> = (0..8).map(|i| ((2 * i + 1) << 4) | (2 * i)).collect();
        let scales = vec![0x38u8]; // 1.0 in E4M3FN
        let outer = 0.5f32;
        let mut out = vec![0.0f32; 16];
        dequant_nvfp4_row(&packed, &scales, outer, &mut out);
        for i in 0..16 {
            assert!((out[i] - FP4_E2M1_LUT[i] * 0.5).abs() < 1e-6);
        }
    }

    #[test]
    fn test_mxfp8_row_dequant() {
        let weights = vec![0x38u8; 32]; // all 1.0
        let scales = vec![128u8]; // 2^1 = 2.0
        let mut out = vec![0.0f32; 32];
        dequant_mxfp8_row(&weights, &scales, &mut out);
        assert!(out.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    }

    #[test]
    fn test_situ_bounds() {
        // Extreme outliers must remain bounded by beta * linear_beta = 100.0
        let y = situ_activation(1e5, 1e5, 4.0, 25.0);
        assert!((y - 100.0).abs() < 1e-3);
        let y_neg = situ_activation(-1e5, 1e5, 4.0, 25.0);
        assert!(y_neg.abs() < 1e-6);
    }
}
