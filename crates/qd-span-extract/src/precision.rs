//! Activation and `final_hidden_row` precision alignment between `qd-span-extract` and `qd-metal`.
//!
//! `qd-metal` serves a BF16 tower and rounds `final_hidden_row` to IEEE-754 BF16
//! (`crates/qd-metal/src/span.rs:round_bf16`), whereas `qd-span-extract` runs `ojas-model`'s
//! `forward_hidden` in `DType::F32`. Aligning extracted hidden rows to [`HiddenPrecision::ServingBf16`]
//! eliminates extraction-vs-serving precision drift at tight `cal.margin < noul_margin` boundaries.

/// Output hidden-state precision contract for `qd-span-extract`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HiddenPrecision {
    /// Match `qd-metal`'s BF16 serving convention (IEEE-754 round-to-nearest-even to BF16,
    /// widened back to f32). Default for serving-aligned head fitting and parity validation.
    #[default]
    ServingBf16,
    /// Keep raw F32 hidden states from `ojas-model`'s F32 `forward_hidden`.
    F32,
}

impl HiddenPrecision {
    /// Parse `"serving-bf16"` or `"f32"`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "serving-bf16" | "bf16" => Ok(Self::ServingBf16),
            "f32" | "fp32" => Ok(Self::F32),
            other => Err(format!(
                "unknown --precision {other:?}: expected `serving-bf16` or `f32`"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ServingBf16 => "serving-bf16",
            Self::F32 => "f32",
        }
    }
}

/// Round an `f32` to IEEE-754 BF16 (nearest, ties to even) and widen back to `f32`.
///
/// Bit-identical to `tessl::tensor::bf16_bits_to_f32(tessl::tensor::f32_to_bf16_bits(v))`
/// used by `qd_metal::span::round_bf16`.
pub fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    if exp == 0x7f80_0000 {
        // Infinity or NaN: preserve sign/inf; quiet any signaling NaN payload in top 16 bits.
        if (bits & 0x007f_ffff) != 0 {
            return f32::from_bits((bits & 0xffff_0000) | 0x0040_0000);
        }
        return f32::from_bits(bits & 0xffff_0000);
    }
    // Round-to-nearest-even at bit 16.
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7fff + lsb;
    let rounded = bits.wrapping_add(rounding_bias) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Align extracted hidden rows in-place to the requested [`HiddenPrecision`].
pub fn align_hidden_rows(rows: &mut [f32], precision: HiddenPrecision) {
    if precision == HiddenPrecision::ServingBf16 {
        for v in rows.iter_mut() {
            *v = round_bf16(*v);
        }
    }
}

/// Compute `final_hidden_row` (zero-centred RMSNorm: `x * rsqrt(mean(x^2) + eps) * (1 + w)`)
/// under the requested [`HiddenPrecision`].
///
/// Under [`HiddenPrecision::ServingBf16`], this matches `qd_metal::span::final_hidden_row`
/// bit for bit.
pub fn final_hidden_row_aligned(
    resid: &[f32],
    norm_w: &[f32],
    eps: f32,
    precision: HiddenPrecision,
) -> Vec<f32> {
    let mean_sq = resid
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        / resid.len() as f64;
    let inv = (1.0 / (mean_sq + f64::from(eps)).sqrt()) as f32;
    resid
        .iter()
        .zip(norm_w)
        .map(|(x, w)| {
            let y = x * inv * (1.0 + w);
            match precision {
                HiddenPrecision::ServingBf16 => round_bf16(y),
                HiddenPrecision::F32 => y,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qd_runtime::calibration::{CalibrationEntry, calibrate};

    /// Reference BF16 round-to-nearest-even matching `qd_metal::span::round_bf16`.
    fn reference_metal_final_hidden_row(resid: &[f32], norm_w: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = resid
            .iter()
            .map(|x| f64::from(*x) * f64::from(*x))
            .sum::<f64>()
            / resid.len() as f64;
        let inv = (1.0 / (mean_sq + f64::from(eps)).sqrt()) as f32;
        resid
            .iter()
            .zip(norm_w)
            .map(|(x, w)| round_bf16(x * inv * (1.0 + w)))
            .collect()
    }

    #[test]
    fn round_bf16_handles_ties_to_even_and_specials() {
        // Exact tie between 1.0 (0x3f80_0000) and next bf16 (0x3f81_0000): even lsb=0 rounds down.
        let tie_even = f32::from_bits(0x3f80_8000);
        assert_eq!(round_bf16(tie_even).to_bits(), 0x3f80_0000);
        // Exact tie with odd lsb=1 rounds up to 0x3f82_0000.
        let tie_odd = f32::from_bits(0x3f81_8000);
        assert_eq!(round_bf16(tie_odd).to_bits(), 0x3f82_0000);
        // Strictly above tie rounds up.
        let above = f32::from_bits(0x3f80_8001);
        assert_eq!(round_bf16(above).to_bits(), 0x3f81_0000);
        // Specials.
        assert_eq!(round_bf16(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(round_bf16(-0.0).to_bits(), (-0.0f32).to_bits());
        assert!(round_bf16(f32::INFINITY).is_infinite());
        assert!(round_bf16(f32::NEG_INFINITY).is_infinite());
        assert!(round_bf16(f32::NAN).is_nan());
    }

    #[test]
    fn serving_bf16_alignment_matches_qd_metal_hidden_and_noul_margin_decisions() {
        let resid = vec![0.4123456f32, -0.8912345, 1.3371234, -0.0543211];
        let norm_w = vec![0.02f32, -0.015, 0.05, 0.01];
        let eps = 1e-6f32;

        // 1. Aligned extraction hidden row equals qd-metal's BF16 serving hidden row bit-for-bit.
        let metal_h = reference_metal_final_hidden_row(&resid, &norm_w, eps);
        let mut extract_h = final_hidden_row_aligned(&resid, &norm_w, eps, HiddenPrecision::F32);
        align_hidden_rows(&mut extract_h, HiddenPrecision::ServingBf16);
        assert_eq!(
            extract_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            metal_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "ServingBf16 aligned extraction hidden row must match qd-metal bit-for-bit"
        );

        // 2. Downstream linear decision head logits + qd-runtime calibrate + noul_margin gate.
        let head_w: [[f32; 4]; 3] = [
            [1.20, -0.45, 0.80, 0.15],
            [0.95, -0.30, 0.65, 0.10],
            [-0.40, 0.25, -0.35, 0.05],
        ];
        let score = |h: &[f32]| -> Vec<f32> {
            head_w
                .iter()
                .map(|row| {
                    row.iter()
                        .zip(h)
                        .map(|(w, x)| f64::from(*w) * f64::from(*x))
                        .sum::<f64>() as f32
                })
                .collect()
        };
        let metal_logits = score(&metal_h);
        let aligned_logits = score(&extract_h);
        for (a, b) in aligned_logits.iter().zip(&metal_logits) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let entry = CalibrationEntry {
            temperature: 1.0,
            conformal_quantile: 0.1,
            noul_margin: 0.10,
            ..Default::default()
        };
        let cal_metal = calibrate("defect_class", &metal_logits, &entry).unwrap();
        let cal_aligned = calibrate("defect_class", &aligned_logits, &entry).unwrap();
        assert_eq!(cal_metal.top, cal_aligned.top);
        assert!((cal_metal.margin - cal_aligned.margin).abs() < 1e-12);
        assert_eq!(
            cal_metal.margin < entry.noul_margin,
            cal_aligned.margin < entry.noul_margin,
            "aligned precision must produce 0 noul_margin abstention flips"
        );
    }
}
