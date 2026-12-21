//! Exact bit-preserving IEEE 754 `binary16` and `bfloat16` conversions.
//!
//! Handles signed zero, normals, subnormals, infinities, and quiet/signaling
//! NaN payloads cleanly across both little-endian and big-endian encodings.

/// Widen an IEEE 754 `binary16` bit pattern to an IEEE 754 `binary32` bit pattern.
///
/// Every finite `binary16` value (normal or subnormal) is represented exactly in
/// `binary32`. Sign bit, signed zero, infinities, and NaN payloads are preserved
/// (quiet bit set on NaN if needed? No — wait: shifting payload left by 13
/// preserves quiet/signaling classification identically).
#[inline]
pub fn f16_bits_to_f32_bits(bits: u16) -> u32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);

    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal value: value = (-1)^s * mant * 2^-24.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        sign | f32_exp | (mant << 13)
    }
}

/// Widen an IEEE 754 `binary16` bit pattern to `f32`.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(f16_bits_to_f32_bits(bits))
}

/// Narrow an IEEE 754 `binary32` bit pattern to `binary16` (round-to-nearest-even).
#[inline]
pub fn f32_bits_to_f16_bits(bits: u32) -> u16 {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        // Preserve NaN (quiet/payload high bits), never collapse to infinity.
        let payload = (mant >> 13) as u16;
        return sign | 0x7c00 | if payload == 0 { 0x0200 } else { payload };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let h_exp = ((unbiased + 15) as u16) << 10;
        let round_bit = (mant >> 12) & 1;
        let sticky = u32::from((mant & 0x0fff) != 0);
        let h_mant = (mant >> 13) as u16;
        let inc = u16::from(round_bit != 0 && (sticky != 0 || (h_mant & 1) != 0));
        return sign | (h_exp + h_mant + inc);
    }
    if unbiased < -25 {
        return sign;
    }

    // Subnormal range: implicit leading 1 bit shifted into binary16 mantissa.
    let full = mant | 0x0080_0000;
    let shift = (-14 - unbiased + 13) as u32;
    let sub = (full >> shift) as u16;
    let half_way = 1u32 << (shift - 1);
    let rem = full & ((1u32 << shift) - 1);
    let inc = u16::from(rem > half_way || (rem == half_way && (sub & 1) != 0));
    sign | (sub + inc)
}

/// Widen a `bfloat16` bit pattern to an IEEE 754 `binary32` bit pattern (`bits << 16`).
#[inline]
pub fn bf16_bits_to_f32_bits(bits: u16) -> u32 {
    u32::from(bits) << 16
}

/// Widen a `bfloat16` bit pattern to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(bf16_bits_to_f32_bits(bits))
}

/// Narrow an IEEE 754 `binary32` bit pattern to `bfloat16` (round-to-nearest-even,
/// preserving NaN payloads).
#[inline]
pub fn f32_bits_to_bf16_bits(bits: u32) -> u16 {
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        let hi = (bits >> 16) as u16;
        // Ensure at least one mantissa bit survives so NaN never turns into Inf.
        return if (hi & 0x007f) == 0 { hi | 0x0040 } else { hi };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    bits.wrapping_add(rounding_bias).wrapping_shr(16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfloat16_widening_preserves_exact_upper_bits() {
        let samples = [
            0x0000u16, // +0.0
            0x8000,    // -0.0
            0x3f80,    // +1.0
            0xbf80,    // -1.0
            0x0001,    // smallest subnormal
            0x007f,    // largest subnormal
            0x0080,    // smallest normal
            0x7f7f,    // largest finite
            0x7f80,    // +inf
            0xff80,    // -inf
            0x7fc0,    // quiet NaN
            0x7f81,    // signaling NaN
        ];
        for bits in samples {
            assert_eq!(bf16_bits_to_f32_bits(bits), u32::from(bits) << 16);
        }
        assert_eq!(bf16_bits_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert!(bf16_bits_to_f32(0x7fc0).is_nan());
        assert!(bf16_bits_to_f32(0x7f81).is_nan());
        // Exhaustive round-trip across all 65,536 bfloat16 bit patterns.
        for bits in 0u16..=u16::MAX {
            let widened = bf16_bits_to_f32_bits(bits);
            let back = f32_bits_to_bf16_bits(widened);
            assert_eq!(back, bits, "mismatch for bf16 bits {bits:#06x}");
        }
        // Round-to-nearest-even tie checks (LSB=0 rounds down, LSB=1 rounds up).
        assert_eq!(f32_bits_to_bf16_bits(0x3f80_8000), 0x3f80);
        assert_eq!(f32_bits_to_bf16_bits(0x3f81_8000), 0x3f82);
        // Signaling NaN whose upper mantissa bits are zero must remain NaN, never Inf.
        let bf_snan = f32_bits_to_bf16_bits(0xff80_0001);
        assert_eq!(bf_snan & 0xff80, 0xff80);
        assert_ne!(bf_snan & 0x007f, 0);
    }

    #[test]
    fn float16_round_trip_covers_special_and_subnormal_values() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xc000), -2.0);
        assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f16_bits_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_bits_to_f32(0x7e00).is_nan());
        assert!(f16_bits_to_f32(0x7c01).is_nan());
        // Negative signaling NaN whose top 10 payload bits are zero stays NaN.
        let f16_snan = f32_bits_to_f16_bits(0xff80_0001);
        assert_eq!(f16_snan & 0xfc00, 0xfc00);
        assert_ne!(f16_snan & 0x03ff, 0);
        // Subnormal-to-zero tie-to-even boundary and overflow to infinity.
        assert_eq!(f32_bits_to_f16_bits(0x3300_0000), 0x0000); // 2^-25 exact tie -> even 0
        assert_eq!(f32_bits_to_f16_bits(0x3300_0001), 0x0001); // just above 2^-25 -> min subnormal
        assert_eq!(f32_bits_to_f16_bits(0x4780_0000), 0x7c00); // 65536.0 -> +inf
        for bits in 0u16..=u16::MAX {
            let widened = f16_bits_to_f32_bits(bits);
            let back = f32_bits_to_f16_bits(widened);
            if (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0 {
                assert_eq!(back & 0x7c00, 0x7c00);
                assert_ne!(back & 0x03ff, 0);
            } else {
                assert_eq!(back, bits, "mismatch for f16 bits {bits:#06x}");
            }
        }
    }
}
