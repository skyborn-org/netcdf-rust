//! Bit-exact IEEE-754 lossy quantization pre-filters matching `netcdf-c`.
//!
//! Supports `BitGroom`, `GranularBitRound`, and `BitRound` on `f32` and `f64`
//! values, operating in place before lossless chunk filters (`shuffle`,
//! `deflate`, `fletcher32`). Values equal to `0.0`, `-0.0`, `NaN`, `+Inf`,
//! `-Inf`, or any configured exempt bit pattern (`_FillValue`, `missing_value`)
//! pass through untouched.

use crate::{Error, Result};

#[cfg(feature = "rayon")]
use rayon::prelude::*;

/// Explicit mantissa bits for IEEE-754 binary32 (`f32`).
const F32_MANTISSA_BITS: u32 = 23;
const F32_EXP_MASK: u32 = 0x7f80_0000;
const F32_ABS_MASK: u32 = 0x7fff_ffff;
const F32_EXP_BIAS: i32 = 127;

/// Explicit mantissa bits for IEEE-754 binary64 (`f64`).
const F64_MANTISSA_BITS: u32 = 52;
const F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
const F64_ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;
const F64_EXP_BIAS: i32 = 1023;

/// Exact IEEE-754 power-of-10 lookup table covering `1e-324..=1e308`.
const POW10_MIN_EXP: i32 = -324;
const POW10_MAX_EXP: i32 = 308;
const POW10_LEN: usize = (POW10_MAX_EXP - POW10_MIN_EXP + 1) as usize;

/// Fixed-point Q32 approximations for `log10(2)` and `log2(10)`.
const LOG10_2_Q32: i64 = 1_292_913_987;
const LOG2_10_Q32: i64 = 14_267_572_527;

static POW10_F64: std::sync::LazyLock<[f64; POW10_LEN]> = std::sync::LazyLock::new(|| {
    let mut table = [0.0_f64; POW10_LEN];
    for (idx, slot) in table.iter_mut().enumerate() {
        let exp = POW10_MIN_EXP + idx as i32;
        if let Ok(mut val) = format!("1e{exp}").parse::<f64>() {
            // Ensure each negative/subnormal threshold is at least 10^exp so
            // values that round below 10^exp (e.g. 1e-323 == 9.88e-324) do not
            // classify into the higher decade.
            if exp <= 0 && val > 0.0 && val.log10() < f64::from(exp) {
                val = f64::from_bits(val.to_bits() + 1);
            }
            *slot = val;
        }
    }
    table
});

/// Minimum element count before dispatching parallel quantization chunks.
#[cfg(feature = "rayon")]
const PARALLEL_THRESHOLD_ELEMS: usize = 16_384;

/// Chunk span per parallel quantization task.
#[cfg(feature = "rayon")]
const PARALLEL_CHUNK_ELEMS: usize = 4_096;

/// `netcdf-c` quantization mode (`NC_QUANTIZE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizeMode {
    /// Alternating shave (clear) / set of trailing mantissa bits (`NC_QUANTIZE_BITGROOM`).
    BitGroom,
    /// Per-element dynamic bit-rounding toward a target decimal NSD (`NC_QUANTIZE_GRANULARBR`).
    GranularBitRound,
    /// Fixed binary significant-bit rounding (`NC_QUANTIZE_BITROUND`).
    BitRound,
}

impl QuantizeMode {
    /// Canonical `netcdf-c` variable attribute name recording the precision.
    pub fn netcdf_attr_name(self) -> &'static str {
        match self {
            Self::BitGroom => "_QuantizeBitGroomNumberOfSignificantDigits",
            Self::GranularBitRound => "_QuantizeGranularBitRoundNumberOfSignificantDigits",
            Self::BitRound => "_QuantizeBitRoundNumberOfSignificantBits",
        }
    }

    /// CF-1.12 §8.4 `algorithm` attribute value on the quantization container variable.
    pub fn cf_algorithm_name(self) -> &'static str {
        match self {
            Self::BitGroom => "bitgroom",
            Self::GranularBitRound => "granular_bitround",
            Self::BitRound => "bitround",
        }
    }

    /// CF-1.12 §8.4 precision attribute name on the quantized data variable.
    pub fn cf_precision_attr_name(self) -> &'static str {
        match self {
            Self::BitGroom | Self::GranularBitRound => "quantization_nsd",
            Self::BitRound => "quantization_nsb",
        }
    }

    /// Parse a case-insensitive mode name accepted by `netCDF4-python` and CF-1.12.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "bitgroom" | "nc_quantize_bitgroom" => Ok(Self::BitGroom),
            "granularbitround" | "granular_bitround" | "gbr" | "nc_quantize_granularbr" => {
                Ok(Self::GranularBitRound)
            }
            "bitround" | "nc_quantize_bitround" => Ok(Self::BitRound),
            other => Err(Error::InvalidDefinition(format!(
                "unknown quantization mode '{other}'"
            ))),
        }
    }
}

/// Floating-point element width eligible for quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizeFloatType {
    F32,
    F64,
}

impl QuantizeFloatType {
    fn mantissa_bits(self) -> u32 {
        match self {
            Self::F32 => F32_MANTISSA_BITS,
            Self::F64 => F64_MANTISSA_BITS,
        }
    }

    fn max_nsd(self) -> u8 {
        match self {
            Self::F32 => 7,
            Self::F64 => 15,
        }
    }
}

/// Quantization settings attached to a floating-point variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizeConfig {
    pub mode: QuantizeMode,
    /// Number of significant decimal digits (`nsd`) for `BitGroom` /
    /// `GranularBitRound`, or significant binary bits (`nsb`) for `BitRound`.
    pub precision: u8,
    /// Also emit a CF-1.12 §8.4 quantization container variable and attributes.
    pub write_cf_metadata: bool,
    /// Optional explicit name for the CF-1.12 container variable.
    pub cf_container_name: Option<String>,
    /// Optional `implementation` attribute string for the CF-1.12 container.
    pub cf_implementation: Option<String>,
}

impl QuantizeConfig {
    /// Create a quantization configuration emitting standard `netcdf-c` metadata.
    pub fn new(mode: QuantizeMode, precision: u8) -> Self {
        Self {
            mode,
            precision,
            write_cf_metadata: false,
            cf_container_name: None,
            cf_implementation: None,
        }
    }

    /// Enable CF-1.12 §8.4 container-variable metadata emission alongside `_Quantize*`.
    pub fn with_cf_metadata(mut self, enabled: bool) -> Self {
        self.write_cf_metadata = enabled;
        self
    }

    /// Override the CF-1.12 container variable name.
    pub fn with_cf_container_name(mut self, name: impl Into<String>) -> Self {
        self.cf_container_name = Some(name.into());
        self
    }

    /// Override the CF-1.12 container `implementation` attribute.
    pub fn with_cf_implementation(mut self, implementation: impl Into<String>) -> Self {
        self.cf_implementation = Some(implementation.into());
        self
    }

    /// Validate `precision` against the floating-point width and mode bounds.
    pub fn validate(&self, dtype: QuantizeFloatType) -> Result<()> {
        let (min, max, label) = match self.mode {
            QuantizeMode::BitGroom | QuantizeMode::GranularBitRound => {
                (1u8, dtype.max_nsd(), "significant decimal digits (nsd)")
            }
            QuantizeMode::BitRound => (
                1u8,
                dtype.mantissa_bits() as u8,
                "significant mantissa bits (nsb)",
            ),
        };
        if self.precision < min || self.precision > max {
            return Err(Error::InvalidDefinition(format!(
                "{:?} requires {label} in {min}..={max} for {:?}, got {}",
                self.mode, dtype, self.precision
            )));
        }
        if let Some(name) = &self.cf_container_name {
            validate_cf_container_leaf_name(name)?;
        }
        Ok(())
    }
}

/// Validate that an optional CF-1.12 container variable name is a single
/// non-empty HDF5 link leaf name (no path separators, NUL, control bytes,
/// leading/trailing whitespace, or `.` / `..`).
pub fn validate_cf_container_leaf_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.trim() != name
        || name.contains('/')
        || name.bytes().any(|b| b <= 0x1f || b == 0x7f)
    {
        return Err(Error::InvalidDefinition(format!(
            "invalid CF quantization container name '{name}': must be a single link leaf name"
        )));
    }
    Ok(())
}

/// Number of trailing mantissa bits cleared/set by `BitGroom`.
#[inline]
fn bitgroom_clear_bits(nsd: u8, mantissa_bits: u32) -> u32 {
    // Matches netcdf-c: ceil(nsd * log2(10)) + 1 explicit significant bits,
    // clamped to `mantissa_bits` so full-precision requests never mask exponent bits.
    let keep = ((f64::from(nsd) * std::f64::consts::LOG2_10).ceil() as u32).saturating_add(1);
    mantissa_bits.saturating_sub(keep.min(mantissa_bits))
}

#[derive(Clone, Copy)]
struct BinEntry32 {
    split: u32,
    exp_dec: i16,
}

#[derive(Clone, Copy)]
struct BinEntry64 {
    split: u64,
    exp_dec: i16,
}

static BIN_TABLE_F32: std::sync::LazyLock<[BinEntry32; 255]> = std::sync::LazyLock::new(|| {
    let pow10: &[f64; POW10_LEN] = &POW10_F64;
    let mut table = [BinEntry32 {
        split: u32::MAX,
        exp_dec: 0,
    }; 255];
    for (be, entry) in table.iter_mut().enumerate().skip(1) {
        let lo_bits = (be as u32) << F32_MANTISSA_BITS;
        let hi_bits = ((be as u32 + 1) << F32_MANTISSA_BITS) - 1;
        let exp_bin = be as i32 - F32_EXP_BIAS;
        let d_lo = exp_dec_from_pow10(f64::from(f32::from_bits(lo_bits)), exp_bin, pow10);
        let d_hi = exp_dec_from_pow10(f64::from(f32::from_bits(hi_bits)), exp_bin, pow10);
        let split = if d_hi > d_lo {
            let p = pow10[(d_hi - POW10_MIN_EXP) as usize];
            let mut s = (p as f32).to_bits().clamp(lo_bits, hi_bits);
            while s > lo_bits
                && exp_dec_from_pow10(f64::from(f32::from_bits(s - 1)), exp_bin, pow10) > d_lo
            {
                s -= 1;
            }
            while s <= hi_bits
                && exp_dec_from_pow10(f64::from(f32::from_bits(s)), exp_bin, pow10) == d_lo
            {
                s += 1;
            }
            s
        } else {
            u32::MAX
        };
        *entry = BinEntry32 {
            split,
            exp_dec: d_lo as i16,
        };
    }
    table
});

static BIN_TABLE_F64: std::sync::LazyLock<[BinEntry64; 2047]> = std::sync::LazyLock::new(|| {
    let pow10: &[f64; POW10_LEN] = &POW10_F64;
    let mut table = [BinEntry64 {
        split: u64::MAX,
        exp_dec: 0,
    }; 2047];
    for (be, entry) in table.iter_mut().enumerate().skip(1) {
        let lo_bits = (be as u64) << F64_MANTISSA_BITS;
        let hi_bits = ((be as u64 + 1) << F64_MANTISSA_BITS) - 1;
        let exp_bin = be as i32 - F64_EXP_BIAS;
        let d_lo = exp_dec_from_pow10(f64::from_bits(lo_bits), exp_bin, pow10);
        let d_hi = exp_dec_from_pow10(f64::from_bits(hi_bits), exp_bin, pow10);
        let split = if d_hi > d_lo {
            let p = pow10[(d_hi - POW10_MIN_EXP) as usize];
            let mut s = if p > 1.0 {
                p.to_bits().saturating_add(1)
            } else {
                p.to_bits()
            }
            .clamp(lo_bits, hi_bits);
            while s > lo_bits && exp_dec_from_pow10(f64::from_bits(s - 1), exp_bin, pow10) > d_lo {
                s -= 1;
            }
            while s <= hi_bits && exp_dec_from_pow10(f64::from_bits(s), exp_bin, pow10) == d_lo {
                s += 1;
            }
            s
        } else {
            u64::MAX
        };
        *entry = BinEntry64 {
            split,
            exp_dec: d_lo as i16,
        };
    }
    table
});

/// Compute decimal exponent for `abs_val` using the precomputed `pow10` table.
#[inline]
fn exp_dec_from_pow10(abs_val: f64, exp_bin: i32, pow10: &[f64; POW10_LEN]) -> i32 {
    // Matches netcdf-c 4.10 / NCO empirically across normal, subnormal, and
    // power-of-10 values (exact powers >= 10 use the lower decade while values
    // <= 1 use floor(log10)).
    let mut exp_dec =
        (((i64::from(exp_bin) * LOG10_2_Q32) >> 32) as i32).clamp(POW10_MIN_EXP, POW10_MAX_EXP);
    let idx = (exp_dec - POW10_MIN_EXP) as usize;
    if abs_val > 1.0 {
        if exp_dec < POW10_MAX_EXP && abs_val > pow10[idx + 1] {
            exp_dec += 1;
        } else if exp_dec > POW10_MIN_EXP && abs_val <= pow10[idx] {
            exp_dec -= 1;
        }
    } else if exp_dec < POW10_MAX_EXP && abs_val >= pow10[idx + 1] {
        exp_dec += 1;
    } else if exp_dec > POW10_MIN_EXP && abs_val < pow10[idx] {
        exp_dec -= 1;
    }
    exp_dec
}

/// Convert `(nsd, exp_dec, exp_bin)` to clamped significant mantissa bits without `libm`.
#[inline]
fn keep_bits_from_exponents(exp_dec: i32, exp_bin: i32, nsd: u8, mantissa_bits: u32) -> u32 {
    let offset = i32::from(nsd) - exp_dec - 1;
    let dec_bits = ((i64::from(offset) * LOG2_10_Q32) >> 32) as i32 + i32::from(offset != 0);
    (dec_bits + exp_bin).clamp(0, mantissa_bits as i32) as u32
}

/// Branchless normal-path lookup for `GranularBitRound` on `f32`.
#[inline]
fn granular_keep_bits_f32(abs_bits: u32, nsd: u8, bin: &[BinEntry32; 255]) -> u32 {
    let be = (abs_bits >> F32_MANTISSA_BITS) as usize;
    if be > 0 {
        let e = bin[be];
        let exp_dec = i32::from(e.exp_dec) + i32::from(abs_bits >= e.split);
        keep_bits_from_exponents(exp_dec, be as i32 - F32_EXP_BIAS, nsd, F32_MANTISSA_BITS)
    } else {
        let exp_bin = -126 - (abs_bits.leading_zeros() as i32 - 8);
        let exp_dec = exp_dec_from_pow10(f64::from(f32::from_bits(abs_bits)), exp_bin, &POW10_F64);
        keep_bits_from_exponents(exp_dec, exp_bin, nsd, F32_MANTISSA_BITS)
    }
}

/// Branchless normal-path lookup for `GranularBitRound` on `f64`.
#[inline]
fn granular_keep_bits_f64(abs_bits: u64, nsd: u8, bin: &[BinEntry64; 2047]) -> u32 {
    let be = (abs_bits >> F64_MANTISSA_BITS) as usize;
    if be > 0 {
        let e = bin[be];
        let exp_dec = i32::from(e.exp_dec) + i32::from(abs_bits >= e.split);
        keep_bits_from_exponents(exp_dec, be as i32 - F64_EXP_BIAS, nsd, F64_MANTISSA_BITS)
    } else {
        let exp_bin = -1022 - (abs_bits.leading_zeros() as i32 - 11);
        let exp_dec = exp_dec_from_pow10(f64::from_bits(abs_bits), exp_bin, &POW10_F64);
        keep_bits_from_exponents(exp_dec, exp_bin, nsd, F64_MANTISSA_BITS)
    }
}

#[inline]
fn round_bits_u32(bits: u32, clear: u32) -> u32 {
    if clear == 0 {
        return bits;
    }
    let mask = (1u32 << clear) - 1;
    let half = 1u32 << (clear - 1);
    let rounded = bits.wrapping_add(half) & !mask;
    if (rounded & F32_EXP_MASK) == F32_EXP_MASK {
        // Clamp finite carry-out back to +/-f32::MAX instead of fabricating Inf.
        (bits & !F32_ABS_MASK) | (F32_EXP_MASK - 1)
    } else {
        rounded
    }
}

#[inline]
fn round_bits_u64(bits: u64, clear: u32) -> u64 {
    if clear == 0 {
        return bits;
    }
    let mask = (1u64 << clear) - 1;
    let half = 1u64 << (clear - 1);
    let rounded = bits.wrapping_add(half) & !mask;
    if (rounded & F64_EXP_MASK) == F64_EXP_MASK {
        // Clamp finite carry-out back to +/-f64::MAX instead of fabricating Inf.
        (bits & !F64_ABS_MASK) | (F64_EXP_MASK - 1)
    } else {
        rounded
    }
}

#[inline]
fn is_exempt_u32(bits: u32, exempt: &[u32]) -> bool {
    (bits & F32_EXP_MASK) == F32_EXP_MASK || (bits & F32_ABS_MASK) == 0 || exempt.contains(&bits)
}

#[inline]
fn is_exempt_u64(bits: u64, exempt: &[u64]) -> bool {
    (bits & F64_EXP_MASK) == F64_EXP_MASK || (bits & F64_ABS_MASK) == 0 || exempt.contains(&bits)
}

fn quantize_f32_le_slice_seq(
    bytes: &mut [u8],
    config: &QuantizeConfig,
    element_offset: u64,
    exempt: &[u32],
    clear_bits: u32,
    mask: u32,
) {
    let has_exempt = !exempt.is_empty();
    let precision = config.precision;
    match (config.mode, has_exempt) {
        (QuantizeMode::BitGroom, _) if clear_bits == 0 => {}
        (QuantizeMode::BitGroom, false) => {
            for (idx, chunk) in bytes.chunks_exact_mut(4).enumerate() {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if (bits & F32_EXP_MASK) != F32_EXP_MASK && (bits & F32_ABS_MASK) != 0 {
                    let out = if (element_offset.wrapping_add(idx as u64) & 1) == 0 {
                        bits & !mask
                    } else {
                        bits | mask
                    };
                    chunk.copy_from_slice(&out.to_le_bytes());
                }
            }
        }
        (QuantizeMode::BitGroom, true) => {
            for (idx, chunk) in bytes.chunks_exact_mut(4).enumerate() {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !is_exempt_u32(bits, exempt) {
                    let out = if (element_offset.wrapping_add(idx as u64) & 1) == 0 {
                        bits & !mask
                    } else {
                        bits | mask
                    };
                    chunk.copy_from_slice(&out.to_le_bytes());
                }
            }
        }
        (QuantizeMode::BitRound, false) => {
            for chunk in bytes.chunks_exact_mut(4) {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if (bits & F32_EXP_MASK) != F32_EXP_MASK && (bits & F32_ABS_MASK) != 0 {
                    chunk.copy_from_slice(&round_bits_u32(bits, clear_bits).to_le_bytes());
                }
            }
        }
        (QuantizeMode::BitRound, true) => {
            for chunk in bytes.chunks_exact_mut(4) {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !is_exempt_u32(bits, exempt) {
                    chunk.copy_from_slice(&round_bits_u32(bits, clear_bits).to_le_bytes());
                }
            }
        }
        (QuantizeMode::GranularBitRound, false) => {
            let bin: &[BinEntry32; 255] = &BIN_TABLE_F32;
            for chunk in bytes.chunks_exact_mut(4) {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let abs_bits = bits & F32_ABS_MASK;
                if (bits & F32_EXP_MASK) != F32_EXP_MASK && abs_bits != 0 {
                    let keep = granular_keep_bits_f32(abs_bits, precision, bin);
                    chunk.copy_from_slice(
                        &round_bits_u32(bits, F32_MANTISSA_BITS - keep).to_le_bytes(),
                    );
                }
            }
        }
        (QuantizeMode::GranularBitRound, true) => {
            let bin: &[BinEntry32; 255] = &BIN_TABLE_F32;
            for chunk in bytes.chunks_exact_mut(4) {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !is_exempt_u32(bits, exempt) {
                    let keep = granular_keep_bits_f32(bits & F32_ABS_MASK, precision, bin);
                    chunk.copy_from_slice(
                        &round_bits_u32(bits, F32_MANTISSA_BITS - keep).to_le_bytes(),
                    );
                }
            }
        }
    }
}

fn quantize_f64_le_slice_seq(
    bytes: &mut [u8],
    config: &QuantizeConfig,
    element_offset: u64,
    exempt: &[u64],
    clear_bits: u32,
    mask: u64,
) {
    let has_exempt = !exempt.is_empty();
    let precision = config.precision;
    match (config.mode, has_exempt) {
        (QuantizeMode::BitGroom, _) if clear_bits == 0 => {}
        (QuantizeMode::BitGroom, false) => {
            for (idx, chunk) in bytes.chunks_exact_mut(8).enumerate() {
                let bits = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if (bits & F64_EXP_MASK) != F64_EXP_MASK && (bits & F64_ABS_MASK) != 0 {
                    let out = if (element_offset.wrapping_add(idx as u64) & 1) == 0 {
                        bits & !mask
                    } else {
                        bits | mask
                    };
                    chunk.copy_from_slice(&out.to_le_bytes());
                }
            }
        }
        (QuantizeMode::BitGroom, true) => {
            for (idx, chunk) in bytes.chunks_exact_mut(8).enumerate() {
                let bits = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if !is_exempt_u64(bits, exempt) {
                    let out = if (element_offset.wrapping_add(idx as u64) & 1) == 0 {
                        bits & !mask
                    } else {
                        bits | mask
                    };
                    chunk.copy_from_slice(&out.to_le_bytes());
                }
            }
        }
        (QuantizeMode::BitRound, false) => {
            for chunk in bytes.chunks_exact_mut(8) {
                let bits = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if (bits & F64_EXP_MASK) != F64_EXP_MASK && (bits & F64_ABS_MASK) != 0 {
                    chunk.copy_from_slice(&round_bits_u64(bits, clear_bits).to_le_bytes());
                }
            }
        }
        (QuantizeMode::BitRound, true) => {
            for chunk in bytes.chunks_exact_mut(8) {
                let bits = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if !is_exempt_u64(bits, exempt) {
                    chunk.copy_from_slice(&round_bits_u64(bits, clear_bits).to_le_bytes());
                }
            }
        }
        (QuantizeMode::GranularBitRound, false) => {
            let bin: &[BinEntry64; 2047] = &BIN_TABLE_F64;
            for chunk in bytes.chunks_exact_mut(8) {
                let bits = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let abs_bits = bits & F64_ABS_MASK;
                if (bits & F64_EXP_MASK) != F64_EXP_MASK && abs_bits != 0 {
                    let keep = granular_keep_bits_f64(abs_bits, precision, bin);
                    chunk.copy_from_slice(
                        &round_bits_u64(bits, F64_MANTISSA_BITS - keep).to_le_bytes(),
                    );
                }
            }
        }
        (QuantizeMode::GranularBitRound, true) => {
            let bin: &[BinEntry64; 2047] = &BIN_TABLE_F64;
            for chunk in bytes.chunks_exact_mut(8) {
                let bits = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if !is_exempt_u64(bits, exempt) {
                    let keep = granular_keep_bits_f64(bits & F64_ABS_MASK, precision, bin);
                    chunk.copy_from_slice(
                        &round_bits_u64(bits, F64_MANTISSA_BITS - keep).to_le_bytes(),
                    );
                }
            }
        }
    }
}

/// Quantize little-endian `f32` bytes in place with zero heap allocation.
pub fn quantize_f32_le_in_place(
    bytes: &mut [u8],
    config: &QuantizeConfig,
    element_offset: u64,
    exempt_bits: &[u32],
) -> Result<()> {
    config.validate(QuantizeFloatType::F32)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::InvalidDefinition(format!(
            "f32 quantization buffer length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    let clear_bits = match config.mode {
        QuantizeMode::BitGroom => bitgroom_clear_bits(config.precision, F32_MANTISSA_BITS),
        QuantizeMode::BitRound => F32_MANTISSA_BITS - u32::from(config.precision),
        QuantizeMode::GranularBitRound => 0,
    };
    let mask = if clear_bits == 0 {
        0
    } else {
        (1u32 << clear_bits) - 1
    };

    #[cfg(feature = "rayon")]
    if bytes.len() / 4 >= PARALLEL_THRESHOLD_ELEMS {
        let chunk_bytes = PARALLEL_CHUNK_ELEMS * 4;
        bytes
            .par_chunks_mut(chunk_bytes)
            .enumerate()
            .for_each(|(cidx, slice)| {
                let off = element_offset.wrapping_add((cidx * PARALLEL_CHUNK_ELEMS) as u64);
                quantize_f32_le_slice_seq(slice, config, off, exempt_bits, clear_bits, mask);
            });
        return Ok(());
    }

    quantize_f32_le_slice_seq(bytes, config, element_offset, exempt_bits, clear_bits, mask);
    Ok(())
}

/// Quantize little-endian `f64` bytes in place with zero heap allocation.
pub fn quantize_f64_le_in_place(
    bytes: &mut [u8],
    config: &QuantizeConfig,
    element_offset: u64,
    exempt_bits: &[u64],
) -> Result<()> {
    config.validate(QuantizeFloatType::F64)?;
    if bytes.len() % 8 != 0 {
        return Err(Error::InvalidDefinition(format!(
            "f64 quantization buffer length {} is not a multiple of 8",
            bytes.len()
        )));
    }
    let clear_bits = match config.mode {
        QuantizeMode::BitGroom => bitgroom_clear_bits(config.precision, F64_MANTISSA_BITS),
        QuantizeMode::BitRound => F64_MANTISSA_BITS - u32::from(config.precision),
        QuantizeMode::GranularBitRound => 0,
    };
    let mask = if clear_bits == 0 {
        0
    } else {
        (1u64 << clear_bits) - 1
    };

    #[cfg(feature = "rayon")]
    if bytes.len() / 8 >= PARALLEL_THRESHOLD_ELEMS {
        let chunk_bytes = PARALLEL_CHUNK_ELEMS * 8;
        bytes
            .par_chunks_mut(chunk_bytes)
            .enumerate()
            .for_each(|(cidx, slice)| {
                let off = element_offset.wrapping_add((cidx * PARALLEL_CHUNK_ELEMS) as u64);
                quantize_f64_le_slice_seq(slice, config, off, exempt_bits, clear_bits, mask);
            });
        return Ok(());
    }

    quantize_f64_le_slice_seq(bytes, config, element_offset, exempt_bits, clear_bits, mask);
    Ok(())
}
