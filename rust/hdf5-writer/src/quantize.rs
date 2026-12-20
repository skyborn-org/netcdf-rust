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

/// Explicit mantissa bits for IEEE-754 binary64 (`f64`).
const F64_MANTISSA_BITS: u32 = 52;
const F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
const F64_ABS_MASK: u64 = 0x7fff_ffff_ffff_ffff;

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
        Ok(())
    }
}

/// Number of trailing mantissa bits cleared/set by `BitGroom`.
#[inline]
fn bitgroom_clear_bits(nsd: u8, mantissa_bits: u32) -> u32 {
    // Matches netcdf-c: ceil(nsd * log2(10)) + 1 explicit significant bits,
    // clamped to `mantissa_bits` so full-precision requests never mask exponent bits.
    let keep = ((f64::from(nsd) * std::f64::consts::LOG2_10).ceil() as u32).saturating_add(1);
    mantissa_bits.saturating_sub(keep.min(mantissa_bits))
}

/// Dynamic number of explicit significant mantissa bits required for `abs_val`
/// to preserve `nsd` decimal digits under `GranularBitRound`.
#[inline]
fn granular_keep_bits(abs_val: f64, nsd: u8, mantissa_bits: u32) -> u32 {
    // Matches netcdf-c 4.10 / NCO empirically across normal, subnormal, and
    // power-of-10 values (exact powers >= 10 use the lower decade while values
    // <= 1 use floor(log10)); keeping the math in log2 avoids powi underflow.
    let exp_bin = abs_val.log2().floor();
    let exp_dec = if abs_val > 1.0 {
        abs_val.log10().ceil() - 1.0
    } else {
        abs_val.log10().floor()
    };
    let keep =
        ((f64::from(nsd) - exp_dec - 1.0) * std::f64::consts::LOG2_10 + exp_bin).ceil() as i32;
    keep.clamp(0, mantissa_bits as i32) as u32
}

#[inline]
fn round_bits_u32(bits: u32, clear: u32) -> u32 {
    if clear == 0 {
        return bits;
    }
    let mask = (1u32 << clear) - 1;
    let half = 1u32 << (clear - 1);
    bits.wrapping_add(half) & !mask
}

#[inline]
fn round_bits_u64(bits: u64, clear: u32) -> u64 {
    if clear == 0 {
        return bits;
    }
    let mask = (1u64 << clear) - 1;
    let half = 1u64 << (clear - 1);
    bits.wrapping_add(half) & !mask
}

#[inline]
fn is_exempt_u32(bits: u32, exempt: &[u32]) -> bool {
    (bits & F32_EXP_MASK) == F32_EXP_MASK || (bits & F32_ABS_MASK) == 0 || exempt.contains(&bits)
}

#[inline]
fn is_exempt_u64(bits: u64, exempt: &[u64]) -> bool {
    (bits & F64_EXP_MASK) == F64_EXP_MASK || (bits & F64_ABS_MASK) == 0 || exempt.contains(&bits)
}

#[inline]
fn quantize_one_f32(
    bits: u32,
    mode: QuantizeMode,
    precision: u8,
    global_index: u64,
    clear_bits: u32,
    mask: u32,
) -> u32 {
    match mode {
        QuantizeMode::BitGroom => {
            if clear_bits == 0 {
                bits
            } else if (global_index & 1) == 0 {
                bits & !mask
            } else {
                bits | mask
            }
        }
        QuantizeMode::BitRound => round_bits_u32(bits, clear_bits),
        QuantizeMode::GranularBitRound => {
            let abs_val = f64::from(f32::from_bits(bits & F32_ABS_MASK));
            let keep = granular_keep_bits(abs_val, precision, F32_MANTISSA_BITS);
            round_bits_u32(bits, F32_MANTISSA_BITS - keep)
        }
    }
}

#[inline]
fn quantize_one_f64(
    bits: u64,
    mode: QuantizeMode,
    precision: u8,
    global_index: u64,
    clear_bits: u32,
    mask: u64,
) -> u64 {
    match mode {
        QuantizeMode::BitGroom => {
            if clear_bits == 0 {
                bits
            } else if (global_index & 1) == 0 {
                bits & !mask
            } else {
                bits | mask
            }
        }
        QuantizeMode::BitRound => round_bits_u64(bits, clear_bits),
        QuantizeMode::GranularBitRound => {
            let abs_val = f64::from_bits(bits & F64_ABS_MASK);
            let keep = granular_keep_bits(abs_val, precision, F64_MANTISSA_BITS);
            round_bits_u64(bits, F64_MANTISSA_BITS - keep)
        }
    }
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
    for (idx, chunk) in bytes.chunks_exact_mut(4).enumerate() {
        let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let skip = if has_exempt {
            is_exempt_u32(bits, exempt)
        } else {
            (bits & F32_EXP_MASK) == F32_EXP_MASK || (bits & F32_ABS_MASK) == 0
        };
        if !skip {
            let out = quantize_one_f32(
                bits,
                config.mode,
                config.precision,
                element_offset.wrapping_add(idx as u64),
                clear_bits,
                mask,
            );
            chunk.copy_from_slice(&out.to_le_bytes());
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
    for (idx, chunk) in bytes.chunks_exact_mut(8).enumerate() {
        let bits = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let skip = if has_exempt {
            is_exempt_u64(bits, exempt)
        } else {
            (bits & F64_EXP_MASK) == F64_EXP_MASK || (bits & F64_ABS_MASK) == 0
        };
        if !skip {
            let out = quantize_one_f64(
                bits,
                config.mode,
                config.precision,
                element_offset.wrapping_add(idx as u64),
                clear_bits,
                mask,
            );
            chunk.copy_from_slice(&out.to_le_bytes());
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
