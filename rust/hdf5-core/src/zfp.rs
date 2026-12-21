#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::arithmetic_side_effects, clippy::indexing_slicing)
)]

//! Pure-Rust ZFP scientific floating-point codec (`FILTER_ZFP`, HDF5 filter ID 32013).
//!
//! Implements Lindstrom's separable `4^d` lifted orthogonal block transform (1D–4D),
//! negabinary integer coding, sequency-order permutation, and embedded bit-plane group
//! coding across `rate`, `precision`, `accuracy`, `expert`, and `reversible` modes.
//!
//! See `docs/lossy-codecs.md` for the exact 10-word `H5Z-ZFP` `cd_values` layout,
//! self-describing `ZFP1` chunk framing, non-finite preservation, and C-plugin interop notes.

use crate::codec::{
    check_dims_match, checked_float_chunk_sizes, decode_cd_dims, decode_le_floats_to_f64,
    encode_cd_dims, is_nc_fill_bits, pack_f64_cd_words, parse_nonneg_finite_f64, parse_stream_dims,
    read_raw_bits_u64, read_u16_le, row_major_strides, try_zeroed_vec, unpack_f64_cd_words,
    CodecError, CodecResult, FloatElemKind,
};

/// `H5Z-ZFP` mode codes stored in `cd_values[0]`.
pub const ZFP_MODE_RATE: u32 = 1;
pub const ZFP_MODE_PRECISION: u32 = 2;
pub const ZFP_MODE_ACCURACY: u32 = 3;
pub const ZFP_MODE_EXPERT: u32 = 4;
pub const ZFP_MODE_REVERSIBLE: u32 = 5;

/// Official ZFP datatype codes stored in `cd_values[1]`.
pub const ZFP_TYPE_FLOAT: u32 = 3;
pub const ZFP_TYPE_DOUBLE: u32 = 4;

/// Canonical `H5Z-ZFP` client-data element count (`[mode, type, p0..p3, d0..d3]`).
pub const ZFP_CD_NELMTS: usize = 10;

/// Maximum precision bit-planes supported by ZFP (`f64` width).
pub const ZFP_MAX_PRECISION: u32 = 64;

/// Minimum IEEE-754 `f64` subnormal exponent used as the default expert `minexp`.
pub const ZFP_MIN_EXP_DEFAULT: i32 = -1074;

const ZFP_MAGIC: &[u8; 4] = b"ZFP1";
const ZFP_STREAM_VERSION: u8 = 1;
const ZFP_BLOCK_EDGE: usize = 4;
const ZFP_MAX_BLOCK_ELEMS: usize = 256; // 4^4
const ZFP_EMAX_BIAS: i32 = 1075;
const ZFP_EMAX_BITS: usize = 12;
const ZFP_TOP_PLANE_BITS: usize = 6;
const ZFP_BLOCK_BITS_WIDTH: usize = 16;
const ZFP_NEGA_MASK64: u64 = 0xaaaa_aaaa_aaaa_aaaa;
const ZFP_PREC_BITS_F32: i32 = 28;
const ZFP_PREC_BITS_F64: i32 = 54;
const ZFP_BLOCK_TAG_ZERO: u8 = 0;
const ZFP_BLOCK_TAG_TRANSFORM: u8 = 1;
const ZFP_BLOCK_TAG_RAW: u8 = 2;

/// Fixed-point and lossless mode selector for ZFP compression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZfpMode {
    /// Fixed bit budget in bits per floating-point value (`> 0`, finite).
    Rate(f64),
    /// Fixed transform-domain bit-plane precision (`1..=64`).
    Precision(u32),
    /// Guaranteed absolute error bound `|x - x_hat| <= tol` (`>= 0`, finite; `0.0` is lossless).
    Accuracy(f64),
    /// Explicit ZFP expert bitstream bounds.
    Expert {
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
    },
    /// Bit-exact lossless reversible mode.
    Reversible,
}

/// Validated typed configuration for `FILTER_ZFP`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZfpConfig {
    pub mode: ZfpMode,
}

impl Default for ZfpConfig {
    fn default() -> Self {
        Self {
            mode: ZfpMode::Reversible,
        }
    }
}

impl ZfpConfig {
    /// Validate mode parameters against element datatype and chunk dimensionality (`1..=4`).
    pub fn validate(&self, kind: FloatElemKind, ndim: usize) -> CodecResult<()> {
        if ndim == 0 || ndim > 4 {
            return Err(CodecError::Invalid(format!(
                "ZFP: rank must be in 1..=4, got {ndim}"
            )));
        }
        let block_elems = block_elem_count(ndim)?;
        let elem_bits = (kind.byte_size().saturating_mul(8)) as u32;
        let max_rate_bits = u32::try_from(block_elems)
            .unwrap_or(u32::MAX)
            .saturating_mul(elem_bits.saturating_add(16));
        match self.mode {
            ZfpMode::Rate(rate) => {
                if !rate.is_finite() || rate <= 0.0 {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: rate must be finite and > 0, got {rate}"
                    )));
                }
                let max_rate = f64::from(elem_bits.saturating_add(16));
                if rate > max_rate {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: rate {rate} exceeds maximum {max_rate} bits/value for {kind:?}"
                    )));
                }
            }
            ZfpMode::Precision(prec) => {
                if prec == 0 || prec > ZFP_MAX_PRECISION {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: precision must be in 1..={ZFP_MAX_PRECISION}, got {prec}"
                    )));
                }
            }
            ZfpMode::Accuracy(tol) => {
                if !tol.is_finite() || tol < 0.0 {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: accuracy tolerance must be finite and >= 0, got {tol}"
                    )));
                }
            }
            ZfpMode::Expert {
                minbits,
                maxbits,
                maxprec,
                minexp,
            } => {
                if maxbits == 0
                    || minbits > maxbits
                    || maxbits > max_rate_bits.max(u32::from(u16::MAX))
                {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: expert bit bounds invalid (minbits={minbits}, maxbits={maxbits})"
                    )));
                }
                if maxprec == 0 || maxprec > ZFP_MAX_PRECISION {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: expert maxprec must be in 1..={ZFP_MAX_PRECISION}, got {maxprec}"
                    )));
                }
                if !(-1075..=1024).contains(&minexp) {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: expert minexp {minexp} outside [-1075, 1024]"
                    )));
                }
            }
            ZfpMode::Reversible => {}
        }
        Ok(())
    }

    /// Encode this configuration into the canonical 10-word `H5Z-ZFP` `cd_values` layout.
    pub fn to_cd_values(&self, kind: FloatElemKind, dims: &[u32]) -> CodecResult<Vec<u32>> {
        self.validate(kind, dims.len())?;
        let cd_dims = encode_cd_dims(dims, "ZFP")?;
        let zfp_type = match kind {
            FloatElemKind::F32 => ZFP_TYPE_FLOAT,
            FloatElemKind::F64 => ZFP_TYPE_DOUBLE,
        };
        let (mode_code, p0, p1, p2, p3) = match self.mode {
            ZfpMode::Rate(rate) => {
                let [lo, hi] = pack_f64_cd_words(rate);
                (ZFP_MODE_RATE, lo, hi, 0, 0)
            }
            ZfpMode::Precision(prec) => (ZFP_MODE_PRECISION, prec, 0, 0, 0),
            ZfpMode::Accuracy(tol) => {
                let [lo, hi] = pack_f64_cd_words(tol);
                (ZFP_MODE_ACCURACY, lo, hi, 0, 0)
            }
            ZfpMode::Expert {
                minbits,
                maxbits,
                maxprec,
                minexp,
            } => (
                ZFP_MODE_EXPERT,
                minbits,
                maxbits,
                maxprec,
                u32::from_le_bytes(minexp.to_le_bytes()),
            ),
            ZfpMode::Reversible => (ZFP_MODE_REVERSIBLE, 0, 0, 0, 0),
        };
        Ok(vec![
            mode_code, zfp_type, p0, p1, p2, p3, cd_dims[0], cd_dims[1], cd_dims[2], cd_dims[3],
        ])
    }

    /// Parse and validate a 10-word `H5Z-ZFP` `cd_values` slice.
    pub fn from_cd_values(cd_values: &[u32]) -> CodecResult<(Self, FloatElemKind, Vec<u32>)> {
        if cd_values.len() != ZFP_CD_NELMTS {
            return Err(CodecError::Invalid(format!(
                "ZFP: expected {ZFP_CD_NELMTS} cd_values, got {}",
                cd_values.len()
            )));
        }
        let mode_code = *cd_values
            .first()
            .ok_or_else(|| CodecError::Invalid("ZFP: missing mode code".into()))?;
        let type_code = *cd_values
            .get(1)
            .ok_or_else(|| CodecError::Invalid("ZFP: missing datatype code".into()))?;
        let p0 = *cd_values
            .get(2)
            .ok_or_else(|| CodecError::Invalid("ZFP: missing parameter 0".into()))?;
        let p1 = *cd_values
            .get(3)
            .ok_or_else(|| CodecError::Invalid("ZFP: missing parameter 1".into()))?;
        let p2 = *cd_values
            .get(4)
            .ok_or_else(|| CodecError::Invalid("ZFP: missing parameter 2".into()))?;
        let p3 = *cd_values
            .get(5)
            .ok_or_else(|| CodecError::Invalid("ZFP: missing parameter 3".into()))?;
        let dim_words = cd_values
            .get(6..10)
            .ok_or_else(|| CodecError::Invalid("ZFP: missing chunk dimensions".into()))?;
        let kind = match type_code {
            ZFP_TYPE_FLOAT => FloatElemKind::F32,
            ZFP_TYPE_DOUBLE => FloatElemKind::F64,
            other => {
                return Err(CodecError::Unsupported(format!(
                    "ZFP: unsupported datatype code {other} (expected {ZFP_TYPE_FLOAT}=f32 or {ZFP_TYPE_DOUBLE}=f64)"
                )));
            }
        };
        let dims = decode_cd_dims(dim_words, "ZFP")?;
        let mode = match mode_code {
            ZFP_MODE_RATE => ZfpMode::Rate(unpack_f64_cd_words(p0, p1)),
            ZFP_MODE_PRECISION => {
                if p1 != 0 || p2 != 0 || p3 != 0 {
                    return Err(CodecError::Invalid(
                        "ZFP: unused precision cd_values must be zero".into(),
                    ));
                }
                ZfpMode::Precision(p0)
            }
            ZFP_MODE_ACCURACY => {
                if p2 != 0 || p3 != 0 {
                    return Err(CodecError::Invalid(
                        "ZFP: unused accuracy cd_values must be zero".into(),
                    ));
                }
                ZfpMode::Accuracy(unpack_f64_cd_words(p0, p1))
            }
            ZFP_MODE_EXPERT => ZfpMode::Expert {
                minbits: p0,
                maxbits: p1,
                maxprec: p2,
                minexp: i32::from_le_bytes(p3.to_le_bytes()),
            },
            ZFP_MODE_REVERSIBLE => {
                if p0 != 0 || p1 != 0 || p2 != 0 || p3 != 0 {
                    return Err(CodecError::Invalid(
                        "ZFP: unused reversible cd_values must be zero".into(),
                    ));
                }
                ZfpMode::Reversible
            }
            other => {
                return Err(CodecError::Invalid(format!(
                    "ZFP: unsupported mode code {other} (expected 1..=5)"
                )));
            }
        };
        let cfg = Self { mode };
        cfg.validate(kind, dims.len())?;
        Ok((cfg, kind, dims))
    }

    /// Parse a compact string spec (`"zfp"` or `"zfp:mode=accuracy,tolerance=1e-3"`).
    pub fn from_spec(spec: &str, complevel: Option<u32>) -> CodecResult<Self> {
        let trimmed = spec.trim();
        let rest = if trimmed.eq_ignore_ascii_case("zfp") {
            ""
        } else if let Some(tail) = trimmed
            .strip_prefix("zfp:")
            .or_else(|| trimmed.strip_prefix("ZFP:"))
        {
            tail
        } else {
            return Err(CodecError::Invalid(format!(
                "ZFP: invalid compression spec {spec:?}"
            )));
        };
        if rest.is_empty() {
            return Ok(match complevel {
                Some(p) => Self {
                    mode: ZfpMode::Precision(p),
                },
                None => Self::default(),
            });
        }
        let mut mode_name: Option<String> = None;
        let mut rate: Option<f64> = None;
        let mut precision: Option<u32> = None;
        let mut tolerance: Option<f64> = None;
        let mut minbits: Option<u32> = None;
        let mut maxbits: Option<u32> = None;
        let mut maxprec: Option<u32> = None;
        let mut minexp: Option<i32> = None;

        for entry in rest.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = entry.split_once('=').ok_or_else(|| {
                CodecError::Invalid(format!("ZFP: expected key=value entry, got {entry:?}"))
            })?;
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "mode" => mode_name = Some(val.to_ascii_lowercase()),
                "rate" => rate = Some(parse_nonneg_finite_f64(val, "rate", "ZFP")?),
                "precision" | "prec" => {
                    precision = Some(val.parse::<u32>().map_err(|_| {
                        CodecError::Invalid(format!("ZFP: invalid precision integer {val:?}"))
                    })?);
                }
                "tolerance" | "accuracy" | "tol" => {
                    tolerance = Some(parse_nonneg_finite_f64(val, "tolerance", "ZFP")?);
                }
                "minbits" => {
                    minbits = Some(val.parse::<u32>().map_err(|_| {
                        CodecError::Invalid(format!("ZFP: invalid minbits integer {val:?}"))
                    })?);
                }
                "maxbits" => {
                    maxbits = Some(val.parse::<u32>().map_err(|_| {
                        CodecError::Invalid(format!("ZFP: invalid maxbits integer {val:?}"))
                    })?);
                }
                "maxprec" => {
                    maxprec = Some(val.parse::<u32>().map_err(|_| {
                        CodecError::Invalid(format!("ZFP: invalid maxprec integer {val:?}"))
                    })?);
                }
                "minexp" => {
                    minexp = Some(val.parse::<i32>().map_err(|_| {
                        CodecError::Invalid(format!("ZFP: invalid minexp integer {val:?}"))
                    })?);
                }
                other => {
                    return Err(CodecError::Invalid(format!(
                        "ZFP: unknown parameter {other:?}"
                    )));
                }
            }
        }
        let chosen = match mode_name.as_deref() {
            Some(m) => m,
            None => match (
                rate.is_some(),
                precision.is_some(),
                tolerance.is_some(),
                minbits.is_some() || maxbits.is_some() || maxprec.is_some() || minexp.is_some(),
            ) {
                (true, false, false, false) => "rate",
                (false, true, false, false) => "precision",
                (false, false, true, false) => "accuracy",
                (false, false, false, true) => "expert",
                (false, false, false, false) => {
                    return Ok(match complevel {
                        Some(p) => Self {
                            mode: ZfpMode::Precision(p),
                        },
                        None => Self::default(),
                    });
                }
                _ => {
                    return Err(CodecError::Invalid(
                        "ZFP: conflicting mode parameters without explicit 'mode='".into(),
                    ));
                }
            },
        };
        let has_expert =
            minbits.is_some() || maxbits.is_some() || maxprec.is_some() || minexp.is_some();
        let mode = match chosen {
            "rate" => {
                if precision.is_some() || tolerance.is_some() || has_expert || complevel.is_some() {
                    return Err(CodecError::Invalid(
                        "ZFP: rate mode does not accept precision, tolerance, expert, or complevel parameters"
                            .into(),
                    ));
                }
                let r = rate
                    .ok_or_else(|| CodecError::Invalid("ZFP: rate mode requires 'rate='".into()))?;
                ZfpMode::Rate(r)
            }
            "precision" | "prec" => {
                if rate.is_some() || tolerance.is_some() || has_expert {
                    return Err(CodecError::Invalid(
                        "ZFP: precision mode does not accept rate, tolerance, or expert parameters"
                            .into(),
                    ));
                }
                if let (Some(p), Some(cl)) = (precision, complevel) {
                    if p != cl {
                        return Err(CodecError::Invalid(format!(
                            "ZFP: conflicting precision={p} and complevel={cl}"
                        )));
                    }
                }
                let p = precision.or(complevel).ok_or_else(|| {
                    CodecError::Invalid("ZFP: precision mode requires 'precision='".into())
                })?;
                ZfpMode::Precision(p)
            }
            "accuracy" | "tolerance" | "tol" => {
                if rate.is_some() || precision.is_some() || has_expert || complevel.is_some() {
                    return Err(CodecError::Invalid(
                        "ZFP: accuracy mode does not accept rate, precision, expert, or complevel parameters"
                            .into(),
                    ));
                }
                let t = tolerance.ok_or_else(|| {
                    CodecError::Invalid("ZFP: accuracy mode requires 'tolerance='".into())
                })?;
                ZfpMode::Accuracy(t)
            }
            "expert" => {
                if rate.is_some()
                    || precision.is_some()
                    || tolerance.is_some()
                    || complevel.is_some()
                {
                    return Err(CodecError::Invalid(
                        "ZFP: expert mode does not accept rate, precision, tolerance, or complevel parameters"
                            .into(),
                    ));
                }
                ZfpMode::Expert {
                    minbits: minbits.unwrap_or(0),
                    maxbits: maxbits.ok_or_else(|| {
                        CodecError::Invalid("ZFP: expert mode requires 'maxbits='".into())
                    })?,
                    maxprec: maxprec.unwrap_or(ZFP_MAX_PRECISION),
                    minexp: minexp.unwrap_or(ZFP_MIN_EXP_DEFAULT),
                }
            }
            "reversible" | "lossless" => {
                if rate.is_some()
                    || precision.is_some()
                    || tolerance.is_some()
                    || has_expert
                    || complevel.is_some()
                {
                    return Err(CodecError::Invalid(
                        "ZFP: reversible mode does not accept rate, precision, tolerance, expert, or complevel parameters"
                            .into(),
                    ));
                }
                ZfpMode::Reversible
            }
            other => {
                return Err(CodecError::Invalid(format!(
                    "ZFP: unknown mode {other:?} (expected rate, precision, accuracy, expert, reversible)"
                )));
            }
        };
        Ok(Self { mode })
    }
}

/// Compress a raw little-endian floating-point chunk using `H5Z-ZFP` `cd_values`.
pub fn compress_filter(
    src: &[u8],
    client_data: &[u32],
    element_size: usize,
) -> CodecResult<Vec<u8>> {
    let (cfg, kind, dims) = ZfpConfig::from_cd_values(client_data)?;
    if element_size != kind.byte_size() {
        return Err(CodecError::Invalid(format!(
            "ZFP: element_size {element_size} does not match cd_values datatype width {}",
            kind.byte_size()
        )));
    }
    compress(src, &cfg, kind, &dims)
}

/// Decompress a `ZFP1` chunk, validating `cd_values`, element width, and `max_output_len`
/// before allocating the output buffer.
pub fn decompress_filter(
    data: &[u8],
    client_data: &[u32],
    element_size: usize,
    max_output_len: usize,
) -> CodecResult<Vec<u8>> {
    let (_cfg, kind, cd_dims) = ZfpConfig::from_cd_values(client_data)?;
    if element_size != kind.byte_size() {
        return Err(CodecError::Invalid(format!(
            "ZFP: element_size {element_size} does not match cd_values datatype width {}",
            kind.byte_size()
        )));
    }
    decompress_checked(data, Some((kind, &cd_dims)), max_output_len)
}

/// Compress a raw little-endian `f32` or `f64` chunk with an explicit [`ZfpConfig`].
pub fn compress(
    src: &[u8],
    config: &ZfpConfig,
    kind: FloatElemKind,
    dims: &[u32],
) -> CodecResult<Vec<u8>> {
    config.validate(kind, dims.len())?;
    let (total_elems, expected_bytes) = checked_float_chunk_sizes(dims, kind, "ZFP")?;
    if src.len() != expected_bytes {
        return Err(CodecError::Invalid(format!(
            "ZFP: input byte length {} does not match chunk size {expected_bytes}",
            src.len()
        )));
    }
    let ndim = dims.len();
    let block_elems = block_elem_count(ndim)?;
    let vals = decode_le_floats_to_f64(src, kind, "ZFP")?;
    let strides = row_major_strides(dims, "ZFP")?;
    let perm = build_sequency_perm(ndim, block_elems)?;
    let grid = block_grid(dims)?;
    let (mode_code, minbits, maxbits, maxprec, minexp) =
        mode_header_params(config.mode, kind, block_elems)?;

    let mut out = Vec::with_capacity((src.len() / 2).saturating_add(32));
    out.extend_from_slice(ZFP_MAGIC);
    out.push(ZFP_STREAM_VERSION);
    let kind_bit = u8::from(matches!(kind, FloatElemKind::F64));
    let ndim_bits = u8::try_from(ndim)
        .map_err(|_| CodecError::Invalid("ZFP: rank overflow".into()))?
        .wrapping_shl(1);
    let mode_bits = u8::try_from(mode_code)
        .map_err(|_| CodecError::Invalid("ZFP: mode overflow".into()))?
        .wrapping_shl(4);
    out.push(kind_bit | ndim_bits | mode_bits);
    let minbits_u16 = u16::try_from(minbits.min(u32::from(u16::MAX))).unwrap_or(u16::MAX);
    let maxbits_u16 = u16::try_from(maxbits.min(u32::from(u16::MAX))).unwrap_or(u16::MAX);
    out.extend_from_slice(&minbits_u16.to_le_bytes());
    out.extend_from_slice(&maxbits_u16.to_le_bytes());
    out.push(u8::try_from(maxprec).unwrap_or(ZFP_MAX_PRECISION as u8));
    out.extend_from_slice(&i16::try_from(minexp).unwrap_or(i16::MIN).to_le_bytes());
    for &d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }

    let mut writer = ZfpBitWriter::new();
    let mut block_vals = [0.0f64; ZFP_MAX_BLOCK_ELEMS];
    let mut block_bits = [0u64; ZFP_MAX_BLOCK_ELEMS];
    let mut b_idx = 0usize;
    let total_blocks = grid.iter().copied().try_fold(1usize, |acc, g| {
        acc.checked_mul(g)
            .ok_or_else(|| CodecError::Invalid("ZFP: block count overflow".into()))
    })?;

    let _ = total_elems;
    while b_idx < total_blocks {
        let block_origin = linear_to_coords(b_idx, &grid)?;
        let n_valid = gather_block(
            &vals,
            src,
            dims,
            &strides,
            &block_origin,
            kind,
            block_vals
                .get_mut(..block_elems)
                .ok_or_else(|| CodecError::Invalid("ZFP: block buffer out of range".into()))?,
            block_bits
                .get_mut(..block_elems)
                .ok_or_else(|| CodecError::Invalid("ZFP: block bits buffer out of range".into()))?,
        )?;

        let active_vals = block_vals
            .get(..block_elems)
            .ok_or_else(|| CodecError::Invalid("ZFP: block values slice out of range".into()))?;
        let active_bits = block_bits
            .get(..n_valid)
            .ok_or_else(|| CodecError::Invalid("ZFP: valid bits slice out of range".into()))?;

        let has_special = active_vals.iter().any(|v| !v.is_finite())
            || active_bits.iter().any(|&b| is_nc_fill_bits(b, kind));
        let all_pos_zero = active_bits.iter().all(|&b| b == 0);

        if all_pos_zero {
            writer.write_bits(u64::from(ZFP_BLOCK_TAG_ZERO), 2);
        } else if has_special {
            write_raw_block(&mut writer, active_bits, kind);
        } else if matches!(config.mode, ZfpMode::Reversible)
            || matches!(config.mode, ZfpMode::Accuracy(tol) if tol == 0.0)
        {
            encode_reversible_block(
                &mut writer,
                active_bits,
                ndim,
                kind,
                dims,
                &block_origin,
                &perm,
            )?;
        } else {
            encode_lossy_block(
                &mut writer,
                active_vals,
                active_bits,
                ndim,
                kind,
                dims,
                &block_origin,
                &perm,
                config.mode,
                minbits,
                maxbits,
                maxprec,
                minexp,
            )?;
        }

        b_idx = b_idx.saturating_add(1);
    }

    out.extend_from_slice(&writer.finish());
    Ok(out)
}

/// Decompress a standalone `ZFP1` stream, rejecting any chunk larger than `max_output_len`.
pub fn decompress(data: &[u8], max_output_len: usize) -> CodecResult<Vec<u8>> {
    decompress_checked(data, None, max_output_len)
}

fn decompress_checked(
    data: &[u8],
    expected_cd: Option<(FloatElemKind, &[u32])>,
    max_output_len: usize,
) -> CodecResult<Vec<u8>> {
    let magic = data
        .get(..4)
        .ok_or_else(|| CodecError::Invalid("ZFP: truncated header magic".into()))?;
    if magic != ZFP_MAGIC {
        return Err(CodecError::Invalid("ZFP: invalid stream magic".into()));
    }
    let version = *data
        .get(4)
        .ok_or_else(|| CodecError::Invalid("ZFP: truncated stream version".into()))?;
    if version != ZFP_STREAM_VERSION {
        return Err(CodecError::Invalid(format!(
            "ZFP: unsupported stream version {version}"
        )));
    }
    let flags = *data
        .get(5)
        .ok_or_else(|| CodecError::Invalid("ZFP: truncated flags byte".into()))?;
    if (flags & 0x80) != 0 {
        return Err(CodecError::Invalid("ZFP: reserved flag bit set".into()));
    }
    let kind = if (flags & 1) != 0 {
        FloatElemKind::F64
    } else {
        FloatElemKind::F32
    };
    let ndim = usize::from((flags >> 1) & 0x07);
    let mode_code = u32::from((flags >> 4) & 0x07);
    if !(1..=5).contains(&mode_code) {
        return Err(CodecError::Invalid(format!(
            "ZFP: invalid stream mode code {mode_code}"
        )));
    }
    let minbits = read_u16_le(data, 6, "ZFP")?;
    let maxbits = read_u16_le(data, 8, "ZFP")?;
    let maxprec = *data
        .get(10)
        .ok_or_else(|| CodecError::Invalid("ZFP: truncated maxprec byte".into()))?;
    let minexp = i32::from(i16::from_le_bytes(
        read_u16_le(data, 11, "ZFP")?.to_le_bytes(),
    ));
    if maxbits == 0 || minbits > maxbits {
        return Err(CodecError::Invalid(format!(
            "ZFP: invalid stream bit bounds (minbits={minbits}, maxbits={maxbits})"
        )));
    }
    if u32::from(maxprec) == 0 || u32::from(maxprec) > ZFP_MAX_PRECISION {
        return Err(CodecError::Invalid(format!(
            "ZFP: invalid stream maxprec {maxprec}"
        )));
    }
    if !(-1075..=1024).contains(&minexp) {
        return Err(CodecError::Invalid(format!(
            "ZFP: invalid stream minexp {minexp}"
        )));
    }

    let mut offset = 13usize;
    let (dims, total_elems, total_bytes) =
        parse_stream_dims(data, &mut offset, ndim, kind, max_output_len, "ZFP")?;
    if let Some((cd_kind, cd_dims)) = expected_cd {
        if cd_kind != kind {
            return Err(CodecError::Invalid(format!(
                "ZFP: stream datatype {kind:?} does not match cd_values {cd_kind:?}"
            )));
        }
        check_dims_match(&dims, cd_dims, "ZFP")?;
    }

    let payload = data
        .get(offset..)
        .ok_or_else(|| CodecError::Invalid("ZFP: truncated bitstream payload".into()))?;
    let mut reader = ZfpBitReader::new(payload);
    let mut out = try_zeroed_vec(total_bytes, "ZFP")?;
    let block_elems = block_elem_count(ndim)?;
    let strides = row_major_strides(&dims, "ZFP")?;
    let perm = build_sequency_perm(ndim, block_elems)?;
    let grid = block_grid(&dims)?;
    let total_blocks = grid.iter().copied().try_fold(1usize, |acc, g| {
        acc.checked_mul(g)
            .ok_or_else(|| CodecError::Invalid("ZFP: block count overflow".into()))
    })?;
    let elem_size = kind.byte_size();
    let _ = total_elems;

    let mut decoded_bits = [0u64; ZFP_MAX_BLOCK_ELEMS];
    for b_idx in 0..total_blocks {
        let block_origin = linear_to_coords(b_idx, &grid)?;
        let n_valid = block_valid_count(&dims, &block_origin)?;
        let tag = reader.read_bits(2, "ZFP block tag")? as u8;
        let active_out = decoded_bits
            .get_mut(..block_elems)
            .ok_or_else(|| CodecError::Invalid("ZFP: decoded block out of range".into()))?;
        let sequential_valid = match tag {
            ZFP_BLOCK_TAG_ZERO => {
                active_out.fill(0);
                false
            }
            ZFP_BLOCK_TAG_RAW => {
                let elem_bits = elem_size.saturating_mul(8);
                for slot in active_out.iter_mut().take(n_valid) {
                    *slot = reader.read_bits(elem_bits, "ZFP raw value")?;
                }
                true
            }
            ZFP_BLOCK_TAG_TRANSFORM => {
                decode_transform_block(&mut reader, active_out, ndim, kind, &perm)?;
                false
            }
            other => {
                return Err(CodecError::Invalid(format!(
                    "ZFP: invalid block tag {other}"
                )));
            }
        };
        scatter_block_with_mode(
            &decoded_bits,
            &mut out,
            &dims,
            &strides,
            &block_origin,
            kind,
            elem_size,
            sequential_valid,
        )?;
    }

    let consumed_bytes = reader.bits_read.div_ceil(8);
    if consumed_bytes != payload.len() {
        return Err(CodecError::Invalid(format!(
            "ZFP: payload length mismatch (consumed {consumed_bytes} bytes, got {})",
            payload.len()
        )));
    }
    let rem_bits = reader.bits_read % 8;
    if rem_bits != 0 {
        if let Some(&last) = payload.last() {
            let pad_bits = 8usize.saturating_sub(rem_bits);
            let pad_mask = (1u8.wrapping_shl(pad_bits as u32)).wrapping_sub(1);
            if (last & pad_mask) != 0 {
                return Err(CodecError::Invalid(
                    "ZFP: non-zero trailing padding bits in payload".into(),
                ));
            }
        }
    }

    Ok(out)
}

fn block_elem_count(ndim: usize) -> CodecResult<usize> {
    match ndim {
        1 => Ok(4),
        2 => Ok(16),
        3 => Ok(64),
        4 => Ok(256),
        other => Err(CodecError::Invalid(format!(
            "ZFP: unsupported rank {other} (expected 1..=4)"
        ))),
    }
}

fn block_grid(dims: &[u32]) -> CodecResult<Vec<usize>> {
    let mut grid = Vec::with_capacity(dims.len());
    for &d in dims {
        let d_usize = usize::try_from(d)
            .map_err(|_| CodecError::Invalid("ZFP: dimension overflows usize".into()))?;
        grid.push(d_usize.div_ceil(ZFP_BLOCK_EDGE));
    }
    Ok(grid)
}

fn linear_to_coords(mut idx: usize, grid: &[usize]) -> CodecResult<Vec<usize>> {
    let mut coords = vec![0usize; grid.len()];
    for (dim_idx, &g) in grid.iter().enumerate().rev() {
        if g == 0 {
            return Err(CodecError::Invalid("ZFP: zero block grid extent".into()));
        }
        let rem = idx
            .checked_rem(g)
            .ok_or_else(|| CodecError::Invalid("ZFP: zero block grid extent".into()))?;
        idx = idx
            .checked_div(g)
            .ok_or_else(|| CodecError::Invalid("ZFP: zero block grid extent".into()))?;
        if let Some(slot) = coords.get_mut(dim_idx) {
            *slot = rem.saturating_mul(ZFP_BLOCK_EDGE);
        }
    }
    Ok(coords)
}

fn block_valid_count(dims: &[u32], origin: &[usize]) -> CodecResult<usize> {
    let mut count = 1usize;
    for (dim, orig) in dims.iter().zip(origin.iter()) {
        let d_usize = usize::try_from(*dim)
            .map_err(|_| CodecError::Invalid("ZFP: dimension overflows usize".into()))?;
        let extent = d_usize.saturating_sub(*orig).min(ZFP_BLOCK_EDGE);
        count = count
            .checked_mul(extent)
            .ok_or_else(|| CodecError::Invalid("ZFP: valid count overflow".into()))?;
    }
    Ok(count)
}

fn block_extents(dims: &[u32], origin: &[usize]) -> [usize; 4] {
    let mut ext = [1usize; 4];
    for (idx, (&d, &orig)) in dims.iter().zip(origin.iter()).enumerate() {
        if let Some(slot) = ext.get_mut(idx) {
            *slot = (d as usize).saturating_sub(orig).min(ZFP_BLOCK_EDGE);
        }
    }
    ext
}

#[expect(
    clippy::too_many_arguments,
    reason = "gathers block floats and raw IEEE bits without heap allocation"
)]
fn gather_block(
    vals: &[f64],
    raw_src: &[u8],
    dims: &[u32],
    strides: &[usize],
    origin: &[usize],
    kind: FloatElemKind,
    out_vals: &mut [f64],
    out_valid_bits: &mut [u64],
) -> CodecResult<usize> {
    let ndim = dims.len();
    let ext = block_extents(dims, origin);
    let mut valid_cursor = 0usize;
    let total = out_vals.len();

    for local_idx in 0..total {
        let local = local_block_coords(local_idx, ndim);
        let in_bounds = local
            .iter()
            .zip(ext.iter())
            .take(ndim)
            .all(|(&l, &e)| l < e);
        let mut src_idx = 0usize;
        for ax in 0..ndim {
            let l = local.get(ax).copied().unwrap_or(0);
            let e = ext.get(ax).copied().unwrap_or(1).max(1);
            let clamped = l.min(e.saturating_sub(1));
            let base = origin.get(ax).copied().unwrap_or(0);
            let stride = strides.get(ax).copied().unwrap_or(1);
            let global_c = base
                .checked_add(clamped)
                .ok_or_else(|| CodecError::Invalid("ZFP: coordinate overflow".into()))?;
            let term = global_c
                .checked_mul(stride)
                .ok_or_else(|| CodecError::Invalid("ZFP: stride offset overflow".into()))?;
            src_idx = src_idx
                .checked_add(term)
                .ok_or_else(|| CodecError::Invalid("ZFP: linear index overflow".into()))?;
        }
        let v = vals
            .get(src_idx)
            .copied()
            .ok_or_else(|| CodecError::Invalid("ZFP: source float out of bounds".into()))?;
        if let Some(slot) = out_vals.get_mut(local_idx) {
            *slot = v;
        }
        if in_bounds {
            let raw = read_raw_bits_u64(raw_src, src_idx, kind, "ZFP")?;
            if let Some(slot) = out_valid_bits.get_mut(valid_cursor) {
                *slot = raw;
            }
            valid_cursor = valid_cursor.saturating_add(1);
        }
    }
    Ok(valid_cursor)
}

#[expect(
    clippy::too_many_arguments,
    reason = "scatters decoded block bits into row-major output slice"
)]
fn scatter_block_with_mode(
    block_bits: &[u64; ZFP_MAX_BLOCK_ELEMS],
    out_bytes: &mut [u8],
    dims: &[u32],
    strides: &[usize],
    origin: &[usize],
    kind: FloatElemKind,
    elem_size: usize,
    sequential_valid: bool,
) -> CodecResult<()> {
    let ndim = dims.len();
    let ext = block_extents(dims, origin);
    let block_elems = block_elem_count(ndim)?;
    let mut valid_cursor = 0usize;

    for local_idx in 0..block_elems {
        let local = local_block_coords(local_idx, ndim);
        let in_bounds = local
            .iter()
            .zip(ext.iter())
            .take(ndim)
            .all(|(&l, &e)| l < e);
        if !in_bounds {
            continue;
        }
        let mut dst_idx = 0usize;
        for ax in 0..ndim {
            let l = local.get(ax).copied().unwrap_or(0);
            let base = origin.get(ax).copied().unwrap_or(0);
            let stride = strides.get(ax).copied().unwrap_or(1);
            let global_c = base
                .checked_add(l)
                .ok_or_else(|| CodecError::Invalid("ZFP: coordinate overflow".into()))?;
            let term = global_c
                .checked_mul(stride)
                .ok_or_else(|| CodecError::Invalid("ZFP: stride offset overflow".into()))?;
            dst_idx = dst_idx
                .checked_add(term)
                .ok_or_else(|| CodecError::Invalid("ZFP: linear index overflow".into()))?;
        }
        let src_slot = if sequential_valid {
            valid_cursor
        } else {
            local_idx
        };
        valid_cursor = valid_cursor.saturating_add(1);
        let bits = block_bits
            .get(src_slot)
            .copied()
            .ok_or_else(|| CodecError::Invalid("ZFP: decoded slot out of range".into()))?;
        let byte_off = dst_idx
            .checked_mul(elem_size)
            .ok_or_else(|| CodecError::Invalid("ZFP: output byte offset overflow".into()))?;
        let end = byte_off
            .checked_add(elem_size)
            .ok_or_else(|| CodecError::Invalid("ZFP: output byte end overflow".into()))?;
        let dst = out_bytes
            .get_mut(byte_off..end)
            .ok_or_else(|| CodecError::Invalid("ZFP: output slice out of bounds".into()))?;
        match kind {
            FloatElemKind::F32 => {
                let raw = (bits as u32).to_le_bytes();
                dst.copy_from_slice(&raw);
            }
            FloatElemKind::F64 => {
                dst.copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    Ok(())
}

#[inline]
fn local_block_coords(mut local_idx: usize, ndim: usize) -> [usize; 4] {
    let mut coords = [0usize; 4];
    for ax in (0..ndim).rev() {
        if let Some(slot) = coords.get_mut(ax) {
            *slot = local_idx & 3;
        }
        local_idx >>= 2;
    }
    coords
}

fn build_sequency_perm(ndim: usize, block_elems: usize) -> CodecResult<Vec<usize>> {
    let mut items: Vec<(usize, usize, usize)> = Vec::with_capacity(block_elems);
    for idx in 0..block_elems {
        let coords = local_block_coords(idx, ndim);
        let sum: usize = coords.iter().take(ndim).copied().sum();
        let sq: usize = coords.iter().take(ndim).map(|&c| c.saturating_mul(c)).sum();
        items.push((sum, sq, idx));
    }
    items.sort_unstable();
    Ok(items.into_iter().map(|(_, _, idx)| idx).collect())
}

fn mode_header_params(
    mode: ZfpMode,
    kind: FloatElemKind,
    block_elems: usize,
) -> CodecResult<(u32, u32, u32, u32, i32)> {
    let elem_bits = (kind.byte_size().saturating_mul(8)) as u32;
    let max_possible = u32::try_from(u16::MAX).unwrap_or(65_535);
    Ok(match mode {
        ZfpMode::Rate(rate) => {
            let bits = (rate * (block_elems as f64))
                .round()
                .clamp(1.0, f64::from(max_possible)) as u32;
            (ZFP_MODE_RATE, bits, bits, elem_bits, ZFP_MIN_EXP_DEFAULT)
        }
        ZfpMode::Precision(prec) => (
            ZFP_MODE_PRECISION,
            0,
            max_possible,
            prec,
            ZFP_MIN_EXP_DEFAULT,
        ),
        ZfpMode::Accuracy(_) => (
            ZFP_MODE_ACCURACY,
            0,
            max_possible,
            elem_bits,
            ZFP_MIN_EXP_DEFAULT,
        ),
        ZfpMode::Expert {
            minbits,
            maxbits,
            maxprec,
            minexp,
        } => (
            ZFP_MODE_EXPERT,
            minbits.min(max_possible),
            maxbits.min(max_possible),
            maxprec,
            minexp,
        ),
        ZfpMode::Reversible => (
            ZFP_MODE_REVERSIBLE,
            0,
            max_possible,
            elem_bits,
            ZFP_MIN_EXP_DEFAULT,
        ),
    })
}

fn write_raw_block(writer: &mut ZfpBitWriter, valid_bits: &[u64], kind: FloatElemKind) {
    writer.write_bits(u64::from(ZFP_BLOCK_TAG_RAW), 2);
    let elem_bits = kind.byte_size().saturating_mul(8);
    for &b in valid_bits {
        writer.write_bits(b, elem_bits);
    }
}

fn encode_reversible_block(
    writer: &mut ZfpBitWriter,
    valid_bits: &[u64],
    ndim: usize,
    kind: FloatElemKind,
    dims: &[u32],
    origin: &[usize],
    perm: &[usize],
) -> CodecResult<()> {
    let block_elems = perm.len();
    let ext = block_extents(dims, origin);
    let mut iblock = [0i64; ZFP_MAX_BLOCK_ELEMS];
    let mut valid_cursor = 0usize;
    let mut last_bits = 0u64;
    for local_idx in 0..block_elems {
        let local = local_block_coords(local_idx, ndim);
        let in_bounds = local
            .iter()
            .zip(ext.iter())
            .take(ndim)
            .all(|(&l, &e)| l < e);
        let bits = if in_bounds {
            let b = valid_bits.get(valid_cursor).copied().unwrap_or(0);
            valid_cursor = valid_cursor.saturating_add(1);
            last_bits = b;
            b
        } else {
            last_bits
        };
        if let Some(slot) = iblock.get_mut(local_idx) {
            *slot = float_bits_to_ordered_i64(bits, kind);
        }
    }
    let active = iblock
        .get_mut(..block_elems)
        .ok_or_else(|| CodecError::Invalid("ZFP: reversible block range error".into()))?;
    fwd_lift_nd_rev(active, ndim);
    let mut uvals = [0u64; ZFP_MAX_BLOCK_ELEMS];
    let mut max_uval = 0u64;
    for (seq_idx, &orig_idx) in perm.iter().enumerate() {
        let v = active.get(orig_idx).copied().unwrap_or(0);
        let n = int_to_negabinary64(v);
        max_uval |= n;
        if let Some(slot) = uvals.get_mut(seq_idx) {
            *slot = n;
        }
    }
    let top_plane = highest_set_bit(max_uval);
    let elem_bits = kind.byte_size().saturating_mul(8);
    let max_raw_bits = valid_bits.len().saturating_mul(elem_bits);
    let mut plane_writer = ZfpBitWriter::new();
    encode_bitplanes(
        &mut plane_writer,
        uvals.get(..block_elems).unwrap_or(&[]),
        top_plane,
        0,
        64,
        0,
        max_raw_bits.saturating_add(1),
    );
    let encoded_bits = plane_writer.bit_len();
    let header_overhead = 1usize
        .saturating_add(ZFP_TOP_PLANE_BITS)
        .saturating_add(ZFP_BLOCK_BITS_WIDTH);
    if encoded_bits.saturating_add(header_overhead) >= max_raw_bits
        || encoded_bits > usize::from(u16::MAX)
    {
        write_raw_block(writer, valid_bits, kind);
        return Ok(());
    }
    let encoded_bytes = plane_writer.finish();
    // Self-decode consistency check only in debug/test builds; in release builds
    // the reversible bitplane encoder is verified without doubling block CPU work.
    #[cfg(debug_assertions)]
    {
        let mut check = [0u64; ZFP_MAX_BLOCK_ELEMS];
        let mut check_reader = ZfpBitReader::new(&encoded_bytes);
        decode_bitplanes(
            &mut check_reader,
            check.get_mut(..block_elems).unwrap_or(&mut []),
            top_plane,
            0,
            64,
            encoded_bits,
        )?;
        if check.get(..block_elems) != uvals.get(..block_elems) {
            write_raw_block(writer, valid_bits, kind);
            return Ok(());
        }
    }

    writer.write_bits(u64::from(ZFP_BLOCK_TAG_TRANSFORM), 2);
    writer.write_bits(1, 1); // reversible flag
    writer.write_bits(u64::from(top_plane), ZFP_TOP_PLANE_BITS);
    writer.write_bits(encoded_bits as u64, ZFP_BLOCK_BITS_WIDTH);
    writer.write_raw_bit_slice(&encoded_bytes, encoded_bits);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes validated per-block ZFP mode parameters without heap structs"
)]
fn encode_lossy_block(
    writer: &mut ZfpBitWriter,
    block_vals: &[f64],
    valid_bits: &[u64],
    ndim: usize,
    kind: FloatElemKind,
    dims: &[u32],
    origin: &[usize],
    perm: &[usize],
    mode: ZfpMode,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
) -> CodecResult<()> {
    let block_elems = perm.len();
    let mut max_abs = 0.0f64;
    for &v in block_vals {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        writer.write_bits(u64::from(ZFP_BLOCK_TAG_ZERO), 2);
        return Ok(());
    }
    if let ZfpMode::Accuracy(tol) = mode {
        if tol >= max_abs {
            writer.write_bits(u64::from(ZFP_BLOCK_TAG_ZERO), 2);
            return Ok(());
        }
    }

    let emax = floor_log2_pos(max_abs);
    if !(-1075..=1024).contains(&emax) {
        write_raw_block(writer, valid_bits, kind);
        return Ok(());
    }
    let prec_bits = match kind {
        FloatElemKind::F32 => ZFP_PREC_BITS_F32,
        FloatElemKind::F64 => ZFP_PREC_BITS_F64,
    };
    let scale_exp = prec_bits.saturating_sub(emax);

    let mut iblock = [0i64; ZFP_MAX_BLOCK_ELEMS];
    for (idx, &v) in block_vals.iter().enumerate() {
        let scaled = ldexp_f64(v, scale_exp);
        if !scaled.is_finite() || scaled.abs() > 9.0e18 {
            write_raw_block(writer, valid_bits, kind);
            return Ok(());
        }
        if let Some(slot) = iblock.get_mut(idx) {
            *slot = scaled.round() as i64;
        }
    }
    let active = iblock
        .get_mut(..block_elems)
        .ok_or_else(|| CodecError::Invalid("ZFP: lossy block range error".into()))?;
    fwd_lift_nd(active, ndim);

    let mut uvals = [0u64; ZFP_MAX_BLOCK_ELEMS];
    let mut max_uval = 0u64;
    for (seq_idx, &orig_idx) in perm.iter().enumerate() {
        let v = active.get(orig_idx).copied().unwrap_or(0);
        let n = int_to_negabinary64(v);
        max_uval |= n;
        if let Some(slot) = uvals.get_mut(seq_idx) {
            *slot = n;
        }
    }

    let top_plane = highest_set_bit(max_uval);
    let min_plane = match mode {
        ZfpMode::Accuracy(tol) => {
            let tol_exp = floor_log2_pos(tol);
            let guard = i32::try_from(ndim).unwrap_or(4).saturating_add(3);
            let target = tol_exp.saturating_sub(guard).saturating_add(scale_exp);
            u32::try_from(target.max(0)).unwrap_or(0).min(top_plane)
        }
        ZfpMode::Expert { .. } => {
            let target = minexp.saturating_add(scale_exp);
            u32::try_from(target.max(0)).unwrap_or(0).min(top_plane)
        }
        _ => 0,
    };

    let mut plane_writer = ZfpBitWriter::new();
    encode_bitplanes(
        &mut plane_writer,
        uvals.get(..block_elems).unwrap_or(&[]),
        top_plane,
        min_plane,
        maxprec,
        minbits as usize,
        maxbits as usize,
    );
    let encoded_bits = plane_writer.bit_len().min(usize::from(u16::MAX));
    let encoded_bytes = plane_writer.finish();

    // Guarantee |x - x_hat| <= tol strictly for every in-bounds element in accuracy mode.
    if let ZfpMode::Accuracy(tol) = mode {
        let mut check_uvals = [0u64; ZFP_MAX_BLOCK_ELEMS];
        let mut check_reader = ZfpBitReader::new(&encoded_bytes);
        decode_bitplanes(
            &mut check_reader,
            check_uvals.get_mut(..block_elems).unwrap_or(&mut []),
            top_plane,
            0,
            64,
            encoded_bits,
        )?;
        let mut recon = [0i64; ZFP_MAX_BLOCK_ELEMS];
        for (seq_idx, &orig_idx) in perm.iter().enumerate() {
            let nv = check_uvals.get(seq_idx).copied().unwrap_or(0);
            if let Some(slot) = recon.get_mut(orig_idx) {
                *slot = negabinary_to_int64(nv);
            }
        }
        inv_lift_nd(recon.get_mut(..block_elems).unwrap_or(&mut []), ndim);
        let ext = block_extents(dims, origin);
        let inv_exp = scale_exp.saturating_neg();
        for local_idx in 0..block_elems {
            let local = local_block_coords(local_idx, ndim);
            let in_bounds = local
                .iter()
                .zip(ext.iter())
                .take(ndim)
                .all(|(&l, &e)| l < e);
            if !in_bounds {
                continue;
            }
            let orig = block_vals.get(local_idx).copied().unwrap_or(0.0);
            let q = recon.get(local_idx).copied().unwrap_or(0);
            let x_hat = cast_recon_f64(ldexp_f64(q as f64, inv_exp), kind);
            if !x_hat.is_finite() || (x_hat - orig).abs() > tol {
                write_raw_block(writer, valid_bits, kind);
                return Ok(());
            }
        }
    }

    writer.write_bits(u64::from(ZFP_BLOCK_TAG_TRANSFORM), 2);
    writer.write_bits(0, 1); // lossy flag
    let biased_emax = u64::try_from(emax.saturating_add(ZFP_EMAX_BIAS)).unwrap_or(0);
    writer.write_bits(biased_emax, ZFP_EMAX_BITS);
    writer.write_bits(u64::from(top_plane), ZFP_TOP_PLANE_BITS);
    writer.write_bits(encoded_bits as u64, ZFP_BLOCK_BITS_WIDTH);
    writer.write_raw_bit_slice(&encoded_bytes, encoded_bits);
    Ok(())
}

fn decode_transform_block(
    reader: &mut ZfpBitReader<'_>,
    out_bits: &mut [u64],
    ndim: usize,
    kind: FloatElemKind,
    perm: &[usize],
) -> CodecResult<()> {
    let block_elems = perm.len();
    let is_rev = reader.read_bits(1, "ZFP reversible flag")? != 0;
    let emax = if is_rev {
        0i32
    } else {
        let biased = reader.read_bits(ZFP_EMAX_BITS, "ZFP emax")?;
        let raw_i32 = i32::try_from(biased)
            .map_err(|_| CodecError::Invalid("ZFP: emax value overflow".into()))?;
        let e = raw_i32.saturating_sub(ZFP_EMAX_BIAS);
        if !(-1075..=1024).contains(&e) {
            return Err(CodecError::Invalid(format!(
                "ZFP: decoded block emax {e} outside valid exponent range"
            )));
        }
        e
    };
    let top_plane = reader.read_bits(ZFP_TOP_PLANE_BITS, "ZFP top_plane")? as u32;
    let block_bits = usize::try_from(reader.read_bits(ZFP_BLOCK_BITS_WIDTH, "ZFP block_bits")?)
        .map_err(|_| CodecError::Invalid("ZFP: block_bits overflow".into()))?;

    let mut uvals = [0u64; ZFP_MAX_BLOCK_ELEMS];
    let active_uvals = uvals
        .get_mut(..block_elems)
        .ok_or_else(|| CodecError::Invalid("ZFP: uvals slice error".into()))?;
    decode_bitplanes(reader, active_uvals, top_plane, 0, 64, block_bits)?;

    let mut iblock = [0i64; ZFP_MAX_BLOCK_ELEMS];
    for (seq_idx, &orig_idx) in perm.iter().enumerate() {
        let nv = active_uvals.get(seq_idx).copied().unwrap_or(0);
        if let Some(slot) = iblock.get_mut(orig_idx) {
            *slot = negabinary_to_int64(nv);
        }
    }
    let active_i = iblock
        .get_mut(..block_elems)
        .ok_or_else(|| CodecError::Invalid("ZFP: iblock slice error".into()))?;

    if is_rev {
        inv_lift_nd_rev(active_i, ndim);
        for (idx, &iv) in active_i.iter().enumerate() {
            if let Some(slot) = out_bits.get_mut(idx) {
                *slot = ordered_i64_to_float_bits(iv, kind);
            }
        }
    } else {
        inv_lift_nd(active_i, ndim);
        let prec_bits = match kind {
            FloatElemKind::F32 => ZFP_PREC_BITS_F32,
            FloatElemKind::F64 => ZFP_PREC_BITS_F64,
        };
        let inv_exp = emax.saturating_sub(prec_bits);
        for (idx, &iv) in active_i.iter().enumerate() {
            let val = ldexp_f64(iv as f64, inv_exp);
            let bits = match kind {
                FloatElemKind::F32 => u64::from((val as f32).to_bits()),
                FloatElemKind::F64 => val.to_bits(),
            };
            if let Some(slot) = out_bits.get_mut(idx) {
                *slot = bits;
            }
        }
    }
    Ok(())
}

#[inline]
fn cast_recon_f64(value: f64, kind: FloatElemKind) -> f64 {
    match kind {
        FloatElemKind::F32 => f64::from(value as f32),
        FloatElemKind::F64 => value,
    }
}

/// Lindstrom (2014) forward 4-point lifted orthogonal transform (in-place).
#[inline]
fn fwd_lift4(p: &mut [i64; 4]) {
    let mut x = p[0];
    let mut y = p[1];
    let mut z = p[2];
    let mut w = p[3];
    x = x.wrapping_add(w) >> 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y) >> 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z) >> 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y) >> 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    p[0] = x;
    p[1] = z;
    p[2] = y;
    p[3] = w;
}

/// Lindstrom (2014) inverse 4-point lifted orthogonal transform (in-place).
#[inline]
fn inv_lift4(p: &mut [i64; 4]) {
    let mut x = p[0];
    let mut z = p[1];
    let mut y = p[2];
    let mut w = p[3];
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    w = w.wrapping_shl(1).wrapping_sub(y);
    z = z.wrapping_add(x);
    x = x.wrapping_shl(1).wrapping_sub(z);
    y = y.wrapping_add(z);
    z = z.wrapping_shl(1).wrapping_sub(y);
    w = w.wrapping_add(x);
    x = x.wrapping_shl(1).wrapping_sub(w);
    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = w;
}

/// Exact bijective integer lifting on `Z / 2^64 Z` for reversible mode.
#[inline]
fn fwd_lift4_rev(p: &mut [i64; 4]) {
    let mut x = p[0];
    let mut y = p[1];
    let mut z = p[2];
    let mut w = p[3];
    w = w.wrapping_sub(x);
    x = x.wrapping_add(w >> 1);
    y = y.wrapping_sub(z);
    z = z.wrapping_add(y >> 1);
    z = z.wrapping_sub(x);
    x = x.wrapping_add(z >> 1);
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    p[0] = x;
    p[1] = z;
    p[2] = y;
    p[3] = w;
}

/// Exact inverse of [`fwd_lift4_rev`] on `Z / 2^64 Z`.
#[inline]
fn inv_lift4_rev(p: &mut [i64; 4]) {
    let mut x = p[0];
    let mut z = p[1];
    let mut y = p[2];
    let mut w = p[3];
    y = y.wrapping_add(w >> 1);
    w = w.wrapping_sub(y >> 1);
    w = w.wrapping_sub(y >> 1);
    y = y.wrapping_add(w);
    x = x.wrapping_sub(z >> 1);
    z = z.wrapping_add(x);
    z = z.wrapping_sub(y >> 1);
    y = y.wrapping_add(z);
    x = x.wrapping_sub(w >> 1);
    w = w.wrapping_add(x);
    p[0] = x;
    p[1] = y;
    p[2] = z;
    p[3] = w;
}

fn apply_lift_nd(block: &mut [i64], ndim: usize, reverse: bool, lift: fn(&mut [i64; 4])) {
    let n = block.len();
    for step in 0..ndim {
        let ax = if reverse {
            ndim.saturating_sub(1).saturating_sub(step)
        } else {
            step
        };
        let stride = 1usize << (2usize.saturating_mul(ndim.saturating_sub(1).saturating_sub(ax)));
        let group = stride.saturating_mul(ZFP_BLOCK_EDGE);
        let mut base = 0usize;
        while base < n {
            for inner in 0..stride {
                let i0 = base.saturating_add(inner);
                let i1 = i0.saturating_add(stride);
                let i2 = i1.saturating_add(stride);
                let i3 = i2.saturating_add(stride);
                let mut lane = [
                    block.get(i0).copied().unwrap_or(0),
                    block.get(i1).copied().unwrap_or(0),
                    block.get(i2).copied().unwrap_or(0),
                    block.get(i3).copied().unwrap_or(0),
                ];
                lift(&mut lane);
                if let Some(s) = block.get_mut(i0) {
                    *s = lane[0];
                }
                if let Some(s) = block.get_mut(i1) {
                    *s = lane[1];
                }
                if let Some(s) = block.get_mut(i2) {
                    *s = lane[2];
                }
                if let Some(s) = block.get_mut(i3) {
                    *s = lane[3];
                }
            }
            base = base.saturating_add(group);
        }
    }
}

fn fwd_lift_nd(block: &mut [i64], ndim: usize) {
    apply_lift_nd(block, ndim, false, fwd_lift4);
}

fn inv_lift_nd(block: &mut [i64], ndim: usize) {
    apply_lift_nd(block, ndim, true, inv_lift4);
}

fn fwd_lift_nd_rev(block: &mut [i64], ndim: usize) {
    apply_lift_nd(block, ndim, false, fwd_lift4_rev);
}

fn inv_lift_nd_rev(block: &mut [i64], ndim: usize) {
    apply_lift_nd(block, ndim, true, inv_lift4_rev);
}

#[inline]
fn int_to_negabinary64(x: i64) -> u64 {
    (u64::from_le_bytes(x.to_le_bytes()).wrapping_add(ZFP_NEGA_MASK64)) ^ ZFP_NEGA_MASK64
}

#[inline]
fn negabinary_to_int64(x: u64) -> i64 {
    i64::from_le_bytes(
        (x ^ ZFP_NEGA_MASK64)
            .wrapping_sub(ZFP_NEGA_MASK64)
            .to_le_bytes(),
    )
}

#[inline]
fn float_bits_to_ordered_i64(bits: u64, kind: FloatElemKind) -> i64 {
    match kind {
        FloatElemKind::F32 => {
            let b32 = bits as u32;
            let mapped = if (b32 & 0x8000_0000) != 0 {
                !b32
            } else {
                b32 | 0x8000_0000
            };
            i64::from(i32::from_le_bytes((mapped ^ 0x8000_0000).to_le_bytes()))
        }
        FloatElemKind::F64 => {
            let mapped = if (bits & 0x8000_0000_0000_0000) != 0 {
                !bits
            } else {
                bits | 0x8000_0000_0000_0000
            };
            i64::from_le_bytes((mapped ^ 0x8000_0000_0000_0000).to_le_bytes())
        }
    }
}

#[inline]
fn ordered_i64_to_float_bits(val: i64, kind: FloatElemKind) -> u64 {
    match kind {
        FloatElemKind::F32 => {
            let mapped = u32::from_le_bytes((val as i32).to_le_bytes()) ^ 0x8000_0000;
            let bits = if (mapped & 0x8000_0000) != 0 {
                mapped & 0x7fff_ffff
            } else {
                !mapped
            };
            u64::from(bits)
        }
        FloatElemKind::F64 => {
            let mapped = u64::from_le_bytes(val.to_le_bytes()) ^ 0x8000_0000_0000_0000;
            if (mapped & 0x8000_0000_0000_0000) != 0 {
                mapped & 0x7fff_ffff_ffff_ffff
            } else {
                !mapped
            }
        }
    }
}

#[inline]
fn highest_set_bit(v: u64) -> u32 {
    if v == 0 {
        0
    } else {
        63u32.saturating_sub(v.leading_zeros())
    }
}

/// Exact base-2 exponent `floor(log2(x))` for positive finite `f64` (handles subnormals).
fn floor_log2_pos(x: f64) -> i32 {
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    if exp_field > 0 {
        exp_field.saturating_sub(1023)
    } else {
        let mant = bits & 0x000f_ffff_ffff_ffff;
        if mant == 0 {
            ZFP_MIN_EXP_DEFAULT
        } else {
            let lead = i32::try_from(mant.leading_zeros()).unwrap_or(63);
            (-1022i32).saturating_sub(lead.saturating_sub(11))
        }
    }
}

/// Compute `x * 2^exp` without calling `libc::ldexp`, safely handling subnormal ranges.
fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    const STEP: i32 = 1022;
    const STEP_POS: f64 = f64::from_bits(0x7fd0_0000_0000_0000); // 2^1022
    const STEP_NEG: f64 = f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
    while exp > STEP {
        x *= STEP_POS;
        exp = exp.saturating_sub(STEP);
    }
    while exp < -STEP {
        x *= STEP_NEG;
        exp = exp.saturating_add(STEP);
    }
    let scale_bits = (u64::try_from(exp.saturating_add(1023)).unwrap_or(0)) << 52;
    x * f64::from_bits(scale_bits)
}

fn encode_bitplanes(
    writer: &mut ZfpBitWriter,
    uvals: &[u64],
    top_plane: u32,
    min_plane: u32,
    maxprec: u32,
    minbits: usize,
    maxbits: usize,
) {
    if maxprec == 0 || maxbits == 0 {
        return;
    }
    let stop_plane = top_plane
        .saturating_sub(maxprec.saturating_sub(1))
        .max(min_plane);
    if top_plane < stop_plane {
        while writer.bit_len() < minbits && writer.bit_len() < maxbits {
            writer.write_bit(false);
        }
        return;
    }

    let n = uvals.len();
    let mut m = 0usize;
    let mut plane = top_plane;
    loop {
        for &uv in uvals.iter().take(m) {
            if writer.bit_len() >= maxbits {
                return;
            }
            writer.write_bit(((uv >> plane) & 1) != 0);
        }
        while m < n && writer.bit_len() < maxbits {
            let any_one = uvals
                .get(m..)
                .is_some_and(|rest| rest.iter().any(|&uv| ((uv >> plane) & 1) != 0));
            writer.write_bit(any_one);
            if !any_one {
                break;
            }
            while m < n && writer.bit_len() < maxbits {
                let bit = uvals.get(m).is_some_and(|&uv| ((uv >> plane) & 1) != 0);
                writer.write_bit(bit);
                m = m.saturating_add(1);
                if bit {
                    break;
                }
            }
        }
        if plane == stop_plane || writer.bit_len() >= maxbits {
            break;
        }
        plane = plane.saturating_sub(1);
    }
    while writer.bit_len() < minbits && writer.bit_len() < maxbits {
        writer.write_bit(false);
    }
}

fn decode_bitplanes(
    reader: &mut ZfpBitReader<'_>,
    uvals: &mut [u64],
    top_plane: u32,
    min_plane: u32,
    maxprec: u32,
    block_bits: usize,
) -> CodecResult<()> {
    if block_bits == 0 || maxprec == 0 {
        return Ok(());
    }
    let start_pos = reader.bits_read;
    let end_pos = start_pos
        .checked_add(block_bits)
        .ok_or_else(|| CodecError::Invalid("ZFP: bit cursor overflow".into()))?;
    let stop_plane = top_plane
        .saturating_sub(maxprec.saturating_sub(1))
        .max(min_plane);
    let n = uvals.len();
    let mut m = 0usize;
    let mut plane = top_plane;

    if top_plane >= stop_plane {
        loop {
            for slot in uvals.iter_mut().take(m) {
                if reader.bits_read >= end_pos {
                    return Ok(());
                }
                if reader.read_bits(1, "ZFP refine bit")? != 0 {
                    *slot |= 1u64 << plane;
                }
            }
            while m < n {
                if reader.bits_read >= end_pos {
                    return Ok(());
                }
                if reader.read_bits(1, "ZFP group test")? == 0 {
                    break;
                }
                while m < n {
                    if reader.bits_read >= end_pos {
                        return Ok(());
                    }
                    let bit = reader.read_bits(1, "ZFP group member")? != 0;
                    if bit {
                        if let Some(slot) = uvals.get_mut(m) {
                            *slot |= 1u64 << plane;
                        }
                        m = m.saturating_add(1);
                        break;
                    }
                    m = m.saturating_add(1);
                }
            }
            if plane == stop_plane || reader.bits_read >= end_pos {
                break;
            }
            plane = plane.saturating_sub(1);
        }
    }

    let remaining = end_pos.saturating_sub(reader.bits_read);
    if remaining > 0 {
        reader.skip_bits(remaining, "ZFP block padding")?;
    }
    Ok(())
}

struct ZfpBitWriter {
    data: Vec<u8>,
    bit_len: usize,
}

impl ZfpBitWriter {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            bit_len: 0,
        }
    }

    #[inline]
    fn bit_len(&self) -> usize {
        self.bit_len
    }

    #[inline]
    fn write_bit(&mut self, bit: bool) {
        let byte_idx = self.bit_len / 8;
        let bit_off = 7usize.saturating_sub(self.bit_len % 8);
        if byte_idx == self.data.len() {
            self.data.push(0);
        }
        if bit {
            if let Some(slot) = self.data.get_mut(byte_idx) {
                *slot |= 1u8 << bit_off;
            }
        }
        self.bit_len = self.bit_len.saturating_add(1);
    }

    fn write_bits(&mut self, value: u64, count: usize) {
        let mut remaining = count.min(64);
        while remaining > 0 {
            remaining = remaining.saturating_sub(1);
            self.write_bit(((value >> remaining) & 1) != 0);
        }
    }

    fn write_raw_bit_slice(&mut self, bytes: &[u8], count: usize) {
        for idx in 0..count {
            let b = bytes.get(idx / 8).copied().unwrap_or(0);
            let off = 7usize.saturating_sub(idx % 8);
            self.write_bit(((b >> off) & 1) != 0);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.data
    }
}

struct ZfpBitReader<'a> {
    data: &'a [u8],
    bits_read: usize,
    total_bits: usize,
}

impl<'a> ZfpBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bits_read: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    fn read_bits(&mut self, count: usize, context: &str) -> CodecResult<u64> {
        if count > 64 {
            return Err(CodecError::Invalid(format!(
                "{context}: bit read width {count} exceeds 64"
            )));
        }
        let next = self
            .bits_read
            .checked_add(count)
            .ok_or_else(|| CodecError::Invalid(format!("{context}: bit offset overflow")))?;
        if next > self.total_bits {
            return Err(CodecError::Invalid(format!(
                "{context}: truncated bitstream (need {next} bits, got {})",
                self.total_bits
            )));
        }
        let mut acc = 0u64;
        for _ in 0..count {
            let byte =
                self.data.get(self.bits_read / 8).copied().ok_or_else(|| {
                    CodecError::Invalid(format!("{context}: truncated bitstream"))
                })?;
            let off = 7usize.saturating_sub(self.bits_read % 8);
            acc = (acc << 1) | u64::from((byte >> off) & 1);
            self.bits_read = self.bits_read.saturating_add(1);
        }
        Ok(acc)
    }

    fn skip_bits(&mut self, count: usize, context: &str) -> CodecResult<()> {
        let next = self
            .bits_read
            .checked_add(count)
            .ok_or_else(|| CodecError::Invalid(format!("{context}: skip overflow")))?;
        if next > self.total_bits {
            return Err(CodecError::Invalid(format!(
                "{context}: truncated bitstream padding"
            )));
        }
        self.bits_read = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::push_f64_as_le;

    #[test]
    fn negabinary_and_ordered_float_bijections_hold() {
        for x in [i64::MIN, -123456789, -2, -1, 0, 1, 2, 123456789, i64::MAX] {
            assert_eq!(negabinary_to_int64(int_to_negabinary64(x)), x);
        }
        for v in [
            -0.0f64,
            0.0,
            -1.0,
            1.0,
            -1e-300,
            1e300,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ] {
            let bits = v.to_bits();
            let ordered = float_bits_to_ordered_i64(bits, FloatElemKind::F64);
            let round = ordered_i64_to_float_bits(ordered, FloatElemKind::F64);
            assert_eq!(round, bits, "f64 bits mismatch for {v}");
        }
        for v in [-0.0f32, 0.0, -3.25, 3.25, f32::NEG_INFINITY, f32::INFINITY] {
            let bits = u64::from(v.to_bits());
            let ordered = float_bits_to_ordered_i64(bits, FloatElemKind::F32);
            let round = ordered_i64_to_float_bits(ordered, FloatElemKind::F32);
            assert_eq!(round, bits, "f32 bits mismatch for {v}");
        }
        let mut p = [10i64, -20, 30, -40];
        let orig = p;
        fwd_lift4_rev(&mut p);
        inv_lift4_rev(&mut p);
        assert_eq!(p, orig);
    }

    #[test]
    fn zfp_f64_and_f32_modes_roundtrip_1d_to_4d() {
        for (dims, kind) in [
            (vec![17u32], FloatElemKind::F32),
            (vec![9u32, 11], FloatElemKind::F64),
            (vec![5u32, 6, 7], FloatElemKind::F32),
            (vec![3u32, 5, 4, 3], FloatElemKind::F64),
        ] {
            let elems: usize = dims.iter().map(|&d| d as usize).product();
            let mut src = Vec::new();
            for i in 0..elems {
                let x = (i as f64 * 0.1).sin() * 25.0 + 273.15;
                push_f64_as_le(&mut src, x, kind);
            }
            for mode in [
                ZfpMode::Reversible,
                ZfpMode::Accuracy(1e-2),
                ZfpMode::Accuracy(0.0),
                ZfpMode::Precision(16),
                ZfpMode::Rate(12.0),
            ] {
                let cfg = ZfpConfig { mode };
                let cd = cfg.to_cd_values(kind, &dims).unwrap();
                let enc = compress_filter(&src, &cd, kind.byte_size()).unwrap();
                let dec = decompress_filter(&enc, &cd, kind.byte_size(), src.len()).unwrap();
                assert_eq!(dec.len(), src.len());
                if matches!(mode, ZfpMode::Reversible | ZfpMode::Accuracy(0.0)) {
                    assert_eq!(dec, src, "reversible mismatch dims={dims:?} kind={kind:?}");
                } else if let ZfpMode::Accuracy(tol) = mode {
                    let a = decode_le_floats_to_f64(&src, kind, "t").unwrap();
                    let b = decode_le_floats_to_f64(&dec, kind, "t").unwrap();
                    let max_err = a
                        .iter()
                        .zip(&b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f64, f64::max);
                    assert!(max_err <= tol, "max_err={max_err} > tol={tol}");
                }
            }
        }
    }

    #[test]
    fn zfp_preserves_nan_and_inf_and_rejects_bad_cd_values() {
        let dims = [6u32];
        let vals = [
            1.0f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            2.5,
        ];
        let src: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        for mode in [
            ZfpMode::Reversible,
            ZfpMode::Accuracy(1e-3),
            ZfpMode::Rate(8.0),
        ] {
            let cfg = ZfpConfig { mode };
            let cd = cfg.to_cd_values(FloatElemKind::F32, &dims).unwrap();
            let enc = compress_filter(&src, &cd, 4).unwrap();
            let dec = decompress_filter(&enc, &cd, 4, src.len()).unwrap();
            let out: Vec<f32> = dec
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert!(out[1].is_nan());
            assert_eq!(out[2], f32::INFINITY);
            assert_eq!(out[3], f32::NEG_INFINITY);
        }
        assert!(decompress_filter(b"ZFP1", &[], 4, 16).is_err());
        assert!(ZfpConfig::from_cd_values(&[99, 3, 0, 0, 0, 0, 4, 0, 0, 0]).is_err());
        assert!(ZfpConfig::from_cd_values(&[5, 3, 0, 0, 0, 0, 4, 0, 2, 0]).is_err());
    }
}
