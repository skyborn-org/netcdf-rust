#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::arithmetic_side_effects, clippy::indexing_slicing)
)]

//! Pure-Rust SZ3 error-bounded lossy scientific floating-point codec (`FILTER_SZ3`, ID 32024).
//!
//! Implements the 1D–4D closed-loop Lorenzo predictor, linear quantization with outlier
//! sentinel bin `0`, byte-shuffled `u16` bin stream, verbatim unpredictable outlier stream,
//! and lossless `hdf5-core::zstd` entropy stage across `ABS`, `REL`, `ABS_AND_REL`, and
//! `ABS_OR_REL` error-bound modes (with exact lossless bypass when the effective bound is `0`).
//!
//! See `docs/lossy-codecs.md` for the 10/11-word `H5Z-SZ3` `cd_values` layout, self-describing
//! `SZ3R` chunk framing, error-bound guarantees, and C++ `libSZ3` interop trade-offs.

use crate::codec::{
    check_dims_match, checked_float_chunk_sizes, decode_cd_dims, decode_le_floats_to_f64,
    encode_cd_dims, is_nc_fill_bits, pack_f64_cd_words, parse_nonneg_finite_f64, parse_stream_dims,
    push_raw_bits_le, read_raw_bits_u64, read_u32_le, read_u64_le, row_major_strides,
    try_zeroed_vec, unpack_f64_cd_words, CodecError, CodecResult, FloatElemKind,
};
use crate::{shuffle, zstd};

/// `SZ3` error-bound mode codes stored in `cd_values[0]`.
pub const SZ3_EB_ABS: u32 = 0;
pub const SZ3_EB_REL: u32 = 1;
pub const SZ3_EB_ABS_AND_REL: u32 = 4;
pub const SZ3_EB_ABS_OR_REL: u32 = 5;

/// Element datatype codes stored in `cd_values[1]`.
pub const SZ3_TYPE_FLOAT: u32 = 0;
pub const SZ3_TYPE_DOUBLE: u32 = 1;

/// Canonical `H5Z-SZ3` client-data element count (`[eb_mode, type, abs_lo, abs_hi, rel_lo, rel_hi, d0..d3]`).
pub const SZ3_CD_NELMTS: usize = 10;
/// Extended client-data element count carrying an explicit `quant_bin_count` in `cd_values[10]`.
pub const SZ3_CD_NELMTS_WITH_BINS: usize = 11;

/// Default SZ3 linear quantization bin count (bin `0` is reserved for unpredictable outliers).
pub const SZ3_DEFAULT_QUANT_BINS: u32 = 65_536;
/// Minimum allowed even quantization bin count.
pub const SZ3_MIN_QUANT_BINS: u32 = 2;

const SZ3_MAGIC: &[u8; 4] = b"SZ3R";
const SZ3_STREAM_VERSION: u8 = 1;
const SZ3_FLAG_F64: u8 = 0x01;
const SZ3_FLAG_LOSSLESS: u8 = 0x02;
const SZ3_FLAG_RESERVED_MASK: u8 = 0xe0;

/// Supported SZ3 error-bound mode selectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sz3ErrorBoundMode {
    /// Absolute error bound: `|x - x_hat| <= abs_bound`.
    Abs,
    /// Value-range relative bound: `|x - x_hat| <= rel_bound * (max_finite - min_finite)`.
    Rel,
    /// Conjunction: `|x - x_hat| <= min(abs_bound, rel_bound * range)`.
    AbsAndRel,
    /// Disjunction: `|x - x_hat| <= max(abs_bound, rel_bound * range)`.
    AbsOrRel,
}

impl Sz3ErrorBoundMode {
    /// Encode to the upstream SZ3 integer mode code.
    pub const fn code(self) -> u32 {
        match self {
            Self::Abs => SZ3_EB_ABS,
            Self::Rel => SZ3_EB_REL,
            Self::AbsAndRel => SZ3_EB_ABS_AND_REL,
            Self::AbsOrRel => SZ3_EB_ABS_OR_REL,
        }
    }

    /// Parse an upstream SZ3 integer mode code.
    pub fn from_code(code: u32) -> CodecResult<Self> {
        match code {
            SZ3_EB_ABS => Ok(Self::Abs),
            SZ3_EB_REL => Ok(Self::Rel),
            SZ3_EB_ABS_AND_REL => Ok(Self::AbsAndRel),
            SZ3_EB_ABS_OR_REL => Ok(Self::AbsOrRel),
            other => Err(CodecError::Unsupported(format!(
                "SZ3: unsupported error-bound mode code {other} (expected 0=ABS, 1=REL, 4=ABS_AND_REL, 5=ABS_OR_REL)"
            ))),
        }
    }

    /// Parse a case-insensitive mode name.
    pub fn parse(raw: &str) -> CodecResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "abs" | "eb_abs" => Ok(Self::Abs),
            "rel" | "eb_rel" => Ok(Self::Rel),
            "abs_and_rel" | "eb_abs_and_rel" | "and" => Ok(Self::AbsAndRel),
            "abs_or_rel" | "eb_abs_or_rel" | "or" => Ok(Self::AbsOrRel),
            other => Err(CodecError::Invalid(format!(
                "SZ3: unknown error-bound mode {other:?} (expected abs, rel, abs_and_rel, abs_or_rel)"
            ))),
        }
    }
}

/// Validated typed configuration for `FILTER_SZ3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sz3Config {
    pub eb_mode: Sz3ErrorBoundMode,
    pub abs_bound: f64,
    pub rel_bound: f64,
    pub quant_bin_count: u32,
}

impl Default for Sz3Config {
    fn default() -> Self {
        Self {
            eb_mode: Sz3ErrorBoundMode::Abs,
            abs_bound: 0.0,
            rel_bound: 0.0,
            quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
        }
    }
}

impl Sz3Config {
    /// Validate bounds and quantization capacity before encoding or decoding.
    pub fn validate(&self) -> CodecResult<()> {
        if !self.abs_bound.is_finite() || self.abs_bound < 0.0 {
            return Err(CodecError::Invalid(format!(
                "SZ3: abs_bound must be finite and >= 0, got {}",
                self.abs_bound
            )));
        }
        if !self.rel_bound.is_finite() || self.rel_bound < 0.0 {
            return Err(CodecError::Invalid(format!(
                "SZ3: rel_bound must be finite and >= 0, got {}",
                self.rel_bound
            )));
        }
        validate_quant_bins(self.quant_bin_count)?;
        Ok(())
    }

    /// Encode this configuration into the 10-word (or 11-word with custom bins) `cd_values` layout.
    pub fn to_cd_values(&self, kind: FloatElemKind, dims: &[u32]) -> CodecResult<Vec<u32>> {
        self.validate()?;
        let cd_dims = encode_cd_dims(dims, "SZ3")?;
        let type_code = match kind {
            FloatElemKind::F32 => SZ3_TYPE_FLOAT,
            FloatElemKind::F64 => SZ3_TYPE_DOUBLE,
        };
        let [abs_lo, abs_hi] = pack_f64_cd_words(self.abs_bound);
        let [rel_lo, rel_hi] = pack_f64_cd_words(self.rel_bound);
        let mut cd = vec![
            self.eb_mode.code(),
            type_code,
            abs_lo,
            abs_hi,
            rel_lo,
            rel_hi,
            cd_dims[0],
            cd_dims[1],
            cd_dims[2],
            cd_dims[3],
        ];
        if self.quant_bin_count != SZ3_DEFAULT_QUANT_BINS {
            cd.push(self.quant_bin_count);
        }
        Ok(cd)
    }

    /// Parse and validate a 10-word or 11-word `H5Z-SZ3` `cd_values` slice.
    pub fn from_cd_values(cd_values: &[u32]) -> CodecResult<(Self, FloatElemKind, Vec<u32>)> {
        if cd_values.len() != SZ3_CD_NELMTS && cd_values.len() != SZ3_CD_NELMTS_WITH_BINS {
            return Err(CodecError::Invalid(format!(
                "SZ3: expected {SZ3_CD_NELMTS} or {SZ3_CD_NELMTS_WITH_BINS} cd_values, got {}",
                cd_values.len()
            )));
        }
        let mode_code = *cd_values
            .first()
            .ok_or_else(|| CodecError::Invalid("SZ3: missing error-bound mode code".into()))?;
        let type_code = *cd_values
            .get(1)
            .ok_or_else(|| CodecError::Invalid("SZ3: missing datatype code".into()))?;
        let abs_lo = *cd_values
            .get(2)
            .ok_or_else(|| CodecError::Invalid("SZ3: missing abs_bound low word".into()))?;
        let abs_hi = *cd_values
            .get(3)
            .ok_or_else(|| CodecError::Invalid("SZ3: missing abs_bound high word".into()))?;
        let rel_lo = *cd_values
            .get(4)
            .ok_or_else(|| CodecError::Invalid("SZ3: missing rel_bound low word".into()))?;
        let rel_hi = *cd_values
            .get(5)
            .ok_or_else(|| CodecError::Invalid("SZ3: missing rel_bound high word".into()))?;
        let dim_words = cd_values
            .get(6..10)
            .ok_or_else(|| CodecError::Invalid("SZ3: missing chunk dimensions".into()))?;
        let quant_bin_count = cd_values.get(10).copied().unwrap_or(SZ3_DEFAULT_QUANT_BINS);

        let eb_mode = Sz3ErrorBoundMode::from_code(mode_code)?;
        let kind = match type_code {
            SZ3_TYPE_FLOAT => FloatElemKind::F32,
            SZ3_TYPE_DOUBLE => FloatElemKind::F64,
            other => {
                return Err(CodecError::Unsupported(format!(
                    "SZ3: unsupported datatype code {other} (expected {SZ3_TYPE_FLOAT}=f32 or {SZ3_TYPE_DOUBLE}=f64)"
                )));
            }
        };
        let dims = decode_cd_dims(dim_words, "SZ3")?;
        let cfg = Self {
            eb_mode,
            abs_bound: unpack_f64_cd_words(abs_lo, abs_hi),
            rel_bound: unpack_f64_cd_words(rel_lo, rel_hi),
            quant_bin_count,
        };
        cfg.validate()?;
        Ok((cfg, kind, dims))
    }

    /// Parse a compact string spec (`"sz3"` or `"sz3:mode=abs_and_rel,abs=1e-3,rel=1e-4"`).
    pub fn from_spec(spec: &str) -> CodecResult<Self> {
        let trimmed = spec.trim();
        let rest = if trimmed.eq_ignore_ascii_case("sz3") {
            ""
        } else if let Some(tail) = trimmed
            .strip_prefix("sz3:")
            .or_else(|| trimmed.strip_prefix("SZ3:"))
        {
            tail
        } else {
            return Err(CodecError::Invalid(format!(
                "SZ3: invalid compression spec {spec:?}"
            )));
        };
        if rest.is_empty() {
            return Ok(Self::default());
        }
        let mut mode: Option<Sz3ErrorBoundMode> = None;
        let mut abs_bound: Option<f64> = None;
        let mut rel_bound: Option<f64> = None;
        let mut quant_bin_count: u32 = SZ3_DEFAULT_QUANT_BINS;

        for entry in rest.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (k, v) = entry.split_once('=').ok_or_else(|| {
                CodecError::Invalid(format!("SZ3: expected key=value entry, got {entry:?}"))
            })?;
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "mode" | "eb_mode" => mode = Some(Sz3ErrorBoundMode::parse(val)?),
                "abs" | "abs_bound" => {
                    abs_bound = Some(parse_nonneg_finite_f64(val, "abs", "SZ3")?);
                }
                "rel" | "rel_bound" => {
                    rel_bound = Some(parse_nonneg_finite_f64(val, "rel", "SZ3")?);
                }
                "quant_bins" | "bins" => {
                    quant_bin_count = val.parse::<u32>().map_err(|_| {
                        CodecError::Invalid(format!("SZ3: invalid quant_bins integer {val:?}"))
                    })?;
                }
                other => {
                    return Err(CodecError::Invalid(format!(
                        "SZ3: unknown parameter {other:?}"
                    )));
                }
            }
        }
        let eb_mode = match mode {
            Some(m) => m,
            None => match (abs_bound.is_some(), rel_bound.is_some()) {
                (true, true) => Sz3ErrorBoundMode::AbsAndRel,
                (false, true) => Sz3ErrorBoundMode::Rel,
                _ => Sz3ErrorBoundMode::Abs,
            },
        };
        let cfg = Self {
            eb_mode,
            abs_bound: abs_bound.unwrap_or(0.0),
            rel_bound: rel_bound.unwrap_or(0.0),
            quant_bin_count,
        };
        match eb_mode {
            Sz3ErrorBoundMode::AbsAndRel | Sz3ErrorBoundMode::AbsOrRel => {
                if abs_bound.is_none() || rel_bound.is_none() {
                    return Err(CodecError::Invalid(
                        "SZ3: abs_and_rel/abs_or_rel modes require both 'abs=' and 'rel='".into(),
                    ));
                }
            }
            Sz3ErrorBoundMode::Rel => {
                if rel_bound.is_none() {
                    return Err(CodecError::Invalid("SZ3: rel mode requires 'rel='".into()));
                }
                if abs_bound.is_some() {
                    return Err(CodecError::Invalid(
                        "SZ3: rel mode does not accept 'abs='".into(),
                    ));
                }
            }
            Sz3ErrorBoundMode::Abs => {
                if rel_bound.is_some() {
                    return Err(CodecError::Invalid(
                        "SZ3: abs mode does not accept 'rel='".into(),
                    ));
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

fn validate_quant_bins(quant_bin_count: u32) -> CodecResult<()> {
    if quant_bin_count < SZ3_MIN_QUANT_BINS
        || quant_bin_count > SZ3_DEFAULT_QUANT_BINS
        || quant_bin_count % 2 != 0
    {
        return Err(CodecError::Invalid(format!(
            "SZ3: quant_bin_count must be an even integer in {SZ3_MIN_QUANT_BINS}..={SZ3_DEFAULT_QUANT_BINS}, got {quant_bin_count}"
        )));
    }
    Ok(())
}

/// Compress a raw little-endian floating-point chunk using `H5Z-SZ3` `cd_values`.
pub fn compress_filter(
    src: &[u8],
    client_data: &[u32],
    element_size: usize,
) -> CodecResult<Vec<u8>> {
    let (cfg, kind, dims) = Sz3Config::from_cd_values(client_data)?;
    if element_size != kind.byte_size() {
        return Err(CodecError::Invalid(format!(
            "SZ3: element_size {element_size} does not match cd_values datatype width {}",
            kind.byte_size()
        )));
    }
    compress(src, &cfg, kind, &dims)
}

/// Decompress an `SZ3R` chunk, validating `cd_values`, element width, and `max_output_len`
/// before allocating output buffers.
pub fn decompress_filter(
    data: &[u8],
    client_data: &[u32],
    element_size: usize,
    max_output_len: usize,
) -> CodecResult<Vec<u8>> {
    let (_cfg, kind, cd_dims) = Sz3Config::from_cd_values(client_data)?;
    if element_size != kind.byte_size() {
        return Err(CodecError::Invalid(format!(
            "SZ3: element_size {element_size} does not match cd_values datatype width {}",
            kind.byte_size()
        )));
    }
    decompress_checked(data, Some((kind, &cd_dims)), max_output_len)
}

/// Compress a raw little-endian `f32` or `f64` chunk with an explicit [`Sz3Config`].
pub fn compress(
    src: &[u8],
    config: &Sz3Config,
    kind: FloatElemKind,
    dims: &[u32],
) -> CodecResult<Vec<u8>> {
    config.validate()?;
    let (total_elems, expected_bytes) = checked_float_chunk_sizes(dims, kind, "SZ3")?;
    if src.len() != expected_bytes {
        return Err(CodecError::Invalid(format!(
            "SZ3: input byte length {} does not match chunk size {expected_bytes}",
            src.len()
        )));
    }
    let effective_eb = compute_effective_bound_from_bytes(src, kind, config);
    let use_lossless = match effective_eb {
        None => true,
        Some(eb) => eb == 0.0,
    };
    let eb_value = effective_eb.unwrap_or(0.0);
    let ndim = dims.len();
    let kind_flag = if matches!(kind, FloatElemKind::F64) {
        SZ3_FLAG_F64
    } else {
        0
    };
    let ndim_bits = u8::try_from(ndim)
        .map_err(|_| CodecError::Invalid("SZ3: rank overflow".into()))?
        .wrapping_shl(2);

    let mut out = Vec::with_capacity((src.len() / 2).saturating_add(64));
    out.extend_from_slice(SZ3_MAGIC);
    out.push(SZ3_STREAM_VERSION);
    out.push(kind_flag | if use_lossless { SZ3_FLAG_LOSSLESS } else { 0 } | ndim_bits);
    out.push(config.eb_mode.code() as u8);
    out.push(0); // reserved
    let header_bins = if use_lossless {
        0u32
    } else {
        config.quant_bin_count
    };
    out.extend_from_slice(&header_bins.to_le_bytes());
    out.extend_from_slice(&eb_value.to_le_bytes());
    for &d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }

    if use_lossless {
        let compressed = zstd::compress(src, false)?;
        let len_u32 = u32::try_from(compressed.len()).map_err(|_| {
            CodecError::Invalid("SZ3: compressed lossless payload exceeds u32::MAX".into())
        })?;
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(&compressed);
        return Ok(out);
    }

    let vals = decode_le_floats_to_f64(src, kind, "SZ3")?;

    let strides = row_major_strides(dims, "SZ3")?;
    let radius = i64::from(config.quant_bin_count / 2);
    let max_q = radius.saturating_sub(1);
    let step = 2.0 * eb_value;
    let mut recon = Vec::new();
    recon.try_reserve_exact(total_elems).map_err(|_| {
        CodecError::Invalid(format!(
            "SZ3: cannot allocate {total_elems} reconstruction floats"
        ))
    })?;
    recon.resize(total_elems, 0.0f64);
    let mut bins_le = Vec::with_capacity(total_elems.saturating_mul(2));
    let mut outliers_le = Vec::new();
    let mut outlier_count = 0u32;
    let mut coords = [0usize; 4];

    for (idx, &orig) in vals.iter().enumerate() {
        let raw_bits = read_raw_bits_u64(src, idx, kind, "SZ3")?;
        let is_fill = is_nc_fill_bits(raw_bits, kind);
        let pred = lorenzo_predict(&recon, &coords, &strides, ndim);
        if !orig.is_finite() || is_fill {
            bins_le.extend_from_slice(&0u16.to_le_bytes());
            push_raw_bits_le(&mut outliers_le, raw_bits, kind);
            outlier_count = outlier_count.saturating_add(1);
            if let Some(slot) = recon.get_mut(idx) {
                *slot = if is_fill { f64::NAN } else { orig };
            }
        } else {
            let quantized = try_quantize(orig, pred, step, eb_value, max_q, radius, kind);
            if let Some((bin, recon_val)) = quantized {
                bins_le.extend_from_slice(&bin.to_le_bytes());
                if let Some(slot) = recon.get_mut(idx) {
                    *slot = recon_val;
                }
            } else {
                bins_le.extend_from_slice(&0u16.to_le_bytes());
                push_raw_bits_le(&mut outliers_le, raw_bits, kind);
                outlier_count = outlier_count.saturating_add(1);
                if let Some(slot) = recon.get_mut(idx) {
                    *slot = orig;
                }
            }
        }
        advance_coords(&mut coords, dims);
    }

    let mut shuffled_bins = Vec::new();
    shuffle::shuffle_into(&bins_le, 2, &mut shuffled_bins);
    let bins_zstd = zstd::compress(&shuffled_bins, false)?;
    let outliers_zstd = zstd::compress(&outliers_le, false)?;
    let bins_len = u32::try_from(bins_zstd.len())
        .map_err(|_| CodecError::Invalid("SZ3: compressed bin stream exceeds u32::MAX".into()))?;
    let outliers_len = u32::try_from(outliers_zstd.len()).map_err(|_| {
        CodecError::Invalid("SZ3: compressed outlier stream exceeds u32::MAX".into())
    })?;
    out.extend_from_slice(&outlier_count.to_le_bytes());
    out.extend_from_slice(&bins_len.to_le_bytes());
    out.extend_from_slice(&outliers_len.to_le_bytes());
    out.extend_from_slice(&bins_zstd);
    out.extend_from_slice(&outliers_zstd);
    Ok(out)
}

/// Decompress a standalone `SZ3R` payload, bounding output allocation to `max_output_len`.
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
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated header magic".into()))?;
    if magic != SZ3_MAGIC {
        return Err(CodecError::Invalid("SZ3: invalid stream magic".into()));
    }
    let version = *data
        .get(4)
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated stream version".into()))?;
    if version != SZ3_STREAM_VERSION {
        return Err(CodecError::Invalid(format!(
            "SZ3: unsupported stream version {version}"
        )));
    }
    let flags = *data
        .get(5)
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated flags byte".into()))?;
    if (flags & SZ3_FLAG_RESERVED_MASK) != 0 {
        return Err(CodecError::Invalid("SZ3: reserved flag bit set".into()));
    }
    let kind = if (flags & SZ3_FLAG_F64) != 0 {
        FloatElemKind::F64
    } else {
        FloatElemKind::F32
    };
    let is_lossless = (flags & SZ3_FLAG_LOSSLESS) != 0;
    let ndim = usize::from((flags >> 2) & 0x07);
    let mode_byte = *data
        .get(6)
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated error-bound mode byte".into()))?;
    let _mode = Sz3ErrorBoundMode::from_code(u32::from(mode_byte))?;
    let reserved = *data
        .get(7)
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated reserved byte".into()))?;
    if reserved != 0 {
        return Err(CodecError::Invalid(
            "SZ3: non-zero reserved header byte".into(),
        ));
    }
    let quant_bin_count = read_u32_le(data, 8, "SZ3")?;
    let eb_value = f64::from_bits(read_u64_le(data, 12, "SZ3")?);
    if !eb_value.is_finite() || eb_value < 0.0 {
        return Err(CodecError::Invalid(format!(
            "SZ3: invalid effective error bound {eb_value}"
        )));
    }
    if is_lossless {
        if quant_bin_count != 0 {
            return Err(CodecError::Invalid(
                "SZ3: lossless stream must set quant_bin_count to 0".into(),
            ));
        }
    } else {
        validate_quant_bins(quant_bin_count)?;
        if eb_value == 0.0 {
            return Err(CodecError::Invalid(
                "SZ3: lossy stream requires effective error bound > 0".into(),
            ));
        }
    }

    let mut offset = 20usize;
    let (dims, total_elems, total_bytes) =
        parse_stream_dims(data, &mut offset, ndim, kind, max_output_len, "SZ3")?;
    if let Some((cd_kind, cd_dims)) = expected_cd {
        if cd_kind != kind {
            return Err(CodecError::Invalid(format!(
                "SZ3: stream datatype {kind:?} does not match cd_values {cd_kind:?}"
            )));
        }
        check_dims_match(&dims, cd_dims, "SZ3")?;
    }

    if is_lossless {
        let zstd_len = usize::try_from(read_u32_le(data, offset, "SZ3")?)
            .map_err(|_| CodecError::Invalid("SZ3: lossless length overflows usize".into()))?;
        offset = offset
            .checked_add(4)
            .ok_or_else(|| CodecError::Invalid("SZ3: header offset overflow".into()))?;
        let payload_end = offset
            .checked_add(zstd_len)
            .ok_or_else(|| CodecError::Invalid("SZ3: payload end overflow".into()))?;
        if payload_end != data.len() {
            return Err(CodecError::Invalid(format!(
                "SZ3: lossless payload length mismatch (expected {payload_end}, got {})",
                data.len()
            )));
        }
        let zstd_slice = data
            .get(offset..payload_end)
            .ok_or_else(|| CodecError::Invalid("SZ3: truncated lossless payload".into()))?;
        let decoded = zstd::decompress(zstd_slice, total_bytes)?;
        if decoded.len() != total_bytes {
            return Err(CodecError::Invalid(format!(
                "SZ3: lossless decoded length {} does not match chunk size {total_bytes}",
                decoded.len()
            )));
        }
        return Ok(decoded);
    }

    let outlier_count = usize::try_from(read_u32_le(data, offset, "SZ3")?)
        .map_err(|_| CodecError::Invalid("SZ3: outlier count overflows usize".into()))?;
    let bins_len = usize::try_from(read_u32_le(data, offset.saturating_add(4), "SZ3")?)
        .map_err(|_| CodecError::Invalid("SZ3: bins length overflows usize".into()))?;
    let outliers_len = usize::try_from(read_u32_le(data, offset.saturating_add(8), "SZ3")?)
        .map_err(|_| CodecError::Invalid("SZ3: outliers length overflows usize".into()))?;
    offset = offset
        .checked_add(12)
        .ok_or_else(|| CodecError::Invalid("SZ3: header offset overflow".into()))?;
    if outlier_count > total_elems {
        return Err(CodecError::Invalid(format!(
            "SZ3: outlier count {outlier_count} exceeds element count {total_elems}"
        )));
    }
    let bins_end = offset
        .checked_add(bins_len)
        .ok_or_else(|| CodecError::Invalid("SZ3: bins end overflow".into()))?;
    let outliers_end = bins_end
        .checked_add(outliers_len)
        .ok_or_else(|| CodecError::Invalid("SZ3: outliers end overflow".into()))?;
    if outliers_end != data.len() {
        return Err(CodecError::Invalid(format!(
            "SZ3: payload length mismatch (expected {outliers_end}, got {})",
            data.len()
        )));
    }

    let expected_bin_bytes = total_elems
        .checked_mul(2)
        .ok_or_else(|| CodecError::Invalid("SZ3: bin buffer size overflow".into()))?;
    let expected_outlier_bytes = outlier_count
        .checked_mul(kind.byte_size())
        .ok_or_else(|| CodecError::Invalid("SZ3: outlier buffer size overflow".into()))?;
    let bins_slice = data
        .get(offset..bins_end)
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated bins payload".into()))?;
    let outliers_slice = data
        .get(bins_end..outliers_end)
        .ok_or_else(|| CodecError::Invalid("SZ3: truncated outliers payload".into()))?;

    let shuffled_bins = zstd::decompress(bins_slice, expected_bin_bytes)?;
    if shuffled_bins.len() != expected_bin_bytes {
        return Err(CodecError::Invalid(format!(
            "SZ3: decoded bin byte count {} does not match expected {expected_bin_bytes}",
            shuffled_bins.len()
        )));
    }
    let outliers_le = zstd::decompress(outliers_slice, expected_outlier_bytes)?;
    if outliers_le.len() != expected_outlier_bytes {
        return Err(CodecError::Invalid(format!(
            "SZ3: decoded outlier byte count {} does not match expected {expected_outlier_bytes}",
            outliers_le.len()
        )));
    }

    let mut bins_le = try_zeroed_vec(expected_bin_bytes, "SZ3 bins")?;
    shuffle::unshuffle_into(&shuffled_bins, 2, &mut bins_le);
    let mut out = try_zeroed_vec(total_bytes, "SZ3 output")?;
    let mut recon = Vec::new();
    recon.try_reserve_exact(total_elems).map_err(|_| {
        CodecError::Invalid(format!(
            "SZ3: cannot allocate {total_elems} reconstruction floats"
        ))
    })?;
    recon.resize(total_elems, 0.0f64);
    let strides = row_major_strides(&dims, "SZ3")?;
    let radius = i64::from(quant_bin_count / 2);
    let step = 2.0 * eb_value;
    let elem_size = kind.byte_size();
    let mut coords = [0usize; 4];
    let mut outlier_cursor = 0usize;

    for (idx, chunk) in bins_le.chunks_exact(2).enumerate() {
        let [b0, b1] = chunk else {
            continue;
        };
        let bin = u16::from_le_bytes([*b0, *b1]);
        let pred = lorenzo_predict(&recon, &coords, &strides, ndim);
        let raw_bits = if bin == 0 {
            if outlier_cursor >= outlier_count {
                return Err(CodecError::Invalid(
                    "SZ3: bin stream references more outliers than header count".into(),
                ));
            }
            let bits = read_raw_bits_u64(&outliers_le, outlier_cursor, kind, "SZ3 outlier")?;
            outlier_cursor = outlier_cursor.saturating_add(1);
            let fval = if is_nc_fill_bits(bits, kind) {
                f64::NAN
            } else {
                match kind {
                    FloatElemKind::F32 => f64::from(f32::from_bits(bits as u32)),
                    FloatElemKind::F64 => f64::from_bits(bits),
                }
            };
            if let Some(slot) = recon.get_mut(idx) {
                *slot = fval;
            }
            bits
        } else {
            if u32::from(bin) >= quant_bin_count {
                return Err(CodecError::Invalid(format!(
                    "SZ3: quantization bin {bin} out of range for quant_bin_count={quant_bin_count}"
                )));
            }
            let q_signed = i64::from(bin).saturating_sub(radius);
            let val = pred + (q_signed as f64) * step;
            let (recon_f64, bits) = match kind {
                FloatElemKind::F32 => {
                    let v32 = val as f32;
                    (f64::from(v32), u64::from(v32.to_bits()))
                }
                FloatElemKind::F64 => (val, val.to_bits()),
            };
            if let Some(slot) = recon.get_mut(idx) {
                *slot = recon_f64;
            }
            bits
        };
        let byte_off = idx
            .checked_mul(elem_size)
            .ok_or_else(|| CodecError::Invalid("SZ3: output offset overflow".into()))?;
        let end = byte_off
            .checked_add(elem_size)
            .ok_or_else(|| CodecError::Invalid("SZ3: output end overflow".into()))?;
        let dst = out
            .get_mut(byte_off..end)
            .ok_or_else(|| CodecError::Invalid("SZ3: output write out of bounds".into()))?;
        match kind {
            FloatElemKind::F32 => dst.copy_from_slice(&(raw_bits as u32).to_le_bytes()),
            FloatElemKind::F64 => dst.copy_from_slice(&raw_bits.to_le_bytes()),
        }
        advance_coords(&mut coords, &dims);
    }

    if outlier_cursor != outlier_count {
        return Err(CodecError::Invalid(format!(
            "SZ3: unused outlier entries (consumed {outlier_cursor} of {outlier_count})"
        )));
    }
    Ok(out)
}

/// Compute the effective absolute bound, excluding non-finite values and NetCDF-4 default
/// fill sentinels so padded partial edge chunks never inflate value-range relative bounds.
/// Returns `None` when value-range overflow requires falling back to lossless encoding.
fn compute_effective_bound_from_bytes(
    raw_src: &[u8],
    kind: FloatElemKind,
    config: &Sz3Config,
) -> Option<f64> {
    if matches!(config.eb_mode, Sz3ErrorBoundMode::Abs) {
        return Some(config.abs_bound);
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    match kind {
        FloatElemKind::F32 => {
            for chunk in raw_src.chunks_exact(4) {
                let Ok(bytes) = <[u8; 4]>::try_from(chunk) else {
                    continue;
                };
                let bits = u32::from_le_bytes(bytes);
                let v = f64::from(f32::from_bits(bits));
                if v.is_finite() && !is_nc_fill_bits(u64::from(bits), kind) {
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
        }
        FloatElemKind::F64 => {
            for chunk in raw_src.chunks_exact(8) {
                let Ok(bytes) = <[u8; 8]>::try_from(chunk) else {
                    continue;
                };
                let bits = u64::from_le_bytes(bytes);
                let v = f64::from_bits(bits);
                if v.is_finite() && !is_nc_fill_bits(bits, kind) {
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return Some(0.0);
    }
    let range = max_v - min_v;
    if !range.is_finite() {
        return match config.eb_mode {
            Sz3ErrorBoundMode::AbsAndRel => Some(config.abs_bound),
            Sz3ErrorBoundMode::Rel | Sz3ErrorBoundMode::AbsOrRel => None,
            Sz3ErrorBoundMode::Abs => Some(config.abs_bound),
        };
    }
    let rel_eb = config.rel_bound * range;
    if !rel_eb.is_finite() {
        return match config.eb_mode {
            Sz3ErrorBoundMode::AbsAndRel => Some(config.abs_bound),
            Sz3ErrorBoundMode::Rel | Sz3ErrorBoundMode::AbsOrRel => None,
            Sz3ErrorBoundMode::Abs => Some(config.abs_bound),
        };
    }
    match config.eb_mode {
        Sz3ErrorBoundMode::Abs => Some(config.abs_bound),
        Sz3ErrorBoundMode::Rel => Some(rel_eb),
        Sz3ErrorBoundMode::AbsAndRel => Some(config.abs_bound.min(rel_eb)),
        Sz3ErrorBoundMode::AbsOrRel => Some(config.abs_bound.max(rel_eb)),
    }
}

/// Quantize `orig - pred` linearly into `1..quant_bin_count`, verifying strict `|orig - x_hat| <= eb`.
fn try_quantize(
    orig: f64,
    pred: f64,
    step: f64,
    eb: f64,
    max_q: i64,
    radius: i64,
    kind: FloatElemKind,
) -> Option<(u16, f64)> {
    if !step.is_finite() || step <= 0.0 || !pred.is_finite() {
        return None;
    }
    let diff = orig - pred;
    if !diff.is_finite() {
        return None;
    }
    let q_float = (diff / step).round();
    if !q_float.is_finite() || q_float < -(max_q as f64) || q_float > (max_q as f64) {
        return None;
    }
    let q_signed = q_float as i64;
    let bin = u16::try_from(q_signed.checked_add(radius)?).ok()?;
    if bin == 0 {
        return None;
    }
    let raw_candidate = pred + (q_signed as f64) * step;
    let candidate = match kind {
        FloatElemKind::F32 => f64::from(raw_candidate as f32),
        FloatElemKind::F64 => raw_candidate,
    };
    if !candidate.is_finite() || (candidate - orig).abs() > eb {
        return None;
    }
    Some((bin, candidate))
}

/// 1D–4D inclusion-exclusion Lorenzo predictor using already-reconstructed neighbors.
///
/// Non-finite reconstructed neighbors (`NaN`/`±Inf`) and NetCDF-4 default fill sentinels
/// (stored as `NaN` inside `recon`) contribute `0.0` identically on both encoder and decoder.
fn lorenzo_predict(recon: &[f64], coords: &[usize; 4], strides: &[usize], ndim: usize) -> f64 {
    let total_masks = 1usize << ndim;
    let mut pred = 0.0f64;
    for mask in 1..total_masks {
        let mut n_idx = 0usize;
        let mut valid = true;
        for ax in 0..ndim {
            let step_back = (mask >> ax) & 1;
            let c = coords.get(ax).copied().unwrap_or(0);
            if c < step_back {
                valid = false;
                break;
            }
            let nc = c.saturating_sub(step_back);
            let st = strides.get(ax).copied().unwrap_or(1);
            n_idx = n_idx.saturating_add(nc.saturating_mul(st));
        }
        if !valid {
            continue;
        }
        let neighbor = recon.get(n_idx).copied().unwrap_or(0.0);
        let contrib = if neighbor.is_finite() { neighbor } else { 0.0 };
        if mask.count_ones() % 2 == 1 {
            pred += contrib;
        } else {
            pred -= contrib;
        }
    }
    if pred.is_finite() {
        pred
    } else {
        0.0
    }
}

#[inline]
fn advance_coords(coords: &mut [usize; 4], dims: &[u32]) {
    for (ax, &d) in dims.iter().enumerate().rev() {
        let limit = d as usize;
        if let Some(slot) = coords.get_mut(ax) {
            let next = slot.saturating_add(1);
            if next < limit {
                *slot = next;
                return;
            }
            *slot = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::push_f64_as_le;

    #[test]
    fn sz3_all_modes_and_ranks_respect_error_bounds() {
        for (dims, kind) in [
            (vec![23u32], FloatElemKind::F32),
            (vec![8u32, 12], FloatElemKind::F64),
            (vec![4u32, 5, 6], FloatElemKind::F32),
            (vec![3u32, 3, 4, 4], FloatElemKind::F64),
        ] {
            let elems: usize = dims.iter().map(|&d| d as usize).product();
            let mut src = Vec::new();
            for i in 0..elems {
                let x = (i as f64 * 0.08).cos() * 40.0 + 300.0;
                push_f64_as_le(&mut src, x, kind);
            }
            let vals = decode_le_floats_to_f64(&src, kind, "t").unwrap();
            let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let range = max_v - min_v;

            let cases = [
                (
                    Sz3Config {
                        eb_mode: Sz3ErrorBoundMode::Abs,
                        abs_bound: 0.0,
                        rel_bound: 0.0,
                        quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
                    },
                    0.0,
                ),
                (
                    Sz3Config {
                        eb_mode: Sz3ErrorBoundMode::Abs,
                        abs_bound: 1e-2,
                        rel_bound: 0.0,
                        quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
                    },
                    1e-2,
                ),
                (
                    Sz3Config {
                        eb_mode: Sz3ErrorBoundMode::Rel,
                        abs_bound: 0.0,
                        rel_bound: 1e-3,
                        quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
                    },
                    1e-3 * range,
                ),
                (
                    Sz3Config {
                        eb_mode: Sz3ErrorBoundMode::AbsAndRel,
                        abs_bound: 1e-2,
                        rel_bound: 1e-4,
                        quant_bin_count: 1024,
                    },
                    (1e-2f64).min(1e-4 * range),
                ),
                (
                    Sz3Config {
                        eb_mode: Sz3ErrorBoundMode::AbsOrRel,
                        abs_bound: 1e-2,
                        rel_bound: 1e-3,
                        quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
                    },
                    (1e-2f64).max(1e-3 * range),
                ),
            ];

            for (cfg, bound) in cases {
                let cd = cfg.to_cd_values(kind, &dims).unwrap();
                let enc = compress_filter(&src, &cd, kind.byte_size()).unwrap();
                let dec = decompress_filter(&enc, &cd, kind.byte_size(), src.len()).unwrap();
                if bound == 0.0 {
                    assert_eq!(dec, src, "lossless mismatch dims={dims:?} kind={kind:?}");
                } else {
                    let out = decode_le_floats_to_f64(&dec, kind, "t").unwrap();
                    let max_err = vals
                        .iter()
                        .zip(&out)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err <= bound,
                        "SZ3 bound violated: max_err={max_err} > bound={bound} mode={:?}",
                        cfg.eb_mode
                    );
                }
            }
        }
    }

    #[test]
    fn sz3_preserves_nan_inf_and_rejects_bad_headers() {
        let dims = [6u32];
        let vals = [
            2.0f64,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            4.5,
        ];
        let src: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cfg = Sz3Config {
            eb_mode: Sz3ErrorBoundMode::Abs,
            abs_bound: 1e-3,
            rel_bound: 0.0,
            quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
        };
        let cd = cfg.to_cd_values(FloatElemKind::F64, &dims).unwrap();
        let enc = compress_filter(&src, &cd, 8).unwrap();
        let dec = decompress_filter(&enc, &cd, 8, src.len()).unwrap();
        let out: Vec<f64> = dec
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        assert!(out[1].is_nan());
        assert_eq!(out[2], f64::INFINITY);
        assert_eq!(out[3], f64::NEG_INFINITY);
        assert!((out[0] - 2.0).abs() <= 1e-3);
        assert!((out[5] - 4.5).abs() <= 1e-3);

        // Truncated header & mismatched cd_values & oversized output cap.
        assert!(decompress_filter(&enc[..5], &cd, 8, src.len()).is_err());
        assert!(decompress_filter(&enc, &cd, 8, src.len() - 1).is_err());
        assert!(decompress_filter(&enc, &[], 8, src.len()).is_err());
        assert!(Sz3Config::from_cd_values(&[2, 0, 0, 0, 0, 0, 4, 0, 0, 0]).is_err());
    }

    #[test]
    fn sz3_rel_mode_excludes_nc_fill_edge_padding() {
        let fill = f32::from_bits(crate::codec::NC_FILL_FLOAT_BITS);
        let mut vals = vec![fill; 20];
        vals[0] = 303.727_84_f32;
        let src: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cfg = Sz3Config {
            eb_mode: Sz3ErrorBoundMode::Rel,
            abs_bound: 0.0,
            rel_bound: 1e-3,
            quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
        };
        let cd = cfg.to_cd_values(FloatElemKind::F32, &[20]).unwrap();
        let enc = compress_filter(&src, &cd, 4).unwrap();
        let dec = decompress_filter(&enc, &cd, 4, src.len()).unwrap();
        assert_eq!(dec, src);
    }
}
