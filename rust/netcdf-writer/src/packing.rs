//! Symmetric CF linear integer packing (`scale_factor` / `add_offset`).
//!
//! Packs `f64` or `f32` values into `int8` (`Byte`), `uint8` (`UByte`),
//! `int16` (`Short`), `uint16` (`UShort`), or `int32` (`Int`) little-endian
//! payloads with optional Rayon chunk parallelism, explicit `_FillValue` NaN
//! mapping, range auto-scaling, and strict overflow validation.
//!
//! Formula (inverse of `netcdf-reader::unpack`):
//! `packed = round((actual - add_offset) / scale_factor)`

use netcdf_core::{
    NcAttrValue, NcAttribute, NcType, NC_FILL_BYTE, NC_FILL_INT, NC_FILL_SHORT, NC_FILL_UBYTE,
    NC_FILL_USHORT,
};

use crate::{Error, Result};

/// Default minimum element count before dispatching Rayon parallel packing chunks.
pub const DEFAULT_PACK_PARALLEL_THRESHOLD_ELEMS: usize = 16_384;

/// Default element count per Rayon parallel packing chunk.
pub const DEFAULT_PACK_PARALLEL_CHUNK_ELEMS: usize = 4_096;

/// Configuration for CF linear integer packing.
#[derive(Debug, Clone, PartialEq)]
pub struct CfPackingConfig {
    /// Target packed integer type (`Byte`, `UByte`, `Short`, `UShort`, or `Int`).
    pub target_dtype: NcType,
    /// Linear multiplier matching the CF `scale_factor` attribute.
    pub scale_factor: f64,
    /// Linear offset matching the CF `add_offset` attribute.
    pub add_offset: f64,
    /// Optional explicit packed `_FillValue` mapped from `NaN` inputs.
    /// Defaults to the standard NetCDF fill value for `target_dtype`.
    pub fill_value: Option<i64>,
    /// When `false` (default), values outside the representable range return an error.
    /// When `true`, out-of-range values clamp to the usable integer bounds.
    pub allow_saturate: bool,
    /// Minimum elements required before using Rayon parallelism.
    pub parallel_threshold_elems: usize,
    /// Elements assigned to each Rayon parallel chunk.
    pub parallel_chunk_elems: usize,
}

impl CfPackingConfig {
    /// Create a strict packing configuration with default NetCDF fill value and
    /// standard parallel chunking thresholds.
    pub fn new(target_dtype: NcType, scale_factor: f64, add_offset: f64) -> Self {
        Self {
            target_dtype,
            scale_factor,
            add_offset,
            fill_value: None,
            allow_saturate: false,
            parallel_threshold_elems: DEFAULT_PACK_PARALLEL_THRESHOLD_ELEMS,
            parallel_chunk_elems: DEFAULT_PACK_PARALLEL_CHUNK_ELEMS,
        }
    }

    /// Resolve the active packed integer bounds `(min_val, max_val, fill_val)`.
    pub fn validate_and_bounds(&self) -> Result<(i64, i64, i64)> {
        if !self.scale_factor.is_finite() || self.scale_factor == 0.0 {
            return Err(Error::InvalidDefinition(format!(
                "CF packing scale_factor must be finite and non-zero, got {}",
                self.scale_factor
            )));
        }
        if !self.add_offset.is_finite() {
            return Err(Error::InvalidDefinition(format!(
                "CF packing add_offset must be finite, got {}",
                self.add_offset
            )));
        }
        if self.parallel_chunk_elems == 0 {
            return Err(Error::InvalidDefinition(
                "parallel_chunk_elems must be greater than 0".into(),
            ));
        }
        let (min_v, max_v, default_fill) = cf_packed_bounds(&self.target_dtype)?;
        let fill = self.fill_value.unwrap_or(default_fill);
        if fill < min_v || fill > max_v {
            return Err(Error::InvalidDefinition(format!(
                "CF packing _FillValue {fill} is outside [{min_v}, {max_v}] for {:?}",
                self.target_dtype
            )));
        }
        Ok((min_v, max_v, fill))
    }

    /// Emit the canonical CF attributes (`scale_factor`, `add_offset`, `_FillValue`).
    pub fn cf_attributes(&self) -> Result<Vec<NcAttribute>> {
        let (_, _, fill) = self.validate_and_bounds()?;
        let fill_attr = match &self.target_dtype {
            NcType::Byte => NcAttrValue::Bytes(vec![fill as i8]),
            NcType::UByte => NcAttrValue::UBytes(vec![fill as u8]),
            NcType::Short => NcAttrValue::Shorts(vec![fill as i16]),
            NcType::UShort => NcAttrValue::UShorts(vec![fill as u16]),
            NcType::Int => NcAttrValue::Ints(vec![fill as i32]),
            other => {
                return Err(Error::InvalidDefinition(format!(
                    "unsupported CF packing target dtype {other:?}"
                )))
            }
        };
        Ok(vec![
            NcAttribute {
                name: "scale_factor".to_string(),
                value: NcAttrValue::Doubles(vec![self.scale_factor]),
            },
            NcAttribute {
                name: "add_offset".to_string(),
                value: NcAttrValue::Doubles(vec![self.add_offset]),
            },
            NcAttribute {
                name: "_FillValue".to_string(),
                value: fill_attr,
            },
        ])
    }
}

/// Representable integer range and default NetCDF `_FillValue` for packed types.
pub fn cf_packed_bounds(dtype: &NcType) -> Result<(i64, i64, i64)> {
    match dtype {
        NcType::Byte => Ok((
            i64::from(i8::MIN),
            i64::from(i8::MAX),
            i64::from(NC_FILL_BYTE),
        )),
        NcType::UByte => Ok((
            i64::from(u8::MIN),
            i64::from(u8::MAX),
            i64::from(NC_FILL_UBYTE),
        )),
        NcType::Short => Ok((
            i64::from(i16::MIN),
            i64::from(i16::MAX),
            i64::from(NC_FILL_SHORT),
        )),
        NcType::UShort => Ok((
            i64::from(u16::MIN),
            i64::from(u16::MAX),
            i64::from(NC_FILL_USHORT),
        )),
        NcType::Int => Ok((
            i64::from(i32::MIN),
            i64::from(i32::MAX),
            i64::from(NC_FILL_INT),
        )),
        other => Err(Error::InvalidDefinition(format!(
            "CF integer packing supports Byte/UByte/Short/UShort/Int, got {other:?}"
        ))),
    }
}

/// Compute the largest contiguous usable range `[usable_min, usable_max]`
/// within `[min_v, max_v]` that excludes `fill_v`.
///
/// NetCDF's default signed fill values (`-127`, `-32767`, `-2147483647`) sit at
/// `min_v + 1`, so excluding either extreme bound alone is insufficient.
fn usable_range(min_v: i64, max_v: i64, fill_v: i64) -> (i64, i64) {
    if fill_v < min_v || fill_v > max_v {
        return (min_v, max_v);
    }
    let left_span = (fill_v as i128 - 1) - min_v as i128;
    let right_span = max_v as i128 - (fill_v as i128 + 1);
    if right_span >= left_span {
        (fill_v.saturating_add(1), max_v)
    } else {
        (min_v, fill_v.saturating_sub(1))
    }
}

/// Derive `scale_factor` and `add_offset` automatically from finite `f64` values,
/// ignoring `NaN` (mapped to `_FillValue`) and reserving the fill-value slot.
pub fn compute_packing_params(
    values: &[f64],
    target_dtype: NcType,
    fill_value: Option<i64>,
) -> Result<CfPackingConfig> {
    let (min_v, max_v, default_fill) = cf_packed_bounds(&target_dtype)?;
    let fill = fill_value.unwrap_or(default_fill);
    if fill < min_v || fill > max_v {
        return Err(Error::InvalidDefinition(format!(
            "CF packing _FillValue {fill} is outside [{min_v}, {max_v}] for {target_dtype:?}"
        )));
    }
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in values {
        if v.is_nan() {
            continue;
        }
        if !v.is_finite() {
            return Err(Error::InvalidDefinition(format!(
                "cannot auto-pack non-finite value {v}"
            )));
        }
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    let (lo, hi) = usable_range(min_v, max_v, fill);
    if lo >= hi {
        return Err(Error::InvalidDefinition(
            "CF packing dtype has insufficient range after reserving _FillValue".into(),
        ));
    }
    let mut cfg = CfPackingConfig::new(target_dtype, 1.0, 0.0);
    cfg.fill_value = Some(fill);
    if !vmin.is_finite() || !vmax.is_finite() {
        // All-NaN array: identity parameters preserve fill mapping.
        return Ok(cfg);
    }
    let (scale, add_offset) = if vmax == vmin {
        (1.0, vmin - (lo as f64))
    } else {
        let span = vmax - vmin;
        let qspan = (hi as i128 - lo as i128) as f64;
        let scale = span / qspan;
        if !scale.is_finite() || scale == 0.0 {
            return Err(Error::InvalidDefinition(
                "computed CF scale_factor is not finite or non-zero".into(),
            ));
        }
        (scale, vmin - (lo as f64) * scale)
    };
    if !add_offset.is_finite() {
        return Err(Error::InvalidDefinition(
            "computed CF add_offset is not finite".into(),
        ));
    }
    cfg.scale_factor = scale;
    cfg.add_offset = add_offset;
    Ok(cfg)
}

/// Derive packing parameters from `f32` inputs by delegating to
/// [`compute_packing_params`] without losing dynamic range.
pub fn compute_packing_params_f32(
    values: &[f32],
    target_dtype: NcType,
    fill_value: Option<i64>,
) -> Result<CfPackingConfig> {
    let widened: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    compute_packing_params(&widened, target_dtype, fill_value)
}

/// Pack `f64` values into little-endian bytes for `config.target_dtype`,
/// running across Rayon threads when `values.len() >= config.parallel_threshold_elems`.
pub fn pack_f64_to_le_bytes(values: &[f64], config: &CfPackingConfig) -> Result<Vec<u8>> {
    pack_input_to_le_bytes(PackInput::F64(values), config)
}

/// Pack `f32` values into little-endian bytes for `config.target_dtype`,
/// running across Rayon threads when `values.len() >= config.parallel_threshold_elems`.
pub fn pack_f32_to_le_bytes(values: &[f32], config: &CfPackingConfig) -> Result<Vec<u8>> {
    pack_input_to_le_bytes(PackInput::F32(values), config)
}

#[derive(Clone, Copy)]
enum PackInput<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl<'a> PackInput<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::F64(s) => s.len(),
            Self::F32(s) => s.len(),
        }
    }

    #[inline]
    fn slice(self, start: usize, end: usize) -> Self {
        match self {
            Self::F64(s) => Self::F64(&s[start..end]),
            Self::F32(s) => Self::F32(&s[start..end]),
        }
    }
}

#[derive(Clone, Copy)]
struct PackParams {
    add_offset: f64,
    scale_factor: f64,
    min_v: i64,
    max_v: i64,
    fill_v: i64,
    sat_lo: i64,
    sat_hi: i64,
    allow_saturate: bool,
}

fn pack_input_to_le_bytes(input: PackInput<'_>, config: &CfPackingConfig) -> Result<Vec<u8>> {
    let (min_v, max_v, fill_v) = config.validate_and_bounds()?;
    let elem_size = config.target_dtype.size()?;
    let total_bytes = input
        .len()
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidDefinition("packed buffer size overflow".into()))?;
    let mut out = vec![0u8; total_bytes];
    if input.len() == 0 {
        return Ok(out);
    }

    let (sat_lo, sat_hi) = usable_range(min_v, max_v, fill_v);
    let params = PackParams {
        add_offset: config.add_offset,
        scale_factor: config.scale_factor,
        min_v,
        max_v,
        fill_v,
        sat_lo,
        sat_hi,
        allow_saturate: config.allow_saturate,
    };
    let dtype = config.target_dtype.clone();
    let chunk_bytes = config
        .parallel_chunk_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidDefinition("packing chunk byte size overflow".into()))?;
    let threshold_bytes = config.parallel_threshold_elems.saturating_mul(elem_size);

    let pack_chunk = |chunk_idx: usize, dst: &mut [u8]| -> Result<()> {
        let start_elem = chunk_idx
            .checked_mul(config.parallel_chunk_elems)
            .ok_or_else(|| Error::InvalidDefinition("packing chunk offset overflow".into()))?;
        let elem_count = dst.len() / elem_size;
        let src = input.slice(start_elem, start_elem + elem_count);
        pack_chunk_dispatch(src, dst, &dtype, elem_size, params)
    };

    #[cfg(feature = "netcdf4")]
    {
        hdf5_writer::parallel_for_chunks_mut(&mut out, chunk_bytes, threshold_bytes, |idx, dst| {
            pack_chunk(idx, dst).map_err(|e| hdf5_writer::Error::InvalidDefinition(e.to_string()))
        })
        .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
    }
    #[cfg(not(feature = "netcdf4"))]
    {
        let _ = threshold_bytes;
        for (idx, dst) in out.chunks_mut(chunk_bytes).enumerate() {
            pack_chunk(idx, dst)?;
        }
    }

    Ok(out)
}

#[inline(never)]
fn pack_one_f64(val: f64, dtype: &NcType, p: PackParams) -> Result<i64> {
    if val.is_nan() {
        return Ok(p.fill_v);
    }
    if !val.is_finite() {
        return Err(Error::InvalidDefinition(format!(
            "cannot CF-pack non-finite value {val}"
        )));
    }
    let scaled = ((val - p.add_offset) / p.scale_factor).round();
    if !scaled.is_finite() {
        return Err(Error::InvalidDefinition(format!(
            "CF-packed value for {val} overflowed float range"
        )));
    }
    if scaled < (p.min_v as f64) || scaled > (p.max_v as f64) {
        if p.allow_saturate {
            Ok(scaled.clamp(p.sat_lo as f64, p.sat_hi as f64) as i64)
        } else {
            Err(Error::InvalidDefinition(format!(
                "CF-packed value {scaled} for input {val} overflows [{}, {}] for {dtype:?}",
                p.min_v, p.max_v
            )))
        }
    } else {
        let candidate = scaled as i64;
        if candidate == p.fill_v && !p.allow_saturate {
            return Err(Error::InvalidDefinition(format!(
                "CF-packed value {candidate} for input {val} collides with _FillValue {}",
                p.fill_v
            )));
        }
        if candidate == p.fill_v {
            if candidate == p.min_v {
                Ok(p.sat_lo)
            } else if candidate == p.max_v {
                Ok(p.sat_hi)
            } else {
                Ok(candidate.saturating_add(1).min(p.sat_hi))
            }
        } else {
            Ok(candidate)
        }
    }
}

fn write_packed_i64(dtype: &NcType, slot: &mut [u8], packed: i64) {
    match dtype {
        NcType::Byte => {
            if let Some(b) = slot.first_mut() {
                *b = (packed as i8) as u8;
            }
        }
        NcType::UByte => {
            if let Some(b) = slot.first_mut() {
                *b = packed as u8;
            }
        }
        NcType::Short => slot.copy_from_slice(&(packed as i16).to_le_bytes()),
        NcType::UShort => slot.copy_from_slice(&(packed as u16).to_le_bytes()),
        NcType::Int => slot.copy_from_slice(&(packed as i32).to_le_bytes()),
        _ => unreachable!("validated by cf_packed_bounds"),
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(never)]
fn store_i32_slice(dtype: &NcType, dst: &mut [u8], vals: &[i32]) {
    match dtype {
        NcType::Byte => {
            for (b, &v) in dst.iter_mut().zip(vals) {
                *b = (v as i8) as u8;
            }
        }
        NcType::UByte => {
            for (b, &v) in dst.iter_mut().zip(vals) {
                *b = v as u8;
            }
        }
        NcType::Short => {
            for (slot, &v) in dst.chunks_exact_mut(2).zip(vals) {
                slot.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        NcType::UShort => {
            for (slot, &v) in dst.chunks_exact_mut(2).zip(vals) {
                slot.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        NcType::Int => {
            for (slot, &v) in dst.chunks_exact_mut(4).zip(vals) {
                slot.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => unreachable!("validated by cf_packed_bounds"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn pack_chunk_avx2(
    src: PackInput<'_>,
    dst: &mut [u8],
    dtype: &NcType,
    elem_size: usize,
    p: PackParams,
) -> Result<usize> {
    use std::arch::x86_64::{
        __m128i, _mm256_add_pd, _mm256_and_pd, _mm256_cmp_pd, _mm256_cvtps_pd, _mm256_cvttpd_epi32,
        _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_or_pd, _mm256_round_pd,
        _mm256_set1_pd, _mm256_sub_pd, _mm_loadu_ps, _mm_storeu_si128, _CMP_GE_OQ, _CMP_LE_OQ,
        _CMP_NEQ_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_ZERO,
    };

    // Largest f64 strictly less than 0.5 (`0.5_f64.next_down()`), used for exact
    // IEEE-754 round-half-away-from-zero via `trunc(x + copysign(HALF_DOWN, x))`.
    const HALF_DOWN: f64 = f64::from_bits(0x3fdf_ffff_ffff_ffff);
    const TILE_ELEMS: usize = 64;

    let vecs = src.len() / 4;
    let done = vecs * 4;
    if dst.len() < done * elem_size {
        return Ok(0);
    }

    let v_off = _mm256_set1_pd(p.add_offset);
    let v_scale = _mm256_set1_pd(p.scale_factor);
    let v_min = _mm256_set1_pd(p.min_v as f64);
    let v_max = _mm256_set1_pd(p.max_v as f64);
    let v_fill = _mm256_set1_pd(p.fill_v as f64);
    let v_half = _mm256_set1_pd(HALF_DOWN);
    let v_sign = _mm256_set1_pd(-0.0);

    let mut tile = [0i32; TILE_ELEMS];
    let mut run_start = 0usize;
    let mut run_len = 0usize;

    for idx in 0..vecs {
        let base = idx * 4;
        // SAFETY: `base + 4 <= done <= src.len()`, so 4 elements are readable.
        let v = unsafe {
            match src {
                PackInput::F64(s) => _mm256_loadu_pd(s.as_ptr().add(base)),
                PackInput::F32(s) => _mm256_cvtps_pd(_mm_loadu_ps(s.as_ptr().add(base))),
            }
        };
        let scaled = _mm256_div_pd(_mm256_sub_pd(v, v_off), v_scale);
        let adj = _mm256_or_pd(_mm256_and_pd(scaled, v_sign), v_half);
        let rounded = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(_mm256_add_pd(
            scaled, adj,
        ));
        let ge_min = _mm256_cmp_pd::<_CMP_GE_OQ>(rounded, v_min);
        let le_max = _mm256_cmp_pd::<_CMP_LE_OQ>(rounded, v_max);
        let ne_fill = _mm256_cmp_pd::<_CMP_NEQ_OQ>(rounded, v_fill);
        let ok = _mm256_and_pd(_mm256_and_pd(ge_min, le_max), ne_fill);
        if _mm256_movemask_pd(ok) == 0b1111 {
            if run_len == 0 {
                run_start = base;
            }
            // SAFETY: `run_len + 4 <= TILE_ELEMS` because full tiles are flushed immediately below.
            unsafe {
                _mm_storeu_si128(
                    tile.as_mut_ptr().add(run_len).cast::<__m128i>(),
                    _mm256_cvttpd_epi32(rounded),
                );
            }
            run_len += 4;
            if run_len == TILE_ELEMS {
                let off = run_start * elem_size;
                store_i32_slice(dtype, &mut dst[off..off + run_len * elem_size], &tile);
                run_len = 0;
            }
        } else {
            if run_len > 0 {
                let off = run_start * elem_size;
                store_i32_slice(
                    dtype,
                    &mut dst[off..off + run_len * elem_size],
                    &tile[..run_len],
                );
                run_len = 0;
            }
            let byte_off = base * elem_size;
            pack_chunk_scalar(
                src.slice(base, base + 4),
                &mut dst[byte_off..byte_off + 4 * elem_size],
                dtype,
                elem_size,
                p,
            )?;
        }
    }
    if run_len > 0 {
        let off = run_start * elem_size;
        store_i32_slice(
            dtype,
            &mut dst[off..off + run_len * elem_size],
            &tile[..run_len],
        );
    }
    Ok(done)
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn pack_chunk_neon(
    src: PackInput<'_>,
    dst: &mut [u8],
    dtype: &NcType,
    elem_size: usize,
    p: PackParams,
) -> Result<usize> {
    use std::arch::aarch64::{
        vandq_u64, vceqq_f64, vcgeq_f64, vcleq_f64, vcvt_f64_f32, vcvtq_s64_f64, vdivq_f64,
        vdupq_n_f64, vgetq_lane_s64, vgetq_lane_u64, vld1_f32, vld1q_f64, vmvnq_u32,
        vreinterpretq_u32_u64, vreinterpretq_u64_u32, vrndaq_f64, vsubq_f64,
    };

    const TILE_ELEMS: usize = 64;
    let pairs = src.len() / 2;
    let done = pairs * 2;
    if dst.len() < done * elem_size {
        return Ok(0);
    }

    let mut tile = [0i32; TILE_ELEMS];
    let mut run_start = 0usize;
    let mut run_len = 0usize;

    for idx in 0..pairs {
        let base = idx * 2;
        // SAFETY: NEON is mandatory on aarch64 and `base + 2 <= done <= src.len()`, so 2
        // elements are readable. Grouping loads and NEON register ops stays compatible with
        // MSRV 1.95 and newer toolchains without `E0133` or `unused_unsafe`.
        let (all_ok, lane0, lane1) = unsafe {
            let v_off = vdupq_n_f64(p.add_offset);
            let v_scale = vdupq_n_f64(p.scale_factor);
            let v_min = vdupq_n_f64(p.min_v as f64);
            let v_max = vdupq_n_f64(p.max_v as f64);
            let v_fill = vdupq_n_f64(p.fill_v as f64);
            let v = match src {
                PackInput::F64(s) => vld1q_f64(s.as_ptr().add(base)),
                PackInput::F32(s) => vcvt_f64_f32(vld1_f32(s.as_ptr().add(base))),
            };
            let scaled = vdivq_f64(vsubq_f64(v, v_off), v_scale);
            let rounded = vrndaq_f64(scaled);
            let ge_min = vcgeq_f64(rounded, v_min);
            let le_max = vcleq_f64(rounded, v_max);
            let eq_fill = vceqq_f64(rounded, v_fill);
            let ne_fill = vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(eq_fill)));
            let ok = vandq_u64(vandq_u64(ge_min, le_max), ne_fill);
            if vgetq_lane_u64::<0>(ok) != 0 && vgetq_lane_u64::<1>(ok) != 0 {
                let ints = vcvtq_s64_f64(rounded);
                (
                    true,
                    vgetq_lane_s64::<0>(ints) as i32,
                    vgetq_lane_s64::<1>(ints) as i32,
                )
            } else {
                (false, 0, 0)
            }
        };
        if all_ok {
            if run_len == 0 {
                run_start = base;
            }
            tile[run_len] = lane0;
            tile[run_len + 1] = lane1;
            run_len += 2;
            if run_len == TILE_ELEMS {
                let off = run_start * elem_size;
                store_i32_slice(dtype, &mut dst[off..off + run_len * elem_size], &tile);
                run_len = 0;
            }
        } else {
            if run_len > 0 {
                let off = run_start * elem_size;
                store_i32_slice(
                    dtype,
                    &mut dst[off..off + run_len * elem_size],
                    &tile[..run_len],
                );
                run_len = 0;
            }
            let byte_off = base * elem_size;
            pack_chunk_scalar(
                src.slice(base, base + 2),
                &mut dst[byte_off..byte_off + 2 * elem_size],
                dtype,
                elem_size,
                p,
            )?;
        }
    }
    if run_len > 0 {
        let off = run_start * elem_size;
        store_i32_slice(
            dtype,
            &mut dst[off..off + run_len * elem_size],
            &tile[..run_len],
        );
    }
    Ok(done)
}

#[inline(never)]
fn pack_chunk_scalar(
    src: PackInput<'_>,
    dst: &mut [u8],
    dtype: &NcType,
    elem_size: usize,
    p: PackParams,
) -> Result<()> {
    for (idx, slot) in dst.chunks_exact_mut(elem_size).take(src.len()).enumerate() {
        let val = match src {
            PackInput::F64(vals) => vals[idx],
            PackInput::F32(vals) => f64::from(vals[idx]),
        };
        let packed = pack_one_f64(val, dtype, p)?;
        write_packed_i64(dtype, slot, packed);
    }
    Ok(())
}

fn pack_chunk_dispatch(
    src: PackInput<'_>,
    dst: &mut [u8],
    dtype: &NcType,
    elem_size: usize,
    p: PackParams,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let done = if src.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified at runtime.
        unsafe { pack_chunk_avx2(src, dst, dtype, elem_size, p)? }
    } else {
        0
    };
    #[cfg(target_arch = "aarch64")]
    let done = if src.len() >= 2 {
        pack_chunk_neon(src, dst, dtype, elem_size, p)?
    } else {
        0
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    if done < src.len() {
        pack_chunk_scalar(
            src.slice(done, src.len()),
            &mut dst[done * elem_size..],
            dtype,
            elem_size,
            p,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_scalar_ref(input: PackInput<'_>, config: &CfPackingConfig) -> Result<Vec<u8>> {
        let (min_v, max_v, fill_v) = config.validate_and_bounds()?;
        let elem_size = config.target_dtype.size()?;
        let (sat_lo, sat_hi) = usable_range(min_v, max_v, fill_v);
        let p = PackParams {
            add_offset: config.add_offset,
            scale_factor: config.scale_factor,
            min_v,
            max_v,
            fill_v,
            sat_lo,
            sat_hi,
            allow_saturate: config.allow_saturate,
        };
        let mut out = vec![0u8; input.len() * elem_size];
        pack_chunk_scalar(input, &mut out, &config.target_dtype, elem_size, p)?;
        Ok(out)
    }

    #[test]
    fn simd_packing_matches_scalar_across_dtypes_edges_and_halfway_ties() {
        let dtypes = [
            NcType::Byte,
            NcType::UByte,
            NcType::Short,
            NcType::UShort,
            NcType::Int,
        ];
        let edge_lens = [0usize, 1, 2, 3, 4, 7, 15, 16, 31, 32, 33, 63, 64, 65, 257];
        for dtype in dtypes {
            let mut cfg = CfPackingConfig::new(dtype.clone(), 0.25, 10.0);
            cfg.allow_saturate = true;
            for &n in &edge_lens {
                let f64_vals: Vec<f64> = (0..n)
                    .map(|i| match i % 11 {
                        0 => f64::NAN,
                        1 => 10.0 + 0.25 * 0.5,
                        2 => 10.0 + 0.25 * f64::from_bits(0x3fdf_ffff_ffff_ffff),
                        3 => 10.0 - 0.25 * 0.5,
                        4 => 10.0 - 0.25 * f64::from_bits(0x3fdf_ffff_ffff_ffff),
                        5 => 10.0 + 0.25 * 2.5,
                        6 => 10.0 - 0.25 * 3.5,
                        7 => 10.0,
                        8 => 10.0 + 0.25 * 100_000.0,
                        9 => 10.0 - 0.25 * 100_000.0,
                        _ => 10.0 + (i as f64) * 0.125,
                    })
                    .collect();
                let expected64 = pack_scalar_ref(PackInput::F64(&f64_vals), &cfg).unwrap();
                let got64 = pack_f64_to_le_bytes(&f64_vals, &cfg).unwrap();
                assert_eq!(got64, expected64, "f64 mismatch dtype={dtype:?} len={n}");

                let f32_vals: Vec<f32> = f64_vals.iter().map(|&v| v as f32).collect();
                let expected32 = pack_scalar_ref(PackInput::F32(&f32_vals), &cfg).unwrap();
                let got32 = pack_f32_to_le_bytes(&f32_vals, &cfg).unwrap();
                assert_eq!(got32, expected32, "f32 mismatch dtype={dtype:?} len={n}");
            }
        }
    }

    #[test]
    fn simd_packing_preserves_strict_overflow_fill_and_nonfinite_errors() {
        let cfg = CfPackingConfig::new(NcType::Short, 0.1, 0.0);
        // Non-finite infinity triggers error even inside a 4-wide SIMD lane.
        let inf_vals = [1.0, 2.0, f64::INFINITY, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert!(pack_f64_to_le_bytes(&inf_vals, &cfg).is_err());
        // Overflow triggers error when allow_saturate=false.
        let ovf_vals = [1.0, 2.0, 3.0, 4000.0, 5.0, 6.0, 7.0, 8.0];
        assert!(pack_f64_to_le_bytes(&ovf_vals, &cfg).is_err());
        // Fill-value collision (-32767 * 0.1 = -3276.7) triggers error when allow_saturate=false.
        let fill_vals = [1.0, -3276.7, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert!(pack_f64_to_le_bytes(&fill_vals, &cfg).is_err());
    }

    #[test]
    fn compute_packing_params_rejects_non_finite_add_offset() {
        // Signed range [1.5e308, 1.7e308] keeps add_offset inside [vmin, vmax] and finite.
        let ok_cfg = compute_packing_params(&[1.5e308, 1.7e308], NcType::Short, None).unwrap();
        assert!(ok_cfg.scale_factor.is_finite());
        assert!(ok_cfg.add_offset.is_finite());

        // Unsigned range with lo = 1 (`fill = 0`) and finite span overflows `vmin - lo * scale`.
        let err =
            compute_packing_params(&[-1.797e308, -1.0e308], NcType::UByte, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("add_offset"),
            "unexpected error for overflowing add_offset: {err}"
        );

        // Spanning across +/-1.5e308 overflows `span = vmax - vmin` into non-finite scale_factor.
        assert!(compute_packing_params(&[-1.5e308, 1.5e308], NcType::Short, None).is_err());
    }
}
