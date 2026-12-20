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
    if vmax == vmin {
        cfg.scale_factor = 1.0;
        cfg.add_offset = vmin - (lo as f64);
        return Ok(cfg);
    }
    let span = vmax - vmin;
    let qspan = (hi as i128 - lo as i128) as f64;
    let scale = span / qspan;
    if !scale.is_finite() || scale == 0.0 {
        return Err(Error::InvalidDefinition(
            "computed CF scale_factor is not finite or non-zero".into(),
        ));
    }
    cfg.scale_factor = scale;
    cfg.add_offset = vmin - (lo as f64) * scale;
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
    pack_values_to_le_bytes(values, |v| v, config)
}

/// Pack `f32` values into little-endian bytes for `config.target_dtype`,
/// running across Rayon threads when `values.len() >= config.parallel_threshold_elems`.
pub fn pack_f32_to_le_bytes(values: &[f32], config: &CfPackingConfig) -> Result<Vec<u8>> {
    pack_values_to_le_bytes(values, f64::from, config)
}

fn pack_values_to_le_bytes<T: Copy + Sync>(
    values: &[T],
    to_f64: fn(T) -> f64,
    config: &CfPackingConfig,
) -> Result<Vec<u8>> {
    let (min_v, max_v, fill_v) = config.validate_and_bounds()?;
    let elem_size = config.target_dtype.size()?;
    let total_bytes = values
        .len()
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidDefinition("packed buffer size overflow".into()))?;
    let mut out = vec![0u8; total_bytes];
    if values.is_empty() {
        return Ok(out);
    }

    let add_offset = config.add_offset;
    let allow_saturate = config.allow_saturate;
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
        let src = &values[start_elem..start_elem + elem_count];
        pack_chunk_seq(
            src,
            to_f64,
            dst,
            &dtype,
            elem_size,
            add_offset,
            config.scale_factor,
            min_v,
            max_v,
            fill_v,
            allow_saturate,
        )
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

#[expect(
    clippy::too_many_arguments,
    reason = "inner scalar packing loop avoids struct indirection per element"
)]
fn pack_chunk_seq<T: Copy>(
    src: &[T],
    to_f64: fn(T) -> f64,
    dst: &mut [u8],
    dtype: &NcType,
    elem_size: usize,
    add_offset: f64,
    scale_factor: f64,
    min_v: i64,
    max_v: i64,
    fill_v: i64,
    allow_saturate: bool,
) -> Result<()> {
    let (sat_lo, sat_hi) = usable_range(min_v, max_v, fill_v);
    for (&raw, slot) in src.iter().zip(dst.chunks_exact_mut(elem_size)) {
        let val = to_f64(raw);
        let packed = if val.is_nan() {
            fill_v
        } else {
            if !val.is_finite() {
                return Err(Error::InvalidDefinition(format!(
                    "cannot CF-pack non-finite value {val}"
                )));
            }
            let scaled = ((val - add_offset) / scale_factor).round();
            if !scaled.is_finite() {
                return Err(Error::InvalidDefinition(format!(
                    "CF-packed value for {val} overflowed float range"
                )));
            }
            if scaled < (min_v as f64) || scaled > (max_v as f64) {
                if allow_saturate {
                    scaled.clamp(sat_lo as f64, sat_hi as f64) as i64
                } else {
                    return Err(Error::InvalidDefinition(format!(
                        "CF-packed value {scaled} for input {val} overflows [{min_v}, {max_v}] for {dtype:?}"
                    )));
                }
            } else {
                let candidate = scaled as i64;
                if candidate == fill_v && !allow_saturate {
                    return Err(Error::InvalidDefinition(format!(
                        "CF-packed value {candidate} for input {val} collides with _FillValue {fill_v}"
                    )));
                }
                if candidate == fill_v {
                    if candidate == min_v {
                        sat_lo
                    } else if candidate == max_v {
                        sat_hi
                    } else {
                        candidate.saturating_add(1).min(sat_hi)
                    }
                } else {
                    candidate
                }
            }
        };
        match dtype {
            NcType::Byte => slot[0] = (packed as i8) as u8,
            NcType::UByte => slot[0] = packed as u8,
            NcType::Short => slot.copy_from_slice(&(packed as i16).to_le_bytes()),
            NcType::UShort => slot.copy_from_slice(&(packed as u16).to_le_bytes()),
            NcType::Int => slot.copy_from_slice(&(packed as i32).to_le_bytes()),
            _ => unreachable!("validated by cf_packed_bounds"),
        }
    }
    Ok(())
}
