//! Pure-Rust streaming tabular flattener bridging NetCDF gridded N-D variables,
//! CF Discrete Sampling Geometries (DSG), and CF Simple Geometries to the
//! zero-dependency Arrow C Data / Stream Interface with coordinate pushdown.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::ffi_detach::detach_scoped;

use netcdf_core::{NcAttrValue, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable};
use netcdf_reader::cf::crs::extract_all_crs_in_tree;
use netcdf_reader::cf::dsg::{DsgFeatureType, DsgInstanceIndex, DsgLayout, DsgStorageLayout};
use netcdf_reader::cf::geometries::{read_geometry, CfGeometrySchema};
use netcdf_reader::cf::time::{
    decode_times_exact, parse_datetime_string, parse_time_units, CfCalendar, CfDateTime,
};
use netcdf_reader::{NcFile, NcReadable};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrow_ffi::{
    build_validity_bitmap, wrap_schema_capsule, wrap_stream_capsule, AlignedArrowBuffer,
    ArrowArrayHolder, ArrowBatchProducer, ArrowField, ArrowType, OwnedArrowArray,
};
use crate::exceptions::nc_err_to_py;
use crate::qualify_var_path;

const DEFAULT_ROW_GROUP_ROWS: usize = 65_536;

/// Pushdown counters exposed for observability and chunk-skip verification.
#[derive(Debug, Clone, Default)]
pub(crate) struct PushdownStats {
    pub(crate) mode: &'static str,
    pub(crate) total_windows: usize,
    pub(crate) skipped_windows: usize,
    pub(crate) read_windows: usize,
    pub(crate) total_chunks: usize,
    pub(crate) skipped_chunks: usize,
    pub(crate) read_chunks: usize,
    pub(crate) rows_emitted: usize,
    pub(crate) geometry_type: Option<String>,
    pub(crate) crs_wkt: Option<String>,
}

/// Extracted numeric `_FillValue`/`missing_value` sets and optional unpacking parameters.
#[derive(Debug, Clone)]
struct VarCoding {
    fill_f64: Vec<f64>,
    fill_i128: Vec<i128>,
    scale: Option<f64>,
    offset: Option<f64>,
    has_scaling: bool,
}

fn attr_values_as_f64(attr: &NcAttrValue) -> Vec<f64> {
    match attr {
        NcAttrValue::Bytes(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::UBytes(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::Shorts(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::UShorts(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::Ints(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::UInts(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::Int64s(v) => v.iter().map(|&x| x as f64).collect(),
        NcAttrValue::UInt64s(v) => v.iter().map(|&x| x as f64).collect(),
        NcAttrValue::Floats(v) => v.iter().map(|&x| f64::from(x)).collect(),
        NcAttrValue::Doubles(v) => v.clone(),
        _ => Vec::new(),
    }
}

fn attr_scalar_as_f64(attr: &NcAttrValue) -> Option<f64> {
    let vals = attr_values_as_f64(attr);
    (vals.len() == 1).then_some(vals[0])
}

fn float_to_exact_i128(f: f64) -> Option<i128> {
    if f.is_finite() && f == f.trunc() && f >= (i128::MIN as f64) && f < -(i128::MIN as f64) {
        Some(f as i128)
    } else {
        None
    }
}

fn attr_values_as_i128(attr: &NcAttrValue) -> Vec<i128> {
    match attr {
        NcAttrValue::Bytes(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::UBytes(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::Shorts(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::UShorts(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::Ints(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::UInts(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::Int64s(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::UInt64s(v) => v.iter().map(|&x| i128::from(x)).collect(),
        NcAttrValue::Floats(v) => v
            .iter()
            .filter_map(|&x| float_to_exact_i128(f64::from(x)))
            .collect(),
        NcAttrValue::Doubles(v) => v.iter().filter_map(|&x| float_to_exact_i128(x)).collect(),
        _ => Vec::new(),
    }
}

fn matches_any_float_fill(val: f64, fills: &[f64], is_f32: bool) -> bool {
    for &fv in fills {
        if fv.is_nan() {
            if val.is_nan() {
                return true;
            }
        } else if is_f32 {
            let v32 = val as f32;
            let fv32 = fv as f32;
            if v32.to_bits() == fv32.to_bits() || val == fv {
                return true;
            }
        } else if val.to_bits() == fv.to_bits() || val == fv {
            return true;
        }
    }
    false
}

fn var_coding(var: &NcVariable, mask_fill: bool, scale_values: bool) -> VarCoding {
    let mut fill_f64 = Vec::new();
    let mut fill_i128 = Vec::new();
    if mask_fill {
        for key in ["_FillValue", "missing_value"] {
            if let Some(attr) = var.attribute(key) {
                fill_f64.extend(attr_values_as_f64(&attr.value));
                fill_i128.extend(attr_values_as_i128(&attr.value));
            }
        }
    }
    let scale = if scale_values {
        var.attribute("scale_factor")
            .and_then(|a| attr_scalar_as_f64(&a.value))
    } else {
        None
    };
    let offset = if scale_values {
        var.attribute("add_offset")
            .and_then(|a| attr_scalar_as_f64(&a.value))
    } else {
        None
    };
    let has_scaling = scale.is_some() || offset.is_some();
    VarCoding {
        fill_f64,
        fill_i128,
        scale,
        offset,
        has_scaling,
    }
}

fn arrow_type_for_var(var: &NcVariable, coding: &VarCoding) -> Result<ArrowType, String> {
    if coding.has_scaling
        && matches!(
            var.dtype,
            NcType::Byte
                | NcType::UByte
                | NcType::Short
                | NcType::UShort
                | NcType::Int
                | NcType::UInt
                | NcType::Int64
                | NcType::UInt64
                | NcType::Float
                | NcType::Double
        )
    {
        return Ok(ArrowType::Float64);
    }
    match &var.dtype {
        NcType::Byte => Ok(ArrowType::Int8),
        NcType::UByte => Ok(ArrowType::UInt8),
        NcType::Char => Ok(ArrowType::Utf8),
        NcType::Short => Ok(ArrowType::Int16),
        NcType::UShort => Ok(ArrowType::UInt16),
        NcType::Int => Ok(ArrowType::Int32),
        NcType::UInt => Ok(ArrowType::UInt32),
        NcType::Int64 => Ok(ArrowType::Int64),
        NcType::UInt64 => Ok(ArrowType::UInt64),
        NcType::Float => Ok(ArrowType::Float32),
        NcType::Double => Ok(ArrowType::Float64),
        NcType::String => Ok(ArrowType::Utf8),
        other => Err(format!(
            "unsupported NetCDF dtype for Arrow export: {other:?}"
        )),
    }
}

fn cf_field_metadata(var: &NcVariable) -> Vec<(String, String)> {
    let mut meta = Vec::new();
    for key in [
        "units",
        "long_name",
        "standard_name",
        "calendar",
        "axis",
        "cf_role",
        "flag_values",
        "flag_masks",
        "flag_meanings",
        "positive",
    ] {
        if let Some(attr) = var.attribute(key) {
            if let Some(text) = attr.value.as_string() {
                meta.push((format!("cf:{key}"), text));
            }
        }
    }
    meta
}

fn build_var_field(var: &NcVariable, coding: &VarCoding) -> Result<ArrowField, String> {
    let dtype = arrow_type_for_var(var, coding)?;
    Ok(ArrowField {
        name: var.name.clone(),
        dtype,
        nullable: true,
        metadata: cf_field_metadata(var),
    })
}

fn full_slice(shape: &[u64]) -> NcSliceInfo {
    NcSliceInfo {
        selections: shape
            .iter()
            .map(|&d| NcSliceInfoElem::Slice {
                start: 0,
                end: d,
                step: 1,
            })
            .collect(),
    }
}

#[inline(never)]
fn read_int_column<T>(
    file: &NcFile,
    full_path: &str,
    sel: &NcSliceInfo,
    dtype: ArrowType,
    coding: &VarCoding,
    to_i128: fn(T) -> i128,
    to_f64: fn(T) -> f64,
) -> Result<OwnedArrowArray, String>
where
    T: NcReadable + Copy,
{
    let arr = file
        .read_variable_slice::<T>(full_path, sel)
        .map_err(|e| e.to_string())?;
    let raw: Vec<T> = arr.into_raw_vec_and_offset().0;
    let (validity, null_count) = build_validity_bitmap(raw.len(), |i| {
        let iv = to_i128(raw[i]);
        !coding.fill_i128.contains(&iv)
    })?;
    if coding.has_scaling {
        let scale = coding.scale.unwrap_or(1.0);
        let off = coding.offset.unwrap_or(0.0);
        let scaled: Vec<f64> = raw.iter().map(|&v| to_f64(v) * scale + off).collect();
        OwnedArrowArray::primitive(ArrowType::Float64, scaled, validity, null_count)
    } else {
        OwnedArrowArray::primitive(dtype, raw, validity, null_count)
    }
}

fn read_float_column(
    file: &NcFile,
    full_path: &str,
    sel: &NcSliceInfo,
    is_f64: bool,
    coding: &VarCoding,
    nan_as_null: bool,
) -> Result<OwnedArrowArray, String> {
    if is_f64 {
        let arr = file
            .read_variable_slice::<f64>(full_path, sel)
            .map_err(|e| e.to_string())?;
        let raw = arr.into_raw_vec_and_offset().0;
        let (validity, null_count) = build_validity_bitmap(raw.len(), |i| {
            let v = raw[i];
            if nan_as_null && v.is_nan() {
                return false;
            }
            !matches_any_float_fill(v, &coding.fill_f64, false)
        })?;
        if coding.has_scaling {
            let scale = coding.scale.unwrap_or(1.0);
            let off = coding.offset.unwrap_or(0.0);
            let scaled: Vec<f64> = raw.iter().map(|&v| v * scale + off).collect();
            OwnedArrowArray::primitive(ArrowType::Float64, scaled, validity, null_count)
        } else {
            OwnedArrowArray::primitive(ArrowType::Float64, raw, validity, null_count)
        }
    } else {
        let arr = file
            .read_variable_slice::<f32>(full_path, sel)
            .map_err(|e| e.to_string())?;
        let raw = arr.into_raw_vec_and_offset().0;
        let (validity, null_count) = build_validity_bitmap(raw.len(), |i| {
            let v = f64::from(raw[i]);
            if nan_as_null && v.is_nan() {
                return false;
            }
            !matches_any_float_fill(v, &coding.fill_f64, true)
        })?;
        if coding.has_scaling {
            let scale = coding.scale.unwrap_or(1.0);
            let off = coding.offset.unwrap_or(0.0);
            let scaled: Vec<f64> = raw.iter().map(|&v| f64::from(v) * scale + off).collect();
            OwnedArrowArray::primitive(ArrowType::Float64, scaled, validity, null_count)
        } else {
            OwnedArrowArray::primitive(ArrowType::Float32, raw, validity, null_count)
        }
    }
}

fn read_variable_arrow_slice(
    file: &NcFile,
    full_path: &str,
    var: &NcVariable,
    sel: &NcSliceInfo,
    coding: &VarCoding,
    nan_as_null: bool,
) -> Result<OwnedArrowArray, String> {
    match var.dtype {
        NcType::Byte => read_int_column::<i8>(
            file,
            full_path,
            sel,
            ArrowType::Int8,
            coding,
            i128::from,
            f64::from,
        ),
        NcType::UByte => read_int_column::<u8>(
            file,
            full_path,
            sel,
            ArrowType::UInt8,
            coding,
            i128::from,
            f64::from,
        ),
        NcType::Short => read_int_column::<i16>(
            file,
            full_path,
            sel,
            ArrowType::Int16,
            coding,
            i128::from,
            f64::from,
        ),
        NcType::UShort => read_int_column::<u16>(
            file,
            full_path,
            sel,
            ArrowType::UInt16,
            coding,
            i128::from,
            f64::from,
        ),
        NcType::Int => read_int_column::<i32>(
            file,
            full_path,
            sel,
            ArrowType::Int32,
            coding,
            i128::from,
            f64::from,
        ),
        NcType::UInt => read_int_column::<u32>(
            file,
            full_path,
            sel,
            ArrowType::UInt32,
            coding,
            i128::from,
            f64::from,
        ),
        NcType::Int64 => read_int_column::<i64>(
            file,
            full_path,
            sel,
            ArrowType::Int64,
            coding,
            i128::from,
            |v| v as f64,
        ),
        NcType::UInt64 => read_int_column::<u64>(
            file,
            full_path,
            sel,
            ArrowType::UInt64,
            coding,
            i128::from,
            |v| v as f64,
        ),
        NcType::Float => read_float_column(file, full_path, sel, false, coding, nan_as_null),
        NcType::Double => read_float_column(file, full_path, sel, true, coding, nan_as_null),
        NcType::Char | NcType::String => {
            let strings = file
                .read_variable_strings_slice(full_path, sel)
                .map_err(|e| e.to_string())?;
            OwnedArrowArray::utf8(&strings, None, 0)
        }
        ref other => Err(format!(
            "unsupported NetCDF dtype for Arrow export: {other:?}"
        )),
    }
}

fn is_numeric_nc_type(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
            | NcType::Float
            | NcType::Double
    )
}

fn is_unsigned_attr_var(var: &NcVariable) -> bool {
    var.attribute("_Unsigned")
        .and_then(|a| a.value.as_string())
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("true"))
}

struct CoordValues {
    filter_vals: Vec<f64>,
    emit_vals: Vec<f64>,
}

fn read_coord_values(
    file: &NcFile,
    full_path: &str,
    var: &NcVariable,
    scale_emit: bool,
) -> Result<CoordValues, String> {
    let sel = full_slice(&var.shape());
    let unsigned = is_unsigned_attr_var(var);
    macro_rules! read_as_f64 {
        ($ty:ty, $conv:expr) => {
            file.read_variable_slice::<$ty>(full_path, &sel)
                .map_err(|e| e.to_string())?
                .into_iter()
                .map($conv)
                .collect::<Vec<f64>>()
        };
    }
    let raw_vals: Vec<f64> = match var.dtype {
        NcType::Byte => {
            if unsigned {
                read_as_f64!(i8, |v| f64::from(v as u8))
            } else {
                read_as_f64!(i8, f64::from)
            }
        }
        NcType::UByte => read_as_f64!(u8, f64::from),
        NcType::Short => {
            if unsigned {
                read_as_f64!(i16, |v| f64::from(v as u16))
            } else {
                read_as_f64!(i16, f64::from)
            }
        }
        NcType::UShort => read_as_f64!(u16, f64::from),
        NcType::Int => {
            if unsigned {
                read_as_f64!(i32, |v| f64::from(v as u32))
            } else {
                read_as_f64!(i32, f64::from)
            }
        }
        NcType::UInt => read_as_f64!(u32, f64::from),
        NcType::Int64 => {
            if unsigned {
                read_as_f64!(i64, |v| (v as u64) as f64)
            } else {
                read_as_f64!(i64, |v| v as f64)
            }
        }
        NcType::UInt64 => read_as_f64!(u64, |v| v as f64),
        NcType::Float => read_as_f64!(f32, f64::from),
        NcType::Double => {
            file.read_variable_slice::<f64>(full_path, &sel)
                .map_err(|e| e.to_string())?
                .into_raw_vec_and_offset()
                .0
        }
        ref other => return Err(format!("non-numeric coordinate dtype {other:?}")),
    };
    let coding = var_coding(var, true, true);
    let is_f32 = var.dtype == NcType::Float;
    let is_int = !matches!(var.dtype, NcType::Float | NcType::Double);
    let scale = coding.scale.unwrap_or(1.0);
    let offset = coding.offset.unwrap_or(0.0);
    let filter_vals: Vec<f64> = raw_vals
        .iter()
        .map(|&v| {
            let masked = if is_int {
                let exact_i = float_to_exact_i128(v);
                exact_i.is_some_and(|iv| coding.fill_i128.contains(&iv))
                    || matches_any_float_fill(v, &coding.fill_f64, false)
            } else {
                matches_any_float_fill(v, &coding.fill_f64, is_f32)
            };
            if masked {
                f64::NAN
            } else if coding.has_scaling {
                v * scale + offset
            } else {
                v
            }
        })
        .collect();
    let emit_vals = if scale_emit && coding.has_scaling {
        filter_vals.clone()
    } else {
        raw_vals
    };
    Ok(CoordValues {
        filter_vals,
        emit_vals,
    })
}

fn dt_key(dt: &CfDateTime) -> (i32, u8, u8, u8, u8, u8, u32) {
    (
        dt.year,
        dt.month,
        dt.day,
        dt.hour,
        dt.minute,
        dt.second,
        dt.nanosecond,
    )
}

#[derive(Debug, Clone)]
enum AxisMatch {
    Contiguous(usize, usize),
    Indices(Vec<usize>),
}

impl AxisMatch {
    fn is_empty(&self) -> bool {
        match self {
            Self::Contiguous(s, e) => s >= e,
            Self::Indices(v) => v.is_empty(),
        }
    }

    fn bounds(&self) -> (usize, usize) {
        match self {
            Self::Contiguous(s, e) if s < e => (*s, *e),
            Self::Indices(v) if !v.is_empty() => (v[0], v[v.len() - 1] + 1),
            _ => (0, 0),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Contiguous(s, e) => e.saturating_sub(*s),
            Self::Indices(v) => v.len(),
        }
    }

    fn to_indices(&self) -> Vec<usize> {
        match self {
            Self::Contiguous(s, e) => (*s..*e).collect(),
            Self::Indices(v) => v.clone(),
        }
    }
}

fn collapse_sorted_indices(idxs: Vec<usize>) -> AxisMatch {
    if idxs.is_empty() {
        return AxisMatch::Contiguous(0, 0);
    }
    let is_contig = idxs.windows(2).all(|w| w[1] == w[0] + 1);
    if is_contig {
        AxisMatch::Contiguous(idxs[0], idxs[idxs.len() - 1] + 1)
    } else {
        AxisMatch::Indices(idxs)
    }
}

fn intersect_axis(cur: AxisMatch, next: AxisMatch) -> AxisMatch {
    if cur.is_empty() || next.is_empty() {
        return AxisMatch::Contiguous(0, 0);
    }
    match (cur, next) {
        (AxisMatch::Contiguous(s1, e1), AxisMatch::Contiguous(s2, e2)) => {
            let s = s1.max(s2);
            let e = e1.min(e2);
            if s < e {
                AxisMatch::Contiguous(s, e)
            } else {
                AxisMatch::Contiguous(0, 0)
            }
        }
        (a, b) => {
            let va = a.to_indices();
            let vb = b.to_indices();
            let mut out = Vec::new();
            let (mut i, mut j) = (0usize, 0usize);
            while i < va.len() && j < vb.len() {
                match va[i].cmp(&vb[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        out.push(va[i]);
                        i += 1;
                        j += 1;
                    }
                }
            }
            collapse_sorted_indices(out)
        }
    }
}

fn matching_numeric_axis(values: &[f64], lo: f64, hi: f64, wrap_lon: bool) -> AxisMatch {
    if values.is_empty() {
        return AxisMatch::Contiguous(0, 0);
    }
    if wrap_lon && lo > hi {
        let lo_n = lo.rem_euclid(360.0);
        let hi_n = hi.rem_euclid(360.0);
        let matched: Vec<usize> = values
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if !v.is_finite() {
                    return None;
                }
                let vn = v.rem_euclid(360.0);
                let ok = if lo_n > hi_n {
                    vn >= lo_n || vn <= hi_n
                } else {
                    vn >= lo_n && vn <= hi_n
                };
                ok.then_some(i)
            })
            .collect();
        return collapse_sorted_indices(matched);
    }
    let all_finite = values.iter().all(|v| v.is_finite());
    if all_finite {
        let asc = values.windows(2).all(|w| w[0] <= w[1]);
        let desc = !asc && values.windows(2).all(|w| w[0] >= w[1]);
        if asc {
            let start = values.partition_point(|&v| v < lo);
            let end = values.partition_point(|&v| v <= hi);
            return if start < end {
                AxisMatch::Contiguous(start, end)
            } else {
                AxisMatch::Contiguous(0, 0)
            };
        }
        if desc {
            let start = values.partition_point(|&v| v > hi);
            let end = values.partition_point(|&v| v >= lo);
            return if start < end {
                AxisMatch::Contiguous(start, end)
            } else {
                AxisMatch::Contiguous(0, 0)
            };
        }
    }
    let matched: Vec<usize> = values
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v.is_finite() && v >= lo && v <= hi).then_some(i))
        .collect();
    collapse_sorted_indices(matched)
}

fn resolve_time_axis(
    var: &NcVariable,
    values: &[f64],
    start_raw: &str,
    end_raw: &str,
) -> Result<AxisMatch, String> {
    if let (Ok(lo), Ok(hi)) = (start_raw.parse::<f64>(), end_raw.parse::<f64>()) {
        return Ok(matching_numeric_axis(values, lo, hi, false));
    }
    let units = var
        .attribute("units")
        .and_then(|a| a.value.as_string())
        .ok_or_else(|| format!("time variable '{}' missing 'units' attribute", var.name))?;
    let cal_str = var
        .attribute("calendar")
        .and_then(|a| a.value.as_string())
        .unwrap_or_else(|| "standard".to_string());
    let cal = CfCalendar::parse(&cal_str).map_err(|e| e.to_string())?;
    let tref = parse_time_units(&units, cal).map_err(|e| e.to_string())?;
    let lo_dt = parse_datetime_string(start_raw, cal).map_err(|e| e.to_string())?;
    let hi_dt = parse_datetime_string(end_raw, cal).map_err(|e| e.to_string())?;
    let lo_k = dt_key(&lo_dt);
    let hi_k = dt_key(&hi_dt);
    let mut matched = Vec::new();
    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        let decoded = decode_times_exact(&[val], &tref).map_err(|e| e.to_string())?;
        let k = dt_key(&decoded[0]);
        if k >= lo_k && k <= hi_k {
            matched.push(i);
        }
    }
    Ok(collapse_sorted_indices(matched))
}

fn classify_coord_role(var: &NcVariable) -> Option<&'static str> {
    let lower = var.name.to_ascii_lowercase();
    let axis = var
        .attribute("axis")
        .and_then(|a| a.value.as_string())
        .map(|s| s.trim().to_ascii_uppercase());
    let std_name = var
        .attribute("standard_name")
        .and_then(|a| a.value.as_string())
        .map(|s| s.trim().to_ascii_lowercase());
    let units = var
        .attribute("units")
        .and_then(|a| a.value.as_string())
        .map(|s| s.trim().to_ascii_lowercase());
    if axis.as_deref() == Some("T")
        || matches!(std_name.as_deref(), Some("time"))
        || units.as_deref().is_some_and(|u| u.contains(" since "))
        || lower == "time"
    {
        return Some("T");
    }
    if axis.as_deref() == Some("Y")
        || matches!(std_name.as_deref(), Some("latitude"))
        || matches!(lower.as_str(), "lat" | "latitude")
        || units
            .as_deref()
            .is_some_and(|u| u.starts_with("degrees_north"))
    {
        return Some("Y");
    }
    if axis.as_deref() == Some("X")
        || matches!(std_name.as_deref(), Some("longitude"))
        || matches!(lower.as_str(), "lon" | "longitude")
        || units
            .as_deref()
            .is_some_and(|u| u.starts_with("degrees_east"))
    {
        return Some("X");
    }
    None
}

/// Broadcast a 1-D coordinate slice across a flattened C-order slab of shape `slab_shape`.
fn broadcast_coord_f64(
    coord_vals: &[f64],
    slab_shape: &[usize],
    axis: usize,
) -> Result<OwnedArrowArray, String> {
    let total = slab_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "flattened slab row count overflows usize".to_string())?;
    let inner: usize = slab_shape[axis + 1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "inner stride overflows usize".to_string())?;
    let axis_len = slab_shape[axis];
    if coord_vals.len() != axis_len {
        return Err(format!(
            "coordinate length {} does not match slab axis length {axis_len}",
            coord_vals.len()
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| "coordinate broadcast allocation failed".to_string())?;
    for row in 0..total {
        let idx = (row / inner) % axis_len;
        out.push(coord_vals[idx]);
    }
    OwnedArrowArray::primitive(ArrowType::Float64, out, None, 0)
}

fn build_validity_from_opt(
    arrays: &[OwnedArrowArray],
    total: usize,
) -> Result<(Option<AlignedArrowBuffer>, usize), String> {
    let any_null = arrays.iter().any(|a| a.null_count > 0);
    if !any_null {
        return Ok((None, 0));
    }
    build_validity_bitmap(total, |pos| {
        let mut rem = pos;
        for a in arrays {
            if rem < a.length {
                return match a.buffers.first().and_then(|o| o.as_deref()) {
                    None => true,
                    Some(bm) => bm.get(rem / 8).is_some_and(|&b| (b >> (rem % 8)) & 1 == 1),
                };
            }
            rem -= a.length;
        }
        false
    })
}

fn concat_owned_arrays(arrays: &[OwnedArrowArray]) -> Result<OwnedArrowArray, String> {
    if arrays.is_empty() {
        return Err("cannot concatenate empty Arrow array slice".into());
    }
    if arrays.len() == 1 {
        return Ok(clone_owned_array(&arrays[0]));
    }
    let dtype = arrays[0].dtype.clone();
    let total: usize = arrays.iter().map(|a| a.length).sum();
    let (validity, null_count) = build_validity_from_opt(arrays, total)?;
    if matches!(dtype, ArrowType::Utf8 | ArrowType::Binary) {
        let off_bytes_len = total
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "Arrow offset buffer size overflow".to_string())?;
        let mut total_data_bytes = 0usize;
        for a in arrays {
            let Some(Some(off_bytes)) = a.buffers.get(1) else {
                return Err("variable-width Arrow array missing offsets".into());
            };
            let Some(Some(data_bytes)) = a.buffers.get(2) else {
                return Err("variable-width Arrow array missing data".into());
            };
            for i in 0..a.length {
                let s = i32::from_le_bytes(
                    off_bytes[i * 4..(i + 1) * 4]
                        .try_into()
                        .map_err(|_| "offset slice error")?,
                );
                let e = i32::from_le_bytes(
                    off_bytes[(i + 1) * 4..(i + 2) * 4]
                        .try_into()
                        .map_err(|_| "offset slice error")?,
                );
                let su = usize::try_from(s).map_err(|_| "negative offset")?;
                let eu = usize::try_from(e).map_err(|_| "negative offset")?;
                let slice_len = eu
                    .checked_sub(su)
                    .ok_or_else(|| "inverted variable-width Arrow offset".to_string())?;
                if eu > data_bytes.len() {
                    return Err("variable-width Arrow data offset out of bounds".into());
                }
                total_data_bytes = total_data_bytes
                    .checked_add(slice_len)
                    .ok_or_else(|| "concatenated Arrow data buffer size overflow".to_string())?;
            }
        }
        let out_offsets = AlignedArrowBuffer::try_init(off_bytes_len, |w| {
            w.write_bytes(&0i32.to_le_bytes())?;
            let mut running = 0i32;
            for a in arrays {
                let Some(Some(off_bytes)) = a.buffers.get(1) else {
                    return Err("variable-width Arrow array missing offsets".into());
                };
                for i in 0..a.length {
                    let s = i32::from_le_bytes(
                        off_bytes[i * 4..(i + 1) * 4]
                            .try_into()
                            .map_err(|_| "offset slice error")?,
                    );
                    let e = i32::from_le_bytes(
                        off_bytes[(i + 1) * 4..(i + 2) * 4]
                            .try_into()
                            .map_err(|_| "offset slice error")?,
                    );
                    running = running
                        .checked_add(e - s)
                        .ok_or_else(|| "Arrow UTF-8/Binary offset overflow".to_string())?;
                    w.write_bytes(&running.to_le_bytes())?;
                }
            }
            Ok(())
        })?;
        let out_data = AlignedArrowBuffer::try_init(total_data_bytes, |w| {
            for a in arrays {
                let Some(Some(off_bytes)) = a.buffers.get(1) else {
                    return Err("variable-width Arrow array missing offsets".into());
                };
                let Some(Some(data_bytes)) = a.buffers.get(2) else {
                    return Err("variable-width Arrow array missing data".into());
                };
                for i in 0..a.length {
                    let s = i32::from_le_bytes(
                        off_bytes[i * 4..(i + 1) * 4]
                            .try_into()
                            .map_err(|_| "offset slice error")?,
                    );
                    let e = i32::from_le_bytes(
                        off_bytes[(i + 1) * 4..(i + 2) * 4]
                            .try_into()
                            .map_err(|_| "offset slice error")?,
                    );
                    let su = usize::try_from(s).map_err(|_| "negative offset")?;
                    let eu = usize::try_from(e).map_err(|_| "negative offset")?;
                    w.write_bytes(&data_bytes[su..eu])?;
                }
            }
            Ok(())
        })?;
        return Ok(OwnedArrowArray::variable_width_buffers(
            dtype,
            total,
            out_offsets,
            out_data,
            validity,
            null_count,
        ));
    }
    let mut total_bytes = 0usize;
    for a in arrays {
        let Some(Some(val_bytes)) = a.buffers.get(1) else {
            return Err("primitive Arrow array missing values".into());
        };
        total_bytes = total_bytes
            .checked_add(val_bytes.len())
            .ok_or_else(|| "concatenated Arrow buffer byte size overflow".to_string())?;
    }
    let out_data = AlignedArrowBuffer::try_init(total_bytes, |w| {
        for a in arrays {
            let Some(Some(val_bytes)) = a.buffers.get(1) else {
                return Err("primitive Arrow array missing values".into());
            };
            w.write_bytes(val_bytes)?;
        }
        Ok(())
    })?;
    Ok(OwnedArrowArray::primitive_from_buffer(
        dtype, total, out_data, validity, null_count,
    ))
}

fn estimate_var_row_bytes(var: &NcVariable) -> usize {
    if var.dtype == NcType::Char && var.ndim() == 2 {
        return usize::try_from(var.dimensions[1].size).unwrap_or(16).max(1);
    }
    var.dtype.size().unwrap_or(16).max(1)
}

fn read_instance_subset_dict(
    file: &NcFile,
    full_path: &str,
    var: &NcVariable,
    coding: &VarCoding,
    unique_insts: &[usize],
    nan_as_null: bool,
) -> Result<OwnedArrowArray, String> {
    if unique_insts.is_empty() {
        let empty_sel = NcSliceInfo {
            selections: if var.ndim() == 2 {
                vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 0,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: var.dimensions[1].size,
                        step: 1,
                    },
                ]
            } else {
                vec![NcSliceInfoElem::Slice {
                    start: 0,
                    end: 0,
                    step: 1,
                }]
            },
        };
        return read_variable_arrow_slice(file, full_path, var, &empty_sel, coding, nan_as_null);
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut r_start = unique_insts[0];
    let mut r_end = r_start + 1;
    for &idx in &unique_insts[1..] {
        if idx == r_end {
            r_end += 1;
        } else {
            runs.push((r_start, r_end));
            r_start = idx;
            r_end = idx + 1;
        }
    }
    runs.push((r_start, r_end));
    let mut parts = Vec::with_capacity(runs.len());
    for (s, e) in runs {
        let mut sels = vec![NcSliceInfoElem::Slice {
            start: u64::try_from(s).map_err(|_| "instance slice start overflow")?,
            end: u64::try_from(e).map_err(|_| "instance slice end overflow")?,
            step: 1,
        }];
        if var.ndim() == 2 {
            sels.push(NcSliceInfoElem::Slice {
                start: 0,
                end: var.dimensions[1].size,
                step: 1,
            });
        }
        parts.push(read_variable_arrow_slice(
            file,
            full_path,
            var,
            &NcSliceInfo { selections: sels },
            coding,
            nan_as_null,
        )?);
    }
    concat_owned_arrays(&parts)
}

fn build_dict_column_for_instance(
    dict_values: OwnedArrowArray,
    local_instance_ids: Vec<u32>,
) -> Result<OwnedArrowArray, String> {
    let indices = OwnedArrowArray::primitive(ArrowType::UInt32, local_instance_ids, None, 0)?;
    Ok(OwnedArrowArray::dictionary(indices, dict_values))
}

fn clone_owned_array(src: &OwnedArrowArray) -> OwnedArrowArray {
    OwnedArrowArray {
        dtype: src.dtype.clone(),
        length: src.length,
        null_count: src.null_count,
        buffers: src.buffers.clone(),
        children: src.children.iter().map(clone_owned_array).collect(),
        dictionary: src
            .dictionary
            .as_deref()
            .map(|d| Box::new(clone_owned_array(d))),
    }
}

fn extract_crs_wkt(root: &NcGroup, var: &NcVariable, var_path: &str) -> Option<String> {
    let entries = extract_all_crs_in_tree(root, var, var_path);
    for entry in entries {
        if let Some(wkt) = entry.crs.wkt() {
            return Some(wkt.to_string());
        }
    }
    None
}

fn count_chunks_for_var_outer(
    file: &NcFile,
    full_path: &str,
    outer_dim_size: usize,
    outer_match: &AxisMatch,
    empty_slab: bool,
) -> (usize, usize, usize) {
    let (kept_start, kept_end) = if empty_slab {
        (0, 0)
    } else {
        outer_match.bounds()
    };
    let Ok(manifest) = file.variable_manifest(full_path) else {
        return (
            1,
            usize::from(kept_start >= kept_end),
            usize::from(kept_start < kept_end),
        );
    };
    let total = manifest.chunks.len();
    if total == 0 || outer_dim_size == 0 {
        return (total, total, 0);
    }
    let chunk_outer = manifest.chunk_shape.first().copied().unwrap_or(1).max(1);
    let mut read = 0usize;
    let mut skipped = 0usize;
    for c in &manifest.chunks {
        let start = usize::try_from(c.offsets.first().copied().unwrap_or(0)).unwrap_or(usize::MAX);
        let span = usize::try_from(chunk_outer).unwrap_or(usize::MAX);
        let end = start.saturating_add(span).min(outer_dim_size);
        let hits = if empty_slab {
            false
        } else {
            match outer_match {
                AxisMatch::Contiguous(ks, ke) => !(end <= *ks || start >= *ke),
                AxisMatch::Indices(idxs) => idxs.iter().any(|&idx| idx >= start && idx < end),
            }
        };
        if hits {
            read = read.saturating_add(1);
        } else {
            skipped = skipped.saturating_add(1);
        }
    }
    (total, skipped, read)
}

#[derive(Clone)]
struct StreamConfig {
    group_path: String,
    variables: Option<Vec<String>>,
    mode: String,
    row_group_rows: usize,
    max_mem_bytes: Option<usize>,
    filters: Vec<(String, f64, f64)>,
    bbox: Option<(f64, f64, f64, f64)>,
    time_range: Option<(String, String)>,
    mask_fill: bool,
    scale_values: bool,
    nan_as_null: bool,
    include_coords: bool,
    include_geometry: bool,
}

fn detect_geometry_var(
    file: &NcFile,
    group: &NcGroup,
    prefix: &str,
    requested: Option<&[String]>,
) -> Option<(NcVariable, CfGeometrySchema)> {
    let root = file.group("/").ok()?;
    for var in &group.variables {
        if let Some(req) = requested {
            if !req.iter().any(|r| r == &var.name) {
                continue;
            }
        }
        let full = qualify_var_path(prefix, &var.name);
        if let Ok(Some(schema)) = CfGeometrySchema::discover_for_variable(root, var, &full) {
            return Some((var.clone(), schema));
        }
    }
    None
}

/// Pure-Rust gridded N-D streaming producer emitting tidy columnar RecordBatches.
struct GridProducer {
    file: Arc<NcFile>,
    schema: ArrowField,
    coord_specs: Vec<(String, usize, Vec<f64>)>, // (full_path, axis, filtered_vals)
    var_specs: Vec<(String, NcVariable, VarCoding)>,
    slab_shape: Vec<usize>, // emitted shape after pruning/filtering all inner axes
    read_slab_shape: Vec<usize>, // bounding contiguous shape read for inner axes
    outer_match: AxisMatch,
    axis_ranges: Vec<(usize, usize)>,
    inner_gather: Option<Vec<u32>>,
    cursor: usize, // absolute outer index for Contiguous, position in Indices otherwise
    outer_step: usize,
    nan_as_null: bool,
    stats: Arc<Mutex<PushdownStats>>,
}

fn build_inner_gather(
    axis_matches: &[AxisMatch],
    axis_ranges: &[(usize, usize)],
) -> Result<Option<Vec<u32>>, String> {
    if axis_matches.len() <= 1
        || axis_matches[1..]
            .iter()
            .all(|m| matches!(m, AxisMatch::Contiguous(..)))
    {
        return Ok(None);
    }
    let rel_axes: Vec<Vec<usize>> = axis_matches[1..]
        .iter()
        .zip(axis_ranges[1..].iter())
        .map(|(m, &(base, _end))| m.to_indices().into_iter().map(|i| i - base).collect())
        .collect();
    let mut idxs: Vec<usize> = vec![0];
    for (ax_pos, rel) in rel_axes.iter().enumerate() {
        let dim_span = axis_ranges[ax_pos + 1]
            .1
            .saturating_sub(axis_ranges[ax_pos + 1].0);
        let next_cap = idxs
            .len()
            .checked_mul(rel.len())
            .ok_or_else(|| "inner gather index count overflows usize".to_string())?;
        let mut next = Vec::with_capacity(next_cap);
        for prefix in idxs {
            let scaled = prefix
                .checked_mul(dim_span)
                .ok_or_else(|| "inner gather offset overflows usize".to_string())?;
            for &r in rel {
                next.push(
                    scaled
                        .checked_add(r)
                        .ok_or_else(|| "inner gather index overflows usize".to_string())?,
                );
            }
        }
        idxs = next;
    }
    let out: Vec<u32> = idxs
        .into_iter()
        .map(|i| u32::try_from(i).map_err(|_| format!("inner gather index {i} overflows u32")))
        .collect::<Result<_, _>>()?;
    Ok(Some(out))
}

fn expand_gather_indices(
    base_inner: &[u32],
    outer_len: usize,
    read_inner: usize,
) -> Result<Vec<u32>, String> {
    let total = outer_len
        .checked_mul(base_inner.len())
        .ok_or_else(|| "gather index count overflows usize".to_string())?;
    let stride = u32::try_from(read_inner)
        .map_err(|_| format!("inner slab element count {read_inner} overflows u32"))?;
    let mut out = Vec::with_capacity(total);
    for o in 0..outer_len {
        let o_u32 = u32::try_from(o).map_err(|_| format!("outer batch index {o} overflows u32"))?;
        let off = o_u32
            .checked_mul(stride)
            .ok_or_else(|| "gather outer offset overflows u32".to_string())?;
        for &idx in base_inner {
            out.push(
                off.checked_add(idx)
                    .ok_or_else(|| "gather element index overflows u32".to_string())?,
            );
        }
    }
    Ok(out)
}

impl ArrowBatchProducer for GridProducer {
    fn schema(&self) -> ArrowField {
        self.schema.clone()
    }

    fn next_batch(&mut self) -> Result<Option<OwnedArrowArray>, String> {
        let (start, end, rel_s, rel_e) = match &self.outer_match {
            AxisMatch::Contiguous(os, oe) => {
                if self.cursor >= *oe {
                    return Ok(None);
                }
                let s = self.cursor;
                let e = (s + self.outer_step).min(*oe);
                self.cursor = e;
                (s, e, s - os, e - os)
            }
            AxisMatch::Indices(idxs) => {
                if self.cursor >= idxs.len() {
                    return Ok(None);
                }
                let rel_start = self.cursor;
                let max_rel = (rel_start + self.outer_step).min(idxs.len());
                let mut rel_end = rel_start + 1;
                while rel_end < max_rel && idxs[rel_end] == idxs[rel_end - 1] + 1 {
                    rel_end += 1;
                }
                self.cursor = rel_end;
                (idxs[rel_start], idxs[rel_end - 1] + 1, rel_start, rel_end)
            }
        };
        let outer_len = end - start;

        if self.slab_shape.is_empty() {
            let sel = NcSliceInfo {
                selections: Vec::new(),
            };
            let mut columns = Vec::with_capacity(self.var_specs.len());
            for (full_path, var, coding) in &self.var_specs {
                columns.push(read_variable_arrow_slice(
                    &self.file,
                    full_path,
                    var,
                    &sel,
                    coding,
                    self.nan_as_null,
                )?);
            }
            let batch = OwnedArrowArray::struct_batch(
                match &self.schema.dtype {
                    ArrowType::Struct(fields) => fields.clone(),
                    _ => Vec::new(),
                },
                columns,
            );
            if let Ok(mut st) = self.stats.lock() {
                st.read_windows = st.read_windows.saturating_add(1);
                st.rows_emitted = st.rows_emitted.saturating_add(batch.length);
            }
            return Ok(Some(batch));
        }

        let mut batch_shape = self.slab_shape.clone();
        batch_shape[0] = outer_len;
        let mut columns = Vec::with_capacity(self.coord_specs.len() + self.var_specs.len());

        for (_path, axis, filtered_vals) in &self.coord_specs {
            let slice = if *axis == 0 {
                &filtered_vals[rel_s..rel_e]
            } else {
                filtered_vals.as_slice()
            };
            columns.push(broadcast_coord_f64(slice, &batch_shape, *axis)?);
        }

        let mut sels = Vec::with_capacity(self.axis_ranges.len());
        sels.push(NcSliceInfoElem::Slice {
            start: u64::try_from(start).map_err(|_| "slice start overflows u64")?,
            end: u64::try_from(end).map_err(|_| "slice end overflows u64")?,
            step: 1,
        });
        for &(a_s, a_e) in &self.axis_ranges[1..] {
            sels.push(NcSliceInfoElem::Slice {
                start: u64::try_from(a_s).map_err(|_| "slice start overflows u64")?,
                end: u64::try_from(a_e).map_err(|_| "slice end overflows u64")?,
                step: 1,
            });
        }
        let sel = NcSliceInfo { selections: sels };
        let read_inner: usize = self.read_slab_shape[1..].iter().product();
        let gather_opt = self
            .inner_gather
            .as_deref()
            .map(|inner| expand_gather_indices(inner, outer_len, read_inner))
            .transpose()?;

        for (full_path, var, coding) in &self.var_specs {
            let col = read_variable_arrow_slice(
                &self.file,
                full_path,
                var,
                &sel,
                coding,
                self.nan_as_null,
            )?;
            if let Some(ref g_idxs) = gather_opt {
                columns.push(take_owned_array(&col, g_idxs)?);
            } else {
                columns.push(col);
            }
        }

        let batch = OwnedArrowArray::struct_batch(
            match &self.schema.dtype {
                ArrowType::Struct(fields) => fields.clone(),
                _ => Vec::new(),
            },
            columns,
        );
        if let Ok(mut st) = self.stats.lock() {
            st.read_windows = st.read_windows.saturating_add(1);
            st.rows_emitted = st.rows_emitted.saturating_add(batch.length);
        }
        Ok(Some(batch))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsgSampleLayout {
    Ragged1D,
    OrthogonalElement1D { element_len: usize },
    OrthogonalInstElem2D { element_len: usize },
    OrthogonalElemInst2D { element_len: usize },
}

struct DsgSampleVar {
    full_path: String,
    var: NcVariable,
    coding: VarCoding,
    layout: DsgSampleLayout,
}

/// Pure-Rust CF DSG streaming producer with lazy per-batch dictionary encoding.
struct DsgProducer {
    file: Arc<NcFile>,
    schema: ArrowField,
    instance_vars: Vec<(String, NcVariable, VarCoding, ArrowField)>,
    sample_vars: Vec<DsgSampleVar>,
    sample_rows: Vec<(usize, u32)>, // (sample_index, instance_id)
    cursor: usize,
    batch_rows: usize,
    nan_as_null: bool,
    stats: Arc<Mutex<PushdownStats>>,
}

fn slice_1d_or_char(var: &NcVariable, start: usize, end: usize) -> Result<NcSliceInfo, String> {
    let mut selections = vec![NcSliceInfoElem::Slice {
        start: u64::try_from(start).map_err(|_| "DSG slice start overflow")?,
        end: u64::try_from(end).map_err(|_| "DSG slice end overflow")?,
        step: 1,
    }];
    if var.ndim() == 2 && var.dtype == NcType::Char {
        selections.push(NcSliceInfoElem::Slice {
            start: 0,
            end: var.dimensions[1].size,
            step: 1,
        });
    }
    Ok(NcSliceInfo { selections })
}

fn slice_2d(
    r_start: usize,
    r_end: usize,
    c_start: usize,
    c_end: usize,
) -> Result<NcSliceInfo, String> {
    Ok(NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: u64::try_from(r_start).map_err(|_| "DSG 2-D row slice start overflow")?,
                end: u64::try_from(r_end).map_err(|_| "DSG 2-D row slice end overflow")?,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: u64::try_from(c_start).map_err(|_| "DSG 2-D col slice start overflow")?,
                end: u64::try_from(c_end).map_err(|_| "DSG 2-D col slice end overflow")?,
                step: 1,
            },
        ],
    })
}

fn read_dsg_sample_window(
    file: &NcFile,
    spec: &DsgSampleVar,
    first_s: usize,
    last_s: usize,
    nan_as_null: bool,
) -> Result<OwnedArrowArray, String> {
    match spec.layout {
        DsgSampleLayout::Ragged1D => {
            let end_s = last_s
                .checked_add(1)
                .ok_or_else(|| "DSG slice end overflow".to_string())?;
            let sel = slice_1d_or_char(&spec.var, first_s, end_s)?;
            read_variable_arrow_slice(
                file,
                &spec.full_path,
                &spec.var,
                &sel,
                &spec.coding,
                nan_as_null,
            )
        }
        DsgSampleLayout::OrthogonalElement1D { element_len } => {
            if element_len == 0 {
                return Err("DSG orthogonal element dimension has zero length".into());
            }
            let row_s = first_s / element_len;
            let col_s = first_s % element_len;
            let row_e = last_s / element_len;
            let col_e = last_s % element_len;
            if row_s == row_e {
                let sel = slice_1d_or_char(&spec.var, col_s, col_e + 1)?;
                return read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &sel,
                    &spec.coding,
                    nan_as_null,
                );
            }
            if row_e == row_s + 1 && col_e + 1 < col_s {
                let tail_sel = slice_1d_or_char(&spec.var, col_s, element_len)?;
                let head_sel = slice_1d_or_char(&spec.var, 0, col_e + 1)?;
                let tail = read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &tail_sel,
                    &spec.coding,
                    nan_as_null,
                )?;
                let head = read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &head_sel,
                    &spec.coding,
                    nan_as_null,
                )?;
                return concat_owned_arrays(&[tail, head]);
            }
            let full_sel = slice_1d_or_char(&spec.var, 0, element_len)?;
            let full_col = read_variable_arrow_slice(
                file,
                &spec.full_path,
                &spec.var,
                &full_sel,
                &spec.coding,
                nan_as_null,
            )?;
            let gather: Vec<u32> = (first_s..=last_s)
                .map(|s| {
                    u32::try_from(s % element_len)
                        .map_err(|_| "DSG element index overflows u32".to_string())
                })
                .collect::<Result<_, _>>()?;
            take_owned_array(&full_col, &gather)
        }
        DsgSampleLayout::OrthogonalInstElem2D { element_len } => {
            if element_len == 0 {
                return Err("DSG orthogonal element dimension has zero length".into());
            }
            let row_s = first_s / element_len;
            let col_s = first_s % element_len;
            let row_e = last_s / element_len;
            let col_e = last_s % element_len;
            if row_s == row_e {
                let sel = slice_2d(row_s, row_s + 1, col_s, col_e + 1)?;
                return read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &sel,
                    &spec.coding,
                    nan_as_null,
                );
            }
            let mut parts = Vec::with_capacity(3);
            let mid_start = if col_s > 0 {
                let sel = slice_2d(row_s, row_s + 1, col_s, element_len)?;
                parts.push(read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &sel,
                    &spec.coding,
                    nan_as_null,
                )?);
                row_s + 1
            } else {
                row_s
            };
            let (mid_end, has_tail) = if col_e + 1 < element_len {
                (row_e, true)
            } else {
                (row_e + 1, false)
            };
            if mid_start < mid_end {
                let sel = slice_2d(mid_start, mid_end, 0, element_len)?;
                parts.push(read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &sel,
                    &spec.coding,
                    nan_as_null,
                )?);
            }
            if has_tail {
                let sel = slice_2d(row_e, row_e + 1, 0, col_e + 1)?;
                parts.push(read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &sel,
                    &spec.coding,
                    nan_as_null,
                )?);
            }
            concat_owned_arrays(&parts)
        }
        DsgSampleLayout::OrthogonalElemInst2D { element_len } => {
            if element_len == 0 {
                return Err("DSG orthogonal element dimension has zero length".into());
            }
            let row_s = first_s / element_len;
            let col_s = first_s % element_len;
            let row_e = last_s / element_len;
            let col_e = last_s % element_len;
            if row_s == row_e {
                let sel = slice_2d(col_s, col_e + 1, row_s, row_s + 1)?;
                return read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &sel,
                    &spec.coding,
                    nan_as_null,
                );
            }
            if row_e == row_s + 1 && col_e + 1 < col_s {
                let tail_sel = slice_2d(col_s, element_len, row_s, row_s + 1)?;
                let head_sel = slice_2d(0, col_e + 1, row_e, row_e + 1)?;
                let tail = read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &tail_sel,
                    &spec.coding,
                    nan_as_null,
                )?;
                let head = read_variable_arrow_slice(
                    file,
                    &spec.full_path,
                    &spec.var,
                    &head_sel,
                    &spec.coding,
                    nan_as_null,
                )?;
                return concat_owned_arrays(&[tail, head]);
            }
            let n_rows = row_e - row_s + 1;
            let sel = slice_2d(0, element_len, row_s, row_e + 1)?;
            let slab = read_variable_arrow_slice(
                file,
                &spec.full_path,
                &spec.var,
                &sel,
                &spec.coding,
                nan_as_null,
            )?;
            let gather: Vec<u32> = (first_s..=last_s)
                .map(|s| {
                    let row_rel = (s / element_len) - row_s;
                    let col = s % element_len;
                    let idx = col
                        .checked_mul(n_rows)
                        .and_then(|v| v.checked_add(row_rel))
                        .ok_or_else(|| "DSG transposed slab index overflow".to_string())?;
                    u32::try_from(idx)
                        .map_err(|_| "DSG transposed slab index overflows u32".to_string())
                })
                .collect::<Result<_, _>>()?;
            take_owned_array(&slab, &gather)
        }
    }
}

fn next_contiguous_sample_window(
    sample_rows: &[(usize, u32)],
    start: usize,
    row_group_rows: usize,
) -> usize {
    let max_end = start.saturating_add(row_group_rows).min(sample_rows.len());
    // Break window on gaps or duplicate sample indices so child lengths always match.
    let mut end = start + 1;
    while end < max_end {
        if sample_rows[end].0 != sample_rows[end - 1].0.saturating_add(1) {
            break;
        }
        end += 1;
    }
    end
}

impl ArrowBatchProducer for DsgProducer {
    fn schema(&self) -> ArrowField {
        self.schema.clone()
    }

    fn next_batch(&mut self) -> Result<Option<OwnedArrowArray>, String> {
        if self.cursor >= self.sample_rows.len() {
            return Ok(None);
        }
        let start = self.cursor;
        let end = next_contiguous_sample_window(&self.sample_rows, start, self.batch_rows);
        self.cursor = end;
        let window = &self.sample_rows[start..end];
        let mut unique_insts: Vec<usize> = window.iter().map(|&(_, id)| id as usize).collect();
        unique_insts.sort_unstable();
        unique_insts.dedup();
        let inst_map: HashMap<u32, u32> = unique_insts
            .iter()
            .enumerate()
            .map(|(local, &orig)| {
                let orig_u32 = u32::try_from(orig)
                    .map_err(|_| format!("DSG instance id {orig} overflows u32"))?;
                let local_u32 = u32::try_from(local)
                    .map_err(|_| format!("DSG local dictionary index {local} overflows u32"))?;
                Ok((orig_u32, local_u32))
            })
            .collect::<Result<_, String>>()?;
        let local_inst_ids: Vec<u32> = window
            .iter()
            .map(|&(_, id)| {
                inst_map
                    .get(&id)
                    .copied()
                    .ok_or_else(|| format!("missing DSG dictionary entry for instance id {id}"))
            })
            .collect::<Result<_, String>>()?;
        let first_s = window[0].0;
        let last_s = window[window.len() - 1].0;

        let mut columns = Vec::with_capacity(self.instance_vars.len() + self.sample_vars.len());
        for (vp, var, coding, _field) in &self.instance_vars {
            let dict_arr = read_instance_subset_dict(
                &self.file,
                vp,
                var,
                coding,
                &unique_insts,
                self.nan_as_null,
            )?;
            columns.push(build_dict_column_for_instance(
                dict_arr,
                local_inst_ids.clone(),
            )?);
        }

        for spec in &self.sample_vars {
            columns.push(read_dsg_sample_window(
                &self.file,
                spec,
                first_s,
                last_s,
                self.nan_as_null,
            )?);
        }

        let batch = OwnedArrowArray::struct_batch(
            match &self.schema.dtype {
                ArrowType::Struct(fields) => fields.clone(),
                _ => Vec::new(),
            },
            columns,
        );
        if let Ok(mut st) = self.stats.lock() {
            st.read_windows = st.read_windows.saturating_add(1);
            st.rows_emitted = st.rows_emitted.saturating_add(batch.length);
        }
        Ok(Some(batch))
    }
}

fn take_owned_array(src: &OwnedArrowArray, indices: &[u32]) -> Result<OwnedArrowArray, String> {
    if matches!(src.dtype, ArrowType::Utf8 | ArrowType::Binary) {
        let Some(Some(off_bytes)) = src.buffers.get(1) else {
            return Err("variable-width Arrow column missing offsets buffer".into());
        };
        let Some(Some(data_bytes)) = src.buffers.get(2) else {
            return Err("variable-width Arrow column missing data buffer".into());
        };
        let mut items = Vec::with_capacity(indices.len());
        for &idx in indices {
            let i = usize::try_from(idx).map_err(|_| "take index overflow")?;
            let off_s_pos = i
                .checked_mul(4)
                .ok_or_else(|| "offset byte position overflow".to_string())?;
            let off_s_end = off_s_pos
                .checked_add(4)
                .ok_or_else(|| "offset byte position overflow".to_string())?;
            let off_e_end = off_s_end
                .checked_add(4)
                .ok_or_else(|| "offset byte position overflow".to_string())?;
            let s_slice = off_bytes
                .get(off_s_pos..off_s_end)
                .ok_or_else(|| "Arrow start offset out of bounds".to_string())?;
            let e_slice = off_bytes
                .get(off_s_end..off_e_end)
                .ok_or_else(|| "Arrow end offset out of bounds".to_string())?;
            let s_i32 = i32::from_le_bytes(s_slice.try_into().map_err(|_| "offset slice error")?);
            let e_i32 = i32::from_le_bytes(e_slice.try_into().map_err(|_| "offset slice error")?);
            let s_off = usize::try_from(s_i32)
                .map_err(|_| format!("negative Arrow start offset {s_i32}"))?;
            let e_off =
                usize::try_from(e_i32).map_err(|_| format!("negative Arrow end offset {e_i32}"))?;
            if s_off > e_off {
                return Err(format!("inverted Arrow offsets {s_off}..{e_off}"));
            }
            let elem = data_bytes
                .get(s_off..e_off)
                .ok_or_else(|| "Arrow data offset out of bounds".to_string())?;
            items.push(elem.to_vec());
        }
        if src.dtype == ArrowType::Utf8 {
            let strs: Vec<String> = items
                .into_iter()
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .collect();
            return OwnedArrowArray::utf8(&strs, None, 0);
        }
        return OwnedArrowArray::binary(&items, None, 0);
    }

    let width = match src.dtype {
        ArrowType::Int8 | ArrowType::UInt8 => 1,
        ArrowType::Int16 | ArrowType::UInt16 => 2,
        ArrowType::Int32 | ArrowType::UInt32 | ArrowType::Float32 => 4,
        ArrowType::Int64 | ArrowType::UInt64 | ArrowType::Float64 => 8,
        ref other => return Err(format!("unsupported dtype for gather: {other:?}")),
    };
    let Some(Some(val_bytes)) = src.buffers.get(1) else {
        return Err("primitive Arrow column missing values buffer".into());
    };
    let out_byte_len = indices
        .len()
        .checked_mul(width)
        .ok_or_else(|| "take output byte size overflow".to_string())?;
    let src_valid = src.buffers.first().and_then(|o| o.as_deref());
    let (validity, null_count) = if let Some(bm) = src_valid {
        for &idx in indices {
            let i = usize::try_from(idx).map_err(|_| "take index overflow")?;
            if bm.get(i / 8).is_none() {
                return Err(format!("Arrow validity bitmap index {i} out of bounds"));
            }
        }
        build_validity_bitmap(indices.len(), |pos| {
            let i = usize::try_from(indices[pos]).unwrap_or(0);
            bm.get(i / 8)
                .is_some_and(|&byte| (byte >> (i % 8)) & 1 == 1)
        })?
    } else {
        (None, 0)
    };
    let out_buf = AlignedArrowBuffer::try_init(out_byte_len, |w| {
        for &idx in indices {
            let i = usize::try_from(idx).map_err(|_| "take index overflow")?;
            let start = i
                .checked_mul(width)
                .ok_or_else(|| "take byte offset overflow".to_string())?;
            let end = start
                .checked_add(width)
                .ok_or_else(|| "take byte offset overflow".to_string())?;
            let slice = val_bytes
                .get(start..end)
                .ok_or_else(|| format!("take index {i} out of bounds for values buffer"))?;
            w.write_bytes(slice)?;
        }
        Ok(())
    })?;
    Ok(OwnedArrowArray::primitive_from_buffer(
        src.dtype.clone(),
        indices.len(),
        out_buf,
        validity,
        null_count,
    ))
}

/// Pure-Rust CF Simple Geometries streaming producer emitting bounded WKB batches.
struct GeometryProducer {
    file: Arc<NcFile>,
    geom_schema: CfGeometrySchema,
    attr_vars: Vec<(String, NcVariable, VarCoding)>,
    attr_row_bytes: usize,
    instance_count: usize,
    max_mem_bytes: Option<usize>,
    schema: ArrowField,
    cursor: usize,
    batch_rows: usize,
    nan_as_null: bool,
    stats: Arc<Mutex<PushdownStats>>,
}

impl ArrowBatchProducer for GeometryProducer {
    fn schema(&self) -> ArrowField {
        self.schema.clone()
    }

    fn next_batch(&mut self) -> Result<Option<OwnedArrowArray>, String> {
        if self.cursor >= self.instance_count {
            return Ok(None);
        }
        let start = self.cursor;
        let max_end = (start + self.batch_rows).min(self.instance_count);
        let mut wkb_batch = Vec::with_capacity(max_end - start);
        let mut est_bytes = 0usize;
        for i in start..max_end {
            let geom =
                read_geometry(&self.file, &self.geom_schema, i).map_err(|e| e.to_string())?;
            let wkb = geom.to_wkb().map_err(|e| e.to_string())?;
            est_bytes = est_bytes.saturating_add(wkb.len().saturating_add(self.attr_row_bytes));
            wkb_batch.push(wkb);
            if let Some(mem) = self.max_mem_bytes {
                if est_bytes >= mem {
                    break;
                }
            }
        }
        let end = start + wkb_batch.len();
        self.cursor = end;
        let mut columns = Vec::with_capacity(1 + self.attr_vars.len());
        columns.push(OwnedArrowArray::binary(&wkb_batch, None, 0)?);
        let sel = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: u64::try_from(start).map_err(|_| "geometry slice start overflow")?,
                end: u64::try_from(end).map_err(|_| "geometry slice end overflow")?,
                step: 1,
            }],
        };
        for (vp, var, coding) in &self.attr_vars {
            columns.push(read_variable_arrow_slice(
                &self.file,
                vp,
                var,
                &sel,
                coding,
                self.nan_as_null,
            )?);
        }
        let batch = OwnedArrowArray::struct_batch(
            match &self.schema.dtype {
                ArrowType::Struct(fields) => fields.clone(),
                _ => Vec::new(),
            },
            columns,
        );
        if let Ok(mut st) = self.stats.lock() {
            st.read_windows = st.read_windows.saturating_add(1);
            st.rows_emitted = st.rows_emitted.saturating_add(batch.length);
        }
        Ok(Some(batch))
    }
}

fn is_unsupported_arrow_dtype(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. }
    )
}

fn build_grid_producer(
    file: Arc<NcFile>,
    group: &NcGroup,
    prefix: &str,
    cfg: &StreamConfig,
    stats: Arc<Mutex<PushdownStats>>,
) -> Result<Box<dyn ArrowBatchProducer>, String> {
    let dim_names_set: HashSet<&str> = group.dimensions.iter().map(|d| d.name.as_str()).collect();
    let has_explicit_vars = cfg.variables.is_some();

    let mut data_vars: Vec<NcVariable> = Vec::new();
    if let Some(ref req) = cfg.variables {
        let mut seen: HashSet<&str> = HashSet::new();
        for name in req {
            if !seen.insert(name.as_str()) {
                continue;
            }
            let Some(v) = group.variables.iter().find(|v| v.name == *name) else {
                return Err(format!(
                    "variable '{name}' not found in group '{}'",
                    cfg.group_path
                ));
            };
            if is_unsupported_arrow_dtype(&v.dtype) {
                return Err(format!(
                    "variable '{}' has unsupported NetCDF dtype {:?} for Arrow export",
                    v.name, v.dtype
                ));
            }
            data_vars.push(v.clone());
        }
    } else {
        for v in &group.variables {
            let is_coord = v.ndim() == 1
                && dim_names_set.contains(v.name.as_str())
                && v.dimensions[0].name == v.name;
            if !is_coord && v.ndim() > 0 && !is_unsupported_arrow_dtype(&v.dtype) {
                data_vars.push(v.clone());
            }
        }
    }
    if data_vars.is_empty() {
        return Err("no compatible gridded variables found for Arrow export".into());
    }

    let primary_dims: Vec<String> = data_vars[0]
        .dimensions
        .iter()
        .map(|d| d.name.clone())
        .collect();
    let full_shape: Vec<usize> = data_vars[0]
        .dimensions
        .iter()
        .map(|d| usize::try_from(d.size).map_err(|_| "dimension size exceeds usize".to_string()))
        .collect::<Result<_, _>>()?;

    let mut aligned_vars = Vec::new();
    for v in data_vars {
        let vdims: Vec<String> = v.dimensions.iter().map(|d| d.name.clone()).collect();
        if vdims == primary_dims {
            aligned_vars.push(v);
        } else if has_explicit_vars {
            return Err(format!(
                "variable '{}' has dimensions {vdims:?}, incompatible with primary dimensions {primary_dims:?}",
                v.name
            ));
        }
    }

    let mut axis_matches: Vec<AxisMatch> = full_shape
        .iter()
        .map(|&len| AxisMatch::Contiguous(0, len))
        .collect();
    let mut coord_cache: HashMap<usize, (String, NcVariable, CoordValues)> = HashMap::new();
    for (ax_idx, dname) in primary_dims.iter().enumerate() {
        if let Some(cvar) = group
            .variables
            .iter()
            .find(|v| v.name == *dname && v.ndim() == 1)
        {
            let role = classify_coord_role(cvar);
            let has_filter = cfg.filters.iter().any(|(fdim, _, _)| fdim == dname)
                || (cfg.bbox.is_some() && matches!(role, Some("X") | Some("Y")))
                || (cfg.time_range.is_some() && role == Some("T"));
            if !is_numeric_nc_type(&cvar.dtype) && !has_filter {
                continue;
            }
            let cpath = qualify_var_path(prefix, &cvar.name);
            let coords = read_coord_values(&file, &cpath, cvar, cfg.scale_values)?;
            let mut cur = axis_matches[ax_idx].clone();
            for (fdim, flo, fhi) in &cfg.filters {
                if fdim == dname {
                    let m =
                        matching_numeric_axis(&coords.filter_vals, *flo, *fhi, role == Some("X"));
                    cur = intersect_axis(cur, m);
                }
            }
            if let Some((min_lon, min_lat, max_lon, max_lat)) = cfg.bbox {
                match role {
                    Some("X") => {
                        let m = matching_numeric_axis(&coords.filter_vals, min_lon, max_lon, true);
                        cur = intersect_axis(cur, m);
                    }
                    Some("Y") => {
                        let m = matching_numeric_axis(&coords.filter_vals, min_lat, max_lat, false);
                        cur = intersect_axis(cur, m);
                    }
                    _ => {}
                }
            }
            if let Some((ref t_start, ref t_end)) = cfg.time_range {
                if role == Some("T") {
                    let m = resolve_time_axis(cvar, &coords.filter_vals, t_start, t_end)?;
                    cur = intersect_axis(cur, m);
                }
            }
            axis_matches[ax_idx] = cur;
            coord_cache.insert(ax_idx, (cpath, cvar.clone(), coords));
        }
    }

    let axis_ranges: Vec<(usize, usize)> = axis_matches.iter().map(AxisMatch::bounds).collect();
    let slab_shape: Vec<usize> = axis_matches.iter().map(AxisMatch::len).collect();
    let read_slab_shape: Vec<usize> = axis_ranges
        .iter()
        .map(|&(s, e)| e.saturating_sub(s))
        .collect();
    let is_scalar = full_shape.is_empty();
    let outer_match = if is_scalar {
        AxisMatch::Contiguous(0, 1)
    } else {
        axis_matches[0].clone()
    };
    let outer_total = if is_scalar { 1 } else { full_shape[0] };
    let row_bytes_est: usize = aligned_vars
        .iter()
        .map(|v| v.dtype.size().unwrap_or(8))
        .sum::<usize>()
        .saturating_add(primary_dims.len().saturating_mul(8))
        .max(1);
    let inner_elems: usize = if is_scalar {
        1
    } else {
        read_slab_shape[1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .unwrap_or(1)
            .max(1)
    };
    let max_rows = if let Some(mem) = cfg.max_mem_bytes {
        (mem / row_bytes_est)
            .max(inner_elems)
            .min(cfg.row_group_rows)
    } else {
        cfg.row_group_rows
    };
    let outer_step = if is_scalar {
        1
    } else {
        (max_rows / inner_elems).max(1)
    };
    let total_windows = outer_total.div_ceil(outer_step);
    let empty = !is_scalar && (slab_shape.contains(&0) || outer_match.is_empty());
    let read_windows_est = if empty {
        0
    } else {
        match &outer_match {
            AxisMatch::Contiguous(s, e) => e.saturating_sub(*s).div_ceil(outer_step),
            AxisMatch::Indices(idxs) => {
                let mut wins = 0usize;
                let mut c = 0usize;
                while c < idxs.len() {
                    let max_e = (c + outer_step).min(idxs.len());
                    let mut e = c + 1;
                    while e < max_e && idxs[e] == idxs[e - 1] + 1 {
                        e += 1;
                    }
                    wins += 1;
                    c = e;
                }
                wins
            }
        }
    };

    let (mut total_chunks, mut skipped_chunks, mut read_chunks) = (0usize, 0usize, 0usize);
    let mut var_specs = Vec::with_capacity(aligned_vars.len());
    let mut fields = Vec::new();
    let mut coord_specs = Vec::new();

    if cfg.include_coords {
        for (ax_idx, dname) in primary_dims.iter().enumerate() {
            if let Some((cpath, cvar, coords)) = coord_cache.remove(&ax_idx) {
                let mut f = ArrowField {
                    name: dname.clone(),
                    dtype: ArrowType::Float64,
                    nullable: false,
                    metadata: cf_field_metadata(&cvar),
                };
                if f.metadata.is_empty() {
                    f.metadata.push(("cf:coord".into(), "true".into()));
                }
                fields.push(f);
                let filtered = match &axis_matches[ax_idx] {
                    AxisMatch::Contiguous(s, e) => coords.emit_vals[*s..*e].to_vec(),
                    AxisMatch::Indices(idxs) => idxs.iter().map(|&i| coords.emit_vals[i]).collect(),
                };
                coord_specs.push((cpath, ax_idx, filtered));
            }
        }
    }

    for v in aligned_vars {
        let full_path = qualify_var_path(prefix, &v.name);
        let coding = var_coding(&v, cfg.mask_fill, cfg.scale_values);
        let (tc, sc, rc) =
            count_chunks_for_var_outer(&file, &full_path, outer_total, &outer_match, empty);
        total_chunks = total_chunks.saturating_add(tc);
        skipped_chunks = skipped_chunks.saturating_add(sc);
        read_chunks = read_chunks.saturating_add(rc);
        fields.push(build_var_field(&v, &coding)?);
        var_specs.push((full_path, v, coding));
    }

    let mut schema_meta = vec![("netcdfrust:mode".to_string(), "grid".to_string())];
    if let Ok(root) = file.group("/") {
        if let Some(wkt) = var_specs
            .first()
            .and_then(|(fp, v, _)| extract_crs_wkt(root, v, fp))
        {
            schema_meta.push(("geo:crs_wkt".to_string(), wkt.clone()));
            if let Ok(mut st) = stats.lock() {
                st.crs_wkt = Some(wkt);
            }
        }
    }

    if let Ok(mut st) = stats.lock() {
        st.mode = "grid";
        st.total_windows = total_windows;
        st.skipped_windows = total_windows.saturating_sub(read_windows_est);
        st.total_chunks = total_chunks;
        st.skipped_chunks = skipped_chunks;
        st.read_chunks = read_chunks;
    }

    let inner_gather = if empty {
        None
    } else {
        build_inner_gather(&axis_matches, &axis_ranges)?
    };
    let cursor = match &outer_match {
        AxisMatch::Contiguous(s, _e) if !empty => *s,
        _ => 0,
    };
    let norm_outer = if empty {
        AxisMatch::Contiguous(0, 0)
    } else {
        outer_match
    };
    Ok(Box::new(GridProducer {
        file,
        schema: ArrowField {
            name: String::new(),
            dtype: ArrowType::Struct(fields),
            nullable: false,
            metadata: schema_meta,
        },
        coord_specs,
        var_specs,
        slab_shape,
        read_slab_shape,
        outer_match: norm_outer,
        axis_ranges,
        inner_gather,
        cursor,
        outer_step,
        nan_as_null: cfg.nan_as_null,
        stats,
    }))
}

fn build_dsg_producer(
    file: Arc<NcFile>,
    group: &NcGroup,
    prefix: &str,
    layout: &DsgLayout,
    cfg: &StreamConfig,
    stats: Arc<Mutex<PushdownStats>>,
) -> Result<Box<dyn ArrowBatchProducer>, String> {
    let (instance_dim, instance_len, sample_dim, orthogonal_element_len) = match &layout.storage {
        DsgStorageLayout::ContiguousRagged {
            instance_dim,
            instance_len,
            sample_dim,
            ..
        }
        | DsgStorageLayout::IndexedRagged {
            instance_dim,
            instance_len,
            sample_dim,
            ..
        } => (
            instance_dim.clone(),
            *instance_len,
            sample_dim.clone(),
            None,
        ),
        DsgStorageLayout::Orthogonal {
            instance_dim,
            instance_len,
            element_dim,
            element_len,
        } => {
            let _total_samples = instance_len
                .checked_mul(*element_len)
                .ok_or_else(|| "DSG orthogonal sample count overflows usize".to_string())?;
            (
                instance_dim.clone(),
                *instance_len,
                element_dim.clone(),
                Some(*element_len),
            )
        }
        DsgStorageLayout::TwoLevel { .. } => {
            return Err("two-level DSG streaming export is not yet supported".into());
        }
    };

    let inst_slices = file
        .dsg_instance_indices(layout)
        .map_err(|e| e.to_string())?;
    let mut allowed_instances = vec![true; instance_len];
    if let Some((min_lon, min_lat, max_lon, max_lat)) = cfg.bbox {
        for v in &group.variables {
            if v.ndim() == 1 && v.dimensions[0].name == instance_dim {
                let role = classify_coord_role(v);
                if matches!(role, Some("X") | Some("Y")) {
                    let vp = qualify_var_path(prefix, &v.name);
                    let coords = read_coord_values(&file, &vp, v, true)?;
                    for (i, &val) in coords.filter_vals.iter().enumerate().take(instance_len) {
                        let ok = if role == Some("X") {
                            if min_lon > max_lon {
                                let lo_n = min_lon.rem_euclid(360.0);
                                let hi_n = max_lon.rem_euclid(360.0);
                                let vn = val.rem_euclid(360.0);
                                val.is_finite()
                                    && if lo_n > hi_n {
                                        vn >= lo_n || vn <= hi_n
                                    } else {
                                        vn >= lo_n && vn <= hi_n
                                    }
                            } else {
                                val.is_finite() && val >= min_lon && val <= max_lon
                            }
                        } else {
                            val.is_finite() && val >= min_lat && val <= max_lat
                        };
                        if !ok {
                            allowed_instances[i] = false;
                        }
                    }
                }
            }
        }
    }

    let mut sample_rows: Vec<(usize, u32)> = Vec::new();
    let mut skipped_instances = 0usize;
    for (inst_idx, idx_spec) in inst_slices {
        if inst_idx >= instance_len {
            continue;
        }
        if !allowed_instances[inst_idx] {
            skipped_instances = skipped_instances.saturating_add(1);
            continue;
        }
        let id_u32 = u32::try_from(inst_idx).map_err(|_| "instance id exceeds u32")?;
        match idx_spec {
            DsgInstanceIndex::Contiguous(r) => {
                for s in r {
                    sample_rows.push((s, id_u32));
                }
            }
            DsgInstanceIndex::Indexed(idxs) => {
                for s in idxs {
                    sample_rows.push((s, id_u32));
                }
            }
        }
    }
    sample_rows.sort_by_key(|&(s, _)| s);

    let mut fields = Vec::new();
    let mut instance_vars = Vec::new();
    let mut sample_vars = Vec::new();
    let req_set: Option<HashSet<&str>> = cfg
        .variables
        .as_ref()
        .map(|vs| vs.iter().map(String::as_str).collect());

    for v in &group.variables {
        let is_inst = v.ndim() >= 1
            && v.dimensions[0].name == instance_dim
            && (v.ndim() == 1 || (v.ndim() == 2 && v.dtype == NcType::Char));
        if is_inst {
            if matches!(v.attribute("sample_dimension").map(|_| ()), Some(())) {
                continue;
            }
            if matches!(
                v.dtype,
                NcType::Enum { .. }
                    | NcType::Compound { .. }
                    | NcType::Opaque { .. }
                    | NcType::Array { .. }
                    | NcType::VLen { .. }
            ) {
                continue;
            }
            let vp = qualify_var_path(prefix, &v.name);
            let coding = var_coding(v, cfg.mask_fill, cfg.scale_values);
            let value_type = arrow_type_for_var(v, &coding)?;
            let f = ArrowField {
                name: v.name.clone(),
                dtype: ArrowType::Dictionary {
                    index_type: Box::new(ArrowType::UInt32),
                    value_type: Box::new(value_type),
                },
                nullable: true,
                metadata: cf_field_metadata(v),
            };
            fields.push(f.clone());
            instance_vars.push((vp, v.clone(), coding, f));
            continue;
        }
        let sample_layout = if let Some(element_len) = orthogonal_element_len {
            if v.attribute("instance_dimension").is_some() {
                None
            } else if (v.ndim() == 1 && v.dimensions[0].name == sample_dim)
                || (v.ndim() == 2
                    && v.dtype == NcType::Char
                    && v.dimensions[0].name == sample_dim
                    && v.dimensions[1].name != instance_dim)
            {
                Some(DsgSampleLayout::OrthogonalElement1D { element_len })
            } else if v.ndim() == 2
                && v.dimensions[0].name == instance_dim
                && v.dimensions[1].name == sample_dim
                && v.dtype != NcType::Char
            {
                Some(DsgSampleLayout::OrthogonalInstElem2D { element_len })
            } else if v.ndim() == 2
                && v.dimensions[0].name == sample_dim
                && v.dimensions[1].name == instance_dim
                && v.dtype != NcType::Char
            {
                Some(DsgSampleLayout::OrthogonalElemInst2D { element_len })
            } else {
                None
            }
        } else if v.ndim() == 1
            && v.dimensions[0].name == sample_dim
            && v.attribute("instance_dimension").is_none()
        {
            Some(DsgSampleLayout::Ragged1D)
        } else {
            None
        };
        if let Some(sample_layout) = sample_layout {
            if let Some(ref req) = req_set {
                if !req.contains(v.name.as_str()) {
                    continue;
                }
            }
            let vp = qualify_var_path(prefix, &v.name);
            let coding = var_coding(v, cfg.mask_fill, cfg.scale_values);
            fields.push(build_var_field(v, &coding)?);
            sample_vars.push(DsgSampleVar {
                full_path: vp,
                var: v.clone(),
                coding,
                layout: sample_layout,
            });
        }
    }

    if let Some(ref req) = req_set {
        let known_sample: HashSet<&str> = sample_vars
            .iter()
            .map(|spec| spec.var.name.as_str())
            .collect();
        let known_inst: HashSet<&str> = instance_vars
            .iter()
            .map(|(_, _, _, f)| f.name.as_str())
            .collect();
        let mut missing: Vec<&str> = req
            .iter()
            .copied()
            .filter(|name| !known_sample.contains(name) && !known_inst.contains(name))
            .collect();
        if !missing.is_empty() {
            missing.sort_unstable();
            return Err(format!("requested DSG variable(s) not found: {missing:?}"));
        }
    }

    let row_bytes_est: usize = instance_vars
        .iter()
        .map(|(_, v, _, _)| estimate_var_row_bytes(v).saturating_add(4))
        .sum::<usize>()
        .saturating_add(
            sample_vars
                .iter()
                .map(|spec| estimate_var_row_bytes(&spec.var))
                .sum::<usize>(),
        )
        .max(1);
    let batch_rows = if let Some(mem) = cfg.max_mem_bytes {
        (mem / row_bytes_est).max(1).min(cfg.row_group_rows)
    } else {
        cfg.row_group_rows
    };

    let feat_label = match layout.feature_type {
        DsgFeatureType::Point => "point",
        DsgFeatureType::TimeSeries => "timeSeries",
        DsgFeatureType::Profile => "profile",
        DsgFeatureType::Trajectory => "trajectory",
        DsgFeatureType::TimeSeriesProfile => "timeSeriesProfile",
        DsgFeatureType::TrajectoryProfile => "trajectoryProfile",
    };
    let schema_meta = vec![
        ("netcdfrust:mode".to_string(), "dsg".to_string()),
        ("cf:featureType".to_string(), feat_label.to_string()),
    ];
    let total_windows = sample_rows
        .len()
        .div_ceil(batch_rows)
        .max(usize::from(skipped_instances > 0));
    if let Ok(mut st) = stats.lock() {
        st.mode = "dsg";
        st.total_windows = total_windows;
        st.skipped_windows = skipped_instances;
        st.total_chunks = instance_len;
        st.skipped_chunks = skipped_instances;
        st.read_chunks = instance_len.saturating_sub(skipped_instances);
    }
    Ok(Box::new(DsgProducer {
        file,
        schema: ArrowField {
            name: String::new(),
            dtype: ArrowType::Struct(fields),
            nullable: false,
            metadata: schema_meta,
        },
        instance_vars,
        sample_vars,
        sample_rows,
        cursor: 0,
        batch_rows,
        nan_as_null: cfg.nan_as_null,
        stats,
    }))
}

fn build_geometry_producer(
    file: Arc<NcFile>,
    group: &NcGroup,
    prefix: &str,
    data_var: &NcVariable,
    geom_schema: &CfGeometrySchema,
    cfg: &StreamConfig,
    stats: Arc<Mutex<PushdownStats>>,
) -> Result<Box<dyn ArrowBatchProducer>, String> {
    let inst_dim = data_var.dimensions.first().map(|d| d.name.as_str());
    let inst_count_u64 = data_var.dimensions.first().map(|d| d.size).unwrap_or(0);
    let instance_count =
        usize::try_from(inst_count_u64).map_err(|_| "geometry instance count exceeds usize")?;
    let gtype_name = format!("{:?}", geom_schema.geometry_type);
    let root = file.group("/").map_err(|e| e.to_string())?;
    let full_var_path = qualify_var_path(prefix, &data_var.name);
    let crs_wkt = extract_crs_wkt(root, data_var, &full_var_path);

    let mut fields = vec![ArrowField {
        name: "geometry".to_string(),
        dtype: ArrowType::Binary,
        nullable: false,
        metadata: vec![("geo:encoding".to_string(), "WKB".to_string())],
    }];
    let mut attr_vars = Vec::new();
    for v in &group.variables {
        if v.name == geom_schema.container_name {
            continue;
        }
        if inst_dim.is_some()
            && v.dimensions.first().map(|d| d.name.as_str()) == inst_dim
            && v.ndim() == 1
            && v.dimensions[0].size == inst_count_u64
        {
            let vp = qualify_var_path(prefix, &v.name);
            let coding = var_coding(v, cfg.mask_fill, cfg.scale_values);
            fields.push(build_var_field(v, &coding)?);
            attr_vars.push((vp, v.clone(), coding));
        }
    }

    let attr_row_bytes: usize = attr_vars
        .iter()
        .map(|(_, v, _)| estimate_var_row_bytes(v))
        .sum();
    let est_geom_row_bytes = attr_row_bytes.saturating_add(64).max(1);
    let batch_rows = if let Some(mem) = cfg.max_mem_bytes {
        (mem / est_geom_row_bytes).max(1).min(cfg.row_group_rows)
    } else {
        cfg.row_group_rows
    };

    let mut schema_meta = vec![
        ("netcdfrust:mode".to_string(), "geometry".to_string()),
        ("geo:geometry_type".to_string(), gtype_name.clone()),
    ];
    if let Some(ref wkt) = crs_wkt {
        schema_meta.push(("geo:crs_wkt".to_string(), wkt.clone()));
    }
    if let Ok(mut st) = stats.lock() {
        st.mode = "geometry";
        st.total_windows = instance_count.div_ceil(batch_rows);
        st.geometry_type = Some(gtype_name);
        st.crs_wkt = crs_wkt;
    }
    Ok(Box::new(GeometryProducer {
        file,
        geom_schema: geom_schema.clone(),
        attr_vars,
        attr_row_bytes,
        instance_count,
        max_mem_bytes: cfg.max_mem_bytes,
        schema: ArrowField {
            name: String::new(),
            dtype: ArrowType::Struct(fields),
            nullable: false,
            metadata: schema_meta,
        },
        cursor: 0,
        batch_rows,
        nan_as_null: cfg.nan_as_null,
        stats,
    }))
}

struct LazyProducerHandle {
    producer: Mutex<Option<Box<dyn ArrowBatchProducer>>>,
    schema: ArrowField,
    stats: Arc<Mutex<PushdownStats>>,
}

/// Python object implementing the Arrow C Stream Interface (`__arrow_c_stream__`).
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct ArrowTableStream {
    inner: LazyProducerHandle,
}

#[pymethods]
impl ArrowTableStream {
    #[getter]
    fn num_columns(&self) -> usize {
        match &self.inner.schema.dtype {
            ArrowType::Struct(fields) => fields.len(),
            _ => 1,
        }
    }

    #[getter]
    fn column_names(&self) -> Vec<String> {
        match &self.inner.schema.dtype {
            ArrowType::Struct(fields) => fields.iter().map(|f| f.name.clone()).collect(),
            _ => vec![self.inner.schema.name.clone()],
        }
    }

    #[getter]
    fn schema_metadata<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.schema.metadata {
            d.set_item(k, v)?;
        }
        Ok(d.unbind())
    }

    fn pushdown_stats<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let st = self
            .inner
            .stats
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let d = PyDict::new(py);
        d.set_item("mode", st.mode)?;
        d.set_item("total_windows", st.total_windows)?;
        d.set_item("skipped_windows", st.skipped_windows)?;
        d.set_item("read_windows", st.read_windows)?;
        d.set_item("total_chunks", st.total_chunks)?;
        d.set_item("skipped_chunks", st.skipped_chunks)?;
        d.set_item("read_chunks", st.read_chunks)?;
        d.set_item("rows_emitted", st.rows_emitted)?;
        d.set_item("geometry_type", st.geometry_type)?;
        d.set_item("crs_wkt", st.crs_wkt)?;
        Ok(d.unbind())
    }

    fn close(&self) {
        let mut guard = self
            .inner
            .producer
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        wrap_schema_capsule(py, &self.inner.schema)
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = requested_schema;
        let producer = self
            .inner
            .producer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Arrow stream already consumed or closed"))?;
        wrap_stream_capsule(py, producer)
    }
}

/// Export a single NetCDF variable (or hyperslab) as an `ArrowArrayHolder`.
pub(crate) fn variable_to_arrow_holder(
    file: &NcFile,
    full_path: &str,
    sel: Option<NcSliceInfo>,
    mask_fill: bool,
    scale_values: bool,
    nan_as_null: bool,
) -> PyResult<ArrowArrayHolder> {
    let var = file.variable(full_path).map_err(nc_err_to_py)?;
    let coding = var_coding(var, mask_fill, scale_values);
    let field = build_var_field(var, &coding).map_err(PyValueError::new_err)?;
    let eff_sel = sel.unwrap_or_else(|| full_slice(&var.shape()));
    let owned = read_variable_arrow_slice(file, full_path, var, &eff_sel, &coding, nan_as_null)
        .map_err(PyValueError::new_err)?;
    Ok(ArrowArrayHolder::new(field, owned))
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors public Python streaming tabular export options"
)]
#[pyfunction]
#[pyo3(signature = (
    path,
    *,
    variables=None,
    group_path=None,
    mode="auto",
    row_group_rows=65536,
    max_mem_bytes=None,
    filters=None,
    bbox=None,
    time_range=None,
    mask_fill=true,
    scale_values=true,
    nan_as_null=false,
    include_coords=true,
    include_geometry=true,
))]
fn open_arrow_stream(
    py: Python<'_>,
    path: String,
    variables: Option<Vec<String>>,
    group_path: Option<String>,
    mode: &str,
    row_group_rows: usize,
    max_mem_bytes: Option<usize>,
    filters: Option<Vec<(String, f64, f64)>>,
    bbox: Option<(f64, f64, f64, f64)>,
    time_range: Option<(String, String)>,
    mask_fill: bool,
    scale_values: bool,
    nan_as_null: bool,
    include_coords: bool,
    include_geometry: bool,
) -> PyResult<ArrowTableStream> {
    if row_group_rows == 0 {
        return Err(PyValueError::new_err("row_group_rows must be >= 1"));
    }
    if !matches!(mode, "auto" | "grid" | "dsg" | "geometry") {
        return Err(PyValueError::new_err(format!(
            "unsupported mode {mode:?}; expected 'auto', 'grid', 'dsg', or 'geometry'"
        )));
    }
    let grp_norm = group_path.unwrap_or_else(|| "/".to_string());
    let prefix = grp_norm.trim_matches('/').to_string();
    let cfg = StreamConfig {
        group_path: if prefix.is_empty() {
            "/".to_string()
        } else {
            format!("/{prefix}")
        },
        variables,
        mode: mode.to_string(),
        row_group_rows: row_group_rows
            .max(1)
            .min(DEFAULT_ROW_GROUP_ROWS.max(row_group_rows)),
        max_mem_bytes,
        filters: filters.unwrap_or_default(),
        bbox,
        time_range,
        mask_fill,
        scale_values,
        nan_as_null,
        include_coords,
        include_geometry,
    };

    let stats = Arc::new(Mutex::new(PushdownStats::default()));
    let stats_clone = Arc::clone(&stats);
    let producer: Box<dyn ArrowBatchProducer> = detach_scoped(
        py,
        None,
        move || -> PyResult<Box<dyn ArrowBatchProducer>> {
            let file = Arc::new(NcFile::open(&path).map_err(nc_err_to_py)?);
            let group = file.group(&cfg.group_path).map_err(nc_err_to_py)?.clone();
            let chosen = cfg.mode.as_str();
            if chosen == "geometry" || (chosen == "auto" && cfg.include_geometry) {
                if let Some((var, geom_schema)) =
                    detect_geometry_var(&file, &group, &prefix, cfg.variables.as_deref())
                {
                    return build_geometry_producer(
                        file,
                        &group,
                        &prefix,
                        &var,
                        &geom_schema,
                        &cfg,
                        stats_clone,
                    )
                    .map_err(PyValueError::new_err);
                } else if chosen == "geometry" {
                    return Err(PyValueError::new_err(
                        "no CF simple geometry variable found in group",
                    ));
                }
            }
            if chosen == "dsg" || chosen == "auto" {
                if let Ok(Some(layout)) = file.dsg_layout(&cfg.group_path) {
                    return build_dsg_producer(file, &group, &prefix, &layout, &cfg, stats_clone)
                        .map_err(PyValueError::new_err);
                } else if chosen == "dsg" {
                    return Err(PyValueError::new_err(
                        "group does not contain a valid CF DSG featureType layout",
                    ));
                }
            }
            build_grid_producer(file, &group, &prefix, &cfg, stats_clone)
                .map_err(PyValueError::new_err)
        },
    )?;

    let schema = producer.schema();
    Ok(ArrowTableStream {
        inner: LazyProducerHandle {
            producer: Mutex::new(Some(producer)),
            schema,
            stats,
        },
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArrowTableStream>()?;
    m.add_function(wrap_pyfunction!(open_arrow_stream, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsg_sample_window_splits_on_duplicates_and_gaps() {
        let rows = vec![(0, 0), (0, 1), (1, 0), (3, 1), (4, 1)];
        let mut windows = Vec::new();
        let mut cursor = 0;
        while cursor < rows.len() {
            let end = next_contiguous_sample_window(&rows, cursor, 8);
            let win = &rows[cursor..end];
            assert_eq!(win[win.len() - 1].0 - win[0].0 + 1, win.len());
            windows.push((cursor, end));
            cursor = end;
        }
        assert_eq!(windows, vec![(0, 1), (1, 3), (3, 5)]);
    }

    #[test]
    fn take_owned_array_rejects_negative_and_oob_offsets() {
        let neg_off = OwnedArrowArray {
            dtype: ArrowType::Utf8,
            length: 1,
            null_count: 0,
            buffers: vec![
                None,
                Some(AlignedArrowBuffer::from_typed_vec(vec![-1i32, 1i32]).unwrap()),
                Some(AlignedArrowBuffer::from_slice(b"a").unwrap()),
            ],
            children: Vec::new(),
            dictionary: None,
        };
        assert!(take_owned_array(&neg_off, &[0]).is_err());
        assert!(take_owned_array(&neg_off, &[5]).is_err());
    }

    fn assert_exported_aligned<T>(owned: OwnedArrowArray, buffer_indices: &[usize]) {
        let mut arr = crate::arrow_ffi::build_arrow_array(owned).expect("build_arrow_array");
        for &idx in buffer_indices {
            // SAFETY: `arr.buffers` points to `arr.n_buffers` entries owned by `arr`.
            let ptr = unsafe { *arr.buffers.add(idx) };
            assert!(!ptr.is_null(), "buffer {idx} must be non-null");
            assert_eq!(
                (ptr as usize) % std::mem::align_of::<T>(),
                0,
                "buffer {idx} pointer {ptr:p} misaligned for {}",
                std::any::type_name::<T>()
            );
            assert_eq!(
                (ptr as usize) % 64,
                0,
                "buffer {idx} pointer {ptr:p} not 64-byte aligned"
            );
        }
        // SAFETY: `arr` was constructed by `build_arrow_array` and is released once.
        unsafe { crate::arrow_ffi::release_arrow_array(&mut arr) };
    }

    #[test]
    fn concat_and_take_preserve_64_byte_alignment_for_empty_and_non_empty() {
        let e0 =
            OwnedArrowArray::primitive(ArrowType::Float64, Vec::<f64>::new(), None, 0).unwrap();
        let e1 =
            OwnedArrowArray::primitive(ArrowType::Float64, Vec::<f64>::new(), None, 0).unwrap();
        let cat_empty = concat_owned_arrays(&[e0, e1]).unwrap();
        assert_eq!(cat_empty.length, 0);
        assert_exported_aligned::<f64>(cat_empty, &[1]);

        let p0 = OwnedArrowArray::primitive(ArrowType::Float64, vec![1.0f64], None, 0).unwrap();
        let p1 =
            OwnedArrowArray::primitive(ArrowType::Float64, vec![2.0f64, 3.0], None, 0).unwrap();
        let cat_prim = concat_owned_arrays(&[p0, p1]).unwrap();
        assert_eq!(cat_prim.length, 3);
        let taken_empty = take_owned_array(&cat_prim, &[]).unwrap();
        assert_eq!(taken_empty.length, 0);
        assert_exported_aligned::<f64>(taken_empty, &[1]);
        let taken_non_empty = take_owned_array(&cat_prim, &[2, 0]).unwrap();
        assert_eq!(taken_non_empty.length, 2);
        assert_exported_aligned::<f64>(taken_non_empty, &[1]);
        assert_exported_aligned::<f64>(cat_prim, &[1]);

        let u0 = OwnedArrowArray::utf8(&[], None, 0).unwrap();
        let u1 = OwnedArrowArray::utf8(&[], None, 0).unwrap();
        let cat_utf8_empty = concat_owned_arrays(&[u0, u1]).unwrap();
        assert_exported_aligned::<i32>(cat_utf8_empty, &[1, 2]);

        let ue0 = OwnedArrowArray::utf8(&[String::new()], None, 0).unwrap();
        let ue1 = OwnedArrowArray::utf8(&[String::new()], None, 0).unwrap();
        let cat_empty_strings = concat_owned_arrays(&[ue0, ue1]).unwrap();
        assert_eq!(cat_empty_strings.length, 2);
        assert_eq!(
            cat_empty_strings.buffers[1].as_deref().unwrap(),
            [0i32, 0, 0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
                .as_slice()
        );
        assert_exported_aligned::<i32>(cat_empty_strings, &[1, 2]);

        let u2 = OwnedArrowArray::utf8(&["hi".to_string()], None, 0).unwrap();
        let u3 = OwnedArrowArray::utf8(&["there".to_string()], None, 0).unwrap();
        let cat_utf8 = concat_owned_arrays(&[u2, u3]).unwrap();
        let take_utf8_empty = take_owned_array(&cat_utf8, &[]).unwrap();
        assert_exported_aligned::<i32>(take_utf8_empty, &[1, 2]);
        let take_utf8 = take_owned_array(&cat_utf8, &[1]).unwrap();
        assert_exported_aligned::<i32>(take_utf8, &[1, 2]);
        assert_exported_aligned::<i32>(cat_utf8, &[1, 2]);
    }

    fn push_classic_str(buf: &mut Vec<u8>, s: &str) {
        let bytes = s.as_bytes();
        let len = u32::try_from(bytes.len()).expect("string len fits u32");
        buf.extend_from_slice(&len.to_be_bytes());
        buf.extend_from_slice(bytes);
        let pad = (4 - (bytes.len() % 4)) % 4;
        buf.resize(buf.len() + pad, 0);
    }

    fn push_classic_char_attr(buf: &mut Vec<u8>, name: &str, value: &str) {
        push_classic_str(buf, name);
        buf.extend_from_slice(&2u32.to_be_bytes()); // NC_CHAR
        push_classic_str(buf, value);
    }

    fn build_orthogonal_classic_dsg(station_len: usize, time_len: usize) -> Vec<u8> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"CDF\x01");
        hdr.extend_from_slice(&0u32.to_be_bytes()); // numrecs

        // Dimensions: station, time
        hdr.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        hdr.extend_from_slice(&2u32.to_be_bytes());
        push_classic_str(&mut hdr, "station");
        hdr.extend_from_slice(&u32::try_from(station_len).unwrap().to_be_bytes());
        push_classic_str(&mut hdr, "time");
        hdr.extend_from_slice(&u32::try_from(time_len).unwrap().to_be_bytes());

        // Global attribute: featureType = "timeSeries"
        hdr.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
        hdr.extend_from_slice(&1u32.to_be_bytes());
        push_classic_char_attr(&mut hdr, "featureType", "timeSeries");

        // Variables: station_id(station), lat(station), lon(station), time(time),
        // temp(station, time), temp_t(time, station)
        struct VarSpec<'a> {
            name: &'a str,
            dims: &'a [u32],
            nc_type: u32,
            elem_bytes: usize,
            attrs: &'a [(&'a str, &'a str)],
            data: Vec<u8>,
        }

        let mut sid_data = Vec::new();
        let mut lat_data = Vec::new();
        let mut lon_data = Vec::new();
        for s in 0..station_len {
            let sid = i32::try_from((s + 1) * 101).unwrap();
            sid_data.extend_from_slice(&sid.to_be_bytes());
            let lat_val = [10.0f64, 25.0, 60.0][s % 3];
            let lon_val = [110.0f64, 120.0, -50.0][s % 3];
            lat_data.extend_from_slice(&lat_val.to_be_bytes());
            lon_data.extend_from_slice(&lon_val.to_be_bytes());
        }
        let mut time_data = Vec::new();
        for t in 0..time_len {
            let tv = f64::from(u32::try_from(t).unwrap());
            time_data.extend_from_slice(&tv.to_be_bytes());
        }
        let mut temp_data = Vec::new();
        for s in 0..station_len {
            for t in 0..time_len {
                let val = f64::from(u32::try_from(s * 100 + t).unwrap());
                temp_data.extend_from_slice(&val.to_be_bytes());
            }
        }
        let mut temp_t_data = Vec::new();
        for t in 0..time_len {
            for s in 0..station_len {
                let val = f64::from(u32::try_from(s * 100 + t).unwrap()) + 0.5;
                temp_t_data.extend_from_slice(&val.to_be_bytes());
            }
        }

        let specs = [
            VarSpec {
                name: "station_id",
                dims: &[0],
                nc_type: 4, // NC_INT
                elem_bytes: 4,
                attrs: &[("cf_role", "timeseries_id")],
                data: sid_data,
            },
            VarSpec {
                name: "lat",
                dims: &[0],
                nc_type: 6, // NC_DOUBLE
                elem_bytes: 8,
                attrs: &[("standard_name", "latitude"), ("units", "degrees_north")],
                data: lat_data,
            },
            VarSpec {
                name: "lon",
                dims: &[0],
                nc_type: 6,
                elem_bytes: 8,
                attrs: &[("standard_name", "longitude"), ("units", "degrees_east")],
                data: lon_data,
            },
            VarSpec {
                name: "time",
                dims: &[1],
                nc_type: 6,
                elem_bytes: 8,
                attrs: &[("units", "days since 2024-01-01")],
                data: time_data,
            },
            VarSpec {
                name: "temp",
                dims: &[0, 1],
                nc_type: 6,
                elem_bytes: 8,
                attrs: &[("units", "K")],
                data: temp_data,
            },
            VarSpec {
                name: "temp_t",
                dims: &[1, 0],
                nc_type: 6,
                elem_bytes: 8,
                attrs: &[("units", "K")],
                data: temp_t_data,
            },
        ];

        hdr.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        hdr.extend_from_slice(&u32::try_from(specs.len()).unwrap().to_be_bytes());
        let mut begin_placeholders = Vec::with_capacity(specs.len());
        let mut vsizes = Vec::with_capacity(specs.len());
        for spec in &specs {
            push_classic_str(&mut hdr, spec.name);
            hdr.extend_from_slice(&u32::try_from(spec.dims.len()).unwrap().to_be_bytes());
            for &d in spec.dims {
                hdr.extend_from_slice(&d.to_be_bytes());
            }
            if spec.attrs.is_empty() {
                hdr.extend_from_slice(&0u64.to_be_bytes());
            } else {
                hdr.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
                hdr.extend_from_slice(&u32::try_from(spec.attrs.len()).unwrap().to_be_bytes());
                for &(k, v) in spec.attrs {
                    push_classic_char_attr(&mut hdr, k, v);
                }
            }
            hdr.extend_from_slice(&spec.nc_type.to_be_bytes());
            let raw_bytes = spec
                .dims
                .iter()
                .map(|&d| if d == 0 { station_len } else { time_len })
                .product::<usize>()
                * spec.elem_bytes;
            let vsize = raw_bytes.div_ceil(4) * 4;
            vsizes.push(vsize);
            hdr.extend_from_slice(&u32::try_from(vsize).unwrap().to_be_bytes());
            begin_placeholders.push(hdr.len());
            hdr.extend_from_slice(&0u32.to_be_bytes());
        }

        for (idx, spec) in specs.iter().enumerate() {
            let offset = u32::try_from(hdr.len()).unwrap();
            let p = begin_placeholders[idx];
            hdr[p..p + 4].copy_from_slice(&offset.to_be_bytes());
            hdr.extend_from_slice(&spec.data);
            hdr.resize(hdr.len() + (vsizes[idx] - spec.data.len()), 0);
        }
        hdr
    }

    fn decode_f64_col(col: &OwnedArrowArray) -> Vec<f64> {
        let raw = col.buffers[1].as_deref().unwrap();
        raw.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_dict_i32_col(col: &OwnedArrowArray) -> Vec<i32> {
        let idx_raw = col.buffers[1].as_deref().unwrap();
        let dict_raw = col.dictionary.as_ref().unwrap().buffers[1]
            .as_deref()
            .unwrap();
        let dict_vals: Vec<i32> = dict_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        idx_raw
            .chunks_exact(4)
            .map(|c| {
                let idx = usize::try_from(u32::from_le_bytes(c.try_into().unwrap())).unwrap();
                dict_vals[idx]
            })
            .collect()
    }

    #[test]
    fn orthogonal_dsg_streams_2d_and_transposed_vars_across_row_group_sizes() {
        let bytes = build_orthogonal_classic_dsg(3, 5);
        let file = Arc::new(NcFile::from_bytes(&bytes).expect("open orthogonal classic"));
        let group = file.group("/").unwrap();
        let layout = file.dsg_layout("/").unwrap().expect("orthogonal DSG");
        assert!(matches!(
            layout.storage,
            DsgStorageLayout::Orthogonal { .. }
        ));

        for row_group_rows in [2usize, 4, 5, 7, 15, 64] {
            let cfg = StreamConfig {
                group_path: "/".to_string(),
                variables: None,
                mode: "dsg".to_string(),
                row_group_rows,
                max_mem_bytes: None,
                filters: Vec::new(),
                bbox: None,
                time_range: None,
                mask_fill: true,
                scale_values: true,
                nan_as_null: true,
                include_coords: true,
                include_geometry: true,
            };
            let stats = Arc::new(Mutex::new(PushdownStats::default()));
            let mut producer =
                build_dsg_producer(Arc::clone(&file), &group, "", &layout, &cfg, stats).unwrap();
            let schema = producer.schema();
            let col_idx = |name: &str| {
                let ArrowType::Struct(fields) = &schema.dtype else {
                    panic!("expected struct schema");
                };
                fields
                    .iter()
                    .position(|f| f.name == name)
                    .unwrap_or_else(|| panic!("missing column {name}"))
            };
            let sid_i = col_idx("station_id");
            let time_i = col_idx("time");
            let temp_i = col_idx("temp");
            let temp_t_i = col_idx("temp_t");

            let mut got_sid = Vec::new();
            let mut got_time = Vec::new();
            let mut got_temp = Vec::new();
            let mut got_temp_t = Vec::new();
            while let Some(chunk) = producer.next_batch().unwrap() {
                assert!(chunk.length <= row_group_rows);
                got_sid.extend(decode_dict_i32_col(&chunk.children[sid_i]));
                got_time.extend(decode_f64_col(&chunk.children[time_i]));
                got_temp.extend(decode_f64_col(&chunk.children[temp_i]));
                got_temp_t.extend(decode_f64_col(&chunk.children[temp_t_i]));
            }

            let mut exp_sid = Vec::new();
            let mut exp_time = Vec::new();
            let mut exp_temp = Vec::new();
            let mut exp_temp_t = Vec::new();
            for s in 0..3 {
                for t in 0..5 {
                    exp_sid.push(i32::try_from((s + 1) * 101).unwrap());
                    exp_time.push(f64::from(u32::try_from(t).unwrap()));
                    let base = f64::from(u32::try_from(s * 100 + t).unwrap());
                    exp_temp.push(base);
                    exp_temp_t.push(base + 0.5);
                }
            }
            assert_eq!(got_sid, exp_sid, "row_group_rows={row_group_rows}");
            assert_eq!(got_time, exp_time, "row_group_rows={row_group_rows}");
            assert_eq!(got_temp, exp_temp, "row_group_rows={row_group_rows}");
            assert_eq!(got_temp_t, exp_temp_t, "row_group_rows={row_group_rows}");
        }

        // BBox pruning middle station (lat=25, lon=120) splits sample ranges into a gap.
        let bbox_cfg = StreamConfig {
            group_path: "/".to_string(),
            variables: Some(vec!["temp".to_string()]),
            mode: "dsg".to_string(),
            row_group_rows: 7,
            max_mem_bytes: None,
            filters: Vec::new(),
            bbox: Some((-60.0, 0.0, 115.0, 70.0)),
            time_range: None,
            mask_fill: true,
            scale_values: true,
            nan_as_null: true,
            include_coords: true,
            include_geometry: true,
        };
        let bbox_stats = Arc::new(Mutex::new(PushdownStats::default()));
        let mut bbox_prod = build_dsg_producer(
            Arc::clone(&file),
            &group,
            "",
            &layout,
            &bbox_cfg,
            Arc::clone(&bbox_stats),
        )
        .unwrap();
        let ArrowType::Struct(fields) = bbox_prod.schema().dtype else {
            panic!("expected struct schema");
        };
        assert!(!fields.iter().any(|f| f.name == "time"));
        assert!(!fields.iter().any(|f| f.name == "temp_t"));
        let temp_pos = fields.iter().position(|f| f.name == "temp").unwrap();
        let sid_pos = fields.iter().position(|f| f.name == "station_id").unwrap();
        let mut kept_sid = Vec::new();
        let mut kept_temp = Vec::new();
        while let Some(chunk) = bbox_prod.next_batch().unwrap() {
            kept_sid.extend(decode_dict_i32_col(&chunk.children[sid_pos]));
            kept_temp.extend(decode_f64_col(&chunk.children[temp_pos]));
        }
        assert_eq!(
            kept_sid,
            vec![101, 101, 101, 101, 101, 303, 303, 303, 303, 303]
        );
        assert_eq!(
            kept_temp,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 200.0, 201.0, 202.0, 203.0, 204.0]
        );
        assert_eq!(bbox_stats.lock().unwrap().skipped_chunks, 1);

        // Zero-length element dimension streams cleanly with 0 rows and overflow returns Err.
        let zero_bytes = build_orthogonal_classic_dsg(2, 0);
        let zero_file = Arc::new(NcFile::from_bytes(&zero_bytes).expect("open zero element"));
        let zero_group = zero_file.group("/").unwrap();
        let zero_layout = zero_file.dsg_layout("/").unwrap().unwrap();
        let mut zero_prod = build_dsg_producer(
            zero_file,
            &zero_group,
            "",
            &zero_layout,
            &StreamConfig {
                group_path: "/".to_string(),
                variables: None,
                mode: "dsg".to_string(),
                row_group_rows: 4,
                max_mem_bytes: None,
                filters: Vec::new(),
                bbox: None,
                time_range: None,
                mask_fill: true,
                scale_values: true,
                nan_as_null: true,
                include_coords: true,
                include_geometry: true,
            },
            Arc::new(Mutex::new(PushdownStats::default())),
        )
        .unwrap();
        assert!(zero_prod.next_batch().unwrap().is_none());

        let overflow_layout = DsgLayout {
            feature_type: DsgFeatureType::TimeSeries,
            group_path: "/".to_string(),
            storage: DsgStorageLayout::Orthogonal {
                instance_dim: "station".to_string(),
                instance_len: 2,
                element_dim: "time".to_string(),
                element_len: usize::MAX,
            },
            id_variables: Vec::new(),
        };
        assert!(build_dsg_producer(
            file,
            &group,
            "",
            &overflow_layout,
            &bbox_cfg,
            Arc::new(Mutex::new(PushdownStats::default())),
        )
        .is_err());
    }
}
