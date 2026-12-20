//! Pure-Rust streaming tabular flattener bridging NetCDF gridded N-D variables,
//! CF Discrete Sampling Geometries (DSG), and CF Simple Geometries to the
//! zero-dependency Arrow C Data / Stream Interface with coordinate pushdown.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use netcdf_core::{NcAttrValue, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable};
use netcdf_reader::cf::crs::extract_all_crs_in_tree;
use netcdf_reader::cf::dsg::{DsgFeatureType, DsgInstanceIndex, DsgLayout, DsgStorageLayout};
use netcdf_reader::cf::geometries::{read_geometry_collection, CfGeometrySchema};
use netcdf_reader::cf::time::{
    decode_times_exact, parse_datetime_string, parse_time_units, CfCalendar, CfDateTime,
};
use netcdf_reader::{NcFile, NcReadable};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrow_ffi::{
    build_validity_bitmap, wrap_schema_capsule, wrap_stream_capsule, ArrowArrayHolder,
    ArrowBatchProducer, ArrowField, ArrowType, OwnedArrowArray,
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

/// Extracted numeric `_FillValue` and optional unpacking parameters.
#[derive(Debug, Clone, Copy)]
struct VarCoding {
    fill_f64: Option<f64>,
    fill_i128: Option<i128>,
    scale: Option<f64>,
    offset: Option<f64>,
    has_scaling: bool,
}

fn attr_as_f64(attr: &NcAttrValue) -> Option<f64> {
    match attr {
        NcAttrValue::Bytes(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::UBytes(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::Shorts(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::UShorts(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::Ints(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::UInts(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::Int64s(v) if v.len() == 1 => Some(v[0] as f64),
        NcAttrValue::UInt64s(v) if v.len() == 1 => Some(v[0] as f64),
        NcAttrValue::Floats(v) if v.len() == 1 => Some(f64::from(v[0])),
        NcAttrValue::Doubles(v) if v.len() == 1 => Some(v[0]),
        _ => None,
    }
}

fn attr_as_i128(attr: &NcAttrValue) -> Option<i128> {
    match attr {
        NcAttrValue::Bytes(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::UBytes(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::Shorts(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::UShorts(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::Ints(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::UInts(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::Int64s(v) if v.len() == 1 => Some(i128::from(v[0])),
        NcAttrValue::UInt64s(v) if v.len() == 1 => Some(i128::from(v[0])),
        _ => None,
    }
}

fn var_coding(var: &NcVariable, mask_fill: bool, scale_values: bool) -> VarCoding {
    let fill_attr = if mask_fill {
        var.attribute("_FillValue")
            .or_else(|| var.attribute("missing_value"))
    } else {
        None
    };
    let fill_f64 = fill_attr.and_then(|a| attr_as_f64(&a.value));
    let fill_i128 = fill_attr.and_then(|a| attr_as_i128(&a.value));
    let scale = if scale_values {
        var.attribute("scale_factor")
            .and_then(|a| attr_as_f64(&a.value))
    } else {
        None
    };
    let offset = if scale_values {
        var.attribute("add_offset")
            .and_then(|a| attr_as_f64(&a.value))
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

fn read_int_column<T>(
    file: &NcFile,
    full_path: &str,
    sel: &NcSliceInfo,
    dtype: ArrowType,
    coding: &VarCoding,
    to_i128: impl Fn(T) -> i128,
    to_f64: impl Fn(T) -> f64,
) -> Result<OwnedArrowArray, String>
where
    T: NcReadable + Copy,
{
    let arr = file
        .read_variable_slice::<T>(full_path, sel)
        .map_err(|e| e.to_string())?;
    let raw: Vec<T> = arr.into_raw_vec_and_offset().0;
    let fill = coding.fill_i128;
    let (validity, null_count) =
        build_validity_bitmap(raw.len(), |i| fill.is_none_or(|fv| to_i128(raw[i]) != fv));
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
        let fill = coding.fill_f64;
        let (validity, null_count) = build_validity_bitmap(raw.len(), |i| {
            let v = raw[i];
            if nan_as_null && v.is_nan() {
                return false;
            }
            if let Some(fv) = fill {
                if fv.is_nan() {
                    return !v.is_nan();
                }
                return v.to_bits() != fv.to_bits() && v != fv;
            }
            true
        });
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
        let fill = coding.fill_f64;
        let (validity, null_count) = build_validity_bitmap(raw.len(), |i| {
            let v = f64::from(raw[i]);
            if nan_as_null && v.is_nan() {
                return false;
            }
            if let Some(fv) = fill {
                if fv.is_nan() {
                    return !v.is_nan();
                }
                let fv32 = fv as f32;
                return raw[i].to_bits() != fv32.to_bits() && v != fv;
            }
            true
        });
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

fn read_coord_f64(file: &NcFile, full_path: &str, var: &NcVariable) -> Result<Vec<f64>, String> {
    let sel = full_slice(&var.shape());
    macro_rules! read_as_f64 {
        ($ty:ty) => {
            Ok(file
                .read_variable_slice::<$ty>(full_path, &sel)
                .map_err(|e| e.to_string())?
                .into_iter()
                .map(|v| v as f64)
                .collect())
        };
    }
    match var.dtype {
        NcType::Byte => read_as_f64!(i8),
        NcType::UByte => read_as_f64!(u8),
        NcType::Short => read_as_f64!(i16),
        NcType::UShort => read_as_f64!(u16),
        NcType::Int => read_as_f64!(i32),
        NcType::UInt => read_as_f64!(u32),
        NcType::Int64 => read_as_f64!(i64),
        NcType::UInt64 => read_as_f64!(u64),
        NcType::Float => read_as_f64!(f32),
        NcType::Double => Ok(file
            .read_variable_slice::<f64>(full_path, &sel)
            .map_err(|e| e.to_string())?
            .into_raw_vec_and_offset()
            .0),
        ref other => Err(format!("non-numeric coordinate dtype {other:?}")),
    }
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

fn matching_numeric_span(values: &[f64], lo: f64, hi: f64) -> Option<(usize, usize)> {
    if values.is_empty() {
        return None;
    }
    let asc = values.windows(2).all(|w| w[0] <= w[1]);
    let desc = !asc && values.windows(2).all(|w| w[0] >= w[1]);
    if asc {
        let start = values.partition_point(|&v| v < lo);
        let end = values.partition_point(|&v| v <= hi);
        return (start < end).then_some((start, end));
    }
    if desc {
        let start = values.partition_point(|&v| v > hi);
        let end = values.partition_point(|&v| v >= lo);
        return (start < end).then_some((start, end));
    }
    let mut first = None;
    let mut last = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v >= lo && v <= hi {
            if first.is_none() {
                first = Some(i);
            }
            last = i + 1;
        }
    }
    first.map(|s| (s, last))
}

fn resolve_time_span(
    var: &NcVariable,
    values: &[f64],
    start_raw: &str,
    end_raw: &str,
) -> Result<Option<(usize, usize)>, String> {
    if let (Ok(lo), Ok(hi)) = (start_raw.parse::<f64>(), end_raw.parse::<f64>()) {
        return Ok(matching_numeric_span(values, lo, hi));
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
    let decoded = decode_times_exact(values, &tref).map_err(|e| e.to_string())?;
    let mut first = None;
    let mut last = 0usize;
    for (i, dt) in decoded.iter().enumerate() {
        let k = dt_key(dt);
        if k >= lo_k && k <= hi_k {
            if first.is_none() {
                first = Some(i);
            }
            last = i + 1;
        }
    }
    Ok(first.map(|s| (s, last)))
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

fn build_dict_column_for_instance(
    dict_values: &OwnedArrowArray,
    row_instance_ids: &[u32],
) -> Result<OwnedArrowArray, String> {
    let indices =
        OwnedArrowArray::primitive(ArrowType::UInt32, row_instance_ids.to_vec(), None, 0)?;
    let dict_clone = clone_owned_array(dict_values);
    Ok(OwnedArrowArray::dictionary(indices, dict_clone))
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

fn count_chunks_for_var(
    file: &NcFile,
    full_path: &str,
    outer_dim_size: usize,
    kept_start: usize,
    kept_end: usize,
) -> (usize, usize, usize) {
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
        if end <= kept_start || start >= kept_end {
            skipped = skipped.saturating_add(1);
        } else {
            read = read.saturating_add(1);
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
    slab_shape: Vec<usize>, // full shape after inner dim pruning
    outer_range: (usize, usize),
    axis_ranges: Vec<(usize, usize)>,
    cursor: usize,
    outer_step: usize,
    nan_as_null: bool,
    stats: Arc<Mutex<PushdownStats>>,
}

impl ArrowBatchProducer for GridProducer {
    fn schema(&self) -> ArrowField {
        self.schema.clone()
    }

    fn next_batch(&mut self) -> Result<Option<OwnedArrowArray>, String> {
        if self.cursor >= self.outer_range.1 {
            return Ok(None);
        }
        let start = self.cursor;
        let end = (start + self.outer_step).min(self.outer_range.1);
        self.cursor = end;
        let outer_len = end - start;

        let mut batch_shape = self.slab_shape.clone();
        batch_shape[0] = outer_len;
        let mut columns = Vec::with_capacity(self.coord_specs.len() + self.var_specs.len());

        for (_path, axis, filtered_vals) in &self.coord_specs {
            let slice = if *axis == 0 {
                let rel_s = start - self.outer_range.0;
                let rel_e = end - self.outer_range.0;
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
        Ok(Some(batch))
    }
}

/// Pure-Rust CF DSG streaming producer with dictionary-encoded instance columns.
struct DsgProducer {
    file: Arc<NcFile>,
    schema: ArrowField,
    instance_dicts: Vec<(ArrowField, OwnedArrowArray)>,
    sample_vars: Vec<(String, NcVariable, VarCoding)>,
    sample_rows: Vec<(usize, u32)>, // (sample_index, instance_id)
    cursor: usize,
    row_group_rows: usize,
    nan_as_null: bool,
    stats: Arc<Mutex<PushdownStats>>,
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
        let end = next_contiguous_sample_window(&self.sample_rows, start, self.row_group_rows);
        self.cursor = end;
        let window = &self.sample_rows[start..end];
        let inst_ids: Vec<u32> = window.iter().map(|&(_, id)| id).collect();
        let first_s = window[0].0;
        let last_s = window[window.len() - 1].0;

        let mut columns = Vec::with_capacity(self.instance_dicts.len() + self.sample_vars.len());
        for (_field, dict_arr) in &self.instance_dicts {
            columns.push(build_dict_column_for_instance(dict_arr, &inst_ids)?);
        }

        let sel = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: u64::try_from(first_s).map_err(|_| "DSG slice start overflow")?,
                end: u64::try_from(last_s + 1).map_err(|_| "DSG slice end overflow")?,
                step: 1,
            }],
        };
        for (full_path, var, coding) in &self.sample_vars {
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
    let mut out_bytes = Vec::with_capacity(indices.len().saturating_mul(width));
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
        })
    } else {
        (None, 0)
    };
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
        out_bytes.extend_from_slice(slice);
    }
    Ok(OwnedArrowArray {
        dtype: src.dtype.clone(),
        length: indices.len(),
        null_count,
        buffers: vec![
            validity.map(Vec::into_boxed_slice),
            Some(out_bytes.into_boxed_slice()),
        ],
        children: Vec::new(),
        dictionary: None,
    })
}

/// Pure-Rust CF Simple Geometries producer emitting WKB `geometry` binary column.
struct GeometryProducer {
    schema: ArrowField,
    wkb_items: Vec<Vec<u8>>,
    attr_cols: Vec<OwnedArrowArray>,
    cursor: usize,
    row_group_rows: usize,
    stats: Arc<Mutex<PushdownStats>>,
}

impl ArrowBatchProducer for GeometryProducer {
    fn schema(&self) -> ArrowField {
        self.schema.clone()
    }

    fn next_batch(&mut self) -> Result<Option<OwnedArrowArray>, String> {
        if self.cursor >= self.wkb_items.len() {
            return Ok(None);
        }
        let start = self.cursor;
        let end = (start + self.row_group_rows).min(self.wkb_items.len());
        self.cursor = end;
        let mut columns = Vec::with_capacity(1 + self.attr_cols.len());
        columns.push(OwnedArrowArray::binary(
            &self.wkb_items[start..end],
            None,
            0,
        )?);
        let take_idxs: Vec<u32> = (start..end)
            .map(|i| u32::try_from(i).unwrap_or(0))
            .collect();
        for col in &self.attr_cols {
            columns.push(take_owned_array(col, &take_idxs)?);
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

fn build_grid_producer(
    file: Arc<NcFile>,
    group: &NcGroup,
    prefix: &str,
    cfg: &StreamConfig,
    stats: Arc<Mutex<PushdownStats>>,
) -> Result<Box<dyn ArrowBatchProducer>, String> {
    let dim_names_set: HashSet<&str> = group.dimensions.iter().map(|d| d.name.as_str()).collect();
    let req_set: Option<HashSet<&str>> = cfg
        .variables
        .as_ref()
        .map(|vs| vs.iter().map(String::as_str).collect());

    let mut data_vars: Vec<NcVariable> = Vec::new();
    for v in &group.variables {
        if let Some(ref req) = req_set {
            if req.contains(v.name.as_str()) {
                data_vars.push(v.clone());
            }
            continue;
        }
        let is_coord = v.ndim() == 1
            && dim_names_set.contains(v.name.as_str())
            && v.dimensions[0].name == v.name;
        if !is_coord
            && v.ndim() > 0
            && !matches!(
                v.dtype,
                NcType::Enum { .. }
                    | NcType::Compound { .. }
                    | NcType::Opaque { .. }
                    | NcType::Array { .. }
                    | NcType::VLen { .. }
            )
        {
            data_vars.push(v.clone());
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
        } else if req_set.is_some() {
            return Err(format!(
                "variable '{}' has dimensions {vdims:?}, incompatible with primary dimensions {primary_dims:?}",
                v.name
            ));
        }
    }

    let mut axis_ranges: Vec<(usize, usize)> = full_shape.iter().map(|&len| (0, len)).collect();
    let mut coord_cache: HashMap<usize, (String, NcVariable, Vec<f64>)> = HashMap::new();
    for (ax_idx, dname) in primary_dims.iter().enumerate() {
        if let Some(cvar) = group
            .variables
            .iter()
            .find(|v| v.name == *dname && v.ndim() == 1)
        {
            let cpath = qualify_var_path(prefix, &cvar.name);
            if let Ok(vals) = read_coord_f64(&file, &cpath, cvar) {
                let mut cur = axis_ranges[ax_idx];
                for (fdim, flo, fhi) in &cfg.filters {
                    if fdim == dname {
                        if let Some((s, e)) = matching_numeric_span(&vals, *flo, *fhi) {
                            cur = (cur.0.max(s), cur.1.min(e));
                        } else {
                            cur = (0, 0);
                        }
                    }
                }
                if let Some((min_lon, min_lat, max_lon, max_lat)) = cfg.bbox {
                    match classify_coord_role(cvar) {
                        Some("X") => {
                            if let Some((s, e)) = matching_numeric_span(&vals, min_lon, max_lon) {
                                cur = (cur.0.max(s), cur.1.min(e));
                            } else {
                                cur = (0, 0);
                            }
                        }
                        Some("Y") => {
                            if let Some((s, e)) = matching_numeric_span(&vals, min_lat, max_lat) {
                                cur = (cur.0.max(s), cur.1.min(e));
                            } else {
                                cur = (0, 0);
                            }
                        }
                        _ => {}
                    }
                }
                if let Some((ref t_start, ref t_end)) = cfg.time_range {
                    if classify_coord_role(cvar) == Some("T") {
                        if let Some((s, e)) = resolve_time_span(cvar, &vals, t_start, t_end)? {
                            cur = (cur.0.max(s), cur.1.min(e));
                        } else {
                            cur = (0, 0);
                        }
                    }
                }
                if cur.0 >= cur.1 {
                    cur = (0, 0);
                }
                axis_ranges[ax_idx] = cur;
                coord_cache.insert(ax_idx, (cpath, cvar.clone(), vals));
            }
        }
    }

    let slab_shape: Vec<usize> = axis_ranges
        .iter()
        .map(|&(s, e)| e.saturating_sub(s))
        .collect();
    let outer_range = axis_ranges[0];
    let outer_total = full_shape[0];
    let row_bytes_est: usize = aligned_vars
        .iter()
        .map(|v| v.dtype.size().unwrap_or(8))
        .sum::<usize>()
        .saturating_add(primary_dims.len().saturating_mul(8))
        .max(1);
    let inner_elems: usize = slab_shape[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .unwrap_or(1)
        .max(1);
    let max_rows = if let Some(mem) = cfg.max_mem_bytes {
        (mem / row_bytes_est)
            .max(inner_elems)
            .min(cfg.row_group_rows)
    } else {
        cfg.row_group_rows
    };
    let outer_step = (max_rows / inner_elems).max(1);
    let total_windows = outer_total.div_ceil(outer_step);
    let read_windows_est = if outer_range.0 >= outer_range.1 || slab_shape.contains(&0) {
        0
    } else {
        outer_range
            .1
            .saturating_sub(outer_range.0)
            .div_ceil(outer_step)
    };

    let (mut total_chunks, mut skipped_chunks, mut read_chunks) = (0usize, 0usize, 0usize);
    let mut var_specs = Vec::with_capacity(aligned_vars.len());
    let mut fields = Vec::new();
    let mut coord_specs = Vec::new();

    if cfg.include_coords {
        for (ax_idx, dname) in primary_dims.iter().enumerate() {
            let (s, e) = axis_ranges[ax_idx];
            if let Some((cpath, cvar, vals)) = coord_cache.remove(&ax_idx) {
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
                coord_specs.push((cpath, ax_idx, vals[s..e].to_vec()));
            }
        }
    }

    for v in aligned_vars {
        let full_path = qualify_var_path(prefix, &v.name);
        let coding = var_coding(&v, cfg.mask_fill, cfg.scale_values);
        let (tc, sc, rc) = count_chunks_for_var(
            &file,
            &full_path,
            outer_total,
            if slab_shape.contains(&0) {
                0
            } else {
                outer_range.0
            },
            if slab_shape.contains(&0) {
                0
            } else {
                outer_range.1
            },
        );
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

    let empty = slab_shape.contains(&0) || outer_range.0 >= outer_range.1;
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
        outer_range: if empty { (0, 0) } else { outer_range },
        axis_ranges,
        cursor: if empty { 0 } else { outer_range.0 },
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
    let (instance_dim, instance_len, sample_dim) = match &layout.storage {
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
        } => (instance_dim.clone(), *instance_len, sample_dim.clone()),
        DsgStorageLayout::Orthogonal {
            instance_dim,
            instance_len,
            element_dim,
            ..
        } => (instance_dim.clone(), *instance_len, element_dim.clone()),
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
                    if let Ok(vals) = read_coord_f64(&file, &vp, v) {
                        for (i, &val) in vals.iter().enumerate().take(instance_len) {
                            let ok = if role == Some("X") {
                                val >= min_lon && val <= max_lon
                            } else {
                                val >= min_lat && val <= max_lat
                            };
                            if !ok {
                                allowed_instances[i] = false;
                            }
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
    let mut instance_dicts = Vec::new();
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
            let vp = qualify_var_path(prefix, &v.name);
            let coding = var_coding(v, cfg.mask_fill, cfg.scale_values);
            let sel = full_slice(&v.shape());
            if let Ok(dict_arr) =
                read_variable_arrow_slice(&file, &vp, v, &sel, &coding, cfg.nan_as_null)
            {
                let f = ArrowField {
                    name: v.name.clone(),
                    dtype: ArrowType::Dictionary {
                        index_type: Box::new(ArrowType::UInt32),
                        value_type: Box::new(dict_arr.dtype.clone()),
                    },
                    nullable: true,
                    metadata: cf_field_metadata(v),
                };
                fields.push(f.clone());
                instance_dicts.push((f, dict_arr));
            }
            continue;
        }
        let is_sample = v.ndim() == 1 && v.dimensions[0].name == sample_dim;
        if is_sample {
            if v.attribute("instance_dimension").is_some() {
                continue;
            }
            if let Some(ref req) = req_set {
                if !req.contains(v.name.as_str()) {
                    continue;
                }
            }
            let vp = qualify_var_path(prefix, &v.name);
            let coding = var_coding(v, cfg.mask_fill, cfg.scale_values);
            fields.push(build_var_field(v, &coding)?);
            sample_vars.push((vp, v.clone(), coding));
        }
    }

    if let Some(ref req) = req_set {
        let known_sample: HashSet<&str> = sample_vars
            .iter()
            .map(|(_, v, _)| v.name.as_str())
            .collect();
        let known_inst: HashSet<&str> = instance_dicts
            .iter()
            .map(|(f, _)| f.name.as_str())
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
        .div_ceil(cfg.row_group_rows)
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
        instance_dicts,
        sample_vars,
        sample_rows,
        cursor: 0,
        row_group_rows: cfg.row_group_rows,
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
    let collection = read_geometry_collection(&file, geom_schema).map_err(|e| e.to_string())?;
    let mut wkb_items = Vec::with_capacity(collection.len());
    for i in 0..collection.len() {
        let geom = collection
            .geometry(i)
            .ok_or_else(|| format!("missing geometry instance {i}"))?;
        wkb_items.push(geom.to_wkb().map_err(|e| e.to_string())?);
    }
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
    let mut attr_cols = Vec::new();
    let inst_dim = data_var.dimensions.first().map(|d| d.name.as_str());
    for v in &group.variables {
        if v.name == geom_schema.container_name {
            continue;
        }
        if inst_dim.is_some()
            && v.dimensions.first().map(|d| d.name.as_str()) == inst_dim
            && v.ndim() == 1
            && v.dimensions[0].size == u64::try_from(collection.len()).unwrap_or(0)
        {
            let vp = qualify_var_path(prefix, &v.name);
            let coding = var_coding(v, cfg.mask_fill, cfg.scale_values);
            let col = read_variable_arrow_slice(
                &file,
                &vp,
                v,
                &full_slice(&v.shape()),
                &coding,
                cfg.nan_as_null,
            )?;
            fields.push(build_var_field(v, &coding)?);
            attr_cols.push(col);
        }
    }

    let mut schema_meta = vec![
        ("netcdfrust:mode".to_string(), "geometry".to_string()),
        ("geo:geometry_type".to_string(), gtype_name.clone()),
    ];
    if let Some(ref wkt) = crs_wkt {
        schema_meta.push(("geo:crs_wkt".to_string(), wkt.clone()));
    }
    if let Ok(mut st) = stats.lock() {
        st.mode = "geometry";
        st.total_windows = wkb_items.len().div_ceil(cfg.row_group_rows);
        st.geometry_type = Some(gtype_name);
        st.crs_wkt = crs_wkt;
    }
    Ok(Box::new(GeometryProducer {
        schema: ArrowField {
            name: String::new(),
            dtype: ArrowType::Struct(fields),
            nullable: false,
            metadata: schema_meta,
        },
        wkb_items,
        attr_cols,
        cursor: 0,
        row_group_rows: cfg.row_group_rows,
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
    let producer: Box<dyn ArrowBatchProducer> =
        py.detach(move || -> PyResult<Box<dyn ArrowBatchProducer>> {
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
        })?;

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
                Some(
                    [(-1i32).to_le_bytes(), 1i32.to_le_bytes()]
                        .concat()
                        .into_boxed_slice(),
                ),
                Some(b"a".to_vec().into_boxed_slice()),
            ],
            children: Vec::new(),
            dictionary: None,
        };
        assert!(take_owned_array(&neg_off, &[0]).is_err());
        assert!(take_owned_array(&neg_off, &[5]).is_err());
    }
}
