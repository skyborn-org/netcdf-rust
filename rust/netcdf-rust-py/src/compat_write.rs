//! PyO3 bindings for `NcFileBuilder` dataset emission and in-place `Nc4Appender` editing.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::sync::Mutex;

use crate::ffi_detach::detach_scoped;

use netcdf_core::{
    NcAttrValue, NcAttribute, NcCompoundField, NcEnumMember, NcIntegerValue, NcType,
    NC_FILL_DOUBLE, NC_FILL_FLOAT,
};
use netcdf_ops::parse_compression_spec;
use netcdf_ops::unique_temp_path;
use netcdf_ops::writer::{
    publish_exclusive_temp_file, quantize_slab_le_in_place, replace_file_with_retry,
    AppendVarSlice, AppendVariableSpec, AtomicReplacePolicy, DeflateProfile, DimensionId,
    H5FilterDescription, LinkBuilder, Nc4Appender, Nc4SwmrWriter, NcArchivalProfile, NcEndianness,
    NcFileBuilder, NcFillMode, NcWriteFormat, NcWriteOptions, QuantizeConfig, QuantizeFloatType,
    QuantizeMode, VariableId, H5_FILTER_DEFLATE, H5_FILTER_SZIP,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyMemoryView};

use crate::exceptions::{guard_err_to_py, io_err_to_py};
use crate::filters::parse_deflate_profile_opt;
use crate::ops::{
    extract_byte_payload, extract_untagged_attr_value, parse_nc_type_name, PyBytePayload,
};

pub(crate) fn writer_err_to_py(err: netcdf_ops::writer::Error) -> PyErr {
    use netcdf_ops::writer::Error as WriterError;
    let msg = err.to_string();
    match &err {
        WriterError::Io(io_err) => io_err_to_py(io_err, msg),
        WriterError::Guard(guard) => guard_err_to_py(guard, msg),
        WriterError::TypeMismatch { .. } => PyTypeError::new_err(msg),
        WriterError::Core(_)
        | WriterError::InvalidDefinition(_)
        | WriterError::DataLengthMismatch { .. }
        | WriterError::RequiresNetcdf4 { .. }
        | WriterError::FormatCapacityExceeded { .. }
        | WriterError::UnsupportedFeature(_) => PyValueError::new_err(msg),
    }
}

fn parse_write_format(raw: &str) -> PyResult<NcWriteFormat> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "NETCDF4" => Ok(NcWriteFormat::Nc4),
        "NETCDF4_CLASSIC" => Ok(NcWriteFormat::Nc4Classic),
        "NETCDF3_CLASSIC" | "CLASSIC" => Ok(NcWriteFormat::Classic),
        "NETCDF3_64BIT_OFFSET" | "OFFSET64" | "NETCDF3_64BIT" => Ok(NcWriteFormat::Offset64),
        "NETCDF3_64BIT_DATA" | "CDF5" => Ok(NcWriteFormat::Cdf5),
        other => Err(PyValueError::new_err(format!(
            "unsupported NetCDF write format '{other}'"
        ))),
    }
}

pub(crate) fn parse_endianness(raw: Option<&str>) -> PyResult<NcEndianness> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("native") | Some("=") => Ok(NcEndianness::Native),
        Some("little") | Some("le") | Some("<") => Ok(NcEndianness::Little),
        Some("big") | Some("be") | Some(">") => Ok(NcEndianness::Big),
        Some(other) => Err(PyValueError::new_err(format!(
            "unsupported endian value '{other}'"
        ))),
    }
}

fn nc_int_value_to_i128(val: &NcIntegerValue) -> i128 {
    match *val {
        NcIntegerValue::I8(v) => i128::from(v),
        NcIntegerValue::U8(v) => i128::from(v),
        NcIntegerValue::I16(v) => i128::from(v),
        NcIntegerValue::U16(v) => i128::from(v),
        NcIntegerValue::I32(v) => i128::from(v),
        NcIntegerValue::U32(v) => i128::from(v),
        NcIntegerValue::I64(v) => i128::from(v),
        NcIntegerValue::U64(v) => i128::from(v),
    }
}

fn nc_type_to_py_spec(py: Python<'_>, dtype: &NcType) -> PyResult<Py<PyAny>> {
    let tag = match dtype {
        NcType::Byte => Some("i1"),
        NcType::UByte => Some("u1"),
        NcType::Short => Some("i2"),
        NcType::UShort => Some("u2"),
        NcType::Int => Some("i4"),
        NcType::UInt => Some("u4"),
        NcType::Int64 => Some("i8"),
        NcType::UInt64 => Some("u8"),
        NcType::Float => Some("f4"),
        NcType::Double => Some("f8"),
        NcType::Char => Some("S1"),
        NcType::String => Some("string"),
        _ => None,
    };
    if let Some(t) = tag {
        return Ok(t.into_pyobject(py)?.into_any().unbind());
    }
    let dict = PyDict::new(py);
    match dtype {
        NcType::Enum { base, members } => {
            dict.set_item("kind", "enum")?;
            dict.set_item("base", nc_type_to_py_spec(py, base)?)?;
            let mdict = PyDict::new(py);
            for m in members {
                mdict.set_item(&m.name, nc_int_value_to_i128(&m.value))?;
            }
            dict.set_item("members", mdict)?;
        }
        NcType::Compound { size, fields } => {
            dict.set_item("kind", "compound")?;
            dict.set_item("size", *size)?;
            let flist = PyList::empty(py);
            for f in fields {
                let fd = PyDict::new(py);
                fd.set_item("name", &f.name)?;
                fd.set_item("offset", f.offset)?;
                fd.set_item("dtype", nc_type_to_py_spec(py, &f.dtype)?)?;
                flist.append(fd)?;
            }
            dict.set_item("fields", flist)?;
        }
        NcType::Opaque { size, tag } => {
            dict.set_item("kind", "opaque")?;
            dict.set_item("size", *size)?;
            dict.set_item("tag", tag)?;
        }
        NcType::VLen { base } => {
            dict.set_item("kind", "vlen")?;
            dict.set_item("base", nc_type_to_py_spec(py, base)?)?;
        }
        NcType::Array { base, dims } => {
            dict.set_item("kind", "array")?;
            dict.set_item("base", nc_type_to_py_spec(py, base)?)?;
            dict.set_item("dims", dims.clone())?;
        }
        _ => unreachable!("primitive tags handled above"),
    }
    Ok(dict.into_any().unbind())
}

fn nc_type_filter_elem_size(dtype: &NcType) -> usize {
    match dtype {
        NcType::String | NcType::VLen { .. } => 16,
        other => other.size().unwrap_or(1).max(1),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "centralizes NetCDF-4 filter resolution across write_nc_dataset_spec and Nc4Editor"
)]
pub(crate) fn resolve_variable_filters(
    compression: Option<&str>,
    complevel: Option<u32>,
    blosc_shuffle: Option<i64>,
    blocksize: Option<u32>,
    deflate_level: Option<u8>,
    shuffle: bool,
    fletcher32: bool,
    chunks: Option<&[u64]>,
    extra_filters_raw: Option<Vec<(u16, Vec<u32>)>>,
    elem_size: usize,
) -> PyResult<(bool, Option<u8>, bool, Vec<H5FilterDescription>)> {
    let mut eff_deflate = deflate_level;
    let mut extra_filters = Vec::new();
    if let Some(comp) = compression.map(str::trim).filter(|s| !s.is_empty()) {
        if !comp.eq_ignore_ascii_case("none") {
            let parsed =
                parse_compression_spec(comp, complevel, blosc_shuffle, blocksize, elem_size.max(1))
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            for mut flt in parsed {
                if flt.id == H5_FILTER_DEFLATE {
                    let lvl = flt.client_data.first().copied().unwrap_or(4);
                    let lvl_u8 = u8::try_from(lvl)
                        .map_err(|_| PyValueError::new_err("deflate level out of range"))?;
                    eff_deflate = Some(lvl_u8);
                } else {
                    if flt.id == H5_FILTER_SZIP && flt.client_data.len() == 4 {
                        if let Some(last_chunk) = chunks.and_then(|c| c.last()) {
                            let ppb = flt.client_data[1].max(2);
                            let scanline = u32::try_from(*last_chunk)
                                .unwrap_or(ppb.saturating_mul(4096))
                                .clamp(ppb, ppb.saturating_mul(4096));
                            flt.client_data[3] = scanline;
                        }
                    }
                    extra_filters.push(flt);
                }
            }
        }
    }
    if let Some(raw_list) = extra_filters_raw {
        for (id, client_data) in raw_list {
            extra_filters.push(H5FilterDescription {
                id,
                name: None,
                client_data,
            });
        }
    }
    Ok((shuffle, eff_deflate, fletcher32, extra_filters))
}

fn rekey_quantized_prefix(map: &mut BTreeMap<String, QuantizeState>, old_key: &str, new_key: &str) {
    let prefix = format!("{old_key}/");
    let keys: Vec<String> = map
        .keys()
        .filter(|k| *k == old_key || k.starts_with(&prefix))
        .cloned()
        .collect();
    for k in keys {
        if let Some(st) = map.remove(&k) {
            let target = if k == old_key {
                new_key.to_string()
            } else {
                format!("{new_key}/{}", &k[prefix.len()..])
            };
            map.insert(target, st);
        }
    }
}

fn parse_int_value(base: &NcType, val: i128) -> PyResult<NcIntegerValue> {
    match base {
        NcType::Byte => i8::try_from(val)
            .map(NcIntegerValue::I8)
            .map_err(|_| PyValueError::new_err("enum value out of int8 range")),
        NcType::UByte => u8::try_from(val)
            .map(NcIntegerValue::U8)
            .map_err(|_| PyValueError::new_err("enum value out of uint8 range")),
        NcType::Short => i16::try_from(val)
            .map(NcIntegerValue::I16)
            .map_err(|_| PyValueError::new_err("enum value out of int16 range")),
        NcType::UShort => u16::try_from(val)
            .map(NcIntegerValue::U16)
            .map_err(|_| PyValueError::new_err("enum value out of uint16 range")),
        NcType::Int => i32::try_from(val)
            .map(NcIntegerValue::I32)
            .map_err(|_| PyValueError::new_err("enum value out of int32 range")),
        NcType::UInt => u32::try_from(val)
            .map(NcIntegerValue::U32)
            .map_err(|_| PyValueError::new_err("enum value out of uint32 range")),
        NcType::Int64 => i64::try_from(val)
            .map(NcIntegerValue::I64)
            .map_err(|_| PyValueError::new_err("enum value out of int64 range")),
        NcType::UInt64 => u64::try_from(val)
            .map(NcIntegerValue::U64)
            .map_err(|_| PyValueError::new_err("enum value out of uint64 range")),
        other => Err(PyValueError::new_err(format!(
            "unsupported enum base type {other:?}"
        ))),
    }
}

fn parse_dtype_spec(obj: &Bound<'_, PyAny>) -> PyResult<NcType> {
    if let Ok(tag) = obj.extract::<String>() {
        if tag.trim().eq_ignore_ascii_case("string") || tag.trim().eq_ignore_ascii_case("str") {
            return Ok(NcType::String);
        }
        return parse_nc_type_name(&tag);
    }
    let dict = obj.cast::<PyDict>()?;
    let kind: String = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("dtype dict missing 'kind'"))?
        .extract()?;
    match kind.as_str() {
        "enum" => {
            let base_tag: String = dict
                .get_item("base")?
                .ok_or_else(|| PyValueError::new_err("enum dtype missing 'base'"))?
                .extract()?;
            let base = parse_nc_type_name(&base_tag)?;
            let raw_members = dict
                .get_item("members")?
                .ok_or_else(|| PyValueError::new_err("enum dtype missing 'members'"))?;
            let member_dict = raw_members.cast::<PyDict>()?;
            let mut members = Vec::with_capacity(member_dict.len());
            for (k, v) in member_dict.iter() {
                let name: String = k.extract()?;
                let raw_val: i128 = v.extract()?;
                members.push(NcEnumMember {
                    name,
                    value: parse_int_value(&base, raw_val)?,
                });
            }
            Ok(NcType::Enum {
                base: Box::new(base),
                members,
            })
        }
        "compound" => {
            let size: u32 = dict
                .get_item("size")?
                .ok_or_else(|| PyValueError::new_err("compound dtype missing 'size'"))?
                .extract()?;
            let raw_fields = dict
                .get_item("fields")?
                .ok_or_else(|| PyValueError::new_err("compound dtype missing 'fields'"))?;
            let field_list = raw_fields.cast::<PyList>()?;
            let mut fields = Vec::with_capacity(field_list.len());
            for item in field_list.iter() {
                let fd = item.cast::<PyDict>()?;
                let name: String = fd
                    .get_item("name")?
                    .ok_or_else(|| PyValueError::new_err("compound field missing 'name'"))?
                    .extract()?;
                let offset: u64 = fd
                    .get_item("offset")?
                    .ok_or_else(|| PyValueError::new_err("compound field missing 'offset'"))?
                    .extract()?;
                let ftype = fd
                    .get_item("dtype")?
                    .ok_or_else(|| PyValueError::new_err("compound field missing 'dtype'"))?;
                fields.push(NcCompoundField {
                    name,
                    offset,
                    dtype: parse_dtype_spec(&ftype)?,
                });
            }
            Ok(NcType::Compound { size, fields })
        }
        "opaque" => {
            let size: u32 = dict
                .get_item("size")?
                .ok_or_else(|| PyValueError::new_err("opaque dtype missing 'size'"))?
                .extract()?;
            let tag: String = dict
                .get_item("tag")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_default();
            Ok(NcType::Opaque { size, tag })
        }
        "vlen" => {
            let base_obj = dict
                .get_item("base")?
                .ok_or_else(|| PyValueError::new_err("vlen dtype missing 'base'"))?;
            let base = parse_dtype_spec(&base_obj)?;
            Ok(NcType::VLen {
                base: Box::new(base),
            })
        }
        "array" => {
            let base_obj = dict
                .get_item("base")?
                .ok_or_else(|| PyValueError::new_err("array dtype missing 'base'"))?;
            let base = parse_dtype_spec(&base_obj)?;
            let dims: Vec<u64> = dict
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("array dtype missing 'dims'"))?
                .extract()?;
            Ok(NcType::Array {
                base: Box::new(base),
                dims,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported user-defined dtype kind '{other}'"
        ))),
    }
}

pub(crate) fn extract_typed_attr(
    name: String,
    dtype_tag: Option<&str>,
    value: &Bound<'_, PyAny>,
) -> PyResult<NcAttribute> {
    let val = match dtype_tag {
        Some("str") | Some("chars") => NcAttrValue::Chars(value.extract::<String>()?),
        Some("strings") => NcAttrValue::Strings(value.extract::<Vec<String>>()?),
        Some("i1") => NcAttrValue::Bytes(value.extract::<Vec<i8>>()?),
        Some("u1") => NcAttrValue::UBytes(value.extract::<Vec<u8>>()?),
        Some("i2") => NcAttrValue::Shorts(value.extract::<Vec<i16>>()?),
        Some("u2") => NcAttrValue::UShorts(value.extract::<Vec<u16>>()?),
        Some("i4") => NcAttrValue::Ints(value.extract::<Vec<i32>>()?),
        Some("u4") => NcAttrValue::UInts(value.extract::<Vec<u32>>()?),
        Some("i8") => NcAttrValue::Int64s(value.extract::<Vec<i64>>()?),
        Some("u8") => NcAttrValue::UInt64s(value.extract::<Vec<u64>>()?),
        Some("f4") => NcAttrValue::Floats(value.extract::<Vec<f32>>()?),
        Some("f8") => NcAttrValue::Doubles(value.extract::<Vec<f64>>()?),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "unsupported attribute dtype tag '{other}' for '{name}'"
            )));
        }
        None => extract_untagged_attr_value(value)?,
    };
    Ok(NcAttribute { name, value: val })
}

fn validate_le_len(raw_len: usize, width: usize) -> PyResult<usize> {
    if raw_len % width != 0 {
        return Err(PyValueError::new_err(format!(
            "byte buffer length {raw_len} is not a multiple of element width {width}"
        )));
    }
    Ok(raw_len / width)
}

fn validate_scalar_le(raw: &[u8], width: usize) -> PyResult<()> {
    let count = validate_le_len(raw.len(), width)?;
    if count != 1 {
        return Err(PyValueError::new_err("fill value must contain one scalar"));
    }
    Ok(())
}

fn decode_le_vec<T, const N: usize>(raw: &[u8], conv: fn([u8; N]) -> T) -> PyResult<Vec<T>> {
    let count = validate_le_len(raw.len(), N)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(N) {
        let mut arr = [0u8; N];
        arr.copy_from_slice(chunk);
        out.push(conv(arr));
    }
    Ok(out)
}

fn set_fill_from_le(
    builder: &mut NcFileBuilder,
    var_id: VariableId,
    dtype: &NcType,
    raw: &[u8],
) -> PyResult<()> {
    macro_rules! set_one {
        ($ty:ty, $n:expr, $conv:expr) => {{
            validate_scalar_le(raw, $n)?;
            let mut arr = [0u8; $n];
            arr.copy_from_slice(raw);
            builder
                .set_variable_fill_value(var_id, $conv(arr))
                .map_err(writer_err_to_py)
        }};
    }
    match dtype {
        NcType::Byte => set_one!(i8, 1, i8::from_le_bytes),
        NcType::UByte => set_one!(u8, 1, u8::from_le_bytes),
        NcType::Short => set_one!(i16, 2, i16::from_le_bytes),
        NcType::UShort => set_one!(u16, 2, u16::from_le_bytes),
        NcType::Int => set_one!(i32, 4, i32::from_le_bytes),
        NcType::UInt => set_one!(u32, 4, u32::from_le_bytes),
        NcType::Int64 => set_one!(i64, 8, i64::from_le_bytes),
        NcType::UInt64 => set_one!(u64, 8, u64::from_le_bytes),
        NcType::Float => set_one!(f32, 4, f32::from_le_bytes),
        NcType::Double => set_one!(f64, 8, f64::from_le_bytes),
        NcType::Enum { base, .. } => set_fill_from_le(builder, var_id, base, raw),
        other => Err(PyValueError::new_err(format!(
            "fill_value_le is not supported for non-primitive type {other:?}"
        ))),
    }
}

fn add_and_write_primitive(
    builder: &mut NcFileBuilder,
    name: &str,
    dims: &[DimensionId],
    dtype: &NcType,
    raw_opt: Option<&[u8]>,
) -> PyResult<VariableId> {
    macro_rules! emit {
        ($ty:ty, $n:expr, $conv:expr) => {{
            let vid = builder
                .add_variable_path::<$ty>(name, dims)
                .map_err(writer_err_to_py)?;
            if let Some(raw) = raw_opt {
                let vals = decode_le_vec::<$ty, $n>(raw, $conv)?;
                builder
                    .write_variable(vid, &vals)
                    .map_err(writer_err_to_py)?;
            }
            Ok(vid)
        }};
    }
    match dtype {
        NcType::Byte => emit!(i8, 1, i8::from_le_bytes),
        NcType::UByte => emit!(u8, 1, u8::from_le_bytes),
        NcType::Short => emit!(i16, 2, i16::from_le_bytes),
        NcType::UShort => emit!(u16, 2, u16::from_le_bytes),
        NcType::Int => emit!(i32, 4, i32::from_le_bytes),
        NcType::UInt => emit!(u32, 4, u32::from_le_bytes),
        NcType::Int64 => emit!(i64, 8, i64::from_le_bytes),
        NcType::UInt64 => emit!(u64, 8, u64::from_le_bytes),
        NcType::Float => emit!(f32, 4, f32::from_le_bytes),
        NcType::Double => emit!(f64, 8, f64::from_le_bytes),
        NcType::Char => {
            let vid = builder
                .add_char_variable_path(name, dims)
                .map_err(writer_err_to_py)?;
            if let Some(raw) = raw_opt {
                builder
                    .write_char_variable(vid, raw)
                    .map_err(writer_err_to_py)?;
            }
            Ok(vid)
        }
        other => Err(PyValueError::new_err(format!(
            "unexpected primitive dtype {other:?}"
        ))),
    }
}

fn parse_quantize_mode(raw: &str) -> PyResult<QuantizeMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bitgroom" => Ok(QuantizeMode::BitGroom),
        "granularbitround" | "granular_bit_round" | "granular_bitround" => {
            Ok(QuantizeMode::GranularBitRound)
        }
        "bitround" | "bit_round" => Ok(QuantizeMode::BitRound),
        other => Err(PyValueError::new_err(format!(
            "unsupported quantize_mode '{other}'"
        ))),
    }
}

fn extract_attr_tuple<'py>(
    item: &Bound<'py, PyAny>,
) -> PyResult<(String, Option<String>, Bound<'py, PyAny>)> {
    let tup = item.cast::<pyo3::types::PyTuple>()?;
    let name: String = tup.get_item(0)?.extract()?;
    let dtype_tag: Option<String> = tup.get_item(1)?.extract()?;
    let value = tup.get_item(2)?;
    Ok((name, dtype_tag, value))
}

pub(crate) fn apply_var_filters_dict(
    builder: &mut NcFileBuilder,
    vid: VariableId,
    dtype: &NcType,
    chunks: Option<&[u64]>,
    vd: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let get_opt = |k: &str| -> PyResult<Option<Bound<'_, PyAny>>> {
        Ok(vd.get_item(k)?.filter(|o| !o.is_none()))
    };
    let raw_shuffle = get_opt("shuffle")?
        .map(|o| o.extract::<bool>())
        .transpose()?
        .unwrap_or(false);
    let raw_deflate = get_opt("deflate_level")?
        .map(|o| o.extract::<u8>())
        .transpose()?;
    let raw_fletcher32 = get_opt("fletcher32")?
        .map(|o| o.extract::<bool>())
        .transpose()?
        .unwrap_or(false);
    let compression = get_opt("compression")?
        .map(|o| o.extract::<String>())
        .transpose()?;
    let complevel = get_opt("complevel")?
        .map(|o| o.extract::<u32>())
        .transpose()?;
    let blosc_shuffle = get_opt("blosc_shuffle")?
        .map(|o| o.extract::<i64>())
        .transpose()?;
    let blocksize = get_opt("blocksize")?
        .map(|o| o.extract::<u32>())
        .transpose()?;
    let raw_extra_filters = get_opt("extra_filters")?
        .map(|o| o.extract::<Vec<(u16, Vec<u32>)>>())
        .transpose()?;
    let deflate_profile = parse_deflate_profile_opt(vd.get_item("deflate_profile")?.as_ref())?;
    let (eff_shuffle, eff_deflate, eff_fletcher32, extra_filters) = resolve_variable_filters(
        compression.as_deref(),
        complevel,
        blosc_shuffle,
        blocksize,
        raw_deflate,
        raw_shuffle,
        raw_fletcher32,
        chunks,
        raw_extra_filters,
        nc_type_filter_elem_size(dtype),
    )?;
    if let Some(dp) = deflate_profile {
        builder
            .set_variable_deflate_profile(vid, dp)
            .map_err(writer_err_to_py)?;
    }
    if let Some(level) = eff_deflate {
        builder
            .set_variable_deflate(vid, Some(level), eff_shuffle)
            .map_err(writer_err_to_py)?;
    } else if eff_shuffle {
        builder
            .set_variable_shuffle(vid, true)
            .map_err(writer_err_to_py)?;
    }
    if eff_fletcher32 {
        builder
            .set_variable_fletcher32(vid, true)
            .map_err(writer_err_to_py)?;
    }
    for flt in extra_filters {
        builder
            .add_variable_filter(vid, flt)
            .map_err(writer_err_to_py)?;
    }
    Ok(())
}

fn add_variable_from_dict(
    builder: &mut NcFileBuilder,
    dim_map: &BTreeMap<String, DimensionId>,
    vd: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let name: String = vd
        .get_item("name")?
        .ok_or_else(|| PyValueError::new_err("variable spec missing 'name'"))?
        .extract()?;
    let dim_names: Vec<String> = vd
        .get_item("dims")?
        .ok_or_else(|| PyValueError::new_err("variable spec missing 'dims'"))?
        .extract()?;
    let mut dim_ids = Vec::with_capacity(dim_names.len());
    for dn in &dim_names {
        let key = dn.trim_matches('/');
        let id = dim_map
            .get(key)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("dimension '{key}' not found")))?;
        dim_ids.push(id);
    }
    let dtype_obj = vd
        .get_item("dtype")?
        .ok_or_else(|| PyValueError::new_err("variable spec missing 'dtype'"))?;
    let dtype = parse_dtype_spec(&dtype_obj)?;
    let data_obj = vd.get_item("data")?.filter(|o| !o.is_none());

    let vid = match &dtype {
        NcType::String => {
            let vid = builder
                .add_string_variable_path(&name, &dim_ids)
                .map_err(writer_err_to_py)?;
            if let Some(obj) = data_obj {
                let strings: Vec<String> = obj.extract()?;
                builder
                    .write_string_variable(vid, &strings)
                    .map_err(writer_err_to_py)?;
            }
            vid
        }
        NcType::Enum { base, .. } => {
            let vid = builder
                .add_user_defined_variable_path(&name, &dim_ids, dtype.clone())
                .map_err(writer_err_to_py)?;
            if let Some(obj) = data_obj {
                if obj.is_instance_of::<PyBytes>()
                    || obj.is_instance_of::<PyByteArray>()
                    || obj.is_instance_of::<PyMemoryView>()
                {
                    let raw = extract_byte_payload(obj.py(), &obj)?;
                    builder
                        .write_user_defined_variable_bytes(vid, raw.as_slice())
                        .map_err(writer_err_to_py)?;
                } else {
                    let ints: Vec<i128> = obj.extract()?;
                    let vals: Vec<NcIntegerValue> = ints
                        .into_iter()
                        .map(|v| parse_int_value(base, v))
                        .collect::<PyResult<_>>()?;
                    builder
                        .write_enum_variable(vid, &vals)
                        .map_err(writer_err_to_py)?;
                }
            }
            vid
        }
        NcType::Opaque { size, .. } => {
            let vid = builder
                .add_user_defined_variable_path(&name, &dim_ids, dtype.clone())
                .map_err(writer_err_to_py)?;
            if let Some(obj) = data_obj {
                let raw = extract_byte_payload(obj.py(), &obj)?;
                let raw_bytes = raw.as_slice();
                let item_len = *size as usize;
                if item_len == 0 || raw_bytes.len() % item_len != 0 {
                    return Err(PyValueError::new_err("opaque payload size mismatch"));
                }
                let items: Vec<&[u8]> = raw_bytes.chunks_exact(item_len).collect();
                builder
                    .write_opaque_variable(vid, &items)
                    .map_err(writer_err_to_py)?;
            }
            vid
        }
        NcType::Compound { .. } => {
            let vid = builder
                .add_user_defined_variable_path(&name, &dim_ids, dtype.clone())
                .map_err(writer_err_to_py)?;
            if let Some(obj) = data_obj {
                let raw = extract_byte_payload(obj.py(), &obj)?;
                builder
                    .write_user_defined_variable_bytes(vid, raw.as_slice())
                    .map_err(writer_err_to_py)?;
            }
            vid
        }
        NcType::VLen { .. } => {
            let vid = builder
                .add_user_defined_variable_path(&name, &dim_ids, dtype.clone())
                .map_err(writer_err_to_py)?;
            if let Some(obj) = data_obj {
                let seqs: Vec<Vec<u8>> = obj.extract()?;
                builder
                    .write_vlen_variable_bytes(vid, &seqs)
                    .map_err(writer_err_to_py)?;
            }
            vid
        }
        _ => {
            let raw_opt = data_obj
                .map(|o| extract_byte_payload(o.py(), &o))
                .transpose()?;
            add_and_write_primitive(
                builder,
                &name,
                &dim_ids,
                &dtype,
                raw_opt.as_ref().map(PyBytePayload::as_slice),
            )?
        }
    };

    if let Some(dt_path) = vd
        .get_item("committed_datatype")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<String>())
        .transpose()?
    {
        builder
            .set_variable_committed_datatype(vid, &dt_path)
            .map_err(writer_err_to_py)?;
    }

    let chunks = vd
        .get_item("chunks")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<Vec<u64>>())
        .transpose()?;
    if let Some(ref cs) = chunks {
        builder
            .set_variable_chunking(vid, cs.clone())
            .map_err(writer_err_to_py)?;
    }
    let endian_str = vd
        .get_item("endian")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<String>())
        .transpose()?;
    if endian_str.is_some() {
        let order = parse_endianness(endian_str.as_deref())?;
        builder
            .set_variable_endianness(vid, order)
            .map_err(writer_err_to_py)?;
    }
    apply_var_filters_dict(builder, vid, &dtype, chunks.as_deref(), vd)?;
    if let Some(true) = vd
        .get_item("no_fill")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<bool>())
        .transpose()?
    {
        builder
            .set_variable_no_fill(vid, true)
            .map_err(writer_err_to_py)?;
    }
    if let Some(fv_le) = vd
        .get_item("fill_value_le")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<Vec<u8>>())
        .transpose()?
    {
        set_fill_from_le(builder, vid, &dtype, &fv_le)?;
    }
    if let Some(digits) = vd
        .get_item("quantize_digits")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<u8>())
        .transpose()?
    {
        let mode_str = vd
            .get_item("quantize_mode")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract::<String>())
            .transpose()?
            .unwrap_or_else(|| "bitgroom".to_string());
        builder
            .set_variable_quantize(
                vid,
                QuantizeConfig::new(parse_quantize_mode(&mode_str)?, digits),
            )
            .map_err(writer_err_to_py)?;
    }
    if let Some(attrs_obj) = vd.get_item("attrs")?.filter(|o| !o.is_none()) {
        for item in attrs_obj.cast::<PyList>()?.iter() {
            let (aname, dt, val) = extract_attr_tuple(&item)?;
            let attr = extract_typed_attr(aname, dt.as_deref(), &val)?;
            builder
                .add_variable_attribute(vid, attr.name, attr.value)
                .map_err(writer_err_to_py)?;
        }
    }
    Ok(name)
}

/// Write a full NetCDF-3/4 dataset (with groups, unlimited dims, typed attrs,
/// UDT variables, chunking, filters, and quantization) from a structured dict.
#[pyfunction]
#[pyo3(signature = (path, spec, *, diskless_bytes=false))]
fn write_nc_dataset_spec<'py>(
    py: Python<'py>,
    path: Option<&str>,
    spec: &Bound<'py, PyDict>,
    diskless_bytes: bool,
) -> PyResult<Py<PyAny>> {
    let format_str: String = spec
        .get_item("format")?
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or_else(|| "NETCDF4".to_string());
    let fmt = parse_write_format(&format_str)?;
    let is_nc4 = matches!(fmt, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic);

    let mut builder = NcFileBuilder::new();
    if let Some(fm) = spec
        .get_item("fill_mode")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<String>())
        .transpose()?
    {
        match fm.as_str() {
            "no_fill" | "nofill" => {
                builder.set_fill_off();
            }
            "fill" => {
                builder.set_fill_on();
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported fill_mode '{other}'"
                )));
            }
        }
    }

    let allow_zero_fixed_dims: bool = spec
        .get_item("allow_zero_fixed_dims")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);

    let mut dim_map: BTreeMap<String, DimensionId> = BTreeMap::new();
    let mut populated_groups: HashSet<String> = HashSet::new();
    if let Some(dims_obj) = spec.get_item("dims")?.filter(|o| !o.is_none()) {
        for item in dims_obj.cast::<PyList>()?.iter() {
            let tup = item.cast::<pyo3::types::PyTuple>()?;
            let dpath: String = tup.get_item(0)?.extract()?;
            let size: u64 = tup.get_item(1)?.extract()?;
            let is_unlim: bool = tup.get_item(2)?.extract()?;
            let key = dpath.trim_matches('/').to_string();
            let id = if is_unlim {
                builder
                    .add_unlimited_dimension_path(&key)
                    .map_err(writer_err_to_py)?
            } else if size == 0 && is_nc4 && allow_zero_fixed_dims {
                builder
                    .add_zero_sized_fixed_dimension_path(&key)
                    .map_err(writer_err_to_py)?
            } else {
                builder
                    .add_dimension_path(&key, size)
                    .map_err(writer_err_to_py)?
            };
            if let Some((parent, _)) = key.rsplit_once('/') {
                populated_groups.insert(parent.to_string());
            }
            dim_map.insert(key, id);
        }
    }

    if let Some(attrs_obj) = spec.get_item("attrs")?.filter(|o| !o.is_none()) {
        for item in attrs_obj.cast::<PyList>()?.iter() {
            let tup = item.cast::<pyo3::types::PyTuple>()?;
            let gpath: String = tup.get_item(0)?.extract()?;
            let aname: String = tup.get_item(1)?.extract()?;
            let dt: Option<String> = tup.get_item(2)?.extract()?;
            let val = tup.get_item(3)?;
            let attr = extract_typed_attr(aname, dt.as_deref(), &val)?;
            let gkey = gpath.trim_matches('/');
            if gkey.is_empty() {
                builder
                    .add_attribute(attr.name, attr.value)
                    .map_err(writer_err_to_py)?;
            } else {
                builder
                    .add_group_attribute(gkey, attr.name, attr.value)
                    .map_err(writer_err_to_py)?;
                populated_groups.insert(gkey.to_string());
            }
        }
    }

    if let Some(dp) = parse_deflate_profile_opt(spec.get_item("deflate_profile")?.as_ref())? {
        builder.set_deflate_profile(dp);
    }

    if let Some(committed_obj) = spec.get_item("committed_types")?.filter(|o| !o.is_none()) {
        for item in committed_obj.cast::<PyList>()?.iter() {
            let tup = item.cast::<pyo3::types::PyTuple>()?;
            let dt_path: String = tup.get_item(0)?.extract()?;
            let dt_spec = tup.get_item(1)?;
            let dt = parse_dtype_spec(&dt_spec)?;
            let key = dt_path.trim_matches('/').to_string();
            builder
                .commit_datatype_path(&key, dt)
                .map_err(writer_err_to_py)?;
            if let Some((parent, _)) = key.rsplit_once('/') {
                populated_groups.insert(parent.to_string());
            }
        }
    }

    if let Some(vars_obj) = spec.get_item("vars")?.filter(|o| !o.is_none()) {
        for item in vars_obj.cast::<PyList>()?.iter() {
            let vname = add_variable_from_dict(&mut builder, &dim_map, item.cast::<PyDict>()?)?;
            if let Some((parent, _)) = vname.trim_matches('/').rsplit_once('/') {
                populated_groups.insert(parent.to_string());
            }
        }
    }

    let empty_groups: Vec<String> = match spec.get_item("groups")?.filter(|o| !o.is_none()) {
        Some(obj) => obj
            .extract::<Vec<String>>()?
            .into_iter()
            .map(|g| g.trim_matches('/').to_string())
            .filter(|g| !g.is_empty() && !populated_groups.contains(g))
            .collect(),
        None => Vec::new(),
    };

    let profile_name: Option<String> = spec
        .get_item("profile")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;
    let verify_on_close_opt: Option<bool> = spec
        .get_item("verify_on_close")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;
    let atomic: bool = spec
        .get_item("atomic")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(true);
    let exclusive: bool = spec
        .get_item("exclusive")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);
    let cloud_optimized: bool = spec
        .get_item("cloud_optimized")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?
        .unwrap_or(false);
    let file_space_page_size: Option<u64> = spec
        .get_item("file_space_page_size")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;
    let userblock_size: Option<u64> = spec
        .get_item("userblock_size")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract())
        .transpose()?;

    if let Some(ub) = userblock_size {
        builder.set_userblock_size(ub).map_err(writer_err_to_py)?;
    }
    if let Some(links_obj) = spec.get_item("links")?.filter(|o| !o.is_none()) {
        for item in links_obj.cast::<PyList>()?.iter() {
            let tup = item.cast::<pyo3::types::PyTuple>()?;
            let kind: String = tup.get_item(0)?.extract()?;
            let link_path: String = tup.get_item(1)?.extract()?;
            let target_path: String = tup.get_item(2)?.extract()?;
            let external_file: Option<String> = tup.get_item(3)?.extract()?;
            let link =
                parse_link_builder(&kind, &link_path, &target_path, external_file.as_deref())?;
            builder.add_link(link).map_err(writer_err_to_py)?;
        }
    }

    if cloud_optimized {
        builder.set_cloud_optimized(true);
    }
    if let Some(page_size) = file_space_page_size {
        builder
            .set_file_space_page_size(page_size)
            .map_err(writer_err_to_py)?;
    }
    if let Some(pname) = profile_name {
        let mut prof = NcArchivalProfile::from_name(&pname).map_err(writer_err_to_py)?;
        if let Some(v) = verify_on_close_opt {
            prof = prof.with_verify_on_close(v);
        }
        builder.set_archival_profile(Some(prof));
        if !empty_groups.is_empty() {
            return Err(PyValueError::new_err(
                "archival profile 'archival_nc4_classic' forbids HDF5 subgroups",
            ));
        }
    } else if let Some(v) = verify_on_close_opt {
        builder.set_verify_on_close(v);
    }

    let opts = NcWriteOptions { format: fmt };
    if diskless_bytes {
        let (_written_fmt, mut bytes) =
            detach_scoped(py, None, move || builder.to_vec(opts)).map_err(writer_err_to_py)?;
        if is_nc4 && !empty_groups.is_empty() {
            let mut app =
                Nc4Appender::open(std::io::Cursor::new(&mut bytes)).map_err(writer_err_to_py)?;
            for g in &empty_groups {
                app.create_group(g).map_err(writer_err_to_py)?;
            }
            let _ = app.finish().map_err(writer_err_to_py)?;
        }
        return Ok(PyBytes::new(py, &bytes).into_any().unbind());
    }

    let out_path = path
        .ok_or_else(|| PyValueError::new_err("output path is required when diskless_bytes=False"))?
        .to_string();
    let out_path_ret = out_path.clone();
    if empty_groups.is_empty() {
        detach_scoped(py, None, move || -> netcdf_ops::writer::Result<()> {
            let target = std::path::Path::new(&out_path);
            crate::batch_manifest::invalidate_shared_cache_path(target);
            if exclusive {
                let _ = builder.write_path_exclusive(&out_path, opts, atomic)?;
            } else {
                let _ = builder.write_path(&out_path, opts, atomic)?;
            }
            crate::batch_manifest::invalidate_shared_cache_path(target);
            Ok(())
        })
        .map_err(writer_err_to_py)?;
        return Ok(out_path_ret.into_pyobject(py)?.into_any().unbind());
    }

    detach_scoped(py, None, move || -> netcdf_ops::writer::Result<()> {
        let target = std::path::Path::new(&out_path);
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        std::fs::create_dir_all(parent)?;
        let verify = builder.effective_verify_on_close();
        if !atomic {
            crate::batch_manifest::invalidate_shared_cache_path(target);
            let mut open_opts = std::fs::OpenOptions::new();
            open_opts.read(true).write(true);
            if exclusive {
                open_opts.create_new(true);
            } else {
                open_opts.create(true).truncate(true);
            }
            let file = open_opts.open(target)?;
            let mut excl_guard = if exclusive {
                Some(FileCleanupGuard::new(target))
            } else {
                None
            };
            let _written = builder.write_seek(file, opts)?;
            if is_nc4 {
                let mut app = Nc4Appender::open_path(target)?;
                for g in &empty_groups {
                    app.create_group(g)?;
                }
                if verify {
                    let _ = app.finish_verified()?;
                } else {
                    let _ = app.finish()?;
                }
            }
            if let Some(ref mut g) = excl_guard {
                g.committed = true;
            }
            crate::batch_manifest::invalidate_shared_cache_path(target);
            return Ok(());
        }
        let stem = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let tmp_path = unique_temp_path(parent, stem, ".tmp");
        let mut guard = FileCleanupGuard::new(&tmp_path);

        let file = File::create(&tmp_path)?;
        let _written = builder.write_seek(file, opts)?;
        if is_nc4 && !empty_groups.is_empty() {
            let mut app = Nc4Appender::open_path(&tmp_path)?;
            for g in &empty_groups {
                app.create_group(g)?;
            }
            if verify {
                let _ = app.finish_verified()?;
            } else {
                let _ = app.finish()?;
            }
        }
        let synced = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp_path)?;
        synced.sync_all()?;
        drop(synced);

        crate::batch_manifest::invalidate_shared_cache_path(target);
        if exclusive {
            publish_exclusive_temp_file(&tmp_path, target)?;
        } else {
            replace_file_with_retry(&tmp_path, target, AtomicReplacePolicy::default())?;
        }
        crate::batch_manifest::invalidate_shared_cache_path(target);
        guard.committed = true;
        Ok(())
    })
    .map_err(writer_err_to_py)?;
    Ok(out_path_ret.into_pyobject(py)?.into_any().unbind())
}

fn decode_fill_attr_from_le(dtype: &NcType, raw: &[u8]) -> PyResult<Option<NcAttrValue>> {
    macro_rules! one {
        ($ty:ty, $n:expr, $conv:expr, $var:ident) => {{
            validate_scalar_le(raw, $n)?;
            let mut arr = [0u8; $n];
            arr.copy_from_slice(raw);
            Ok(Some(NcAttrValue::$var(vec![$conv(arr)])))
        }};
    }
    match dtype {
        NcType::Byte => one!(i8, 1, i8::from_le_bytes, Bytes),
        NcType::UByte => one!(u8, 1, u8::from_le_bytes, UBytes),
        NcType::Short => one!(i16, 2, i16::from_le_bytes, Shorts),
        NcType::UShort => one!(u16, 2, u16::from_le_bytes, UShorts),
        NcType::Int => one!(i32, 4, i32::from_le_bytes, Ints),
        NcType::UInt => one!(u32, 4, u32::from_le_bytes, UInts),
        NcType::Int64 => one!(i64, 8, i64::from_le_bytes, Int64s),
        NcType::UInt64 => one!(u64, 8, u64::from_le_bytes, UInt64s),
        NcType::Float => one!(f32, 4, f32::from_le_bytes, Floats),
        NcType::Double => one!(f64, 8, f64::from_le_bytes, Doubles),
        NcType::Enum { base, .. } => decode_fill_attr_from_le(base, raw),
        _ => Ok(None),
    }
}

struct QuantizeState {
    dtype: NcType,
    config: QuantizeConfig,
    exempt_f32: Vec<u32>,
    exempt_f64: Vec<u64>,
}

impl QuantizeState {
    fn new(
        dtype: &NcType,
        config: QuantizeConfig,
        no_fill: bool,
        fill_value_le: Option<&[u8]>,
        attrs: &[NcAttribute],
    ) -> PyResult<Self> {
        let mut exempt_f32 = Vec::new();
        let mut exempt_f64 = Vec::new();
        match dtype {
            NcType::Float => {
                config
                    .validate(QuantizeFloatType::F32)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                if let Some(raw) = fill_value_le {
                    if let Ok(arr) = <[u8; 4]>::try_from(raw) {
                        exempt_f32.push(f32::from_le_bytes(arr).to_bits());
                    }
                } else if !no_fill {
                    exempt_f32.push(NC_FILL_FLOAT.to_bits());
                }
                for attr in attrs {
                    if attr.name == "_FillValue" || attr.name == "missing_value" {
                        match &attr.value {
                            NcAttrValue::Floats(vals) => {
                                exempt_f32.extend(vals.iter().map(|v| v.to_bits()));
                            }
                            NcAttrValue::Doubles(vals) => {
                                exempt_f32.extend(vals.iter().map(|v| (*v as f32).to_bits()));
                            }
                            _ => {}
                        }
                    }
                }
            }
            NcType::Double => {
                config
                    .validate(QuantizeFloatType::F64)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                if let Some(raw) = fill_value_le {
                    if let Ok(arr) = <[u8; 8]>::try_from(raw) {
                        exempt_f64.push(f64::from_le_bytes(arr).to_bits());
                    }
                } else if !no_fill {
                    exempt_f64.push(NC_FILL_DOUBLE.to_bits());
                }
                for attr in attrs {
                    if attr.name == "_FillValue" || attr.name == "missing_value" {
                        match &attr.value {
                            NcAttrValue::Doubles(vals) => {
                                exempt_f64.extend(vals.iter().map(|v| v.to_bits()));
                            }
                            NcAttrValue::Floats(vals) => {
                                exempt_f64.extend(vals.iter().map(|v| f64::from(*v).to_bits()));
                            }
                            _ => {}
                        }
                    }
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "quantization requires float or double variable, got {other:?}"
                )));
            }
        }
        Ok(Self {
            dtype: dtype.clone(),
            config,
            exempt_f32,
            exempt_f64,
        })
    }

    fn apply_slab(
        &self,
        le_bytes: &mut [u8],
        full_shape: &[u64],
        origin: &[u64],
        slab_shape: &[u64],
    ) -> PyResult<()> {
        quantize_slab_le_in_place(
            &self.dtype,
            &self.config,
            &self.exempt_f32,
            &self.exempt_f64,
            le_bytes,
            full_shape,
            origin,
            slab_shape,
        )
        .map_err(writer_err_to_py)
    }

    fn apply(&self, le_bytes: &mut [u8], element_offset: u64) -> PyResult<()> {
        let origin = [element_offset];
        let slab = [u64::try_from(le_bytes.len()).unwrap_or(0)];
        self.apply_slab(le_bytes, &slab, &origin, &slab)
    }
}

fn parse_link_builder(
    kind: &str,
    link_path: &str,
    target_path: &str,
    external_file: Option<&str>,
) -> PyResult<LinkBuilder> {
    let lp = link_path.trim_start_matches('/');
    match kind {
        "hard" => Ok(LinkBuilder::hard(lp, target_path.trim_start_matches('/'))),
        "soft" => Ok(LinkBuilder::soft(lp, target_path)),
        "external" => {
            let fname = external_file.ok_or_else(|| {
                PyValueError::new_err("external link requires non-empty external_file")
            })?;
            Ok(LinkBuilder::external(lp, fname, target_path))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported HDF5 link kind '{other}'"
        ))),
    }
}

enum EditorBackend {
    Standard(Nc4Appender<File>),
    Swmr(Nc4SwmrWriter),
}

impl EditorBackend {
    fn as_appender(&self) -> &Nc4Appender<File> {
        match self {
            Self::Standard(app) => app,
            Self::Swmr(swmr) => swmr.appender(),
        }
    }

    fn as_appender_mut(&mut self) -> &mut Nc4Appender<File> {
        match self {
            Self::Standard(app) => app,
            Self::Swmr(swmr) => swmr.appender_mut(),
        }
    }
}

struct EditorInner {
    path: String,
    backend: Option<EditorBackend>,
    quantized: BTreeMap<String, QuantizeState>,
}

/// In-place NetCDF-4 editor wrapping `Nc4Appender` or `Nc4SwmrWriter` for
/// `mode="r+"` / `mode="a"` / SWMR updates without rewriting untouched chunks.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct Nc4Editor {
    inner: Mutex<EditorInner>,
}

impl Nc4Editor {
    fn with_editor_detached<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Nc4Appender<File>, &mut BTreeMap<String, QuantizeState>) -> PyResult<R>
            + Send,
    ) -> PyResult<R> {
        crate::ffi_detach::detach_serial(py, || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
            let EditorInner {
                backend, quantized, ..
            } = &mut *guard;
            let app = backend
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("Nc4Editor is closed"))?
                .as_appender_mut();
            f(app, quantized)
        })
    }

    fn with_appender_detached<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Nc4Appender<File>) -> PyResult<R> + Send,
    ) -> PyResult<R> {
        self.with_editor_detached(py, |app, _q| f(app))
    }
}

fn extract_quantize_precision(val: &NcAttrValue) -> Option<u8> {
    match val {
        NcAttrValue::Bytes(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::UBytes(v) => v.first().copied(),
        NcAttrValue::Shorts(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::UShorts(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::Ints(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::UInts(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::Int64s(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::UInt64s(v) => v.first().and_then(|&x| u8::try_from(x).ok()),
        NcAttrValue::Chars(_)
        | NcAttrValue::Floats(_)
        | NcAttrValue::Doubles(_)
        | NcAttrValue::Strings(_)
        | NcAttrValue::UserDefined { .. } => None,
    }
}

fn extract_var_quantize_spec(attrs: &[NcAttribute]) -> Option<(QuantizeMode, u8)> {
    for mode in [
        QuantizeMode::BitGroom,
        QuantizeMode::GranularBitRound,
        QuantizeMode::BitRound,
    ] {
        let attr_name = mode.netcdf_attr_name();
        if let Some(attr) = attrs.iter().find(|a| a.name == attr_name) {
            if let Some(precision) = extract_quantize_precision(&attr.value) {
                return Some((mode, precision));
            }
        }
    }
    None
}

fn collect_quantized_from_group(
    group: &netcdf_core::NcGroup,
    prefix: &str,
    out: &mut BTreeMap<String, QuantizeState>,
) {
    for var in &group.variables {
        if !matches!(var.dtype, NcType::Float | NcType::Double) {
            continue;
        }
        let Some((mode, precision)) = extract_var_quantize_spec(&var.attributes) else {
            continue;
        };
        let cfg = QuantizeConfig::new(mode, precision);
        if let Ok(state) = QuantizeState::new(&var.dtype, cfg, false, None, &var.attributes) {
            let leaf = var.name.trim_matches('/');
            let key = if prefix.is_empty() {
                leaf.to_string()
            } else {
                format!("{prefix}/{leaf}")
            };
            out.insert(key, state);
        }
    }
    for child in &group.groups {
        let child_name = child.name.trim_matches('/');
        let child_prefix = if prefix.is_empty() {
            child_name.to_string()
        } else {
            format!("{prefix}/{child_name}")
        };
        collect_quantized_from_group(child, &child_prefix, out);
    }
}

fn reconstruct_quantized_states(
    app: &mut Nc4Appender<File>,
) -> PyResult<BTreeMap<String, QuantizeState>> {
    let storage = app.open_reader_storage().map_err(writer_err_to_py)?;
    let nc = netcdf_reader::NcFile::from_storage(storage).map_err(crate::nc_err_to_py)?;
    let root = nc.root_group().map_err(crate::nc_err_to_py)?;
    let mut quantized = BTreeMap::new();
    collect_quantized_from_group(root, "", &mut quantized);
    Ok(quantized)
}

fn open_swmr_writer(path: &str) -> PyResult<Nc4SwmrWriter> {
    let mut swmr_writer = Nc4SwmrWriter::open(path).map_err(writer_err_to_py)?;
    if swmr_writer.appender().superblock_version() == 2 {
        swmr_writer
            .appender_mut()
            .promote_superblock_v2_to_v3()
            .map_err(writer_err_to_py)?;
    }
    swmr_writer.enter_swmr_write().map_err(writer_err_to_py)?;
    Ok(swmr_writer)
}

struct FileCleanupGuard<'a> {
    path: &'a std::path::Path,
    committed: bool,
}

impl<'a> FileCleanupGuard<'a> {
    fn new(path: &'a std::path::Path) -> Self {
        Self {
            path,
            committed: false,
        }
    }
}

impl Drop for FileCleanupGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

fn initialize_empty_nc4_file(
    target: &std::path::Path,
    fmt: NcWriteFormat,
    clobber: bool,
) -> PyResult<()> {
    let builder = NcFileBuilder::new();
    let (_written_fmt, bytes) = builder
        .to_vec(NcWriteOptions { format: fmt })
        .map_err(writer_err_to_py)?;
    if !clobber {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(target)
            .map_err(|e| {
                io_err_to_py(&e, format!("failed to create '{}': {e}", target.display()))
            })?;
        let mut guard = FileCleanupGuard::new(target);
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| {
                io_err_to_py(
                    &e,
                    format!("failed to initialize '{}': {e}", target.display()),
                )
            })?;
        drop(file);
        crate::batch_manifest::invalidate_shared_cache_path(target);
        guard.committed = true;
        return Ok(());
    }
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let stem = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let tmp_path = unique_temp_path(parent, stem, ".tmp");
    let mut guard = FileCleanupGuard::new(&tmp_path);
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .map_err(|e| {
            io_err_to_py(
                &e,
                format!("failed to create temp file '{}': {e}", tmp_path.display()),
            )
        })?;
    file.write_all(&bytes)
        .and_then(|()| file.sync_all())
        .map_err(|e| {
            io_err_to_py(
                &e,
                format!("failed to initialize '{}': {e}", target.display()),
            )
        })?;
    drop(file);
    crate::batch_manifest::invalidate_shared_cache_path(target);
    replace_file_with_retry(&tmp_path, target, AtomicReplacePolicy::default())
        .map_err(|e| io_err_to_py(&e, format!("failed to replace '{}': {e}", target.display())))?;
    crate::batch_manifest::invalidate_shared_cache_path(target);
    guard.committed = true;
    Ok(())
}

#[pymethods]
impl Nc4Editor {
    #[staticmethod]
    #[pyo3(signature = (path, *, format="NETCDF4", clobber=true, swmr=false))]
    fn create(
        py: Python<'_>,
        path: &str,
        format: &str,
        clobber: bool,
        swmr: bool,
    ) -> PyResult<Self> {
        let fmt = parse_write_format(format)?;
        if !matches!(fmt, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic) {
            return Err(PyValueError::new_err(format!(
                "Nc4Editor.create requires NETCDF4 or NETCDF4_CLASSIC, got '{format}'"
            )));
        }
        let path_owned = path.to_string();
        let backend = crate::ffi_detach::detach_serial(py, || {
            let target = std::path::Path::new(path);
            initialize_empty_nc4_file(target, fmt, clobber)?;
            let backend = if swmr {
                EditorBackend::Swmr(open_swmr_writer(path)?)
            } else {
                EditorBackend::Standard(Nc4Appender::open_path(path).map_err(writer_err_to_py)?)
            };
            Ok::<_, PyErr>(backend)
        })?;
        Ok(Self {
            inner: Mutex::new(EditorInner {
                path: path_owned,
                backend: Some(backend),
                quantized: BTreeMap::new(),
            }),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, *, swmr=false))]
    fn open(py: Python<'_>, path: &str, swmr: bool) -> PyResult<Self> {
        crate::exceptions::ensure_not_hdf4(std::path::Path::new(path))?;
        let path_owned = path.to_string();
        let (backend, quantized) = crate::ffi_detach::detach_serial(py, || {
            let mut backend = if swmr {
                EditorBackend::Swmr(open_swmr_writer(path)?)
            } else {
                EditorBackend::Standard(Nc4Appender::open_path(path).map_err(writer_err_to_py)?)
            };
            let quantized = reconstruct_quantized_states(backend.as_appender_mut())?;
            Ok::<_, PyErr>((backend, quantized))
        })?;
        Ok(Self {
            inner: Mutex::new(EditorInner {
                path: path_owned,
                backend: Some(backend),
                quantized,
            }),
        })
    }

    fn create_group(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        self.with_appender_detached(py, |app| app.create_group(path).map_err(writer_err_to_py))
    }

    #[pyo3(signature = (name, size, is_unlimited=false))]
    fn add_dimension(
        &self,
        py: Python<'_>,
        name: &str,
        size: u64,
        is_unlimited: bool,
    ) -> PyResult<()> {
        self.with_appender_detached(py, |app| {
            app.add_dimension(name, size, is_unlimited)
                .map_err(writer_err_to_py)
        })
    }

    #[pyo3(signature = (
        name,
        dim_names,
        dtype_spec,
        *,
        raw_le_bytes=None,
        chunks=None,
        deflate_level=None,
        shuffle=false,
        fletcher32=false,
        no_fill=false,
        fill_value_le=None,
        quantize_digits=None,
        quantize_mode=None,
        attrs=None,
        compression=None,
        complevel=None,
        blosc_shuffle=None,
        blocksize=None,
        endian=None,
        deflate_profile=None,
        auto_chunk=false,
        committed_datatype=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors AppendVariableSpec fields for in-place NetCDF-4 variable creation"
    )]
    fn add_variable(
        &self,
        py: Python<'_>,
        name: &str,
        dim_names: Vec<String>,
        dtype_spec: &Bound<'_, PyAny>,
        raw_le_bytes: Option<Bound<'_, PyAny>>,
        chunks: Option<Vec<u64>>,
        deflate_level: Option<u8>,
        shuffle: bool,
        fletcher32: bool,
        no_fill: bool,
        fill_value_le: Option<Vec<u8>>,
        quantize_digits: Option<u8>,
        quantize_mode: Option<&str>,
        attrs: Option<&Bound<'_, PyList>>,
        compression: Option<&str>,
        complevel: Option<u32>,
        blosc_shuffle: Option<i64>,
        blocksize: Option<u32>,
        endian: Option<&str>,
        deflate_profile: Option<&Bound<'_, PyAny>>,
        auto_chunk: bool,
        committed_datatype: Option<String>,
    ) -> PyResult<()> {
        let dtype = parse_dtype_spec(dtype_spec)?;
        let endianness = parse_endianness(endian)?;
        let parsed_deflate_profile: Option<DeflateProfile> =
            parse_deflate_profile_opt(deflate_profile)?;
        let (eff_shuffle, eff_deflate, eff_fletcher32, extra_filters) = resolve_variable_filters(
            compression,
            complevel,
            blosc_shuffle,
            blocksize,
            deflate_level,
            shuffle,
            fletcher32,
            chunks.as_deref(),
            None,
            nc_type_filter_elem_size(&dtype),
        )?;
        let mut parsed_attrs = Vec::new();
        if let Some(list) = attrs {
            for item in list.iter() {
                let (aname, dt, val) = extract_attr_tuple(&item)?;
                parsed_attrs.push(extract_typed_attr(aname, dt.as_deref(), &val)?);
            }
        }
        if let Some(raw) = fill_value_le.as_deref() {
            if !parsed_attrs.iter().any(|a| a.name == "_FillValue") {
                if let Some(fv_attr) = decode_fill_attr_from_le(&dtype, raw)? {
                    parsed_attrs.push(NcAttribute {
                        name: "_FillValue".to_string(),
                        value: fv_attr,
                    });
                }
            }
        }
        let qstate = if let Some(digits) = quantize_digits {
            let mode = parse_quantize_mode(quantize_mode.unwrap_or("bitgroom"))?;
            let qcfg = QuantizeConfig::new(mode, digits);
            let st = QuantizeState::new(
                &dtype,
                qcfg,
                no_fill,
                fill_value_le.as_deref(),
                &parsed_attrs,
            )?;
            let attr_name = mode.netcdf_attr_name();
            if !parsed_attrs.iter().any(|a| a.name == attr_name) {
                parsed_attrs.push(NcAttribute {
                    name: attr_name.to_string(),
                    value: NcAttrValue::Ints(vec![i32::from(digits)]),
                });
            }
            Some(st)
        } else {
            None
        };
        let mut init_bytes = raw_le_bytes
            .as_ref()
            .filter(|o| !o.is_none())
            .map(|o| extract_byte_payload(py, o))
            .transpose()?;
        if let (Some(st), Some(buf)) = (&qstate, init_bytes.as_mut()) {
            st.apply(buf.as_mut_slice(), 0)?;
        }
        let spec = AppendVariableSpec {
            name: name.to_string(),
            dim_names,
            dtype,
            chunk_shape: chunks,
            shuffle: eff_shuffle,
            deflate_level: eff_deflate,
            fletcher32: eff_fletcher32,
            fill_mode: if no_fill {
                NcFillMode::NoFill
            } else {
                NcFillMode::Fill
            },
            fill_time: None,
            fill_value_le,
            committed_datatype,
            attributes: parsed_attrs,
        };
        let qkey = name.trim_matches('/').to_string();
        let init_slice = init_bytes.as_ref().map(PyBytePayload::as_slice);
        self.with_editor_detached(py, move |app, quantized| {
            app.add_variable_raw_le_with_auto_chunk(
                &spec,
                init_slice,
                &extra_filters,
                endianness,
                parsed_deflate_profile,
                auto_chunk,
            )
            .map_err(writer_err_to_py)?;
            if let Some(st) = qstate {
                quantized.insert(qkey, st);
            }
            Ok(())
        })
    }

    #[pyo3(signature = (path, dtype_spec))]
    fn commit_datatype(
        &self,
        py: Python<'_>,
        path: &str,
        dtype_spec: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dtype = parse_dtype_spec(dtype_spec)?;
        let path_owned = path.to_string();
        self.with_appender_detached(py, move |app| {
            app.commit_datatype_path(&path_owned, dtype)
                .map_err(writer_err_to_py)
        })
    }

    fn write_region(
        &self,
        py: Python<'_>,
        name: &str,
        dtype_spec: &Bound<'_, PyAny>,
        origin: Vec<u64>,
        shape: Vec<u64>,
        raw_le_bytes: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut payload = extract_byte_payload(py, raw_le_bytes)?;
        let payload_ref = &mut payload;
        let dtype = parse_dtype_spec(dtype_spec)?;
        let qkey = name.trim_matches('/').to_string();
        self.with_editor_detached(py, move |app, quantized| {
            if let Some(st) = quantized.get(&qkey) {
                let mut full_shape = app.variable_shape(name).map_err(writer_err_to_py)?;
                for ((fs, &o), &s) in full_shape.iter_mut().zip(&origin).zip(&shape) {
                    *fs = (*fs).max(o.saturating_add(s));
                }
                st.apply_slab(payload_ref.as_mut_slice(), &full_shape, &origin, &shape)?;
            }
            app.write_region_bytes(name, dtype, &origin, &shape, payload_ref.as_slice())
                .map_err(writer_err_to_py)
        })
    }

    fn write_vlen_region(
        &self,
        py: Python<'_>,
        name: &str,
        dtype_spec: &Bound<'_, PyAny>,
        origin: Vec<u64>,
        shape: Vec<u64>,
        payloads: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dtype = parse_dtype_spec(dtype_spec)?;
        match dtype {
            NcType::String => {
                let strings: Vec<String> = payloads.extract()?;
                self.with_appender_detached(py, move |app| {
                    app.write_string_region(name, &origin, &shape, &strings)
                        .map_err(writer_err_to_py)
                })
            }
            NcType::VLen { .. } => {
                let seqs: Vec<Vec<u8>> = payloads.extract()?;
                self.with_appender_detached(py, move |app| {
                    app.write_vlen_region(name, dtype, &origin, &shape, &seqs)
                        .map_err(writer_err_to_py)
                })
            }
            other => Err(PyValueError::new_err(format!(
                "write_vlen_region expects string or vlen dtype, got {other:?}"
            ))),
        }
    }

    fn rename_dimension(&self, py: Python<'_>, old_name: &str, new_name: &str) -> PyResult<()> {
        let old_key = old_name.trim_matches('/');
        let new_key = new_name.trim_matches('/');
        self.with_editor_detached(py, |app, quantized| {
            let had_old_var = app.variable_names().iter().any(|v| v == old_key);
            app.rename_dimension(old_name, new_name)
                .map_err(writer_err_to_py)?;
            if had_old_var && !app.variable_names().iter().any(|v| v == old_key) {
                rekey_quantized_prefix(quantized, old_key, new_key);
            }
            Ok(())
        })
    }

    fn rename_variable(&self, py: Python<'_>, old_path: &str, new_path: &str) -> PyResult<()> {
        let old_key = old_path.trim_matches('/');
        let new_key = new_path.trim_matches('/');
        self.with_editor_detached(py, |app, quantized| {
            app.rename_variable(old_path, new_path)
                .map_err(writer_err_to_py)?;
            if let Some(st) = quantized.remove(old_key) {
                quantized.insert(new_key.to_string(), st);
            }
            Ok(())
        })
    }

    fn rename_group(&self, py: Python<'_>, old_path: &str, new_path: &str) -> PyResult<()> {
        let old_key = old_path.trim_matches('/');
        let new_key = new_path.trim_matches('/');
        self.with_editor_detached(py, |app, quantized| {
            app.rename_group(old_path, new_path)
                .map_err(writer_err_to_py)?;
            rekey_quantized_prefix(quantized, old_key, new_key);
            Ok(())
        })
    }

    fn variable_dtype_spec(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let nc_type = self.with_appender_detached(py, |app| {
            app.variable_nc_type(name).map_err(writer_err_to_py)
        })?;
        nc_type_to_py_spec(py, &nc_type)
    }

    fn append_along_dim(
        &self,
        py: Python<'_>,
        dim_name: &str,
        count: u64,
        entries: Vec<(String, Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    ) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(entries.len());
        for (vname, dt_obj, raw_obj) in entries {
            parsed.push((
                vname,
                parse_dtype_spec(&dt_obj)?,
                extract_byte_payload(py, &raw_obj)?,
            ));
        }
        let parsed_ref = &mut parsed;
        self.with_editor_detached(py, move |app, quantized| {
            for (vname, _dt, raw) in parsed_ref.iter_mut() {
                let qkey = vname.trim_matches('/');
                if let Some(st) = quantized.get(qkey) {
                    let (full_shape, origin, slab_shape) = app
                        .variable_append_geometry(vname, dim_name, count)
                        .map_err(writer_err_to_py)?;
                    st.apply_slab(raw.as_mut_slice(), &full_shape, &origin, &slab_shape)?;
                }
            }
            let slices: Vec<AppendVarSlice<'_>> = parsed_ref
                .iter()
                .map(|(vname, dt, raw)| {
                    AppendVarSlice::from_le_bytes(vname, dt.clone(), raw.as_slice())
                })
                .collect();
            app.append_along_dim(dim_name, count, &slices)
                .map_err(writer_err_to_py)
        })
    }

    #[pyo3(signature = (name, profile=None))]
    fn set_variable_deflate_profile(
        &self,
        py: Python<'_>,
        name: &str,
        profile: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let dp = parse_deflate_profile_opt(profile)?.unwrap_or_default();
        self.with_appender_detached(py, |app| {
            app.set_variable_deflate_profile(name, dp)
                .map_err(writer_err_to_py)
        })
    }

    #[pyo3(signature = (path, name, value, dtype_tag=None))]
    fn set_attribute(
        &self,
        py: Python<'_>,
        path: &str,
        name: &str,
        value: &Bound<'_, PyAny>,
        dtype_tag: Option<&str>,
    ) -> PyResult<()> {
        let attr = extract_typed_attr(name.to_string(), dtype_tag, value)?;
        let target = Some(path).filter(|p| !p.trim_matches('/').is_empty());
        self.with_appender_detached(py, move |app| {
            app.set_attribute(target, &attr).map_err(writer_err_to_py)
        })
    }

    fn delete_attribute(&self, py: Python<'_>, path: &str, name: &str) -> PyResult<bool> {
        let target = Some(path).filter(|p| !p.trim_matches('/').is_empty());
        self.with_appender_detached(py, |app| {
            app.delete_attribute(target, name).map_err(writer_err_to_py)
        })
    }

    fn dimension_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with_appender_detached(py, |app| Ok(app.dimension_names()))
    }

    fn dimension_size(&self, py: Python<'_>, name: &str) -> PyResult<u64> {
        self.with_appender_detached(py, |app| app.dimension_size(name).map_err(writer_err_to_py))
    }

    fn variable_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with_appender_detached(py, |app| Ok(app.variable_names()))
    }

    fn variable_shape(&self, py: Python<'_>, name: &str) -> PyResult<Vec<u64>> {
        self.with_appender_detached(py, |app| app.variable_shape(name).map_err(writer_err_to_py))
    }

    fn variable_dimensions(&self, py: Python<'_>, name: &str) -> PyResult<Vec<String>> {
        self.with_appender_detached(py, |app| {
            app.variable_dimensions(name).map_err(writer_err_to_py)
        })
    }

    #[pyo3(signature = (kind, link_path, target_path, external_file=None))]
    fn add_link(
        &self,
        py: Python<'_>,
        kind: &str,
        link_path: &str,
        target_path: &str,
        external_file: Option<&str>,
    ) -> PyResult<()> {
        let link = parse_link_builder(kind, link_path, target_path, external_file)?;
        self.with_appender_detached(py, move |app| app.add_link(&link).map_err(writer_err_to_py))
    }

    fn resize_dataset(&self, py: Python<'_>, name: &str, new_shape: Vec<u64>) -> PyResult<()> {
        self.with_appender_detached(py, move |app| {
            app.resize_dataset_shape(name, &new_shape)
                .map_err(writer_err_to_py)
        })
    }

    fn enter_swmr_write(&self, py: Python<'_>) -> PyResult<()> {
        crate::ffi_detach::detach_serial(py, || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
            let already_swmr = match guard.backend.as_ref() {
                Some(EditorBackend::Swmr(w)) => w.is_swmr_active(),
                Some(EditorBackend::Standard(_)) => false,
                None => return Err(PyRuntimeError::new_err("Nc4Editor is closed")),
            };
            if already_swmr {
                return Ok(());
            }
            if let Some(EditorBackend::Standard(app)) = guard.backend.take() {
                let _ = app.finish().map_err(writer_err_to_py)?;
            }
            let swmr_writer = open_swmr_writer(&guard.path)?;
            guard.backend = Some(EditorBackend::Swmr(swmr_writer));
            Ok(())
        })
    }

    fn swmr_flush(&self, py: Python<'_>) -> PyResult<()> {
        crate::ffi_detach::detach_serial(py, || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
            let path = guard.path.clone();
            let res = match guard
                .backend
                .as_mut()
                .ok_or_else(|| PyRuntimeError::new_err("Nc4Editor is closed"))?
            {
                EditorBackend::Swmr(w) => w.flush().map_err(writer_err_to_py),
                EditorBackend::Standard(app) => app.flush().map_err(writer_err_to_py),
            };
            crate::batch_manifest::invalidate_shared_cache_path(std::path::Path::new(&path));
            res
        })
    }

    fn is_swmr_active(&self, py: Python<'_>) -> PyResult<bool> {
        crate::ffi_detach::detach_serial(py, || {
            let guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
            Ok(guard
                .backend
                .as_ref()
                .is_some_and(|b| b.as_appender().is_swmr_active()))
        })
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        crate::ffi_detach::detach_serial(py, || {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
            guard.quantized.clear();
            let path_to_invalidate = guard.path.clone();
            if let Some(backend) = guard.backend.take() {
                match backend {
                    EditorBackend::Standard(app) => {
                        let _ = app.finish().map_err(writer_err_to_py)?;
                    }
                    EditorBackend::Swmr(w) => {
                        let _ = w.close().map_err(writer_err_to_py)?;
                    }
                }
            }
            crate::batch_manifest::invalidate_shared_cache_path(std::path::Path::new(
                &path_to_invalidate,
            ));
            Ok(())
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Nc4Editor>()?;
    m.add_function(wrap_pyfunction!(write_nc_dataset_spec, m)?)?;
    Ok(())
}
