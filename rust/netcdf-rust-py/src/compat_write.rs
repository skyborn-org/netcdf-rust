//! PyO3 bindings for `NcFileBuilder` dataset emission and in-place `Nc4Appender` editing.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::sync::Mutex;

use netcdf_core::{
    NcAttrValue, NcAttribute, NcCompoundField, NcEnumMember, NcIntegerValue, NcType,
};
use netcdf_ops::unique_temp_path;
use netcdf_ops::writer::{
    replace_file_with_retry, AppendVarSlice, AppendVariableSpec, AtomicReplacePolicy, DimensionId,
    H5FilterDescription, Nc4Appender, NcFileBuilder, NcFillMode, NcWriteFormat, NcWriteOptions,
    QuantizeConfig, QuantizeMode, VariableId,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::ops::parse_nc_type_name;

fn writer_err_to_py(err: netcdf_ops::writer::Error) -> PyErr {
    PyValueError::new_err(err.to_string())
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
        other => Err(PyValueError::new_err(format!(
            "unsupported user-defined dtype kind '{other}'"
        ))),
    }
}

fn extract_typed_attr(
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
        None => {
            if let Ok(s) = value.extract::<String>() {
                NcAttrValue::Chars(s)
            } else if let Ok(v) = value.extract::<Vec<String>>() {
                NcAttrValue::Strings(v)
            } else if let Ok(b) = value.extract::<bool>() {
                NcAttrValue::Bytes(vec![i8::from(b)])
            } else if let Ok(i) = value.extract::<i64>() {
                if let Ok(i32v) = i32::try_from(i) {
                    NcAttrValue::Ints(vec![i32v])
                } else {
                    NcAttrValue::Int64s(vec![i])
                }
            } else if let Ok(f) = value.extract::<f64>() {
                NcAttrValue::Doubles(vec![f])
            } else if let Ok(vs) = value.extract::<Vec<i64>>() {
                NcAttrValue::Int64s(vs)
            } else if let Ok(vs) = value.extract::<Vec<f64>>() {
                NcAttrValue::Doubles(vs)
            } else {
                return Err(PyValueError::new_err(format!(
                    "unsupported attribute value for '{name}'"
                )));
            }
        }
    };
    Ok(NcAttribute { name, value: val })
}

fn decode_le_vec<T, const N: usize>(raw: &[u8], conv: fn([u8; N]) -> T) -> PyResult<Vec<T>> {
    if raw.len() % N != 0 {
        return Err(PyValueError::new_err(format!(
            "byte buffer length {} is not a multiple of element width {N}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / N);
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
            let vals = decode_le_vec::<$ty, $n>(raw, $conv)?;
            if vals.len() != 1 {
                return Err(PyValueError::new_err("fill value must contain one scalar"));
            }
            builder
                .set_variable_fill_value(var_id, vals[0])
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
        "granularbitround" | "granular_bit_round" => Ok(QuantizeMode::GranularBitRound),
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
                let ints: Vec<i128> = obj.extract()?;
                let vals: Vec<NcIntegerValue> = ints
                    .into_iter()
                    .map(|v| parse_int_value(base, v))
                    .collect::<PyResult<_>>()?;
                builder
                    .write_enum_variable(vid, &vals)
                    .map_err(writer_err_to_py)?;
            }
            vid
        }
        NcType::Opaque { size, .. } => {
            let vid = builder
                .add_user_defined_variable_path(&name, &dim_ids, dtype.clone())
                .map_err(writer_err_to_py)?;
            if let Some(obj) = data_obj {
                let raw: Vec<u8> = obj.extract()?;
                let item_len = *size as usize;
                if item_len == 0 || raw.len() % item_len != 0 {
                    return Err(PyValueError::new_err("opaque payload size mismatch"));
                }
                let items: Vec<&[u8]> = raw.chunks_exact(item_len).collect();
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
                let raw: Vec<u8> = obj.extract()?;
                builder
                    .write_user_defined_variable_bytes(vid, &raw)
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
            let raw_opt = data_obj.map(|o| o.extract::<Vec<u8>>()).transpose()?;
            add_and_write_primitive(builder, &name, &dim_ids, &dtype, raw_opt.as_deref())?
        }
    };

    if let Some(chunks) = vd
        .get_item("chunks")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<Vec<u64>>())
        .transpose()?
    {
        builder
            .set_variable_chunking(vid, chunks)
            .map_err(writer_err_to_py)?;
    }
    let eff_shuffle = vd
        .get_item("shuffle")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<bool>())
        .transpose()?;
    if let Some(shuffle) = eff_shuffle {
        builder
            .set_variable_shuffle(vid, shuffle)
            .map_err(writer_err_to_py)?;
    }
    if let Some(level) = vd
        .get_item("deflate_level")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<u8>())
        .transpose()?
    {
        builder
            .set_variable_deflate(vid, Some(level), eff_shuffle.unwrap_or(false))
            .map_err(writer_err_to_py)?;
    }
    if let Some(fletcher32) = vd
        .get_item("fletcher32")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<bool>())
        .transpose()?
    {
        builder
            .set_variable_fletcher32(vid, fletcher32)
            .map_err(writer_err_to_py)?;
    }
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
    if let Some(extra_filters) = vd
        .get_item("extra_filters")?
        .filter(|o| !o.is_none())
        .map(|o| o.extract::<Vec<(u16, Vec<u32>)>>())
        .transpose()?
    {
        for (id, client_data) in extra_filters {
            builder
                .add_variable_filter(
                    vid,
                    H5FilterDescription {
                        id,
                        name: None,
                        client_data,
                    },
                )
                .map_err(writer_err_to_py)?;
        }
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

    let opts = NcWriteOptions { format: fmt };
    if diskless_bytes {
        let (_written_fmt, mut bytes) = py
            .detach(move || builder.to_vec(opts))
            .map_err(writer_err_to_py)?;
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
    py.detach(move || -> netcdf_ops::writer::Result<()> {
        let target = std::path::Path::new(&out_path);
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        std::fs::create_dir_all(parent)?;
        let stem = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let tmp_path = unique_temp_path(parent, stem, ".tmp");

        struct CleanupGuard<'a> {
            path: &'a std::path::Path,
            committed: bool,
        }
        impl Drop for CleanupGuard<'_> {
            fn drop(&mut self) {
                if !self.committed {
                    let _ = std::fs::remove_file(self.path);
                }
            }
        }
        let mut guard = CleanupGuard {
            path: &tmp_path,
            committed: false,
        };

        let file = File::create(&tmp_path)?;
        let _written = builder.write_seek(file, opts)?;
        if is_nc4 && !empty_groups.is_empty() {
            let mut app = Nc4Appender::open_path(&tmp_path)?;
            for g in &empty_groups {
                app.create_group(g)?;
            }
            let _ = app.finish()?;
        }
        let synced = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp_path)?;
        synced.sync_all()?;
        drop(synced);

        replace_file_with_retry(&tmp_path, target, AtomicReplacePolicy::default())?;
        guard.committed = true;
        Ok(())
    })
    .map_err(writer_err_to_py)?;
    Ok(out_path_ret.into_pyobject(py)?.into_any().unbind())
}

/// In-place NetCDF-4 editor wrapping `Nc4Appender` for `mode="r+"` / `mode="a"`
/// updates without rewriting untouched variable chunks.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct Nc4Editor {
    inner: Mutex<Option<Nc4Appender<File>>>,
}

impl Nc4Editor {
    fn with_appender<R>(
        &self,
        f: impl FnOnce(&mut Nc4Appender<File>) -> PyResult<R>,
    ) -> PyResult<R> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
        let app = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("Nc4Editor is closed"))?;
        f(app)
    }
}

#[pymethods]
impl Nc4Editor {
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        let app = Nc4Appender::open_path(path).map_err(writer_err_to_py)?;
        Ok(Self {
            inner: Mutex::new(Some(app)),
        })
    }

    fn create_group(&self, path: &str) -> PyResult<()> {
        self.with_appender(|app| app.create_group(path).map_err(writer_err_to_py))
    }

    #[pyo3(signature = (name, size, is_unlimited=false))]
    fn add_dimension(&self, name: &str, size: u64, is_unlimited: bool) -> PyResult<()> {
        self.with_appender(|app| {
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
        attrs=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors AppendVariableSpec fields for in-place NetCDF-4 variable creation"
    )]
    fn add_variable(
        &self,
        name: &str,
        dim_names: Vec<String>,
        dtype_spec: &Bound<'_, PyAny>,
        raw_le_bytes: Option<Vec<u8>>,
        chunks: Option<Vec<u64>>,
        deflate_level: Option<u8>,
        shuffle: bool,
        fletcher32: bool,
        no_fill: bool,
        fill_value_le: Option<Vec<u8>>,
        attrs: Option<&Bound<'_, PyList>>,
    ) -> PyResult<()> {
        let dtype = parse_dtype_spec(dtype_spec)?;
        let mut parsed_attrs = Vec::new();
        if let Some(list) = attrs {
            for item in list.iter() {
                let (aname, dt, val) = extract_attr_tuple(&item)?;
                parsed_attrs.push(extract_typed_attr(aname, dt.as_deref(), &val)?);
            }
        }
        let spec = AppendVariableSpec {
            name: name.to_string(),
            dim_names,
            dtype,
            chunk_shape: chunks,
            shuffle,
            deflate_level,
            fletcher32,
            fill_mode: if no_fill {
                NcFillMode::NoFill
            } else {
                NcFillMode::Fill
            },
            fill_time: None,
            fill_value_le,
            attributes: parsed_attrs,
        };
        self.with_appender(|app| {
            app.add_variable_raw_le(&spec, raw_le_bytes.as_deref())
                .map_err(writer_err_to_py)
        })
    }

    fn write_region(
        &self,
        name: &str,
        dtype_spec: &Bound<'_, PyAny>,
        origin: Vec<u64>,
        shape: Vec<u64>,
        raw_le_bytes: Vec<u8>,
    ) -> PyResult<()> {
        let dtype = parse_dtype_spec(dtype_spec)?;
        self.with_appender(|app| {
            app.write_region_bytes(name, dtype, &origin, &shape, &raw_le_bytes)
                .map_err(writer_err_to_py)
        })
    }

    fn append_along_dim(
        &self,
        dim_name: &str,
        count: u64,
        entries: Vec<(String, Bound<'_, PyAny>, Vec<u8>)>,
    ) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(entries.len());
        for (vname, dt_obj, raw) in entries {
            parsed.push((vname, parse_dtype_spec(&dt_obj)?, raw));
        }
        self.with_appender(|app| {
            let slices: Vec<AppendVarSlice<'_>> = parsed
                .iter()
                .map(|(vname, dt, raw)| AppendVarSlice::from_le_bytes(vname, dt.clone(), raw))
                .collect();
            app.append_along_dim(dim_name, count, &slices)
                .map_err(writer_err_to_py)
        })
    }

    #[pyo3(signature = (path, name, value, dtype_tag=None))]
    fn set_attribute(
        &self,
        path: &str,
        name: &str,
        value: &Bound<'_, PyAny>,
        dtype_tag: Option<&str>,
    ) -> PyResult<()> {
        let attr = extract_typed_attr(name.to_string(), dtype_tag, value)?;
        let target = Some(path).filter(|p| !p.trim_matches('/').is_empty());
        self.with_appender(|app| app.set_attribute(target, &attr).map_err(writer_err_to_py))
    }

    fn delete_attribute(&self, path: &str, name: &str) -> PyResult<bool> {
        let target = Some(path).filter(|p| !p.trim_matches('/').is_empty());
        self.with_appender(|app| app.delete_attribute(target, name).map_err(writer_err_to_py))
    }

    fn dimension_names(&self) -> PyResult<Vec<String>> {
        self.with_appender(|app| Ok(app.dimension_names()))
    }

    fn dimension_size(&self, name: &str) -> PyResult<u64> {
        self.with_appender(|app| app.dimension_size(name).map_err(writer_err_to_py))
    }

    fn variable_names(&self) -> PyResult<Vec<String>> {
        self.with_appender(|app| Ok(app.variable_names()))
    }

    fn variable_shape(&self, name: &str) -> PyResult<Vec<u64>> {
        self.with_appender(|app| app.variable_shape(name).map_err(writer_err_to_py))
    }

    fn close(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Nc4Editor lock poisoned"))?;
        if let Some(app) = guard.take() {
            let _ = app.finish().map_err(writer_err_to_py)?;
        }
        Ok(())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Nc4Editor>()?;
    m.add_function(wrap_pyfunction!(write_nc_dataset_spec, m)?)?;
    Ok(())
}
