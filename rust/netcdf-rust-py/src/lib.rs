//! PyO3 bindings exposing pure-Rust `netcdf-reader` and `hdf5-reader` to Python.

use std::sync::Arc;

use netcdf_core::{
    NcAttrValue, NcDimension, NcFormat, NcGroup, NcSliceInfo, NcSliceInfoElem, NcStorageMode,
    NcType, NcValue, NcVariable, PhonyDimsMode,
};
use netcdf_reader::{
    complex_compound_kind, CfDecodedArray, ChunkManifest, ComplexKind, ConsistencyPolicy,
    FileLockingMode, IoRetryPolicy, ManifestLayout, NcByteOrder, NcFile, NcMetadataMode,
    NcOpenOptions, NcReadable, NcVariableStorageMeta,
};
use numpy::{IntoPyArray, PyArray1, PyArrayDescrMethods};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyTuple};

mod archive;
mod arrow_ffi;
mod arrow_stream;
mod batch_manifest;
mod catalog;
mod cdl;
mod cf;
mod cf_lint;
mod compare;
mod compat_write;
mod diagnostics;
mod dlpack;
mod exceptions;
mod ffi_detach;
mod filters;
mod indexing;
mod mf;
mod nczarr_dap;
mod ops;
mod planner;
mod remote;
mod security;
mod write_api;

pub(crate) use exceptions::nc_err_to_py;
use ffi_detach::{detach_scoped, detach_serial};

pub(crate) fn format_str(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "CLASSIC",
        NcFormat::Offset64 => "OFFSET64",
        NcFormat::Cdf5 => "CDF5",
        NcFormat::Nc4 => "NETCDF4",
        NcFormat::Nc4Classic => "NETCDF4_CLASSIC",
        NcFormat::Hdf4 => "HDF4",
    }
}

pub(crate) fn nc_type_str(dtype: &NcType) -> &'static str {
    match dtype {
        NcType::Byte => "i1",
        NcType::UByte => "u1",
        NcType::Char => "S1",
        NcType::Short => "i2",
        NcType::UShort => "u2",
        NcType::Int => "i4",
        NcType::UInt => "u4",
        NcType::Int64 => "i8",
        NcType::UInt64 => "u8",
        NcType::Float => "f4",
        NcType::Double => "f8",
        NcType::Enum { .. }
        | NcType::VLen { .. }
        | NcType::String
        | NcType::Compound { .. }
        | NcType::Opaque { .. }
        | NcType::Array { .. } => "object",
    }
}

fn nc_value_to_py<'py>(py: Python<'py>, val: &NcValue) -> PyResult<Py<PyAny>> {
    match val {
        NcValue::Byte(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::UByte(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::Char(v) => Ok(PyBytes::new(py, &[*v]).into_any().unbind()),
        NcValue::Short(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::UShort(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::Int(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::UInt(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::Int64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::UInt64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::Float(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::Double(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        NcValue::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        NcValue::Enum(ev) => {
            let wide = ev
                .value
                .as_i128()
                .ok_or_else(|| PyValueError::new_err("enum value does not fit in i128"))?;
            Ok(wide.into_pyobject(py)?.into_any().unbind())
        }
        NcValue::Opaque(bytes) => Ok(PyBytes::new(py, bytes).into_any().unbind()),
        NcValue::Compound(fields) => {
            let d = PyDict::new(py);
            for f in fields {
                d.set_item(&f.name, nc_value_to_py(py, &f.value)?)?;
            }
            Ok(d.into_any().unbind())
        }
        NcValue::Array(arr) => {
            let items: Vec<Py<PyAny>> = arr
                .values
                .iter()
                .map(|v| nc_value_to_py(py, v))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, items)?.into_any().unbind())
        }
        NcValue::VLen(items) => vlen_items_to_py(py, items, None),
    }
}

/// Try to pack homogeneous scalar VLen items into a NumPy array; falls through otherwise.
macro_rules! vlen_fast_path {
    ($py:expr, $items:expr, $variant:ident, $ty:ty) => {{
        let mut vals: Vec<$ty> = Vec::with_capacity($items.len());
        for v in $items {
            if let NcValue::$variant(x) = v {
                vals.push(*x);
            } else {
                break;
            }
        }
        if vals.len() == $items.len() {
            return Ok(PyArray1::from_slice($py, &vals).into_any().unbind());
        }
    }};
}

fn empty_vlen_py<'py>(py: Python<'py>, base: Option<&NcType>) -> PyResult<Py<PyAny>> {
    let arr = match base {
        Some(NcType::Byte) => PyArray1::<i8>::from_slice(py, &[]).into_any(),
        Some(NcType::UByte) => PyArray1::<u8>::from_slice(py, &[]).into_any(),
        Some(NcType::Short) => PyArray1::<i16>::from_slice(py, &[]).into_any(),
        Some(NcType::UShort) => PyArray1::<u16>::from_slice(py, &[]).into_any(),
        Some(NcType::UInt) => PyArray1::<u32>::from_slice(py, &[]).into_any(),
        Some(NcType::Int64) => PyArray1::<i64>::from_slice(py, &[]).into_any(),
        Some(NcType::UInt64) => PyArray1::<u64>::from_slice(py, &[]).into_any(),
        Some(NcType::Float) => PyArray1::<f32>::from_slice(py, &[]).into_any(),
        Some(NcType::Double) => PyArray1::<f64>::from_slice(py, &[]).into_any(),
        Some(NcType::Enum { base, .. }) => return empty_vlen_py(py, Some(base)),
        Some(NcType::Int) | None => PyArray1::<i32>::from_slice(py, &[]).into_any(),
        Some(_) => return Ok(PyList::empty(py).into_any().unbind()),
    };
    Ok(arr.unbind())
}

fn vlen_items_to_py<'py>(
    py: Python<'py>,
    items: &[NcValue],
    base: Option<&NcType>,
) -> PyResult<Py<PyAny>> {
    match items.first() {
        None => return empty_vlen_py(py, base),
        Some(NcValue::Byte(_)) => vlen_fast_path!(py, items, Byte, i8),
        Some(NcValue::UByte(_)) => vlen_fast_path!(py, items, UByte, u8),
        Some(NcValue::Short(_)) => vlen_fast_path!(py, items, Short, i16),
        Some(NcValue::UShort(_)) => vlen_fast_path!(py, items, UShort, u16),
        Some(NcValue::Int(_)) => vlen_fast_path!(py, items, Int, i32),
        Some(NcValue::UInt(_)) => vlen_fast_path!(py, items, UInt, u32),
        Some(NcValue::Int64(_)) => vlen_fast_path!(py, items, Int64, i64),
        Some(NcValue::UInt64(_)) => vlen_fast_path!(py, items, UInt64, u64),
        Some(NcValue::Float(_)) => vlen_fast_path!(py, items, Float, f32),
        Some(NcValue::Double(_)) => vlen_fast_path!(py, items, Double, f64),
        Some(_) => {}
    }
    let list_items: Vec<Py<PyAny>> = items
        .iter()
        .map(|v| nc_value_to_py(py, v))
        .collect::<PyResult<_>>()?;
    Ok(PyList::new(py, list_items)?.into_any().unbind())
}

/// Convert one element of a variable of type `dtype`, using the declared schema for nested
/// `VLen`, `Compound`, `Array`, and `Char` fields.
pub(crate) fn typed_value_to_py<'py>(
    py: Python<'py>,
    val: &NcValue,
    dtype: &NcType,
) -> PyResult<Py<PyAny>> {
    match (val, dtype) {
        (NcValue::Char(v), _) => Ok(PyBytes::new(py, &[*v]).into_any().unbind()),
        (NcValue::String(s), NcType::Char) => {
            Ok(PyBytes::new(py, s.as_bytes()).into_any().unbind())
        }
        (NcValue::VLen(items), NcType::VLen { base }) => {
            if matches!(
                base.as_ref(),
                NcType::Char | NcType::Compound { .. } | NcType::Array { .. } | NcType::VLen { .. }
            ) {
                let list_items: Vec<Py<PyAny>> = items
                    .iter()
                    .map(|v| typed_value_to_py(py, v, base))
                    .collect::<PyResult<_>>()?;
                Ok(PyList::new(py, list_items)?.into_any().unbind())
            } else {
                vlen_items_to_py(py, items, Some(base))
            }
        }
        (NcValue::Compound(fields), NcType::Compound { fields: schema, .. }) => {
            let d = PyDict::new(py);
            for (f, sf) in fields.iter().zip(schema.iter()) {
                d.set_item(&f.name, typed_value_to_py(py, &f.value, &sf.dtype)?)?;
            }
            Ok(d.into_any().unbind())
        }
        (NcValue::Array(arr), NcType::Array { base, .. }) => {
            let items: Vec<Py<PyAny>> = arr
                .values
                .iter()
                .map(|v| typed_value_to_py(py, v, base))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, items)?.into_any().unbind())
        }
        _ => nc_value_to_py(py, val),
    }
}

pub(crate) fn empty_object_array_py<'py>(
    py: Python<'py>,
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let arr = ndarray::ArrayD::<Py<PyAny>>::from_shape_vec(ndarray::IxDyn(out_shape), Vec::new())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

/// Selection-aware read of String variables into an object ndarray of `str`.
pub(crate) fn read_strings_py<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    shape: &[u64],
    sel: Option<&NcSliceInfo>,
    out_shape: &[usize],
    threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    if out_shape.contains(&0) {
        return empty_object_array_py(py, out_shape);
    }
    let file_cloned = Arc::clone(file);
    let sel_owned = sel.cloned();
    let expected_shape = if sel_owned.is_some() {
        out_shape.to_vec()
    } else {
        shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?
    };
    let strings = detach_scoped(py, threads, move || match sel_owned.as_ref() {
        Some(slice_info) => file_cloned.read_variable_strings_slice(&full_path, slice_info),
        None => file_cloned.read_variable_as_strings(&full_path),
    })
    .map_err(nc_err_to_py)?;
    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&expected_shape), strings)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
}

pub(crate) fn complex_kind_tag(dtype: &NcType) -> Option<&'static str> {
    match complex_compound_kind(dtype) {
        Some(ComplexKind::C64) => Some("c64"),
        Some(ComplexKind::C128) => Some("c128"),
        None => None,
    }
}

/// Build a structured Python metadata descriptor for non-primitive `NcType` variants.
///
/// Returns `Ok(None)` for all primitive numeric and `Char` types so numeric variables
/// incur zero Python dictionary allocation overhead.
pub(crate) fn udt_info_to_py<'py>(py: Python<'py>, dtype: &NcType) -> PyResult<Option<Py<PyAny>>> {
    match dtype {
        NcType::Byte
        | NcType::UByte
        | NcType::Char
        | NcType::Short
        | NcType::UShort
        | NcType::Int
        | NcType::UInt
        | NcType::Int64
        | NcType::UInt64
        | NcType::Float
        | NcType::Double => Ok(None),
        NcType::String => {
            let d = PyDict::new(py);
            d.set_item("kind", "string")?;
            Ok(Some(d.into_any().unbind()))
        }
        NcType::Enum { base, members } => {
            let d = PyDict::new(py);
            d.set_item("kind", "enum")?;
            d.set_item("base", nc_type_str(base))?;
            let mem_dict = PyDict::new(py);
            for m in members {
                let val = m.value.as_i128().ok_or_else(|| {
                    PyValueError::new_err("enum member value does not fit in i128")
                })?;
                mem_dict.set_item(&m.name, val)?;
            }
            d.set_item("members", mem_dict)?;
            Ok(Some(d.into_any().unbind()))
        }
        NcType::Compound { size, fields } => {
            let d = PyDict::new(py);
            d.set_item("kind", "compound")?;
            d.set_item("size", *size)?;
            let fields_list = PyList::empty(py);
            for f in fields {
                let fd = PyDict::new(py);
                fd.set_item("name", &f.name)?;
                fd.set_item("offset", f.offset)?;
                if let Some(sub_udt) = udt_info_to_py(py, &f.dtype)? {
                    fd.set_item("dtype", sub_udt)?;
                } else {
                    fd.set_item("dtype", nc_type_str(&f.dtype))?;
                }
                fields_list.append(fd)?;
            }
            d.set_item("fields", fields_list)?;
            match nc_type_to_numpy_descr(py, dtype)? {
                Some(descr) => d.set_item("numpy_descr", descr)?,
                None => d.set_item("numpy_descr", py.None())?,
            }
            d.set_item("complex_kind", complex_kind_tag(dtype))?;
            Ok(Some(d.into_any().unbind()))
        }
        NcType::VLen { base } => {
            let d = PyDict::new(py);
            d.set_item("kind", "vlen")?;
            d.set_item("base", nc_type_str(base))?;
            if let Some(base_udt) = udt_info_to_py(py, base)? {
                d.set_item("base_udt", base_udt)?;
            }
            match nc_type_to_numpy_descr(py, base)? {
                Some(descr) => d.set_item("numpy_descr", descr)?,
                None => d.set_item("numpy_descr", py.None())?,
            }
            Ok(Some(d.into_any().unbind()))
        }
        NcType::Opaque { size, tag } => {
            let d = PyDict::new(py);
            d.set_item("kind", "opaque")?;
            d.set_item("size", *size)?;
            d.set_item("tag", tag)?;
            Ok(Some(d.into_any().unbind()))
        }
        NcType::Array { base, dims } => {
            let d = PyDict::new(py);
            d.set_item("kind", "array")?;
            d.set_item("base", nc_type_str(base))?;
            d.set_item("dims", dims)?;
            match nc_type_to_numpy_descr(py, dtype)? {
                Some(descr) => d.set_item("numpy_descr", descr)?,
                None => d.set_item("numpy_descr", py.None())?,
            }
            Ok(Some(d.into_any().unbind()))
        }
    }
}

/// Build a NumPy structured dtype descriptor (`{"names", "formats", "offsets", "itemsize"}`)
/// for a fixed-width `NcType` tree, returning `None` when any leaf is variable-length.
pub(crate) fn nc_type_to_numpy_descr<'py>(
    py: Python<'py>,
    dtype: &NcType,
) -> PyResult<Option<Py<PyAny>>> {
    let descr: Py<PyAny> = match dtype {
        NcType::Byte => "i1".into_pyobject(py)?.into_any().unbind(),
        NcType::UByte => "u1".into_pyobject(py)?.into_any().unbind(),
        NcType::Char => "|S1".into_pyobject(py)?.into_any().unbind(),
        NcType::Short => "=i2".into_pyobject(py)?.into_any().unbind(),
        NcType::UShort => "=u2".into_pyobject(py)?.into_any().unbind(),
        NcType::Int => "=i4".into_pyobject(py)?.into_any().unbind(),
        NcType::UInt => "=u4".into_pyobject(py)?.into_any().unbind(),
        NcType::Int64 => "=i8".into_pyobject(py)?.into_any().unbind(),
        NcType::UInt64 => "=u8".into_pyobject(py)?.into_any().unbind(),
        NcType::Float => "=f4".into_pyobject(py)?.into_any().unbind(),
        NcType::Double => "=f8".into_pyobject(py)?.into_any().unbind(),
        NcType::Enum { base, .. } => return nc_type_to_numpy_descr(py, base),
        NcType::Opaque { size, .. } => format!("|V{size}").into_pyobject(py)?.into_any().unbind(),
        NcType::Array { base, dims } => {
            let Some(inner) = nc_type_to_numpy_descr(py, base)? else {
                return Ok(None);
            };
            let shape_dims: Vec<usize> = match dims.iter().map(|&d| usize::try_from(d)).collect() {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            PyTuple::new(
                py,
                [
                    inner.into_bound(py),
                    PyTuple::new(py, shape_dims)?.into_any(),
                ],
            )?
            .into_any()
            .unbind()
        }
        NcType::Compound { size, fields } => {
            let names = PyList::empty(py);
            let formats = PyList::empty(py);
            let offsets = PyList::empty(py);
            for field in fields {
                let Some(fmt) = nc_type_to_numpy_descr(py, &field.dtype)? else {
                    return Ok(None);
                };
                names.append(&field.name)?;
                formats.append(fmt)?;
                offsets.append(field.offset)?;
            }
            let d = PyDict::new(py);
            d.set_item("names", names)?;
            d.set_item("formats", formats)?;
            d.set_item("offsets", offsets)?;
            d.set_item("itemsize", *size)?;
            d.into_any().unbind()
        }
        NcType::String | NcType::VLen { .. } => return Ok(None),
    };
    Ok(Some(descr))
}

pub(crate) fn bytes_to_numpy_array<'py>(
    py: Python<'py>,
    raw: &[u8],
    dtype_descr: Py<PyAny>,
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let np = py.import("numpy")?;
    let dt = np.call_method1("dtype", (dtype_descr,))?;
    let buf = PyByteArray::new(py, raw);
    let flat = np.call_method1("frombuffer", (buf, dt))?;
    let shaped = flat.call_method1("reshape", (PyTuple::new(py, out_shape)?,))?;
    Ok(shaped.into_any().unbind())
}

fn pack_nc_value_native(dtype: &NcType, val: &NcValue, dst: &mut [u8]) -> Option<()> {
    match (dtype, val) {
        (NcType::Byte, NcValue::Byte(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::UByte, NcValue::UByte(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::Char, NcValue::Char(v)) => dst.copy_from_slice(&[*v]),
        (NcType::Char, NcValue::String(s)) => {
            let b = s
                .chars()
                .next()
                .and_then(|c| u8::try_from(u32::from(c)).ok())
                .unwrap_or(0);
            dst.copy_from_slice(&[b]);
        }
        (NcType::Short, NcValue::Short(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::UShort, NcValue::UShort(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::Int, NcValue::Int(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::UInt, NcValue::UInt(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::Int64, NcValue::Int64(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::UInt64, NcValue::UInt64(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::Float, NcValue::Float(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::Double, NcValue::Double(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (NcType::Enum { base, .. }, NcValue::Enum(ev)) => {
            let int_bytes = match ev.value {
                netcdf_core::NcIntegerValue::I8(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::U8(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::I16(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::U16(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::I32(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::U32(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::I64(v) => v.to_ne_bytes().to_vec(),
                netcdf_core::NcIntegerValue::U64(v) => v.to_ne_bytes().to_vec(),
            };
            if int_bytes.len() != base.size().ok()? || dst.len() != int_bytes.len() {
                return None;
            }
            dst.copy_from_slice(&int_bytes);
        }
        (NcType::Opaque { size, .. }, NcValue::Opaque(b)) if b.len() == *size as usize => {
            dst.copy_from_slice(b);
        }
        (NcType::Array { base, dims }, NcValue::Array(arr)) => {
            if arr.dims != *dims {
                return None;
            }
            let expected = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))?;
            if arr.values.len() != expected {
                return None;
            }
            let esz = base.size().ok()?;
            for (i, item) in arr.values.iter().enumerate() {
                let start = i.checked_mul(esz)?;
                let end = start.checked_add(esz)?;
                pack_nc_value_native(base, item, dst.get_mut(start..end)?)?;
            }
        }
        (NcType::Compound { size, fields }, NcValue::Compound(vals)) => {
            if vals.len() != fields.len() {
                return None;
            }
            let rec_size = usize::try_from(*size).ok()?;
            for sf in fields {
                let vf = vals.iter().find(|entry| entry.name == sf.name)?;
                let start = usize::try_from(sf.offset).ok()?;
                let fsz = sf.dtype.size().ok()?;
                let end = start.checked_add(fsz)?;
                if end > rec_size || end > dst.len() {
                    return None;
                }
                pack_nc_value_native(&sf.dtype, &vf.value, dst.get_mut(start..end)?)?;
            }
        }
        _ => return None,
    }
    Some(())
}

fn checked_elem_count(out_shape: &[usize]) -> PyResult<usize> {
    out_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("array element count overflows usize"))
}

fn read_user_defined_values(
    py: Python<'_>,
    file: &Arc<NcFile>,
    full_path: String,
    sel: Option<&NcSliceInfo>,
    threads: Option<usize>,
) -> PyResult<ndarray::ArrayD<NcValue>> {
    let file_cloned = Arc::clone(file);
    let sel_owned = sel.cloned();
    detach_scoped(py, threads, move || match sel_owned.as_ref() {
        Some(slice_info) => file_cloned.read_variable_user_defined_slice(&full_path, slice_info),
        None => file_cloned.read_variable_user_defined(&full_path),
    })
    .map_err(nc_err_to_py)
}

fn pack_complex_values_to_py<'py>(
    py: Python<'py>,
    kind: ComplexKind,
    values: &[&NcValue],
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let (tag, elem_bytes) = match kind {
        ComplexKind::C64 => ("=c8", 8usize),
        ComplexKind::C128 => ("=c16", 16usize),
    };
    let expected_bytes = values
        .len()
        .checked_mul(elem_bytes)
        .ok_or_else(|| PyValueError::new_err("array byte length overflows usize"))?;
    let mut raw = Vec::with_capacity(expected_bytes);
    for v in values {
        let NcValue::Compound(fields) = v else {
            return Err(PyValueError::new_err(
                "expected complex {r, i} compound element",
            ));
        };
        if fields.len() != 2 {
            return Err(PyValueError::new_err("expected 2 fields in complex value"));
        }
        match kind {
            ComplexKind::C64 => {
                let (NcValue::Float(re), NcValue::Float(im)) = (&fields[0].value, &fields[1].value)
                else {
                    return Err(PyValueError::new_err(
                        "expected f32 pair in complex64 value",
                    ));
                };
                raw.extend_from_slice(&re.to_ne_bytes());
                raw.extend_from_slice(&im.to_ne_bytes());
            }
            ComplexKind::C128 => {
                let (NcValue::Double(re), NcValue::Double(im)) =
                    (&fields[0].value, &fields[1].value)
                else {
                    return Err(PyValueError::new_err(
                        "expected f64 pair in complex128 value",
                    ));
                };
                raw.extend_from_slice(&re.to_ne_bytes());
                raw.extend_from_slice(&im.to_ne_bytes());
            }
        }
    }
    let dtype_descr = tag.into_pyobject(py)?.into_any().unbind();
    bytes_to_numpy_array(py, &raw, dtype_descr, out_shape)
}

fn read_complex_py<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    kind: ComplexKind,
    sel: Option<&NcSliceInfo>,
    out_shape: &[usize],
    threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let (tag, elem_bytes) = match kind {
        ComplexKind::C64 => ("=c8", 8usize),
        ComplexKind::C128 => ("=c16", 16usize),
    };
    let total_elems = checked_elem_count(out_shape)?;
    let expected_bytes = total_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| PyValueError::new_err("array byte length overflows usize"))?;
    let dtype_descr = tag.into_pyobject(py)?.into_any().unbind();
    if total_elems == 0 {
        return bytes_to_numpy_array(py, &[], dtype_descr, out_shape);
    }
    if sel.is_none() {
        let file_cloned = Arc::clone(file);
        let path_owned = full_path.clone();
        let raw = detach_scoped(py, threads, move || {
            file_cloned.read_variable_native_bytes(&path_owned)
        })
        .map_err(nc_err_to_py)?;
        if raw.len() == expected_bytes {
            return bytes_to_numpy_array(py, &raw, dtype_descr, out_shape);
        }
    }
    // Slice reads and widened fp16 complex variables decode through NcValue.
    let values = read_user_defined_values(py, file, full_path, sel, threads)?;
    if values.len() != total_elems {
        return Err(PyValueError::new_err(format!(
            "complex element count mismatch: expected {total_elems}, got {}",
            values.len()
        )));
    }
    let refs: Vec<&NcValue> = values.iter().collect();
    pack_complex_values_to_py(py, kind, &refs, out_shape)
}

pub(crate) fn validate_udt_modes(compound_mode: &str, enum_mode: &str) -> PyResult<()> {
    if !matches!(compound_mode, "dict" | "structured") {
        return Err(PyValueError::new_err(format!(
            "unsupported compound_mode '{compound_mode}'; expected 'dict' or 'structured'"
        )));
    }
    if !matches!(enum_mode, "object" | "int") {
        return Err(PyValueError::new_err(format!(
            "unsupported enum_mode '{enum_mode}'; expected 'object' or 'int'"
        )));
    }
    Ok(())
}

pub(crate) fn scalar_nc_type_numpy_descr(dtype: &NcType) -> Option<&'static str> {
    match dtype {
        NcType::Byte => Some("i1"),
        NcType::UByte | NcType::Char => Some("u1"),
        NcType::Short => Some("=i2"),
        NcType::UShort => Some("=u2"),
        NcType::Int => Some("=i4"),
        NcType::UInt => Some("=u4"),
        NcType::Int64 => Some("=i8"),
        NcType::UInt64 => Some("=u8"),
        NcType::Float => Some("=f4"),
        NcType::Double => Some("=f8"),
        _ => None,
    }
}

fn enum_base_numpy_descr(base: &NcType) -> Option<&'static str> {
    if matches!(base, NcType::Char | NcType::Float | NcType::Double) {
        return None;
    }
    scalar_nc_type_numpy_descr(base)
}

pub(crate) fn empty_enum_array_py<'py>(
    py: Python<'py>,
    base: &NcType,
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let Some(descr) = enum_base_numpy_descr(base) else {
        return empty_object_array_py(py, out_shape);
    };
    bytes_to_numpy_array(
        py,
        &[],
        descr.into_pyobject(py)?.into_any().unbind(),
        out_shape,
    )
}

pub(crate) fn empty_udt_array_py<'py>(
    py: Python<'py>,
    dtype: &NcType,
    out_shape: &[usize],
    decode_complex: bool,
    compound_mode: &str,
    enum_mode: &str,
) -> PyResult<Py<PyAny>> {
    if decode_complex {
        if let Some(kind) = complex_compound_kind(dtype) {
            let tag = match kind {
                ComplexKind::C64 => "=c8",
                ComplexKind::C128 => "=c16",
            };
            let descr = tag.into_pyobject(py)?.into_any().unbind();
            return bytes_to_numpy_array(py, &[], descr, out_shape);
        }
    }
    if compound_mode == "structured" && matches!(dtype, NcType::Compound { .. }) {
        if let Some(descr) = nc_type_to_numpy_descr(py, dtype)? {
            return bytes_to_numpy_array(py, &[], descr, out_shape);
        }
    }
    if enum_mode == "int" {
        if let NcType::Enum { base, .. } = dtype {
            return empty_enum_array_py(py, base, out_shape);
        }
    }
    empty_object_array_py(py, out_shape)
}

fn enum_native_bytes_to_py<'py>(
    py: Python<'py>,
    base: &NcType,
    raw: &[u8],
    out_shape: &[usize],
) -> PyResult<Option<Py<PyAny>>> {
    let Some(descr) = enum_base_numpy_descr(base) else {
        return Ok(None);
    };
    let arr = bytes_to_numpy_array(
        py,
        raw,
        descr.into_pyobject(py)?.into_any().unbind(),
        out_shape,
    )?;
    Ok(Some(arr))
}

fn enum_nc_values_to_ndarray_py<'py>(
    py: Python<'py>,
    base: &NcType,
    values: &[&NcValue],
    out_shape: &[usize],
) -> PyResult<Option<Py<PyAny>>> {
    macro_rules! pack_enum_nd {
        ($ty:ty, $variant:ident) => {{
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if let NcValue::Enum(ev) = v {
                    if let netcdf_core::NcIntegerValue::$variant(x) = ev.value {
                        out.push(x);
                        continue;
                    }
                }
                return Ok(None);
            }
            let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(out_shape), out)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            Ok(Some(arr.into_pyarray(py).into_any().unbind()))
        }};
    }
    match base {
        NcType::Byte => pack_enum_nd!(i8, I8),
        NcType::UByte => pack_enum_nd!(u8, U8),
        NcType::Short => pack_enum_nd!(i16, I16),
        NcType::UShort => pack_enum_nd!(u16, U16),
        NcType::Int => pack_enum_nd!(i32, I32),
        NcType::UInt => pack_enum_nd!(u32, U32),
        NcType::Int64 => pack_enum_nd!(i64, I64),
        NcType::UInt64 => pack_enum_nd!(u64, U64),
        _ => Ok(None),
    }
}

/// Convert flat decoded `NcValue` references of shape `out_shape` into a Python/NumPy
/// array honoring `decode_complex`, `compound_mode`, and `enum_mode`.
pub(crate) fn udt_values_slice_to_py<'py>(
    py: Python<'py>,
    dtype: &NcType,
    values: &[&NcValue],
    out_shape: &[usize],
    decode_complex: bool,
    compound_mode: &str,
    enum_mode: &str,
) -> PyResult<Py<PyAny>> {
    let total_elems = checked_elem_count(out_shape)?;
    if total_elems == 0 {
        return empty_udt_array_py(
            py,
            dtype,
            out_shape,
            decode_complex,
            compound_mode,
            enum_mode,
        );
    }
    if values.len() != total_elems {
        return Err(PyValueError::new_err(format!(
            "element count mismatch: expected {total_elems}, got {}",
            values.len()
        )));
    }
    if decode_complex {
        if let Some(kind) = complex_compound_kind(dtype) {
            return pack_complex_values_to_py(py, kind, values, out_shape);
        }
    }
    if compound_mode == "structured" && matches!(dtype, NcType::Compound { .. }) {
        if let Some(descr) = nc_type_to_numpy_descr(py, dtype)? {
            let itemsize = dtype.size().map_err(nc_err_to_py_core)?;
            let expected_bytes = total_elems
                .checked_mul(itemsize)
                .ok_or_else(|| PyValueError::new_err("array byte length overflows usize"))?;
            let mut raw = vec![0u8; expected_bytes];
            let mut ok = true;
            for (i, v) in values.iter().enumerate() {
                let start = i * itemsize;
                let end = start + itemsize;
                if pack_nc_value_native(dtype, v, &mut raw[start..end]).is_none() {
                    ok = false;
                    break;
                }
            }
            if ok {
                return bytes_to_numpy_array(py, &raw, descr, out_shape);
            }
        }
    }
    if enum_mode == "int" {
        if let NcType::Enum { base, .. } = dtype {
            if let Some(arr) = enum_nc_values_to_ndarray_py(py, base, values, out_shape)? {
                return Ok(arr);
            }
        }
    }
    let items: Vec<Py<PyAny>> = values
        .iter()
        .map(|v| typed_value_to_py(py, v, dtype))
        .collect::<PyResult<_>>()?;
    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(out_shape), items)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards file handle, selection, shape, threading, and compound/enum decode modes"
)]
pub(crate) fn read_structured_or_dict_py<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    dtype: &NcType,
    sel: Option<&NcSliceInfo>,
    out_shape: &[usize],
    threads: Option<usize>,
    decode_complex: bool,
    compound_mode: &str,
    enum_mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_udt_modes(compound_mode, enum_mode)?;
    if out_shape.contains(&0) {
        return empty_udt_array_py(
            py,
            dtype,
            out_shape,
            decode_complex,
            compound_mode,
            enum_mode,
        );
    }
    if decode_complex {
        if let Some(kind) = complex_compound_kind(dtype) {
            return read_complex_py(py, file, full_path, kind, sel, out_shape, threads);
        }
    }
    if sel.is_none() {
        if compound_mode == "structured" && matches!(dtype, NcType::Compound { .. }) {
            if let Some(descr) = nc_type_to_numpy_descr(py, dtype)? {
                let itemsize = dtype.size().map_err(nc_err_to_py_core)?;
                let expected_bytes = checked_elem_count(out_shape)?
                    .checked_mul(itemsize)
                    .ok_or_else(|| PyValueError::new_err("array byte length overflows usize"))?;
                let file_cloned = Arc::clone(file);
                let path_owned = full_path.clone();
                let raw = detach_scoped(py, threads, move || {
                    file_cloned.read_variable_native_bytes(&path_owned)
                })
                .map_err(nc_err_to_py)?;
                if raw.len() == expected_bytes {
                    return bytes_to_numpy_array(py, &raw, descr, out_shape);
                }
            }
        } else if enum_mode == "int" {
            if let NcType::Enum { base, .. } = dtype {
                if let Ok(itemsize) = base.size() {
                    let expected_bytes = checked_elem_count(out_shape)?
                        .checked_mul(itemsize)
                        .ok_or_else(|| {
                            PyValueError::new_err("array byte length overflows usize")
                        })?;
                    let file_cloned = Arc::clone(file);
                    let path_owned = full_path.clone();
                    let raw = detach_scoped(py, threads, move || {
                        file_cloned.read_variable_native_bytes(&path_owned)
                    })
                    .map_err(nc_err_to_py)?;
                    if raw.len() == expected_bytes {
                        if let Some(arr) = enum_native_bytes_to_py(py, base, &raw, out_shape)? {
                            return Ok(arr);
                        }
                    }
                }
            }
        }
    }
    let values = read_user_defined_values(py, file, full_path, sel, threads)?;
    let refs: Vec<&NcValue> = values.iter().collect();
    udt_values_slice_to_py(
        py,
        dtype,
        &refs,
        out_shape,
        decode_complex,
        compound_mode,
        enum_mode,
    )
}

fn nc_err_to_py_core(err: netcdf_core::Error) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn array_to_object_py<'py, T>(
    py: Python<'py>,
    src: &ndarray::ArrayD<T>,
    conv: impl Fn(&T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let items: Vec<Py<PyAny>> = src.iter().map(conv).collect::<PyResult<_>>()?;
    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(src.shape()), items)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn slice_to_py_attr<'py, T>(py: Python<'py>, values: &[T]) -> PyResult<Py<PyAny>>
where
    T: numpy::Element + Copy,
{
    if values.len() == 1 {
        let descr = T::get_dtype(py);
        let val = values[0];
        // SAFETY: `PyArray_Scalar` copies `size_of::<T>()` bytes from `val`,
        // borrows `descr` (kept alive for this call), and returns a new owned
        // Python object reference or null on error.
        let ptr = unsafe {
            numpy::npyffi::PY_ARRAY_API.PyArray_Scalar(
                py,
                (&val as *const T).cast_mut().cast(),
                descr.as_dtype_ptr(),
                std::ptr::null_mut(),
            )
        };
        // SAFETY: `ptr` is either a newly owned reference from `PyArray_Scalar`
        // or null with a Python exception set.
        let obj = unsafe { Bound::from_owned_ptr_or_err(py, ptr)? };
        return Ok(obj.unbind());
    }
    Ok(PyArray1::from_slice(py, values).into_any().unbind())
}

fn enum_values_to_py<'py>(
    py: Python<'py>,
    base: &NcType,
    values: &[NcValue],
) -> PyResult<Py<PyAny>> {
    macro_rules! pack_enum {
        ($ty:ty, $variant:ident) => {{
            let mut out = Vec::with_capacity(values.len());
            for v in values {
                if let NcValue::Enum(ev) = v {
                    if let netcdf_core::NcIntegerValue::$variant(x) = ev.value {
                        out.push(x);
                        continue;
                    }
                }
                return Ok(PyList::new(
                    py,
                    values
                        .iter()
                        .map(|item| nc_value_to_py(py, item))
                        .collect::<PyResult<Vec<_>>>()?,
                )?
                .into_any()
                .unbind());
            }
            if out.is_empty() {
                return Ok(PyArray1::<$ty>::from_slice(py, &[]).into_any().unbind());
            }
            slice_to_py_attr(py, &out)
        }};
    }
    match base {
        NcType::Byte => pack_enum!(i8, I8),
        NcType::UByte => pack_enum!(u8, U8),
        NcType::Short => pack_enum!(i16, I16),
        NcType::UShort => pack_enum!(u16, U16),
        NcType::Int => pack_enum!(i32, I32),
        NcType::UInt => pack_enum!(u32, U32),
        NcType::Int64 => pack_enum!(i64, I64),
        NcType::UInt64 => pack_enum!(u64, U64),
        _ => {
            let items: Vec<Py<PyAny>> = values
                .iter()
                .map(|v| nc_value_to_py(py, v))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, items)?.into_any().unbind())
        }
    }
}

fn nc_attr_value_to_py<'py>(py: Python<'py>, val: &NcAttrValue) -> PyResult<Py<PyAny>> {
    match val {
        NcAttrValue::Chars(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        NcAttrValue::Strings(v) => {
            if v.len() == 1 {
                Ok(v[0].clone().into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(PyList::new(py, v)?.into_any().unbind())
            }
        }
        NcAttrValue::Bytes(v) => slice_to_py_attr(py, v),
        NcAttrValue::UBytes(v) => slice_to_py_attr(py, v),
        NcAttrValue::Shorts(v) => slice_to_py_attr(py, v),
        NcAttrValue::UShorts(v) => slice_to_py_attr(py, v),
        NcAttrValue::Ints(v) => slice_to_py_attr(py, v),
        NcAttrValue::UInts(v) => slice_to_py_attr(py, v),
        NcAttrValue::Int64s(v) => slice_to_py_attr(py, v),
        NcAttrValue::UInt64s(v) => slice_to_py_attr(py, v),
        NcAttrValue::Floats(v) => slice_to_py_attr(py, v),
        NcAttrValue::Doubles(v) => slice_to_py_attr(py, v),
        NcAttrValue::UserDefined { dtype, values } => {
            if let NcType::Enum { base, .. } = dtype {
                return enum_values_to_py(py, base, values);
            }
            if values.len() == 1 {
                return typed_value_to_py(py, &values[0], dtype);
            }
            let items: Vec<Py<PyAny>> = values
                .iter()
                .map(|v| typed_value_to_py(py, v, dtype))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, items)?.into_any().unbind())
        }
    }
}

pub(crate) fn attrs_to_py_dict<'py>(
    py: Python<'py>,
    attrs: &[netcdf_core::NcAttribute],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for attr in attrs {
        dict.set_item(&attr.name, nc_attr_value_to_py(py, &attr.value)?)?;
    }
    Ok(dict)
}

pub(crate) fn dims_to_py_list<'py>(
    py: Python<'py>,
    dims: &[NcDimension],
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyTuple>> = dims
        .iter()
        .map(|d| {
            PyTuple::new(
                py,
                [
                    d.name.clone().into_pyobject(py)?.into_any(),
                    d.size.into_pyobject(py)?.into_any(),
                    d.is_unlimited.into_pyobject(py)?.to_owned().into_any(),
                ],
            )
        })
        .collect::<PyResult<_>>()?;
    PyList::new(py, items)
}

fn pack_group_metadata_tuple<'py>(
    py: Python<'py>,
    group: &NcGroup,
    vars: Bound<'py, PyList>,
) -> PyResult<Py<PyTuple>> {
    let dims = dims_to_py_list(py, &group.dimensions)?;
    let attrs = attrs_to_py_dict(py, &group.attributes)?;
    let child_names: Vec<&str> = group.groups.iter().map(|g| g.name.as_str()).collect();
    let children = PyList::new(py, child_names)?;
    Ok(PyTuple::new(
        py,
        [
            dims.into_any(),
            vars.into_any(),
            attrs.into_any(),
            children.into_any(),
        ],
    )?
    .unbind())
}

pub(crate) fn var_to_py_tuple<'py>(
    py: Python<'py>,
    var: &NcVariable,
) -> PyResult<Bound<'py, PyTuple>> {
    let dim_names: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
    let shape: Vec<u64> = var.shape();
    let attrs = attrs_to_py_dict(py, &var.attributes)?;
    let chunk_shape: Py<PyAny> = match var.chunk_shape() {
        Some(chunks) => PyList::new(py, chunks)?.into_any().unbind(),
        None => py.None(),
    };
    PyTuple::new(
        py,
        [
            var.name.clone().into_pyobject(py)?.into_any(),
            PyList::new(py, dim_names)?.into_any(),
            PyList::new(py, shape)?.into_any(),
            nc_type_str(&var.dtype).into_pyobject(py)?.into_any(),
            attrs.into_any(),
            chunk_shape.into_bound(py),
        ],
    )
}

pub(crate) fn validate_num_threads(num_threads: Option<usize>) -> PyResult<Option<usize>> {
    if num_threads == Some(0) {
        return Err(PyValueError::new_err("num_threads must be positive"));
    }
    Ok(num_threads)
}

pub(crate) fn parse_storage_mode(raw: &str) -> PyResult<NcStorageMode> {
    NcStorageMode::parse(raw).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn validate_preemption(preemption: Option<f64>) -> PyResult<Option<f64>> {
    if let Some(w0) = preemption {
        if !w0.is_finite() || !(0.0..=1.0).contains(&w0) {
            return Err(PyValueError::new_err(format!(
                "chunk_cache_preemption must be finite and within [0.0, 1.0], got {w0}"
            )));
        }
    }
    Ok(preemption)
}

pub(crate) fn storage_mode_str(mode: NcStorageMode) -> &'static str {
    match mode {
        NcStorageMode::Auto => "auto",
        NcStorageMode::File => "file",
        NcStorageMode::Mmap => "mmap",
        NcStorageMode::BlockCache => "block_cache",
    }
}

pub(crate) fn manifest_layout_str(layout: ManifestLayout) -> &'static str {
    match layout {
        ManifestLayout::Chunked => "chunked",
        ManifestLayout::Contiguous => "contiguous",
        ManifestLayout::Compact => "compact",
        ManifestLayout::External => "external",
        ManifestLayout::Virtual => "virtual",
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ManifestSummary {
    pub(crate) layout: &'static str,
    pub(crate) chunk_shape: Vec<u64>,
    pub(crate) chunk_grid_shape: Vec<u64>,
    pub(crate) chunk_count: usize,
    pub(crate) total_stored_bytes: u64,
    pub(crate) first_offset: Option<u64>,
    pub(crate) element_size: usize,
}

impl ManifestSummary {
    pub(crate) fn from_hdf5(manifest: &ChunkManifest) -> Self {
        let total_stored_bytes = manifest
            .chunks
            .iter()
            .fold(0u64, |acc, c| acc.saturating_add(c.length));
        let first_offset = manifest.chunks.first().map(|c| c.offset);
        Self {
            layout: manifest_layout_str(manifest.layout),
            chunk_shape: manifest.chunk_shape.clone(),
            chunk_grid_shape: manifest.chunk_grid_shape.clone(),
            chunk_count: manifest.chunks.len(),
            total_stored_bytes,
            first_offset,
            element_size: manifest.element_size,
        }
    }

    pub(crate) fn from_classic_var(var: &NcVariable) -> Self {
        let shape = var.shape();
        let element_size = var.dtype.size().unwrap_or(0);
        let layout = if var.is_record_var {
            "record"
        } else {
            "contiguous"
        };
        let total_stored_bytes = if var.is_record_var {
            shape
                .first()
                .copied()
                .unwrap_or(0)
                .saturating_mul(var.record_size)
        } else {
            var._data_size
        };
        Self {
            layout,
            chunk_shape: var.chunk_shape.clone().unwrap_or_else(|| shape.clone()),
            chunk_grid_shape: vec![1; shape.len()],
            chunk_count: usize::from(total_stored_bytes > 0),
            total_stored_bytes,
            first_offset: Some(var.data_offset),
            element_size,
        }
    }

    pub(crate) fn to_py_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("layout", self.layout)?;
        d.set_item("chunk_shape", &self.chunk_shape)?;
        d.set_item("chunk_grid_shape", &self.chunk_grid_shape)?;
        d.set_item("chunk_count", self.chunk_count)?;
        d.set_item("total_stored_bytes", self.total_stored_bytes)?;
        d.set_item("first_offset", self.first_offset)?;
        d.set_item("element_size", self.element_size)?;
        Ok(d)
    }
}

fn byte_order_str(order: Option<NcByteOrder>) -> Option<&'static str> {
    order.map(|bo| match bo {
        NcByteOrder::Little => "little",
        NcByteOrder::Big => "big",
    })
}

pub(crate) fn validate_schema_version(schema_version: u8) -> PyResult<u8> {
    match schema_version {
        1 | 2 => Ok(schema_version),
        other => Err(PyValueError::new_err(format!(
            "unsupported group_metadata schema_version {other}; expected 1 or 2"
        ))),
    }
}

pub(crate) fn emit_runtime_warning(py: Python<'_>, msg: &str) -> PyResult<()> {
    let sanitized = if msg.as_bytes().contains(&0) {
        std::borrow::Cow::Owned(msg.replace('\0', ""))
    } else {
        std::borrow::Cow::Borrowed(msg)
    };
    let c_msg = std::ffi::CString::new(sanitized.as_ref()).unwrap_or_default();
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyRuntimeWarning>(),
        &c_msg,
        1,
    )
}

pub(crate) fn build_filter_dict<'py>(
    py: Python<'py>,
    id: u16,
    name: Option<&str>,
    client_data: &[u32],
) -> PyResult<Bound<'py, PyDict>> {
    let fd = PyDict::new(py);
    fd.set_item("id", id)?;
    fd.set_item("name", name)?;
    fd.set_item("client_data", client_data)?;
    if id == 1 {
        fd.set_item("level", client_data.first().copied().unwrap_or(0))?;
    }
    Ok(fd)
}

pub(crate) fn build_storage_meta_dict<'py>(
    py: Python<'py>,
    layout: &str,
    chunks: Option<&[u64]>,
    filters: Bound<'py, PyList>,
    byte_order: Option<&str>,
    no_fill: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("layout", layout)?;
    match chunks {
        Some(chunks) => d.set_item("chunks", chunks)?,
        None => d.set_item("chunks", py.None())?,
    }
    d.set_item("filters", filters)?;
    d.set_item("byte_order", byte_order)?;
    d.set_item("no_fill", no_fill)?;
    Ok(d)
}

pub(crate) fn build_v2_var_dict<'py>(
    py: Python<'py>,
    name: &str,
    dim_names: &[&str],
    shape: &[u64],
    dtype_tag: &str,
    attrs: Bound<'py, PyDict>,
    storage: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", 2u8)?;
    d.set_item("name", name)?;
    d.set_item("dims", dim_names)?;
    d.set_item("shape", shape)?;
    d.set_item("dtype", dtype_tag)?;
    d.set_item("attrs", attrs)?;
    d.set_item("storage", storage)?;
    Ok(d)
}

fn storage_meta_to_py_dict<'py>(
    py: Python<'py>,
    meta: &NcVariableStorageMeta,
) -> PyResult<Bound<'py, PyDict>> {
    let filters = PyList::empty(py);
    for f in &meta.filters {
        filters.append(build_filter_dict(py, f.id, f.name, &f.client_data)?)?;
    }
    build_storage_meta_dict(
        py,
        meta.layout,
        meta.chunks.as_deref(),
        filters,
        byte_order_str(meta.byte_order),
        meta.no_fill,
    )
}

fn var_to_py_dict<'py>(
    py: Python<'py>,
    file: &NcFile,
    group_path: &str,
    var: &NcVariable,
) -> PyResult<Bound<'py, PyDict>> {
    let full_path = qualify_var_path(group_path, &var.name);
    let storage = file
        .variable_storage_meta(&full_path)
        .map_err(nc_err_to_py)?;
    let dim_names: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
    let d = build_v2_var_dict(
        py,
        &var.name,
        &dim_names,
        &var.shape(),
        nc_type_str(&var.dtype),
        attrs_to_py_dict(py, &var.attributes)?,
        storage_meta_to_py_dict(py, &storage)?,
    )?;
    match udt_info_to_py(py, &var.dtype)? {
        Some(udt) => d.set_item("udt", udt)?,
        None => d.set_item("udt", py.None())?,
    }
    Ok(d)
}

fn vars_to_py_list<'py>(
    py: Python<'py>,
    file: &NcFile,
    group_path: &str,
    vars: &[NcVariable],
    schema_version: u8,
) -> PyResult<Bound<'py, PyList>> {
    if validate_schema_version(schema_version)? == 2 {
        let items: Vec<Bound<'py, PyDict>> = vars
            .iter()
            .map(|v| var_to_py_dict(py, file, group_path, v))
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
    } else {
        let items: Vec<Bound<'py, PyTuple>> = vars
            .iter()
            .map(|v| var_to_py_tuple(py, v))
            .collect::<PyResult<_>>()?;
        PyList::new(py, items)
    }
}

/// Zero-copy owner pinning an exact, provably immutable Python `bytes` object
/// for the lifetime of `NcFile`.
struct PyBytesOwner {
    obj: Option<Py<PyBytes>>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: Exact CPython `bytes` instances (`PyBytes_CheckExact`) are immutable
// for their entire lifetime, and `Py<PyBytes>` is `Send + Sync` in PyO3.
unsafe impl Send for PyBytesOwner {}
// SAFETY: Shared references only expose an immutable byte slice backed by an
// exact, immutable `PyBytes` allocation kept alive until `Drop`.
unsafe impl Sync for PyBytesOwner {}

impl AsRef<[u8]> for PyBytesOwner {
    fn as_ref(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            return &[];
        }
        // SAFETY: `self.obj` keeps the exact immutable `PyBytes` buffer alive
        // for `self.len` bytes at `self.ptr` until `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for PyBytesOwner {
    fn drop(&mut self) {
        if let Some(obj) = self.obj.take() {
            Python::attach(|_py| drop(obj));
        }
    }
}

enum BytesOwner {
    BorrowedPy(PyBytesOwner),
    Copied(Vec<u8>),
}

impl AsRef<[u8]> for BytesOwner {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::BorrowedPy(b) => b.as_ref(),
            Self::Copied(v) => v.as_slice(),
        }
    }
}

fn acquire_bytes_owner(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<BytesOwner> {
    // Only exact `bytes` instances are provably immutable; read-only views over
    // mutable backing stores (such as `memoryview(bytearray).toreadonly()` or
    // read-only NumPy views) can still be mutated via the original owner and
    // must be copied. Plain writable `bytearray` also goes through the copy path.
    if let Ok(exact_bytes) = data.cast_exact::<PyBytes>() {
        let slice = exact_bytes.as_bytes();
        let ptr = slice.as_ptr();
        let len = slice.len();
        let obj = exact_bytes.clone().unbind();
        return Ok(BytesOwner::BorrowedPy(PyBytesOwner {
            obj: Some(obj),
            ptr,
            len,
        }));
    }
    let buf = PyBuffer::<u8>::get(data)?;
    Ok(BytesOwner::Copied(buf.to_vec(py)?))
}

pub(crate) fn parse_phony_dims(raw: Option<&str>) -> PyResult<Option<PhonyDimsMode>> {
    match raw {
        None => Ok(None),
        Some(s) => PhonyDimsMode::parse(s)
            .map(Some)
            .map_err(|e| PyValueError::new_err(e.to_string())),
    }
}

pub(crate) fn make_open_options(
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    lossy_metadata: bool,
    max_read_bytes: Option<usize>,
    storage_mode: NcStorageMode,
) -> NcOpenOptions {
    NcOpenOptions {
        chunk_cache_bytes,
        chunk_cache_slots,
        metadata_mode: if lossy_metadata {
            NcMetadataMode::Lossy
        } else {
            NcMetadataMode::Strict
        },
        max_read_bytes: max_read_bytes.unwrap_or(usize::MAX),
        storage_mode,
        ..Default::default()
    }
}

pub(crate) fn apply_cache_preemption(
    file: &NcFile,
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    preemption: Option<f64>,
) -> PyResult<()> {
    if let Some(w0) = preemption {
        if matches!(file.format(), NcFormat::Nc4 | NcFormat::Nc4Classic) {
            file.set_chunk_cache(chunk_cache_bytes, chunk_cache_slots, w0)
                .map_err(nc_err_to_py)?;
        }
    }
    Ok(())
}

pub(crate) fn qualify_var_path(group_path: &str, name: &str) -> String {
    let trimmed = group_path.trim_matches('/');
    if trimmed.is_empty() {
        name.to_string()
    } else {
        format!("{trimmed}/{name}")
    }
}

fn qualify_group_path(parent: &str, child: &str) -> String {
    let p = parent.trim_matches('/');
    let c = child.trim_matches('/');
    if p.is_empty() {
        format!("/{c}")
    } else if c.is_empty() {
        format!("/{p}")
    } else {
        format!("/{p}/{c}")
    }
}

fn collect_group_paths(group: &NcGroup, current_path: &str, out: &mut Vec<String>) {
    out.push(current_path.to_string());
    for child in &group.groups {
        let child_path = qualify_group_path(current_path, &child.name);
        collect_group_paths(child, &child_path, out);
    }
}

fn collect_groups_metadata<'py>(
    py: Python<'py>,
    file: &NcFile,
    group: &NcGroup,
    current_path: &str,
    schema_version: u8,
    out: &mut Vec<Bound<'py, PyTuple>>,
) -> PyResult<()> {
    let dims = dims_to_py_list(py, &group.dimensions)?;
    let vars = vars_to_py_list(py, file, current_path, &group.variables, schema_version)?;
    let attrs = attrs_to_py_dict(py, &group.attributes)?;
    let child_names: Vec<&str> = group.groups.iter().map(|g| g.name.as_str()).collect();
    let children = PyList::new(py, child_names)?;
    out.push(PyTuple::new(
        py,
        [
            current_path.to_string().into_pyobject(py)?.into_any(),
            dims.into_any(),
            vars.into_any(),
            attrs.into_any(),
            children.into_any(),
        ],
    )?);
    for child in &group.groups {
        let child_path = qualify_group_path(current_path, &child.name);
        collect_groups_metadata(py, file, child, &child_path, schema_version, out)?;
    }
    Ok(())
}

pub(crate) fn group_by_path<'a>(
    file: &'a NcFile,
    group_path: Option<&str>,
) -> PyResult<&'a NcGroup> {
    let raw = group_path.unwrap_or("").trim_matches('/');
    if raw.is_empty() {
        file.root_group().map_err(nc_err_to_py)
    } else {
        file.group(raw).map_err(nc_err_to_py)
    }
}

fn ensure_root_metadata_detached(py: Python<'_>, file: &Arc<NcFile>) -> PyResult<()> {
    let file_cloned = Arc::clone(file);
    detach_serial(py, move || {
        let _ = file_cloned.root_group()?;
        Ok(())
    })
    .map_err(nc_err_to_py)
}

fn ensure_light_metadata_detached(py: Python<'_>, file: &Arc<NcFile>) -> PyResult<()> {
    let file_cloned = Arc::clone(file);
    detach_serial(py, move || {
        let _ = file_cloned.light_root_group()?;
        Ok(())
    })
    .map_err(nc_err_to_py)
}

fn light_group_by_path<'a>(file: &'a NcFile, group_path: Option<&str>) -> PyResult<&'a NcGroup> {
    let raw = group_path.unwrap_or("").trim_matches('/');
    if raw.is_empty() {
        file.light_root_group().map_err(nc_err_to_py)
    } else {
        file.light_group(raw).map_err(nc_err_to_py)
    }
}

fn group_by_path_detached(
    py: Python<'_>,
    file: &Arc<NcFile>,
    group_path: Option<&str>,
) -> PyResult<NcGroup> {
    let raw = group_path.unwrap_or("").trim_matches('/');
    let file_cloned = Arc::clone(file);
    let raw_owned = raw.to_string();
    let res = detach_serial(py, move || {
        if raw_owned.is_empty() {
            file_cloned.root_group().cloned()
        } else {
            file_cloned.group(&raw_owned).cloned()
        }
    });
    res.map_err(nc_err_to_py)
}

fn light_variable_schema_detached(
    py: Python<'_>,
    file: &Arc<NcFile>,
    full_path: &str,
) -> PyResult<(Vec<u64>, NcType, Option<Vec<u64>>)> {
    ensure_light_metadata_detached(py, file)?;
    let var = file.light_variable(full_path).map_err(nc_err_to_py)?;
    Ok((
        var.shape(),
        var.dtype.clone(),
        var.chunk_shape().map(|c| c.to_vec()),
    ))
}

fn variable_detached(py: Python<'_>, file: &Arc<NcFile>, full_path: &str) -> PyResult<NcVariable> {
    let file_cloned = Arc::clone(file);
    let path_owned = full_path.to_string();
    detach_serial(py, move || file_cloned.variable(&path_owned).cloned()).map_err(nc_err_to_py)
}

pub(crate) fn read_full_typed<'py, T>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    var_path: &str,
    threads: Option<usize>,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element,
{
    let file_cloned = Arc::clone(file);
    let path_owned = var_path.to_string();
    let arr = detach_scoped(py, threads, move || {
        if threads == Some(1) {
            file_cloned.read_variable::<T>(&path_owned)
        } else {
            file_cloned.read_variable_parallel::<T>(&path_owned)
        }
    })
    .map_err(nc_err_to_py)?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn read_full_typed_with_io<'py, T>(
    py: Python<'py>,
    handle: &NcFileHandle,
    var_path: &str,
    shape: &[u64],
    threads: Option<usize>,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + Copy + Send + Sync,
{
    if let Some(cfg) = handle.decoupled_cfg_for(threads) {
        let sel = NcSliceInfo {
            selections: shape
                .iter()
                .map(|&d| NcSliceInfoElem::Slice {
                    start: 0,
                    end: d,
                    step: 1,
                })
                .collect(),
        };
        let out_shape: Vec<usize> = shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
        return read_slice_typed_with_io::<T>(
            py,
            &handle.file,
            var_path,
            &sel,
            &out_shape,
            threads,
            Some(cfg),
            Some(&handle.single_file_decoupled_runs),
        );
    }
    read_full_typed::<T>(py, &handle.file, var_path, threads)
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared single-file slice reader supporting optional decoupled prefetch telemetry"
)]
fn read_slice_typed_with_io<'py, T>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    var_path: &str,
    selection: &NcSliceInfo,
    out_shape: &[usize],
    threads: Option<usize>,
    decoupled_cfg: Option<(usize, usize, usize)>,
    counter: Option<&std::sync::atomic::AtomicU64>,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + Clone + Default + Copy + Send + Sync,
{
    if out_shape.contains(&0) {
        let empty = ndarray::ArrayD::<T>::default(ndarray::IxDyn(out_shape));
        return Ok(empty.into_pyarray(py).into_any().unbind());
    }
    if out_shape.is_empty() && selection.selections.is_empty() {
        return read_full_typed::<T>(py, file, var_path, threads);
    }
    let file_cloned = Arc::clone(file);
    let path_owned = var_path.to_string();
    let sel_cloned = selection.clone();
    let (arr, used_pipeline) = detach_scoped(py, threads, move || {
        if let Some((io_conc, eff_threads, prefetch_bytes)) = decoupled_cfg {
            file_cloned.read_variable_slice_decoupled::<T>(
                &path_owned,
                &sel_cloned,
                io_conc,
                eff_threads,
                prefetch_bytes,
            )
        } else if threads == Some(1) {
            file_cloned
                .read_variable_slice::<T>(&path_owned, &sel_cloned)
                .map(|a| (a, false))
        } else {
            file_cloned
                .read_variable_slice_parallel::<T>(&path_owned, &sel_cloned)
                .map(|a| (a, false))
        }
    })
    .map_err(nc_err_to_py)?;
    if used_pipeline {
        if let Some(c) = counter {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn normalize_signed_slice_bound(bound: i64, dim_len: u64) -> u64 {
    let dim_i128 = i128::from(dim_len);
    let raw = i128::from(bound);
    let adjusted = if raw < 0 {
        raw.saturating_add(dim_i128)
    } else {
        raw
    };
    u64::try_from(adjusted.clamp(0, dim_i128)).unwrap_or(0)
}

pub(crate) fn parse_signed_selections(
    selections: Vec<(bool, i64, i64, i64)>,
    var_shape: &[u64],
    var_name: &str,
) -> PyResult<(NcSliceInfo, Vec<usize>)> {
    if selections.len() != var_shape.len() {
        return Err(PyValueError::new_err(format!(
            "selection rank {} does not match variable '{}' rank {}",
            selections.len(),
            var_name,
            var_shape.len()
        )));
    }
    let mut normalized = Vec::with_capacity(selections.len());
    for (axis, (is_slice, start, stop, step)) in selections.into_iter().enumerate() {
        let dim_len = var_shape[axis];
        if !is_slice {
            let dim_i128 = i128::from(dim_len);
            let raw = i128::from(start);
            let idx_i128 = if raw < 0 {
                raw.saturating_add(dim_i128)
            } else {
                raw
            };
            if idx_i128 < 0 || idx_i128 >= dim_i128 {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "index {start} out of bounds for axis {axis} with size {dim_len}"
                )));
            }
            let idx_u64 = u64::try_from(idx_i128).map_err(|_| {
                PyValueError::new_err(format!("index {start} out of range for axis {axis}"))
            })?;
            normalized.push((false, idx_u64, idx_u64.saturating_add(1), 1));
        } else {
            let step_u64 = u64::try_from(step).ok().filter(|&s| s > 0).ok_or_else(|| {
                PyValueError::new_err(format!("selection step must be positive, got {step}"))
            })?;
            let s_start = normalize_signed_slice_bound(start, dim_len);
            let s_stop = normalize_signed_slice_bound(stop, dim_len);
            normalized.push((true, s_start, s_stop, step_u64));
        }
    }
    parse_selections(normalized, var_shape, var_name)
}

pub(crate) fn parse_selections(
    selections: Vec<(bool, u64, u64, u64)>,
    var_shape: &[u64],
    var_name: &str,
) -> PyResult<(NcSliceInfo, Vec<usize>)> {
    if selections.len() != var_shape.len() {
        return Err(PyValueError::new_err(format!(
            "selection rank {} does not match variable '{}' rank {}",
            selections.len(),
            var_name,
            var_shape.len()
        )));
    }
    let mut elems = Vec::with_capacity(selections.len());
    let mut out_shape = Vec::with_capacity(selections.len());
    for (axis, (is_slice, a, b, c)) in selections.into_iter().enumerate() {
        let dim_len = var_shape[axis];
        if !is_slice {
            if a >= dim_len {
                return Err(PyValueError::new_err(format!(
                    "index {a} out of bounds for axis {axis} of size {dim_len}"
                )));
            }
            elems.push(NcSliceInfoElem::Index(a));
        } else {
            if c == 0 {
                return Err(PyValueError::new_err("slice step cannot be zero"));
            }
            let start = a.min(dim_len);
            let end = b.min(dim_len);
            let count = if end > start {
                ((end - start - 1) / c) + 1
            } else {
                0
            };
            let count_usize = usize::try_from(count).map_err(|_| {
                PyValueError::new_err(format!("slice length {count} on axis {axis} exceeds usize"))
            })?;
            out_shape.push(count_usize);
            elems.push(NcSliceInfoElem::Slice {
                start,
                end,
                step: c,
            });
        }
    }
    Ok((NcSliceInfo { selections: elems }, out_shape))
}

#[derive(Clone, Copy)]
pub(crate) struct SingleFileIoConfig {
    pub(crate) io_concurrency: Option<usize>,
    pub(crate) io_prefetch_bytes: usize,
    pub(crate) auto_detect_storage_io: bool,
    pub(crate) rotational_io_concurrency: usize,
    pub(crate) tape_io_concurrency: usize,
    pub(crate) network_io_concurrency: Option<usize>,
}

impl Default for SingleFileIoConfig {
    fn default() -> Self {
        let p = netcdf_planner::PlannerPolicy::default();
        Self {
            io_concurrency: p.default_io_concurrency,
            io_prefetch_bytes: p.default_io_prefetch_bytes,
            auto_detect_storage_io: p.auto_detect_storage_io,
            rotational_io_concurrency: p.rotational_io_concurrency,
            tape_io_concurrency: p.tape_io_concurrency,
            network_io_concurrency: p.network_io_concurrency,
        }
    }
}

/// Lock-free read handle to an opened classic NetCDF (CDF-1/2/5) or NetCDF-4/HDF5 file.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct NcFileHandle {
    file: Arc<NcFile>,
    num_threads: Option<usize>,
    max_read_bytes: Option<usize>,
    storage_mode: NcStorageMode,
    block_cache: Option<Arc<netcdf_reader::BlockCacheStorage>>,
    remote_http: Option<Arc<netcdf_reader::HttpRangeStorage>>,
    io_config: SingleFileIoConfig,
    single_file_decoupled_runs: std::sync::atomic::AtomicU64,
}

impl NcFileHandle {
    fn effective_threads(&self) -> Option<usize> {
        self.num_threads
            .or_else(netcdf_planner::current_scoped_threads)
    }

    fn effective_char_threads(&self, threads: Option<usize>) -> Option<usize> {
        let eff_t = threads.unwrap_or_else(netcdf_planner::effective_parallelism);
        indexing::cap_threads_by_io(threads, self.effective_io_concurrency(eff_t))
    }

    fn decoupled_cfg_for(&self, threads: Option<usize>) -> Option<(usize, usize, usize)> {
        let eff_threads = threads.unwrap_or_else(netcdf_planner::effective_parallelism);
        self.effective_io_concurrency(eff_threads)
            .map(|io_conc| (io_conc, eff_threads, self.io_config.io_prefetch_bytes))
    }

    fn effective_io_concurrency(&self, compute_threads: usize) -> Option<usize> {
        if compute_threads <= 1 {
            return None;
        }
        let medium = self.file.storage_medium();
        if medium == netcdf_reader::StorageMedium::TapeOrOffline {
            let cap = self.io_config.tape_io_concurrency.max(1);
            return (cap < compute_threads).then_some(cap);
        }
        if let Some(explicit) = self.io_config.io_concurrency {
            let cap = explicit.max(1);
            return (cap < compute_threads).then_some(cap);
        }
        if !self.io_config.auto_detect_storage_io
            || medium == netcdf_reader::StorageMedium::SolidState
        {
            return None;
        }
        netcdf_reader::recommend_io_concurrency_for_medium(
            self.file.filesystem_kind(),
            medium,
            compute_threads,
            self.io_config.rotational_io_concurrency,
            self.io_config.tape_io_concurrency,
            self.io_config.network_io_concurrency,
        )
    }
}

fn apply_io_options(
    mut opts: NcOpenOptions,
    strict_snapshot: bool,
    file_locking: Option<&str>,
    consistency_policy: Option<&str>,
    io_max_retries: usize,
    retry_estale: bool,
) -> PyResult<NcOpenOptions> {
    if let Some(raw) = file_locking {
        opts.file_locking =
            Some(FileLockingMode::parse(raw).map_err(|e| PyValueError::new_err(e.to_string()))?);
    }
    if let Some(raw) = consistency_policy {
        opts.consistency_policy =
            ConsistencyPolicy::parse(raw).map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    opts.strict_snapshot = strict_snapshot;
    opts.retry_policy = IoRetryPolicy {
        max_retries: io_max_retries,
        retry_estale,
        ..IoRetryPolicy::default()
    };
    Ok(opts)
}

#[expect(
    clippy::too_many_arguments,
    reason = "applies safety caps, bounded header cache, and safe opt-in filesystem resolvers"
)]
pub(crate) fn apply_safety_and_resolver_options(
    mut opts: NcOpenOptions,
    source_path: Option<&str>,
    preemption: Option<f64>,
    max_chunk_bytes: Option<usize>,
    max_object_header_bytes: Option<usize>,
    max_metadata_cache_bytes: Option<usize>,
    evict_on_close: bool,
    allow_external_files: bool,
    allow_external_links: bool,
    external_base_dir: Option<&str>,
    security: Option<security::PySecurityLimits>,
) -> PyResult<NcOpenOptions> {
    if let Some(w0) = preemption {
        opts.chunk_cache_preemption = w0;
    }
    security::apply_security_opt(
        &mut opts,
        security,
        max_chunk_bytes,
        max_object_header_bytes,
        max_metadata_cache_bytes,
    );
    opts.evict_on_close = evict_on_close;
    if allow_external_files || allow_external_links {
        let base_dir = if let Some(dir) = external_base_dir {
            std::path::PathBuf::from(dir)
        } else if let Some(path) = source_path {
            std::path::Path::new(path)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::path::PathBuf::from("."))
        } else {
            return Err(PyValueError::new_err(
                "external_base_dir is required when enabling external file/link resolution on in-memory data",
            ));
        };
        if allow_external_files {
            opts.external_file_resolver = Some(Arc::new(
                netcdf_reader::FilesystemExternalFileResolver::new(&base_dir),
            ));
        }
        if allow_external_links {
            opts.external_link_resolver = Some(Arc::new(
                netcdf_reader::FilesystemExternalLinkResolver::new(&base_dir),
            ));
        }
    }
    Ok(opts)
}

#[pymethods]
impl NcFileHandle {
    #[staticmethod]
    #[pyo3(signature = (
        path,
        chunk_cache_bytes=67108864,
        chunk_cache_slots=521,
        lossy_metadata=false,
        max_read_bytes=None,
        num_threads=None,
        storage_mode="auto",
        chunk_cache_preemption=None,
        member=None,
        max_archive_bytes=None,
        strict_snapshot=false,
        file_locking=None,
        consistency_policy=None,
        io_max_retries=0,
        retry_estale=false,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
        evict_on_close=false,
        allow_external_files=false,
        allow_external_links=false,
        external_base_dir=None,
        phony_dims=None,
        filter_registry=None,
        security=None,
        io_concurrency=None,
        io_prefetch_bytes=None,
        policy=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "exposes cache, storage, archive, snapshot, locking, SWMR, retry, safety caps, resolvers, phony_dims, filter registry, security limits, planner policy, and thread controls"
    )]
    fn open(
        py: Python<'_>,
        path: &str,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
        storage_mode: &str,
        chunk_cache_preemption: Option<f64>,
        member: Option<&str>,
        max_archive_bytes: Option<usize>,
        strict_snapshot: bool,
        file_locking: Option<&str>,
        consistency_policy: Option<&str>,
        io_max_retries: usize,
        retry_estale: bool,
        max_chunk_bytes: Option<usize>,
        max_object_header_bytes: Option<usize>,
        max_metadata_cache_bytes: Option<usize>,
        evict_on_close: bool,
        allow_external_files: bool,
        allow_external_links: bool,
        external_base_dir: Option<&str>,
        phony_dims: Option<&str>,
        filter_registry: Option<&filters::FilterRegistry>,
        security: Option<&Bound<'_, PyAny>>,
        io_concurrency: Option<usize>,
        io_prefetch_bytes: Option<usize>,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if io_concurrency == Some(0) {
            return Err(PyValueError::new_err(
                "io_concurrency must be positive when set",
            ));
        }
        if io_prefetch_bytes == Some(0) {
            return Err(PyValueError::new_err(
                "io_prefetch_bytes must be positive when set",
            ));
        }
        let parsed_policy = planner::policy_from_py_opt(policy)?;
        let checked_threads = validate_num_threads(num_threads)?;
        let mode = parse_storage_mode(storage_mode)?;
        let w0 = validate_preemption(chunk_cache_preemption)?;
        let parsed_phony = parse_phony_dims(phony_dims)?;
        let parsed_security = security::parse_security_arg(security)?;
        let path_owned = path.to_string();
        let base_opts = make_open_options(
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            mode,
        );
        let opts = apply_io_options(
            base_opts,
            strict_snapshot,
            file_locking,
            consistency_policy,
            io_max_retries,
            retry_estale,
        )?;
        let mut opts = apply_safety_and_resolver_options(
            opts,
            Some(path),
            w0,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            parsed_security,
        )?;
        opts.phony_dims = parsed_phony;
        if let Some(reg) = filter_registry {
            opts.filter_registry = Some(reg.to_rust());
        }
        opts.archive_member = member.map(str::to_string);
        opts.max_archive_bytes = max_archive_bytes;
        let offline_policy = parsed_policy.offline_storage_policy;
        let file = detach_serial(py, move || {
            NcFile::open_with_offline_policy(path_owned, opts, offline_policy)
        })
        .map_err(nc_err_to_py)?;
        let medium = file.storage_medium();
        if medium == netcdf_reader::StorageMedium::TapeOrOffline
            && offline_policy == netcdf_reader::OfflineStoragePolicy::WarnSequential
        {
            let msg = format!(
                "Detected tape/offline storage medium for '{path}'; enforcing sequential I/O (io_concurrency={}).",
                parsed_policy.tape_io_concurrency.max(1)
            );
            emit_runtime_warning(py, &msg)?;
        }
        let eff_prefetch = match io_prefetch_bytes {
            Some(explicit) => explicit,
            None => {
                let mut auto = parsed_policy.default_io_prefetch_bytes.max(1);
                if medium == netcdf_reader::StorageMedium::TapeOrOffline {
                    auto = auto.min(netcdf_planner::session::TAPE_AUTO_PREFETCH_CAP_BYTES);
                }
                auto
            }
        };
        Ok(Self {
            file: Arc::new(file),
            num_threads: checked_threads,
            max_read_bytes,
            storage_mode: mode,
            block_cache: None,
            remote_http: None,
            io_config: SingleFileIoConfig {
                io_concurrency: io_concurrency.or(parsed_policy.default_io_concurrency),
                io_prefetch_bytes: eff_prefetch,
                auto_detect_storage_io: parsed_policy.auto_detect_storage_io,
                rotational_io_concurrency: parsed_policy.rotational_io_concurrency,
                tape_io_concurrency: parsed_policy.tape_io_concurrency,
                network_io_concurrency: parsed_policy.network_io_concurrency,
            },
            single_file_decoupled_runs: std::sync::atomic::AtomicU64::new(0),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        data,
        chunk_cache_bytes=67108864,
        chunk_cache_slots=521,
        lossy_metadata=false,
        max_read_bytes=None,
        num_threads=None,
        chunk_cache_preemption=None,
        member=None,
        max_archive_bytes=None,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
        evict_on_close=false,
        allow_external_files=false,
        allow_external_links=false,
        external_base_dir=None,
        phony_dims=None,
        filter_registry=None,
        security=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors NcFileHandle::open cache, guard, safety cap, resolver, archive, phony_dims, filter registry, security limits, and thread controls"
    )]
    fn from_bytes(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
        chunk_cache_preemption: Option<f64>,
        member: Option<&str>,
        max_archive_bytes: Option<usize>,
        max_chunk_bytes: Option<usize>,
        max_object_header_bytes: Option<usize>,
        max_metadata_cache_bytes: Option<usize>,
        evict_on_close: bool,
        allow_external_files: bool,
        allow_external_links: bool,
        external_base_dir: Option<&str>,
        phony_dims: Option<&str>,
        filter_registry: Option<&filters::FilterRegistry>,
        security: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let w0 = validate_preemption(chunk_cache_preemption)?;
        let parsed_phony = parse_phony_dims(phony_dims)?;
        let parsed_security = security::parse_security_arg(security)?;
        let owner = acquire_bytes_owner(py, data)?;
        let base_opts = make_open_options(
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            NcStorageMode::Auto,
        );
        let mut opts = apply_safety_and_resolver_options(
            base_opts,
            None,
            w0,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            parsed_security,
        )?;
        opts.phony_dims = parsed_phony;
        if let Some(reg) = filter_registry {
            opts.filter_registry = Some(reg.to_rust());
        }
        opts.archive_member = member.map(str::to_string);
        opts.max_archive_bytes = max_archive_bytes;
        let file =
            detach_serial(py, move || NcFile::from_owner(owner, opts)).map_err(nc_err_to_py)?;
        Ok(Self {
            file: Arc::new(file),
            num_threads: checked_threads,
            max_read_bytes,
            storage_mode: NcStorageMode::Auto,
            block_cache: None,
            remote_http: None,
            io_config: SingleFileIoConfig::default(),
            single_file_decoupled_runs: std::sync::atomic::AtomicU64::new(0),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (
        url,
        chunk_cache_bytes=67108864,
        chunk_cache_slots=521,
        lossy_metadata=false,
        max_read_bytes=None,
        num_threads=None,
        chunk_cache_preemption=None,
        block_size=netcdf_reader::DEFAULT_REMOTE_BLOCK_SIZE,
        max_blocks=netcdf_reader::DEFAULT_REMOTE_MAX_BLOCKS,
        max_concurrency=8,
        max_coalesce_gap=netcdf_reader::DEFAULT_COALESCE_MAX_GAP_BYTES,
        max_coalesce_bytes=None,
        connect_timeout_s=10.0,
        read_timeout_s=30.0,
        max_retries=3,
        retry_base_backoff_s=0.1,
        retry_max_backoff_s=5.0,
        headers=None,
        follow_redirects=true,
        max_redirects=None,
        member=None,
        max_archive_bytes=None,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
        evict_on_close=false,
        allow_external_files=false,
        allow_external_links=false,
        external_base_dir=None,
        phony_dims=None,
        filter_registry=None,
        security=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "exposes HTTP transport, retry, coalescing, block cache, safety caps, resolvers, and NetCDF open controls"
    )]
    fn open_http(
        py: Python<'_>,
        url: &str,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
        chunk_cache_preemption: Option<f64>,
        block_size: usize,
        max_blocks: usize,
        max_concurrency: usize,
        max_coalesce_gap: u64,
        max_coalesce_bytes: Option<usize>,
        connect_timeout_s: f64,
        read_timeout_s: f64,
        max_retries: usize,
        retry_base_backoff_s: f64,
        retry_max_backoff_s: f64,
        headers: Option<Vec<(String, String)>>,
        follow_redirects: bool,
        max_redirects: Option<usize>,
        member: Option<&str>,
        max_archive_bytes: Option<usize>,
        max_chunk_bytes: Option<usize>,
        max_object_header_bytes: Option<usize>,
        max_metadata_cache_bytes: Option<usize>,
        evict_on_close: bool,
        allow_external_files: bool,
        allow_external_links: bool,
        external_base_dir: Option<&str>,
        phony_dims: Option<&str>,
        filter_registry: Option<&filters::FilterRegistry>,
        security: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let safety = remote::RemoteOpenSafety {
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            phony_dims,
            filter_registry,
            security: security::parse_security_arg(security)?,
        };
        remote::open_http_impl(
            py,
            url,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
            chunk_cache_preemption,
            block_size,
            max_blocks,
            max_concurrency,
            max_coalesce_gap,
            max_coalesce_bytes,
            connect_timeout_s,
            read_timeout_s,
            max_retries,
            retry_base_backoff_s,
            retry_max_backoff_s,
            headers,
            follow_redirects,
            max_redirects,
            member,
            max_archive_bytes,
            safety,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (
        total_len,
        reader,
        chunk_cache_bytes=67108864,
        chunk_cache_slots=521,
        lossy_metadata=false,
        max_read_bytes=None,
        num_threads=None,
        chunk_cache_preemption=None,
        block_size=netcdf_reader::DEFAULT_REMOTE_BLOCK_SIZE,
        max_blocks=netcdf_reader::DEFAULT_REMOTE_MAX_BLOCKS,
        member=None,
        max_archive_bytes=None,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
        evict_on_close=false,
        allow_external_files=false,
        allow_external_links=false,
        external_base_dir=None,
        phony_dims=None,
        filter_registry=None,
        security=None,
        batch_reader=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors open_http controls for custom Python range readers"
    )]
    fn from_range_reader(
        py: Python<'_>,
        total_len: u64,
        reader: Py<PyAny>,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
        chunk_cache_preemption: Option<f64>,
        block_size: usize,
        max_blocks: usize,
        member: Option<&str>,
        max_archive_bytes: Option<usize>,
        max_chunk_bytes: Option<usize>,
        max_object_header_bytes: Option<usize>,
        max_metadata_cache_bytes: Option<usize>,
        evict_on_close: bool,
        allow_external_files: bool,
        allow_external_links: bool,
        external_base_dir: Option<&str>,
        phony_dims: Option<&str>,
        filter_registry: Option<&filters::FilterRegistry>,
        security: Option<&Bound<'_, PyAny>>,
        batch_reader: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let safety = remote::RemoteOpenSafety {
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            phony_dims,
            filter_registry,
            security: security::parse_security_arg(security)?,
        };
        remote::from_range_reader_impl(
            py,
            total_len,
            reader,
            batch_reader,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
            chunk_cache_preemption,
            block_size,
            max_blocks,
            member,
            max_archive_bytes,
            safety,
        )
    }

    fn cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        match &self.block_cache {
            Some(cache) => Ok(Some(remote::cache_stats_to_dict(py, cache.stats())?)),
            None => Ok(None),
        }
    }

    #[pyo3(signature = (
        *,
        output_format="cdl",
        header_only=false,
        coord_data_only=false,
        dataset_name=None,
        location=None,
        output_path=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors dump_cdl options for open NcFileHandle snapshots"
    )]
    fn dump_cdl(
        &self,
        py: Python<'_>,
        output_format: &str,
        header_only: bool,
        coord_data_only: bool,
        dataset_name: Option<&str>,
        location: Option<&str>,
        output_path: Option<&str>,
    ) -> PyResult<Option<String>> {
        cdl::dump_nc_file_py(
            py,
            Arc::clone(&self.file),
            output_format,
            header_only,
            coord_data_only,
            dataset_name,
            location,
            output_path,
        )
    }

    fn remote_io_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        match &self.remote_http {
            Some(http) => Ok(Some(remote::remote_stats_to_dict(py, http.stats())?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn format(&self) -> &'static str {
        format_str(self.file.format())
    }

    #[getter]
    fn max_read_bytes(&self) -> Option<usize> {
        self.max_read_bytes
    }

    #[getter]
    fn num_threads(&self) -> Option<usize> {
        self.num_threads
    }

    #[getter]
    fn storage_mode(&self) -> &'static str {
        storage_mode_str(self.storage_mode)
    }

    #[getter]
    fn resolved_storage_mode(&self) -> &'static str {
        self.file.storage_kind()
    }

    #[getter]
    fn filesystem_kind(&self) -> &'static str {
        self.file.filesystem_kind().as_str()
    }

    #[getter]
    fn storage_medium(&self) -> &'static str {
        self.file.storage_medium().as_str()
    }

    #[getter]
    fn io_concurrency(&self) -> Option<usize> {
        self.io_config.io_concurrency
    }

    #[getter]
    fn io_prefetch_bytes(&self) -> usize {
        self.io_config.io_prefetch_bytes
    }

    #[getter]
    fn single_file_decoupled_runs(&self) -> u64 {
        self.single_file_decoupled_runs
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[getter]
    fn file_locking(&self) -> &'static str {
        self.file.file_locking_mode().as_str()
    }

    fn chunk_cache_config<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        let Some(cfg) = self.file.chunk_cache_config() else {
            return Ok(None);
        };
        Ok(Some(batch_manifest::cache_config_to_py_dict(py, cfg)?))
    }

    fn get_chunk_cache(&self) -> Option<(usize, usize, f64)> {
        self.file.get_chunk_cache()
    }

    #[pyo3(signature = (size=None, nelems=None, preemption=None))]
    fn set_chunk_cache(
        &self,
        size: Option<usize>,
        nelems: Option<usize>,
        preemption: Option<f64>,
    ) -> PyResult<()> {
        let Some((cur_size, cur_nelems, cur_w0)) = self.file.get_chunk_cache() else {
            return Err(nc_err_to_py(netcdf_reader::Error::UnsupportedFeature(
                "chunk cache tuning requires a NetCDF-4 file".into(),
            )));
        };
        let eff_w0 = validate_preemption(preemption)?.unwrap_or(cur_w0);
        self.file
            .set_chunk_cache(
                size.unwrap_or(cur_size),
                nelems.unwrap_or(cur_nelems),
                eff_w0,
            )
            .map_err(nc_err_to_py)
    }

    fn chunk_cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        let Some(stats) = self.file.chunk_cache_stats() else {
            return Ok(None);
        };
        Ok(Some(batch_manifest::cache_stats_to_py_dict(py, stats)?))
    }

    #[pyo3(signature = (name, group_path=None))]
    fn get_var_chunk_cache(
        &self,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Option<(usize, usize, f64)>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let cfg = self
            .file
            .get_var_chunk_cache(&full_path)
            .map_err(nc_err_to_py)?;
        Ok(cfg.map(|c| (c.max_bytes, c.max_slots, c.preemption)))
    }

    #[pyo3(signature = (name, size=None, nelems=None, preemption=None, group_path=None))]
    fn set_var_chunk_cache(
        &self,
        name: &str,
        size: Option<usize>,
        nelems: Option<usize>,
        preemption: Option<f64>,
        group_path: Option<&str>,
    ) -> PyResult<()> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let Some(cur) = self
            .file
            .get_var_chunk_cache(&full_path)
            .map_err(nc_err_to_py)?
        else {
            return Err(nc_err_to_py(netcdf_reader::Error::UnsupportedFeature(
                "per-variable chunk cache requires a NetCDF-4 file".into(),
            )));
        };
        let eff_w0 = validate_preemption(preemption)?.unwrap_or(cur.preemption);
        self.file
            .set_var_chunk_cache(
                &full_path,
                size.unwrap_or(cur.max_bytes),
                nelems.unwrap_or(cur.max_slots),
                eff_w0,
            )
            .map_err(nc_err_to_py)
    }

    #[pyo3(signature = (name, group_path=None))]
    fn var_chunk_cache_stats<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let Some(stats) = self
            .file
            .var_chunk_cache_stats(&full_path)
            .map_err(nc_err_to_py)?
        else {
            return Ok(None);
        };
        Ok(Some(batch_manifest::cache_stats_to_py_dict(py, stats)?))
    }

    #[pyo3(signature = (
        name,
        fastest_axis,
        budget_bytes,
        *,
        slot_multiplier=netcdf_reader::DEFAULT_CACHE_SLOT_MULTIPLIER,
        min_slots=netcdf_reader::DEFAULT_MIN_AUTO_CACHE_SLOTS,
        preemption=netcdf_reader::DEFAULT_CHUNK_CACHE_PREEMPTION,
        group_path=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ChunkCacheAutoPolicy fields and dataset selector"
    )]
    fn auto_size_var_chunk_cache<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        fastest_axis: usize,
        budget_bytes: usize,
        slot_multiplier: usize,
        min_slots: usize,
        preemption: f64,
        group_path: Option<&str>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let policy = netcdf_reader::ChunkCacheAutoPolicy {
            slot_multiplier,
            min_slots,
            preemption,
        };
        let Some(cfg) = self
            .file
            .auto_size_var_chunk_cache(&full_path, fastest_axis, budget_bytes, policy)
            .map_err(nc_err_to_py)?
        else {
            return Ok(None);
        };
        Ok(Some(batch_manifest::cache_config_to_py_dict(py, cfg)?))
    }

    fn header_cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyDict>>> {
        let Some(stats) = self.file.header_cache_stats() else {
            return Ok(None);
        };
        Ok(Some(batch_manifest::header_cache_stats_to_py_dict(
            py, stats,
        )?))
    }

    #[pyo3(signature = (name, group_path=None))]
    fn variable_manifest<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let path_owned = full_path;
        let manifest = detach_serial(py, move || file_cloned.variable_manifest(&path_owned))
            .map_err(nc_err_to_py)?;
        batch_manifest::manifest_to_py_dict(py, &manifest, None)
    }

    #[pyo3(signature = (name, *, group_path=None, chunk_coords=None, include_bytes=true))]
    fn read_raw_chunks<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        chunk_coords: Option<Vec<Vec<u64>>>,
        include_bytes: bool,
    ) -> PyResult<Py<PyDict>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let batch = detach_serial(py, move || {
            file_cloned.read_raw_chunks(&full_path, chunk_coords.as_deref(), include_bytes)
        })
        .map_err(nc_err_to_py)?;
        batch_manifest::raw_chunk_batch_to_py_dict(py, &batch, include_bytes)
    }

    fn all_variable_manifests<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let file_cloned = Arc::clone(&self.file);
        let entries = detach_serial(py, move || file_cloned.all_variable_manifests())
            .map_err(nc_err_to_py)?;
        let out = PyDict::new(py);
        for (name, manifest) in &entries {
            let key = name.trim_start_matches('/');
            out.set_item(
                key,
                batch_manifest::manifest_to_py_dict(py, manifest, None)?,
            )?;
        }
        Ok(out.unbind())
    }

    #[pyo3(signature = (attr_name, var_name=None, group_path=None))]
    fn attribute_metadata<'py>(
        &self,
        py: Python<'py>,
        attr_name: &str,
        var_name: Option<&str>,
        group_path: Option<&str>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let file_cloned = Arc::clone(&self.file);
        let var_full = var_name.map(|v| qualify_var_path(group_path.unwrap_or(""), v));
        let grp_owned = group_path.unwrap_or("").to_string();
        let attr_owned = attr_name.to_string();
        let meta = detach_serial(py, move || match var_full {
            Some(full_path) => file_cloned.variable_attribute_meta(&full_path, &attr_owned),
            None => file_cloned.group_attribute_meta(&grp_owned, &attr_owned),
        })
        .map_err(nc_err_to_py)?;
        batch_manifest::attr_meta_to_py_dict(py, meta)
    }

    #[pyo3(signature = (
        requests,
        *,
        group_path=None,
        on_error="raise",
        max_gap_bytes=netcdf_reader::DEFAULT_COALESCE_MAX_GAP_BYTES,
        max_coalesced_bytes=None,
        max_memory_bytes=None,
        use_parallel_decode=true,
    ))]
    #[expect(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "exposes cross-variable batch read planner controls and Python selection tuples"
    )]
    fn read_many<'py>(
        &self,
        py: Python<'py>,
        requests: Vec<(
            String,
            Option<Vec<(bool, u64, u64, u64)>>,
            Vec<usize>,
            Option<Vec<(Vec<(bool, u64, u64, u64)>, Vec<usize>)>>,
        )>,
        group_path: Option<&str>,
        on_error: &str,
        max_gap_bytes: u64,
        max_coalesced_bytes: Option<usize>,
        max_memory_bytes: Option<usize>,
        use_parallel_decode: bool,
    ) -> PyResult<Py<PyList>> {
        let threads = self.effective_threads();
        let io_cap = self.effective_io_concurrency(
            threads.unwrap_or_else(netcdf_planner::effective_parallelism),
        );
        batch_manifest::read_many_impl(
            py,
            &self.file,
            requests,
            group_path,
            on_error,
            max_gap_bytes,
            max_coalesced_bytes,
            max_memory_bytes,
            use_parallel_decode,
            threads,
            io_cap,
        )
    }

    #[pyo3(signature = (name, group_path=None))]
    fn chunk_manifest<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let path_owned = full_path;
        let summary = detach_serial(py, move || -> netcdf_reader::Result<ManifestSummary> {
            match file_cloned.chunk_manifest(&path_owned)? {
                Some(manifest) => Ok(ManifestSummary::from_hdf5(&manifest)),
                None => {
                    let var = file_cloned.variable(&path_owned)?;
                    Ok(ManifestSummary::from_classic_var(var))
                }
            }
        })
        .map_err(nc_err_to_py)?;
        Ok(Some(summary.to_py_dict(py)?.unbind()))
    }

    #[pyo3(signature = (name, group_path=None))]
    fn variable_filters<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let path_owned = full_path;
        let filters = detach_serial(py, move || file_cloned.variable_filters(&path_owned))
            .map_err(nc_err_to_py)?;
        let out = PyList::empty(py);
        for (id, cname, client_data) in filters {
            let d = PyDict::new(py);
            d.set_item("id", id)?;
            d.set_item("name", cname)?;
            d.set_item("client_data", client_data)?;
            out.append(d)?;
        }
        Ok(out.unbind())
    }

    #[pyo3(signature = (name, group_path=None))]
    fn variable_storage_meta<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let path_owned = full_path;
        let meta = detach_serial(py, move || file_cloned.variable_storage_meta(&path_owned))
            .map_err(nc_err_to_py)?;
        Ok(storage_meta_to_py_dict(py, &meta)?.unbind())
    }

    #[pyo3(signature = (name, group_path=None))]
    fn variable_attrs<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let path_owned = full_path;
        let attrs = detach_serial(py, move || file_cloned.variable_attributes(&path_owned))
            .map_err(nc_err_to_py)?;
        Ok(attrs_to_py_dict(py, &attrs)?.unbind())
    }

    #[pyo3(signature = (group_path=None))]
    fn group_metadata_compat<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyTuple>> {
        ensure_light_metadata_detached(py, &self.file)?;
        let group = light_group_by_path(&self.file, group_path)?;
        let mut var_items: Vec<Bound<'py, PyTuple>> = Vec::with_capacity(group.variables.len());
        for var in &group.variables {
            let dim_names: Vec<&str> = var.dimensions.iter().map(|d| d.name.as_str()).collect();
            let shape: Vec<u64> = var.shape();
            let udt_py: Bound<'py, PyAny> = match udt_info_to_py(py, &var.dtype)? {
                Some(obj) => obj.into_bound(py),
                None => py.None().into_bound(py),
            };
            var_items.push(PyTuple::new(
                py,
                [
                    var.name.as_str().into_pyobject(py)?.into_any(),
                    PyTuple::new(py, dim_names)?.into_any(),
                    PyTuple::new(py, shape)?.into_any(),
                    nc_type_str(&var.dtype).into_pyobject(py)?.into_any(),
                    udt_py,
                ],
            )?);
        }
        let vars = PyList::new(py, var_items)?;
        pack_group_metadata_tuple(py, group, vars)
    }

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn group_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyTuple>> {
        ensure_root_metadata_detached(py, &self.file)?;
        let group = group_by_path(&self.file, group_path)?;
        let vars = vars_to_py_list(
            py,
            &self.file,
            group_path.unwrap_or(""),
            &group.variables,
            schema_version,
        )?;
        pack_group_metadata_tuple(py, group, vars)
    }

    #[getter]
    fn has_committed_types(&self) -> PyResult<bool> {
        self.file.has_committed_types().map_err(nc_err_to_py)
    }

    #[pyo3(signature = (group_path=None))]
    fn group_udt_types<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let file_cloned = Arc::clone(&self.file);
        let grp_owned = group_path.unwrap_or("").to_string();
        let types = detach_serial(py, move || file_cloned.group_committed_types(&grp_owned))
            .map_err(nc_err_to_py)?;
        let enums = PyList::empty(py);
        let compounds = PyList::empty(py);
        let vlens = PyList::empty(py);
        for (name, nc_type) in types {
            let Some(info_obj) = udt_info_to_py(py, &nc_type)? else {
                continue;
            };
            let info_bound = info_obj.into_bound(py);
            let info_dict = info_bound.cast::<PyDict>()?;
            info_dict.set_item("name", &name)?;
            match nc_type {
                NcType::Enum { .. } => enums.append(info_dict)?,
                NcType::Compound { .. } => compounds.append(info_dict)?,
                NcType::VLen { .. } => vlens.append(info_dict)?,
                _ => {}
            }
        }
        let out = PyDict::new(py);
        out.set_item("enum", enums)?;
        out.set_item("compound", compounds)?;
        out.set_item("vlen", vlens)?;
        Ok(out.unbind())
    }

    #[pyo3(signature = (name, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        validate_udt_modes(compound_mode, enum_mode)?;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, dtype, _chunk_shape) =
            light_variable_schema_detached(py, &self.file, &full_path)?;
        let threads = self.effective_threads();
        match dtype {
            NcType::Byte => read_full_typed_with_io::<i8>(py, self, &full_path, &shape, threads),
            NcType::UByte => read_full_typed_with_io::<u8>(py, self, &full_path, &shape, threads),
            NcType::Short => read_full_typed_with_io::<i16>(py, self, &full_path, &shape, threads),
            NcType::UShort => read_full_typed_with_io::<u16>(py, self, &full_path, &shape, threads),
            NcType::Int => read_full_typed_with_io::<i32>(py, self, &full_path, &shape, threads),
            NcType::UInt => read_full_typed_with_io::<u32>(py, self, &full_path, &shape, threads),
            NcType::Int64 => read_full_typed_with_io::<i64>(py, self, &full_path, &shape, threads),
            NcType::UInt64 => read_full_typed_with_io::<u64>(py, self, &full_path, &shape, threads),
            NcType::Float => read_full_typed_with_io::<f32>(py, self, &full_path, &shape, threads),
            NcType::Double => read_full_typed_with_io::<f64>(py, self, &full_path, &shape, threads),
            NcType::Char => {
                let file_cloned = Arc::clone(&self.file);
                let path_owned = full_path;
                let char_threads = self.effective_char_threads(threads);
                let arr = detach_scoped(py, char_threads, move || {
                    if char_threads == Some(1) {
                        file_cloned.read_char_bytes(&path_owned)
                    } else {
                        file_cloned.read_char_bytes_parallel(&path_owned)
                    }
                })
                .map_err(nc_err_to_py)?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }
            NcType::String => {
                let out_shape: Vec<usize> = shape
                    .iter()
                    .map(|&d| usize::try_from(d))
                    .collect::<Result<_, _>>()
                    .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
                read_strings_py(py, &self.file, full_path, &shape, None, &out_shape, threads)
            }
            NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => {
                let out_shape: Vec<usize> = shape
                    .iter()
                    .map(|&d| usize::try_from(d))
                    .collect::<Result<_, _>>()
                    .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
                read_structured_or_dict_py(
                    py,
                    &self.file,
                    full_path,
                    &dtype,
                    None,
                    &out_shape,
                    threads,
                    decode_complex,
                    compound_mode,
                    enum_mode,
                )
            }
        }
    }

    #[pyo3(signature = (name, selections, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        validate_udt_modes(compound_mode, enum_mode)?;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, dtype, _chunk_shape) =
            light_variable_schema_detached(py, &self.file, &full_path)?;
        let (slice_info, out_shape) = parse_selections(selections, &shape, &full_path)?;
        let sel_opt = if out_shape.is_empty() && slice_info.selections.is_empty() {
            None
        } else {
            Some(&slice_info)
        };
        let threads = self.effective_threads();
        let decoupled_cfg = self.decoupled_cfg_for(threads);
        let counter = Some(&self.single_file_decoupled_runs);

        match dtype {
            NcType::Byte => read_slice_typed_with_io::<i8>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UByte => read_slice_typed_with_io::<u8>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Short => read_slice_typed_with_io::<i16>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UShort => read_slice_typed_with_io::<u16>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Int => read_slice_typed_with_io::<i32>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UInt => read_slice_typed_with_io::<u32>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Int64 => read_slice_typed_with_io::<i64>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UInt64 => read_slice_typed_with_io::<u64>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Float => read_slice_typed_with_io::<f32>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Double => read_slice_typed_with_io::<f64>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Char => {
                if out_shape.contains(&0) {
                    let empty = ndarray::ArrayD::<u8>::default(ndarray::IxDyn(&out_shape));
                    return Ok(empty.into_pyarray(py).into_any().unbind());
                }
                let file_cloned = Arc::clone(&self.file);
                let path_owned = full_path;
                let char_threads = self.effective_char_threads(threads);
                let arr = detach_scoped(py, char_threads, move || {
                    if char_threads == Some(1) {
                        file_cloned.read_char_slice(&path_owned, &slice_info)
                    } else {
                        file_cloned.read_char_slice_parallel(&path_owned, &slice_info)
                    }
                })
                .map_err(nc_err_to_py)?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }
            NcType::String => read_strings_py(
                py, &self.file, full_path, &shape, sel_opt, &out_shape, threads,
            ),
            NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => read_structured_or_dict_py(
                py,
                &self.file,
                full_path,
                &dtype,
                sel_opt,
                &out_shape,
                threads,
                decode_complex,
                compound_mode,
                enum_mode,
            ),
        }
    }

    #[pyo3(signature = (group_path=None))]
    fn group_paths(&self, py: Python<'_>, group_path: Option<&str>) -> PyResult<Vec<String>> {
        let group = group_by_path_detached(py, &self.file, group_path)?;
        let root_path = cf::normalize_group_arg(group_path);
        let start = if root_path == "/" {
            "/".to_string()
        } else {
            format!("/{root_path}")
        };
        let mut out = Vec::new();
        collect_group_paths(&group, &start, &mut out);
        Ok(out)
    }

    #[pyo3(signature = (name, mask=true, unpack=true, mask_default_fill=true, group_path=None))]
    fn read_variable_decoded<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        mask: bool,
        unpack: bool,
        mask_default_fill: bool,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file_cloned = Arc::clone(&self.file);
        let decoded = detach_scoped(py, self.num_threads, move || {
            file_cloned.read_variable_decoded(&full_path, mask, unpack, mask_default_fill)
        })
        .map_err(nc_err_to_py)?;
        match decoded {
            CfDecodedArray::Float32(arr) => Ok(arr.into_pyarray(py).into_any().unbind()),
            CfDecodedArray::Float64(arr) => Ok(arr.into_pyarray(py).into_any().unbind()),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors NcFileHandle slice/decode options in the Python binding"
    )]
    #[pyo3(signature = (name, selections, mask=true, unpack=true, mask_default_fill=true, group_path=None))]
    fn read_slice_decoded<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        mask: bool,
        unpack: bool,
        mask_default_fill: bool,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let var = variable_detached(py, &self.file, &full_path)?;
        let shape = var.shape();
        let (slice_info, _out_shape) = parse_selections(selections, &shape, &full_path)?;
        let file_cloned = Arc::clone(&self.file);
        let decoded = detach_scoped(py, self.num_threads, move || {
            file_cloned.read_variable_slice_decoded(
                &full_path,
                &slice_info,
                mask,
                unpack,
                mask_default_fill,
            )
        })
        .map_err(nc_err_to_py)?;
        match decoded {
            CfDecodedArray::Float32(arr) => Ok(arr.into_pyarray(py).into_any().unbind()),
            CfDecodedArray::Float64(arr) => Ok(arr.into_pyarray(py).into_any().unbind()),
        }
    }

    #[pyo3(signature = (group_path=None))]
    fn group_links(
        &self,
        py: Python<'_>,
        group_path: Option<&str>,
    ) -> PyResult<Vec<(String, String, String, Option<String>)>> {
        let file = Arc::clone(&self.file);
        let rel = cf::normalize_group_arg(group_path);
        detach_serial(py, move || file.group_links(&rel)).map_err(nc_err_to_py)
    }

    #[pyo3(signature = (group_path=None, schema_version=1))]
    fn walk_groups_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        schema_version: u8,
    ) -> PyResult<Py<PyList>> {
        let group = group_by_path_detached(py, &self.file, group_path)?;
        let root_path = cf::normalize_group_arg(group_path);
        let start = if root_path == "/" {
            "/".to_string()
        } else {
            format!("/{root_path}")
        };
        let mut out = Vec::new();
        collect_groups_metadata(py, &self.file, &group, &start, schema_version, &mut out)?;
        Ok(PyList::new(py, out)?.unbind())
    }

    #[pyo3(signature = (name, axes, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_outer<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        validate_udt_modes(compound_mode, enum_mode)?;
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, dtype, chunk_shape) =
            light_variable_schema_detached(py, &self.file, &full_path)?;
        let (parsed_axes, out_shape) = indexing::parse_outer_axes(axes, &shape, &full_path)?;
        let threads = self.effective_threads();
        let cs = chunk_shape.as_deref();
        let decoupled_cfg = self.decoupled_cfg_for(threads);
        let counter = Some(&self.single_file_decoupled_runs);

        match dtype {
            NcType::Byte => indexing::read_outer_typed_with_io::<i8>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UByte => indexing::read_outer_typed_with_io::<u8>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Short => indexing::read_outer_typed_with_io::<i16>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UShort => indexing::read_outer_typed_with_io::<u16>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Int => indexing::read_outer_typed_with_io::<i32>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UInt => indexing::read_outer_typed_with_io::<u32>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Int64 => indexing::read_outer_typed_with_io::<i64>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::UInt64 => indexing::read_outer_typed_with_io::<u64>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Float => indexing::read_outer_typed_with_io::<f32>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Double => indexing::read_outer_typed_with_io::<f64>(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg,
                counter,
            ),
            NcType::Char => indexing::read_outer_char(
                py,
                &self.file,
                full_path,
                &parsed_axes,
                &out_shape,
                cs,
                threads,
                decoupled_cfg.map(|(io, _, _)| io),
            ),
            NcType::String
            | NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => indexing::read_outer_object_with_modes(
                py,
                indexing::VarReadTarget {
                    file: &self.file,
                    full_path,
                    shape: &shape,
                    chunk_shape: cs,
                    threads,
                    io_cap: decoupled_cfg.map(|(io, _, _)| io),
                    decoupled_cfg,
                    counter,
                },
                &dtype,
                &parsed_axes,
                &out_shape,
                decode_complex,
                compound_mode,
                enum_mode,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors read_outer complex, compound, and enum decode options"
    )]
    #[pyo3(signature = (name, axes, vec_shape, group_path=None, decode_complex=true, compound_mode="dict", enum_mode="object"))]
    fn read_vectorized<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        vec_shape: Vec<usize>,
        group_path: Option<&str>,
        decode_complex: bool,
        compound_mode: &str,
        enum_mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (shape, dtype, chunk_shape) =
            light_variable_schema_detached(py, &self.file, &full_path)?;
        let plan = indexing::parse_vectorized_axes(axes, vec_shape, &shape, &full_path)?;
        let threads = self.effective_threads();
        let decoupled_cfg = self.decoupled_cfg_for(threads);
        let io_cap = decoupled_cfg.map(|(io, _, _)| io);
        let counter = Some(&self.single_file_decoupled_runs);
        let target = indexing::VarReadTarget {
            file: &self.file,
            full_path,
            shape: &shape,
            chunk_shape: chunk_shape.as_deref(),
            threads,
            io_cap,
            decoupled_cfg,
            counter,
        };

        match dtype {
            NcType::Byte => indexing::read_vectorized_typed::<i8>(py, target, &plan),
            NcType::UByte => indexing::read_vectorized_typed::<u8>(py, target, &plan),
            NcType::Short => indexing::read_vectorized_typed::<i16>(py, target, &plan),
            NcType::UShort => indexing::read_vectorized_typed::<u16>(py, target, &plan),
            NcType::Int => indexing::read_vectorized_typed::<i32>(py, target, &plan),
            NcType::UInt => indexing::read_vectorized_typed::<u32>(py, target, &plan),
            NcType::Int64 => indexing::read_vectorized_typed::<i64>(py, target, &plan),
            NcType::UInt64 => indexing::read_vectorized_typed::<u64>(py, target, &plan),
            NcType::Float => indexing::read_vectorized_typed::<f32>(py, target, &plan),
            NcType::Double => indexing::read_vectorized_typed::<f64>(py, target, &plan),
            NcType::Char => indexing::read_vectorized_char(py, target, &plan),
            NcType::String
            | NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => indexing::read_vectorized_object(
                py,
                target,
                &dtype,
                &plan,
                decode_complex,
                compound_mode,
                enum_mode,
            ),
        }
    }

    #[pyo3(signature = (group_path=None))]
    fn cf_coordinate_axes<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        cf::coordinate_axes(py, &self.file, group_path)
    }

    #[pyo3(signature = (name, group_path=None))]
    fn cf_variable_axes<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::variable_axes(py, &self.file, &full_path)
    }

    #[pyo3(signature = (name, group_path=None))]
    fn cf_variable_bounds(&self, name: &str, group_path: Option<&str>) -> PyResult<Option<String>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::variable_bounds(&self.file, &full_path)
    }

    #[pyo3(signature = (name, group_path=None))]
    fn cf_variable_crs<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::variable_crs(py, &self.file, &full_path)
    }

    #[pyo3(signature = (group_path=None))]
    fn cf_time_coordinates<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyList>> {
        cf::time_coordinates(py, &self.file, group_path)
    }

    #[pyo3(signature = (group_path=None))]
    fn cf_time_coordinates_with_errors<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyTuple>> {
        cf::time_coordinates_with_errors(py, &self.file, group_path)
    }

    #[pyo3(signature = (name, group_path=None))]
    fn cf_variable_time_coordinate<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::variable_time_coordinate(py, &self.file, &full_path)
    }

    #[pyo3(signature = (group_path=None))]
    fn cf_time_variables<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyTuple>> {
        cf::time_variables(py, &self.file, group_path)
    }

    #[pyo3(signature = (name, group_path=None, time_unit=None, allow_rounding=false))]
    fn decode_cf_time_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        time_unit: Option<&str>,
        allow_rounding: bool,
    ) -> PyResult<Py<PyTuple>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::decode_time_variable(
            py,
            &self.file,
            full_path,
            self.effective_threads(),
            time_unit,
            allow_rounding,
        )
    }

    #[pyo3(signature = (name, group_path=None, time_unit="ns", allow_rounding=false))]
    fn decode_cf_time_variable_checked<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        time_unit: &str,
        allow_rounding: bool,
    ) -> PyResult<Py<PyTuple>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::decode_time_variable_checked(
            py,
            &self.file,
            full_path,
            self.effective_threads(),
            time_unit,
            allow_rounding,
        )
    }

    #[pyo3(signature = (name, group_path=None, time_unit=None, allow_rounding=false))]
    fn decode_wrf_times<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        time_unit: Option<&str>,
        allow_rounding: bool,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        cf::decode_wrf_times(py, &self.file, full_path, time_unit, allow_rounding)
    }

    #[pyo3(signature = (name, group_path=None, selections=None, order="C", read_only=false))]
    fn read_tensor(
        &self,
        py: Python<'_>,
        name: &str,
        group_path: Option<&str>,
        selections: Option<Vec<(bool, i64, i64, i64)>>,
        order: &str,
        read_only: bool,
    ) -> PyResult<dlpack::DlpackTensor> {
        let (full_path, parsed) =
            self.resolve_optional_selections(py, name, group_path, selections)?;
        dlpack::read_tensor(
            py,
            &self.file,
            full_path,
            parsed,
            order,
            read_only,
            self.effective_threads(),
        )
    }

    #[pyo3(signature = (name, group_path=None, selections=None, order="C", read_only=false, max_version=None, copy=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors DLPack v1.0 export options together with optional hyperslab selection"
    )]
    fn read_dlpack<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
        selections: Option<Vec<(bool, i64, i64, i64)>>,
        order: &str,
        read_only: bool,
        max_version: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let (full_path, parsed) =
            self.resolve_optional_selections(py, name, group_path, selections)?;
        dlpack::read_dlpack(
            py,
            &self.file,
            full_path,
            parsed,
            order,
            read_only,
            max_version,
            copy,
            self.effective_threads(),
        )
    }

    #[pyo3(signature = (name, group_path=None, selections=None, mask_fill=true, scale_values=true, nan_as_null=false))]
    fn variable_to_arrow(
        &self,
        py: Python<'_>,
        name: &str,
        group_path: Option<&str>,
        selections: Option<Vec<(bool, i64, i64, i64)>>,
        mask_fill: bool,
        scale_values: bool,
        nan_as_null: bool,
    ) -> PyResult<arrow_ffi::ArrowArrayHolder> {
        let (full_path, parsed) =
            self.resolve_optional_selections(py, name, group_path, selections)?;
        let file_cloned = Arc::clone(&self.file);
        let sel = parsed.map(|(s, _)| s);
        detach_scoped(py, self.effective_threads(), move || {
            arrow_stream::variable_to_arrow_holder(
                &file_cloned,
                &full_path,
                sel,
                mask_fill,
                scale_values,
                nan_as_null,
            )
        })
    }
}

type OptionalSelection = Option<(NcSliceInfo, Vec<usize>)>;

impl NcFileHandle {
    fn resolve_optional_selections(
        &self,
        py: Python<'_>,
        name: &str,
        group_path: Option<&str>,
        selections: Option<Vec<(bool, i64, i64, i64)>>,
    ) -> PyResult<(String, OptionalSelection)> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let parsed = if let Some(sels) = selections {
            let var = variable_detached(py, &self.file, &full_path)?;
            Some(parse_signed_selections(sels, &var.shape(), &full_path)?)
        } else {
            None
        };
        Ok((full_path, parsed))
    }
}

#[pymodule(gil_used = false)]
fn _netcdfrust_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<NcFileHandle>()?;
    archive::register(m)?;
    arrow_ffi::register(m)?;
    arrow_stream::register(m)?;
    batch_manifest::register(m)?;
    catalog::register(m)?;
    cdl::register(m)?;
    cf::register(m)?;
    cf_lint::register(m)?;
    compare::register(m)?;
    compat_write::register(m)?;
    diagnostics::register(m)?;
    dlpack::register(m)?;
    exceptions::register(m)?;
    filters::register(m)?;
    mf::register(m)?;
    nczarr_dap::register(m)?;
    ops::register(m)?;
    planner::register(m)?;
    remote::register(m)?;
    security::register(m)?;
    write_api::register(m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_selections_checks_shape_and_bounds() {
        let (sel, out_shape) =
            parse_selections(vec![(true, 1, 5, 2), (false, 2, 0, 0)], &[6, 4], "v").unwrap();
        assert_eq!(out_shape, vec![2]);
        assert_eq!(sel.selections.len(), 2);
        assert!(parse_selections(vec![(true, 0, 1, 0)], &[5], "v").is_err());
        assert!(parse_selections(vec![(false, 5, 0, 0)], &[5], "v").is_err());
        let (_empty_sel, empty_shape) = parse_selections(vec![(true, 3, 1, 1)], &[5], "v").unwrap();
        assert_eq!(empty_shape, vec![0]);
    }
}
