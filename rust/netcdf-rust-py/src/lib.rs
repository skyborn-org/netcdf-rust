//! PyO3 bindings exposing pure-Rust `netcdf-reader` and `hdf5-reader` to Python.

use std::sync::Arc;

use netcdf_core::{
    NcAttrValue, NcDimension, NcFormat, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcValue,
    NcVariable,
};
use netcdf_reader::{NcFile, NcMetadataMode, NcOpenOptions, NcReadable};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

mod planner;

fn nc_err_to_py(err: netcdf_reader::Error) -> PyErr {
    match &err {
        netcdf_reader::Error::VariableNotFound(_)
        | netcdf_reader::Error::GroupNotFound(_)
        | netcdf_reader::Error::DimensionNotFound(_)
        | netcdf_reader::Error::AttributeNotFound(_) => PyKeyError::new_err(err.to_string()),
        netcdf_reader::Error::TypeMismatch { .. } => PyTypeError::new_err(err.to_string()),
        netcdf_reader::Error::InvalidData(_)
        | netcdf_reader::Error::InvalidMagic
        | netcdf_reader::Error::UnsupportedVersion(_)
        | netcdf_reader::Error::UnsupportedFeature(_) => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn format_str(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "CLASSIC",
        NcFormat::Offset64 => "OFFSET64",
        NcFormat::Cdf5 => "CDF5",
        NcFormat::Nc4 => "NETCDF4",
        NcFormat::Nc4Classic => "NETCDF4_CLASSIC",
    }
}

fn nc_type_str(dtype: &NcType) -> &'static str {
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
        NcValue::UByte(v) | NcValue::Char(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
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

/// Convert one element of a variable of type `dtype`, using the declared VLen base type.
fn typed_value_to_py<'py>(py: Python<'py>, val: &NcValue, dtype: &NcType) -> PyResult<Py<PyAny>> {
    match (val, dtype) {
        (NcValue::VLen(items), NcType::VLen { base }) => vlen_items_to_py(py, items, Some(base)),
        _ => nc_value_to_py(py, val),
    }
}

/// Select `sel` out of `src`, returning references in output (index axes dropped) order.
fn gather_refs<'a, T>(
    src: &'a ndarray::ArrayD<T>,
    sel: &NcSliceInfo,
) -> PyResult<ndarray::ArrayD<&'a T>> {
    if sel.selections.len() != src.ndim() {
        return Err(PyValueError::new_err(format!(
            "selection rank {} does not match data rank {}",
            sel.selections.len(),
            src.ndim()
        )));
    }
    let mut axes: Vec<(Vec<usize>, bool)> = Vec::with_capacity(sel.selections.len());
    let mut out_shape: Vec<usize> = Vec::new();
    for (axis, elem) in sel.selections.iter().enumerate() {
        let dim_len = src.shape()[axis];
        match elem {
            NcSliceInfoElem::Index(i) => {
                let i = usize::try_from(*i)
                    .ok()
                    .filter(|i| *i < dim_len)
                    .ok_or_else(|| PyValueError::new_err("index out of bounds"))?;
                axes.push((vec![i], false));
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                let step = usize::try_from(*step)
                    .ok()
                    .filter(|s| *s > 0)
                    .ok_or_else(|| PyValueError::new_err("invalid slice step"))?;
                let start = usize::try_from(*start).unwrap_or(dim_len).min(dim_len);
                let end = usize::try_from(*end).unwrap_or(dim_len).min(dim_len);
                let idxs: Vec<usize> = (start..end).step_by(step).collect();
                out_shape.push(idxs.len());
                axes.push((idxs, true));
            }
        }
    }
    Ok(ndarray::ArrayD::from_shape_fn(
        ndarray::IxDyn(&out_shape),
        move |ix| {
            let mut full: Vec<usize> = Vec::with_capacity(axes.len());
            let mut k = 0;
            for (idxs, kept) in &axes {
                if *kept {
                    full.push(idxs[ix[k]]);
                    k += 1;
                } else {
                    full.push(idxs[0]);
                }
            }
            &src[&full[..]]
        },
    ))
}

fn refs_to_object_array<'py, T>(
    py: Python<'py>,
    refs: &ndarray::ArrayD<&T>,
    conv: impl Fn(&T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let items: Vec<Py<PyAny>> = refs.iter().map(|r| conv(r)).collect::<PyResult<_>>()?;
    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(refs.shape()), items)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn full_selection(shape: &[u64]) -> NcSliceInfo {
    NcSliceInfo {
        selections: shape
            .iter()
            .map(|&n| NcSliceInfoElem::Slice {
                start: 0,
                end: n,
                step: 1,
            })
            .collect(),
    }
}

/// Selection-aware read of String variables into an object ndarray of `str`.
fn read_strings_py<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    shape: &[u64],
    sel: &NcSliceInfo,
    threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let file_cloned = Arc::clone(file);
    let strings = py
        .detach(move || {
            netcdf_planner::run_with_threads(threads, move || {
                file_cloned.read_variable_as_strings(&full_path)
            })
        })
        .map_err(nc_err_to_py)?;
    let dims: Vec<usize> = shape
        .iter()
        .map(|&d| usize::try_from(d))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("dimension exceeds usize"))?;
    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&dims), strings)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let refs = gather_refs(&arr, sel)?;
    refs_to_object_array(py, &refs, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
}

/// Selection-aware read of enum/compound/opaque/array/vlen variables into an object ndarray.
fn read_user_defined_py<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    dtype: &NcType,
    sel: &NcSliceInfo,
    threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let file_cloned = Arc::clone(file);
    let values = py
        .detach(move || {
            netcdf_planner::run_with_threads(threads, move || {
                file_cloned.read_variable_user_defined(&full_path)
            })
        })
        .map_err(nc_err_to_py)?;
    let refs = gather_refs(&values, sel)?;
    refs_to_object_array(py, &refs, |v| typed_value_to_py(py, v, dtype))
}

fn slice_to_py_attr<'py, T>(py: Python<'py>, values: &[T]) -> PyResult<Py<PyAny>>
where
    T: numpy::Element + Copy,
{
    let arr = PyArray1::from_slice(py, values);
    if values.len() == 1 {
        let scalar = arr.as_any().call_method1("__getitem__", (0usize,))?;
        Ok(scalar.unbind())
    } else {
        Ok(arr.into_any().unbind())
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
        NcAttrValue::UserDefined { .. } => {
            Ok(format!("{val:?}").into_pyobject(py)?.into_any().unbind())
        }
    }
}

fn attrs_to_py_dict<'py>(
    py: Python<'py>,
    attrs: &[netcdf_core::NcAttribute],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for attr in attrs {
        dict.set_item(&attr.name, nc_attr_value_to_py(py, &attr.value)?)?;
    }
    Ok(dict)
}

fn dims_to_py_list<'py>(py: Python<'py>, dims: &[NcDimension]) -> PyResult<Bound<'py, PyList>> {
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

fn var_to_py_tuple<'py>(py: Python<'py>, var: &NcVariable) -> PyResult<Bound<'py, PyTuple>> {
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

fn validate_num_threads(num_threads: Option<usize>) -> PyResult<Option<usize>> {
    if num_threads == Some(0) {
        return Err(PyValueError::new_err("num_threads must be positive"));
    }
    Ok(num_threads)
}

fn make_open_options(
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    lossy_metadata: bool,
    max_read_bytes: Option<usize>,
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
        ..Default::default()
    }
}

fn qualify_var_path(group_path: &str, name: &str) -> String {
    let trimmed = group_path.trim_matches('/');
    if trimmed.is_empty() {
        name.to_string()
    } else {
        format!("{trimmed}/{name}")
    }
}

fn group_by_path<'a>(file: &'a NcFile, group_path: Option<&str>) -> PyResult<&'a NcGroup> {
    let raw = group_path.unwrap_or("").trim_matches('/');
    if raw.is_empty() {
        file.root_group().map_err(nc_err_to_py)
    } else {
        file.group(raw).map_err(nc_err_to_py)
    }
}

fn read_full_typed<'py, T>(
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
    let arr = py
        .detach(move || {
            netcdf_planner::run_with_threads(threads, move || {
                if threads == Some(1) {
                    file_cloned.read_variable::<T>(&path_owned)
                } else {
                    file_cloned.read_variable_parallel::<T>(&path_owned)
                }
            })
        })
        .map_err(nc_err_to_py)?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn read_slice_typed<'py, T>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    var_path: &str,
    selection: &NcSliceInfo,
    out_shape: &[usize],
    threads: Option<usize>,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + Clone + Default,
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
    let arr = py
        .detach(move || {
            netcdf_planner::run_with_threads(threads, move || {
                if threads == Some(1) {
                    file_cloned.read_variable_slice::<T>(&path_owned, &sel_cloned)
                } else {
                    file_cloned.read_variable_slice_parallel::<T>(&path_owned, &sel_cloned)
                }
            })
        })
        .map_err(nc_err_to_py)?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn parse_selections(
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
            out_shape.push(count as usize);
            elems.push(NcSliceInfoElem::Slice {
                start,
                end,
                step: c,
            });
        }
    }
    Ok((NcSliceInfo { selections: elems }, out_shape))
}

/// Lock-free read handle to an opened classic NetCDF (CDF-1/2/5) or NetCDF-4/HDF5 file.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct NcFileHandle {
    file: Arc<NcFile>,
    num_threads: Option<usize>,
    max_read_bytes: Option<usize>,
}

impl NcFileHandle {
    fn effective_threads(&self) -> Option<usize> {
        self.num_threads
            .or_else(netcdf_planner::current_scoped_threads)
    }
}

#[pymethods]
impl NcFileHandle {
    #[staticmethod]
    #[pyo3(signature = (path, chunk_cache_bytes=67108864, chunk_cache_slots=521, lossy_metadata=false, max_read_bytes=None, num_threads=None))]
    fn open(
        py: Python<'_>,
        path: &str,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let path_owned = path.to_string();
        let opts = make_open_options(
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
        );
        let file = py
            .detach(move || NcFile::open_with_options(path_owned, opts))
            .map_err(nc_err_to_py)?;
        Ok(Self {
            file: Arc::new(file),
            num_threads: checked_threads,
            max_read_bytes,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (data, chunk_cache_bytes=67108864, chunk_cache_slots=521, lossy_metadata=false, max_read_bytes=None, num_threads=None))]
    fn from_bytes(
        py: Python<'_>,
        data: &[u8],
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        let checked_threads = validate_num_threads(num_threads)?;
        let owned = data.to_vec();
        let opts = make_open_options(
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
        );
        let file = py
            .detach(move || NcFile::from_owner(owned, opts))
            .map_err(nc_err_to_py)?;
        Ok(Self {
            file: Arc::new(file),
            num_threads: checked_threads,
            max_read_bytes,
        })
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

    #[pyo3(signature = (group_path=None))]
    fn group_metadata<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyTuple>> {
        let group = group_by_path(&self.file, group_path)?;
        let dims = dims_to_py_list(py, &group.dimensions)?;
        let vars_vec: Vec<Bound<'py, PyTuple>> = group
            .variables
            .iter()
            .map(|v| var_to_py_tuple(py, v))
            .collect::<PyResult<_>>()?;
        let vars = PyList::new(py, vars_vec)?;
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

    #[pyo3(signature = (name, group_path=None))]
    fn read_variable<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let var = self.file.variable(&full_path).map_err(nc_err_to_py)?;
        let dtype = var.dtype.clone();
        let threads = self.effective_threads();
        match dtype {
            NcType::Byte => read_full_typed::<i8>(py, &self.file, &full_path, threads),
            NcType::UByte => read_full_typed::<u8>(py, &self.file, &full_path, threads),
            NcType::Short => read_full_typed::<i16>(py, &self.file, &full_path, threads),
            NcType::UShort => read_full_typed::<u16>(py, &self.file, &full_path, threads),
            NcType::Int => read_full_typed::<i32>(py, &self.file, &full_path, threads),
            NcType::UInt => read_full_typed::<u32>(py, &self.file, &full_path, threads),
            NcType::Int64 => read_full_typed::<i64>(py, &self.file, &full_path, threads),
            NcType::UInt64 => read_full_typed::<u64>(py, &self.file, &full_path, threads),
            NcType::Float => read_full_typed::<f32>(py, &self.file, &full_path, threads),
            NcType::Double => read_full_typed::<f64>(py, &self.file, &full_path, threads),
            NcType::Char => {
                let file_cloned = Arc::clone(&self.file);
                let path_owned = full_path;
                let arr = py
                    .detach(move || {
                        netcdf_planner::run_with_threads(threads, move || {
                            file_cloned.read_char_bytes(&path_owned)
                        })
                    })
                    .map_err(nc_err_to_py)?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }
            NcType::String => {
                let sel = full_selection(&var.shape());
                read_strings_py(py, &self.file, full_path, &var.shape(), &sel, threads)
            }
            NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => {
                let sel = full_selection(&var.shape());
                read_user_defined_py(py, &self.file, full_path, &dtype, &sel, threads)
            }
        }
    }

    #[pyo3(signature = (name, selections, group_path=None))]
    fn read_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        selections: Vec<(bool, u64, u64, u64)>,
        group_path: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let var = self.file.variable(&full_path).map_err(nc_err_to_py)?;
        let shape = var.shape();
        let dtype = var.dtype.clone();
        let (slice_info, out_shape) = parse_selections(selections, &shape, &full_path)?;
        let threads = self.effective_threads();

        match dtype {
            NcType::Byte => {
                read_slice_typed::<i8>(py, &self.file, &full_path, &slice_info, &out_shape, threads)
            }
            NcType::UByte => {
                read_slice_typed::<u8>(py, &self.file, &full_path, &slice_info, &out_shape, threads)
            }
            NcType::Short => read_slice_typed::<i16>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::UShort => read_slice_typed::<u16>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::Int => read_slice_typed::<i32>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::UInt => read_slice_typed::<u32>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::Int64 => read_slice_typed::<i64>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::UInt64 => read_slice_typed::<u64>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::Float => read_slice_typed::<f32>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::Double => read_slice_typed::<f64>(
                py,
                &self.file,
                &full_path,
                &slice_info,
                &out_shape,
                threads,
            ),
            NcType::Char => {
                if out_shape.contains(&0) {
                    let empty = ndarray::ArrayD::<u8>::default(ndarray::IxDyn(&out_shape));
                    return Ok(empty.into_pyarray(py).into_any().unbind());
                }
                let file_cloned = Arc::clone(&self.file);
                let path_owned = full_path;
                let arr = py
                    .detach(move || {
                        netcdf_planner::run_with_threads(threads, move || {
                            file_cloned.read_char_slice(&path_owned, &slice_info)
                        })
                    })
                    .map_err(nc_err_to_py)?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }
            NcType::String => {
                read_strings_py(py, &self.file, full_path, &shape, &slice_info, threads)
            }
            NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => {
                read_user_defined_py(py, &self.file, full_path, &dtype, &slice_info, threads)
            }
        }
    }
}

#[pymodule]
fn _netcdfrust_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<NcFileHandle>()?;
    planner::register(m)?;
    Ok(())
}
