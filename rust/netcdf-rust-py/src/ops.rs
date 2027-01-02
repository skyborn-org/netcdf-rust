//! PyO3 bindings for `netcdf-ops` (lossless concat/subset/convert, two-stage
//! rechunk/transpose, corruption scan/recover, and I/O telemetry).

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::ffi_detach::detach_scoped;

use netcdf_core::{nc_complex128_type, nc_complex64_type, NcAttrValue, NcAttribute, NcType};
use netcdf_ops::ensemble::{
    ensemble_diff as rs_ensemble_diff, ensemble_mean as rs_ensemble_mean, EnsembleBinaryOp,
    EnsembleOptions, EnsembleReport,
};
use netcdf_ops::filters::{
    filter_name as rs_filter_name, supported_filters as rs_supported_filters,
    write_netcdf_with_encoding_mode as rs_write_netcdf_mode, VariableWriteSpec,
};
use netcdf_ops::ops::{
    concat_netcdf as rs_concat, convert_netcdf_kind as rs_convert, subset_netcdf as rs_subset,
    ConcatMode, ConcatOptions, ConvertOptions, SlabSpec, SubsetOptions, VarOverride,
};
use netcdf_ops::rechunk::{
    plan_two_stage_rechunk as rs_plan_rechunk, rechunk_netcdf as rs_rechunk,
    transpose_netcdf as rs_transpose, RechunkOptions, TwoStageRechunkConfig,
};
use netcdf_ops::recovery::{
    recover_file as rs_recover, scan_file as rs_scan, RecoveryOptions, ScanOptions,
};
use netcdf_ops::telemetry::{
    get_log_level as rs_get_log_level, profile_netcdf_read as rs_profile_read,
    set_log_level as rs_set_log_level, LogLevel, ProfiledReadOptions,
};
use netcdf_ops::virtual_agg::{
    aggregate_netcdf_virtual as rs_aggregate_virtual,
    create_virtual_variable_file as rs_create_virtual_var, VirtualAggOptions, VirtualSourceInput,
};
use netcdf_ops::write_api::{
    write_dataset_bytes_refs_ext as rs_write_dataset_bytes_refs_ext,
    write_dataset_refs_ext as rs_write_dataset_refs_ext, ByteOrder, CfPackingInput,
    ComplexStorageKind, ExtendedFloatKind, ExtendedVarOptions, RegionSliceSpec, VarEncodingOptions,
    WriteDatasetMode, WriteDatasetOptions, WriteVarRef,
};
use netcdf_ops::writer::{Error as NcWriterError, Hdf5WriterError, QuantizeConfig, QuantizeMode};
use netcdf_ops::{common_parse_format, FileSpaceStrategy, OpsError};

#[inline(never)]
fn invalidate_out_str(path: &str) {
    crate::batch_manifest::invalidate_shared_cache_path(std::path::Path::new(path));
}
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

mod extract;
mod optimize;
/// Owns a strong reference to an immutable Python `bytes` object so its raw
/// buffer slice can be read across detached Rust execution without copying.
pub(crate) struct PyBytesOwner {
    _obj: Py<PyBytes>,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `Py<PyBytes>` keeps the Python `bytes` object alive, and `PyBytes`
// buffer contents are strictly immutable after construction, making concurrent
// read-only access from detached Rust threads safe on both GIL and 3.14t builds.
unsafe impl Send for PyBytesOwner {}
// SAFETY: `PyBytes` backing storage is immutable for the lifetime of `_obj`.
unsafe impl Sync for PyBytesOwner {}

impl PyBytesOwner {
    fn from_bound(bytes: &Bound<'_, PyBytes>) -> Self {
        let slice = bytes.as_bytes();
        Self {
            ptr: slice.as_ptr(),
            len: slice.len(),
            _obj: bytes.clone().unbind(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `_obj` holds a strong reference keeping the immutable
            // `PyBytes` buffer alive, and `(ptr, len)` came from `as_bytes()`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

/// Variable payload extracted on the attached Python thread: zero-copy for exact
/// immutable `bytes`, or a single contiguous snapshot copy for mutable buffers.
pub(crate) enum PyBytePayload {
    Bytes(PyBytesOwner),
    Owned(Vec<u8>),
}

impl PyBytePayload {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Bytes(owner) => owner.as_slice(),
            Self::Owned(buf) => buf.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        if let Self::Bytes(owner) = self {
            let owned = owner.as_slice().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(buf) => buf.as_mut_slice(),
            Self::Bytes(_) => &mut [],
        }
    }

    pub(crate) fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Bytes(owner) => owner.as_slice().to_vec(),
            Self::Owned(buf) => buf,
        }
    }
}

/// Extract raw byte payload with zero copies for exact `bytes` and at most one
/// pre-detach contiguous snapshot copy for buffer-protocol objects (`memoryview`,
/// `bytearray`, NumPy arrays), avoiding data races under free-threaded Python.
pub(crate) fn extract_byte_payload(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<PyBytePayload> {
    if let Ok(bytes) = obj.cast_exact::<PyBytes>() {
        return Ok(PyBytePayload::Bytes(PyBytesOwner::from_bound(bytes)));
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        return buf.to_vec(py).map(PyBytePayload::Owned);
    }
    obj.extract::<Vec<u8>>().map(PyBytePayload::Owned)
}

pub(crate) fn extract_untagged_attr_value(obj: &Bound<'_, PyAny>) -> PyResult<NcAttrValue> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(NcAttrValue::Chars(s));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(NcAttrValue::UBytes(b.as_bytes().to_vec()));
    }
    if let Ok(v) = obj.extract::<Vec<String>>() {
        return Ok(NcAttrValue::Strings(v));
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(NcAttrValue::Bytes(vec![i8::from(b)]));
    }
    if let Ok(v) = obj.extract::<i64>() {
        if let Ok(i32v) = i32::try_from(v) {
            return Ok(NcAttrValue::Ints(vec![i32v]));
        }
        return Ok(NcAttrValue::Int64s(vec![v]));
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(NcAttrValue::Doubles(vec![v]));
    }
    if let Ok(v) = obj.extract::<Vec<i64>>() {
        if let Ok(narrowed) = v
            .iter()
            .map(|&x| i32::try_from(x))
            .collect::<Result<Vec<i32>, _>>()
        {
            return Ok(NcAttrValue::Ints(narrowed));
        }
        return Ok(NcAttrValue::Int64s(v));
    }
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        return Ok(NcAttrValue::Doubles(v));
    }
    Err(PyValueError::new_err(format!(
        "unsupported attribute value: {obj}"
    )))
}

fn extract_attr_value(obj: &Bound<'_, PyAny>) -> PyResult<NcAttrValue> {
    extract_untagged_attr_value(obj)
}

fn extract_attrs(raw: Option<Bound<'_, PyDict>>) -> PyResult<Vec<NcAttribute>> {
    let Some(dict) = raw else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        out.push(NcAttribute {
            name: k.extract()?,
            value: extract_attr_value(&v)?,
        });
    }
    Ok(out)
}

fn parse_simple_dtype(tag: &str) -> PyResult<NcType> {
    match tag.trim() {
        "i1" | "int8" => Ok(NcType::Byte),
        "u1" | "uint8" => Ok(NcType::UByte),
        "S1" | "c" | "char" => Ok(NcType::Char),
        "i2" | "int16" => Ok(NcType::Short),
        "u2" | "uint16" => Ok(NcType::UShort),
        "i4" | "int32" => Ok(NcType::Int),
        "u4" | "uint32" => Ok(NcType::UInt),
        "i8" | "int64" => Ok(NcType::Int64),
        "u8" | "uint64" => Ok(NcType::UInt64),
        "f4" | "float32" => Ok(NcType::Float),
        "f8" | "float64" => Ok(NcType::Double),
        other => Err(PyValueError::new_err(format!(
            "unsupported write dtype '{other}'"
        ))),
    }
}

#[pyfunction]
fn supported_filters<'py>(py: Python<'py>) -> PyResult<Py<PyList>> {
    let list = PyList::empty(py);
    for cap in rs_supported_filters() {
        let d = PyDict::new(py);
        d.set_item("id", cap.id)?;
        d.set_item("name", cap.name)?;
        d.set_item("can_read", cap.can_read)?;
        d.set_item("can_write", cap.can_write)?;
        list.append(d)?;
    }
    Ok(list.unbind())
}

#[pyfunction]
fn filter_name(id: u16) -> Option<&'static str> {
    rs_filter_name(id)
}

#[pyfunction]
#[pyo3(signature = (path, dims, variables, *, global_attrs=None, format="NETCDF4", atomic=true))]
fn write_netcdf_with_encoding(
    py: Python<'_>,
    path: &str,
    dims: Vec<(String, u64, bool)>,
    variables: Vec<Bound<'_, PyDict>>,
    global_attrs: Option<Bound<'_, PyDict>>,
    format: &str,
    atomic: bool,
) -> PyResult<()> {
    let fmt = common_parse_format(format).map_err(ops_err_to_py)?;
    let g_attrs = extract_attrs(global_attrs)?;
    let mut specs = Vec::with_capacity(variables.len());
    for vd in variables {
        let name: String = vd
            .get_item("name")?
            .ok_or_else(|| PyValueError::new_err("variable spec missing 'name'"))?
            .extract()?;
        let vdims: Vec<String> = vd
            .get_item("dims")?
            .ok_or_else(|| PyValueError::new_err("variable spec missing 'dims'"))?
            .extract()?;
        let dtype_tag: String = vd
            .get_item("dtype")?
            .ok_or_else(|| PyValueError::new_err("variable spec missing 'dtype'"))?
            .extract()?;
        let dtype = parse_simple_dtype(&dtype_tag)?;
        let data_obj = vd
            .get_item("data")?
            .ok_or_else(|| PyValueError::new_err("variable spec missing 'data'"))?;
        let data_le = extract_byte_payload(py, &data_obj)?.into_vec();
        let chunks: Option<Vec<u64>> = vd
            .get_item("chunks")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let compression: Option<String> = vd
            .get_item("compression")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let complevel: Option<u32> = vd
            .get_item("complevel")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let shuffle: Option<bool> = vd
            .get_item("shuffle")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let blosc_shuffle: Option<i64> = vd
            .get_item("blosc_shuffle")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let blocksize: Option<u32> = vd
            .get_item("blocksize")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let fletcher32: Option<bool> = vd
            .get_item("fletcher32")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let deflate_profile =
            crate::filters::parse_deflate_profile_opt(vd.get_item("deflate_profile")?.as_ref())?;
        let v_attrs = match vd.get_item("attrs")? {
            Some(o) if !o.is_none() => extract_attrs(Some(o.cast::<PyDict>()?.clone()))?,
            _ => Vec::new(),
        };
        specs.push(VariableWriteSpec {
            name,
            dims: vdims,
            dtype,
            data_le,
            chunks,
            compression,
            complevel,
            shuffle,
            blosc_shuffle,
            blocksize,
            fletcher32,
            deflate_profile,
            attrs: v_attrs,
        });
    }
    let out_path = PathBuf::from(path);
    detach_scoped(py, None, move || {
        crate::batch_manifest::invalidate_shared_cache_path(&out_path);
        let res = rs_write_netcdf_mode(&out_path, &dims, &specs, &g_attrs, fmt, atomic);
        crate::batch_manifest::invalidate_shared_cache_path(&out_path);
        res
    })
    .map_err(|err| match &err {
        OpsError::Unsupported(_) => PyValueError::new_err(err.to_string()),
        _ => ops_err_to_py(err),
    })
}

fn ops_err_to_py(err: OpsError) -> PyErr {
    match &err {
        OpsError::Io(io_err) => crate::exceptions::io_err_to_py(io_err, err.to_string()),
        OpsError::Writer(w_err) => match w_err {
            NcWriterError::Io(io_err) => crate::exceptions::io_err_to_py(io_err, err.to_string()),
            NcWriterError::Guard(guard) => {
                crate::exceptions::guard_err_to_py(guard, err.to_string())
            }
            _ => PyRuntimeError::new_err(err.to_string()),
        },
        OpsError::Hdf5Writer(h5_err) => match h5_err {
            Hdf5WriterError::Io(io_err) => crate::exceptions::io_err_to_py(io_err, err.to_string()),
            Hdf5WriterError::Guard(guard) => {
                crate::exceptions::guard_err_to_py(guard, err.to_string())
            }
            _ => PyRuntimeError::new_err(err.to_string()),
        },
        OpsError::Reader(nc_err) => {
            let msg = err.to_string();
            crate::exceptions::resource_limit_override(nc_err, &msg)
                .unwrap_or_else(|| PyRuntimeError::new_err(msg))
        }
        OpsError::Hdf5Reader(h5_err) if h5_err.is_resource_limit() => {
            crate::exceptions::ResourceLimitError::new_err(
                crate::exceptions::enrich_resource_limit(&err.to_string()),
            )
        }
        OpsError::Planner(p_err) => match p_err {
            netcdf_planner::PlannerError::InvalidArgument(_)
            | netcdf_planner::PlannerError::DimensionMismatch { .. } => {
                PyValueError::new_err(err.to_string())
            }
            netcdf_planner::PlannerError::Io(io_err) => {
                crate::exceptions::io_err_to_py(io_err, err.to_string())
            }
            netcdf_planner::PlannerError::OfflineStorage(_) => PyIOError::new_err(err.to_string()),
            netcdf_planner::PlannerError::LeaseContended(_) => {
                PyRuntimeError::new_err(err.to_string())
            }
        },
        OpsError::InvalidOption(_)
        | OpsError::SchemaMismatch(_)
        | OpsError::IncompatibleFormat { .. }
        | OpsError::Unsupported(_)
        | OpsError::MissingTempDir => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn apply_security_to_scan_opts(
    opts: &mut ScanOptions,
    sec: Option<crate::security::PySecurityLimits>,
    max_chunk_bytes: Option<usize>,
) {
    let sec_set_chunk = sec.is_some_and(|lim| lim.inner.max_chunk_bytes != u64::MAX);
    if let Some(lim) = sec {
        opts.security_limits = lim.inner;
        if lim.inner.max_chunk_bytes != u64::MAX {
            opts.max_chunk_bytes = usize::try_from(lim.inner.max_chunk_bytes).unwrap_or(usize::MAX);
        }
        if let Some(hdr) = lim.max_object_header_bytes {
            opts.max_header_bytes = opts.max_header_bytes.min(hdr);
        }
        opts.max_tree_depth = opts.max_tree_depth.min(lim.inner.max_group_depth);
    }
    if let Some(cap) = max_chunk_bytes {
        opts.max_chunk_bytes = if sec_set_chunk {
            opts.max_chunk_bytes.min(cap)
        } else {
            cap
        };
        opts.security_limits.max_chunk_bytes = opts
            .security_limits
            .max_chunk_bytes
            .min(u64::try_from(cap).unwrap_or(u64::MAX));
    }
}

fn parse_concat_mode(raw: &str) -> PyResult<ConcatMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "record" | "ncrcat" => Ok(ConcatMode::Record),
        "new_dim" | "ncecat" | "ensemble" => Ok(ConcatMode::NewDim),
        other => Err(PyValueError::new_err(format!(
            "unsupported concat mode '{other}'; expected 'record' or 'new_dim'"
        ))),
    }
}

fn extract_hyperslab(raw: Option<Bound<'_, PyDict>>) -> PyResult<BTreeMap<String, SlabSpec>> {
    let mut map = BTreeMap::new();
    let Some(dict) = raw else {
        return Ok(map);
    };
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        let tup: (Option<i64>, Option<i64>, Option<usize>) = v.extract()?;
        map.insert(
            name,
            SlabSpec {
                start: tup.0,
                stop: tup.1,
                stride: tup.2.unwrap_or(1),
            },
        );
    }
    Ok(map)
}

fn extract_var_overrides(
    raw: Option<Bound<'_, PyDict>>,
) -> PyResult<BTreeMap<String, VarOverride>> {
    let mut map = BTreeMap::new();
    let Some(dict) = raw else {
        return Ok(map);
    };
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        let d = v.cast::<PyDict>()?;
        let chunk_shape: Option<Vec<u64>> = d
            .get_item("chunk_shape")?
            .map(|o| o.extract())
            .transpose()?;
        let deflate_level: Option<u8> = d
            .get_item("deflate_level")?
            .map(|o| o.extract())
            .transpose()?;
        let shuffle: Option<bool> = d.get_item("shuffle")?.map(|o| o.extract()).transpose()?;
        let fletcher32: Option<bool> =
            d.get_item("fletcher32")?.map(|o| o.extract()).transpose()?;
        map.insert(
            name,
            VarOverride {
                chunk_shape,
                deflate_level,
                shuffle,
                fletcher32,
            },
        );
    }
    Ok(map)
}

fn op_report_to_py<'py>(
    py: Python<'py>,
    rep: &netcdf_ops::OperationReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dry_run", rep.dry_run)?;
    d.set_item(
        "output_path",
        rep.output_path.as_ref().map(|p| p.display().to_string()),
    )?;
    d.set_item("target_format", &rep.plan.target_format)?;
    d.set_item("raw_chunks_copied", rep.raw_chunks_copied)?;
    d.set_item("chunks_recoded", rep.chunks_recoded)?;
    d.set_item("raw_bytes_total", rep.plan.raw_bytes_total)?;
    d.set_item("logical_bytes_total", rep.plan.logical_bytes_total)?;
    d.set_item("compression_ratio", rep.plan.compression_ratio())?;
    d.set_item("json", rep.to_json())?;
    let entries = PyList::empty(py);
    for e in &rep.plan.entries {
        let ed = PyDict::new(py);
        ed.set_item("variable", &e.variable)?;
        ed.set_item("mode", e.mode.as_str())?;
        ed.set_item("estimated_raw_bytes", e.estimated_raw_bytes)?;
        ed.set_item("estimated_logical_bytes", e.estimated_logical_bytes)?;
        ed.set_item("reason", &e.reason)?;
        entries.append(ed)?;
    }
    d.set_item("entries", entries)?;
    Ok(d.unbind())
}

fn ensemble_report_to_py<'py>(py: Python<'py>, rep: &EnsembleReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dry_run", rep.dry_run)?;
    d.set_item("operation", &rep.operation)?;
    d.set_item("input_count", rep.input_count)?;
    d.set_item(
        "output_path",
        rep.output_path.as_ref().map(|p| p.display().to_string()),
    )?;
    d.set_item("target_format", &rep.target_format)?;
    d.set_item("storage_medium", &rep.storage_medium)?;
    d.set_item("max_open_files", rep.max_open_files)?;
    d.set_item("peak_working_set_bytes", rep.peak_working_set_bytes)?;
    d.set_item("warnings", &rep.warnings)?;
    d.set_item("json", rep.to_json())?;
    let vars = PyList::empty(py);
    for vp in &rep.variables {
        let vd = PyDict::new(py);
        vd.set_item("variable", &vp.variable)?;
        vd.set_item("shape", &vp.shape)?;
        vd.set_item("window_shape", &vp.window_shape)?;
        vd.set_item("should_stream", vp.should_stream)?;
        vd.set_item("slab_count", vp.slab_count)?;
        vd.set_item(
            "estimated_working_set_bytes",
            vp.estimated_working_set_bytes,
        )?;
        vars.append(vd)?;
    }
    d.set_item("variables", vars)?;
    Ok(d.unbind())
}

#[expect(
    clippy::too_many_arguments,
    reason = "builds EnsembleOptions directly from PyO3 keyword arguments"
)]
fn build_ensemble_options(
    variables: Option<Vec<String>>,
    include_coords: bool,
    max_mem_bytes: Option<u128>,
    auto_stream: &str,
    offline_storage_policy: &str,
    storage_medium: Option<&str>,
    format: Option<&str>,
    deflate_level: Option<u8>,
    shuffle: Option<bool>,
    fletcher32: Option<bool>,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    dry_run: bool,
    max_open_files: Option<usize>,
    chunk_cache_bytes: Option<usize>,
    chunk_cache_slots: Option<usize>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<EnsembleOptions> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let parsed_auto = netcdf_planner::AutoStreamMode::parse(auto_stream)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let parsed_offline = netcdf_planner::OfflineStoragePolicy::parse(offline_storage_policy)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let parsed_medium = storage_medium
        .map(crate::planner::parse_storage_medium)
        .transpose()?;
    let parsed_fmt = format
        .map(common_parse_format)
        .transpose()
        .map_err(ops_err_to_py)?;
    let defaults = EnsembleOptions::default();
    Ok(EnsembleOptions {
        variables,
        include_coords,
        max_mem_bytes,
        auto_stream: parsed_auto,
        offline_storage_policy: parsed_offline,
        storage_medium: parsed_medium,
        format: parsed_fmt,
        deflate_level,
        shuffle,
        fletcher32,
        append_history,
        history_entry,
        jobs,
        dry_run,
        max_open_files,
        chunk_cache_bytes: chunk_cache_bytes.unwrap_or(defaults.chunk_cache_bytes),
        chunk_cache_slots: chunk_cache_slots.unwrap_or(defaults.chunk_cache_slots),
        open_limits: crate::security::ops_open_limits(parsed_security),
    })
}

#[pyfunction]
#[pyo3(signature = (
    inputs,
    output,
    *,
    variables=None,
    include_coords=true,
    max_mem_bytes=None,
    auto_stream="auto",
    offline_storage_policy="sequential",
    storage_medium=None,
    format=None,
    deflate_level=None,
    shuffle=None,
    fletcher32=None,
    append_history=false,
    history_entry=None,
    jobs=None,
    dry_run=false,
    max_open_files=None,
    chunk_cache_bytes=None,
    chunk_cache_slots=None,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors ensemble_mean options directly in Python"
)]
fn ensemble_mean<'py>(
    py: Python<'py>,
    inputs: Vec<String>,
    output: &str,
    variables: Option<Vec<String>>,
    include_coords: bool,
    max_mem_bytes: Option<u128>,
    auto_stream: &str,
    offline_storage_policy: &str,
    storage_medium: Option<&str>,
    format: Option<&str>,
    deflate_level: Option<u8>,
    shuffle: Option<bool>,
    fletcher32: Option<bool>,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    dry_run: bool,
    max_open_files: Option<usize>,
    chunk_cache_bytes: Option<usize>,
    chunk_cache_slots: Option<usize>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let opts = build_ensemble_options(
        variables,
        include_coords,
        max_mem_bytes,
        auto_stream,
        offline_storage_policy,
        storage_medium,
        format,
        deflate_level,
        shuffle,
        fletcher32,
        append_history,
        history_entry,
        jobs,
        dry_run,
        max_open_files,
        chunk_cache_bytes,
        chunk_cache_slots,
        security,
    )?;
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_ensemble_mean(&inputs, &out_path, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    ensemble_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (
    left,
    right,
    output,
    *,
    op="sub",
    variables=None,
    include_coords=true,
    max_mem_bytes=None,
    auto_stream="auto",
    offline_storage_policy="sequential",
    storage_medium=None,
    format=None,
    deflate_level=None,
    shuffle=None,
    fletcher32=None,
    append_history=false,
    history_entry=None,
    jobs=None,
    dry_run=false,
    max_open_files=None,
    chunk_cache_bytes=None,
    chunk_cache_slots=None,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors ensemble_diff options directly in Python"
)]
fn ensemble_diff<'py>(
    py: Python<'py>,
    left: &str,
    right: &str,
    output: &str,
    op: &str,
    variables: Option<Vec<String>>,
    include_coords: bool,
    max_mem_bytes: Option<u128>,
    auto_stream: &str,
    offline_storage_policy: &str,
    storage_medium: Option<&str>,
    format: Option<&str>,
    deflate_level: Option<u8>,
    shuffle: Option<bool>,
    fletcher32: Option<bool>,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    dry_run: bool,
    max_open_files: Option<usize>,
    chunk_cache_bytes: Option<usize>,
    chunk_cache_slots: Option<usize>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_op = EnsembleBinaryOp::parse(op).map_err(ops_err_to_py)?;
    let opts = build_ensemble_options(
        variables,
        include_coords,
        max_mem_bytes,
        auto_stream,
        offline_storage_policy,
        storage_medium,
        format,
        deflate_level,
        shuffle,
        fletcher32,
        append_history,
        history_entry,
        jobs,
        dry_run,
        max_open_files,
        chunk_cache_bytes,
        chunk_cache_slots,
        security,
    )?;
    let left_path = left.to_string();
    let right_path = right.to_string();
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_ensemble_diff(&left_path, &right_path, &out_path, parsed_op, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    ensemble_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (
    inputs,
    output,
    *,
    dim="time",
    mode="record",
    append_history=false,
    history_entry=None,
    record_threads=false,
    jobs=None,
    max_mem_bytes=None,
    dry_run=false,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors concat_netcdf API options directly in Python"
)]
fn concat_netcdf<'py>(
    py: Python<'py>,
    inputs: Vec<String>,
    output: &str,
    dim: &str,
    mode: &str,
    append_history: bool,
    history_entry: Option<String>,
    record_threads: bool,
    jobs: Option<usize>,
    max_mem_bytes: Option<u128>,
    dry_run: bool,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let opts = ConcatOptions {
        dim: dim.to_string(),
        mode: parse_concat_mode(mode)?,
        append_history,
        history_entry,
        record_threads,
        jobs,
        max_mem_bytes,
        dry_run,
        open_limits: crate::security::ops_open_limits(parsed_security),
    };
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_concat(&inputs, &out_path, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    op_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (
    input,
    output,
    *,
    variables=None,
    groups=None,
    include_coords=true,
    hyperslab=None,
    fix_unlimited=None,
    make_unlimited=None,
    fix_all_unlimited=false,
    append_history=false,
    history_entry=None,
    jobs=None,
    max_mem_bytes=None,
    dry_run=false,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors subset_netcdf API options directly in Python"
)]
fn subset_netcdf<'py>(
    py: Python<'py>,
    input: &str,
    output: &str,
    variables: Option<Vec<String>>,
    groups: Option<Vec<String>>,
    include_coords: bool,
    hyperslab: Option<Bound<'py, PyDict>>,
    fix_unlimited: Option<Vec<String>>,
    make_unlimited: Option<Vec<String>>,
    fix_all_unlimited: bool,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    max_mem_bytes: Option<u128>,
    dry_run: bool,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let opts = SubsetOptions {
        variables,
        groups,
        include_coords,
        hyperslab: extract_hyperslab(hyperslab)?,
        fix_unlimited: fix_unlimited.unwrap_or_default(),
        make_unlimited: make_unlimited.unwrap_or_default(),
        fix_all_unlimited,
        append_history,
        history_entry,
        jobs,
        max_mem_bytes,
        dry_run,
        open_limits: crate::security::ops_open_limits(parsed_security),
    };
    let in_path = input.to_string();
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_subset(&in_path, &out_path, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    op_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (
    input,
    output,
    kind,
    *,
    fix_all_unlimited=false,
    fix_unlimited=None,
    make_unlimited=None,
    default_chunks=None,
    deflate_level=None,
    shuffle=None,
    fletcher32=None,
    var_overrides=None,
    append_history=false,
    history_entry=None,
    jobs=None,
    max_mem_bytes=None,
    dry_run=false,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors convert_netcdf_kind / nccopy flags directly in Python"
)]
fn convert_netcdf_kind<'py>(
    py: Python<'py>,
    input: &str,
    output: &str,
    kind: &str,
    fix_all_unlimited: bool,
    fix_unlimited: Option<Vec<String>>,
    make_unlimited: Option<Vec<String>>,
    default_chunks: Option<Vec<u64>>,
    deflate_level: Option<u8>,
    shuffle: Option<bool>,
    fletcher32: Option<bool>,
    var_overrides: Option<Bound<'py, PyDict>>,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    max_mem_bytes: Option<u128>,
    dry_run: bool,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let parsed_kind = common_parse_format(kind).map_err(ops_err_to_py)?;
    let default_override = if default_chunks.is_some()
        || deflate_level.is_some()
        || shuffle.is_some()
        || fletcher32.is_some()
    {
        Some(VarOverride {
            chunk_shape: default_chunks,
            deflate_level,
            shuffle,
            fletcher32,
        })
    } else {
        None
    };
    let opts = ConvertOptions {
        kind: parsed_kind,
        fix_all_unlimited,
        fix_unlimited: fix_unlimited.unwrap_or_default(),
        make_unlimited: make_unlimited.unwrap_or_default(),
        default_override,
        var_overrides: extract_var_overrides(var_overrides)?,
        append_history,
        history_entry,
        jobs,
        max_mem_bytes,
        dry_run,
        open_limits: crate::security::ops_open_limits(parsed_security),
    };
    let in_path = input.to_string();
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_convert(&in_path, &out_path, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    op_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (
    shape,
    source_chunks,
    target_chunks,
    element_size,
    max_mem_bytes,
    *,
    order=None,
    compression_ratio_hint=1.0,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors plan_two_stage_rechunk parameters directly in Python"
)]
fn plan_two_stage_rechunk<'py>(
    py: Python<'py>,
    shape: Vec<u64>,
    source_chunks: Vec<u64>,
    target_chunks: Vec<u64>,
    element_size: usize,
    max_mem_bytes: u128,
    order: Option<Vec<usize>>,
    compression_ratio_hint: f64,
) -> PyResult<Py<PyDict>> {
    let cfg = TwoStageRechunkConfig {
        shape,
        source_chunks,
        target_chunks,
        order,
        element_size,
        max_mem_bytes,
        compression_ratio_hint,
    };
    let plan = rs_plan_rechunk(&cfg).map_err(ops_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("stage_count", plan.stage_count)?;
    d.set_item("intermediate_chunks", plan.intermediate_chunks.clone())?;
    d.set_item("source_read_block", plan.source_read_block.clone())?;
    d.set_item("target_chunks", plan.target_chunks.clone())?;
    d.set_item("estimated_peak_bytes", plan.estimated_peak_bytes)?;
    d.set_item("estimated_spill_bytes", plan.estimated_spill_bytes)?;
    d.set_item("read_amplification", plan.read_amplification)?;
    d.set_item("write_amplification", plan.write_amplification)?;
    d.set_item("total_io_ops", plan.total_io_ops)?;
    d.set_item("json", plan.to_json())?;
    Ok(d.unbind())
}

fn rechunk_report_to_py<'py>(
    py: Python<'py>,
    rep: &netcdf_ops::RechunkReport,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dry_run", rep.dry_run)?;
    d.set_item(
        "output_path",
        rep.output_path.as_ref().map(|p| p.display().to_string()),
    )?;
    d.set_item("spill_files_created", rep.spill_files_created)?;
    d.set_item("max_stage_count", rep.max_stage_count)?;
    d.set_item("json", rep.to_json())?;
    let plans = PyDict::new(py);
    for (name, p) in &rep.plans {
        let pd = PyDict::new(py);
        pd.set_item("stage_count", p.stage_count)?;
        pd.set_item("intermediate_chunks", p.intermediate_chunks.clone())?;
        pd.set_item("estimated_peak_bytes", p.estimated_peak_bytes)?;
        pd.set_item("estimated_spill_bytes", p.estimated_spill_bytes)?;
        plans.set_item(name, pd)?;
    }
    d.set_item("plans", plans)?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (
    input,
    output,
    *,
    variable_chunks=None,
    default_chunks=None,
    transpose=None,
    deflate_level=None,
    shuffle=false,
    fletcher32=false,
    max_mem_bytes=None,
    temp_dir=None,
    format=None,
    append_history=false,
    history_entry=None,
    jobs=None,
    dry_run=false,
    compression_ratio_hint=1.0,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors rechunk_netcdf options directly in Python"
)]
fn rechunk_netcdf<'py>(
    py: Python<'py>,
    input: &str,
    output: &str,
    variable_chunks: Option<BTreeMap<String, Vec<u64>>>,
    default_chunks: Option<Vec<u64>>,
    transpose: Option<BTreeMap<String, Vec<usize>>>,
    deflate_level: Option<u8>,
    shuffle: bool,
    fletcher32: bool,
    max_mem_bytes: Option<u128>,
    temp_dir: Option<String>,
    format: Option<&str>,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    dry_run: bool,
    compression_ratio_hint: f64,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let parsed_fmt = format
        .map(common_parse_format)
        .transpose()
        .map_err(ops_err_to_py)?;
    let opts = RechunkOptions {
        variable_chunks: variable_chunks.unwrap_or_default(),
        default_chunks,
        transpose: transpose.unwrap_or_default(),
        deflate_level,
        shuffle,
        fletcher32,
        max_mem_bytes,
        temp_dir: temp_dir.map(PathBuf::from),
        format: parsed_fmt,
        jobs,
        dry_run,
        compression_ratio_hint,
        append_history,
        history_entry,
        open_limits: crate::security::ops_open_limits(parsed_security),
        ..RechunkOptions::default()
    };
    let in_path = input.to_string();
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_rechunk(&in_path, &out_path, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    rechunk_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (
    input,
    output,
    order,
    *,
    variable_chunks=None,
    default_chunks=None,
    deflate_level=None,
    shuffle=false,
    fletcher32=false,
    max_mem_bytes=None,
    temp_dir=None,
    format=None,
    append_history=false,
    history_entry=None,
    jobs=None,
    dry_run=false,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors transpose_netcdf options directly in Python"
)]
fn transpose_netcdf<'py>(
    py: Python<'py>,
    input: &str,
    output: &str,
    order: BTreeMap<String, Vec<usize>>,
    variable_chunks: Option<BTreeMap<String, Vec<u64>>>,
    default_chunks: Option<Vec<u64>>,
    deflate_level: Option<u8>,
    shuffle: bool,
    fletcher32: bool,
    max_mem_bytes: Option<u128>,
    temp_dir: Option<String>,
    format: Option<&str>,
    append_history: bool,
    history_entry: Option<String>,
    jobs: Option<usize>,
    dry_run: bool,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let parsed_fmt = format
        .map(common_parse_format)
        .transpose()
        .map_err(ops_err_to_py)?;
    let opts = RechunkOptions {
        variable_chunks: variable_chunks.unwrap_or_default(),
        default_chunks,
        transpose: BTreeMap::new(),
        deflate_level,
        shuffle,
        fletcher32,
        max_mem_bytes,
        temp_dir: temp_dir.map(PathBuf::from),
        format: parsed_fmt,
        jobs,
        dry_run,
        compression_ratio_hint: 1.0,
        append_history,
        history_entry,
        open_limits: crate::security::ops_open_limits(parsed_security),
        ..RechunkOptions::default()
    };
    let in_path = input.to_string();
    let out_path = output.to_string();
    let rep = detach_scoped(py, jobs, move || {
        invalidate_out_str(&out_path);
        let res = rs_transpose(&in_path, &out_path, order, opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    rechunk_report_to_py(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (path, *, verify_decompress=true, max_chunk_bytes=None, security=None))]
fn scan_file<'py>(
    py: Python<'py>,
    path: &str,
    verify_decompress: bool,
    max_chunk_bytes: Option<usize>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let mut opts = ScanOptions {
        verify_decompress,
        ..ScanOptions::default()
    };
    apply_security_to_scan_opts(&mut opts, parsed_security, max_chunk_bytes);
    let p = path.to_string();
    let rep = detach_scoped(py, None, move || rs_scan(&p, &opts));
    let d = PyDict::new(py);
    d.set_item("exit_code", rep.exit_code)?;
    d.set_item("recoverable", rep.recoverable)?;
    d.set_item("physical_size", rep.physical_size)?;
    d.set_item("declared_eof", rep.declared_eof)?;
    d.set_item("consistency_flags", rep.consistency_flags)?;
    d.set_item("event_count", rep.events.len())?;
    d.set_item("json", rep.to_json())?;
    d.set_item("text", rep.to_text())?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (
    input,
    output,
    *,
    report_path=None,
    truncate_to_complete_records=false,
    max_chunk_bytes=None,
    security=None,
))]
fn recover_file<'py>(
    py: Python<'py>,
    input: &str,
    output: &str,
    report_path: Option<String>,
    truncate_to_complete_records: bool,
    max_chunk_bytes: Option<usize>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let mut scan = ScanOptions::default();
    apply_security_to_scan_opts(&mut scan, parsed_security, max_chunk_bytes);
    let opts = RecoveryOptions {
        scan,
        report_path: report_path.map(PathBuf::from),
        truncate_to_complete_records,
    };
    let in_path = input.to_string();
    let out_path = output.to_string();
    let rep = detach_scoped(py, None, move || {
        invalidate_out_str(&out_path);
        let res = rs_recover(&in_path, &out_path, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("output_path", rep.output_path.display().to_string())?;
    d.set_item("intact_chunks_copied_raw", rep.intact_chunks_copied_raw)?;
    d.set_item("intact_chunks_recoded", rep.intact_chunks_recoded)?;
    d.set_item("filled_chunks", rep.filled_chunks)?;
    d.set_item("recovered_records", rep.recovered_records)?;
    d.set_item("total_declared_records", rep.total_declared_records)?;
    d.set_item("json", rep.to_json())?;
    Ok(d.unbind())
}

#[pyfunction]
fn set_log_level(level: &Bound<'_, PyAny>) -> PyResult<()> {
    let parsed = if let Ok(n) = level.extract::<u8>() {
        LogLevel::from_u8(n)
    } else {
        let s: String = level.extract()?;
        LogLevel::parse(&s).map_err(ops_err_to_py)?
    };
    rs_set_log_level(parsed);
    Ok(())
}

#[pyfunction]
fn get_log_level() -> u8 {
    rs_get_log_level() as u8
}

#[pyfunction]
#[pyo3(signature = (
    path,
    *,
    variables=None,
    level="summary",
    chunk_cache_bytes=None,
    chunk_cache_slots=None,
    security=None,
))]
fn profile_netcdf_read<'py>(
    py: Python<'py>,
    path: &str,
    variables: Option<Vec<String>>,
    level: &str,
    chunk_cache_bytes: Option<usize>,
    chunk_cache_slots: Option<usize>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let record_events = matches!(
        level.trim().to_ascii_lowercase().as_str(),
        "detailed" | "trace"
    );
    let opts = ProfiledReadOptions {
        record_events,
        chunk_cache_bytes,
        chunk_cache_slots,
        open_limits: crate::security::ops_open_limits(parsed_security),
        ..ProfiledReadOptions::default()
    };
    let p = path.to_string();
    let rep = detach_scoped(py, None, move || {
        rs_profile_read(&p, variables.as_deref(), opts)
    })
    .map_err(ops_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("read_ops", rep.read_ops)?;
    d.set_item("metadata_bytes", rep.metadata_bytes)?;
    d.set_item("index_bytes", rep.index_bytes)?;
    d.set_item("payload_bytes", rep.payload_bytes)?;
    d.set_item("fetched_bytes", rep.fetched_bytes)?;
    d.set_item("logical_bytes", rep.logical_bytes)?;
    d.set_item("decoded_bytes", rep.decoded_bytes)?;
    d.set_item("chunks_decoded", rep.chunks_decoded)?;
    d.set_item("cache_hits", rep.cache_hits)?;
    d.set_item("cache_misses", rep.cache_misses)?;
    d.set_item("cache_evictions", rep.cache_evictions)?;
    d.set_item("re_decode_count", rep.re_decode_count)?;
    d.set_item("read_amplification", rep.read_amplification)?;
    d.set_item("decode_amplification", rep.decode_amplification)?;
    d.set_item("json", rep.to_json())?;
    d.set_item("chrome_trace_jsonl", rep.to_chrome_trace_jsonl())?;
    Ok(d.unbind())
}

fn resolve_file_space(
    cloud_optimized: bool,
    file_space_page_size: Option<u64>,
) -> PyResult<FileSpaceStrategy> {
    if let Some(ps) = file_space_page_size {
        FileSpaceStrategy::page(ps).map_err(|e| PyValueError::new_err(e.to_string()))
    } else if cloud_optimized {
        Ok(FileSpaceStrategy::cloud_optimized())
    } else {
        Ok(FileSpaceStrategy::Default)
    }
}

pub(crate) fn parse_nc_type_name(raw: &str) -> PyResult<NcType> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "i1" | "int8" | "byte" => Ok(NcType::Byte),
        "u1" | "uint8" | "ubyte" => Ok(NcType::UByte),
        "i2" | "int16" | "short" => Ok(NcType::Short),
        "u2" | "uint16" | "ushort" => Ok(NcType::UShort),
        "i4" | "int32" | "int" => Ok(NcType::Int),
        "u4" | "uint32" | "uint" => Ok(NcType::UInt),
        "i8" | "int64" => Ok(NcType::Int64),
        "u8" | "uint64" => Ok(NcType::UInt64),
        "f4" | "float32" | "float" => Ok(NcType::Float),
        "f8" | "float64" | "double" => Ok(NcType::Double),
        "s1" | "char" => Ok(NcType::Char),
        "c8" | "complex64" => Ok(nc_complex64_type()),
        "c16" | "complex128" => Ok(nc_complex128_type()),
        other => Err(PyValueError::new_err(format!(
            "unsupported NetCDF dtype '{other}'"
        ))),
    }
}

fn parse_write_var_dtype(raw: &str) -> PyResult<(NcType, Option<ExtendedFloatKind>)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f2" | "float16" | "half" => Ok((NcType::UShort, Some(ExtendedFloatKind::Float16))),
        "bf16" | "bfloat16" => Ok((NcType::UShort, Some(ExtendedFloatKind::BFloat16))),
        _ => parse_nc_type_name(raw).map(|dt| (dt, None)),
    }
}

fn parse_byte_order(raw: &str) -> PyResult<ByteOrder> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "little" | "le" | "<" => Ok(ByteOrder::LittleEndian),
        "big" | "be" | ">" => Ok(ByteOrder::BigEndian),
        other => Err(PyValueError::new_err(format!(
            "unsupported byte_order '{other}'; expected 'little' or 'big'"
        ))),
    }
}

fn parse_complex_storage(raw: &str) -> PyResult<ComplexStorageKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "compound" => Ok(ComplexStorageKind::Compound),
        "hdf5_complex" | "complex" => Ok(ComplexStorageKind::Hdf5Complex),
        other => Err(PyValueError::new_err(format!(
            "unsupported complex_storage '{other}'; expected 'compound' or 'hdf5_complex'"
        ))),
    }
}

fn extract_py_attrs(raw: Option<Bound<'_, PyDict>>) -> PyResult<Vec<NcAttribute>> {
    let mut out = Vec::new();
    let Some(dict) = raw else {
        return Ok(out);
    };
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        let val = extract_untagged_attr_value(&v)?;
        out.push(NcAttribute { name, value: val });
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    name,
    sources,
    dim="time",
    *,
    output=None,
    relative_paths=true,
    fill_value_le=None,
    cloud_optimized=false,
    file_space_page_size=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors create_virtual_variable API options directly in Python"
)]
fn create_virtual_variable<'py>(
    py: Python<'py>,
    name: &str,
    sources: Vec<(String, String, Vec<u64>)>,
    dim: &str,
    output: Option<&str>,
    relative_paths: bool,
    fill_value_le: Option<Vec<u8>>,
    cloud_optimized: bool,
    file_space_page_size: Option<u64>,
) -> PyResult<Py<PyDict>> {
    let out_path = output
        .ok_or_else(|| PyValueError::new_err("output path is required"))?
        .to_string();
    let opts = VirtualAggOptions {
        dim: dim.to_string(),
        relative_paths,
        fill_value: fill_value_le,
        file_space: resolve_file_space(cloud_optimized, file_space_page_size)?,
        ..VirtualAggOptions::default()
    };
    let inputs: Vec<VirtualSourceInput> = sources
        .into_iter()
        .map(|(path, var_name, shape)| VirtualSourceInput {
            path,
            var_name,
            shape,
        })
        .collect();
    let vname = name.to_string();
    let rep = detach_scoped(py, None, move || {
        invalidate_out_str(&out_path);
        let res = rs_create_virtual_var(&out_path, &vname, &inputs, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(ops_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("output_path", rep.output_path.display().to_string())?;
    d.set_item("variables", rep.variables)?;
    d.set_item("sources", rep.sources)?;
    d.set_item("concat_dim", rep.concat_dim)?;
    d.set_item("concat_extent", rep.concat_extent)?;
    d.set_item("file_size_bytes", rep.file_size_bytes)?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (
    paths,
    out,
    dim="time",
    mode="virtual",
    *,
    relative_paths=true,
    fill_value_le=None,
    cloud_optimized=false,
    file_space_page_size=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors aggregate_netcdf API options directly in Python"
)]
fn aggregate_netcdf<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    out: &str,
    dim: &str,
    mode: &str,
    relative_paths: bool,
    fill_value_le: Option<Vec<u8>>,
    cloud_optimized: bool,
    file_space_page_size: Option<u64>,
) -> PyResult<Py<PyDict>> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "virtual" => {
            let opts = VirtualAggOptions {
                dim: dim.to_string(),
                relative_paths,
                fill_value: fill_value_le,
                file_space: resolve_file_space(cloud_optimized, file_space_page_size)?,
                ..VirtualAggOptions::default()
            };
            let out_path = out.to_string();
            let rep = detach_scoped(py, None, move || {
                invalidate_out_str(&out_path);
                let res = rs_aggregate_virtual(&paths, &out_path, &opts);
                invalidate_out_str(&out_path);
                res
            })
            .map_err(ops_err_to_py)?;
            let d = PyDict::new(py);
            d.set_item("output_path", rep.output_path.display().to_string())?;
            d.set_item("variables", rep.variables)?;
            d.set_item("sources", rep.sources)?;
            d.set_item("concat_dim", rep.concat_dim)?;
            d.set_item("concat_extent", rep.concat_extent)?;
            d.set_item("file_size_bytes", rep.file_size_bytes)?;
            d.set_item("mode", "virtual")?;
            Ok(d.unbind())
        }
        "copy" | "record" | "ncrcat" => {
            let opts = ConcatOptions {
                dim: dim.to_string(),
                mode: ConcatMode::Record,
                ..ConcatOptions::default()
            };
            let out_path = out.to_string();
            let rep = detach_scoped(py, None, move || {
                invalidate_out_str(&out_path);
                let res = rs_concat(&paths, &out_path, &opts);
                invalidate_out_str(&out_path);
                res
            })
            .map_err(ops_err_to_py)?;
            op_report_to_py(py, &rep)
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported aggregate mode '{other}'; expected 'virtual' or 'copy'"
        ))),
    }
}

struct PyWriteVarInput {
    name: String,
    dim_names: Vec<String>,
    dtype: NcType,
    shape: Vec<u64>,
    data_le: PyBytePayload,
    chunk_shape: Option<Vec<u64>>,
    deflate_level: Option<u8>,
    shuffle: bool,
    fletcher32: bool,
    fill_value_le: Option<Vec<u8>>,
    attributes: Vec<NcAttribute>,
    packing: Option<CfPackingInput>,
}

impl PyWriteVarInput {
    fn as_ref(&self) -> WriteVarRef<'_> {
        WriteVarRef {
            name: &self.name,
            dim_names: &self.dim_names,
            dtype: &self.dtype,
            shape: &self.shape,
            data_le: self.data_le.as_slice(),
            chunk_shape: self.chunk_shape.as_deref(),
            deflate_level: self.deflate_level,
            shuffle: self.shuffle,
            fletcher32: self.fletcher32,
            fill_value_le: self.fill_value_le.as_deref(),
            attributes: &self.attributes,
            packing: self.packing.as_ref(),
        }
    }
}

type ExtractedWriteVars = (
    Vec<PyWriteVarInput>,
    BTreeMap<String, VarEncodingOptions>,
    BTreeMap<String, ExtendedVarOptions>,
);

fn extract_write_vars(
    py: Python<'_>,
    vars: Vec<Bound<'_, PyDict>>,
) -> PyResult<ExtractedWriteVars> {
    let mut parsed_vars = Vec::with_capacity(vars.len());
    let mut var_encodings = BTreeMap::new();
    let mut ext_dtypes = BTreeMap::new();
    for vd in vars {
        let name: String = vd
            .get_item("name")?
            .ok_or_else(|| PyValueError::new_err("variable dict missing 'name'"))?
            .extract()?;
        let dim_names: Vec<String> = vd
            .get_item("dims")?
            .ok_or_else(|| PyValueError::new_err("variable dict missing 'dims'"))?
            .extract()?;
        let dtype_str: String = vd
            .get_item("dtype")?
            .ok_or_else(|| PyValueError::new_err("variable dict missing 'dtype'"))?
            .extract()?;
        let shape: Vec<u64> = vd
            .get_item("shape")?
            .ok_or_else(|| PyValueError::new_err("variable dict missing 'shape'"))?
            .extract()?;
        let data_obj = vd
            .get_item("data")?
            .ok_or_else(|| PyValueError::new_err("variable dict missing 'data'"))?;
        let data_le = extract_byte_payload(py, &data_obj)?;
        let chunk_shape: Option<Vec<u64>> = vd
            .get_item("chunksizes")?
            .map(|o| o.extract())
            .transpose()?
            .flatten();
        let deflate_level: Option<u8> = vd
            .get_item("deflate_level")?
            .map(|o| o.extract())
            .transpose()?
            .flatten();
        let shuffle: bool = vd
            .get_item("shuffle")?
            .map(|o| o.extract())
            .transpose()?
            .unwrap_or(false);
        let fletcher32: bool = vd
            .get_item("fletcher32")?
            .map(|o| o.extract())
            .transpose()?
            .unwrap_or(false);
        let fill_value_le: Option<Vec<u8>> = vd
            .get_item("fill_value_le")?
            .map(|o| o.extract())
            .transpose()?
            .flatten();
        let attrs_dict: Option<Bound<'_, PyDict>> = vd
            .get_item("attrs")?
            .map(|o| o.cast_into::<PyDict>())
            .transpose()?;
        let packing = if let Some(pd_obj) = vd.get_item("packing")? {
            if pd_obj.is_none() {
                None
            } else {
                let pd = pd_obj.cast::<PyDict>()?;
                let target_str: String = pd
                    .get_item("target_dtype")?
                    .ok_or_else(|| PyValueError::new_err("packing dict missing 'target_dtype'"))?
                    .extract()?;
                let scale_factor: Option<f64> = pd
                    .get_item("scale_factor")?
                    .map(|o| o.extract())
                    .transpose()?
                    .flatten();
                let add_offset: Option<f64> = pd
                    .get_item("add_offset")?
                    .map(|o| o.extract())
                    .transpose()?
                    .flatten();
                let fill_value: Option<i64> = pd
                    .get_item("fill_value")?
                    .map(|o| o.extract())
                    .transpose()?
                    .flatten();
                let auto_pack: bool = pd
                    .get_item("auto_pack")?
                    .map(|o| o.extract())
                    .transpose()?
                    .unwrap_or(false);
                let allow_saturate: bool = pd
                    .get_item("allow_saturate")?
                    .map(|o| o.extract())
                    .transpose()?
                    .unwrap_or(false);
                Some(CfPackingInput {
                    target_dtype: parse_nc_type_name(&target_str)?,
                    scale_factor,
                    add_offset,
                    fill_value,
                    auto_pack,
                    allow_saturate,
                })
            }
        } else {
            None
        };
        let compression: Option<String> = vd
            .get_item("compression")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let complevel: Option<u32> = vd
            .get_item("complevel")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let blosc_shuffle: Option<i64> = vd
            .get_item("blosc_shuffle")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let blocksize: Option<u32> = vd
            .get_item("blocksize")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let quantize = if let Some(qd_obj) = vd.get_item("quantize")? {
            if qd_obj.is_none() {
                None
            } else {
                let qd = qd_obj.cast::<PyDict>()?;
                let mode_str: String = qd
                    .get_item("mode")?
                    .ok_or_else(|| PyValueError::new_err("quantize dict missing 'mode'"))?
                    .extract()?;
                let mode = QuantizeMode::parse(&mode_str)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let precision: u8 = qd
                    .get_item("precision")?
                    .ok_or_else(|| PyValueError::new_err("quantize dict missing 'precision'"))?
                    .extract()?;
                let write_cf_metadata: bool = qd
                    .get_item("write_cf_metadata")?
                    .map(|o| o.extract())
                    .transpose()?
                    .unwrap_or(false);
                Some(QuantizeConfig::new(mode, precision).with_cf_metadata(write_cf_metadata))
            }
        } else {
            None
        };
        let deflate_profile =
            crate::filters::parse_deflate_profile_opt(vd.get_item("deflate_profile")?.as_ref())?;
        if compression.is_some()
            || blosc_shuffle.is_some()
            || blocksize.is_some()
            || quantize.is_some()
            || deflate_profile.is_some()
        {
            var_encodings.insert(
                name.clone(),
                VarEncodingOptions {
                    compression,
                    complevel,
                    blosc_shuffle,
                    blocksize,
                    quantize,
                    deflate_profile,
                },
            );
        }
        let byte_order_str: Option<String> = vd
            .get_item("byte_order")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let complex_storage_str: Option<String> = vd
            .get_item("complex_storage")?
            .filter(|o| !o.is_none())
            .map(|o| o.extract())
            .transpose()?;
        let (parsed_dtype, float_kind) = parse_write_var_dtype(&dtype_str)?;
        if float_kind.is_some() || byte_order_str.is_some() || complex_storage_str.is_some() {
            let byte_order = byte_order_str
                .as_deref()
                .map(parse_byte_order)
                .transpose()?
                .unwrap_or(ByteOrder::LittleEndian);
            let complex_storage = complex_storage_str
                .as_deref()
                .map(parse_complex_storage)
                .transpose()?
                .unwrap_or(ComplexStorageKind::Compound);
            ext_dtypes.insert(
                name.clone(),
                ExtendedVarOptions {
                    float_kind,
                    complex_storage,
                    byte_order,
                },
            );
        }
        parsed_vars.push(PyWriteVarInput {
            name,
            dim_names,
            dtype: parsed_dtype,
            shape,
            data_le,
            chunk_shape,
            deflate_level,
            shuffle,
            fletcher32,
            fill_value_le,
            attributes: extract_py_attrs(attrs_dict)?,
            packing,
        });
    }
    Ok((parsed_vars, var_encodings, ext_dtypes))
}

#[pyfunction]
#[pyo3(signature = (
    path,
    dims,
    vars,
    *,
    mode="w",
    format="NETCDF4",
    unlimited_dims=None,
    append_dim=None,
    region=None,
    global_attrs=None,
    cloud_optimized=false,
    file_space_page_size=None,
    max_mem_bytes=None,
    atomic=true,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors to_netcdf writer options directly in Python"
)]
fn write_netcdf_dataset<'py>(
    py: Python<'py>,
    path: &str,
    dims: Vec<(String, u64)>,
    vars: Vec<Bound<'py, PyDict>>,
    mode: &str,
    format: &str,
    unlimited_dims: Option<Vec<String>>,
    append_dim: Option<String>,
    region: Option<Bound<'py, PyDict>>,
    global_attrs: Option<Bound<'py, PyDict>>,
    cloud_optimized: bool,
    file_space_page_size: Option<u64>,
    max_mem_bytes: Option<u128>,
    atomic: bool,
) -> PyResult<Py<PyDict>> {
    let write_mode = match mode.trim().to_ascii_lowercase().as_str() {
        "w" | "write" | "overwrite" => WriteDatasetMode::Overwrite,
        "x" | "exclusive" => WriteDatasetMode::Exclusive,
        "a" | "append" => WriteDatasetMode::Append,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported write mode '{other}'; expected 'w', 'x', or 'a'"
            )));
        }
    };
    let parsed_format = common_parse_format(format).map_err(ops_err_to_py)?;
    let parsed_region = if let Some(rd) = region {
        let mut map = BTreeMap::new();
        for (k, v) in rd.iter() {
            let name: String = k.extract()?;
            let (start, stop): (u64, u64) = v.extract()?;
            map.insert(name, RegionSliceSpec { start, stop });
        }
        Some(map)
    } else {
        None
    };
    let (parsed_vars, var_encodings, ext_dtypes) = extract_write_vars(py, vars)?;
    let opts = WriteDatasetOptions {
        mode: write_mode,
        format: parsed_format,
        unlimited_dims: unlimited_dims.unwrap_or_default().into_iter().collect(),
        append_dim,
        region: parsed_region,
        file_space: resolve_file_space(cloud_optimized, file_space_page_size)?,
        max_mem_bytes,
        global_attrs: extract_py_attrs(global_attrs)?,
        atomic,
        var_encodings,
    };
    let out_path = path.to_string();
    if write_mode == WriteDatasetMode::Append {
        crate::exceptions::ensure_not_hdf4(std::path::Path::new(&out_path))?;
        if let Ok(mut fh) = std::fs::File::open(&out_path) {
            use std::io::Read as _;
            let mut hdr = [0u8; 4];
            if fh.read_exact(&mut hdr).is_ok()
                && matches!(&hdr, b"CDF\x01" | b"CDF\x02" | b"CDF\x05")
            {
                return Err(PyValueError::new_err(
                    "incremental mode='a' / append_dim in write_netcdf_dataset requires NetCDF-4 format, got NetCDF-3 Classic/CDF-5",
                ));
            }
        }
    }
    let var_refs: Vec<WriteVarRef<'_>> = parsed_vars.iter().map(PyWriteVarInput::as_ref).collect();
    let rep = detach_scoped(py, None, move || {
        invalidate_out_str(&out_path);
        let res = rs_write_dataset_refs_ext(&out_path, &dims, &var_refs, &ext_dtypes, &opts);
        invalidate_out_str(&out_path);
        res
    })
    .map_err(|err| match &err {
        OpsError::Unsupported(_) => PyValueError::new_err(err.to_string()),
        _ => ops_err_to_py(err),
    })?;
    let d = PyDict::new(py);
    d.set_item("output_path", rep.output_path.display().to_string())?;
    d.set_item("format", rep.format)?;
    d.set_item("windows_written", rep.windows_written)?;
    d.set_item("file_space_page_size", rep.file_space_page_size)?;
    d.set_item("appended_dim", rep.appended_dim)?;
    d.set_item("appended_count", rep.appended_count)?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (
    dims,
    vars,
    *,
    format="NETCDF4",
    unlimited_dims=None,
    global_attrs=None,
    cloud_optimized=false,
    file_space_page_size=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors to_bytes writer options directly in Python"
)]
fn write_netcdf_bytes<'py>(
    py: Python<'py>,
    dims: Vec<(String, u64)>,
    vars: Vec<Bound<'py, PyDict>>,
    format: &str,
    unlimited_dims: Option<Vec<String>>,
    global_attrs: Option<Bound<'py, PyDict>>,
    cloud_optimized: bool,
    file_space_page_size: Option<u64>,
) -> PyResult<(String, Py<PyBytes>)> {
    let parsed_format = common_parse_format(format).map_err(ops_err_to_py)?;
    let (parsed_vars, var_encodings, ext_dtypes) = extract_write_vars(py, vars)?;
    let opts = WriteDatasetOptions {
        mode: WriteDatasetMode::Overwrite,
        format: parsed_format,
        unlimited_dims: unlimited_dims.unwrap_or_default().into_iter().collect(),
        append_dim: None,
        region: None,
        file_space: resolve_file_space(cloud_optimized, file_space_page_size)?,
        max_mem_bytes: None,
        global_attrs: extract_py_attrs(global_attrs)?,
        atomic: false,
        var_encodings,
    };
    let var_refs: Vec<WriteVarRef<'_>> = parsed_vars.iter().map(PyWriteVarInput::as_ref).collect();
    let (actual_fmt, bytes) = detach_scoped(py, None, move || {
        rs_write_dataset_bytes_refs_ext(&dims, &var_refs, &ext_dtypes, &opts)
    })
    .map_err(|err| match &err {
        OpsError::Unsupported(_) => PyValueError::new_err(err.to_string()),
        _ => ops_err_to_py(err),
    })?;
    Ok((actual_fmt, PyBytes::new(py, &bytes).unbind()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(concat_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(ensemble_mean, m)?)?;
    m.add_function(wrap_pyfunction!(ensemble_diff, m)?)?;
    m.add_function(wrap_pyfunction!(subset_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(convert_netcdf_kind, m)?)?;
    m.add_function(wrap_pyfunction!(plan_two_stage_rechunk, m)?)?;
    m.add_function(wrap_pyfunction!(rechunk_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(scan_file, m)?)?;
    m.add_function(wrap_pyfunction!(recover_file, m)?)?;
    m.add_function(wrap_pyfunction!(set_log_level, m)?)?;
    m.add_function(wrap_pyfunction!(get_log_level, m)?)?;
    m.add_function(wrap_pyfunction!(profile_netcdf_read, m)?)?;
    m.add_function(wrap_pyfunction!(create_virtual_variable, m)?)?;
    m.add_function(wrap_pyfunction!(aggregate_netcdf, m)?)?;
    m.add_function(wrap_pyfunction!(write_netcdf_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(supported_filters, m)?)?;
    m.add_function(wrap_pyfunction!(filter_name, m)?)?;
    m.add_function(wrap_pyfunction!(write_netcdf_with_encoding, m)?)?;
    m.add_function(wrap_pyfunction!(write_netcdf_bytes, m)?)?;
    extract::register(m)?;
    optimize::register(m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_security_to_scan_opts_preserves_explicit_large_cap_without_preset() {
        let big = 128 * 1024 * 1024;
        let mut opts = ScanOptions::default();
        apply_security_to_scan_opts(&mut opts, None, Some(big));
        assert_eq!(opts.max_chunk_bytes, big);
        assert_eq!(u64::try_from(big), Ok(opts.security_limits.max_chunk_bytes));

        let mut opts_untrusted = ScanOptions::default();
        let untrusted = crate::security::PySecurityLimits::base_untrusted();
        apply_security_to_scan_opts(&mut opts_untrusted, Some(untrusted), Some(big));
        assert_eq!(opts_untrusted.max_chunk_bytes, 64 * 1024 * 1024);

        let mut opts_tight = ScanOptions::default();
        apply_security_to_scan_opts(&mut opts_tight, Some(untrusted), Some(1024));
        assert_eq!(opts_tight.max_chunk_bytes, 1024);
    }
}
