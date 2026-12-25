//! PyO3 bindings for unified zero-data-read chunk manifests, attribute encoding
//! provenance, chunk/header cache statistics, and cross-variable batched reads.

use std::sync::Arc;

use crate::ffi_detach::detach_scoped;

use netcdf_reader::{
    global_shared_chunk_cache, BatchPolicy, BatchSelection, BatchValue, ChunkCacheConfig,
    ChunkCacheStats, HeaderCacheStats, NcAttrMeta, NcByteOrder, NcChunkManifest, NcFile,
    NcRawChunkBatch, NcStringCharset, NcStringPadding, NcType, ReadRequest, SharedChunkCacheConfig,
    SharedChunkCacheStats, ZarrCodec, ZarrCodecValue, DEFAULT_BATCH_MAX_MEMORY_BYTES,
    DEFAULT_COALESCE_MAX_SPAN_BYTES,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::{nc_err_to_py, parse_selections, qualify_var_path};

fn populate_cache_stats_base<'py>(
    d: &Bound<'py, PyDict>,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
    current_bytes: usize,
    entries: usize,
    in_flight: usize,
    max_bytes: usize,
    max_slots: usize,
) -> PyResult<()> {
    d.set_item("hits", hits)?;
    d.set_item("misses", misses)?;
    d.set_item("inserts", inserts)?;
    d.set_item("evictions", evictions)?;
    d.set_item("current_bytes", current_bytes)?;
    d.set_item("entries", entries)?;
    d.set_item("in_flight", in_flight)?;
    d.set_item("max_bytes", max_bytes)?;
    d.set_item("max_slots", max_slots)?;
    Ok(())
}

fn populate_cache_config_base<'py>(
    d: &Bound<'py, PyDict>,
    max_bytes: usize,
    max_slots: usize,
    preemption: f64,
) -> PyResult<()> {
    d.set_item("max_bytes", max_bytes)?;
    d.set_item("max_slots", max_slots)?;
    d.set_item("preemption", preemption)?;
    Ok(())
}

pub(crate) fn cache_stats_to_py_dict<'py>(
    py: Python<'py>,
    stats: ChunkCacheStats,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    populate_cache_stats_base(
        &d,
        stats.hits,
        stats.misses,
        stats.inserts,
        stats.evictions,
        stats.current_bytes,
        stats.entries,
        stats.in_flight,
        stats.max_bytes,
        stats.max_slots,
    )?;
    Ok(d.unbind())
}

pub(crate) fn cache_config_to_py_dict<'py>(
    py: Python<'py>,
    cfg: ChunkCacheConfig,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    populate_cache_config_base(&d, cfg.max_bytes, cfg.max_slots, cfg.preemption)?;
    Ok(d.unbind())
}

pub(crate) fn shared_cache_stats_to_py_dict<'py>(
    py: Python<'py>,
    stats: SharedChunkCacheStats,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    populate_cache_stats_base(
        &d,
        stats.hits,
        stats.misses,
        stats.inserts,
        stats.evictions,
        stats.current_bytes,
        stats.entries,
        stats.in_flight,
        stats.max_bytes,
        stats.max_slots,
    )?;
    d.set_item("configured_max_bytes", stats.configured_max_bytes)?;
    d.set_item("budget_clamped_bytes", stats.budget_clamped_bytes)?;
    d.set_item("enabled", stats.enabled)?;
    Ok(d.unbind())
}

pub(crate) fn shared_cache_config_to_py_dict<'py>(
    py: Python<'py>,
    cfg: SharedChunkCacheConfig,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    populate_cache_config_base(&d, cfg.max_bytes, cfg.max_slots, cfg.preemption)?;
    d.set_item("effective_max_bytes", cfg.effective_max_bytes)?;
    d.set_item("budget_clamped_bytes", cfg.budget_clamped_bytes)?;
    Ok(d.unbind())
}

#[inline(never)]
pub(crate) fn invalidate_shared_cache_path(path: &std::path::Path) {
    let _ = global_shared_chunk_cache().invalidate_path(path);
}

fn populate_manifest_common_fields<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    manifest: &NcChunkManifest,
) -> PyResult<()> {
    d.set_item("variable_name", &manifest.variable_name)?;
    d.set_item("dimensions", &manifest.dimensions)?;
    d.set_item("layout", manifest.layout.as_str())?;
    d.set_item("dataset_shape", &manifest.dataset_shape)?;
    d.set_item("chunk_grid_shape", &manifest.chunk_grid_shape)?;
    d.set_item("chunk_shape", &manifest.chunk_shape)?;
    d.set_item("dtype", nc_type_label(&manifest.dtype))?;
    d.set_item(
        "byte_order",
        manifest.byte_order.map(|bo| match bo {
            NcByteOrder::Little => "<",
            NcByteOrder::Big => ">",
        }),
    )?;
    d.set_item("element_size", manifest.element_size)?;
    d.set_item(
        "fill_value",
        manifest.fill_value.as_deref().map(|b| PyBytes::new(py, b)),
    )?;

    let filters = PyList::empty(py);
    for f in &manifest.filters {
        let fd = PyDict::new(py);
        fd.set_item("id", f.id)?;
        fd.set_item("name", &f.name)?;
        fd.set_item("client_data", &f.client_data)?;
        filters.append(fd)?;
    }
    d.set_item("filters", filters)?;
    Ok(())
}

fn populate_manifest_chunk_arrays<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    manifest: &NcChunkManifest,
    include_element_offsets: bool,
) -> PyResult<()> {
    let n = manifest.chunks.len();
    let offsets: Vec<u64> = manifest.chunks.iter().map(|c| c.offset).collect();
    let lengths: Vec<u64> = manifest.chunks.iter().map(|c| c.length).collect();
    let filter_masks: Vec<u32> = manifest.chunks.iter().map(|c| c.filter_mask).collect();
    let chunk_coords = PyList::empty(py);
    let element_offsets = include_element_offsets.then(|| PyList::empty(py));
    for c in &manifest.chunks {
        chunk_coords.append(&c.chunk_coords)?;
        if let Some(ref e) = element_offsets {
            e.append(&c.offsets)?;
        }
    }
    d.set_item("offsets", PyArray1::from_vec(py, offsets))?;
    d.set_item("lengths", PyArray1::from_vec(py, lengths))?;
    d.set_item("filter_masks", PyArray1::from_vec(py, filter_masks))?;
    d.set_item("chunk_coords", chunk_coords)?;
    if let Some(e) = element_offsets {
        d.set_item("element_offsets", e)?;
    }
    d.set_item("chunk_count", n)?;
    Ok(())
}

pub(crate) fn raw_chunk_batch_to_py_dict<'py>(
    py: Python<'py>,
    batch: &NcRawChunkBatch,
    include_bytes: bool,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    populate_manifest_common_fields(py, &d, &batch.manifest)?;
    populate_manifest_chunk_arrays(py, &d, &batch.manifest, true)?;
    match (include_bytes, batch.payloads.as_deref()) {
        (true, Some(payloads)) => {
            let plist = PyList::empty(py);
            for bytes in payloads {
                plist.append(PyBytes::new(py, bytes))?;
            }
            d.set_item("data", plist)?;
        }
        (true, None) => {
            let plist = PyList::empty(py);
            for _ in 0..batch.manifest.chunks.len() {
                plist.append(py.None())?;
            }
            d.set_item("data", plist)?;
        }
        (false, _) => d.set_item("data", py.None())?,
    }
    Ok(d.unbind())
}

pub(crate) fn header_cache_stats_to_py_dict<'py>(
    py: Python<'py>,
    stats: HeaderCacheStats,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("hits", stats.hits)?;
    d.set_item("misses", stats.misses)?;
    d.set_item("inserts", stats.inserts)?;
    d.set_item("evictions", stats.evictions)?;
    d.set_item("current_bytes", stats.current_bytes)?;
    d.set_item("entries", stats.entries)?;
    d.set_item("max_bytes", stats.max_bytes)?;
    d.set_item("evict_on_close", stats.evict_on_close)?;
    Ok(d.unbind())
}

fn nc_type_label(dtype: &NcType) -> String {
    match dtype {
        NcType::Byte => "i1".to_string(),
        NcType::UByte => "u1".to_string(),
        NcType::Char => "S1".to_string(),
        NcType::Short => "i2".to_string(),
        NcType::UShort => "u2".to_string(),
        NcType::Int => "i4".to_string(),
        NcType::UInt => "u4".to_string(),
        NcType::Int64 => "i8".to_string(),
        NcType::UInt64 => "u8".to_string(),
        NcType::Float => "f4".to_string(),
        NcType::Double => "f8".to_string(),
        NcType::String => "string".to_string(),
        NcType::Opaque { size, .. } => format!("|V{size}"),
        other => format!("{other:?}"),
    }
}

pub(crate) fn attr_meta_to_py_dict<'py>(
    py: Python<'py>,
    meta: Option<NcAttrMeta>,
) -> PyResult<Option<Py<PyDict>>> {
    let Some(meta) = meta else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item("raw_type", meta.raw_type.as_ref().map(nc_type_label))?;
    d.set_item("is_scalar", meta.is_scalar)?;
    d.set_item(
        "charset",
        meta.charset.map(|c| match c {
            NcStringCharset::Ascii => "ascii",
            NcStringCharset::Utf8 => "utf8",
        }),
    )?;
    d.set_item(
        "padding",
        meta.padding.map(|p| match p {
            NcStringPadding::NullTerminate => "null_terminate",
            NcStringPadding::NullPad => "null_pad",
            NcStringPadding::SpacePad => "space_pad",
        }),
    )?;
    d.set_item(
        "raw_bytes",
        meta.raw_bytes.as_deref().map(|b| PyBytes::new(py, b)),
    )?;
    Ok(Some(d.unbind()))
}

fn codec_to_py_dict<'py>(py: Python<'py>, codec: &ZarrCodec) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", codec.id())?;
    for (k, v) in codec.params_typed() {
        match v {
            ZarrCodecValue::Int(i) => d.set_item(k, i)?,
            ZarrCodecValue::Str(s) => d.set_item(k, s)?,
        }
    }
    Ok(d)
}

pub(crate) fn manifest_to_py_dict<'py>(
    py: Python<'py>,
    manifest: &NcChunkManifest,
    source_path: Option<&str>,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    populate_manifest_common_fields(py, &d, manifest)?;
    d.set_item("record_stride", manifest.record_stride)?;
    d.set_item(
        "inline_data",
        manifest.inline_data.as_deref().map(|b| PyBytes::new(py, b)),
    )?;

    match manifest.zarr_codecs() {
        Ok(mapping) => {
            let zf = PyList::empty(py);
            for codec in &mapping.filters {
                zf.append(codec_to_py_dict(py, codec)?)?;
            }
            let zc = match &mapping.compressor {
                Some(codec) => Some(codec_to_py_dict(py, codec)?),
                None => None,
            };
            let zm = PyDict::new(py);
            zm.set_item("filters", zf)?;
            zm.set_item("compressor", zc)?;
            d.set_item("zarr_codecs", zm)?;
        }
        Err(err) => {
            d.set_item("zarr_codecs", py.None())?;
            d.set_item("zarr_codecs_error", err.to_string())?;
        }
    }

    d.set_item("path", source_path.unwrap_or(""))?;
    populate_manifest_chunk_arrays(py, &d, manifest, false)?;
    Ok(d.unbind())
}

fn batch_value_to_py<'py>(py: Python<'py>, value: BatchValue) -> PyResult<Py<PyAny>> {
    Ok(match value {
        BatchValue::Byte(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::UByte(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::Char(a) => a
            .into_pyarray(py)
            .call_method1("view", ("S1",))?
            .into_any()
            .unbind(),
        BatchValue::Short(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::UShort(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::Int(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::UInt(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::Int64(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::UInt64(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::Float(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::Double(a) => a.into_pyarray(py).into_any().unbind(),
        BatchValue::Multi(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(batch_value_to_py(py, item)?)?;
            }
            list.into_any().unbind()
        }
    })
}

fn parse_single_sel(
    file: &NcFile,
    full_path: &str,
    raw_sel: Vec<(bool, u64, u64, u64)>,
    flip_axes: Vec<usize>,
) -> PyResult<(netcdf_reader::NcSliceInfo, Vec<usize>)> {
    let var = file.variable(full_path).map_err(nc_err_to_py)?;
    let (sel, _shape) = parse_selections(raw_sel, &var.shape(), full_path)?;
    Ok((sel, flip_axes))
}

#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "mirrors Python tuple request spec and planner controls"
)]
pub(crate) fn read_many_impl<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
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
    threads: Option<usize>,
    io_cap: Option<usize>,
) -> PyResult<Py<PyList>> {
    if on_error != "raise" && on_error != "collect" {
        return Err(PyValueError::new_err(format!(
            "on_error must be 'raise' or 'collect', got {on_error:?}"
        )));
    }
    let collect = on_error == "collect";
    let eff_threads = threads.or_else(netcdf_planner::current_scoped_threads);
    let max_concurrency = io_cap.map_or(BatchPolicy::default().max_concurrency, |cap| {
        BatchPolicy::default().max_concurrency.min(cap.max(1))
    });
    let policy = BatchPolicy {
        max_gap_bytes,
        max_coalesced_bytes: max_coalesced_bytes.unwrap_or_else(|| {
            usize::try_from(DEFAULT_COALESCE_MAX_SPAN_BYTES).unwrap_or(usize::MAX)
        }),
        max_memory_bytes: max_memory_bytes.unwrap_or(DEFAULT_BATCH_MAX_MEMORY_BYTES),
        max_concurrency,
        use_parallel_decode: use_parallel_decode && eff_threads != Some(1),
    };

    let mut parsed_reqs: Vec<Option<ReadRequest>> = Vec::with_capacity(requests.len());
    let mut parse_errors: Vec<Option<PyErr>> = Vec::with_capacity(requests.len());
    for (name, single_sel, flips, multi_sel) in requests {
        let full_path = qualify_var_path(group_path.unwrap_or(""), &name);
        let built = if let Some(items) = multi_sel {
            let mut out = Vec::with_capacity(items.len());
            let mut err_opt = None;
            for (raw_s, raw_f) in items {
                match parse_single_sel(file, &full_path, raw_s, raw_f) {
                    Ok(pair) => out.push(pair),
                    Err(e) => {
                        err_opt = Some(e);
                        break;
                    }
                }
            }
            match err_opt {
                Some(e) => Err(e),
                None => Ok(ReadRequest {
                    variable: full_path,
                    selection: BatchSelection::MultiSlice(out),
                }),
            }
        } else if let Some(raw_s) = single_sel {
            parse_single_sel(file, &full_path, raw_s, flips).map(|(selection, flip_axes)| {
                ReadRequest {
                    variable: full_path,
                    selection: BatchSelection::Slice {
                        selection,
                        flip_axes,
                    },
                }
            })
        } else {
            Ok(ReadRequest::full(full_path))
        };
        match built {
            Ok(req) => {
                parsed_reqs.push(Some(req));
                parse_errors.push(None);
            }
            Err(e) if collect => {
                parsed_reqs.push(None);
                parse_errors.push(Some(e));
            }
            Err(e) => return Err(e),
        }
    }

    let valid_indices: Vec<usize> = parsed_reqs
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.is_some().then_some(i))
        .collect();
    let valid_reqs: Vec<ReadRequest> = parsed_reqs.into_iter().flatten().collect();

    let file_cloned = Arc::clone(file);
    let results = if collect {
        detach_scoped(py, eff_threads, move || {
            file_cloned.read_batch_collect(&valid_reqs, policy)
        })
    } else {
        detach_scoped(py, eff_threads, move || {
            file_cloned.read_batch(&valid_reqs, policy)
        })
        .map_err(nc_err_to_py)?
        .into_iter()
        .map(Ok)
        .collect()
    };

    let mut slots: Vec<Option<Py<PyAny>>> = (0..parse_errors.len()).map(|_| None).collect();
    for (i, err_opt) in parse_errors.into_iter().enumerate() {
        if let Some(err) = err_opt {
            slots[i] = Some(err.into_value(py).into_any());
        }
    }
    for (slot_idx, res) in valid_indices.into_iter().zip(results) {
        match res {
            Ok(val) => slots[slot_idx] = Some(batch_value_to_py(py, val)?),
            Err(e) if collect => {
                slots[slot_idx] = Some(nc_err_to_py(e).into_value(py).into_any());
            }
            Err(e) => return Err(nc_err_to_py(e)),
        }
    }

    let out = PyList::empty(py);
    for item in slots.into_iter().flatten() {
        out.append(item)?;
    }
    Ok(out.unbind())
}

/// Default file-handle window size for parallel metadata-only manifest extraction.
pub(crate) const DEFAULT_MANIFEST_MAX_OPEN_FILES: usize = 64;

/// Extract metadata-only manifests for one or more files in parallel without
/// reading payload bytes. Honors `max_open_files` by processing in bounded waves.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors public Python extract_chunk_manifests keyword signature"
)]
#[pyfunction]
#[pyo3(signature = (paths, variables=None, parallel=true, max_open_files=None, num_threads=None, virtual_chunk_bytes=None, max_entries=None))]
fn extract_chunk_manifests<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    variables: Option<Vec<String>>,
    parallel: bool,
    max_open_files: Option<usize>,
    num_threads: Option<usize>,
    virtual_chunk_bytes: Option<u64>,
    max_entries: Option<usize>,
) -> PyResult<Py<PyList>> {
    if paths.is_empty() {
        return Ok(PyList::empty(py).unbind());
    }
    if let Some(t) = num_threads {
        if t == 0 {
            return Err(PyValueError::new_err("num_threads must be >= 1"));
        }
    }
    let window = max_open_files
        .unwrap_or(DEFAULT_MANIFEST_MAX_OPEN_FILES)
        .max(1);
    let vars_filter = variables.map(|vs| {
        vs.into_iter()
            .collect::<std::collections::HashSet<String>>()
    });

    let eff_threads = num_threads.or_else(netcdf_planner::current_scoped_threads);
    type FileManifestList = (String, Vec<(String, NcChunkManifest)>);
    let extracted: Vec<FileManifestList> = detach_scoped(
        py,
        eff_threads,
        move || -> netcdf_reader::Result<Vec<FileManifestList>> {
            let scan_one = |path: &String| -> netcdf_reader::Result<FileManifestList> {
                let file = NcFile::open(path)?;
                let mut list = if let Some(ref filter) = vars_filter {
                    let mut out = Vec::new();
                    for v in filter {
                        let m = file.variable_manifest_with_options(v, virtual_chunk_bytes)?;
                        let key = v.trim_start_matches('/').to_string();
                        out.push((key, m));
                    }
                    out.sort_by(|a, b| a.0.cmp(&b.0));
                    out
                } else {
                    file.all_variable_manifests_with_options(virtual_chunk_bytes)?
                };
                if let Some(limit) = max_entries {
                    for (key, m) in &list {
                        if m.chunks.len() > limit {
                            return Err(netcdf_reader::Error::InvalidData(format!(
                                "manifest for '{key}' has {} chunks, exceeding limit {limit}",
                                m.chunks.len()
                            )));
                        }
                    }
                }
                if list.len() > 1 {
                    list.sort_by(|a, b| a.0.cmp(&b.0));
                }
                Ok((path.clone(), list))
            };

            let mut all_out = Vec::with_capacity(paths.len());
            for chunk in paths.chunks(window) {
                if parallel && chunk.len() > 1 {
                    let workers = eff_threads
                        .unwrap_or_else(netcdf_planner::effective_parallelism)
                        .min(chunk.len())
                        .max(1);
                    let next_idx = std::sync::atomic::AtomicUsize::new(0);
                    let results_mutex = std::sync::Mutex::new(
                        (0..chunk.len())
                            .map(|_| None::<netcdf_reader::Result<FileManifestList>>)
                            .collect::<Vec<_>>(),
                    );
                    std::thread::scope(|scope| {
                        for _ in 0..workers {
                            scope.spawn(|| loop {
                                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= chunk.len() {
                                    break;
                                }
                                let res = scan_one(&chunk[i]);
                                if let Ok(mut guard) = results_mutex.lock() {
                                    guard[i] = Some(res);
                                }
                            });
                        }
                    });
                    let finalized = results_mutex.into_inner().map_err(|_| {
                        netcdf_reader::Error::InvalidData("manifest worker lock poisoned".into())
                    })?;
                    for slot in finalized.into_iter().flatten() {
                        all_out.push(slot?);
                    }
                } else {
                    for p in chunk {
                        all_out.push(scan_one(p)?);
                    }
                }
            }
            Ok(all_out)
        },
    )
    .map_err(nc_err_to_py)?;

    let out = PyList::empty(py);
    for (path, manifests) in extracted {
        let per_var = PyDict::new(py);
        for (var_key, m) in &manifests {
            let key = var_key.trim_start_matches('/');
            per_var.set_item(key, manifest_to_py_dict(py, m, Some(&path))?)?;
        }
        out.append(PyTuple::new(
            py,
            [path.into_pyobject(py)?.into_any(), per_var.into_any()],
        )?)?;
    }
    Ok(out.unbind())
}

#[pyfunction]
fn shared_chunk_cache_stats<'py>(py: Python<'py>) -> PyResult<Py<PyDict>> {
    shared_cache_stats_to_py_dict(py, global_shared_chunk_cache().stats())
}

#[pyfunction]
#[pyo3(signature = (*, max_bytes=None, max_slots=None, preemption=None))]
fn configure_shared_chunk_cache<'py>(
    py: Python<'py>,
    max_bytes: Option<usize>,
    max_slots: Option<usize>,
    preemption: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let cache = global_shared_chunk_cache();
    if max_bytes.is_none() && max_slots.is_none() && preemption.is_none() {
        return shared_cache_config_to_py_dict(py, cache.config());
    }
    let cur = cache.config();
    cache
        .configure(
            max_bytes.unwrap_or(cur.max_bytes),
            max_slots.unwrap_or(cur.max_slots),
            preemption.unwrap_or(cur.preemption),
        )
        .map_err(|e| nc_err_to_py(netcdf_reader::Error::Hdf5(e)))?;
    shared_cache_config_to_py_dict(py, cache.config())
}

#[pyfunction]
#[pyo3(signature = (*, clear=false, invalidate_path=None, push_budget_bytes=None, pop_budget_token=None))]
fn shared_chunk_cache_control(
    clear: bool,
    invalidate_path: Option<&str>,
    push_budget_bytes: Option<usize>,
    pop_budget_token: Option<u64>,
) -> u64 {
    let cache = global_shared_chunk_cache();
    if clear {
        cache.clear();
        return 0;
    }
    if let Some(path) = invalidate_path {
        return cache.invalidate_path(std::path::Path::new(path)) as u64;
    }
    if let Some(max_bytes) = push_budget_bytes {
        return cache.push_budget_limit(max_bytes);
    }
    if let Some(token) = pop_budget_token {
        cache.pop_budget_limit(token);
    }
    0
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_chunk_manifests, m)?)?;
    m.add_function(wrap_pyfunction!(shared_chunk_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(configure_shared_chunk_cache, m)?)?;
    m.add_function(wrap_pyfunction!(shared_chunk_cache_control, m)?)?;
    Ok(())
}
