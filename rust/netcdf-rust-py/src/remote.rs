//! PyO3 helpers for pure-Rust HTTP range streaming, custom byte-range readers
//! backed by `RangeRequestStorage` + `BlockCacheStorage`, and shared coalescing.

use std::sync::Arc;
use std::time::Duration;

use netcdf_core::{NcAttrValue, NcAttribute, NcStorageMode, NcType};
use netcdf_reader::{
    hdf5_error, plan_coalesced_ranges, BlockCacheStats, BlockCacheStorage, ByteOrder,
    CoalescePolicy, DynStorage, HttpRangeConfig, ManifestLayout, NcFile, RangeRequestStorage,
    RemoteIoStats, RetryPolicy, ZarrCodec, DEFAULT_COALESCE_MAX_GAP_BYTES,
    DEFAULT_COALESCE_MAX_SPAN_BYTES,
};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::{
    apply_cache_preemption, make_open_options, nc_err_to_py, validate_num_threads,
    validate_preemption, NcFileHandle,
};

fn validate_duration(name: &str, seconds: f64, allow_zero: bool) -> PyResult<Duration> {
    let invalid = !seconds.is_finite()
        || if allow_zero {
            seconds < 0.0
        } else {
            seconds <= 0.0
        };
    if invalid {
        let qual = if allow_zero {
            "non-negative"
        } else {
            "positive"
        };
        return Err(PyValueError::new_err(format!(
            "{name} must be a finite {qual} number of seconds, got {seconds}"
        )));
    }
    Ok(Duration::from_secs_f64(seconds))
}

#[expect(
    clippy::too_many_arguments,
    reason = "shares BlockCache opening, preemption, and handle construction across remote entries"
)]
fn finalize_range_handle<F>(
    py: Python<'_>,
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    lossy_metadata: bool,
    max_read_bytes: Option<usize>,
    num_threads: Option<usize>,
    chunk_cache_preemption: Option<f64>,
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
    opener: F,
) -> PyResult<NcFileHandle>
where
    F: FnOnce(
            netcdf_reader::NcOpenOptions,
        ) -> netcdf_reader::Result<(
            NcFile,
            Arc<BlockCacheStorage>,
            Option<Arc<netcdf_reader::HttpRangeStorage>>,
        )> + Send,
{
    let mut opts = make_open_options(
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
        max_read_bytes,
        NcStorageMode::BlockCache,
    );
    opts.archive_member = member.map(str::to_string);
    opts.max_archive_bytes = max_archive_bytes;
    let (file, cache, http) = py.detach(move || opener(opts)).map_err(nc_err_to_py)?;
    apply_cache_preemption(
        &file,
        chunk_cache_bytes,
        chunk_cache_slots,
        chunk_cache_preemption,
    )?;
    Ok(NcFileHandle {
        file: Arc::new(file),
        num_threads,
        max_read_bytes,
        storage_mode: NcStorageMode::BlockCache,
        block_cache: Some(cache),
        remote_http: http,
    })
}

pub(crate) fn cache_stats_to_dict<'py>(
    py: Python<'py>,
    stats: BlockCacheStats,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("hits", stats.hits)?;
    d.set_item("misses", stats.misses)?;
    d.set_item("inserts", stats.inserts)?;
    d.set_item("evictions", stats.evictions)?;
    d.set_item("current_bytes", stats.current_bytes)?;
    d.set_item("entries", stats.entries)?;
    d.set_item("block_size", stats.block_size)?;
    d.set_item("max_blocks", stats.max_blocks)?;
    Ok(d.unbind())
}

pub(crate) fn remote_stats_to_dict<'py>(
    py: Python<'py>,
    stats: RemoteIoStats,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("head_requests", stats.head_requests)?;
    d.set_item("range_requests", stats.range_requests)?;
    d.set_item("coalesced_groups", stats.coalesced_groups)?;
    d.set_item("bytes_fetched", stats.bytes_fetched)?;
    Ok(d.unbind())
}

fn py_range_err(message: String) -> hdf5_error::Error {
    hdf5_error::Error::Io(std::io::Error::other(message))
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards HTTP transport, retry, coalescing, block cache, and NetCDF open controls"
)]
pub(crate) fn open_http_impl(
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
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
) -> PyResult<NcFileHandle> {
    let checked_threads = validate_num_threads(num_threads)?;
    let w0 = validate_preemption(chunk_cache_preemption)?;
    let connect_timeout = validate_duration("connect_timeout_s", connect_timeout_s, false)?;
    let read_timeout = validate_duration("read_timeout_s", read_timeout_s, false)?;
    let retry_base_backoff = validate_duration("retry_base_backoff_s", retry_base_backoff_s, true)?;
    let retry_max_backoff = validate_duration("retry_max_backoff_s", retry_max_backoff_s, true)?;
    if retry_max_backoff < retry_base_backoff {
        return Err(PyValueError::new_err(format!(
            "retry_max_backoff_s ({retry_max_backoff_s}) must be >= retry_base_backoff_s ({retry_base_backoff_s})"
        )));
    }
    if block_size == 0 || max_blocks == 0 || max_concurrency == 0 {
        return Err(PyValueError::new_err(
            "block_size, max_blocks, and max_concurrency must be >= 1",
        ));
    }

    let mut cfg = HttpRangeConfig::default();
    cfg.http.connect_timeout = connect_timeout;
    cfg.http.read_timeout = read_timeout;
    cfg.http.retry = RetryPolicy {
        max_retries,
        base_backoff: retry_base_backoff,
        max_backoff: retry_max_backoff,
    };
    cfg.http.follow_redirects = follow_redirects;
    if let Some(hdrs) = headers {
        cfg.http.extra_headers = hdrs;
    }
    cfg.block_size = block_size;
    cfg.max_blocks = max_blocks;
    cfg.coalesce = CoalescePolicy {
        max_gap_bytes: max_coalesce_gap,
        max_coalesced_bytes: max_coalesce_bytes.unwrap_or_else(|| {
            usize::try_from(DEFAULT_COALESCE_MAX_SPAN_BYTES).unwrap_or(usize::MAX)
        }),
        max_concurrency,
    };

    let url_owned = url.to_string();
    finalize_range_handle(
        py,
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
        max_read_bytes,
        checked_threads,
        w0,
        member,
        max_archive_bytes,
        move |opts| {
            let (file, cache, http) = NcFile::open_http_with_handles(&url_owned, cfg, opts)?;
            Ok((file, cache, Some(http)))
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors open_http_impl controls for custom Python range readers"
)]
pub(crate) fn from_range_reader_impl(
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
) -> PyResult<NcFileHandle> {
    if !reader.bind(py).is_callable() {
        return Err(PyTypeError::new_err(
            "reader must be callable: reader(offset: int, length: int) -> bytes",
        ));
    }
    if block_size == 0 || max_blocks == 0 {
        return Err(PyValueError::new_err(
            "block_size and max_blocks must be >= 1",
        ));
    }
    let checked_threads = validate_num_threads(num_threads)?;
    let w0 = validate_preemption(chunk_cache_preemption)?;
    let reader_arc = Arc::new(reader);

    let range_storage: DynStorage = Arc::new(RangeRequestStorage::new(
        total_len,
        move |offset: u64, len: usize| {
            Python::attach(|py| -> hdf5_error::Result<Vec<u8>> {
                let result = reader_arc
                    .call1(py, (offset, len))
                    .map_err(|err| py_range_err(err.to_string()))?;
                let bound = result.bind(py);
                let bytes: Vec<u8> = if let Ok(py_bytes) = bound.cast::<PyBytes>() {
                    py_bytes.as_bytes().to_vec()
                } else if let Ok(coerced) = bound.call_method0("tobytes") {
                    coerced
                        .cast::<PyBytes>()
                        .map_err(|err| py_range_err(err.to_string()))?
                        .as_bytes()
                        .to_vec()
                } else {
                    bound
                        .extract::<Vec<u8>>()
                        .map_err(|err| py_range_err(err.to_string()))?
                };
                Ok(bytes)
            })
        },
    ));
    let cache = Arc::new(BlockCacheStorage::new(
        range_storage,
        block_size,
        max_blocks,
    ));

    let cache_dyn: DynStorage = Arc::clone(&cache) as DynStorage;
    finalize_range_handle(
        py,
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
        max_read_bytes,
        checked_threads,
        w0,
        member,
        max_archive_bytes,
        move |opts| {
            let file = NcFile::from_storage_with_options(cache_dyn, opts)?;
            Ok((file, cache, None))
        },
    )
}

/// Reuse the Rust range coalescing planner for Python `obstore`/`fsspec` adapters.
///
/// Returns a list of `(fetch_offset, fetch_length, [(req_idx, rel_offset, len), ...])`.
#[pyfunction]
#[pyo3(signature = (
    ranges,
    total_len,
    max_gap_bytes=DEFAULT_COALESCE_MAX_GAP_BYTES,
    max_coalesced_bytes=None,
    max_concurrency=8,
))]
fn plan_range_coalesce<'py>(
    py: Python<'py>,
    ranges: Vec<(u64, usize)>,
    total_len: u64,
    max_gap_bytes: u64,
    max_coalesced_bytes: Option<usize>,
    max_concurrency: usize,
) -> PyResult<Py<PyList>> {
    let policy = CoalescePolicy {
        max_gap_bytes,
        max_coalesced_bytes: max_coalesced_bytes.unwrap_or_else(|| {
            usize::try_from(DEFAULT_COALESCE_MAX_SPAN_BYTES).unwrap_or(usize::MAX)
        }),
        max_concurrency: max_concurrency.max(1),
    };
    let groups = plan_coalesced_ranges(&ranges, total_len, policy)
        .map_err(|e| PyOSError::new_err(e.to_string()))?;
    let out = PyList::empty(py);
    for g in groups {
        let slices = PyList::empty(py);
        for s in g.slices {
            slices.append((s.request_index, s.rel_offset, s.len).into_pyobject(py)?)?;
        }
        out.append((g.fetch_offset, g.fetch_len, slices).into_pyobject(py)?)?;
    }
    Ok(out.unbind())
}

fn nc_dtype_to_zarr(dtype: &NcType, byte_order: Option<ByteOrder>) -> PyResult<String> {
    let prefix = match byte_order {
        Some(ByteOrder::BigEndian) => '>',
        _ => '<',
    };
    let s = match dtype {
        NcType::Byte => "<i1".to_string(),
        NcType::UByte => "<u1".to_string(),
        NcType::Char => "|S1".to_string(),
        NcType::Short => format!("{prefix}i2"),
        NcType::UShort => format!("{prefix}u2"),
        NcType::Int => format!("{prefix}i4"),
        NcType::UInt => format!("{prefix}u4"),
        NcType::Int64 => format!("{prefix}i8"),
        NcType::UInt64 => format!("{prefix}u8"),
        NcType::Float => format!("{prefix}f4"),
        NcType::Double => format!("{prefix}f8"),
        NcType::Opaque { size, .. } => format!("|V{size}"),
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported datatype {other:?} for Kerchunk virtual reference export"
            )));
        }
    };
    Ok(s)
}

fn decode_zarr_fill_value<'py>(
    py: Python<'py>,
    dtype: &NcType,
    raw: Option<&[u8]>,
    byte_order: Option<ByteOrder>,
) -> PyResult<Py<PyAny>> {
    let Some(bytes) = raw else {
        return Ok(py.None());
    };
    let is_be = matches!(byte_order, Some(ByteOrder::BigEndian));
    macro_rules! int_fill {
        ($ty:ty, $n:expr) => {{
            if bytes.len() != $n {
                return Ok(py.None());
            }
            let mut arr = [0u8; $n];
            arr.copy_from_slice(bytes);
            let v = if is_be {
                <$ty>::from_be_bytes(arr)
            } else {
                <$ty>::from_le_bytes(arr)
            };
            Ok(v.into_pyobject(py)?.into_any().unbind())
        }};
    }
    macro_rules! float_fill {
        ($ty:ty, $n:expr) => {{
            if bytes.len() != $n {
                return Ok(py.None());
            }
            let mut arr = [0u8; $n];
            arr.copy_from_slice(bytes);
            let v = if is_be {
                <$ty>::from_be_bytes(arr)
            } else {
                <$ty>::from_le_bytes(arr)
            };
            if v.is_nan() {
                Ok("NaN".into_pyobject(py)?.into_any().unbind())
            } else if v.is_infinite() {
                let s = if v.is_sign_positive() {
                    "Infinity"
                } else {
                    "-Infinity"
                };
                Ok(s.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(f64::from(v).into_pyobject(py)?.into_any().unbind())
            }
        }};
    }
    match dtype {
        NcType::Byte => int_fill!(i8, 1),
        NcType::UByte => int_fill!(u8, 1),
        NcType::Short => int_fill!(i16, 2),
        NcType::UShort => int_fill!(u16, 2),
        NcType::Int => int_fill!(i32, 4),
        NcType::UInt => int_fill!(u32, 4),
        NcType::Int64 => int_fill!(i64, 8),
        NcType::UInt64 => int_fill!(u64, 8),
        NcType::Float => float_fill!(f32, 4),
        NcType::Double => float_fill!(f64, 8),
        _ => Ok(py.None()),
    }
}

fn zarr_codec_to_py<'py>(py: Python<'py>, codec: &ZarrCodec) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", codec.id())?;
    match codec {
        ZarrCodec::Zlib { level } => d.set_item("level", *level)?,
        ZarrCodec::Shuffle { elementsize } => d.set_item("elementsize", *elementsize)?,
        ZarrCodec::Fletcher32 => {}
        ZarrCodec::Lz4 { acceleration } => d.set_item("acceleration", *acceleration)?,
    }
    Ok(d.unbind())
}

fn attrs_list_to_json_dict<'py>(
    py: Python<'py>,
    attrs: &[NcAttribute],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for a in attrs {
        match &a.value {
            NcAttrValue::Chars(s) => d.set_item(&a.name, s)?,
            NcAttrValue::Strings(v) if v.len() == 1 => d.set_item(&a.name, &v[0])?,
            NcAttrValue::Strings(v) => d.set_item(&a.name, v)?,
            NcAttrValue::Bytes(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::Bytes(v) => d.set_item(&a.name, v)?,
            NcAttrValue::UBytes(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::UBytes(v) => d.set_item(&a.name, v)?,
            NcAttrValue::Shorts(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::Shorts(v) => d.set_item(&a.name, v)?,
            NcAttrValue::UShorts(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::UShorts(v) => d.set_item(&a.name, v)?,
            NcAttrValue::Ints(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::Ints(v) => d.set_item(&a.name, v)?,
            NcAttrValue::UInts(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::UInts(v) => d.set_item(&a.name, v)?,
            NcAttrValue::Int64s(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::Int64s(v) => d.set_item(&a.name, v)?,
            NcAttrValue::UInt64s(v) if v.len() == 1 => d.set_item(&a.name, v[0])?,
            NcAttrValue::UInt64s(v) => d.set_item(&a.name, v)?,
            NcAttrValue::Floats(v) if v.len() == 1 => {
                if v[0].is_finite() {
                    d.set_item(&a.name, f64::from(v[0]))?;
                }
            }
            NcAttrValue::Floats(v) => {
                let vals: Vec<f64> = v
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite())
                    .map(f64::from)
                    .collect();
                d.set_item(&a.name, vals)?;
            }
            NcAttrValue::Doubles(v) if v.len() == 1 => {
                if v[0].is_finite() {
                    d.set_item(&a.name, v[0])?;
                }
            }
            NcAttrValue::Doubles(v) => {
                let vals: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
                d.set_item(&a.name, vals)?;
            }
            NcAttrValue::UserDefined { .. } => {}
        }
    }
    Ok(d)
}

enum VirtualRefTarget {
    ByteSpan { offset: u64, length: u64 },
    Inline(Vec<u8>),
}

struct VirtualVarSpec {
    name: String,
    dim_names: Vec<String>,
    shape: Vec<u64>,
    chunks: Vec<u64>,
    dtype: NcType,
    byte_order: Option<ByteOrder>,
    fill_value: Option<Vec<u8>>,
    filters: Vec<ZarrCodec>,
    compressor: Option<ZarrCodec>,
    attrs: Vec<NcAttribute>,
    chunks_refs: Vec<(String, VirtualRefTarget)>,
}

#[pyfunction]
#[pyo3(signature = (path, *, url=None))]
fn export_virtual_references<'py>(
    py: Python<'py>,
    path: &str,
    url: Option<&str>,
) -> PyResult<Py<PyDict>> {
    let path_owned = path.to_string();
    let ref_url = url.unwrap_or(path).to_string();
    let (global_attrs, var_specs) = py
        .detach(move || -> netcdf_reader::Result<(Vec<NcAttribute>, Vec<VirtualVarSpec>)> {
            let file = NcFile::open(&path_owned)?;
            let g_attrs = file.global_attributes()?.to_vec();
            let manifests = file.chunk_manifests()?;
            let mut specs = Vec::new();
            if !manifests.is_empty() {
                for (name, manifest) in manifests {
                    let trimmed = name.trim_start_matches('/').to_string();
                    let var = file.variable(&trimmed).ok();
                    let dtype = var.map(|v| v.dtype.clone()).unwrap_or(NcType::Byte);
                    let dim_names: Vec<String> = var
                        .map(|v| v.dimensions.iter().map(|d| d.name.clone()).collect())
                        .unwrap_or_default();
                    let shape = var
                        .map(|v| v.shape())
                        .unwrap_or_else(|| manifest.dataset_shape.clone());
                    let chunks = if manifest.chunk_shape.is_empty() {
                        shape.clone()
                    } else {
                        manifest.chunk_shape.clone()
                    };
                    let v_attrs = var.map(|v| v.attributes.clone()).unwrap_or_default();
                    let mapping = manifest.zarr_codecs()?;
                    let mut chunks_refs = Vec::new();
                    if manifest.layout == ManifestLayout::Compact {
                        if let Some(inline) = manifest.inline_data {
                            let key = if shape.is_empty() {
                                "0".to_string()
                            } else {
                                vec!["0"; shape.len()].join(".")
                            };
                            chunks_refs.push((key, VirtualRefTarget::Inline(inline)));
                        }
                    } else {
                        for chunk in &manifest.chunks {
                            let key = if chunk.chunk_coords.is_empty() {
                                "0".to_string()
                            } else {
                                chunk
                                    .chunk_coords
                                    .iter()
                                    .map(ToString::to_string)
                                    .collect::<Vec<_>>()
                                    .join(".")
                            };
                            chunks_refs.push((
                                key,
                                VirtualRefTarget::ByteSpan {
                                    offset: chunk.offset,
                                    length: chunk.length,
                                },
                            ));
                        }
                    }
                    specs.push(VirtualVarSpec {
                        name: trimmed,
                        dim_names,
                        shape,
                        chunks,
                        dtype,
                        byte_order: manifest.byte_order,
                        fill_value: manifest.fill_value,
                        filters: mapping.filters,
                        compressor: mapping.compressor,
                        attrs: v_attrs,
                        chunks_refs,
                    });
                }
            } else {
                let vars = file.variables()?;
                let rec_var_count = vars.iter().filter(|v| v.is_record_var).count();
                for var in vars {
                    let shape = var.shape();
                    let dim_names: Vec<String> =
                        var.dimensions.iter().map(|d| d.name.clone()).collect();
                    let (chunks, chunks_refs) = if var.is_record_var {
                        if rec_var_count > 1 {
                            return Err(netcdf_reader::Error::UnsupportedFeature(format!(
                                "classic variable '{}' is interleaved with {rec_var_count} record variables",
                                var.name
                            )));
                        }
                        let mut cshape = shape.clone();
                        let nrecs = cshape.first().copied().unwrap_or(0);
                        if let Some(first) = cshape.first_mut() {
                            *first = 1;
                        }
                        let mut crefs = Vec::new();
                        let trailing_zeros = vec!["0"; shape.len().saturating_sub(1)];
                        for r in 0..nrecs {
                            let mut parts = Vec::with_capacity(shape.len());
                            parts.push(r.to_string());
                            parts.extend(trailing_zeros.iter().copied().map(ToString::to_string));
                            let off = var
                                .data_offset
                                .saturating_add(r.saturating_mul(var.record_size));
                            crefs.push((
                                parts.join("."),
                                VirtualRefTarget::ByteSpan {
                                    offset: off,
                                    length: var.record_size,
                                },
                            ));
                        }
                        (cshape, crefs)
                    } else {
                        let key = if shape.is_empty() {
                            "0".to_string()
                        } else {
                            vec!["0"; shape.len()].join(".")
                        };
                        let refs = if var._data_size > 0 {
                            vec![(
                                key,
                                VirtualRefTarget::ByteSpan {
                                    offset: var.data_offset,
                                    length: var._data_size,
                                },
                            )]
                        } else {
                            Vec::new()
                        };
                        (shape.clone(), refs)
                    };
                    specs.push(VirtualVarSpec {
                        name: var.name.clone(),
                        dim_names,
                        shape,
                        chunks,
                        dtype: var.dtype.clone(),
                        byte_order: Some(ByteOrder::BigEndian),
                        fill_value: None,
                        filters: Vec::new(),
                        compressor: None,
                        attrs: var.attributes.clone(),
                        chunks_refs,
                    });
                }
            }
            Ok((g_attrs, specs))
        })
        .map_err(nc_err_to_py)?;

    let root = PyDict::new(py);
    root.set_item("version", 1)?;
    let refs = PyDict::new(py);
    refs.set_item(".zgroup", r#"{"zarr_format":2}"#)?;
    let json_mod = py.import("json")?;
    let base64_mod = py.import("base64")?;
    let gattrs_obj = attrs_list_to_json_dict(py, &global_attrs)?;
    let gattrs_json: String = json_mod.call_method1("dumps", (gattrs_obj,))?.extract()?;
    refs.set_item(".zattrs", gattrs_json)?;

    for spec in var_specs {
        let zarray = PyDict::new(py);
        zarray.set_item("zarr_format", 2)?;
        zarray.set_item("shape", &spec.shape)?;
        zarray.set_item("chunks", &spec.chunks)?;
        zarray.set_item("order", "C")?;
        zarray.set_item("dtype", nc_dtype_to_zarr(&spec.dtype, spec.byte_order)?)?;
        match &spec.compressor {
            Some(c) => zarray.set_item("compressor", zarr_codec_to_py(py, c)?)?,
            None => zarray.set_item("compressor", py.None())?,
        }
        if spec.filters.is_empty() {
            zarray.set_item("filters", py.None())?;
        } else {
            let flist = PyList::empty(py);
            for f in &spec.filters {
                flist.append(zarr_codec_to_py(py, f)?)?;
            }
            zarray.set_item("filters", flist)?;
        }
        zarray.set_item(
            "fill_value",
            decode_zarr_fill_value(py, &spec.dtype, spec.fill_value.as_deref(), spec.byte_order)?,
        )?;
        let zarray_json: String = json_mod.call_method1("dumps", (zarray,))?.extract()?;
        refs.set_item(format!("{}/.zarray", spec.name), zarray_json)?;

        let zattrs = attrs_list_to_json_dict(py, &spec.attrs)?;
        zattrs.set_item("_ARRAY_DIMENSIONS", &spec.dim_names)?;
        let zattrs_json: String = json_mod.call_method1("dumps", (zattrs,))?.extract()?;
        refs.set_item(format!("{}/.zattrs", spec.name), zattrs_json)?;

        for (ckey, target) in spec.chunks_refs {
            let full_key = format!("{}/{ckey}", spec.name);
            match target {
                VirtualRefTarget::ByteSpan { offset, length } => {
                    let entry = PyList::new(
                        py,
                        [
                            ref_url.clone().into_pyobject(py)?.into_any(),
                            offset.into_pyobject(py)?.into_any(),
                            length.into_pyobject(py)?.into_any(),
                        ],
                    )?;
                    refs.set_item(full_key, entry)?;
                }
                VirtualRefTarget::Inline(raw) => {
                    let encoded: String = base64_mod
                        .call_method1("b64encode", (PyBytes::new(py, &raw),))?
                        .call_method0("decode")?
                        .extract()?;
                    refs.set_item(full_key, format!("base64:{encoded}"))?;
                }
            }
        }
    }
    root.set_item("refs", refs)?;
    Ok(root.unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan_range_coalesce, m)?)?;
    m.add_function(wrap_pyfunction!(export_virtual_references, m)?)?;
    Ok(())
}
