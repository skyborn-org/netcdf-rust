//! PyO3 helpers for pure-Rust HTTP range streaming, custom byte-range readers
//! backed by `RangeRequestStorage` + `BlockCacheStorage`, and shared coalescing.

use std::sync::Arc;
use std::time::Duration;

use crate::ffi_detach::detach_serial;

use netcdf_core::NcStorageMode;
use netcdf_reader::{
    hdf5_error, plan_coalesced_ranges, BlockCacheStats, BlockCacheStorage, CoalescePolicy,
    DynStorage, HttpRangeConfig, NcFile, RangeRequestStorage, RemoteIoStats, RetryPolicy,
    DEFAULT_COALESCE_MAX_GAP_BYTES, DEFAULT_COALESCE_MAX_SPAN_BYTES,
};
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::{
    apply_cache_preemption, apply_safety_and_resolver_options, filters::FilterRegistry,
    make_open_options, nc_err_to_py, parse_phony_dims, security::PySecurityLimits,
    validate_num_threads, validate_preemption, NcFileHandle,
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

#[derive(Clone, Copy)]
pub(crate) struct RemoteOpenSafety<'a> {
    pub(crate) max_chunk_bytes: Option<usize>,
    pub(crate) max_object_header_bytes: Option<usize>,
    pub(crate) max_metadata_cache_bytes: Option<usize>,
    pub(crate) evict_on_close: bool,
    pub(crate) allow_external_files: bool,
    pub(crate) allow_external_links: bool,
    pub(crate) external_base_dir: Option<&'a str>,
    pub(crate) phony_dims: Option<&'a str>,
    pub(crate) filter_registry: Option<&'a FilterRegistry>,
    pub(crate) security: Option<PySecurityLimits>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "shares BlockCache opening, preemption, safety caps, resolvers, and handle construction across remote entries"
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
    safety: RemoteOpenSafety<'_>,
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
    let parsed_phony = parse_phony_dims(safety.phony_dims)?;
    let base_opts = make_open_options(
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
        max_read_bytes,
        NcStorageMode::BlockCache,
    );
    let mut opts = apply_safety_and_resolver_options(
        base_opts,
        None,
        chunk_cache_preemption,
        safety.max_chunk_bytes,
        safety.max_object_header_bytes,
        safety.max_metadata_cache_bytes,
        safety.evict_on_close,
        safety.allow_external_files,
        safety.allow_external_links,
        safety.external_base_dir,
        safety.security,
    )?;
    opts.phony_dims = parsed_phony;
    if let Some(reg) = safety.filter_registry {
        opts.filter_registry = Some(reg.to_rust());
    }
    opts.archive_member = member.map(str::to_string);
    opts.max_archive_bytes = max_archive_bytes;
    let (file, cache, http) = detach_serial(py, move || opener(opts)).map_err(nc_err_to_py)?;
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
        io_config: crate::SingleFileIoConfig::default(),
        single_file_decoupled_runs: std::sync::atomic::AtomicU64::new(0),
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

fn py_range_err(err: PyErr) -> hdf5_error::Error {
    hdf5_error::Error::Io(crate::exceptions::wrap_py_err_in_io(err))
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
    max_redirects: Option<usize>,
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
    safety: RemoteOpenSafety<'_>,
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
    if let Some(limit) = max_redirects {
        cfg.limits.max_redirects = limit;
    }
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
        safety,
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
    safety: RemoteOpenSafety<'_>,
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
                let result = reader_arc.call1(py, (offset, len)).map_err(py_range_err)?;
                let bound = result.bind(py);
                let bytes: Vec<u8> = if let Ok(py_bytes) = bound.cast::<PyBytes>() {
                    py_bytes.as_bytes().to_vec()
                } else if let Ok(coerced) = bound.call_method0("tobytes") {
                    coerced
                        .cast::<PyBytes>()
                        .map_err(|err| py_range_err(err.into()))?
                        .as_bytes()
                        .to_vec()
                } else {
                    bound.extract::<Vec<u8>>().map_err(py_range_err)?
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
        safety,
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

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plan_range_coalesce, m)?)?;
    Ok(())
}
