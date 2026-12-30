//! PyO3 helpers for pure-Rust HTTP range streaming, custom byte-range readers
//! backed by `RangeRequestStorage` + `BlockCacheStorage`, and shared coalescing.

use std::sync::Arc;
use std::time::Duration;

use crate::ffi_detach::detach_serial;

use netcdf_core::NcStorageMode;
use netcdf_reader::netcdf_dap::signing::{
    is_object_store_uri, resolve_object_store_uri, AzureAuth, ObjectStoreConfig, S3Credentials,
};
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

pub(crate) fn is_remote_mf_url(path: &str) -> bool {
    if is_object_store_uri(path) {
        return true;
    }
    path.split_once("://")
        .is_some_and(|(s, _)| s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https"))
}

pub(crate) struct ParsedRemoteConfig {
    pub(crate) http: HttpRangeConfig,
    pub(crate) object_store: ObjectStoreConfig,
    pub(crate) has_extra_py_opts: bool,
    pub(crate) has_non_http_opts: bool,
}

pub(crate) struct RemoteMfSpec {
    pub(crate) http: HttpRangeConfig,
    pub(crate) object_store: ObjectStoreConfig,
    pub(crate) has_extra_py_opts: bool,
    pub(crate) has_non_http_opts: bool,
    pub(crate) py_remote_config: Option<Py<PyAny>>,
    pub(crate) py_storage_options: Option<Py<PyAny>>,
}

fn dict_opt_str(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<String>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)? {
            if !v.is_none() {
                return Ok(Some(v.extract::<String>()?));
            }
        }
    }
    Ok(None)
}

fn dict_opt_bool(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<bool>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)? {
            if !v.is_none() {
                return Ok(Some(v.extract::<bool>()?));
            }
        }
    }
    Ok(None)
}

fn dict_opt_pos_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
    if let Some(v) = d.get_item(key)? {
        if !v.is_none() {
            let n = v.extract::<usize>()?;
            if n == 0 {
                return Err(PyValueError::new_err(format!("{key} must be >= 1")));
            }
            return Ok(Some(n));
        }
    }
    Ok(None)
}

fn dict_opt_dur(d: &Bound<'_, PyDict>, key: &str, allow_zero: bool) -> PyResult<Option<Duration>> {
    if let Some(v) = d.get_item(key)? {
        if !v.is_none() {
            return Ok(Some(validate_duration(
                key,
                v.extract::<f64>()?,
                allow_zero,
            )?));
        }
    }
    Ok(None)
}

fn push_py_headers(d: &Bound<'_, PyDict>, out: &mut Vec<(String, String)>) -> PyResult<()> {
    if let Some(v) = d.get_item("headers")? {
        if !v.is_none() {
            let hd = v.cast::<PyDict>()?;
            for (hk, hv) in hd.iter() {
                out.push((hk.extract::<String>()?, hv.extract::<String>()?));
            }
        }
    }
    Ok(())
}

pub(crate) fn parse_http_and_object_store_config(
    remote_config: Option<&Bound<'_, PyAny>>,
    storage_options: Option<&Bound<'_, PyAny>>,
) -> PyResult<ParsedRemoteConfig> {
    let mut http_cfg = HttpRangeConfig::default();
    let mut obj_cfg = ObjectStoreConfig::default();
    let mut has_extra_py_opts = false;
    let mut has_non_http_opts = false;

    if let Some(rc_any) = remote_config.filter(|o| !o.is_none()) {
        let d = rc_any.cast::<PyDict>()?;
        if let Some(v) = dict_opt_pos_usize(d, "block_size")? {
            http_cfg.block_size = v;
        }
        if let Some(v) = dict_opt_pos_usize(d, "max_blocks")? {
            http_cfg.max_blocks = v;
        }
        if let Some(v) = dict_opt_pos_usize(d, "max_concurrency")? {
            http_cfg.coalesce.max_concurrency = v;
        }
        if let Some(v) = d.get_item("max_coalesce_gap")?.filter(|o| !o.is_none()) {
            http_cfg.coalesce.max_gap_bytes = v.extract::<u64>()?;
        }
        if let Some(v) = dict_opt_pos_usize(d, "max_coalesce_bytes")? {
            http_cfg.coalesce.max_coalesced_bytes = v;
        }
        if let Some(v) = dict_opt_dur(d, "connect_timeout", false)? {
            http_cfg.http.connect_timeout = v;
        }
        if let Some(v) = dict_opt_dur(d, "read_timeout", false)? {
            http_cfg.http.read_timeout = v;
        }
        if let Some(v) = d.get_item("max_retries")?.filter(|o| !o.is_none()) {
            http_cfg.http.retry.max_retries = v.extract::<usize>()?;
        }
        if let Some(v) = dict_opt_dur(d, "retry_base_backoff", true)? {
            http_cfg.http.retry.base_backoff = v;
        }
        if let Some(v) = dict_opt_dur(d, "retry_max_backoff", true)? {
            http_cfg.http.retry.max_backoff = v;
        }
        if http_cfg.http.retry.max_backoff < http_cfg.http.retry.base_backoff {
            return Err(PyValueError::new_err(
                "retry_max_backoff must be >= retry_base_backoff",
            ));
        }
        if let Some(v) = dict_opt_bool(d, &["follow_redirects"])? {
            http_cfg.http.follow_redirects = v;
        }
        if let Some(v) = d.get_item("max_redirects")?.filter(|o| !o.is_none()) {
            http_cfg.limits.max_redirects = v.extract::<usize>()?;
        }
        push_py_headers(d, &mut http_cfg.http.extra_headers)?;
    }

    if let Some(so_any) = storage_options {
        if !so_any.is_none() {
            let d = so_any.cast::<PyDict>()?;
            push_py_headers(d, &mut http_cfg.http.extra_headers)?;
            let mut ep = dict_opt_str(d, &["endpoint", "endpoint_url"])?;
            if let Some(ck) = d.get_item("client_kwargs")?.filter(|o| !o.is_none()) {
                if let Ok(ckd) = ck.cast::<PyDict>() {
                    if ep.is_none() {
                        ep = dict_opt_str(ckd, &["endpoint_url", "endpoint"])?;
                    }
                    for (ck_k, _) in ckd.iter() {
                        let cks = ck_k.extract::<String>()?;
                        if !matches!(cks.as_str(), "endpoint_url" | "endpoint") {
                            has_extra_py_opts = true;
                            break;
                        }
                    }
                } else {
                    has_extra_py_opts = true;
                }
            }
            if let Some(endpoint) = ep {
                obj_cfg.s3.endpoint = Some(endpoint.clone());
                obj_cfg.gcs.endpoint = endpoint.clone();
                obj_cfg.azure.endpoint = Some(endpoint);
            }
            if let Some(gep) = dict_opt_str(d, &["gcs_endpoint"])? {
                obj_cfg.gcs.endpoint = gep;
            }
            if let Some(aep) = dict_opt_str(d, &["azure_endpoint"])? {
                obj_cfg.azure.endpoint = Some(aep);
            }
            if let Some(region) = dict_opt_str(d, &["region", "region_name", "aws_region"])? {
                obj_cfg.s3.region = region;
            }
            if let Some(svc) = dict_opt_str(d, &["service"])? {
                obj_cfg.s3.service = svc;
            }
            if let Some(ps) = dict_opt_bool(d, &["path_style"])? {
                obj_cfg.s3.path_style = ps;
            } else if let Some(vh) = dict_opt_bool(d, &["virtual_hosted_style"])? {
                obj_cfg.s3.path_style = !vh;
            } else if let Some(style) = dict_opt_str(d, &["addressing_style"])? {
                obj_cfg.s3.path_style = style.eq_ignore_ascii_case("path");
            }
            if let Some(use_https) = dict_opt_bool(d, &["use_https", "use_ssl"])? {
                obj_cfg.s3.use_https = use_https;
            }
            if let Some(up) = dict_opt_bool(d, &["unsigned_payload"])? {
                obj_cfg.s3.unsigned_payload = up;
            }
            let ak = dict_opt_str(d, &["access_key_id", "key", "aws_access_key_id"])?;
            let sk = dict_opt_str(d, &["secret_access_key", "secret", "aws_secret_access_key"])?;
            let st = dict_opt_str(d, &["session_token", "aws_session_token"])?;
            match (ak, sk) {
                (Some(access_key_id), Some(secret_access_key)) => {
                    obj_cfg.s3.credentials = Some(S3Credentials {
                        access_key_id,
                        secret_access_key,
                        session_token: st,
                    });
                }
                (None, None) => {}
                _ => {
                    return Err(PyValueError::new_err(
                        "S3 credentials require both access_key_id and secret_access_key",
                    ));
                }
            }
            if let Some(bt) = dict_opt_str(d, &["bearer_token", "access_token", "token"])? {
                obj_cfg.gcs.bearer_token = Some(bt);
            }
            if let Some(acct) = dict_opt_str(d, &["account_name", "account"])? {
                obj_cfg.azure.account = Some(acct);
            }
            if let Some(api_ver) = dict_opt_str(d, &["api_version"])? {
                obj_cfg.azure.api_version = api_ver;
            }
            if let Some(sas) = dict_opt_str(d, &["sas_token"])? {
                obj_cfg.azure.auth = AzureAuth::SasToken(sas);
            } else if let Some(ak_b64) = dict_opt_str(d, &["account_key"])? {
                let acct =
                    obj_cfg.azure.account.clone().ok_or_else(|| {
                        PyValueError::new_err("account_key requires account_name")
                    })?;
                obj_cfg.azure.auth = AzureAuth::SharedKey {
                    account_name: acct,
                    account_key_b64: ak_b64,
                };
            }
            const KNOWN_KEYS: &[&str] = &[
                "headers",
                "endpoint",
                "endpoint_url",
                "client_kwargs",
                "gcs_endpoint",
                "azure_endpoint",
                "region",
                "region_name",
                "aws_region",
                "service",
                "path_style",
                "virtual_hosted_style",
                "addressing_style",
                "use_https",
                "use_ssl",
                "unsigned_payload",
                "access_key_id",
                "key",
                "aws_access_key_id",
                "secret_access_key",
                "secret",
                "aws_secret_access_key",
                "session_token",
                "aws_session_token",
                "bearer_token",
                "access_token",
                "token",
                "account_name",
                "account",
                "account_key",
                "sas_token",
                "api_version",
            ];
            for (k, _) in d.iter() {
                let ks = k.extract::<String>()?;
                if ks != "headers" {
                    has_non_http_opts = true;
                }
                if !KNOWN_KEYS.contains(&ks.as_str()) {
                    has_extra_py_opts = true;
                }
            }
        }
    }

    Ok(ParsedRemoteConfig {
        http: http_cfg,
        object_store: obj_cfg,
        has_extra_py_opts,
        has_non_http_opts,
    })
}

fn extract_py_range_bytes(bound: &Bound<'_, PyAny>) -> hdf5_error::Result<Vec<u8>> {
    if let Ok(py_bytes) = bound.cast::<PyBytes>() {
        Ok(py_bytes.as_bytes().to_vec())
    } else if let Ok(coerced) = bound.call_method0("tobytes") {
        Ok(coerced
            .cast::<PyBytes>()
            .map_err(|err| py_range_err(err.into()))?
            .as_bytes()
            .to_vec())
    } else {
        bound.extract::<Vec<u8>>().map_err(py_range_err)
    }
}

pub(crate) fn block_cache_from_py_reader(
    total_len: u64,
    reader: Py<PyAny>,
    batch_reader: Option<Py<PyAny>>,
    block_size: usize,
    max_blocks: usize,
) -> Arc<BlockCacheStorage> {
    let reader_arc = Arc::new(reader);
    let single_fn = move |offset: u64, len: usize| {
        Python::attach(|py| -> hdf5_error::Result<Vec<u8>> {
            let result = reader_arc.call1(py, (offset, len)).map_err(py_range_err)?;
            extract_py_range_bytes(result.bind(py))
        })
    };
    let range_storage: DynStorage = match batch_reader {
        Some(batch_cb) => {
            let batch_arc = Arc::new(batch_cb);
            Arc::new(RangeRequestStorage::with_batch_reader(
                total_len,
                single_fn,
                move |spans: &[(u64, usize)]| {
                    Python::attach(|py| -> hdf5_error::Result<Vec<Vec<u8>>> {
                        let py_spans =
                            PyList::new(py, spans.iter().copied()).map_err(py_range_err)?;
                        let result = batch_arc.call1(py, (py_spans,)).map_err(py_range_err)?;
                        let bound = result.bind(py);
                        let mut out = Vec::with_capacity(spans.len());
                        for item in bound.try_iter().map_err(py_range_err)? {
                            let item = item.map_err(py_range_err)?;
                            out.push(extract_py_range_bytes(&item)?);
                        }
                        Ok(out)
                    })
                },
            ))
        }
        None => Arc::new(RangeRequestStorage::new(total_len, single_fn)),
    };
    Arc::new(BlockCacheStorage::new(
        range_storage,
        block_size,
        max_blocks,
    ))
}

pub(crate) fn open_remote_ncfile(
    url: &str,
    spec: Option<&RemoteMfSpec>,
    opts: netcdf_reader::NcOpenOptions,
) -> PyResult<NcFile> {
    let default_http;
    let default_obj;
    let (http_cfg, obj_cfg, has_extra_py_opts, has_non_http_opts, py_rc, py_so) = match spec {
        Some(s) => (
            &s.http,
            &s.object_store,
            s.has_extra_py_opts,
            s.has_non_http_opts,
            s.py_remote_config.as_ref(),
            s.py_storage_options.as_ref(),
        ),
        None => {
            default_http = HttpRangeConfig::default();
            default_obj = ObjectStoreConfig::default();
            (&default_http, &default_obj, false, false, None, None)
        }
    };

    let lower_scheme = url
        .split_once("://")
        .map(|(s, _)| s.to_ascii_lowercase())
        .unwrap_or_default();

    if lower_scheme == "http" && !has_non_http_opts {
        return NcFile::open_http_with_config(url, http_cfg.clone(), opts).map_err(nc_err_to_py);
    }
    if is_object_store_uri(url) && !has_extra_py_opts {
        if let Ok(resolved) = resolve_object_store_uri(url, obj_cfg) {
            if resolved.parsed.scheme == "http" {
                return NcFile::open_object_store_with_config(
                    url,
                    http_cfg.clone(),
                    obj_cfg.clone(),
                    opts,
                )
                .map_err(nc_err_to_py);
            }
        }
    }

    // Fallback for https://, cloud HTTPS object stores, or fsspec/obstore storage_options.
    let (total_len, reader, batch_reader) = Python::attach(
        |py| -> PyResult<(u64, Py<PyAny>, Option<Py<PyAny>>)> {
            let remote_mod = py.import("netcdfrust.remote")?;
            let rc_arg = py_rc.map_or_else(|| py.None(), |o| o.clone_ref(py));
            let so_arg = py_so.map_or_else(|| py.None(), |o| o.clone_ref(py));
            let res = remote_mod
                .getattr("_open_mf_range_source")?
                .call1((url, rc_arg, so_arg))?;
            let (len, r, br) =
                if let Ok((len, r, br)) = res.extract::<(u64, Py<PyAny>, Option<Py<PyAny>>)>() {
                    (len, r, br)
                } else {
                    let (len, r) = res.extract::<(u64, Py<PyAny>)>()?;
                    (len, r, None)
                };
            if let Some(ref batch_cb) = br {
                if !batch_cb.bind(py).is_callable() {
                    return Err(PyTypeError::new_err(
                        "batch_reader must be callable: batch_reader(ranges: list[tuple[int, int]]) -> Sequence[bytes]",
                    ));
                }
            }
            Ok((len, r, br))
        },
    )?;
    let cache = block_cache_from_py_reader(
        total_len,
        reader,
        batch_reader,
        http_cfg.block_size,
        http_cfg.max_blocks,
    );
    NcFile::from_storage_with_options(cache as DynStorage, opts).map_err(nc_err_to_py)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors open_http_impl controls for custom Python range readers"
)]
pub(crate) fn from_range_reader_impl(
    py: Python<'_>,
    total_len: u64,
    reader: Py<PyAny>,
    batch_reader: Option<Py<PyAny>>,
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
    if let Some(ref batch_cb) = batch_reader {
        if !batch_cb.bind(py).is_callable() {
            return Err(PyTypeError::new_err(
                "batch_reader must be callable: batch_reader(ranges: list[tuple[int, int]]) -> Sequence[bytes]",
            ));
        }
    }
    if block_size == 0 || max_blocks == 0 {
        return Err(PyValueError::new_err(
            "block_size and max_blocks must be >= 1",
        ));
    }
    let checked_threads = validate_num_threads(num_threads)?;
    let w0 = validate_preemption(chunk_cache_preemption)?;
    let cache = block_cache_from_py_reader(total_len, reader, batch_reader, block_size, max_blocks);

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
