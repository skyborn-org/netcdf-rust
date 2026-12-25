//! Pure-Rust HTTP byte-range storage reusing `netcdf-dap`'s direct-only
//! transport, retry/backoff, redirect, auth, and cookie infrastructure.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use hdf5_reader::storage::DynStorage;
use hdf5_reader::storage_async::{
    plan_coalesced_ranges, scatter_coalesced_group, spawn_async, AsyncBlockCacheStorage,
    AsyncStorage, AsyncToSyncStorage, BoxFuture, CoalescePolicy, DynAsyncStorage,
};
use hdf5_reader::{BlockCacheStorage, Storage, StorageBuffer};
use netcdf_dap::limits::DapLimits;
use netcdf_dap::signing::{
    is_object_store_uri, resolve_object_store_uri, ObjectStoreConfig, SigningTransport,
};
use netcdf_dap::transport::{
    parse_content_length_value, parse_content_range_header, DapRequest, DapResponse, DapTransport,
    HttpClientConfig, StdHttpTransport,
};
use netcdf_dap::url::ParsedUrl;

use crate::error::{Error, Result};
use crate::{NcFile, NcOpenOptions};

/// Default block size for remote block-cached reads (1 MiB).
pub const DEFAULT_REMOTE_BLOCK_SIZE: usize = 1024 * 1024;
/// Default number of cached remote blocks (128 MiB at default block size).
pub const DEFAULT_REMOTE_MAX_BLOCKS: usize = 128;

/// Configuration for [`HttpRangeStorage`] and [`NcFile::open_http_with_config`].
#[derive(Debug, Clone)]
pub struct HttpRangeConfig {
    /// Underlying HTTP/1.1 client config (timeouts, retries, auth, headers, redirects).
    pub http: HttpClientConfig,
    /// Safety caps for headers, redirects, and single-response byte size.
    pub limits: DapLimits,
    /// Aligned block size for [`BlockCacheStorage`] / [`AsyncBlockCacheStorage`].
    pub block_size: usize,
    /// Maximum cached blocks retained in memory.
    pub max_blocks: usize,
    /// Range coalescing and bounded concurrency policy.
    pub coalesce: CoalescePolicy,
}

impl Default for HttpRangeConfig {
    fn default() -> Self {
        Self {
            http: HttpClientConfig::default(),
            limits: DapLimits::default(),
            block_size: DEFAULT_REMOTE_BLOCK_SIZE,
            max_blocks: DEFAULT_REMOTE_MAX_BLOCKS,
            coalesce: CoalescePolicy::default(),
        }
    }
}

/// Cumulative request telemetry recorded by an [`HttpRangeStorage`] instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemoteIoStats {
    pub head_requests: u64,
    pub range_requests: u64,
    pub coalesced_groups: u64,
    pub bytes_fetched: u64,
}

struct AtomicRemoteStats {
    head_requests: AtomicU64,
    range_requests: AtomicU64,
    coalesced_groups: AtomicU64,
    bytes_fetched: AtomicU64,
}

impl Default for AtomicRemoteStats {
    fn default() -> Self {
        Self {
            head_requests: AtomicU64::new(0),
            range_requests: AtomicU64::new(0),
            coalesced_groups: AtomicU64::new(0),
            bytes_fetched: AtomicU64::new(0),
        }
    }
}

impl AtomicRemoteStats {
    fn snapshot(&self) -> RemoteIoStats {
        RemoteIoStats {
            head_requests: self.head_requests.load(Ordering::Relaxed),
            range_requests: self.range_requests.load(Ordering::Relaxed),
            coalesced_groups: self.coalesced_groups.load(Ordering::Relaxed),
            bytes_fetched: self.bytes_fetched.load(Ordering::Relaxed),
        }
    }
}

struct ConcurrencyGate {
    limit: usize,
    active: Mutex<usize>,
    ready: Condvar,
}

impl ConcurrencyGate {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            active: Mutex::new(0),
            ready: Condvar::new(),
        }
    }

    fn acquire(&self) -> GatePermit<'_> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= self.limit {
            active = self.ready.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        GatePermit { gate: self }
    }
}

struct GatePermit<'a> {
    gate: &'a ConcurrencyGate,
}

impl Drop for GatePermit<'_> {
    fn drop(&mut self) {
        let mut active = self.gate.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        drop(active);
        self.gate.ready.notify_one();
    }
}

fn map_dap_err(err: netcdf_dap::Error) -> Error {
    match err {
        netcdf_dap::Error::Io(io_err) => Error::Io(io_err),
        netcdf_dap::Error::Unsupported(msg) => Error::UnsupportedFeature(msg),
        other => Error::InvalidData(other.to_string()),
    }
}

fn map_h5_err(err: hdf5_reader::error::Error) -> Error {
    Error::from(err)
}

fn redact_url(url: &str) -> &str {
    url.split(['?', '#']).next().unwrap_or(url)
}

fn check_identity_encoding(resp: &netcdf_dap::transport::DapResponse, url: &str) -> Result<()> {
    if let Some(enc) = resp.header("content-encoding") {
        let trimmed = enc.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("identity") {
            let safe_url = redact_url(url);
            return Err(Error::InvalidData(format!(
                "unsupported Content-Encoding '{trimmed}' for byte-range resource '{safe_url}'; expected 'identity'"
            )));
        }
    }
    Ok(())
}

fn validate_206_response(
    resp: &DapResponse,
    url: &str,
    offset: u64,
    len: usize,
    expected_total: Option<u64>,
) -> Result<Option<u64>> {
    check_identity_encoding(resp, url)?;
    let safe_url = redact_url(url);
    let needed = u64::try_from(len).map_err(|_| Error::UnexpectedEof {
        offset,
        needed: u64::MAX,
        available: 0,
    })?;
    let end_inclusive = offset
        .checked_add(needed)
        .and_then(|end| end.checked_sub(1))
        .ok_or_else(|| Error::InvalidData(format!("invalid byte range for '{safe_url}'")))?;
    let cr = resp.header("content-range").ok_or_else(|| {
        Error::InvalidData(format!(
            "HTTP 206 response for '{safe_url}' is missing Content-Range header for requested {offset}-{end_inclusive}"
        ))
    })?;
    let (span_opt, total_opt) = parse_content_range_header(cr).ok_or_else(|| {
        Error::InvalidData(format!(
            "HTTP 206 response for '{safe_url}' had invalid Content-Range '{cr}'"
        ))
    })?;
    let (start, end) = span_opt.ok_or_else(|| {
        Error::InvalidData(format!(
            "HTTP 206 response for '{safe_url}' had unsatisfied Content-Range '{cr}'"
        ))
    })?;
    if start != offset || end != end_inclusive {
        return Err(Error::InvalidData(format!(
            "HTTP 206 Content-Range '{cr}' did not match requested {offset}-{end_inclusive}"
        )));
    }
    if let Some(total) = total_opt {
        if let Some(exp) = expected_total {
            if total != exp {
                return Err(Error::InvalidData(format!(
                    "remote resource length changed ({exp} -> {total}) for '{safe_url}'"
                )));
            }
        } else if total <= end_inclusive {
            return Err(Error::InvalidData(format!(
                "HTTP 206 Content-Range '{cr}' total length does not cover {offset}-{end_inclusive}"
            )));
        }
    }
    if resp.body.len() != len {
        return Err(Error::UnexpectedEof {
            offset,
            needed,
            available: resp.body.len() as u64,
        });
    }
    Ok(total_opt)
}

fn probe_remote_len(
    url: &str,
    transport: &dyn DapTransport,
    config: &HttpRangeConfig,
    stats: &AtomicRemoteStats,
) -> Result<u64> {
    stats.head_requests.fetch_add(1, Ordering::Relaxed);
    let head_req =
        DapRequest::head(url, config.http.read_timeout).with_header("Accept-Encoding", "identity");
    let head_resp = transport
        .execute(&head_req, &config.limits)
        .map_err(map_dap_err)?;
    let safe_url = redact_url(url);
    if head_resp.is_success() {
        check_identity_encoding(&head_resp, url)?;
        if let Some(len) = head_resp
            .header("content-length")
            .and_then(parse_content_length_value)
        {
            return Ok(len);
        }
    } else if !matches!(head_resp.status, 405 | 501 | 400 | 403) {
        return Err(Error::InvalidData(format!(
            "HEAD '{safe_url}' failed with HTTP {} {}",
            head_resp.status, head_resp.reason
        )));
    }

    // Fallback: single-byte range GET to learn total resource length without full download.
    stats.range_requests.fetch_add(1, Ordering::Relaxed);
    let probe_req = DapRequest::get(url, config.http.read_timeout)
        .with_header("Accept-Encoding", "identity")
        .with_header("Range", "bytes=0-0");
    let resp = transport
        .execute(&probe_req, &config.limits)
        .map_err(map_dap_err)?;
    stats
        .bytes_fetched
        .fetch_add(resp.body.len() as u64, Ordering::Relaxed);
    match resp.status {
        206 => {
            let total_opt = validate_206_response(&resp, url, 0, 1, None)?;
            total_opt.ok_or_else(|| {
                Error::InvalidData(format!(
                    "HTTP 206 probe for '{safe_url}' omitted total length in Content-Range"
                ))
            })
        }
        416 => {
            if let Some(cr) = resp.header("content-range") {
                if let Some((None, Some(0))) = parse_content_range_header(cr) {
                    return Ok(0);
                }
            }
            Err(Error::InvalidData(format!(
                "range probe for '{safe_url}' returned HTTP 416 Range Not Satisfiable"
            )))
        }
        200 => {
            check_identity_encoding(&resp, url)?;
            if resp.body.len() <= 1 {
                Ok(resp.body.len() as u64)
            } else {
                Err(Error::InvalidData(format!(
                    "remote server for '{safe_url}' ignored Range: bytes=0-0 and returned HTTP 200 ({} bytes)",
                    resp.body.len()
                )))
            }
        }
        status => Err(Error::InvalidData(format!(
            "range probe for '{safe_url}' failed with HTTP {status} {}",
            resp.reason
        ))),
    }
}

/// Byte-range storage backed by any [`DapTransport`] (default: direct-only
/// [`StdHttpTransport`] supporting `http://` with zero TLS/tokio bloat).
pub struct HttpRangeStorage {
    url: String,
    len: u64,
    transport: Arc<dyn DapTransport>,
    config: HttpRangeConfig,
    stats: Arc<AtomicRemoteStats>,
    gate: Arc<ConcurrencyGate>,
}

impl HttpRangeStorage {
    /// Open an `http://`, `https://` (when [`HttpClientConfig::tls_connector`] is set),
    /// or cloud object-store URI (`s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, `abfss://`)
    /// using [`StdHttpTransport`], probing length via `HEAD` (falling back to `GET Range: bytes=0-0`).
    ///
    /// `https://` without a configured `tls_connector` returns
    /// [`Error::UnsupportedFeature`] so callers can plug in a `rustls` connector,
    /// custom [`DapTransport`], or the Python `obstore`/`fsspec`/pooled-HTTPS bridge.
    pub fn open(url: &str, config: HttpRangeConfig) -> Result<Self> {
        if is_object_store_uri(url) {
            return Self::open_object_store(url, config, ObjectStoreConfig::default());
        }
        let parsed = ParsedUrl::parse_raw_http(url).map_err(map_dap_err)?;
        if parsed.scheme == "https" && config.http.tls_connector.is_none() {
            return Err(Error::UnsupportedFeature(
                "https:// requires HttpClientConfig::tls_connector (e.g. a rustls TlsConnector), a custom DapTransport, or the Python remote bridge".to_string(),
            ));
        }
        if parsed.scheme != "http" && parsed.scheme != "https" {
            return Err(Error::UnsupportedFeature(format!(
                "pure-Rust HttpRangeStorage supports http://, https:// (with TlsConnector), and object-store URIs; scheme '{}' requires a custom DapTransport or the Python remote bridge",
                parsed.scheme
            )));
        }
        let transport: Arc<dyn DapTransport> = Arc::new(StdHttpTransport::new(config.http.clone()));
        Self::open_with_transport(url, transport, config)
    }

    /// Open an `s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, or `abfss://` object
    /// using pure-Rust request signing over [`StdHttpTransport`].
    pub fn open_object_store(
        uri: &str,
        config: HttpRangeConfig,
        store_config: ObjectStoreConfig,
    ) -> Result<Self> {
        let resolved = resolve_object_store_uri(uri, &store_config).map_err(map_dap_err)?;
        if resolved.parsed.scheme == "https" && config.http.tls_connector.is_none() {
            let safe_uri = redact_url(uri);
            return Err(Error::UnsupportedFeature(format!(
                "object-store URI '{safe_uri}' resolved to https:// which requires HttpClientConfig::tls_connector (e.g. a rustls TlsConnector)"
            )));
        }
        let http = StdHttpTransport::new(config.http.clone());
        let signed: Arc<dyn DapTransport> = Arc::new(SigningTransport::new(http, resolved.clone()));
        Self::open_with_transport(&resolved.url, signed, config)
    }

    /// Open an object-store URI over a caller-provided [`DapTransport`] (e.g. mock or custom TLS).
    pub fn open_object_store_with_transport(
        uri: &str,
        transport: Arc<dyn DapTransport>,
        config: HttpRangeConfig,
        store_config: ObjectStoreConfig,
    ) -> Result<Self> {
        let resolved = resolve_object_store_uri(uri, &store_config).map_err(map_dap_err)?;
        let signed: Arc<dyn DapTransport> =
            Arc::new(SigningTransport::new(transport, resolved.clone()));
        Self::open_with_transport(&resolved.url, signed, config)
    }

    /// Open a remote URL using a caller-provided [`DapTransport`] (e.g. TLS or mock).
    pub fn open_with_transport(
        url: &str,
        transport: Arc<dyn DapTransport>,
        config: HttpRangeConfig,
    ) -> Result<Self> {
        let _ = ParsedUrl::parse_raw_http(url).map_err(map_dap_err)?;
        let stats = Arc::new(AtomicRemoteStats::default());
        let len = probe_remote_len(url, transport.as_ref(), &config, &stats)?;
        let gate = Arc::new(ConcurrencyGate::new(config.coalesce.max_concurrency));
        Ok(Self {
            url: url.to_string(),
            len,
            transport,
            config,
            stats,
            gate,
        })
    }

    /// Construct with a pre-verified total length without issuing a `HEAD` probe.
    pub fn with_known_len(
        url: &str,
        len: u64,
        transport: Arc<dyn DapTransport>,
        config: HttpRangeConfig,
    ) -> Result<Self> {
        let _ = ParsedUrl::parse_raw_http(url).map_err(map_dap_err)?;
        let gate = Arc::new(ConcurrencyGate::new(config.coalesce.max_concurrency));
        Ok(Self {
            url: url.to_string(),
            len,
            transport,
            config,
            stats: Arc::new(AtomicRemoteStats::default()),
            gate,
        })
    }

    /// Return cumulative HTTP request statistics.
    pub fn stats(&self) -> RemoteIoStats {
        self.stats.snapshot()
    }

    /// Fetch exact bytes for `offset..offset + len` with strict `Content-Range`
    /// and short-read verification.
    pub fn fetch_exact_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let needed = u64::try_from(len).map_err(|_| Error::UnexpectedEof {
            offset,
            needed: u64::MAX,
            available: self.len.saturating_sub(offset),
        })?;
        let end_exclusive = offset.checked_add(needed).ok_or(Error::UnexpectedEof {
            offset,
            needed,
            available: self.len.saturating_sub(offset),
        })?;
        if end_exclusive > self.len {
            return Err(Error::UnexpectedEof {
                offset,
                needed,
                available: self.len.saturating_sub(offset),
            });
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let end_inclusive = end_exclusive - 1;
        let _permit = self.gate.acquire();
        self.stats.range_requests.fetch_add(1, Ordering::Relaxed);
        let req = DapRequest::get(&self.url, self.config.http.read_timeout)
            .with_header("Accept-Encoding", "identity")
            .with_header("Range", format!("bytes={offset}-{end_inclusive}"));
        let resp = self
            .transport
            .execute(&req, &self.config.limits)
            .map_err(map_dap_err)?;
        self.stats
            .bytes_fetched
            .fetch_add(resp.body.len() as u64, Ordering::Relaxed);

        let safe_url = redact_url(&self.url);
        match resp.status {
            206 => {
                let _ = validate_206_response(&resp, &self.url, offset, len, Some(self.len))?;
                Ok(resp.body)
            }
            200 => {
                check_identity_encoding(&resp, &self.url)?;
                if offset == 0 && resp.body.len() == len {
                    Ok(resp.body)
                } else {
                    Err(Error::InvalidData(format!(
                        "remote server for '{safe_url}' returned HTTP 200 ({} bytes) instead of HTTP 206 for Range {offset}-{end_inclusive}",
                        resp.body.len()
                    )))
                }
            }
            status => Err(Error::InvalidData(format!(
                "HTTP range GET {offset}-{end_inclusive} for '{safe_url}' failed with HTTP {status} {}",
                resp.reason
            ))),
        }
    }

    /// Fetch multiple byte ranges concurrently using gap/overlap coalescing and
    /// bounded worker threads (no async runtime required).
    pub fn read_ranges_concurrent(&self, ranges: &[(u64, usize)]) -> Result<Vec<StorageBuffer>> {
        let groups =
            plan_coalesced_ranges(ranges, self.len, self.config.coalesce).map_err(map_h5_err)?;
        if groups.is_empty() {
            return Ok((0..ranges.len())
                .map(|_| StorageBuffer::from_vec(Vec::new()))
                .collect());
        }
        self.stats
            .coalesced_groups
            .fetch_add(groups.len() as u64, Ordering::Relaxed);

        let group_bufs: Vec<StorageBuffer> = if groups.len() == 1 {
            let g = &groups[0];
            vec![StorageBuffer::from_vec(
                self.fetch_exact_range(g.fetch_offset, g.fetch_len)?,
            )]
        } else {
            let workers = groups
                .len()
                .min(self.config.coalesce.max_concurrency.max(1));
            let next_idx = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let out_slots: Mutex<Vec<Option<StorageBuffer>>> = Mutex::new(vec![None; groups.len()]);
            let first_err: Mutex<Option<Error>> = Mutex::new(None);
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        if failed.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some(group) = groups.get(idx) else {
                            break;
                        };
                        match self.fetch_exact_range(group.fetch_offset, group.fetch_len) {
                            Ok(bytes) => {
                                let mut slots = out_slots.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(slot) = slots.get_mut(idx) {
                                    *slot = Some(StorageBuffer::from_vec(bytes));
                                }
                            }
                            Err(err) => {
                                failed.store(true, Ordering::Release);
                                let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(err);
            }
            let slots = out_slots.into_inner().unwrap_or_else(|e| e.into_inner());
            let mut collected = Vec::with_capacity(groups.len());
            for opt in slots {
                collected.push(opt.ok_or_else(|| {
                    Error::InvalidData("concurrent range fetch omitted a group result".to_string())
                })?);
            }
            collected
        };

        let mut results: Vec<Option<StorageBuffer>> = vec![None; ranges.len()];
        for (group, buf) in groups.iter().zip(group_bufs.iter()) {
            for (req_idx, slice_buf) in scatter_coalesced_group(group, buf).map_err(map_h5_err)? {
                if let Some(slot) = results.get_mut(req_idx) {
                    *slot = Some(slice_buf);
                }
            }
        }
        Ok(results
            .into_iter()
            .map(|opt| opt.unwrap_or_else(|| StorageBuffer::from_vec(Vec::new())))
            .collect())
    }

    fn clone_handle(&self) -> Self {
        Self {
            url: self.url.clone(),
            len: self.len,
            transport: Arc::clone(&self.transport),
            config: self.config.clone(),
            stats: Arc::clone(&self.stats),
            gate: Arc::clone(&self.gate),
        }
    }
}

fn to_h5_storage_err(err: Error) -> hdf5_reader::error::Error {
    match err {
        Error::UnexpectedEof {
            offset,
            needed,
            available,
        } => hdf5_reader::error::Error::UnexpectedEof {
            offset,
            needed,
            available,
        },
        Error::Io(io_err) => hdf5_reader::error::Error::Io(io_err),
        Error::Hdf5(h5) => h5,
        other => hdf5_reader::error::Error::InvalidData(other.to_string()),
    }
}

impl Storage for HttpRangeStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn filesystem_kind(&self) -> hdf5_reader::FilesystemKind {
        hdf5_reader::FilesystemKind::Network
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.fetch_exact_range(offset, len)
            .map(StorageBuffer::from_vec)
            .map_err(to_h5_storage_err)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> hdf5_reader::error::Result<()> {
        if ops.len() <= 1 {
            for (offset, dst) in ops.iter_mut() {
                self.read_range_into(*offset, dst)?;
            }
            return Ok(());
        }
        let ranges: Vec<(u64, usize)> = ops.iter().map(|(o, b)| (*o, b.len())).collect();
        let bufs = self
            .read_ranges_concurrent(&ranges)
            .map_err(to_h5_storage_err)?;
        for ((_, dst), buf) in ops.iter_mut().zip(bufs.iter()) {
            dst.copy_from_slice(buf.as_ref());
        }
        Ok(())
    }

    fn storage_kind(&self) -> &'static str {
        "http_range"
    }
}

impl AsyncStorage for HttpRangeStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn coalesce_policy(&self) -> CoalescePolicy {
        self.config.coalesce
    }

    fn read_range<'a>(
        &'a self,
        offset: u64,
        len: usize,
    ) -> BoxFuture<'a, hdf5_reader::error::Result<StorageBuffer>> {
        let cloned = self.clone_handle();
        Box::pin(async move {
            spawn_async(move || {
                cloned
                    .fetch_exact_range(offset, len)
                    .map(StorageBuffer::from_vec)
                    .map_err(to_h5_storage_err)
            })
            .await
        })
    }

    fn read_ranges<'a>(
        &'a self,
        ranges: &'a [(u64, usize)],
    ) -> BoxFuture<'a, hdf5_reader::error::Result<Vec<StorageBuffer>>> {
        let cloned = self.clone_handle();
        let owned = ranges.to_vec();
        Box::pin(async move {
            spawn_async(move || {
                cloned
                    .read_ranges_concurrent(&owned)
                    .map_err(to_h5_storage_err)
            })
            .await
        })
    }

    fn storage_kind(&self) -> &'static str {
        "http_range"
    }
}

impl NcFile {
    /// Open an `http://` NetCDF file (CDF-1/2/5 or NetCDF-4) via range requests
    /// and a default 1 MiB × 128 [`BlockCacheStorage`].
    pub fn open_http(url: &str, options: NcOpenOptions) -> Result<Self> {
        Self::open_http_with_config(url, HttpRangeConfig::default(), options)
    }

    /// Open an `http://` NetCDF file with explicit [`HttpRangeConfig`].
    pub fn open_http_with_config(
        url: &str,
        config: HttpRangeConfig,
        options: NcOpenOptions,
    ) -> Result<Self> {
        let (file, _cache, _http) = Self::open_http_with_handles(url, config, options)?;
        Ok(file)
    }

    /// Open an `http://` NetCDF file returning handles to the underlying
    /// [`BlockCacheStorage`] and [`HttpRangeStorage`] for stats inspection.
    pub fn open_http_with_handles(
        url: &str,
        config: HttpRangeConfig,
        options: NcOpenOptions,
    ) -> Result<(Self, Arc<BlockCacheStorage>, Arc<HttpRangeStorage>)> {
        let http = Arc::new(HttpRangeStorage::open(url, config.clone())?);
        let cache = Arc::new(BlockCacheStorage::new(
            Arc::clone(&http) as DynStorage,
            config.block_size,
            config.max_blocks,
        ));
        let file = Self::from_storage_with_options(Arc::clone(&cache) as DynStorage, options)?;
        Ok((file, cache, http))
    }

    /// Open a cloud object-store URI (`s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, `abfss://`)
    /// with explicit [`HttpRangeConfig`] and [`ObjectStoreConfig`] request signing.
    pub fn open_object_store_with_config(
        uri: &str,
        config: HttpRangeConfig,
        store_config: ObjectStoreConfig,
        options: NcOpenOptions,
    ) -> Result<Self> {
        let http = Arc::new(HttpRangeStorage::open_object_store(
            uri,
            config.clone(),
            store_config,
        )?);
        let cache = Arc::new(BlockCacheStorage::new(
            Arc::clone(&http) as DynStorage,
            config.block_size,
            config.max_blocks,
        ));
        Self::from_storage_with_options(cache as DynStorage, options)
    }

    /// Asynchronously open a NetCDF file over any [`AsyncStorage`] without
    /// blocking the caller's executor thread.
    pub fn open_async(
        storage: DynAsyncStorage,
        options: NcOpenOptions,
    ) -> BoxFuture<'static, Result<Self>> {
        Box::pin(async move {
            spawn_async(move || {
                let sync_storage: DynStorage = Arc::new(AsyncToSyncStorage::new(storage));
                Self::from_storage_with_options(sync_storage, options)
            })
            .await
        })
    }

    /// Asynchronously open an `http://` NetCDF file backed by
    /// [`AsyncBlockCacheStorage`] and [`HttpRangeStorage`].
    pub fn open_http_async(
        url: String,
        config: HttpRangeConfig,
        options: NcOpenOptions,
    ) -> BoxFuture<'static, Result<Self>> {
        Box::pin(async move {
            let http = spawn_async(move || {
                HttpRangeStorage::open(&url, config.clone()).map(|s| (Arc::new(s), config))
            })
            .await?;
            let (raw, cfg) = http;
            let cache: DynAsyncStorage = Arc::new(AsyncBlockCacheStorage::new(
                raw as DynAsyncStorage,
                cfg.block_size,
                cfg.max_blocks,
            ));
            Self::open_async(cache, options).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use netcdf_dap::signing::{AzureAuth, S3Credentials};
    use netcdf_dap::tls::{TlsConnector, TlsStream};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;
    use std::time::Duration;

    struct StaticResponseTransport {
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl DapTransport for StaticResponseTransport {
        fn execute(
            &self,
            _req: &DapRequest,
            _limits: &DapLimits,
        ) -> std::result::Result<DapResponse, netcdf_dap::error::Error> {
            Ok(DapResponse {
                status: self.status,
                reason: "Partial Content".into(),
                headers: self.headers.clone(),
                body: self.body.clone(),
            })
        }
    }

    struct PassThroughTlsStream(TcpStream);

    impl Read for PassThroughTlsStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }

    impl Write for PassThroughTlsStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.write(buf)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    impl TlsStream for PassThroughTlsStream {
        fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
            self.0.set_read_timeout(timeout)
        }

        fn set_write_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
            self.0.set_write_timeout(timeout)
        }
    }

    struct LoopbackTlsConnector {
        handshakes: AtomicUsize,
        last_sni: Mutex<Option<String>>,
    }

    impl TlsConnector for LoopbackTlsConnector {
        fn connect(
            &self,
            server_name: &str,
            stream: TcpStream,
        ) -> netcdf_dap::Result<Box<dyn TlsStream>> {
            self.handshakes.fetch_add(1, Ordering::SeqCst);
            *self.last_sni.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(server_name.to_string());
            Ok(Box::new(PassThroughTlsStream(stream)))
        }
    }

    fn spawn_keep_alive_range_server(
        payload: Vec<u8>,
        delay: Duration,
    ) -> (
        u16,
        Arc<AtomicBool>,
        Arc<AtomicUsize>,
        thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _ = listener.set_nonblocking(true);
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));
        let stop_srv = Arc::clone(&stop);
        let inf_srv = Arc::clone(&in_flight);
        let max_srv = Arc::clone(&max_seen);
        let handle = thread::spawn(move || {
            let mut conns = Vec::new();
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        let data = payload.clone();
                        let inf = Arc::clone(&inf_srv);
                        let mx = Arc::clone(&max_srv);
                        conns.push(thread::spawn(move || {
                            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
                            loop {
                                let mut buf = Vec::with_capacity(512);
                                let mut tmp = [0u8; 512];
                                let ok = loop {
                                    match sock.read(&mut tmp) {
                                        Ok(0) => break false,
                                        Ok(n) => {
                                            buf.extend_from_slice(&tmp[..n]);
                                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                                break true;
                                            }
                                        }
                                        Err(_) => break false,
                                    }
                                };
                                if !ok {
                                    break;
                                }
                                let txt = String::from_utf8_lossy(&buf);
                                let first = txt.lines().next().unwrap_or("");
                                let is_head = first.starts_with("HEAD ");
                                let range_hdr = txt.lines().find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    k.eq_ignore_ascii_case("range")
                                        .then(|| v.trim().to_string())
                                });
                                if is_head {
                                    let resp = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                        data.len()
                                    );
                                    if sock.write_all(resp.as_bytes()).is_err() {
                                        break;
                                    }
                                    continue;
                                }
                                let cur = inf.fetch_add(1, Ordering::SeqCst) + 1;
                                mx.fetch_max(cur, Ordering::SeqCst);
                                if !delay.is_zero() {
                                    thread::sleep(delay);
                                }
                                let resp = if let Some(rh) = range_hdr
                                    .and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                                {
                                    let (a, b) = rh.split_once('-').unwrap_or(("0", "0"));
                                    let start = a.parse::<usize>().unwrap_or(0);
                                    let end = b
                                        .parse::<usize>()
                                        .unwrap_or(0)
                                        .min(data.len().saturating_sub(1));
                                    let body = &data[start..=end];
                                    let mut out = format!(
                                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                        data.len(),
                                        body.len()
                                    )
                                    .into_bytes();
                                    out.extend_from_slice(body);
                                    out
                                } else {
                                    let mut out = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                        data.len()
                                    )
                                    .into_bytes();
                                    out.extend_from_slice(&data);
                                    out
                                };
                                inf.fetch_sub(1, Ordering::SeqCst);
                                if sock.write_all(&resp).is_err() {
                                    break;
                                }
                            }
                        }));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
            for c in conns {
                let _ = c.join();
            }
        });
        (port, stop, max_seen, handle)
    }

    #[test]
    fn http_206_requires_matching_content_range() {
        let missing = Arc::new(StaticResponseTransport {
            status: 206,
            headers: vec![],
            body: vec![1, 2, 3, 4],
        });
        let storage = HttpRangeStorage::with_known_len(
            "http://example.invalid/a.nc",
            8,
            missing,
            HttpRangeConfig::default(),
        )
        .unwrap();
        assert!(matches!(
            storage.fetch_exact_range(0, 4),
            Err(Error::InvalidData(_))
        ));

        let unsatisfied = Arc::new(StaticResponseTransport {
            status: 206,
            headers: vec![("Content-Range".into(), "bytes */8".into())],
            body: vec![1, 2, 3, 4],
        });
        let storage = HttpRangeStorage::with_known_len(
            "http://example.invalid/a.nc",
            8,
            unsatisfied,
            HttpRangeConfig::default(),
        )
        .unwrap();
        assert!(matches!(
            storage.fetch_exact_range(0, 4),
            Err(Error::InvalidData(_))
        ));

        let wrong_span = Arc::new(StaticResponseTransport {
            status: 206,
            headers: vec![("Content-Range".into(), "bytes 1-4/8".into())],
            body: vec![1, 2, 3, 4],
        });
        let storage = HttpRangeStorage::with_known_len(
            "http://example.invalid/a.nc",
            8,
            wrong_span,
            HttpRangeConfig::default(),
        )
        .unwrap();
        assert!(matches!(
            storage.fetch_exact_range(0, 4),
            Err(Error::InvalidData(_))
        ));

        let changed_total = Arc::new(StaticResponseTransport {
            status: 206,
            headers: vec![("Content-Range".into(), "bytes 0-3/12".into())],
            body: vec![1, 2, 3, 4],
        });
        let storage = HttpRangeStorage::with_known_len(
            "http://example.invalid/a.nc",
            8,
            changed_total,
            HttpRangeConfig::default(),
        )
        .unwrap();
        assert!(matches!(
            storage.fetch_exact_range(0, 4),
            Err(Error::InvalidData(_))
        ));

        let valid = Arc::new(StaticResponseTransport {
            status: 206,
            headers: vec![("Content-Range".into(), "bytes 0-3/8".into())],
            body: vec![1, 2, 3, 4],
        });
        let storage = HttpRangeStorage::with_known_len(
            "http://example.invalid/a.nc",
            8,
            valid,
            HttpRangeConfig::default(),
        )
        .unwrap();
        assert_eq!(storage.fetch_exact_range(0, 4).unwrap(), vec![1, 2, 3, 4]);

        // Probe must reject mismatched Content-Range span on bytes=0-0.
        let bad_probe = Arc::new(StaticResponseTransport {
            status: 206,
            headers: vec![("Content-Range".into(), "bytes 2-2/8".into())],
            body: vec![42],
        });
        let cfg = HttpRangeConfig::default();
        assert!(probe_remote_len(
            "http://example.invalid/a.nc",
            bad_probe.as_ref(),
            &cfg,
            &AtomicRemoteStats::default()
        )
        .is_err());
    }

    #[test]
    fn https_tls_connector_and_concurrent_keep_alive_ranges() {
        let payload: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
        let (port, stop, max_seen, handle) =
            spawn_keep_alive_range_server(payload.clone(), Duration::from_millis(15));
        let connector = Arc::new(LoopbackTlsConnector {
            handshakes: AtomicUsize::new(0),
            last_sni: Mutex::new(None),
        });
        let mut cfg = HttpRangeConfig::default();
        cfg.http.tls_connector = Some(Arc::clone(&connector) as Arc<dyn TlsConnector>);
        cfg.coalesce = CoalescePolicy {
            max_gap_bytes: 0,
            max_coalesced_bytes: 128,
            max_concurrency: 4,
        };
        let storage =
            HttpRangeStorage::open(&format!("https://127.0.0.1:{port}/data.nc"), cfg).unwrap();
        let ranges: Vec<(u64, usize)> = (0..8).map(|i| ((i * 512) as u64, 64)).collect();
        let first = storage.read_ranges_concurrent(&ranges).unwrap();
        let second = storage.read_ranges_concurrent(&ranges).unwrap();
        for (i, buf) in first.iter().zip(second.iter()).enumerate() {
            let start = i * 512;
            assert_eq!(buf.0.as_ref(), &payload[start..start + 64]);
            assert_eq!(buf.1.as_ref(), &payload[start..start + 64]);
        }
        assert!(max_seen.load(Ordering::SeqCst) >= 2);
        assert!(connector.handshakes.load(Ordering::SeqCst) <= 4);
        assert_eq!(
            connector
                .last_sni
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_deref(),
            Some("127.0.0.1")
        );
        drop(storage);
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn object_store_signing_over_range_storage() {
        struct CaptureAuthTransport {
            auths: Mutex<Vec<String>>,
            total: u64,
        }
        impl DapTransport for CaptureAuthTransport {
            fn execute(
                &self,
                req: &DapRequest,
                _limits: &DapLimits,
            ) -> netcdf_dap::Result<DapResponse> {
                if let Some((_, v)) = req
                    .headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                {
                    self.auths
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(v.clone());
                }
                if req.method == netcdf_dap::HttpMethod::Head {
                    return Ok(DapResponse {
                        status: 200,
                        reason: "OK".into(),
                        headers: vec![("Content-Length".into(), self.total.to_string())],
                        body: vec![],
                    });
                }
                Ok(DapResponse {
                    status: 206,
                    reason: "Partial Content".into(),
                    headers: vec![("Content-Range".into(), format!("bytes 0-3/{}", self.total))],
                    body: vec![10, 20, 30, 40],
                })
            }
        }

        // S3 SigV4
        let cap_s3 = Arc::new(CaptureAuthTransport {
            auths: Mutex::new(Vec::new()),
            total: 16,
        });
        let mut s3_cfg = ObjectStoreConfig::default();
        s3_cfg.s3.endpoint = Some("http://127.0.0.1:9000".into());
        s3_cfg.s3.path_style = true;
        s3_cfg.s3.credentials = Some(S3Credentials {
            access_key_id: "AKIDEXAMPLE".into(),
            secret_access_key: "SECRETEXAMPLE".into(),
            session_token: Some("TOK".into()),
        });
        let s3_store = HttpRangeStorage::open_object_store_with_transport(
            "s3://bucket/a.nc",
            cap_s3.clone(),
            HttpRangeConfig::default(),
            s3_cfg,
        )
        .unwrap();
        assert_eq!(
            s3_store.fetch_exact_range(0, 4).unwrap(),
            vec![10, 20, 30, 40]
        );
        assert!(cap_s3
            .auths
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .all(|a| a.starts_with("AWS4-HMAC-SHA256 ")));

        // GCS Bearer
        let cap_gs = Arc::new(CaptureAuthTransport {
            auths: Mutex::new(Vec::new()),
            total: 16,
        });
        let mut gs_cfg = ObjectStoreConfig::default();
        gs_cfg.gcs.bearer_token = Some("ya29.mock".into());
        let gs_store = HttpRangeStorage::open_object_store_with_transport(
            "gs://bucket/a.nc",
            cap_gs.clone(),
            HttpRangeConfig::default(),
            gs_cfg,
        )
        .unwrap();
        assert_eq!(
            gs_store.fetch_exact_range(0, 4).unwrap(),
            vec![10, 20, 30, 40]
        );
        assert!(cap_gs
            .auths
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .all(|a| a == "Bearer ya29.mock"));

        // Azure SharedKey
        let cap_az = Arc::new(CaptureAuthTransport {
            auths: Mutex::new(Vec::new()),
            total: 16,
        });
        let mut az_cfg = ObjectStoreConfig::default();
        az_cfg.azure.auth = AzureAuth::SharedKey {
            account_name: "acct".into(),
            account_key_b64: "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=".into(),
        };
        let az_store = HttpRangeStorage::open_object_store_with_transport(
            "az://cont/a.nc",
            cap_az.clone(),
            HttpRangeConfig::default(),
            az_cfg,
        )
        .unwrap();
        assert_eq!(
            az_store.fetch_exact_range(0, 4).unwrap(),
            vec![10, 20, 30, 40]
        );
        assert!(cap_az
            .auths
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .all(|a| a.starts_with("SharedKey acct:")));
    }
}
