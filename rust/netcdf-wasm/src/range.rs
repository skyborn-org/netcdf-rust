//! Synchronous, asynchronous, and sparse-replay HTTP Range storage adapters.

use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use hdf5_reader::error::{Error as H5Error, Result as H5Result};
use hdf5_reader::{Storage, StorageBuffer};
use serde::{Deserialize, Serialize};

use crate::config::WasmRangeConfig;
use crate::error::{Result, WasmError};

/// Boxed future returned by [`AsyncByteRangeReader`].
pub type BoxRangeFuture<'a> = Pin<Box<dyn Future<Output = Result<Vec<u8>>> + 'a>>;

/// Synchronous byte-range transport trait (for tests, Web Workers, or custom host bridges).
pub trait ByteRangeReader: Send + Sync {
    /// Total byte length of the remote resource.
    fn total_len(&self) -> u64;

    /// Fetch the exact byte span `offset..offset + len`.
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>>;
}

/// Asynchronous byte-range transport trait (for browser `fetch` / async runtimes).
pub trait AsyncByteRangeReader: Send + Sync {
    /// Total byte length of the remote resource.
    fn total_len(&self) -> u64;

    /// Asynchronously fetch the exact byte span `offset..offset + len`.
    fn read_range<'a>(&'a self, offset: u64, len: usize) -> BoxRangeFuture<'a>;
}

/// Cumulative HTTP Range request and budget telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeBudgetStats {
    /// Number of HTTP Range requests issued.
    pub range_requests: u64,
    /// Total bytes fetched over HTTP Range requests.
    pub bytes_fetched: u64,
    /// Bytes fetched via speculative prefetch.
    pub prefetched_bytes: u64,
    /// In-memory cache hits served without issuing a Range request.
    pub cache_hits: u64,
    /// In-memory cache misses that triggered a Range request.
    pub cache_misses: u64,
    /// Largest single HTTP Range request issued or recorded.
    pub max_single_range_bytes: usize,
    /// Remaining byte allowance under `max_total_fetch_bytes`.
    pub remaining_fetch_budget_bytes: u64,
}

/// In-memory [`ByteRangeReader`] slicing an owned byte buffer (for local/mock testing).
#[derive(Debug, Clone)]
pub struct InMemoryByteRangeReader {
    data: Arc<[u8]>,
}

impl InMemoryByteRangeReader {
    /// Wrap an owned byte vector as a range-addressable source.
    pub fn new(data: Vec<u8>) -> Self {
        Self {
            data: Arc::from(data),
        }
    }
}

impl ByteRangeReader for InMemoryByteRangeReader {
    fn total_len(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(u64::MAX)
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let start = usize::try_from(offset).map_err(|_| {
            WasmError::InvalidRangeResponse(format!("offset {offset} exceeds addressable range"))
        })?;
        let end = start.checked_add(len).ok_or_else(|| {
            WasmError::InvalidRangeResponse(format!("range {offset}+{len} overflows"))
        })?;
        let slice = self.data.get(start..end).ok_or_else(|| {
            WasmError::InvalidRangeResponse(format!(
                "requested {offset}..{end} exceeds length {}",
                self.data.len()
            ))
        })?;
        Ok(slice.to_vec())
    }
}

#[derive(Default)]
struct BudgetCounters {
    range_requests: AtomicU64,
    bytes_fetched: AtomicU64,
    prefetched_bytes: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    max_single_range_bytes: AtomicU64,
}

impl BudgetCounters {
    fn reserve_fetch(&self, len: usize, max_total_fetch_bytes: u64) -> Result<()> {
        let add = u64::try_from(len).unwrap_or(u64::MAX);
        let mut current = self.bytes_fetched.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(add)
                .ok_or(WasmError::FetchBudgetExceeded {
                    requested: add,
                    fetched: current,
                    max_total_fetch_bytes,
                })?;
            if next > max_total_fetch_bytes {
                return Err(WasmError::FetchBudgetExceeded {
                    requested: add,
                    fetched: current,
                    max_total_fetch_bytes,
                });
            }
            match self.bytes_fetched.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        self.range_requests.fetch_add(1, Ordering::Relaxed);
        self.max_single_range_bytes
            .fetch_max(add, Ordering::Relaxed);
        Ok(())
    }

    fn snapshot(&self, max_total_fetch_bytes: u64) -> RangeBudgetStats {
        let bytes_fetched = self.bytes_fetched.load(Ordering::Acquire);
        RangeBudgetStats {
            range_requests: self.range_requests.load(Ordering::Relaxed),
            bytes_fetched,
            prefetched_bytes: self.prefetched_bytes.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            max_single_range_bytes: usize::try_from(
                self.max_single_range_bytes.load(Ordering::Relaxed),
            )
            .unwrap_or(usize::MAX),
            remaining_fetch_budget_bytes: max_total_fetch_bytes.saturating_sub(bytes_fetched),
        }
    }
}

fn map_wasm_err_to_h5(err: WasmError, last_error: &Mutex<Option<WasmError>>) -> H5Error {
    let msg = err.to_string();
    let is_resource = matches!(
        err,
        WasmError::RangeTooLarge { .. }
            | WasmError::FetchBudgetExceeded { .. }
            | WasmError::SecurityLimit(_)
    );
    if let Ok(mut guard) = last_error.lock() {
        if guard.is_none() {
            *guard = Some(err);
        }
    }
    if is_resource {
        H5Error::ResourceLimit(msg)
    } else {
        H5Error::InvalidData(msg)
    }
}

fn check_bounds(total_len: u64, offset: u64, len: usize) -> H5Result<u64> {
    let needed = u64::try_from(len).map_err(|_| H5Error::OffsetOutOfBounds(offset))?;
    let end = offset
        .checked_add(needed)
        .ok_or(H5Error::OffsetOutOfBounds(offset))?;
    if end > total_len {
        return Err(H5Error::UnexpectedEof {
            offset,
            needed,
            available: total_len.saturating_sub(offset),
        });
    }
    Ok(end)
}

/// Budget-enforcing synchronous [`Storage`] adapter over a [`ByteRangeReader`].
pub struct BudgetedRangeStorage {
    reader: Arc<dyn ByteRangeReader>,
    total_len: u64,
    config: WasmRangeConfig,
    counters: BudgetCounters,
    last_error: Mutex<Option<WasmError>>,
}

impl BudgetedRangeStorage {
    /// Construct a budgeted storage adapter from a [`ByteRangeReader`] and validated config.
    pub fn new(reader: Arc<dyn ByteRangeReader>, config: WasmRangeConfig) -> Result<Self> {
        config.validate()?;
        let total_len = reader.total_len();
        Ok(Self {
            reader,
            total_len,
            config,
            counters: BudgetCounters::default(),
            last_error: Mutex::new(None),
        })
    }

    /// Fetch a single wire range strictly bounded by `max_range_bytes` and `max_total_fetch_bytes`.
    pub fn fetch_single_range_checked(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        if len > self.config.max_range_bytes {
            return Err(WasmError::RangeTooLarge {
                requested: len,
                max_range_bytes: self.config.max_range_bytes,
            });
        }
        let needed = u64::try_from(len).unwrap_or(u64::MAX);
        let end = offset.checked_add(needed).ok_or_else(|| {
            WasmError::InvalidRangeResponse(format!("offset {offset} + {len} overflows"))
        })?;
        if end > self.total_len {
            return Err(WasmError::InvalidRangeResponse(format!(
                "requested {offset}..{end} exceeds remote length {}",
                self.total_len
            )));
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        self.counters
            .reserve_fetch(len, self.config.max_total_fetch_bytes)?;
        let bytes = self.reader.read_range(offset, len)?;
        if bytes.len() != len {
            return Err(WasmError::InvalidRangeResponse(format!(
                "range {offset}..{end} returned {} bytes, expected {len}",
                bytes.len()
            )));
        }
        Ok(bytes)
    }

    /// Prefetch the configured `speculative_prefetch_bytes` prefix starting at byte `0`.
    pub fn prefetch_prefix(&self) -> Result<Option<Arc<[u8]>>> {
        if self.config.speculative_prefetch_bytes == 0 || self.total_len == 0 {
            return Ok(None);
        }
        let total_usize = usize::try_from(self.total_len).unwrap_or(usize::MAX);
        let budget_usize = usize::try_from(self.config.max_total_fetch_bytes).unwrap_or(usize::MAX);
        let prefetch_len = self
            .config
            .speculative_prefetch_bytes
            .min(self.config.max_range_bytes)
            .min(budget_usize)
            .min(total_usize);
        if prefetch_len == 0 {
            return Ok(None);
        }
        let bytes = self.fetch_single_range_checked(0, prefetch_len)?;
        self.counters.prefetched_bytes.fetch_add(
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        Ok(Some(Arc::from(bytes)))
    }

    /// Take the first detailed [`WasmError`] recorded during `Storage` callbacks, if any.
    pub fn take_last_error(&self) -> Option<WasmError> {
        self.last_error.lock().ok().and_then(|mut g| g.take())
    }

    /// Snapshot current HTTP Range telemetry.
    pub fn stats(&self) -> RangeBudgetStats {
        self.counters.snapshot(self.config.max_total_fetch_bytes)
    }
}

impl Storage for BudgetedRangeStorage {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_range(&self, offset: u64, len: usize) -> H5Result<StorageBuffer> {
        check_bounds(self.total_len, offset, len)?;
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
        }
        self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
        if len <= self.config.max_range_bytes {
            let bytes = self
                .fetch_single_range_checked(offset, len)
                .map_err(|err| map_wasm_err_to_h5(err, &self.last_error))?;
            return Ok(StorageBuffer::from_vec(bytes));
        }

        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|err| {
            H5Error::ResourceLimit(format!("range allocation failed for {len} bytes: {err}"))
        })?;
        let mut cursor = offset;
        let mut remaining = len;
        while remaining > 0 {
            let chunk_len = remaining.min(self.config.max_range_bytes);
            let chunk = self
                .fetch_single_range_checked(cursor, chunk_len)
                .map_err(|err| map_wasm_err_to_h5(err, &self.last_error))?;
            out.extend_from_slice(&chunk);
            cursor = cursor.saturating_add(u64::try_from(chunk_len).unwrap_or(u64::MAX));
            remaining -= chunk_len;
        }
        Ok(StorageBuffer::from_vec(out))
    }

    fn storage_kind(&self) -> &'static str {
        "wasm_http_range"
    }
}

/// Coalesced sparse interval cache used by both async Rust and browser WASM ABI replay.
///
/// Reads served from already-cached intervals succeed immediately; missing byte
/// spans record a single bounded `pending_miss` request (aligned/expanded by
/// `speculative_prefetch_bytes` and clamped to `max_range_bytes` and
/// `max_total_fetch_bytes`) and return `ErrorKind::WouldBlock`.
pub struct SparseRangeStorage {
    total_len: u64,
    config: WasmRangeConfig,
    segments: Mutex<BTreeMap<u64, Vec<u8>>>,
    counters: BudgetCounters,
    pending_miss: Mutex<Option<(u64, usize)>>,
    last_error: Mutex<Option<WasmError>>,
}

impl SparseRangeStorage {
    /// Create an empty sparse range cache for a remote file of `total_len` bytes.
    pub fn new(total_len: u64, config: WasmRangeConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            total_len,
            config,
            segments: Mutex::new(BTreeMap::new()),
            counters: BudgetCounters::default(),
            pending_miss: Mutex::new(None),
            last_error: Mutex::new(None),
        })
    }

    /// Total length of the remote file in bytes.
    pub fn total_len(&self) -> u64 {
        self.total_len
    }

    /// Active range configuration.
    pub fn config(&self) -> &WasmRangeConfig {
        &self.config
    }

    /// Take and clear the pending missing range `(offset, len)` if a cache miss occurred.
    pub fn take_pending_miss(&self) -> Option<(u64, usize)> {
        self.pending_miss.lock().ok().and_then(|mut g| g.take())
    }

    /// Take and clear the detailed budget/validation error if one occurred.
    pub fn take_last_error(&self) -> Option<WasmError> {
        self.last_error.lock().ok().and_then(|mut g| g.take())
    }

    /// Snapshot current telemetry counters.
    pub fn stats(&self) -> RangeBudgetStats {
        self.counters.snapshot(self.config.max_total_fetch_bytes)
    }

    /// Record a fetched HTTP Range response into the sparse interval map.
    pub fn insert_fetched_range(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.config.max_range_bytes {
            return Err(WasmError::RangeTooLarge {
                requested: bytes.len(),
                max_range_bytes: self.config.max_range_bytes,
            });
        }
        let byte_len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let end = offset.checked_add(byte_len_u64).ok_or_else(|| {
            WasmError::InvalidRangeResponse(format!("range {offset}+{} overflows", bytes.len()))
        })?;
        if end > self.total_len {
            return Err(WasmError::InvalidRangeResponse(format!(
                "inserted range {offset}..{end} exceeds total length {}",
                self.total_len
            )));
        }
        if bytes.is_empty() {
            return Ok(());
        }

        self.counters
            .reserve_fetch(bytes.len(), self.config.max_total_fetch_bytes)?;

        let mut map = self
            .segments
            .lock()
            .map_err(|_| WasmError::InvalidConfig("sparse range cache lock poisoned".into()))?;
        merge_segment(&mut map, offset, bytes);
        if let Ok(mut miss) = self.pending_miss.lock() {
            *miss = None;
        }
        Ok(())
    }

    /// Seed the initial speculative prefix range if `speculative_prefetch_bytes > 0`.
    pub fn initial_prefetch_span(&self) -> Option<(u64, usize)> {
        if self.config.speculative_prefetch_bytes == 0 || self.total_len == 0 {
            return None;
        }
        let total_usize = usize::try_from(self.total_len).unwrap_or(usize::MAX);
        let budget_usize = usize::try_from(self.config.max_total_fetch_bytes).unwrap_or(usize::MAX);
        let len = self
            .config
            .speculative_prefetch_bytes
            .min(self.config.max_range_bytes)
            .min(budget_usize)
            .min(total_usize);
        if len == 0 {
            None
        } else {
            Some((0, len))
        }
    }

    fn plan_miss_fetch(&self, miss_offset: u64, miss_needed: u64) -> Result<(u64, usize)> {
        let remaining_in_file = self.total_len.saturating_sub(miss_offset);
        let max_range_u64 = u64::try_from(self.config.max_range_bytes).unwrap_or(u64::MAX);
        let min_wire = miss_needed.min(max_range_u64).min(remaining_in_file);

        let fetched = self.counters.bytes_fetched.load(Ordering::Acquire);
        let remaining_budget = self.config.max_total_fetch_bytes.saturating_sub(fetched);
        if min_wire > remaining_budget {
            return Err(WasmError::FetchBudgetExceeded {
                requested: min_wire,
                fetched,
                max_total_fetch_bytes: self.config.max_total_fetch_bytes,
            });
        }

        let target_window = u64::try_from(self.config.speculative_prefetch_bytes)
            .unwrap_or(u64::MAX)
            .max(min_wire)
            .min(max_range_u64)
            .min(remaining_in_file)
            .min(remaining_budget);

        let fetch_len = usize::try_from(target_window)
            .map_err(|_| WasmError::InvalidConfig("fetch window exceeds usize".to_string()))?;
        let extra = fetch_len.saturating_sub(usize::try_from(min_wire).unwrap_or(usize::MAX));
        if extra > 0 {
            self.counters
                .prefetched_bytes
                .fetch_add(u64::try_from(extra).unwrap_or(u64::MAX), Ordering::Relaxed);
        }
        Ok((miss_offset, fetch_len))
    }
}

impl Storage for SparseRangeStorage {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_range(&self, offset: u64, len: usize) -> H5Result<StorageBuffer> {
        let end = check_bounds(self.total_len, offset, len)?;
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
        }

        let map = self
            .segments
            .lock()
            .map_err(|_| H5Error::InvalidData("sparse range cache lock poisoned".to_string()))?;
        match try_read_from_segments(&map, offset, end, len) {
            SegmentLookup::Hit(buf) => {
                self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                Ok(StorageBuffer::from_vec(buf))
            }
            SegmentLookup::Miss {
                miss_offset,
                miss_needed,
            } => {
                drop(map);
                self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
                match self.plan_miss_fetch(miss_offset, miss_needed) {
                    Ok((fetch_off, fetch_len)) => {
                        if let Ok(mut pending) = self.pending_miss.lock() {
                            if pending.is_none() {
                                *pending = Some((fetch_off, fetch_len));
                            }
                        }
                        Err(H5Error::Io(io::Error::new(
                            io::ErrorKind::WouldBlock,
                            format!(
                                "missing byte range {fetch_off}..{}",
                                fetch_off + fetch_len as u64
                            ),
                        )))
                    }
                    Err(err) => Err(map_wasm_err_to_h5(err, &self.last_error)),
                }
            }
        }
    }

    fn storage_kind(&self) -> &'static str {
        "wasm_sparse_range"
    }
}

enum SegmentLookup {
    Hit(Vec<u8>),
    Miss { miss_offset: u64, miss_needed: u64 },
}

fn try_read_from_segments(
    segments: &BTreeMap<u64, Vec<u8>>,
    offset: u64,
    end: u64,
    len: usize,
) -> SegmentLookup {
    let mut out = Vec::with_capacity(len);
    let mut cursor = offset;

    for (&seg_start, seg_bytes) in segments
        .range(..=offset)
        .rev()
        .take(1)
        .chain(segments.range(offset.saturating_add(1)..))
    {
        if cursor >= end {
            break;
        }
        let seg_end = seg_start.saturating_add(u64::try_from(seg_bytes.len()).unwrap_or(u64::MAX));
        if seg_end <= cursor {
            continue;
        }
        if seg_start > cursor {
            return SegmentLookup::Miss {
                miss_offset: cursor,
                miss_needed: seg_start.min(end).saturating_sub(cursor),
            };
        }
        let local_start = usize::try_from(cursor.saturating_sub(seg_start)).unwrap_or(usize::MAX);
        let copy_end = seg_end.min(end);
        let copy_len = usize::try_from(copy_end.saturating_sub(cursor)).unwrap_or(0);
        if let Some(slice) = seg_bytes.get(local_start..local_start.saturating_add(copy_len)) {
            out.extend_from_slice(slice);
            cursor = copy_end;
        } else {
            return SegmentLookup::Miss {
                miss_offset: cursor,
                miss_needed: end.saturating_sub(cursor),
            };
        }
    }

    if cursor < end {
        SegmentLookup::Miss {
            miss_offset: cursor,
            miss_needed: end.saturating_sub(cursor),
        }
    } else {
        SegmentLookup::Hit(out)
    }
}

fn merge_segment(segments: &mut BTreeMap<u64, Vec<u8>>, new_start: u64, new_bytes: &[u8]) {
    if new_bytes.is_empty() {
        return;
    }
    let new_end = new_start.saturating_add(u64::try_from(new_bytes.len()).unwrap_or(u64::MAX));

    let mut merged_start = new_start;
    let mut merged_end = new_end;
    let mut overlapping_keys = Vec::new();

    if let Some((&prev_start, prev_bytes)) = segments.range(..=new_start).next_back() {
        let prev_end =
            prev_start.saturating_add(u64::try_from(prev_bytes.len()).unwrap_or(u64::MAX));
        if prev_end >= new_start {
            merged_start = prev_start;
            merged_end = merged_end.max(prev_end);
            overlapping_keys.push(prev_start);
        }
    }

    for (&seg_start, seg_bytes) in segments.range(new_start.saturating_add(1)..) {
        if seg_start > merged_end {
            break;
        }
        let seg_end = seg_start.saturating_add(u64::try_from(seg_bytes.len()).unwrap_or(u64::MAX));
        merged_end = merged_end.max(seg_end);
        overlapping_keys.push(seg_start);
    }

    let merged_len = usize::try_from(merged_end.saturating_sub(merged_start)).unwrap_or(0);
    let mut merged = vec![0u8; merged_len];
    for key in &overlapping_keys {
        if let Some(old) = segments.remove(key) {
            let rel = usize::try_from(key.saturating_sub(merged_start)).unwrap_or(0);
            if let Some(dst) = merged.get_mut(rel..rel.saturating_add(old.len())) {
                dst.copy_from_slice(&old);
            }
        }
    }
    let rel_new = usize::try_from(new_start.saturating_sub(merged_start)).unwrap_or(0);
    if let Some(dst) = merged.get_mut(rel_new..rel_new.saturating_add(new_bytes.len())) {
        dst.copy_from_slice(new_bytes);
    }
    segments.insert(merged_start, merged);
}
