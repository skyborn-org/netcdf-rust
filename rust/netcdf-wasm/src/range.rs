//! Synchronous, asynchronous, and block-LRU replay HTTP Range storage adapters.

use std::collections::{HashMap, VecDeque};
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

fn validate_range_bounds(total_len: u64, offset: u64, len: usize) -> Result<u64> {
    let needed = u64::try_from(len)
        .map_err(|_| WasmError::InvalidRangeResponse(format!("range length {len} exceeds u64")))?;
    let end = offset.checked_add(needed).ok_or_else(|| {
        WasmError::InvalidRangeResponse(format!("offset {offset} + {len} overflows"))
    })?;
    if end > total_len {
        return Err(WasmError::InvalidRangeResponse(format!(
            "requested {offset}..{end} exceeds remote length {total_len}"
        )));
    }
    Ok(end)
}

fn compute_initial_prefetch_len(
    total_len: u64,
    config: &WasmRangeConfig,
    already_cached: u64,
    remaining_budget: u64,
) -> usize {
    if config.speculative_prefetch_bytes == 0 || total_len == 0 {
        return 0;
    }
    let target_end = u64::try_from(config.speculative_prefetch_bytes)
        .unwrap_or(u64::MAX)
        .min(total_len);
    if target_end <= already_cached {
        return 0;
    }
    let needed = target_end.saturating_sub(already_cached);
    let max_range = u64::try_from(config.max_range_bytes).unwrap_or(u64::MAX);
    let clamped = needed.min(max_range).min(remaining_budget);
    usize::try_from(clamped).unwrap_or(usize::MAX)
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

fn check_h5_bounds(total_len: u64, offset: u64, len: usize) -> H5Result<u64> {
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
        let end = validate_range_bounds(self.total_len, offset, len)?;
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
        let prefetch_len = compute_initial_prefetch_len(
            self.total_len,
            &self.config,
            0,
            self.config.max_total_fetch_bytes,
        );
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
        check_h5_bounds(self.total_len, offset, len)?;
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

#[derive(Default)]
struct BlockLruCache {
    prefix: Vec<u8>,
    prefix_frozen: Option<Arc<[u8]>>,
    exact_spans: VecDeque<(u64, Arc<[u8]>)>,
    blocks: HashMap<u64, Arc<[u8]>>,
    order: VecDeque<u64>,
}

impl BlockLruCache {
    fn prefix_len(&self) -> u64 {
        if let Some(frozen) = &self.prefix_frozen {
            u64::try_from(frozen.len()).unwrap_or(u64::MAX)
        } else {
            u64::try_from(self.prefix.len()).unwrap_or(u64::MAX)
        }
    }

    fn get_prefix_arc(&mut self) -> Arc<[u8]> {
        if let Some(frozen) = &self.prefix_frozen {
            return Arc::clone(frozen);
        }
        let arc: Arc<[u8]> = Arc::from(self.prefix.as_slice());
        self.prefix_frozen = Some(Arc::clone(&arc));
        arc
    }

    fn append_prefix(&mut self, offset: u64, bytes: &[u8]) {
        let cur_len = self.prefix_len();
        if offset == cur_len {
            self.prefix_frozen = None;
            self.prefix.extend_from_slice(bytes);
        }
    }

    fn find_exact_covering(&self, start: u64, end: u64) -> Option<usize> {
        self.exact_spans.iter().position(|(exact_off, exact_buf)| {
            let exact_end = exact_off.saturating_add(u64::try_from(exact_buf.len()).unwrap_or(0));
            start >= *exact_off && end <= exact_end
        })
    }

    fn get_exact_covering(&mut self, start: u64, end: u64) -> Option<(u64, Arc<[u8]>)> {
        let pos = self.find_exact_covering(start, end)?;
        let entry = self.exact_spans.remove(pos)?;
        let ret = (entry.0, Arc::clone(&entry.1));
        self.exact_spans.push_back(entry);
        Some(ret)
    }

    fn find_exact_at(&self, pos: u64) -> Option<(u64, &Arc<[u8]>)> {
        self.exact_spans.iter().find_map(|(exact_off, exact_buf)| {
            let exact_end = exact_off.saturating_add(u64::try_from(exact_buf.len()).unwrap_or(0));
            (pos >= *exact_off && pos < exact_end).then_some((*exact_off, exact_buf))
        })
    }

    fn insert_exact_span(
        &mut self,
        offset: u64,
        bytes: &[u8],
        max_spans: usize,
        max_coalesced_bytes: usize,
    ) {
        let end = offset.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        let mut merged_start = offset;
        let mut merged_end = end;
        let mut any_overlap = false;
        loop {
            let mut changed = false;
            for (existing_off, existing_buf) in &self.exact_spans {
                let existing_end =
                    existing_off.saturating_add(u64::try_from(existing_buf.len()).unwrap_or(0));
                if *existing_off <= merged_end && existing_end >= merged_start {
                    any_overlap = true;
                    let next_start = merged_start.min(*existing_off);
                    let next_end = merged_end.max(existing_end);
                    if next_start != merged_start || next_end != merged_end {
                        merged_start = next_start;
                        merged_end = next_end;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let merged_len = usize::try_from(merged_end.saturating_sub(merged_start)).ok();
        let can_coalesce = any_overlap && merged_len.is_some_and(|l| l <= max_coalesced_bytes);

        let final_span = if let (true, Some(total)) = (can_coalesce, merged_len) {
            let mut buf = vec![0u8; total];
            let mut remaining = VecDeque::with_capacity(self.exact_spans.len());
            while let Some((existing_off, existing_buf)) = self.exact_spans.pop_front() {
                let existing_end =
                    existing_off.saturating_add(u64::try_from(existing_buf.len()).unwrap_or(0));
                if existing_off <= merged_end && existing_end >= merged_start {
                    if let Ok(rel) = usize::try_from(existing_off.saturating_sub(merged_start)) {
                        if let Some(dst) = buf.get_mut(rel..rel.saturating_add(existing_buf.len()))
                        {
                            dst.copy_from_slice(&existing_buf);
                        }
                    }
                } else {
                    remaining.push_back((existing_off, existing_buf));
                }
            }
            self.exact_spans = remaining;
            if let Ok(rel) = usize::try_from(offset.saturating_sub(merged_start)) {
                if let Some(dst) = buf.get_mut(rel..rel.saturating_add(bytes.len())) {
                    dst.copy_from_slice(bytes);
                }
            }
            (merged_start, Arc::from(buf))
        } else {
            self.exact_spans.retain(|(existing_off, existing_buf)| {
                let existing_end =
                    existing_off.saturating_add(u64::try_from(existing_buf.len()).unwrap_or(0));
                !(*existing_off >= offset && existing_end <= end)
            });
            (offset, Arc::from(bytes))
        };

        let cap = max_spans.max(1);
        while self.exact_spans.len() >= cap {
            let _ = self.exact_spans.pop_front();
        }
        self.exact_spans.push_back(final_span);
    }

    fn uncovered_gaps(
        &self,
        start: u64,
        end: u64,
        block_size: u64,
        total_len: u64,
    ) -> Vec<(u64, u64)> {
        let mut covered: Vec<(u64, u64)> = Vec::new();
        let prefix_len = self.prefix_len();
        if prefix_len > start {
            covered.push((start, prefix_len.min(end)));
        }
        let first_block = start / block_size;
        let last_block = end.saturating_sub(1) / block_size;
        for block_idx in first_block..=last_block {
            if self.contains_block(block_idx) {
                let block_start = block_idx.saturating_mul(block_size);
                let block_end = block_start.saturating_add(block_size).min(total_len);
                let c_start = block_start.max(start);
                let c_end = block_end.min(end);
                if c_start < c_end {
                    covered.push((c_start, c_end));
                }
            }
        }
        for (exact_off, exact_buf) in &self.exact_spans {
            let exact_end = exact_off.saturating_add(u64::try_from(exact_buf.len()).unwrap_or(0));
            let c_start = (*exact_off).max(start);
            let c_end = exact_end.min(end);
            if c_start < c_end {
                covered.push((c_start, c_end));
            }
        }
        covered.sort_unstable_by_key(|&(c_start, _)| c_start);

        let mut gaps = Vec::new();
        let mut cursor = start;
        for (c_start, c_end) in covered {
            if c_end <= cursor {
                continue;
            }
            if c_start > cursor {
                gaps.push((cursor, c_start.min(end)));
            }
            cursor = cursor.max(c_end);
            if cursor >= end {
                break;
            }
        }
        if cursor < end {
            gaps.push((cursor, end));
        }
        gaps
    }

    fn contains_block(&self, block_idx: u64) -> bool {
        self.blocks.contains_key(&block_idx)
    }

    fn get_block(&mut self, block_idx: u64) -> Option<Arc<[u8]>> {
        let block = self.blocks.get(&block_idx).cloned()?;
        self.order.retain(|&idx| idx != block_idx);
        self.order.push_back(block_idx);
        Some(block)
    }

    fn insert_block(&mut self, block_idx: u64, block: Arc<[u8]>, max_blocks: usize) {
        if self.blocks.contains_key(&block_idx) {
            self.order.retain(|&idx| idx != block_idx);
        } else {
            while self.blocks.len() >= max_blocks {
                let Some(evicted) = self.order.pop_front() else {
                    break;
                };
                self.blocks.remove(&evicted);
            }
        }
        self.order.push_back(block_idx);
        self.blocks.insert(block_idx, block);
    }
}

/// Block-aligned LRU sparse cache used by both async Rust and browser WASM ABI replay.
///
/// Cache hits return zero-copy [`StorageBuffer`] slices (`Arc<[u8]>`). Missing
/// spans record a single bounded `pending_miss` aligned to `block_size` (and
/// clamped to `max_range_bytes` / `max_total_fetch_bytes`) and return
/// `ErrorKind::WouldBlock`.
pub struct SparseRangeStorage {
    total_len: u64,
    config: WasmRangeConfig,
    cache: Mutex<BlockLruCache>,
    counters: BudgetCounters,
    pending_miss: Mutex<Option<(u64, usize)>>,
    awaiting_range: Mutex<Option<(u64, usize)>>,
    last_error: Mutex<Option<WasmError>>,
}

impl SparseRangeStorage {
    /// Create an empty block-LRU range cache for a remote file of `total_len` bytes.
    pub fn new(total_len: u64, config: WasmRangeConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            total_len,
            config,
            cache: Mutex::new(BlockLruCache::default()),
            counters: BudgetCounters::default(),
            pending_miss: Mutex::new(None),
            awaiting_range: Mutex::new(None),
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

    /// Number of cached blocks currently resident in the block LRU cache.
    pub fn cached_block_count(&self) -> usize {
        self.cache.lock().map_or(0, |c| c.blocks.len())
    }

    /// Take and clear the pending missing range `(offset, len)` if a cache miss occurred.
    pub fn take_pending_miss(&self) -> Option<(u64, usize)> {
        let taken = self.pending_miss.lock().ok().and_then(|mut g| g.take());
        if let Some(miss) = taken {
            if let Ok(mut awaiting) = self.awaiting_range.lock() {
                *awaiting = Some(miss);
            }
        }
        taken
    }

    /// Take and clear the detailed budget/validation error if one occurred.
    pub fn take_last_error(&self) -> Option<WasmError> {
        self.last_error.lock().ok().and_then(|mut g| g.take())
    }

    /// Snapshot current telemetry counters.
    pub fn stats(&self) -> RangeBudgetStats {
        self.counters.snapshot(self.config.max_total_fetch_bytes)
    }

    /// Seed an initial prefix byte range (e.g., returned by a `GET Range: bytes=0-0` probe)
    /// without counting against `max_total_fetch_bytes` unless `count_budget` is set.
    pub fn seed_prefix(&self, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() > self.config.max_range_bytes {
            return Err(WasmError::RangeTooLarge {
                requested: bytes.len(),
                max_range_bytes: self.config.max_range_bytes,
            });
        }
        let _ = validate_range_bounds(self.total_len, 0, bytes.len())?;
        self.counters
            .reserve_fetch(bytes.len(), self.config.max_total_fetch_bytes)?;
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| WasmError::InvalidConfig("sparse range cache lock poisoned".into()))?;
        self.store_span_into_cache(&mut cache, 0, bytes);
        Ok(())
    }

    /// Record a fetched HTTP Range response into the block-LRU cache.
    pub fn insert_fetched_range(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Err(WasmError::InvalidRangeResponse(
                "empty HTTP Range response cannot satisfy a pending range request".to_string(),
            ));
        }
        if bytes.len() > self.config.max_range_bytes {
            return Err(WasmError::RangeTooLarge {
                requested: bytes.len(),
                max_range_bytes: self.config.max_range_bytes,
            });
        }
        let _ = validate_range_bounds(self.total_len, offset, bytes.len())?;

        let expected = self
            .awaiting_range
            .lock()
            .ok()
            .and_then(|g| *g)
            .or_else(|| self.pending_miss.lock().ok().and_then(|g| *g));
        if let Some((expected_off, expected_len)) = expected {
            if offset != expected_off || bytes.len() != expected_len {
                return Err(WasmError::InvalidRangeResponse(format!(
                    "received range {offset}..{} ({} bytes), expected {expected_off}..{} ({expected_len} bytes)",
                    offset.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX)),
                    bytes.len(),
                    expected_off.saturating_add(u64::try_from(expected_len).unwrap_or(u64::MAX)),
                )));
            }
        }

        self.counters
            .reserve_fetch(bytes.len(), self.config.max_total_fetch_bytes)?;

        let mut cache = self
            .cache
            .lock()
            .map_err(|_| WasmError::InvalidConfig("sparse range cache lock poisoned".into()))?;
        self.store_span_into_cache(&mut cache, offset, bytes);
        drop(cache);

        if let Ok(mut miss) = self.pending_miss.lock() {
            *miss = None;
        }
        if let Ok(mut awaiting) = self.awaiting_range.lock() {
            *awaiting = None;
        }
        Ok(())
    }

    fn store_span_into_cache(&self, cache: &mut BlockLruCache, offset: u64, bytes: &[u8]) {
        let max_prefix = u64::try_from(
            self.config
                .speculative_prefetch_bytes
                .max(self.config.block_size),
        )
        .unwrap_or(u64::MAX);
        let prefix_len = cache.prefix_len();
        let end = offset.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        if offset == prefix_len && end <= max_prefix {
            cache.append_prefix(offset, bytes);
        }

        let block_size_u64 = u64::try_from(self.config.block_size).unwrap_or(1);
        let first_block = offset / block_size_u64;
        let last_block = end.saturating_sub(1) / block_size_u64;
        let mut stored_blocks = 0u64;
        for block_idx in first_block..=last_block {
            let block_start = block_idx.saturating_mul(block_size_u64);
            let expected_block_len = usize::try_from(
                self.total_len
                    .saturating_sub(block_start)
                    .min(block_size_u64),
            )
            .unwrap_or(0);
            if expected_block_len == 0 {
                continue;
            }
            let block_end =
                block_start.saturating_add(u64::try_from(expected_block_len).unwrap_or(u64::MAX));
            if offset <= block_start && end >= block_end {
                let rel = usize::try_from(block_start.saturating_sub(offset)).unwrap_or(0);
                if let Some(slice) = bytes.get(rel..rel.saturating_add(expected_block_len)) {
                    cache.insert_block(block_idx, Arc::from(slice), self.config.max_cached_blocks);
                    stored_blocks += 1;
                }
            }
        }
        let spanned_blocks = last_block.saturating_sub(first_block).saturating_add(1);
        if stored_blocks < spanned_blocks {
            let max_coalesced = self
                .config
                .max_cached_blocks
                .saturating_mul(self.config.block_size);
            cache.insert_exact_span(offset, bytes, self.config.max_cached_blocks, max_coalesced);
        }
    }

    /// Compute the next uncached speculative prefix span `(offset, len)` at open time.
    pub fn initial_prefetch_span(&self) -> Option<(u64, usize)> {
        let already_cached = self.cache.lock().map_or(0, |c| c.prefix_len());
        let remaining_budget = self
            .config
            .max_total_fetch_bytes
            .saturating_sub(self.counters.bytes_fetched.load(Ordering::Acquire));
        let len = compute_initial_prefetch_len(
            self.total_len,
            &self.config,
            already_cached,
            remaining_budget,
        );
        if len == 0 {
            None
        } else {
            if let Ok(mut awaiting) = self.awaiting_range.lock() {
                *awaiting = Some((already_cached, len));
            }
            Some((already_cached, len))
        }
    }

    fn plan_block_miss(&self, block_idx: u64, min_needed_bytes: u64) -> Result<(u64, usize)> {
        let block_size_u64 = u64::try_from(self.config.block_size).unwrap_or(1);
        let block_start = block_idx.saturating_mul(block_size_u64);
        let remaining_in_file = self.total_len.saturating_sub(block_start);
        let block_len_u64 = remaining_in_file.min(block_size_u64);
        let max_range_u64 = u64::try_from(self.config.max_range_bytes).unwrap_or(u64::MAX);

        let fetched = self.counters.bytes_fetched.load(Ordering::Acquire);
        let remaining_budget = self.config.max_total_fetch_bytes.saturating_sub(fetched);
        let hard_min = min_needed_bytes.min(max_range_u64).min(remaining_in_file);
        if hard_min > remaining_budget {
            return Err(WasmError::FetchBudgetExceeded {
                requested: hard_min,
                fetched,
                max_total_fetch_bytes: self.config.max_total_fetch_bytes,
            });
        }

        let target = if block_len_u64 <= remaining_budget && block_len_u64 <= max_range_u64 {
            block_len_u64
        } else {
            hard_min
        };
        let fetch_len = usize::try_from(target)
            .map_err(|_| WasmError::InvalidConfig("fetch window exceeds usize".to_string()))?;
        let extra = fetch_len.saturating_sub(usize::try_from(hard_min).unwrap_or(usize::MAX));
        if extra > 0 {
            self.counters
                .prefetched_bytes
                .fetch_add(u64::try_from(extra).unwrap_or(u64::MAX), Ordering::Relaxed);
        }
        Ok((block_start, fetch_len))
    }

    fn plan_exact_miss(&self, miss_offset: u64, miss_needed: u64) -> Result<(u64, usize)> {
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
        let fetch_len = usize::try_from(min_wire)
            .map_err(|_| WasmError::InvalidConfig("fetch window exceeds usize".to_string()))?;
        Ok((miss_offset, fetch_len))
    }

    fn record_miss_and_err(&self, fetch_off: u64, fetch_len: usize) -> H5Error {
        if let Ok(mut pending) = self.pending_miss.lock() {
            if pending.is_none() {
                *pending = Some((fetch_off, fetch_len));
            }
        }
        let end = fetch_off.saturating_add(u64::try_from(fetch_len).unwrap_or(u64::MAX));
        H5Error::Io(io::Error::new(
            io::ErrorKind::WouldBlock,
            format!("missing byte range {fetch_off}..{end}"),
        ))
    }
}

impl Storage for SparseRangeStorage {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_range(&self, offset: u64, len: usize) -> H5Result<StorageBuffer> {
        let end = check_h5_bounds(self.total_len, offset, len)?;
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
        }

        let block_size_u64 = u64::try_from(self.config.block_size).unwrap_or(1);
        let first_block = offset / block_size_u64;
        let last_block = (end - 1) / block_size_u64;
        let blocks_needed =
            usize::try_from(last_block.saturating_sub(first_block).saturating_add(1))
                .unwrap_or(usize::MAX);

        let mut cache = self
            .cache
            .lock()
            .map_err(|_| H5Error::InvalidData("sparse range cache lock poisoned".to_string()))?;

        let prefix_len = cache.prefix_len();
        if end <= prefix_len {
            let prefix_arc = cache.get_prefix_arc();
            let start = usize::try_from(offset).map_err(|_| H5Error::OffsetOutOfBounds(offset))?;
            self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(StorageBuffer::from_shared(prefix_arc, start, len)?);
        }

        if let Some((exact_off, exact_buf)) = cache.get_exact_covering(offset, end) {
            let start = usize::try_from(offset.saturating_sub(exact_off))
                .map_err(|_| H5Error::OffsetOutOfBounds(offset))?;
            self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(StorageBuffer::from_shared(exact_buf, start, len)?);
        }

        if blocks_needed > self.config.max_cached_blocks {
            drop(cache);
            self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
            let err = WasmError::InvalidConfig(format!(
                "range of {len} bytes spans {blocks_needed} blocks, exceeding max_cached_blocks ({})",
                self.config.max_cached_blocks
            ));
            return Err(map_wasm_err_to_h5(err, &self.last_error));
        }

        let gaps = cache.uncovered_gaps(offset, end, block_size_u64, self.total_len);
        if let Some(&(gap_start, gap_end)) = gaps.first() {
            drop(cache);
            self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
            let total_min_needed: u64 = gaps
                .iter()
                .fold(0u64, |acc, &(s, e)| acc.saturating_add(e.saturating_sub(s)));
            let fetched = self.counters.bytes_fetched.load(Ordering::Acquire);
            let remaining_budget = self.config.max_total_fetch_bytes.saturating_sub(fetched);
            if total_min_needed > remaining_budget {
                let err = WasmError::FetchBudgetExceeded {
                    requested: total_min_needed,
                    fetched,
                    max_total_fetch_bytes: self.config.max_total_fetch_bytes,
                };
                return Err(map_wasm_err_to_h5(err, &self.last_error));
            }
            let miss_block_idx = gap_start / block_size_u64;
            let block_start = miss_block_idx.saturating_mul(block_size_u64);
            let block_end = block_start.saturating_add(block_size_u64);
            let expected_block_len = self
                .total_len
                .saturating_sub(block_start)
                .min(block_size_u64);
            let min_needed = gap_end.min(block_end).saturating_sub(gap_start);
            let planned = match self.plan_block_miss(miss_block_idx, min_needed) {
                Ok((off, planned_len))
                    if u64::try_from(planned_len).unwrap_or(0) == expected_block_len =>
                {
                    Ok((off, planned_len))
                }
                Ok(_) => self.plan_exact_miss(gap_start, gap_end.saturating_sub(gap_start)),
                Err(err) => Err(err),
            };
            return match planned {
                Ok((fetch_off, fetch_len)) => Err(self.record_miss_and_err(fetch_off, fetch_len)),
                Err(err) => Err(map_wasm_err_to_h5(err, &self.last_error)),
            };
        }

        if first_block == last_block {
            if let Some(block) = cache.get_block(first_block) {
                let block_start = first_block.saturating_mul(block_size_u64);
                let start = usize::try_from(offset.saturating_sub(block_start))
                    .map_err(|_| H5Error::OffsetOutOfBounds(offset))?;
                self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(StorageBuffer::from_shared(block, start, len)?);
            }
        }

        let mut out = Vec::new();
        out.try_reserve_exact(len).map_err(|err| {
            H5Error::ResourceLimit(format!("range allocation failed for {len} bytes: {err}"))
        })?;
        let mut cursor = offset;
        while cursor < end {
            if cursor < prefix_len {
                let chunk_end = end.min(prefix_len);
                let p_start =
                    usize::try_from(cursor).map_err(|_| H5Error::OffsetOutOfBounds(cursor))?;
                let p_end = usize::try_from(chunk_end)
                    .map_err(|_| H5Error::OffsetOutOfBounds(chunk_end))?;
                let Some(slice) = cache.prefix.get(p_start..p_end) else {
                    return Err(H5Error::OffsetOutOfBounds(cursor));
                };
                out.extend_from_slice(slice);
                cursor = chunk_end;
                continue;
            }
            let block_idx = cursor / block_size_u64;
            if let Some(block) = cache.get_block(block_idx) {
                let block_start = block_idx.saturating_mul(block_size_u64);
                let chunk_end = end.min(block_start.saturating_add(block_size_u64));
                let rel = usize::try_from(cursor.saturating_sub(block_start))
                    .map_err(|_| H5Error::OffsetOutOfBounds(cursor))?;
                let copy_len = usize::try_from(chunk_end.saturating_sub(cursor))
                    .map_err(|_| H5Error::OffsetOutOfBounds(cursor))?;
                let Some(slice) = block.get(rel..rel.saturating_add(copy_len)) else {
                    return Err(H5Error::UnexpectedEof {
                        offset: cursor,
                        needed: u64::try_from(copy_len).unwrap_or(u64::MAX),
                        available: u64::try_from(block.len().saturating_sub(rel)).unwrap_or(0),
                    });
                };
                out.extend_from_slice(slice);
                cursor = chunk_end;
                continue;
            }
            let Some((exact_off, exact_buf)) = cache.find_exact_at(cursor) else {
                return Err(H5Error::OffsetOutOfBounds(cursor));
            };
            let exact_end = exact_off.saturating_add(u64::try_from(exact_buf.len()).unwrap_or(0));
            let chunk_end = end.min(exact_end);
            let rel = usize::try_from(cursor.saturating_sub(exact_off))
                .map_err(|_| H5Error::OffsetOutOfBounds(cursor))?;
            let copy_len = usize::try_from(chunk_end.saturating_sub(cursor))
                .map_err(|_| H5Error::OffsetOutOfBounds(cursor))?;
            let Some(slice) = exact_buf.get(rel..rel.saturating_add(copy_len)) else {
                return Err(H5Error::OffsetOutOfBounds(cursor));
            };
            out.extend_from_slice(slice);
            cursor = chunk_end;
        }
        self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
        Ok(StorageBuffer::from_vec(out))
    }

    fn storage_kind(&self) -> &'static str {
        "wasm_sparse_range"
    }
}
