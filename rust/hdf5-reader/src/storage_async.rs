//! Runtime-agnostic asynchronous random-access storage, range coalescing,
//! single-flight block caching, and minimal zero-dependency future combinators.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use parking_lot::Mutex;

use crate::error::{Error, Result};
use crate::slice_plan::{DEFAULT_COALESCE_MAX_GAP_BYTES, DEFAULT_COALESCE_MAX_SPAN_BYTES};
use crate::storage::{
    block_fetch_range, check_storage_range, compute_block_copy_span, BlockCacheStats, BlockLruCore,
    DynStorage, Storage, StorageBuffer,
};

/// Boxed `Send` future compatible with any async executor (MSRV 1.85, zero deps).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Tuning knobs for coalescing and bounding concurrent remote byte-range fetches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescePolicy {
    /// Merge adjacent or nearby ranges separated by at most this many bytes.
    pub max_gap_bytes: u64,
    /// Upper bound on a merged fetch span (a single larger request stays alone).
    pub max_coalesced_bytes: usize,
    /// Maximum number of range fetches kept in flight concurrently.
    pub max_concurrency: usize,
}

impl Default for CoalescePolicy {
    fn default() -> Self {
        Self {
            max_gap_bytes: DEFAULT_COALESCE_MAX_GAP_BYTES,
            max_coalesced_bytes: usize::try_from(DEFAULT_COALESCE_MAX_SPAN_BYTES)
                .unwrap_or(usize::MAX),
            max_concurrency: 8,
        }
    }
}

/// Mapping from a slice inside a [`CoalescedGroup`] back to the caller's request index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedSlice {
    pub request_index: usize,
    pub rel_offset: usize,
    pub len: usize,
}

/// A merged byte range covering one or more overlapping or nearby caller requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedGroup {
    pub fetch_offset: u64,
    pub fetch_len: usize,
    pub slices: Vec<CoalescedSlice>,
}

/// Plan minimal coalesced byte-range fetches for `ranges` inside `0..total_len`.
///
/// Empty ranges (`len == 0`) are validated against `total_len` and omitted from
/// network groups. Overlapping, identical, adjacent, and small-gap requests
/// (up to `policy.max_gap_bytes`) are merged while respecting
/// `policy.max_coalesced_bytes`.
pub fn plan_coalesced_ranges(
    ranges: &[(u64, usize)],
    total_len: u64,
    policy: CoalescePolicy,
) -> Result<Vec<CoalescedGroup>> {
    let mut non_empty: Vec<(u64, u64, usize, usize)> = Vec::with_capacity(ranges.len());
    for (idx, &(offset, len)) in ranges.iter().enumerate() {
        let end = check_storage_range(total_len, offset, len)?;
        if len > 0 {
            non_empty.push((offset, end, len, idx));
        }
    }
    if non_empty.is_empty() {
        return Ok(Vec::new());
    }
    non_empty.sort_by_key(|&(offset, end, _, idx)| (offset, end, idx));

    let max_group_u64 = u64::try_from(policy.max_coalesced_bytes.max(1)).unwrap_or(u64::MAX);
    let mut groups: Vec<CoalescedGroup> = Vec::new();
    let mut cur_start = non_empty[0].0;
    let mut cur_end = non_empty[0].1;
    let mut cur_slices = vec![CoalescedSlice {
        request_index: non_empty[0].3,
        rel_offset: 0,
        len: non_empty[0].2,
    }];

    for &(offset, end, len, req_idx) in &non_empty[1..] {
        let merged_end = cur_end.max(end);
        let gap = offset.saturating_sub(cur_end);
        let merged_len = merged_end.saturating_sub(cur_start);
        let can_merge = gap <= policy.max_gap_bytes
            && merged_len <= max_group_u64
            && usize::try_from(merged_len).is_ok();
        if can_merge {
            let rel = usize::try_from(offset.saturating_sub(cur_start))
                .map_err(|_| Error::OffsetOutOfBounds(offset))?;
            cur_end = merged_end;
            cur_slices.push(CoalescedSlice {
                request_index: req_idx,
                rel_offset: rel,
                len,
            });
        } else {
            let fetch_len = usize::try_from(cur_end.saturating_sub(cur_start))
                .map_err(|_| Error::OffsetOutOfBounds(cur_start))?;
            groups.push(CoalescedGroup {
                fetch_offset: cur_start,
                fetch_len,
                slices: std::mem::take(&mut cur_slices),
            });
            cur_start = offset;
            cur_end = end;
            cur_slices.push(CoalescedSlice {
                request_index: req_idx,
                rel_offset: 0,
                len,
            });
        }
    }

    let fetch_len = usize::try_from(cur_end.saturating_sub(cur_start))
        .map_err(|_| Error::OffsetOutOfBounds(cur_start))?;
    groups.push(CoalescedGroup {
        fetch_offset: cur_start,
        fetch_len,
        slices: cur_slices,
    });
    Ok(groups)
}

/// Zero-copy scatter of a fetched coalesced [`StorageBuffer`] back into caller slices.
pub fn scatter_coalesced_group(
    group: &CoalescedGroup,
    fetched: &StorageBuffer,
) -> Result<Vec<(usize, StorageBuffer)>> {
    if fetched.len() != group.fetch_len {
        return Err(Error::UnexpectedEof {
            offset: group.fetch_offset,
            needed: group.fetch_len as u64,
            available: fetched.len() as u64,
        });
    }
    let mut out = Vec::with_capacity(group.slices.len());
    for slice in &group.slices {
        out.push((
            slice.request_index,
            fetched.slice(slice.rel_offset, slice.len)?,
        ));
    }
    Ok(out)
}

/// Runtime-agnostic async random-access byte storage.
pub trait AsyncStorage: Send + Sync {
    /// Total length in bytes.
    fn len(&self) -> u64;

    /// Returns `true` when the storage is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Coalescing and concurrency defaults used by [`Self::read_ranges`].
    fn coalesce_policy(&self) -> CoalescePolicy {
        CoalescePolicy::default()
    }

    /// Read exact bytes for `offset..offset + len`.
    fn read_range<'a>(&'a self, offset: u64, len: usize) -> BoxFuture<'a, Result<StorageBuffer>>;

    /// Fetch multiple byte ranges concurrently with gap/overlap coalescing.
    fn read_ranges<'a>(
        &'a self,
        ranges: &'a [(u64, usize)],
    ) -> BoxFuture<'a, Result<Vec<StorageBuffer>>> {
        Box::pin(async move {
            let policy = self.coalesce_policy();
            let groups = plan_coalesced_ranges(ranges, self.len(), policy)?;
            if groups.is_empty() {
                return Ok((0..ranges.len())
                    .map(|_| StorageBuffer::from_vec(Vec::new()))
                    .collect());
            }
            let futs: Vec<BoxFuture<'a, Result<StorageBuffer>>> = groups
                .iter()
                .map(|g| self.read_range(g.fetch_offset, g.fetch_len))
                .collect();
            let fetched = BoundedJoin::new(futs, policy.max_concurrency).await?;
            let mut results: Vec<Option<StorageBuffer>> = vec![None; ranges.len()];
            for (group, buf) in groups.iter().zip(fetched.iter()) {
                for (req_idx, slice_buf) in scatter_coalesced_group(group, buf)? {
                    if let Some(slot) = results.get_mut(req_idx) {
                        *slot = Some(slice_buf);
                    }
                }
            }
            Ok(results
                .into_iter()
                .map(|opt| opt.unwrap_or_else(|| StorageBuffer::from_vec(Vec::new())))
                .collect())
        })
    }

    /// Stable lowercase label identifying this backend.
    fn storage_kind(&self) -> &'static str {
        "async_custom"
    }
}

pub type DynAsyncStorage = Arc<dyn AsyncStorage>;

struct ThreadNotify {
    thread: thread::Thread,
    notified: AtomicBool,
}

impl Wake for ThreadNotify {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.notified.store(true, Ordering::Release);
        self.thread.unpark();
    }
}

/// Drive a single future to completion on the current thread without external runtimes.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let notify = Arc::new(ThreadNotify {
        thread: thread::current(),
        notified: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&notify));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = std::pin::pin!(future);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => {
                while !notify.notified.swap(false, Ordering::AcqRel) {
                    thread::park();
                }
            }
        }
    }
}

struct SpawnState<T> {
    ready: Option<std::thread::Result<T>>,
    waker: Option<Waker>,
}

/// Future returned by [`spawn_async`].
pub struct SpawnedFuture<T> {
    state: Arc<Mutex<SpawnState<T>>>,
}

impl<T> Future for SpawnedFuture<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.state.lock();
        if let Some(res) = state.ready.take() {
            return match res {
                Ok(val) => Poll::Ready(val),
                Err(payload) => std::panic::resume_unwind(payload),
            };
        }
        state.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// Run a blocking closure on a dedicated OS thread and wake the awaiting future on completion.
///
/// Worker panics are captured and resumed inside [`SpawnedFuture::poll`] so awaiting
/// tasks never deadlock.
pub fn spawn_async<T, F>(work: F) -> SpawnedFuture<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let state = Arc::new(Mutex::new(SpawnState {
        ready: None,
        waker: None,
    }));
    let worker_state = Arc::clone(&state);
    thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        let waker = {
            let mut guard = worker_state.lock();
            guard.ready = Some(result);
            guard.waker.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    });
    SpawnedFuture { state }
}

/// Poll a collection of fallible futures with at most `max_concurrency` active at once,
/// preserving input order and failing fast on the first error.
pub struct BoundedJoin<'a, T> {
    pending: Vec<(usize, BoxFuture<'a, Result<T>>)>,
    active: Vec<(usize, BoxFuture<'a, Result<T>>)>,
    results: Vec<Option<T>>,
    max_concurrency: usize,
    total: usize,
}

impl<'a, T> BoundedJoin<'a, T> {
    pub fn new(futures: Vec<BoxFuture<'a, Result<T>>>, max_concurrency: usize) -> Self {
        let total = futures.len();
        let mut pending: Vec<(usize, BoxFuture<'a, Result<T>>)> =
            futures.into_iter().enumerate().collect();
        pending.reverse();
        let mut results = Vec::with_capacity(total);
        results.resize_with(total, || None);
        Self {
            pending,
            active: Vec::new(),
            results,
            max_concurrency: max_concurrency.max(1),
            total,
        }
    }
}

impl<T> Future for BoundedJoin<'_, T>
where
    T: Unpin,
{
    type Output = Result<Vec<T>>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_mut().get_mut();
        while this.active.len() < this.max_concurrency {
            if let Some(item) = this.pending.pop() {
                this.active.push(item);
            } else {
                break;
            }
        }
        let mut idx = 0usize;
        while idx < this.active.len() {
            let poll_res = this.active[idx].1.as_mut().poll(cx);
            match poll_res {
                Poll::Ready(Ok(val)) => {
                    let (orig_idx, _) = this.active.swap_remove(idx);
                    if let Some(slot) = this.results.get_mut(orig_idx) {
                        *slot = Some(val);
                    }
                    while this.active.len() < this.max_concurrency {
                        if let Some(next) = this.pending.pop() {
                            this.active.push(next);
                        } else {
                            break;
                        }
                    }
                }
                Poll::Ready(Err(err)) => {
                    this.pending.clear();
                    this.active.clear();
                    return Poll::Ready(Err(err));
                }
                Poll::Pending => {
                    idx += 1;
                }
            }
        }
        if this.active.is_empty() && this.pending.is_empty() {
            let mut out = Vec::with_capacity(this.total);
            for slot in &mut this.results {
                match slot.take() {
                    Some(v) => out.push(v),
                    None => {
                        return Poll::Ready(Err(Error::Other(
                            "concurrent range future finished without producing a value"
                                .to_string(),
                        )));
                    }
                }
            }
            Poll::Ready(Ok(out))
        } else {
            Poll::Pending
        }
    }
}

type AsyncRangeReader = dyn Fn(u64, usize) -> BoxFuture<'static, Result<Vec<u8>>> + Send + Sync;

/// Async storage backed by a caller-supplied range-fetching future factory.
pub struct AsyncRangeRequestStorage {
    len: u64,
    reader: Arc<AsyncRangeReader>,
    policy: CoalescePolicy,
}

impl AsyncRangeRequestStorage {
    /// Construct an async range-request storage backend with explicit coalescing policy.
    pub fn new<F>(len: u64, policy: CoalescePolicy, reader: F) -> Self
    where
        F: Fn(u64, usize) -> BoxFuture<'static, Result<Vec<u8>>> + Send + Sync + 'static,
    {
        Self {
            len,
            reader: Arc::new(reader),
            policy,
        }
    }
}

impl AsyncStorage for AsyncRangeRequestStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn coalesce_policy(&self) -> CoalescePolicy {
        self.policy
    }

    fn read_range<'a>(&'a self, offset: u64, len: usize) -> BoxFuture<'a, Result<StorageBuffer>> {
        Box::pin(async move {
            check_storage_range(self.len, offset, len)?;
            if len == 0 {
                return Ok(StorageBuffer::from_vec(Vec::new()));
            }
            let bytes = (self.reader)(offset, len).await?;
            if bytes.len() != len {
                return Err(Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: bytes.len() as u64,
                });
            }
            Ok(StorageBuffer::from_vec(bytes))
        })
    }

    fn storage_kind(&self) -> &'static str {
        "async_range_request"
    }
}

enum AsyncCellState {
    Pending(Vec<Waker>),
    Ready(Arc<[u8]>),
    Failed(String),
    Cancelled,
}

struct AsyncInFlightCell {
    state: Mutex<AsyncCellState>,
}

impl AsyncInFlightCell {
    fn new() -> Self {
        Self {
            state: Mutex::new(AsyncCellState::Pending(Vec::new())),
        }
    }

    fn resolve(&self, next: AsyncCellState) {
        let wakers = {
            let mut guard = self.state.lock();
            match std::mem::replace(&mut *guard, next) {
                AsyncCellState::Pending(w) => w,
                _ => Vec::new(),
            }
        };
        for w in wakers {
            w.wake();
        }
    }

    fn wait_future(self: Arc<Self>) -> WaitInFlightFuture {
        WaitInFlightFuture { cell: self }
    }
}

enum WaitOutcome {
    Ready(Arc<[u8]>),
    Failed(String),
    Cancelled,
}

struct WaitInFlightFuture {
    cell: Arc<AsyncInFlightCell>,
}

impl Future for WaitInFlightFuture {
    type Output = WaitOutcome;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut guard = self.cell.state.lock();
        match &mut *guard {
            AsyncCellState::Pending(wakers) => {
                if !wakers.iter().any(|w| w.will_wake(cx.waker())) {
                    wakers.push(cx.waker().clone());
                }
                Poll::Pending
            }
            AsyncCellState::Ready(block) => Poll::Ready(WaitOutcome::Ready(Arc::clone(block))),
            AsyncCellState::Failed(msg) => Poll::Ready(WaitOutcome::Failed(msg.clone())),
            AsyncCellState::Cancelled => Poll::Ready(WaitOutcome::Cancelled),
        }
    }
}

struct AsyncCacheState {
    lru: BlockLruCore,
    in_flight: HashMap<u64, Arc<AsyncInFlightCell>>,
}

struct LeaderGuard<'a> {
    storage: &'a AsyncBlockCacheStorage,
    block_index: u64,
    cell: Arc<AsyncInFlightCell>,
    completed: bool,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let mut state = self.storage.state.lock();
            if state
                .in_flight
                .get(&self.block_index)
                .is_some_and(|c| Arc::ptr_eq(c, &self.cell))
            {
                state.in_flight.remove(&self.block_index);
            }
            drop(state);
            self.cell.resolve(AsyncCellState::Cancelled);
        }
    }
}

impl LeaderGuard<'_> {
    fn finish_ok(mut self, block: Arc<[u8]>) {
        let mut state = self.storage.state.lock();
        state.lru.insert(
            self.block_index,
            Arc::clone(&block),
            self.storage.max_blocks.get(),
        );
        state.in_flight.remove(&self.block_index);
        drop(state);
        self.completed = true;
        self.cell.resolve(AsyncCellState::Ready(block));
    }

    fn finish_err(mut self, message: String) {
        let mut state = self.storage.state.lock();
        state.in_flight.remove(&self.block_index);
        drop(state);
        self.completed = true;
        self.cell.resolve(AsyncCellState::Failed(message));
    }
}

type ClaimedBlocks<'a> = (
    BTreeMap<u64, Arc<[u8]>>,
    Vec<(u64, Arc<AsyncInFlightCell>)>,
    Vec<LeaderGuard<'a>>,
);

/// Non-blocking single-flight async LRU block cache over any [`AsyncStorage`].
///
/// Concurrent misses for the same block suspend via `Waker` (never blocking
/// executor threads) so only a single backend fetch is issued. Multi-range
/// requests coalesce uncached leader blocks and fetch them concurrently via the
/// underlying [`AsyncStorage::read_ranges`].
pub struct AsyncBlockCacheStorage {
    inner: DynAsyncStorage,
    block_size: NonZeroUsize,
    max_blocks: NonZeroUsize,
    state: Mutex<AsyncCacheState>,
}

impl AsyncBlockCacheStorage {
    /// Wrap `inner` in an async block cache (`0` normalized to `1`).
    pub fn new(inner: DynAsyncStorage, block_size: usize, max_blocks: usize) -> Self {
        let block_size = NonZeroUsize::new(block_size).unwrap_or(NonZeroUsize::MIN);
        let max_blocks = NonZeroUsize::new(max_blocks).unwrap_or(NonZeroUsize::MIN);
        Self {
            inner,
            block_size,
            max_blocks,
            state: Mutex::new(AsyncCacheState {
                lru: BlockLruCore::new(max_blocks),
                in_flight: HashMap::new(),
            }),
        }
    }

    /// Wrap `inner` with conservative defaults: 1 MiB blocks, 128 slots.
    pub fn with_defaults(inner: DynAsyncStorage) -> Self {
        Self::new(inner, 1024 * 1024, 128)
    }

    /// Snapshot current hit/miss/eviction statistics.
    pub fn stats(&self) -> BlockCacheStats {
        let state = self.state.lock();
        state
            .lru
            .stats(self.block_size.get(), self.max_blocks.get())
    }

    fn claim_blocks(&self, needed: &BTreeSet<u64>) -> ClaimedBlocks<'_> {
        let mut ready = BTreeMap::new();
        let mut waiters = Vec::new();
        let mut leaders = Vec::new();
        let mut state = self.state.lock();
        for &block_index in needed {
            if let Some(block) = state.lru.get_hit(block_index) {
                ready.insert(block_index, block);
            } else if let Some(cell) = state.in_flight.get(&block_index) {
                waiters.push((block_index, Arc::clone(cell)));
            } else {
                state.lru.record_miss();
                let cell = Arc::new(AsyncInFlightCell::new());
                state.in_flight.insert(block_index, Arc::clone(&cell));
                leaders.push(LeaderGuard {
                    storage: self,
                    block_index,
                    cell,
                    completed: false,
                });
            }
        }
        (ready, waiters, leaders)
    }

    async fn ensure_blocks(&self, needed: &BTreeSet<u64>) -> Result<BTreeMap<u64, Arc<[u8]>>> {
        let mut resolved: BTreeMap<u64, Arc<[u8]>> = BTreeMap::new();
        let mut remaining: BTreeSet<u64> = needed.clone();
        while !remaining.is_empty() {
            let (hits, waiters, leaders) = self.claim_blocks(&remaining);
            for (idx, block) in hits {
                remaining.remove(&idx);
                resolved.insert(idx, block);
            }

            if !leaders.is_empty() {
                let mut spans = Vec::with_capacity(leaders.len());
                for guard in &leaders {
                    match block_fetch_range(
                        guard.block_index,
                        self.block_size.get(),
                        self.inner.len(),
                    ) {
                        Ok(span) => spans.push(span),
                        Err(err) => {
                            let msg = err.to_string();
                            for g in leaders {
                                g.finish_err(msg.clone());
                            }
                            return Err(err);
                        }
                    }
                }
                let fetched_res = if spans.len() == 1 {
                    let (off, len) = spans[0];
                    self.inner.read_range(off, len).await.map(|b| vec![b])
                } else {
                    self.inner.read_ranges(&spans).await
                };
                match fetched_res {
                    Ok(buffers) => {
                        if buffers.len() != leaders.len() {
                            let msg = format!(
                                "block cache backend returned {} buffers for {} requests",
                                buffers.len(),
                                leaders.len()
                            );
                            for g in leaders {
                                g.finish_err(msg.clone());
                            }
                            return Err(Error::InvalidData(msg));
                        }
                        for ((guard, (off, expected)), buf) in
                            leaders.into_iter().zip(spans).zip(buffers)
                        {
                            if buf.len() != expected {
                                let err = Error::UnexpectedEof {
                                    offset: off,
                                    needed: expected as u64,
                                    available: buf.len() as u64,
                                };
                                guard.finish_err(err.to_string());
                                return Err(err);
                            }
                            let block = Arc::<[u8]>::from(buf.as_ref());
                            let idx = guard.block_index;
                            guard.finish_ok(Arc::clone(&block));
                            remaining.remove(&idx);
                            resolved.insert(idx, block);
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        for g in leaders {
                            g.finish_err(msg.clone());
                        }
                        return Err(err);
                    }
                }
            }

            if !waiters.is_empty() {
                let wait_futs: Vec<BoxFuture<'_, Result<(u64, WaitOutcome)>>> = waiters
                    .into_iter()
                    .map(|(idx, cell)| {
                        Box::pin(async move { Ok((idx, cell.wait_future().await)) })
                            as BoxFuture<'_, Result<(u64, WaitOutcome)>>
                    })
                    .collect();
                let outcomes = BoundedJoin::new(wait_futs, usize::MAX).await?;
                for (idx, outcome) in outcomes {
                    match outcome {
                        WaitOutcome::Ready(block) => {
                            remaining.remove(&idx);
                            resolved.insert(idx, block);
                        }
                        WaitOutcome::Failed(msg) => {
                            return Err(Error::Other(msg));
                        }
                        WaitOutcome::Cancelled => {
                            // Leave `idx` in `remaining` so this caller retries cleanly.
                        }
                    }
                }
            }
        }
        Ok(resolved)
    }

    fn assemble_range(
        &self,
        offset: u64,
        len: usize,
        blocks: &BTreeMap<u64, Arc<[u8]>>,
    ) -> Result<StorageBuffer> {
        let end = check_storage_range(self.len(), offset, len)?;
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
        }
        let block_size = self.block_size.get() as u64;
        let first_block = offset / block_size;
        let last_block = (end - 1) / block_size;
        if first_block == last_block {
            let block = blocks
                .get(&first_block)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            let block_start = first_block
                .checked_mul(block_size)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            let start = usize::try_from(offset - block_start)
                .map_err(|_| Error::OffsetOutOfBounds(offset))?;
            return Ok(StorageBuffer::from_arc_bytes(Arc::clone(block), start, len));
        }
        let mut output = vec![0u8; len];
        let mut written = 0usize;
        for block_index in first_block..=last_block {
            let block = blocks
                .get(&block_index)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            let (src_start, copy_len) = compute_block_copy_span(
                block_size,
                block_index,
                block.len(),
                offset,
                end,
                last_block,
            )?;
            let src = block
                .get(src_start..src_start + copy_len)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            let dst = output
                .get_mut(written..written + copy_len)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            dst.copy_from_slice(src);
            written += copy_len;
        }
        if written != len {
            return Err(Error::UnexpectedEof {
                offset: offset.saturating_add(written as u64),
                needed: len as u64,
                available: written as u64,
            });
        }
        Ok(StorageBuffer::from_vec(output))
    }
}

impl AsyncStorage for AsyncBlockCacheStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn coalesce_policy(&self) -> CoalescePolicy {
        self.inner.coalesce_policy()
    }

    fn read_range<'a>(&'a self, offset: u64, len: usize) -> BoxFuture<'a, Result<StorageBuffer>> {
        Box::pin(async move {
            let end = check_storage_range(self.len(), offset, len)?;
            if len == 0 {
                return Ok(StorageBuffer::from_vec(Vec::new()));
            }
            let block_size = self.block_size.get() as u64;
            let first = offset / block_size;
            let last = (end - 1) / block_size;
            let needed: BTreeSet<u64> = (first..=last).collect();
            let blocks = self.ensure_blocks(&needed).await?;
            self.assemble_range(offset, len, &blocks)
        })
    }

    fn read_ranges<'a>(
        &'a self,
        ranges: &'a [(u64, usize)],
    ) -> BoxFuture<'a, Result<Vec<StorageBuffer>>> {
        Box::pin(async move {
            let block_size = self.block_size.get() as u64;
            let mut needed = BTreeSet::new();
            for &(offset, len) in ranges {
                let end = check_storage_range(self.len(), offset, len)?;
                if len > 0 {
                    let first = offset / block_size;
                    let last = (end - 1) / block_size;
                    for block_index in first..=last {
                        needed.insert(block_index);
                    }
                }
            }
            let blocks = self.ensure_blocks(&needed).await?;
            let mut out = Vec::with_capacity(ranges.len());
            for &(offset, len) in ranges {
                out.push(self.assemble_range(offset, len, &blocks)?);
            }
            Ok(out)
        })
    }

    fn storage_kind(&self) -> &'static str {
        "async_block_cache"
    }
}

/// Adapter exposing any synchronous [`Storage`] as an [`AsyncStorage`].
pub struct SyncToAsyncStorage {
    inner: DynStorage,
    policy: CoalescePolicy,
}

impl SyncToAsyncStorage {
    pub fn new(inner: DynStorage, policy: CoalescePolicy) -> Self {
        Self { inner, policy }
    }
}

impl AsyncStorage for SyncToAsyncStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn coalesce_policy(&self) -> CoalescePolicy {
        self.policy
    }

    fn read_range<'a>(&'a self, offset: u64, len: usize) -> BoxFuture<'a, Result<StorageBuffer>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.read_range(offset, len) })
    }

    fn storage_kind(&self) -> &'static str {
        self.inner.storage_kind()
    }
}

/// Adapter exposing any [`AsyncStorage`] to synchronous [`Storage`] readers via [`block_on`].
pub struct AsyncToSyncStorage {
    inner: DynAsyncStorage,
}

impl AsyncToSyncStorage {
    pub fn new(inner: DynAsyncStorage) -> Self {
        Self { inner }
    }
}

impl Storage for AsyncToSyncStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        block_on(self.inner.read_range(offset, len))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        check_storage_range(self.len(), offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        let buf = self.read_range(offset, dst.len())?;
        if buf.len() != dst.len() {
            return Err(Error::UnexpectedEof {
                offset,
                needed: u64::try_from(dst.len()).unwrap_or(u64::MAX),
                available: u64::try_from(buf.len()).unwrap_or(u64::MAX),
            });
        }
        dst.copy_from_slice(buf.as_ref());
        Ok(())
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        if let [(offset, dst)] = ops {
            return self.read_range_into(*offset, dst);
        }
        let total_len = self.len();
        let mut ranges = Vec::with_capacity(ops.len());
        for (offset, dst) in ops.iter() {
            check_storage_range(total_len, *offset, dst.len())?;
            ranges.push((*offset, dst.len()));
        }
        let buffers = block_on(self.inner.read_ranges(&ranges))?;
        if buffers.len() != ops.len() {
            let offset = ops.first().map_or(0, |(off, _)| *off);
            return Err(Error::UnexpectedEof {
                offset,
                needed: u64::try_from(ops.len()).unwrap_or(u64::MAX),
                available: u64::try_from(buffers.len()).unwrap_or(u64::MAX),
            });
        }
        for ((offset, dst), buf) in ops.iter_mut().zip(buffers) {
            if buf.len() != dst.len() {
                return Err(Error::UnexpectedEof {
                    offset: *offset,
                    needed: u64::try_from(dst.len()).unwrap_or(u64::MAX),
                    available: u64::try_from(buf.len()).unwrap_or(u64::MAX),
                });
            }
            dst.copy_from_slice(buf.as_ref());
        }
        Ok(())
    }

    fn storage_kind(&self) -> &'static str {
        self.inner.storage_kind()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Condvar, Mutex as StdMutex};
    use std::time::Duration;

    #[test]
    fn coalescer_merges_overlaps_and_small_gaps_and_respects_caps() {
        let policy = CoalescePolicy {
            max_gap_bytes: 8,
            max_coalesced_bytes: 32,
            max_concurrency: 4,
        };
        let ranges = vec![
            (10, 4),  // 10..14
            (20, 4),  // gap 6 -> merges 10..24
            (12, 6),  // overlaps 12..18 -> already inside
            (40, 4),  // gap 16 -> new group 40..44
            (44, 0),  // empty -> skipped
            (50, 40), // single request > max_coalesced_bytes stays intact
        ];
        let groups = plan_coalesced_ranges(&ranges, 128, policy).unwrap();
        assert_eq!(groups.len(), 3);
        assert_eq!((groups[0].fetch_offset, groups[0].fetch_len), (10, 14));
        assert_eq!(groups[0].slices.len(), 3);
        assert_eq!((groups[1].fetch_offset, groups[1].fetch_len), (40, 4));
        assert_eq!((groups[2].fetch_offset, groups[2].fetch_len), (50, 40));
        assert!(plan_coalesced_ranges(&[(120, 16)], 128, policy).is_err());
    }

    #[test]
    fn async_block_cache_deduplicates_concurrent_single_flight_and_coalesces() {
        let data: Arc<[u8]> = Arc::from((0u8..128).collect::<Vec<_>>());
        let calls = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        let gate_target = Arc::new(AtomicUsize::new(1));
        let rendezvous = Arc::new((StdMutex::new(0usize), Condvar::new()));
        let inner: DynAsyncStorage = Arc::new(AsyncRangeRequestStorage::new(
            data.len() as u64,
            CoalescePolicy {
                max_gap_bytes: 16,
                max_coalesced_bytes: 64,
                max_concurrency: 4,
            },
            {
                let data = Arc::clone(&data);
                let calls = Arc::clone(&calls);
                let in_flight = Arc::clone(&in_flight);
                let peak_in_flight = Arc::clone(&peak_in_flight);
                let gate_target = Arc::clone(&gate_target);
                let rendezvous = Arc::clone(&rendezvous);
                move |offset, len| {
                    let data = Arc::clone(&data);
                    let calls = Arc::clone(&calls);
                    let in_flight = Arc::clone(&in_flight);
                    let peak_in_flight = Arc::clone(&peak_in_flight);
                    let gate_target = Arc::clone(&gate_target);
                    let rendezvous = Arc::clone(&rendezvous);
                    Box::pin(async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        let res = spawn_async(move || {
                            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                            peak_in_flight.fetch_max(cur, Ordering::SeqCst);
                            let target = gate_target.load(Ordering::SeqCst);
                            if target > 1 {
                                let (lock, cv) = &*rendezvous;
                                let mut arrived = lock.lock().unwrap_or_else(|e| e.into_inner());
                                *arrived += 1;
                                cv.notify_all();
                                let _ =
                                    cv.wait_timeout_while(arrived, Duration::from_secs(2), |cnt| {
                                        *cnt < target
                                    });
                            } else {
                                thread::sleep(Duration::from_millis(20));
                            }
                            let start = usize::try_from(offset).unwrap();
                            let slice = data[start..start + len].to_vec();
                            in_flight.fetch_sub(1, Ordering::SeqCst);
                            slice
                        })
                        .await;
                        Ok(res)
                    })
                }
            },
        ));

        let cache = Arc::new(AsyncBlockCacheStorage::new(inner, 16, 4));
        let futs: Vec<BoxFuture<'_, Result<StorageBuffer>>> =
            (0..8).map(|_| cache.read_range(4, 8)).collect();
        let results = block_on(BoundedJoin::new(futs, 8)).unwrap();
        for buf in results {
            assert_eq!(buf.as_ref(), &[4, 5, 6, 7, 8, 9, 10, 11]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(peak_in_flight.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats().misses, 1);

        // Distinct non-adjacent blocks fetched via read_ranges must rendezvous concurrently.
        peak_in_flight.store(0, Ordering::SeqCst);
        gate_target.store(2, Ordering::SeqCst);
        let multi = block_on(cache.read_ranges(&[(64, 4), (112, 4)])).unwrap();
        assert_eq!(multi[0].as_ref(), &[64, 65, 66, 67]);
        assert_eq!(multi[1].as_ref(), &[112, 113, 114, 115]);
        assert!(
            peak_in_flight.load(Ordering::SeqCst) >= 2,
            "expected >= 2 concurrent range fetches, got {}",
            peak_in_flight.load(Ordering::SeqCst)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn async_range_storage_rejects_short_reads() {
        let storage =
            AsyncRangeRequestStorage::new(16, CoalescePolicy::default(), |_offset, _len| {
                Box::pin(async { Ok(vec![1, 2]) })
            });
        let err = match block_on(storage.read_range(0, 8)) {
            Ok(_) => panic!("short read must fail"),
            Err(e) => e,
        };
        assert!(matches!(err, Error::UnexpectedEof { .. }));
    }

    #[test]
    fn spawn_async_propagates_worker_panic_without_deadlock() {
        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                block_on(spawn_async(|| -> u8 {
                    thread::sleep(Duration::from_millis(10));
                    panic!("worker failure");
                }))
            }));
            let _ = tx.send(outcome);
        });
        let outcome = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("spawn_async must wake caller on worker panic");
        let payload = outcome.expect_err("worker panic must propagate to caller");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("worker failure"),
            "unexpected panic payload: {msg}"
        );
    }

    enum MockMultiMode {
        Exact,
        DropLastBuffer,
        ShortenSecondBuffer,
    }

    struct CountingAsyncStorage {
        data: Arc<[u8]>,
        single_calls: AtomicUsize,
        multi_calls: AtomicUsize,
        last_multi_ranges: StdMutex<Vec<(u64, usize)>>,
        mode: MockMultiMode,
    }

    impl CountingAsyncStorage {
        fn new(data: Vec<u8>, mode: MockMultiMode) -> Self {
            Self {
                data: Arc::from(data),
                single_calls: AtomicUsize::new(0),
                multi_calls: AtomicUsize::new(0),
                last_multi_ranges: StdMutex::new(Vec::new()),
                mode,
            }
        }
    }

    impl AsyncStorage for CountingAsyncStorage {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_range<'a>(
            &'a self,
            offset: u64,
            len: usize,
        ) -> BoxFuture<'a, Result<StorageBuffer>> {
            self.single_calls.fetch_add(1, Ordering::SeqCst);
            let data = Arc::clone(&self.data);
            Box::pin(async move {
                check_storage_range(data.len() as u64, offset, len)?;
                let start =
                    usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
                Ok(StorageBuffer::from_vec(data[start..start + len].to_vec()))
            })
        }

        fn read_ranges<'a>(
            &'a self,
            ranges: &'a [(u64, usize)],
        ) -> BoxFuture<'a, Result<Vec<StorageBuffer>>> {
            self.multi_calls.fetch_add(1, Ordering::SeqCst);
            *self.last_multi_ranges.lock().unwrap() = ranges.to_vec();
            let data = Arc::clone(&self.data);
            let owned = ranges.to_vec();
            let mode = match self.mode {
                MockMultiMode::Exact => 0u8,
                MockMultiMode::DropLastBuffer => 1u8,
                MockMultiMode::ShortenSecondBuffer => 2u8,
            };
            Box::pin(async move {
                let mut out = Vec::with_capacity(owned.len());
                for (idx, (offset, len)) in owned.into_iter().enumerate() {
                    check_storage_range(data.len() as u64, offset, len)?;
                    let start =
                        usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
                    let mut slice = data[start..start + len].to_vec();
                    if mode == 2 && idx == 1 && !slice.is_empty() {
                        slice.pop();
                    }
                    out.push(StorageBuffer::from_vec(slice));
                }
                if mode == 1 {
                    out.pop();
                }
                Ok(out)
            })
        }
    }

    #[test]
    fn async_to_sync_read_ranges_into_forwards_multi_range_and_handles_edge_cases() {
        let mock = Arc::new(CountingAsyncStorage::new(
            (0u8..64).collect(),
            MockMultiMode::Exact,
        ));
        let adapter = AsyncToSyncStorage::new(Arc::clone(&mock) as DynAsyncStorage);

        // Empty ops must return Ok without calling the async backend.
        let mut empty_ops: [(u64, &mut [u8]); 0] = [];
        adapter.read_ranges_into(&mut empty_ops).unwrap();
        assert_eq!(mock.single_calls.load(Ordering::SeqCst), 0);
        assert_eq!(mock.multi_calls.load(Ordering::SeqCst), 0);

        // Single-entry ops must forward to read_range_into (no read_ranges call).
        let mut single_dst = [0u8; 4];
        let mut single_ops: [(u64, &mut [u8]); 1] = [(8, &mut single_dst[..])];
        adapter.read_ranges_into(&mut single_ops).unwrap();
        assert_eq!(&single_dst, &[8, 9, 10, 11]);
        assert_eq!(mock.single_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.multi_calls.load(Ordering::SeqCst), 0);

        // Single zero-length in-bounds op must succeed without calling backend.
        let mut zero_dst = [];
        adapter.read_range_into(64, &mut zero_dst).unwrap();
        assert_eq!(mock.single_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.multi_calls.load(Ordering::SeqCst), 0);

        // Single zero-length out-of-bounds op must fail with UnexpectedEof.
        let err = adapter.read_range_into(65, &mut zero_dst).unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }));
        assert_eq!(mock.single_calls.load(Ordering::SeqCst), 1);

        // Multi-range ops must call read_ranges once and read_range zero additional times.
        let mut a = [0u8; 4];
        let mut b = [0u8; 0];
        let mut c = [0u8; 6];
        let mut multi_ops: [(u64, &mut [u8]); 3] =
            [(4, &mut a[..]), (64, &mut b[..]), (40, &mut c[..])];
        adapter.read_ranges_into(&mut multi_ops).unwrap();
        assert_eq!(&a, &[4, 5, 6, 7]);
        assert_eq!(&c, &[40, 41, 42, 43, 44, 45]);
        assert_eq!(mock.single_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.multi_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            *mock.last_multi_ranges.lock().unwrap(),
            vec![(4, 4), (64, 0), (40, 6)]
        );

        // Out-of-bounds zero-length range in multi-range ops must fail before calling backend.
        let mut oob_zero = [];
        let mut oob_ops: [(u64, &mut [u8]); 2] = [(0, &mut a[..]), (65, &mut oob_zero[..])];
        let err = adapter.read_ranges_into(&mut oob_ops).unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }));
        assert_eq!(mock.multi_calls.load(Ordering::SeqCst), 1);

        // Overflowing offset + len must fail with OffsetOutOfBounds before calling backend.
        let mut ovf_ops: [(u64, &mut [u8]); 2] = [(0, &mut a[..]), (u64::MAX, &mut c[..])];
        let err = adapter.read_ranges_into(&mut ovf_ops).unwrap_err();
        assert!(matches!(err, Error::OffsetOutOfBounds(u64::MAX)));
        assert_eq!(mock.multi_calls.load(Ordering::SeqCst), 1);

        // Backend returning fewer buffers than requested must fail with UnexpectedEof.
        let drop_mock = Arc::new(CountingAsyncStorage::new(
            (0u8..64).collect(),
            MockMultiMode::DropLastBuffer,
        ));
        let drop_adapter = AsyncToSyncStorage::new(drop_mock as DynAsyncStorage);
        let mut d0 = [0u8; 4];
        let mut d1 = [0u8; 4];
        let mut drop_ops: [(u64, &mut [u8]); 2] = [(0, &mut d0[..]), (16, &mut d1[..])];
        let err = drop_adapter.read_ranges_into(&mut drop_ops).unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }));

        // Backend returning a short buffer must fail with UnexpectedEof.
        let short_mock = Arc::new(CountingAsyncStorage::new(
            (0u8..64).collect(),
            MockMultiMode::ShortenSecondBuffer,
        ));
        let short_adapter = AsyncToSyncStorage::new(short_mock as DynAsyncStorage);
        let mut s0 = [0u8; 4];
        let mut s1 = [0u8; 4];
        let mut short_ops: [(u64, &mut [u8]); 2] = [(0, &mut s0[..]), (16, &mut s1[..])];
        let err = short_adapter.read_ranges_into(&mut short_ops).unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }));
    }

    #[test]
    fn async_to_sync_read_ranges_into_fetches_concurrently_through_block_cache() {
        let data: Arc<[u8]> = Arc::from((0u8..128).collect::<Vec<_>>());
        let calls = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        let rendezvous = Arc::new((StdMutex::new(0usize), Condvar::new()));
        let inner: DynAsyncStorage = Arc::new(AsyncRangeRequestStorage::new(
            data.len() as u64,
            CoalescePolicy {
                max_gap_bytes: 0,
                max_coalesced_bytes: 16,
                max_concurrency: 4,
            },
            {
                let data = Arc::clone(&data);
                let calls = Arc::clone(&calls);
                let in_flight = Arc::clone(&in_flight);
                let peak_in_flight = Arc::clone(&peak_in_flight);
                let rendezvous = Arc::clone(&rendezvous);
                move |offset, len| {
                    let data = Arc::clone(&data);
                    let calls = Arc::clone(&calls);
                    let in_flight = Arc::clone(&in_flight);
                    let peak_in_flight = Arc::clone(&peak_in_flight);
                    let rendezvous = Arc::clone(&rendezvous);
                    Box::pin(async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        let res = spawn_async(move || {
                            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                            peak_in_flight.fetch_max(cur, Ordering::SeqCst);
                            let (lock, cv) = &*rendezvous;
                            let mut arrived = lock.lock().unwrap_or_else(|e| e.into_inner());
                            *arrived += 1;
                            cv.notify_all();
                            let _ = cv.wait_timeout_while(arrived, Duration::from_secs(2), |cnt| {
                                *cnt < 2
                            });
                            let start = usize::try_from(offset).unwrap();
                            let slice = data[start..start + len].to_vec();
                            in_flight.fetch_sub(1, Ordering::SeqCst);
                            slice
                        })
                        .await;
                        Ok(res)
                    })
                }
            },
        ));

        let cache: DynAsyncStorage = Arc::new(AsyncBlockCacheStorage::new(inner, 16, 8));
        let adapter = AsyncToSyncStorage::new(cache);

        let mut dst0 = [0u8; 4];
        let mut dst1 = [0u8; 4];
        let mut ops: [(u64, &mut [u8]); 2] = [(16, &mut dst0[..]), (96, &mut dst1[..])];
        adapter.read_ranges_into(&mut ops).unwrap();

        assert_eq!(&dst0, &[16, 17, 18, 19]);
        assert_eq!(&dst1, &[96, 97, 98, 99]);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(
            peak_in_flight.load(Ordering::SeqCst) >= 2,
            "expected >= 2 concurrent range fetches through AsyncToSyncStorage, got {}",
            peak_in_flight.load(Ordering::SeqCst)
        );
    }
}
