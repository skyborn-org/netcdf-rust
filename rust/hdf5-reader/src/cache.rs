use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use lru::LruCache;
use parking_lot::Mutex;
use smallvec::SmallVec;

use crate::error::{Error, Result};
use crate::storage::InFlightSignal;

/// Default maximum number of cached chunk slots.
const DEFAULT_MAX_SLOTS: NonZeroUsize = match NonZeroUsize::new(521) {
    Some(v) => v,
    None => NonZeroUsize::MIN,
};

/// Default HDF5 chunk-cache preemption weight (`H5Pset_chunk_cache` `rdcc_w0`).
pub const DEFAULT_CHUNK_CACHE_PREEMPTION: f64 = 0.75;

/// Default slot-count multiplier relative to the number of chunks fitting in
/// the byte budget when auto-sizing a cache.
pub const DEFAULT_CACHE_SLOT_MULTIPLIER: usize = 100;

/// Minimum prime slot count produced by [`ChunkCacheAutoPolicy`].
pub const DEFAULT_MIN_AUTO_CACHE_SLOTS: usize = 521;

/// Configuration parameters for a [`ChunkCache`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkCacheConfig {
    /// Maximum cached bytes of decoded chunk data (`0` disables caching).
    pub max_bytes: usize,
    /// Maximum number of cached chunk slots.
    pub max_slots: usize,
    /// Preemption weight `rdcc_w0` in `[0.0, 1.0]`.
    ///
    /// `0.0` performs strict global LRU eviction; `1.0` always evicts
    /// fully-read chunks before partially-read chunks; intermediate values
    /// bias eviction toward fully-read chunks proportionally.
    pub preemption: f64,
}

impl Default for ChunkCacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: crate::DEFAULT_CHUNK_CACHE_BYTES,
            max_slots: crate::DEFAULT_CHUNK_CACHE_SLOTS,
            preemption: DEFAULT_CHUNK_CACHE_PREEMPTION,
        }
    }
}

/// Tunable policy parameters for [`ChunkCache::auto_size_for_access`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkCacheAutoPolicy {
    /// Multiplier applied to estimated chunks resident in the cache when
    /// choosing the hash-slot table size.
    pub slot_multiplier: usize,
    /// Lower bound for the returned prime slot count.
    pub min_slots: usize,
    /// Preemption weight `rdcc_w0` stored in the returned config.
    pub preemption: f64,
}

impl Default for ChunkCacheAutoPolicy {
    fn default() -> Self {
        Self {
            slot_multiplier: DEFAULT_CACHE_SLOT_MULTIPLIER,
            min_slots: DEFAULT_MIN_AUTO_CACHE_SLOTS,
            preemption: DEFAULT_CHUNK_CACHE_PREEMPTION,
        }
    }
}

fn validate_preemption(preemption: f64) -> Result<f64> {
    if preemption.is_finite() && (0.0..=1.0).contains(&preemption) {
        Ok(preemption)
    } else {
        Err(Error::InvalidData(format!(
            "chunk cache preemption (rdcc_w0) must be finite and within [0.0, 1.0], got {preemption}"
        )))
    }
}

fn next_prime(mut n: usize) -> usize {
    if n <= 2 {
        return 2;
    }
    if n % 2 == 0 {
        n = n.saturating_add(1);
    }
    loop {
        if is_prime(n) {
            return n;
        }
        let Some(next) = n.checked_add(2) else {
            return n;
        };
        n = next;
    }
}

fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n % 2 == 0 || n % 3 == 0 {
        return false;
    }
    let mut d = 5usize;
    while d.checked_mul(d).is_some_and(|sq| sq <= n) {
        if n % d == 0 || n % d.saturating_add(2) == 0 {
            return false;
        }
        let Some(next) = d.checked_add(6) else {
            break;
        };
        d = next;
    }
    true
}

/// Key for the chunk cache: (dataset object header address, chunk offset tuple).
///
/// Uses `SmallVec<[u64; 4]>` to avoid heap allocation for datasets with up to
/// 4 dimensions (the common case for climate/science data).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChunkKey {
    pub dataset_addr: u64,
    pub chunk_offsets: SmallVec<[u64; 4]>,
}

struct CacheEntry {
    data: Arc<Vec<u8>>,
    last_seq: u64,
}

/// LRU cache for decompressed chunks with HDF5 `rdcc_w0` preemption support.
///
/// Thread-safe via `parking_lot::Mutex` (non-poisoning). Values are
/// `Arc<Vec<u8>>` so multiple readers can share the same decompressed chunk data.
pub struct ChunkCache {
    inner: Mutex<ChunkCacheState>,
    max_bytes: AtomicUsize,
    max_slots: AtomicUsize,
}

struct ChunkCacheState {
    partial: LruCache<ChunkKey, CacheEntry>,
    full: LruCache<ChunkKey, CacheEntry>,
    seq: u64,
    max_bytes: usize,
    max_slots: usize,
    preemption: f64,
    current_bytes: usize,
    in_flight: HashMap<ChunkKey, Arc<InFlightSignal>>,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
}

impl ChunkCacheState {
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn total_entries(&self) -> usize {
        self.partial.len().saturating_add(self.full.len())
    }

    fn remove_key(&mut self, key: &ChunkKey) -> Option<(CacheEntry, bool)> {
        if let Some(entry) = self.partial.pop(key) {
            self.current_bytes = self.current_bytes.saturating_sub(entry.data.len());
            return Some((entry, false));
        }
        if let Some(entry) = self.full.pop(key) {
            self.current_bytes = self.current_bytes.saturating_sub(entry.data.len());
            return Some((entry, true));
        }
        None
    }

    fn evict_one(&mut self) -> bool {
        let pick_full = match (self.partial.peek_lru(), self.full.peek_lru()) {
            (None, None) => return false,
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (Some((_, p)), Some((_, f))) => {
                if self.preemption <= 0.0 {
                    f.last_seq < p.last_seq
                } else if self.preemption >= 1.0 {
                    true
                } else {
                    let age_full = self.seq.saturating_sub(f.last_seq) as f64;
                    let age_partial = self.seq.saturating_sub(p.last_seq) as f64;
                    age_full >= (1.0 - self.preemption) * age_partial
                }
            }
        };
        let evicted = if pick_full {
            self.full.pop_lru()
        } else {
            self.partial.pop_lru()
        };
        if let Some((_, entry)) = evicted {
            self.current_bytes = self.current_bytes.saturating_sub(entry.data.len());
            self.evictions = self.evictions.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn evict_to_fit(&mut self, incoming_bytes: usize, reserve_slot: bool) {
        let slot_limit = if reserve_slot {
            self.max_slots.saturating_sub(1)
        } else {
            self.max_slots
        };
        while (self.current_bytes.saturating_add(incoming_bytes) > self.max_bytes
            || self.total_entries() > slot_limit)
            && self.evict_one()
        {}
    }
}

/// Clears an in-flight load and wakes its waiters when dropped, including
/// while unwinding from a panicking loader. Without it a decoder panic left
/// the key registered forever and every later load of that chunk blocked.
/// Waiters then find no cached value and retry the load themselves.
struct InFlightGuard<'a> {
    cache: &'a ChunkCache,
    key: &'a ChunkKey,
    load: &'a InFlightSignal,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.cache.inner.lock();
        state.in_flight.remove(self.key);
        drop(state);
        self.load.notify_all();
    }
}

/// Point-in-time statistics for a [`ChunkCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChunkCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub current_bytes: usize,
    pub entries: usize,
    pub in_flight: usize,
    pub max_bytes: usize,
    pub max_slots: usize,
}

impl ChunkCache {
    /// Create a new chunk cache with the default preemption weight.
    ///
    /// - `max_bytes`: maximum total bytes of decompressed data to cache (default 64 MiB)
    /// - `max_slots`: maximum number of entries (default 521)
    pub fn new(max_bytes: usize, max_slots: usize) -> Self {
        Self::build(max_bytes, max_slots, DEFAULT_CHUNK_CACHE_PREEMPTION)
    }

    /// Create a new chunk cache from a validated [`ChunkCacheConfig`].
    pub fn with_config(config: ChunkCacheConfig) -> Result<Self> {
        let preemption = validate_preemption(config.preemption)?;
        Ok(Self::build(config.max_bytes, config.max_slots, preemption))
    }

    fn build(max_bytes: usize, max_slots: usize, preemption: f64) -> Self {
        let slots = NonZeroUsize::new(max_slots).unwrap_or(DEFAULT_MAX_SLOTS);
        ChunkCache {
            inner: Mutex::new(ChunkCacheState {
                partial: LruCache::unbounded(),
                full: LruCache::unbounded(),
                seq: 0,
                max_bytes,
                max_slots: slots.get(),
                preemption,
                current_bytes: 0,
                in_flight: HashMap::new(),
                hits: 0,
                misses: 0,
                inserts: 0,
                evictions: 0,
            }),
            max_bytes: AtomicUsize::new(max_bytes),
            max_slots: AtomicUsize::new(slots.get()),
        }
    }

    /// Compute a cache configuration tailored to reading along `fastest_axis`
    /// inside `budget_bytes`.
    ///
    /// Sizes the cache to hold at least one chunk row along `fastest_axis`
    /// (clamped to `budget_bytes`) and chooses a prime slot count scaled by
    /// `policy.slot_multiplier`.
    pub fn auto_size_for_access(
        dataset_shape: &[u64],
        chunk_shape: &[u64],
        elem_size: usize,
        fastest_axis: usize,
        budget_bytes: usize,
        policy: ChunkCacheAutoPolicy,
    ) -> Result<ChunkCacheConfig> {
        let preemption = validate_preemption(policy.preemption)?;
        if budget_bytes == 0 || elem_size == 0 || chunk_shape.is_empty() {
            return Ok(ChunkCacheConfig {
                max_bytes: 0,
                max_slots: next_prime(policy.min_slots.max(1)),
                preemption,
            });
        }
        let chunk_elems = chunk_shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
            })
            .unwrap_or(usize::MAX);
        let chunk_bytes = chunk_elems.saturating_mul(elem_size);
        if chunk_bytes == 0 {
            return Ok(ChunkCacheConfig {
                max_bytes: 0,
                max_slots: next_prime(policy.min_slots.max(1)),
                preemption,
            });
        }
        let chunks_along_axis = match (
            dataset_shape.get(fastest_axis),
            chunk_shape.get(fastest_axis),
        ) {
            (Some(&extent), Some(&cd)) if cd > 0 => usize::try_from(extent.div_ceil(cd))
                .unwrap_or(usize::MAX)
                .max(1),
            _ => 1,
        };
        let desired_bytes = chunks_along_axis.saturating_mul(chunk_bytes);
        let max_bytes = desired_bytes.min(budget_bytes);
        let chunks_in_cache = max_bytes.checked_div(chunk_bytes).unwrap_or(0).max(1);
        let raw_slots = chunks_in_cache
            .saturating_mul(policy.slot_multiplier.max(1))
            .max(policy.min_slots.max(1));
        Ok(ChunkCacheConfig {
            max_bytes,
            max_slots: next_prime(raw_slots),
            preemption,
        })
    }

    /// Reconfigure capacity and `rdcc_w0` preemption in place, evicting excess
    /// entries immediately.
    pub fn reconfigure(&self, max_bytes: usize, max_slots: usize, preemption: f64) -> Result<()> {
        let preemption = validate_preemption(preemption)?;
        let slots = NonZeroUsize::new(max_slots).unwrap_or(DEFAULT_MAX_SLOTS);
        let mut state = self.inner.lock();
        state.max_bytes = max_bytes;
        state.max_slots = slots.get();
        state.preemption = preemption;
        self.max_bytes.store(max_bytes, Ordering::Relaxed);
        self.max_slots.store(slots.get(), Ordering::Relaxed);
        if max_bytes == 0 {
            let drained = state.total_entries();
            state.partial.clear();
            state.full.clear();
            state.current_bytes = 0;
            state.evictions = state.evictions.saturating_add(drained as u64);
        } else {
            state.evict_to_fit(0, false);
        }
        Ok(())
    }

    /// Return the active cache configuration.
    pub fn config(&self) -> ChunkCacheConfig {
        let state = self.inner.lock();
        ChunkCacheConfig {
            max_bytes: state.max_bytes,
            max_slots: state.max_slots,
            preemption: state.preemption,
        }
    }

    /// Configured preemption weight (`rdcc_w0`).
    pub fn preemption(&self) -> f64 {
        self.inner.lock().preemption
    }

    /// Configured byte capacity. A cache of zero bytes keeps no chunks: every
    /// load runs directly, without in-flight bookkeeping.
    pub fn capacity_bytes(&self) -> usize {
        self.max_bytes.load(Ordering::Relaxed)
    }

    /// Configured slot capacity.
    pub(crate) fn capacity_slots(&self) -> usize {
        self.max_slots.load(Ordering::Relaxed)
    }

    /// Inspect residency without changing statistics or LRU order.
    pub(crate) fn contains(&self, key: &ChunkKey) -> bool {
        let state = self.inner.lock();
        state.partial.contains(key) || state.full.contains(key)
    }

    /// Mark an already-resident chunk as fully read so `rdcc_w0` preemption
    /// can prioritize evicting it ahead of partially read chunks.
    pub fn mark_fully_read(&self, key: &ChunkKey) {
        let mut state = self.inner.lock();
        if let Some(entry) = state.partial.pop(key) {
            state.full.put(key.clone(), entry);
        }
    }

    /// Get a cached chunk, if present. Promotes the entry in LRU order.
    pub fn get(&self, key: &ChunkKey) -> Option<Arc<Vec<u8>>> {
        let mut state = self.inner.lock();
        let next_seq = state.next_seq();
        if let Some(entry) = state.partial.get_mut(key) {
            entry.last_seq = next_seq;
            let data = Arc::clone(&entry.data);
            state.hits = state.hits.saturating_add(1);
            return Some(data);
        }
        if let Some(entry) = state.full.get_mut(key) {
            entry.last_seq = next_seq;
            let data = Arc::clone(&entry.data);
            state.hits = state.hits.saturating_add(1);
            return Some(data);
        }
        state.misses = state.misses.saturating_add(1);
        None
    }

    /// Insert a chunk into the cache as partially read. Evicts entries if over
    /// capacity according to `rdcc_w0`.
    pub fn insert(&self, key: ChunkKey, data: Vec<u8>) -> Arc<Vec<u8>> {
        self.insert_with_completion(key, data, false)
    }

    /// Insert a chunk into the cache with explicit full-read status for
    /// `rdcc_w0` preemption.
    pub fn insert_with_completion(
        &self,
        key: ChunkKey,
        data: Vec<u8>,
        fully_read: bool,
    ) -> Arc<Vec<u8>> {
        let data_len = data.len();
        let arc = Arc::new(data);

        let mut state = self.inner.lock();
        if state.max_bytes == 0 || data_len > state.max_bytes {
            return arc;
        }

        // Preserve `full` classification on replacement unless caller specifies full.
        let was_full = state
            .remove_key(&key)
            .is_some_and(|(_, prev_full)| prev_full);
        let place_in_full = fully_read || was_full;

        state.evict_to_fit(data_len, true);
        let last_seq = state.next_seq();
        state.current_bytes = state.current_bytes.saturating_add(data_len);
        state.inserts = state.inserts.saturating_add(1);
        let entry = CacheEntry {
            data: Arc::clone(&arc),
            last_seq,
        };
        if place_in_full {
            state.full.put(key, entry);
        } else {
            state.partial.put(key, entry);
        }

        arc
    }

    /// Return a cached chunk or compute it once across concurrent callers.
    pub fn get_or_insert_with<F>(&self, key: ChunkKey, load: F) -> Result<Arc<Vec<u8>>>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        if self.capacity_bytes() == 0 {
            return load().map(Arc::new);
        }
        loop {
            let in_flight = {
                let mut state = self.inner.lock();
                if state.max_bytes == 0 {
                    drop(state);
                    return load().map(Arc::new);
                }
                let next_seq = state.next_seq();
                if let Some(entry) = state.partial.get_mut(&key) {
                    entry.last_seq = next_seq;
                    let data = Arc::clone(&entry.data);
                    state.hits = state.hits.saturating_add(1);
                    return Ok(data);
                }
                if let Some(entry) = state.full.get_mut(&key) {
                    entry.last_seq = next_seq;
                    let data = Arc::clone(&entry.data);
                    state.hits = state.hits.saturating_add(1);
                    return Ok(data);
                }
                state.misses = state.misses.saturating_add(1);

                if let Some(in_flight) = state.in_flight.get(&key) {
                    Arc::clone(in_flight)
                } else {
                    let in_flight = Arc::new(InFlightSignal::new());
                    state.in_flight.insert(key.clone(), Arc::clone(&in_flight));
                    drop(state);

                    let guard = InFlightGuard {
                        cache: self,
                        key: &key,
                        load: &in_flight,
                    };
                    let result = load().map(|data| self.insert(key.clone(), data));
                    drop(guard);

                    return result;
                }
            };

            in_flight.wait();
        }
    }

    /// Return current cache statistics.
    pub fn stats(&self) -> ChunkCacheStats {
        let state = self.inner.lock();
        ChunkCacheStats {
            hits: state.hits,
            misses: state.misses,
            inserts: state.inserts,
            evictions: state.evictions,
            current_bytes: state.current_bytes,
            entries: state.total_entries(),
            in_flight: state.in_flight.len(),
            max_bytes: state.max_bytes,
            max_slots: state.max_slots,
        }
    }
}

impl Default for ChunkCache {
    fn default() -> Self {
        Self::new(
            crate::DEFAULT_CHUNK_CACHE_BYTES,
            crate::DEFAULT_CHUNK_CACHE_SLOTS,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn panic_key() -> ChunkKey {
        ChunkKey {
            dataset_addr: 42,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        }
    }

    #[test]
    fn panicking_loader_does_not_leak_its_in_flight_entry() {
        let cache = Arc::new(ChunkCache::new(1 << 20, 16));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = cache.get_or_insert_with(panic_key(), || panic!("decoder panic"));
        }));
        assert!(panicked.is_err());
        assert_eq!(cache.stats().in_flight, 0);

        // A later load of the same chunk runs instead of waiting forever.
        let (tx, rx) = std::sync::mpsc::channel();
        let c2 = Arc::clone(&cache);
        std::thread::spawn(move || {
            let _ = tx.send(c2.get_or_insert_with(panic_key(), || Ok(vec![1, 2, 3])));
        });
        let loaded = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("second load must not block on the leaked entry")
            .unwrap();
        assert_eq!(*loaded, vec![1, 2, 3]);
    }

    #[test]
    fn waiter_on_a_panicking_load_retries_it() {
        let cache = Arc::new(ChunkCache::new(1 << 20, 16));
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let loader = {
            let cache = Arc::clone(&cache);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = cache.get_or_insert_with(panic_key(), || {
                        started_tx.send(()).unwrap();
                        go_rx.recv().unwrap();
                        panic!("decoder panic")
                    });
                }))
                .is_err()
            })
        };
        started_rx.recv().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = {
            let cache = Arc::clone(&cache);
            std::thread::spawn(move || {
                let _ = tx.send(cache.get_or_insert_with(panic_key(), || Ok(vec![7])));
            })
        };
        // Let the waiter block on the in-flight entry, then fail the load.
        std::thread::sleep(std::time::Duration::from_millis(50));
        go_tx.send(()).unwrap();
        assert!(loader.join().unwrap());
        let loaded = rx
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("waiter must be released when the loader panics")
            .unwrap();
        assert_eq!(*loaded, vec![7]);
        waiter.join().unwrap();
        assert_eq!(cache.stats().in_flight, 0);
    }

    #[test]
    fn cache_insert_and_get() {
        let cache = ChunkCache::new(1024, 10);
        let key = ChunkKey {
            dataset_addr: 100,
            chunk_offsets: SmallVec::from_vec(vec![0, 0]),
        };
        cache.insert(key.clone(), vec![1, 2, 3]);
        let val = cache.get(&key).unwrap();
        assert_eq!(&**val, &[1, 2, 3]);
    }

    #[test]
    fn cache_eviction() {
        let cache = ChunkCache::new(10, 10); // 10 bytes max
        for i in 0..5 {
            let key = ChunkKey {
                dataset_addr: 100,
                chunk_offsets: SmallVec::from_vec(vec![i]),
            };
            cache.insert(key, vec![0; 4]); // 4 bytes each
        }
        // Should have evicted older entries to stay under 10 bytes
        // At most 2 entries of 4 bytes each = 8 bytes
        let first_key = ChunkKey {
            dataset_addr: 100,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };
        assert!(cache.get(&first_key).is_none()); // should be evicted
    }

    #[test]
    fn cache_disabled_bypasses_storage() {
        let cache = ChunkCache::new(0, 10);
        let key = ChunkKey {
            dataset_addr: 100,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };
        cache.insert(key.clone(), vec![1, 2, 3]);
        assert!(cache.get(&key).is_none());
    }

    #[test]
    fn cache_promotes_on_get() {
        // Verify that get() promotes entries in LRU order (the bug fix).
        let cache = ChunkCache::new(12, 10); // room for 3 entries of 4 bytes
        let key_a = ChunkKey {
            dataset_addr: 1,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };
        let key_b = ChunkKey {
            dataset_addr: 2,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };
        let key_c = ChunkKey {
            dataset_addr: 3,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };

        cache.insert(key_a.clone(), vec![0; 4]); // LRU order: a
        cache.insert(key_b.clone(), vec![0; 4]); // LRU order: a, b
        cache.insert(key_c.clone(), vec![0; 4]); // LRU order: a, b, c

        // Access key_a to promote it
        assert!(cache.get(&key_a).is_some()); // LRU order: b, c, a

        // Insert a new entry that forces eviction
        let key_d = ChunkKey {
            dataset_addr: 4,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };
        cache.insert(key_d, vec![0; 4]); // Should evict b (LRU)

        assert!(cache.get(&key_a).is_some()); // a was promoted, should survive
        assert!(cache.get(&key_b).is_none()); // b was LRU, should be evicted
    }

    #[test]
    fn cache_replacement_updates_accounting() {
        let cache = ChunkCache::new(8, 10);
        let key = ChunkKey {
            dataset_addr: 100,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };

        cache.insert(key.clone(), vec![1, 2, 3, 4]);
        cache.insert(key.clone(), vec![5, 6]);

        let other = ChunkKey {
            dataset_addr: 100,
            chunk_offsets: SmallVec::from_vec(vec![1]),
        };
        cache.insert(other.clone(), vec![7, 8, 9, 10]);

        assert_eq!(&**cache.get(&key).unwrap(), &[5, 6]);
        assert!(cache.get(&other).is_some());
    }

    #[test]
    fn cache_get_or_insert_with_deduplicates_concurrent_loads() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = Arc::new(ChunkCache::new(1024, 10));
        let key = ChunkKey {
            dataset_addr: 100,
            chunk_offsets: SmallVec::from_vec(vec![0, 0]),
        };
        let load_count = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..8 {
                let cache = Arc::clone(&cache);
                let key = key.clone();
                let load_count = Arc::clone(&load_count);
                scope.spawn(move || {
                    let value = cache
                        .get_or_insert_with(key, || {
                            load_count.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(10));
                            Ok(vec![1, 2, 3, 4])
                        })
                        .unwrap();
                    assert_eq!(&*value, &[1, 2, 3, 4]);
                });
            }
        });

        assert_eq!(load_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cache_stats_track_hits_misses_and_evictions() {
        let cache = ChunkCache::new(8, 2);
        let key_a = ChunkKey {
            dataset_addr: 1,
            chunk_offsets: SmallVec::from_vec(vec![0]),
        };
        let key_b = ChunkKey {
            dataset_addr: 1,
            chunk_offsets: SmallVec::from_vec(vec![1]),
        };
        let key_c = ChunkKey {
            dataset_addr: 1,
            chunk_offsets: SmallVec::from_vec(vec![2]),
        };

        assert!(cache.get(&key_a).is_none());
        cache.insert(key_a.clone(), vec![1, 2, 3, 4]);
        assert!(cache.get(&key_a).is_some());
        cache.insert(key_b, vec![5, 6, 7, 8]);
        cache.insert(key_c, vec![9, 10, 11, 12]);

        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.inserts, 3);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.current_bytes, 8);
        assert_eq!(stats.max_bytes, 8);
        assert_eq!(stats.max_slots, 2);
    }

    fn key(n: u64) -> ChunkKey {
        ChunkKey {
            dataset_addr: 7,
            chunk_offsets: SmallVec::from_vec(vec![n]),
        }
    }

    #[test]
    fn slot_eviction_releases_bytes() {
        // Byte budget is far above the total, so only the slot limit evicts.
        let cache = ChunkCache::new(1 << 20, 4);
        for n in 0..32 {
            cache.insert(key(n), vec![0u8; 16]);
        }
        let stats = cache.stats();
        assert_eq!(stats.entries, 4);
        assert_eq!(stats.current_bytes, 4 * 16);
        assert_eq!(stats.evictions, 28);
    }

    #[test]
    fn reinserting_same_key_does_not_leak_bytes() {
        let cache = ChunkCache::new(1 << 20, 4);
        for _ in 0..10 {
            cache.insert(key(1), vec![0u8; 16]);
        }
        let stats = cache.stats();
        assert_eq!(stats.entries, 1);
        assert_eq!(stats.current_bytes, 16);
    }
}
