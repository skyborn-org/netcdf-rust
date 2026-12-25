use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use lru::LruCache;
use parking_lot::{Mutex, RwLock};
use smallvec::SmallVec;

use crate::error::{Error, Result};
use crate::storage::InFlightSignal;

/// Default byte capacity of the process-level [`SharedChunkCache`] (64 MiB).
pub const DEFAULT_SHARED_CHUNK_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum slot count of the process-level [`SharedChunkCache`].
pub const DEFAULT_SHARED_CHUNK_CACHE_SLOTS: usize = 2048;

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

/// Default number of independent mutex shards used for caches large enough
/// that parallel chunk hits benefit from lock striping.
pub const DEFAULT_CACHE_SHARDS: usize = 16;

/// Default minimum byte budget before [`ChunkCache`] enables lock striping.
pub const DEFAULT_SHARDED_MIN_BYTES: usize = 64 * 1024;

/// Default minimum slot count before [`ChunkCache`] enables lock striping.
pub const DEFAULT_SHARDED_MIN_SLOTS: usize = 64;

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
    /// Number of independent mutex shards (power of two `>= 1`) when the
    /// sharding thresholds below are met.
    pub shard_count: usize,
    /// Minimum `max_bytes` required to enable multi-shard lock striping.
    pub sharded_min_bytes: usize,
    /// Minimum `max_slots` required to enable multi-shard lock striping.
    pub sharded_min_slots: usize,
}

impl Default for ChunkCacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: crate::DEFAULT_CHUNK_CACHE_BYTES,
            max_slots: crate::DEFAULT_CHUNK_CACHE_SLOTS,
            preemption: DEFAULT_CHUNK_CACHE_PREEMPTION,
            shard_count: DEFAULT_CACHE_SHARDS,
            sharded_min_bytes: DEFAULT_SHARDED_MIN_BYTES,
            sharded_min_slots: DEFAULT_SHARDED_MIN_SLOTS,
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

fn validate_shard_count(shard_count: usize) -> Result<usize> {
    if shard_count >= 1 && shard_count.is_power_of_two() {
        Ok(shard_count)
    } else {
        Err(Error::InvalidData(format!(
            "chunk cache shard_count must be a power of two >= 1, got {shard_count}"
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

fn hash_chunk_key(key: &ChunkKey) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for byte in key.dataset_addr.to_le_bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &offset in &key.chunk_offsets {
        for byte in offset.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    // SplitMix64 finalizer so sequential chunk offsets spread evenly across power-of-two shards.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// LRU cache for decompressed chunks with HDF5 `rdcc_w0` preemption support.
///
/// Thread-safe via sharded `parking_lot::Mutex` (non-poisoning). Small caches
/// keep a single shard for strict global LRU/`rdcc_w0` ordering; caches of at
/// least 64 KiB and 64 slots stripe across 16 shards so parallel chunk hits
/// do not serialize on one lock. Values are `Arc<Vec<u8>>` so multiple readers
/// share decompressed chunk data without copying.
#[derive(Debug, Clone, Copy)]
struct ActiveCacheConfig {
    max_bytes: usize,
    max_slots: usize,
    preemption: f64,
}

pub struct ChunkCache {
    shards: Box<[Mutex<ChunkCacheShard>]>,
    shard_count: usize,
    sharded_min_bytes: usize,
    sharded_min_slots: usize,
    /// Read-only mirror of `config.max_bytes` on the hit path so sharded lookups
    /// avoid taking `config.read()` RMWs on a shared cache line.
    max_bytes_fast: AtomicUsize,
    config: RwLock<ActiveCacheConfig>,
    seq: AtomicU64,
    current_bytes: AtomicUsize,
    entries: AtomicUsize,
    evict_cursor: AtomicUsize,
}

struct ChunkCacheShard {
    partial: LruCache<ChunkKey, CacheEntry>,
    full: LruCache<ChunkKey, CacheEntry>,
    current_bytes: usize,
    in_flight: HashMap<ChunkKey, Arc<InFlightSignal>>,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
}

impl ChunkCacheShard {
    fn new() -> Self {
        Self {
            partial: LruCache::unbounded(),
            full: LruCache::unbounded(),
            current_bytes: 0,
            in_flight: HashMap::new(),
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
        }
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

    fn lookup_hit(&mut self, key: &ChunkKey, next_seq: u64) -> Option<Arc<Vec<u8>>> {
        if let Some(entry) = self.partial.get_mut(key) {
            entry.last_seq = next_seq;
            let data = Arc::clone(&entry.data);
            self.hits = self.hits.saturating_add(1);
            return Some(data);
        }
        if let Some(entry) = self.full.get_mut(key) {
            entry.last_seq = next_seq;
            let data = Arc::clone(&entry.data);
            self.hits = self.hits.saturating_add(1);
            return Some(data);
        }
        None
    }

    fn peek_evictable<'a>(
        queue: &'a LruCache<ChunkKey, CacheEntry>,
        protected: Option<&ChunkKey>,
    ) -> Option<(&'a ChunkKey, &'a CacheEntry)> {
        let lru = queue.peek_lru()?;
        if protected != Some(lru.0) {
            return Some(lru);
        }
        queue.iter().rev().find(|(k, _)| protected != Some(*k))
    }

    fn pop_evictable(
        queue: &mut LruCache<ChunkKey, CacheEntry>,
        protected: Option<&ChunkKey>,
    ) -> Option<(ChunkKey, CacheEntry)> {
        let lru_is_protected = queue.peek_lru().is_some_and(|(k, _)| protected == Some(k));
        if !lru_is_protected {
            return queue.pop_lru();
        }
        let victim = queue
            .iter()
            .rev()
            .find(|(k, _)| protected != Some(*k))
            .map(|(k, _)| k.clone())?;
        queue.pop_entry(&victim)
    }

    fn evict_one(
        &mut self,
        now_seq: u64,
        preemption: f64,
        protected: Option<&ChunkKey>,
    ) -> Option<usize> {
        let partial_lru = Self::peek_evictable(&self.partial, protected);
        let full_lru = Self::peek_evictable(&self.full, protected);
        let pick_full = match (partial_lru, full_lru) {
            (None, None) => return None,
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (Some((_, p)), Some((_, f))) => {
                if preemption <= 0.0 {
                    f.last_seq < p.last_seq
                } else if preemption >= 1.0 {
                    true
                } else {
                    let age_full = now_seq.saturating_sub(f.last_seq) as f64;
                    let age_partial = now_seq.saturating_sub(p.last_seq) as f64;
                    age_full >= (1.0 - preemption) * age_partial
                }
            }
        };
        let evicted = if pick_full {
            Self::pop_evictable(&mut self.full, protected)
        } else {
            Self::pop_evictable(&mut self.partial, protected)
        };
        evicted.map(|(_, entry)| {
            let len = entry.data.len();
            self.current_bytes = self.current_bytes.saturating_sub(len);
            self.evictions = self.evictions.saturating_add(1);
            len
        })
    }
}

/// Clears an in-flight load and wakes its waiters when dropped, including
/// while unwinding from a panicking loader. Without it a decoder panic left
/// the key registered forever and every later load of that chunk blocked.
/// Waiters then find no cached value and retry the load themselves.
struct InFlightGuard<'a> {
    cache: &'a ChunkCache,
    shard_idx: usize,
    key: &'a ChunkKey,
    load: &'a InFlightSignal,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut shard = self.cache.shards[self.shard_idx].lock();
        shard.in_flight.remove(self.key);
        drop(shard);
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
        Self::build(ChunkCacheConfig {
            max_bytes,
            max_slots,
            ..ChunkCacheConfig::default()
        })
    }

    /// Create a new chunk cache from a validated [`ChunkCacheConfig`].
    pub fn with_config(config: ChunkCacheConfig) -> Result<Self> {
        let preemption = validate_preemption(config.preemption)?;
        let shard_count = validate_shard_count(config.shard_count)?;
        Ok(Self::build(ChunkCacheConfig {
            preemption,
            shard_count,
            ..config
        }))
    }

    fn build(config: ChunkCacheConfig) -> Self {
        let slots = NonZeroUsize::new(config.max_slots).unwrap_or(DEFAULT_MAX_SLOTS);
        let num_shards = if config.max_bytes >= config.sharded_min_bytes
            && slots.get() >= config.sharded_min_slots
        {
            config.shard_count
        } else {
            1
        };
        let shards = (0..num_shards)
            .map(|_| Mutex::new(ChunkCacheShard::new()))
            .collect();
        ChunkCache {
            shards,
            shard_count: config.shard_count,
            sharded_min_bytes: config.sharded_min_bytes,
            sharded_min_slots: config.sharded_min_slots,
            max_bytes_fast: AtomicUsize::new(config.max_bytes),
            config: RwLock::new(ActiveCacheConfig {
                max_bytes: config.max_bytes,
                max_slots: slots.get(),
                preemption: config.preemption,
            }),
            seq: AtomicU64::new(0),
            current_bytes: AtomicUsize::new(0),
            entries: AtomicUsize::new(0),
            evict_cursor: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn shard_index(&self, key: &ChunkKey) -> usize {
        if self.shards.len() == 1 {
            0
        } else {
            (hash_chunk_key(key) as usize) & (self.shards.len() - 1)
        }
    }

    #[inline]
    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    fn record_eviction(&self, bytes: usize) {
        self.current_bytes.fetch_sub(bytes, Ordering::AcqRel);
        self.entries.fetch_sub(1, Ordering::AcqRel);
    }

    fn evict_over_budget(
        &self,
        origin_shard: usize,
        protected: Option<&ChunkKey>,
        cfg: ActiveCacheConfig,
    ) {
        let max_bytes = cfg.max_bytes;
        let max_slots = cfg.max_slots;
        let preemption = cfg.preemption;
        let n = self.shards.len();
        if n == 1 {
            let mut shard = self.shards[0].lock();
            while self.current_bytes.load(Ordering::Acquire) > max_bytes
                || self.entries.load(Ordering::Acquire) > max_slots
            {
                let now_seq = self.seq.load(Ordering::Relaxed);
                let Some(freed) = shard.evict_one(now_seq, preemption, protected) else {
                    break;
                };
                self.record_eviction(freed);
            }
            return;
        }
        // Two-pass sweep: prefer uncontended shards via `try_lock`, then block if still over budget.
        let mut made_progress = true;
        while made_progress
            && (self.current_bytes.load(Ordering::Acquire) > max_bytes
                || self.entries.load(Ordering::Acquire) > max_slots)
        {
            made_progress = false;
            let start = self.evict_cursor.fetch_add(1, Ordering::Relaxed) & (n - 1);
            for pass in 0..2 {
                for offset in 0..n {
                    if self.current_bytes.load(Ordering::Acquire) <= max_bytes
                        && self.entries.load(Ordering::Acquire) <= max_slots
                    {
                        return;
                    }
                    let idx = (start + offset) & (n - 1);
                    let guard = if pass == 0 {
                        match self.shards[idx].try_lock() {
                            Some(g) => g,
                            None => continue,
                        }
                    } else {
                        self.shards[idx].lock()
                    };
                    let mut shard = guard;
                    let prot = if idx == origin_shard { protected } else { None };
                    let now_seq = self.seq.load(Ordering::Relaxed);
                    if let Some(freed) = shard.evict_one(now_seq, preemption, prot) {
                        self.record_eviction(freed);
                        made_progress = true;
                        break;
                    }
                }
                if made_progress {
                    break;
                }
            }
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
                ..ChunkCacheConfig::default()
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
                ..ChunkCacheConfig::default()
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
            ..ChunkCacheConfig::default()
        })
    }

    /// Reconfigure capacity and `rdcc_w0` preemption in place, evicting excess
    /// entries immediately.
    pub fn reconfigure(&self, max_bytes: usize, max_slots: usize, preemption: f64) -> Result<()> {
        let preemption = validate_preemption(preemption)?;
        let slots = NonZeroUsize::new(max_slots).unwrap_or(DEFAULT_MAX_SLOTS);
        // Lock ordering invariant: always acquire `config` before any shard mutex.
        let next = ActiveCacheConfig {
            max_bytes,
            max_slots: slots.get(),
            preemption,
        };
        let mut cfg = self.config.write();
        *cfg = next;
        self.max_bytes_fast.store(max_bytes, Ordering::Release);
        if max_bytes == 0 {
            for shard in &*self.shards {
                let mut state = shard.lock();
                let drained = state.total_entries();
                let freed = state.current_bytes;
                state.partial.clear();
                state.full.clear();
                state.current_bytes = 0;
                state.evictions = state.evictions.saturating_add(drained as u64);
                self.current_bytes.fetch_sub(freed, Ordering::AcqRel);
                self.entries.fetch_sub(drained, Ordering::AcqRel);
            }
        } else {
            self.evict_over_budget(usize::MAX, None, next);
        }
        Ok(())
    }

    /// Return the active cache configuration.
    pub fn config(&self) -> ChunkCacheConfig {
        let cfg = *self.config.read();
        ChunkCacheConfig {
            max_bytes: cfg.max_bytes,
            max_slots: cfg.max_slots,
            preemption: cfg.preemption,
            shard_count: self.shard_count,
            sharded_min_bytes: self.sharded_min_bytes,
            sharded_min_slots: self.sharded_min_slots,
        }
    }

    /// Configured preemption weight (`rdcc_w0`).
    pub fn preemption(&self) -> f64 {
        self.config.read().preemption
    }

    /// Configured byte capacity. A cache of zero bytes keeps no chunks: every
    /// load runs directly, without in-flight bookkeeping.
    pub fn capacity_bytes(&self) -> usize {
        self.max_bytes_fast.load(Ordering::Acquire)
    }

    /// Configured slot capacity.
    pub(crate) fn capacity_slots(&self) -> usize {
        self.config.read().max_slots
    }

    /// Inspect residency without changing statistics or LRU order.
    #[cfg(feature = "rayon")]
    pub(crate) fn contains(&self, key: &ChunkKey) -> bool {
        let state = self.shards[self.shard_index(key)].lock();
        state.partial.contains(key) || state.full.contains(key)
    }

    /// Mark an already-resident chunk as fully read so `rdcc_w0` preemption
    /// can prioritize evicting it ahead of partially read chunks.
    pub fn mark_fully_read(&self, key: &ChunkKey) {
        let mut state = self.shards[self.shard_index(key)].lock();
        if let Some(entry) = state.partial.pop(key) {
            state.full.put(key.clone(), entry);
        }
    }

    /// Return a cached chunk and promote it on hit without recording a miss.
    pub(crate) fn get_hit_only(&self, key: &ChunkKey) -> Option<Arc<Vec<u8>>> {
        let mut state = self.shards[self.shard_index(key)].lock();
        let next_seq = self.next_seq();
        state.lookup_hit(key, next_seq)
    }

    /// Get a cached chunk, if present. Promotes the entry in LRU order.
    pub fn get(&self, key: &ChunkKey) -> Option<Arc<Vec<u8>>> {
        let mut state = self.shards[self.shard_index(key)].lock();
        let next_seq = self.next_seq();
        if let Some(data) = state.lookup_hit(key, next_seq) {
            return Some(data);
        }
        state.misses = state.misses.saturating_add(1);
        None
    }

    /// Insert a chunk into the cache as partially read. Evicts entries if over
    /// capacity according to `rdcc_w0`.
    pub fn insert(&self, key: ChunkKey, data: Vec<u8>) -> Arc<Vec<u8>> {
        self.insert_arc_with_completion(key, Arc::new(data), false)
    }

    /// Insert a pre-wrapped `Arc<Vec<u8>>` into the cache without copying.
    pub(crate) fn insert_arc(&self, key: ChunkKey, arc: Arc<Vec<u8>>) -> Arc<Vec<u8>> {
        self.insert_arc_with_completion(key, arc, false)
    }

    /// Insert a chunk into the cache with explicit full-read status for
    /// `rdcc_w0` preemption.
    pub fn insert_with_completion(
        &self,
        key: ChunkKey,
        data: Vec<u8>,
        fully_read: bool,
    ) -> Arc<Vec<u8>> {
        self.insert_arc_with_completion(key, Arc::new(data), fully_read)
    }

    fn insert_arc_with_completion(
        &self,
        key: ChunkKey,
        arc: Arc<Vec<u8>>,
        fully_read: bool,
    ) -> Arc<Vec<u8>> {
        let data_len = arc.len();
        let shard_idx = self.shard_index(&key);
        // Hold a shared read guard across insertion and eviction so `reconfigure`
        // cannot shrink limits between the capacity check and the atomic counter update.
        let cfg_guard = self.config.read();
        let cfg = *cfg_guard;
        let cur_max = cfg.max_bytes;
        let max_slots = cfg.max_slots;
        let preemption = cfg.preemption;
        if cur_max == 0 || data_len > cur_max {
            return arc;
        }

        let (need_global_evict, protected_key) = {
            let mut state = self.shards[shard_idx].lock();
            // Preserve `full` classification on replacement unless caller specifies full.
            let was_full = if let Some((prev, prev_full)) = state.remove_key(&key) {
                self.record_eviction(prev.data.len());
                prev_full
            } else {
                false
            };
            let place_in_full = fully_read || was_full;

            if self.shards.len() == 1 {
                let slot_limit = max_slots.saturating_sub(1);
                while self
                    .current_bytes
                    .load(Ordering::Acquire)
                    .saturating_add(data_len)
                    > cur_max
                    || self.entries.load(Ordering::Acquire) > slot_limit
                {
                    let now_seq = self.seq.load(Ordering::Relaxed);
                    let Some(freed) = state.evict_one(now_seq, preemption, None) else {
                        break;
                    };
                    self.record_eviction(freed);
                }
            }

            let last_seq = self.next_seq();
            state.current_bytes = state.current_bytes.saturating_add(data_len);
            state.inserts = state.inserts.saturating_add(1);
            self.current_bytes.fetch_add(data_len, Ordering::AcqRel);
            self.entries.fetch_add(1, Ordering::AcqRel);
            let entry = CacheEntry {
                data: Arc::clone(&arc),
                last_seq,
            };
            let prot = if self.shards.len() > 1 {
                Some(key.clone())
            } else {
                None
            };
            if place_in_full {
                state.full.put(key, entry);
            } else {
                state.partial.put(key, entry);
            }

            let over = self.current_bytes.load(Ordering::Acquire) > cur_max
                || self.entries.load(Ordering::Acquire) > max_slots;
            if over && self.shards.len() > 1 {
                let fair_bytes = cur_max / self.shards.len();
                let fair_slots = max_slots / self.shards.len();
                while (self.current_bytes.load(Ordering::Acquire) > cur_max
                    || self.entries.load(Ordering::Acquire) > max_slots)
                    && (state.current_bytes > fair_bytes || state.total_entries() > fair_slots)
                {
                    let now_seq = self.seq.load(Ordering::Relaxed);
                    let Some(freed) = state.evict_one(now_seq, preemption, prot.as_ref()) else {
                        break;
                    };
                    self.record_eviction(freed);
                }
            }
            let still_over = self.shards.len() > 1
                && (self.current_bytes.load(Ordering::Acquire) > cur_max
                    || self.entries.load(Ordering::Acquire) > max_slots);
            (still_over, prot)
        };

        if need_global_evict {
            self.evict_over_budget(shard_idx, protected_key.as_ref(), cfg);
        }

        drop(cfg_guard);
        arc
    }

    /// Return a cached chunk or compute it once across concurrent callers.
    pub fn get_or_insert_with<F>(&self, key: ChunkKey, load: F) -> Result<Arc<Vec<u8>>>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        let mut slot = Some(load);
        self.get_or_insert_arc_dyn(key, &mut || {
            let Some(f) = slot.take() else {
                return Err(Error::InvalidData("chunk loader invoked twice".into()));
            };
            f().map(Arc::new)
        })
    }

    /// Return a cached chunk or compute an `Arc<Vec<u8>>` once across concurrent callers.
    pub(crate) fn get_or_insert_arc_with<F>(&self, key: ChunkKey, load: F) -> Result<Arc<Vec<u8>>>
    where
        F: FnOnce() -> Result<Arc<Vec<u8>>>,
    {
        let mut slot = Some(load);
        self.get_or_insert_arc_dyn(key, &mut || {
            let Some(f) = slot.take() else {
                return Err(Error::InvalidData("chunk loader invoked twice".into()));
            };
            f()
        })
    }

    #[inline(never)]
    fn get_or_insert_arc_dyn(
        &self,
        key: ChunkKey,
        load: &mut dyn FnMut() -> Result<Arc<Vec<u8>>>,
    ) -> Result<Arc<Vec<u8>>> {
        if self.max_bytes_fast.load(Ordering::Acquire) == 0 {
            return load();
        }
        let shard_idx = self.shard_index(&key);
        loop {
            let in_flight = {
                let mut state = self.shards[shard_idx].lock();
                if self.max_bytes_fast.load(Ordering::Acquire) == 0 {
                    drop(state);
                    return load();
                }
                let next_seq = self.next_seq();
                if let Some(data) = state.lookup_hit(&key, next_seq) {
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
                        shard_idx,
                        key: &key,
                        load: &in_flight,
                    };
                    let result = load().map(|data| self.insert_arc(key.clone(), data));
                    drop(guard);

                    return result;
                }
            };

            in_flight.wait();
        }
    }

    /// Remove all cached chunks without altering configured capacity.
    #[inline(never)]
    pub fn clear(&self) {
        let _cfg = self.config.read();
        for shard in &*self.shards {
            let mut state = shard.lock();
            let drained = state.total_entries();
            let freed = state.current_bytes;
            state.partial.clear();
            state.full.clear();
            state.current_bytes = 0;
            state.evictions = state.evictions.saturating_add(drained as u64);
            self.current_bytes.fetch_sub(freed, Ordering::AcqRel);
            self.entries.fetch_sub(drained, Ordering::AcqRel);
        }
    }

    /// Remove all cached chunks whose key matches `predicate`, returning the count removed.
    #[inline(never)]
    pub(crate) fn remove_matching(&self, predicate: &dyn Fn(&ChunkKey) -> bool) -> usize {
        let _cfg = self.config.read();
        let mut removed = 0usize;
        for shard in &*self.shards {
            let mut state = shard.lock();
            let doomed: Vec<ChunkKey> = state
                .partial
                .iter()
                .chain(state.full.iter())
                .filter(|(k, _)| predicate(k))
                .map(|(k, _)| k.clone())
                .collect();
            for key in doomed {
                if let Some((entry, _)) = state.remove_key(&key) {
                    self.record_eviction(entry.data.len());
                    state.evictions = state.evictions.saturating_add(1);
                    removed = removed.saturating_add(1);
                }
            }
        }
        removed
    }

    /// Return current cache statistics.
    pub fn stats(&self) -> ChunkCacheStats {
        let cfg = self.config.read();
        let mut stats = ChunkCacheStats {
            max_bytes: cfg.max_bytes,
            max_slots: cfg.max_slots,
            ..ChunkCacheStats::default()
        };
        for shard in &*self.shards {
            let state = shard.lock();
            stats.hits = stats.hits.saturating_add(state.hits);
            stats.misses = stats.misses.saturating_add(state.misses);
            stats.inserts = stats.inserts.saturating_add(state.inserts);
            stats.evictions = stats.evictions.saturating_add(state.evictions);
            stats.current_bytes = stats.current_bytes.saturating_add(state.current_bytes);
            stats.entries = stats.entries.saturating_add(state.total_entries());
            stats.in_flight = stats.in_flight.saturating_add(state.in_flight.len());
        }
        stats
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

/// Stable file identity and modification fingerprint for cross-handle chunk caching.
///
/// Captures `(dev, ino, size, mtime_secs, mtime_nanos)` from the open-time OS
/// metadata snapshot so replaced, truncated, or modified files never collide
/// with stale entries in [`SharedChunkCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SharedFileIdentity {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_secs: i64,
    pub mtime_nanos: u32,
}

impl SharedFileIdentity {
    /// Construct a [`SharedFileIdentity`] from an open-time [`io_guard::FileSnapshot`].
    ///
    /// Returns `None` when `(dev, ino)` are both zero (unidentifiable / synthetic source).
    pub fn from_snapshot(snap: &io_guard::FileSnapshot) -> Option<Self> {
        if snap.dev == 0 && snap.ino == 0 {
            return None;
        }
        Some(Self {
            dev: snap.dev,
            ino: snap.ino,
            size: snap.size,
            mtime_secs: snap.mtime_secs,
            mtime_nanos: snap.mtime_nanos,
        })
    }
}

/// Cross-handle key for [`SharedChunkCache`]: `(file_identity, var_hash, chunk_coords)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SharedChunkKey {
    pub file_identity: SharedFileIdentity,
    pub var_hash: u64,
    pub chunk_coords: SmallVec<[u64; 4]>,
}

/// Configuration for [`SharedChunkCache`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedChunkCacheConfig {
    /// User-configured maximum bytes (`0` disables the shared cache).
    pub max_bytes: usize,
    /// Effective maximum bytes after clamping to any active `resource_budget`.
    pub effective_max_bytes: usize,
    /// Maximum number of cached chunk entries.
    pub max_slots: usize,
    /// Preemption weight `rdcc_w0` in `[0.0, 1.0]`.
    pub preemption: f64,
    /// Active tightest `resource_budget` byte ceiling, if any.
    pub budget_clamped_bytes: Option<usize>,
}

/// Point-in-time telemetry for [`SharedChunkCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedChunkCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub current_bytes: usize,
    pub entries: usize,
    pub in_flight: usize,
    pub max_bytes: usize,
    pub configured_max_bytes: usize,
    pub max_slots: usize,
    pub budget_clamped_bytes: Option<usize>,
    pub enabled: bool,
}

struct SharedBudgetState {
    configured_max_bytes: usize,
    configured_max_slots: usize,
    configured_preemption: f64,
    next_token: u64,
    active_limits: Vec<(u64, usize)>,
}

impl SharedBudgetState {
    fn tightest_budget(&self) -> Option<usize> {
        self.active_limits.iter().map(|&(_, lim)| lim).min()
    }

    fn effective_max_bytes(&self) -> usize {
        match self.tightest_budget() {
            Some(lim) => self.configured_max_bytes.min(lim),
            None => self.configured_max_bytes,
        }
    }
}

struct FileTagTable {
    next_tag: u64,
    to_tag: HashMap<SharedFileIdentity, u64>,
}

impl FileTagTable {
    fn new() -> Self {
        Self {
            next_tag: 1,
            to_tag: HashMap::new(),
        }
    }
}

/// Process-level, bounded, thread-safe, `resource_budget`-aware chunk cache
/// shared across concurrent file handles, Dask workers, and DataLoader epochs.
///
/// Keyed by exact `(file_identity, var_hash, chunk_coords)` where
/// `file_identity` records `(dev, ino, size, mtime_secs, mtime_nanos)` and
/// `var_hash` fingerprints dataset header, chunk geometry, and filter pipeline
/// so modified or reopened files never return stale decoded chunks.
pub struct SharedChunkCache {
    inner: ChunkCache,
    tags: RwLock<FileTagTable>,
    budget: Mutex<SharedBudgetState>,
}

impl SharedChunkCache {
    /// Create a new [`SharedChunkCache`] with explicit byte and slot bounds.
    pub fn new(max_bytes: usize, max_slots: usize) -> Self {
        Self::with_config(max_bytes, max_slots, DEFAULT_CHUNK_CACHE_PREEMPTION).unwrap_or_else(
            |_| Self::build_unchecked(max_bytes, max_slots, DEFAULT_CHUNK_CACHE_PREEMPTION),
        )
    }

    /// Create a new [`SharedChunkCache`] with validated `preemption` (`rdcc_w0`).
    pub fn with_config(max_bytes: usize, max_slots: usize, preemption: f64) -> Result<Self> {
        let preemption = validate_preemption(preemption)?;
        Ok(Self::build_unchecked(max_bytes, max_slots, preemption))
    }

    fn build_unchecked(max_bytes: usize, max_slots: usize, preemption: f64) -> Self {
        let slots = NonZeroUsize::new(max_slots)
            .map(NonZeroUsize::get)
            .unwrap_or(DEFAULT_SHARED_CHUNK_CACHE_SLOTS);
        let inner = ChunkCache::build(ChunkCacheConfig {
            max_bytes,
            max_slots: slots,
            preemption,
            ..ChunkCacheConfig::default()
        });
        Self {
            inner,
            tags: RwLock::new(FileTagTable::new()),
            budget: Mutex::new(SharedBudgetState {
                configured_max_bytes: max_bytes,
                configured_max_slots: slots,
                configured_preemption: preemption,
                next_token: 1,
                active_limits: Vec::new(),
            }),
        }
    }

    fn resolve_tag(&self, id: SharedFileIdentity, create: bool) -> Option<u64> {
        {
            let guard = self.tags.read();
            if let Some(&tag) = guard.to_tag.get(&id) {
                return Some(tag);
            }
        }
        if !create {
            return None;
        }
        let mut guard = self.tags.write();
        if let Some(&tag) = guard.to_tag.get(&id) {
            return Some(tag);
        }
        let tag = guard.next_tag;
        guard.next_tag = guard.next_tag.wrapping_add(1).max(1);
        guard.to_tag.insert(id, tag);
        Some(tag)
    }

    #[inline]
    fn encode_key(tag: u64, var_hash: u64, chunk_coords: &[u64]) -> ChunkKey {
        let mut offsets = SmallVec::with_capacity(chunk_coords.len().saturating_add(1));
        offsets.push(tag);
        offsets.extend_from_slice(chunk_coords);
        ChunkKey {
            dataset_addr: var_hash,
            chunk_offsets: offsets,
        }
    }

    /// Return whether the shared cache currently has non-zero effective byte capacity.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.capacity_bytes() > 0
    }

    /// Look up a cached decoded chunk without recording a miss.
    pub fn get_hit_only(
        &self,
        file_identity: SharedFileIdentity,
        var_hash: u64,
        chunk_coords: &[u64],
    ) -> Option<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return None;
        }
        let tag = self.resolve_tag(file_identity, false)?;
        let key = Self::encode_key(tag, var_hash, chunk_coords);
        self.inner.get_hit_only(&key)
    }

    /// Look up a cached decoded chunk (recording a miss on absence).
    pub fn get(&self, key: &SharedChunkKey) -> Option<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return None;
        }
        let tag = self.resolve_tag(key.file_identity, true)?;
        let encoded = Self::encode_key(tag, key.var_hash, &key.chunk_coords);
        self.inner.get(&encoded)
    }

    /// Insert a decoded chunk into the shared cache without copying its `Arc<Vec<u8>>`.
    pub fn insert_arc(
        &self,
        file_identity: SharedFileIdentity,
        var_hash: u64,
        chunk_coords: &[u64],
        data: Arc<Vec<u8>>,
    ) -> Arc<Vec<u8>> {
        if !self.is_enabled() {
            return data;
        }
        let Some(tag) = self.resolve_tag(file_identity, true) else {
            return data;
        };
        let encoded = Self::encode_key(tag, var_hash, chunk_coords);
        self.inner.insert_arc(encoded, data)
    }

    /// Return a cached decoded chunk or load/decompress it once across concurrent handles.
    pub fn get_or_insert_with<F>(
        &self,
        file_identity: SharedFileIdentity,
        var_hash: u64,
        chunk_coords: &[u64],
        load: F,
    ) -> Result<Arc<Vec<u8>>>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        let mut slot = Some(load);
        self.get_or_insert_dyn(file_identity, var_hash, chunk_coords, &mut || {
            let Some(f) = slot.take() else {
                return Err(Error::InvalidData(
                    "shared chunk loader invoked twice".into(),
                ));
            };
            f()
        })
    }

    #[inline(never)]
    fn get_or_insert_dyn(
        &self,
        file_identity: SharedFileIdentity,
        var_hash: u64,
        chunk_coords: &[u64],
        load: &mut dyn FnMut() -> Result<Vec<u8>>,
    ) -> Result<Arc<Vec<u8>>> {
        if !self.is_enabled() {
            return load().map(Arc::new);
        }
        let Some(tag) = self.resolve_tag(file_identity, true) else {
            return load().map(Arc::new);
        };
        let encoded = Self::encode_key(tag, var_hash, chunk_coords);
        self.inner
            .get_or_insert_arc_dyn(encoded, &mut || load().map(Arc::new))
    }

    /// Mark an already-resident chunk as fully read for `rdcc_w0` preemption.
    pub fn mark_fully_read(
        &self,
        file_identity: SharedFileIdentity,
        var_hash: u64,
        chunk_coords: &[u64],
    ) {
        if !self.is_enabled() {
            return;
        }
        if let Some(tag) = self.resolve_tag(file_identity, false) {
            let encoded = Self::encode_key(tag, var_hash, chunk_coords);
            self.inner.mark_fully_read(&encoded);
        }
    }

    /// Reconfigure capacity and `rdcc_w0` preemption, respecting any active
    /// `resource_budget` ceiling and immediately evicting excess entries.
    pub fn configure(&self, max_bytes: usize, max_slots: usize, preemption: f64) -> Result<()> {
        let preemption = validate_preemption(preemption)?;
        let slots = NonZeroUsize::new(max_slots)
            .map(NonZeroUsize::get)
            .unwrap_or(DEFAULT_SHARED_CHUNK_CACHE_SLOTS);
        let mut b = self.budget.lock();
        b.configured_max_bytes = max_bytes;
        b.configured_max_slots = slots;
        b.configured_preemption = preemption;
        let eff = b.effective_max_bytes();
        self.inner.reconfigure(eff, slots, preemption)
    }

    /// Push a scoped `resource_budget` byte limit, returning an opaque token
    /// to pass to [`SharedChunkCache::pop_budget_limit`].
    pub fn push_budget_limit(&self, max_bytes: usize) -> u64 {
        let mut b = self.budget.lock();
        let token = b.next_token;
        b.next_token = b.next_token.wrapping_add(1).max(1);
        b.active_limits.push((token, max_bytes));
        let eff = b.effective_max_bytes();
        let _ = self
            .inner
            .reconfigure(eff, b.configured_max_slots, b.configured_preemption);
        token
    }

    /// Pop a previously pushed `resource_budget` token and restore the effective capacity.
    pub fn pop_budget_limit(&self, token: u64) {
        let mut b = self.budget.lock();
        b.active_limits.retain(|&(t, _)| t != token);
        let eff = b.effective_max_bytes();
        let _ = self
            .inner
            .reconfigure(eff, b.configured_max_slots, b.configured_preemption);
    }

    /// Clear all cached chunks and file-identity mappings.
    pub fn clear(&self) {
        self.inner.clear();
        let mut guard = self.tags.write();
        guard.to_tag.clear();
    }

    /// Evict all cached chunks belonging to `(dev, ino)` regardless of snapshot version.
    pub fn invalidate_dev_ino(&self, dev: u64, ino: u64) -> usize {
        let doomed_tags: Vec<u64> = {
            let mut guard = self.tags.write();
            let mut tags = Vec::new();
            guard.to_tag.retain(|id, &mut tag| {
                if id.dev == dev && id.ino == ino {
                    tags.push(tag);
                    false
                } else {
                    true
                }
            });
            tags
        };
        if doomed_tags.is_empty() {
            return 0;
        }
        self.inner.remove_matching(&|k| {
            k.chunk_offsets
                .first()
                .is_some_and(|tag| doomed_tags.contains(tag))
        })
    }

    /// Evict all cached chunks associated with the file currently at `path`.
    pub fn invalidate_path(&self, path: &Path) -> usize {
        let Ok(file) = std::fs::File::open(path) else {
            return 0;
        };
        let Ok(snap) = io_guard::FileSnapshot::from_file(&file) else {
            return 0;
        };
        if snap.dev == 0 && snap.ino == 0 {
            return 0;
        }
        self.invalidate_dev_ino(snap.dev, snap.ino)
    }

    /// Return active configuration including effective budget-clamped capacity.
    pub fn config(&self) -> SharedChunkCacheConfig {
        let b = self.budget.lock();
        SharedChunkCacheConfig {
            max_bytes: b.configured_max_bytes,
            effective_max_bytes: b.effective_max_bytes(),
            max_slots: b.configured_max_slots,
            preemption: b.configured_preemption,
            budget_clamped_bytes: b.tightest_budget(),
        }
    }

    /// Return point-in-time hit/miss/eviction telemetry.
    pub fn stats(&self) -> SharedChunkCacheStats {
        let cfg = self.config();
        let s = self.inner.stats();
        SharedChunkCacheStats {
            hits: s.hits,
            misses: s.misses,
            inserts: s.inserts,
            evictions: s.evictions,
            current_bytes: s.current_bytes,
            entries: s.entries,
            in_flight: s.in_flight,
            max_bytes: cfg.effective_max_bytes,
            configured_max_bytes: cfg.max_bytes,
            max_slots: cfg.max_slots,
            budget_clamped_bytes: cfg.budget_clamped_bytes,
            enabled: cfg.effective_max_bytes > 0,
        }
    }
}

static GLOBAL_SHARED_CHUNK_CACHE: OnceLock<SharedChunkCache> = OnceLock::new();

/// Access the process-wide bounded [`SharedChunkCache`].
pub fn global_shared_chunk_cache() -> &'static SharedChunkCache {
    GLOBAL_SHARED_CHUNK_CACHE.get_or_init(|| {
        SharedChunkCache::new(
            DEFAULT_SHARED_CHUNK_CACHE_BYTES,
            DEFAULT_SHARED_CHUNK_CACHE_SLOTS,
        )
    })
}

/// Mix a `u64` into an FNV-1a 64-bit accumulator (used for dataset `var_hash` fingerprinting).
#[inline]
pub(crate) fn fnv_mix_u64(mut h: u64, val: u64) -> u64 {
    for b in val.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Finalize a 64-bit FNV-1a hash with SplitMix64 mixing.
#[inline]
pub(crate) fn fnv_finish(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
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

    #[test]
    fn sharded_cache_concurrent_hits_and_eviction() {
        let cache = Arc::new(ChunkCache::new(256 * 1024, 128));
        assert_eq!(cache.shards.len(), DEFAULT_CACHE_SHARDS);
        for n in 0..64u64 {
            assert!(cache.get_hit_only(&key(n)).is_none());
            assert_eq!(cache.stats().misses, 0);
            cache.insert(key(n), vec![n as u8; 1024]);
        }
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let c = Arc::clone(&cache);
                scope.spawn(move || {
                    for n in 0..64u64 {
                        let k = key((n + t * 7) % 64);
                        let hit = c.get_hit_only(&k).expect("inserted chunk must be resident");
                        assert_eq!(hit.len(), 1024);
                    }
                });
            }
        });
        assert_eq!(cache.stats().hits, 256);
        assert_eq!(cache.stats().current_bytes, 64 * 1024);
        for n in 64..320u64 {
            cache.insert(key(n), vec![n as u8; 2048]);
        }
        let stats = cache.stats();
        assert!(stats.current_bytes <= 256 * 1024);
        assert!(stats.entries <= 128);
        assert!(stats.evictions > 0);
    }

    #[test]
    fn protected_key_survives_multi_entry_shard_eviction() {
        let mut shard = ChunkCacheShard::new();
        for (n, seq) in [(1u64, 10u64), (2u64, 20u64)] {
            shard.partial.put(
                key(n),
                CacheEntry {
                    data: Arc::new(vec![n as u8; 8]),
                    last_seq: seq,
                },
            );
            shard.current_bytes += 8;
        }
        // key(1) sits at the LRU tail while key(2) is at MRU; protecting key(1)
        // must evict key(2) instead of evicting key(1).
        let freed = shard.evict_one(30, 0.0, Some(&key(1)));
        assert_eq!(freed, Some(8));
        assert!(shard.partial.contains(&key(1)));
        assert!(!shard.partial.contains(&key(2)));
        // With only the protected entry left, eviction yields None.
        assert_eq!(shard.evict_one(40, 0.0, Some(&key(1))), None);
        assert!(shard.partial.contains(&key(1)));
    }

    #[test]
    fn chunk_cache_config_exposes_and_validates_shard_thresholds() {
        assert!(ChunkCache::with_config(ChunkCacheConfig {
            shard_count: 0,
            ..ChunkCacheConfig::default()
        })
        .is_err());
        assert!(ChunkCache::with_config(ChunkCacheConfig {
            shard_count: 3,
            ..ChunkCacheConfig::default()
        })
        .is_err());
        let custom = ChunkCache::with_config(ChunkCacheConfig {
            max_bytes: 1024,
            max_slots: 16,
            preemption: 0.5,
            shard_count: 4,
            sharded_min_bytes: 512,
            sharded_min_slots: 8,
        })
        .unwrap();
        assert_eq!(custom.shards.len(), 4);
        assert_eq!(custom.config().shard_count, 4);
        assert_eq!(custom.config().sharded_min_bytes, 512);
        assert_eq!(custom.config().sharded_min_slots, 8);
    }

    #[test]
    fn reconfigure_race_never_strands_oversized_entries() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct StopGuard<'a>(&'a AtomicBool);
        impl Drop for StopGuard<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }

        let cache = Arc::new(ChunkCache::new(128 * 1024, 128));
        let stop = Arc::new(AtomicBool::new(false));
        std::thread::scope(|scope| {
            let _guard = StopGuard(&stop);
            let mut writers = Vec::new();
            for tid in 0..4u64 {
                let c = Arc::clone(&cache);
                let stop = Arc::clone(&stop);
                writers.push(scope.spawn(move || {
                    let mut seq = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        c.insert_with_completion(
                            key(tid * 1_000_000 + (seq & 63)),
                            vec![tid as u8; 32 * 1024],
                            false,
                        );
                        seq = seq.wrapping_add(1);
                    }
                }));
            }
            for _ in 0..400 {
                cache.reconfigure(128 * 1024, 128, 0.75).unwrap();
                cache.reconfigure(16 * 1024, 1, 0.75).unwrap();
                let stats = cache.stats();
                assert!(
                    stats.current_bytes <= 16 * 1024 && stats.entries <= 1,
                    "stranded entry after shrink: bytes={}, entries={}",
                    stats.current_bytes,
                    stats.entries
                );
            }
            stop.store(true, Ordering::Relaxed);
            for w in writers {
                w.join().unwrap();
            }
        });
    }

    #[test]
    fn shared_cache_keys_isolate_file_versions_and_respect_budget_limits() {
        let cache = SharedChunkCache::new(64 * 1024, 128);
        let id_v1 = SharedFileIdentity {
            dev: 1,
            ino: 100,
            size: 4096,
            mtime_secs: 1_700_000_000,
            mtime_nanos: 100,
        };
        let id_v2 = SharedFileIdentity {
            mtime_nanos: 200,
            ..id_v1
        };
        let loads = AtomicUsize::new(0);
        let a = cache
            .get_or_insert_with(id_v1, 0xABCD, &[0, 0], || {
                loads.fetch_add(1, Ordering::Relaxed);
                Ok(vec![1u8; 4096])
            })
            .unwrap();
        let b = cache
            .get_or_insert_with(id_v1, 0xABCD, &[0, 0], || {
                loads.fetch_add(1, Ordering::Relaxed);
                Ok(vec![9u8; 4096])
            })
            .unwrap();
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        assert!(Arc::ptr_eq(&a, &b));

        // Modified mtime never returns stale v1 bytes.
        let c = cache
            .get_or_insert_with(id_v2, 0xABCD, &[0, 0], || {
                loads.fetch_add(1, Ordering::Relaxed);
                Ok(vec![2u8; 4096])
            })
            .unwrap();
        assert_eq!(loads.load(Ordering::Relaxed), 2);
        assert_eq!(c[0], 2u8);

        // Scoped resource_budget immediately evicts over-budget entries and restores on pop.
        let tok1 = cache.push_budget_limit(4096);
        assert!(cache.stats().current_bytes <= 4096);
        assert_eq!(cache.stats().max_bytes, 4096);
        assert_eq!(cache.stats().budget_clamped_bytes, Some(4096));

        let tok2 = cache.push_budget_limit(2048);
        assert_eq!(cache.stats().max_bytes, 2048);
        assert_eq!(cache.stats().current_bytes, 0);

        // Out-of-order pop preserves the remaining active limit.
        cache.pop_budget_limit(tok1);
        assert_eq!(cache.stats().max_bytes, 2048);
        cache.pop_budget_limit(tok2);
        assert_eq!(cache.stats().max_bytes, 64 * 1024);
        assert_eq!(cache.stats().budget_clamped_bytes, None);

        // Invalidation by (dev, ino) clears entries for that file only.
        cache
            .get_or_insert_with(id_v1, 0xABCD, &[1, 0], || Ok(vec![3u8; 1024]))
            .unwrap();
        let other = SharedFileIdentity { ino: 200, ..id_v1 };
        cache
            .get_or_insert_with(other, 0xABCD, &[1, 0], || Ok(vec![4u8; 1024]))
            .unwrap();
        assert_eq!(cache.invalidate_dev_ino(1, 100), 1);
        assert!(cache.get_hit_only(id_v1, 0xABCD, &[1, 0]).is_none());
        assert!(cache.get_hit_only(other, 0xABCD, &[1, 0]).is_some());
        cache.clear();
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().current_bytes, 0);
    }
}
