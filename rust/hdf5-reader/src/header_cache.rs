//! Byte-bounded LRU cache for parsed HDF5 object headers with optional
//! `H5Pset_evict_on_close` lease-based eviction.

use std::sync::Arc;

use lru::LruCache;
use parking_lot::Mutex;

use crate::object_header::ObjectHeader;

/// Point-in-time statistics for a [`HeaderCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeaderCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub current_bytes: usize,
    pub entries: usize,
    pub max_bytes: Option<usize>,
    pub evict_on_close: bool,
}

struct HeaderCacheEntry {
    header: Arc<ObjectHeader>,
    approx_bytes: usize,
}

struct HeaderCacheState {
    lru: LruCache<u64, HeaderCacheEntry>,
    current_bytes: usize,
    max_bytes: Option<usize>,
    evict_on_close: bool,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
}

impl HeaderCacheState {
    fn new(max_bytes: Option<usize>, evict_on_close: bool) -> Self {
        Self {
            lru: LruCache::unbounded(),
            current_bytes: 0,
            max_bytes,
            evict_on_close,
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
        }
    }

    fn evict_over_budget(&mut self) {
        let Some(limit) = self.max_bytes else {
            return;
        };
        while self.current_bytes > limit {
            let Some((_, evicted)) = self.lru.pop_lru() else {
                break;
            };
            self.current_bytes = self.current_bytes.saturating_sub(evicted.approx_bytes);
            self.evictions = self.evictions.saturating_add(1);
        }
    }
}

/// Thread-safe byte-bounded LRU cache for parsed [`ObjectHeader`] objects.
///
/// Live `Arc<ObjectHeader>` references handed to callers stay valid even after
/// their cache slot is evicted. When `evict_on_close` is enabled, dropping the
/// last [`HeaderLease`] for an object address removes its entry from the cache
/// if no other caller holds a strong reference to the header.
#[derive(Clone)]
pub struct HeaderCache {
    inner: Arc<Mutex<HeaderCacheState>>,
    max_bytes: Option<usize>,
    evict_on_close: bool,
}

/// RAII handle binding a live `Group` or `Dataset` to a cached header address.
///
/// Dropping the final lease for `address` evicts the header entry when
/// `evict_on_close` is active and no external `Arc<ObjectHeader>` remains.
pub struct HeaderLease {
    cache: HeaderCache,
    address: u64,
}

impl Drop for HeaderLease {
    fn drop(&mut self) {
        self.cache.evict_if_idle(self.address);
    }
}

impl HeaderCache {
    /// Create a new header cache with optional byte cap and `evict_on_close` mode.
    pub fn new(max_bytes: Option<usize>, evict_on_close: bool) -> Self {
        Self {
            inner: Arc::new(Mutex::new(HeaderCacheState::new(max_bytes, evict_on_close))),
            max_bytes,
            evict_on_close,
        }
    }

    /// Create an unbounded header cache without close-time eviction.
    pub fn unbounded() -> Self {
        Self::new(None, false)
    }

    /// Whether close-time eviction is active.
    pub fn evict_on_close(&self) -> bool {
        self.evict_on_close
    }

    /// Optional byte ceiling configured for this cache.
    pub fn max_bytes(&self) -> Option<usize> {
        self.max_bytes
    }

    /// Create a [`HeaderLease`] for `address` when `evict_on_close` is enabled.
    ///
    /// Returns `None` with zero heap allocation when `evict_on_close` is disabled.
    pub fn lease(&self, address: u64) -> Option<Arc<HeaderLease>> {
        if !self.evict_on_close {
            return None;
        }
        Some(Arc::new(HeaderLease {
            cache: self.clone(),
            address,
        }))
    }

    /// Look up a cached header by object address, refreshing LRU order on hit.
    pub fn get(&self, addr: u64) -> Option<Arc<ObjectHeader>> {
        let mut state = self.inner.lock();
        if let Some(hdr) = state.lru.get(&addr).map(|entry| Arc::clone(&entry.header)) {
            state.hits = state.hits.saturating_add(1);
            return Some(hdr);
        }
        state.misses = state.misses.saturating_add(1);
        None
    }

    /// Insert or replace a parsed header while enforcing `max_bytes`.
    ///
    /// Headers larger than a configured non-`None` byte cap (including `Some(0)`)
    /// are not retained so tracked bytes never exceed `max_bytes`.
    pub fn insert(&self, addr: u64, header: Arc<ObjectHeader>) {
        let approx_bytes = header.approx_heap_bytes();
        let mut state = self.inner.lock();
        if let Some(prev) = state.lru.pop(&addr) {
            state.current_bytes = state.current_bytes.saturating_sub(prev.approx_bytes);
        }
        if let Some(limit) = state.max_bytes {
            if approx_bytes > limit {
                return;
            }
        }
        state.current_bytes = state.current_bytes.saturating_add(approx_bytes);
        state.inserts = state.inserts.saturating_add(1);
        state.lru.put(
            addr,
            HeaderCacheEntry {
                header,
                approx_bytes,
            },
        );
        state.evict_over_budget();
    }

    /// Remove `addr` from the cache if the cache holds the sole strong reference.
    pub fn evict_if_idle(&self, addr: u64) {
        let mut state = self.inner.lock();
        if !state.evict_on_close {
            return;
        }
        let idle = state
            .lru
            .peek(&addr)
            .is_some_and(|entry| Arc::strong_count(&entry.header) == 1);
        if idle {
            if let Some(removed) = state.lru.pop(&addr) {
                state.current_bytes = state.current_bytes.saturating_sub(removed.approx_bytes);
                state.evictions = state.evictions.saturating_add(1);
            }
        }
    }

    /// Return current entry count.
    pub fn len(&self) -> usize {
        self.inner.lock().lru.len()
    }

    /// Return `true` when the cache stores no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return a snapshot of cache counters and residency.
    pub fn stats(&self) -> HeaderCacheStats {
        let state = self.inner.lock();
        HeaderCacheStats {
            hits: state.hits,
            misses: state.misses,
            inserts: state.inserts,
            evictions: state.evictions,
            current_bytes: state.current_bytes,
            entries: state.lru.len(),
            max_bytes: state.max_bytes,
            evict_on_close: state.evict_on_close,
        }
    }

    /// Check whether `addr` is currently cached without updating LRU order.
    #[cfg(test)]
    pub(crate) fn contains(&self, addr: u64) -> bool {
        self.inner.lock().lru.contains(&addr)
    }

    /// Reconfigure the optional byte limit, evicting LRU entries immediately.
    pub fn set_max_bytes(&self, max_bytes: Option<usize>) {
        let mut state = self.inner.lock();
        state.max_bytes = max_bytes;
        state.evict_over_budget();
    }
}

impl Default for HeaderCache {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::HdfMessage;

    fn dummy_header(payload_len: usize) -> Arc<ObjectHeader> {
        Arc::new(ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Unknown {
                type_id: 0x00ff,
                data: vec![0u8; payload_len],
            }],
            reference_count: 1,
            modification_time: None,
            datatype_bit_layout: None,
        })
    }

    #[test]
    fn byte_bounded_lru_evicts_oldest_and_keeps_live_arcs_valid() {
        let h1 = dummy_header(1024);
        let entry_bytes = h1.approx_heap_bytes();
        let cache = HeaderCache::new(Some(entry_bytes * 2), false);
        let h2 = dummy_header(1024);
        let h3 = dummy_header(1024);

        cache.insert(1, Arc::clone(&h1));
        cache.insert(2, Arc::clone(&h2));
        // Touch 1 so 2 becomes LRU.
        assert!(cache.get(1).is_some());
        cache.insert(3, Arc::clone(&h3));

        assert!(cache.contains(1));
        assert!(!cache.contains(2));
        assert!(cache.contains(3));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.stats().current_bytes <= entry_bytes * 2);
        // Evicted live Arc remains intact.
        assert_eq!(h2.messages.len(), 1);
    }

    #[test]
    fn evict_on_close_removes_entry_once_last_lease_and_arc_drop() {
        let cache = HeaderCache::new(None, true);
        let header = dummy_header(256);
        cache.insert(42, Arc::clone(&header));
        let lease1 = cache.lease(42).unwrap();
        let lease2 = Arc::clone(&lease1);

        drop(lease1);
        assert!(cache.contains(42));
        drop(lease2);
        // Still pinned by external `header` Arc.
        assert!(cache.contains(42));

        let lease3 = cache.lease(42).unwrap();
        drop(header);
        assert!(cache.contains(42));
        drop(lease3);
        assert!(!cache.contains(42));
        assert_eq!(cache.stats().evictions, 1);
    }
}
