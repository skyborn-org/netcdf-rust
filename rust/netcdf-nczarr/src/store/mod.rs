//! Blocking key-value store trait, byte-range requests, object-store hook, and spy wrapper.

pub mod directory;
pub mod memory;
pub mod zip;

use crate::error::{Error, Result};
use crate::key::validate_store_key;
use std::sync::{Arc, Mutex};

pub use directory::DirectoryStore;
pub use memory::MemoryStore;
pub use zip::{ZipCompression, ZipStore, ZipStoreWriter};

/// Minimum key count before [`ZarrStore::get_many`] fans out across Rayon workers.
pub(crate) const MIN_PARALLEL_STORE_KEYS: usize = 4;

/// Minimum byte-range request count before [`ZarrStore::get_ranges`] fans out across Rayon workers.
pub(crate) const MIN_PARALLEL_STORE_RANGES: usize = 2;

/// Byte range specification for partial chunk/shard reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteRange {
    /// Half-open byte span `[start, end)`. If `end` is `None`, read to EOF.
    Range { start: u64, end: Option<u64> },
    /// Final `len` bytes of the object (used by Zarr v3 `sharding_indexed` `index_location = "end"`).
    Suffix(u64),
}

impl ByteRange {
    /// Half-open range `[start, end)`.
    pub fn new(start: u64, end: u64) -> Self {
        Self::Range {
            start,
            end: Some(end),
        }
    }

    /// Resolve this range against an object of total length `total_len`.
    pub fn resolve(self, total_len: u64) -> Result<(u64, u64)> {
        match self {
            Self::Range { start, end } => {
                let end = end.unwrap_or(total_len);
                if start > end || end > total_len {
                    return Err(Error::InvalidShape(format!(
                        "byte range [{start}, {end}) out of bounds for length {total_len}"
                    )));
                }
                Ok((start, end))
            }
            Self::Suffix(len) => {
                let start = total_len.saturating_sub(len);
                Ok((start, total_len))
            }
        }
    }
}

/// Blocking key-value storage backend for NCZarr v2 and Zarr v2/v3 hierarchies.
pub trait ZarrStore: Send + Sync {
    /// Fetch the entire value at `key`, or `Ok(None)` if absent.
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>>;

    /// Fetch a byte range of `key`, or `Ok(None)` if absent.
    ///
    /// Backends backed by files, uncompressed ZIP entries, or HTTP/S3 override this
    /// to avoid reading entire shards when serving Zarr v3 `sharding_indexed` reads.
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        let Some(data) = self.get(key)? else {
            return Ok(None);
        };
        let (start, end) = range.resolve(data.len() as u64)?;
        let s = usize::try_from(start)
            .map_err(|_| Error::InvalidShape("range start exceeds usize".into()))?;
        let e = usize::try_from(end)
            .map_err(|_| Error::InvalidShape("range end exceeds usize".into()))?;
        Ok(Some(data[s..e].to_vec()))
    }

    /// Fetch multiple keys; uses the workspace Rayon pool when the `rayon` feature is enabled.
    fn get_many(&self, keys: &[&str]) -> Result<Vec<Option<Vec<u8>>>> {
        #[cfg(feature = "rayon")]
        {
            if keys.len() >= MIN_PARALLEL_STORE_KEYS
                && netcdf_planner::should_parallelize(keys.len(), MIN_PARALLEL_STORE_KEYS)
            {
                return netcdf_parallel::par_try_map_indexed_safe(keys.len(), &|idx| {
                    self.get(keys[idx])
                });
            }
        }
        keys.iter().map(|k| self.get(k)).collect()
    }

    /// Fetch multiple byte ranges; uses the workspace Rayon pool when the `rayon` feature is enabled.
    fn get_ranges(&self, requests: &[(&str, ByteRange)]) -> Result<Vec<Option<Vec<u8>>>> {
        #[cfg(feature = "rayon")]
        {
            if requests.len() >= MIN_PARALLEL_STORE_RANGES
                && netcdf_planner::should_parallelize(requests.len(), MIN_PARALLEL_STORE_RANGES)
            {
                return netcdf_parallel::par_try_map_indexed_safe(requests.len(), &|idx| {
                    let (k, r) = requests[idx];
                    self.get_range(k, r)
                });
            }
        }
        requests
            .iter()
            .map(|&(k, r)| self.get_range(k, r))
            .collect()
    }

    /// Store `value` atomically under `key`.
    fn put(&self, key: &str, value: &[u8]) -> Result<()>;

    /// Delete `key` if present (no error if absent).
    fn delete(&self, key: &str) -> Result<()>;

    /// Return true if `key` exists.
    fn exists(&self, key: &str) -> Result<bool> {
        Ok(self.get(key)?.is_some())
    }

    /// List all validated forward-slash keys starting with `prefix` in sorted order.
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>>;

    /// Whether this store accepts `put`/`delete` mutations.
    fn supports_write(&self) -> bool {
        true
    }
}

/// Pluggable object-store / HTTP adapter hook compatible with byte-range storage backends.
pub trait ObjectStoreAdapter: Send + Sync {
    /// Return the object length in bytes if it exists, or `Ok(None)`.
    fn head(&self, key: &str) -> Result<Option<u64>>;
    /// Read a byte range (`start..end`) from `key`, or `Ok(None)` if absent.
    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>>;
    /// Write `value` to `key` (returns `ReadOnlyStore` for read-only HTTP backends).
    fn put(&self, key: &str, value: &[u8]) -> Result<()>;
    /// Delete `key` (returns `ReadOnlyStore` for read-only HTTP backends).
    fn delete(&self, key: &str) -> Result<()>;
    /// List object keys sharing `prefix`.
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>>;
    /// Whether writes are supported.
    fn supports_write(&self) -> bool {
        false
    }
}

/// Wraps any [`ObjectStoreAdapter`] as a validated [`ZarrStore`].
pub struct ObjectStore<A: ObjectStoreAdapter> {
    adapter: A,
}

impl<A: ObjectStoreAdapter> ObjectStore<A> {
    pub fn new(adapter: A) -> Self {
        Self { adapter }
    }
}

impl<A: ObjectStoreAdapter> ZarrStore for ObjectStore<A> {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let valid = validate_store_key(key)?;
        self.adapter.get_range(
            &valid,
            ByteRange::Range {
                start: 0,
                end: None,
            },
        )
    }

    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        let valid = validate_store_key(key)?;
        self.adapter.get_range(&valid, range)
    }

    fn get_ranges(&self, requests: &[(&str, ByteRange)]) -> Result<Vec<Option<Vec<u8>>>> {
        let valid_keys: Vec<String> = requests
            .iter()
            .map(|&(k, _)| validate_store_key(k))
            .collect::<Result<_>>()?;
        #[cfg(feature = "rayon")]
        {
            if requests.len() >= MIN_PARALLEL_STORE_RANGES
                && netcdf_planner::should_parallelize(requests.len(), MIN_PARALLEL_STORE_RANGES)
            {
                return netcdf_parallel::par_try_map_indexed_safe(requests.len(), &|idx| {
                    let valid = &valid_keys[idx];
                    let (_, range) = requests[idx];
                    self.adapter.get_range(valid, range)
                });
            }
        }
        valid_keys
            .iter()
            .zip(requests.iter())
            .map(|(valid, &(_, range))| self.adapter.get_range(valid, range))
            .collect()
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<()> {
        let valid = validate_store_key(key)?;
        if !self.adapter.supports_write() {
            return Err(Error::ReadOnlyStore(valid));
        }
        self.adapter.put(&valid, value)
    }

    fn delete(&self, key: &str) -> Result<()> {
        let valid = validate_store_key(key)?;
        if !self.adapter.supports_write() {
            return Err(Error::ReadOnlyStore(valid));
        }
        self.adapter.delete(&valid)
    }

    fn exists(&self, key: &str) -> Result<bool> {
        let valid = validate_store_key(key)?;
        Ok(self.adapter.head(&valid)?.is_some())
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let mut keys = self.adapter.list_prefix(prefix)?;
        keys.sort();
        Ok(keys)
    }

    fn supports_write(&self) -> bool {
        self.adapter.supports_write()
    }
}

/// Recorded store request log produced by [`SpyStore`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub get_keys: Vec<String>,
    pub range_requests: Vec<(String, ByteRange)>,
    pub put_keys: Vec<String>,
    pub delete_keys: Vec<String>,
    pub list_prefixes: Vec<String>,
}

/// Instrumented [`ZarrStore`] wrapper recording every key and byte-range request.
pub struct SpyStore<S> {
    inner: Arc<S>,
    stats: Arc<Mutex<StoreStats>>,
}

impl<S> Clone for SpyStore<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            stats: Arc::clone(&self.stats),
        }
    }
}

impl<S: ZarrStore> SpyStore<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner: Arc::new(inner),
            stats: Arc::new(Mutex::new(StoreStats::default())),
        }
    }

    /// Snapshot all recorded requests.
    pub fn stats(&self) -> StoreStats {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Clear recorded request counters.
    pub fn reset_stats(&self) {
        if let Ok(mut g) = self.stats.lock() {
            *g = StoreStats::default();
        }
    }

    /// Access the wrapped store.
    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: ZarrStore> ZarrStore for SpyStore<S> {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        if let Ok(mut g) = self.stats.lock() {
            g.get_keys.push(key.to_string());
        }
        self.inner.get(key)
    }

    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        if let Ok(mut g) = self.stats.lock() {
            g.range_requests.push((key.to_string(), range));
        }
        self.inner.get_range(key, range)
    }

    fn get_ranges(&self, requests: &[(&str, ByteRange)]) -> Result<Vec<Option<Vec<u8>>>> {
        if let Ok(mut g) = self.stats.lock() {
            for &(key, range) in requests {
                g.range_requests.push((key.to_string(), range));
            }
        }
        self.inner.get_ranges(requests)
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<()> {
        if let Ok(mut g) = self.stats.lock() {
            g.put_keys.push(key.to_string());
        }
        self.inner.put(key, value)
    }

    fn delete(&self, key: &str) -> Result<()> {
        if let Ok(mut g) = self.stats.lock() {
            g.delete_keys.push(key.to_string());
        }
        self.inner.delete(key)
    }

    fn exists(&self, key: &str) -> Result<bool> {
        self.inner.exists(key)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        if let Ok(mut g) = self.stats.lock() {
            g.list_prefixes.push(prefix.to_string());
        }
        self.inner.list_prefix(prefix)
    }

    fn supports_write(&self) -> bool {
        self.inner.supports_write()
    }
}
