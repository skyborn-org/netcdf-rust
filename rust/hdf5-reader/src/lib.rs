pub mod checksum;
pub mod error;
pub mod io;

// Level 0 — File Metadata
pub mod superblock;

// Level 1 — File Infrastructure
pub mod btree_v1;
pub mod btree_v2;
pub mod chunk_index;
pub mod extensible_array;
pub mod fixed_array;
pub mod fractal_heap;
pub mod global_heap;
pub mod local_heap;
pub mod shared_message_table;
pub mod symbol_table;

// Level 2 — Data Objects
pub mod messages;
pub mod object_header;

// High-level API
pub mod attribute_api;
pub mod dataset;
pub mod datatype_api;
pub mod group;
pub mod manifest;
pub(crate) mod parallel;
pub mod prefetch;
pub mod reference;
pub mod slice_plan;
pub mod storage;
pub mod storage_async;
pub mod vds;
pub mod vfd;

// Filters
pub mod filters;

// Utilities
pub mod cache;
pub mod header_cache;
pub use hdf5_core::float16;
pub use hdf5_core::security::{SecurityLimits, SecurityState};

use std::collections::HashMap;
#[cfg(unix)]
use std::ffi::{CString, OsStr};
use std::fs::File;
use std::io::ErrorKind;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, OnceLock};

use memmap2::Mmap;
// Chunk, header, and dataset metadata caches.

use error::{Error, Result};
use global_heap::{GlobalHeapCache, GlobalHeapCollection};
use group::Group;
use messages::HdfMessage;
use object_header::ObjectHeader;
use shared_message_table::SharedMessageTableRef;
use storage::DynStorage;
use superblock::Superblock;

// Re-exports
pub use attribute_api::{Attribute, RawAttribute};
pub use cache::{
    global_shared_chunk_cache, ChunkCache, ChunkCacheAutoPolicy, ChunkCacheConfig, ChunkCacheStats,
    SharedChunkCache, SharedChunkCacheConfig, SharedChunkCacheStats, SharedFileIdentity,
    DEFAULT_CACHE_SLOT_MULTIPLIER, DEFAULT_CHUNK_CACHE_PREEMPTION, DEFAULT_MIN_AUTO_CACHE_SLOTS,
    DEFAULT_SHARED_CHUNK_CACHE_BYTES, DEFAULT_SHARED_CHUNK_CACHE_SLOTS,
};
use dataset::DatasetTemplate;
pub use dataset::{
    Dataset, DatasetChunk, DatasetChunkIterator, RawChunk, RawChunkBatch, SliceInfo, SliceInfoElem,
};
pub use datatype_api::{
    dtype_element_size, CompoundField, EnumMember, H5Type, ReferenceType, StringEncoding,
    StringPadding, StringSize, VarLenKind,
};
pub use error::ByteOrder;
pub use filters::FilterRegistry;
pub use header_cache::{HeaderCache, HeaderCacheStats, HeaderLease};
pub use io_guard::{
    global_registry, AccessMode, CacheAdvice, ConsistencyPolicy, FileAccessLease,
    FileAccessRegistry, FileId, FileLockingMode, FileOpenPolicy, FileSnapshot, FilesystemKind,
    GuardError, IoRetryPolicy, OfflineStoragePolicy, ResolvedStorageKind, StorageMedium,
};
pub use manifest::{
    map_filters_to_zarr, ChunkManifest, ChunkSpan, ManifestChunk, ManifestLayout, ZarrCodec,
    ZarrCodecValue, ZarrFilterMapping,
};
pub use messages::datatype::Datatype;
pub use messages::file_space_info::{FileSpaceInfoMessage, FileSpaceStrategy};
pub use object_header::DEFAULT_OBJECT_HEADER_PEEK_BYTES;
pub use prefetch::{run_bounded_prefetch_pipeline, BoundedByteQueue, QueuePermit};
pub use slice_plan::{
    decoupled_coalesce_bounds, ChunkSlicePlan, PrefetchedSpan, DEFAULT_COALESCE_MAX_GAP_BYTES,
    DEFAULT_COALESCE_MAX_SPAN_BYTES,
};
pub use storage::{
    normalize_logical_block_size, BlockCacheStats, BlockCacheStorage, BytesStorage,
    DirectFileStorage, FileStorage, MmapStorage, RangeRequestStorage, Storage, StorageBuffer,
    StorageMode, DEFAULT_BLOCK_CACHE_BLOCK_SIZE, DEFAULT_BLOCK_CACHE_MAX_BLOCKS,
    DEFAULT_DIRECT_BOUNCE_BYTES, DEFAULT_METADATA_PREFETCH_BYTES, MAX_PAGE_PREFETCH_BYTES,
};
pub use storage_async::{
    block_on, plan_coalesced_ranges, scatter_coalesced_group, spawn_async, AsyncBlockCacheStorage,
    AsyncRangeRequestStorage, AsyncStorage, AsyncToSyncStorage, BoundedJoin, BoxFuture,
    CoalescePolicy, CoalescedGroup, CoalescedSlice, DynAsyncStorage, SyncToAsyncStorage,
};
pub use superblock::{
    DriverInfo, DriverInfoBlock, MemoryType, MultiFileMember, DEFAULT_MAX_DRIVER_INFO_BYTES,
    DRIVER_NAME_FAMILY, DRIVER_NAME_MULTI,
};
pub use vfd::{
    FamilyStorage, MultiStorage, MultiStorageMember, OnionRevision, OnionRevisionDiff,
    OnionRevisionInfo, OnionStorage, SplitStorage, SubfilingConfig, SubfilingStorage,
    DEFAULT_MAX_ONION_METADATA_BYTES, DEFAULT_MAX_SUBFILING_CONFIG_BYTES,
    DEFAULT_MAX_SUBFILING_COUNT,
};

/// Detect the byte offset of the HDF5 superblock signature (0, 512, 1024, ...)
/// past any user block in a random-access storage backend.
pub fn detect_hdf5_user_block_offset(storage: &dyn Storage) -> Result<u64> {
    superblock::find_magic_in_storage(storage)
}

/// Detect the byte offset of the HDF5 superblock signature (0, 512, 1024, ...)
/// past any user block in a file on disk.
pub fn detect_hdf5_magic_offset(path: impl AsRef<Path>) -> Result<u64> {
    let storage = FileStorage::open(path)?;
    detect_hdf5_user_block_offset(&storage)
}

fn open_swmr_storage(path: &Path) -> Result<DynStorage> {
    struct SwmrFileStorage {
        file: File,
        #[cfg(not(unix))]
        lock: parking_lot::Mutex<()>,
    }

    impl SwmrFileStorage {
        fn check_bounds(&self, offset: u64, len: usize) -> Result<()> {
            let needed = u64::try_from(len).unwrap_or(u64::MAX);
            let available = self.len();
            let end = offset
                .checked_add(needed)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            if end > available {
                return Err(Error::UnexpectedEof {
                    offset,
                    needed,
                    available: available.saturating_sub(offset),
                });
            }
            Ok(())
        }

        fn read_exact_checked(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                self.file.read_exact_at(dst, offset).map_err(Error::Io)
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let _guard = self.lock.lock();
                let mut f = &self.file;
                f.seek(SeekFrom::Start(offset))?;
                f.read_exact(dst).map_err(Error::Io)
            }
        }
    }

    impl Storage for SwmrFileStorage {
        fn len(&self) -> u64 {
            self.file.metadata().map(|m| m.len()).unwrap_or(0)
        }

        fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
            if len == 0 {
                return Ok(StorageBuffer::from_vec(Vec::new()));
            }
            self.check_bounds(offset, len)?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(len).map_err(|err| {
                Error::ResourceLimit(format!(
                    "SWMR read allocation failed for {len} bytes: {err}"
                ))
            })?;
            buf.resize(len, 0);
            self.read_exact_checked(offset, &mut buf)?;
            Ok(StorageBuffer::from_vec(buf))
        }

        fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            self.check_bounds(offset, dst.len())?;
            self.read_exact_checked(offset, dst)
        }
    }

    let file = io_guard::open_readonly_shared(path)?;
    Ok(Arc::new(SwmrFileStorage {
        file,
        #[cfg(not(unix))]
        lock: parking_lot::Mutex::new(()),
    }))
}

fn open_storage_for_mode(
    path: &Path,
    storage_mode: StorageMode,
    policy: FileOpenPolicy,
) -> Result<DynStorage> {
    let file = io_guard::open_file_with_retry(path, policy.retry)?;
    open_storage_from_file(file, Some(path), storage_mode, policy)
}

/// Wrap an already-opened [`File`] in the storage backend matching `storage_mode`
/// without reopening the path.
pub fn open_storage_from_file(
    file: File,
    path: Option<&Path>,
    storage_mode: StorageMode,
    policy: FileOpenPolicy,
) -> Result<DynStorage> {
    match storage_mode {
        StorageMode::Auto | StorageMode::File => Ok(Arc::new(FileStorage::from_file_with_policy(
            file, path, policy,
        )?)),
        StorageMode::Mmap => {
            let file_arc = Arc::new(file);
            let guards = io_guard::guard_mmap_file(Arc::clone(&file_arc), path, policy)?;
            // SAFETY: caller explicitly opted into read-only memory mapping via
            // `StorageMode::Mmap`; file must not be concurrently mutated or truncated.
            let mmap = unsafe { Mmap::map(file_arc.as_ref())? };
            if policy.cache_advice != CacheAdvice::Default {
                io_guard::advise_mmap_open(&mmap, policy.cache_advice);
            }
            // SAFETY: `mmap` was just created read-only from an open file via `Mmap::map`.
            Ok(Arc::new(unsafe {
                MmapStorage::with_file_backed_guards(mmap, guards)
            }))
        }
        StorageMode::BlockCache => {
            let inner: DynStorage =
                Arc::new(FileStorage::from_file_with_policy(file, path, policy)?);
            Ok(Arc::new(BlockCacheStorage::with_defaults(inner)))
        }
    }
}

/// Default largest decoded chunk a dataset read will allocate: 256 MiB.
///
/// Real HDF5 writers keep chunks far smaller (h5py and netCDF target about
/// 1-4 MiB). The bound applies before any buffer for the chunk is allocated,
/// and each parallel decode worker can hold one such chunk.
pub const DEFAULT_MAX_CHUNK_BYTES: usize = 256 * 1024 * 1024;
/// Largest decoded chunk permitted by HDF5 2.0 (64-bit chunk lengths).
///
/// Actual per-chunk allocations remain gated by [`OpenOptions::max_chunk_bytes`]
/// (default [`DEFAULT_MAX_CHUNK_BYTES`]) and [`SecurityLimits::max_chunk_bytes`].
pub const HDF5_MAX_CHUNK_BYTES: usize = usize::MAX;

/// Default largest decoded selection one dataset read will allocate:
/// unlimited.
///
/// A dataset's extent comes from the file, so callers reading untrusted files
/// should set [`OpenOptions::max_read_bytes`] to what they can afford.
pub const DEFAULT_MAX_READ_BYTES: usize = usize::MAX;

/// Default largest object header, across all of its chunks, the reader will
/// read: 64 MiB.
///
/// Real object headers are a few KiB; each message is at most 64 KiB and
/// attributes past a handful move to dense storage outside the header. The
/// bound applies before each header chunk is read, so continuation chunks
/// that overlap or repeat cannot multiply the bytes parsed for one object.
pub const DEFAULT_MAX_OBJECT_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Default byte capacity of a file's chunk cache (64 MiB).
pub const DEFAULT_CHUNK_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Default number of chunk cache slots.
pub const DEFAULT_CHUNK_CACHE_SLOTS: usize = 521;

/// Configuration options for opening an HDF5 file.
pub struct OpenOptions {
    /// Maximum bytes for the chunk cache. Default: 64 MiB.
    /// Zero disables both chunk retention and the optional 32 MiB hot-array copy.
    pub chunk_cache_bytes: usize,
    /// Maximum number of chunk cache slots. Default: 521.
    pub chunk_cache_slots: usize,
    /// Preemption weight `rdcc_w0` in `[0.0, 1.0]`. Default:
    /// [`DEFAULT_CHUNK_CACHE_PREEMPTION`].
    pub chunk_cache_preemption: f64,
    /// Optional byte ceiling for the parsed object-header LRU cache (`None` = unbounded).
    pub max_metadata_cache_bytes: Option<usize>,
    /// Evict cached object headers once their last `Group`/`Dataset` handle closes
    /// (`H5Pset_evict_on_close` semantics). Default: `false`.
    pub evict_on_close: bool,
    /// Custom filter registry. If `None`, the default built-in filters are used.
    pub filter_registry: Option<FilterRegistry>,
    /// Resolver for HDF5 external raw data files. If `None`, external raw data
    /// files are not resolved.
    pub external_file_resolver: Option<Arc<dyn ExternalFileResolver>>,
    /// Optional resolver for HDF5 external links.
    pub external_link_resolver: Option<Arc<dyn ExternalLinkResolver>>,
    /// Largest decoded chunk (chunk dimensions times element size) a read
    /// may allocate. Larger chunks are refused with [`Error::ResourceLimit`]
    /// before allocation. Default: [`DEFAULT_MAX_CHUNK_BYTES`]; also bounded
    /// by [`SecurityLimits::max_chunk_bytes`] and [`SecurityLimits::max_total_alloc_bytes`].
    pub max_chunk_bytes: usize,
    /// Largest decoded selection (selected elements times the dataset's
    /// element size) one read call may allocate, for `read_array*`,
    /// `read_slice*`, `read_rows_columns_chunked*`, `read_raw_bytes`,
    /// `read_native_bytes`, `read_string` and `read_strings`. Larger
    /// selections are refused with [`Error::ResourceLimit`] before
    /// allocation. Reads into caller-provided buffers are not limited.
    /// Default: [`DEFAULT_MAX_READ_BYTES`] (unlimited).
    pub max_read_bytes: usize,
    /// Largest object header, summed over its first chunk and every
    /// continuation chunk, the reader will read and parse. Larger headers
    /// are refused with [`Error::ResourceLimit`] before the chunk that would
    /// exceed the limit is read. Default: [`DEFAULT_MAX_OBJECT_HEADER_BYTES`].
    pub max_object_header_bytes: usize,
    /// Advisory file-locking mode for disk opens. `None` checks
    /// `HDF5_USE_FILE_LOCKING` and defaults to lockless [`FileLockingMode::None`].
    pub file_locking: Option<FileLockingMode>,
    /// Policy when superblock `consistency_flags` signals a writer in progress.
    pub consistency_policy: ConsistencyPolicy,
    /// Bounded retry policy for transient `EINTR` / `EAGAIN` / optional `ESTALE`.
    pub retry_policy: IoRetryPolicy,
    /// Check snapshot metadata before every positional read rather than only on
    /// unexpected short reads / EOF.
    pub strict_snapshot: bool,
    /// Opt-in OS page-cache access-pattern and streaming-eviction policy.
    pub cache_advice: CacheAdvice,
    /// Allow legacy HDF5 `< 1.6.3` little-endian halfword-swapped Fletcher-32
    /// checksums when the standard checksum does not match. Default: `false`.
    pub legacy_fletcher32_fallback: bool,
    /// Permit resolving absolute source file paths inside HDF5 Virtual Datasets.
    /// Defaults to `false` so untrusted files cannot probe arbitrary paths.
    pub allow_vds_absolute_paths: bool,
    /// Unified traversal, metadata, VLen/string, filter-expansion, and allocation limits.
    pub security_limits: SecurityLimits,
}

impl Default for OpenOptions {
    fn default() -> Self {
        OpenOptions {
            chunk_cache_bytes: DEFAULT_CHUNK_CACHE_BYTES,
            chunk_cache_slots: DEFAULT_CHUNK_CACHE_SLOTS,
            chunk_cache_preemption: DEFAULT_CHUNK_CACHE_PREEMPTION,
            max_metadata_cache_bytes: None,
            evict_on_close: false,
            filter_registry: None,
            external_file_resolver: None,
            external_link_resolver: None,
            max_chunk_bytes: DEFAULT_MAX_CHUNK_BYTES,
            max_read_bytes: DEFAULT_MAX_READ_BYTES,
            max_object_header_bytes: DEFAULT_MAX_OBJECT_HEADER_BYTES,
            file_locking: None,
            consistency_policy: ConsistencyPolicy::Ignore,
            retry_policy: IoRetryPolicy::default(),
            strict_snapshot: false,
            cache_advice: CacheAdvice::Default,
            legacy_fletcher32_fallback: false,
            allow_vds_absolute_paths: false,
            security_limits: SecurityLimits::default(),
        }
    }
}

impl OpenOptions {
    /// Set [`OpenOptions::chunk_cache_bytes`].
    pub fn with_chunk_cache_bytes(mut self, chunk_cache_bytes: usize) -> Self {
        self.chunk_cache_bytes = chunk_cache_bytes;
        self
    }

    /// Set [`OpenOptions::chunk_cache_slots`].
    pub fn with_chunk_cache_slots(mut self, chunk_cache_slots: usize) -> Self {
        self.chunk_cache_slots = chunk_cache_slots;
        self
    }

    /// Set [`OpenOptions::chunk_cache_preemption`].
    pub fn with_chunk_cache_preemption(mut self, preemption: f64) -> Self {
        self.chunk_cache_preemption = preemption;
        self
    }

    /// Set [`OpenOptions::max_metadata_cache_bytes`].
    pub fn with_max_metadata_cache_bytes(mut self, max_bytes: Option<usize>) -> Self {
        self.max_metadata_cache_bytes = max_bytes;
        self
    }

    /// Set [`OpenOptions::evict_on_close`].
    pub fn with_evict_on_close(mut self, evict_on_close: bool) -> Self {
        self.evict_on_close = evict_on_close;
        self
    }

    /// Set [`OpenOptions::filter_registry`].
    pub fn with_filter_registry(mut self, filter_registry: FilterRegistry) -> Self {
        self.filter_registry = Some(filter_registry);
        self
    }

    /// Set [`OpenOptions::external_file_resolver`].
    pub fn with_external_file_resolver(mut self, resolver: Arc<dyn ExternalFileResolver>) -> Self {
        self.external_file_resolver = Some(resolver);
        self
    }

    /// Set [`OpenOptions::external_link_resolver`].
    pub fn with_external_link_resolver(mut self, resolver: Arc<dyn ExternalLinkResolver>) -> Self {
        self.external_link_resolver = Some(resolver);
        self
    }

    /// Set [`OpenOptions::allow_vds_absolute_paths`].
    pub fn with_allow_vds_absolute_paths(mut self, allow: bool) -> Self {
        self.allow_vds_absolute_paths = allow;
        self
    }

    /// Set [`OpenOptions::security_limits`].
    pub fn with_security_limits(mut self, security_limits: SecurityLimits) -> Self {
        self.security_limits = security_limits;
        self
    }

    /// Set [`OpenOptions::max_chunk_bytes`].
    pub fn with_max_chunk_bytes(mut self, max_chunk_bytes: usize) -> Self {
        self.max_chunk_bytes = max_chunk_bytes;
        self
    }

    /// Set [`OpenOptions::max_read_bytes`].
    pub fn with_max_read_bytes(mut self, max_read_bytes: usize) -> Self {
        self.max_read_bytes = max_read_bytes;
        self
    }

    /// Set [`OpenOptions::max_object_header_bytes`].
    pub fn with_max_object_header_bytes(mut self, max_object_header_bytes: usize) -> Self {
        self.max_object_header_bytes = max_object_header_bytes;
        self
    }

    /// Set [`OpenOptions::file_locking`].
    pub fn with_file_locking(mut self, locking: FileLockingMode) -> Self {
        self.file_locking = Some(locking);
        self
    }

    /// Set [`OpenOptions::consistency_policy`].
    pub fn with_consistency_policy(mut self, policy: ConsistencyPolicy) -> Self {
        self.consistency_policy = policy;
        self
    }

    /// Set [`OpenOptions::retry_policy`].
    pub fn with_retry_policy(mut self, retry_policy: IoRetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Set [`OpenOptions::strict_snapshot`].
    pub fn with_strict_snapshot(mut self, strict_snapshot: bool) -> Self {
        self.strict_snapshot = strict_snapshot;
        self
    }

    /// Set [`OpenOptions::cache_advice`].
    pub fn with_cache_advice(mut self, cache_advice: CacheAdvice) -> Self {
        self.cache_advice = cache_advice;
        self
    }

    /// Set [`OpenOptions::legacy_fletcher32_fallback`].
    pub fn with_legacy_fletcher32_fallback(mut self, enabled: bool) -> Self {
        self.legacy_fletcher32_fallback = enabled;
        self
    }

    fn file_open_policy(&self) -> FileOpenPolicy {
        FileOpenPolicy {
            locking: self.file_locking,
            retry: self.retry_policy,
            strict_snapshot: self.strict_snapshot,
            cache_advice: self.cache_advice,
        }
    }
}

/// Resolves file names from HDF5 External Data Files messages to storage.
///
/// Implementations are responsible for their own path security policy. The
/// built-in [`FilesystemExternalFileResolver`] confines normal paths to a base
/// directory and, on Unix, opens paths through an anchored directory handle
/// without following symlinks. On non-Unix platforms it falls back to
/// canonicalize-then-open, so attacker-writable resolver roots are out of
/// scope there.
pub trait ExternalFileResolver: Send + Sync {
    fn resolve_external_file(&self, filename: &str) -> Result<Option<DynStorage>>;

    #[doc(hidden)]
    fn with_base_dir(&self, _base_dir: &Path) -> Option<Arc<dyn ExternalFileResolver>> {
        None
    }
}

/// Resolves HDF5 external links to another opened file.
///
/// Implementations are responsible for their own path security policy. The
/// built-in [`FilesystemExternalLinkResolver`] confines normal paths to a base
/// directory and, on Unix, opens paths through an anchored directory handle
/// without following symlinks. On non-Unix platforms it falls back to
/// canonicalize-then-open, so attacker-writable resolver roots are out of
/// scope there.
pub trait ExternalLinkResolver: Send + Sync {
    fn resolve_external_link(&self, filename: &str) -> Result<Option<Hdf5File>>;

    #[doc(hidden)]
    fn filesystem_base_dir(&self) -> Option<&Path> {
        None
    }
}

pub(crate) fn normalize_resolver_path(filename: &str, description: &str) -> Result<PathBuf> {
    let path = Path::new(filename);
    if path.as_os_str().is_empty() {
        return Err(Error::InvalidData(format!("{description} path is empty")));
    }

    if path.is_absolute() {
        return Err(Error::InvalidData(format!(
            "{description} path must be relative: {filename}"
        )));
    }

    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(name) => normalized.push(name),
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                return Err(Error::InvalidData(format!(
                    "{description} path must stay within the resolver base directory: {filename}"
                )));
            }
        }
    }

    if normalized.as_os_str().is_empty() {
        return Err(Error::InvalidData(format!("{description} path is empty")));
    }

    Ok(normalized)
}

#[cfg(not(unix))]
pub(crate) fn open_external_file_within_base(
    base_dir: &Path,
    relative_path: &Path,
    description: &str,
    filename: &str,
) -> Result<Option<File>> {
    let base_input = io_guard::normalize_open_path(base_dir);
    let base = match base_input.canonicalize() {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    let candidate = io_guard::normalize_open_path(&base.join(relative_path));
    let resolved = match candidate.canonicalize() {
        Ok(path) => path,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };

    if !resolved.starts_with(&base) {
        return Err(Error::InvalidData(format!(
            "{description} path escapes the resolver base directory: {filename}"
        )));
    }

    Ok(Some(io_guard::open_readonly_shared(&resolved)?))
}

#[cfg(unix)]
pub(crate) fn open_external_file_within_base(
    base_dir: &Path,
    relative_path: &Path,
    description: &str,
    filename: &str,
) -> Result<Option<File>> {
    let mut dir = match open_unix_path(
        base_dir,
        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
    ) {
        Ok(file) => file,
        Err(err) if path_lookup_is_missing(&err) => return Ok(None),
        Err(err) if path_lookup_is_symlink(&err) => {
            return Err(Error::InvalidData(format!(
                "{description} resolver base directory must not be a symlink"
            )));
        }
        Err(err) => return Err(err.into()),
    };
    if !dir.metadata()?.is_dir() {
        return Ok(None);
    }

    let parts: Vec<&OsStr> = relative_path
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect();

    let Some((leaf, parents)) = parts.split_last() else {
        return Err(Error::InvalidData(format!("{description} path is empty")));
    };

    for parent in parents {
        dir = match open_unix_child(
            &dir,
            parent,
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        ) {
            Ok(file) => file,
            Err(err) if path_lookup_is_missing(&err) => return Ok(None),
            Err(err) if path_lookup_is_symlink(&err) => {
                return Err(symlink_resolver_error(description, filename));
            }
            Err(err) => return Err(err.into()),
        };
        if !dir.metadata()?.is_dir() {
            return Ok(None);
        }
    }

    let file = match open_unix_child(
        &dir,
        leaf,
        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
    ) {
        Ok(file) => file,
        Err(err) if path_lookup_is_missing(&err) => return Ok(None),
        Err(err) if path_lookup_is_symlink(&err) => {
            return Err(symlink_resolver_error(description, filename));
        }
        Err(err) => return Err(err.into()),
    };

    if file.metadata()?.is_dir() {
        return Err(Error::InvalidData(format!(
            "{description} path resolves to a directory: {filename}"
        )));
    }

    Ok(Some(file))
}

#[cfg(unix)]
fn open_unix_path(path: &Path, flags: libc::c_int) -> std::io::Result<File> {
    let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "filesystem path contains an interior NUL byte",
        )
    })?;
    // SAFETY: `path` is NUL-terminated, `flags` is passed through unchanged,
    // and the returned descriptor is checked before ownership is assumed.
    let fd = unsafe { libc::open(path.as_ptr(), flags) };
    file_from_unix_fd(fd)
}

#[cfg(unix)]
fn open_unix_child(dir: &File, name: &OsStr, flags: libc::c_int) -> std::io::Result<File> {
    let name = CString::new(name.as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "filesystem path contains an interior NUL byte",
        )
    })?;
    // SAFETY: `dir` owns a live descriptor, `name` is NUL-terminated, and the
    // returned descriptor is checked before ownership is assumed.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
    file_from_unix_fd(fd)
}

#[cfg(unix)]
fn file_from_unix_fd(fd: libc::c_int) -> std::io::Result<File> {
    if fd < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        // SAFETY: a successful `open`/`openat` returned an owned descriptor,
        // and this transfers that ownership exactly once to `File`.
        Ok(unsafe { File::from_raw_fd(fd) })
    }
}

#[cfg(unix)]
fn path_lookup_is_missing(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::NotFound
        || matches!(err.raw_os_error(), Some(code) if code == libc::ENOTDIR)
}

#[cfg(unix)]
fn path_lookup_is_symlink(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(code) if code == libc::ELOOP)
}

#[cfg(unix)]
fn symlink_resolver_error(description: &str, filename: &str) -> Error {
    Error::InvalidData(format!(
        "{description} path escapes the resolver base directory or uses a symlink: {filename}"
    ))
}

/// Filesystem resolver for external raw data files.
///
/// The resolver rejects absolute paths and `..` components. On Unix, it opens
/// paths relative to `base_dir` using `openat` and `O_NOFOLLOW`, so symlinks
/// are rejected instead of being followed. On non-Unix platforms,
/// attacker-writable resolver roots are out of scope.
#[derive(Debug, Clone)]
pub struct FilesystemExternalFileResolver {
    base_dir: PathBuf,
}

impl FilesystemExternalFileResolver {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
        }
    }

    fn relative_path_for(&self, filename: &str) -> Result<PathBuf> {
        normalize_resolver_path(filename, "external raw data file")
    }
}

impl ExternalFileResolver for FilesystemExternalFileResolver {
    fn resolve_external_file(&self, filename: &str) -> Result<Option<DynStorage>> {
        let relative_path = self.relative_path_for(filename)?;
        let Some(file) = open_external_file_within_base(
            &self.base_dir,
            &relative_path,
            "external raw data file",
            filename,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(Arc::new(FileStorage::from_file(file)?)))
    }

    fn with_base_dir(&self, base_dir: &Path) -> Option<Arc<dyn ExternalFileResolver>> {
        Some(Arc::new(FilesystemExternalFileResolver::new(base_dir)))
    }
}

/// Filesystem resolver for external links. Linked files are cached after the
/// first successful open.
///
/// The resolver rejects absolute paths and `..` components. On Unix, it opens
/// paths relative to `base_dir` using `openat` and `O_NOFOLLOW`, so symlinks
/// are rejected instead of being followed. On non-Unix platforms,
/// attacker-writable resolver roots are out of scope.
pub struct FilesystemExternalLinkResolver {
    base_dir: PathBuf,
    cache: parking_lot::Mutex<HashMap<PathBuf, Hdf5File>>,
}

impl FilesystemExternalLinkResolver {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
            cache: parking_lot::Mutex::new(HashMap::new()),
        }
    }

    fn relative_path_for(&self, filename: &str) -> Result<PathBuf> {
        normalize_resolver_path(filename, "external link")
    }
}

impl ExternalLinkResolver for FilesystemExternalLinkResolver {
    fn resolve_external_link(&self, filename: &str) -> Result<Option<Hdf5File>> {
        let relative_path = self.relative_path_for(filename)?;

        if let Some(file) = self.cache.lock().get(&relative_path).cloned() {
            return Ok(Some(file));
        }

        let Some(opened) = open_external_file_within_base(
            &self.base_dir,
            &relative_path,
            "external link",
            filename,
        )?
        else {
            return Ok(None);
        };

        let file = Hdf5File::from_storage(Arc::new(FileStorage::from_file(opened)?))?;
        self.cache.lock().insert(relative_path, file.clone());
        Ok(Some(file))
    }

    fn filesystem_base_dir(&self) -> Option<&Path> {
        Some(&self.base_dir)
    }
}

/// An opened HDF5 file.
///
/// This is the main entry point for reading HDF5 files. Storage is random-
/// access and range-based, so metadata and data reads do not require an eager
/// whole-file mapping.
#[derive(Clone)]
pub struct Hdf5File {
    context: Arc<FileContext>,
}

pub(crate) struct FileContext {
    pub(crate) storage: DynStorage,
    pub(crate) superblock: Superblock,
    pub(crate) driver_info: Option<DriverInfoBlock>,
    pub(crate) shared_file_id: Option<SharedFileIdentity>,
    pub(crate) chunk_cache: Arc<ChunkCache>,
    pub(crate) var_chunk_caches: parking_lot::Mutex<HashMap<u64, Arc<ChunkCache>>>,
    pub(crate) header_cache: HeaderCache,
    pub(crate) old_groups: parking_lot::Mutex<HashMap<u64, Arc<group::OldGroupEntries>>>,
    pub(crate) global_heaps: parking_lot::Mutex<GlobalHeapCache>,
    pub(crate) dataset_path_cache: Arc<parking_lot::Mutex<HashMap<String, Arc<DatasetTemplate>>>>,
    pub(crate) dataset_object_cache: parking_lot::Mutex<HashMap<u64, Arc<DatasetTemplate>>>,
    pub(crate) filter_registry: Arc<FilterRegistry>,
    pub(crate) external_file_resolver: Option<Arc<dyn ExternalFileResolver>>,
    pub(crate) external_link_resolver: Option<Arc<dyn ExternalLinkResolver>>,
    pub(crate) external_file_cache: parking_lot::Mutex<HashMap<String, DynStorage>>,
    pub(crate) external_link_cache: parking_lot::Mutex<HashMap<String, Hdf5File>>,
    pub(crate) max_chunk_bytes: usize,
    pub(crate) max_read_bytes: usize,
    pub(crate) max_object_header_bytes: usize,
    pub(crate) lazy_metadata: bool,
    pub(crate) cache_advice: CacheAdvice,
    pub(crate) file_open_policy: FileOpenPolicy,
    pub(crate) file_space_info: Option<FileSpaceInfoMessage>,
    pub(crate) base_dir: Option<PathBuf>,
    pub(crate) allow_vds_absolute_paths: bool,
    pub(crate) security_limits: SecurityLimits,
    pub(crate) security_state: Arc<SecurityState>,
    swmr_source: Option<Arc<SwmrSource>>,
    sohm_table: OnceLock<std::result::Result<Option<SharedMessageTableRef>, String>>,
    full_file_cache: OnceLock<StorageBuffer>,
}

fn resolve_shared_file_id(
    storage: &DynStorage,
    strict_snapshot: bool,
    registry: &FilterRegistry,
    security_limits: &SecurityLimits,
) -> Option<SharedFileIdentity> {
    if strict_snapshot
        || registry.has_custom_filters()
        || *security_limits != SecurityLimits::default()
    {
        return None;
    }
    storage
        .file_snapshot()
        .and_then(|snap| SharedFileIdentity::from_snapshot(&snap))
}

#[derive(Clone)]
struct SwmrSource {
    path: PathBuf,
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    chunk_cache_preemption: f64,
    max_metadata_cache_bytes: Option<usize>,
    evict_on_close: bool,
    max_chunk_bytes: usize,
    max_read_bytes: usize,
    max_object_header_bytes: usize,
    retry_policy: IoRetryPolicy,
    strict_snapshot: bool,
    cache_advice: CacheAdvice,
    legacy_fletcher32_fallback: bool,
    allow_vds_absolute_paths: bool,
    security_limits: SecurityLimits,
}

impl SwmrSource {
    fn from_options(path: PathBuf, options: &OpenOptions) -> Self {
        Self {
            path,
            chunk_cache_bytes: options.chunk_cache_bytes,
            chunk_cache_slots: options.chunk_cache_slots,
            chunk_cache_preemption: options.chunk_cache_preemption,
            max_metadata_cache_bytes: options.max_metadata_cache_bytes,
            evict_on_close: options.evict_on_close,
            max_chunk_bytes: options.max_chunk_bytes,
            max_read_bytes: options.max_read_bytes,
            max_object_header_bytes: options.max_object_header_bytes,
            retry_policy: options.retry_policy,
            strict_snapshot: options.strict_snapshot,
            cache_advice: options.cache_advice,
            legacy_fletcher32_fallback: options.legacy_fletcher32_fallback,
            allow_vds_absolute_paths: options.allow_vds_absolute_paths,
            security_limits: options.security_limits,
        }
    }

    fn to_open_options(&self) -> OpenOptions {
        OpenOptions {
            chunk_cache_bytes: self.chunk_cache_bytes,
            chunk_cache_slots: self.chunk_cache_slots,
            chunk_cache_preemption: self.chunk_cache_preemption,
            max_metadata_cache_bytes: self.max_metadata_cache_bytes,
            evict_on_close: self.evict_on_close,
            filter_registry: None,
            external_file_resolver: None,
            external_link_resolver: None,
            max_chunk_bytes: self.max_chunk_bytes,
            max_read_bytes: self.max_read_bytes,
            max_object_header_bytes: self.max_object_header_bytes,
            file_locking: Some(FileLockingMode::None),
            consistency_policy: ConsistencyPolicy::Ignore,
            retry_policy: self.retry_policy,
            strict_snapshot: self.strict_snapshot,
            cache_advice: self.cache_advice,
            legacy_fletcher32_fallback: self.legacy_fletcher32_fallback,
            allow_vds_absolute_paths: self.allow_vds_absolute_paths,
            security_limits: self.security_limits,
        }
    }
}

impl FileContext {
    pub(crate) fn resolve_vlen_reference_bytes(
        &self,
        reference: &[u8],
        base_element_size: usize,
    ) -> Result<Vec<u8>> {
        self.resolve_vlen_reference_bytes_with_limit(
            reference,
            base_element_size,
            self.max_read_bytes,
        )
    }

    pub(crate) fn resolve_vlen_reference_bytes_with_limit(
        &self,
        reference: &[u8],
        base_element_size: usize,
        max_heap_bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut cursor = io::Cursor::new(reference);
        let count = cursor.read_u32_le()? as usize;
        let address = cursor.read_offset(self.superblock.offset_size)?;
        let index = cursor.read_u32_le()?;
        if io::Cursor::is_undefined_offset(address, self.superblock.offset_size) || index == 0 {
            return Ok(Vec::new());
        }
        if count > self.security_limits.max_vlen_elements {
            return Err(Error::ResourceLimit(format!(
                "vlen sequence has {count} elements, exceeding max_vlen_elements ({})",
                self.security_limits.max_vlen_elements
            )));
        }
        let index = u16::try_from(index)
            .map_err(|_| Error::InvalidData("vlen heap object index exceeds u16".into()))?;
        let bytes = count
            .checked_mul(base_element_size)
            .ok_or_else(|| Error::InvalidData("vlen sequence byte size overflows".into()))?;
        self.security_state
            .try_reserve_alloc(bytes, &self.security_limits)
            .map_err(Error::ResourceLimit)?;
        let heap = self.global_heap_with_limit(address, max_heap_bytes)?;
        let object = heap.get_object(index).ok_or_else(|| {
            Error::InvalidData(format!("missing vlen heap object {index} at {address:#x}"))
        })?;
        let data = object.data.get(..bytes).ok_or_else(|| {
            Error::InvalidData("vlen heap object is shorter than its reference".into())
        })?;
        Ok(data.to_vec())
    }

    pub(crate) fn read_range_with_limit(
        &self,
        offset: u64,
        len: usize,
        limit: usize,
        label: &str,
    ) -> Result<StorageBuffer> {
        if len > limit {
            return Err(Error::ResourceLimit(format!(
                "{label} ({len} bytes) exceeds limit ({limit})"
            )));
        }
        self.storage.read_range(offset, len)
    }

    pub(crate) fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        self.read_range_with_limit(offset, len, self.max_read_bytes, "range read")
    }

    pub(crate) fn read_metadata_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        self.read_range_with_limit(offset, len, self.max_object_header_bytes, "metadata read")
    }

    pub(crate) fn chunk_cache_for_dataset(&self, data_address: u64) -> Arc<ChunkCache> {
        self.var_chunk_caches
            .lock()
            .get(&data_address)
            .cloned()
            .unwrap_or_else(|| Arc::clone(&self.chunk_cache))
    }

    pub(crate) fn full_file_data(&self) -> Result<StorageBuffer> {
        if let Some(buffer) = self.full_file_cache.get() {
            return Ok(buffer.clone());
        }

        let len = usize::try_from(self.storage.len()).map_err(|_| {
            Error::InvalidData("file size exceeds platform usize capacity".to_string())
        })?;
        let buffer = self.storage.read_range(0, len)?;
        Ok(self.full_file_cache.get_or_init(|| buffer).clone())
    }

    /// The global heap collection at `address`, parsed at most once while it stays cached.
    pub(crate) fn global_heap(&self, address: u64) -> Result<Arc<GlobalHeapCollection>> {
        self.global_heap_with_limit(address, self.max_read_bytes)
    }

    pub(crate) fn global_heap_with_limit(
        &self,
        address: u64,
        max_bytes: usize,
    ) -> Result<Arc<GlobalHeapCollection>> {
        if let Some(collection) = self.global_heaps.lock().get(address) {
            return Ok(collection);
        }

        let collection = Arc::new(GlobalHeapCollection::parse_at_storage_with_security(
            self.storage.as_ref(),
            address,
            self.superblock.offset_size,
            self.superblock.length_size,
            max_bytes,
            Some(&self.security_limits),
            Some(self.security_state.as_ref()),
        )?);
        self.global_heaps.lock().insert(address, collection.clone());
        Ok(collection)
    }

    /// Best-effort batch prefetch of global heap collections at `addresses`,
    /// bounded by `self.max_read_bytes`.
    pub(crate) fn prefetch_global_heaps(&self, addresses: &[u64]) {
        self.prefetch_global_heaps_with_limit(addresses, self.max_read_bytes);
    }

    /// Best-effort batch prefetch of global heap collections at `addresses`,
    /// bounded by `max_bytes`.
    pub(crate) fn prefetch_global_heaps_with_limit(&self, addresses: &[u64], max_bytes: usize) {
        if self.storage.is_zero_copy() || addresses.len() < 2 {
            return;
        }
        let offset_size = self.superblock.offset_size;
        let mut unique = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let max_cache_bytes = {
            let cache = self.global_heaps.lock();
            for &address in addresses {
                if address == 0
                    || io::Cursor::is_undefined_offset(address, offset_size)
                    || !seen.insert(address)
                    || cache.contains(address)
                {
                    continue;
                }
                unique.push(address);
            }
            cache.max_bytes()
        };
        if unique.len() < 2 || max_cache_bytes == 0 {
            return;
        }
        let max_entries = (max_cache_bytes / global_heap::SPECULATIVE_GCOL_WINDOW_BYTES).max(1);
        if unique.len() > max_entries {
            unique.truncate(max_entries);
        }
        unique.sort_unstable();

        let config = global_heap::GlobalHeapPrefetchConfig {
            offset_size,
            length_size: self.superblock.length_size,
            max_read_bytes: max_bytes,
            max_cache_bytes,
            security_limits: Some(&self.security_limits),
            security_state: Some(self.security_state.as_ref()),
        };
        let fetched = GlobalHeapCollection::prefetch_from_storage_with_security(
            self.storage.as_ref(),
            &unique,
            &config,
        );
        if !fetched.is_empty() {
            let mut cache = self.global_heaps.lock();
            for (address, collection) in fetched {
                cache.insert(address, collection);
            }
        }
    }

    pub(crate) fn get_or_parse_header(&self, addr: u64) -> Result<Arc<ObjectHeader>> {
        if let Some(hdr) = self.header_cache.get(addr) {
            return Ok(hdr);
        }

        let mut hdr = ObjectHeader::parse_at_storage_with_limit(
            self.storage.as_ref(),
            addr,
            self.superblock.offset_size,
            self.superblock.length_size,
            self.max_object_header_bytes,
        )?;
        hdr.resolve_shared_messages_storage_with_sohm(
            self.storage.as_ref(),
            self.superblock.offset_size,
            self.superblock.length_size,
            self.max_object_header_bytes,
            |heap_id, message_type| self.resolve_sohm_message(heap_id, message_type),
        )?;
        let arc = Arc::new(hdr);
        self.header_cache.insert(addr, Arc::clone(&arc));
        Ok(arc)
    }

    /// Parse the object header at `addr` again, bypassing the header cache,
    /// and record the exact datatype encodings parsed for it, including those
    /// of shared messages it refers to.
    pub(crate) fn parse_header_capturing(
        &self,
        addr: u64,
    ) -> Result<(ObjectHeader, messages::CapturedEncodings)> {
        let capture = messages::RawCapture::start();
        let mut hdr = ObjectHeader::parse_at_storage_with_limit(
            self.storage.as_ref(),
            addr,
            self.superblock.offset_size,
            self.superblock.length_size,
            self.max_object_header_bytes,
        )?;
        hdr.resolve_shared_messages_storage_with_sohm(
            self.storage.as_ref(),
            self.superblock.offset_size,
            self.superblock.length_size,
            self.max_object_header_bytes,
            |heap_id, message_type| self.resolve_sohm_message(heap_id, message_type),
        )?;
        Ok((hdr, capture.finish()))
    }

    fn resolve_sohm_payload(&self, heap_id: &[u8], message_type: u16) -> Result<Option<Vec<u8>>> {
        let Some(table) = self.sohm_table()? else {
            return Ok(None);
        };
        table.resolve_heap_payload(
            heap_id,
            message_type,
            self.storage.as_ref(),
            self.superblock.offset_size,
            self.superblock.length_size,
            Some(self.filter_registry.as_ref()),
            Some((&self.security_limits, self.security_state.as_ref())),
        )
    }

    pub(crate) fn resolve_sohm_message(
        &self,
        heap_id: &[u8],
        message_type: u16,
    ) -> Result<Option<(HdfMessage, Option<messages::datatype::BitLayoutTree>)>> {
        let Some(table) = self.sohm_table()? else {
            return Ok(None);
        };
        table.resolve_heap_message(
            heap_id,
            message_type,
            self.storage.as_ref(),
            self.superblock.offset_size,
            self.superblock.length_size,
            Some(self.filter_registry.as_ref()),
            Some((&self.security_limits, self.security_state.as_ref())),
        )
    }

    fn sohm_table(&self) -> Result<Option<SharedMessageTableRef>> {
        let cached = self
            .sohm_table
            .get_or_init(|| self.load_sohm_table().map_err(|err| err.to_string()));
        match cached {
            Ok(table) => Ok(table.clone()),
            Err(message) => Err(Error::InvalidData(format!(
                "failed to load SOHM table: {message}"
            ))),
        }
    }

    fn load_sohm_table(&self) -> Result<Option<SharedMessageTableRef>> {
        let Some(extension_address) = self.superblock.extension_address else {
            return Ok(None);
        };
        let extension = ObjectHeader::parse_at_storage_with_limit(
            self.storage.as_ref(),
            extension_address,
            self.superblock.offset_size,
            self.superblock.length_size,
            self.max_object_header_bytes,
        )?;

        let shared_table = extension.messages.iter().find_map(|message| match message {
            HdfMessage::SharedTable(table) => Some(table),
            _ => None,
        });
        let Some(shared_table) = shared_table else {
            return Ok(None);
        };

        let table = crate::shared_message_table::SharedMessageTable::parse_at_storage(
            self.storage.as_ref(),
            shared_table.table_address,
            shared_table.num_indices,
            self.superblock.offset_size,
        )?;
        Ok(Some(Arc::new(table)))
    }

    pub(crate) fn resolve_external_file(&self, filename: &str) -> Result<Option<DynStorage>> {
        if let Some(storage) = self.external_file_cache.lock().get(filename).cloned() {
            return Ok(Some(storage));
        }

        let Some(resolver) = self.external_file_resolver.as_ref() else {
            return Ok(None);
        };
        self.security_state
            .check_external_file_open(&self.security_limits)
            .map_err(Error::ResourceLimit)?;
        let Some(storage) = resolver.resolve_external_file(filename)? else {
            return Ok(None);
        };
        self.security_state
            .try_record_external_file_open(&self.security_limits)
            .map_err(Error::ResourceLimit)?;
        self.external_file_cache
            .lock()
            .insert(filename.to_string(), storage.clone());
        Ok(Some(storage))
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(storage: DynStorage, offset_size: u8) -> Arc<Self> {
        Arc::new(Self {
            storage,
            superblock: Superblock {
                version: 2,
                offset_size,
                length_size: 8,
                group_leaf_node_k: 0,
                group_internal_node_k: 0,
                indexed_storage_k: 0,
                consistency_flags: 0,
                base_address: 0,
                free_space_address: u64::MAX,
                eof_address: 0,
                driver_info_address: u64::MAX,
                root_symbol_table_entry: None,
                root_object_header_address: Some(0),
                extension_address: None,
            },
            driver_info: None,
            shared_file_id: None,
            chunk_cache: Arc::new(ChunkCache::new(1024, 8)),
            var_chunk_caches: parking_lot::Mutex::new(HashMap::new()),
            header_cache: HeaderCache::unbounded(),
            old_groups: Default::default(),
            global_heaps: Default::default(),
            dataset_path_cache: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            dataset_object_cache: Default::default(),
            filter_registry: Arc::new(FilterRegistry::default()),
            external_file_resolver: None,
            external_link_resolver: None,
            external_file_cache: parking_lot::Mutex::new(HashMap::new()),
            external_link_cache: parking_lot::Mutex::new(HashMap::new()),
            max_chunk_bytes: DEFAULT_MAX_CHUNK_BYTES,
            max_read_bytes: DEFAULT_MAX_READ_BYTES,
            max_object_header_bytes: DEFAULT_MAX_OBJECT_HEADER_BYTES,
            lazy_metadata: false,
            cache_advice: CacheAdvice::Default,
            file_open_policy: FileOpenPolicy::default(),
            file_space_info: None,
            base_dir: None,
            allow_vds_absolute_paths: false,
            security_limits: SecurityLimits::default(),
            security_state: Arc::new(SecurityState::new()),
            swmr_source: None,
            sohm_table: OnceLock::new(),
            full_file_cache: OnceLock::new(),
        })
    }

    pub(crate) fn open_child_file_at_path(
        &self,
        file: File,
        target_path: &Path,
        fallback_dir: &Path,
    ) -> Result<Hdf5File> {
        let target_parent = target_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| fallback_dir.to_path_buf());
        let storage: DynStorage = Arc::new(FileStorage::from_file_with_policy(
            file,
            Some(target_path),
            self.file_open_policy,
        )?);
        let child_ext_file_resolver = self.external_file_resolver.as_ref().map(|r| {
            r.with_base_dir(&target_parent)
                .unwrap_or_else(|| Arc::clone(r))
        });
        let child_ext_link_resolver = self.external_link_resolver.as_ref().map(|_| {
            Arc::new(FilesystemExternalLinkResolver::new(target_parent.clone()))
                as Arc<dyn ExternalLinkResolver>
        });
        let mut h5 = Hdf5File::from_parent_storage(
            storage,
            self,
            child_ext_file_resolver,
            child_ext_link_resolver,
        )?;
        h5.set_base_dir(target_parent);
        Ok(h5)
    }

    pub(crate) fn resolve_external_link_file(&self, filename: &str) -> Result<Option<Hdf5File>> {
        if let Some(file) = self.external_link_cache.lock().get(filename).cloned() {
            return Ok(Some(file));
        }
        let Some(resolver) = self.external_link_resolver.as_ref() else {
            return Ok(None);
        };
        let Some(file) = (if let Some(base_dir) = resolver.filesystem_base_dir() {
            let relative_path = normalize_resolver_path(filename, "external link")?;
            let Some(opened) = open_external_file_within_base(
                base_dir,
                &relative_path,
                "external link",
                filename,
            )?
            else {
                return Ok(None);
            };
            self.security_state
                .try_record_external_file_open(&self.security_limits)
                .map_err(Error::ResourceLimit)?;
            let target_path = base_dir.join(&relative_path);
            Some(self.open_child_file_at_path(opened, &target_path, base_dir)?)
        } else {
            self.security_state
                .check_external_file_open(&self.security_limits)
                .map_err(Error::ResourceLimit)?;
            let resolved = resolver.resolve_external_link(filename)?;
            if resolved.is_some() {
                self.security_state
                    .try_record_external_file_open(&self.security_limits)
                    .map_err(Error::ResourceLimit)?;
            }
            resolved
        }) else {
            return Ok(None);
        };
        self.external_link_cache
            .lock()
            .insert(filename.to_string(), file.clone());
        Ok(Some(file))
    }
}

fn normalized_parent_dir(path: &Path) -> Option<PathBuf> {
    path.parent().map(|p| {
        if p.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            p.to_path_buf()
        }
    })
}

impl Hdf5File {
    pub(crate) fn from_parent_storage(
        storage: DynStorage,
        parent: &FileContext,
        external_file_resolver: Option<Arc<dyn ExternalFileResolver>>,
        external_link_resolver: Option<Arc<dyn ExternalLinkResolver>>,
    ) -> Result<Self> {
        let superblock = Superblock::parse_from_storage(storage.as_ref())?;
        let storage: DynStorage = match superblock.base_address {
            0 => storage,
            base => Arc::new(storage::OffsetStorage::new(storage, base)),
        };
        let driver_info = superblock.parse_driver_info(storage.as_ref())?;
        let chunk_cache = Arc::new(
            ChunkCache::with_config(parent.chunk_cache.config())
                .unwrap_or_else(|_| ChunkCache::new(0, parent.chunk_cache.capacity_slots())),
        );
        let shared_file_id = resolve_shared_file_id(
            &storage,
            parent.file_open_policy.strict_snapshot,
            &parent.filter_registry,
            &parent.security_limits,
        );
        Ok(Hdf5File {
            context: Arc::new(FileContext {
                storage,
                superblock,
                driver_info,
                shared_file_id,
                chunk_cache,
                var_chunk_caches: parking_lot::Mutex::new(HashMap::new()),
                header_cache: HeaderCache::new(
                    parent.header_cache.max_bytes(),
                    parent.header_cache.evict_on_close(),
                ),
                old_groups: Default::default(),
                global_heaps: Default::default(),
                dataset_path_cache: Arc::new(parking_lot::Mutex::new(HashMap::new())),
                dataset_object_cache: Default::default(),
                filter_registry: Arc::clone(&parent.filter_registry),
                external_file_resolver,
                external_link_resolver,
                external_file_cache: parking_lot::Mutex::new(HashMap::new()),
                external_link_cache: parking_lot::Mutex::new(HashMap::new()),
                max_chunk_bytes: parent.max_chunk_bytes,
                max_read_bytes: parent.max_read_bytes,
                max_object_header_bytes: parent.max_object_header_bytes,
                lazy_metadata: parent.lazy_metadata,
                cache_advice: parent.cache_advice,
                file_open_policy: parent.file_open_policy,
                file_space_info: None,
                base_dir: None,
                allow_vds_absolute_paths: parent.allow_vds_absolute_paths,
                security_limits: parent.security_limits,
                security_state: Arc::clone(&parent.security_state),
                swmr_source: None,
                sohm_table: OnceLock::new(),
                full_file_cache: OnceLock::new(),
            }),
        })
    }

    fn from_storage_impl(
        storage: DynStorage,
        options: OpenOptions,
        lazy_metadata: bool,
    ) -> Result<Self> {
        Self::from_storage_impl_with_state(
            storage,
            options,
            lazy_metadata,
            Arc::new(SecurityState::new()),
        )
    }

    pub(crate) fn from_storage_with_options_and_state(
        storage: DynStorage,
        options: OpenOptions,
        security_state: Arc<SecurityState>,
    ) -> Result<Self> {
        Self::from_storage_impl_with_state(storage, options, false, security_state)
    }

    fn from_storage_impl_with_state(
        storage: DynStorage,
        options: OpenOptions,
        lazy_metadata: bool,
        security_state: Arc<SecurityState>,
    ) -> Result<Self> {
        let file_open_policy = options.file_open_policy();
        let (mut superblock, mut probe) =
            Superblock::parse_from_storage_with_probe(storage.as_ref())?;
        let policy = options.consistency_policy;
        if policy != ConsistencyPolicy::Ignore {
            let mut reload_err: Option<Error> = None;
            let eval = io_guard::evaluate_consistency_policy(
                policy,
                superblock.version,
                superblock.consistency_flags,
                || match Superblock::parse_from_storage_with_probe(storage.as_ref()) {
                    Ok((reparsed, new_probe)) => {
                        let pair = (reparsed.version, reparsed.consistency_flags);
                        superblock = reparsed;
                        probe = new_probe;
                        Ok(pair)
                    }
                    Err(err) => {
                        reload_err = Some(err);
                        Err(GuardError::InvalidPolicy("superblock reload failed".into()))
                    }
                },
            );
            if let Err(guard_err) = eval {
                if let Some(original) = reload_err {
                    return Err(original);
                }
                return Err(guard_err.into());
            }
        }
        let mut storage: DynStorage = match superblock.base_address {
            0 => storage,
            base => Arc::new(storage::OffsetStorage::new(storage, base)),
        };
        let driver_info = superblock.parse_driver_info(storage.as_ref())?;
        let file_space_info = if let Some(ext_addr) = superblock.extension_address {
            Self::inspect_file_space_info(
                storage.as_ref(),
                &superblock,
                ext_addr,
                options.max_object_header_bytes,
                probe.as_deref(),
            )
        } else {
            None
        };
        if superblock.base_address == 0 && !storage.is_block_cached() {
            if let Some(page_size) = file_space_info
                .as_ref()
                .and_then(FileSpaceInfoMessage::effective_page_size)
            {
                let cap = page_size
                    .min(MAX_PAGE_PREFETCH_BYTES)
                    .min(u64::try_from(options.max_object_header_bytes).unwrap_or(u64::MAX));
                let prefetch_len = storage.len().min(cap);
                let prefix = if let Some(mut initial) = probe.take() {
                    let have = u64::try_from(initial.len()).unwrap_or(u64::MAX);
                    if have < prefetch_len {
                        if let Ok(rem_len) = usize::try_from(prefetch_len - have) {
                            if let Ok(tail) = storage.read_range(have, rem_len) {
                                initial.extend_from_slice(tail.as_ref());
                            }
                        }
                    }
                    Arc::<[u8]>::from(initial)
                } else {
                    let plen = usize::try_from(prefetch_len).unwrap_or(0);
                    storage
                        .read_range(0, plen)
                        .map(|b| Arc::<[u8]>::from(b.as_ref()))
                        .unwrap_or_else(|_| Arc::from([]))
                };
                let bs = usize::try_from(page_size.clamp(1, MAX_PAGE_PREFETCH_BYTES))
                    .unwrap_or(DEFAULT_BLOCK_CACHE_BLOCK_SIZE);
                storage = Arc::new(BlockCacheStorage::with_prefetched_prefix(
                    storage,
                    bs,
                    DEFAULT_BLOCK_CACHE_MAX_BLOCKS,
                    prefix,
                ));
            }
        }
        let cache = Arc::new(ChunkCache::with_config(ChunkCacheConfig {
            max_bytes: options.chunk_cache_bytes,
            max_slots: options.chunk_cache_slots,
            preemption: options.chunk_cache_preemption,
            ..ChunkCacheConfig::default()
        })?);
        let header_cache =
            HeaderCache::new(options.max_metadata_cache_bytes, options.evict_on_close);
        let mut registry = options.filter_registry.unwrap_or_default();
        if options.legacy_fletcher32_fallback {
            registry = registry.with_legacy_fletcher32_fallback(true);
        }
        let external_file_resolver = options.external_file_resolver;
        let external_link_resolver = options.external_link_resolver;

        let shared_file_id = resolve_shared_file_id(
            &storage,
            file_open_policy.strict_snapshot,
            &registry,
            &options.security_limits,
        );

        Ok(Hdf5File {
            context: Arc::new(FileContext {
                storage,
                superblock,
                driver_info,
                shared_file_id,
                chunk_cache: cache,
                var_chunk_caches: parking_lot::Mutex::new(HashMap::new()),
                header_cache,
                old_groups: Default::default(),
                global_heaps: Default::default(),
                dataset_path_cache: Arc::new(parking_lot::Mutex::new(HashMap::new())),
                dataset_object_cache: Default::default(),
                filter_registry: Arc::new(registry),
                external_file_resolver,
                external_link_resolver,
                external_file_cache: parking_lot::Mutex::new(HashMap::new()),
                external_link_cache: parking_lot::Mutex::new(HashMap::new()),
                max_chunk_bytes: options.max_chunk_bytes.min(HDF5_MAX_CHUNK_BYTES).min(
                    usize::try_from(options.security_limits.effective_max_chunk_bytes())
                        .unwrap_or(usize::MAX),
                ),
                max_read_bytes: options.max_read_bytes,
                max_object_header_bytes: options.max_object_header_bytes,
                lazy_metadata,
                cache_advice: options.cache_advice,
                file_open_policy,
                file_space_info,
                base_dir: None,
                allow_vds_absolute_paths: options.allow_vds_absolute_paths,
                security_limits: options.security_limits,
                security_state,
                swmr_source: None,
                sohm_table: OnceLock::new(),
                full_file_cache: OnceLock::new(),
            }),
        })
    }

    fn inspect_file_space_info(
        storage: &dyn Storage,
        superblock: &Superblock,
        ext_addr: u64,
        max_header_bytes: usize,
        probe: Option<&[u8]>,
    ) -> Option<FileSpaceInfoMessage> {
        let ext_header = if superblock.base_address == 0 {
            if let Some(buf) = probe {
                let off = usize::try_from(ext_addr).ok()?;
                if off < buf.len() {
                    ObjectHeader::parse_at_storage_with_limit(
                        &BytesStorage::new(buf.to_vec()),
                        ext_addr,
                        superblock.offset_size,
                        superblock.length_size,
                        max_header_bytes,
                    )
                    .ok()
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let ext = ext_header.or_else(|| {
            ObjectHeader::parse_at_storage_with_limit(
                storage,
                ext_addr,
                superblock.offset_size,
                superblock.length_size,
                max_header_bytes,
            )
            .ok()
        })?;
        ext.messages.into_iter().find_map(|m| match m {
            HdfMessage::FileSpaceInfo(info) => Some(info),
            _ => None,
        })
    }

    pub(crate) fn set_base_dir(&mut self, dir: PathBuf) {
        if let Some(ctx) = Arc::get_mut(&mut self.context) {
            ctx.base_dir = Some(dir);
        }
    }

    /// Open an HDF5 file in lockless Single-Writer/Multiple-Reader (SWMR) mode
    /// using default [`OpenOptions`].
    pub fn open_swmr(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_swmr_with_options(path, OpenOptions::default())
    }

    /// Open an HDF5 file in lockless SWMR mode with custom [`OpenOptions`].
    ///
    /// Bypasses in-process exclusive writer leases and uses positional file
    /// reads (never mmap or full-file snapshots) with bounded retries on
    /// transient checksum/EOF races while an active writer commits. Call
    /// [`Hdf5File::refresh`] to observe newly committed extents.
    pub fn open_swmr_with_options(
        path: impl AsRef<Path>,
        mut options: OpenOptions,
    ) -> Result<Self> {
        options.consistency_policy = ConsistencyPolicy::Ignore;
        options.file_locking = Some(FileLockingMode::None);
        let preserved_registry = options.filter_registry.take().map(Arc::new);
        let preserved_ext_files = options.external_file_resolver.take();
        let preserved_ext_links = options.external_link_resolver.take();
        let path_buf = path.as_ref().to_path_buf();
        let source = Arc::new(SwmrSource::from_options(path_buf.clone(), &options));
        let mut h5 = Self::open_swmr_attempt(
            &source,
            preserved_registry,
            preserved_ext_files,
            preserved_ext_links,
        )?;
        if let Some(ctx) = Arc::get_mut(&mut h5.context) {
            ctx.swmr_source = Some(source);
            ctx.base_dir = normalized_parent_dir(&path_buf);
        }
        Ok(h5)
    }

    fn open_swmr_attempt(
        source: &SwmrSource,
        preserved_registry: Option<Arc<FilterRegistry>>,
        preserved_ext_files: Option<Arc<dyn ExternalFileResolver>>,
        preserved_ext_links: Option<Arc<dyn ExternalLinkResolver>>,
    ) -> Result<Self> {
        const MAX_SWMR_RETRIES: usize = 16;
        let mut attempt = 0usize;
        loop {
            let storage = open_swmr_storage(&source.path)?;
            let state = Arc::new(SecurityState::new());
            let opts = source.to_open_options();
            match Self::from_storage_impl_with_state(storage, opts, false, state) {
                Ok(mut h5) => {
                    if let Some(ctx) = Arc::get_mut(&mut h5.context) {
                        if let Some(reg) = preserved_registry {
                            ctx.filter_registry = reg;
                        }
                        if preserved_ext_files.is_some() {
                            ctx.external_file_resolver = preserved_ext_files;
                        }
                        if preserved_ext_links.is_some() {
                            ctx.external_link_resolver = preserved_ext_links;
                        }
                    }
                    return Ok(h5);
                }
                Err(
                    Error::ChecksumMismatch { .. }
                    | Error::UnexpectedEof { .. }
                    | Error::OffsetOutOfBounds(_),
                ) if attempt < MAX_SWMR_RETRIES => {
                    attempt = attempt.saturating_add(1);
                    let shift = u32::try_from(attempt.min(6)).unwrap_or(6);
                    let micros = 50u64.saturating_mul(1u64.checked_shl(shift).unwrap_or(64));
                    std::thread::sleep(std::time::Duration::from_micros(micros.min(5_000)));
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// Returns `true` if this handle was opened via [`Hdf5File::open_swmr`] or
    /// [`Hdf5File::open_swmr_with_options`].
    pub fn is_swmr(&self) -> bool {
        self.context.swmr_source.is_some()
    }

    /// Re-read the superblock and drop cached metadata/chunks so newly committed
    /// extents from a concurrent SWMR writer become visible.
    pub fn refresh(&mut self) -> Result<()> {
        let Some(source) = self.context.swmr_source.clone() else {
            return Err(Error::InvalidData(
                "Hdf5File::refresh requires a handle opened via open_swmr".into(),
            ));
        };
        let mut next = Self::open_swmr_attempt(
            &source,
            Some(Arc::clone(&self.context.filter_registry)),
            self.context.external_file_resolver.clone(),
            self.context.external_link_resolver.clone(),
        )?;
        if let Some(ctx) = Arc::get_mut(&mut next.context) {
            ctx.base_dir = normalized_parent_dir(&source.path);
            ctx.swmr_source = Some(source);
        }
        self.context = next.context;
        Ok(())
    }

    /// Open an HDF5 file with default options.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, OpenOptions::default())
    }

    /// Open an HDF5 file with deferred per-dataset attribute and fill-value parsing.
    pub fn open_lazy(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_storage_mode_lazy(path, StorageMode::default(), OpenOptions::default())
    }

    /// Open an HDF5 file with custom options.
    pub fn open_with_options(path: impl AsRef<Path>, options: OpenOptions) -> Result<Self> {
        Self::open_with_storage_mode(path, StorageMode::default(), options)
    }

    /// Open an HDF5 file using `options` clamped by a [`netcdf_planner::PlannedSession`].
    #[cfg(feature = "planner")]
    pub fn open_with_session(
        path: impl AsRef<Path>,
        storage_mode: StorageMode,
        mut options: OpenOptions,
        session: &netcdf_planner::PlannedSession,
    ) -> Result<Self> {
        let limits = session.open_limits(
            u64::try_from(options.max_read_bytes).unwrap_or(u64::MAX),
            u64::try_from(options.max_chunk_bytes).unwrap_or(u64::MAX),
            u64::try_from(options.max_object_header_bytes).unwrap_or(u64::MAX),
        );
        options.max_read_bytes = options
            .max_read_bytes
            .min(usize::try_from(limits.max_read_bytes).unwrap_or(usize::MAX));
        options.max_chunk_bytes = options
            .max_chunk_bytes
            .min(usize::try_from(limits.max_chunk_bytes).unwrap_or(usize::MAX));
        options.max_object_header_bytes = options
            .max_object_header_bytes
            .min(usize::try_from(limits.max_object_header_bytes).unwrap_or(usize::MAX));
        options.chunk_cache_bytes = options.chunk_cache_bytes.min(options.max_chunk_bytes);
        Self::open_with_storage_mode(path, storage_mode, options)
    }

    /// Open an HDF5 file using an explicit storage backend mode and options.
    pub fn open_with_storage_mode(
        path: impl AsRef<Path>,
        storage_mode: StorageMode,
        options: OpenOptions,
    ) -> Result<Self> {
        let policy = options.file_open_policy();
        let storage = open_storage_for_mode(path.as_ref(), storage_mode, policy)?;
        let mut file = Self::from_storage_impl(storage, options, false)?;
        if let Some(parent) = normalized_parent_dir(path.as_ref()) {
            file.set_base_dir(parent);
        }
        Ok(file)
    }

    /// Open an HDF5 file by adopting an already-opened [`File`] without reopening.
    pub fn open_from_file(
        file: File,
        path: Option<&Path>,
        storage_mode: StorageMode,
        options: OpenOptions,
    ) -> Result<Self> {
        let policy = options.file_open_policy();
        let storage = open_storage_from_file(file, path, storage_mode, policy)?;
        let mut h5 = Self::from_storage_impl(storage, options, false)?;
        if let Some(parent) = path.and_then(normalized_parent_dir) {
            h5.set_base_dir(parent);
        }
        Ok(h5)
    }

    /// Open an HDF5 file with an explicit storage mode and deferred attribute parsing.
    pub fn open_with_storage_mode_lazy(
        path: impl AsRef<Path>,
        storage_mode: StorageMode,
        options: OpenOptions,
    ) -> Result<Self> {
        let policy = options.file_open_policy();
        let storage = open_storage_for_mode(path.as_ref(), storage_mode, policy)?;
        let mut file = Self::from_storage_impl(storage, options, true)?;
        if let Some(parent) = normalized_parent_dir(path.as_ref()) {
            file.set_base_dir(parent);
        }
        Ok(file)
    }

    /// Open an HDF5 file from an in-memory byte slice.
    ///
    /// The data is copied into an owned buffer.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Self::from_bytes_with_options(data, OpenOptions::default())
    }

    /// Open an HDF5 file from an in-memory byte slice with custom options.
    ///
    /// The data is copied into an owned buffer.
    pub fn from_bytes_with_options(data: &[u8], options: OpenOptions) -> Result<Self> {
        Self::from_vec_with_options(data.to_vec(), options)
    }

    /// Open an HDF5 file from an owned byte vector without copying.
    pub fn from_vec(data: Vec<u8>) -> Result<Self> {
        Self::from_vec_with_options(data, OpenOptions::default())
    }

    /// Open an HDF5 file from shared bytes without copying them. The caller can keep its own
    /// handle, to open the same bytes again or read them otherwise.
    pub fn from_shared_bytes(data: Arc<[u8]>) -> Result<Self> {
        Self::from_shared_bytes_with_options(data, OpenOptions::default())
    }

    /// [`Self::from_shared_bytes`] with custom options.
    pub fn from_shared_bytes_with_options(data: Arc<[u8]>, options: OpenOptions) -> Result<Self> {
        Self::from_storage_with_options(Arc::new(BytesStorage::from_shared(data)), options)
    }

    /// Open an HDF5 file from the bytes of any owner (a `Box<[u8]>`, a `bytes::Bytes`, ...)
    /// without copying them.
    pub fn from_owner<T>(owner: T, options: OpenOptions) -> Result<Self>
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        Self::from_storage_with_options(Arc::new(BytesStorage::from_owner(owner)), options)
    }

    /// Open an HDF5 file from an owned byte vector with custom options.
    pub fn from_vec_with_options(data: Vec<u8>, options: OpenOptions) -> Result<Self> {
        Self::from_storage_with_options(Arc::new(BytesStorage::new(data)), options)
    }

    /// Open an HDF5 file from an existing memory map with custom options.
    ///
    /// This avoids remapping when the caller already owns a read-only mapping.
    pub fn from_mmap_with_options(mmap: Mmap, options: OpenOptions) -> Result<Self> {
        Self::from_storage_with_options(Arc::new(MmapStorage::new(mmap)), options)
    }

    /// Open an HDF5 file from a custom random-access storage backend.
    pub fn from_storage(storage: DynStorage) -> Result<Self> {
        Self::from_storage_with_options(storage, OpenOptions::default())
    }

    /// Open an HDF5 file from a custom random-access storage backend with options.
    pub fn from_storage_with_options(storage: DynStorage, options: OpenOptions) -> Result<Self> {
        Self::from_storage_impl(storage, options, false)
    }

    /// Open an HDF5 file from a custom storage backend with deferred attribute parsing.
    pub fn from_storage_lazy(storage: DynStorage, options: OpenOptions) -> Result<Self> {
        Self::from_storage_impl(storage, options, true)
    }

    /// Asynchronously open an HDF5 file over an [`AsyncStorage`] backend without
    /// blocking the caller's executor thread during metadata fetching.
    pub fn open_async(
        storage: DynAsyncStorage,
        options: OpenOptions,
    ) -> BoxFuture<'static, Result<Self>> {
        Box::pin(async move {
            spawn_async(move || {
                let sync_storage: DynStorage = Arc::new(AsyncToSyncStorage::new(storage));
                Self::from_storage_with_options(sync_storage, options)
            })
            .await
        })
    }

    /// Whether per-dataset attributes and `_FillValue` fallback are parsed on demand.
    pub fn is_lazy_metadata(&self) -> bool {
        self.context.lazy_metadata
    }

    /// Get the parsed superblock.
    pub fn superblock(&self) -> &Superblock {
        &self.context.superblock
    }

    /// Get the parsed Superblock v0/v1 Driver Information Block, if present.
    pub fn driver_info(&self) -> Option<&DriverInfoBlock> {
        self.context.driver_info.as_ref()
    }

    /// Get the parsed `MSG_FILE_SPACE_INFO` superblock extension message, if present.
    pub fn file_space_info(&self) -> Option<&FileSpaceInfoMessage> {
        self.context.file_space_info.as_ref()
    }

    /// Return the file-declared page size when the file uses `H5F_FSPACE_STRATEGY_PAGE`.
    pub fn file_space_page_size(&self) -> Option<u64> {
        self.context
            .file_space_info
            .as_ref()
            .and_then(FileSpaceInfoMessage::effective_page_size)
    }

    /// Structured consistency status decoded from superblock `consistency_flags`.
    pub fn consistency_status(&self) -> superblock::ConsistencyStatus {
        self.context.superblock.consistency_status()
    }

    /// Configured per-read byte ceiling enforced before decoding buffers are allocated.
    pub fn max_read_bytes(&self) -> usize {
        self.context.max_read_bytes
    }

    /// Configured unified security limits governing traversal and allocations.
    pub fn security_limits(&self) -> &SecurityLimits {
        &self.context.security_limits
    }

    /// Reserve `bytes` against this handle tree's cumulative `max_total_alloc_bytes` ceiling.
    pub fn try_reserve_alloc(&self, bytes: usize) -> Result<()> {
        self.context
            .security_state
            .try_reserve_alloc(bytes, &self.context.security_limits)
            .map_err(Error::ResourceLimit)
    }

    /// Access the underlying random-access storage backend.
    pub fn storage(&self) -> &dyn Storage {
        self.context.storage.as_ref()
    }

    /// Classified filesystem kind backing this file, if opened from disk.
    pub fn filesystem_kind(&self) -> FilesystemKind {
        self.context.storage.filesystem_kind()
    }

    /// Classified physical or archival storage medium backing this file.
    pub fn storage_medium(&self) -> StorageMedium {
        self.context.storage.storage_medium()
    }

    /// Cached OS hint indicating whether the backing block device is rotational.
    pub fn is_rotational_device(&self) -> Option<bool> {
        self.context.storage.is_rotational_device()
    }

    /// Resolved storage backend label (`"file"`, `"mmap"`, `"block_cache"`, `"bytes"`, ...).
    pub fn storage_kind(&self) -> &'static str {
        self.context.storage.storage_kind()
    }

    /// Active advisory file-locking mode for this file handle.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.context.storage.file_locking_mode()
    }

    /// Return current chunk-cache statistics for this file.
    pub fn chunk_cache_stats(&self) -> ChunkCacheStats {
        self.context.chunk_cache.stats()
    }

    /// Return the active file-level chunk-cache configuration.
    pub fn chunk_cache_config(&self) -> ChunkCacheConfig {
        self.context.chunk_cache.config()
    }

    /// Return `(max_bytes, max_slots, preemption)` for the file-level chunk cache
    /// (`nc_get_chunk_cache` parity).
    pub fn get_chunk_cache(&self) -> (usize, usize, f64) {
        let cfg = self.context.chunk_cache.config();
        (cfg.max_bytes, cfg.max_slots, cfg.preemption)
    }

    /// Reconfigure the file-level chunk cache (`nc_set_chunk_cache` equivalent).
    pub fn set_chunk_cache(
        &self,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        self.context
            .chunk_cache
            .reconfigure(max_bytes, max_slots, preemption)
    }

    /// Install or reconfigure a persistent per-dataset chunk cache
    /// (`nc_set_var_chunk_cache` parity). Subsequent opens via `self.dataset(path)`
    /// reuse this cache instead of the file-level default.
    pub fn set_var_chunk_cache(
        &self,
        path: &str,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        let ds = self.dataset(path)?;
        let mut caches = self.context.var_chunk_caches.lock();
        if let Some(existing) = caches.get(&ds.data_address) {
            return existing.reconfigure(max_bytes, max_slots, preemption);
        }
        let cache = Arc::new(ChunkCache::with_config(ChunkCacheConfig {
            max_bytes,
            max_slots,
            preemption,
            ..ChunkCacheConfig::default()
        })?);
        caches.insert(ds.data_address, cache);
        Ok(())
    }

    /// Return the active chunk-cache configuration for `path` (`nc_get_var_chunk_cache` parity).
    pub fn get_var_chunk_cache(&self, path: &str) -> Result<ChunkCacheConfig> {
        Ok(self.dataset(path)?.chunk_cache_config())
    }

    /// Return chunk-cache statistics for `path`.
    pub fn var_chunk_cache_stats(&self, path: &str) -> Result<ChunkCacheStats> {
        Ok(self.dataset(path)?.chunk_cache_stats())
    }

    /// Auto-size and install a persistent per-dataset chunk cache tuned for reading
    /// along `fastest_axis` within `budget_bytes`.
    pub fn auto_size_var_chunk_cache(
        &self,
        path: &str,
        fastest_axis: usize,
        budget_bytes: usize,
        policy: ChunkCacheAutoPolicy,
    ) -> Result<ChunkCacheConfig> {
        let mut ds = self.dataset(path)?;
        let cfg = ds.auto_size_chunk_cache(fastest_axis, budget_bytes, policy)?;
        self.context
            .var_chunk_caches
            .lock()
            .insert(ds.data_address, Arc::clone(&ds.chunk_cache));
        Ok(cfg)
    }

    /// Return statistics for the parsed object-header LRU cache.
    pub fn header_cache_stats(&self) -> HeaderCacheStats {
        self.context.header_cache.stats()
    }

    /// Read batched raw on-disk chunk metadata and optional compressed payload
    /// bytes for dataset `path` without decoding filters or populating the
    /// decoded chunk cache.
    pub fn read_raw_chunks(
        &self,
        path: &str,
        chunk_coords: Option<&[Vec<u64>]>,
        include_bytes: bool,
    ) -> Result<RawChunkBatch> {
        self.dataset(path)?
            .read_raw_chunks(chunk_coords, include_bytes)
    }

    /// Read multiple `(offset, dst)` ranges from the underlying storage backend,
    /// using batched `preadv` when supported.
    pub fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        self.context.storage.read_ranges_into(ops)
    }

    /// Total byte length of the storage relative to the superblock base address.
    pub fn storage_len(&self) -> u64 {
        self.context.storage.len()
    }

    /// Extract a metadata-only [`ChunkManifest`] for the dataset at `path`
    /// without reading chunk payloads.
    pub fn chunk_manifest(&self, path: &str) -> Result<ChunkManifest> {
        self.dataset(path)?.chunk_manifest()
    }

    /// Extract metadata-only [`ChunkManifest`] entries for every dataset in
    /// the file, sorted by full HDF5 path, without reading chunk payloads.
    pub fn chunk_manifests(&self) -> Result<Vec<(String, ChunkManifest)>> {
        let root = self.root_group()?;
        let mut manifests = Vec::new();
        let mut stack = vec![(String::new(), root)];
        while let Some((prefix, group)) = stack.pop() {
            for dataset in group.datasets()? {
                let full_path = if prefix.is_empty() {
                    format!("/{}", dataset.name())
                } else {
                    format!("{prefix}/{}", dataset.name())
                };
                manifests.push((full_path, dataset.chunk_manifest()?));
            }
            for child in group.groups()? {
                let child_path = if prefix.is_empty() {
                    format!("/{}", child.name())
                } else {
                    format!("{prefix}/{}", child.name())
                };
                stack.push((child_path, child));
            }
        }
        manifests.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(manifests)
    }

    /// Look up or parse an object header at the given address.
    ///
    /// Uses the internal cache to avoid re-parsing the same header.
    pub fn get_or_parse_header(&self, addr: u64) -> Result<Arc<ObjectHeader>> {
        self.context.get_or_parse_header(addr)
    }

    /// Resolve a shared object-header message stored in the file's SOHM table.
    pub fn resolve_sohm_message(
        &self,
        heap_id: &[u8],
        message_type: u16,
    ) -> Result<Option<HdfMessage>> {
        Ok(self
            .context
            .resolve_sohm_message(heap_id, message_type)?
            .map(|(msg, _)| msg))
    }

    /// Resolve raw payload bytes of a shared object-header message stored in
    /// the file's SOHM table (for attributes whose embedded datatype or
    /// dataspace is itself shared).
    pub fn resolve_sohm_payload(
        &self,
        heap_id: &[u8],
        message_type: u16,
    ) -> Result<Option<Vec<u8>>> {
        self.context.resolve_sohm_payload(heap_id, message_type)
    }

    /// Get the root group of the file.
    pub fn root_group(&self) -> Result<Group> {
        let addr = self.context.superblock.root_object_header_address()?;

        Ok(Group::new(
            self.context.clone(),
            addr,
            "/".to_string(),
            addr, // root_address = self
            0,
        ))
    }

    /// Convenience: get a dataset at a path like "/group1/dataset".
    pub fn dataset(&self, path: &str) -> Result<Dataset> {
        let parts: Vec<&str> = path
            .trim_start_matches('/')
            .split('/')
            .filter(|s| !s.is_empty())
            .collect();
        let normalized_path = format!("/{}", parts.join("/"));

        if parts.is_empty() {
            return Err(Error::DatasetNotFound(path.to_string()).with_context(path));
        }

        if let Some(template) = self
            .context
            .dataset_path_cache
            .lock()
            .get(&normalized_path)
            .cloned()
        {
            return Ok(Dataset::from_template(self.context.clone(), template));
        }

        let mut group = self.root_group()?;
        for &part in &parts[..parts.len() - 1] {
            group = group.group(part).map_err(|e| e.with_context(path))?;
        }

        let dataset = group
            .dataset(parts[parts.len() - 1])
            .map_err(|e| e.with_context(path))?;
        if Arc::ptr_eq(&dataset.context, &self.context) {
            self.context
                .dataset_path_cache
                .lock()
                .insert(normalized_path, dataset.template());
        }
        Ok(dataset)
    }

    /// Convenience: get a group at a path like "/group1/subgroup".
    pub fn group(&self, path: &str) -> Result<Group> {
        let parts: Vec<&str> = path
            .trim_start_matches('/')
            .split('/')
            .filter(|s| !s.is_empty())
            .collect();

        let mut group = self.root_group()?;
        for &part in &parts {
            group = group.group(part)?;
        }

        Ok(group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn testdata(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/hdf5")
            .join(name)
    }

    #[test]
    fn old_group_cache_is_filled_once_and_does_not_keep_the_file() {
        let path = testdata("old_format_large_group.h5");
        if !path.exists() {
            eprintln!("SKIPPED: fixture old_format_large_group.h5 not found");
            return;
        }
        let file = Hdf5File::open(path).unwrap();
        let weak = Arc::downgrade(&file.context);
        let g = file.root_group().unwrap();
        let names = g.member_names().unwrap();
        let objects = g.members().unwrap();
        let group_names: Vec<String> = objects.0.iter().map(|g| g.name().to_string()).collect();
        let dataset_names: Vec<String> = objects.1.iter().map(|d| d.name().to_string()).collect();
        assert_eq!(names, (group_names, dataset_names));
        assert_eq!(file.context.old_groups.lock().len(), 1);
        assert_eq!(g.member_names().unwrap(), names);
        assert_eq!(file.context.old_groups.lock().len(), 1);
        drop(objects);
        drop(g);
        drop(file);
        assert!(
            weak.upgrade().is_none(),
            "the group cache must not keep the file context alive"
        );
    }

    #[test]
    fn old_group_cache_does_not_hold_its_lock_during_storage_reads() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct LockProbeStorage {
            inner: crate::storage::BytesStorage,
            context: parking_lot::Mutex<Option<std::sync::Weak<FileContext>>>,
            checked_reads: AtomicUsize,
            locked_reads: AtomicUsize,
        }

        impl crate::storage::Storage for LockProbeStorage {
            fn len(&self) -> u64 {
                self.inner.len()
            }

            fn read_range(&self, offset: u64, len: usize) -> crate::error::Result<StorageBuffer> {
                if let Some(context) = self.context.lock().as_ref().and_then(|weak| weak.upgrade())
                {
                    self.checked_reads.fetch_add(1, Ordering::Relaxed);
                    if context.old_groups.try_lock().is_none() {
                        self.locked_reads.fetch_add(1, Ordering::Relaxed);
                    }
                }
                self.inner.read_range(offset, len)
            }
        }

        let path = testdata("old_format_large_group.h5");
        if !path.exists() {
            eprintln!("SKIPPED: fixture old_format_large_group.h5 not found");
            return;
        }
        let storage = Arc::new(LockProbeStorage {
            inner: crate::storage::BytesStorage::new(std::fs::read(path).unwrap()),
            context: parking_lot::Mutex::new(None),
            checked_reads: AtomicUsize::new(0),
            locked_reads: AtomicUsize::new(0),
        });
        let file = Hdf5File::from_storage(storage.clone()).unwrap();
        *storage.context.lock() = Some(Arc::downgrade(&file.context));

        file.root_group().unwrap().member_names().unwrap();
        assert!(storage.checked_reads.load(Ordering::Relaxed) > 0);
        assert_eq!(storage.locked_reads.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn empty_group_does_not_read_unused_heap_segment() {
        let path = testdata("old_format_empty_heap_past_eof.h5");
        if !path.exists() {
            eprintln!("SKIPPED: fixture old_format_empty_heap_past_eof.h5 not found");
            return;
        }
        let file = Hdf5File::open(path).unwrap();
        assert!(file.root_group().unwrap().members().unwrap().0.is_empty());
        assert_eq!(
            file.root_group().unwrap().member_names().unwrap(),
            (vec![], vec![])
        );
    }
    #[test]
    fn open_options_builder_sets_every_field() {
        let retry = IoRetryPolicy {
            max_retries: 3,
            ..IoRetryPolicy::default()
        };
        let opts = OpenOptions::default()
            .with_chunk_cache_bytes(1024)
            .with_chunk_cache_slots(7)
            .with_filter_registry(FilterRegistry::new())
            .with_max_chunk_bytes(4096)
            .with_max_read_bytes(8192)
            .with_max_object_header_bytes(16384)
            .with_file_locking(FileLockingMode::BestEffort)
            .with_consistency_policy(ConsistencyPolicy::Error)
            .with_retry_policy(retry)
            .with_strict_snapshot(true)
            .with_legacy_fletcher32_fallback(true);
        assert_eq!(opts.chunk_cache_bytes, 1024);
        assert_eq!(opts.chunk_cache_slots, 7);
        assert!(opts.filter_registry.is_some());
        assert!(opts.external_file_resolver.is_none());
        assert!(opts.external_link_resolver.is_none());
        assert_eq!(opts.max_chunk_bytes, 4096);
        assert_eq!(opts.max_read_bytes, 8192);
        assert_eq!(opts.max_object_header_bytes, 16384);
        assert_eq!(opts.file_locking, Some(FileLockingMode::BestEffort));
        assert_eq!(opts.consistency_policy, ConsistencyPolicy::Error);
        assert_eq!(opts.retry_policy, retry);
        assert!(opts.strict_snapshot);
        assert!(opts.legacy_fletcher32_fallback);
    }

    #[test]
    fn normalized_parent_dir_maps_bare_filename_to_dot() {
        assert_eq!(
            normalized_parent_dir(Path::new("foo.nc")),
            Some(PathBuf::from("."))
        );
        assert_eq!(
            normalized_parent_dir(Path::new("dir/foo.nc")),
            Some(PathBuf::from("dir"))
        );
        assert_eq!(normalized_parent_dir(Path::new("/")), None);
    }

    #[test]
    fn open_options_default() {
        let opts = OpenOptions::default();
        assert_eq!(opts.chunk_cache_bytes, 64 * 1024 * 1024);
        assert_eq!(opts.chunk_cache_slots, 521);
        assert!(opts.external_file_resolver.is_none());
    }

    #[test]
    fn invalid_file() {
        let data = b"this is not an HDF5 file";
        let result = Hdf5File::from_bytes(data);
        assert!(result.is_err());
    }

    #[test]
    fn btree_v2_chunked_fixture_uses_btree_v2_index() {
        use crate::messages::layout::{ChunkIndexing, DataLayout};

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("testdata/hdf5/btree_v2_chunked.h5");
        if !path.exists() {
            eprintln!("SKIPPED: fixture btree_v2_chunked.h5 not found");
            return;
        }

        let file = Hdf5File::open(path).unwrap();
        let dataset = file.dataset("/data").unwrap();
        assert!(matches!(
            dataset.layout,
            DataLayout::Chunked {
                chunk_indexing: Some(ChunkIndexing::BTreeV2),
                ..
            }
        ));
    }

    #[test]
    fn filesystem_external_file_resolver_reads_relative_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw.bin");
        std::fs::write(&path, b"abcdef").unwrap();

        let resolver = FilesystemExternalFileResolver::new(dir.path());
        let storage = resolver
            .resolve_external_file("raw.bin")
            .unwrap()
            .expect("raw file should resolve");
        let bytes = storage.read_range(2, 3).unwrap();
        assert_eq!(bytes.as_ref(), b"cde");
    }

    #[test]
    fn filesystem_external_file_resolver_rejects_absolute_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw.bin");
        std::fs::write(&path, b"abcdef").unwrap();

        let resolver = FilesystemExternalFileResolver::new(dir.path());
        let err = match resolver.resolve_external_file(path.to_str().unwrap()) {
            Ok(_) => panic!("absolute external file path should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("must be relative"));
    }

    #[test]
    fn filesystem_external_file_resolver_rejects_parent_component() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = FilesystemExternalFileResolver::new(dir.path());

        let err = match resolver.resolve_external_file("../raw.bin") {
            Ok(_) => panic!("parent external file path should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("resolver base directory"));
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_external_file_resolver_rejects_symlink_escape() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_path = outside.path().join("raw.bin");
        std::fs::write(&outside_path, b"abcdef").unwrap();
        symlink(&outside_path, dir.path().join("raw.bin")).unwrap();

        let resolver = FilesystemExternalFileResolver::new(dir.path());
        let err = match resolver.resolve_external_file("raw.bin") {
            Ok(_) => panic!("symlink escape should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("escapes"));
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_external_file_resolver_rejects_symlink_inside_base() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("raw.bin"), b"abcdef").unwrap();
        symlink("raw.bin", dir.path().join("link.bin")).unwrap();

        let resolver = FilesystemExternalFileResolver::new(dir.path());
        let err = match resolver.resolve_external_file("link.bin") {
            Ok(_) => panic!("symlinks should be rejected even when they point inside the base"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("symlink"));
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_external_file_resolver_rejects_symlink_directory_component() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real_dir = dir.path().join("real");
        std::fs::create_dir(&real_dir).unwrap();
        std::fs::write(real_dir.join("raw.bin"), b"abcdef").unwrap();
        symlink("real", dir.path().join("linkdir")).unwrap();

        let resolver = FilesystemExternalFileResolver::new(dir.path());
        let err = match resolver.resolve_external_file("linkdir/raw.bin") {
            Ok(_) => panic!("symlinked directory components should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("symlink"));
    }

    #[test]
    fn filesystem_external_link_resolver_rejects_absolute_path() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("linked.h5");
        std::fs::write(&path, b"not really hdf5").unwrap();

        let resolver = FilesystemExternalLinkResolver::new(dir.path());
        let err = match resolver.resolve_external_link(path.to_str().unwrap()) {
            Ok(_) => panic!("absolute external link path should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("must be relative"));
    }

    #[test]
    fn filesystem_external_link_resolver_rejects_parent_component() {
        let dir = tempfile::tempdir().unwrap();
        let resolver = FilesystemExternalLinkResolver::new(dir.path());

        let err = match resolver.resolve_external_link("../linked.h5") {
            Ok(_) => panic!("parent external link path should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("resolver base directory"));
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_external_link_resolver_rejects_symlink_escape() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_path = outside.path().join("linked.h5");
        std::fs::write(&outside_path, b"not really hdf5").unwrap();
        symlink(&outside_path, dir.path().join("linked.h5")).unwrap();

        let resolver = FilesystemExternalLinkResolver::new(dir.path());
        let err = match resolver.resolve_external_link("linked.h5") {
            Ok(_) => panic!("symlink escape should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("escapes"));
    }

    #[test]
    fn user_block_detection_finds_offset_past_prefix() {
        let mut bytes = vec![0u8; 1024 + 8];
        bytes[1024..1032].copy_from_slice(&superblock::HDF5_MAGIC);
        let storage = BytesStorage::new(bytes.clone());
        assert_eq!(detect_hdf5_user_block_offset(&storage).unwrap(), 1024);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prefixed.h5");
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(detect_hdf5_magic_offset(&path).unwrap(), 1024);
    }

    #[test]
    fn storage_modes_open_and_lazy_metadata_matches_eager() {
        let path = testdata("dense_groups.h5");
        if !path.exists() {
            eprintln!("SKIPPED: fixture dense_groups.h5 not found");
            return;
        }
        for mode in [
            StorageMode::Auto,
            StorageMode::File,
            StorageMode::Mmap,
            StorageMode::BlockCache,
        ] {
            let file =
                Hdf5File::open_with_storage_mode(&path, mode, OpenOptions::default()).unwrap();
            let root = file.root_group().unwrap();
            assert!(!root.child_names().unwrap().is_empty());
        }

        let eager = Hdf5File::open(&path).unwrap();
        let lazy = Hdf5File::open_lazy(&path).unwrap();
        assert!(!eager.is_lazy_metadata());
        assert!(lazy.is_lazy_metadata());
        let (_, ds_names) = eager.root_group().unwrap().member_names().unwrap();
        for name in ds_names {
            let e = eager.root_group().unwrap().dataset(&name).unwrap();
            let l = lazy.root_group().unwrap().dataset(&name).unwrap();
            assert_eq!(e.shape(), l.shape());
            assert_eq!(e.chunk_shape(), l.chunk_shape());
            assert_eq!(e.fill_value(), l.fill_value());
            let ea = e.try_attributes().unwrap();
            let la = l.try_attributes().unwrap();
            assert_eq!(ea.len(), la.len());
            for (a, b) in ea.iter().zip(la.iter()) {
                assert_eq!(a.name, b.name);
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.raw_data, b.raw_data);
            }
        }
    }

    #[test]
    fn file_context_read_range_enforces_max_read_bytes() {
        let mut ctx = FileContext::new_for_test(Arc::new(BytesStorage::new(vec![0u8; 32])), 8);
        Arc::get_mut(&mut ctx).unwrap().max_read_bytes = 8;
        assert_eq!(ctx.read_range(0, 8).unwrap().len(), 8);
        assert!(matches!(ctx.read_range(0, 9), Err(Error::ResourceLimit(_))));
    }

    #[test]
    fn swmr_storage_rejects_oob_read_range_without_allocating() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), b"0123456789abcdef").unwrap();
        let storage = open_swmr_storage(tmp.path()).unwrap();
        assert!(matches!(
            storage.read_range(0, usize::MAX),
            Err(Error::UnexpectedEof { .. })
        ));
        assert!(matches!(
            storage.read_range(u64::MAX, 16),
            Err(Error::OffsetOutOfBounds(_))
        ));
        assert_eq!(storage.read_range(0, 4).unwrap().as_ref(), b"0123");
    }
}
