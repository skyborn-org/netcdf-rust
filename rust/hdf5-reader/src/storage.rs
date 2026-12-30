use std::collections::HashMap;
use std::fs::File;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::ptr::NonNull;
use std::sync::Arc;

#[cfg(target_os = "linux")]
use io_guard::snapshot::read_open_metadata;
#[cfg(target_os = "linux")]
use io_guard::{
    acquire_advisory_lock, apply_file_open_advice, check_snapshot,
    detect_storage_for_open_file_linux, global_registry, open_readonly_shared, page_size,
    read_exact_at_uninit_with_policy, resolve_file_locking_mode, retry_io, AccessMode,
    AdvisoryLockGuard, FileAccessLease, FileSnapshot, IoRetryPolicy,
};
use io_guard::{
    advise_file_prefetch, advise_file_release, advise_mmap_prefetch, advise_mmap_release,
    set_file_nocache, CacheAdvice, FileLockingMode, FileOpenPolicy, FilesystemKind, MmapGuards,
    PositionalReader, StorageMedium,
};
use lru::LruCache;
use memmap2::Mmap;
#[cfg(target_os = "linux")]
use parking_lot::RwLock;
use parking_lot::{Condvar, Mutex};

use crate::error::{Error, Result};

/// File-backed storage selection mode when opening HDF5 files from disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageMode {
    /// Automatically choose the safest backend (positional file reads).
    Auto,
    /// Positional reads via [`FileStorage`] (avoids `SIGBUS` on remote filesystems).
    #[default]
    File,
    /// Read-only memory mapping via [`MmapStorage`].
    Mmap,
    /// Block-aligned LRU cache over [`FileStorage`] via [`BlockCacheStorage`].
    BlockCache,
}

/// Shared single-flight coordination cell woken when a loader finishes or unwinds.
pub(crate) struct InFlightSignal {
    completed: Mutex<bool>,
    ready: Condvar,
}

impl InFlightSignal {
    pub(crate) fn new() -> Self {
        Self {
            completed: Mutex::new(false),
            ready: Condvar::new(),
        }
    }

    pub(crate) fn wait(&self) {
        let mut completed = self.completed.lock();
        while !*completed {
            self.ready.wait(&mut completed);
        }
    }

    pub(crate) fn notify_all(&self) {
        let mut completed = self.completed.lock();
        *completed = true;
        self.ready.notify_all();
    }
}

/// Bytes owned by any value that can lend them, shared without copying.
type SharedOwner = Arc<dyn AsRef<[u8]> + Send + Sync>;

#[derive(Clone)]
enum StorageBacking {
    Bytes(Arc<[u8]>),
    Mmap(Arc<Mmap>),
    Owned(SharedOwner),
}

/// An immutable byte range returned by a storage backend.
#[derive(Clone)]
pub struct StorageBuffer {
    backing: StorageBacking,
    start: usize,
    len: usize,
}

impl StorageBuffer {
    /// A buffer that owns `bytes`. The bytes are not copied.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        Self {
            backing: StorageBacking::Owned(Arc::new(bytes)),
            start: 0,
            len,
        }
    }

    /// A buffer over `len` bytes at `start` of shared bytes, without copying them. Custom
    /// [`Storage`] backends that already hold their data use it to serve ranges.
    ///
    /// Returns [`Error::UnexpectedEof`] when the range is not inside `bytes`.
    pub fn from_shared(bytes: Arc<[u8]>, start: usize, len: usize) -> Result<Self> {
        check_slice_range(bytes.len(), start, len)?;
        Ok(Self::from_arc_bytes(bytes, start, len))
    }

    /// [`Self::from_shared`] for bytes lent by any owner (a `Vec<u8>`, a `bytes::Bytes`, a
    /// memory map, ...), without copying them.
    pub fn from_shared_owner(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        start: usize,
        len: usize,
    ) -> Result<Self> {
        check_slice_range((*owner).as_ref().len(), start, len)?;
        Ok(Self {
            backing: StorageBacking::Owned(owner),
            start,
            len,
        })
    }

    pub(crate) fn from_arc_bytes(bytes: Arc<[u8]>, start: usize, len: usize) -> Self {
        Self {
            backing: StorageBacking::Bytes(bytes),
            start,
            len,
        }
    }

    pub(crate) fn from_arc_mmap(mmap: Arc<Mmap>, start: usize, len: usize) -> Self {
        Self {
            backing: StorageBacking::Mmap(mmap),
            start,
            len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Return a zero-copy sub-slice view of `rel_start..rel_start + len` within this buffer.
    pub fn slice(&self, rel_start: usize, len: usize) -> Result<Self> {
        check_slice_range(self.len, rel_start, len)?;
        let start = self
            .start
            .checked_add(rel_start)
            .ok_or(Error::OffsetOutOfBounds(rel_start as u64))?;
        Ok(Self {
            backing: self.backing.clone(),
            start,
            len,
        })
    }
}

impl AsRef<[u8]> for StorageBuffer {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Deref for StorageBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        match &self.backing {
            StorageBacking::Bytes(bytes) => &bytes[self.start..self.start + self.len],
            StorageBacking::Mmap(mmap) => &mmap[self.start..self.start + self.len],
            StorageBacking::Owned(owner) => &(**owner).as_ref()[self.start..self.start + self.len],
        }
    }
}

/// Random-access, immutable byte storage for HDF5 parsing and reads.
pub trait Storage: Send + Sync {
    /// Total length in bytes.
    fn len(&self) -> u64;

    /// Whether this backend permits bounded speculative over-reads (such as a
    /// small initial peek when parsing HDF5 object headers to avoid multiple
    /// short syscalls). Defaults to `false` so custom, remote, and recording
    /// storages only ever receive exact requested byte ranges.
    fn supports_speculative_peek(&self) -> bool {
        false
    }

    /// Returns `true` if the storage is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read a byte range from `offset..offset+len`.
    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer>;

    /// Read `dst.len()` bytes starting at `offset` directly into `dst`.
    ///
    /// Built-in storage backends override this to eliminate an intermediate
    /// heap allocation.
    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let buf = self.read_range(offset, dst.len())?;
        if buf.len() != dst.len() {
            return Err(Error::UnexpectedEof {
                offset,
                needed: dst.len() as u64,
                available: buf.len() as u64,
            });
        }
        dst.copy_from_slice(buf.as_ref());
        Ok(())
    }

    /// Read `dst.len()` bytes starting at `offset` into potentially
    /// uninitialized memory without pre-zeroing when the backend supports it.
    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        if dst.is_empty() {
            check_storage_range(self.len(), offset, 0)?;
            return Ok(());
        }
        dst.fill(MaybeUninit::new(0));
        // SAFETY: every byte in `dst` was just initialized to zero.
        let init =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len()) };
        self.read_range_into(offset, init)
    }

    /// Read multiple `(offset, dst)` ranges.
    ///
    /// Defaults to sequential [`Storage::read_range_into`] calls; file-backed
    /// Unix implementations override this with batched `preadv` coalescing.
    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        for (offset, dst) in ops.iter_mut() {
            self.read_range_into(*offset, dst)?;
        }
        Ok(())
    }

    /// Whether [`Storage::read_range`] returns a zero-copy view over already
    /// mapped or in-memory bytes without allocating a fresh buffer.
    fn is_zero_copy(&self) -> bool {
        false
    }

    /// Whether reads are already served from a block-aligned cache.
    fn is_block_cached(&self) -> bool {
        false
    }

    /// Advisory hint that `offset..offset+len` will be read soon.
    ///
    /// Implemented on Linux (`MADV_WILLNEED` / `POSIX_FADV_WILLNEED`) and macOS
    /// (`MADV_WILLNEED` / `fcntl(F_RDADVISE)`); compile-time no-op elsewhere.
    fn prefetch_range(&self, _offset: u64, _len: usize) {}

    /// Advisory hint that cached pages for `offset..offset+len` may be dropped.
    ///
    /// Implemented on Linux (`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`) and macOS
    /// (`MADV_FREE` for [`MmapStorage`]); compile-time no-op elsewhere.
    fn release_range(&self, _offset: u64, _len: usize) {}

    /// Classified filesystem backing this storage, if file-backed.
    fn filesystem_kind(&self) -> FilesystemKind {
        FilesystemKind::Unknown
    }

    /// Classified physical or archival storage medium backing this storage.
    fn storage_medium(&self) -> StorageMedium {
        StorageMedium::Unknown
    }

    /// Cached OS hint indicating whether the backing block device is rotational.
    fn is_rotational_device(&self) -> Option<bool> {
        self.storage_medium().is_rotational()
    }

    /// Stable lowercase label identifying this storage backend.
    fn storage_kind(&self) -> &'static str {
        "custom"
    }

    /// Active advisory file-locking mode, if applicable.
    fn file_locking_mode(&self) -> FileLockingMode {
        FileLockingMode::None
    }

    /// Open-time file identity and modification snapshot, if backed by an
    /// immutable local file. Used to key cross-handle chunk caches safely.
    fn file_snapshot(&self) -> Option<io_guard::FileSnapshot> {
        None
    }
}

pub type DynStorage = Arc<dyn Storage>;

/// The part of a storage past `base`, addressed from 0. HDF5 addresses are relative to the
/// superblock, which a user block moves away from the start of the file.
pub(crate) struct OffsetStorage {
    inner: DynStorage,
    base: u64,
}

impl OffsetStorage {
    pub(crate) fn new(inner: DynStorage, base: u64) -> Self {
        Self { inner, base }
    }
}

impl Storage for OffsetStorage {
    fn len(&self) -> u64 {
        self.inner.len().saturating_sub(self.base)
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        let position = offset
            .checked_add(self.base)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        self.inner.read_range(position, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let position = offset
            .checked_add(self.base)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        self.inner.read_range_into(position, dst)
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        let position = offset
            .checked_add(self.base)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        self.inner.read_range_into_uninit(position, dst)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        let mut shifted: Vec<(u64, &mut [u8])> = Vec::with_capacity(ops.len());
        for (offset, dst) in ops.iter_mut() {
            let position = offset
                .checked_add(self.base)
                .ok_or(Error::OffsetOutOfBounds(*offset))?;
            shifted.push((position, dst));
        }
        self.inner.read_ranges_into(&mut shifted)
    }

    fn is_zero_copy(&self) -> bool {
        self.inner.is_zero_copy()
    }

    fn supports_speculative_peek(&self) -> bool {
        self.inner.supports_speculative_peek()
    }

    fn is_block_cached(&self) -> bool {
        self.inner.is_block_cached()
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        if let Some(position) = offset.checked_add(self.base) {
            self.inner.prefetch_range(position, len);
        }
    }

    fn release_range(&self, offset: u64, len: usize) {
        if let Some(position) = offset.checked_add(self.base) {
            self.inner.release_range(position, len);
        }
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.inner.filesystem_kind()
    }

    fn storage_medium(&self) -> StorageMedium {
        self.inner.storage_medium()
    }

    fn is_rotational_device(&self) -> Option<bool> {
        self.inner.is_rotational_device()
    }

    fn storage_kind(&self) -> &'static str {
        self.inner.storage_kind()
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.inner.file_locking_mode()
    }

    fn file_snapshot(&self) -> Option<io_guard::FileSnapshot> {
        self.inner.file_snapshot()
    }
}

fn checked_in_memory_range(total_len: usize, offset: u64, len: usize) -> Result<usize> {
    let start = usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
    let end = start
        .checked_add(len)
        .ok_or(Error::OffsetOutOfBounds(offset))?;
    if end > total_len {
        return Err(Error::UnexpectedEof {
            offset,
            needed: len as u64,
            available: (total_len as u64).saturating_sub(offset),
        });
    }
    Ok(start)
}

pub(crate) fn check_storage_range(total_len: u64, offset: u64, len: usize) -> Result<u64> {
    let needed = u64::try_from(len).map_err(|_| Error::OffsetOutOfBounds(offset))?;
    let end = offset
        .checked_add(needed)
        .ok_or(Error::OffsetOutOfBounds(offset))?;
    if end > total_len {
        return Err(Error::UnexpectedEof {
            offset,
            needed,
            available: total_len.saturating_sub(offset),
        });
    }
    Ok(end)
}

/// `start..start + len` must lie inside a slice of `total` bytes.
fn check_slice_range(total: usize, start: usize, len: usize) -> Result<()> {
    match start.checked_add(len) {
        Some(end) if end <= total => Ok(()),
        _ => Err(Error::UnexpectedEof {
            offset: start as u64,
            needed: len as u64,
            available: total.saturating_sub(start) as u64,
        }),
    }
}

/// In-memory storage over bytes it owns or shares. No constructor copies the bytes, and
/// reads return views of them.
pub struct BytesStorage {
    data: StorageBacking,
}

impl BytesStorage {
    /// Storage that owns `data`, without copying it.
    pub fn new(data: Vec<u8>) -> Self {
        Self::from_owner(data)
    }

    /// Storage over shared bytes, without copying them: the caller can keep its own handle,
    /// and the bytes are freed when the last handle is dropped.
    pub fn from_shared(data: Arc<[u8]>) -> Self {
        Self {
            data: StorageBacking::Bytes(data),
        }
    }

    /// Storage over the bytes of any owner (a `Vec<u8>`, a `Box<[u8]>`, a `bytes::Bytes`,
    /// a memory map, ...), without copying them.
    pub fn from_owner<T>(owner: T) -> Self
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        Self {
            data: StorageBacking::Owned(Arc::new(owner)),
        }
    }

    fn bytes(&self) -> &[u8] {
        match &self.data {
            StorageBacking::Bytes(bytes) => bytes,
            StorageBacking::Mmap(mmap) => mmap,
            StorageBacking::Owned(owner) => (**owner).as_ref(),
        }
    }
}

impl Storage for BytesStorage {
    fn len(&self) -> u64 {
        self.bytes().len() as u64
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        let start = checked_in_memory_range(self.bytes().len(), offset, len)?;
        Ok(StorageBuffer {
            backing: self.data.clone(),
            start,
            len,
        })
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let bytes = self.bytes();
        let start = checked_in_memory_range(bytes.len(), offset, dst.len())?;
        dst.copy_from_slice(&bytes[start..start + dst.len()]);
        Ok(())
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        copy_slice_to_uninit(self.bytes(), offset, dst)
    }

    fn is_zero_copy(&self) -> bool {
        true
    }

    fn is_block_cached(&self) -> bool {
        true
    }

    fn storage_kind(&self) -> &'static str {
        "bytes"
    }
}

/// In-memory storage backed by a read-only memory map.
pub struct MmapStorage {
    mmap: Arc<Mmap>,
    guards: Option<MmapGuards>,
    file_backed_ro: bool,
}

impl MmapStorage {
    pub fn new(mmap: Mmap) -> Self {
        Self {
            mmap: Arc::new(mmap),
            guards: None,
            file_backed_ro: false,
        }
    }

    /// Wrap a read-only memory map with process-local access and optional lock guards.
    pub fn with_guards(mmap: Mmap, guards: MmapGuards) -> Self {
        Self {
            mmap: Arc::new(mmap),
            guards: Some(guards),
            file_backed_ro: false,
        }
    }

    /// Wrap a verified read-only file-backed memory map created via `Mmap::map`.
    ///
    /// # Safety
    /// `mmap` must back an immutable read-only file mapping (never anonymous memory),
    /// allowing `release_range` to issue `advise_mmap_release`.
    pub(crate) unsafe fn with_file_backed_guards(mmap: Mmap, guards: MmapGuards) -> Self {
        Self {
            mmap: Arc::new(mmap),
            guards: Some(guards),
            file_backed_ro: true,
        }
    }

    /// Returns whether `release_range` is enabled for this read-only file-backed mapping.
    pub fn is_file_backed_ro(&self) -> bool {
        self.file_backed_ro
    }
}

impl Storage for MmapStorage {
    fn len(&self) -> u64 {
        self.mmap.len() as u64
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        let start = checked_in_memory_range(self.mmap.len(), offset, len)?;
        Ok(StorageBuffer::from_arc_mmap(self.mmap.clone(), start, len))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let start = checked_in_memory_range(self.mmap.len(), offset, dst.len())?;
        dst.copy_from_slice(&self.mmap[start..start + dst.len()]);
        Ok(())
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        copy_slice_to_uninit(&self.mmap, offset, dst)
    }

    fn is_zero_copy(&self) -> bool {
        true
    }

    fn is_block_cached(&self) -> bool {
        true
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        advise_mmap_prefetch(&self.mmap, offset, len);
    }

    fn release_range(&self, offset: u64, len: usize) {
        if self.file_backed_ro {
            // SAFETY: `file_backed_ro` is only set for read-only file-backed `Mmap::map` instances.
            unsafe {
                advise_mmap_release(&self.mmap, offset, len);
            }
        }
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.guards
            .as_ref()
            .map_or(FilesystemKind::Unknown, |g| g.filesystem_kind)
    }

    fn storage_medium(&self) -> StorageMedium {
        self.guards
            .as_ref()
            .map_or(StorageMedium::Unknown, |g| g.storage_medium)
    }

    fn storage_kind(&self) -> &'static str {
        "mmap"
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.guards
            .as_ref()
            .map_or(FileLockingMode::None, |g| g.locking_mode)
    }

    fn file_snapshot(&self) -> Option<io_guard::FileSnapshot> {
        self.guards.as_ref().map(|g| g.snapshot)
    }
}

/// File-backed storage that serves explicit byte ranges via positional reads.
pub struct FileStorage {
    reader: PositionalReader,
}

impl FileStorage {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_policy(path, FileOpenPolicy::default())
    }

    /// Open a file using explicit locking, retry, and snapshot-drift policies.
    pub fn open_with_policy(path: impl AsRef<Path>, policy: FileOpenPolicy) -> Result<Self> {
        Ok(Self {
            reader: PositionalReader::open(path.as_ref(), policy)?,
        })
    }

    /// Open a file with explicit policy and opt-in macOS `fcntl(F_NOCACHE, 1)`
    /// page-cache bypass.
    pub fn open_with_nocache(path: impl AsRef<Path>, policy: FileOpenPolicy) -> Result<Self> {
        let storage = Self::open_with_policy(path, policy)?;
        storage.set_nocache(true)?;
        Ok(storage)
    }

    /// Toggle macOS `fcntl(fd, F_NOCACHE, enable)` page-cache bypass on this file.
    ///
    /// Returns `Ok(())` as a no-op on non-macOS targets.
    pub fn set_nocache(&self, enable: bool) -> Result<()> {
        let file = self.reader.file();
        set_file_nocache(file.as_ref(), enable).map_err(Error::from)
    }

    pub fn from_file(file: File) -> Result<Self> {
        Self::from_file_with_policy(file, None, FileOpenPolicy::default())
    }

    /// Adopt an already-opened [`File`] using explicit safety and HPC I/O policies.
    pub fn from_file_with_policy(
        file: File,
        path: Option<&Path>,
        policy: FileOpenPolicy,
    ) -> Result<Self> {
        Ok(Self {
            reader: PositionalReader::from_file(file, path, policy)?,
        })
    }

    /// Active open-time cache advice configured for this file.
    pub fn cache_advice(&self) -> CacheAdvice {
        self.reader.cache_advice()
    }
}

impl Storage for FileStorage {
    fn len(&self) -> u64 {
        self.reader.len()
    }

    fn supports_speculative_peek(&self) -> bool {
        true
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        if let Err(err) = check_storage_range(self.reader.len(), offset, len) {
            self.reader.verify_snapshot_after_eof()?;
            return Err(err);
        }
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
        }
        let mut buf: Vec<MaybeUninit<u8>> = Vec::new();
        buf.try_reserve_exact(len).map_err(|err| {
            Error::ResourceLimit(format!(
                "file read allocation failed for {len} bytes: {err}"
            ))
        })?;
        // SAFETY: `try_reserve_exact(len)` allocated capacity for at least `len`
        // `MaybeUninit<u8>` elements, which require no initialization.
        unsafe { buf.set_len(len) };
        self.reader.read_exact_at_uninit(offset, &mut buf)?;
        let ptr = buf.as_mut_ptr().cast::<u8>();
        let capacity = buf.capacity();
        std::mem::forget(buf);
        // SAFETY: `read_exact_at_uninit` succeeded and initialized all `len`
        // bytes, `u8` and `MaybeUninit<u8>` have identical layout, and
        // `std::mem::forget` transferred ownership of the allocation.
        let init = unsafe { Vec::from_raw_parts(ptr, len, capacity) };
        Ok(StorageBuffer::from_vec(init))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if let Err(err) = check_storage_range(self.reader.len(), offset, dst.len()) {
            self.reader.verify_snapshot_after_eof()?;
            return Err(err);
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.reader.read_exact_at(offset, dst)?;
        Ok(())
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        if let Err(err) = check_storage_range(self.reader.len(), offset, dst.len()) {
            self.reader.verify_snapshot_after_eof()?;
            return Err(err);
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.reader.read_exact_at_uninit(offset, dst)?;
        Ok(())
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        let total = self.reader.len();
        for (offset, dst) in ops.iter() {
            if let Err(err) = check_storage_range(total, *offset, dst.len()) {
                self.reader.verify_snapshot_after_eof()?;
                return Err(err);
            }
        }
        self.reader.read_ranges_into(ops)?;
        Ok(())
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        if self.reader.storage_medium() == StorageMedium::TapeOrOffline {
            return;
        }
        let file = self.reader.file();
        advise_file_prefetch(file.as_ref(), self.reader.len(), offset, len);
    }

    fn release_range(&self, offset: u64, len: usize) {
        let file = self.reader.file();
        advise_file_release(file.as_ref(), self.reader.len(), offset, len);
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.reader.filesystem_kind()
    }

    fn storage_medium(&self) -> StorageMedium {
        self.reader.storage_medium()
    }

    fn is_rotational_device(&self) -> Option<bool> {
        self.reader.is_rotational_device()
    }

    fn storage_kind(&self) -> &'static str {
        "file"
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.reader.file_locking_mode()
    }

    fn file_snapshot(&self) -> Option<io_guard::FileSnapshot> {
        Some(self.reader.snapshot())
    }
}

/// Default reusable aligned bounce-buffer size for [`DirectFileStorage`]: 256 KiB.
pub const DEFAULT_DIRECT_BOUNCE_BYTES: usize = 256 * 1024;
#[cfg(target_os = "linux")]
const MAX_DIRECT_BOUNCE_POOL: usize = 8;

/// Compute a safe `O_DIRECT` logical block alignment from `st_blksize` and OS page size.
pub fn normalize_logical_block_size(st_blksize: u64, os_page_size: usize) -> usize {
    let page = os_page_size.max(512);
    let raw = usize::try_from(st_blksize).ok().filter(|&v| v >= 512);
    let block = match raw {
        Some(v) if v.is_power_of_two() => v.min(64 * 1024),
        Some(v) => v
            .checked_next_power_of_two()
            .unwrap_or(64 * 1024)
            .min(64 * 1024),
        None => page,
    };
    block.max(512)
}

/// Block-aligned `O_DIRECT` `pread` transfer cap (<= Linux's `0x7fff_f000` limit).
#[cfg(any(target_os = "linux", test))]
#[inline]
fn direct_pread_cap(block_size: usize) -> usize {
    debug_assert!(block_size.is_power_of_two() && block_size > 0);
    0x7fff_f000usize & !(block_size - 1)
}

#[cfg(target_os = "linux")]
struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuffer` uniquely owns its heap allocation and never aliases.
#[cfg(target_os = "linux")]
unsafe impl Send for AlignedBuffer {}
// SAFETY: same unique-ownership invariant as `Send` above.
#[cfg(target_os = "linux")]
unsafe impl Sync for AlignedBuffer {}

#[cfg(target_os = "linux")]
impl AlignedBuffer {
    fn new(min_len: usize, align: usize) -> Result<Self> {
        let align = align.max(1).next_power_of_two();
        let rounded = min_len
            .max(align)
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| Error::ResourceLimit("aligned bounce buffer size overflow".into()))?;
        let layout = std::alloc::Layout::from_size_align(rounded, align)
            .map_err(|_| Error::ResourceLimit("invalid aligned bounce buffer layout".into()))?;
        // SAFETY: `layout.size() >= align > 0` and `align` is a power of two.
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(Error::ResourceLimit(format!(
                "failed to allocate {rounded}-byte aligned bounce buffer"
            )));
        };
        Ok(Self {
            ptr,
            len: rounded,
            align,
        })
    }
}

#[cfg(target_os = "linux")]
impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with this exact `(len, align)` layout in `new`.
        unsafe {
            let layout = std::alloc::Layout::from_size_align_unchecked(self.len, self.align);
            std::alloc::dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

#[cfg(target_os = "linux")]
struct DirectBounceGuard<'a> {
    pool: &'a Mutex<Vec<AlignedBuffer>>,
    buf: Option<AlignedBuffer>,
}

#[cfg(target_os = "linux")]
impl Drop for DirectBounceGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let mut pool = self.pool.lock();
            if pool.len() < MAX_DIRECT_BOUNCE_POOL {
                pool.push(buf);
            }
        }
    }
}

#[cfg(target_os = "linux")]
enum DirectFileSlot {
    Immutable {
        file: Arc<File>,
        _lock_guard: Option<AdvisoryLockGuard>,
    },
    Reopenable {
        path: PathBuf,
        inner: RwLock<(Arc<File>, Option<AdvisoryLockGuard>)>,
    },
}

#[cfg(target_os = "linux")]
struct DirectInner {
    file_slot: DirectFileSlot,
    len: u64,
    block_size: usize,
    buf_align: usize,
    bounce_bytes: usize,
    path_display: String,
    snapshot: FileSnapshot,
    filesystem_kind: FilesystemKind,
    storage_medium: StorageMedium,
    locking_mode: FileLockingMode,
    retry_policy: IoRetryPolicy,
    strict_snapshot: bool,
    cache_advice: CacheAdvice,
    is_direct: RwLock<bool>,
    bounce_pool: Mutex<Vec<AlignedBuffer>>,
    _access_lease: FileAccessLease,
}

#[cfg(target_os = "linux")]
impl DirectInner {
    fn file(&self) -> Arc<File> {
        match &self.file_slot {
            DirectFileSlot::Immutable { file, .. } => Arc::clone(file),
            DirectFileSlot::Reopenable { inner, .. } => Arc::clone(&inner.read().0),
        }
    }

    fn open_direct_file(path: &Path) -> std::io::Result<File> {
        use std::os::unix::fs::OpenOptionsExt;

        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
    }

    /// Reopen the backing file without touching `self.is_direct`, avoiding
    /// reentrancy/self-deadlocks when called while a caller holds `is_direct.read()`.
    ///
    /// Returns `Ok(true)` when `want_direct` was requested but `O_DIRECT` reopen
    /// returned `EINVAL` and fell back to buffered `open_readonly_shared`.
    fn reopen_with_mode(
        &self,
        want_direct: bool,
        open_direct: &mut impl FnMut(&Path) -> std::io::Result<File>,
    ) -> io_guard::Result<bool> {
        let DirectFileSlot::Reopenable { path, inner } = &self.file_slot else {
            return Ok(false);
        };
        let (reopened, fell_back_to_buffered) = if want_direct {
            match open_direct(path) {
                Ok(f) => (Arc::new(f), false),
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                    (Arc::new(open_readonly_shared(path)?), true)
                }
                Err(err) => return Err(io_guard::GuardError::Io(err)),
            }
        } else {
            (Arc::new(open_readonly_shared(path)?), false)
        };
        let meta = read_open_metadata(&reopened, Some(path))?;
        self.snapshot
            .verify_against(&meta.snapshot, &self.path_display)?;
        let new_lock = acquire_advisory_lock(Arc::clone(&reopened), self.locking_mode, false)?;
        if self.cache_advice != CacheAdvice::Default {
            apply_file_open_advice(&reopened, self.cache_advice);
        }
        let old = std::mem::replace(&mut *inner.write(), (reopened, new_lock));
        drop(old);
        Ok(fell_back_to_buffered)
    }

    fn clear_o_direct(file: &File) -> std::io::Result<()> {
        use std::os::fd::AsRawFd;

        let fd = file.as_raw_fd();
        // SAFETY: `file` owns a live descriptor; `F_GETFL` takes no extra args.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let next = flags & !libc::O_DIRECT;
        if next != flags {
            // SAFETY: `fd` is live and `next` clears only `O_DIRECT`.
            let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, next) };
            if rc < 0 {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }

    fn disable_direct_and_fallback(&self) {
        let mut guard = self.is_direct.write();
        if *guard {
            let file = self.file();
            let _ = Self::clear_o_direct(&file);
            *guard = false;
        }
    }

    fn rent_bounce(&self) -> Result<DirectBounceGuard<'_>> {
        let reused = self.bounce_pool.lock().pop();
        let buf = match reused {
            Some(b) => b,
            None => AlignedBuffer::new(self.bounce_bytes, self.buf_align)?,
        };
        Ok(DirectBounceGuard {
            pool: &self.bounce_pool,
            buf: Some(buf),
        })
    }

    fn pread_once_raw(&self, ptr: *mut u8, len: usize, offset: u64) -> std::io::Result<usize> {
        use std::os::fd::AsRawFd;

        let off = libc::off_t::try_from(offset).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset overflow")
        })?;
        let capped = len.min(direct_pread_cap(self.block_size));
        let file = self.file();
        // SAFETY: `file` owns a live descriptor and `ptr` points to `capped` writable
        // bytes aligned to `self.buf_align` for the duration of the syscall.
        let rc = unsafe { libc::pread(file.as_raw_fd(), ptr.cast::<libc::c_void>(), capped, off) };
        if rc < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            usize::try_from(rc).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "pread byte count overflow")
            })
        }
    }

    fn read_buffered_exact_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        read_exact_at_uninit_with_policy(
            || self.file(),
            || {
                let _ = self.reopen_with_mode(false, &mut Self::open_direct_file)?;
                Ok(())
            },
            dst,
            offset,
            self.retry_policy,
            Some(&self.snapshot),
            self.strict_snapshot,
            &self.path_display,
        )
        .map_err(Error::from)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        // SAFETY: `&mut [u8]` and `&mut [MaybeUninit<u8>]` have identical layout, and
        // `read_range_into_uninit_impl` only writes initialized bytes into `dst`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), dst.len())
        };
        self.read_range_into_uninit_impl(
            offset,
            dst_uninit,
            |ptr, len, off| self.pread_once_raw(ptr, len, off),
            Self::open_direct_file,
        )
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        self.read_range_into_uninit_impl(
            offset,
            dst,
            |ptr, len, off| self.pread_once_raw(ptr, len, off),
            Self::open_direct_file,
        )
    }

    #[cfg(test)]
    fn read_range_into_impl(
        &self,
        offset: u64,
        dst: &mut [u8],
        read_once: impl FnMut(*mut u8, usize, u64) -> std::io::Result<usize>,
        open_direct: impl FnMut(&Path) -> std::io::Result<File>,
    ) -> Result<()> {
        // SAFETY: `&mut [u8]` and `&mut [MaybeUninit<u8>]` have identical layout, and
        // `read_range_into_uninit_impl` only writes initialized bytes into `dst`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), dst.len())
        };
        self.read_range_into_uninit_impl(offset, dst_uninit, read_once, open_direct)
    }

    fn read_range_into_uninit_impl(
        &self,
        offset: u64,
        dst: &mut [MaybeUninit<u8>],
        mut read_once: impl FnMut(*mut u8, usize, u64) -> std::io::Result<usize>,
        mut open_direct: impl FnMut(&Path) -> std::io::Result<File>,
    ) -> Result<()> {
        if let Err(err) = check_storage_range(self.len, offset, dst.len()) {
            let file = self.file();
            check_snapshot(&file, &self.snapshot, &self.path_display)?;
            return Err(err);
        }
        if dst.is_empty() {
            return Ok(());
        }
        if self.strict_snapshot {
            let file = self.file();
            check_snapshot(&file, &self.snapshot, &self.path_display)?;
        }

        let direct_guard = self.is_direct.read();
        if !*direct_guard {
            drop(direct_guard);
            return self.read_buffered_exact_uninit(offset, dst);
        }

        let end = offset + dst.len() as u64;
        let block = self.block_size as u64;
        let mask = block - 1;
        let aligned_start = offset & !mask;
        let aligned_end = end
            .checked_add(mask)
            .ok_or(Error::OffsetOutOfBounds(offset))?
            & !mask;

        let mut bounce = self.rent_bounce()?;
        let bounce_ptr = bounce
            .buf
            .as_mut()
            .ok_or_else(|| Error::InvalidData("missing bounce buffer".into()))?
            .ptr
            .as_ptr();
        let bounce_cap = bounce.buf.as_ref().map_or(0, |b| b.len) & !(self.block_size - 1);
        if bounce_cap < self.block_size {
            drop(bounce);
            drop(direct_guard);
            self.disable_direct_and_fallback();
            return self.read_buffered_exact_uninit(offset, dst);
        }

        let mut cur = aligned_start;
        while cur < end {
            let remaining_aligned = aligned_end.saturating_sub(cur);
            let to_read = usize::try_from(remaining_aligned)
                .unwrap_or(usize::MAX)
                .min(bounce_cap)
                & !(self.block_size - 1);
            let mut fell_back_to_buffered = false;
            let read_res = retry_io(
                "O_DIRECT pread",
                self.retry_policy,
                || read_once(bounce_ptr, to_read, cur),
                || {
                    let want_direct = !fell_back_to_buffered;
                    let need_fallback = self
                        .reopen_with_mode(want_direct, &mut open_direct)
                        .map_err(|err| match err {
                            io_guard::GuardError::Io(io_err) => io_err,
                            other => std::io::Error::other(other),
                        })?;
                    if need_fallback {
                        fell_back_to_buffered = true;
                    }
                    Ok(())
                },
            );
            if fell_back_to_buffered {
                drop(bounce);
                drop(direct_guard);
                self.disable_direct_and_fallback();
                return match read_res {
                    Ok(_) => self.read_buffered_exact_uninit(offset, dst),
                    Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                        self.read_buffered_exact_uninit(offset, dst)
                    }
                    Err(err) => Err(Error::from(err)),
                };
            }
            let n = match read_res {
                Ok(n) => n,
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                    drop(bounce);
                    drop(direct_guard);
                    self.disable_direct_and_fallback();
                    return self.read_buffered_exact_uninit(offset, dst);
                }
                Err(err) => return Err(Error::from(err)),
            };
            if n == 0 {
                let file = self.file();
                check_snapshot(&file, &self.snapshot, &self.path_display)?;
                return Err(Error::UnexpectedEof {
                    offset: cur,
                    needed: end.saturating_sub(cur),
                    available: 0,
                });
            }
            if n > to_read {
                return Err(Error::InvalidData(format!(
                    "O_DIRECT pread returned {n} bytes for {to_read}-byte buffer"
                )));
            }
            let chunk_end = cur.saturating_add(n as u64);
            let copy_start = offset.max(cur);
            let copy_end = end.min(chunk_end);
            if copy_end > copy_start {
                let src_off = usize::try_from(copy_start - cur)
                    .map_err(|_| Error::OffsetOutOfBounds(copy_start))?;
                let dst_off = usize::try_from(copy_start - offset)
                    .map_err(|_| Error::OffsetOutOfBounds(copy_start))?;
                let copy_len = usize::try_from(copy_end - copy_start)
                    .map_err(|_| Error::OffsetOutOfBounds(copy_start))?;
                // SAFETY: `pread` initialized `bounce_ptr[..n]`, `src_off + copy_len <= n`,
                // and `dst_off + copy_len <= dst.len()`; bounce and `dst` never alias.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bounce_ptr.add(src_off),
                        dst.as_mut_ptr().add(dst_off).cast::<u8>(),
                        copy_len,
                    );
                }
            }
            if chunk_end >= end {
                break;
            }
            if n % self.block_size != 0 {
                let file = self.file();
                check_snapshot(&file, &self.snapshot, &self.path_display)?;
                let done_len = usize::try_from(chunk_end.saturating_sub(offset)).unwrap_or(0);
                drop(bounce);
                drop(direct_guard);
                self.disable_direct_and_fallback();
                return self.read_buffered_exact_uninit(
                    offset.saturating_add(done_len as u64),
                    &mut dst[done_len..],
                );
            }
            cur = chunk_end;
        }
        Ok(())
    }
}

enum DirectBackend {
    #[cfg(target_os = "linux")]
    Direct(DirectInner),
    Buffered(FileStorage),
}

/// Opt-in page-cache-bypassing file storage.
///
/// On Linux this opens files with `O_DIRECT` and serves arbitrary unaligned
/// offsets, lengths, and EOF-truncated tail blocks via reusable page-aligned
/// bounce buffers, automatically falling back to buffered [`FileStorage`] when
/// the filesystem rejects `O_DIRECT` with `EINVAL` (e.g. `tmpfs` or certain
/// FUSE mounts). On macOS it opens [`FileStorage`] with `fcntl(F_NOCACHE, 1)`.
/// Elsewhere it delegates cleanly to buffered [`FileStorage`].
pub struct DirectFileStorage {
    backend: DirectBackend,
}

impl DirectFileStorage {
    /// Open `path` with default policy and [`DEFAULT_DIRECT_BOUNCE_BYTES`] bounce buffers.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_policy_and_bounce(
            path,
            FileOpenPolicy::default(),
            DEFAULT_DIRECT_BOUNCE_BYTES,
        )
    }

    /// Open `path` with explicit safety/retry policy and default bounce buffer size.
    pub fn open_with_policy(path: impl AsRef<Path>, policy: FileOpenPolicy) -> Result<Self> {
        Self::open_with_policy_and_bounce(path, policy, DEFAULT_DIRECT_BOUNCE_BYTES)
    }

    /// Open `path` with explicit policy and bounce buffer byte size.
    pub fn open_with_policy_and_bounce(
        path: impl AsRef<Path>,
        policy: FileOpenPolicy,
        bounce_bytes: usize,
    ) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

            let path_ref = path.as_ref();
            let locking_mode = resolve_file_locking_mode(policy.locking, false)?;
            let open_res = retry_io(
                "O_DIRECT open",
                policy.retry,
                || {
                    std::fs::OpenOptions::new()
                        .read(true)
                        .custom_flags(libc::O_DIRECT)
                        .open(path_ref)
                },
                || Ok(()),
            );
            let file = match open_res {
                Ok(f) => f,
                Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {
                    return Ok(Self {
                        backend: DirectBackend::Buffered(FileStorage::open_with_policy(
                            path_ref, policy,
                        )?),
                    });
                }
                Err(err) => return Err(Error::from(err)),
            };
            let meta = read_open_metadata(&file, Some(path_ref))?;
            let file_meta = file.metadata().ok();
            let st_blksize = file_meta.as_ref().map_or(4096, |m| m.blksize());
            let st_blocks = file_meta.as_ref().map_or(0, |m| m.blocks());
            let os_page = page_size();
            let block_size = normalize_logical_block_size(st_blksize, os_page);
            let buf_align = os_page.max(block_size);
            let eff_bounce = bounce_bytes.max(buf_align);
            let (filesystem_kind, storage_medium) =
                detect_storage_for_open_file_linux(&file, meta.snapshot.dev, meta.size, st_blocks);
            if policy.cache_advice != CacheAdvice::Default {
                apply_file_open_advice(&file, policy.cache_advice);
            }
            let path_display = path_ref.to_string_lossy().into_owned();
            let access_lease =
                global_registry().acquire(meta.file_id, AccessMode::Read, path_display.clone())?;
            let file = Arc::new(file);
            let lock_guard = acquire_advisory_lock(Arc::clone(&file), locking_mode, false)?;
            let file_slot = if policy.retry.retry_estale {
                DirectFileSlot::Reopenable {
                    path: path_ref.to_path_buf(),
                    inner: RwLock::new((file, lock_guard)),
                }
            } else {
                DirectFileSlot::Immutable {
                    file,
                    _lock_guard: lock_guard,
                }
            };
            Ok(Self {
                backend: DirectBackend::Direct(DirectInner {
                    file_slot,
                    len: meta.size,
                    block_size,
                    buf_align,
                    bounce_bytes: eff_bounce,
                    path_display,
                    snapshot: meta.snapshot,
                    filesystem_kind,
                    storage_medium,
                    locking_mode,
                    retry_policy: policy.retry,
                    strict_snapshot: policy.strict_snapshot,
                    cache_advice: policy.cache_advice,
                    is_direct: RwLock::new(true),
                    bounce_pool: Mutex::new(Vec::new()),
                    _access_lease: access_lease,
                }),
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = bounce_bytes;
            Ok(Self {
                backend: DirectBackend::Buffered(FileStorage::open_with_nocache(path, policy)?),
            })
        }
    }

    /// Returns `true` while Linux `O_DIRECT` remains active (false after `EINVAL` fallback).
    pub fn is_direct(&self) -> bool {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => *inner.is_direct.read(),
            DirectBackend::Buffered(_) => false,
        }
    }

    /// Effective logical alignment block size in bytes when `O_DIRECT` is active.
    pub fn logical_block_size(&self) -> usize {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.block_size,
            DirectBackend::Buffered(_) => 0,
        }
    }

    /// Force transition from `O_DIRECT` to buffered reads on the open descriptor
    /// (no-op when already buffered).
    #[cfg(target_os = "linux")]
    pub fn force_buffered_fallback(&self) {
        if let DirectBackend::Direct(inner) = &self.backend {
            inner.disable_direct_and_fallback();
        }
    }
}

impl Storage for DirectFileStorage {
    fn len(&self) -> u64 {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.len,
            DirectBackend::Buffered(file) => file.len(),
        }
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => {
                if let Err(err) = check_storage_range(inner.len, offset, len) {
                    let file = inner.file();
                    check_snapshot(&file, &inner.snapshot, &inner.path_display)?;
                    return Err(err);
                }
                let mut buf = Vec::with_capacity(len);
                if len > 0 {
                    let spare = buf.spare_capacity_mut().get_mut(..len).ok_or_else(|| {
                        Error::InvalidData("direct storage allocation too small".into())
                    })?;
                    inner.read_range_into_uninit(offset, spare)?;
                    // SAFETY: `read_range_into_uninit` initialized all `len` bytes on `Ok(())`.
                    unsafe {
                        buf.set_len(len);
                    }
                }
                Ok(StorageBuffer::from_vec(buf))
            }
            DirectBackend::Buffered(file) => file.read_range(offset, len),
        }
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.read_range_into(offset, dst),
            DirectBackend::Buffered(file) => file.read_range_into(offset, dst),
        }
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.read_range_into_uninit(offset, dst),
            DirectBackend::Buffered(file) => file.read_range_into_uninit(offset, dst),
        }
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => {
                for (offset, dst) in ops.iter_mut() {
                    inner.read_range_into(*offset, dst)?;
                }
                Ok(())
            }
            DirectBackend::Buffered(file) => file.read_ranges_into(ops),
        }
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(_) => {}
            DirectBackend::Buffered(file) => file.prefetch_range(offset, len),
        }
    }

    fn release_range(&self, offset: u64, len: usize) {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(_) => {}
            DirectBackend::Buffered(file) => file.release_range(offset, len),
        }
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.filesystem_kind,
            DirectBackend::Buffered(file) => file.filesystem_kind(),
        }
    }

    fn storage_medium(&self) -> StorageMedium {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.storage_medium,
            DirectBackend::Buffered(file) => file.storage_medium(),
        }
    }

    fn is_rotational_device(&self) -> Option<bool> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.storage_medium.is_rotational(),
            DirectBackend::Buffered(file) => file.is_rotational_device(),
        }
    }

    fn storage_kind(&self) -> &'static str {
        if self.is_direct() {
            "direct"
        } else {
            "file"
        }
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => inner.locking_mode,
            DirectBackend::Buffered(file) => file.file_locking_mode(),
        }
    }

    fn file_snapshot(&self) -> Option<io_guard::FileSnapshot> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            DirectBackend::Direct(inner) => Some(inner.snapshot),
            DirectBackend::Buffered(file) => file.file_snapshot(),
        }
    }
}

/// Storage backed by a caller-provided byte-range reader.
///
/// This is intended for HTTP range requests, S3/object-store clients, or other
/// remote sources that can return exactly the requested byte range.
pub struct RangeRequestStorage {
    len: u64,
    reader: Arc<RangeReader>,
    batch_reader: Option<Arc<BatchRangeReader>>,
}

type RangeReader = dyn Fn(u64, usize) -> Result<Vec<u8>> + Send + Sync;
type BatchRangeReader = dyn Fn(&[(u64, usize)]) -> Result<Vec<Vec<u8>>> + Send + Sync;

impl RangeRequestStorage {
    /// Create a storage backend from a total length and a range reader.
    pub fn new<F>(len: u64, reader: F) -> Self
    where
        F: Fn(u64, usize) -> Result<Vec<u8>> + Send + Sync + 'static,
    {
        Self {
            len,
            reader: Arc::new(reader),
            batch_reader: None,
        }
    }

    /// Create a storage backend with both single-range and batched multi-range readers.
    pub fn with_batch_reader<F, B>(len: u64, reader: F, batch_reader: B) -> Self
    where
        F: Fn(u64, usize) -> Result<Vec<u8>> + Send + Sync + 'static,
        B: Fn(&[(u64, usize)]) -> Result<Vec<Vec<u8>>> + Send + Sync + 'static,
    {
        Self {
            len,
            reader: Arc::new(reader),
            batch_reader: Some(Arc::new(batch_reader)),
        }
    }
}

impl Storage for RangeRequestStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        check_storage_range(self.len, offset, len)?;
        let bytes = (self.reader)(offset, len)?;
        if bytes.len() != len {
            return Err(Error::UnexpectedEof {
                offset,
                needed: u64::try_from(len).unwrap_or(u64::MAX),
                available: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            });
        }
        Ok(StorageBuffer::from_vec(bytes))
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let Some(batch_reader) = self.batch_reader.as_ref() else {
            for (offset, dst) in ops.iter_mut() {
                self.read_range_into(*offset, dst)?;
            }
            return Ok(());
        };
        if ops.len() == 1 {
            let (offset, dst) = &mut ops[0];
            return self.read_range_into(*offset, dst);
        }
        let mut spans = Vec::with_capacity(ops.len());
        for (offset, dst) in ops.iter() {
            check_storage_range(self.len, *offset, dst.len())?;
            spans.push((*offset, dst.len()));
        }
        let results = batch_reader(&spans)?;
        if results.len() != ops.len() {
            let (offset, _) = ops[0];
            return Err(Error::UnexpectedEof {
                offset,
                needed: u64::try_from(ops.len()).unwrap_or(u64::MAX),
                available: u64::try_from(results.len()).unwrap_or(u64::MAX),
            });
        }
        for ((offset, dst), bytes) in ops.iter_mut().zip(results) {
            if bytes.len() != dst.len() {
                return Err(Error::UnexpectedEof {
                    offset: *offset,
                    needed: u64::try_from(dst.len()).unwrap_or(u64::MAX),
                    available: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                });
            }
            dst.copy_from_slice(&bytes);
        }
        Ok(())
    }

    fn storage_kind(&self) -> &'static str {
        "range_request"
    }
}

/// Point-in-time statistics for [`BlockCacheStorage`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub current_bytes: usize,
    pub entries: usize,
    pub block_size: usize,
    pub max_blocks: usize,
}

/// Default block size for [`BlockCacheStorage::with_defaults`] (1 MiB).
pub const DEFAULT_BLOCK_CACHE_BLOCK_SIZE: usize = 1024 * 1024;
/// Default LRU slot count for [`BlockCacheStorage::with_defaults`].
pub const DEFAULT_BLOCK_CACHE_MAX_BLOCKS: usize = 128;
/// Default front-page metadata prefetch ceiling (1 MiB).
pub const DEFAULT_METADATA_PREFETCH_BYTES: u64 = 1024 * 1024;
/// Hard ceiling for automatic paged block-cache sizing / prefetch (16 MiB).
pub const MAX_PAGE_PREFETCH_BYTES: u64 = 16 * 1024 * 1024;

/// Block-aligned LRU cache for any random-access storage backend.
///
/// This is useful when the underlying storage is remote or has high per-request
/// latency. Reads are rounded out to fixed-size blocks and cached by block
/// number; callers still see the normal [`Storage::read_range`] interface.
pub struct BlockCacheStorage {
    inner: DynStorage,
    block_size: NonZeroUsize,
    max_blocks: NonZeroUsize,
    prefetched_prefix: Option<Arc<[u8]>>,
    state: Mutex<BlockCacheState>,
}

pub(crate) struct BlockLruCore {
    cache: LruCache<u64, Arc<[u8]>>,
    current_bytes: usize,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
}

impl BlockLruCore {
    pub(crate) fn new(max_blocks: NonZeroUsize) -> Self {
        Self {
            cache: LruCache::new(max_blocks),
            current_bytes: 0,
            hits: 0,
            misses: 0,
            inserts: 0,
            evictions: 0,
        }
    }

    pub(crate) fn contains(&self, block_index: u64) -> bool {
        self.cache.contains(&block_index)
    }

    pub(crate) fn get_hit(&mut self, block_index: u64) -> Option<Arc<[u8]>> {
        let block = self.cache.get(&block_index).cloned()?;
        self.hits = self.hits.saturating_add(1);
        Some(block)
    }

    pub(crate) fn record_miss(&mut self) {
        self.misses = self.misses.saturating_add(1);
    }

    pub(crate) fn insert(&mut self, block_index: u64, block: Arc<[u8]>, max_blocks: usize) {
        if let Some(replaced) = self.cache.peek(&block_index) {
            self.current_bytes = self.current_bytes.saturating_sub(replaced.len());
        } else {
            while self.cache.len() >= max_blocks && !self.cache.is_empty() {
                if let Some((_, evicted)) = self.cache.pop_lru() {
                    self.current_bytes = self.current_bytes.saturating_sub(evicted.len());
                    self.evictions = self.evictions.saturating_add(1);
                }
            }
        }
        self.current_bytes = self.current_bytes.saturating_add(block.len());
        self.inserts = self.inserts.saturating_add(1);
        self.cache.put(block_index, block);
    }

    pub(crate) fn stats(&self, block_size: usize, max_blocks: usize) -> BlockCacheStats {
        BlockCacheStats {
            hits: self.hits,
            misses: self.misses,
            inserts: self.inserts,
            evictions: self.evictions,
            current_bytes: self.current_bytes,
            entries: self.cache.len(),
            block_size,
            max_blocks,
        }
    }
}

pub(crate) fn block_fetch_range(
    block_index: u64,
    block_size: usize,
    total_len: u64,
) -> Result<(u64, usize)> {
    let block_start = block_index
        .checked_mul(block_size as u64)
        .ok_or(Error::OffsetOutOfBounds(u64::MAX))?;
    let remaining = total_len.saturating_sub(block_start);
    let read_len = block_size.min(usize::try_from(remaining).unwrap_or(usize::MAX));
    Ok((block_start, read_len))
}

pub(crate) fn compute_block_copy_span(
    block_size: u64,
    block_index: u64,
    block_len: usize,
    offset: u64,
    end: u64,
    last_block: u64,
) -> Result<(usize, usize)> {
    let block_start = block_index
        .checked_mul(block_size)
        .ok_or(Error::OffsetOutOfBounds(offset))?;
    let block_end = block_start
        .checked_add(block_len as u64)
        .ok_or(Error::OffsetOutOfBounds(offset))?;
    let copy_start = offset.max(block_start);
    let expected_end = end.min(block_start.saturating_add(block_size));
    let copy_end = expected_end.min(block_end);
    if copy_end < copy_start || (block_index < last_block && block_end < expected_end) {
        return Err(Error::UnexpectedEof {
            offset: block_end,
            needed: expected_end.saturating_sub(copy_start),
            available: copy_end.saturating_sub(copy_start),
        });
    }
    let src_start =
        usize::try_from(copy_start - block_start).map_err(|_| Error::OffsetOutOfBounds(offset))?;
    let copy_len =
        usize::try_from(copy_end - copy_start).map_err(|_| Error::OffsetOutOfBounds(offset))?;
    Ok((src_start, copy_len))
}

struct BlockCacheState {
    lru: BlockLruCore,
    in_flight: HashMap<u64, Arc<InFlightSignal>>,
}

struct BlockInFlightGuard<'a> {
    storage: &'a BlockCacheStorage,
    block_index: u64,
    signal: &'a InFlightSignal,
}

impl Drop for BlockInFlightGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.storage.state.lock();
        state.in_flight.remove(&self.block_index);
        drop(state);
        self.signal.notify_all();
    }
}

impl BlockCacheStorage {
    /// Create a block cache around an existing storage backend.
    ///
    /// `block_size` and `max_blocks` values of zero are normalized to 1.
    pub fn new(inner: DynStorage, block_size: usize, max_blocks: usize) -> Self {
        Self::new_with_prefix(inner, block_size, max_blocks, None)
    }

    /// Create a block cache seeded with an immutable front-of-file metadata
    /// prefetch covering `0..prefix.len()`.
    pub fn with_prefetched_prefix(
        inner: DynStorage,
        block_size: usize,
        max_blocks: usize,
        prefix: Arc<[u8]>,
    ) -> Self {
        Self::new_with_prefix(inner, block_size, max_blocks, Some(prefix))
    }

    fn new_with_prefix(
        inner: DynStorage,
        block_size: usize,
        max_blocks: usize,
        prefetched_prefix: Option<Arc<[u8]>>,
    ) -> Self {
        let block_size = NonZeroUsize::new(block_size).unwrap_or(NonZeroUsize::MIN);
        let max_blocks = NonZeroUsize::new(max_blocks).unwrap_or(NonZeroUsize::MIN);
        Self {
            inner,
            block_size,
            max_blocks,
            prefetched_prefix,
            state: Mutex::new(BlockCacheState {
                lru: BlockLruCore::new(max_blocks),
                in_flight: HashMap::new(),
            }),
        }
    }

    /// Create a block cache aligned to a file-declared HDF5 page size.
    pub fn with_page_size(inner: DynStorage, page_size: u64, max_blocks: usize) -> Self {
        let clamped = page_size.clamp(1, MAX_PAGE_PREFETCH_BYTES);
        let bs = usize::try_from(clamped).unwrap_or(DEFAULT_BLOCK_CACHE_BLOCK_SIZE);
        Self::new(inner, bs, max_blocks)
    }

    /// Create a block cache with conservative defaults: 1 MiB blocks, 128 slots.
    pub fn with_defaults(inner: DynStorage) -> Self {
        Self::new(
            inner,
            DEFAULT_BLOCK_CACHE_BLOCK_SIZE,
            DEFAULT_BLOCK_CACHE_MAX_BLOCKS,
        )
    }

    /// Configured block size in bytes.
    pub fn block_size(&self) -> usize {
        self.block_size.get()
    }

    fn read_prefix_slice(&self, offset: u64, len: usize) -> Option<(Arc<[u8]>, usize)> {
        let prefix = self.prefetched_prefix.as_ref()?;
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        if end <= prefix.len() {
            Some((Arc::clone(prefix), start))
        } else {
            None
        }
    }

    fn has_any_cached_block(&self, first_block: u64, last_block: u64) -> bool {
        let state = self.state.lock();
        (first_block..=last_block).any(|idx| state.lru.contains(idx))
    }

    /// Return current cache statistics.
    pub fn stats(&self) -> BlockCacheStats {
        let state = self.state.lock();
        state
            .lru
            .stats(self.block_size.get(), self.max_blocks.get())
    }

    fn read_block(&self, block_index: u64) -> Result<Arc<[u8]>> {
        loop {
            let waiter = {
                let mut state = self.state.lock();
                if let Some(block) = state.lru.get_hit(block_index) {
                    return Ok(block);
                }
                if let Some(signal) = state.in_flight.get(&block_index) {
                    Arc::clone(signal)
                } else {
                    state.lru.record_miss();
                    let signal = Arc::new(InFlightSignal::new());
                    state.in_flight.insert(block_index, Arc::clone(&signal));
                    drop(state);

                    let guard = BlockInFlightGuard {
                        storage: self,
                        block_index,
                        signal: &signal,
                    };
                    let block = self.fetch_and_insert_block(block_index);
                    drop(guard);
                    return block;
                }
            };
            waiter.wait();
        }
    }

    fn fetch_and_insert_block(&self, block_index: u64) -> Result<Arc<[u8]>> {
        let (block_start, read_len) =
            block_fetch_range(block_index, self.block_size.get(), self.inner.len())?;
        let bytes = self.inner.read_range(block_start, read_len)?;
        if bytes.len() != read_len {
            return Err(Error::UnexpectedEof {
                offset: block_start,
                needed: read_len as u64,
                available: bytes.len() as u64,
            });
        }
        let block = Arc::<[u8]>::from(bytes.as_ref());

        let mut state = self.state.lock();
        state
            .lru
            .insert(block_index, block.clone(), self.max_blocks.get());
        Ok(block)
    }
}

impl Storage for BlockCacheStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn supports_speculative_peek(&self) -> bool {
        self.inner.supports_speculative_peek()
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        self.inner.prefetch_range(offset, len);
    }

    fn release_range(&self, offset: u64, len: usize) {
        self.inner.release_range(offset, len);
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.inner.filesystem_kind()
    }

    fn storage_medium(&self) -> StorageMedium {
        self.inner.storage_medium()
    }

    fn is_rotational_device(&self) -> Option<bool> {
        self.inner.is_rotational_device()
    }

    fn storage_kind(&self) -> &'static str {
        "block_cache"
    }

    fn is_block_cached(&self) -> bool {
        true
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.inner.file_locking_mode()
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        let end = check_storage_range(self.len(), offset, len)?;
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
        }
        if let Some((prefix, start)) = self.read_prefix_slice(offset, len) {
            return Ok(StorageBuffer::from_arc_bytes(prefix, start, len));
        }

        let block_size = self.block_size.get() as u64;
        let first_block = offset / block_size;
        let last_block = (end - 1) / block_size;

        if first_block == last_block {
            let block = self.read_block(first_block)?;
            let block_start = first_block
                .checked_mul(block_size)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            let start = usize::try_from(offset - block_start)
                .map_err(|_| Error::OffsetOutOfBounds(offset))?;
            return Ok(StorageBuffer::from_arc_bytes(block, start, len));
        }
        // Issue a single contiguous backend read for uncached multi-block spans
        // (such as a single chunk larger than the file-space page size).
        if !self.has_any_cached_block(first_block, last_block) {
            return self.inner.read_range(offset, len);
        }

        let mut output = vec![0u8; len];
        self.copy_blocks_into(offset, end, first_block, last_block, &mut output)?;
        Ok(StorageBuffer::from_vec(output))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let end = check_storage_range(self.len(), offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        if let Some((prefix, start)) = self.read_prefix_slice(offset, dst.len()) {
            dst.copy_from_slice(&prefix[start..start + dst.len()]);
            return Ok(());
        }
        let block_size = self.block_size.get() as u64;
        let first_block = offset / block_size;
        let last_block = (end - 1) / block_size;
        if first_block < last_block && !self.has_any_cached_block(first_block, last_block) {
            return self.inner.read_range_into(offset, dst);
        }
        self.copy_blocks_into(offset, end, first_block, last_block, dst)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        if ops.len() <= 1 {
            for (offset, dst) in ops.iter_mut() {
                self.read_range_into(*offset, dst)?;
            }
            return Ok(());
        }
        let block_size = self.block_size.get() as u64;
        let max_batch = self.max_blocks.get();
        let mut missing_blocks: Vec<u64> = Vec::new();
        {
            let state = self.state.lock();
            for (offset, dst) in ops.iter() {
                if dst.is_empty() || self.read_prefix_slice(*offset, dst.len()).is_some() {
                    continue;
                }
                let end = check_storage_range(self.len(), *offset, dst.len())?;
                let first = *offset / block_size;
                let last = (end - 1) / block_size;
                for bidx in first..=last {
                    if missing_blocks.len() >= max_batch {
                        break;
                    }
                    if !state.lru.contains(bidx)
                        && !state.in_flight.contains_key(&bidx)
                        && !missing_blocks.contains(&bidx)
                    {
                        missing_blocks.push(bidx);
                    }
                }
            }
        }
        if missing_blocks.len() > 1 {
            let mut fetches: Vec<(u64, u64, Vec<u8>)> = Vec::with_capacity(missing_blocks.len());
            for bidx in missing_blocks {
                let (bstart, blen) =
                    block_fetch_range(bidx, self.block_size.get(), self.inner.len())?;
                fetches.push((bidx, bstart, vec![0u8; blen]));
            }
            let mut batch_ops: Vec<(u64, &mut [u8])> = fetches
                .iter_mut()
                .map(|(_, bstart, buf)| (*bstart, buf.as_mut_slice()))
                .collect();
            self.inner.read_ranges_into(&mut batch_ops)?;
            let mut state = self.state.lock();
            for (bidx, _, buf) in fetches {
                state.lru.record_miss();
                state
                    .lru
                    .insert(bidx, Arc::<[u8]>::from(buf), self.max_blocks.get());
            }
        }
        for (offset, dst) in ops.iter_mut() {
            self.read_range_into(*offset, dst)?;
        }
        Ok(())
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        let end = check_storage_range(self.len(), offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        if let Some((prefix, start)) = self.read_prefix_slice(offset, dst.len()) {
            return copy_slice_to_uninit(&prefix[start..start + dst.len()], 0, dst);
        }
        let block_size = self.block_size.get() as u64;
        let first_block = offset / block_size;
        let last_block = (end - 1) / block_size;
        if first_block < last_block && !self.has_any_cached_block(first_block, last_block) {
            return self.inner.read_range_into_uninit(offset, dst);
        }
        let mut written = 0usize;
        for block_index in first_block..=last_block {
            let block = self.read_block(block_index)?;
            let (src_start, copy_len) =
                self.block_copy_span(block_index, block.len(), offset, end, last_block)?;
            // SAFETY: `written + copy_len <= dst.len()` and `src_start + copy_len <= block.len()`
            // because `end <= self.len()`, blocks are non-overlapping, and buffers are distinct.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    block[src_start..src_start + copy_len].as_ptr(),
                    dst[written..written + copy_len].as_mut_ptr().cast::<u8>(),
                    copy_len,
                );
            }
            written += copy_len;
        }
        Self::verify_complete_read(offset, written, dst.len())
    }

    fn file_snapshot(&self) -> Option<io_guard::FileSnapshot> {
        self.inner.file_snapshot()
    }
}

impl BlockCacheStorage {
    fn block_copy_span(
        &self,
        block_index: u64,
        block_len: usize,
        offset: u64,
        end: u64,
        last_block: u64,
    ) -> Result<(usize, usize)> {
        compute_block_copy_span(
            self.block_size.get() as u64,
            block_index,
            block_len,
            offset,
            end,
            last_block,
        )
    }

    fn verify_complete_read(offset: u64, written: usize, expected: usize) -> Result<()> {
        if written != expected {
            return Err(Error::UnexpectedEof {
                offset: offset.saturating_add(written as u64),
                needed: expected as u64,
                available: written as u64,
            });
        }
        Ok(())
    }

    fn copy_blocks_into(
        &self,
        offset: u64,
        end: u64,
        first_block: u64,
        last_block: u64,
        output: &mut [u8],
    ) -> Result<()> {
        let mut written = 0usize;
        for block_index in first_block..=last_block {
            let block = self.read_block(block_index)?;
            let (src_start, copy_len) =
                self.block_copy_span(block_index, block.len(), offset, end, last_block)?;
            output[written..written + copy_len]
                .copy_from_slice(&block[src_start..src_start + copy_len]);
            written += copy_len;
        }
        Self::verify_complete_read(offset, written, output.len())
    }
}

fn copy_slice_to_uninit(src: &[u8], offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
    let start = checked_in_memory_range(src.len(), offset, dst.len())?;
    if !dst.is_empty() {
        // SAFETY: `checked_in_memory_range` proved `start + dst.len() <= src.len()`,
        // and shared/mutable borrows prove `src` and `dst` do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().add(start),
                dst.as_mut_ptr().cast::<u8>(),
                dst.len(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Mutex as StdMutex;

    #[test]
    fn bytes_storage_reads_are_views_of_the_owned_vec() {
        let data: Vec<u8> = (0..=255).collect();
        let base = data.as_ptr();
        let storage = BytesStorage::new(data);
        let buffer = storage.read_range(16, 32).unwrap();
        assert_eq!(buffer.as_ptr(), base.wrapping_add(16));
        assert_eq!(&*buffer, &(16..48).collect::<Vec<u8>>()[..]);
        assert_eq!(StorageBuffer::from_vec(vec![1, 2, 3]).len(), 3);
    }

    #[test]
    fn shared_storage_keeps_the_callers_bytes() {
        let data: Arc<[u8]> = (0..=255).collect::<Vec<u8>>().into();
        let storage = BytesStorage::from_shared(Arc::clone(&data));
        let buffer = storage.read_range(200, 56).unwrap();
        assert_eq!(buffer.as_ptr(), data[200..].as_ptr());
        // The caller's handle, the storage's, and the buffer's.
        assert_eq!(Arc::strong_count(&data), 3);
        drop((storage, buffer));
        assert_eq!(Arc::strong_count(&data), 1);
    }

    #[test]
    fn owner_storage_serves_ranges_of_any_owner() {
        let boxed: Box<[u8]> = vec![7u8; 64].into_boxed_slice();
        let base = boxed.as_ptr();
        let storage = BytesStorage::from_owner(boxed);
        assert_eq!(storage.len(), 64);
        assert_eq!(
            storage.read_range(63, 1).unwrap().as_ptr(),
            base.wrapping_add(63)
        );
        assert_eq!(storage.read_range(64, 0).unwrap().len(), 0);
        assert!(matches!(
            storage.read_range(60, 5),
            Err(Error::UnexpectedEof {
                offset: 60,
                needed: 5,
                available: 4
            })
        ));
        assert!(storage.read_range(u64::MAX, 1).is_err());
    }

    #[test]
    fn shared_buffers_check_their_range() {
        let data: Arc<[u8]> = vec![1u8; 10].into();
        let buffer = StorageBuffer::from_shared(Arc::clone(&data), 4, 6).unwrap();
        assert_eq!(buffer.as_ptr(), data[4..].as_ptr());
        assert!(StorageBuffer::from_shared(Arc::clone(&data), 5, 6).is_err());
        assert!(StorageBuffer::from_shared(Arc::clone(&data), usize::MAX, 2).is_err());
        let owner: Arc<dyn AsRef<[u8]> + Send + Sync> = Arc::new(vec![2u8; 10]);
        let buffer = StorageBuffer::from_shared_owner(Arc::clone(&owner), 10, 0).unwrap();
        assert!(buffer.is_empty());
        assert!(StorageBuffer::from_shared_owner(owner, 11, 0).is_err());
    }

    #[test]
    fn range_request_storage_reads_exact_ranges() {
        let data: Arc<[u8]> = Arc::from((0u8..32).collect::<Vec<_>>());
        let storage = RangeRequestStorage::new(data.len() as u64, {
            let data = data.clone();
            move |offset, len| {
                let start = offset as usize;
                Ok(data[start..start + len].to_vec())
            }
        });

        let bytes = storage.read_range(4, 6).unwrap();
        assert_eq!(bytes.as_ref(), &[4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn range_request_storage_rejects_short_reads() {
        let storage = RangeRequestStorage::new(16, |_offset, _len| Ok(vec![1, 2]));
        let err = match storage.read_range(0, 4) {
            Ok(_) => panic!("short range read should fail"),
            Err(err) => err,
        };
        assert!(matches!(err, Error::UnexpectedEof { .. }));
    }

    #[test]
    fn block_cache_storage_reuses_aligned_blocks() {
        let data: Arc<[u8]> = Arc::from((0u8..64).collect::<Vec<_>>());
        let reads = Arc::new(StdMutex::new(Vec::new()));
        let inner = Arc::new(RangeRequestStorage::new(data.len() as u64, {
            let data = data.clone();
            let reads = reads.clone();
            move |offset, len| {
                reads.lock().unwrap().push((offset, len));
                let start = offset as usize;
                Ok(data[start..start + len].to_vec())
            }
        }));
        let storage = BlockCacheStorage::new(inner, 8, 2);

        assert_eq!(storage.read_range(2, 4).unwrap().as_ref(), &[2, 3, 4, 5]);
        assert_eq!(storage.read_range(4, 2).unwrap().as_ref(), &[4, 5]);
        assert_eq!(
            storage.read_range(6, 6).unwrap().as_ref(),
            &[6, 7, 8, 9, 10, 11]
        );
        assert_eq!(storage.read_range(18, 2).unwrap().as_ref(), &[18, 19]);

        assert_eq!(*reads.lock().unwrap(), vec![(0, 8), (8, 8), (16, 8)]);
        let stats = storage.stats();
        assert_eq!(stats.hits, 2);
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.inserts, 3);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.entries, 2);
    }

    #[test]
    fn block_cache_single_flight_coalesces_concurrent_misses() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let data: Arc<[u8]> = Arc::from((0u8..64).collect::<Vec<_>>());
        let calls = Arc::new(AtomicUsize::new(0));
        let inner = Arc::new(RangeRequestStorage::new(data.len() as u64, {
            let data = data.clone();
            let calls = calls.clone();
            move |offset, len| {
                calls.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(25));
                let start = offset as usize;
                Ok(data[start..start + len].to_vec())
            }
        }));
        let storage = Arc::new(BlockCacheStorage::new(inner, 16, 4));
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let storage = Arc::clone(&storage);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                storage.read_range(4, 8).unwrap().to_vec()
            }));
        }
        for handle in handles {
            assert_eq!(handle.join().unwrap(), vec![4, 5, 6, 7, 8, 9, 10, 11]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(storage.stats().misses, 1);
        assert_eq!(storage.stats().hits, 7);
    }

    #[test]
    fn block_cache_rejects_short_backing_block_on_uninit_and_init_reads() {
        struct ShortBlockStorage {
            declared_len: u64,
            returned_len: usize,
        }

        impl Storage for ShortBlockStorage {
            fn len(&self) -> u64 {
                self.declared_len
            }

            fn read_range(&self, _offset: u64, _len: usize) -> Result<StorageBuffer> {
                Ok(StorageBuffer::from_vec(vec![0xAB; self.returned_len]))
            }
        }

        let inner = Arc::new(ShortBlockStorage {
            declared_len: 16,
            returned_len: 4,
        });
        let cache = BlockCacheStorage::new(inner, 8, 2);
        let mut uninit = vec![MaybeUninit::<u8>::uninit(); 12];
        assert!(matches!(
            cache.read_range_into_uninit(0, &mut uninit),
            Err(Error::UnexpectedEof { .. })
        ));
        let mut init = vec![0u8; 12];
        assert!(matches!(
            cache.read_range_into(0, &mut init),
            Err(Error::UnexpectedEof { .. })
        ));
        assert!(BlockCacheStorage::verify_complete_read(0, 4, 12).is_err());
        assert!(BlockCacheStorage::verify_complete_read(0, 12, 12).is_ok());
    }

    #[test]
    fn normalize_logical_block_size_handles_huge_non_power_of_two() {
        let huge = ((usize::MAX as u64) >> 1) + 2;
        assert_eq!(normalize_logical_block_size(huge, 4096), 64 * 1024);
        for s in [8192u64, 16384, 32768, 65536, 1_048_576] {
            let block = normalize_logical_block_size(s, 4096);
            assert_eq!(direct_pread_cap(block) % block, 0);
            assert!(direct_pread_cap(block) <= 0x7fff_f000usize);
        }
    }

    #[cfg(target_os = "linux")]
    fn test_direct_inner(target: &Path, is_direct: bool) -> (tempfile::TempDir, DirectInner) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(target);
        std::fs::write(&path, b"0123456789abcdef").unwrap();
        let file = Arc::new(open_readonly_shared(&path).unwrap());
        let meta = read_open_metadata(&file, Some(&path)).unwrap();
        let display = path.to_string_lossy().into_owned();
        let lease = global_registry()
            .acquire(meta.file_id, AccessMode::Read, display.clone())
            .unwrap();
        let inner = DirectInner {
            file_slot: DirectFileSlot::Reopenable {
                path,
                inner: RwLock::new((file, None)),
            },
            len: meta.size,
            block_size: 4096,
            buf_align: 4096,
            bounce_bytes: 4096,
            path_display: display,
            snapshot: meta.snapshot,
            filesystem_kind: FilesystemKind::Unknown,
            storage_medium: StorageMedium::Unknown,
            locking_mode: FileLockingMode::None,
            retry_policy: IoRetryPolicy {
                max_retries: 2,
                retry_estale: true,
                ..IoRetryPolicy::default()
            },
            strict_snapshot: false,
            cache_advice: CacheAdvice::Default,
            is_direct: RwLock::new(is_direct),
            bounce_pool: Mutex::new(Vec::new()),
            _access_lease: lease,
        };
        (dir, inner)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_inner_reopen_replaces_fd_and_rejects_replaced_inode() {
        use std::os::fd::AsRawFd;

        let (dir, inner) = test_direct_inner(Path::new("direct.bin"), false);
        let target = dir.path().join("direct.bin");
        let replacement = dir.path().join("replacement.bin");

        let first = inner.file();
        assert!(!inner
            .reopen_with_mode(false, &mut DirectInner::open_direct_file)
            .unwrap());
        let second = inner.file();
        assert!(!Arc::ptr_eq(&first, &second));
        assert!(second.as_raw_fd() >= 0);

        let mut buf = [0u8; 8];
        inner.read_range_into(0, &mut buf).unwrap();
        assert_eq!(&buf, b"01234567");

        std::fs::write(&replacement, b"replaced-inode-data").unwrap();
        std::fs::rename(&replacement, &target).unwrap();
        let err = inner
            .reopen_with_mode(false, &mut DirectInner::open_direct_file)
            .unwrap_err();
        assert!(matches!(
            err,
            io_guard::GuardError::FileModifiedExternally { .. }
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn direct_inner_estale_reopen_einval_and_concurrent_fallback_do_not_deadlock() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // (a) Single-thread ESTALE -> O_DIRECT reopen EINVAL -> buffered fallback.
        let (_dir_a, inner_a) = test_direct_inner(Path::new("direct_a.bin"), true);
        let calls_a = AtomicUsize::new(0);
        let mut buf_a = [0u8; 8];
        inner_a
            .read_range_into_impl(
                0,
                &mut buf_a,
                |ptr, len, off| {
                    if calls_a.fetch_add(1, Ordering::SeqCst) == 0 {
                        Err(std::io::Error::from_raw_os_error(libc::ESTALE))
                    } else {
                        inner_a.pread_once_raw(ptr, len, off)
                    }
                },
                |_path| Err(std::io::Error::from_raw_os_error(libc::EINVAL)),
            )
            .unwrap();
        assert_eq!(&buf_a, b"01234567");
        assert!(!*inner_a.is_direct.read());

        // (b) Concurrent disable_direct_and_fallback() while ESTALE reopen runs
        // must not trigger writer-fairness reader-reentrancy deadlock.
        let (_dir_b, inner_b) = test_direct_inner(Path::new("direct_b.bin"), true);
        let inner_b = Arc::new(inner_b);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let reader = Arc::clone(&inner_b);
        let writer = Arc::clone(&inner_b);
        let t_read = std::thread::spawn(move || {
            let calls = AtomicUsize::new(0);
            let mut buf = [0u8; 8];
            reader
                .read_range_into_impl(
                    0,
                    &mut buf,
                    |ptr, len, off| {
                        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                            Err(std::io::Error::from_raw_os_error(libc::ESTALE))
                        } else {
                            reader.pread_once_raw(ptr, len, off)
                        }
                    },
                    |path| {
                        entered_tx.send(()).unwrap();
                        std::thread::sleep(std::time::Duration::from_millis(25));
                        open_readonly_shared(path)
                    },
                )
                .unwrap();
            done_tx.send(buf).unwrap();
        });
        let t_fallback = std::thread::spawn(move || {
            entered_rx.recv().unwrap();
            writer.disable_direct_and_fallback();
        });
        let buf_b = done_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("concurrent ESTALE reopen and disable_direct_and_fallback deadlocked");
        t_read.join().unwrap();
        t_fallback.join().unwrap();
        assert_eq!(&buf_b, b"01234567");
        assert!(!*inner_b.is_direct.read());
    }

    #[test]
    fn file_storage_read_range_handles_empty_exact_and_eof() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("uninit_read_range.bin");
        let payload: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &payload).unwrap();

        let storage = FileStorage::open(&path).unwrap();
        assert!(storage.read_range(0, 0).unwrap().is_empty());
        assert_eq!(
            storage.read_range(0, payload.len()).unwrap().as_ref(),
            &payload[..]
        );
        assert_eq!(
            storage.read_range(128, 256).unwrap().as_ref(),
            &payload[128..384]
        );
        let Err(err) = storage.read_range(900, 200) else {
            panic!("expected UnexpectedEof");
        };
        assert!(matches!(err, Error::UnexpectedEof { .. }));
    }

    #[test]
    fn block_cache_read_ranges_into_invokes_multi_range_callback_once() {
        let data: Arc<[u8]> = Arc::from((0u8..64).collect::<Vec<_>>());
        let single_calls = Arc::new(StdMutex::new(Vec::<(u64, usize)>::new()));
        let multi_calls = Arc::new(StdMutex::new(Vec::<Vec<(u64, usize)>>::new()));

        let inner = Arc::new(RangeRequestStorage::with_batch_reader(
            data.len() as u64,
            {
                let data = Arc::clone(&data);
                let single_calls = Arc::clone(&single_calls);
                move |offset, len| {
                    single_calls.lock().unwrap().push((offset, len));
                    let start = usize::try_from(offset).unwrap();
                    Ok(data[start..start + len].to_vec())
                }
            },
            {
                let data = Arc::clone(&data);
                let multi_calls = Arc::clone(&multi_calls);
                move |spans| {
                    multi_calls.lock().unwrap().push(spans.to_vec());
                    Ok(spans
                        .iter()
                        .map(|&(off, len)| {
                            let start = usize::try_from(off).unwrap();
                            data[start..start + len].to_vec()
                        })
                        .collect())
                }
            },
        ));
        let cache = BlockCacheStorage::new(inner, 8, 8);

        let mut dst0 = [0u8; 4];
        let mut dst1 = [0u8; 4];
        let mut dst2 = [0u8; 4];
        let mut ops: [(u64, &mut [u8]); 3] =
            [(2, &mut dst0[..]), (18, &mut dst1[..]), (34, &mut dst2[..])];
        cache.read_ranges_into(&mut ops).unwrap();

        assert_eq!(&dst0, &[2, 3, 4, 5]);
        assert_eq!(&dst1, &[18, 19, 20, 21]);
        assert_eq!(&dst2, &[34, 35, 36, 37]);
        assert!(
            single_calls.lock().unwrap().is_empty(),
            "expected zero single-range calls when multi-range callback is configured"
        );
        assert_eq!(
            *multi_calls.lock().unwrap(),
            vec![vec![(0, 8), (16, 8), (32, 8)]]
        );
    }

    #[test]
    fn range_request_storage_read_ranges_into_validates_bounds_and_lengths() {
        let called = Arc::new(StdMutex::new(0usize));
        let storage_oob =
            RangeRequestStorage::with_batch_reader(16, |_off, len| Ok(vec![0u8; len]), {
                let called = Arc::clone(&called);
                move |spans| {
                    *called.lock().unwrap() += 1;
                    Ok(spans.iter().map(|&(_, len)| vec![0u8; len]).collect())
                }
            });
        let mut a = [0u8; 4];
        let mut b = [0u8; 8];
        let mut ops: [(u64, &mut [u8]); 2] = [(0, &mut a[..]), (12, &mut b[..])];
        let err = storage_oob.read_ranges_into(&mut ops).unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }));
        assert_eq!(*called.lock().unwrap(), 0);

        // Wrong vector count -> UnexpectedEof
        let storage_short_vec = RangeRequestStorage::with_batch_reader(
            16,
            |_off, len| Ok(vec![0u8; len]),
            |_spans| Ok(vec![vec![1u8; 4]]),
        );
        let mut c = [0u8; 4];
        let mut d = [0u8; 4];
        let mut ops2: [(u64, &mut [u8]); 2] = [(0, &mut c[..]), (4, &mut d[..])];
        assert!(matches!(
            storage_short_vec.read_ranges_into(&mut ops2),
            Err(Error::UnexpectedEof { .. })
        ));

        // Wrong individual buffer length -> UnexpectedEof
        let storage_short_buf = RangeRequestStorage::with_batch_reader(
            16,
            |_off, len| Ok(vec![0u8; len]),
            |_spans| Ok(vec![vec![1u8; 4], vec![2u8; 2]]),
        );
        let mut e = [0u8; 4];
        let mut f = [0u8; 4];
        let mut ops3: [(u64, &mut [u8]); 2] = [(0, &mut e[..]), (4, &mut f[..])];
        assert!(matches!(
            storage_short_buf.read_ranges_into(&mut ops3),
            Err(Error::UnexpectedEof { .. })
        ));
    }
}
