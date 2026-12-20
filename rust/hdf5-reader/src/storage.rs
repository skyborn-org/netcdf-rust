use std::collections::HashMap;
use std::fs::File;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

use io_guard::{FileLockingMode, FileOpenPolicy, FilesystemKind, MmapGuards, PositionalReader};
use lru::LruCache;
use memmap2::Mmap;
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

    /// Whether [`Storage::read_range`] returns a zero-copy view over already
    /// mapped or in-memory bytes without allocating a fresh buffer.
    fn is_zero_copy(&self) -> bool {
        false
    }

    /// Advisory hint that `offset..offset+len` will be read soon.
    ///
    /// Implemented on Linux for [`MmapStorage`] (`MADV_WILLNEED`) and
    /// [`FileStorage`] (`POSIX_FADV_WILLNEED`); compile-time no-op elsewhere.
    fn prefetch_range(&self, _offset: u64, _len: usize) {}

    /// Advisory hint that cached pages for `offset..offset+len` may be dropped.
    ///
    /// Implemented on Linux for [`MmapStorage`] (`MADV_DONTNEED`) and
    /// [`FileStorage`] (`POSIX_FADV_DONTNEED`); compile-time no-op elsewhere.
    fn release_range(&self, _offset: u64, _len: usize) {}

    /// Classified filesystem backing this storage, if file-backed.
    fn filesystem_kind(&self) -> FilesystemKind {
        FilesystemKind::Unknown
    }

    /// Stable lowercase label identifying this storage backend.
    fn storage_kind(&self) -> &'static str {
        "custom"
    }

    /// Active advisory file-locking mode, if applicable.
    fn file_locking_mode(&self) -> FileLockingMode {
        FileLockingMode::None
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

    fn is_zero_copy(&self) -> bool {
        self.inner.is_zero_copy()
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

    fn storage_kind(&self) -> &'static str {
        self.inner.storage_kind()
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.inner.file_locking_mode()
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

fn check_storage_range(total_len: u64, offset: u64, len: usize) -> Result<u64> {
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

    fn storage_kind(&self) -> &'static str {
        "bytes"
    }
}

/// In-memory storage backed by a read-only memory map.
pub struct MmapStorage {
    mmap: Arc<Mmap>,
    guards: Option<MmapGuards>,
}

impl MmapStorage {
    pub fn new(mmap: Mmap) -> Self {
        Self {
            mmap: Arc::new(mmap),
            guards: None,
        }
    }

    /// Wrap a read-only memory map with process-local access and optional lock guards.
    pub fn with_guards(mmap: Mmap, guards: MmapGuards) -> Self {
        Self {
            mmap: Arc::new(mmap),
            guards: Some(guards),
        }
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

    fn prefetch_range(&self, offset: u64, len: usize) {
        #[cfg(target_os = "linux")]
        advise_mmap(&self.mmap, offset, len, libc::MADV_WILLNEED);
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    fn release_range(&self, offset: u64, len: usize) {
        #[cfg(target_os = "linux")]
        advise_mmap(&self.mmap, offset, len, libc::MADV_DONTNEED);
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.guards
            .as_ref()
            .map_or(FilesystemKind::Unknown, |g| g.filesystem_kind)
    }

    fn storage_kind(&self) -> &'static str {
        "mmap"
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.guards
            .as_ref()
            .map_or(FileLockingMode::None, |g| g.locking_mode)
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
}

impl Storage for FileStorage {
    fn len(&self) -> u64 {
        self.reader.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        if let Err(err) = check_storage_range(self.reader.len(), offset, len) {
            self.reader.verify_snapshot_after_eof()?;
            return Err(err);
        }
        let mut buf = vec![0u8; len];
        self.reader.read_exact_at(offset, &mut buf)?;
        Ok(StorageBuffer::from_vec(buf))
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

    fn prefetch_range(&self, offset: u64, len: usize) {
        #[cfg(target_os = "linux")]
        {
            let file = self.reader.file();
            advise_file(
                file.as_ref(),
                self.reader.len(),
                offset,
                len,
                libc::POSIX_FADV_WILLNEED,
            );
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    fn release_range(&self, offset: u64, len: usize) {
        #[cfg(target_os = "linux")]
        {
            let file = self.reader.file();
            advise_file(
                file.as_ref(),
                self.reader.len(),
                offset,
                len,
                libc::POSIX_FADV_DONTNEED,
            );
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.reader.filesystem_kind()
    }

    fn storage_kind(&self) -> &'static str {
        "file"
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.reader.file_locking_mode()
    }
}

#[cfg(target_os = "linux")]
fn page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the OS page size.
        let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(value)
            .ok()
            .filter(|&v| v > 0)
            .unwrap_or(4096)
    })
}

#[cfg(target_os = "linux")]
fn advise_mmap(mmap: &Mmap, offset: u64, len: usize, advice: libc::c_int) {
    if len == 0 {
        return;
    }
    let Ok(start) = usize::try_from(offset) else {
        return;
    };
    let total = mmap.len();
    if start >= total {
        return;
    }
    let Some(end) = start.checked_add(len).map(|e| e.min(total)) else {
        return;
    };
    let page = page_size();
    let aligned_start = start & !(page.saturating_sub(1));
    let aligned_len = end.saturating_sub(aligned_start);
    if aligned_len == 0 {
        return;
    }
    // SAFETY: `aligned_start` is page-aligned and `aligned_start + aligned_len <= mmap.len()`
    // within a live read-only mapping; `madvise` hints are advisory and do not mutate memory.
    unsafe {
        let ptr = mmap
            .as_ptr()
            .add(aligned_start)
            .cast_mut()
            .cast::<libc::c_void>();
        let _ = libc::madvise(ptr, aligned_len, advice);
    }
}

#[cfg(target_os = "linux")]
fn advise_file(file: &File, total_len: u64, offset: u64, len: usize, advice: libc::c_int) {
    use std::os::fd::AsRawFd;

    if len == 0 || offset >= total_len {
        return;
    }
    let clamped_len = u64::try_from(len)
        .unwrap_or(u64::MAX)
        .min(total_len.saturating_sub(offset));
    let (Ok(off), Ok(adv_len)) = (
        libc::off_t::try_from(offset),
        libc::off_t::try_from(clamped_len),
    ) else {
        return;
    };
    if adv_len == 0 {
        return;
    }
    // SAFETY: `file` owns a live descriptor and `posix_fadvise` is purely advisory.
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), off, adv_len, advice);
    }
}

/// Storage backed by a caller-provided byte-range reader.
///
/// This is intended for HTTP range requests, S3/object-store clients, or other
/// remote sources that can return exactly the requested byte range.
pub struct RangeRequestStorage {
    len: u64,
    reader: Arc<RangeReader>,
}

type RangeReader = dyn Fn(u64, usize) -> Result<Vec<u8>> + Send + Sync;

impl RangeRequestStorage {
    /// Create a storage backend from a total length and a range reader.
    pub fn new<F>(len: u64, reader: F) -> Self
    where
        F: Fn(u64, usize) -> Result<Vec<u8>> + Send + Sync + 'static,
    {
        Self {
            len,
            reader: Arc::new(reader),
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
                needed: len as u64,
                available: bytes.len() as u64,
            });
        }
        Ok(StorageBuffer::from_vec(bytes))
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

/// Block-aligned LRU cache for any random-access storage backend.
///
/// This is useful when the underlying storage is remote or has high per-request
/// latency. Reads are rounded out to fixed-size blocks and cached by block
/// number; callers still see the normal [`Storage::read_range`] interface.
pub struct BlockCacheStorage {
    inner: DynStorage,
    block_size: NonZeroUsize,
    max_blocks: NonZeroUsize,
    state: Mutex<BlockCacheState>,
}

struct BlockCacheState {
    cache: LruCache<u64, Arc<[u8]>>,
    in_flight: HashMap<u64, Arc<InFlightSignal>>,
    current_bytes: usize,
    hits: u64,
    misses: u64,
    inserts: u64,
    evictions: u64,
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
        let block_size = NonZeroUsize::new(block_size).unwrap_or(NonZeroUsize::MIN);
        let max_blocks = NonZeroUsize::new(max_blocks).unwrap_or(NonZeroUsize::MIN);
        Self {
            inner,
            block_size,
            max_blocks,
            state: Mutex::new(BlockCacheState {
                cache: LruCache::new(max_blocks),
                in_flight: HashMap::new(),
                current_bytes: 0,
                hits: 0,
                misses: 0,
                inserts: 0,
                evictions: 0,
            }),
        }
    }

    /// Create a block cache with conservative defaults: 1 MiB blocks, 128 slots.
    pub fn with_defaults(inner: DynStorage) -> Self {
        Self::new(inner, 1024 * 1024, 128)
    }

    /// Return current cache statistics.
    pub fn stats(&self) -> BlockCacheStats {
        let state = self.state.lock();
        BlockCacheStats {
            hits: state.hits,
            misses: state.misses,
            inserts: state.inserts,
            evictions: state.evictions,
            current_bytes: state.current_bytes,
            entries: state.cache.len(),
            block_size: self.block_size.get(),
            max_blocks: self.max_blocks.get(),
        }
    }

    fn read_block(&self, block_index: u64) -> Result<Arc<[u8]>> {
        loop {
            let waiter = {
                let mut state = self.state.lock();
                if let Some(block) = state.cache.get(&block_index).cloned() {
                    state.hits += 1;
                    return Ok(block);
                }
                if let Some(signal) = state.in_flight.get(&block_index) {
                    Arc::clone(signal)
                } else {
                    state.misses += 1;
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
        let block_size = self.block_size.get();
        let block_start = block_index
            .checked_mul(block_size as u64)
            .ok_or(Error::OffsetOutOfBounds(u64::MAX))?;
        let remaining = self.inner.len().saturating_sub(block_start);
        let read_len = block_size.min(usize::try_from(remaining).unwrap_or(usize::MAX));
        let bytes = self.inner.read_range(block_start, read_len)?;
        let block = Arc::<[u8]>::from(bytes.as_ref());

        let mut state = self.state.lock();
        if let Some(replaced) = state.cache.peek(&block_index) {
            state.current_bytes = state.current_bytes.saturating_sub(replaced.len());
        } else {
            while state.cache.len() >= self.max_blocks.get() && !state.cache.is_empty() {
                if let Some((_, evicted)) = state.cache.pop_lru() {
                    state.current_bytes = state.current_bytes.saturating_sub(evicted.len());
                    state.evictions += 1;
                }
            }
        }

        state.current_bytes += block.len();
        state.inserts += 1;
        state.cache.put(block_index, block.clone());
        Ok(block)
    }
}

impl Storage for BlockCacheStorage {
    fn len(&self) -> u64 {
        self.inner.len()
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

    fn storage_kind(&self) -> &'static str {
        "block_cache"
    }

    fn file_locking_mode(&self) -> FileLockingMode {
        self.inner.file_locking_mode()
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        let end = check_storage_range(self.len(), offset, len)?;
        if len == 0 {
            return Ok(StorageBuffer::from_vec(Vec::new()));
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

        let mut output = vec![0u8; len];
        self.copy_blocks_into(offset, end, first_block, last_block, &mut output)?;
        Ok(StorageBuffer::from_vec(output))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let end = check_storage_range(self.len(), offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        let block_size = self.block_size.get() as u64;
        let first_block = offset / block_size;
        let last_block = (end - 1) / block_size;
        self.copy_blocks_into(offset, end, first_block, last_block, dst)
    }

    fn read_range_into_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        let end = check_storage_range(self.len(), offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        let block_size = self.block_size.get() as u64;
        let first_block = offset / block_size;
        let last_block = (end - 1) / block_size;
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
        let block_size = self.block_size.get() as u64;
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
        let src_start = usize::try_from(copy_start - block_start)
            .map_err(|_| Error::OffsetOutOfBounds(offset))?;
        let copy_len =
            usize::try_from(copy_end - copy_start).map_err(|_| Error::OffsetOutOfBounds(offset))?;
        Ok((src_start, copy_len))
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
}
