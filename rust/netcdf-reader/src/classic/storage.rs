use std::fs::File;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use io_guard::{
    FileLockingMode, FileOpenPolicy, FilesystemKind, MmapGuards, PositionalReader, StorageMedium,
};
use memmap2::Mmap;

use crate::error::{Error, Result};

/// Header prefix read on the first pass for range-backed classic opens.
const INITIAL_HEADER_READ: usize = 64 * 1024;
/// Bounded window size when streaming `Range` storage into uninitialized buffers.
#[cfg(any(feature = "netcdf4", feature = "hdf4"))]
const UNINIT_RANGE_CHUNK_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone)]
enum ClassicStorageBacking {
    Bytes(Arc<Vec<u8>>),
    Mmap {
        mmap: Arc<Mmap>,
        guards: Option<Arc<MmapGuards>>,
    },
    File(Arc<PositionalReader>),
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    Range(hdf5_reader::storage::DynStorage),
}

#[derive(Clone)]
pub(crate) struct ClassicStorage {
    backing: ClassicStorageBacking,
    len: u64,
}

#[cfg(feature = "rayon")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ClassicStorageKind {
    Bytes,
    Mmap,
    Range,
}

#[cfg(feature = "rayon")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ClassicParallelReadPolicy {
    pub(crate) min_bytes: usize,
    pub(crate) target_chunk_bytes: usize,
}

#[cfg(feature = "rayon")]
impl ClassicParallelReadPolicy {
    const LOCAL_MIN_BYTES: usize = 32 * 1024 * 1024;
    const LOCAL_TARGET_CHUNK_BYTES: usize = 8 * 1024 * 1024;
    const RANGE_MIN_BYTES: usize = 1024 * 1024;
    const RANGE_TARGET_CHUNK_BYTES: usize = 1024 * 1024;

    fn for_kind(kind: ClassicStorageKind) -> Self {
        match kind {
            ClassicStorageKind::Bytes | ClassicStorageKind::Mmap => Self {
                min_bytes: Self::LOCAL_MIN_BYTES,
                target_chunk_bytes: Self::LOCAL_TARGET_CHUNK_BYTES,
            },
            ClassicStorageKind::Range => Self {
                min_bytes: Self::RANGE_MIN_BYTES,
                target_chunk_bytes: Self::RANGE_TARGET_CHUNK_BYTES,
            },
        }
    }
}

#[derive(Clone)]
pub(crate) enum ClassicBuffer {
    Bytes {
        data: Arc<Vec<u8>>,
        start: usize,
        len: usize,
    },
    Mmap {
        mmap: Arc<Mmap>,
        start: usize,
        len: usize,
    },
    Owned(Vec<u8>),
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    Range(hdf5_reader::StorageBuffer),
}

impl ClassicStorage {
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Self {
        let len = bytes.len() as u64;
        Self {
            backing: ClassicStorageBacking::Bytes(Arc::new(bytes)),
            len,
        }
    }

    pub(crate) fn from_mmap(mmap: Mmap) -> Self {
        let len = mmap.len() as u64;
        Self {
            backing: ClassicStorageBacking::Mmap {
                mmap: Arc::new(mmap),
                guards: None,
            },
            len,
        }
    }

    pub(crate) fn from_mmap_with_guards(mmap: Mmap, guards: MmapGuards) -> Self {
        let len = mmap.len() as u64;
        Self {
            backing: ClassicStorageBacking::Mmap {
                mmap: Arc::new(mmap),
                guards: Some(Arc::new(guards)),
            },
            len,
        }
    }

    pub(crate) fn from_file_with_policy(
        file: File,
        path: Option<&Path>,
        policy: FileOpenPolicy,
    ) -> Result<Self> {
        let reader = PositionalReader::from_file(file, path, policy)?;
        let len = reader.len();
        Ok(Self {
            backing: ClassicStorageBacking::File(Arc::new(reader)),
            len,
        })
    }

    pub(crate) fn filesystem_kind(&self) -> FilesystemKind {
        match &self.backing {
            ClassicStorageBacking::Bytes(_) => FilesystemKind::Unknown,
            ClassicStorageBacking::Mmap { guards, .. } => guards
                .as_ref()
                .map_or(FilesystemKind::Unknown, |g| g.filesystem_kind),
            ClassicStorageBacking::File(reader) => reader.filesystem_kind(),
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => storage.filesystem_kind(),
        }
    }

    pub(crate) fn storage_medium(&self) -> StorageMedium {
        match &self.backing {
            ClassicStorageBacking::Bytes(_) => StorageMedium::Unknown,
            ClassicStorageBacking::Mmap { guards, .. } => guards
                .as_ref()
                .map_or(StorageMedium::Unknown, |g| g.storage_medium),
            ClassicStorageBacking::File(reader) => reader.storage_medium(),
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => storage.storage_medium(),
        }
    }

    pub(crate) fn is_rotational_device(&self) -> Option<bool> {
        self.storage_medium().is_rotational()
    }

    pub(crate) fn storage_kind(&self) -> &'static str {
        match &self.backing {
            ClassicStorageBacking::Bytes(_) => "bytes",
            ClassicStorageBacking::Mmap { .. } => "mmap",
            ClassicStorageBacking::File(_) => "file",
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => storage.storage_kind(),
        }
    }

    pub(crate) fn file_locking_mode(&self) -> FileLockingMode {
        match &self.backing {
            ClassicStorageBacking::Bytes(_) => FileLockingMode::None,
            ClassicStorageBacking::Mmap { guards, .. } => guards
                .as_ref()
                .map_or(FileLockingMode::None, |g| g.locking_mode),
            ClassicStorageBacking::File(reader) => reader.file_locking_mode(),
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => storage.file_locking_mode(),
        }
    }

    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub(crate) fn from_range(storage: hdf5_reader::storage::DynStorage) -> Self {
        let len = storage.len();
        Self {
            backing: ClassicStorageBacking::Range(storage),
            len,
        }
    }

    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// Borrow the full backing byte slice directly for in-memory or mmap storage,
    /// avoiding per-record `Arc` clones and temporary buffers on hot loops.
    pub(crate) fn as_bytes(&self) -> Option<&[u8]> {
        match &self.backing {
            ClassicStorageBacking::Bytes(data) => Some(data.as_slice()),
            ClassicStorageBacking::Mmap { mmap, .. } => Some(mmap.as_ref()),
            ClassicStorageBacking::File(_) => None,
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(_) => None,
        }
    }

    #[cfg(feature = "rayon")]
    pub(crate) fn kind(&self) -> ClassicStorageKind {
        match &self.backing {
            ClassicStorageBacking::Bytes(_) => ClassicStorageKind::Bytes,
            ClassicStorageBacking::Mmap { .. } => ClassicStorageKind::Mmap,
            ClassicStorageBacking::File(_) => ClassicStorageKind::Range,
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(_) => ClassicStorageKind::Range,
        }
    }

    #[cfg(feature = "rayon")]
    pub(crate) fn parallel_read_policy(&self) -> ClassicParallelReadPolicy {
        ClassicParallelReadPolicy::for_kind(self.kind())
    }

    /// Returns `true` when backed by a dynamic `Storage` implementation (such as
    /// `HttpRangeStorage`) that manages its own internal multi-range concurrency.
    pub(crate) fn is_range_backing(&self) -> bool {
        #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
        {
            matches!(self.backing, ClassicStorageBacking::Range(_))
        }
        #[cfg(not(any(feature = "netcdf4", feature = "hdf4")))]
        {
            false
        }
    }

    pub(crate) fn initial_header_len(&self) -> usize {
        usize::try_from(self.len.min(INITIAL_HEADER_READ as u64)).unwrap_or(INITIAL_HEADER_READ)
    }

    fn check_range(&self, offset: u64, len: usize) -> Result<()> {
        let needed = u64::try_from(len)
            .map_err(|_| Error::InvalidData("classic range length exceeds u64".to_string()))?;
        let end = offset
            .checked_add(needed)
            .ok_or_else(|| Error::InvalidData("classic byte range exceeds u64".to_string()))?;
        if end > self.len {
            if let ClassicStorageBacking::File(reader) = &self.backing {
                reader.verify_snapshot_after_eof()?;
            }
            return Err(Error::UnexpectedEof {
                offset,
                needed,
                available: self.len.saturating_sub(offset),
            });
        }
        Ok(())
    }

    pub(crate) fn read_range(&self, offset: u64, len: usize) -> Result<ClassicBuffer> {
        self.check_range(offset, len)?;

        match &self.backing {
            ClassicStorageBacking::Bytes(data) => {
                let start = usize::try_from(offset).map_err(|_| {
                    Error::InvalidData("classic byte offset exceeds platform usize".to_string())
                })?;
                Ok(ClassicBuffer::Bytes {
                    data: data.clone(),
                    start,
                    len,
                })
            }
            ClassicStorageBacking::Mmap { mmap, .. } => {
                let start = usize::try_from(offset).map_err(|_| {
                    Error::InvalidData("classic byte offset exceeds platform usize".to_string())
                })?;
                Ok(ClassicBuffer::Mmap {
                    mmap: mmap.clone(),
                    start,
                    len,
                })
            }
            ClassicStorageBacking::File(reader) => {
                let mut buf = Vec::new();
                buf.try_reserve_exact(len).map_err(|_| {
                    Error::InvalidData(format!(
                        "cannot allocate {len} bytes for classic range read"
                    ))
                })?;
                if len > 0 {
                    let spare = buf.spare_capacity_mut().get_mut(..len).ok_or_else(|| {
                        Error::InvalidData("classic range buffer reservation too small".into())
                    })?;
                    reader.read_exact_at_uninit(offset, spare)?;
                    // SAFETY: `read_exact_at_uninit` filled all `len` bytes on `Ok(())`.
                    unsafe { buf.set_len(len) };
                }
                Ok(ClassicBuffer::Owned(buf))
            }
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => {
                Ok(ClassicBuffer::Range(storage.read_range(offset, len)?))
            }
        }
    }

    /// Read `dst.len()` bytes starting at `offset` directly into an initialized
    /// caller buffer without allocating a temporary raw buffer.
    pub(crate) fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let len = dst.len();
        self.check_range(offset, len)?;
        if len == 0 {
            return Ok(());
        }

        match &self.backing {
            ClassicStorageBacking::Bytes(data) => {
                let start = usize::try_from(offset).map_err(|_| {
                    Error::InvalidData("classic byte offset exceeds platform usize".to_string())
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    Error::InvalidData("classic byte range exceeds platform usize".to_string())
                })?;
                let src = data.get(start..end).ok_or_else(|| Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: data.len().saturating_sub(start) as u64,
                })?;
                dst.copy_from_slice(src);
                Ok(())
            }
            ClassicStorageBacking::Mmap { mmap, .. } => {
                let start = usize::try_from(offset).map_err(|_| {
                    Error::InvalidData("classic byte offset exceeds platform usize".to_string())
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    Error::InvalidData("classic byte range exceeds platform usize".to_string())
                })?;
                let src = mmap.get(start..end).ok_or_else(|| Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: mmap.len().saturating_sub(start) as u64,
                })?;
                dst.copy_from_slice(src);
                Ok(())
            }
            ClassicStorageBacking::File(reader) => {
                reader.read_exact_at(offset, dst)?;
                Ok(())
            }
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => {
                storage.read_range_into(offset, dst)?;
                Ok(())
            }
        }
    }

    /// Read multiple `(offset, dst)` ranges, using batched `preadv` on Unix
    /// file storage or delegating to `Storage::read_ranges_into` on range storage.
    pub(crate) fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        for (offset, dst) in ops.iter() {
            self.check_range(*offset, dst.len())?;
        }
        match &self.backing {
            ClassicStorageBacking::File(reader) => {
                reader.read_ranges_into(ops)?;
                Ok(())
            }
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => {
                storage.read_ranges_into(ops)?;
                Ok(())
            }
            ClassicStorageBacking::Bytes(_) | ClassicStorageBacking::Mmap { .. } => {
                for (offset, dst) in ops.iter_mut() {
                    self.read_range_into(*offset, dst)?;
                }
                Ok(())
            }
        }
    }

    /// Read `dst.len()` bytes starting at `offset` into an uninitialized buffer,
    /// avoiding both full-array zero-fill and full-size temporary buffers.
    pub(crate) fn read_range_into_uninit(
        &self,
        offset: u64,
        dst: &mut [MaybeUninit<u8>],
    ) -> Result<()> {
        let len = dst.len();
        self.check_range(offset, len)?;
        if len == 0 {
            return Ok(());
        }

        match &self.backing {
            ClassicStorageBacking::Bytes(_) | ClassicStorageBacking::Mmap { .. } => {
                let src = self.as_bytes().unwrap_or_default();
                let start = usize::try_from(offset).map_err(|_| {
                    Error::InvalidData("classic byte offset exceeds platform usize".to_string())
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    Error::InvalidData("classic byte range exceeds platform usize".to_string())
                })?;
                let slice = src.get(start..end).ok_or_else(|| Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: src.len().saturating_sub(start) as u64,
                })?;
                // SAFETY: `slice` holds `len` readable bytes and `dst` holds `len`
                // non-overlapping writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        slice.as_ptr(),
                        dst.as_mut_ptr().cast::<u8>(),
                        len,
                    );
                }
                Ok(())
            }
            ClassicStorageBacking::File(reader) => {
                reader.read_exact_at_uninit(offset, dst)?;
                Ok(())
            }
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicStorageBacking::Range(storage) => {
                let mut pos = offset;
                let mut rem = dst;
                while !rem.is_empty() {
                    let chunk = rem.len().min(UNINIT_RANGE_CHUNK_BYTES);
                    let buf = storage.read_range(pos, chunk)?;
                    let bytes = buf.as_ref();
                    if bytes.len() < chunk {
                        return Err(Error::UnexpectedEof {
                            offset: pos,
                            needed: chunk as u64,
                            available: bytes.len() as u64,
                        });
                    }
                    // SAFETY: `bytes` has `chunk` readable bytes and `rem` has
                    // `chunk` non-overlapping writable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            rem.as_mut_ptr().cast::<u8>(),
                            chunk,
                        );
                    }
                    pos = pos.saturating_add(chunk as u64);
                    rem = rem.get_mut(chunk..).unwrap_or_default();
                }
                Ok(())
            }
        }
    }

    pub(crate) fn read_header_prefix(&self, len: usize) -> Result<ClassicBuffer> {
        let capped = len.min(usize::try_from(self.len).unwrap_or(usize::MAX));
        self.read_range(0, capped)
    }
}

impl ClassicBuffer {
    pub(crate) fn len(&self) -> usize {
        match self {
            ClassicBuffer::Bytes { len, .. } | ClassicBuffer::Mmap { len, .. } => *len,
            ClassicBuffer::Owned(buffer) => buffer.len(),
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicBuffer::Range(buffer) => buffer.len(),
        }
    }
}

impl AsRef<[u8]> for ClassicBuffer {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Deref for ClassicBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        match self {
            ClassicBuffer::Bytes { data, start, len } => &data[*start..*start + *len],
            ClassicBuffer::Mmap { mmap, start, len } => &mmap[*start..*start + *len],
            ClassicBuffer::Owned(buffer) => buffer.as_slice(),
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            ClassicBuffer::Range(buffer) => buffer.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_bytes_are_served_in_place() {
        let bytes = vec![1, 2, 3, 4];
        let start = bytes.as_ptr();
        let storage = ClassicStorage::from_bytes(bytes);
        assert_eq!(storage.read_range(0, 4).unwrap().as_ptr(), start);
    }

    #[test]
    fn read_range_into_and_uninit_match_bytes_and_file() {
        use std::io::Write;

        let payload: Vec<u8> = (0..5000).map(|i| (i * 31 + 7) as u8).collect();
        let mem = ClassicStorage::from_bytes(payload.clone());

        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&payload).unwrap();
        tmp.flush().unwrap();
        let file = tmp.reopen().unwrap();
        let disk = ClassicStorage::from_file_with_policy(
            file,
            Some(tmp.path()),
            FileOpenPolicy::default(),
        )
        .unwrap();

        for storage in [mem, disk] {
            let mut dst = vec![0u8; 1024];
            storage.read_range_into(123, &mut dst).unwrap();
            assert_eq!(dst, payload[123..1147]);

            let mut uninit = vec![MaybeUninit::<u8>::uninit(); 1024];
            storage.read_range_into_uninit(123, &mut uninit).unwrap();
            let got: Vec<u8> = uninit
                .iter()
                // SAFETY: `read_range_into_uninit` filled all slots on `Ok(())`.
                .map(|b| unsafe { b.assume_init() })
                .collect();
            assert_eq!(got, payload[123..1147]);
        }
    }
}
