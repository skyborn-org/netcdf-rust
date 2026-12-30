//! Pure-Rust NetCDF file reader.
//!
//! Supports:
//! - **CDF-1** (classic): `CDF\x01` magic
//! - **CDF-2** (64-bit offset): `CDF\x02` magic
//! - **CDF-5** (64-bit data): `CDF\x05` magic
//! - **NetCDF-4** (HDF5-backed): `\x89HDF\r\n\x1a\n` magic (requires `netcdf4` feature)
//!
//! PnetCDF-produced CDF-1/2/5 files are supported as files. NetCDF-C files
//! created through parallel NetCDF-4/HDF5 APIs are supported when the final
//! HDF5 file uses supported HDF5 features. This crate does not implement
//! MPI communicators, `nc_open_par`, `nc_create_par`, collective/independent
//! access modes, PnetCDF subfiling, or write APIs.
//!
//! # Example
//!
//! ```no_run
//! use netcdf_reader::NcFile;
//!
//! let file = NcFile::open("example.nc").unwrap();
//! println!("format: {:?}", file.format());
//! for var in file.variables().unwrap() {
//!     println!("  variable: {} shape={:?}", var.name(), var.shape());
//! }
//! ```

#[cfg(feature = "archive")]
pub mod archive;
pub mod batch;
pub mod catalog;
pub mod classic;
pub mod diff;
pub mod error;
mod json;
pub mod manifest;
pub mod masked;
pub mod scatter;
mod text;
pub mod types;
pub mod unpack;

#[cfg(feature = "hdf4")]
pub mod hdf4;
#[cfg(feature = "netcdf4")]
pub mod nc4;
#[cfg(feature = "remote")]
pub mod remote;
#[cfg(feature = "netcdf4")]
pub mod user_defined;

#[cfg(feature = "cf")]
pub mod cf;

pub use batch::{
    Batch, BatchPolicy, BatchSelection, BatchValue, ReadRequest, RequestId,
    DEFAULT_BATCH_MAX_MEMORY_BYTES,
};
pub use error::{Error, Result};
#[cfg(feature = "netcdf4")]
pub use hdf5_reader::error as hdf5_error;
#[cfg(feature = "netcdf4")]
pub use hdf5_reader::filters::{
    format_filter_id, registered_filter_name, supported_filters, FilterCapability, FilterRegistry,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_reader::messages::filter_pipeline::FilterDescription;
#[cfg(any(feature = "netcdf4", feature = "hdf4"))]
pub use hdf5_reader::storage::DynStorage;
#[cfg(any(feature = "netcdf4", feature = "hdf4"))]
pub use hdf5_reader::SecurityLimits;
#[cfg(feature = "netcdf4")]
pub use hdf5_reader::{
    block_on, decoupled_coalesce_bounds, global_shared_chunk_cache, normalize_logical_block_size,
    plan_coalesced_ranges, run_bounded_prefetch_pipeline, scatter_coalesced_group, spawn_async,
    AsyncBlockCacheStorage, AsyncRangeRequestStorage, AsyncStorage, AsyncToSyncStorage,
    BlockCacheStats, BlockCacheStorage, BoundedJoin, BoxFuture, BytesStorage, ChunkCacheAutoPolicy,
    ChunkCacheConfig, ChunkCacheStats, ChunkManifest, ChunkSlicePlan, CoalescePolicy,
    CoalescedGroup, CoalescedSlice, Dataset, DatasetChunk, DatasetChunkIterator, DirectFileStorage,
    DynAsyncStorage, ExternalFileResolver, ExternalLinkResolver, FileStorage,
    FilesystemExternalFileResolver, FilesystemExternalLinkResolver, HeaderCacheStats,
    ManifestLayout, PrefetchedSpan, RangeRequestStorage, RawChunkBatch, SharedChunkCache,
    SharedChunkCacheConfig, SharedChunkCacheStats, SharedFileIdentity, Storage, StorageBuffer,
    SyncToAsyncStorage, ZarrCodec, ZarrCodecValue, ZarrFilterMapping,
    DEFAULT_CACHE_SLOT_MULTIPLIER, DEFAULT_CHUNK_CACHE_PREEMPTION, DEFAULT_COALESCE_MAX_GAP_BYTES,
    DEFAULT_COALESCE_MAX_SPAN_BYTES, DEFAULT_DIRECT_BOUNCE_BYTES, DEFAULT_MIN_AUTO_CACHE_SLOTS,
    DEFAULT_SHARED_CHUNK_CACHE_BYTES, DEFAULT_SHARED_CHUNK_CACHE_SLOTS,
};
#[cfg(all(feature = "hdf4", not(feature = "netcdf4")))]
pub use hdf5_reader::{BytesStorage, FileStorage, Storage, StorageBuffer};
pub use io_guard::{
    detect_storage_medium, global_registry, recommend_io_concurrency_for_medium, AccessMode,
    CacheAdvice, ConsistencyPolicy, FileAccessLease, FileAccessRegistry, FileId, FileLockingMode,
    FileOpenPolicy, FileSnapshot, FilesystemKind, GuardError, IoRetryPolicy, OfflineStoragePolicy,
    ResolvedStorageKind, StorageMedium,
};
pub use manifest::{
    NcChunkManifest, NcManifestChunk, NcManifestFilter, NcManifestLayout, NcRawChunkBatch,
};
#[cfg(feature = "netcdf4")]
pub use nc4::types::{complex_compound_kind, ComplexKind};
#[cfg(feature = "remote")]
pub use netcdf_dap;
#[cfg(feature = "remote")]
pub use netcdf_dap::transport::{AuthConfig, HttpClientConfig, RetryPolicy};
#[cfg(feature = "archive")]
pub use netcdf_nczarr;
#[cfg(feature = "remote")]
pub use remote::{
    HttpRangeConfig, HttpRangeStorage, RemoteIoStats, DEFAULT_REMOTE_BLOCK_SIZE,
    DEFAULT_REMOTE_MAX_BLOCKS,
};
pub use types::*;
pub use unpack::UnpackDtype;
#[cfg(feature = "netcdf4")]
pub use user_defined::{
    NcArrayValue, NcCompoundFieldView, NcCompoundValueField, NcEnumValue, NcValue, NcValueView,
};

#[cfg(feature = "archive")]
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use ndarray::ArrayD;
#[cfg(feature = "rayon")]
use rayon::ThreadPool;

/// Trait alias for types readable from both classic and NetCDF-4 files.
///
/// This unifies `classic::data::NcReadType` (for CDF-1/2/5) and
/// `hdf5_reader::H5Type` (for NetCDF-4/HDF5) so that `NcFile::read_variable`
/// works across all formats with a single type parameter.
#[cfg(feature = "netcdf4")]
pub trait NcReadable: classic::data::NcReadType + hdf5_reader::H5Type {}
#[cfg(feature = "netcdf4")]
impl<T: classic::data::NcReadType + hdf5_reader::H5Type> NcReadable for T {}

#[cfg(not(feature = "netcdf4"))]
pub trait NcReadable: classic::data::NcReadType {}
#[cfg(not(feature = "netcdf4"))]
impl<T: classic::data::NcReadType> NcReadable for T {}

/// An opened NetCDF file.
pub struct NcFile {
    format: NcFormat,
    inner: NcFileInner,
}

#[cfg_attr(
    any(feature = "netcdf4", feature = "hdf4"),
    expect(
        clippy::large_enum_variant,
        reason = "classic handle is kept inline to avoid an extra allocation on open"
    )
)]
enum NcFileInner {
    Classic(classic::ClassicFile),
    #[cfg(feature = "netcdf4")]
    Nc4(Box<nc4::Nc4File>),
    #[cfg(feature = "hdf4")]
    Hdf4(Box<hdf4::Hdf4File>),
}

/// HDF4 file magic bytes: `\x0e\x03\x13\x01`
pub const HDF4_MAGIC: [u8; 4] = [0x0E, 0x03, 0x13, 0x01];

/// HDF5 magic bytes: `\x89HDF\r\n\x1a\n`
const HDF5_MAGIC: [u8; 8] = [0x89, b'H', b'D', b'F', 0x0D, 0x0A, 0x1A, 0x0A];

/// Detect the NetCDF format from the first bytes of a file.
fn detect_format(data: &[u8]) -> Result<NcFormat> {
    if data.len() < 4 {
        return Err(Error::InvalidMagic);
    }

    // Check for CDF magic: "CDF" followed by version byte.
    if data[0] == b'C' && data[1] == b'D' && data[2] == b'F' {
        return match data[3] {
            1 => Ok(NcFormat::Classic),
            2 => Ok(NcFormat::Offset64),
            5 => Ok(NcFormat::Cdf5),
            v => Err(Error::UnsupportedVersion(v)),
        };
    }

    // Check for HDF4 magic (4 bytes).
    if data[..4] == HDF4_MAGIC {
        #[cfg(feature = "hdf4")]
        return Ok(NcFormat::Hdf4);
        #[cfg(not(feature = "hdf4"))]
        return Err(Error::UnsupportedFeature(
            "HDF4 file detected (magic 0x0e031301), but 'hdf4' feature is not enabled".into(),
        ));
    }

    // Check for HDF5 magic (8 bytes).
    if data.len() >= 8 && data[..8] == HDF5_MAGIC {
        return Ok(NcFormat::Nc4);
    }

    Err(Error::InvalidMagic)
}

/// Search HDF5 user-block offsets (512, 1024, 2048, ...) for the HDF5 superblock magic.
fn detect_hdf5_user_block(
    len: u64,
    mut read_magic_at: impl FnMut(u64) -> Result<[u8; 8]>,
) -> Result<(NcFormat, u64)> {
    let offsets = std::iter::successors(Some(512u64), |offset| offset.checked_mul(2));
    for offset in offsets.take_while(|&offset| offset.saturating_add(8) <= len) {
        if read_magic_at(offset)? == HDF5_MAGIC {
            return Ok((NcFormat::Nc4, offset));
        }
    }
    Err(Error::InvalidMagic)
}

/// [`detect_format`], also finding HDF5 files behind a user block as netCDF-C does: the
/// superblock can start at 512 bytes or any doubling of that. Returns `(format, magic_offset)`.
fn detect_format_past_user_block(
    prefix: &[u8],
    len: u64,
    read_magic_at: impl FnMut(u64) -> Result<[u8; 8]>,
) -> Result<(NcFormat, u64)> {
    let format = detect_format(prefix);
    match format {
        Ok(fmt) => return Ok((fmt, 0)),
        Err(Error::InvalidMagic) => {}
        Err(err) => return Err(err),
    }

    detect_hdf5_user_block(len, read_magic_at)
}

#[cfg(feature = "archive")]
fn read_file_vec_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

#[cfg(feature = "archive")]
fn read_slice_vec_at(data: &[u8], offset: u64, len: usize) -> Result<Vec<u8>> {
    let start = usize::try_from(offset).map_err(|_| Error::InvalidMagic)?;
    let end = start.checked_add(len).ok_or(Error::InvalidMagic)?;
    Ok(data.get(start..end).ok_or(Error::InvalidMagic)?.to_vec())
}

/// Detect the NetCDF format and superblock/magic byte offset in a file on disk
/// (checking HDF5 user-block offsets 0, 512, 1024, ... with a single open).
pub fn detect_format_with_offset(path: impl AsRef<Path>) -> Result<(NcFormat, u64)> {
    let mut file = io_guard::open_readonly_shared(path.as_ref())?;
    let (magic, n) = read_magic_prefix(&mut file)?;
    let len = file.metadata()?.len();
    #[cfg(feature = "archive")]
    {
        let (_kind, plain) = archive::detect_plain_or_container(&magic[..n], len, |off, sz| {
            read_file_vec_at(&mut file, off, sz)
        })?;
        plain.ok_or(Error::InvalidMagic)
    }
    #[cfg(not(feature = "archive"))]
    detect_format_past_user_block(&magic[..n], len, |offset| {
        let mut bytes = [0u8; 8];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    })
}

/// Detect the NetCDF format and superblock/magic byte offset in an in-memory buffer.
pub fn detect_format_in_bytes(data: &[u8]) -> Result<(NcFormat, u64)> {
    #[cfg(feature = "archive")]
    {
        let (_kind, plain) =
            archive::detect_plain_or_container(data, data.len() as u64, |off, sz| {
                read_slice_vec_at(data, off, sz)
            })?;
        plain.ok_or(Error::InvalidMagic)
    }
    #[cfg(not(feature = "archive"))]
    detect_format_past_user_block(data, data.len() as u64, |offset| {
        Ok(magic_bytes(&data[offset as usize..]))
    })
}

fn read_magic_prefix(reader: &mut impl Read) -> std::io::Result<([u8; 8], usize)> {
    let mut magic = [0u8; 8];
    let mut read_len = 0;
    while read_len < magic.len() {
        let n = reader.read(&mut magic[read_len..])?;
        if n == 0 {
            break;
        }
        read_len += n;
    }
    Ok((magic, read_len))
}

fn magic_bytes(bytes: &[u8]) -> [u8; 8] {
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&bytes[..8]);
    magic
}

/// Extract a contiguous `Vec<T>` from an owned `ArrayD<T>` without copying
/// when the array is already in standard row-major layout.
pub(crate) fn array_to_vec<T: Clone>(arr: ArrayD<T>) -> Vec<T> {
    let expected_len = arr.len();
    if expected_len == 0 {
        return Vec::new();
    }
    if arr.is_standard_layout() {
        let (mut vec, offset) = arr.into_raw_vec_and_offset();
        if let Some(off) = offset {
            let end = off.saturating_add(expected_len).min(vec.len());
            vec.truncate(end);
            if off > 0 {
                vec.drain(..off.min(vec.len()));
            }
            return vec;
        }
        return Vec::new();
    }
    arr.into_iter().collect()
}

/// Borrow an `ArrayD<T>` slice directly when contiguous, falling back to an owned
/// copy only for non-contiguous layouts.
pub(crate) fn array_as_cow_slice<'a, T: Copy>(arr: &'a ArrayD<T>) -> std::borrow::Cow<'a, [T]> {
    if let Some(slice) = arr.as_slice() {
        std::borrow::Cow::Borrowed(slice)
    } else {
        std::borrow::Cow::Owned(arr.iter().copied().collect())
    }
}

/// CF axes of `variable` (addressed by `name`), resolving coordinate variables
/// through the variable's group and then each ancestor group.
#[cfg(feature = "cf")]
fn variable_axes_in_tree<'a>(
    root: &'a NcGroup,
    variable: &NcVariable,
    name: &str,
) -> Vec<cf::CfCoordinateAxis<'a>> {
    let mut axes: Vec<cf::CfCoordinateAxis<'a>> = Vec::new();
    for group in cf::ancestor_groups(root, name) {
        for axis in cf::discover_variable_axes(variable, group) {
            // The nearest scope wins when a dimension name is shadowed.
            if !axes
                .iter()
                .any(|seen| seen.dimension.name == axis.dimension.name)
            {
                axes.push(axis);
            }
        }
    }
    // Report axes in the variable's dimension order.
    axes.sort_by_key(|axis| {
        variable
            .dimensions()
            .iter()
            .position(|dim| dim.name == axis.dimension.name)
            .unwrap_or(usize::MAX)
    });
    axes
}

/// CF time coordinate of `variable` (addressed by `name`), resolving through
/// the variable's group and then each ancestor group.
#[cfg(feature = "cf")]
fn variable_time_coordinate_in_tree<'a>(
    root: &'a NcGroup,
    variable: &NcVariable,
    name: &str,
) -> Result<Option<cf::CfTimeCoordinate<'a>>> {
    for group in cf::ancestor_groups(root, name) {
        if let Some(found) = cf::discover_variable_time_coordinate(variable, group)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

impl NcFile {
    #[cfg(feature = "netcdf4")]
    fn from_nc4(nc4: nc4::Nc4File) -> Self {
        let format = if nc4.is_classic_model() {
            NcFormat::Nc4Classic
        } else {
            NcFormat::Nc4
        };
        NcFile {
            format,
            inner: NcFileInner::Nc4(Box::new(nc4)),
        }
    }

    /// Open a NetCDF file from a path.
    ///
    /// The format is auto-detected from the file's magic bytes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, NcOpenOptions::default())
    }

    /// Probe a file's NetCDF format from its header magic bytes (plus HDF5 user
    /// block offsets when needed) without parsing metadata or taking access leases.
    pub fn probe_file_format(path: impl AsRef<Path>) -> Result<NcFormat> {
        let mut file = io_guard::open_file_with_retry(path.as_ref(), IoRetryPolicy::default())?;
        let (magic, n) = read_magic_prefix(&mut file)?;
        let len = file.metadata()?.len();
        let (format, _) = detect_format_past_user_block(&magic[..n], len, |offset| {
            let mut bytes = [0u8; 8];
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut bytes)?;
            Ok(bytes)
        })?;
        Ok(format)
    }

    /// Open a NetCDF file from in-memory bytes.
    ///
    /// The format is auto-detected from the magic bytes. The data is copied into an owned
    /// buffer; [`NcFile::from_vec`] and [`NcFile::from_shared_bytes`] avoid that.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Self::from_bytes_with_options(data, NcOpenOptions::default())
    }

    /// Open a NetCDF file from an owned byte vector without copying it.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn from_vec(data: Vec<u8>) -> Result<Self> {
        Self::from_owner(data, NcOpenOptions::default())
    }

    /// Open a NetCDF file from shared bytes without copying them. The caller can keep its own
    /// handle, to open the same bytes again or read them otherwise.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn from_shared_bytes(data: Arc<[u8]>) -> Result<Self> {
        Self::from_owner(data, NcOpenOptions::default())
    }

    /// Open a NetCDF file from the bytes of any owner (a `Vec<u8>`, an `Arc<[u8]>`, a
    /// `bytes::Bytes`, ...) with custom options, without copying them.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn from_owner<T>(owner: T, options: NcOpenOptions) -> Result<Self>
    where
        T: AsRef<[u8]> + Send + Sync + 'static,
    {
        Self::from_storage_with_options(Arc::new(BytesStorage::from_owner(owner)), options)
    }

    /// Open a NetCDF file from a custom random-access storage backend.
    ///
    /// NetCDF-4, HDF4-SD, and classic CDF-1/2/5 files stay range-backed.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn from_storage(storage: DynStorage) -> Result<Self> {
        Self::from_storage_with_options(storage, NcOpenOptions::default())
    }

    /// Open a NetCDF file from a custom random-access storage backend with custom options.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn from_storage_with_options(storage: DynStorage, options: NcOpenOptions) -> Result<Self> {
        #[cfg(feature = "archive")]
        {
            let member = options.archive_member.clone();
            let max_archive_bytes = options.max_archive_bytes;
            let magic_len = storage.len().min(HDF5_MAGIC.len() as u64) as usize;
            let magic = storage.read_range(0, magic_len)?;
            let (kind, _plain) =
                archive::detect_plain_or_container(magic.as_ref(), storage.len(), |off, sz| {
                    Ok(storage.read_range(off, sz)?.as_ref().to_vec())
                })?;
            if kind != archive::ContainerKind::Plain || member.is_some() {
                let unwrapped = archive::open_archive_storage_with_kind(
                    storage,
                    kind,
                    member.as_deref(),
                    max_archive_bytes,
                    None,
                )?;
                let mut inner_opts = options;
                inner_opts.archive_member = None;
                return Self::from_storage_plain_with_options(unwrapped, inner_opts);
            }
        }
        Self::from_storage_plain_with_options(storage, options)
    }

    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    fn from_storage_plain_with_options(
        storage: DynStorage,
        options: NcOpenOptions,
    ) -> Result<Self> {
        let magic_len = storage.len().min(HDF5_MAGIC.len() as u64) as usize;
        let magic = storage.read_range(0, magic_len)?;
        let (format, _offset) =
            detect_format_past_user_block(magic.as_ref(), storage.len(), |offset| {
                let bytes = storage.read_range(offset, HDF5_MAGIC.len())?;
                Ok(magic_bytes(bytes.as_ref()))
            })?;

        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                let classic = classic::ClassicFile::from_storage(storage, format)?
                    .with_max_read_bytes(options.max_read_bytes);
                Ok(NcFile {
                    format,
                    inner: NcFileInner::Classic(classic),
                })
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                #[cfg(feature = "netcdf4")]
                {
                    let nc4 = nc4::Nc4File::from_storage_with_options(storage, options)?;
                    Ok(NcFile::from_nc4(nc4))
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = (storage, options);
                    Err(Error::Nc4NotEnabled)
                }
            }
            NcFormat::Hdf4 => {
                #[cfg(feature = "hdf4")]
                {
                    let h4 = hdf4::Hdf4File::from_storage_with_options(storage, options)?;
                    Ok(NcFile {
                        format: NcFormat::Hdf4,
                        inner: NcFileInner::Hdf4(Box::new(h4)),
                    })
                }
                #[cfg(not(feature = "hdf4"))]
                {
                    let _ = (storage, options);
                    Err(Error::UnsupportedFeature(
                        "HDF4 support is not enabled (enable 'hdf4' feature)".into(),
                    ))
                }
            }
        }
    }

    /// Open a NetCDF file from in-memory bytes with custom options.
    ///
    /// NC4 options are applied when the payload is HDF5-backed.
    pub fn from_bytes_with_options(data: &[u8], options: NcOpenOptions) -> Result<Self> {
        #[cfg(feature = "archive")]
        let (format, _offset) = {
            let (kind, plain) =
                archive::detect_plain_or_container(data, data.len() as u64, |off, sz| {
                    read_slice_vec_at(data, off, sz)
                })?;
            match (kind, plain) {
                (archive::ContainerKind::Plain, Some(pair)) if options.archive_member.is_none() => {
                    pair
                }
                _ => {
                    let storage: DynStorage = Arc::new(BytesStorage::new(data.to_vec()));
                    let unwrapped = archive::open_archive_storage_with_kind(
                        storage,
                        kind,
                        options.archive_member.as_deref(),
                        options.max_archive_bytes,
                        None,
                    )?;
                    let mut inner_opts = options;
                    inner_opts.archive_member = None;
                    return Self::from_storage_plain_with_options(unwrapped, inner_opts);
                }
            }
        };
        #[cfg(not(feature = "archive"))]
        let (format, _offset) = detect_format_in_bytes(data)?;

        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                let classic = classic::ClassicFile::from_bytes(data, format)?
                    .with_max_read_bytes(options.max_read_bytes);
                Ok(NcFile {
                    format,
                    inner: NcFileInner::Classic(classic),
                })
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                #[cfg(feature = "netcdf4")]
                {
                    let nc4 = nc4::Nc4File::from_bytes_with_options(data, options)?;
                    Ok(NcFile::from_nc4(nc4))
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = options;
                    Err(Error::Nc4NotEnabled)
                }
            }
            NcFormat::Hdf4 => {
                #[cfg(feature = "hdf4")]
                {
                    let h4 = hdf4::Hdf4File::from_bytes_with_options(data, options)?;
                    Ok(NcFile {
                        format: NcFormat::Hdf4,
                        inner: NcFileInner::Hdf4(Box::new(h4)),
                    })
                }
                #[cfg(not(feature = "hdf4"))]
                {
                    let _ = options;
                    Err(Error::UnsupportedFeature(
                        "HDF4 support is not enabled (enable 'hdf4' feature)".into(),
                    ))
                }
            }
        }
    }

    /// The detected file format.
    pub fn format(&self) -> NcFormat {
        self.format
    }

    /// Return the underlying [`hdf5_reader::Hdf5File`] handle when this is a NetCDF-4 file.
    #[cfg(feature = "netcdf4")]
    pub fn hdf5_file(&self) -> Option<&hdf5_reader::Hdf5File> {
        match &self.inner {
            NcFileInner::Classic(_) => None,
            NcFileInner::Nc4(n) => Some(&n.hdf5),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// The root group of the file.
    ///
    /// Classic files have a single implicit root group containing all
    /// dimensions, variables, and global attributes. NetCDF-4 files
    /// can have nested sub-groups.
    pub fn root_group(&self) -> Result<&NcGroup> {
        match &self.inner {
            NcFileInner::Classic(c) => Ok(c.root_group()),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.root_group(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => Ok(h.root_group()),
        }
    }

    /// Convenience: dimensions in the root group.
    pub fn dimensions(&self) -> Result<&[NcDimension]> {
        match &self.inner {
            NcFileInner::Classic(c) => Ok(&c.root_group().dimensions),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.dimensions(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => Ok(h.dimensions()),
        }
    }

    /// Convenience: variables in the root group.
    pub fn variables(&self) -> Result<&[NcVariable]> {
        match &self.inner {
            NcFileInner::Classic(c) => Ok(&c.root_group().variables),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.variables(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => Ok(h.variables()),
        }
    }

    /// Convenience: global attributes (attributes of the root group).
    pub fn global_attributes(&self) -> Result<&[NcAttribute]> {
        match &self.inner {
            NcFileInner::Classic(c) => Ok(&c.root_group().attributes),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.global_attributes(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => Ok(h.global_attributes()),
        }
    }

    /// Find a group by path relative to the root group.
    pub fn group(&self, path: &str) -> Result<&NcGroup> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .group(path)
                .ok_or_else(|| Error::GroupNotFound(path.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.group(path),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.group(path),
        }
    }

    /// Lightweight root group populated without eagerly decoding variable
    /// attributes on NetCDF-4 files.
    pub fn light_root_group(&self) -> Result<&NcGroup> {
        match &self.inner {
            NcFileInner::Classic(c) => Ok(c.root_group()),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.light_root_group(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => Ok(h.root_group()),
        }
    }

    /// Find a group in the lightweight metadata tree without eagerly decoding
    /// variable attributes on NetCDF-4 files.
    pub fn light_group(&self, path: &str) -> Result<&NcGroup> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .group(path)
                .ok_or_else(|| Error::GroupNotFound(path.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.light_group(path),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.group(path),
        }
    }

    /// Find a variable schema in the lightweight metadata tree without eagerly
    /// decoding attributes for every variable in the file.
    pub fn light_variable(&self, name: &str) -> Result<&NcVariable> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .variable(name)
                .ok_or_else(|| Error::VariableNotFound(name.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.light_variable(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.variable(name),
        }
    }

    /// Decode and return the attributes of a single variable on demand.
    pub fn variable_attributes(&self, name: &str) -> Result<Vec<NcAttribute>> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .variable(name)
                .map(|v| v.attributes.clone())
                .ok_or_else(|| Error::VariableNotFound(name.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.variable_attributes(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.variable(name).map(|v| v.attributes.clone()),
        }
    }

    /// Find a variable by name or path relative to the root group.
    pub fn variable(&self, name: &str) -> Result<&NcVariable> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .variable(name)
                .ok_or_else(|| Error::VariableNotFound(name.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.variable(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.variable(name),
        }
    }

    /// Find a dimension by name or path relative to the root group.
    pub fn dimension(&self, name: &str) -> Result<&NcDimension> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .dimension(name)
                .ok_or_else(|| Error::DimensionNotFound(name.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.dimension(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.dimension(name),
        }
    }

    /// Find the coordinate variable for a dimension name or path.
    pub fn coordinate_variable(&self, name: &str) -> Result<&NcVariable> {
        self.root_group()?
            .coordinate_variable(name)
            .ok_or_else(|| Error::VariableNotFound(format!("coordinate variable for {name}")))
    }

    /// Discover CF axes from coordinate variables in a group.
    #[cfg(feature = "cf")]
    pub fn cf_coordinate_axes(&self, group_path: &str) -> Result<Vec<cf::CfCoordinateAxis<'_>>> {
        let group = self.group(group_path)?;
        Ok(cf::discover_coordinate_axes(group))
    }

    /// Discover CF axes used by a variable from its coordinate variables.
    #[cfg(feature = "cf")]
    pub fn cf_variable_axes(&self, name: &str) -> Result<Vec<cf::CfCoordinateAxis<'_>>> {
        let variable = self.variable(name)?;
        Ok(variable_axes_in_tree(self.root_group()?, variable, name))
    }

    /// Discover CF time coordinate variables in a group, skipping malformed variables.
    #[cfg(feature = "cf")]
    pub fn cf_time_coordinates(&self, group_path: &str) -> Result<Vec<cf::CfTimeCoordinate<'_>>> {
        let group = self.group(group_path)?;
        cf::discover_time_coordinates(group)
    }

    /// Discover CF time coordinate variables in a group and return per-variable parse errors.
    #[cfg(feature = "cf")]
    pub fn cf_time_coordinates_with_errors(
        &self,
        group_path: &str,
    ) -> Result<cf::CfTimeCoordinatesWithErrors<'_>> {
        let group = self.group(group_path)?;
        Ok(cf::discover_time_coordinates_with_errors(group))
    }

    /// Discover the CF time coordinate used by a variable, if one exists.
    #[cfg(feature = "cf")]
    pub fn cf_variable_time_coordinate(
        &self,
        name: &str,
    ) -> Result<Option<cf::CfTimeCoordinate<'_>>> {
        let variable = self.variable(name)?;
        variable_time_coordinate_in_tree(self.root_group()?, variable, name)
    }

    /// Resolve the CF `bounds` variable for `name`, walking ancestor groups.
    #[cfg(feature = "cf")]
    pub fn cf_variable_bounds(&self, name: &str) -> Result<Option<&NcVariable>> {
        let variable = self.variable(name)?;
        Ok(cf::find_bounds_variable_in_tree(
            self.root_group()?,
            variable,
            name,
        ))
    }

    /// Resolve the single-name or first CF-1.7+ `grid_mapping` CRS for `name`, walking ancestor groups.
    #[cfg(feature = "cf")]
    pub fn cf_variable_crs(&self, name: &str) -> Result<Option<cf::CfCrs>> {
        let variable = self.variable(name)?;
        Ok(cf::extract_crs_in_tree(self.root_group()?, variable, name))
    }

    /// Find a group attribute by name or path relative to the root group.
    pub fn global_attribute(&self, name: &str) -> Result<&NcAttribute> {
        match &self.inner {
            NcFileInner::Classic(c) => c
                .root_group()
                .attribute(name)
                .ok_or_else(|| Error::AttributeNotFound(name.to_string())),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.global_attribute(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.global_attribute(name),
        }
    }

    /// Read a variable's data as a typed array.
    ///
    /// Works for both classic (CDF-1/2/5) and NetCDF-4 files. NetCDF-4 nested
    /// variables can be addressed with paths like `group/subgroup/var`. The type
    /// parameter `T` must implement `NcReadable`, which is satisfied by:
    /// `i8, u8, i16, u16, i32, u32, i64, u64, f32, f64`.
    pub fn read_variable<T: NcReadable>(&self, name: &str) -> Result<ArrayD<T>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable::<T>(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable::<T>(name)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable::<T>(name),
        }
    }

    /// Read a variable into a caller-provided typed buffer.
    pub fn read_variable_into<T: NcReadable>(&self, name: &str, dst: &mut [T]) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_into::<T>(name, dst),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_into::<T>(name, dst)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_into::<T>(name, dst),
        }
    }

    /// Read a NetCDF-4 variable as logical raw bytes in HDF5 datatype byte order.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => Ok(n.read_variable_raw_bytes(name)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read a NetCDF-4 variable as logical raw bytes into a caller-provided buffer.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_raw_bytes_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => Ok(n.read_variable_raw_bytes_into(name, dst)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read a NetCDF-4 variable as logical raw bytes with numeric fields in native endian.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_native_bytes(&self, name: &str) -> Result<Vec<u8>> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => Ok(n.read_variable_native_bytes(name)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read native-endian logical raw bytes for a NetCDF-4 variable into a buffer.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_native_bytes_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => Ok(n.read_variable_native_bytes_into(name, dst)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Iterate decoded HDF5 chunks for a NetCDF-4 variable.
    #[cfg(feature = "netcdf4")]
    pub fn iter_variable_chunks(&self, name: &str) -> Result<DatasetChunkIterator> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 chunked variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => Ok(n.iter_variable_chunks(name)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 chunked variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Return chunk-cache statistics for NetCDF-4 files.
    #[cfg(feature = "netcdf4")]
    pub fn chunk_cache_stats(&self) -> Option<ChunkCacheStats> {
        match &self.inner {
            NcFileInner::Classic(_) => None,
            NcFileInner::Nc4(n) => Some(n.chunk_cache_stats()),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// Return the active chunk-cache configuration for NetCDF-4 files.
    #[cfg(feature = "netcdf4")]
    pub fn chunk_cache_config(&self) -> Option<ChunkCacheConfig> {
        match &self.inner {
            NcFileInner::Classic(_) => None,
            NcFileInner::Nc4(n) => Some(n.chunk_cache_config()),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// Reconfigure the chunk cache for NetCDF-4 files (`nc_set_chunk_cache` equivalent).
    #[cfg(feature = "netcdf4")]
    pub fn set_chunk_cache(
        &self,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::UnsupportedFeature(
                "chunk cache tuning requires a NetCDF-4 file".to_string(),
            )),
            NcFileInner::Nc4(n) => n.set_chunk_cache(max_bytes, max_slots, preemption),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::UnsupportedFeature(
                "chunk cache tuning requires a NetCDF-4 file".to_string(),
            )),
        }
    }

    /// Return `(max_bytes, max_slots, preemption)` for NetCDF-4 files
    /// (`nc_get_chunk_cache` parity).
    #[cfg(feature = "netcdf4")]
    pub fn get_chunk_cache(&self) -> Option<(usize, usize, f64)> {
        match &self.inner {
            NcFileInner::Classic(_) => None,
            NcFileInner::Nc4(n) => Some(n.get_chunk_cache()),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// Install or reconfigure a persistent per-variable chunk cache
    /// (`nc_set_var_chunk_cache` parity).
    #[cfg(feature = "netcdf4")]
    pub fn set_var_chunk_cache(
        &self,
        name: &str,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::UnsupportedFeature(
                "per-variable chunk cache requires a NetCDF-4 file".to_string(),
            )),
            NcFileInner::Nc4(n) => n.set_var_chunk_cache(name, max_bytes, max_slots, preemption),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::UnsupportedFeature(
                "per-variable chunk cache requires a NetCDF-4 file".to_string(),
            )),
        }
    }

    /// Return the active chunk-cache configuration for `name`
    /// (`nc_get_var_chunk_cache` parity).
    #[cfg(feature = "netcdf4")]
    pub fn get_var_chunk_cache(&self, name: &str) -> Result<Option<ChunkCacheConfig>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(None),
            NcFileInner::Nc4(n) => n.get_var_chunk_cache(name).map(Some),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(None),
        }
    }

    /// Return chunk-cache statistics for variable `name`.
    #[cfg(feature = "netcdf4")]
    pub fn var_chunk_cache_stats(&self, name: &str) -> Result<Option<ChunkCacheStats>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(None),
            NcFileInner::Nc4(n) => n.var_chunk_cache_stats(name).map(Some),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(None),
        }
    }

    /// Auto-size and install a per-variable chunk cache tuned for reading along
    /// `fastest_axis` within `budget_bytes`.
    #[cfg(feature = "netcdf4")]
    pub fn auto_size_var_chunk_cache(
        &self,
        name: &str,
        fastest_axis: usize,
        budget_bytes: usize,
        policy: ChunkCacheAutoPolicy,
    ) -> Result<Option<ChunkCacheConfig>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(None),
            NcFileInner::Nc4(n) => n
                .auto_size_var_chunk_cache(name, fastest_axis, budget_bytes, policy)
                .map(Some),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(None),
        }
    }

    /// Return statistics for the parsed object-header LRU cache (NetCDF-4 only).
    #[cfg(feature = "netcdf4")]
    pub fn header_cache_stats(&self) -> Option<HeaderCacheStats> {
        match &self.inner {
            NcFileInner::Classic(_) => None,
            NcFileInner::Nc4(n) => Some(n.header_cache_stats()),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// Return encoding provenance metadata for a group or global attribute.
    pub fn group_attribute_meta(
        &self,
        group_path: &str,
        attr_name: &str,
    ) -> Result<Option<NcAttrMeta>> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let _ = group_path;
                Ok(c.global_attribute_meta(attr_name))
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.group_attribute_meta(group_path, attr_name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = group_path;
                Ok(h.attr_meta(None, attr_name))
            }
        }
    }

    /// Return encoding provenance metadata for a global attribute.
    pub fn global_attribute_meta(&self, attr_name: &str) -> Result<Option<NcAttrMeta>> {
        self.group_attribute_meta("", attr_name)
    }

    /// Return encoding provenance metadata for a variable attribute.
    pub fn variable_attribute_meta(
        &self,
        var_name: &str,
        attr_name: &str,
    ) -> Result<Option<NcAttrMeta>> {
        match &self.inner {
            NcFileInner::Classic(c) => Ok(c.variable_attribute_meta(var_name, attr_name)),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.variable_attribute_meta(var_name, attr_name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => Ok(h.attr_meta(Some(var_name), attr_name)),
        }
    }

    /// Extract a unified metadata-only [`NcChunkManifest`] covering both Classic
    /// (CDF-1/2/5 fixed contiguous & interleaved record) and NetCDF-4
    /// (chunked/contiguous/compact/external) variables without reading payloads.
    pub fn variable_manifest(&self, name: &str) -> Result<NcChunkManifest> {
        self.variable_manifest_with_options(name, None)
    }

    /// Read batched raw on-disk chunk metadata and optional compressed payload
    /// bytes without decoding filters or touching the decoded chunk cache.
    #[inline(never)]
    pub fn read_raw_chunks(
        &self,
        name: &str,
        chunk_coords: Option<&[Vec<u64>]>,
        include_bytes: bool,
    ) -> Result<NcRawChunkBatch> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let var = self.variable(name)?;
                let mut manifest = NcChunkManifest::from_classic_with_options(
                    var,
                    c.numrecs,
                    c.record_stride,
                    None,
                )?;
                if let Some(req) = chunk_coords {
                    let ndim = manifest.chunk_grid_shape.len();
                    for coord in req {
                        if coord.len() != ndim {
                            return Err(Error::InvalidData(format!(
                                "variable '{name}' expected {ndim} chunk coordinate(s), got {}",
                                coord.len()
                            )));
                        }
                        for (dim, (&idx, &extent)) in
                            coord.iter().zip(&manifest.chunk_grid_shape).enumerate()
                        {
                            if idx >= extent {
                                return Err(Error::InvalidData(format!(
                                    "chunk coordinate {idx} out of bounds for axis {dim} (grid extent {extent})"
                                )));
                            }
                        }
                    }
                    manifest.chunks = req
                        .iter()
                        .filter_map(|coord| {
                            manifest
                                .chunks
                                .binary_search_by(|ch| {
                                    ch.chunk_coords.as_slice().cmp(coord.as_slice())
                                })
                                .ok()
                                .map(|idx| manifest.chunks[idx].clone())
                        })
                        .collect();
                }

                let payloads = if include_bytes {
                    let mut total_bytes = 0usize;
                    let mut bufs = Vec::with_capacity(manifest.chunks.len());
                    for ch in &manifest.chunks {
                        let len = usize::try_from(ch.length).map_err(|_| {
                            Error::InvalidData("classic raw chunk length exceeds usize".into())
                        })?;
                        total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                            Error::InvalidData("classic raw chunk batch size overflow".into())
                        })?;
                        if total_bytes > c.max_read_bytes {
                            return Err(Error::InvalidData(format!(
                                "batched raw chunk read ({total_bytes} bytes) exceeds max_read_bytes ({})",
                                c.max_read_bytes
                            )));
                        }
                        bufs.push(c.storage.read_range(ch.offset, len)?.to_vec());
                    }
                    Some(bufs)
                } else {
                    None
                };
                Ok(NcRawChunkBatch { manifest, payloads })
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                let var = self.variable(name)?;
                let raw_batch = n.read_raw_chunks(name, chunk_coords, include_bytes)?;
                let dims = var.dimensions.iter().map(|d| d.name.clone()).collect();
                let manifest =
                    NcChunkManifest::from_hdf5(&raw_batch.manifest, var.dtype.clone(), dims);
                Ok(NcRawChunkBatch {
                    manifest,
                    payloads: raw_batch.payloads,
                })
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_raw_chunks(name, chunk_coords, include_bytes),
        }
    }

    /// Extract a unified metadata-only [`NcChunkManifest`] with optional
    /// outer-dimension virtual chunk slicing (`virtual_chunk_bytes`) for large
    /// contiguous Classic variables.
    pub fn variable_manifest_with_options(
        &self,
        name: &str,
        virtual_chunk_bytes: Option<u64>,
    ) -> Result<NcChunkManifest> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let var = self.variable(name)?;
                NcChunkManifest::from_classic_with_options(
                    var,
                    c.numrecs,
                    c.record_stride,
                    virtual_chunk_bytes,
                )
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                let var = self.variable(name)?;
                let h5 = n.chunk_manifest(name)?;
                let dims = var.dimensions.iter().map(|d| d.name.clone()).collect();
                Ok(NcChunkManifest::from_hdf5(&h5, var.dtype.clone(), dims))
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = virtual_chunk_bytes;
                h.variable_manifest(name)
            }
        }
    }

    /// Extract unified metadata-only [`NcChunkManifest`] entries for every
    /// variable in the file without reading payloads.
    pub fn all_variable_manifests(&self) -> Result<Vec<(String, NcChunkManifest)>> {
        self.all_variable_manifests_with_options(None)
    }

    /// Extract unified metadata-only [`NcChunkManifest`] entries with optional
    /// outer-dimension virtual chunk slicing for large contiguous Classic vars.
    pub fn all_variable_manifests_with_options(
        &self,
        virtual_chunk_bytes: Option<u64>,
    ) -> Result<Vec<(String, NcChunkManifest)>> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let mut out = Vec::with_capacity(c.root_group.variables.len());
                for var in &c.root_group.variables {
                    out.push((
                        var.name.clone(),
                        NcChunkManifest::from_classic_with_options(
                            var,
                            c.numrecs,
                            c.record_stride,
                            virtual_chunk_bytes,
                        )?,
                    ));
                }
                Ok(out)
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                fn collect_nc4_manifests(
                    n: &nc4::Nc4File,
                    group: &NcGroup,
                    prefix: &str,
                    out: &mut Vec<(String, NcChunkManifest)>,
                ) -> Result<()> {
                    for var in &group.variables {
                        let path = if prefix.is_empty() {
                            var.name.clone()
                        } else {
                            format!("{prefix}/{}", var.name)
                        };
                        let h5 = n.chunk_manifest(&path)?;
                        let dims = var.dimensions.iter().map(|d| d.name.clone()).collect();
                        out.push((
                            path,
                            NcChunkManifest::from_hdf5(&h5, var.dtype.clone(), dims),
                        ));
                    }
                    for sub in &group.groups {
                        let sub_prefix = if prefix.is_empty() {
                            sub.name.clone()
                        } else {
                            format!("{prefix}/{}", sub.name)
                        };
                        collect_nc4_manifests(n, sub, &sub_prefix, out)?;
                    }
                    Ok(())
                }
                let root = n.root_group()?;
                let mut out = Vec::new();
                collect_nc4_manifests(n, root, "", &mut out)?;
                Ok(out)
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = virtual_chunk_bytes;
                h.all_variable_manifests()
            }
        }
    }

    /// Extract a metadata-only [`ChunkManifest`] for a NetCDF-4 variable without
    /// reading chunk payloads. Returns `Ok(None)` for classic files.
    #[cfg(feature = "netcdf4")]
    pub fn chunk_manifest(&self, name: &str) -> Result<Option<ChunkManifest>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(None),
            NcFileInner::Nc4(n) => n.chunk_manifest(name).map(Some),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(None),
        }
    }

    /// Return HDF5 filter descriptors configured on `name` paired with canonical
    /// registered names when known. Returns empty for Classic files.
    #[cfg(feature = "netcdf4")]
    #[expect(
        clippy::type_complexity,
        reason = "public tuple layout preserves existing return signature"
    )]
    pub fn variable_filters(
        &self,
        name: &str,
    ) -> Result<Vec<(u16, Option<&'static str>, Vec<u32>)>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(Vec::new()),
            NcFileInner::Nc4(n) => n.variable_filters(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(Vec::new()),
        }
    }

    /// Extract metadata-only [`ChunkManifest`] entries for every dataset in a
    /// NetCDF-4 file without reading chunk payloads. Returns empty for classic files.
    #[cfg(feature = "netcdf4")]
    pub fn chunk_manifests(&self) -> Result<Vec<(String, ChunkManifest)>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(Vec::new()),
            NcFileInner::Nc4(n) => n.chunk_manifests(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(Vec::new()),
        }
    }

    /// Return whether this file contains any committed (named) user-defined datatypes.
    /// Always returns `false` for classic files.
    pub fn has_committed_types(&self) -> Result<bool> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(false),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.has_committed_types(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(false),
        }
    }

    /// Return all named (committed) datatypes registered directly in `group_path`
    /// (`""` or `"/"` for root). Always returns empty for classic files.
    pub fn group_committed_types(&self, group_path: &str) -> Result<Vec<(String, NcType)>> {
        match &self.inner {
            NcFileInner::Classic(_) => {
                let _ = group_path;
                Ok(Vec::new())
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.group_committed_types(group_path),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => {
                let _ = group_path;
                Ok(Vec::new())
            }
        }
    }

    /// Return all named (committed) datatypes registered directly in `group_path`
    /// (`""` or `"/"` for root). Always returns empty for classic files.
    #[cfg(feature = "netcdf4")]
    pub fn group_types(&self, group_path: &str) -> Result<Vec<(String, NcType)>> {
        self.group_committed_types(group_path)
    }

    /// Return raw non-hard HDF5 links (`(name, kind, target_path, ext_filename)`)
    /// stored directly in `group_path` (`""` or `"/"` for root).
    ///
    /// Includes dangling soft links and unresolved external links. Always returns
    /// empty for classic files.
    pub fn group_links(
        &self,
        group_path: &str,
    ) -> Result<Vec<(String, String, String, Option<String>)>> {
        match &self.inner {
            NcFileInner::Classic(_) => {
                let _ = group_path;
                Ok(Vec::new())
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                let hdf5 = &n.hdf5;
                let trimmed = group_path.trim_matches('/');
                let grp = if trimmed.is_empty() {
                    hdf5.root_group()
                } else {
                    hdf5.group(trimmed)
                }
                .map_err(|e| Error::InvalidData(e.to_string()))?;
                let raw = grp
                    .raw_links()
                    .map_err(|e| Error::InvalidData(e.to_string()))?;
                let mut out = Vec::new();
                for link in raw {
                    match link.target {
                        hdf5_reader::messages::link::LinkTarget::Soft { path } => {
                            out.push((link.name, "soft".to_string(), path, None));
                        }
                        hdf5_reader::messages::link::LinkTarget::External { filename, path } => {
                            out.push((link.name, "external".to_string(), path, Some(filename)));
                        }
                        hdf5_reader::messages::link::LinkTarget::Hard { .. } => {}
                    }
                }
                Ok(out)
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => {
                let _ = group_path;
                Ok(Vec::new())
            }
        }
    }

    /// Read a full variable under a [`netcdf_planner::PlannedSession`]'s scoped Rayon pool.
    #[cfg(feature = "planner")]
    pub fn read_variable_with_session<T: NcReadable>(
        &self,
        name: &str,
        session: &netcdf_planner::PlannedSession,
    ) -> Result<ArrayD<T>> {
        let name_owned = name.to_string();
        let threads = session.budget_cpus();
        let result = session.execute(Some(threads), || {
            #[cfg(feature = "rayon")]
            if threads > 1 {
                return self.read_variable_parallel::<T>(&name_owned);
            }
            self.read_variable::<T>(&name_owned)
        });
        result
    }

    /// Read a hyperslab under a [`netcdf_planner::PlannedSession`]'s scoped Rayon pool.
    #[cfg(feature = "planner")]
    pub fn read_variable_slice_with_session<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        session: &netcdf_planner::PlannedSession,
    ) -> Result<ArrayD<T>> {
        let threads = session.budget_cpus();
        session.execute(Some(threads), || {
            #[cfg(feature = "rayon")]
            if threads > 1 {
                return self.read_variable_slice_parallel::<T>(name, selection);
            }
            self.read_variable_slice::<T>(name, selection)
        })
    }

    /// Return metadata-only storage and filter properties for a variable (`ncdump -s`)
    /// without enumerating chunk B-tree entries.
    pub fn variable_storage_info(&self, name: &str) -> Result<NcVariableStorageInfo> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let var = c
                    .root_group()
                    .variable(name)
                    .ok_or_else(|| Error::VariableNotFound(name.to_string()))?;
                let endianness = classic_var_byte_order(&var.dtype);
                Ok(NcVariableStorageInfo {
                    layout: NcStorageLayout::Contiguous,
                    chunk_shape: None,
                    deflate_level: None,
                    shuffle: false,
                    fletcher32: false,
                    endianness,
                    no_fill: false,
                })
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.variable_storage_info(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.variable_storage_info(name),
        }
    }

    /// Return complete cached storage and filter descriptors captured during
    /// the initial metadata scan with zero extra file I/O.
    pub fn variable_storage_meta(&self, name: &str) -> Result<NcVariableStorageMeta> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let var = c
                    .root_group()
                    .variable(name)
                    .ok_or_else(|| Error::VariableNotFound(name.to_string()))?;
                Ok(NcVariableStorageMeta {
                    layout: "contiguous",
                    chunks: None,
                    filters: Vec::new(),
                    byte_order: classic_var_byte_order(&var.dtype),
                    no_fill: false,
                })
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.variable_storage_meta(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.variable_storage_meta(name),
        }
    }

    /// Read a variable using internal chunk-level parallelism when available.
    ///
    /// Classic formats fall back to `read_variable`.
    #[cfg(feature = "rayon")]
    pub fn read_variable_parallel<T: NcReadable>(&self, name: &str) -> Result<ArrayD<T>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_parallel::<T>(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_parallel::<T>(name)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable::<T>(name),
        }
    }

    /// Read a variable using the provided Rayon thread pool when available.
    ///
    /// Classic formats fall back to `read_variable`.
    #[cfg(feature = "rayon")]
    pub fn read_variable_in_pool<T: NcReadable>(
        &self,
        name: &str,
        pool: &ThreadPool,
    ) -> Result<ArrayD<T>> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let mut out: Option<Result<ArrayD<T>>> = None;
                run_in_pool_erased(pool, &mut || {
                    out = Some(c.read_variable_parallel::<T>(name));
                });
                match out {
                    Some(res) => res,
                    None => Err(Error::InvalidData(
                        "thread pool task did not execute".into(),
                    )),
                }
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_in_pool::<T>(name, pool)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = pool;
                h.read_variable::<T>(name)
            }
        }
    }

    /// Access the underlying classic file (for reading data).
    ///
    /// Returns `None` if this is a NetCDF-4 or HDF4 file.
    pub fn as_classic(&self) -> Option<&classic::ClassicFile> {
        match &self.inner {
            NcFileInner::Classic(c) => Some(c),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(_) => None,
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// Read a variable with automatic type promotion to f64.
    ///
    /// Reads in the native storage type (i8, i16, i32, f32, f64, u8, etc.)
    /// and promotes all values to f64. This avoids the `TypeMismatch` error
    /// that `read_variable::<f64>` produces for non-f64 variables.
    pub fn read_variable_as_f64(&self, name: &str) -> Result<ArrayD<f64>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_as_f64(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_as_f64(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_as_f64(name),
        }
    }

    /// Read a variable with automatic type promotion to f32.
    pub fn read_variable_as_f32(&self, name: &str) -> Result<ArrayD<f32>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_as_f32(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_as_f32(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_as_f32(name),
        }
    }

    /// Read raw element byte payloads from a string or char variable so callers
    /// can apply a custom character codec.
    pub fn read_variable_string_bytes(&self, name: &str) -> Result<Vec<Vec<u8>>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_string_bytes(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_string_bytes(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_string_bytes(name),
        }
    }

    /// Read a string variable as a single string.
    ///
    /// Use [`NcFile::read_variable_as_strings`] when the variable contains
    /// multiple string elements.
    pub fn read_variable_as_string(&self, name: &str) -> Result<String> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_as_string(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_as_string(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_as_string(name),
        }
    }

    /// Read a string or char variable as a flat vector of strings.
    ///
    /// Classic char arrays interpret the last dimension as the string length
    /// and flatten the leading dimensions.
    pub fn read_variable_as_strings(&self, name: &str) -> Result<Vec<String>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_as_strings(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_as_strings(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_as_strings(name),
        }
    }

    /// Read raw single-byte characters from an `NC_CHAR` variable preserving shape.
    pub fn read_char_bytes(&self, name: &str) -> Result<ArrayD<u8>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_char_bytes(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                let var = n.variable(name)?;
                if var.dtype != NcType::Char {
                    return Err(Error::TypeMismatch {
                        expected: "Char".to_string(),
                        actual: format!("{:?}", var.dtype),
                    });
                }
                let shape: Vec<usize> = var
                    .shape()
                    .into_iter()
                    .map(usize::try_from)
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| {
                        Error::InvalidData(format!(
                            "char variable '{name}' dimension exceeds usize"
                        ))
                    })?;
                let bytes = n.read_variable_raw_bytes(name)?;
                ArrayD::from_shape_vec(ndarray::IxDyn(&shape), bytes).map_err(|e| {
                    Error::InvalidData(format!("char array shape mismatch for {name}: {e}"))
                })
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_char_bytes(name),
        }
    }

    /// Read raw single-byte characters from an `NC_CHAR` hyperslab preserving shape.
    pub fn read_char_slice(&self, name: &str, selection: &NcSliceInfo) -> Result<ArrayD<u8>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_char_slice(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_char_slice(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_char_slice(name, selection),
        }
    }

    /// Read raw single-byte characters in parallel when supported.
    #[cfg(feature = "rayon")]
    pub fn read_char_bytes_parallel(&self, name: &str) -> Result<ArrayD<u8>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_char_bytes(name),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_char_bytes_parallel(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_char_bytes(name),
        }
    }

    /// Read raw single-byte characters from a hyperslab in parallel when supported.
    #[cfg(feature = "rayon")]
    pub fn read_char_slice_parallel(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<u8>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_char_slice(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_char_slice_parallel(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_char_slice(name, selection),
        }
    }

    /// Read raw byte payloads from a hyperslab of a string or char variable
    /// without materializing chunks outside `selection`.
    pub fn read_variable_string_bytes_slice(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<Vec<Vec<u8>>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_string_bytes_slice(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_string_bytes_slice(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_string_bytes_slice(name, selection),
        }
    }

    /// Read strings from a hyperslab of a string or char variable
    /// without materializing chunks outside `selection`.
    pub fn read_variable_strings_slice(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<Vec<String>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_strings_slice(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_strings_slice(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_strings_slice(name, selection),
        }
    }

    /// Read a chunk-scoped hyperslab of a NetCDF-4 user-defined variable into dynamic values.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_user_defined_slice(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<NcValue>> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => n.read_variable_user_defined_slice(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read a chunk-scoped hyperslab of a NetCDF-4 user-defined variable with a custom decoder.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_user_defined_slice_with<T, F>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        decoder: F,
    ) -> Result<ArrayD<T>>
    where
        F: FnMut(NcValueView<'_>) -> Result<T>,
    {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => {
                n.read_variable_user_defined_slice_with(name, selection, decoder)
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read a NetCDF-4 user-defined variable into dynamic values.
    ///
    /// This supports enum, opaque, compound, fixed-size array, and non-string
    /// vlen datatypes. Primitive values nested inside those types are decoded
    /// according to the HDF5 datatype byte order.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_user_defined(&self, name: &str) -> Result<ArrayD<NcValue>> {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => n.read_variable_user_defined(name),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read a NetCDF-4 user-defined variable through a caller-provided decoder.
    ///
    /// The decoder receives one [`NcValueView`] per logical variable element,
    /// allowing direct construction of application structs without allocating
    /// an intermediate [`NcValue`] tree.
    #[cfg(feature = "netcdf4")]
    pub fn read_variable_user_defined_with<T, F>(&self, name: &str, decoder: F) -> Result<ArrayD<T>>
    where
        F: FnMut(NcValueView<'_>) -> Result<T>,
    {
        match &self.inner {
            NcFileInner::Classic(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "classic NetCDF variable".to_string(),
            }),
            NcFileInner::Nc4(n) => n.read_variable_user_defined_with(name, decoder),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Err(Error::TypeMismatch {
                expected: "NetCDF-4 user-defined variable".to_string(),
                actual: "HDF4 variable".to_string(),
            }),
        }
    }

    /// Read a variable and apply `scale_factor`/`add_offset` unpacking.
    ///
    /// Returns `actual = stored * scale_factor + add_offset`.
    /// When the variable is 16-bit or narrower (or `float32`) and both scale
    /// attributes are `float32` or narrow integers, arithmetic executes in `f32`
    /// before widening to `f64` so values match netCDF-C/xarray.
    /// Multi-element or non-numeric scale attributes return `Error::InvalidData`.
    /// Integers take any signedness declared by `_Unsigned`.
    pub fn read_variable_unpacked(&self, name: &str) -> Result<ArrayD<f64>> {
        self.decode_variable_f64(name, CfDecode::Unpack, true)
    }

    /// Read a variable and unpack directly into `f32` without widening to `f64`.
    pub fn read_variable_unpacked_f32(&self, name: &str) -> Result<ArrayD<f32>> {
        self.decode_variable_f32(name, CfDecode::Unpack, true)
    }

    /// Read a variable, replace `_FillValue`/`missing_value` (or NetCDF default
    /// fill when `_FillValue` is absent, excluding `NC_BYTE`) with NaN,
    /// and mask values outside `valid_min`/`valid_max`/`valid_range`.
    /// Integers take any signedness declared by `_Unsigned`.
    pub fn read_variable_masked(&self, name: &str) -> Result<ArrayD<f64>> {
        self.read_variable_masked_with_options(name, true)
    }

    /// Read a variable with masking and explicit control over implicit default fill masking.
    pub fn read_variable_masked_with_options(
        &self,
        name: &str,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f64>> {
        self.decode_variable_f64(name, CfDecode::Mask, mask_default_fill)
    }

    /// Read a variable with both masking and unpacking (CF spec order).
    ///
    /// Order: read → apply `_Unsigned` → mask fill/missing (incl. default fill) → unpack (scale+offset).
    pub fn read_variable_unpacked_masked(&self, name: &str) -> Result<ArrayD<f64>> {
        self.read_variable_unpacked_masked_with_options(name, true)
    }

    /// Read a variable with masking and unpacking, controlling implicit default fill masking.
    pub fn read_variable_unpacked_masked_with_options(
        &self,
        name: &str,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f64>> {
        self.decode_variable_f64(name, CfDecode::MaskAndUnpack, mask_default_fill)
    }

    /// Read a variable with masking and unpacking directly into `f32`.
    pub fn read_variable_unpacked_masked_f32(&self, name: &str) -> Result<ArrayD<f32>> {
        self.read_variable_unpacked_masked_f32_with_options(name, true)
    }

    /// Read a variable with masking and unpacking into `f32`, controlling default fill masking.
    pub fn read_variable_unpacked_masked_f32_with_options(
        &self,
        name: &str,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f32>> {
        self.decode_variable_f32(name, CfDecode::MaskAndUnpack, mask_default_fill)
    }

    /// Read a variable using CF/xarray floating-point dtype selection.
    ///
    /// Chooses `Float32` for `Float`, `Byte`, `UByte`, `Short`, and `UShort`
    /// unless unpacking is enabled with `f64` or 32+-bit integer `scale_factor` /
    /// `add_offset` attributes, and `Float64` otherwise.
    ///
    /// Note: [`CfDecodedArray`] is float-only; integer-scaled variables without
    /// fill values are returned as floating-point rather than preserving an
    /// integer dtype.
    pub fn read_variable_decoded(
        &self,
        name: &str,
        mask: bool,
        unpack_values: bool,
        mask_default_fill: bool,
    ) -> Result<CfDecodedArray> {
        let var = self.variable(name)?;
        let mode = CfDecode::from_flags(mask, unpack_values)?;
        match preferred_decoded_dtype(var, unpack_values)? {
            UnpackDtype::Float32 => Ok(CfDecodedArray::Float32(self.decode_variable_f32(
                name,
                mode,
                mask_default_fill,
            )?)),
            UnpackDtype::Float64 => Ok(CfDecodedArray::Float64(self.decode_variable_f64(
                name,
                mode,
                mask_default_fill,
            )?)),
        }
    }

    // ----- Slice API -----

    /// Read a slice (hyperslab) of a variable as a typed array.
    pub fn read_variable_slice<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_slice::<T>(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_slice::<T>(name, selection)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_slice::<T>(name, selection),
        }
    }

    /// Read a slice (hyperslab) of a variable directly into a caller-provided buffer.
    pub fn read_variable_slice_into<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_slice_into::<T>(name, selection, dst),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_slice_into::<T>(name, selection, dst)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_slice_into::<T>(name, selection, dst),
        }
    }

    /// Read a slice (hyperslab) through the bounded I/O-CPU decoupled prefetch
    /// pipeline when backed by NetCDF-4 multi-span chunks and
    /// `io_concurrency < compute_threads`.
    pub fn read_variable_slice_decoupled<T: NcReadable + Copy + Send + Sync>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        io_concurrency: usize,
        compute_threads: usize,
        max_prefetch_bytes: usize,
    ) -> Result<(ArrayD<T>, bool)> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let _ = (io_concurrency, compute_threads, max_prefetch_bytes);
                Ok((c.read_variable_slice::<T>(name, selection)?, false))
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_slice_decoupled::<T>(
                name,
                selection,
                io_concurrency,
                compute_threads,
                max_prefetch_bytes,
            )?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = (io_concurrency, compute_threads, max_prefetch_bytes);
                Ok((h.read_variable_slice::<T>(name, selection)?, false))
            }
        }
    }

    /// Read a slice (hyperslab) using chunk-level parallelism when available.
    ///
    /// For NetCDF-4 chunked datasets, overlapping chunks are decompressed in
    /// parallel via Rayon. Classic formats fall back to `read_variable_slice`.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_parallel<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_slice_parallel::<T>(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_slice_parallel::<T>(name, selection)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_slice::<T>(name, selection),
        }
    }

    /// Read a slice directly into `dst` using chunk-level parallelism when available.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_into_parallel<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                c.read_variable_slice_into_parallel::<T>(name, selection, dst)
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                Ok(n.read_variable_slice_into_parallel::<T>(name, selection, dst)?)
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_slice_into::<T>(name, selection, dst),
        }
    }

    /// Read a slice using the provided Rayon thread pool when available.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_in_pool<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        pool: &ThreadPool,
    ) -> Result<ArrayD<T>> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let mut out: Option<Result<ArrayD<T>>> = None;
                run_in_pool_erased(pool, &mut || {
                    out = Some(c.read_variable_slice_parallel::<T>(name, selection));
                });
                match out {
                    Some(res) => res,
                    None => Err(Error::InvalidData(
                        "thread pool task did not execute".into(),
                    )),
                }
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => Ok(n.read_variable_slice_in_pool::<T>(name, selection, pool)?),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = pool;
                h.read_variable_slice::<T>(name, selection)
            }
        }
    }

    /// Read a slice directly into `dst` using the provided Rayon thread pool.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_into_in_pool<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
        pool: &ThreadPool,
    ) -> Result<()> {
        match &self.inner {
            NcFileInner::Classic(c) => {
                let mut out: Option<Result<()>> = None;
                run_in_pool_erased(pool, &mut || {
                    out = Some(c.read_variable_slice_into_parallel::<T>(name, selection, dst));
                });
                match out {
                    Some(res) => res,
                    None => Err(Error::InvalidData(
                        "thread pool task did not execute".into(),
                    )),
                }
            }
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => {
                Ok(n.read_variable_slice_into_in_pool::<T>(name, selection, dst, pool)?)
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => {
                let _ = pool;
                h.read_variable_slice_into::<T>(name, selection, dst)
            }
        }
    }

    /// Export a precomputed offset-sorted coalesced chunk plan for a NetCDF-4
    /// variable so callers can run flat cross-file work-stealing directly into
    /// a single shared output allocation. Returns `Ok(None)` for classic files.
    #[cfg(feature = "netcdf4")]
    pub fn prepare_chunk_slice_plan<T: NcReadable>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        max_gap_bytes: u64,
        max_span_bytes: u64,
    ) -> Result<Option<(Dataset, ChunkSlicePlan)>> {
        match &self.inner {
            NcFileInner::Classic(_) => Ok(None),
            NcFileInner::Nc4(n) => {
                n.prepare_chunk_slice_plan::<T>(name, selection, max_gap_bytes, max_span_bytes)
            }
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => Ok(None),
        }
    }

    /// Read a slice of a variable with automatic type promotion to f64.
    pub fn read_variable_slice_as_f64(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_slice_as_f64(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_slice_as_f64(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_slice_as_f64(name, selection),
        }
    }

    /// Read a slice of a variable with automatic type promotion to f32.
    pub fn read_variable_slice_as_f32(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f32>> {
        match &self.inner {
            NcFileInner::Classic(c) => c.read_variable_slice_as_f32(name, selection),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.read_variable_slice_as_f32(name, selection),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.read_variable_slice_as_f32(name, selection),
        }
    }

    /// Read a slice with `scale_factor`/`add_offset` unpacking.
    pub fn read_variable_slice_unpacked(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        self.decode_variable_slice_f64(name, selection, CfDecode::Unpack, true)
    }

    /// Read a slice and unpack directly into `f32`.
    pub fn read_variable_slice_unpacked_f32(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f32>> {
        self.decode_variable_slice_f32(name, selection, CfDecode::Unpack, true)
    }

    /// Read a slice with fill/missing value masking.
    pub fn read_variable_slice_masked(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        self.read_variable_slice_masked_with_options(name, selection, true)
    }

    /// Read a slice with masking and explicit control over implicit default fill masking.
    pub fn read_variable_slice_masked_with_options(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f64>> {
        self.decode_variable_slice_f64(name, selection, CfDecode::Mask, mask_default_fill)
    }

    /// Read a slice with both masking and unpacking (CF spec order).
    pub fn read_variable_slice_unpacked_masked(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        self.read_variable_slice_unpacked_masked_with_options(name, selection, true)
    }

    /// Read a slice with masking and unpacking, controlling implicit default fill masking.
    pub fn read_variable_slice_unpacked_masked_with_options(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f64>> {
        self.decode_variable_slice_f64(name, selection, CfDecode::MaskAndUnpack, mask_default_fill)
    }

    /// Read a slice with masking and unpacking directly into `f32`.
    pub fn read_variable_slice_unpacked_masked_f32(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f32>> {
        self.read_variable_slice_unpacked_masked_f32_with_options(name, selection, true)
    }

    /// Read a slice with masking and unpacking into `f32`, controlling default fill masking.
    pub fn read_variable_slice_unpacked_masked_f32_with_options(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f32>> {
        self.decode_variable_slice_f32(name, selection, CfDecode::MaskAndUnpack, mask_default_fill)
    }

    /// Read a slice using CF/xarray floating-point dtype selection.
    ///
    /// Follows the same float-only dtype selection contract as
    /// [`NcFile::read_variable_decoded`].
    pub fn read_variable_slice_decoded(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mask: bool,
        unpack_values: bool,
        mask_default_fill: bool,
    ) -> Result<CfDecodedArray> {
        let var = self.variable(name)?;
        let mode = CfDecode::from_flags(mask, unpack_values)?;
        match preferred_decoded_dtype(var, unpack_values)? {
            UnpackDtype::Float32 => Ok(CfDecodedArray::Float32(self.decode_variable_slice_f32(
                name,
                selection,
                mode,
                mask_default_fill,
            )?)),
            UnpackDtype::Float64 => Ok(CfDecodedArray::Float64(self.decode_variable_slice_f64(
                name,
                selection,
                mode,
                mask_default_fill,
            )?)),
        }
    }

    // ----- Lazy Slice Iterator -----

    /// Create an iterator that yields one slice per index along a given dimension.
    ///
    /// Each call to `next()` reads one slice using the slice API. This is
    /// useful for iterating time steps, levels, etc. without loading the
    /// entire dataset into memory.
    pub fn iter_slices<T: NcReadable>(
        &self,
        name: &str,
        dim: usize,
    ) -> Result<NcSliceIterator<'_, T>> {
        let var = self.variable(name)?;
        let ndim = var.ndim();
        if dim >= ndim {
            return Err(Error::InvalidData(format!(
                "dimension index {} out of range for {}-dimensional variable '{}'",
                dim, ndim, name
            )));
        }
        let dim_size = var.dimensions[dim].size;
        Ok(NcSliceIterator {
            file: self,
            name: name.to_string(),
            dim,
            dim_size,
            current: 0,
            ndim,
            _marker: std::marker::PhantomData,
        })
    }
}

/// Output of CF-decoded reads whose floating-point precision follows xarray/netCDF-C rules.
///
/// This enum is intentionally float-only: variables whose attributes would
/// permit integer-preserving scaling in xarray (e.g., integer data with integer
/// `scale_factor` and no fill value) are still decoded into `Float32` or
/// `Float64`.
#[derive(Debug, Clone, PartialEq)]
pub enum CfDecodedArray {
    Float32(ArrayD<f32>),
    Float64(ArrayD<f64>),
}

/// Which CF decoding steps a read applies to its promoted values.
#[derive(Clone, Copy, PartialEq)]
enum CfDecode {
    Unpack,
    Mask,
    MaskAndUnpack,
}

impl CfDecode {
    fn from_flags(mask: bool, unpack_values: bool) -> Result<Self> {
        match (mask, unpack_values) {
            (false, true) => Ok(Self::Unpack),
            (true, false) => Ok(Self::Mask),
            (true, true) => Ok(Self::MaskAndUnpack),
            (false, false) => Err(Error::InvalidData(
                "at least one of mask or unpack must be enabled for CF decode".into(),
            )),
        }
    }
}

#[cfg(feature = "netcdf4")]
#[derive(Clone, Copy)]
pub(crate) enum FastScale {
    None,
    F32 { scale: f32, offset: f32 },
    F64 { scale: f64, offset: f64 },
}

pub(crate) struct PreparedCfDecode {
    mode: CfDecode,
    sign: Option<unpack::SignParams>,
    mask: Option<masked::ResolvedMaskParams>,
    unpack: Option<unpack::UnpackParams>,
}

impl PreparedCfDecode {
    #[cfg(feature = "netcdf4")]
    pub(crate) fn flip_signedness(&self) -> bool {
        self.sign.is_some()
    }

    #[cfg(feature = "netcdf4")]
    pub(crate) fn single_fill_i128(&self) -> Option<Option<i128>> {
        self.mask
            .as_ref()
            .map_or(Some(None), masked::ResolvedMaskParams::single_fill_i128)
    }

    #[cfg(feature = "netcdf4")]
    pub(crate) fn single_fill_f64(&self) -> Option<Option<f64>> {
        self.mask
            .as_ref()
            .map_or(Some(None), masked::ResolvedMaskParams::single_fill_f64)
    }

    #[cfg(feature = "netcdf4")]
    pub(crate) fn fast_scale(&self) -> FastScale {
        if self.mode == CfDecode::Mask {
            return FastScale::None;
        }
        let Some(u) = self.unpack else {
            return FastScale::None;
        };
        if u.scale_factor == 1.0 && u.add_offset == 0.0 {
            return FastScale::None;
        }
        match u.preferred_dtype {
            UnpackDtype::Float32 => FastScale::F32 {
                scale: u.scale_factor as f32,
                offset: u.add_offset as f32,
            },
            UnpackDtype::Float64 => FastScale::F64 {
                scale: u.scale_factor,
                offset: u.add_offset,
            },
        }
    }
    fn from_variable(var: &NcVariable, mode: CfDecode, mask_default_fill: bool) -> Result<Self> {
        let sign = unpack::SignParams::from_variable(var);
        let mask = if mode != CfDecode::Unpack {
            masked::ResolvedMaskParams::try_from_variable_with_options(var, mask_default_fill)?
        } else {
            None
        };
        let need_unpack = mode != CfDecode::Mask
            || mask
                .as_ref()
                .is_some_and(masked::ResolvedMaskParams::has_unpacked_bounds);
        let unpack = if need_unpack {
            unpack::UnpackParams::try_from_variable(var)?
        } else {
            None
        };
        Ok(Self {
            mode,
            sign,
            mask,
            unpack,
        })
    }

    pub(crate) fn decode_int_f64(&self, raw: i128) -> f64 {
        let val = self.sign.map_or(raw, |s| s.reinterpret_i128(raw));
        let (masked_out, unpacked) = self.check_int_mask(val);
        if masked_out {
            return f64::NAN;
        }
        if self.mode == CfDecode::Mask {
            val as f64
        } else if let Some(u) = unpacked {
            u
        } else {
            self.unpack
                .map_or(val as f64, |u| u.apply_value(val as f64))
        }
    }

    pub(crate) fn decode_int_f32(&self, raw: i128) -> f32 {
        let val = self.sign.map_or(raw, |s| s.reinterpret_i128(raw));
        let (masked_out, unpacked) = self.check_int_mask(val);
        if masked_out {
            return f32::NAN;
        }
        if self.mode == CfDecode::Mask {
            val as f32
        } else if let Some(u) = self.unpack {
            if u.preferred_dtype == UnpackDtype::Float32 {
                u.apply_value_f32(val as f32)
            } else {
                unpacked.unwrap_or_else(|| u.apply_value(val as f64)) as f32
            }
        } else {
            val as f32
        }
    }

    fn check_int_mask(&self, val: i128) -> (bool, Option<f64>) {
        if let Some(m) = &self.mask {
            if m.masks_i128(val) {
                return (true, None);
            }
            if m.has_unpacked_bounds() {
                if let Some(u) = self.unpack {
                    let unpacked = u.apply_value(val as f64);
                    return (m.masks_unpacked(unpacked), Some(unpacked));
                }
            }
        }
        (false, None)
    }

    pub(crate) fn decode_float_f64(&self, val: f64) -> f64 {
        let (masked_out, unpacked) = self.check_float_mask(val);
        if masked_out {
            return f64::NAN;
        }
        if self.mode == CfDecode::Mask {
            val
        } else if let Some(u) = unpacked {
            u
        } else {
            self.unpack.map_or(val, |u| u.apply_value(val))
        }
    }

    pub(crate) fn decode_float_f32(&self, val: f64) -> f32 {
        let (masked_out, unpacked) = self.check_float_mask(val);
        if masked_out {
            return f32::NAN;
        }
        if self.mode == CfDecode::Mask {
            val as f32
        } else if let Some(u) = self.unpack {
            if u.preferred_dtype == UnpackDtype::Float32 {
                u.apply_value_f32(val as f32)
            } else {
                unpacked.unwrap_or_else(|| u.apply_value(val)) as f32
            }
        } else {
            val as f32
        }
    }

    fn check_float_mask(&self, val: f64) -> (bool, Option<f64>) {
        if let Some(m) = &self.mask {
            if m.masks_f64(val) {
                return (true, None);
            }
            if m.has_unpacked_bounds() {
                if let Some(u) = self.unpack {
                    let unpacked = u.apply_value(val);
                    return (m.masks_unpacked(unpacked), Some(unpacked));
                }
            }
        }
        (false, None)
    }
}

fn preferred_decoded_dtype(var: &NcVariable, unpack_values: bool) -> Result<UnpackDtype> {
    let var_is_narrow = matches!(
        var.dtype,
        NcType::Byte | NcType::UByte | NcType::Short | NcType::UShort | NcType::Float
    );
    if !unpack_values {
        return Ok(if var_is_narrow {
            UnpackDtype::Float32
        } else {
            UnpackDtype::Float64
        });
    }
    Ok(match unpack::UnpackParams::try_from_variable(var)? {
        Some(params) => params.preferred_dtype,
        None if var_is_narrow => UnpackDtype::Float32,
        None => UnpackDtype::Float64,
    })
}

macro_rules! decode_native_array {
    ($dtype:expr, $prepared:expr, $int_fn:ident, $float_fn:ident, |$T:ident| $read_expr:expr) => {{
        let prepared = $prepared;
        match $dtype {
            NcType::Byte => {
                type $T = i8;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::UByte => {
                type $T = u8;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::Short => {
                type $T = i16;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::UShort => {
                type $T = u16;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::Int => {
                type $T = i32;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::UInt => {
                type $T = u32;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::Int64 => {
                type $T = i64;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::UInt64 => {
                type $T = u64;
                Ok($read_expr?.mapv(|v| prepared.$int_fn(i128::from(v))))
            }
            NcType::Float => {
                type $T = f32;
                Ok($read_expr?.mapv(|v| prepared.$float_fn(f64::from(v))))
            }
            NcType::Double => {
                type $T = f64;
                Ok($read_expr?.mapv(|v| prepared.$float_fn(v)))
            }
            other => Err(Error::TypeMismatch {
                expected: "numeric type".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }};
}

impl NcFile {
    fn decode_variable_f64(
        &self,
        name: &str,
        mode: CfDecode,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f64>> {
        let var = self.variable(name)?;
        let prepared = PreparedCfDecode::from_variable(var, mode, mask_default_fill)?;
        decode_native_array!(
            &var.dtype,
            &prepared,
            decode_int_f64,
            decode_float_f64,
            |T| self.read_variable::<T>(name)
        )
    }

    fn decode_variable_f32(
        &self,
        name: &str,
        mode: CfDecode,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f32>> {
        let var = self.variable(name)?;
        let prepared = PreparedCfDecode::from_variable(var, mode, mask_default_fill)?;
        decode_native_array!(
            &var.dtype,
            &prepared,
            decode_int_f32,
            decode_float_f32,
            |T| self.read_variable::<T>(name)
        )
    }

    /// Read a slice with fused CF masking/unpacking directly into `dst` (`f64`).
    pub fn read_variable_slice_decoded_into_f64(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mask: bool,
        unpack_values: bool,
        mask_default_fill: bool,
        dst: &mut [f64],
    ) -> Result<()> {
        let mode = CfDecode::from_flags(mask, unpack_values)?;
        self.read_slice_decoded_into_out(name, selection, mode, mask_default_fill, dst)
    }

    /// Read a slice with fused CF masking/unpacking directly into `dst` (`f32`).
    pub fn read_variable_slice_decoded_into_f32(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mask: bool,
        unpack_values: bool,
        mask_default_fill: bool,
        dst: &mut [f32],
    ) -> Result<()> {
        let mode = CfDecode::from_flags(mask, unpack_values)?;
        self.read_slice_decoded_into_out(name, selection, mode, mask_default_fill, dst)
    }

    fn read_slice_decoded_into_out<Out: CfFloatOut>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mode: CfDecode,
        mask_default_fill: bool,
        dst: &mut [Out],
    ) -> Result<()> {
        let var = self.variable(name)?;
        let prepared = PreparedCfDecode::from_variable(var, mode, mask_default_fill)?;
        #[cfg(feature = "netcdf4")]
        if let NcFileInner::Nc4(n) = &self.inner {
            if n.try_read_variable_slice_decoded(name, selection, &prepared, dst, false)? {
                return Ok(());
            }
        }
        let arr = self.decode_native_slice_out::<Out>(name, &var.dtype, selection, &prepared)?;
        copy_decoded_into_slice(&arr, dst)
    }

    fn decode_variable_slice_f64(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mode: CfDecode,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f64>> {
        self.decode_slice_out::<f64>(name, selection, mode, mask_default_fill)
    }

    fn decode_variable_slice_f32(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mode: CfDecode,
        mask_default_fill: bool,
    ) -> Result<ArrayD<f32>> {
        self.decode_slice_out::<f32>(name, selection, mode, mask_default_fill)
    }

    fn decode_slice_out<Out: CfFloatOut>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        mode: CfDecode,
        mask_default_fill: bool,
    ) -> Result<ArrayD<Out>> {
        let var = self.variable(name)?;
        let prepared = PreparedCfDecode::from_variable(var, mode, mask_default_fill)?;
        #[cfg(feature = "netcdf4")]
        if let NcFileInner::Nc4(n) = &self.inner {
            if let Some(arr) =
                n.try_read_variable_slice_decoded_array::<Out>(name, selection, &prepared, false)?
            {
                return Ok(arr);
            }
        }
        self.decode_native_slice_out::<Out>(name, &var.dtype, selection, &prepared)
    }

    fn decode_native_slice_out<Out: CfFloatOut>(
        &self,
        name: &str,
        dtype: &NcType,
        selection: &NcSliceInfo,
        prepared: &PreparedCfDecode,
    ) -> Result<ArrayD<Out>> {
        match dtype {
            NcType::Byte => Ok(self
                .read_variable_slice::<i8>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::UByte => Ok(self
                .read_variable_slice::<u8>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::Short => Ok(self
                .read_variable_slice::<i16>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::UShort => Ok(self
                .read_variable_slice::<u16>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::Int => Ok(self
                .read_variable_slice::<i32>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::UInt => Ok(self
                .read_variable_slice::<u32>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::Int64 => Ok(self
                .read_variable_slice::<i64>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::UInt64 => Ok(self
                .read_variable_slice::<u64>(name, selection)?
                .mapv(|v| Out::decode_int(prepared, i128::from(v)))),
            NcType::Float => Ok(self
                .read_variable_slice::<f32>(name, selection)?
                .mapv(|v| Out::decode_float(prepared, f64::from(v)))),
            NcType::Double => Ok(self
                .read_variable_slice::<f64>(name, selection)?
                .mapv(|v| Out::decode_float(prepared, v))),
            other => Err(Error::TypeMismatch {
                expected: "numeric type".to_string(),
                actual: format!("{other:?}"),
            }),
        }
    }
}

pub(crate) trait CfFloatOut: Copy + Send + Sync {
    #[cfg(feature = "netcdf4")]
    const NAN: Self;
    #[cfg(feature = "netcdf4")]
    fn from_f64(val: f64) -> Self;
    #[cfg(feature = "netcdf4")]
    fn from_f32_unpacked(val: f32) -> Self;
    fn decode_int(prepared: &PreparedCfDecode, raw: i128) -> Self;
    fn decode_float(prepared: &PreparedCfDecode, val: f64) -> Self;
}

impl CfFloatOut for f64 {
    #[cfg(feature = "netcdf4")]
    const NAN: Self = f64::NAN;
    #[cfg(feature = "netcdf4")]
    #[inline(always)]
    fn from_f64(val: f64) -> Self {
        val
    }
    #[cfg(feature = "netcdf4")]
    #[inline(always)]
    fn from_f32_unpacked(val: f32) -> Self {
        f64::from(val)
    }
    #[inline(always)]
    fn decode_int(prepared: &PreparedCfDecode, raw: i128) -> Self {
        prepared.decode_int_f64(raw)
    }
    #[inline(always)]
    fn decode_float(prepared: &PreparedCfDecode, val: f64) -> Self {
        prepared.decode_float_f64(val)
    }
}

impl CfFloatOut for f32 {
    #[cfg(feature = "netcdf4")]
    const NAN: Self = f32::NAN;
    #[cfg(feature = "netcdf4")]
    #[inline(always)]
    fn from_f64(val: f64) -> Self {
        val as f32
    }
    #[cfg(feature = "netcdf4")]
    #[inline(always)]
    fn from_f32_unpacked(val: f32) -> Self {
        val
    }
    #[inline(always)]
    fn decode_int(prepared: &PreparedCfDecode, raw: i128) -> Self {
        prepared.decode_int_f32(raw)
    }
    #[inline(always)]
    fn decode_float(prepared: &PreparedCfDecode, val: f64) -> Self {
        prepared.decode_float_f32(val)
    }
}

fn copy_decoded_into_slice<T: Copy>(arr: &ArrayD<T>, dst: &mut [T]) -> Result<()> {
    let values = arr
        .as_slice_memory_order()
        .ok_or_else(|| Error::InvalidData("decoded slice is not contiguous".into()))?;
    if values.len() != dst.len() {
        return Err(Error::InvalidData(format!(
            "destination has {} elements, selection requires {}",
            dst.len(),
            values.len()
        )));
    }
    dst.copy_from_slice(values);
    Ok(())
}

/// Return the active Rayon thread-pool width (`1` when compiled without `rayon`).
#[inline]
pub fn active_rayon_threads() -> usize {
    #[cfg(feature = "rayon")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "rayon"))]
    {
        1
    }
}

#[cfg(feature = "rayon")]
#[inline(never)]
fn run_in_pool_erased(pool: &ThreadPool, f: &mut (dyn FnMut() + Send)) {
    pool.install(f);
}

#[cfg(feature = "rayon")]
#[inline(never)]
fn try_for_each_indexed_par_erased(count: usize, step: &(dyn Fn(usize) -> bool + Sync)) {
    use rayon::prelude::*;
    let _ = (0..count)
        .into_par_iter()
        .try_for_each(|idx| if step(idx) { Ok(()) } else { Err(()) });
}

/// Run `f(idx)` for `0..count`, stealing across the active Rayon pool when
/// `parallel` is true and `count > 1`.
pub fn try_for_each_indexed<E, F>(count: usize, parallel: bool, f: F) -> std::result::Result<(), E>
where
    E: Send,
    F: Fn(usize) -> std::result::Result<(), E> + Sync,
{
    #[cfg(feature = "rayon")]
    if parallel && count > 1 {
        let first_err: std::sync::Mutex<Option<E>> = std::sync::Mutex::new(None);
        let failed = std::sync::atomic::AtomicBool::new(false);
        try_for_each_indexed_par_erased(count, &|idx| {
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                return false;
            }
            if let Err(err) = f(idx) {
                if let Ok(mut slot) = first_err.lock() {
                    if slot.is_none() {
                        *slot = Some(err);
                    }
                }
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
                return false;
            }
            true
        });
        if let Some(err) = first_err.into_inner().ok().and_then(|g| g) {
            return Err(err);
        }
        return Ok(());
    }
    let _ = parallel;
    for idx in 0..count {
        f(idx)?;
    }
    Ok(())
}

/// Configuration options for opening a NetCDF file.
pub struct NcOpenOptions {
    /// Maximum bytes for the chunk cache (NC4 only). Default: 64 MiB.
    pub chunk_cache_bytes: usize,
    /// Maximum number of chunk cache slots (NC4 only). Default: 521.
    pub chunk_cache_slots: usize,
    /// Preemption weight `rdcc_w0` in `[0.0, 1.0]` (NC4 only). Default: `0.75`.
    pub chunk_cache_preemption: f64,
    /// Optional byte ceiling for the parsed object-header LRU cache (NC4 only).
    pub max_metadata_cache_bytes: Option<usize>,
    /// Evict cached object headers once their last handle closes (NC4 only).
    pub evict_on_close: bool,
    /// NetCDF-4 metadata reconstruction policy. Default: strict.
    pub metadata_mode: NcMetadataMode,
    /// Optional `h5netcdf`-style naming policy for datasets lacking `DIMENSION_LIST`.
    pub phony_dims: Option<PhonyDimsMode>,
    /// Custom filter registry (NC4 only).
    #[cfg(feature = "netcdf4")]
    pub filter_registry: Option<hdf5_reader::FilterRegistry>,
    /// Resolver for HDF5 external raw data files (NC4 only). If `None`,
    /// external raw data files are not resolved.
    #[cfg(feature = "netcdf4")]
    pub external_file_resolver: Option<Arc<dyn hdf5_reader::ExternalFileResolver>>,
    /// Resolver for HDF5 external links (NC4 only).
    #[cfg(feature = "netcdf4")]
    pub external_link_resolver: Option<Arc<dyn hdf5_reader::ExternalLinkResolver>>,
    /// Largest decoded chunk a read may allocate (NC4 only). Default:
    /// [`hdf5_reader::DEFAULT_MAX_CHUNK_BYTES`]; see
    /// [`hdf5_reader::OpenOptions::max_chunk_bytes`].
    #[cfg(feature = "netcdf4")]
    pub max_chunk_bytes: usize,
    /// Largest decoded selection one read call may allocate (Classic CDF-1/2/5 and NC4).
    /// Default: `usize::MAX` (unlimited).
    pub max_read_bytes: usize,
    /// Largest object header the reader will parse (NC4 only). Default:
    /// [`hdf5_reader::DEFAULT_MAX_OBJECT_HEADER_BYTES`]; see
    /// [`hdf5_reader::OpenOptions::max_object_header_bytes`].
    #[cfg(feature = "netcdf4")]
    pub max_object_header_bytes: usize,
    /// File-backed storage strategy for on-disk opens (Classic and NC4).
    /// Default: [`NcStorageMode::Auto`] (safe positional file I/O).
    pub storage_mode: NcStorageMode,
    /// Optional member path inside a `.zip`, `.tar`, `.tar.gz`, or `.tar.zst` archive.
    #[cfg(feature = "archive")]
    pub archive_member: Option<String>,
    /// Optional maximum decompressed byte budget for compressed/archive containers.
    #[cfg(feature = "archive")]
    pub max_archive_bytes: Option<usize>,
    /// Advisory file-locking mode for disk opens. `None` checks
    /// `HDF5_USE_FILE_LOCKING` and defaults to lockless [`FileLockingMode::None`].
    pub file_locking: Option<FileLockingMode>,
    /// Policy when an HDF5 superblock signals a writer in progress (NC4 only).
    pub consistency_policy: ConsistencyPolicy,
    /// Bounded retry policy for transient `EINTR` / `EAGAIN` / optional `ESTALE`.
    pub retry_policy: IoRetryPolicy,
    /// Check snapshot metadata before every positional read rather than only on
    /// unexpected short reads / EOF.
    pub strict_snapshot: bool,
    /// Opt-in OS page-cache access-pattern and streaming-eviction policy.
    pub cache_advice: CacheAdvice,
    /// Unified parser and decoder limits for untrusted HDF5 / NetCDF-4 / HDF4 files.
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub security_limits: SecurityLimits,
}

fn classic_var_byte_order(dtype: &NcType) -> Option<NcByteOrder> {
    match dtype {
        NcType::Short
        | NcType::UShort
        | NcType::Int
        | NcType::UInt
        | NcType::Int64
        | NcType::UInt64
        | NcType::Float
        | NcType::Double => Some(NcByteOrder::Big),
        _ => None,
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn to_hdf5_storage_mode(mode: NcStorageMode) -> hdf5_reader::StorageMode {
    match mode {
        NcStorageMode::Auto => hdf5_reader::StorageMode::Auto,
        NcStorageMode::File => hdf5_reader::StorageMode::File,
        NcStorageMode::Mmap => hdf5_reader::StorageMode::Mmap,
        NcStorageMode::BlockCache => hdf5_reader::StorageMode::BlockCache,
    }
}

#[cfg(feature = "netcdf4")]
impl From<NcOpenOptions> for hdf5_reader::OpenOptions {
    fn from(options: NcOpenOptions) -> Self {
        hdf5_reader::OpenOptions {
            chunk_cache_bytes: options.chunk_cache_bytes,
            chunk_cache_slots: options.chunk_cache_slots,
            chunk_cache_preemption: options.chunk_cache_preemption,
            max_metadata_cache_bytes: options.max_metadata_cache_bytes,
            evict_on_close: options.evict_on_close,
            filter_registry: options.filter_registry,
            external_file_resolver: options.external_file_resolver,
            external_link_resolver: options.external_link_resolver,
            max_chunk_bytes: options.max_chunk_bytes,
            max_read_bytes: options.max_read_bytes,
            max_object_header_bytes: options.max_object_header_bytes,
            file_locking: options.file_locking,
            consistency_policy: options.consistency_policy,
            retry_policy: options.retry_policy,
            strict_snapshot: options.strict_snapshot,
            cache_advice: options.cache_advice,
            legacy_fletcher32_fallback: false,
            allow_vds_absolute_paths: false,
            security_limits: options.security_limits,
        }
    }
}

impl NcOpenOptions {
    /// Set [`NcOpenOptions::storage_mode`].
    pub fn with_storage_mode(mut self, storage_mode: NcStorageMode) -> Self {
        self.storage_mode = storage_mode;
        self
    }

    /// Set [`NcOpenOptions::file_locking`].
    pub fn with_file_locking(mut self, locking: FileLockingMode) -> Self {
        self.file_locking = Some(locking);
        self
    }

    /// Set [`NcOpenOptions::consistency_policy`].
    pub fn with_consistency_policy(mut self, policy: ConsistencyPolicy) -> Self {
        self.consistency_policy = policy;
        self
    }

    /// Set [`NcOpenOptions::retry_policy`].
    pub fn with_retry_policy(mut self, retry_policy: IoRetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Set [`NcOpenOptions::strict_snapshot`].
    pub fn with_strict_snapshot(mut self, strict_snapshot: bool) -> Self {
        self.strict_snapshot = strict_snapshot;
        self
    }

    /// Set [`NcOpenOptions::cache_advice`].
    pub fn with_cache_advice(mut self, cache_advice: CacheAdvice) -> Self {
        self.cache_advice = cache_advice;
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

    /// Set [`NcOpenOptions::max_read_bytes`].
    pub fn with_max_read_bytes(mut self, max_read_bytes: usize) -> Self {
        self.max_read_bytes = max_read_bytes;
        self
    }

    /// Set [`NcOpenOptions::max_chunk_bytes`].
    #[cfg(feature = "netcdf4")]
    pub fn with_max_chunk_bytes(mut self, max_chunk_bytes: usize) -> Self {
        self.max_chunk_bytes = max_chunk_bytes;
        self
    }

    /// Set [`NcOpenOptions::max_object_header_bytes`].
    #[cfg(feature = "netcdf4")]
    pub fn with_max_object_header_bytes(mut self, max_object_header_bytes: usize) -> Self {
        self.max_object_header_bytes = max_object_header_bytes;
        self
    }

    /// Set [`NcOpenOptions::security_limits`].
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    pub fn with_security_limits(mut self, security_limits: SecurityLimits) -> Self {
        self.security_limits = security_limits;
        self
    }

    /// Apply unified [`SecurityLimits`] together with optional byte caps.
    ///
    /// Explicit caps tighten any non-default limit already set in
    /// `security_limits`; a `security_limits.max_chunk_bytes` of `u64::MAX`
    /// defers to `max_chunk_bytes` (or the reader default).
    #[cfg(feature = "netcdf4")]
    pub fn apply_security_and_caps(
        &mut self,
        security_limits: SecurityLimits,
        max_chunk_bytes: Option<usize>,
        max_object_header_bytes: Option<usize>,
        max_metadata_cache_bytes: Option<usize>,
    ) {
        self.security_limits = security_limits;
        if security_limits.max_chunk_bytes != u64::MAX {
            self.max_chunk_bytes =
                usize::try_from(security_limits.max_chunk_bytes).unwrap_or(usize::MAX);
        }
        if let Some(cap) = max_chunk_bytes {
            self.max_chunk_bytes = if security_limits.max_chunk_bytes != u64::MAX {
                self.max_chunk_bytes.min(cap)
            } else {
                cap
            };
            self.security_limits.max_chunk_bytes = self
                .security_limits
                .max_chunk_bytes
                .min(u64::try_from(cap).unwrap_or(u64::MAX));
        }
        if let Some(cap) = max_object_header_bytes {
            self.max_object_header_bytes = cap;
        }
        if max_metadata_cache_bytes.is_some() {
            self.max_metadata_cache_bytes = max_metadata_cache_bytes;
        }
    }

    /// Set [`NcOpenOptions::external_file_resolver`].
    #[cfg(feature = "netcdf4")]
    pub fn with_external_file_resolver(
        mut self,
        resolver: Arc<dyn hdf5_reader::ExternalFileResolver>,
    ) -> Self {
        self.external_file_resolver = Some(resolver);
        self
    }

    /// Set [`NcOpenOptions::external_link_resolver`].
    #[cfg(feature = "netcdf4")]
    pub fn with_external_link_resolver(
        mut self,
        resolver: Arc<dyn hdf5_reader::ExternalLinkResolver>,
    ) -> Self {
        self.external_link_resolver = Some(resolver);
        self
    }

    /// Set [`NcOpenOptions::archive_member`].
    #[cfg(feature = "archive")]
    pub fn with_archive_member(mut self, member: impl Into<String>) -> Self {
        self.archive_member = Some(member.into());
        self
    }

    /// Set [`NcOpenOptions::max_archive_bytes`].
    #[cfg(feature = "archive")]
    pub fn with_max_archive_bytes(mut self, max_archive_bytes: usize) -> Self {
        self.max_archive_bytes = Some(max_archive_bytes);
        self
    }
}

impl Default for NcOpenOptions {
    fn default() -> Self {
        NcOpenOptions {
            chunk_cache_bytes: 64 * 1024 * 1024,
            chunk_cache_slots: 521,
            chunk_cache_preemption: 0.75,
            max_metadata_cache_bytes: None,
            evict_on_close: false,
            metadata_mode: NcMetadataMode::Strict,
            phony_dims: None,
            #[cfg(feature = "netcdf4")]
            filter_registry: None,
            #[cfg(feature = "netcdf4")]
            external_file_resolver: None,
            #[cfg(feature = "netcdf4")]
            external_link_resolver: None,
            #[cfg(feature = "netcdf4")]
            max_chunk_bytes: hdf5_reader::DEFAULT_MAX_CHUNK_BYTES,
            max_read_bytes: usize::MAX,
            #[cfg(feature = "netcdf4")]
            max_object_header_bytes: hdf5_reader::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            storage_mode: NcStorageMode::default(),
            #[cfg(feature = "archive")]
            archive_member: None,
            #[cfg(feature = "archive")]
            max_archive_bytes: None,
            file_locking: None,
            consistency_policy: ConsistencyPolicy::Ignore,
            retry_policy: IoRetryPolicy::default(),
            strict_snapshot: false,
            cache_advice: CacheAdvice::Default,
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            security_limits: SecurityLimits::default(),
        }
    }
}

impl NcFile {
    /// Classified filesystem kind backing this file, if opened from disk.
    pub fn filesystem_kind(&self) -> FilesystemKind {
        match &self.inner {
            NcFileInner::Classic(c) => c.filesystem_kind(),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.filesystem_kind(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.filesystem_kind(),
        }
    }

    /// Classified physical or archival storage medium backing this file.
    pub fn storage_medium(&self) -> StorageMedium {
        match &self.inner {
            NcFileInner::Classic(c) => c.storage_medium(),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.storage_medium(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.storage_medium(),
        }
    }

    /// Cached OS hint indicating whether the backing block device is rotational.
    pub fn is_rotational_device(&self) -> Option<bool> {
        match &self.inner {
            NcFileInner::Classic(c) => c.is_rotational_device(),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.is_rotational_device(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.is_rotational_device(),
        }
    }

    /// Resolved storage backend label (`"file"`, `"mmap"`, `"block_cache"`, `"bytes"`, ...).
    pub fn storage_kind(&self) -> &'static str {
        match &self.inner {
            NcFileInner::Classic(c) => c.storage_kind(),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.storage_kind(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.storage_kind(),
        }
    }

    /// Active advisory file-locking mode for this file handle.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        match &self.inner {
            NcFileInner::Classic(c) => c.file_locking_mode(),
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.file_locking_mode(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(h) => h.file_locking_mode(),
        }
    }

    /// Return the HDF5 file-space page size when paged aggregation is active.
    pub fn file_space_page_size(&self) -> Option<u64> {
        match &self.inner {
            NcFileInner::Classic(_) => None,
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(n) => n.file_space_page_size(),
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => None,
        }
    }

    /// Open a NetCDF file with an explicit storage mode and options.
    pub fn open_with_storage_mode(
        path: impl AsRef<Path>,
        storage_mode: NcStorageMode,
        options: NcOpenOptions,
    ) -> Result<Self> {
        Self::open_with_options(path, options.with_storage_mode(storage_mode))
    }

    /// Open a NetCDF file applying live resource ceilings from a [`netcdf_planner::PlannedSession`].
    #[cfg(feature = "planner")]
    pub fn open_with_session(
        path: impl AsRef<Path>,
        mut options: NcOpenOptions,
        session: &netcdf_planner::PlannedSession,
    ) -> Result<Self> {
        #[cfg(feature = "netcdf4")]
        let (default_chunk_cap, default_header_cap) = (
            u64::try_from(options.max_chunk_bytes).unwrap_or(u64::MAX),
            u64::try_from(options.max_object_header_bytes).unwrap_or(u64::MAX),
        );
        #[cfg(not(feature = "netcdf4"))]
        let (default_chunk_cap, default_header_cap) = (u64::MAX, u64::MAX);
        let limits = session.open_limits(
            u64::try_from(options.max_read_bytes).unwrap_or(u64::MAX),
            default_chunk_cap,
            default_header_cap,
        );
        options.max_read_bytes = options
            .max_read_bytes
            .min(usize::try_from(limits.max_read_bytes).unwrap_or(usize::MAX));
        #[cfg(feature = "netcdf4")]
        {
            options.max_chunk_bytes = options
                .max_chunk_bytes
                .min(usize::try_from(limits.max_chunk_bytes).unwrap_or(usize::MAX));
            options.max_object_header_bytes = options
                .max_object_header_bytes
                .min(usize::try_from(limits.max_object_header_bytes).unwrap_or(usize::MAX));
            options.chunk_cache_bytes = options.chunk_cache_bytes.min(options.max_chunk_bytes);
        }
        Self::open_with_options(path, options)
    }

    /// Open a NetCDF file with custom options.
    pub fn open_with_options(path: impl AsRef<Path>, options: NcOpenOptions) -> Result<Self> {
        Self::open_with_offline_policy(path, options, OfflineStoragePolicy::Sequential)
    }

    /// Open a NetCDF file enforcing `offline_policy` before reading header or
    /// payload bytes on detected tape/HSM offline stubs.
    pub fn open_with_offline_policy(
        path: impl AsRef<Path>,
        mut options: NcOpenOptions,
        offline_policy: OfflineStoragePolicy,
    ) -> Result<Self> {
        let path_ref = path.as_ref();
        #[cfg(feature = "archive")]
        let (resolved_path, resolved_member) = if options.archive_member.is_some() {
            (path_ref.to_path_buf(), options.archive_member.clone())
        } else if let Some(raw) = path_ref.to_str() {
            let (base, spec_member) = archive::split_archive_spec(raw)?;
            (
                Path::new(base).to_path_buf(),
                spec_member.map(str::to_string),
            )
        } else {
            (path_ref.to_path_buf(), None)
        };
        #[cfg(feature = "archive")]
        let path = resolved_path.as_path();
        #[cfg(not(feature = "archive"))]
        let path = path_ref;
        let mut file = io_guard::open_file_with_retry(path, options.retry_policy)?;
        if io_guard::detect_storage_medium(&file, Some(path)) == StorageMedium::TapeOrOffline {
            if offline_policy == OfflineStoragePolicy::FailFast {
                return Err(Error::Guard(GuardError::OfflineStorageRejected {
                    path: io_guard::display_clean_path(path),
                    medium: StorageMedium::TapeOrOffline.as_str(),
                }));
            }
            if options.cache_advice != CacheAdvice::StreamEvict {
                options.cache_advice = CacheAdvice::Sequential;
                io_guard::apply_file_open_advice(&file, CacheAdvice::Sequential);
            }
        }
        let file_policy = options.file_open_policy();
        let (magic, n) = read_magic_prefix(&mut file)?;
        let len = file.metadata()?.len();
        #[cfg(feature = "archive")]
        let (format, _offset) = {
            let (kind, plain) = archive::detect_plain_or_container(&magic[..n], len, |off, sz| {
                read_file_vec_at(&mut file, off, sz)
            })?;
            match (kind, plain) {
                (archive::ContainerKind::Plain, Some(pair)) if resolved_member.is_none() => pair,
                _ => {
                    let storage = archive::open_archive_file_with_kind(
                        file,
                        kind,
                        path,
                        resolved_member.as_deref(),
                        options.max_archive_bytes,
                    )?;
                    let mut inner_opts = options;
                    inner_opts.archive_member = None;
                    return Self::from_storage_plain_with_options(storage, inner_opts);
                }
            }
        };
        #[cfg(not(feature = "archive"))]
        let (format, _offset) = detect_format_past_user_block(&magic[..n], len, |offset| {
            let mut bytes = [0u8; 8];
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut bytes)?;
            Ok(bytes)
        })?;

        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                // Reuse the already-opened file handle across every storage mode (single open).
                let classic = match options.storage_mode {
                    NcStorageMode::Mmap => {
                        let file_arc = Arc::new(file);
                        let guards = io_guard::guard_mmap_file(
                            Arc::clone(&file_arc),
                            Some(path),
                            file_policy,
                        )?;
                        // SAFETY: caller opted into read-only memory mapping via `NcStorageMode::Mmap`;
                        // file must not be concurrently modified or truncated.
                        let mmap = unsafe { Mmap::map(file_arc.as_ref())? };
                        if file_policy.cache_advice != CacheAdvice::Default {
                            io_guard::advise_mmap_open(&mmap, file_policy.cache_advice);
                        }
                        classic::ClassicFile::from_mmap_with_guards(mmap, guards, format)?
                    }
                    NcStorageMode::BlockCache => {
                        #[cfg(feature = "netcdf4")]
                        {
                            let inner: DynStorage = Arc::new(FileStorage::from_file_with_policy(
                                file,
                                Some(path),
                                file_policy,
                            )?);
                            let cached: DynStorage =
                                Arc::new(BlockCacheStorage::with_defaults(inner));
                            classic::ClassicFile::from_storage(cached, format)?
                        }
                        #[cfg(not(feature = "netcdf4"))]
                        {
                            classic::ClassicFile::from_file_with_policy(
                                file,
                                Some(path),
                                format,
                                file_policy,
                            )?
                        }
                    }
                    NcStorageMode::Auto | NcStorageMode::File => {
                        classic::ClassicFile::from_file_with_policy(
                            file,
                            Some(path),
                            format,
                            file_policy,
                        )?
                    }
                }
                .with_max_read_bytes(options.max_read_bytes);
                Ok(NcFile {
                    format,
                    inner: NcFileInner::Classic(classic),
                })
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                #[cfg(feature = "netcdf4")]
                {
                    let nc4 = nc4::Nc4File::open_from_file(file, Some(path), options)?;
                    Ok(NcFile::from_nc4(nc4))
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = options;
                    Err(Error::Nc4NotEnabled)
                }
            }
            NcFormat::Hdf4 => {
                #[cfg(feature = "hdf4")]
                {
                    let storage: DynStorage = match options.storage_mode {
                        NcStorageMode::BlockCache => {
                            #[cfg(feature = "netcdf4")]
                            {
                                let inner: DynStorage =
                                    Arc::new(FileStorage::from_file_with_policy(
                                        file,
                                        Some(path),
                                        file_policy,
                                    )?);
                                Arc::new(BlockCacheStorage::with_defaults(inner))
                            }
                            #[cfg(not(feature = "netcdf4"))]
                            {
                                Arc::new(FileStorage::from_file_with_policy(
                                    file,
                                    Some(path),
                                    file_policy,
                                )?)
                            }
                        }
                        _ => Arc::new(FileStorage::from_file_with_policy(
                            file,
                            Some(path),
                            file_policy,
                        )?),
                    };
                    let h4 = hdf4::Hdf4File::from_storage_with_options(storage, options)?;
                    Ok(NcFile {
                        format,
                        inner: NcFileInner::Hdf4(Box::new(h4)),
                    })
                }
                #[cfg(not(feature = "hdf4"))]
                {
                    let _ = options;
                    Err(Error::UnsupportedFeature(
                        "HDF4 support is not enabled (enable 'hdf4' feature)".into(),
                    ))
                }
            }
        }
    }
}

/// Lazy iterator over slices of a variable along a given dimension.
pub struct NcSliceIterator<'f, T: NcReadable> {
    file: &'f NcFile,
    name: String,
    dim: usize,
    dim_size: u64,
    current: u64,
    ndim: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<'f, T: NcReadable> Iterator for NcSliceIterator<'f, T> {
    type Item = Result<ArrayD<T>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current >= self.dim_size {
            return None;
        }
        let mut selections = Vec::with_capacity(self.ndim);
        for d in 0..self.ndim {
            if d == self.dim {
                selections.push(NcSliceInfoElem::Index(self.current));
            } else {
                selections.push(NcSliceInfoElem::Slice {
                    start: 0,
                    end: u64::MAX,
                    step: 1,
                });
            }
        }
        let selection = NcSliceInfo { selections };
        self.current += 1;
        Some(self.file.read_variable_slice::<T>(&self.name, &selection))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining_u64 = self.dim_size.saturating_sub(self.current);
        let remaining = remaining_u64.min(usize::MAX as u64) as usize;
        (remaining, Some(remaining))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "netcdf4")]
    use std::sync::Arc;
    #[cfg(feature = "netcdf4")]
    use std::sync::Mutex;

    fn detect_in_bytes(data: &[u8]) -> Result<(NcFormat, u64)> {
        let prefix = &data[..data.len().min(8)];
        detect_format_past_user_block(prefix, data.len() as u64, |offset| {
            Ok(magic_bytes(&data[offset as usize..]))
        })
    }

    #[test]
    fn detects_hdf5_past_a_user_block() {
        for offset in [512, 1024, 4096] {
            let mut data = vec![0u8; offset];
            data.extend_from_slice(&HDF5_MAGIC);
            assert_eq!(
                detect_in_bytes(&data).unwrap(),
                (NcFormat::Nc4, offset as u64)
            );
        }
    }

    #[test]
    fn user_block_search_only_checks_offsets_hdf5_allows() {
        let mut data = vec![0u8; 700];
        data.extend_from_slice(&HDF5_MAGIC);
        assert!(matches!(detect_in_bytes(&data), Err(Error::InvalidMagic)));
    }

    #[test]
    fn user_block_search_leaves_other_errors_alone() {
        assert!(matches!(
            detect_in_bytes(b"CDF\x09rest_of_file"),
            Err(Error::UnsupportedVersion(9))
        ));
        assert!(matches!(detect_in_bytes(b"CD"), Err(Error::InvalidMagic)));
    }

    #[test]
    fn detect_cdf1() {
        let data = b"CDF\x01rest_of_file";
        assert_eq!(detect_format(data).unwrap(), NcFormat::Classic);
    }

    #[test]
    fn detect_cdf2() {
        let data = b"CDF\x02rest_of_file";
        assert_eq!(detect_format(data).unwrap(), NcFormat::Offset64);
    }

    #[test]
    fn detect_cdf5() {
        let data = b"CDF\x05rest_of_file";
        assert_eq!(detect_format(data).unwrap(), NcFormat::Cdf5);
    }

    #[test]
    fn detect_hdf5() {
        let mut data = vec![0x89, b'H', b'D', b'F', 0x0D, 0x0A, 0x1A, 0x0A];
        data.extend_from_slice(b"rest_of_file");
        assert_eq!(detect_format(&data).unwrap(), NcFormat::Nc4);
    }

    #[test]
    fn detect_invalid_magic() {
        let data = b"XXXX";
        assert!(matches!(
            detect_format(data).unwrap_err(),
            Error::InvalidMagic
        ));
    }

    #[test]
    fn detect_unsupported_version() {
        let data = b"CDF\x03";
        assert!(matches!(
            detect_format(data).unwrap_err(),
            Error::UnsupportedVersion(3)
        ));
    }

    #[test]
    fn detect_too_short() {
        let data = b"CD";
        assert!(matches!(
            detect_format(data).unwrap_err(),
            Error::InvalidMagic
        ));
    }

    #[test]
    fn from_bytes_minimal_cdf1() {
        // Minimal valid CDF-1 file: magic + numrecs + absent dim/att/var lists.
        let mut data = Vec::new();
        data.extend_from_slice(b"CDF\x01");
        data.extend_from_slice(&0u32.to_be_bytes()); // numrecs = 0
                                                     // dim_list: ABSENT
        data.extend_from_slice(&0u32.to_be_bytes()); // tag = 0
        data.extend_from_slice(&0u32.to_be_bytes()); // count = 0
                                                     // att_list: ABSENT
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        // var_list: ABSENT
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());

        let file = NcFile::from_bytes(&data).unwrap();
        assert_eq!(file.format(), NcFormat::Classic);
        assert!(file.dimensions().unwrap().is_empty());
        assert!(file.variables().unwrap().is_empty());
        assert!(file.global_attributes().unwrap().is_empty());
    }

    #[cfg(feature = "netcdf4")]
    struct CountingStorage {
        data: Arc<[u8]>,
        reads: Mutex<Vec<(u64, usize)>>,
    }

    #[cfg(feature = "netcdf4")]
    impl CountingStorage {
        fn new(data: Vec<u8>) -> Self {
            Self {
                data: Arc::<[u8]>::from(data),
                reads: Mutex::new(Vec::new()),
            }
        }

        fn reads(&self) -> Vec<(u64, usize)> {
            self.reads.lock().unwrap().clone()
        }
    }

    #[cfg(feature = "netcdf4")]
    impl hdf5_reader::Storage for CountingStorage {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_range(
            &self,
            offset: u64,
            len: usize,
        ) -> hdf5_reader::error::Result<hdf5_reader::StorageBuffer> {
            self.reads.lock().unwrap().push((offset, len));
            let start = usize::try_from(offset)
                .map_err(|_| hdf5_reader::error::Error::OffsetOutOfBounds(offset))?;
            let end = start
                .checked_add(len)
                .ok_or(hdf5_reader::error::Error::OffsetOutOfBounds(offset))?;
            if end > self.data.len() {
                return Err(hdf5_reader::error::Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: self.len().saturating_sub(offset),
                });
            }
            Ok(hdf5_reader::StorageBuffer::from_vec(
                self.data[start..end].to_vec(),
            ))
        }
    }

    #[cfg(feature = "netcdf4")]
    fn classic_large_offset_fixture() -> Vec<u8> {
        fn write_name(buf: &mut Vec<u8>, name: &str) {
            buf.extend_from_slice(&(name.len() as u32).to_be_bytes());
            buf.extend_from_slice(name.as_bytes());
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        }

        const DATA_OFFSET: usize = 70 * 1024;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_name(&mut buf, "x");
        buf.extend_from_slice(&4u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_name(&mut buf, "data");
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        buf.extend_from_slice(&16u32.to_be_bytes());
        buf.extend_from_slice(&(DATA_OFFSET as u32).to_be_bytes());

        buf.resize(DATA_OFFSET, 0);
        for value in [10i32, 20, 30, 40] {
            buf.extend_from_slice(&value.to_be_bytes());
        }
        buf
    }

    fn write_cdf1_name(buf: &mut Vec<u8>, name: &str) {
        buf.extend_from_slice(&(name.len() as u32).to_be_bytes());
        buf.extend_from_slice(name.as_bytes());
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn write_cdf5_count(buf: &mut Vec<u8>, value: u64) {
        buf.extend_from_slice(&value.to_be_bytes());
    }

    fn write_cdf5_name(buf: &mut Vec<u8>, name: &str) {
        write_cdf5_count(buf, name.len() as u64);
        buf.extend_from_slice(name.as_bytes());
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn cdf5_huge_dimension_fixture() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x05");
        write_cdf5_count(&mut buf, 0);

        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        write_cdf5_count(&mut buf, 1);
        write_cdf5_name(&mut buf, "n");
        write_cdf5_count(&mut buf, u64::MAX);

        buf.extend_from_slice(&0u32.to_be_bytes());
        write_cdf5_count(&mut buf, 0);

        buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        write_cdf5_count(&mut buf, 1);
        write_cdf5_name(&mut buf, "big");
        write_cdf5_count(&mut buf, 1);
        write_cdf5_count(&mut buf, 0);
        buf.extend_from_slice(&0u32.to_be_bytes());
        write_cdf5_count(&mut buf, 0);
        buf.extend_from_slice(&4u32.to_be_bytes());
        write_cdf5_count(&mut buf, 4);
        let offset_pos = buf.len();
        buf.extend_from_slice(&0u64.to_be_bytes());

        let data_offset = buf.len() as u64;
        buf[offset_pos..offset_pos + 8].copy_from_slice(&data_offset.to_be_bytes());
        buf.extend_from_slice(&123i32.to_be_bytes());
        buf
    }

    fn subfiling_marker_fixture() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "_PnetCDF_SubFiling_enabled");
        buf.extend_from_slice(&4u32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&1i32.to_be_bytes());

        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf
    }

    fn streaming_cdf1_record_fixture(values: &[i32], trailing: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&u32::MAX.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "time");
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "temp");
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        let offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_be_bytes());

        let data_offset = buf.len() as u32;
        buf[offset_pos..offset_pos + 4].copy_from_slice(&data_offset.to_be_bytes());

        for value in values {
            buf.extend_from_slice(&value.to_be_bytes());
        }
        buf.extend_from_slice(trailing);
        buf
    }

    fn streaming_cdf2_record_fixture(values: &[i32]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x02");
        buf.extend_from_slice(&u32::MAX.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "time");
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "temp");
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        let offset_pos = buf.len();
        buf.extend_from_slice(&0u64.to_be_bytes());

        let data_offset = buf.len() as u64;
        buf[offset_pos..offset_pos + 8].copy_from_slice(&data_offset.to_be_bytes());

        for value in values {
            buf.extend_from_slice(&value.to_be_bytes());
        }
        buf
    }

    fn streaming_cdf1_two_record_var_fixture(records: &[(i32, i16)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&u32::MAX.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "time");
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());

        buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        buf.extend_from_slice(&2u32.to_be_bytes());

        write_cdf1_name(&mut buf, "temp");
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        buf.extend_from_slice(&4u32.to_be_bytes());
        let temp_offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_be_bytes());

        write_cdf1_name(&mut buf, "flag");
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&3u32.to_be_bytes());
        buf.extend_from_slice(&2u32.to_be_bytes());
        let flag_offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_be_bytes());

        let data_offset = buf.len() as u32;
        let flag_offset = data_offset + 4;
        buf[temp_offset_pos..temp_offset_pos + 4].copy_from_slice(&data_offset.to_be_bytes());
        buf[flag_offset_pos..flag_offset_pos + 4].copy_from_slice(&flag_offset.to_be_bytes());

        for &(temp, flag) in records {
            buf.extend_from_slice(&temp.to_be_bytes());
            buf.extend_from_slice(&flag.to_be_bytes());
            buf.extend_from_slice(&[0, 0]);
        }
        buf
    }

    #[test]
    fn cdf5_huge_dimension_can_slice_but_full_read_errors_cleanly() {
        let file = NcFile::from_bytes(&cdf5_huge_dimension_fixture()).unwrap();
        let selection = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Index(0)],
        };

        let sliced: ndarray::ArrayD<i32> = file.read_variable_slice("big", &selection).unwrap();
        assert_eq!(sliced.as_slice().unwrap(), &[123]);

        let err = file.read_variable::<i32>("big").unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn classic_subfiling_marker_returns_unsupported_feature() {
        let err = match NcFile::from_bytes(&subfiling_marker_fixture()) {
            Ok(_) => panic!("subfiling marker should be rejected"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            Error::UnsupportedFeature(message) if message.contains("PnetCDF subfiling")
        ));
    }

    #[test]
    fn streaming_cdf1_numrecs_are_derived_from_file_length() {
        let file = NcFile::from_bytes(&streaming_cdf1_record_fixture(&[10, 20, 30], &[])).unwrap();

        assert_eq!(file.as_classic().unwrap().numrecs(), 3);
        assert_eq!(file.dimension("time").unwrap().size, 3);
        assert_eq!(file.variable("temp").unwrap().shape(), vec![3]);

        let values: ndarray::ArrayD<i32> = file.read_variable("temp").unwrap();
        assert_eq!(values.as_slice().unwrap(), &[10, 20, 30]);
    }

    #[test]
    fn streaming_cdf1_numrecs_ignore_trailing_partial_record() {
        let file =
            NcFile::from_bytes(&streaming_cdf1_record_fixture(&[10, 20], &[0xAA, 0xBB])).unwrap();

        assert_eq!(file.as_classic().unwrap().numrecs(), 2);
        assert_eq!(file.variable("temp").unwrap().shape(), vec![2]);

        let values: ndarray::ArrayD<i32> = file.read_variable("temp").unwrap();
        assert_eq!(values.as_slice().unwrap(), &[10, 20]);
    }

    #[test]
    fn streaming_cdf2_numrecs_are_derived_from_file_length() {
        let file = NcFile::from_bytes(&streaming_cdf2_record_fixture(&[10, 20, 30])).unwrap();

        assert_eq!(file.format(), NcFormat::Offset64);
        assert_eq!(file.as_classic().unwrap().numrecs(), 3);
        assert_eq!(file.dimension("time").unwrap().size, 3);
        assert_eq!(file.variable("temp").unwrap().shape(), vec![3]);

        let values: ndarray::ArrayD<i32> = file.read_variable("temp").unwrap();
        assert_eq!(values.as_slice().unwrap(), &[10, 20, 30]);
    }

    #[test]
    fn streaming_cdf1_numrecs_use_full_stride_for_multiple_record_variables() {
        let file = NcFile::from_bytes(&streaming_cdf1_two_record_var_fixture(&[
            (10, 1),
            (20, 2),
            (30, 3),
        ]))
        .unwrap();

        assert_eq!(file.as_classic().unwrap().numrecs(), 3);
        assert_eq!(file.variable("temp").unwrap().shape(), vec![3]);
        assert_eq!(file.variable("flag").unwrap().shape(), vec![3]);

        let temps: ndarray::ArrayD<i32> = file.read_variable("temp").unwrap();
        let flags: ndarray::ArrayD<i16> = file.read_variable("flag").unwrap();
        assert_eq!(temps.as_slice().unwrap(), &[10, 20, 30]);
        assert_eq!(flags.as_slice().unwrap(), &[1, 2, 3]);
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn classic_interleaved_record_slice_coalesces_range_reads() {
        let records: Vec<(i32, i16)> = (0..16).map(|i| (i * 10, i as i16)).collect();
        let fixture = streaming_cdf1_two_record_var_fixture(&records);
        let storage = Arc::new(CountingStorage::new(fixture));
        let file = NcFile::from_storage(storage.clone()).unwrap();
        let reads_before = storage.reads().len();
        let selection = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 0,
                end: 16,
                step: 1,
            }],
        };
        let temps: ndarray::ArrayD<i32> = file.read_variable_slice("temp", &selection).unwrap();
        assert_eq!(
            temps.as_slice().unwrap(),
            &(0..16).map(|i| i * 10).collect::<Vec<_>>()[..]
        );
        // All 16 interleaved records fit in a single coalesced window read.
        assert_eq!(storage.reads().len() - reads_before, 1);

        let reads_before_strided = storage.reads().len();
        let strided = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 1,
                end: 16,
                step: 2,
            }],
        };
        let even_temps: ndarray::ArrayD<i32> = file.read_variable_slice("temp", &strided).unwrap();
        assert_eq!(
            even_temps.as_slice().unwrap(),
            &(1..16).step_by(2).map(|i| i * 10).collect::<Vec<_>>()[..]
        );
        assert_eq!(storage.reads().len() - reads_before_strided, 1);
    }

    #[test]
    fn classic_latin1_attribute_and_char_encoding_preserve_bytes() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&0u32.to_be_bytes());
        // dim_list: strlen = 8
        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "strlen");
        buf.extend_from_slice(&8u32.to_be_bytes());
        // global attr: title = b"Universit\xe4t" (Latin-1)
        let title = b"Universit\xe4t";
        buf.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "title");
        buf.extend_from_slice(&2u32.to_be_bytes()); // NC_CHAR
        buf.extend_from_slice(&(title.len() as u32).to_be_bytes());
        buf.extend_from_slice(title);
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        // var_list: 1 char variable "name" with _Encoding = "latin-1"
        buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "name");
        buf.extend_from_slice(&1u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        // var attrs: _Encoding = "latin-1"
        let enc = b"latin-1";
        buf.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
        buf.extend_from_slice(&1u32.to_be_bytes());
        write_cdf1_name(&mut buf, "_Encoding");
        buf.extend_from_slice(&2u32.to_be_bytes());
        buf.extend_from_slice(&(enc.len() as u32).to_be_bytes());
        buf.extend_from_slice(enc);
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&2u32.to_be_bytes()); // NC_CHAR
        buf.extend_from_slice(&8u32.to_be_bytes()); // vsize
        let offset_pos = buf.len();
        buf.extend_from_slice(&0u32.to_be_bytes());
        let data_offset = buf.len() as u32;
        buf[offset_pos..offset_pos + 4].copy_from_slice(&data_offset.to_be_bytes());
        // Bytes 0xC3 0xA9 are valid UTF-8 ("é") but must decode as "Ã©" under _Encoding="latin-1".
        buf.extend_from_slice(b"Z\xfcrich\xc3\xa9");

        let file = NcFile::from_bytes(&buf).unwrap();
        assert_eq!(
            file.global_attribute("title")
                .unwrap()
                .value
                .as_string()
                .unwrap(),
            "Universität"
        );
        assert_eq!(file.read_variable_as_string("name").unwrap(), "ZürichÃ©");
        assert_eq!(
            file.read_variable_string_bytes("name").unwrap(),
            vec![b"Z\xfcrich\xc3\xa9".to_vec()]
        );
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn streaming_cdf1_from_storage_derives_numrecs() {
        let file = NcFile::from_storage(Arc::new(BytesStorage::new(
            streaming_cdf1_record_fixture(&[10, 20, 30], &[]),
        )))
        .unwrap();

        assert_eq!(file.as_classic().unwrap().numrecs(), 3);
        assert_eq!(file.dimension("time").unwrap().size, 3);

        let values: ndarray::ArrayD<i32> = file.read_variable("temp").unwrap();
        assert_eq!(values.as_slice().unwrap(), &[10, 20, 30]);
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn classic_from_storage_keeps_open_range_backed() {
        let data = classic_large_offset_fixture();
        let full_len = data.len();
        let storage = Arc::new(CountingStorage::new(data));

        let file = NcFile::from_storage(storage.clone()).unwrap();
        assert_eq!(file.format(), NcFormat::Classic);
        assert!(!storage
            .reads()
            .iter()
            .any(|&(offset, len)| offset == 0 && len == full_len));

        let values: ndarray::ArrayD<i32> = file.read_variable("data").unwrap();
        assert_eq!(values.as_slice().unwrap(), &[10, 20, 30, 40]);
        assert!(storage
            .reads()
            .iter()
            .any(|&(offset, len)| { offset == (70 * 1024) as u64 && len == 16 }));
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn classic_from_storage_slice_reads_planned_range() {
        let storage = Arc::new(CountingStorage::new(classic_large_offset_fixture()));
        let file = NcFile::from_storage(storage.clone()).unwrap();
        let selection = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 1,
                end: 3,
                step: 1,
            }],
        };

        let values: ndarray::ArrayD<i32> = file.read_variable_slice("data", &selection).unwrap();
        assert_eq!(values.as_slice().unwrap(), &[20, 30]);
        assert!(storage
            .reads()
            .iter()
            .any(|&(offset, len)| { offset == (70 * 1024 + 4) as u64 && len == 8 }));
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn from_storage_minimal_cdf1() {
        // Minimal valid CDF-1 file: magic + numrecs + absent dim/att/var lists.
        let mut data = Vec::new();
        data.extend_from_slice(b"CDF\x01");
        data.extend_from_slice(&0u32.to_be_bytes()); // numrecs = 0
                                                     // dim_list: ABSENT
        data.extend_from_slice(&0u32.to_be_bytes()); // tag = 0
        data.extend_from_slice(&0u32.to_be_bytes()); // count = 0
                                                     // att_list: ABSENT
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        // var_list: ABSENT
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());

        let file = NcFile::from_storage(Arc::new(BytesStorage::new(data))).unwrap();
        assert_eq!(file.format(), NcFormat::Classic);
        assert!(file.dimensions().unwrap().is_empty());
        assert!(file.variables().unwrap().is_empty());
        assert!(file.global_attributes().unwrap().is_empty());
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn from_storage_short_input_reports_invalid_magic() {
        let err = NcFile::from_storage(Arc::new(BytesStorage::new(vec![b'C', b'D'])))
            .err()
            .expect("short storage should not parse as NetCDF");
        assert!(matches!(err, Error::InvalidMagic));
    }

    #[test]
    fn from_bytes_cdf1_with_data() {
        // Build a CDF-1 file with one dimension, one global attribute, and one variable.
        let mut data = Vec::new();
        data.extend_from_slice(b"CDF\x01");
        data.extend_from_slice(&0u32.to_be_bytes()); // numrecs = 0

        // dim_list: 1 dimension "x" with size 3
        data.extend_from_slice(&0x0000_000Au32.to_be_bytes()); // NC_DIMENSION tag
        data.extend_from_slice(&1u32.to_be_bytes()); // nelems = 1
                                                     // name "x": length=1, "x", 3 bytes padding
        data.extend_from_slice(&1u32.to_be_bytes());
        data.push(b'x');
        data.extend_from_slice(&[0, 0, 0]); // padding to 4
                                            // dim size
        data.extend_from_slice(&3u32.to_be_bytes());

        // att_list: 1 attribute "title" = "test"
        data.extend_from_slice(&0x0000_000Cu32.to_be_bytes()); // NC_ATTRIBUTE tag
        data.extend_from_slice(&1u32.to_be_bytes()); // nelems = 1
                                                     // name "title"
        data.extend_from_slice(&5u32.to_be_bytes());
        data.extend_from_slice(b"title");
        data.extend_from_slice(&[0, 0, 0]); // padding
                                            // nc_type = NC_CHAR = 2
        data.extend_from_slice(&2u32.to_be_bytes());
        // nvalues = 4
        data.extend_from_slice(&4u32.to_be_bytes());
        data.extend_from_slice(b"test"); // exactly 4 bytes, no padding needed

        // var_list: 1 variable "vals" with dim x, type float
        data.extend_from_slice(&0x0000_000Bu32.to_be_bytes()); // NC_VARIABLE tag
        data.extend_from_slice(&1u32.to_be_bytes()); // nelems = 1
                                                     // name "vals"
        data.extend_from_slice(&4u32.to_be_bytes());
        data.extend_from_slice(b"vals");
        // ndims = 1
        data.extend_from_slice(&1u32.to_be_bytes());
        // dimid = 0
        data.extend_from_slice(&0u32.to_be_bytes());
        // att_list: absent
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        // nc_type = NC_FLOAT = 5
        data.extend_from_slice(&5u32.to_be_bytes());
        // vsize = 12 (3 floats * 4 bytes)
        data.extend_from_slice(&12u32.to_be_bytes());
        // begin (offset): we'll put data right after this header
        let data_offset = data.len() as u32 + 4; // +4 for this field itself
        data.extend_from_slice(&data_offset.to_be_bytes());

        // Now append the variable data: 3 floats
        data.extend_from_slice(&1.5f32.to_be_bytes());
        data.extend_from_slice(&2.5f32.to_be_bytes());
        data.extend_from_slice(&3.5f32.to_be_bytes());

        let file = NcFile::from_bytes(&data).unwrap();
        assert_eq!(file.format(), NcFormat::Classic);
        assert_eq!(file.dimensions().unwrap().len(), 1);
        assert_eq!(file.dimensions().unwrap()[0].name, "x");
        assert_eq!(file.dimensions().unwrap()[0].size, 3);

        assert_eq!(file.global_attributes().unwrap().len(), 1);
        assert_eq!(file.global_attributes().unwrap()[0].name, "title");
        assert_eq!(
            file.global_attributes().unwrap()[0]
                .value
                .as_string()
                .unwrap(),
            "test"
        );

        assert_eq!(file.variables().unwrap().len(), 1);
        let var = file.variable("vals").unwrap();
        assert_eq!(var.dtype(), &NcType::Float);
        assert_eq!(var.shape(), vec![3]);

        // Read the actual data through the classic file.
        let classic = file.as_classic().unwrap();
        let arr: ndarray::ArrayD<f32> = classic.read_variable("vals").unwrap();
        assert_eq!(arr.shape(), &[3]);
        assert_eq!(arr[[0]], 1.5f32);
        assert_eq!(arr[[1]], 2.5f32);
        assert_eq!(arr[[2]], 3.5f32);
    }

    #[test]
    fn variable_not_found() {
        let mut data = Vec::new();
        data.extend_from_slice(b"CDF\x01");
        data.extend_from_slice(&0u32.to_be_bytes());
        // All absent.
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());

        let file = NcFile::from_bytes(&data).unwrap();
        assert!(matches!(
            file.variable("nonexistent").unwrap_err(),
            Error::VariableNotFound(_)
        ));
    }

    #[test]
    fn group_not_found() {
        let mut data = Vec::new();
        data.extend_from_slice(b"CDF\x01");
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());
        data.extend_from_slice(&0u32.to_be_bytes());

        let file = NcFile::from_bytes(&data).unwrap();
        assert!(matches!(
            file.group("nonexistent").unwrap_err(),
            Error::GroupNotFound(_)
        ));
    }

    #[cfg(feature = "cf")]
    mod cf_nested {
        use super::super::*;
        use crate::types::{NcAttrValue, NcAttribute};

        fn dim(name: &str, size: u64) -> NcDimension {
            NcDimension {
                name: name.into(),
                size,
                is_unlimited: false,
            }
        }

        fn var(name: &str, dims: Vec<NcDimension>, attrs: Vec<(&str, &str)>) -> NcVariable {
            NcVariable {
                name: name.into(),
                dimensions: dims,
                dtype: NcType::Double,
                attributes: attrs
                    .into_iter()
                    .map(|(k, v)| NcAttribute {
                        name: k.into(),
                        value: NcAttrValue::Chars(v.into()),
                    })
                    .collect(),
                data_offset: 0,
                _data_size: 0,
                is_record_var: false,
                record_size: 0,
                chunk_shape: None,
            }
        }

        fn nested_tree() -> (NcGroup, NcVariable) {
            let time = var(
                "time",
                vec![dim("time", 3)],
                vec![("units", "days since 2000-01-01")],
            );
            let lat = var("lat", vec![dim("lat", 2)], vec![("units", "degrees_north")]);
            let temp = var("temp", vec![dim("time", 3), dim("lat", 2)], vec![]);
            let sub = NcGroup {
                name: "sub".into(),
                dimensions: vec![],
                variables: vec![temp.clone()],
                attributes: vec![],
                groups: vec![],
            };
            let root = NcGroup {
                name: "/".into(),
                dimensions: vec![dim("time", 3), dim("lat", 2)],
                variables: vec![time, lat],
                attributes: vec![],
                groups: vec![sub],
            };
            (root, temp)
        }

        #[test]
        fn nested_group_variable_finds_ancestor_time_coordinate() {
            let (root, temp) = nested_tree();
            let found = variable_time_coordinate_in_tree(&root, &temp, "sub/temp")
                .unwrap()
                .unwrap();
            assert_eq!(found.variable.name(), "time");
        }

        #[test]
        fn nested_group_variable_finds_ancestor_axes() {
            let (root, temp) = nested_tree();
            let axes = variable_axes_in_tree(&root, &temp, "sub/temp");
            let names: Vec<&str> = axes.iter().map(|a| a.variable.name()).collect();
            assert_eq!(names, vec!["time", "lat"]);
            assert_eq!(cf::ancestor_groups(&root, "sub/temp").len(), 2);
            assert_eq!(cf::ancestor_groups(&root, "/temp").len(), 1);
        }

        #[test]
        fn nested_group_variable_finds_ancestor_bounds_and_crs() {
            let lat_bnds = var("lat_bnds", vec![dim("lat", 2), dim("nv", 2)], vec![]);
            let crs = var(
                "crs",
                vec![],
                vec![("grid_mapping_name", "latitude_longitude")],
            );
            let lat = var(
                "lat",
                vec![dim("lat", 2)],
                vec![("units", "degrees_north"), ("bounds", "lat_bnds")],
            );
            let temp = var("temp", vec![dim("lat", 2)], vec![("grid_mapping", "crs")]);
            let sub = NcGroup {
                name: "sub".into(),
                dimensions: vec![],
                variables: vec![lat.clone(), temp.clone()],
                attributes: vec![],
                groups: vec![],
            };
            let root = NcGroup {
                name: "/".into(),
                dimensions: vec![dim("lat", 2), dim("nv", 2)],
                variables: vec![lat_bnds, crs],
                attributes: vec![],
                groups: vec![sub],
            };

            let bounds = cf::find_bounds_variable_in_tree(&root, &lat, "sub/lat").unwrap();
            assert_eq!(bounds.name(), "lat_bnds");
            let found_crs = cf::extract_crs_in_tree(&root, &temp, "sub/temp").unwrap();
            assert!(found_crs.is_geographic());
            assert_eq!(found_crs.epsg, Some(4326));
        }
    }

    mod native_cf_decode {
        use super::super::*;
        use super::{write_cdf5_count, write_cdf5_name};

        fn write_cdf5_var(
            var_name: &str,
            nc_type_code: u32,
            elem_size: u64,
            attrs: &[(&str, u32, &[u8], u64)],
            payload: &[u8],
        ) -> Vec<u8> {
            let count = (payload.len() as u64) / elem_size;
            let mut buf = Vec::new();
            buf.extend_from_slice(b"CDF\x05");
            write_cdf5_count(&mut buf, 0);
            buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
            write_cdf5_count(&mut buf, 1);
            write_cdf5_name(&mut buf, "x");
            write_cdf5_count(&mut buf, count);
            buf.extend_from_slice(&0u32.to_be_bytes());
            write_cdf5_count(&mut buf, 0);
            buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
            write_cdf5_count(&mut buf, 1);
            write_cdf5_name(&mut buf, var_name);
            write_cdf5_count(&mut buf, 1);
            write_cdf5_count(&mut buf, 0);
            if attrs.is_empty() {
                buf.extend_from_slice(&0u32.to_be_bytes());
                write_cdf5_count(&mut buf, 0);
            } else {
                buf.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
                write_cdf5_count(&mut buf, attrs.len() as u64);
                for &(aname, atype, adata, nelems) in attrs {
                    write_cdf5_name(&mut buf, aname);
                    buf.extend_from_slice(&atype.to_be_bytes());
                    write_cdf5_count(&mut buf, nelems);
                    buf.extend_from_slice(adata);
                    let pad = (4 - (adata.len() % 4)) % 4;
                    buf.resize(buf.len() + pad, 0);
                }
            }
            buf.extend_from_slice(&nc_type_code.to_be_bytes());
            write_cdf5_count(&mut buf, payload.len() as u64);
            let offset_pos = buf.len();
            buf.extend_from_slice(&0u64.to_be_bytes());
            let data_offset = buf.len() as u64;
            buf[offset_pos..offset_pos + 8].copy_from_slice(&data_offset.to_be_bytes());
            buf.extend_from_slice(payload);
            buf
        }

        #[test]
        fn int64_and_uint64_masking_and_unsigned_avoid_f64_collapse() {
            let i64_bytes: Vec<u8> = [i64::MIN, netcdf_core::NC_FILL_INT64, i64::MIN + 512]
                .into_iter()
                .flat_map(i64::to_be_bytes)
                .collect();
            let i64_file =
                NcFile::from_bytes(&write_cdf5_var("ll", 10, 8, &[], &i64_bytes)).unwrap();
            let masked = i64_file.read_variable_masked("ll").unwrap();
            assert_eq!(masked[[0]], i64::MIN as f64);
            assert!(masked[[1]].is_nan());
            assert_eq!(masked[[2]], (i64::MIN + 512) as f64);
            let slice = i64_file
                .read_variable_slice_masked("ll", &NcSliceInfo::all(1))
                .unwrap();
            assert!(slice[[0]].is_finite());
            assert!(slice[[1]].is_nan());
            assert!(slice[[2]].is_finite());

            let u64_bytes: Vec<u8> = [u64::MAX, netcdf_core::NC_FILL_UINT64, u64::MAX - 1023]
                .into_iter()
                .flat_map(u64::to_be_bytes)
                .collect();
            let u64_file =
                NcFile::from_bytes(&write_cdf5_var("ull", 11, 8, &[], &u64_bytes)).unwrap();
            let masked = u64_file.read_variable_masked("ull").unwrap();
            assert_eq!(masked[[0]], u64::MAX as f64);
            assert!(masked[[1]].is_nan());
            assert_eq!(masked[[2]], (u64::MAX - 1023) as f64);

            let u64_signed_file = NcFile::from_bytes(&write_cdf5_var(
                "ull_s",
                11,
                8,
                &[("_Unsigned", 2, b"false", 5)],
                &u64::MAX.to_be_bytes(),
            ))
            .unwrap();
            assert_eq!(
                u64_signed_file.read_variable_masked("ull_s").unwrap()[[0]],
                -1.0
            );
            assert_eq!(
                u64_signed_file.read_variable_unpacked("ull_s").unwrap()[[0]],
                -1.0
            );
        }

        #[test]
        fn f32_decode_masks_default_int_and_uint_fills() {
            let i32_bytes: Vec<u8> = [1, netcdf_core::NC_FILL_INT, i32::MIN]
                .into_iter()
                .flat_map(i32::to_be_bytes)
                .collect();
            let i32_file =
                NcFile::from_bytes(&write_cdf5_var("iv", 4, 4, &[], &i32_bytes)).unwrap();
            let full = i32_file.read_variable_unpacked_masked_f32("iv").unwrap();
            let sliced = i32_file
                .read_variable_slice_unpacked_masked_f32("iv", &NcSliceInfo::all(1))
                .unwrap();
            for arr in [&full, &sliced] {
                assert_eq!(arr[[0]], 1.0);
                assert!(arr[[1]].is_nan());
                assert!(arr[[2]].is_finite());
            }

            let u32_bytes: Vec<u8> = [1, netcdf_core::NC_FILL_UINT, netcdf_core::NC_FILL_UINT - 1]
                .into_iter()
                .flat_map(u32::to_be_bytes)
                .collect();
            let u32_file =
                NcFile::from_bytes(&write_cdf5_var("uv", 9, 4, &[], &u32_bytes)).unwrap();
            let full = u32_file.read_variable_unpacked_masked_f32("uv").unwrap();
            let sliced = u32_file
                .read_variable_slice_unpacked_masked_f32("uv", &NcSliceInfo::all(1))
                .unwrap();
            for arr in [&full, &sliced] {
                assert_eq!(arr[[0]], 1.0);
                assert!(arr[[1]].is_nan());
                assert!(arr[[2]].is_finite());
            }
        }

        #[test]
        fn decoded_dtype_selection_matches_xarray_float_rules() {
            let f32_bytes: Vec<u8> = [1.0f32, -999.0, 3.0]
                .into_iter()
                .flat_map(f32::to_be_bytes)
                .collect();
            let f32_fill = (-999.0f32).to_be_bytes();
            let f32_file = NcFile::from_bytes(&write_cdf5_var(
                "f",
                5,
                4,
                &[("_FillValue", 5, &f32_fill, 1)],
                &f32_bytes,
            ))
            .unwrap();
            assert!(matches!(
                f32_file
                    .read_variable_decoded("f", true, false, true)
                    .unwrap(),
                CfDecodedArray::Float32(_)
            ));
            assert!(matches!(
                f32_file
                    .read_variable_slice_decoded("f", &NcSliceInfo::all(1), true, true, true)
                    .unwrap(),
                CfDecodedArray::Float32(_)
            ));

            let i16_bytes: Vec<u8> = [1i16, -32767, -1]
                .into_iter()
                .flat_map(i16::to_be_bytes)
                .collect();
            let i16_uns = NcFile::from_bytes(&write_cdf5_var(
                "s_unsigned",
                3,
                2,
                &[("_Unsigned", 2, b"true", 4)],
                &i16_bytes,
            ))
            .unwrap();
            let CfDecodedArray::Float32(vals) = i16_uns
                .read_variable_decoded("s_unsigned", true, false, true)
                .unwrap()
            else {
                panic!("expected Float32 for unsigned short");
            };
            assert_eq!(vals.as_slice().unwrap(), &[1.0, 32769.0, 65535.0]);

            let f64_scale = 0.01f64.to_be_bytes();
            let f32_wide = NcFile::from_bytes(&write_cdf5_var(
                "fw",
                5,
                4,
                &[("scale_factor", 6, &f64_scale, 1)],
                &f32_bytes,
            ))
            .unwrap();
            assert!(matches!(
                f32_wide
                    .read_variable_decoded("fw", true, true, true)
                    .unwrap(),
                CfDecodedArray::Float64(_)
            ));

            let i16_packed_bytes: Vec<u8> = [50i16, 100, 200]
                .into_iter()
                .flat_map(i16::to_be_bytes)
                .collect();
            let scale_f32 = 0.01f32.to_be_bytes();
            let vr_f32: Vec<u8> = [0.0f32, 1.5]
                .into_iter()
                .flat_map(f32::to_be_bytes)
                .collect();
            let packed_vr = NcFile::from_bytes(&write_cdf5_var(
                "pv",
                3,
                2,
                &[
                    ("scale_factor", 5, &scale_f32, 1),
                    ("valid_range", 5, &vr_f32, 2),
                ],
                &i16_packed_bytes,
            ))
            .unwrap();
            let out = packed_vr.read_variable_unpacked_masked("pv").unwrap();
            assert!((out[[0]] - 0.5).abs() < 1e-6);
            assert!((out[[1]] - 1.0).abs() < 1e-6);
            assert!(out[[2]].is_nan());
            let masked_only = packed_vr.read_variable_masked("pv").unwrap();
            assert_eq!(masked_only[[0]], 50.0);
            assert_eq!(masked_only[[1]], 100.0);
            assert!(masked_only[[2]].is_nan());

            let multi_fill: Vec<u8> = [1.0f32, 2.0]
                .into_iter()
                .flat_map(f32::to_be_bytes)
                .collect();
            let bad_fill = NcFile::from_bytes(&write_cdf5_var(
                "bf",
                5,
                4,
                &[("_FillValue", 5, &multi_fill, 2)],
                &f32_bytes,
            ))
            .unwrap();
            assert!(bad_fill.read_variable_masked("bf").is_err());
        }
    }

    mod char_slice {
        use super::super::*;
        use super::write_cdf1_name;

        fn char_fixture() -> NcFile {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"CDF\x01");
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
            buf.extend_from_slice(&2u32.to_be_bytes());
            write_cdf1_name(&mut buf, "r");
            buf.extend_from_slice(&2u32.to_be_bytes());
            write_cdf1_name(&mut buf, "c");
            buf.extend_from_slice(&4u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
            buf.extend_from_slice(&1u32.to_be_bytes());
            write_cdf1_name(&mut buf, "c");
            buf.extend_from_slice(&2u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&1u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&2u32.to_be_bytes());
            buf.extend_from_slice(&8u32.to_be_bytes());
            let offset = (buf.len() as u32) + 4;
            buf.extend_from_slice(&offset.to_be_bytes());
            buf.extend_from_slice(&(0u8..8).collect::<Vec<_>>());
            NcFile::from_bytes(&buf).unwrap()
        }

        fn slice(start: u64, end: u64, step: u64) -> NcSliceInfo {
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(1),
                    NcSliceInfoElem::Slice { start, end, step },
                ],
            }
        }

        #[test]
        fn zero_step_is_an_error_not_a_panic() {
            assert!(char_fixture()
                .read_char_slice("c", &slice(0, 4, 0))
                .is_err());
        }

        #[test]
        fn out_of_bounds_start_is_an_error() {
            assert!(char_fixture()
                .read_char_slice("c", &slice(5, 8, 1))
                .is_err());
        }

        #[test]
        fn end_is_clamped_and_start_at_len_is_empty() {
            let file = char_fixture();
            let got = file.read_char_slice("c", &slice(1, u64::MAX, 2)).unwrap();
            assert_eq!(got.iter().copied().collect::<Vec<_>>(), vec![5, 7]);
            let empty = file.read_char_slice("c", &slice(4, 9, 1)).unwrap();
            assert!(empty.is_empty());
        }
    }
}
