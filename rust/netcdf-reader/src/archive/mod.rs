//! Transparent compressed-stream and archive-container reader for NetCDF datasets.
//!
//! Supports O(1) magic-byte detection with zero overhead on plain CDF/HDF5 files:
//! - Gzip streams (`.nc.gz`, `.nc4.gz`, `.cdf.gz`) via bounded `MultiGzDecoder`
//! - Zstandard streams (`.nc.zst`, `.nc4.zst`, `.cdf.zst`) via pure-Rust RFC 8878 decoder
//! - Zstandard Seekable Format (`0x184D2A5E` / `0x8F92EAB1`) with true random-access `Storage`
//! - ZIP32/ZIP64 archives (`STORE` zero-copy `SubRangeStorage`, `DEFLATE` bounded decode + CRC32)
//! - TAR archives (USTAR/PAX/GNU LongName; zero-copy `SubRangeStorage` when uncompressed)
//! - Compressed TAR archives (`.tar.gz`, `.tgz`, `.tar.zst`, `.tzst`) with bounded streaming decode

pub mod tar;
pub mod zip;
pub mod zstd_seek;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use flate2::read::MultiGzDecoder;
use hdf5_reader::error as h5_error;
use hdf5_reader::storage::{BytesStorage, DynStorage, FileStorage, Storage, StorageBuffer};
use netcdf_nczarr::codec::zstd as nczarr_zstd;
use netcdf_nczarr::key::validate_store_key;

use crate::error::{Error, Result};
use crate::{detect_format, detect_hdf5_user_block, NcFormat, HDF5_MAGIC};

/// Environment variable overriding the default per-member decompression limit in bytes.
pub const MAX_ARCHIVE_BYTES_ENV: &str = "NETCDFRUST_MAX_ARCHIVE_BYTES";

/// Default maximum decompressed bytes allowed for a single compressed stream or archive member (512 MiB).
pub const DEFAULT_MAX_ARCHIVE_BYTES: usize = 512 * 1024 * 1024;

/// Default maximum number of entries permitted in an archive directory or seek table.
pub const DEFAULT_MAX_ARCHIVE_ENTRIES: usize = 100_000;

/// Zstd standard frame magic (little-endian `0xFD2FB528`).
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];
const ZSTD_SKIPPABLE_BASE: u32 = 0x184d_2a50;
const ZSTD_SKIPPABLE_MASK: u32 = 0xffff_fff0;
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const ZIP_LOCAL_MAGIC: [u8; 4] = [b'P', b'K', 0x03, 0x04];
const ZIP_EMPTY_MAGIC: [u8; 4] = [b'P', b'K', 0x05, 0x06];
const ZIP_SPANNED_MAGIC: [u8; 4] = [b'P', b'K', 0x07, 0x08];
const NETCDF_MEMBER_EXTENSIONS: &[&str] = &[".nc", ".nc4", ".cdf", ".h5", ".hdf5", ".hdf", ".hdf4"];

/// Outer file/stream container format detected from magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerKind {
    Plain,
    Gzip,
    Zstd,
    ZstdSeekable,
    Zip,
    Tar,
    TarGzip,
    TarZstd,
}

/// Metadata describing one selectable member inside an archive or compressed container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveMemberInfo {
    /// Normalized forward-slash member path (or basename for single-stream containers).
    pub name: String,
    /// Uncompressed member size in bytes, if known without full decompression.
    pub size: Option<u64>,
    /// Compressed member size in bytes, if known.
    pub compressed_size: Option<u64>,
    /// Storage/compression method (`"store"`, `"deflate"`, `"tar"`, `"gzip"`, `"zstd"`, `"zstd-seekable"`).
    pub method: String,
    /// Byte offset inside the outer file for zero-copy views (`STORE` ZIP or plain TAR).
    pub data_offset: Option<u64>,
    /// `true` when the member can be opened via zero-copy [`SubRangeStorage`] or seekable frames.
    pub is_zero_copy: bool,
}

/// Zero-copy [`Storage`] view restricted to `[offset, offset + len)` of an inner storage.
pub struct SubRangeStorage {
    inner: DynStorage,
    offset: u64,
    len: u64,
}

impl SubRangeStorage {
    /// Create a validated sub-range view inside `inner`.
    pub fn new(inner: DynStorage, offset: u64, len: u64) -> Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::InvalidData("archive member byte range overflow".into()))?;
        if end > inner.len() {
            return Err(Error::UnexpectedEof {
                offset,
                needed: len,
                available: inner.len().saturating_sub(offset),
            });
        }
        Ok(Self { inner, offset, len })
    }

    fn resolve_abs(&self, rel_offset: u64, req_len: usize) -> h5_error::Result<u64> {
        let needed =
            u64::try_from(req_len).map_err(|_| h5_error::Error::OffsetOutOfBounds(rel_offset))?;
        let end = rel_offset
            .checked_add(needed)
            .ok_or(h5_error::Error::OffsetOutOfBounds(rel_offset))?;
        if end > self.len {
            return Err(h5_error::Error::UnexpectedEof {
                offset: rel_offset,
                needed,
                available: self.len.saturating_sub(rel_offset),
            });
        }
        self.offset
            .checked_add(rel_offset)
            .ok_or(h5_error::Error::OffsetOutOfBounds(rel_offset))
    }
}

impl Storage for SubRangeStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_range(&self, offset: u64, len: usize) -> h5_error::Result<StorageBuffer> {
        let abs = self.resolve_abs(offset, len)?;
        self.inner.read_range(abs, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> h5_error::Result<()> {
        let abs = self.resolve_abs(offset, dst.len())?;
        self.inner.read_range_into(abs, dst)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> h5_error::Result<()> {
        match ops {
            [] => Ok(()),
            [(offset, dst)] => self.read_range_into(*offset, dst),
            _ => {
                let mut shifted: Vec<(u64, &mut [u8])> = Vec::with_capacity(ops.len());
                for (offset, dst) in ops.iter_mut() {
                    let abs = self.resolve_abs(*offset, dst.len())?;
                    shifted.push((abs, dst));
                }
                self.inner.read_ranges_into(&mut shifted)
            }
        }
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        if let Ok(abs) = self.resolve_abs(offset, len) {
            self.inner.prefetch_range(abs, len);
        }
    }

    fn release_range(&self, offset: u64, len: usize) {
        if let Ok(abs) = self.resolve_abs(offset, len) {
            self.inner.release_range(abs, len);
        }
    }
}

/// Resolve the effective decompression limit from an explicit argument,
/// [`MAX_ARCHIVE_BYTES_ENV`], or [`DEFAULT_MAX_ARCHIVE_BYTES`].
pub fn resolve_max_archive_bytes(explicit: Option<usize>) -> usize {
    if let Some(limit) = explicit {
        return limit;
    }
    if let Ok(raw) = std::env::var(MAX_ARCHIVE_BYTES_ENV) {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            if parsed > 0 {
                return parsed;
            }
        }
    }
    DEFAULT_MAX_ARCHIVE_BYTES
}

/// Return `true` when `path` carries a recognized compressed or archive extension.
pub fn is_archive_extension(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    [
        ".nc.gz",
        ".nc4.gz",
        ".cdf.gz",
        ".hdf.gz",
        ".hdf4.gz",
        ".nc.zst",
        ".nc4.zst",
        ".cdf.zst",
        ".hdf.zst",
        ".hdf4.zst",
        ".tar.gz",
        ".tgz",
        ".tar.zst",
        ".tzst",
        ".zip",
        ".tar",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

/// Split an optional `archive_path::member_path` specification.
///
/// Only splits when the literal path does not exist on disk and is not a URI containing `"://"`.
pub fn split_archive_spec(spec: &str) -> Result<(&str, Option<&str>)> {
    if spec.contains("://") || !spec.contains("::") || Path::new(spec).exists() {
        return Ok((spec, None));
    }
    let Some((archive_part, member_part)) = spec.split_once("::") else {
        return Ok((spec, None));
    };
    if archive_part.is_empty() {
        return Err(Error::InvalidData(format!(
            "archive specification '{spec}' is missing an archive path"
        )));
    }
    if member_part.is_empty() {
        return Err(Error::InvalidData(format!(
            "archive specification '{spec}' is missing a member name after '::'"
        )));
    }
    Ok((archive_part, Some(member_part)))
}

/// Normalize a single optional leading `./` and validate a member path against traversal attacks.
pub(crate) fn validate_member_name(name: &str) -> Result<String> {
    let stripped = name.strip_prefix("./").unwrap_or(name);
    validate_store_key(stripped)
        .map_err(|err| Error::InvalidData(format!("unsafe archive member: {err}")))
}

/// Return `true` when `name` ends with a recognized NetCDF/HDF5 filename extension.
pub(crate) fn is_netcdf_member_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    NETCDF_MEMBER_EXTENSIONS
        .iter()
        .any(|ext| lower.ends_with(ext))
}

/// Select either the explicitly requested member or the unique NetCDF/regular file member.
pub(crate) fn select_archive_member(
    members: &[ArchiveMemberInfo],
    requested: Option<&str>,
) -> Result<ArchiveMemberInfo> {
    if let Some(raw_req) = requested {
        let wanted = validate_member_name(raw_req)?;
        return members
            .iter()
            .find(|m| m.name == wanted)
            .cloned()
            .ok_or_else(|| Error::InvalidData(format!("archive member '{wanted}' not found")));
    }

    if members.is_empty() {
        return Err(Error::InvalidData(
            "archive contains no selectable regular file members".into(),
        ));
    }

    let nc_matches: Vec<&ArchiveMemberInfo> = members
        .iter()
        .filter(|m| is_netcdf_member_name(&m.name))
        .collect();

    if nc_matches.len() == 1 {
        return Ok(nc_matches[0].clone());
    }
    if nc_matches.is_empty() && members.len() == 1 {
        return Ok(members[0].clone());
    }
    let names: Vec<&str> = if nc_matches.is_empty() {
        members.iter().take(8).map(|m| m.name.as_str()).collect()
    } else {
        nc_matches.iter().take(8).map(|m| m.name.as_str()).collect()
    };
    let count = if nc_matches.is_empty() {
        members.len()
    } else {
        nc_matches.len()
    };
    Err(Error::InvalidData(format!(
        "archive contains {count} candidate members ({}); specify member=...",
        names.join(", ")
    )))
}

/// Detect whether `prefix` starts with a known archive or compression magic header.
pub fn detect_container_kind<F>(
    prefix: &[u8],
    total_len: u64,
    mut read_at: F,
) -> Result<Option<ContainerKind>>
where
    F: FnMut(u64, usize) -> Result<Vec<u8>>,
{
    if prefix.len() >= 2 && prefix[..2] == GZIP_MAGIC {
        return Ok(Some(ContainerKind::Gzip));
    }
    if prefix.len() >= 4 {
        let head4 = &prefix[..4];
        if head4 == ZIP_LOCAL_MAGIC || head4 == ZIP_EMPTY_MAGIC || head4 == ZIP_SPANNED_MAGIC {
            return Ok(Some(ContainerKind::Zip));
        }
        let magic_u32 = u32::from_le_bytes([head4[0], head4[1], head4[2], head4[3]]);
        if head4 == ZSTD_MAGIC || (magic_u32 & ZSTD_SKIPPABLE_MASK) == ZSTD_SKIPPABLE_BASE {
            if total_len >= 17 {
                let tail = read_at(total_len - 9, 9)?;
                if zstd_seek::has_seekable_footer(&tail) {
                    return Ok(Some(ContainerKind::ZstdSeekable));
                }
            }
            return Ok(Some(ContainerKind::Zstd));
        }
    }
    if total_len >= 512 {
        let block = read_at(0, 512)?;
        if tar::is_tar_header_bytes(&block) {
            return Ok(Some(ContainerKind::Tar));
        }
    }
    Ok(None)
}

/// Read up to `max_bytes` from `reader`, returning an error if more than `max_bytes` are produced.
pub(crate) fn read_bounded<R: Read>(
    reader: &mut R,
    max_bytes: usize,
    context: &str,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let cap = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    reader.take(cap).read_to_end(&mut out).map_err(Error::Io)?;
    if out.len() > max_bytes {
        return Err(Error::InvalidData(format!(
            "{context} exceeded maximum allowed archive size ({max_bytes} bytes)"
        )));
    }
    Ok(out)
}

/// Read a whole compressed `Storage` into memory with an upper bound against malformed sizes.
fn read_storage_bounded(
    storage: &DynStorage,
    max_compressed_bytes: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let len = usize::try_from(storage.len()).map_err(|_| {
        Error::InvalidData(format!("{label} compressed input exceeds platform usize"))
    })?;
    if len > max_compressed_bytes {
        return Err(Error::InvalidData(format!(
            "{label} compressed input ({len} bytes) exceeds safety limit ({max_compressed_bytes} bytes)"
        )));
    }
    let buf = storage.read_range(0, len)?;
    Ok(buf.as_ref().to_vec())
}

fn storage_read_vec(storage: &DynStorage, offset: u64, len: usize) -> Result<Vec<u8>> {
    Ok(storage.read_range(offset, len)?.as_ref().to_vec())
}

fn strip_stream_suffix(path: &Path, kind: ContainerKind) -> String {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset.nc");
    let lower = name.to_ascii_lowercase();
    match kind {
        ContainerKind::Gzip if lower.ends_with(".gz") => name[..name.len() - 3].to_string(),
        ContainerKind::Zstd | ContainerKind::ZstdSeekable if lower.ends_with(".zst") => {
            name[..name.len() - 4].to_string()
        }
        _ => name.to_string(),
    }
}

fn probe_tar_or_single_storage(
    storage: DynStorage,
    member: Option<&str>,
    max_bytes: usize,
    stream_name: &str,
    stream_method: &str,
) -> Result<DynStorage> {
    if storage.len() >= 512 {
        let head = storage.read_range(0, 512)?;
        if tar::is_tar_header_bytes(head.as_ref()) {
            return tar::open_tar_member_storage(storage, member, max_bytes);
        }
    }
    if let Some(req) = member {
        let wanted = validate_member_name(req)?;
        if wanted != stream_name {
            return Err(Error::InvalidData(format!(
                "{stream_method} stream member '{wanted}' not found (available: '{stream_name}')"
            )));
        }
    }
    Ok(storage)
}

pub(crate) const TAR_STREAM_BUDGET_FACTOR: u64 = 4;

/// Maximum compressed input bytes permitted when decoding a member capped at `max_bytes`.
pub(crate) fn max_compressed_bytes(max_bytes: usize) -> usize {
    max_bytes.saturating_mul(2).saturating_add(1024 * 1024)
}

/// Read a bounded gzip input and detect whether its decompressed payload starts with a TAR header.
fn read_gzip_and_probe_tar(storage: &DynStorage, max_bytes: usize) -> Result<(Vec<u8>, bool)> {
    let raw = read_storage_bounded(storage, max_compressed_bytes(max_bytes), "gzip")?;
    let mut probe_dec = MultiGzDecoder::new(raw.as_slice());
    let mut head = [0u8; 512];
    let n = read_up_to(&mut probe_dec, &mut head)?;
    let is_tar = n == 512 && tar::is_tar_header_bytes(&head);
    Ok((raw, is_tar))
}

fn list_gzip_or_tar_members(
    storage: &DynStorage,
    max_bytes: usize,
    stream_name: &str,
) -> Result<Vec<ArchiveMemberInfo>> {
    let (raw, is_tar) = read_gzip_and_probe_tar(storage, max_bytes)?;
    if is_tar {
        let mut dec = MultiGzDecoder::new(raw.as_slice());
        return tar::list_tar_stream_members(&mut dec, max_bytes);
    }
    Ok(vec![ArchiveMemberInfo {
        name: stream_name.to_string(),
        size: None,
        compressed_size: Some(storage.len()),
        method: "gzip".to_string(),
        data_offset: None,
        is_zero_copy: false,
    }])
}

fn open_gzip_or_tar_storage(
    storage: &DynStorage,
    member: Option<&str>,
    max_bytes: usize,
    stream_name: &str,
) -> Result<DynStorage> {
    let (raw, is_tar) = read_gzip_and_probe_tar(storage, max_bytes)?;
    if is_tar {
        let mut dec = MultiGzDecoder::new(raw.as_slice());
        return tar::open_tar_stream_member_storage(&mut dec, member, max_bytes);
    }
    if let Some(req) = member {
        let wanted = validate_member_name(req)?;
        if wanted != stream_name {
            return Err(Error::InvalidData(format!(
                "gzip stream member '{wanted}' not found (available: '{stream_name}')"
            )));
        }
    }
    let mut dec = MultiGzDecoder::new(raw.as_slice());
    let data = read_bounded(&mut dec, max_bytes, "gzip stream")?;
    Ok(Arc::new(BytesStorage::new(data)))
}

fn decompress_zstd_stream(storage: &DynStorage, max_bytes: usize) -> Result<Vec<u8>> {
    let raw = read_storage_bounded(storage, max_compressed_bytes(max_bytes), "zstd")?;
    nczarr_zstd::decompress(&raw, max_bytes)
        .map_err(|err| Error::InvalidData(format!("zstd decompression failed: {err}")))
}

fn list_zstd_or_tar_members(
    storage: &DynStorage,
    max_bytes: usize,
    stream_name: &str,
) -> Result<Vec<ArchiveMemberInfo>> {
    let data = decompress_zstd_stream(storage, max_bytes)?;
    let inner: DynStorage = Arc::new(BytesStorage::new(data));
    if inner.len() >= 512 {
        let head = inner.read_range(0, 512)?;
        if tar::is_tar_header_bytes(head.as_ref()) {
            return tar::list_tar_members(&inner, max_bytes);
        }
    }
    Ok(vec![ArchiveMemberInfo {
        name: stream_name.to_string(),
        size: Some(inner.len()),
        compressed_size: Some(storage.len()),
        method: "zstd".to_string(),
        data_offset: None,
        is_zero_copy: false,
    }])
}

fn open_zstd_or_tar_storage(
    storage: &DynStorage,
    member: Option<&str>,
    max_bytes: usize,
    stream_name: &str,
) -> Result<DynStorage> {
    let data = decompress_zstd_stream(storage, max_bytes)?;
    let inner: DynStorage = Arc::new(BytesStorage::new(data));
    probe_tar_or_single_storage(inner, member, max_bytes, stream_name, "zstd")
}

pub(crate) fn read_up_to<R: Read>(reader: &mut R, dst: &mut [u8]) -> Result<usize> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let n = reader.read(&mut dst[filled..]).map_err(Error::Io)?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

/// Detect plain NetCDF/HDF5 magic at offset 0 first, then archive/compression magic
/// (including TAR headers at offset 0), and only then HDF5 user-block offsets (512, 1024, ...).
///
/// Checking archive magic before HDF5 user-block offsets prevents a plain `.tar` whose
/// first member is a NetCDF-4/HDF5 file (magic at offset 512) from being misclassified as
/// a plain HDF5 file with a 512-byte user block.
pub(crate) fn detect_plain_or_container<F>(
    prefix: &[u8],
    total_len: u64,
    mut read_at: F,
) -> Result<(ContainerKind, Option<(NcFormat, u64)>)>
where
    F: FnMut(u64, usize) -> Result<Vec<u8>>,
{
    match detect_format(prefix) {
        Ok(fmt) => return Ok((ContainerKind::Plain, Some((fmt, 0)))),
        Err(Error::InvalidMagic) => {}
        Err(err) => return Err(err),
    }
    if let Some(kind) = detect_container_kind(prefix, total_len, &mut read_at)? {
        return Ok((kind, None));
    }
    let plain = detect_hdf5_user_block(total_len, |offset| {
        let buf = read_at(offset, HDF5_MAGIC.len())?;
        if buf.len() < HDF5_MAGIC.len() {
            return Err(Error::InvalidMagic);
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&buf[..8]);
        Ok(arr)
    })?;
    Ok((ContainerKind::Plain, Some(plain)))
}

/// Detect the container format of `storage` without decompressing the entire payload.
pub fn detect_storage_container(storage: &DynStorage) -> Result<ContainerKind> {
    let total_len = storage.len();
    let prefix_len = usize::try_from(total_len.min(HDF5_MAGIC.len() as u64)).unwrap_or(0);
    let prefix = storage.read_range(0, prefix_len)?;
    let (kind, _) = detect_plain_or_container(prefix.as_ref(), total_len, |off, len| {
        storage_read_vec(storage, off, len)
    })?;
    Ok(kind)
}

/// List selectable members inside a compressed stream or archive container on disk.
pub fn list_archive_members(
    path: impl AsRef<Path>,
    max_archive_bytes: Option<usize>,
) -> Result<Vec<ArchiveMemberInfo>> {
    let path_ref = path.as_ref();
    let file = io_guard::open_readonly_shared(path_ref)?;
    let storage: DynStorage = Arc::new(FileStorage::from_file(file)?);
    let max_bytes = resolve_max_archive_bytes(max_archive_bytes);
    let kind = detect_storage_container(&storage)?;
    let stream_name = strip_stream_suffix(path_ref, kind);
    match kind {
        ContainerKind::Plain => Ok(vec![ArchiveMemberInfo {
            name: stream_name,
            size: Some(storage.len()),
            compressed_size: None,
            method: "plain".to_string(),
            data_offset: Some(0),
            is_zero_copy: true,
        }]),
        ContainerKind::Zip => zip::list_zip_members(&storage, max_bytes),
        ContainerKind::Tar => tar::list_tar_members(&storage, max_bytes),
        ContainerKind::Gzip | ContainerKind::TarGzip => {
            list_gzip_or_tar_members(&storage, max_bytes, &stream_name)
        }
        ContainerKind::Zstd | ContainerKind::TarZstd => {
            list_zstd_or_tar_members(&storage, max_bytes, &stream_name)
        }
        ContainerKind::ZstdSeekable => {
            let seek_storage: DynStorage =
                Arc::new(zstd_seek::SeekableZstdStorage::open(storage, max_bytes)?);
            if seek_storage.len() >= 512 {
                let head = seek_storage.read_range(0, 512)?;
                if tar::is_tar_header_bytes(head.as_ref()) {
                    return tar::list_tar_members(&seek_storage, max_bytes);
                }
            }
            Ok(vec![ArchiveMemberInfo {
                name: stream_name,
                size: Some(seek_storage.len()),
                compressed_size: None,
                method: "zstd-seekable".to_string(),
                data_offset: None,
                is_zero_copy: true,
            }])
        }
    }
}

/// Open an already-detected container [`Storage`] and return a random-access [`Storage`]
/// representing the selected NetCDF member payload.
pub(crate) fn open_archive_storage_with_kind(
    storage: DynStorage,
    kind: ContainerKind,
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
    hint_name: Option<&str>,
) -> Result<DynStorage> {
    let max_bytes = resolve_max_archive_bytes(max_archive_bytes);
    let stream_name = hint_name
        .map(|s| strip_stream_suffix(Path::new(s), kind))
        .unwrap_or_else(|| "dataset.nc".to_string());
    match kind {
        ContainerKind::Plain => {
            if let Some(req) = member {
                return Err(Error::InvalidData(format!(
                    "archive member '{req}' requested on a plain non-archive NetCDF source"
                )));
            }
            Ok(storage)
        }
        ContainerKind::Zip => zip::open_zip_member_storage(&storage, member, max_bytes),
        ContainerKind::Tar => tar::open_tar_member_storage(storage, member, max_bytes),
        ContainerKind::Gzip | ContainerKind::TarGzip => {
            open_gzip_or_tar_storage(&storage, member, max_bytes, &stream_name)
        }
        ContainerKind::Zstd | ContainerKind::TarZstd => {
            open_zstd_or_tar_storage(&storage, member, max_bytes, &stream_name)
        }
        ContainerKind::ZstdSeekable => {
            let seek_storage: DynStorage =
                Arc::new(zstd_seek::SeekableZstdStorage::open(storage, max_bytes)?);
            probe_tar_or_single_storage(
                seek_storage,
                member,
                max_bytes,
                &stream_name,
                "zstd-seekable",
            )
        }
    }
}

/// Open an already-detected non-plain container [`Storage`] and return a random-access
/// [`Storage`] representing the selected NetCDF member payload.
pub fn open_archive_storage(
    storage: DynStorage,
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
    hint_name: Option<&str>,
) -> Result<DynStorage> {
    let kind = detect_storage_container(&storage)?;
    open_archive_storage_with_kind(storage, kind, member, max_archive_bytes, hint_name)
}

/// Open an already-detected archive file directly into a random-access [`Storage`].
pub(crate) fn open_archive_file_with_kind(
    file: File,
    kind: ContainerKind,
    path: &Path,
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
) -> Result<DynStorage> {
    let storage: DynStorage = Arc::new(FileStorage::from_file(file)?);
    let hint = path.file_name().and_then(|s| s.to_str());
    open_archive_storage_with_kind(storage, kind, member, max_archive_bytes, hint)
}

/// Open a compressed stream or archive file directly into a random-access [`Storage`].
pub fn open_archive_file(
    file: File,
    path: &Path,
    member: Option<&str>,
    max_archive_bytes: Option<usize>,
) -> Result<DynStorage> {
    let storage: DynStorage = Arc::new(FileStorage::from_file(file)?);
    let hint = path.file_name().and_then(|s| s.to_str());
    open_archive_storage(storage, member, max_archive_bytes, hint)
}
