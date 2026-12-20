//! Pure-Rust ZIP32/ZIP64 reader (`STORE` + `DEFLATE`) and writer for `.zip` NCZarr/Zarr stores.

use crate::checksum::crc32_ieee;
use crate::codec::CodecLimits;
use crate::error::{Error, Result};
use crate::io_util::{read_u16_le, read_u32_le, read_u64_le, slice_range};
use crate::key::{validate_store_key, validate_store_prefix};
use crate::store::{ByteRange, ZarrStore};
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

const EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;
const CD_SIG: u32 = 0x0201_4b50;
const LFH_SIG: u32 = 0x0403_4b50;
pub const ZIP_METHOD_STORE: u16 = 0;
pub const ZIP_METHOD_DEFLATE: u16 = 8;
const MAX_EOCD_SEARCH: usize = 65_535 + 22;
const ZIP_FLAG_UTF8: u16 = 0x0800;

/// Compression method for [`ZipStoreWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ZipCompression {
    /// Uncompressed (`STORE`); enables zero-amplification `get_range` for Zarr v3 sharding.
    #[default]
    Store,
    /// RFC 1951 Deflate (`DEFLATE`) with level 0..=9.
    Deflate(u32),
}

/// Parsed metadata for one entry from a ZIP32/ZIP64 central directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipEntryInfo {
    pub method: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
}

fn ensure_read_in_bounds(offset: u64, len: u64, total_len: u64, label: &str) -> Result<()> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidArchive(format!("{label}: offset overflow")))?;
    if end > total_len {
        return Err(Error::InvalidArchive(format!(
            "{label}: read [{offset}, {end}) extends past EOF ({total_len})"
        )));
    }
    Ok(())
}

enum ZipBacking {
    File { file: Mutex<File>, total_len: u64 },
    Bytes(Arc<[u8]>),
}

impl ZipBacking {
    fn total_len(&self) -> u64 {
        match self {
            Self::File { total_len, .. } => *total_len,
            Self::Bytes(arc) => arc.len() as u64,
        }
    }

    fn read_at(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        match self {
            Self::File { file, total_len } => {
                ensure_read_in_bounds(offset, len as u64, *total_len, "ZIP file read")?;
                let mut f = file
                    .lock()
                    .map_err(|_| Error::InvalidArchive("ZIP file lock poisoned".into()))?;
                f.seek(SeekFrom::Start(offset))?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf)?;
                Ok(buf)
            }
            Self::Bytes(arc) => {
                let start = usize::try_from(offset)
                    .map_err(|_| Error::InvalidArchive("ZIP offset exceeds usize".into()))?;
                Ok(slice_range(arc, start, len, "ZIP byte read")?.to_vec())
            }
        }
    }
}

/// Read-only pure-Rust ZIP [`ZarrStore`] supporting `STORE`, `DEFLATE`, ZIP32, and ZIP64.
pub struct ZipStore {
    backing: ZipBacking,
    entries: BTreeMap<String, ZipEntryInfo>,
    limits: CodecLimits,
}

impl ZipStore {
    /// Open a `.zip` archive from disk with default resource limits.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_limits(path, CodecLimits::default())
    }

    /// Open a `.zip` archive from disk with explicit resource limits.
    pub fn open_with_limits(path: impl AsRef<Path>, limits: CodecLimits) -> Result<Self> {
        let mut file = File::open(path.as_ref())?;
        let total_len = file.metadata()?.len();
        let entries = parse_zip_directory(
            |off, len| {
                ensure_read_in_bounds(off, len as u64, total_len, "ZIP central directory")?;
                file.seek(SeekFrom::Start(off))?;
                let mut buf = vec![0u8; len];
                file.read_exact(&mut buf)?;
                Ok(buf)
            },
            total_len,
            &limits,
        )?;
        Ok(Self {
            backing: ZipBacking::File {
                file: Mutex::new(file),
                total_len,
            },
            entries,
            limits,
        })
    }

    /// Open an in-memory `.zip` archive.
    pub fn from_bytes(bytes: Vec<u8>, limits: CodecLimits) -> Result<Self> {
        let total_len = bytes.len() as u64;
        let arc: Arc<[u8]> = Arc::from(bytes);
        let entries = parse_zip_directory(
            |off, len| {
                let s = usize::try_from(off)
                    .map_err(|_| Error::InvalidArchive("ZIP offset exceeds usize".into()))?;
                Ok(slice_range(&arc, s, len, "ZIP central directory")?.to_vec())
            },
            total_len,
            &limits,
        )?;
        Ok(Self {
            backing: ZipBacking::Bytes(arc),
            entries,
            limits,
        })
    }

    /// Copy every entry from `source` into a new `.zip` file at `path`.
    pub fn write_from_store(
        path: impl AsRef<Path>,
        source: &dyn ZarrStore,
        compression: ZipCompression,
    ) -> Result<()> {
        let mut writer = ZipStoreWriter::create(path, compression)?;
        for key in source.list_prefix("")? {
            if let Some(val) = source.get(&key)? {
                writer.put(&key, &val)?;
            }
        }
        writer.finish()
    }

    fn resolve_data_offset(&self, entry: &ZipEntryInfo) -> Result<u64> {
        resolve_zip_data_offset(
            |off, len| self.backing.read_at(off, len),
            entry.local_header_offset,
        )
    }
}

impl ZarrStore for ZipStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let valid = validate_store_key(key)?;
        let Some(entry) = self.entries.get(&valid) else {
            return Ok(None);
        };
        if entry.uncompressed_size > self.limits.max_zip_entry_bytes as u64 {
            return Err(Error::InvalidArchive(format!(
                "ZIP entry '{valid}' ({} bytes) exceeds max_zip_entry_bytes ({})",
                entry.uncompressed_size, self.limits.max_zip_entry_bytes
            )));
        }
        if entry.method == ZIP_METHOD_STORE && entry.compressed_size != entry.uncompressed_size {
            return Err(Error::InvalidArchive(format!(
                "STORE ZIP entry '{valid}' size mismatch: compressed {} != uncompressed {}",
                entry.compressed_size, entry.uncompressed_size
            )));
        }
        let data_off = self.resolve_data_offset(entry)?;
        ensure_read_in_bounds(
            data_off,
            entry.compressed_size,
            self.backing.total_len(),
            "ZIP entry payload",
        )?;
        let comp_len = usize::try_from(entry.compressed_size)
            .map_err(|_| Error::InvalidArchive("ZIP compressed size exceeds usize".into()))?;
        let raw = self.backing.read_at(data_off, comp_len)?;
        let decoded = match entry.method {
            ZIP_METHOD_STORE => raw,
            ZIP_METHOD_DEFLATE => {
                let mut dec = DeflateDecoder::new(raw.as_slice());
                let mut out = Vec::new();
                let limit = (self.limits.max_zip_entry_bytes as u64).saturating_add(1);
                dec.by_ref().take(limit).read_to_end(&mut out)?;
                if out.len() > self.limits.max_zip_entry_bytes {
                    return Err(Error::InvalidArchive(format!(
                        "decompressed ZIP entry '{valid}' exceeds max_zip_entry_bytes"
                    )));
                }
                out
            }
            other => {
                return Err(Error::UnsupportedCodec(format!(
                    "unsupported ZIP compression method {other} for '{valid}'"
                )));
            }
        };
        if decoded.len() as u64 != entry.uncompressed_size {
            return Err(Error::InvalidArchive(format!(
                "ZIP entry '{valid}' size mismatch: expected {}, got {}",
                entry.uncompressed_size,
                decoded.len()
            )));
        }
        let actual_crc = crc32_ieee(&decoded);
        if actual_crc != entry.crc32 {
            return Err(Error::ChecksumMismatch {
                expected: entry.crc32,
                actual: actual_crc,
            });
        }
        Ok(Some(decoded))
    }

    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        let valid = validate_store_key(key)?;
        let Some(entry) = self.entries.get(&valid) else {
            return Ok(None);
        };
        if entry.method == ZIP_METHOD_STORE {
            if entry.compressed_size != entry.uncompressed_size {
                return Err(Error::InvalidArchive(format!(
                    "STORE ZIP entry '{valid}' size mismatch: compressed {} != uncompressed {}",
                    entry.compressed_size, entry.uncompressed_size
                )));
            }
            let (start, end) = range.resolve(entry.uncompressed_size)?;
            let data_off = self.resolve_data_offset(entry)?;
            let total_len = self.backing.total_len();
            ensure_read_in_bounds(
                data_off,
                entry.compressed_size,
                total_len,
                "ZIP entry payload",
            )?;
            let abs = data_off
                .checked_add(start)
                .ok_or_else(|| Error::InvalidArchive("ZIP range offset overflow".into()))?;
            let span = end - start;
            ensure_read_in_bounds(abs, span, total_len, "ZIP entry range")?;
            let len = usize::try_from(span)
                .map_err(|_| Error::InvalidShape("ZIP range span exceeds usize".into()))?;
            return Ok(Some(self.backing.read_at(abs, len)?));
        }
        let Some(data) = self.get(&valid)? else {
            return Ok(None);
        };
        let (start, end) = range.resolve(data.len() as u64)?;
        let s = usize::try_from(start)
            .map_err(|_| Error::InvalidShape("range start exceeds usize".into()))?;
        let e = usize::try_from(end)
            .map_err(|_| Error::InvalidShape("range end exceeds usize".into()))?;
        Ok(Some(data[s..e].to_vec()))
    }

    fn put(&self, key: &str, _value: &[u8]) -> Result<()> {
        Err(Error::ReadOnlyStore(format!("zip entry '{key}'")))
    }

    fn delete(&self, key: &str) -> Result<()> {
        Err(Error::ReadOnlyStore(format!("zip entry '{key}'")))
    }

    fn exists(&self, key: &str) -> Result<bool> {
        let valid = validate_store_key(key)?;
        Ok(self.entries.contains_key(&valid))
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let norm = validate_store_prefix(prefix)?;
        Ok(self
            .entries
            .keys()
            .filter(|k| {
                norm.is_empty()
                    || *k == &norm
                    || k.strip_prefix(&norm)
                        .is_some_and(|rest| rest.starts_with('/'))
            })
            .cloned()
            .collect())
    }

    fn supports_write(&self) -> bool {
        false
    }
}

/// Resolve the payload byte offset of a ZIP entry from its local file header.
pub fn resolve_zip_data_offset<F>(mut read_at: F, local_header_offset: u64) -> Result<u64>
where
    F: FnMut(u64, usize) -> Result<Vec<u8>>,
{
    let lfh = read_at(local_header_offset, 30)?;
    let sig = read_u32_le(&lfh, 0, "ZIP local file header")?;
    if sig != LFH_SIG {
        return Err(Error::InvalidArchive(
            "invalid ZIP local file header signature".into(),
        ));
    }
    let flags = read_u16_le(&lfh, 6, "ZIP LFH flags")?;
    if (flags & 1) != 0 {
        return Err(Error::UnsupportedCodec(
            "encrypted ZIP entries are not supported".into(),
        ));
    }
    let name_len = u64::from(read_u16_le(&lfh, 26, "ZIP LFH name length")?);
    let extra_len = u64::from(read_u16_le(&lfh, 28, "ZIP LFH extra length")?);
    local_header_offset
        .checked_add(30)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or_else(|| Error::InvalidArchive("ZIP entry data offset overflow".into()))
}

/// Parse a ZIP32/ZIP64 central directory using strict Zarr store-key validation.
pub fn parse_zip_directory<F>(
    read_at: F,
    total_len: u64,
    limits: &CodecLimits,
) -> Result<BTreeMap<String, ZipEntryInfo>>
where
    F: FnMut(u64, usize) -> Result<Vec<u8>>,
{
    parse_zip_directory_with_validator(read_at, total_len, limits, validate_store_key)
}

/// Parse a ZIP32/ZIP64 central directory using a caller-supplied entry-name validator.
pub fn parse_zip_directory_with_validator<F, V>(
    mut read_at: F,
    total_len: u64,
    limits: &CodecLimits,
    mut validate_name: V,
) -> Result<BTreeMap<String, ZipEntryInfo>>
where
    F: FnMut(u64, usize) -> Result<Vec<u8>>,
    V: FnMut(&str) -> Result<String>,
{
    if total_len < 22 {
        return Err(Error::InvalidArchive(
            "file too small to be a ZIP archive".into(),
        ));
    }
    let search_len = total_len.min(MAX_EOCD_SEARCH as u64) as usize;
    let search_off = total_len - (search_len as u64);
    let tail = read_at(search_off, search_len)?;

    let eocd_rel = (0..=tail.len() - 22)
        .rev()
        .find(|&i| {
            read_u32_le(&tail, i, "EOCD").ok() == Some(EOCD_SIG)
                && i + 22
                    + usize::from(read_u16_le(&tail, i + 20, "EOCD comment").unwrap_or(u16::MAX))
                    == tail.len()
        })
        .ok_or_else(|| Error::InvalidArchive("ZIP end-of-central-directory not found".into()))?;

    let mut entry_count = u64::from(read_u16_le(&tail, eocd_rel + 10, "EOCD entries")?);
    let mut cd_size = u64::from(read_u32_le(&tail, eocd_rel + 12, "EOCD CD size")?);
    let mut cd_offset = u64::from(read_u32_le(&tail, eocd_rel + 16, "EOCD CD offset")?);

    // Check for ZIP64 locator immediately before EOCD.
    if entry_count == 0xffff || cd_size == u32::MAX as u64 || cd_offset == u32::MAX as u64 {
        let eocd_abs = search_off + (eocd_rel as u64);
        if eocd_abs >= 20 {
            let loc = read_at(eocd_abs - 20, 20)?;
            if read_u32_le(&loc, 0, "ZIP64 locator")? == ZIP64_LOCATOR_SIG {
                let z64_off = read_u64_le(&loc, 8, "ZIP64 EOCD offset")?;
                let z64 = read_at(z64_off, 56)?;
                if read_u32_le(&z64, 0, "ZIP64 EOCD")? != ZIP64_EOCD_SIG {
                    return Err(Error::InvalidArchive("invalid ZIP64 EOCD signature".into()));
                }
                entry_count = read_u64_le(&z64, 32, "ZIP64 total entries")?;
                cd_size = read_u64_le(&z64, 40, "ZIP64 CD size")?;
                cd_offset = read_u64_le(&z64, 48, "ZIP64 CD offset")?;
            }
        }
    }

    if entry_count > limits.max_zip_entries as u64 {
        return Err(Error::InvalidArchive(format!(
            "ZIP entry count {entry_count} exceeds max_zip_entries ({})",
            limits.max_zip_entries
        )));
    }
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| Error::InvalidArchive("ZIP central directory offset overflow".into()))?;
    if cd_end > total_len {
        return Err(Error::InvalidArchive(
            "ZIP central directory extends past EOF".into(),
        ));
    }
    let cd_len = usize::try_from(cd_size)
        .map_err(|_| Error::InvalidArchive("ZIP central directory exceeds usize".into()))?;
    let cd_bytes = read_at(cd_offset, cd_len)?;

    let mut entries = BTreeMap::new();
    let mut pos = 0usize;
    for _ in 0..entry_count {
        if read_u32_le(&cd_bytes, pos, "ZIP CD signature")? != CD_SIG {
            return Err(Error::InvalidArchive(
                "invalid ZIP central directory entry signature".into(),
            ));
        }
        let flags = read_u16_le(&cd_bytes, pos + 8, "ZIP CD flags")?;
        if (flags & 1) != 0 {
            return Err(Error::UnsupportedCodec(
                "encrypted ZIP entries are not supported".into(),
            ));
        }
        let method = read_u16_le(&cd_bytes, pos + 10, "ZIP CD method")?;
        let crc32 = read_u32_le(&cd_bytes, pos + 16, "ZIP CD crc32")?;
        let mut comp_size = u64::from(read_u32_le(&cd_bytes, pos + 20, "ZIP CD csize")?);
        let mut uncomp_size = u64::from(read_u32_le(&cd_bytes, pos + 24, "ZIP CD usize")?);
        let name_len = usize::from(read_u16_le(&cd_bytes, pos + 28, "ZIP CD name len")?);
        let extra_len = usize::from(read_u16_le(&cd_bytes, pos + 30, "ZIP CD extra len")?);
        let comment_len = usize::from(read_u16_le(&cd_bytes, pos + 32, "ZIP CD comment len")?);
        let mut lfh_off = u64::from(read_u32_le(&cd_bytes, pos + 42, "ZIP CD LFH offset")?);

        let name_raw = slice_range(&cd_bytes, pos + 46, name_len, "ZIP entry name")?;
        let extra = slice_range(&cd_bytes, pos + 46 + name_len, extra_len, "ZIP extra")?;
        parse_zip64_extra(extra, &mut uncomp_size, &mut comp_size, &mut lfh_off)?;

        let name = std::str::from_utf8(name_raw)
            .map_err(|_| Error::InvalidArchive("ZIP entry name is not valid UTF-8".into()))?;
        if !name.ends_with('/') {
            let valid_key = validate_name(name)?;
            entries.insert(
                valid_key,
                ZipEntryInfo {
                    method,
                    crc32,
                    compressed_size: comp_size,
                    uncompressed_size: uncomp_size,
                    local_header_offset: lfh_off,
                },
            );
        }
        pos = pos
            .checked_add(46)
            .and_then(|v| v.checked_add(name_len))
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| Error::InvalidArchive("ZIP CD cursor overflow".into()))?;
    }
    Ok(entries)
}

fn parse_zip64_extra(
    extra: &[u8],
    uncomp_size: &mut u64,
    comp_size: &mut u64,
    lfh_off: &mut u64,
) -> Result<()> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let header_id = read_u16_le(extra, pos, "ZIP extra id")?;
        let data_size = usize::from(read_u16_le(extra, pos + 2, "ZIP extra size")?);
        let payload = slice_range(extra, pos + 4, data_size, "ZIP extra payload")?;
        if header_id == 0x0001 {
            let mut cur = 0usize;
            if *uncomp_size == u32::MAX as u64 {
                *uncomp_size = read_u64_le(payload, cur, "ZIP64 extra usize")?;
                cur += 8;
            }
            if *comp_size == u32::MAX as u64 {
                *comp_size = read_u64_le(payload, cur, "ZIP64 extra csize")?;
                cur += 8;
            }
            if *lfh_off == u32::MAX as u64 {
                *lfh_off = read_u64_le(payload, cur, "ZIP64 extra LFH offset")?;
            }
        }
        pos += 4 + data_size;
    }
    Ok(())
}

struct WrittenZipEntry {
    name: String,
    method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
}

/// Pure-Rust streaming ZIP archive writer supporting `STORE` and `DEFLATE` (with ZIP64 fallback).
pub struct ZipStoreWriter<W: Write> {
    inner: W,
    compression: ZipCompression,
    offset: u64,
    entries: Vec<WrittenZipEntry>,
}

impl ZipStoreWriter<File> {
    /// Create a new `.zip` file writer at `path`.
    pub fn create(path: impl AsRef<Path>, compression: ZipCompression) -> Result<Self> {
        let file = File::create(path.as_ref())?;
        Ok(Self::new(file, compression))
    }
}

impl<W: Write> ZipStoreWriter<W> {
    /// Wrap any `Write` sink to produce a valid ZIP archive.
    pub fn new(inner: W, compression: ZipCompression) -> Self {
        Self {
            inner,
            compression,
            offset: 0,
            entries: Vec::new(),
        }
    }

    /// Write one validated key/value pair into the archive.
    pub fn put(&mut self, key: &str, value: &[u8]) -> Result<()> {
        let valid = validate_store_key(key)?;
        let crc = crc32_ieee(value);
        let (method, payload): (u16, Vec<u8>) = match self.compression {
            ZipCompression::Store => (ZIP_METHOD_STORE, value.to_vec()),
            ZipCompression::Deflate(level) => {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(level.min(9)));
                enc.write_all(value)?;
                (ZIP_METHOD_DEFLATE, enc.finish()?)
            }
        };
        let name_bytes = valid.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| Error::InvalidKey("ZIP entry name exceeds 65535 bytes".into()))?;
        let uncomp_u64 = value.len() as u64;
        let comp_u64 = payload.len() as u64;
        let need_z64 = uncomp_u64 >= u32::MAX as u64 || comp_u64 >= u32::MAX as u64;
        let version_needed: u16 = if need_z64 { 45 } else { 20 };
        let lfh_offset = self.offset;

        let extra_len: u16 = if need_z64 { 20 } else { 0 };
        self.write_all(&LFH_SIG.to_le_bytes())?;
        self.write_all(&version_needed.to_le_bytes())?;
        self.write_all(&ZIP_FLAG_UTF8.to_le_bytes())?; // UTF-8 filename flag (bit 11)
        self.write_all(&method.to_le_bytes())?;
        self.write_all(&0u16.to_le_bytes())?; // mod time
        self.write_all(&0u16.to_le_bytes())?; // mod date
        self.write_all(&crc.to_le_bytes())?;
        self.write_all(&(if need_z64 { u32::MAX } else { comp_u64 as u32 }).to_le_bytes())?;
        self.write_all(
            &(if need_z64 {
                u32::MAX
            } else {
                uncomp_u64 as u32
            })
            .to_le_bytes(),
        )?;
        self.write_all(&name_len.to_le_bytes())?;
        self.write_all(&extra_len.to_le_bytes())?;
        self.write_all(name_bytes)?;
        if need_z64 {
            self.write_all(&0x0001u16.to_le_bytes())?;
            self.write_all(&16u16.to_le_bytes())?;
            self.write_all(&uncomp_u64.to_le_bytes())?;
            self.write_all(&comp_u64.to_le_bytes())?;
        }
        self.write_all(&payload)?;

        self.entries.push(WrittenZipEntry {
            name: valid,
            method,
            crc32: crc,
            compressed_size: comp_u64,
            uncompressed_size: uncomp_u64,
            local_header_offset: lfh_offset,
        });
        Ok(())
    }

    /// Finalize the central directory and end-of-central-directory records.
    pub fn finish(mut self) -> Result<()> {
        let cd_offset = self.offset;
        let entries = std::mem::take(&mut self.entries);
        let mut need_z64_eocd = entries.len() >= u16::MAX as usize || cd_offset >= u32::MAX as u64;
        for entry in &entries {
            let name_bytes = entry.name.as_bytes();
            let name_len = name_bytes.len() as u16;
            let mut extra = Vec::new();
            let c_z64 = entry.compressed_size >= u32::MAX as u64;
            let u_z64 = entry.uncompressed_size >= u32::MAX as u64;
            let o_z64 = entry.local_header_offset >= u32::MAX as u64;
            if c_z64 || u_z64 || o_z64 {
                need_z64_eocd = true;
                let mut z64_fields = Vec::new();
                if u_z64 {
                    z64_fields.extend_from_slice(&entry.uncompressed_size.to_le_bytes());
                }
                if c_z64 {
                    z64_fields.extend_from_slice(&entry.compressed_size.to_le_bytes());
                }
                if o_z64 {
                    z64_fields.extend_from_slice(&entry.local_header_offset.to_le_bytes());
                }
                extra.extend_from_slice(&0x0001u16.to_le_bytes());
                extra.extend_from_slice(&(z64_fields.len() as u16).to_le_bytes());
                extra.extend_from_slice(&z64_fields);
            }
            let version: u16 = if !extra.is_empty() { 45 } else { 20 };
            self.write_all(&CD_SIG.to_le_bytes())?;
            self.write_all(&version.to_le_bytes())?;
            self.write_all(&version.to_le_bytes())?;
            self.write_all(&ZIP_FLAG_UTF8.to_le_bytes())?; // UTF-8 filename flag (bit 11)
            self.write_all(&entry.method.to_le_bytes())?;
            self.write_all(&0u16.to_le_bytes())?;
            self.write_all(&0u16.to_le_bytes())?;
            self.write_all(&entry.crc32.to_le_bytes())?;
            self.write_all(
                &(if c_z64 {
                    u32::MAX
                } else {
                    entry.compressed_size as u32
                })
                .to_le_bytes(),
            )?;
            self.write_all(
                &(if u_z64 {
                    u32::MAX
                } else {
                    entry.uncompressed_size as u32
                })
                .to_le_bytes(),
            )?;
            self.write_all(&name_len.to_le_bytes())?;
            self.write_all(&(extra.len() as u16).to_le_bytes())?;
            self.write_all(&0u16.to_le_bytes())?; // comment len
            self.write_all(&0u16.to_le_bytes())?; // disk start
            self.write_all(&0u16.to_le_bytes())?; // internal attrs
            self.write_all(&0u32.to_le_bytes())?; // external attrs
            self.write_all(
                &(if o_z64 {
                    u32::MAX
                } else {
                    entry.local_header_offset as u32
                })
                .to_le_bytes(),
            )?;
            self.write_all(name_bytes)?;
            self.write_all(&extra)?;
        }

        let cd_size = self.offset - cd_offset;
        if cd_size >= u32::MAX as u64 {
            need_z64_eocd = true;
        }
        if need_z64_eocd {
            let z64_off = self.offset;
            let count = entries.len() as u64;
            self.write_all(&ZIP64_EOCD_SIG.to_le_bytes())?;
            self.write_all(&44u64.to_le_bytes())?;
            self.write_all(&45u16.to_le_bytes())?;
            self.write_all(&45u16.to_le_bytes())?;
            self.write_all(&0u32.to_le_bytes())?;
            self.write_all(&0u32.to_le_bytes())?;
            self.write_all(&count.to_le_bytes())?;
            self.write_all(&count.to_le_bytes())?;
            self.write_all(&cd_size.to_le_bytes())?;
            self.write_all(&cd_offset.to_le_bytes())?;

            self.write_all(&ZIP64_LOCATOR_SIG.to_le_bytes())?;
            self.write_all(&0u32.to_le_bytes())?;
            self.write_all(&z64_off.to_le_bytes())?;
            self.write_all(&1u32.to_le_bytes())?;
        }

        self.write_all(&EOCD_SIG.to_le_bytes())?;
        self.write_all(&0u16.to_le_bytes())?;
        self.write_all(&0u16.to_le_bytes())?;
        let eocd_count = if need_z64_eocd {
            u16::MAX
        } else {
            entries.len() as u16
        };
        let eocd_cd_size = if need_z64_eocd {
            u32::MAX
        } else {
            cd_size as u32
        };
        let eocd_cd_off = if need_z64_eocd {
            u32::MAX
        } else {
            cd_offset as u32
        };
        self.write_all(&eocd_count.to_le_bytes())?;
        self.write_all(&eocd_count.to_le_bytes())?;
        self.write_all(&eocd_cd_size.to_le_bytes())?;
        self.write_all(&eocd_cd_off.to_le_bytes())?;
        self.write_all(&0u16.to_le_bytes())?; // comment len
        self.inner.flush()?;
        Ok(())
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        self.inner.write_all(bytes)?;
        self.offset = self
            .offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| Error::InvalidArchive("ZIP archive size overflow".into()))?;
        Ok(())
    }
}
