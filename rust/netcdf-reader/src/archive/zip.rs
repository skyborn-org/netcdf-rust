//! Pure-Rust ZIP32/ZIP64 member reader reusing `netcdf_nczarr::store::zip`.
//!
//! `STORE` entries return zero-copy [`SubRangeStorage`] views directly over the
//! backing storage without heap copies or temporary files; `DEFLATE` entries are
//! decoded with bounded memory and IEEE CRC32 verification.

use std::collections::BTreeMap;
use std::sync::Arc;

use flate2::read::DeflateDecoder;
use hdf5_reader::storage::{BytesStorage, DynStorage};
use netcdf_nczarr::checksum::crc32_ieee;
use netcdf_nczarr::codec::CodecLimits;
use netcdf_nczarr::store::zip::{
    parse_zip_directory_with_validator, resolve_zip_data_offset, ZipEntryInfo, ZIP_METHOD_DEFLATE,
    ZIP_METHOD_STORE,
};

use super::{
    max_compressed_bytes, read_bounded, select_archive_member, validate_member_name,
    ArchiveMemberInfo, SubRangeStorage, DEFAULT_MAX_ARCHIVE_ENTRIES,
};
use crate::error::{Error, Result};

fn zip_err(err: netcdf_nczarr::Error) -> Error {
    Error::InvalidData(format!("ZIP archive error: {err}"))
}

fn read_storage_exact(
    storage: &DynStorage,
    offset: u64,
    len: usize,
) -> netcdf_nczarr::Result<Vec<u8>> {
    let buf = storage
        .read_range(offset, len)
        .map_err(|err| netcdf_nczarr::Error::InvalidArchive(err.to_string()))?;
    Ok(buf.as_ref().to_vec())
}

fn parse_entries(storage: &DynStorage, max_bytes: usize) -> Result<BTreeMap<String, ZipEntryInfo>> {
    let limits = CodecLimits {
        max_zip_entry_bytes: max_bytes,
        max_zip_entries: DEFAULT_MAX_ARCHIVE_ENTRIES,
        ..CodecLimits::default()
    };
    parse_zip_directory_with_validator(
        |off, len| read_storage_exact(storage, off, len),
        storage.len(),
        &limits,
        |name| {
            validate_member_name(name)
                .map_err(|err| netcdf_nczarr::Error::InvalidKey(err.to_string()))
        },
    )
    .map_err(zip_err)
}

fn entry_data_offset(storage: &DynStorage, entry: &ZipEntryInfo) -> Result<u64> {
    resolve_zip_data_offset(
        |off, len| read_storage_exact(storage, off, len),
        entry.local_header_offset,
    )
    .map_err(zip_err)
}

fn entry_to_member_info(
    name: String,
    entry: &ZipEntryInfo,
    data_offset: Option<u64>,
) -> ArchiveMemberInfo {
    let is_store = entry.method == ZIP_METHOD_STORE;
    let method = match entry.method {
        ZIP_METHOD_STORE => "store".to_string(),
        ZIP_METHOD_DEFLATE => "deflate".to_string(),
        other => format!("zip-method-{other}"),
    };
    ArchiveMemberInfo {
        name,
        size: Some(entry.uncompressed_size),
        compressed_size: Some(entry.compressed_size),
        method,
        data_offset,
        is_zero_copy: is_store,
    }
}

/// List all validated non-directory members in a ZIP32/ZIP64 archive.
pub fn list_zip_members(storage: &DynStorage, max_bytes: usize) -> Result<Vec<ArchiveMemberInfo>> {
    let entries = parse_entries(storage, max_bytes)?;
    let mut out = Vec::with_capacity(entries.len());
    for (name, entry) in entries {
        let data_offset = if entry.method == ZIP_METHOD_STORE {
            Some(entry_data_offset(storage, &entry)?)
        } else {
            None
        };
        out.push(entry_to_member_info(name, &entry, data_offset));
    }
    Ok(out)
}

/// Open a selected (or uniquely auto-selected) member from a ZIP32/ZIP64 archive.
pub fn open_zip_member_storage(
    storage: &DynStorage,
    member: Option<&str>,
    max_bytes: usize,
) -> Result<DynStorage> {
    let entries = parse_entries(storage, max_bytes)?;
    let infos: Vec<ArchiveMemberInfo> = entries
        .iter()
        .map(|(name, entry)| entry_to_member_info(name.clone(), entry, None))
        .collect();
    let selected = select_archive_member(&infos, member)?;
    let entry = entries
        .get(&selected.name)
        .ok_or_else(|| Error::InvalidData(format!("ZIP member '{}' disappeared", selected.name)))?;
    let data_offset = entry_data_offset(storage, entry)?;

    match entry.method {
        ZIP_METHOD_STORE => {
            if entry.compressed_size != entry.uncompressed_size {
                return Err(Error::InvalidData(format!(
                    "ZIP STORE member '{}' has mismatched compressed ({}) and uncompressed ({}) sizes",
                    selected.name, entry.compressed_size, entry.uncompressed_size
                )));
            }
            let view =
                SubRangeStorage::new(Arc::clone(storage), data_offset, entry.uncompressed_size)?;
            Ok(Arc::new(view))
        }
        ZIP_METHOD_DEFLATE => {
            let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
            if entry.uncompressed_size > max_u64 {
                return Err(Error::InvalidData(format!(
                    "ZIP member '{}' ({} bytes) exceeds max archive limit ({max_bytes} bytes)",
                    selected.name, entry.uncompressed_size
                )));
            }
            let comp_cap = max_compressed_bytes(max_bytes);
            if entry.compressed_size > u64::try_from(comp_cap).unwrap_or(u64::MAX) {
                return Err(Error::InvalidData(format!(
                    "ZIP member '{}' compressed size ({} bytes) exceeds safety limit ({comp_cap} bytes)",
                    selected.name, entry.compressed_size
                )));
            }
            let comp_len = usize::try_from(entry.compressed_size).map_err(|_| {
                Error::InvalidData(format!(
                    "ZIP member '{}' compressed size exceeds platform usize",
                    selected.name
                ))
            })?;
            let raw = storage.read_range(data_offset, comp_len)?;
            let mut dec = DeflateDecoder::new(raw.as_ref());
            let decoded = read_bounded(
                &mut dec,
                max_bytes,
                &format!("ZIP member '{}'", selected.name),
            )?;
            if decoded.len() as u64 != entry.uncompressed_size {
                return Err(Error::InvalidData(format!(
                    "ZIP member '{}' size mismatch: expected {}, got {}",
                    selected.name,
                    entry.uncompressed_size,
                    decoded.len()
                )));
            }
            let actual_crc = crc32_ieee(&decoded);
            if actual_crc != entry.crc32 {
                return Err(Error::InvalidData(format!(
                    "ZIP member '{}' CRC32 mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                    selected.name, entry.crc32
                )));
            }
            Ok(Arc::new(BytesStorage::new(decoded)))
        }
        other => Err(Error::UnsupportedFeature(format!(
            "unsupported ZIP compression method {other} for member '{}'",
            selected.name
        ))),
    }
}
