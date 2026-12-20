#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )
)]
//! Read-only Virtual File Driver (VFD) storage backends for multi-file and
//! versioned HDF5 containers.

pub mod family;
pub mod multi;
pub mod onion;
pub mod subfiling;

use std::path::Path;
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};

use crate::error::{Error, Result};
use crate::io::usize_to_u64;
use crate::storage::{DynStorage, FileStorage, Storage, StorageBuffer};
use crate::{normalize_resolver_path, open_external_file_within_base, Hdf5File, OpenOptions};

pub use family::FamilyStorage;
pub use multi::{MultiStorage, MultiStorageMember, SplitStorage};
pub use onion::{
    OnionRevision, OnionRevisionDiff, OnionRevisionInfo, OnionStorage,
    DEFAULT_MAX_ONION_METADATA_BYTES,
};
pub use subfiling::{
    SubfilingConfig, SubfilingStorage, DEFAULT_MAX_SUBFILING_CONFIG_BYTES,
    DEFAULT_MAX_SUBFILING_COUNT,
};

/// Validate that `offset..offset + dst_len` fits inside `total_len`.
pub(crate) fn check_virtual_range(total_len: u64, offset: u64, dst_len: usize) -> Result<u64> {
    let needed = usize_to_u64(dst_len);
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

/// Allocate and populate a [`StorageBuffer`] via [`Storage::read_range_into`].
pub(crate) fn read_range_via_into(
    storage: &dyn Storage,
    offset: u64,
    len: usize,
) -> Result<StorageBuffer> {
    check_virtual_range(storage.len(), offset, len)?;
    if len == 0 {
        return Ok(StorageBuffer::from_vec(Vec::new()));
    }
    let mut buf = vec![0u8; len];
    storage.read_range_into(offset, &mut buf)?;
    Ok(StorageBuffer::from_vec(buf))
}

/// Open a relative path confined strictly inside `base_dir` (no `..`, no
/// absolute paths, and no symlinks on Unix).
pub(crate) fn open_confined_file(
    base_dir: &Path,
    filename: &str,
    description: &str,
) -> Result<Option<DynStorage>> {
    let relative = normalize_resolver_path(filename, description)?;
    let Some(file) = open_external_file_within_base(base_dir, &relative, description, filename)?
    else {
        return Ok(None);
    };
    Ok(Some(Arc::new(FileStorage::from_file(file)?)))
}

/// Open a confined relative path while counting actual opens against `security`.
///
/// Missing files return `Ok(None)` without consuming quota.
pub(crate) fn open_confined_file_with_security(
    base_dir: &Path,
    filename: &str,
    description: &str,
    security: Option<(&SecurityLimits, &SecurityState)>,
) -> Result<Option<DynStorage>> {
    let Some(storage) = open_confined_file(base_dir, filename, description)? else {
        return Ok(None);
    };
    if let Some((limits, state)) = security {
        state
            .try_record_external_file_open(limits)
            .map_err(Error::ResourceLimit)?;
    }
    Ok(Some(storage))
}

/// Open a required confined relative path while counting the open against `security`.
pub(crate) fn open_required_confined_file_with_security(
    base_dir: &Path,
    filename: &str,
    description: &str,
    security: Option<(&SecurityLimits, &SecurityState)>,
) -> Result<DynStorage> {
    open_confined_file_with_security(base_dir, filename, description, security)?
        .ok_or_else(|| Error::InvalidData(format!("{description} file not found: {filename}")))
}

/// Wrap an opened VFD storage in [`Hdf5File`] sharing `security_state`.
pub(crate) fn open_vfd_hdf5_with_state(
    storage: DynStorage,
    options: OpenOptions,
    security_state: Arc<SecurityState>,
) -> Result<Hdf5File> {
    Hdf5File::from_storage_with_options_and_state(storage, options, security_state)
}

/// Split a full path into `(parent_dir, file_name_utf8)`.
pub(crate) fn split_parent_and_name<'a>(
    path: &'a Path,
    description: &str,
) -> Result<(&'a Path, &'a str)> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| Error::InvalidData(format!("{description} path has no valid file name")))?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    Ok((parent, name))
}

/// Copy `available` bytes from `src` at `src_offset` into `dst`, zero-filling
/// any remaining tail of `dst`.
pub(crate) fn read_or_zero_fill(src: &dyn Storage, src_offset: u64, dst: &mut [u8]) -> Result<()> {
    let avail_u64 = src.len().saturating_sub(src_offset);
    let take = usize::try_from(avail_u64)
        .unwrap_or(dst.len())
        .min(dst.len());
    if let Some(head) = dst.get_mut(..take) {
        if !head.is_empty() {
            src.read_range_into(src_offset, head)?;
        }
    }
    if let Some(tail) = dst.get_mut(take..) {
        tail.fill(0);
    }
    Ok(())
}
