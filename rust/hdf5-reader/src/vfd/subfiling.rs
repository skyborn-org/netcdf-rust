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
//! HDF5 1.14 Subfiling VFD (`H5FDsubfiling`) read-only storage adapter parsing
//! `.config` sidecar metadata and striping reads across `.subfile_*` files.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};
use parking_lot::Mutex;

use crate::error::{Error, Result};
use crate::io::usize_to_u64;
use crate::storage::{DynStorage, Storage, StorageBuffer};
use crate::vfd::{
    check_virtual_range, open_confined_file, open_confined_file_with_security,
    open_required_confined_file_with_security, open_vfd_hdf5_with_state, read_or_zero_fill,
    read_range_via_into, split_parent_and_name,
};
use crate::{normalize_resolver_path, Hdf5File, OpenOptions};

/// Default maximum `.config` sidecar file size accepted (1 MiB).
pub const DEFAULT_MAX_SUBFILING_CONFIG_BYTES: usize = 1024 * 1024;
/// Default maximum number of subfiles permitted in one `.config` file.
pub const DEFAULT_MAX_SUBFILING_COUNT: usize = 65_536;

/// Parsed HDF5 Subfiling VFD `.config` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubfilingConfig {
    /// Byte size of one contiguous stripe inside each subfile (`> 0`).
    pub stripe_size: u64,
    /// Optional number of I/O concentrators recorded by HDF5.
    pub aggregator_count: Option<u64>,
    /// Total number of striped subfiles (`> 0`).
    pub subfile_count: usize,
    /// Original logical HDF5 filename metadata entry, if recorded.
    pub hdf5_file: Option<String>,
    /// Optional subfile directory entry from the config file.
    pub subfile_dir: Option<String>,
    /// Relative subfile names in stripe order (`0..subfile_count`).
    pub subfiles: Vec<String>,
}

impl SubfilingConfig {
    /// Parse a subfiling `.config` text file using [`DEFAULT_MAX_SUBFILING_COUNT`].
    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_with_limit(text, DEFAULT_MAX_SUBFILING_COUNT)
    }

    /// Parse a subfiling `.config` text file with an explicit subfile count limit.
    pub fn parse_with_limit(text: &str, max_subfiles: usize) -> Result<Self> {
        let mut stripe_size: Option<u64> = None;
        let mut aggregator_count: Option<u64> = None;
        let mut subfile_count: Option<usize> = None;
        let mut hdf5_file: Option<String> = None;
        let mut subfile_dir: Option<String> = None;
        let mut subfiles = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((key, value)) = line.split_once('=') {
                let key = key.trim();
                let value = value.trim();
                match key {
                    "stripe_size" => {
                        let parsed = parse_positive_u64(value, "subfiling stripe_size")?;
                        if stripe_size.replace(parsed).is_some() {
                            return Err(Error::InvalidData(
                                "duplicate stripe_size entry in subfiling config".into(),
                            ));
                        }
                    }
                    "aggregator_count" => {
                        let parsed = parse_positive_u64(value, "subfiling aggregator_count")?;
                        aggregator_count = Some(parsed);
                    }
                    "subfile_count" => {
                        let parsed_u64 = parse_positive_u64(value, "subfiling subfile_count")?;
                        let parsed = usize::try_from(parsed_u64).map_err(|_| {
                            Error::InvalidData("subfiling subfile_count exceeds usize".into())
                        })?;
                        if parsed > max_subfiles {
                            return Err(Error::ResourceLimit(format!(
                                "subfiling subfile_count {parsed} exceeds limit {max_subfiles}"
                            )));
                        }
                        if subfile_count.replace(parsed).is_some() {
                            return Err(Error::InvalidData(
                                "duplicate subfile_count entry in subfiling config".into(),
                            ));
                        }
                    }
                    "hdf5_file" => hdf5_file = Some(value.to_string()),
                    "subfile_dir" => subfile_dir = Some(value.to_string()),
                    other => {
                        return Err(Error::InvalidData(format!(
                            "unknown key '{other}' in subfiling config"
                        )));
                    }
                }
            } else {
                // Validate every subfile entry eagerly so traversal paths fail before any open.
                let _ = normalize_resolver_path(line, "subfiling member")?;
                if subfiles.len() >= max_subfiles {
                    return Err(Error::ResourceLimit(format!(
                        "subfiling entry count exceeds limit {max_subfiles}"
                    )));
                }
                subfiles.push(line.to_string());
            }
        }

        let stripe_size = stripe_size
            .ok_or_else(|| Error::InvalidData("subfiling config is missing stripe_size".into()))?;
        let subfile_count = subfile_count.ok_or_else(|| {
            Error::InvalidData("subfiling config is missing subfile_count".into())
        })?;
        if subfiles.len() != subfile_count {
            return Err(Error::InvalidData(format!(
                "subfiling config declares subfile_count={subfile_count} but lists {} subfiles",
                subfiles.len()
            )));
        }
        // Validate that stripe row size does not overflow u64.
        let _block_size = stripe_size
            .checked_mul(usize_to_u64(subfile_count))
            .ok_or_else(|| {
                Error::InvalidData("subfiling stripe_size * subfile_count overflows u64".into())
            })?;

        Ok(Self {
            stripe_size,
            aggregator_count,
            subfile_count,
            hdf5_file,
            subfile_dir,
            subfiles,
        })
    }
}

enum SubfileSource {
    Disk {
        base_dir: PathBuf,
        rel_name: String,
        cached: Mutex<Option<Option<DynStorage>>>,
    },
    Memory(Option<DynStorage>),
}

struct SubfileSlot {
    source: SubfileSource,
    len: u64,
}

/// Random-access storage backend spanning striped HDF5 1.14 Subfiling files.
pub struct SubfilingStorage {
    stripe_size: u64,
    block_size: u64,
    subfiles: Vec<SubfileSlot>,
    logical_eof: u64,
    config: Option<SubfilingConfig>,
}

impl SubfilingStorage {
    /// Open a Subfiling container from its `.config` sidecar path.
    ///
    /// Relative `subfile_dir` values are confined strictly inside the config
    /// file's parent directory. Absolute `subfile_dir` entries are rejected
    /// unless they canonicalize to the config file's parent directory.
    pub fn open(config_path: impl AsRef<Path>) -> Result<Self> {
        let (dir, name) = split_parent_and_name(config_path.as_ref(), "subfiling config")?;
        Self::open_from_dir(dir, name)
    }

    /// Open a Subfiling container from `config_name` inside `base_dir`.
    pub fn open_from_dir(base_dir: impl AsRef<Path>, config_name: &str) -> Result<Self> {
        Self::open_inner(
            base_dir.as_ref(),
            config_name,
            None,
            DEFAULT_MAX_SUBFILING_CONFIG_BYTES,
            DEFAULT_MAX_SUBFILING_COUNT,
            None,
        )
    }

    /// Open a Subfiling container where subfiles reside under an explicit
    /// caller-trusted `subfile_dir`.
    pub fn open_with_subfile_dir(
        config_path: impl AsRef<Path>,
        subfile_dir: impl AsRef<Path>,
    ) -> Result<Self> {
        let (dir, name) = split_parent_and_name(config_path.as_ref(), "subfiling config")?;
        Self::open_inner(
            dir,
            name,
            Some(subfile_dir.as_ref()),
            DEFAULT_MAX_SUBFILING_CONFIG_BYTES,
            DEFAULT_MAX_SUBFILING_COUNT,
            None,
        )
    }

    /// Open an [`Hdf5File`] over a Subfiling `.config` path, propagating `options`.
    pub fn open_hdf5(config_path: impl AsRef<Path>, options: OpenOptions) -> Result<Hdf5File> {
        let (dir, name) = split_parent_and_name(config_path.as_ref(), "subfiling config")?;
        let state = Arc::new(SecurityState::new());
        let max_config_bytes = DEFAULT_MAX_SUBFILING_CONFIG_BYTES
            .min(options.max_read_bytes)
            .min(options.security_limits.max_total_alloc_bytes);
        let max_subfiles =
            DEFAULT_MAX_SUBFILING_COUNT.min(options.security_limits.max_external_file_opens);
        let storage = Self::open_inner(
            dir,
            name,
            None,
            max_config_bytes,
            max_subfiles,
            Some((&options.security_limits, &state)),
        )?;
        open_vfd_hdf5_with_state(Arc::new(storage), options, state)
    }

    /// Construct a `SubfilingStorage` from pre-opened (possibly sparse `None`)
    /// subfile storages.
    pub fn from_subfiles(stripe_size: u64, subfiles: Vec<Option<DynStorage>>) -> Result<Self> {
        if stripe_size == 0 {
            return Err(Error::InvalidData(
                "subfiling stripe_size must be greater than zero".into(),
            ));
        }
        if subfiles.is_empty() {
            return Err(Error::InvalidData(
                "subfiling storage requires at least one subfile slot".into(),
            ));
        }
        let block_size = stripe_size
            .checked_mul(usize_to_u64(subfiles.len()))
            .ok_or_else(|| {
                Error::InvalidData("subfiling stripe_size * subfile_count overflows u64".into())
            })?;
        let mut slots = Vec::with_capacity(subfiles.len());
        let mut logical_eof = 0u64;
        for (idx, storage) in subfiles.into_iter().enumerate() {
            let len = storage.as_ref().map_or(0, |s| s.len());
            logical_eof = logical_eof.max(subfile_logical_end(
                usize_to_u64(idx),
                len,
                stripe_size,
                block_size,
            )?);
            slots.push(SubfileSlot {
                source: SubfileSource::Memory(storage),
                len,
            });
        }
        Ok(Self {
            stripe_size,
            block_size,
            subfiles: slots,
            logical_eof,
            config: None,
        })
    }

    fn open_inner(
        config_dir: &Path,
        config_name: &str,
        explicit_subfile_dir: Option<&Path>,
        max_config_bytes: usize,
        max_subfiles: usize,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Self> {
        let config_storage = open_required_confined_file_with_security(
            config_dir,
            config_name,
            "subfiling config",
            security,
        )?;
        let config_len = usize::try_from(config_storage.len()).map_err(|_| {
            Error::ResourceLimit("subfiling config file exceeds platform usize".into())
        })?;
        if config_len > max_config_bytes {
            return Err(Error::ResourceLimit(format!(
                "subfiling config size {config_len} exceeds limit {max_config_bytes}"
            )));
        }
        if let Some((limits, state)) = security {
            state
                .try_reserve_alloc(config_len, limits)
                .map_err(Error::ResourceLimit)?;
        }
        let bytes = config_storage.read_range(0, config_len)?;
        let text = std::str::from_utf8(bytes.as_ref())
            .map_err(|e| Error::InvalidData(format!("subfiling config is not valid UTF-8: {e}")))?;
        let config = SubfilingConfig::parse_with_limit(text, max_subfiles)?;

        let (effective_base, rel_prefix) = match explicit_subfile_dir {
            Some(dir) => (dir.to_path_buf(), None),
            None => resolve_confined_subfile_base(config_dir, config.subfile_dir.as_deref())?,
        };
        let block_size = config
            .stripe_size
            .checked_mul(usize_to_u64(config.subfile_count))
            .ok_or_else(|| {
                Error::InvalidData("subfiling stripe_size * subfile_count overflows u64".into())
            })?;

        let mut slots = Vec::with_capacity(config.subfile_count);
        let mut logical_eof = 0u64;
        for (idx, name) in config.subfiles.iter().enumerate() {
            let rel_name = match &rel_prefix {
                Some(prefix) => format!("{prefix}/{name}"),
                None => name.clone(),
            };
            // Probe via confined open so every path component (including relative
            // `subfile_dir`) is verified against symlinks and traversal without
            // keeping all file descriptors open eagerly.
            let opened = open_confined_file_with_security(
                &effective_base,
                &rel_name,
                "subfiling member",
                security,
            )?;
            let len = opened.as_ref().map_or(0, |s| s.len());
            logical_eof = logical_eof.max(subfile_logical_end(
                usize_to_u64(idx),
                len,
                config.stripe_size,
                block_size,
            )?);
            slots.push(SubfileSlot {
                source: SubfileSource::Disk {
                    base_dir: effective_base.clone(),
                    rel_name,
                    cached: Mutex::new(None),
                },
                len,
            });
        }

        Ok(Self {
            stripe_size: config.stripe_size,
            block_size,
            subfiles: slots,
            logical_eof,
            config: Some(config),
        })
    }

    /// Return the parsed `.config` metadata when opened from disk.
    pub fn config(&self) -> Option<&SubfilingConfig> {
        self.config.as_ref()
    }

    /// Configured stripe size in bytes.
    pub fn stripe_size(&self) -> u64 {
        self.stripe_size
    }

    /// Number of subfile slots in the stripe group.
    pub fn subfile_count(&self) -> usize {
        self.subfiles.len()
    }

    fn resolve_slot(&self, index: usize) -> Result<Option<DynStorage>> {
        let slot = self
            .subfiles
            .get(index)
            .ok_or_else(|| Error::InvalidData("subfile index out of bounds".into()))?;
        match &slot.source {
            SubfileSource::Memory(storage) => Ok(storage.clone()),
            SubfileSource::Disk {
                base_dir,
                rel_name,
                cached,
            } => {
                if let Some(existing) = cached.lock().as_ref() {
                    return Ok(existing.clone());
                }
                let opened = open_confined_file(base_dir, rel_name, "subfiling member")?;
                if opened.is_none() && slot.len > 0 {
                    return Err(Error::InvalidData(format!(
                        "subfiling member disappeared after open: {rel_name}"
                    )));
                }
                let mut guard = cached.lock();
                *guard = Some(opened.clone());
                Ok(opened)
            }
        }
    }
}

impl Storage for SubfilingStorage {
    fn len(&self) -> u64 {
        self.logical_eof
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        read_range_via_into(self, offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        check_virtual_range(self.logical_eof, offset, dst.len())?;
        let mut cur = offset;
        let mut written = 0usize;
        let total = dst.len();
        while written < total {
            let stripe_row = cur
                .checked_div(self.block_size)
                .ok_or_else(|| Error::InvalidData("subfiling block size is zero".into()))?;
            let row_rem = cur
                .checked_rem(self.block_size)
                .ok_or_else(|| Error::InvalidData("subfiling block size is zero".into()))?;
            let sf_idx_u64 = row_rem
                .checked_div(self.stripe_size)
                .ok_or_else(|| Error::InvalidData("subfiling stripe size is zero".into()))?;
            let within_stripe = row_rem
                .checked_rem(self.stripe_size)
                .ok_or_else(|| Error::InvalidData("subfiling stripe size is zero".into()))?;
            let sf_idx = usize::try_from(sf_idx_u64).map_err(|_| Error::OffsetOutOfBounds(cur))?;
            let sf_offset = stripe_row
                .checked_mul(self.stripe_size)
                .and_then(|base| base.checked_add(within_stripe))
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            let stripe_rem = self.stripe_size.saturating_sub(within_stripe);
            let remaining = total.saturating_sub(written);
            let take = usize::try_from(stripe_rem)
                .unwrap_or(remaining)
                .min(remaining);
            let end = written
                .checked_add(take)
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            let slice = dst
                .get_mut(written..end)
                .ok_or(Error::OffsetOutOfBounds(cur))?;

            if let Some(storage) = self.resolve_slot(sf_idx)? {
                read_or_zero_fill(storage.as_ref(), sf_offset, slice)?;
            } else {
                slice.fill(0);
            }

            cur = cur
                .checked_add(usize_to_u64(take))
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            written = end;
        }
        Ok(())
    }
}

fn parse_positive_u64(raw: &str, context: &str) -> Result<u64> {
    let value = raw
        .parse::<u64>()
        .map_err(|_| Error::InvalidData(format!("invalid integer '{raw}' for {context}")))?;
    if value == 0 {
        return Err(Error::InvalidData(format!(
            "{context} must be greater than zero"
        )));
    }
    Ok(value)
}

fn subfile_logical_end(
    subfile_idx: u64,
    subfile_len: u64,
    stripe_size: u64,
    block_size: u64,
) -> Result<u64> {
    let Some(last_byte) = subfile_len.checked_sub(1) else {
        return Ok(0);
    };
    let stripe_row = last_byte
        .checked_div(stripe_size)
        .ok_or_else(|| Error::InvalidData("subfiling stripe size is zero".into()))?;
    let within_stripe = last_byte
        .checked_rem(stripe_size)
        .ok_or_else(|| Error::InvalidData("subfiling stripe size is zero".into()))?;
    stripe_row
        .checked_mul(block_size)
        .and_then(|base| base.checked_add(subfile_idx.checked_mul(stripe_size)?))
        .and_then(|base| base.checked_add(within_stripe))
        .and_then(|last| last.checked_add(1))
        .ok_or_else(|| Error::InvalidData("subfiling logical EOF overflows u64".into()))
}

fn resolve_confined_subfile_base(
    config_dir: &Path,
    entry: Option<&str>,
) -> Result<(PathBuf, Option<String>)> {
    let Some(raw) = entry.map(str::trim).filter(|s| !s.is_empty() && *s != ".") else {
        return Ok((config_dir.to_path_buf(), None));
    };
    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        let base_canon = config_dir.canonicalize().map_err(|e| {
            Error::InvalidData(format!(
                "cannot canonicalize subfiling config directory: {e}"
            ))
        })?;
        let cand_canon = candidate.canonicalize().map_err(|_| {
            Error::InvalidData(format!(
                "subfiling subfile_dir must stay within the config directory: {raw}"
            ))
        })?;
        let rel = cand_canon.strip_prefix(&base_canon).map_err(|_| {
            Error::InvalidData(format!(
                "subfiling subfile_dir escapes the config directory: {raw}"
            ))
        })?;
        if rel.as_os_str().is_empty() {
            return Ok((base_canon, None));
        }
        let rel_str = rel
            .to_str()
            .ok_or_else(|| Error::InvalidData("subfiling subfile_dir is not valid UTF-8".into()))?;
        return Ok((base_canon, Some(rel_str.to_string())));
    }
    let rel = normalize_resolver_path(raw, "subfiling subfile_dir")?;
    let rel_str = rel
        .to_str()
        .ok_or_else(|| Error::InvalidData("subfiling subfile_dir is not valid UTF-8".into()))?;
    Ok((config_dir.to_path_buf(), Some(rel_str.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_subfiles_do_not_consume_external_file_open_quota() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_name = "sample.h5.subfile_123.config";
        let cfg_text = "\
stripe_size=4\n\
subfile_count=4\n\
subfile_dir=.\n\
s_0.subfile\n\
s_1_missing.subfile\n\
s_2.subfile\n\
s_3_missing.subfile\n";
        std::fs::write(dir.path().join(cfg_name), cfg_text).unwrap();
        std::fs::write(dir.path().join("s_0.subfile"), b"abcd").unwrap();
        std::fs::write(dir.path().join("s_2.subfile"), b"efgh").unwrap();

        // 1 config + 2 existing subfiles = 3 opens; 2 sparse slots must consume 0.
        let limits = SecurityLimits::untrusted().with_max_external_file_opens(3);
        let state = SecurityState::new();
        let storage = SubfilingStorage::open_inner(
            dir.path(),
            cfg_name,
            None,
            DEFAULT_MAX_SUBFILING_CONFIG_BYTES,
            4,
            Some((&limits, &state)),
        )
        .unwrap();
        assert_eq!(storage.subfile_count(), 4);

        let tight = SecurityLimits::untrusted().with_max_external_file_opens(2);
        let tight_state = SecurityState::new();
        let err = SubfilingStorage::open_inner(
            dir.path(),
            cfg_name,
            None,
            DEFAULT_MAX_SUBFILING_CONFIG_BYTES,
            4,
            Some((&tight, &tight_state)),
        );
        assert!(matches!(err, Err(Error::ResourceLimit(_))));
    }
}
