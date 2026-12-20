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
//! HDF5 Multi (`H5FD_MULTI`) and Split (`H5FD_SPLIT`) VFD read-only storage
//! adapters backed by the `NCSAmult` Driver Information Block.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};

use crate::error::{Error, Result};
use crate::io::usize_to_u64;
use crate::storage::{DynStorage, OffsetStorage, Storage, StorageBuffer};
use crate::superblock::{DriverInfo, DriverInfoBlock, MemoryType, Superblock};
use crate::vfd::{
    check_virtual_range, open_required_confined_file_with_security, open_vfd_hdf5_with_state,
    read_range_via_into, split_parent_and_name,
};
use crate::{Hdf5File, OpenOptions};

/// One backing file slot mapped into a [`MultiStorage`] virtual address space.
#[derive(Clone)]
pub struct MultiStorageMember {
    /// HDF5 memory class owning this member.
    pub memory_type: MemoryType,
    /// Starting logical address mapped to offset `0` of `storage`.
    pub start_address: u64,
    /// End-of-allocated logical offset recorded by HDF5.
    pub eoa: u64,
    /// Backing random-access storage for this member file.
    pub storage: DynStorage,
}

/// Random-access storage routing logical reads by address range across HDF5
/// Multi/Split member files (`H5FD_multi_read` semantics).
pub struct MultiStorage {
    members: Vec<MultiStorageMember>,
    total_len: u64,
    driver_info: Option<DriverInfoBlock>,
}

impl MultiStorage {
    /// Open a Multi or Split file set inside `base_dir` from the superblock
    /// member filename (for example `"sample-m.h5"` or `"sample-s.h5"`).
    ///
    /// The `%s` template prefix is inferred from the superblock member's
    /// `name_template` in the `NCSAmult` Driver Information Block.
    pub fn open(base_dir: impl AsRef<Path>, entry_filename: &str) -> Result<Self> {
        Self::open_with_security(base_dir.as_ref(), entry_filename, None)
    }

    fn open_with_security(
        base_dir: &Path,
        entry_filename: &str,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Self> {
        let entry = open_required_confined_file_with_security(
            base_dir,
            entry_filename,
            "multi superblock",
            security,
        )?;
        let superblock = Superblock::parse_from_storage(entry.as_ref())?;
        let aligned = OffsetStorage::new(Arc::clone(&entry), superblock.base_address);
        let Some(drv) = superblock.parse_driver_info(&aligned)? else {
            return Err(Error::InvalidData(
                "multi entry superblock has no driver info block".into(),
            ));
        };
        let DriverInfo::Multi { members, .. } = &drv.info else {
            return Err(Error::InvalidData(
                "entry driver info block is not NCSAmult".into(),
            ));
        };
        let super_member = members
            .iter()
            .find(|m| m.memory_type == MemoryType::Super)
            .or_else(|| members.first())
            .ok_or_else(|| Error::InvalidData("multi driver info has no members".into()))?;
        let prefix = infer_template_prefix(entry_filename, &super_member.name_template)?;
        Self::open_with_driver_info_inner(
            base_dir,
            &prefix,
            drv,
            Some((entry_filename, &entry)),
            security,
        )
    }

    /// Open a Multi or Split file set using an explicit `%s` prefix and parsed
    /// [`DriverInfoBlock`].
    pub fn open_with_driver_info(
        base_dir: impl AsRef<Path>,
        prefix: &str,
        driver_info: DriverInfoBlock,
    ) -> Result<Self> {
        Self::open_with_driver_info_inner(base_dir.as_ref(), prefix, driver_info, None, None)
    }

    fn open_with_driver_info_inner(
        base_dir: &Path,
        prefix: &str,
        driver_info: DriverInfoBlock,
        preopened_entry: Option<(&str, &DynStorage)>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Self> {
        let DriverInfo::Multi { ref members, .. } = driver_info.info else {
            return Err(Error::InvalidData(
                "driver info block is not NCSAmult".into(),
            ));
        };
        let mut opened_by_name: HashMap<String, DynStorage> = HashMap::new();
        if let Some((entry_name, entry_storage)) = preopened_entry {
            opened_by_name.insert(entry_name.to_string(), Arc::clone(entry_storage));
        }
        let mut opened = Vec::with_capacity(members.len());
        for spec in members {
            let member_name = format_multi_member_name(&spec.name_template, prefix)?;
            let storage = if let Some(existing) = opened_by_name.get(&member_name) {
                Arc::clone(existing)
            } else {
                let fresh = open_required_confined_file_with_security(
                    base_dir,
                    &member_name,
                    "multi member",
                    security,
                )?;
                opened_by_name.insert(member_name, Arc::clone(&fresh));
                fresh
            };
            opened.push(MultiStorageMember {
                memory_type: spec.memory_type,
                start_address: spec.start_address,
                eoa: spec.eoa,
                storage,
            });
        }
        let mut storage = Self::from_parts(opened)?;
        storage.driver_info = Some(driver_info);
        Ok(storage)
    }

    /// Open an [`Hdf5File`] over a Multi/Split entry file inside `base_dir`,
    /// propagating `options`.
    pub fn open_hdf5(
        base_dir: impl AsRef<Path>,
        entry_filename: &str,
        options: OpenOptions,
    ) -> Result<Hdf5File> {
        let state = Arc::new(SecurityState::new());
        let storage = Self::open_with_security(
            base_dir.as_ref(),
            entry_filename,
            Some((&options.security_limits, &state)),
        )?;
        open_vfd_hdf5_with_state(Arc::new(storage), options, state)
    }

    /// Open an [`Hdf5File`] from a combined path such as `"dir/data-m.h5"`.
    pub fn open_hdf5_path(path: impl AsRef<Path>, options: OpenOptions) -> Result<Hdf5File> {
        let (dir, name) = split_parent_and_name(path.as_ref(), "multi")?;
        Self::open_hdf5(dir, name, options)
    }

    /// Construct a `MultiStorage` from pre-opened members sorted by
    /// `start_address`.
    pub fn from_parts(mut members: Vec<MultiStorageMember>) -> Result<Self> {
        if members.is_empty() {
            return Err(Error::InvalidData(
                "multi storage requires at least one member".into(),
            ));
        }
        let mut seen_starts = HashSet::with_capacity(members.len());
        let mut total_len = 0u64;
        for member in &members {
            if !seen_starts.insert(member.start_address) {
                return Err(Error::InvalidData(format!(
                    "duplicate multi member start address {:#x}",
                    member.start_address
                )));
            }
            let member_end = member
                .start_address
                .checked_add(member.storage.len())
                .ok_or_else(|| Error::InvalidData("multi member end address overflows".into()))?;
            if member_end > total_len {
                total_len = member_end;
            }
        }
        members.sort_by_key(|m| m.start_address);
        Ok(Self {
            members,
            total_len,
            driver_info: None,
        })
    }

    /// Return the parsed `NCSAmult` driver info block when opened from disk.
    pub fn driver_info(&self) -> Option<&DriverInfoBlock> {
        self.driver_info.as_ref()
    }

    /// Member definitions sorted by ascending virtual `start_address`.
    pub fn members(&self) -> &[MultiStorageMember] {
        &self.members
    }

    fn member_for_offset(&self, offset: u64) -> Result<(&MultiStorageMember, Option<u64>)> {
        let idx = match self
            .members
            .binary_search_by_key(&offset, |m| m.start_address)
        {
            Ok(i) => i,
            Err(0) => return Err(Error::OffsetOutOfBounds(offset)),
            Err(i) => i.saturating_sub(1),
        };
        let member = self
            .members
            .get(idx)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        let next_start = idx
            .checked_add(1)
            .and_then(|next| self.members.get(next))
            .map(|m| m.start_address);
        Ok((member, next_start))
    }
}

impl Storage for MultiStorage {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        read_range_via_into(self, offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let end = check_virtual_range(self.total_len, offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        let (member, next_start) = self.member_for_offset(offset)?;
        if let Some(limit) = next_start {
            if end > limit {
                return Err(Error::InvalidData(format!(
                    "multi read range {offset:#x}..{end:#x} crosses member boundary {limit:#x}"
                )));
            }
        }
        let local_offset = offset
            .checked_sub(member.start_address)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        let needed = usize_to_u64(dst.len());
        let available = member.storage.len().saturating_sub(local_offset);
        if needed > available {
            return Err(Error::UnexpectedEof {
                offset,
                needed,
                available,
            });
        }
        member.storage.read_range_into(local_offset, dst)
    }
}

/// Read-only storage adapter specialized for HDF5 Split files (`H5FD_SPLIT`:
/// metadata member + raw-data member encoded via `NCSAmult`).
pub struct SplitStorage {
    inner: MultiStorage,
}

impl SplitStorage {
    /// Open a split file pair inside `base_dir` from the metadata filename
    /// (for example `"dataset-m.h5"`), verifying the driver info layout is split.
    pub fn open(base_dir: impl AsRef<Path>, meta_filename: &str) -> Result<Self> {
        let inner = MultiStorage::open(base_dir, meta_filename)?;
        let is_split = inner.driver_info().is_some_and(|drv| drv.info.is_split());
        if !is_split {
            return Err(Error::InvalidData(
                "driver info block does not describe an H5FD_SPLIT layout".into(),
            ));
        }
        Ok(Self { inner })
    }

    /// Open an [`Hdf5File`] over a split file pair, propagating `options`.
    pub fn open_hdf5(
        base_dir: impl AsRef<Path>,
        meta_filename: &str,
        options: OpenOptions,
    ) -> Result<Hdf5File> {
        let state = Arc::new(SecurityState::new());
        let inner = MultiStorage::open_with_security(
            base_dir.as_ref(),
            meta_filename,
            Some((&options.security_limits, &state)),
        )?;
        let is_split = inner.driver_info().is_some_and(|drv| drv.info.is_split());
        if !is_split {
            return Err(Error::InvalidData(
                "driver info block does not describe an H5FD_SPLIT layout".into(),
            ));
        }
        open_vfd_hdf5_with_state(Arc::new(Self { inner }), options, state)
    }

    /// Borrow the underlying [`MultiStorage`] router.
    pub fn as_multi(&self) -> &MultiStorage {
        &self.inner
    }
}

impl Storage for SplitStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.inner.read_range_into(offset, dst)
    }
}

/// Split an `NCSAmult` member name template at its single unescaped `%s`
/// specifier (`%%` escapes literal `%`).
pub(crate) fn split_multi_template(template: &str) -> Result<(String, Option<String>)> {
    let bytes = template.as_bytes();
    let mut head = String::with_capacity(template.len());
    let mut tail = String::new();
    let mut pos = 0usize;
    let mut seen_s = false;
    while let Some(&byte) = bytes.get(pos) {
        if byte != b'%' {
            let ch = template
                .get(pos..)
                .and_then(|s| s.chars().next())
                .ok_or_else(|| Error::InvalidData("invalid UTF-8 in multi template".into()))?;
            if seen_s {
                tail.push(ch);
            } else {
                head.push(ch);
            }
            pos = pos.saturating_add(ch.len_utf8());
            continue;
        }
        pos = pos.saturating_add(1);
        let Some(&spec) = bytes.get(pos) else {
            return Err(Error::InvalidData(
                "dangling '%' in multi member name template".into(),
            ));
        };
        match spec {
            b'%' => {
                if seen_s {
                    tail.push('%');
                } else {
                    head.push('%');
                }
                pos = pos.saturating_add(1);
            }
            b's' if !seen_s => {
                seen_s = true;
                pos = pos.saturating_add(1);
            }
            b's' => {
                return Err(Error::InvalidData(
                    "multi member template contains multiple '%s' specifiers".into(),
                ));
            }
            other => {
                return Err(Error::InvalidData(format!(
                    "unsupported format specifier '%{}' in multi member template",
                    char::from(other)
                )));
            }
        }
    }
    Ok((head, seen_s.then_some(tail)))
}

/// Format an `NCSAmult` member name template containing at most one `%s`
/// specifier (`%%` escapes literal `%`).
fn format_multi_member_name(template: &str, prefix: &str) -> Result<String> {
    let (head, tail) = split_multi_template(template)?;
    let Some(tail) = tail else {
        return Ok(head);
    };
    let mut out = String::with_capacity(
        head.len()
            .saturating_add(prefix.len())
            .saturating_add(tail.len()),
    );
    out.push_str(&head);
    out.push_str(prefix);
    out.push_str(&tail);
    Ok(out)
}

fn infer_template_prefix(entry_filename: &str, template: &str) -> Result<String> {
    let (head, tail) = split_multi_template(template)?;
    let Some(tail) = tail else {
        return Ok(String::new());
    };
    if let Some(rest) = entry_filename.strip_prefix(&head) {
        if let Some(prefix) = rest.strip_suffix(&tail) {
            return Ok(prefix.to_string());
        }
    }
    // Fall back to treating `entry_filename` directly as the prefix (matches H5Fopen).
    Ok(entry_filename.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_template_prefix_handles_escaped_percent_before_specifier() {
        let prefix = infer_template_prefix("pre_%s_demo-m.h5", "pre_%%s_%s-m.h5").unwrap();
        assert_eq!(prefix, "demo");
        let formatted = format_multi_member_name("pre_%%s_%s-r.h5", &prefix).unwrap();
        assert_eq!(formatted, "pre_%s_demo-r.h5");
        assert!(infer_template_prefix("a_b", "%s_%s").is_err());
    }

    #[test]
    fn preopened_entry_and_shared_members_are_counted_once() {
        use crate::storage::BytesStorage;
        use crate::superblock::MultiFileMember;

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("set-m.h5"), b"meta").unwrap();
        std::fs::write(dir.path().join("set-r.h5"), b"raw!").unwrap();
        let entry: DynStorage = Arc::new(BytesStorage::new(b"meta".to_vec()));
        let drv = DriverInfoBlock {
            version: 0,
            driver_name: *b"NCSAmult",
            info: DriverInfo::Multi {
                member_map: [
                    MemoryType::Super,
                    MemoryType::Super,
                    MemoryType::Draw,
                    MemoryType::GHeap,
                    MemoryType::Super,
                    MemoryType::Super,
                ],
                members: vec![
                    MultiFileMember {
                        memory_type: MemoryType::Super,
                        start_address: 0,
                        eoa: 4,
                        name_template: "%s-m.h5".into(),
                    },
                    MultiFileMember {
                        memory_type: MemoryType::GHeap,
                        start_address: 4,
                        eoa: 8,
                        name_template: "%s-m.h5".into(),
                    },
                    MultiFileMember {
                        memory_type: MemoryType::Draw,
                        start_address: 8,
                        eoa: 12,
                        name_template: "%s-r.h5".into(),
                    },
                ],
            },
        };

        // Entry file already occupies slot 1; raw member takes slot 2; shared meta member reuses entry.
        let limits = SecurityLimits::untrusted().with_max_external_file_opens(2);
        let state = SecurityState::new();
        state.try_record_external_file_open(&limits).unwrap();
        let storage = MultiStorage::open_with_driver_info_inner(
            dir.path(),
            "set",
            drv.clone(),
            Some(("set-m.h5", &entry)),
            Some((&limits, &state)),
        )
        .unwrap();
        assert_eq!(storage.len(), 12);

        let tight = SecurityLimits::untrusted().with_max_external_file_opens(1);
        let tight_state = SecurityState::new();
        tight_state.try_record_external_file_open(&tight).unwrap();
        let err = MultiStorage::open_with_driver_info_inner(
            dir.path(),
            "set",
            drv,
            Some(("set-m.h5", &entry)),
            Some((&tight, &tight_state)),
        );
        assert!(matches!(err, Err(Error::ResourceLimit(_))));
    }
}
