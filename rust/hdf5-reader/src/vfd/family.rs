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
//! HDF5 Family VFD (`H5FD_FAMILY` / `NCSAfami`) read-only storage adapter.

use std::path::Path;
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};

use crate::error::{Error, Result};
use crate::io::usize_to_u64;
use crate::storage::{DynStorage, OffsetStorage, Storage, StorageBuffer};
use crate::superblock::{DriverInfo, Superblock};
use crate::vfd::{
    check_virtual_range, open_confined_file_with_security,
    open_required_confined_file_with_security, open_vfd_hdf5_with_state, read_or_zero_fill,
    read_range_via_into, split_parent_and_name,
};
use crate::{Hdf5File, OpenOptions};

/// Default upper bound on family member files scanned when opening sequentially.
pub const DEFAULT_MAX_FAMILY_MEMBERS: usize = 65_536;

/// Random-access storage spanning an HDF5 Family file sequence (`offset / member_size`,
/// `offset % member_size`).
pub struct FamilyStorage {
    members: Vec<DynStorage>,
    member_size: u64,
    total_len: u64,
}

impl FamilyStorage {
    /// Open a family file set inside `base_dir` matching a C-style integer format
    /// pattern (for example `"dataset_%05d.h5"`), reading `member_size` from
    /// member `0`'s Superblock v0/v1 Driver Information Block.
    pub fn open(base_dir: impl AsRef<Path>, pattern: &str) -> Result<Self> {
        Self::open_with_security(base_dir.as_ref(), pattern, None)
    }

    fn open_with_security(
        base_dir: &Path,
        pattern: &str,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Self> {
        let first_name = format_family_member_name(pattern, 0)?;
        let first = open_required_confined_file_with_security(
            base_dir,
            &first_name,
            "family member",
            security,
        )?;
        let superblock = Superblock::parse_from_storage(first.as_ref())?;
        let aligned = OffsetStorage::new(Arc::clone(&first), superblock.base_address);
        let Some(drv) = superblock.parse_driver_info(&aligned)? else {
            return Err(Error::InvalidData(
                "family member 0 superblock has no driver info block".into(),
            ));
        };
        let DriverInfo::Family { member_size } = drv.info else {
            return Err(Error::InvalidData(
                "family member 0 driver info block is not NCSAfami".into(),
            ));
        };
        if member_size == 0 {
            return Err(Error::InvalidData(
                "family member size must be greater than zero".into(),
            ));
        }
        let max_members = security.map_or(DEFAULT_MAX_FAMILY_MEMBERS, |(limits, _)| {
            DEFAULT_MAX_FAMILY_MEMBERS.min(limits.max_external_file_opens)
        });
        Self::open_remaining(base_dir, pattern, first, member_size, max_members, security)
    }

    /// Open a family file set using an explicit member size instead of reading
    /// it from member `0`'s driver info block.
    pub fn open_with_member_size(
        base_dir: impl AsRef<Path>,
        pattern: &str,
        member_size: u64,
    ) -> Result<Self> {
        Self::open_with_limits(base_dir, pattern, member_size, DEFAULT_MAX_FAMILY_MEMBERS)
    }

    /// Open a family file set with explicit `member_size` and `max_members` bounds.
    pub fn open_with_limits(
        base_dir: impl AsRef<Path>,
        pattern: &str,
        member_size: u64,
        max_members: usize,
    ) -> Result<Self> {
        if member_size == 0 {
            return Err(Error::InvalidData(
                "family member size must be greater than zero".into(),
            ));
        }
        let base_dir = base_dir.as_ref();
        let first_name = format_family_member_name(pattern, 0)?;
        let first = open_required_confined_file_with_security(
            base_dir,
            &first_name,
            "family member",
            None,
        )?;
        Self::open_remaining(base_dir, pattern, first, member_size, max_members, None)
    }

    /// Open an [`Hdf5File`] over a family file pattern, propagating `options`.
    pub fn open_hdf5(
        base_dir: impl AsRef<Path>,
        pattern: &str,
        options: OpenOptions,
    ) -> Result<Hdf5File> {
        let state = Arc::new(SecurityState::new());
        let storage = Self::open_with_security(
            base_dir.as_ref(),
            pattern,
            Some((&options.security_limits, &state)),
        )?;
        open_vfd_hdf5_with_state(Arc::new(storage), options, state)
    }

    /// Open an [`Hdf5File`] from a combined path such as `"dir/data_%05d.h5"`.
    pub fn open_hdf5_path(path: impl AsRef<Path>, options: OpenOptions) -> Result<Hdf5File> {
        let (dir, pattern) = split_parent_and_name(path.as_ref(), "family")?;
        Self::open_hdf5(dir, pattern, options)
    }

    /// Construct a `FamilyStorage` from pre-opened backing storages.
    pub fn from_members(members: Vec<DynStorage>, member_size: u64) -> Result<Self> {
        if member_size == 0 {
            return Err(Error::InvalidData(
                "family member size must be greater than zero".into(),
            ));
        }
        let Some((last, prefix)) = members.split_last() else {
            return Err(Error::InvalidData(
                "family storage requires at least one member".into(),
            ));
        };
        if last.len() > member_size {
            return Err(Error::InvalidData(format!(
                "family member length {} exceeds configured member size {member_size}",
                last.len()
            )));
        }
        for member in prefix {
            if member.len() > member_size {
                return Err(Error::InvalidData(format!(
                    "family member length {} exceeds configured member size {member_size}",
                    member.len()
                )));
            }
        }
        let prefix_bytes = usize_to_u64(prefix.len())
            .checked_mul(member_size)
            .ok_or_else(|| Error::InvalidData("family total length overflows u64".into()))?;
        let total_len = prefix_bytes
            .checked_add(last.len())
            .ok_or_else(|| Error::InvalidData("family total length overflows u64".into()))?;
        Ok(Self {
            members,
            member_size,
            total_len,
        })
    }

    fn open_remaining(
        base_dir: &Path,
        pattern: &str,
        first: DynStorage,
        member_size: u64,
        max_members: usize,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Self> {
        if member_size == 0 {
            return Err(Error::InvalidData(
                "family member size must be greater than zero".into(),
            ));
        }
        if max_members == 0 {
            return Err(Error::ResourceLimit(
                "family member limit must be greater than zero".into(),
            ));
        }
        let mut members = vec![first];
        let mut index = 1usize;
        while let Some(next) = {
            let name = format_family_member_name(pattern, index)?;
            open_confined_file_with_security(base_dir, &name, "family member", security)?
        } {
            if members.len() >= max_members {
                return Err(Error::ResourceLimit(format!(
                    "family member count exceeds limit {max_members}"
                )));
            }
            members.push(next);
            index = index
                .checked_add(1)
                .ok_or_else(|| Error::InvalidData("family member index overflowed".into()))?;
        }
        Self::from_members(members, member_size)
    }

    /// Configured uniform byte size of each family member slot.
    pub fn member_size(&self) -> u64 {
        self.member_size
    }

    /// Number of discovered member files in sequence order.
    pub fn member_count(&self) -> usize {
        self.members.len()
    }
}

impl Storage for FamilyStorage {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        read_range_via_into(self, offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        check_virtual_range(self.total_len, offset, dst.len())?;
        let mut cur = offset;
        let mut written = 0usize;
        let total = dst.len();
        while written < total {
            let member_idx_u64 = cur
                .checked_div(self.member_size)
                .ok_or_else(|| Error::InvalidData("family member size is zero".into()))?;
            let member_off = cur
                .checked_rem(self.member_size)
                .ok_or_else(|| Error::InvalidData("family member size is zero".into()))?;
            let member_idx =
                usize::try_from(member_idx_u64).map_err(|_| Error::OffsetOutOfBounds(cur))?;
            let member = self
                .members
                .get(member_idx)
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            let slot_rem = self.member_size.saturating_sub(member_off);
            let remaining = total.saturating_sub(written);
            let take = usize::try_from(slot_rem)
                .unwrap_or(remaining)
                .min(remaining);
            let end = written
                .checked_add(take)
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            let slice = dst
                .get_mut(written..end)
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            read_or_zero_fill(member.as_ref(), member_off, slice)?;
            cur = cur
                .checked_add(usize_to_u64(take))
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            written = end;
        }
        Ok(())
    }
}

/// Safely format an HDF5 family member template containing exactly one integer
/// conversion specifier (`%[0][width](d|i|u)`). Literal `%%` escapes are unescaped.
pub(crate) fn format_family_member_name(pattern: &str, index: usize) -> Result<String> {
    let bytes = pattern.as_bytes();
    let mut out = String::with_capacity(pattern.len().saturating_add(16));
    let mut pos = 0usize;
    let mut seen_spec = false;

    while let Some(&byte) = bytes.get(pos) {
        if byte != b'%' {
            let ch = pattern
                .get(pos..)
                .and_then(|s| s.chars().next())
                .ok_or_else(|| Error::InvalidData("invalid UTF-8 in family pattern".into()))?;
            out.push(ch);
            pos = pos.saturating_add(ch.len_utf8());
            continue;
        }
        pos = pos.saturating_add(1);
        let Some(&next) = bytes.get(pos) else {
            return Err(Error::InvalidData(
                "dangling '%' in family filename pattern".into(),
            ));
        };
        if next == b'%' {
            out.push('%');
            pos = pos.saturating_add(1);
            continue;
        }
        if seen_spec {
            return Err(Error::InvalidData(
                "family filename pattern must contain exactly one integer specifier".into(),
            ));
        }
        let mut zero_pad = false;
        if next == b'0' {
            zero_pad = true;
            pos = pos.saturating_add(1);
        }
        let width_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos = pos.saturating_add(1);
        }
        let width = if pos > width_start {
            let digits = pattern
                .get(width_start..pos)
                .ok_or_else(|| Error::InvalidData("invalid width in family pattern".into()))?;
            let parsed = digits
                .parse::<usize>()
                .map_err(|_| Error::InvalidData("invalid width in family pattern".into()))?;
            if parsed > 64 {
                return Err(Error::InvalidData(
                    "family filename format width exceeds 64 digits".into(),
                ));
            }
            parsed
        } else {
            0
        };
        let Some(&spec) = bytes.get(pos) else {
            return Err(Error::InvalidData(
                "unterminated format specifier in family filename pattern".into(),
            ));
        };
        if !matches!(spec, b'd' | b'i' | b'u') {
            return Err(Error::InvalidData(format!(
                "unsupported format specifier '%{}' in family filename pattern",
                char::from(spec)
            )));
        }
        pos = pos.saturating_add(1);
        if zero_pad && width > 0 {
            out.push_str(&format!("{index:0width$}"));
        } else if width > 0 {
            out.push_str(&format!("{index:>width$}"));
        } else {
            out.push_str(&index.to_string());
        }
        seen_spec = true;
    }

    if !seen_spec {
        return Err(Error::InvalidData(
            "family filename pattern must contain an integer specifier such as '%05d'".into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::BytesStorage;

    #[test]
    fn zero_member_size_is_rejected_in_open_remaining() {
        let first: DynStorage = Arc::new(BytesStorage::new(vec![0u8; 8]));
        let err = FamilyStorage::open_remaining(Path::new("."), "data_%02d.h5", first, 0, 4, None);
        assert!(matches!(err, Err(Error::InvalidData(_))));
    }

    #[test]
    fn exact_limit_family_does_not_fail_probing_terminating_member() {
        let dir = tempfile::tempdir().unwrap();
        for idx in 0..3 {
            std::fs::write(dir.path().join(format!("fam_{idx:02}.h5")), [idx as u8; 8]).unwrap();
        }
        let limits = SecurityLimits::untrusted().with_max_external_file_opens(3);
        let state = SecurityState::new();
        let first = open_required_confined_file_with_security(
            dir.path(),
            "fam_00.h5",
            "family member",
            Some((&limits, &state)),
        )
        .unwrap();
        let storage = FamilyStorage::open_remaining(
            dir.path(),
            "fam_%02d.h5",
            first,
            8,
            3,
            Some((&limits, &state)),
        )
        .unwrap();
        assert_eq!(storage.member_count(), 3);

        let tight = SecurityLimits::untrusted().with_max_external_file_opens(2);
        let tight_state = SecurityState::new();
        let first_tight = open_required_confined_file_with_security(
            dir.path(),
            "fam_00.h5",
            "family member",
            Some((&tight, &tight_state)),
        )
        .unwrap();
        let err = FamilyStorage::open_remaining(
            dir.path(),
            "fam_%02d.h5",
            first_tight,
            8,
            3,
            Some((&tight, &tight_state)),
        );
        assert!(matches!(err, Err(Error::ResourceLimit(_))));
    }
}
