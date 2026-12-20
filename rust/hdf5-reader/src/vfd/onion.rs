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
//! HDF5 1.14 Onion VFD (`H5FDonion`) read-only storage and revision metadata
//! inspection/diff APIs.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};

use crate::checksum::fletcher32;
use crate::error::{Error, Result};
use crate::io::{u64_to_usize, usize_to_u64, Cursor};
use crate::storage::{DynStorage, Storage, StorageBuffer};
use crate::vfd::{
    check_virtual_range, open_required_confined_file_with_security, open_vfd_hdf5_with_state,
    read_or_zero_fill, read_range_via_into, split_parent_and_name,
};
use crate::{Hdf5File, OpenOptions};

/// Default ceiling on Onion history summary and revision record allocations (64 MiB).
pub const DEFAULT_MAX_ONION_METADATA_BYTES: usize = 64 * 1024 * 1024;

const ONION_HEADER_SIG: &[u8; 4] = b"OHDH";
const ONION_HISTORY_SIG: &[u8; 4] = b"OWHS";
const ONION_RECORD_SIG: &[u8; 4] = b"ORRS";

const ONION_HEADER_SIZE: usize = 40;
const ONION_HISTORY_FIXED_SIZE: usize = 20;
const ONION_RECORD_PTR_SIZE: usize = 20;
const ONION_RECORD_FIXED_SIZE: usize = 68;
const ONION_INDEX_ENTRY_SIZE: usize = 20;

const ONION_VERSION_1: u8 = 1;

/// Selector for opening a specific revision in an Onion VFD history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnionRevision {
    /// Open an explicit revision identifier (`0` is the canonical origin file).
    Number(u64),
    /// Open the latest committed revision recorded in the history summary.
    Latest,
}

/// Read-only metadata summary for a single revision in an `.onion` history file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnionRevisionInfo {
    /// Revision number (`0` for the canonical baseline file).
    pub revision_num: u64,
    /// Parent revision number in the history chain.
    pub parent_revision_num: u64,
    /// Creation timestamp string (up to 16 ASCII/UTF-8 bytes, NULs trimmed).
    pub time_of_creation: String,
    /// Logical HDF5 file size (EOF) at this revision.
    pub logical_eof: u64,
    /// Number of amended page mappings stored in the revision's archival index.
    pub page_count: usize,
    /// Optional revision comment string.
    pub comment: String,
}

/// Difference between two revisions' logical EOF and archival page maps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnionRevisionDiff {
    /// Source revision number.
    pub from_revision: u64,
    /// Target revision number.
    pub to_revision: u64,
    /// Signed byte delta (`to.logical_eof - from.logical_eof`).
    pub eof_delta: i128,
    /// Logical page indices present in `to` but absent in `from`.
    pub added_pages: Vec<u64>,
    /// Logical page indices present in both revisions with distinct physical addresses.
    pub modified_pages: Vec<u64>,
    /// Logical page indices present in `from` but absent in `to`.
    pub removed_pages: Vec<u64>,
}

#[derive(Debug, Clone, Copy)]
struct OnionHeader {
    flags: u32,
    page_size: u32,
    origin_eof: u64,
    history_addr: u64,
    history_size: u64,
}

#[derive(Debug, Clone, Copy)]
struct RecordLocation {
    phys_addr: u64,
    record_size: u64,
}

#[derive(Debug, Clone, Copy)]
struct ArchivalEntry {
    logical_page: u64,
    phys_addr: u64,
}

#[derive(Debug, Clone)]
struct ParsedRevisionRecord {
    info: OnionRevisionInfo,
    entries: Vec<ArchivalEntry>,
}

/// Read-only storage backend presenting one revision of an HDF5 1.14 Onion VFD
/// container (`<file>.h5` + `<file>.h5.onion`).
pub struct OnionStorage {
    origin: DynStorage,
    onion: DynStorage,
    header: OnionHeader,
    record_locs: Vec<RecordLocation>,
    max_metadata_bytes: usize,
    /// `None` represents the unmodified canonical origin (`OnionRevision::Number(0)`).
    selected: Option<ParsedRevisionRecord>,
    origin_info: OnionRevisionInfo,
}

impl OnionStorage {
    /// Open `hdf5_path` together with its companion `<hdf5_path>.onion` file
    /// at the requested `revision`.
    pub fn open(hdf5_path: impl AsRef<Path>, revision: OnionRevision) -> Result<Self> {
        Self::open_with_security(
            hdf5_path.as_ref(),
            revision,
            DEFAULT_MAX_ONION_METADATA_BYTES,
            None,
        )
    }

    fn open_with_security(
        hdf5_path: &Path,
        revision: OnionRevision,
        max_metadata_bytes: usize,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Self> {
        let (dir, name) = split_parent_and_name(hdf5_path, "onion origin")?;
        let onion_name = format!("{name}.onion");
        let origin =
            open_required_confined_file_with_security(dir, name, "onion origin", security)?;
        let onion =
            open_required_confined_file_with_security(dir, &onion_name, "onion history", security)?;
        Self::from_storages_with_limit(origin, onion, revision, max_metadata_bytes)
    }

    /// Open explicit origin and `.onion` companion paths (each confined to its
    /// own parent directory).
    pub fn open_with_paths(
        origin_path: impl AsRef<Path>,
        onion_path: impl AsRef<Path>,
        revision: OnionRevision,
    ) -> Result<Self> {
        let (origin_dir, origin_name) =
            split_parent_and_name(origin_path.as_ref(), "onion origin")?;
        let (onion_dir, onion_name) = split_parent_and_name(onion_path.as_ref(), "onion history")?;
        let origin = open_required_confined_file_with_security(
            origin_dir,
            origin_name,
            "onion origin",
            None,
        )?;
        let onion = open_required_confined_file_with_security(
            onion_dir,
            onion_name,
            "onion history",
            None,
        )?;
        Self::from_storages(origin, onion, revision)
    }

    /// Open an Onion view from pre-opened origin and history storages using
    /// [`DEFAULT_MAX_ONION_METADATA_BYTES`].
    pub fn from_storages(
        origin: DynStorage,
        onion: DynStorage,
        revision: OnionRevision,
    ) -> Result<Self> {
        Self::from_storages_with_limit(origin, onion, revision, DEFAULT_MAX_ONION_METADATA_BYTES)
    }

    /// Open an Onion view with an explicit metadata allocation cap.
    pub fn from_storages_with_limit(
        origin: DynStorage,
        onion: DynStorage,
        revision: OnionRevision,
        max_metadata_bytes: usize,
    ) -> Result<Self> {
        let header = parse_onion_header(onion.as_ref())?;
        let record_locs = parse_history_summary(onion.as_ref(), &header, max_metadata_bytes)?;
        let selected = load_selected_revision(
            onion.as_ref(),
            &header,
            &record_locs,
            revision,
            max_metadata_bytes,
        )?;
        let origin_info = OnionRevisionInfo {
            revision_num: 0,
            parent_revision_num: 0,
            time_of_creation: String::new(),
            logical_eof: header.origin_eof,
            page_count: 0,
            comment: String::new(),
        };
        Ok(Self {
            origin,
            onion,
            header,
            record_locs,
            max_metadata_bytes,
            selected,
            origin_info,
        })
    }

    /// Open an [`Hdf5File`] at `revision`, propagating `options`.
    pub fn open_hdf5(
        hdf5_path: impl AsRef<Path>,
        revision: OnionRevision,
        options: OpenOptions,
    ) -> Result<Hdf5File> {
        let state = Arc::new(SecurityState::new());
        let max_metadata_bytes = DEFAULT_MAX_ONION_METADATA_BYTES
            .min(options.max_read_bytes)
            .min(options.security_limits.max_total_alloc_bytes);
        let storage = Self::open_with_security(
            hdf5_path.as_ref(),
            revision,
            max_metadata_bytes,
            Some((&options.security_limits, &state)),
        )?;
        open_vfd_hdf5_with_state(Arc::new(storage), options, state)
    }

    /// Return the currently selected revision's metadata.
    pub fn selected_revision(&self) -> &OnionRevisionInfo {
        self.selected
            .as_ref()
            .map_or(&self.origin_info, |rec| &rec.info)
    }

    /// Onion header flags bitfield (`0x1` = write lock, `0x2` = page alignment).
    pub fn header_flags(&self) -> u32 {
        self.header.flags
    }

    /// Onion page size in bytes (always a positive power of two).
    pub fn page_size(&self) -> u32 {
        self.header.page_size
    }

    /// Original canonical file EOF recorded in the Onion header.
    pub fn origin_eof(&self) -> u64 {
        self.header.origin_eof
    }

    /// List metadata for every revision recorded in the `.onion` history file.
    pub fn list_revisions(&self) -> Result<Vec<OnionRevisionInfo>> {
        let mut out = Vec::with_capacity(self.record_locs.len());
        for loc in &self.record_locs {
            let record = parse_revision_record(
                self.onion.as_ref(),
                &self.header,
                *loc,
                self.max_metadata_bytes,
            )?;
            out.push(record.info);
        }
        Ok(out)
    }

    /// Compute the metadata and page-map difference between two user-facing
    /// revisions (`0` = canonical origin, `1..=count` = committed revisions).
    pub fn diff_revisions(&self, from: u64, to: u64) -> Result<OnionRevisionDiff> {
        let from_rec = self.load_record_by_num(from)?;
        let to_rec = self.load_record_by_num(to)?;
        let from_entries = from_rec.as_ref().map_or(&[][..], |r| r.entries.as_slice());
        let to_entries = to_rec.as_ref().map_or(&[][..], |r| r.entries.as_slice());
        let from_eof = from_rec
            .as_ref()
            .map_or(self.header.origin_eof, |r| r.info.logical_eof);
        let to_eof = to_rec
            .as_ref()
            .map_or(self.header.origin_eof, |r| r.info.logical_eof);

        let from_map: BTreeMap<u64, u64> = from_entries
            .iter()
            .map(|e| (e.logical_page, e.phys_addr))
            .collect();
        let to_map: BTreeMap<u64, u64> = to_entries
            .iter()
            .map(|e| (e.logical_page, e.phys_addr))
            .collect();

        let mut added_pages = Vec::new();
        let mut modified_pages = Vec::new();
        let mut removed_pages = Vec::new();

        for (&page, &to_addr) in &to_map {
            match from_map.get(&page) {
                None => added_pages.push(page),
                Some(&from_addr) if from_addr != to_addr => modified_pages.push(page),
                Some(_) => {}
            }
        }
        for &page in from_map.keys() {
            if !to_map.contains_key(&page) {
                removed_pages.push(page);
            }
        }

        let eof_delta = i128::from(to_eof)
            .checked_sub(i128::from(from_eof))
            .unwrap_or(0);
        Ok(OnionRevisionDiff {
            from_revision: from,
            to_revision: to,
            eof_delta,
            added_pages,
            modified_pages,
            removed_pages,
        })
    }

    fn load_record_by_num(&self, revision_num: u64) -> Result<Option<ParsedRevisionRecord>> {
        load_selected_revision(
            self.onion.as_ref(),
            &self.header,
            &self.record_locs,
            OnionRevision::Number(revision_num),
            self.max_metadata_bytes,
        )
    }

    fn find_amended_page(&self, logical_page: u64) -> Option<u64> {
        let rec = self.selected.as_ref()?;
        rec.entries
            .binary_search_by_key(&logical_page, |e| e.logical_page)
            .ok()
            .and_then(|idx| rec.entries.get(idx))
            .map(|entry| entry.phys_addr)
    }
}

impl Storage for OnionStorage {
    fn len(&self) -> u64 {
        self.selected
            .as_ref()
            .map_or(self.header.origin_eof, |rec| rec.info.logical_eof)
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        read_range_via_into(self, offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        check_virtual_range(self.len(), offset, dst.len())?;
        let page_size = u64::from(self.header.page_size);
        let page_mask = page_size.saturating_sub(1);
        let page_shift = self.header.page_size.trailing_zeros();

        let mut cur = offset;
        let mut written = 0usize;
        let total = dst.len();
        while written < total {
            let logical_page = cur >> page_shift;
            let page_gap_head = cur & page_mask;
            let page_rem = page_size.saturating_sub(page_gap_head);
            let remaining = total.saturating_sub(written);
            let take = usize::try_from(page_rem)
                .unwrap_or(remaining)
                .min(remaining);
            let end = written
                .checked_add(take)
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            let slice = dst
                .get_mut(written..end)
                .ok_or(Error::OffsetOutOfBounds(cur))?;

            if let Some(phys_base) = self.find_amended_page(logical_page) {
                let phys_offset = phys_base
                    .checked_add(page_gap_head)
                    .ok_or(Error::OffsetOutOfBounds(cur))?;
                self.onion.read_range_into(phys_offset, slice)?;
            } else if cur >= self.header.origin_eof {
                slice.fill(0);
            } else {
                let overlap = self.header.origin_eof.saturating_sub(cur);
                let origin_take = usize::try_from(overlap).unwrap_or(take).min(take);
                if let Some(head) = slice.get_mut(..origin_take) {
                    read_or_zero_fill(self.origin.as_ref(), cur, head)?;
                }
                if let Some(tail) = slice.get_mut(origin_take..) {
                    tail.fill(0);
                }
            }

            cur = cur
                .checked_add(usize_to_u64(take))
                .ok_or(Error::OffsetOutOfBounds(cur))?;
            written = end;
        }
        Ok(())
    }
}

fn verify_entry_fletcher(
    bytes: &[u8],
    entry_start: usize,
    expected: u32,
    context: &str,
) -> Result<()> {
    let entry_end = entry_start
        .checked_add(16)
        .ok_or_else(|| Error::InvalidData(format!("{context} offset overflow")))?;
    let entry_bytes = bytes
        .get(entry_start..entry_end)
        .ok_or_else(|| Error::InvalidData(format!("{context} truncated")))?;
    let actual = fletcher32(entry_bytes);
    if actual != expected {
        return Err(Error::ChecksumMismatch { expected, actual });
    }
    Ok(())
}

fn verify_onion_fletcher(buf: &[u8], stored: u32, context: &str) -> Result<()> {
    let body_len = buf
        .len()
        .checked_sub(4)
        .ok_or_else(|| Error::InvalidData(format!("{context} too short for checksum")))?;
    let body = buf
        .get(..body_len)
        .ok_or_else(|| Error::InvalidData(format!("{context} truncated")))?;
    let computed = fletcher32(body);
    if computed != stored {
        return Err(Error::ChecksumMismatch {
            expected: stored,
            actual: computed,
        });
    }
    Ok(())
}

fn parse_onion_header(onion: &dyn Storage) -> Result<OnionHeader> {
    let buf = onion.read_range(0, ONION_HEADER_SIZE)?;
    let bytes = buf.as_ref();
    let mut cursor = Cursor::new(bytes);
    let sig = cursor.read_bytes(4)?;
    if sig != ONION_HEADER_SIG {
        return Err(Error::InvalidData("invalid Onion header signature".into()));
    }
    let version = cursor.read_u8()?;
    let flag_bytes = cursor.read_bytes(3)?;
    let flags = u32::from_le_bytes([
        flag_bytes.first().copied().unwrap_or(0),
        flag_bytes.get(1).copied().unwrap_or(0),
        flag_bytes.get(2).copied().unwrap_or(0),
        0,
    ]);
    let page_size = cursor.read_u32_le()?;
    let origin_eof = cursor.read_u64_le()?;
    let history_addr = cursor.read_u64_le()?;
    let history_size = cursor.read_u64_le()?;
    let stored_checksum = cursor.read_u32_le()?;
    verify_onion_fletcher(bytes, stored_checksum, "onion header")?;
    if version != ONION_VERSION_1 {
        return Err(Error::InvalidData(format!(
            "unsupported Onion header version {version}"
        )));
    }
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(Error::InvalidData(format!(
            "invalid Onion page size {page_size}: must be a positive power of two"
        )));
    }

    Ok(OnionHeader {
        flags,
        page_size,
        origin_eof,
        history_addr,
        history_size,
    })
}

fn parse_history_summary(
    onion: &dyn Storage,
    header: &OnionHeader,
    max_metadata_bytes: usize,
) -> Result<Vec<RecordLocation>> {
    let size = u64_to_usize(header.history_size)?;
    if size < ONION_HISTORY_FIXED_SIZE {
        return Err(Error::InvalidData(format!(
            "onion history summary size {size} is smaller than {ONION_HISTORY_FIXED_SIZE}"
        )));
    }
    if size > max_metadata_bytes {
        return Err(Error::ResourceLimit(format!(
            "onion history summary size {size} exceeds limit {max_metadata_bytes}"
        )));
    }
    let buf = onion.read_range(header.history_addr, size)?;
    let bytes = buf.as_ref();
    let mut cursor = Cursor::new(bytes);
    let sig = cursor.read_bytes(4)?;
    if sig != ONION_HISTORY_SIG {
        return Err(Error::InvalidData(
            "invalid Onion history summary signature".into(),
        ));
    }
    let version = cursor.read_u8()?;
    if version != ONION_VERSION_1 {
        return Err(Error::InvalidData(format!(
            "unsupported Onion history summary version {version}"
        )));
    }
    let _reserved = cursor.read_bytes(3)?;
    let n_revisions_u64 = cursor.read_u64_le()?;
    let expected_size = n_revisions_u64
        .checked_mul(usize_to_u64(ONION_RECORD_PTR_SIZE))
        .and_then(|n| n.checked_add(usize_to_u64(ONION_HISTORY_FIXED_SIZE)))
        .ok_or_else(|| Error::InvalidData("onion history size overflows".into()))?;
    if expected_size != header.history_size {
        return Err(Error::InvalidData(format!(
            "onion history size mismatch: header says {}, revision count implies {expected_size}",
            header.history_size
        )));
    }
    let n_revisions = u64_to_usize(n_revisions_u64)?;
    let mut locs = Vec::with_capacity(n_revisions);
    for _ in 0..n_revisions {
        let entry_start = u64_to_usize(cursor.position())?;
        let phys_addr = cursor.read_u64_le()?;
        let record_size = cursor.read_u64_le()?;
        let entry_checksum = cursor.read_u32_le()?;
        // `H5FDonion.c` checksums the 16-byte `(phys_addr, record_size)` pointer entry.
        verify_entry_fletcher(bytes, entry_start, entry_checksum, "onion record pointer")?;
        locs.push(RecordLocation {
            phys_addr,
            record_size,
        });
    }
    let stored_checksum = cursor.read_u32_le()?;
    verify_onion_fletcher(bytes, stored_checksum, "onion history summary")?;
    Ok(locs)
}

fn parse_revision_record(
    onion: &dyn Storage,
    header: &OnionHeader,
    loc: RecordLocation,
    max_metadata_bytes: usize,
) -> Result<ParsedRevisionRecord> {
    let size = u64_to_usize(loc.record_size)?;
    if size < ONION_RECORD_FIXED_SIZE {
        return Err(Error::InvalidData(format!(
            "onion revision record size {size} is smaller than {ONION_RECORD_FIXED_SIZE}"
        )));
    }
    if size > max_metadata_bytes {
        return Err(Error::ResourceLimit(format!(
            "onion revision record size {size} exceeds limit {max_metadata_bytes}"
        )));
    }
    let buf = onion.read_range(loc.phys_addr, size)?;
    let bytes = buf.as_ref();
    let mut cursor = Cursor::new(bytes);
    let sig = cursor.read_bytes(4)?;
    if sig != ONION_RECORD_SIG {
        return Err(Error::InvalidData(
            "invalid Onion revision record signature".into(),
        ));
    }
    let version = cursor.read_u8()?;
    if version != ONION_VERSION_1 {
        return Err(Error::InvalidData(format!(
            "unsupported Onion revision record version {version}"
        )));
    }
    let _reserved = cursor.read_bytes(3)?;
    let revision_num = cursor.read_u64_le()?;
    let parent_revision_num = cursor.read_u64_le()?;
    let time_of_creation = cursor.read_fixed_string(16)?;
    let logical_eof = cursor.read_u64_le()?;
    let page_size = cursor.read_u32_le()?;
    if page_size == 0 || !page_size.is_power_of_two() || page_size != header.page_size {
        return Err(Error::InvalidData(format!(
            "onion revision {revision_num} page size {page_size} does not match header page size {}",
            header.page_size
        )));
    }
    let n_entries_u64 = cursor.read_u64_le()?;
    let comment_size_u32 = cursor.read_u32_le()?;
    let expected_size = n_entries_u64
        .checked_mul(usize_to_u64(ONION_INDEX_ENTRY_SIZE))
        .and_then(|n| n.checked_add(u64::from(comment_size_u32)))
        .and_then(|n| n.checked_add(usize_to_u64(ONION_RECORD_FIXED_SIZE)))
        .ok_or_else(|| Error::InvalidData("onion revision record size overflows".into()))?;
    if expected_size != loc.record_size {
        return Err(Error::InvalidData(format!(
            "onion revision record size mismatch: expected {expected_size}, got {}",
            loc.record_size
        )));
    }

    let n_entries = u64_to_usize(n_entries_u64)?;
    let page_mask = u64::from(page_size).saturating_sub(1);
    let page_shift = page_size.trailing_zeros();
    let mut entries = Vec::with_capacity(n_entries);
    let mut prev_page: Option<u64> = None;
    for _ in 0..n_entries {
        let entry_start = u64_to_usize(cursor.position())?;
        let logical_addr = cursor.read_u64_le()?;
        let phys_addr = cursor.read_u64_le()?;
        let entry_checksum = cursor.read_u32_le()?;
        verify_entry_fletcher(bytes, entry_start, entry_checksum, "onion index entry")?;
        if (logical_addr & page_mask) != 0 {
            return Err(Error::InvalidData(format!(
                "onion index logical address {logical_addr:#x} is not aligned to page size {page_size}"
            )));
        }
        let logical_page = logical_addr >> page_shift;
        if let Some(prev) = prev_page {
            if logical_page <= prev {
                return Err(Error::InvalidData(
                    "onion archival index entries are not strictly sorted by logical page".into(),
                ));
            }
        }
        prev_page = Some(logical_page);
        entries.push(ArchivalEntry {
            logical_page,
            phys_addr,
        });
    }

    let comment = cursor.read_fixed_string(u64_to_usize(u64::from(comment_size_u32))?)?;
    let stored_checksum = cursor.read_u32_le()?;
    verify_onion_fletcher(bytes, stored_checksum, "onion revision record")?;

    // Expose user-facing revision IDs matching `H5Pset_fapl_onion` (0 = origin,
    // 1..=n_revisions = stored ORRS record `revision_num + 1`).
    let user_rev = revision_num
        .checked_add(1)
        .ok_or_else(|| Error::InvalidData("onion revision number overflows u64".into()))?;
    let user_parent = if revision_num == 0 {
        0
    } else {
        parent_revision_num.saturating_add(1)
    };
    Ok(ParsedRevisionRecord {
        info: OnionRevisionInfo {
            revision_num: user_rev,
            parent_revision_num: user_parent,
            time_of_creation,
            logical_eof,
            page_count: entries.len(),
            comment,
        },
        entries,
    })
}

fn load_selected_revision(
    onion: &dyn Storage,
    header: &OnionHeader,
    locs: &[RecordLocation],
    revision: OnionRevision,
    max_metadata_bytes: usize,
) -> Result<Option<ParsedRevisionRecord>> {
    let target = match revision {
        OnionRevision::Number(0) => return Ok(None),
        OnionRevision::Latest => match locs.last().copied() {
            None => return Ok(None),
            Some(last) => {
                return parse_revision_record(onion, header, last, max_metadata_bytes).map(Some);
            }
        },
        OnionRevision::Number(num) => num,
    };

    if locs.is_empty() {
        return Err(Error::InvalidData(format!(
            "onion revision {target} not found in empty history"
        )));
    }

    // Binary search ordered revision records matching `H5FD__onion_ingest_revision_record`.
    let mut low = 0usize;
    let mut high = locs.len().saturating_sub(1);
    while low <= high {
        let mid = low.saturating_add(high.saturating_sub(low) >> 1);
        let loc = locs
            .get(mid)
            .copied()
            .ok_or_else(|| Error::InvalidData("onion revision search out of bounds".into()))?;
        let record = parse_revision_record(onion, header, loc, max_metadata_bytes)?;
        if record.info.revision_num == target {
            return Ok(Some(record));
        }
        if record.info.revision_num < target {
            low = match mid.checked_add(1) {
                Some(next) if next <= high => next,
                _ => break,
            };
        } else {
            high = match mid.checked_sub(1) {
                Some(prev) if prev >= low => prev,
                _ => break,
            };
        }
    }

    Err(Error::InvalidData(format!(
        "onion revision {target} does not exist in history"
    )))
}
