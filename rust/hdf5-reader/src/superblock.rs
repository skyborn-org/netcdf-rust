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
use crate::checksum::jenkins_lookup3;
use crate::error::{Error, Result};
use crate::io::{u64_to_usize, Cursor};
use crate::storage::Storage;
use crate::symbol_table::SymbolTableEntry;

/// HDF5 magic bytes: `\x89HDF\r\n\x1a\n`
pub const HDF5_MAGIC: [u8; 8] = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];

/// Maximum Driver Information Block payload size accepted by default (1 MiB).
pub const DEFAULT_MAX_DRIVER_INFO_BYTES: usize = 1024 * 1024;

/// Eight-byte ASCII driver identifier for the HDF5 Family VFD.
pub const DRIVER_NAME_FAMILY: &[u8; 8] = b"NCSAfami";
/// Eight-byte ASCII driver identifier for the HDF5 Multi/Split VFD.
pub const DRIVER_NAME_MULTI: &[u8; 8] = b"NCSAmult";

const DRIVER_INFO_PREFIX_LEN: usize = 16;
const DRIVER_INFO_VERSION_0: u8 = 0;
const MULTI_MEM_TYPE_COUNT: usize = 6;

/// HDF5 file memory allocation classes (`H5F_mem_t`, values 1..=6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemoryType {
    /// Superblock and driver info metadata (`H5FD_MEM_SUPER`).
    Super = 1,
    /// B-tree nodes (`H5FD_MEM_BTREE`).
    BTree = 2,
    /// Raw dataset payload (`H5FD_MEM_DRAW`).
    Draw = 3,
    /// Global heap collections (`H5FD_MEM_GHEAP`).
    GHeap = 4,
    /// Local heap blocks (`H5FD_MEM_LHEAP`).
    LHeap = 5,
    /// Object headers (`H5FD_MEM_OHDR`).
    OHdr = 6,
}

impl MemoryType {
    /// All six HDF5 memory classes in specification order.
    pub const ALL: [MemoryType; MULTI_MEM_TYPE_COUNT] = [
        MemoryType::Super,
        MemoryType::BTree,
        MemoryType::Draw,
        MemoryType::GHeap,
        MemoryType::LHeap,
        MemoryType::OHdr,
    ];

    fn from_raw(value: u8, fallback: MemoryType) -> Result<Self> {
        match value {
            0 => Ok(fallback),
            1 => Ok(MemoryType::Super),
            2 => Ok(MemoryType::BTree),
            3 => Ok(MemoryType::Draw),
            4 => Ok(MemoryType::GHeap),
            5 => Ok(MemoryType::LHeap),
            6 => Ok(MemoryType::OHdr),
            other => Err(Error::InvalidData(format!(
                "invalid HDF5 multi-file memory type mapping {other}"
            ))),
        }
    }

    pub(crate) const fn index(self) -> usize {
        match self {
            MemoryType::Super => 0,
            MemoryType::BTree => 1,
            MemoryType::Draw => 2,
            MemoryType::GHeap => 3,
            MemoryType::LHeap => 4,
            MemoryType::OHdr => 5,
        }
    }
}

/// One unique backing file entry from a `NCSAmult` driver info block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiFileMember {
    /// Effective HDF5 memory class owning this backing file.
    pub memory_type: MemoryType,
    /// Starting virtual address mapped to byte 0 of this backing file.
    pub start_address: u64,
    /// End-of-allocated address recorded for this backing file.
    pub eoa: u64,
    /// NUL-terminated template string from the driver info block (e.g. `"%s-m.h5"`).
    pub name_template: String,
}

/// Parsed payload of an HDF5 Superblock v0/v1 Driver Information Block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverInfo {
    /// `H5FD_FAMILY` (`NCSAfami`): uniform member file size in bytes.
    Family { member_size: u64 },
    /// `H5FD_MULTI` / `H5FD_SPLIT` (`NCSAmult`): memory-class routing table and members.
    Multi {
        /// Effective target memory class for each of the 6 `MemoryType` classes.
        member_map: [MemoryType; MULTI_MEM_TYPE_COUNT],
        /// Unique member definitions in specification order (`SUPER`..=`OHDR`).
        members: Vec<MultiFileMember>,
    },
}

impl DriverInfo {
    /// Returns `true` when this `NCSAmult` mapping represents a split file layout
    /// (raw data isolated in one member and all five metadata classes in another).
    pub fn is_split(&self) -> bool {
        let DriverInfo::Multi {
            member_map,
            members,
        } = self
        else {
            return false;
        };
        if members.len() != 2 {
            return false;
        }
        let [meta, btree, raw, gheap, lheap, ohdr] = *member_map;
        // `H5FD_split_populate_config` maps both `DRAW` and `GHEAP` to the raw
        // member; also accept layouts that keep `GHEAP` with metadata.
        meta != raw
            && btree == meta
            && lheap == meta
            && ohdr == meta
            && (gheap == raw || gheap == meta)
    }
}

/// Parsed Superblock v0/v1 Driver Information Block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverInfoBlock {
    /// Block format version (specification defines version `0`).
    pub version: u8,
    /// Raw 8-byte ASCII driver identifier (not NUL-terminated).
    pub driver_name: [u8; 8],
    /// Parsed driver-specific metadata.
    pub info: DriverInfo,
}

/// Parsed HDF5 superblock.
#[derive(Debug, Clone)]
pub struct Superblock {
    /// Superblock version (0, 1, 2, or 3).
    pub version: u8,
    /// Size of offsets (addresses) in bytes: 2, 4, or 8.
    pub offset_size: u8,
    /// Size of lengths in bytes: 2, 4, or 8.
    pub length_size: u8,
    /// Group leaf node K (v0/v1 only).
    pub group_leaf_node_k: u16,
    /// Group internal node K (v0/v1 only).
    pub group_internal_node_k: u16,
    /// Indexed storage internal node K (v1 only).
    pub indexed_storage_k: u16,
    /// File consistency flags.
    pub consistency_flags: u32,
    /// Byte position in the file that every other address is relative to: where the superblock
    /// was found, as in libhdf5, whatever the file recorded. Non-zero behind a user block.
    pub base_address: u64,
    /// Address of the file free-space info (undefined = not present).
    pub free_space_address: u64,
    /// End-of-file address.
    pub eof_address: u64,
    /// Driver information block address (v0/v1 only).
    pub driver_info_address: u64,
    /// Root group symbol table entry (v0/v1).
    pub root_symbol_table_entry: Option<SymbolTableEntry>,
    /// Root group object header address (v2/v3).
    pub root_object_header_address: Option<u64>,
    /// Superblock extension address (v2/v3).
    pub extension_address: Option<u64>,
}

impl Superblock {
    /// Parse the superblock from a cursor positioned at byte 0 (or where the magic starts).
    ///
    /// The cursor should be positioned at the start of the file. The method will
    /// search for the magic bytes at position 0, 512, 1024, 2048, etc.
    pub fn parse(cursor: &mut Cursor<'_>) -> Result<Self> {
        // Search for magic at positions 0, 512, 1024, 2048, ...
        let magic_offset = find_magic(cursor)?;
        cursor.set_position(
            magic_offset
                .checked_add(8)
                .ok_or(Error::OffsetOutOfBounds(magic_offset))?,
        );

        let version = cursor.read_u8()?;
        let superblock = match version {
            0 | 1 => Self::parse_v0_v1(cursor, version),
            2 | 3 => Self::parse_v2_v3(cursor, version, magic_offset),
            v => Err(Error::UnsupportedSuperblockVersion(v)),
        }?;
        Ok(Superblock {
            base_address: magic_offset,
            ..superblock
        })
    }

    /// Parse the superblock from random-access storage using a single probe
    /// read when the HDF5 signature sits at offset 0.
    pub fn parse_from_storage(storage: &dyn Storage) -> Result<Self> {
        Self::parse_from_storage_with_probe(storage).map(|(sb, _)| sb)
    }

    /// Parse the superblock and return the initial probe buffer when the
    /// signature is at offset 0 so callers can reuse it for extension parsing
    /// without issuing a second range request.
    pub(crate) fn parse_from_storage_with_probe(
        storage: &dyn Storage,
    ) -> Result<(Self, Option<Vec<u8>>)> {
        let probe_len = u64_to_usize(storage.len().min(256))?;
        let (magic_offset, header_bytes, return_probe) = if probe_len >= 8 {
            let probe = storage.read_range(0, probe_len)?;
            if probe.as_ref().get(..8) == Some(HDF5_MAGIC.as_slice()) {
                (0u64, probe.as_ref().to_vec(), true)
            } else {
                let magic_offset = find_magic_in_storage(storage)?;
                let remaining = storage.len().saturating_sub(magic_offset);
                let header_len = u64_to_usize(remaining.min(256))?;
                let header = storage.read_range(magic_offset, header_len)?;
                (magic_offset, header.as_ref().to_vec(), false)
            }
        } else {
            return Err(Error::InvalidMagic);
        };
        let mut cursor = Cursor::new(&header_bytes);
        cursor.set_position(8);

        let version = cursor.read_u8()?;
        let superblock = match version {
            0 | 1 => Self::parse_v0_v1(&mut cursor, version),
            2 | 3 => Self::parse_v2_v3(&mut cursor, version, 0),
            v => Err(Error::UnsupportedSuperblockVersion(v)),
        }?;
        let sb = Superblock {
            base_address: magic_offset,
            ..superblock
        };
        Ok((sb, return_probe.then_some(header_bytes)))
    }

    fn parse_v0_v1(cursor: &mut Cursor<'_>, version: u8) -> Result<Self> {
        let _free_space_version = cursor.read_u8()?;
        let _root_group_version = cursor.read_u8()?;
        let _reserved1 = cursor.read_u8()?;
        let _shared_header_version = cursor.read_u8()?;

        let offset_size = cursor.read_u8()?;
        let length_size = cursor.read_u8()?;
        let _reserved2 = cursor.read_u8()?;

        let group_leaf_node_k = cursor.read_u16_le()?;
        let group_internal_node_k = cursor.read_u16_le()?;
        let consistency_flags = cursor.read_u32_le()?;

        let indexed_storage_k = if version == 1 {
            let k = cursor.read_u16_le()?;
            let _reserved = cursor.read_u16_le()?;
            k
        } else {
            0
        };

        let base_address = cursor.read_offset(offset_size)?;
        let free_space_address = cursor.read_offset(offset_size)?;
        let eof_address = cursor.read_offset(offset_size)?;
        let driver_info_address = cursor.read_offset(offset_size)?;

        let root_entry = SymbolTableEntry::parse(cursor, offset_size, length_size)?;

        Ok(Superblock {
            version,
            offset_size,
            length_size,
            group_leaf_node_k,
            group_internal_node_k,
            indexed_storage_k,
            consistency_flags,
            base_address,
            free_space_address,
            eof_address,
            driver_info_address,
            root_symbol_table_entry: Some(root_entry),
            root_object_header_address: None,
            extension_address: None,
        })
    }

    fn parse_v2_v3(cursor: &mut Cursor<'_>, version: u8, magic_offset: u64) -> Result<Self> {
        let offset_size = cursor.read_u8()?;
        let length_size = cursor.read_u8()?;
        let consistency_flags = u32::from(cursor.read_u8()?);

        let base_address = cursor.read_offset(offset_size)?;
        let extension_address = cursor.read_offset(offset_size)?;
        let eof_address = cursor.read_offset(offset_size)?;
        let root_object_header_address = cursor.read_offset(offset_size)?;

        let stored_checksum = cursor.read_u32_le()?;

        // Verify checksum: covers everything from magic to just before the checksum
        let checksum_start = u64_to_usize(magic_offset)?;
        let checksum_end = u64_to_usize(cursor.position().saturating_sub(4))?;
        let covered = cursor
            .data()
            .get(checksum_start..checksum_end)
            .ok_or(Error::OffsetOutOfBounds(magic_offset))?;
        let computed = jenkins_lookup3(covered);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        let ext = if !Cursor::is_undefined_offset(extension_address, offset_size) {
            Some(extension_address)
        } else {
            None
        };

        Ok(Superblock {
            version,
            offset_size,
            length_size,
            group_leaf_node_k: 0,
            group_internal_node_k: 0,
            indexed_storage_k: 0,
            consistency_flags,
            base_address,
            free_space_address: u64::MAX,
            eof_address,
            driver_info_address: u64::MAX,
            root_symbol_table_entry: None,
            root_object_header_address: Some(root_object_header_address),
            extension_address: ext,
        })
    }

    /// Get the root group's object header address.
    pub fn root_object_header_address(&self) -> Result<u64> {
        if let Some(addr) = self.root_object_header_address {
            Ok(addr)
        } else if let Some(ref entry) = self.root_symbol_table_entry {
            Ok(entry.object_header_address)
        } else {
            Err(Error::InvalidData(
                "superblock has no root group reference".into(),
            ))
        }
    }

    /// For v0/v1 superblocks, get the B-tree address from the root symbol table entry's
    /// scratch-pad (used for root group navigation).
    pub fn root_btree_address(&self) -> Option<u64> {
        self.root_symbol_table_entry
            .as_ref()
            .and_then(|e| e.btree_address())
    }

    /// For v0/v1 superblocks, get the local heap address from the root symbol table entry's
    /// scratch-pad.
    pub fn root_local_heap_address(&self) -> Option<u64> {
        self.root_symbol_table_entry
            .as_ref()
            .and_then(|e| e.local_heap_address())
    }

    /// Structured view of superblock `consistency_flags` (HDF5 1.10+ SWMR & write status).
    pub fn consistency_status(&self) -> ConsistencyStatus {
        ConsistencyStatus::from_raw(self.version, self.consistency_flags)
    }

    /// Returns `true` if this v0/v1 superblock points to a Driver Information Block.
    pub fn has_driver_info(&self) -> bool {
        self.version <= 1
            && !Cursor::is_undefined_offset(self.driver_info_address, self.offset_size)
    }

    /// Parse the Superblock v0/v1 Driver Information Block from `OffsetStorage`-aligned storage.
    ///
    /// Returns `Ok(None)` when the superblock has no driver info address (all v2/v3 files
    /// and v0/v1 files whose `driver_info_address` is undefined). Unknown driver names
    /// return [`Error::UnsupportedEncoding`] naming the driver.
    pub fn parse_driver_info(&self, storage: &dyn Storage) -> Result<Option<DriverInfoBlock>> {
        self.parse_driver_info_with_limit(storage, DEFAULT_MAX_DRIVER_INFO_BYTES)
    }

    /// Parse the Driver Information Block with an explicit payload size ceiling.
    pub fn parse_driver_info_with_limit(
        &self,
        storage: &dyn Storage,
        max_payload_bytes: usize,
    ) -> Result<Option<DriverInfoBlock>> {
        if !self.has_driver_info() {
            return Ok(None);
        }
        let prefix = storage.read_range(self.driver_info_address, DRIVER_INFO_PREFIX_LEN)?;
        let mut cursor = Cursor::new(prefix.as_ref());
        let version = cursor.read_u8()?;
        if version != DRIVER_INFO_VERSION_0 {
            return Err(Error::InvalidData(format!(
                "unsupported HDF5 driver info block version {version}"
            )));
        }
        let _reserved = cursor.read_bytes(3)?;
        let payload_len = u64_to_usize(u64::from(cursor.read_u32_le()?))?;
        if payload_len > max_payload_bytes {
            return Err(Error::ResourceLimit(format!(
                "driver info block size {payload_len} exceeds limit {max_payload_bytes}"
            )));
        }
        let name_slice = cursor.read_bytes(8)?;
        let driver_name: [u8; 8] = name_slice
            .try_into()
            .map_err(|_| Error::InvalidData("truncated driver info name".into()))?;

        let payload_addr = self
            .driver_info_address
            .checked_add(u64::try_from(DRIVER_INFO_PREFIX_LEN).unwrap_or(16))
            .ok_or(Error::OffsetOutOfBounds(self.driver_info_address))?;

        let info = if &driver_name == DRIVER_NAME_FAMILY {
            let payload = storage.read_range(payload_addr, payload_len)?;
            parse_family_driver_info(payload.as_ref())?
        } else if &driver_name == DRIVER_NAME_MULTI {
            let payload = storage.read_range(payload_addr, payload_len)?;
            parse_multi_driver_info(payload.as_ref())?
        } else {
            let printable = format_driver_name(&driver_name);
            return Err(Error::UnsupportedEncoding(format!(
                "HDF5 file driver '{printable}' is not supported"
            )));
        };

        Ok(Some(DriverInfoBlock {
            version,
            driver_name,
            info,
        }))
    }
}

fn format_driver_name(raw: &[u8; 8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let slice = raw.get(..end).unwrap_or(raw);
    let mut out = String::with_capacity(slice.len());
    for &byte in slice {
        if byte.is_ascii_graphic() || byte == b' ' {
            out.push(char::from(byte));
        } else {
            out.push('?');
        }
    }
    out
}

fn parse_family_driver_info(payload: &[u8]) -> Result<DriverInfo> {
    if payload.len() < 8 {
        return Err(Error::InvalidData(format!(
            "family driver info payload too short: need 8 bytes, got {}",
            payload.len()
        )));
    }
    let mut cursor = Cursor::new(payload);
    let member_size = cursor.read_u64_le()?;
    if member_size == 0 {
        return Err(Error::InvalidData(
            "family driver member size must be greater than zero".into(),
        ));
    }
    Ok(DriverInfo::Family { member_size })
}

fn parse_multi_driver_info(payload: &[u8]) -> Result<DriverInfo> {
    if payload.len() < 8 {
        return Err(Error::InvalidData(format!(
            "multi driver info payload too short: need at least 8 bytes, got {}",
            payload.len()
        )));
    }
    let mut cursor = Cursor::new(payload);
    let raw_map = cursor.read_bytes(MULTI_MEM_TYPE_COUNT)?;
    let _reserved = cursor.read_bytes(2)?;

    let mut member_map = [MemoryType::Super; MULTI_MEM_TYPE_COUNT];
    let mut seen = [false; MULTI_MEM_TYPE_COUNT];
    let mut unique_types = Vec::with_capacity(MULTI_MEM_TYPE_COUNT);
    for (idx, (&raw, &default_mt)) in raw_map.iter().zip(MemoryType::ALL.iter()).enumerate() {
        let mapped = MemoryType::from_raw(raw, default_mt)?;
        if let Some(slot) = member_map.get_mut(idx) {
            *slot = mapped;
        }
        let m_idx = mapped.index();
        if let Some(flag) = seen.get_mut(m_idx) {
            if !*flag {
                *flag = true;
                unique_types.push(mapped);
            }
        }
    }

    let mut ranges = Vec::with_capacity(unique_types.len());
    for _ in &unique_types {
        let start_address = cursor.read_u64_le()?;
        let eoa = cursor.read_u64_le()?;
        ranges.push((start_address, eoa));
    }

    let mut members = Vec::with_capacity(unique_types.len());
    for (memory_type, (start_address, eoa)) in unique_types.into_iter().zip(ranges) {
        let start_pos = cursor.position();
        let name_template = cursor.read_null_terminated_string()?;
        if name_template.is_empty() {
            return Err(Error::InvalidData(
                "multi driver member name template must not be empty".into(),
            ));
        }
        let name_len_with_nul = cursor.position().saturating_sub(start_pos);
        let pad = (8u64.saturating_sub(name_len_with_nul & 7)) & 7;
        if pad > 0 {
            cursor.skip(u64_to_usize(pad)?)?;
        }
        members.push(MultiFileMember {
            memory_type,
            start_address,
            eoa,
            name_template,
        });
    }

    Ok(DriverInfo::Multi {
        member_map,
        members,
    })
}

/// Decoded HDF5 superblock `consistency_flags` (`H5F_SUPER_WRITE_ACCESS` / `H5F_SUPER_SWMR_WRITE_ACCESS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsistencyStatus {
    pub raw: u32,
    pub marked_open_for_write: bool,
    pub swmr_writing: bool,
}

impl ConsistencyStatus {
    /// Superblock v2/v3 consistency flag bits per the HDF5 specification.
    pub const FLAG_WRITE_ACCESS: u32 = 0x01;
    pub const FLAG_SWMR_WRITE_ACCESS: u32 = 0x04;

    pub fn from_raw(superblock_version: u8, raw: u32) -> Self {
        if superblock_version >= 2 {
            Self {
                raw,
                marked_open_for_write: (raw & Self::FLAG_WRITE_ACCESS) != 0,
                swmr_writing: (raw & Self::FLAG_SWMR_WRITE_ACCESS) != 0,
            }
        } else {
            Self {
                raw,
                marked_open_for_write: raw != 0,
                swmr_writing: false,
            }
        }
    }

    /// True when the file metadata indicates an active or uncleanly closed writer.
    pub fn is_potentially_inconsistent(self) -> bool {
        self.marked_open_for_write || self.swmr_writing
    }
}

/// Search for the HDF5 magic bytes. Per spec, the superblock can appear at
/// offsets 0, 512, 1024, 2048, etc. (powers of two times 512, plus 0).
fn find_magic(cursor: &Cursor<'_>) -> Result<u64> {
    // Check offset 0
    if cursor.len() >= 8 {
        let bytes = cursor.peek_bytes(8)?;
        if bytes == HDF5_MAGIC {
            return Ok(0);
        }
    }

    // Check 512, 1024, 2048, ...
    let mut offset: u64 = 512;
    while offset.checked_add(8).is_some_and(|end| end <= cursor.len()) {
        let c = cursor.at_offset(offset)?;
        let bytes = c.peek_bytes(8)?;
        if bytes == HDF5_MAGIC {
            return Ok(offset);
        }
        let Some(next_offset) = offset.checked_mul(2) else {
            break;
        };
        offset = next_offset;
    }

    Err(Error::InvalidMagic)
}

pub fn find_magic_in_storage(storage: &dyn Storage) -> Result<u64> {
    if storage.len() >= 8 {
        let bytes = storage.read_range(0, 8)?;
        if bytes.as_ref() == HDF5_MAGIC {
            return Ok(0);
        }
    }

    let mut offset: u64 = 512;
    while offset
        .checked_add(8)
        .is_some_and(|end| end <= storage.len())
    {
        let bytes = storage.read_range(offset, 8)?;
        if bytes.as_ref() == HDF5_MAGIC {
            return Ok(offset);
        }
        let Some(next_offset) = offset.checked_mul(2) else {
            break;
        };
        offset = next_offset;
    }

    Err(Error::InvalidMagic)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::RangeRequestStorage;

    #[test]
    fn magic_detection() {
        // Valid magic at offset 0
        let mut data = HDF5_MAGIC.to_vec();
        data.extend_from_slice(&[0u8; 100]);
        let cursor = Cursor::new(&data);
        assert_eq!(find_magic(&cursor).unwrap(), 0);
    }

    #[test]
    fn no_magic() {
        let data = [0u8; 100];
        let cursor = Cursor::new(&data);
        assert!(find_magic(&cursor).is_err());
    }

    #[test]
    fn storage_magic_search_handles_huge_length_without_overflow() {
        let storage = RangeRequestStorage::new(u64::MAX, |_offset, len| Ok(vec![0; len]));

        let err = find_magic_in_storage(&storage).unwrap_err();

        assert!(matches!(err, Error::InvalidMagic));
    }
}
