//! HDF4 Data Descriptor Header (DDH) and Data Descriptor (DD) table parser.

use std::collections::{HashMap, HashSet};

use hdf5_reader::storage::Storage;
use hdf5_reader::SecurityLimits;

use crate::error::{Error, Result};

pub use crate::HDF4_MAGIC;

/// Bit flag on a 16-bit HDF4 DD tag indicating a special element header.
pub(crate) const SPECIAL_TAG_BIT: u16 = 0x4000;
pub(crate) const DFTAG_WILDCARD: u16 = 0;
pub(crate) const DFTAG_NULL: u16 = 1;
pub(crate) const DFTAG_FREE: u16 = 108;

const DDH_HEADER_LEN: usize = 6;
const DD_ENTRY_LEN: usize = 12;

/// One active entry in an HDF4 file's Data Descriptor table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DataDescriptor {
    pub(crate) raw_tag: u16,
    pub(crate) base_tag: u16,
    pub(crate) is_special: bool,
    pub(crate) ref_id: u16,
    pub(crate) offset: u32,
    pub(crate) length: u32,
}

impl DataDescriptor {
    /// Returns `true` when the DD is an unwritten placeholder (`INVALID_OFFSET` / zero length).
    #[inline]
    pub(crate) fn is_unwritten(&self) -> bool {
        self.offset == u32::MAX || self.length == u32::MAX || self.length == 0
    }
}

/// Parsed index over all active Data Descriptors in an HDF4 file.
#[derive(Debug, Clone)]
pub(crate) struct DdIndex {
    pub(crate) ddh_count: usize,
    pub(crate) entries: Vec<DataDescriptor>,
    by_tag_ref: HashMap<(u16, u16), usize>,
}

impl DdIndex {
    /// Parse the linked DDH/DD chain starting at byte offset 4.
    pub(crate) fn parse(storage: &dyn Storage, limits: &SecurityLimits) -> Result<Self> {
        let total_len = storage.len();
        if total_len < 4 {
            return Err(Error::InvalidMagic);
        }
        let magic = storage.read_range(0, 4)?;
        if magic.as_ref() != HDF4_MAGIC {
            return Err(Error::InvalidMagic);
        }
        if total_len < (4 + DDH_HEADER_LEN) as u64 {
            return Err(Error::UnexpectedEof {
                offset: 4,
                needed: DDH_HEADER_LEN as u64,
                available: total_len.saturating_sub(4),
            });
        }

        let max_ddhs = limits.max_visited_objects;
        let max_dds = limits.max_visited_objects;

        let mut visited_ddhs = HashSet::new();
        let mut entries = Vec::new();
        let mut by_tag_ref = HashMap::new();
        let mut ddh_offset = 4u64;
        let mut ddh_count = 0usize;

        while ddh_offset != 0 {
            if !visited_ddhs.insert(ddh_offset) {
                return Err(Error::InvalidData(format!(
                    "cycle detected in HDF4 DDH chain at offset {ddh_offset:#x}"
                )));
            }
            ddh_count = ddh_count.saturating_add(1);
            if ddh_count > max_ddhs {
                return Err(Error::Hdf5(hdf5_reader::error::Error::ResourceLimit(
                    format!("HDF4 DDH chain length ({ddh_count}) exceeds limit ({max_ddhs})"),
                )));
            }
            if ddh_offset.saturating_add(DDH_HEADER_LEN as u64) > total_len {
                return Err(Error::UnexpectedEof {
                    offset: ddh_offset,
                    needed: DDH_HEADER_LEN as u64,
                    available: total_len.saturating_sub(ddh_offset),
                });
            }

            let hdr = storage.read_range(ddh_offset, DDH_HEADER_LEN)?;
            let hdr_bytes = hdr.as_ref();
            let num_dds = u16::from_be_bytes([hdr_bytes[0], hdr_bytes[1]]) as usize;
            let next_ddh =
                u32::from_be_bytes([hdr_bytes[2], hdr_bytes[3], hdr_bytes[4], hdr_bytes[5]]);

            if entries.len().saturating_add(num_dds) > max_dds {
                return Err(Error::Hdf5(hdf5_reader::error::Error::ResourceLimit(
                    format!(
                        "HDF4 DD count ({}) exceeds limit ({max_dds})",
                        entries.len().saturating_add(num_dds)
                    ),
                )));
            }

            if num_dds > 0 {
                let table_offset = ddh_offset
                    .checked_add(DDH_HEADER_LEN as u64)
                    .ok_or_else(|| Error::InvalidData("HDF4 DD table offset overflow".into()))?;
                let table_bytes = num_dds
                    .checked_mul(DD_ENTRY_LEN)
                    .ok_or_else(|| Error::InvalidData("HDF4 DD table byte size overflow".into()))?;
                if table_offset.saturating_add(table_bytes as u64) > total_len {
                    return Err(Error::UnexpectedEof {
                        offset: table_offset,
                        needed: table_bytes as u64,
                        available: total_len.saturating_sub(table_offset),
                    });
                }

                let raw_table = storage.read_range(table_offset, table_bytes)?;
                for chunk in raw_table.as_ref().chunks_exact(DD_ENTRY_LEN) {
                    let raw_tag = u16::from_be_bytes([chunk[0], chunk[1]]);
                    let base_tag = raw_tag & !SPECIAL_TAG_BIT;
                    if raw_tag == DFTAG_WILDCARD
                        || base_tag == DFTAG_WILDCARD
                        || base_tag == DFTAG_NULL
                        || base_tag == DFTAG_FREE
                    {
                        continue;
                    }
                    let ref_id = u16::from_be_bytes([chunk[2], chunk[3]]);
                    let offset = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    let length = u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                    let idx = entries.len();
                    entries.push(DataDescriptor {
                        raw_tag,
                        base_tag,
                        is_special: (raw_tag & SPECIAL_TAG_BIT) != 0,
                        ref_id,
                        offset,
                        length,
                    });
                    by_tag_ref.insert((base_tag, ref_id), idx);
                }
            }

            ddh_offset = u64::from(next_ddh);
        }

        Ok(Self {
            ddh_count,
            entries,
            by_tag_ref,
        })
    }

    #[inline]
    pub(crate) fn get(&self, base_tag: u16, ref_id: u16) -> Option<&DataDescriptor> {
        self.by_tag_ref
            .get(&(base_tag, ref_id))
            .and_then(|&idx| self.entries.get(idx))
    }

    pub(crate) fn all_with_tag(&self, base_tag: u16) -> impl Iterator<Item = &DataDescriptor> {
        self.entries
            .iter()
            .filter(move |dd| dd.base_tag == base_tag)
    }

    /// Read the raw payload bytes of `dd`, validating bounds and `max_bytes`.
    pub(crate) fn read_dd_payload(
        &self,
        storage: &dyn Storage,
        dd: &DataDescriptor,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        if dd.is_unwritten() {
            return Err(Error::InvalidData(format!(
                "HDF4 element (tag={}, ref={}) has no written payload",
                dd.base_tag, dd.ref_id
            )));
        }
        let len = usize::try_from(dd.length)
            .map_err(|_| Error::InvalidData("HDF4 element length exceeds platform usize".into()))?;
        if len > max_bytes {
            return Err(Error::InvalidData(format!(
                "HDF4 element (tag={}, ref={}) length {len} exceeds limit {max_bytes}",
                dd.base_tag, dd.ref_id
            )));
        }
        let offset = u64::from(dd.offset);
        let avail = storage.len();
        if offset.saturating_add(len as u64) > avail {
            return Err(Error::UnexpectedEof {
                offset,
                needed: len as u64,
                available: avail.saturating_sub(offset),
            });
        }
        Ok(storage.read_range(offset, len)?.as_ref().to_vec())
    }
}

/// Summary of an HDF4 DDH/DD chain integrity check for corruption scanning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hdf4ChainScan {
    pub ddh_blocks: usize,
    pub active_dds: usize,
    pub out_of_bounds_dds: Vec<(u16, u16, u64, u64)>,
}

/// Validate an HDF4 DDH/DD chain and report any active DDs whose extents exceed `storage.len()`.
pub fn scan_hdf4_dd_chain(storage: &dyn Storage, limits: &SecurityLimits) -> Result<Hdf4ChainScan> {
    let index = DdIndex::parse(storage, limits)?;
    let phys = storage.len();
    let mut oob = Vec::new();
    for dd in &index.entries {
        if dd.is_unwritten() {
            continue;
        }
        let start = u64::from(dd.offset);
        let len = u64::from(dd.length);
        if start.saturating_add(len) > phys {
            oob.push((dd.base_tag, dd.ref_id, start, len));
        }
    }
    Ok(Hdf4ChainScan {
        ddh_blocks: index.ddh_count,
        active_dds: index.entries.len(),
        out_of_bounds_dds: oob,
    })
}
