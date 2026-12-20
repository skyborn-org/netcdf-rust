//! HDF5 paged file-space allocation (`H5F_FSPACE_STRATEGY_PAGE`) helpers.
//!
//! Packs metadata into front pages starting immediately after the superblock
//! extension, separates raw data onto subsequent pages, prevents chunks smaller
//! than a page from straddling page boundaries, aligns large chunks to page
//! boundaries, and pads EOF to a whole page.

use crate::alignment::AlignmentHint;
use crate::{
    align_u64, checked_add_u64, encode_object_header_v2, Error, HeaderMessage, Result,
    UNDEFINED_ADDRESS,
};

/// HDF5 File Space Info message type ID (`H5O_FSINFO_ID`).
pub(crate) const MSG_FILE_SPACE_INFO: u8 = 0x17;

/// HDF5 message flags emitted by libhdf5 on File Space Info messages
/// (`H5O_MSG_FLAG_MARK_IF_UNKNOWN | H5O_MSG_FLAG_DONTSHARE`).
const MSG_FLAG_FSINFO: u8 = 0x14;

/// Format version for File Space Info message emitted by HDF5 1.10+.
pub const FILE_SPACE_INFO_VERSION: u8 = 1;

/// On-disk strategy code for `H5F_FSPACE_STRATEGY_PAGE`.
pub const FSPACE_STRATEGY_CODE_PAGE: u8 = 1;

/// Minimum allowed HDF5 file-space page size (512 bytes, per HDF5 spec).
pub const MIN_FILE_SPACE_PAGE_SIZE: u64 = 512;

/// Maximum allowed HDF5 file-space page size (1 GiB, per HDF5 spec).
pub const MAX_FILE_SPACE_PAGE_SIZE: u64 = 1024 * 1024 * 1024;

/// Default page size used for cloud-optimized paged NetCDF-4 writes (1 MiB).
pub const DEFAULT_CLOUD_OPTIMIZED_PAGE_SIZE: u64 = 1024 * 1024;

/// Default free-space section tracking threshold emitted in `MSG_FILE_SPACE_INFO`.
pub const DEFAULT_FILE_SPACE_THRESHOLD: u64 = 1;

/// Default page-end metadata threshold (`0` = disabled).
pub const DEFAULT_PAGE_END_META_THRESHOLD: u16 = 0;

/// File-space aggregation strategy (`H5Pset_file_space_strategy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileSpaceStrategy {
    /// Standard compact metadata-first layout (superblock v2, 8-byte alignment,
    /// no `MSG_FILE_SPACE_INFO` extension).
    #[default]
    Default,
    /// Paged aggregation (`H5F_FSPACE_STRATEGY_PAGE`) with fixed `page_size`
    /// bytes (must be a power of two within `512..=1 GiB`).
    Page { page_size: u64 },
}

impl FileSpaceStrategy {
    /// Construct a validated paged aggregation strategy for `page_size`.
    pub fn page(page_size: u64) -> Result<Self> {
        let strategy = Self::Page { page_size };
        strategy.validate()?;
        Ok(strategy)
    }

    /// Construct the default cloud-optimized paged strategy (1 MiB pages).
    pub fn cloud_optimized() -> Self {
        Self::Page {
            page_size: DEFAULT_CLOUD_OPTIMIZED_PAGE_SIZE,
        }
    }

    /// Validate strategy parameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Default => Ok(()),
            Self::Page { page_size } => {
                if !page_size.is_power_of_two()
                    || !(MIN_FILE_SPACE_PAGE_SIZE..=MAX_FILE_SPACE_PAGE_SIZE).contains(&page_size)
                {
                    return Err(Error::InvalidDefinition(format!(
                        "file space page_size must be a power of two in {MIN_FILE_SPACE_PAGE_SIZE}..={MAX_FILE_SPACE_PAGE_SIZE}, got {page_size}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// Return the configured page size when paged aggregation is active.
    pub fn page_size(&self) -> Option<u64> {
        match *self {
            Self::Default => None,
            Self::Page { page_size } => Some(page_size),
        }
    }

    /// Return `true` when paged aggregation is active.
    pub fn is_page(&self) -> bool {
        matches!(self, Self::Page { .. })
    }
}

/// Encode a version-1 `MSG_FILE_SPACE_INFO` payload (29 bytes when `persist == false`).
pub fn encode_file_space_info_message(
    page_size: u64,
    threshold: u64,
    persist: bool,
    page_end_meta_threshold: u16,
    eoa_pre_fsm: u64,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(29 + if persist { 48 } else { 0 });
    bytes.push(FILE_SPACE_INFO_VERSION);
    bytes.push(FSPACE_STRATEGY_CODE_PAGE);
    bytes.push(u8::from(persist));
    bytes.extend_from_slice(&threshold.to_le_bytes());
    bytes.extend_from_slice(&page_size.to_le_bytes());
    bytes.extend_from_slice(&page_end_meta_threshold.to_le_bytes());
    bytes.extend_from_slice(&eoa_pre_fsm.to_le_bytes());
    if persist {
        for _ in 0..6 {
            bytes.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
        }
    }
    bytes
}

/// Encode a superblock extension `OHDR` v2 object containing `MSG_FILE_SPACE_INFO`.
pub fn encode_superblock_extension(page_size: u64) -> Result<Vec<u8>> {
    let payload = encode_file_space_info_message(
        page_size,
        DEFAULT_FILE_SPACE_THRESHOLD,
        false,
        DEFAULT_PAGE_END_META_THRESHOLD,
        UNDEFINED_ADDRESS,
    );
    let msg = HeaderMessage {
        type_id: MSG_FILE_SPACE_INFO,
        flags: MSG_FLAG_FSINFO,
        payload,
    };
    encode_object_header_v2(&[msg])
}

/// Choose the file offset for a raw-data allocation of `size` bytes under
/// paged aggregation with `page_size`:
/// - allocations with `size >= page_size` start on a page boundary;
/// - allocations with `size < page_size` advance to the next page boundary if
///   placing them at `cursor` would cross a page boundary.
pub fn place_paged_allocation(cursor: u64, size: u64, page_size: u64) -> Result<u64> {
    if page_size == 0 || size == 0 {
        return Ok(cursor);
    }
    if size >= page_size {
        let rem = page_size - 1;
        return checked_add_u64(cursor, rem, "paged large allocation alignment").map(|v| v & !rem);
    }
    let offset_in_page = cursor % page_size;
    let remaining = page_size - offset_in_page;
    if size > remaining {
        checked_add_u64(cursor, remaining, "paged allocation boundary")
    } else {
        Ok(cursor)
    }
}

/// Align `cursor` to satisfy both `alignment` and paged aggregation `page_size`
/// simultaneously without straddling page boundaries.
pub(crate) fn align_and_place_allocation(
    cursor: u64,
    size: u64,
    alignment: Option<AlignmentHint>,
    page_size: Option<u64>,
) -> Result<u64> {
    let effective_align = alignment
        .filter(|h| h.is_active() && size >= h.threshold)
        .map(|h| h.alignment);
    match (effective_align, page_size) {
        (None, None) => Ok(cursor),
        (Some(_), None) => alignment.map_or(Ok(cursor), |h| h.align_address(cursor, size)),
        (None, Some(ps)) => place_paged_allocation(cursor, size, ps),
        (Some(align), Some(ps)) => {
            if size == 0 {
                return alignment.map_or(Ok(cursor), |h| h.align_address(cursor, size));
            }
            let combined_lcm = lcm_u64(align, ps)?;
            if size >= ps {
                return align_checked(cursor, combined_lcm);
            }
            // Small allocations can land on any aligned offset that does not straddle
            // a page boundary; fall back to LCM (offset_in_page == 0) in bounded steps.
            let mut addr = cursor;
            for _ in 0..16 {
                let aligned = align_checked(addr, align)?;
                let placed = place_paged_allocation(aligned, size, ps)?;
                if placed == aligned {
                    return Ok(placed);
                }
                addr = placed;
            }
            align_checked(addr, combined_lcm)
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lcm_u64(a: u64, b: u64) -> Result<u64> {
    if a == 0 || b == 0 {
        return Ok(a.max(b));
    }
    let g = gcd_u64(a, b);
    let prod = u128::from(a / g) * u128::from(b);
    u64::try_from(prod)
        .map_err(|_| Error::InvalidDefinition("combined alignment and page size overflow".into()))
}

fn align_checked(addr: u64, alignment: u64) -> Result<u64> {
    if alignment <= 1 {
        return Ok(addr);
    }
    let rem = addr % alignment;
    if rem == 0 {
        Ok(addr)
    } else {
        checked_add_u64(addr, alignment - rem, "combined alignment")
    }
}

/// Align metadata end to a page boundary when paged aggregation is enabled.
pub(crate) fn align_metadata_end_for_strategy(
    next_address: u64,
    file_space: FileSpaceStrategy,
) -> u64 {
    match file_space.page_size() {
        Some(page_size) => align_u64(next_address, page_size),
        None => next_address,
    }
}

/// Pad EOF to a whole page when paged aggregation is enabled, or 8 bytes otherwise.
pub(crate) fn align_eof_for_strategy(eof: u64, file_space: FileSpaceStrategy) -> u64 {
    match file_space.page_size() {
        Some(page_size) => align_u64(eof, page_size),
        None => align_u64(eof, 8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_page_sizes() {
        assert!(FileSpaceStrategy::page(0).is_err());
        assert!(FileSpaceStrategy::page(256).is_err());
        assert!(FileSpaceStrategy::page(100_000).is_err());
        assert!(FileSpaceStrategy::page(4096).is_ok());
        assert!(FileSpaceStrategy::page(65536).is_ok());
        assert!(FileSpaceStrategy::page(16 * 1024 * 1024).is_ok());
    }

    #[test]
    fn places_small_and_large_allocations_without_straddling() {
        let p = 65536u64;
        assert_eq!(place_paged_allocation(65536, 1000, p).unwrap(), 65536);
        assert_eq!(
            place_paged_allocation(65536 + 65000, 500, p).unwrap(),
            130536
        );
        assert_eq!(
            place_paged_allocation(65536 + 65000, 600, p).unwrap(),
            131072
        );
        assert_eq!(place_paged_allocation(65536 + 8, p, p).unwrap(), 131072);
        assert_eq!(
            place_paged_allocation(65536 + 8, p + 123, p).unwrap(),
            131072
        );
    }

    #[test]
    fn file_space_info_payload_matches_hdf5_v1_layout() {
        let msg = encode_file_space_info_message(65536, 1, false, 0, UNDEFINED_ADDRESS);
        assert_eq!(msg.len(), 29);
        assert_eq!(msg[0], 1);
        assert_eq!(msg[1], 1);
        assert_eq!(msg[2], 0);
        assert_eq!(u64::from_le_bytes(msg[3..11].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(msg[11..19].try_into().unwrap()), 65536);
        assert_eq!(u16::from_le_bytes(msg[19..21].try_into().unwrap()), 0);
        assert_eq!(
            u64::from_le_bytes(msg[21..29].try_into().unwrap()),
            u64::MAX
        );
    }
}
