//! HDF5 Extensible Array (EA) chunk index.
//!
//! This is the default chunk index for datasets with one unlimited dimension
//! and `libver='latest'`. It uses a three-level hierarchy:
//!
//! - `EAHD` — Extensible Array Header
//! - `EAIB` — Extensible Array Index Block
//! - `EADB` — Extensible Array Data Block
//! - `EASB` — Extensible Array Secondary Block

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

#[cfg(test)]
use crate::checksum::jenkins_lookup3;
use crate::chunk_index::{
    advance_chunk_indices, span, verify_checksum, verify_trailing_checksum, ChunkEntry, ChunkSet,
};
use crate::error::{Error, Result};
use crate::io::Cursor;
use crate::messages::dataspace::UNLIMITED;
use crate::storage::{Storage, StorageBuffer};
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;

const EAHD_SIGNATURE: [u8; 4] = *b"EAHD";
const EAIB_SIGNATURE: [u8; 4] = *b"EAIB";
const EADB_SIGNATURE: [u8; 4] = *b"EADB";
const EASB_SIGNATURE: [u8; 4] = *b"EASB";
/// Maximum byte budget allocated per `read_ranges_into` batch in Extensible Array
/// and Fixed Array metadata traversal.
pub(crate) const MAX_EA_BATCH_BYTES: usize = 4 * 1024 * 1024;

pub(crate) enum MetadataBatchBytes {
    Single(StorageBuffer),
    Multi {
        buf: Vec<u8>,
        spans: Vec<(usize, usize)>,
    },
}

impl MetadataBatchBytes {
    pub(crate) fn slice(&self, index: usize) -> Option<&[u8]> {
        match self {
            Self::Single(buf) => (index == 0).then_some(buf.as_ref()),
            Self::Multi { buf, spans } => {
                let &(start, end) = spans.get(index)?;
                buf.get(start..end)
            }
        }
    }
}

pub(crate) fn read_metadata_range_batch(
    storage: &dyn Storage,
    ranges: &[(u64, usize)],
    context: &str,
) -> Result<MetadataBatchBytes> {
    for &(_, len) in ranges {
        crate::io::check_metadata_read_len(
            len,
            crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            None,
            context,
        )?;
    }

    if let &[(offset, len)] = ranges {
        return Ok(MetadataBatchBytes::Single(storage.read_range(offset, len)?));
    }

    let mut total_bytes = 0usize;
    let mut spans = Vec::with_capacity(ranges.len());
    for &(_, len) in ranges {
        let end = checked_add_usize(total_bytes, len, context)?;
        spans.push((total_bytes, end));
        total_bytes = end;
    }

    let mut buf = vec![0u8; total_bytes];
    {
        let mut ops = Vec::with_capacity(ranges.len());
        let mut rest = buf.as_mut_slice();
        for &(offset, len) in ranges {
            let (head, tail) = rest.split_at_mut_checked(len).ok_or_else(|| {
                Error::InvalidData(format!("{context} batch split out of bounds"))
            })?;
            ops.push((offset, head));
            rest = tail;
        }
        storage.read_ranges_into(&mut ops)?;
    }

    Ok(MetadataBatchBytes::Multi { buf, spans })
}

/// Partition `ranges` into bounded-memory windows of at most `max_batch_bytes`
/// (each window contains at least one range) and invoke `on_window(start, end, batch)`.
pub(crate) fn for_each_metadata_batch_window<F>(
    storage: &dyn Storage,
    ranges: &[(u64, usize)],
    max_batch_bytes: usize,
    context: &str,
    mut on_window: F,
) -> Result<()>
where
    F: FnMut(usize, usize, &MetadataBatchBytes) -> Result<()>,
{
    for &(_, len) in ranges {
        crate::io::check_metadata_read_len(
            len,
            crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            None,
            context,
        )?;
    }

    let mut start = 0usize;
    while start < ranges.len() {
        let mut end = start;
        let mut batch_bytes = 0usize;
        while let Some(&(_, len)) = ranges.get(end) {
            if end > start && batch_bytes.saturating_add(len) > max_batch_bytes {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(len);
            end = end.saturating_add(1);
        }
        let window = ranges
            .get(start..end)
            .ok_or_else(|| Error::InvalidData(format!("{context} batch window out of bounds")))?;
        let batch = read_metadata_range_batch(storage, window, context)?;
        on_window(start, end, &batch)?;
        start = end;
    }
    Ok(())
}

/// Parsed Extensible Array Header.
#[derive(Debug)]
struct EaHeader {
    client_id: u8,
    element_size: u8,
    max_nelmts_bits: u8,
    idx_blk_elmts: u8,
    data_blk_min_elmts: u8,
    sec_blk_min_data_ptrs: u8,
    max_dblk_page_nelmts_bits: u8,
    _nelmts: u64,
    index_block_address: u64,
}

/// Parse the Extensible Array Header.
///
/// On-disk layout (from H5EA_HEADER_SIZE):
/// sig(4) + ver(1) + client_id(1) +
/// element_size(1) + max_nelmts_bits(1) + idx_blk_elmts(1) +
/// data_blk_min_elmts(1) + sec_blk_min_data_ptrs(1) + max_dblk_page_nelmts_bits(1) +
/// 6 statistics fields (each length_size) +
/// index_block_address(offset_size) + checksum(4)
fn parse_header(data: &[u8], address: u64, offset_size: u8, length_size: u8) -> Result<EaHeader> {
    let mut cursor = Cursor::new(data);
    cursor.set_position(address);

    let sig = cursor.read_bytes(4)?;
    if sig != EAHD_SIGNATURE {
        return Err(Error::InvalidExtensibleArraySignature {
            context: "header signature mismatch",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported extensible array header version {}",
            version
        )));
    }

    let client_id = cursor.read_u8()?;
    let element_size = cursor.read_u8()?;
    if element_size == 0 || element_size < offset_size {
        return Err(Error::InvalidData(format!(
            "invalid extensible array element size {element_size} for offset size {offset_size}"
        )));
    }
    let max_nelmts_bits = cursor.read_u8()?;
    let idx_blk_elmts = cursor.read_u8()?;
    let data_blk_min_elmts = cursor.read_u8()?;
    let sec_blk_min_data_ptrs = cursor.read_u8()?;
    let max_dblk_page_nelmts_bits = cursor.read_u8()?;

    // Statistics (6 fields, each length_size bytes)
    let _nsuper_blks = cursor.read_length(length_size)?;
    let _super_blk_size = cursor.read_length(length_size)?;
    let _ndata_blks = cursor.read_length(length_size)?;
    let _data_blk_size = cursor.read_length(length_size)?;
    let _max_idx_set = cursor.read_length(length_size)?;
    let nelmts = cursor.read_length(length_size)?;

    let index_block_address = cursor.read_offset(offset_size)?;

    // Checksum
    let header_bytes = span(data, address, cursor.position())?;
    let stored_checksum = cursor.read_u32_le()?;
    verify_checksum(header_bytes, stored_checksum)?;

    Ok(EaHeader {
        client_id,
        element_size,
        max_nelmts_bits,
        idx_blk_elmts,
        data_blk_min_elmts,
        sec_blk_min_data_ptrs,
        max_dblk_page_nelmts_bits,
        _nelmts: nelmts,
        index_block_address,
    })
}

fn parse_header_storage(
    storage: &dyn Storage,
    address: u64,
    offset_size: u8,
    length_size: u8,
) -> Result<EaHeader> {
    let header_len = checked_mul_usize(6, usize::from(length_size), "extensible array header")
        .and_then(|statistics| {
            checked_add_usize(
                statistics,
                usize::from(offset_size),
                "extensible array header",
            )
        })
        .and_then(|len| checked_add_usize(len, 16, "extensible array header"))?;
    let bytes = storage.read_range(address, header_len)?;
    parse_header(bytes.as_ref(), 0, offset_size, length_size)
}

/// Compute the super block layout, as libhdf5 does (`H5EA__hdr_init`).
///
/// Returns (elements_per_data_block, num_data_blocks) for each of the
/// `1 + max_nelmts_bits - log2(data_blk_min_elmts)` super blocks: super block
/// `u` holds `2^(u/2)` data blocks of `2^((u+1)/2) * data_blk_min_elmts`
/// elements each.
fn compute_super_block_layout(header: &EaHeader) -> Result<Vec<(u64, u64)>> {
    let invalid = || Error::InvalidData("invalid extensible array creation parameters".into());
    if !header.data_blk_min_elmts.is_power_of_two()
        || !header.sec_blk_min_data_ptrs.is_power_of_two()
        || header.max_nelmts_bits > 64
    {
        return Err(invalid());
    }
    let nsblks = u32::from(header.max_nelmts_bits)
        .checked_sub(header.data_blk_min_elmts.trailing_zeros())
        .and_then(|bits| bits.checked_add(1))
        .ok_or_else(invalid)?;

    Ok((0..nsblks)
        .map(|sb_idx| {
            (
                u64::from(header.data_blk_min_elmts) << sb_idx.div_ceil(2),
                1u64 << (sb_idx / 2),
            )
        })
        .collect())
}

/// The number of super blocks whose data blocks the index block points to
/// directly, and the number of those data blocks (`H5EA__iblock_alloc`).
fn index_block_direct_blocks(header: &EaHeader, sb_layout: &[(u64, u64)]) -> (usize, usize) {
    // `sec_blk_min_data_ptrs` is a power of two (checked by
    // `compute_super_block_layout`).
    let min_ptrs = header.sec_blk_min_data_ptrs;
    let super_blocks = usize::try_from(min_ptrs.trailing_zeros())
        .unwrap_or(usize::MAX)
        .saturating_mul(2)
        .min(sb_layout.len());
    (
        super_blocks,
        usize::from(min_ptrs).saturating_sub(1).saturating_mul(2),
    )
}

fn checked_add_usize(left: usize, right: usize, context: &str) -> Result<usize> {
    left.checked_add(right)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds platform usize capacity")))
}

fn checked_mul_usize(left: usize, right: usize, context: &str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds platform usize capacity")))
}

fn checked_add_u64(left: u64, right: u64, context: &str) -> Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds u64 capacity")))
}

fn checked_usize_from_u64(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::InvalidData(format!(
            "{context} value {value} exceeds platform usize capacity"
        ))
    })
}

fn checked_u64_from_usize(value: usize, context: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| Error::InvalidData(format!("{context} exceeds u64 capacity")))
}

fn ea_block_header_len(offset_size: u8, sizeof_nelmts: usize) -> Result<usize> {
    let len = checked_add_usize(4, 1, "extensible array block header length")?;
    let len = checked_add_usize(len, 1, "extensible array block header length")?;
    let len = checked_add_usize(
        len,
        usize::from(offset_size),
        "extensible array block header length",
    )?;
    checked_add_usize(len, sizeof_nelmts, "extensible array block header length")
}

fn ea_page_nelmts(max_page_bits: u8) -> Result<usize> {
    if max_page_bits == 0 {
        return Ok(0);
    }
    1usize.checked_shl(u32::from(max_page_bits)).ok_or_else(|| {
        Error::InvalidData("extensible array page element count exceeds usize capacity".into())
    })
}

fn index_block_len(header: &EaHeader, sb_layout: &[(u64, u64)], offset_size: u8) -> Result<usize> {
    let offset_size = usize::from(offset_size);
    let inline_bytes = checked_mul_usize(
        usize::from(header.idx_blk_elmts),
        usize::from(header.element_size),
        "extensible array index block inline entry bytes",
    )?;
    let (direct_sblks, direct_ptrs) = index_block_direct_blocks(header, sb_layout);
    let direct_bytes = checked_mul_usize(
        direct_ptrs,
        offset_size,
        "extensible array index block direct data block address bytes",
    )?;
    let secondary_ptrs = sb_layout.len().saturating_sub(direct_sblks);
    let secondary_bytes = checked_mul_usize(
        secondary_ptrs,
        offset_size,
        "extensible array index block secondary block address bytes",
    )?;

    let mut len = 4usize;
    for part in [
        1,
        1,
        offset_size,
        inline_bytes,
        direct_bytes,
        secondary_bytes,
        4,
    ] {
        len = checked_add_usize(len, part, "extensible array index block length")?;
    }
    Ok(len)
}

/// Pages per data block of `elmts_per_dblk` elements, or 0 if such data
/// blocks are not paged (they fit in one page).
fn data_block_pages(page_nelmts: usize, elmts_per_dblk: u64) -> Result<usize> {
    if page_nelmts == 0 {
        return Ok(0);
    }
    let elmts_per_dblk =
        checked_usize_from_u64(elmts_per_dblk, "extensible array data block element count")?;
    if elmts_per_dblk <= page_nelmts {
        return Ok(0);
    }
    Ok(elmts_per_dblk.div_ceil(page_nelmts))
}

/// Size of a secondary block's page bitmap. libhdf5 reserves
/// `ceil(pages_per_dblk / 8)` bytes per data block, but numbers the bits
/// continuously: page `p` of data block `d` is bit `d * pages_per_dblk + p`.
fn secondary_page_bitmap_bytes(pages_per_dblk: usize, num_dblks: u64) -> Result<usize> {
    let num_dblks = checked_usize_from_u64(
        num_dblks,
        "extensible array secondary block data block count",
    )?;
    checked_mul_usize(
        num_dblks,
        pages_per_dblk.div_ceil(8),
        "extensible array secondary block page bitmap bytes",
    )
}

/// Whether bit `bit` of a page bitmap is set. libhdf5 numbers the bits from
/// the most significant bit of each byte (`H5VM_bit_get`).
fn page_initialized(page_init: &[u8], bit: usize) -> bool {
    page_init
        .get(bit / 8)
        .is_some_and(|byte| byte & (0x80 >> (bit % 8)) != 0)
}

fn secondary_block_len(
    num_dblk_addrs: usize,
    offset_size: u8,
    sizeof_nelmts: usize,
    page_bitmap_bytes: usize,
) -> Result<usize> {
    let offset_bytes = usize::from(offset_size);
    let addr_bytes = checked_mul_usize(
        num_dblk_addrs,
        offset_bytes,
        "extensible array secondary block data block address bytes",
    )?;

    let mut len = ea_block_header_len(offset_size, sizeof_nelmts)?;
    for part in [page_bitmap_bytes, addr_bytes, 4] {
        len = checked_add_usize(len, part, "extensible array secondary block length")?;
    }
    Ok(len)
}

/// A single raw entry.
struct EaRawEntry {
    address: u64,
    chunk_size: u64,
    filter_mask: u32,
}

/// Fields shared by every block of one array.
struct EaParams {
    is_filtered: bool,
    offset_size: u8,
    entry_size: u8,
    /// `ceil(max_nelmts_bits / 8)`, the width of the blocks' offset field.
    sizeof_nelmts: usize,
    /// Entries per data block page (0: data blocks are never paged).
    page_nelmts: usize,
}

/// A data block to read entries from.
struct DataBlockRef<'a> {
    address: u64,
    num_entries: u64,
    /// For data blocks reached through a secondary block: its page bitmap and
    /// the bit of this data block's first page.
    page_init: Option<(&'a [u8], usize)>,
}

/// Read `count` entries from the cursor.
fn read_entries(
    cursor: &mut Cursor<'_>,
    count: usize,
    is_filtered: bool,
    offset_size: u8,
    entry_size: u8,
) -> Result<Vec<EaRawEntry>> {
    if entry_size == 0 || entry_size < offset_size {
        return Err(Error::InvalidData(format!(
            "invalid extensible array entry size {entry_size} for offset size {offset_size}"
        )));
    }
    let needed = checked_mul_usize(count, usize::from(entry_size), "extensible array entries")?;
    let remaining = checked_usize_from_u64(cursor.remaining(), "extensible array cursor")?;
    if needed > remaining {
        return Err(Error::UnexpectedEof {
            offset: cursor.position(),
            needed: checked_u64_from_usize(needed, "extensible array entries")?,
            available: cursor.remaining(),
        });
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let address = cursor.read_offset(offset_size)?;
        let (chunk_size, filter_mask) = if is_filtered {
            let chunk_size_len = entry_size
                .checked_sub(offset_size)
                .and_then(|remaining| remaining.checked_sub(4))
                .ok_or_else(|| Error::InvalidData("invalid extensible array entry size".into()))?;
            if chunk_size_len == 0 || chunk_size_len > 8 {
                return Err(Error::InvalidData(format!(
                    "extensible array chunk-size field width {chunk_size_len} is out of range 1..=8"
                )));
            }
            // 1–8 bytes wide (sized to the chunk), not a "length" of the superblock size.
            let cs = cursor.read_uvar(usize::from(chunk_size_len))?;
            let fm = cursor.read_u32_le()?;
            (cs, fm)
        } else {
            (0, 0)
        };
        entries.push(EaRawEntry {
            address,
            chunk_size,
            filter_mask,
        });
    }
    Ok(entries)
}

/// A parsed index block.
struct IndexBlock {
    /// Entries stored in the index block itself.
    inline: Vec<EaRawEntry>,
    /// Data block addresses of the first super blocks.
    dblk_addrs: Vec<u64>,
    /// Secondary block addresses of the remaining super blocks.
    sblk_addrs: Vec<u64>,
}

fn read_index_block_storage(
    storage: &dyn Storage,
    header: &EaHeader,
    sb_layout: &[(u64, u64)],
    params: &EaParams,
) -> Result<IndexBlock> {
    let offset_size = params.offset_size;
    let block_len = index_block_len(header, sb_layout, offset_size)?;
    crate::io::check_metadata_read_len(
        block_len,
        crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
        None,
        "extensible array index block",
    )?;
    let data = storage.read_range(header.index_block_address, block_len)?;
    verify_trailing_checksum(data.as_ref(), "extensible array block")?;
    let mut cursor = Cursor::new(data.as_ref());

    let sig = cursor.read_bytes(4)?;
    if sig != EAIB_SIGNATURE {
        return Err(Error::InvalidExtensibleArraySignature {
            context: "index block signature mismatch",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported extensible array index block version {}",
            version
        )));
    }

    let _client_id = cursor.read_u8()?;
    let _header_address = cursor.read_offset(offset_size)?;

    let inline = read_entries(
        &mut cursor,
        usize::from(header.idx_blk_elmts),
        params.is_filtered,
        offset_size,
        header.element_size,
    )?;

    let (direct_sblks, ndblk_addrs) = index_block_direct_blocks(header, sb_layout);
    let mut dblk_addrs = Vec::with_capacity(ndblk_addrs);
    for _ in 0..ndblk_addrs {
        dblk_addrs.push(cursor.read_offset(offset_size)?);
    }

    let nsblk_addrs = sb_layout.len().saturating_sub(direct_sblks);
    let mut sblk_addrs = Vec::with_capacity(nsblk_addrs);
    for _ in 0..nsblk_addrs {
        sblk_addrs.push(cursor.read_offset(offset_size)?);
    }

    Ok(IndexBlock {
        inline,
        dblk_addrs,
        sblk_addrs,
    })
}

/// A parsed secondary block.
struct SecondaryBlock {
    dblk_addrs: Vec<u64>,
    /// Page bitmap of paged data blocks (see `secondary_page_bitmap_bytes`).
    page_init: Vec<u8>,
}

/// Parse a secondary block.
fn parse_secondary_block(
    data: &[u8],
    address: u64,
    num_dblk_addrs: usize,
    offset_size: u8,
    sizeof_nelmts: usize,
    page_bitmap_bytes: usize,
) -> Result<SecondaryBlock> {
    let mut cursor = Cursor::new(data);
    cursor.set_position(address);

    let sig = cursor.read_bytes(4)?;
    if sig != EASB_SIGNATURE {
        return Err(Error::InvalidExtensibleArraySignature {
            context: "secondary block signature mismatch",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported extensible array secondary block version {}",
            version
        )));
    }

    let _client_id = cursor.read_u8()?;
    let _header_address = cursor.read_offset(offset_size)?;
    cursor.skip(sizeof_nelmts)?;

    // Per HDF5 spec III.H "Extensible Array Secondary Block", the secondary
    // block holds the page initialization bitmap when data blocks are paged.
    let page_init = cursor.read_bytes(page_bitmap_bytes)?.to_vec();

    let mut dblk_addrs = Vec::with_capacity(num_dblk_addrs);
    for _ in 0..num_dblk_addrs {
        dblk_addrs.push(cursor.read_offset(offset_size)?);
    }

    let covered = span(data, address, cursor.position())?;
    let stored = cursor.read_u32_le()?;
    verify_checksum(covered, stored)?;

    Ok(SecondaryBlock {
        dblk_addrs,
        page_init,
    })
}

struct SecondaryBlockSpec {
    address: u64,
    num_dblk_addrs: usize,
    page_bitmap_bytes: usize,
    read_len: usize,
}

fn secondary_block_spec(
    address: u64,
    elmts_per_dblk: u64,
    num_dblks: u64,
    params: &EaParams,
) -> Result<SecondaryBlockSpec> {
    let num_dblk_addrs = checked_usize_from_u64(
        num_dblks,
        "extensible array secondary block data block count",
    )?;
    let page_bitmap_bytes = secondary_page_bitmap_bytes(
        data_block_pages(params.page_nelmts, elmts_per_dblk)?,
        num_dblks,
    )?;
    let read_len = secondary_block_len(
        num_dblk_addrs,
        params.offset_size,
        params.sizeof_nelmts,
        page_bitmap_bytes,
    )?;
    Ok(SecondaryBlockSpec {
        address,
        num_dblk_addrs,
        page_bitmap_bytes,
        read_len,
    })
}

fn read_secondary_blocks_batched(
    storage: &dyn Storage,
    specs: &[SecondaryBlockSpec],
    params: &EaParams,
) -> Result<Vec<SecondaryBlock>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let ranges: Vec<(u64, usize)> = specs.iter().map(|s| (s.address, s.read_len)).collect();
    let mut parsed = Vec::with_capacity(specs.len());
    for_each_metadata_batch_window(
        storage,
        &ranges,
        MAX_EA_BATCH_BYTES,
        "extensible array secondary block",
        |start, end, batch| {
            let window_len = end.saturating_sub(start);
            for local_idx in 0..window_len {
                let bytes = batch.slice(local_idx).ok_or_else(|| {
                    Error::InvalidData(
                        "extensible array secondary block slice out of bounds".into(),
                    )
                })?;
                let spec_idx = checked_add_usize(start, local_idx, "secondary block index")?;
                let spec = specs.get(spec_idx).ok_or_else(|| {
                    Error::InvalidData(
                        "extensible array secondary block index out of bounds".into(),
                    )
                })?;
                parsed.push(parse_secondary_block(
                    bytes,
                    0,
                    spec.num_dblk_addrs,
                    params.offset_size,
                    params.sizeof_nelmts,
                    spec.page_bitmap_bytes,
                )?);
            }
            Ok(())
        },
    )?;
    Ok(parsed)
}

/// Verified bytes of data block parts read so far, keyed by block address and
/// page (`None` for a whole unpaged block, or for the prefix of a paged one).
type VerifiedBlocks = BTreeMap<(u64, Option<usize>), Vec<u8>>;

/// Check a block's signature and version.
fn check_block_prefix(
    bytes: &[u8],
    signature: [u8; 4],
    context: &'static str,
    what: &str,
) -> Result<()> {
    let mut cursor = Cursor::new(bytes);
    if cursor.read_bytes(4)? != signature {
        return Err(Error::InvalidExtensibleArraySignature { context });
    }
    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported extensible array {what} version {version}"
        )));
    }
    Ok(())
}

/// Byte length of a data block's head (whole block when unpaged, or prefix + checksum
/// when paged) and the length of its prefix.
fn data_block_head_len(num_entries: u64, params: &EaParams) -> Result<(usize, usize)> {
    let prefix_len = ea_block_header_len(params.offset_size, params.sizeof_nelmts)?;
    let len = if data_block_pages(params.page_nelmts, num_entries)? == 0 {
        let entries = checked_mul_usize(
            checked_usize_from_u64(num_entries, "extensible array data block entries")?,
            usize::from(params.entry_size),
            "extensible array data block entry bytes",
        )?;
        let len = checked_add_usize(prefix_len, entries, "extensible array data block length")?;
        checked_add_usize(len, 4, "extensible array data block length")?
    } else {
        checked_add_usize(prefix_len, 4, "extensible array data block prefix length")?
    };
    Ok((len, prefix_len))
}

/// A data block's verified prefix (and, when it is not paged, all of it) and
/// the length of the prefix.
#[cfg(test)]
fn data_block_head<'a>(
    storage: &dyn Storage,
    cache: &'a mut VerifiedBlocks,
    block: &DataBlockRef<'_>,
    params: &EaParams,
) -> Result<(&'a [u8], usize)> {
    let (len, prefix_len) = data_block_head_len(block.num_entries, params)?;
    let bytes = match cache.entry((block.address, None)) {
        Entry::Occupied(entry) => entry.into_mut().as_slice(),
        Entry::Vacant(entry) => {
            let batch = read_metadata_range_batch(
                storage,
                &[(block.address, len)],
                "extensible array data block",
            )?;
            let slice = batch.slice(0).ok_or_else(|| {
                Error::InvalidData("extensible array data block slice out of bounds".into())
            })?;
            verify_trailing_checksum(slice, "extensible array block")?;
            entry.insert(slice.to_vec()).as_slice()
        }
    };
    check_block_prefix(
        bytes,
        EADB_SIGNATURE,
        "data block signature mismatch",
        "data block",
    )?;
    Ok((bytes, prefix_len))
}

/// File position of the first entry of page `page_idx` of a paged data block.
///
/// A data block of more than one page is its prefix and the prefix checksum,
/// followed by every page at a fixed stride (page entries and a checksum),
/// whether or not the page was ever written (`H5EA__lookup_elmt`).
fn data_block_page_position(
    address: u64,
    prefix_len: usize,
    page_idx: usize,
    params: &EaParams,
) -> Result<u64> {
    let page_size = data_block_page_size(params)?;
    let pages_offset = checked_mul_usize(
        page_idx,
        page_size,
        "extensible array data block page offset",
    )?;
    let offset = checked_add_usize(prefix_len, 4, "extensible array data block page offset")?;
    let offset = checked_add_usize(
        offset,
        pages_offset,
        "extensible array data block page offset",
    )?;
    checked_add_u64(
        address,
        checked_u64_from_usize(offset, "extensible array data block page offset")?,
        "extensible array data block page position",
    )
}

/// Bytes of one page of a paged data block: its entries and its checksum.
fn data_block_page_size(params: &EaParams) -> Result<usize> {
    let page_bytes = checked_mul_usize(
        params.page_nelmts,
        usize::from(params.entry_size),
        "extensible array data block page entry bytes",
    )?;
    checked_add_usize(page_bytes, 4, "extensible array data block page size")
}

/// Whether page `page_idx` of a paged data block was ever written.
fn data_block_page_initialized(page_init: Option<(&[u8], usize)>, page_idx: usize) -> Result<bool> {
    let Some((page_init, first_bit)) = page_init else {
        return Err(Error::InvalidData(
            "paged extensible array data block outside a secondary block".into(),
        ));
    };
    let bit = checked_add_usize(first_bit, page_idx, "extensible array page bitmap index")?;
    Ok(page_initialized(page_init, bit))
}

/// `count` entries from the start of `bytes`.
fn entries_from(bytes: &[u8], count: usize, params: &EaParams) -> Result<Vec<EaRawEntry>> {
    let mut cursor = Cursor::new(bytes);
    read_entries(
        &mut cursor,
        count,
        params.is_filtered,
        params.offset_size,
        params.entry_size,
    )
}

/// Extract entry `local_idx` from already-verified block/page bytes.
fn extract_verified_data_block_entry(
    verified: &VerifiedBlocks,
    block: &DataBlockRef<'_>,
    local_idx: usize,
    params: &EaParams,
) -> Result<Option<EaRawEntry>> {
    let entry_size = usize::from(params.entry_size);
    let prefix_len = ea_block_header_len(params.offset_size, params.sizeof_nelmts)?;
    let head = verified
        .get(&(block.address, None))
        .ok_or_else(|| Error::InvalidData("missing verified EA data block head".into()))?;

    if data_block_pages(params.page_nelmts, block.num_entries)? == 0 {
        let offset = checked_mul_usize(local_idx, entry_size, "EA entry offset")?;
        let offset = checked_add_usize(prefix_len, offset, "EA entry offset")?;
        let tail = head
            .get(offset..)
            .ok_or_else(|| Error::InvalidData("EA entry lies outside its data block".into()))?;
        return Ok(entries_from(tail, 1, params)?.pop());
    }

    let page_idx = local_idx
        .checked_div(params.page_nelmts)
        .ok_or_else(|| Error::InvalidData("extensible array page size is zero".into()))?;
    if !data_block_page_initialized(block.page_init, page_idx)? {
        return Ok(None);
    }
    let within = local_idx.checked_rem(params.page_nelmts).unwrap_or(0);
    let within_page = checked_mul_usize(within, entry_size, "EA page entry offset")?;
    let page = verified
        .get(&(block.address, Some(page_idx)))
        .ok_or_else(|| Error::InvalidData("missing verified EA data block page".into()))?;
    let tail = page
        .get(within_page..)
        .ok_or_else(|| Error::InvalidData("EA entry lies outside its page".into()))?;
    Ok(entries_from(tail, 1, params)?.pop())
}

/// How the chunk index numbers a dataset's chunks (`H5D__earray_idx_get_addr`):
/// row-major over the chunk counts at the maximum dimensions, with the
/// unlimited dimension moved to the front.
#[derive(Debug)]
struct ChunkNumbering {
    /// Dimensions in numbering order: the unlimited one, then the others.
    order: Vec<usize>,
    /// Weight of each position of `order` in the element index.
    weights: Vec<u64>,
    /// Chunk count at the maximum size, per position of `order`.
    max_counts: Vec<u64>,
    /// Current chunk count per dimension.
    counts: Vec<u64>,
}

/// Check that `chunk_dims` describes chunks of a `rank`-dimensional dataset.
fn validate_chunk_dims(rank: usize, chunk_dims: &[u32]) -> Result<()> {
    if chunk_dims.len() != rank {
        return Err(Error::InvalidData(format!(
            "extensible array chunk rank {} does not match the dataset rank {rank}",
            chunk_dims.len()
        )));
    }
    if chunk_dims.contains(&0) {
        return Err(Error::InvalidData("chunk dimension has zero extent".into()));
    }
    Ok(())
}

impl ChunkNumbering {
    fn new(dataset_shape: &[u64], chunk_dims: &[u32], max_dims: Option<&[u64]>) -> Result<Self> {
        let ndim = dataset_shape.len();
        validate_chunk_dims(ndim, chunk_dims)?;
        let counts: Vec<u64> = dataset_shape
            .iter()
            .zip(chunk_dims)
            .map(|(&extent, &chunk)| extent.div_ceil(u64::from(chunk)))
            .collect();
        let max_dims = max_dims.filter(|max_dims| max_dims.len() == ndim);
        let unlimited = max_dims
            .and_then(|max_dims| max_dims.iter().position(|&dim| dim == UNLIMITED))
            .unwrap_or(0);
        let order: Vec<usize> = std::iter::once(unlimited)
            .chain((0..ndim).filter(|&dim| dim != unlimited))
            .take(ndim)
            .collect();
        let max_counts: Vec<u64> = order
            .iter()
            .map(|&dim| {
                let count = counts.get(dim).copied().unwrap_or(0);
                match (
                    max_dims.and_then(|max_dims| max_dims.get(dim)),
                    chunk_dims.get(dim),
                ) {
                    (Some(&max), Some(&chunk)) if max != UNLIMITED => {
                        max.div_ceil(u64::from(chunk)).max(count)
                    }
                    _ => count,
                }
            })
            .collect();
        // The weight of a position is the product of the later chunk counts.
        // The leading position's count is never multiplied into a weight, so
        // only products needed for `weights` must fit in `u64`.
        let mut weights = Vec::with_capacity(ndim);
        let mut weight = 1u64;
        for (rev_idx, &count) in max_counts.iter().rev().enumerate() {
            weights.push(weight);
            if rev_idx.saturating_add(1) < ndim {
                weight = weight.checked_mul(count).ok_or_else(|| {
                    Error::InvalidData(
                        "extensible array chunk stride weight exceeds u64 capacity".into(),
                    )
                })?;
            }
        }
        weights.reverse();
        Ok(ChunkNumbering {
            order,
            weights,
            max_counts,
            counts,
        })
    }

    /// Element index of the chunk at `chunk_indices` (per dimension).
    fn index(&self, chunk_indices: &[u64]) -> Result<u64> {
        self.order
            .iter()
            .zip(&self.weights)
            .try_fold(0u64, |index, (&dim, &weight)| {
                let chunk_index = chunk_indices.get(dim).copied().unwrap_or(0);
                let term = chunk_index.checked_mul(weight).ok_or_else(|| {
                    Error::InvalidData("extensible array chunk index overflows u64".into())
                })?;
                index.checked_add(term).ok_or_else(|| {
                    Error::InvalidData("extensible array chunk index overflows u64".into())
                })
            })
    }

    /// Chunk indices (per dimension) of element `index`, or `None` if that
    /// chunk lies outside the dataset's current extent.
    fn chunk_indices(&self, index: u64) -> Option<Vec<u64>> {
        let mut chunk_indices = vec![0u64; self.order.len()];
        for (pos, &dim) in self.order.iter().enumerate() {
            let mut chunk_index = index.checked_div(*self.weights.get(pos)?)?;
            if pos > 0 {
                chunk_index = chunk_index.checked_rem(*self.max_counts.get(pos)?)?;
            }
            if chunk_index >= *self.counts.get(dim)? {
                return None;
            }
            *chunk_indices.get_mut(dim)? = chunk_index;
        }
        Some(chunk_indices)
    }

    /// One past the largest element index of a chunk inside the extent.
    fn end(&self) -> Result<u64> {
        if self.counts.contains(&0) {
            return Ok(0);
        }
        let last: Vec<u64> = self
            .counts
            .iter()
            .map(|count| count.saturating_sub(1))
            .collect();
        self.index(&last)?
            .checked_add(1)
            .ok_or_else(|| Error::InvalidData("extensible array chunk index overflows u64".into()))
    }
}

/// Offsets (in elements) of the chunk at `chunk_indices`.
fn chunk_offsets(chunk_indices: &[u64], chunk_dims: &[u32]) -> Result<Vec<u64>> {
    chunk_indices
        .iter()
        .zip(chunk_dims)
        .map(|(&index, &chunk)| {
            index
                .checked_mul(u64::from(chunk))
                .ok_or_else(|| Error::InvalidData("chunk offset exceeds u64 capacity".into()))
        })
        .collect()
}

fn linear_target_offsets(
    numbering: &ChunkNumbering,
    chunk_dims: &[u32],
    chunk_bounds: (&[u64], &[u64]),
) -> Result<Vec<(u64, Vec<u64>)>> {
    let ndim = numbering.counts.len();
    if ndim == 0 {
        return Ok(vec![(0, Vec::new())]);
    }

    let (first_chunk, last_chunk) = chunk_bounds;
    if first_chunk.len() != ndim || last_chunk.len() != ndim {
        return Err(Error::InvalidData(
            "extensible array chunk bounds do not match the dataset rank".into(),
        ));
    }
    let mut targets = Vec::new();
    let mut chunk_indices = first_chunk.to_vec();
    loop {
        let offsets = chunk_offsets(&chunk_indices, chunk_dims)?;
        targets.push((numbering.index(&chunk_indices)?, offsets));

        if !advance_chunk_indices(&mut chunk_indices, first_chunk, last_chunk) {
            break;
        }
    }

    Ok(targets)
}

enum EaTargetLocation {
    Inline {
        inline_idx: usize,
        offsets: Vec<u64>,
    },
    Direct {
        dblk_addr: u64,
        elmts_per_dblk: u64,
        local_idx: usize,
        offsets: Vec<u64>,
    },
    Secondary {
        sec_cache_idx: usize,
        elmts_per_dblk: u64,
        dblk_idx: usize,
        local_idx: usize,
        offsets: Vec<u64>,
    },
}

/// Look up the entries at `targets` (element index, chunk offsets) using
/// level-grouped batched reads (secondary blocks, then data block heads & pages).
fn collect_extensible_array_chunk_entries_at_storage(
    storage: &dyn Storage,
    header: &EaHeader,
    sb_layout: &[(u64, u64)],
    params: &EaParams,
    targets: Vec<(u64, Vec<u64>)>,
) -> Result<Vec<ChunkEntry>> {
    let offset_size = params.offset_size;
    let index = read_index_block_storage(storage, header, sb_layout, params)?;
    let (direct_sblks, _) = index_block_direct_blocks(header, sb_layout);

    // Phase 1: map each target to its index/direct/secondary coordinates and
    // deduplicate all required secondary blocks.
    let mut resolved = Vec::with_capacity(targets.len());
    let mut needed_sec_specs: BTreeMap<usize, SecondaryBlockSpec> = BTreeMap::new();

    for (linear_idx, offsets) in targets {
        if let Some(inline_idx) = usize::try_from(linear_idx)
            .ok()
            .filter(|&idx| idx < index.inline.len())
        {
            resolved.push(EaTargetLocation::Inline {
                inline_idx,
                offsets,
            });
            continue;
        }

        let Some(mut relative_idx) = linear_idx.checked_sub(u64::from(header.idx_blk_elmts)) else {
            continue;
        };
        let mut sb_idx = None;
        for (candidate_idx, (elmts_per_dblk, num_dblks)) in sb_layout.iter().enumerate() {
            let capacity = elmts_per_dblk.saturating_mul(*num_dblks);
            if relative_idx < capacity {
                sb_idx = Some(candidate_idx);
                break;
            }
            relative_idx = relative_idx.saturating_sub(capacity);
        }

        let Some(sb_idx) = sb_idx else {
            continue;
        };
        let Some(&(elmts_per_dblk, num_dblks)) = sb_layout.get(sb_idx) else {
            continue;
        };
        let zero_block = || Error::InvalidData("extensible array data block is empty".into());
        let dblk_idx = checked_usize_from_u64(
            relative_idx
                .checked_div(elmts_per_dblk)
                .ok_or_else(zero_block)?,
            "extensible array data block index",
        )?;
        let local_idx = checked_usize_from_u64(
            relative_idx
                .checked_rem(elmts_per_dblk)
                .ok_or_else(zero_block)?,
            "extensible array data block element index",
        )?;

        if sb_idx < direct_sblks {
            let mut base = 0usize;
            for (_, earlier_dblks) in sb_layout.iter().take(sb_idx) {
                let earlier = checked_usize_from_u64(
                    *earlier_dblks,
                    "extensible array super block data block count",
                )?;
                base = checked_add_usize(base, earlier, "extensible array data block index")?;
            }
            let dblk_pos = checked_add_usize(base, dblk_idx, "extensible array data block index")?;
            let dblk_addr = index.dblk_addrs.get(dblk_pos).copied().unwrap_or(u64::MAX);
            if Cursor::is_undefined_offset(dblk_addr, offset_size) {
                continue;
            }
            resolved.push(EaTargetLocation::Direct {
                dblk_addr,
                elmts_per_dblk,
                local_idx,
                offsets,
            });
        } else {
            let sec_cache_idx = sb_idx.saturating_sub(direct_sblks);
            let Some(&sec_addr) = index.sblk_addrs.get(sec_cache_idx) else {
                continue;
            };
            if Cursor::is_undefined_offset(sec_addr, offset_size) {
                continue;
            }
            if let Entry::Vacant(entry) = needed_sec_specs.entry(sec_cache_idx) {
                entry.insert(secondary_block_spec(
                    sec_addr,
                    elmts_per_dblk,
                    num_dblks,
                    params,
                )?);
            }
            resolved.push(EaTargetLocation::Secondary {
                sec_cache_idx,
                elmts_per_dblk,
                dblk_idx,
                local_idx,
                offsets,
            });
        }
    }

    let sec_keys: Vec<usize> = needed_sec_specs.keys().copied().collect();
    let sec_specs: Vec<SecondaryBlockSpec> = needed_sec_specs.into_values().collect();
    let fetched_secondaries = read_secondary_blocks_batched(storage, &sec_specs, params)?;
    let secondary_blocks: BTreeMap<usize, SecondaryBlock> =
        sec_keys.into_iter().zip(fetched_secondaries).collect();

    // Phase 2: resolve all required data block heads (unpaged blocks + paged prefixes)
    // and initialized pages, deduplicate, and fetch them in one batched pass.
    let mut needed_ranges: BTreeMap<(u64, Option<usize>), (u64, usize)> = BTreeMap::new();
    for target in &resolved {
        match target {
            EaTargetLocation::Inline { .. } => {}
            EaTargetLocation::Direct {
                dblk_addr,
                elmts_per_dblk,
                ..
            } => {
                let (head_len, _) = data_block_head_len(*elmts_per_dblk, params)?;
                needed_ranges
                    .entry((*dblk_addr, None))
                    .or_insert((*dblk_addr, head_len));
            }
            EaTargetLocation::Secondary {
                sec_cache_idx,
                elmts_per_dblk,
                dblk_idx,
                local_idx,
                ..
            } => {
                let Some(secondary) = secondary_blocks.get(sec_cache_idx) else {
                    continue;
                };
                let dblk_addr = secondary
                    .dblk_addrs
                    .get(*dblk_idx)
                    .copied()
                    .unwrap_or(u64::MAX);
                if Cursor::is_undefined_offset(dblk_addr, offset_size) {
                    continue;
                }
                let (head_len, prefix_len) = data_block_head_len(*elmts_per_dblk, params)?;
                needed_ranges
                    .entry((dblk_addr, None))
                    .or_insert((dblk_addr, head_len));

                let pages = data_block_pages(params.page_nelmts, *elmts_per_dblk)?;
                if pages > 0 {
                    let page_idx = local_idx.checked_div(params.page_nelmts).ok_or_else(|| {
                        Error::InvalidData("extensible array page size is zero".into())
                    })?;
                    let first_page_bit =
                        checked_mul_usize(*dblk_idx, pages, "extensible array page bitmap index")?;
                    let page_init = Some((secondary.page_init.as_slice(), first_page_bit));
                    if data_block_page_initialized(page_init, page_idx)? {
                        let page_pos =
                            data_block_page_position(dblk_addr, prefix_len, page_idx, params)?;
                        let page_len = data_block_page_size(params)?;
                        needed_ranges
                            .entry((dblk_addr, Some(page_idx)))
                            .or_insert((page_pos, page_len));
                    }
                }
            }
        }
    }

    let range_keys: Vec<(u64, Option<usize>)> = needed_ranges.keys().copied().collect();
    let range_spans: Vec<(u64, usize)> = needed_ranges.into_values().collect();
    let mut verified = VerifiedBlocks::new();
    for_each_metadata_batch_window(
        storage,
        &range_spans,
        MAX_EA_BATCH_BYTES,
        "extensible array data block",
        |start, end, batch| {
            let window_len = end.saturating_sub(start);
            for local_idx in 0..window_len {
                let bytes = batch.slice(local_idx).ok_or_else(|| {
                    Error::InvalidData("extensible array data block slice out of bounds".into())
                })?;
                verify_trailing_checksum(bytes, "extensible array block")?;
                let key_idx = checked_add_usize(start, local_idx, "data block range index")?;
                let key = *range_keys.get(key_idx).ok_or_else(|| {
                    Error::InvalidData("extensible array data block key out of bounds".into())
                })?;
                if key.1.is_none() {
                    check_block_prefix(
                        bytes,
                        EADB_SIGNATURE,
                        "data block signature mismatch",
                        "data block",
                    )?;
                }
                verified.insert(key, bytes.to_vec());
            }
            Ok(())
        },
    )?;

    let mut entries = Vec::new();
    for target in resolved {
        let (raw_addr, raw_size, raw_filter_mask, offsets) = match target {
            EaTargetLocation::Inline {
                inline_idx,
                offsets,
            } => {
                let Some(raw) = index.inline.get(inline_idx) else {
                    continue;
                };
                (raw.address, raw.chunk_size, raw.filter_mask, offsets)
            }
            EaTargetLocation::Direct {
                dblk_addr,
                elmts_per_dblk,
                local_idx,
                offsets,
            } => {
                let block = DataBlockRef {
                    address: dblk_addr,
                    num_entries: elmts_per_dblk,
                    page_init: None,
                };
                let Some(raw) =
                    extract_verified_data_block_entry(&verified, &block, local_idx, params)?
                else {
                    continue;
                };
                (raw.address, raw.chunk_size, raw.filter_mask, offsets)
            }
            EaTargetLocation::Secondary {
                sec_cache_idx,
                elmts_per_dblk,
                dblk_idx,
                local_idx,
                offsets,
            } => {
                let Some(secondary) = secondary_blocks.get(&sec_cache_idx) else {
                    continue;
                };
                let dblk_addr = secondary
                    .dblk_addrs
                    .get(dblk_idx)
                    .copied()
                    .unwrap_or(u64::MAX);
                if Cursor::is_undefined_offset(dblk_addr, offset_size) {
                    continue;
                }
                let first_page_bit = checked_mul_usize(
                    dblk_idx,
                    data_block_pages(params.page_nelmts, elmts_per_dblk)?,
                    "extensible array page bitmap index",
                )?;
                let block = DataBlockRef {
                    address: dblk_addr,
                    num_entries: elmts_per_dblk,
                    page_init: Some((secondary.page_init.as_slice(), first_page_bit)),
                };
                let Some(raw) =
                    extract_verified_data_block_entry(&verified, &block, local_idx, params)?
                else {
                    continue;
                };
                (raw.address, raw.chunk_size, raw.filter_mask, offsets)
            }
        };

        if Cursor::is_undefined_offset(raw_addr, offset_size) {
            continue;
        }

        entries.push(ChunkEntry {
            address: raw_addr,
            size: raw_size,
            filter_mask: raw_filter_mask,
            offsets,
        });
    }

    Ok(entries)
}

/// In-memory bytes viewed as storage.
struct SliceStorage<'a>(&'a [u8]);

impl Storage for SliceStorage<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        let start = usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
        let end = start
            .checked_add(len)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        if end > self.0.len() {
            return Err(Error::UnexpectedEof {
                offset,
                needed: len as u64,
                available: self.len().saturating_sub(offset),
            });
        }
        let bytes = self
            .0
            .get(start..end)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        Ok(StorageBuffer::from_vec(bytes.to_vec()))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
        let end = start
            .checked_add(dst.len())
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        if end > self.0.len() {
            return Err(Error::UnexpectedEof {
                offset,
                needed: dst.len() as u64,
                available: self.len().saturating_sub(offset),
            });
        }
        let bytes = self
            .0
            .get(start..end)
            .ok_or(Error::OffsetOutOfBounds(offset))?;
        dst.copy_from_slice(bytes);
        Ok(())
    }
}

/// Collect chunk entries from an Extensible Array index.
///
/// Walks the EAHD → EAIB → (EADB / EASB → EADB) hierarchy and converts
/// linear entry indices to multi-dimensional chunk offsets. `max_dims` are
/// the dataspace's maximum dimensions: libhdf5 numbers the chunks over them,
/// with the unlimited dimension first. Without them the current dimensions
/// are used, which is right only for a first unlimited dimension whose other
/// dimensions are at their maximum.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the public chunk-index collection API shared with the other index types"
)]
pub fn collect_extensible_array_chunk_entries(
    data: &[u8],
    header_address: u64,
    offset_size: u8,
    length_size: u8,
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<ChunkEntry>> {
    collect_extensible_array_chunk_entries_storage(
        &SliceStorage(data),
        header_address,
        offset_size,
        length_size,
        dataset_shape,
        max_dims,
        chunk_dims,
        chunk_bounds,
    )
}

/// Collect the entries of the chunks in `set` from an Extensible Array
/// index, reading only the blocks that hold their entries.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the public chunk-index collection API shared with the other index types"
)]
pub(crate) fn collect_extensible_array_chunk_entries_in_set_storage(
    storage: &dyn Storage,
    header_address: u64,
    offset_size: u8,
    length_size: u8,
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    set: &ChunkSet,
) -> Result<Vec<ChunkEntry>> {
    let header = parse_header_storage(storage, header_address, offset_size, length_size)?;
    if Cursor::is_undefined_offset(header.index_block_address, offset_size)
        || set.rank() != dataset_shape.len()
    {
        return Ok(Vec::new());
    }
    let sb_layout = compute_super_block_layout(&header)?;
    let params = EaParams {
        is_filtered: header.client_id == 1,
        offset_size,
        entry_size: header.element_size,
        sizeof_nelmts: usize::from(header.max_nelmts_bits).div_ceil(8),
        page_nelmts: ea_page_nelmts(header.max_dblk_page_nelmts_bits)?,
    };
    let numbering = ChunkNumbering::new(dataset_shape, chunk_dims, max_dims)?;
    let targets = set
        .chunks()
        .filter(|chunk_indices| {
            chunk_indices
                .iter()
                .zip(&numbering.counts)
                .all(|(index, count)| index < count)
        })
        .map(|chunk_indices| {
            let offsets = chunk_offsets(&chunk_indices, chunk_dims)?;
            Ok((numbering.index(&chunk_indices)?, offsets))
        })
        .collect::<Result<Vec<_>>>()?;
    collect_extensible_array_chunk_entries_at_storage(
        storage, &header, &sb_layout, &params, targets,
    )
}

/// Collect chunk entries from an Extensible Array index using random-access
/// storage. See [`collect_extensible_array_chunk_entries`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the public chunk-index collection API shared with the other index types"
)]
pub fn collect_extensible_array_chunk_entries_storage(
    storage: &dyn Storage,
    header_address: u64,
    offset_size: u8,
    length_size: u8,
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<ChunkEntry>> {
    let header = parse_header_storage(storage, header_address, offset_size, length_size)?;

    if Cursor::is_undefined_offset(header.index_block_address, offset_size) {
        return Ok(Vec::new());
    }

    let sb_layout = compute_super_block_layout(&header)?;
    let params = EaParams {
        is_filtered: header.client_id == 1,
        offset_size,
        entry_size: header.element_size,
        sizeof_nelmts: usize::from(header.max_nelmts_bits).div_ceil(8),
        page_nelmts: ea_page_nelmts(header.max_dblk_page_nelmts_bits)?,
    };

    let numbering = ChunkNumbering::new(dataset_shape, chunk_dims, max_dims)?;
    if let Some(bounds) = chunk_bounds {
        let targets = linear_target_offsets(&numbering, chunk_dims, bounds)?;
        return collect_extensible_array_chunk_entries_at_storage(
            storage, &header, &sb_layout, &params, targets,
        );
    }

    // Entries past the last chunk inside the extent are not read.
    let num_chunks = numbering.end()?;

    let index = read_index_block_storage(storage, &header, &sb_layout, &params)?;
    let (direct_sblks, _) = index_block_direct_blocks(&header, &sb_layout);

    // (element index, entry) of every entry read, in element order.
    let mut all_entries: Vec<(u64, EaRawEntry)> = index
        .inline
        .into_iter()
        .enumerate()
        .map(|(idx, raw)| (idx as u64, raw))
        .collect();

    // Element index of the next data block's first entry.
    enum FullScanSuperBlock {
        Direct {
            elmts_per_dblk: u64,
            blocks: Vec<(u64, u64)>,
        },
        Secondary {
            sec_batch_idx: usize,
            elmts_per_dblk: u64,
            start_offset: u64,
        },
    }

    enum EaScanReadTask {
        UnpagedBlock {
            address: u64,
            len: usize,
            prefix_len: usize,
            dblk_start: u64,
            count: usize,
        },
        PagedHead {
            address: u64,
            len: usize,
        },
        Page {
            address: u64,
            len: usize,
            first_linear_idx: u64,
            count: usize,
        },
    }

    let mut dblk_start = u64::from(header.idx_blk_elmts);
    let mut direct_dblk_addrs = index.dblk_addrs.iter().copied();
    let mut planned_sblks = Vec::new();
    let mut sec_specs = Vec::new();

    for (sb_idx, &(elmts_per_dblk, num_dblks)) in sb_layout.iter().enumerate() {
        if dblk_start >= num_chunks {
            break;
        }

        if sb_idx < direct_sblks {
            let mut blocks = Vec::new();
            for _ in 0..num_dblks {
                if dblk_start >= num_chunks {
                    break;
                }
                let dblk_addr = direct_dblk_addrs.next().unwrap_or(u64::MAX);
                if !Cursor::is_undefined_offset(dblk_addr, offset_size) {
                    blocks.push((dblk_addr, dblk_start));
                }
                dblk_start = dblk_start.saturating_add(elmts_per_dblk);
            }
            if !blocks.is_empty() {
                planned_sblks.push(FullScanSuperBlock::Direct {
                    elmts_per_dblk,
                    blocks,
                });
            }
            continue;
        }

        let sec_addr = index
            .sblk_addrs
            .get(sb_idx.saturating_sub(direct_sblks))
            .copied()
            .unwrap_or(u64::MAX);
        if Cursor::is_undefined_offset(sec_addr, offset_size) {
            dblk_start = dblk_start.saturating_add(elmts_per_dblk.saturating_mul(num_dblks));
            continue;
        }

        let sec_batch_idx = sec_specs.len();
        sec_specs.push(secondary_block_spec(
            sec_addr,
            elmts_per_dblk,
            num_dblks,
            &params,
        )?);
        planned_sblks.push(FullScanSuperBlock::Secondary {
            sec_batch_idx,
            elmts_per_dblk,
            start_offset: dblk_start,
        });
        dblk_start = dblk_start.saturating_add(elmts_per_dblk.saturating_mul(num_dblks));
    }

    // Phase 1: fetch all defined secondary blocks within `num_chunks` in bounded batches.
    let secondaries = read_secondary_blocks_batched(storage, &sec_specs, &params)?;

    // Phase 2: plan all direct/secondary data block heads and initialized pages in element order.
    let mut tasks = Vec::new();
    let mut push_data_block_tasks = |dblk_addr: u64,
                                     elmts_per_dblk: u64,
                                     block_start: u64,
                                     page_init: Option<(&[u8], usize)>|
     -> Result<()> {
        if Cursor::is_undefined_offset(dblk_addr, offset_size) {
            return Ok(());
        }
        let count = checked_usize_from_u64(
            elmts_per_dblk.min(num_chunks.saturating_sub(block_start)),
            "extensible array data block element count",
        )?;
        let (head_len, prefix_len) = data_block_head_len(elmts_per_dblk, &params)?;
        if data_block_pages(params.page_nelmts, elmts_per_dblk)? == 0 {
            tasks.push(EaScanReadTask::UnpagedBlock {
                address: dblk_addr,
                len: head_len,
                prefix_len,
                dblk_start: block_start,
                count,
            });
            return Ok(());
        }

        tasks.push(EaScanReadTask::PagedHead {
            address: dblk_addr,
            len: head_len,
        });
        let page_size = data_block_page_size(&params)?;
        for page_idx in 0..count.div_ceil(params.page_nelmts) {
            if !data_block_page_initialized(page_init, page_idx)? {
                continue;
            }
            let first = checked_mul_usize(page_idx, params.page_nelmts, "EA page element index")?;
            let in_page = params.page_nelmts.min(count.saturating_sub(first));
            let page_pos = data_block_page_position(dblk_addr, prefix_len, page_idx, &params)?;
            let first_u64 = u64::try_from(first).unwrap_or(u64::MAX);
            tasks.push(EaScanReadTask::Page {
                address: page_pos,
                len: page_size,
                first_linear_idx: block_start.saturating_add(first_u64),
                count: in_page,
            });
        }
        Ok(())
    };

    for planned in planned_sblks {
        match planned {
            FullScanSuperBlock::Direct {
                elmts_per_dblk,
                blocks,
            } => {
                for (dblk_addr, block_start) in blocks {
                    push_data_block_tasks(dblk_addr, elmts_per_dblk, block_start, None)?;
                }
            }
            FullScanSuperBlock::Secondary {
                sec_batch_idx,
                elmts_per_dblk,
                start_offset,
            } => {
                let secondary = secondaries.get(sec_batch_idx).ok_or_else(|| {
                    Error::InvalidData(
                        "extensible array secondary block index out of bounds".into(),
                    )
                })?;
                let pages_per_dblk = data_block_pages(params.page_nelmts, elmts_per_dblk)?;
                let mut block_start = start_offset;
                for (dblk_idx, &dblk_addr) in secondary.dblk_addrs.iter().enumerate() {
                    if block_start >= num_chunks {
                        break;
                    }
                    let first_bit = checked_mul_usize(
                        dblk_idx,
                        pages_per_dblk,
                        "extensible array page bitmap index",
                    )?;
                    push_data_block_tasks(
                        dblk_addr,
                        elmts_per_dblk,
                        block_start,
                        Some((secondary.page_init.as_slice(), first_bit)),
                    )?;
                    block_start = block_start.saturating_add(elmts_per_dblk);
                }
            }
        }
    }

    let task_ranges: Vec<(u64, usize)> = tasks
        .iter()
        .map(|task| match *task {
            EaScanReadTask::UnpagedBlock { address, len, .. }
            | EaScanReadTask::PagedHead { address, len }
            | EaScanReadTask::Page { address, len, .. } => (address, len),
        })
        .collect();

    for_each_metadata_batch_window(
        storage,
        &task_ranges,
        MAX_EA_BATCH_BYTES,
        "extensible array data block",
        |start, end, batch| {
            let window_len = end.saturating_sub(start);
            for local_idx in 0..window_len {
                let bytes = batch.slice(local_idx).ok_or_else(|| {
                    Error::InvalidData("extensible array data block slice out of bounds".into())
                })?;
                verify_trailing_checksum(bytes, "extensible array block")?;
                let task_idx = checked_add_usize(start, local_idx, "data block task index")?;
                let task = tasks.get(task_idx).ok_or_else(|| {
                    Error::InvalidData("extensible array data block task out of bounds".into())
                })?;
                match *task {
                    EaScanReadTask::UnpagedBlock {
                        prefix_len,
                        dblk_start: block_start,
                        count,
                        ..
                    } => {
                        check_block_prefix(
                            bytes,
                            EADB_SIGNATURE,
                            "data block signature mismatch",
                            "data block",
                        )?;
                        let tail = bytes.get(prefix_len..).ok_or_else(|| {
                            Error::InvalidData("EA data block is shorter than its prefix".into())
                        })?;
                        for (i, raw) in entries_from(tail, count, &params)?.into_iter().enumerate()
                        {
                            let i_u64 = u64::try_from(i).unwrap_or(u64::MAX);
                            all_entries.push((block_start.saturating_add(i_u64), raw));
                        }
                    }
                    EaScanReadTask::PagedHead { .. } => {
                        check_block_prefix(
                            bytes,
                            EADB_SIGNATURE,
                            "data block signature mismatch",
                            "data block",
                        )?;
                    }
                    EaScanReadTask::Page {
                        first_linear_idx,
                        count,
                        ..
                    } => {
                        for (i, raw) in entries_from(bytes, count, &params)?.into_iter().enumerate()
                        {
                            let i_u64 = u64::try_from(i).unwrap_or(u64::MAX);
                            all_entries.push((first_linear_idx.saturating_add(i_u64), raw));
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    let mut entries = Vec::new();
    for (linear_idx, raw) in all_entries {
        if linear_idx >= num_chunks || Cursor::is_undefined_offset(raw.address, offset_size) {
            continue;
        }
        // Entries of chunks outside the extent (along a dimension below its
        // maximum) are skipped.
        let Some(chunk_indices) = numbering.chunk_indices(linear_idx) else {
            continue;
        };
        let offsets = chunk_offsets(&chunk_indices, chunk_dims)?;

        entries.push(ChunkEntry {
            address: raw.address,
            size: raw.chunk_size,
            filter_mask: raw.filter_mask,
            offsets,
        });
    }

    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{Storage, StorageBuffer};
    use std::sync::Mutex;

    const TEST_OFFSET_SIZE: u8 = 8;
    const TEST_LENGTH_SIZE: u8 = 8;
    const TEST_HEADER_ADDR: u64 = 0;
    const TEST_INDEX_ADDR: u64 = 128;
    const TEST_DIRECT_DATA_BLOCK_ADDR: u64 = 256;
    const TEST_SECONDARY_ADDR: u64 = 512;
    const TEST_DATA_BLOCK_ADDR: u64 = 576;
    const TEST_PAGED_SECONDARY_ADDR: u64 = 640;
    const TEST_PAGED_DATA_BLOCK_ADDRS: [u64; 2] = [768, 896];
    /// Elements of the test array that are set; element `i` points at
    /// `0x1000 + i`. See `storage_fixture` for the layout.
    const TEST_SET_ELEMENTS: [u64; 15] = [0, 1, 2, 7, 8, 9, 10, 19, 20, 21, 22, 23, 24, 25, 26];

    struct RecordingStorage {
        data: Vec<u8>,
        ranges: Mutex<Vec<(u64, usize)>>,
    }

    impl RecordingStorage {
        fn new(data: Vec<u8>) -> Self {
            Self {
                data,
                ranges: Mutex::new(Vec::new()),
            }
        }

        fn ranges(&self) -> Vec<(u64, usize)> {
            self.ranges.lock().unwrap().clone()
        }

        fn clear_ranges(&self) {
            self.ranges.lock().unwrap().clear();
        }
    }

    impl Storage for RecordingStorage {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
            let start = usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
            let end = start.checked_add(len).ok_or(Error::UnexpectedEof {
                offset,
                needed: len as u64,
                available: self.data.len().saturating_sub(start) as u64,
            })?;
            if end > self.data.len() {
                return Err(Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: self.data.len().saturating_sub(start) as u64,
                });
            }
            self.ranges.lock().unwrap().push((offset, len));
            Ok(StorageBuffer::from_vec(self.data[start..end].to_vec()))
        }
    }

    fn put(data: &mut [u8], offset: u64, bytes: &[u8]) {
        let start = offset as usize;
        data[start..start + bytes.len()].copy_from_slice(bytes);
    }

    fn push_u64(buf: &mut Vec<u8>, value: u64) {
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_offset(buf: &mut Vec<u8>, value: u64) {
        push_u64(buf, value);
    }

    /// Append the checksum of everything in `buf`.
    fn seal(mut buf: Vec<u8>) -> Vec<u8> {
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    fn block_prefix(signature: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&signature);
        buf.push(0); // version
        buf.push(0); // client id
        push_offset(&mut buf, TEST_HEADER_ADDR);
        buf
    }

    /// An unfiltered array of 8-byte addresses with the creation parameters
    /// below. Its super blocks (u: data blocks x elements) are 0: 1 x 2,
    /// 1: 1 x 4, 2: 2 x 4, 3: 2 x 8, ...; the index block holds element 0 and
    /// points directly to the data blocks of super blocks 0 and 1; super
    /// blocks 3 and later have data blocks of two 4-element pages.
    fn ea_header_bytes(nelmts: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&EAHD_SIGNATURE);
        buf.push(0); // version
        buf.push(0); // unfiltered raw chunk client
        buf.push(8); // element size: address only
        buf.push(8); // max_nelmts_bits, so sizeof_nelmts is 1 and there are 8 super blocks
        buf.push(1); // inline elements
        buf.push(2); // minimum data block elements
        buf.push(2); // minimum secondary block data pointers
        buf.push(2); // data block pages of 4 elements
        for value in [0, 0, 0, 0, 0, nelmts] {
            push_u64(&mut buf, value);
        }
        push_offset(&mut buf, TEST_INDEX_ADDR);
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    fn index_block_bytes() -> Vec<u8> {
        let mut buf = block_prefix(EAIB_SIGNATURE);
        push_offset(&mut buf, 0x1000); // element 0
        push_offset(&mut buf, TEST_DIRECT_DATA_BLOCK_ADDR); // super block 0: elements 1-2
        push_offset(&mut buf, u64::MAX); // super block 1: elements 3-6, unset
        push_offset(&mut buf, TEST_SECONDARY_ADDR); // super block 2: elements 7-14
        push_offset(&mut buf, TEST_PAGED_SECONDARY_ADDR); // super block 3: elements 15-30
        for _ in 4..8 {
            push_offset(&mut buf, u64::MAX); // super blocks 4-7
        }
        seal(buf)
    }

    fn data_block_bytes(entries: &[u64]) -> Vec<u8> {
        let mut buf = block_prefix(EADB_SIGNATURE);
        buf.push(0); // block offset, sizeof_nelmts = 1
        for &entry in entries {
            push_offset(&mut buf, entry);
        }
        seal(buf)
    }

    fn secondary_block_bytes(page_init: &[u8], dblk_addrs: &[u64]) -> Vec<u8> {
        let mut buf = block_prefix(EASB_SIGNATURE);
        buf.push(0); // block offset, sizeof_nelmts = 1
        buf.extend_from_slice(page_init);
        for &addr in dblk_addrs {
            push_offset(&mut buf, addr);
        }
        seal(buf)
    }

    /// A paged data block: prefix, prefix checksum, then two pages of four
    /// entries and a checksum each. Unwritten pages are filled with garbage.
    fn paged_data_block_bytes(pages: [Option<u64>; 2]) -> Vec<u8> {
        let mut buf = block_prefix(EADB_SIGNATURE);
        buf.push(0); // block offset, sizeof_nelmts = 1
        let mut buf = seal(buf);
        for page in pages {
            let mut bytes = Vec::new();
            for i in 0..4 {
                push_offset(&mut bytes, page.map_or(0xdead, |first| first + i));
            }
            buf.extend_from_slice(&seal(bytes));
        }
        buf
    }

    fn storage_fixture() -> RecordingStorage {
        let mut data = vec![0u8; 4096];
        put(&mut data, TEST_HEADER_ADDR, &ea_header_bytes(31));
        put(&mut data, TEST_INDEX_ADDR, &index_block_bytes());
        put(
            &mut data,
            TEST_DIRECT_DATA_BLOCK_ADDR,
            &data_block_bytes(&[0x1001, 0x1002]),
        );
        // Super block 2: elements 7-10 set, 11-14 in an unset data block.
        put(
            &mut data,
            TEST_SECONDARY_ADDR,
            &secondary_block_bytes(&[], &[TEST_DATA_BLOCK_ADDR, u64::MAX]),
        );
        put(
            &mut data,
            TEST_DATA_BLOCK_ADDR,
            &data_block_bytes(&[0x1007, 0x1008, 0x1009, 0x100a]),
        );
        // Super block 3: page bits 0-1 belong to the first data block (elements
        // 15-22), bits 2-3 to the second (23-30). Only the first data block's
        // second page (19-22) and the second data block's first page (23-26)
        // were written: bits 1 and 2, most significant bit first.
        put(
            &mut data,
            TEST_PAGED_SECONDARY_ADDR,
            &secondary_block_bytes(&[0b0110_0000, 0], &TEST_PAGED_DATA_BLOCK_ADDRS),
        );
        put(
            &mut data,
            TEST_PAGED_DATA_BLOCK_ADDRS[0],
            &paged_data_block_bytes([None, Some(0x1013)]),
        );
        put(
            &mut data,
            TEST_PAGED_DATA_BLOCK_ADDRS[1],
            &paged_data_block_bytes([Some(0x1017), None]),
        );
        RecordingStorage::new(data)
    }

    fn entry_addresses(entries: &[ChunkEntry]) -> Vec<(u64, u64)> {
        entries
            .iter()
            .map(|entry| (entry.offsets[0], entry.address))
            .collect()
    }

    fn expected_addresses() -> Vec<(u64, u64)> {
        TEST_SET_ELEMENTS
            .iter()
            .map(|&idx| (idx, 0x1000 + idx))
            .collect()
    }

    #[test]
    fn chunk_numbering_follows_libhdf5() {
        const U: u64 = UNLIMITED;
        // First unlimited dimension, the other at its maximum: row-major.
        let n = ChunkNumbering::new(&[5, 8], &[2, 4], Some(&[U, 8])).unwrap();
        assert_eq!(n.index(&[2, 1]).unwrap(), 5);
        assert_eq!(n.end().unwrap(), 6);
        // A larger maximum widens every row: 4 chunks per row, 2 in the extent.
        let n = ChunkNumbering::new(&[5, 8], &[2, 4], Some(&[U, 16])).unwrap();
        assert_eq!(n.index(&[1, 1]).unwrap(), 5);
        assert_eq!(n.chunk_indices(5), Some(vec![1, 1]));
        assert_eq!(n.chunk_indices(6), None);
        assert_eq!(n.end().unwrap(), 10);
        // Unlimited last: numbered as if it were first.
        let n = ChunkNumbering::new(&[8, 5], &[4, 2], Some(&[8, U])).unwrap();
        assert_eq!(n.index(&[1, 0]).unwrap(), 1);
        assert_eq!(n.index(&[0, 1]).unwrap(), 2);
        assert_eq!(n.chunk_indices(5), Some(vec![1, 2]));
        // Unlimited in the middle of three dimensions.
        let n = ChunkNumbering::new(&[2, 25, 3], &[1, 1, 3], Some(&[2, U, 3])).unwrap();
        assert_eq!(n.index(&[1, 3, 0]).unwrap(), 3 * 2 + 1);
        assert_eq!(n.end().unwrap(), 50);
        // Without maximum dimensions: the current ones, row-major.
        let n = ChunkNumbering::new(&[5, 8], &[2, 4], None).unwrap();
        assert_eq!(n.index(&[2, 1]).unwrap(), 5);
        // Round-trip inverse mapping holds for every in-extent coordinate.
        let n = ChunkNumbering::new(&[6, 10, 4], &[2, 5, 2], Some(&[12, U, 8])).unwrap();
        for a in 0..3 {
            for b in 0..2 {
                for c in 0..2 {
                    let coords = vec![a, b, c];
                    let linear = n.index(&coords).unwrap();
                    assert_eq!(n.chunk_indices(linear), Some(coords));
                }
            }
        }
    }

    #[test]
    fn chunk_numbering_rejects_u64_overflow() {
        // Unused max-extent overflow: max_counts = [10, 2^32, 2^33], counts = [2, 2, 2].
        let err =
            ChunkNumbering::new(&[2, 2, 2], &[1, 1, 1], Some(&[10, 1 << 32, 1 << 33])).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "{err:?}");

        // Active-extent overflow: dataset shape itself exceeds u64 stride weight.
        let err = ChunkNumbering::new(&[2, 1 << 32, 1 << 33], &[1, 1, 1], None).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "{err:?}");

        // Leading-dimension weight fits in u64 (2^33), while indexing past the
        // safe prefix or computing `end()` overflows u64.
        let n = ChunkNumbering::new(&[1 << 32, 2], &[1, 1], Some(&[1 << 32, 1 << 33])).unwrap();
        assert_eq!(n.index(&[1, 1]).unwrap(), (1 << 33) + 1);
        assert_eq!(n.chunk_indices((1 << 33) + 1), Some(vec![1, 1]));
        assert!(matches!(n.index(&[1 << 31, 0]), Err(Error::InvalidData(_))));
        assert!(matches!(n.end(), Err(Error::InvalidData(_))));
    }

    #[test]
    fn eahd_bad_signature() {
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(b"XXXX");
        let err = parse_header(&data, 0, 8, 8).unwrap_err();
        assert!(matches!(err, Error::InvalidExtensibleArraySignature { .. }));
    }

    #[test]
    fn super_block_layout_matches_libhdf5() {
        // The creation parameters libhdf5 uses for chunk indexes.
        let header = EaHeader {
            client_id: 0,
            element_size: 8,
            max_nelmts_bits: 32,
            idx_blk_elmts: 4,
            data_blk_min_elmts: 16,
            sec_blk_min_data_ptrs: 4,
            max_dblk_page_nelmts_bits: 10,
            _nelmts: 0,
            index_block_address: 0,
        };
        let layout = compute_super_block_layout(&header).unwrap();
        // 1 + 32 - log2(16) super blocks; super block u holds 2^(u/2) data
        // blocks of 2^((u+1)/2) * 16 elements.
        assert_eq!(layout.len(), 29);
        assert_eq!(
            &layout[..6],
            &[(16, 1), (32, 1), (32, 2), (64, 2), (64, 4), (128, 4)]
        );
        assert_eq!(layout[13], (2048, 64));
        // The index block points to the 6 data blocks of super blocks 0-3
        // (elements 4-243) and to the secondary blocks of the other 25.
        assert_eq!(index_block_direct_blocks(&header, &layout), (4, 6));
        let direct: u64 = layout[..4].iter().map(|(elmts, num)| elmts * num).sum();
        assert_eq!(direct, 240);
        assert_eq!(index_block_len(&header, &layout, 8).unwrap(), 298);
        // Data blocks of super block 13 are the first ones split into pages.
        assert_eq!(data_block_pages(1024, layout[12].0).unwrap(), 0);
        assert_eq!(data_block_pages(1024, layout[13].0).unwrap(), 2);
    }

    #[test]
    fn invalid_creation_parameters_are_errors() {
        let mut header = EaHeader {
            client_id: 0,
            element_size: 8,
            max_nelmts_bits: 32,
            idx_blk_elmts: 4,
            data_blk_min_elmts: 16,
            sec_blk_min_data_ptrs: 4,
            max_dblk_page_nelmts_bits: 10,
            _nelmts: 0,
            index_block_address: 0,
        };
        header.data_blk_min_elmts = 12;
        assert!(compute_super_block_layout(&header).is_err());
        header.data_blk_min_elmts = 16;
        header.sec_blk_min_data_ptrs = 0;
        assert!(compute_super_block_layout(&header).is_err());
        header.sec_blk_min_data_ptrs = 4;
        header.max_nelmts_bits = 3;
        assert!(compute_super_block_layout(&header).is_err());
        header.max_nelmts_bits = 65;
        assert!(compute_super_block_layout(&header).is_err());
    }

    #[test]
    fn full_scan_reads_direct_secondary_and_paged_data_blocks() {
        let storage = storage_fixture();

        let entries = collect_extensible_array_chunk_entries_storage(
            &storage,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(entry_addresses(&entries), expected_addresses());

        let entries = collect_extensible_array_chunk_entries(
            &storage.data,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(entry_addresses(&entries), expected_addresses());
    }

    #[test]
    fn bounded_scan_finds_each_element() {
        let storage = storage_fixture();

        for idx in 0..31u64 {
            let bounds = (&[idx][..], &[idx][..]);
            let expected: Vec<(u64, u64)> = if TEST_SET_ELEMENTS.contains(&idx) {
                vec![(idx, 0x1000 + idx)]
            } else {
                Vec::new()
            };

            let entries = collect_extensible_array_chunk_entries_storage(
                &storage,
                TEST_HEADER_ADDR,
                TEST_OFFSET_SIZE,
                TEST_LENGTH_SIZE,
                &[31],
                None,
                &[1],
                Some(bounds),
            )
            .unwrap();
            assert_eq!(entry_addresses(&entries), expected, "element {idx}");

            let entries = collect_extensible_array_chunk_entries(
                &storage.data,
                TEST_HEADER_ADDR,
                TEST_OFFSET_SIZE,
                TEST_LENGTH_SIZE,
                &[31],
                None,
                &[1],
                Some(bounds),
            )
            .unwrap();
            assert_eq!(entry_addresses(&entries), expected, "element {idx}");
        }
    }

    #[test]
    fn full_scan_stops_at_the_last_chunk() {
        let storage = storage_fixture();

        // Elements 9 and up are past the dataset's chunks: the paged super
        // block is never read.
        let entries = collect_extensible_array_chunk_entries_storage(
            &storage,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[9],
            None,
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(
            entry_addresses(&entries),
            vec![
                (0, 0x1000),
                (1, 0x1001),
                (2, 0x1002),
                (7, 0x1007),
                (8, 0x1008)
            ]
        );
        assert!(storage
            .ranges()
            .iter()
            .all(|(offset, _)| *offset < TEST_PAGED_SECONDARY_ADDR));
    }

    #[test]
    fn storage_scans_read_exact_block_lengths() {
        let storage = storage_fixture();

        collect_extensible_array_chunk_entries_storage(
            &storage,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();
        let ranges = storage.ranges();
        assert!(ranges.contains(&(TEST_HEADER_ADDR, 72)));
        // prefix 14 + 1 inline entry + 2 data block and 6 secondary block
        // addresses + checksum
        assert!(ranges.contains(&(TEST_INDEX_ADDR, 90)));
        // prefix 15 + 2 addresses + checksum; with a 2-byte page bitmap
        assert!(ranges.contains(&(TEST_SECONDARY_ADDR, 35)));
        assert!(ranges.contains(&(TEST_PAGED_SECONDARY_ADDR, 37)));
        // Only the written pages of paged data blocks: after the 15-byte
        // prefix and its checksum, pages of 4 entries and a checksum.
        // (verified against their checksums, so read whole).
        assert!(ranges.contains(&(TEST_PAGED_DATA_BLOCK_ADDRS[0] + 19 + 36, 36)));
        assert!(ranges.contains(&(TEST_PAGED_DATA_BLOCK_ADDRS[1] + 19, 36)));
        assert!(ranges.iter().all(|(_, len)| *len <= 90), "{ranges:?}");

        storage.clear_ranges();
        let entries = collect_extensible_array_chunk_entries_storage(
            &storage,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            Some((&[8], &[8])),
        )
        .unwrap();
        assert_eq!(entry_addresses(&entries), vec![(8, 0x1008)]);
        let ranges = storage.ranges();
        assert!(ranges.contains(&(TEST_INDEX_ADDR, 90)));
        assert!(ranges.contains(&(TEST_SECONDARY_ADDR, 35)));
        // The unpaged data block is read whole to verify its checksum:
        // prefix 15 + 4 entries + checksum.
        assert!(ranges.contains(&(TEST_DATA_BLOCK_ADDR, 15 + 32 + 4)));
        assert!(ranges.iter().all(|(_, len)| *len <= 90), "{ranges:?}");
    }

    fn scan(
        storage: &RecordingStorage,
        bounds: Option<(&[u64], &[u64])>,
    ) -> Result<Vec<ChunkEntry>> {
        collect_extensible_array_chunk_entries_storage(
            storage,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            bounds,
        )
    }

    fn flip_bit(storage: &mut RecordingStorage, offset: u64) {
        let index = usize::try_from(offset).unwrap();
        storage.data[index] ^= 0x01;
    }

    #[test]
    fn corrupted_blocks_fail_their_checksum() {
        // Header, index block, secondary block, unpaged data block, and the
        // prefix of a paged data block (each bit flip is covered by one).
        for (offset, bounds) in [
            (TEST_HEADER_ADDR + 20, None),
            (TEST_INDEX_ADDR + 15, None),
            (TEST_SECONDARY_ADDR + 16, None),
            (TEST_DATA_BLOCK_ADDR + 16, None),
            (TEST_PAGED_DATA_BLOCK_ADDRS[0] + 8, None),
            (TEST_INDEX_ADDR + 15, Some((&[8u64][..], &[8u64][..]))),
            (TEST_SECONDARY_ADDR + 16, Some((&[8u64][..], &[8u64][..]))),
            (TEST_DATA_BLOCK_ADDR + 16, Some((&[8u64][..], &[8u64][..]))),
        ] {
            let mut storage = storage_fixture();
            flip_bit(&mut storage, offset);
            let err = scan(&storage, bounds).unwrap_err();
            assert!(
                matches!(err, Error::ChecksumMismatch { .. }),
                "offset {offset}: {err:?}"
            );
        }
    }

    #[test]
    fn corrupted_active_page_fails_its_checksum() {
        // First data block of the paged super block: its second page holds
        // elements 19-22 and is the only written one.
        let page = TEST_PAGED_DATA_BLOCK_ADDRS[0] + 19 + 36;
        let mut storage = storage_fixture();
        flip_bit(&mut storage, page + 3);
        let err = scan(&storage, None).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");
        let err = scan(&storage, Some((&[20], &[20]))).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");
        // An element in an untouched block is unaffected.
        assert_eq!(
            entry_addresses(&scan(&storage, Some((&[8], &[8]))).unwrap()),
            vec![(8, 0x1008)]
        );
    }

    #[test]
    fn corrupted_unwritten_page_is_not_read() {
        // Garbage in a page that was never written is not an error.
        let mut storage = storage_fixture();
        flip_bit(&mut storage, TEST_PAGED_DATA_BLOCK_ADDRS[0] + 19 + 3);
        assert_eq!(
            entry_addresses(&scan(&storage, None).unwrap()),
            expected_addresses()
        );
    }

    #[test]
    fn chunk_dims_are_validated() {
        let storage = storage_fixture();
        for chunk_dims in [&[0u32][..], &[1, 1][..], &[][..]] {
            for bounds in [None, Some((&[8u64][..], &[8u64][..]))] {
                let err = collect_extensible_array_chunk_entries_storage(
                    &storage,
                    TEST_HEADER_ADDR,
                    TEST_OFFSET_SIZE,
                    TEST_LENGTH_SIZE,
                    &[31],
                    None,
                    chunk_dims,
                    bounds,
                )
                .unwrap_err();
                assert!(
                    matches!(err, Error::InvalidData(_)),
                    "{chunk_dims:?}: {err:?}"
                );
                let err = collect_extensible_array_chunk_entries(
                    &storage.data,
                    TEST_HEADER_ADDR,
                    TEST_OFFSET_SIZE,
                    TEST_LENGTH_SIZE,
                    &[31],
                    None,
                    chunk_dims,
                    bounds,
                )
                .unwrap_err();
                assert!(
                    matches!(err, Error::InvalidData(_)),
                    "{chunk_dims:?}: {err:?}"
                );
            }
        }
        // Bounds of the wrong rank are an error as well.
        let err = scan(&storage, Some((&[1, 2], &[1, 2]))).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "{err:?}");
    }

    #[test]
    fn rejects_invalid_element_size_and_checks_remaining_before_read() {
        for bad_elem_size in [0u8, 4u8] {
            let mut hdr = Vec::new();
            hdr.extend_from_slice(&EAHD_SIGNATURE);
            hdr.push(0); // version
            hdr.push(0); // client_id (unfiltered)
            hdr.push(bad_elem_size);
            hdr.push(4); // max_nelmts_bits
            hdr.push(0); // idx_blk_elmts
            hdr.push(2); // data_blk_min_elmts
            hdr.push(2); // sec_blk_min_data_ptrs
            hdr.push(0); // max_dblk_page_nelmts_bits
            hdr.extend_from_slice(&[0u8; 6 * 8]); // statistics
            hdr.extend_from_slice(&u64::MAX.to_le_bytes()); // index_block_address
            let csum = jenkins_lookup3(&hdr);
            hdr.extend_from_slice(&csum.to_le_bytes());
            assert!(parse_header(&hdr, 0, 8, 8).is_err());
        }

        // read_entries must reject count * entry_size > cursor.remaining() before advancing.
        let buf = [0u8; 8];
        let mut cursor = Cursor::new(&buf);
        assert!(read_entries(&mut cursor, 2, false, 8, 8).is_err());
        assert_eq!(cursor.position(), 0);
    }

    #[test]
    fn read_blocks_enforce_metadata_read_limit() {
        use crate::storage::RangeRequestStorage;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let called = Arc::new(AtomicBool::new(false));
        let called_cb = Arc::clone(&called);
        let storage = RangeRequestStorage::new(1 << 30, move |_off, len| {
            if len > (64 << 20) {
                called_cb.store(true, Ordering::SeqCst);
            }
            Ok(vec![0u8; len.min(64)])
        });
        let params = EaParams {
            is_filtered: false,
            offset_size: 8,
            entry_size: 8,
            sizeof_nelmts: 4,
            page_nelmts: 0,
        };
        let block = DataBlockRef {
            address: 0,
            num_entries: 32 << 20, // 256 MiB of 8-byte entries
            page_init: None,
        };
        let mut cache = VerifiedBlocks::new();
        let err = data_block_head(&storage, &mut cache, &block, &params).unwrap_err();
        assert!(matches!(err, Error::ResourceLimit(_)), "{err:?}");
        assert!(!called.load(Ordering::SeqCst));
    }

    struct SpyStorage {
        inner: crate::storage::BytesStorage,
        read_range_calls: Mutex<usize>,
        read_range_into_calls: Mutex<usize>,
        read_ranges_into_sizes: Mutex<Vec<usize>>,
    }

    impl SpyStorage {
        fn new(data: Vec<u8>) -> Self {
            Self {
                inner: crate::storage::BytesStorage::new(data),
                read_range_calls: Mutex::new(0),
                read_range_into_calls: Mutex::new(0),
                read_ranges_into_sizes: Mutex::new(Vec::new()),
            }
        }

        fn total_round_trips(&self) -> usize {
            *self.read_range_calls.lock().unwrap()
                + *self.read_range_into_calls.lock().unwrap()
                + self.read_ranges_into_sizes.lock().unwrap().len()
        }
    }

    impl Storage for SpyStorage {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
            *self.read_range_calls.lock().unwrap() += 1;
            self.inner.read_range(offset, len)
        }

        fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            *self.read_range_into_calls.lock().unwrap() += 1;
            self.inner.read_range_into(offset, dst)
        }

        fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
            self.read_ranges_into_sizes.lock().unwrap().push(ops.len());
            self.inner.read_ranges_into(ops)
        }
    }

    fn chunk_summary(entries: &[ChunkEntry]) -> Vec<(u64, u64, u32, Vec<u64>)> {
        entries
            .iter()
            .map(|e| (e.address, e.size, e.filter_mask, e.offsets.clone()))
            .collect()
    }

    #[test]
    fn level_grouped_reads_use_read_ranges_into_for_full_bounded_and_set_ea_queries() {
        let fixture = storage_fixture();
        let expected_full = collect_extensible_array_chunk_entries(
            &fixture.data,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();

        // Full scan: 1 read_range for EAHD, 1 for EAIB, then 1 read_ranges_into for 2 EASBs,
        // then 1 read_ranges_into for 6 data block / page ranges (4 total round-trips).
        let spy_full = SpyStorage::new(fixture.data.clone());
        let actual_full = collect_extensible_array_chunk_entries_storage(
            &spy_full,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(chunk_summary(&actual_full), chunk_summary(&expected_full));
        assert_eq!(*spy_full.read_range_calls.lock().unwrap(), 2);
        assert_eq!(*spy_full.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(*spy_full.read_ranges_into_sizes.lock().unwrap(), vec![2, 6]);
        assert_eq!(spy_full.total_round_trips(), 4);

        // Bounded slice spanning direct, unpaged secondary, and both paged data blocks.
        let expected_bounded = collect_extensible_array_chunk_entries(
            &fixture.data,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            Some((&[1], &[26])),
        )
        .unwrap();
        let spy_bounded = SpyStorage::new(fixture.data.clone());
        let actual_bounded = collect_extensible_array_chunk_entries_storage(
            &spy_bounded,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            Some((&[1], &[26])),
        )
        .unwrap();
        assert_eq!(
            chunk_summary(&actual_bounded),
            chunk_summary(&expected_bounded)
        );
        assert_eq!(*spy_bounded.read_range_calls.lock().unwrap(), 2);
        assert_eq!(*spy_bounded.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(
            *spy_bounded.read_ranges_into_sizes.lock().unwrap(),
            vec![2, 6]
        );
        assert_eq!(spy_bounded.total_round_trips(), 4);

        // ChunkSet query spanning direct, unpaged secondary, and both paged data blocks.
        let set = ChunkSet::new(vec![vec![1, 8, 20, 24]]);
        let spy_set = SpyStorage::new(fixture.data.clone());
        let actual_set = collect_extensible_array_chunk_entries_in_set_storage(
            &spy_set,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            &set,
        )
        .unwrap();
        assert_eq!(
            entry_addresses(&actual_set),
            vec![(1, 0x1001), (8, 0x1008), (20, 0x1014), (24, 0x1018)]
        );
        assert_eq!(*spy_set.read_range_calls.lock().unwrap(), 2);
        assert_eq!(*spy_set.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(*spy_set.read_ranges_into_sizes.lock().unwrap(), vec![2, 6]);
        assert_eq!(spy_set.total_round_trips(), 4);

        // Single-target query touching 1 secondary block and 1 data block uses read_range.
        let spy_single = SpyStorage::new(fixture.data);
        let actual_single = collect_extensible_array_chunk_entries_storage(
            &spy_single,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            Some((&[8], &[8])),
        )
        .unwrap();
        assert_eq!(entry_addresses(&actual_single), vec![(8, 0x1008)]);
        assert_eq!(*spy_single.read_range_calls.lock().unwrap(), 4);
        assert!(spy_single.read_ranges_into_sizes.lock().unwrap().is_empty());
    }

    #[test]
    fn filtered_extensible_array_level_grouped_reads_match_slice_scan() {
        // Build a filtered EA (client_id = 1, element_size = 15: 8B addr + 3B size + 4B mask)
        // using the same super-block layout as storage_fixture.
        let push_filtered = |buf: &mut Vec<u8>, idx: Option<u64>| {
            if let Some(i) = idx {
                push_offset(buf, 0x2000 + i);
                let size = 100u64 + i * 7;
                buf.extend_from_slice(&size.to_le_bytes()[..3]);
                let mask = (i as u32) & 0x3;
                buf.extend_from_slice(&mask.to_le_bytes());
            } else {
                push_offset(buf, u64::MAX);
                buf.extend_from_slice(&[0u8; 7]);
            }
        };

        let mut data = vec![0u8; 4096];
        let direct_addr = 256u64;
        let sb2_addr = 512u64;
        let db2_addr = 640u64;
        let sb3_addr = 896u64;
        let paged_addrs = [1024u64, 1536u64];

        let mut hdr = Vec::new();
        hdr.extend_from_slice(&EAHD_SIGNATURE);
        hdr.push(0); // version
        hdr.push(1); // filtered raw chunk client
        hdr.push(15); // element size: 8 + 3 + 4
        hdr.push(8); // max_nelmts_bits
        hdr.push(1); // inline elements
        hdr.push(2); // data_blk_min_elmts
        hdr.push(2); // sec_blk_min_data_ptrs
        hdr.push(2); // page_nelmts = 4
        for value in [0, 0, 0, 0, 0, 31u64] {
            push_u64(&mut hdr, value);
        }
        push_offset(&mut hdr, TEST_INDEX_ADDR);
        put(&mut data, TEST_HEADER_ADDR, &seal(hdr));

        let mut ib = block_prefix(EAIB_SIGNATURE);
        ib[5] = 1; // client_id = 1
        push_filtered(&mut ib, Some(0));
        push_offset(&mut ib, direct_addr);
        push_offset(&mut ib, u64::MAX);
        push_offset(&mut ib, sb2_addr);
        push_offset(&mut ib, sb3_addr);
        for _ in 4..8 {
            push_offset(&mut ib, u64::MAX);
        }
        put(&mut data, TEST_INDEX_ADDR, &seal(ib));

        let mut direct_db = block_prefix(EADB_SIGNATURE);
        direct_db[5] = 1;
        direct_db.push(0);
        push_filtered(&mut direct_db, Some(1));
        push_filtered(&mut direct_db, Some(2));
        put(&mut data, direct_addr, &seal(direct_db));

        let mut sb2 = secondary_block_bytes(&[], &[db2_addr, u64::MAX]);
        sb2[5] = 1;
        sb2.truncate(sb2.len() - 4);
        put(&mut data, sb2_addr, &seal(sb2));

        let mut db2 = block_prefix(EADB_SIGNATURE);
        db2[5] = 1;
        db2.push(0);
        for i in 7..11 {
            push_filtered(&mut db2, Some(i));
        }
        put(&mut data, db2_addr, &seal(db2));

        let mut sb3 = secondary_block_bytes(&[0b0110_0000, 0], &paged_addrs);
        sb3[5] = 1;
        sb3.truncate(sb3.len() - 4);
        put(&mut data, sb3_addr, &seal(sb3));

        let build_paged = |pages: [Option<u64>; 2]| -> Vec<u8> {
            let mut head = block_prefix(EADB_SIGNATURE);
            head[5] = 1;
            head.push(0);
            let mut out = seal(head);
            for page in pages {
                let mut pbuf = Vec::new();
                for i in 0..4 {
                    push_filtered(&mut pbuf, page.map(|first| first + i));
                }
                out.extend_from_slice(&seal(pbuf));
            }
            out
        };
        put(&mut data, paged_addrs[0], &build_paged([None, Some(19)]));
        put(&mut data, paged_addrs[1], &build_paged([Some(23), None]));

        let expected = collect_extensible_array_chunk_entries(
            &data,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(expected.len(), TEST_SET_ELEMENTS.len());

        let spy = SpyStorage::new(data.clone());
        let actual_full = collect_extensible_array_chunk_entries_storage(
            &spy,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            None,
        )
        .unwrap();
        assert_eq!(chunk_summary(&actual_full), chunk_summary(&expected));
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![2, 6]);

        let spy_bounded = SpyStorage::new(data);
        let actual_bounded = collect_extensible_array_chunk_entries_storage(
            &spy_bounded,
            TEST_HEADER_ADDR,
            TEST_OFFSET_SIZE,
            TEST_LENGTH_SIZE,
            &[31],
            None,
            &[1],
            Some((&[0], &[30])),
        )
        .unwrap();
        assert_eq!(chunk_summary(&actual_bounded), chunk_summary(&expected));
        assert_eq!(
            *spy_bounded.read_ranges_into_sizes.lock().unwrap(),
            vec![2, 6]
        );
    }
}
