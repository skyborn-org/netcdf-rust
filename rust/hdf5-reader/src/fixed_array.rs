//! HDF5 Fixed Array (FA) chunk index.
//!
//! This is the default chunk index for fixed-size chunked datasets created with
//! `libver='latest'`. It stores chunk entries in a flat array (optionally paged)
//! with a single-level header → data block structure.
//!
//! Structures:
//! - `FAHD` — Fixed Array Header
//! - `FADB` — Fixed Array Data Block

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
use crate::io::{for_each_metadata_batch_window, Cursor, MAX_METADATA_BATCH_BYTES};
use crate::storage::Storage;

const FAHD_SIGNATURE: [u8; 4] = *b"FAHD";
const FADB_SIGNATURE: [u8; 4] = *b"FADB";

/// Parsed Fixed Array Header.
#[derive(Debug)]
struct FaHeader {
    client_id: u8,
    entry_size: u8,
    page_bits: u8,
    num_entries: u64,
    data_block_address: u64,
}

/// Parse the Fixed Array Header at the given address.
///
/// On-disk layout (from H5FA_HEADER_SIZE):
/// sig(4) + ver(1) + client_id(1) + entry_size(1) + page_bits(1)
/// + nelmts(length_size) + dblk_addr(offset_size) + checksum(4)
fn parse_header(data: &[u8], address: u64, offset_size: u8, length_size: u8) -> Result<FaHeader> {
    let mut cursor = Cursor::new(data);
    cursor.set_position(address);

    let sig = cursor.read_bytes(4)?;
    if sig != FAHD_SIGNATURE {
        return Err(Error::InvalidFixedArraySignature {
            context: "header signature mismatch",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported fixed array header version {}",
            version
        )));
    }

    let client_id = cursor.read_u8()?;
    let entry_size = cursor.read_u8()?;
    let page_bits = cursor.read_u8()?;
    let num_entries = cursor.read_length(length_size)?;
    let data_block_address = cursor.read_offset(offset_size)?;

    // Checksum covers everything from signature through data_block_address.
    let header_bytes = span(data, address, cursor.position())?;
    let stored_checksum = cursor.read_u32_le()?;
    verify_checksum(header_bytes, stored_checksum)?;

    Ok(FaHeader {
        client_id,
        entry_size,
        page_bits,
        num_entries,
        data_block_address,
    })
}

fn parse_header_storage(
    storage: &dyn Storage,
    address: u64,
    offset_size: u8,
    length_size: u8,
) -> Result<FaHeader> {
    let header_len = add(
        add(8, usize::from(length_size), "header size")?,
        add(usize::from(offset_size), 4, "header size")?,
        "header size",
    )?;
    let bytes = storage.read_range(address, header_len)?;
    parse_header(bytes.as_ref(), 0, offset_size, length_size)
}

/// A single raw fixed-array entry (before conversion to ChunkEntry).
#[derive(Debug)]
struct FaRawEntry {
    address: u64,
    chunk_size: u64,
    filter_mask: u32,
}

fn size_error(what: &str) -> Error {
    Error::InvalidData(format!("fixed array {what} overflows"))
}

fn add(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| size_error(what))
}

fn mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| size_error(what))
}

fn add_u64(a: u64, b: usize, what: &str) -> Result<u64> {
    u64::try_from(b)
        .ok()
        .and_then(|b| a.checked_add(b))
        .ok_or_else(|| size_error(what))
}

/// Sizes of a Fixed Array data block derived from its header with checked
/// arithmetic. Every count and offset taken from the file goes through here,
/// so a crafted entry count or page size cannot wrap.
struct FaGeometry {
    num_entries: usize,
    entry_bytes: usize,
    /// Entries per page when the data block is paged.
    entries_per_page: Option<usize>,
}

impl FaGeometry {
    fn new(header: &FaHeader, offset_size: u8) -> Result<Self> {
        let num_entries = usize::try_from(header.num_entries).map_err(|_| {
            Error::InvalidData("fixed array entry count exceeds platform usize capacity".into())
        })?;
        let entry_bytes = usize::from(header.entry_size);
        if entry_bytes < usize::from(offset_size) {
            return Err(Error::InvalidData(
                "fixed array entry size is smaller than an address".into(),
            ));
        }
        // Paging is used only when nelmts exceeds 2^page_bits. A page size
        // beyond usize can never be exceeded, so such an array is not paged.
        let entries_per_page = match header.page_bits {
            0 => None,
            bits => 1usize
                .checked_shl(u32::from(bits))
                .filter(|&per_page| num_entries > per_page),
        };
        Ok(Self {
            num_entries,
            entry_bytes,
            entries_per_page,
        })
    }

    fn num_pages(&self) -> usize {
        self.entries_per_page
            .map_or(0, |per_page| self.num_entries.div_ceil(per_page))
    }

    fn bitmap_bytes(&self) -> usize {
        self.num_pages().div_ceil(8)
    }

    fn entries_in_page(&self, page_idx: usize) -> usize {
        let per_page = self.entries_per_page.unwrap_or(self.num_entries);
        if page_idx.saturating_add(1) == self.num_pages() {
            match self.num_entries.checked_rem(per_page) {
                Some(remainder) if remainder != 0 => remainder,
                _ => per_page,
            }
        } else {
            per_page
        }
    }

    /// Bytes of `entries` entries plus the trailing checksum.
    fn run_bytes(&self, entries: usize) -> Result<usize> {
        add(mul(entries, self.entry_bytes, "page size")?, 4, "page size")
    }

    /// Total data block length, including every page, in closed form.
    fn block_len(&self, header_len: usize) -> Result<usize> {
        match self.entries_per_page {
            None => add(
                header_len,
                self.run_bytes(self.num_entries)?,
                "data block size",
            ),
            Some(per_page) => {
                let last_page = self
                    .num_pages()
                    .checked_sub(1)
                    .ok_or_else(|| size_error("page count"))?;
                let full = mul(last_page, self.run_bytes(per_page)?, "data block size")?;
                let last = self.run_bytes(self.entries_in_page(last_page))?;
                let len = add(header_len, self.bitmap_bytes(), "data block size")?;
                let len = add(len, 4, "data block checksum")?;
                add(add(len, full, "data block size")?, last, "data block size")
            }
        }
    }

    /// Byte offset of entry `index` within a run of entries.
    fn entry_offset(&self, index: usize) -> Result<usize> {
        mul(index, self.entry_bytes, "entry offset")
    }

    fn check_index(&self, linear_idx: usize) -> Result<()> {
        if linear_idx >= self.num_entries {
            return Err(Error::InvalidData(format!(
                "chunk {linear_idx} is outside the fixed array's {} entries",
                self.num_entries
            )));
        }
        Ok(())
    }
}

/// Read entries from a Fixed Array Data Block.
fn parse_data_block(
    data: &[u8],
    address: u64,
    header: &FaHeader,
    offset_size: u8,
) -> Result<Vec<FaRawEntry>> {
    let mut cursor = Cursor::new(data);
    cursor.set_position(address);

    let sig = cursor.read_bytes(4)?;
    if sig != FADB_SIGNATURE {
        return Err(Error::InvalidFixedArraySignature {
            context: "data block signature mismatch",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported fixed array data block version {}",
            version
        )));
    }

    let _client_id = cursor.read_u8()?;
    let _header_address = cursor.read_offset(offset_size)?;

    let geometry = FaGeometry::new(header, offset_size)?;
    let is_filtered = header.client_id == 1;

    // The whole block must be present before anything is sized from it, so
    // the entry vector is bounded by the bytes actually in the file.
    let header_len = add(6, usize::from(offset_size), "data block header")?;
    let block_len = geometry.block_len(header_len)?;
    let available = u64::try_from(data.len())
        .unwrap_or(u64::MAX)
        .saturating_sub(address);
    let needed = u64::try_from(block_len).unwrap_or(u64::MAX);
    if needed > available {
        return Err(Error::UnexpectedEof {
            offset: address,
            needed,
            available,
        });
    }

    if geometry.entries_per_page.is_none() {
        // Non-paged: all entries inline followed by a single checksum.
        let entries = read_entries(
            &mut cursor,
            geometry.num_entries,
            is_filtered,
            offset_size,
            header.entry_size,
        )?;
        let covered = span(data, address, cursor.position())?;
        let stored = cursor.read_u32_le()?;
        verify_checksum(covered, stored)?;
        return Ok(entries);
    }

    // Paged: entries are split into pages of `2^page_bits` entries each.
    // The page init bitmap tells which pages have been initialized; the
    // others have undefined addresses that are filtered out later.
    let num_pages = geometry.num_pages();
    let page_bitmap = cursor.read_bytes(geometry.bitmap_bytes())?.to_vec();
    let covered = span(data, address, cursor.position())?;
    let stored = cursor.read_u32_le()?;
    verify_checksum(covered, stored)?;

    let mut all_entries = Vec::with_capacity(geometry.num_entries);

    for page_idx in 0..num_pages {
        let entries_in_this_page = geometry.entries_in_page(page_idx);

        if page_is_initialized(&page_bitmap, page_idx) {
            let page_start = cursor.position();
            let page_entries = read_entries(
                &mut cursor,
                entries_in_this_page,
                is_filtered,
                offset_size,
                header.entry_size,
            )?;
            // Each page has its own checksum.
            let covered = span(data, page_start, cursor.position())?;
            let stored = cursor.read_u32_le()?;
            verify_checksum(covered, stored)?;
            all_entries.extend(page_entries);
        } else {
            // Uninitialized page — fill with undefined entries.
            cursor.skip(geometry.run_bytes(entries_in_this_page)?)?;
            all_entries.extend((0..entries_in_this_page).map(|_| FaRawEntry {
                address: u64::MAX,
                chunk_size: 0,
                filter_mask: 0,
            }));
        }
    }

    Ok(all_entries)
}

/// Read `count` entries from the cursor.
fn read_entries(
    cursor: &mut Cursor<'_>,
    count: usize,
    is_filtered: bool,
    offset_size: u8,
    entry_size: u8,
) -> Result<Vec<FaRawEntry>> {
    // Never size the vector beyond what the remaining bytes can hold.
    let needed = mul(count, usize::from(entry_size).max(1), "entry run")?;
    if needed as u64 > cursor.remaining() {
        return Err(Error::UnexpectedEof {
            offset: cursor.position(),
            needed: needed as u64,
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
                .ok_or_else(|| Error::InvalidData("invalid fixed array entry size".into()))?;
            if chunk_size_len == 0 || chunk_size_len > 8 {
                return Err(Error::InvalidData(format!(
                    "fixed array chunk-size field width {chunk_size_len} is out of range 1..=8"
                )));
            }
            // 1–8 bytes wide (sized to the chunk), not a "length" of the superblock size.
            let cs = cursor.read_uvar(usize::from(chunk_size_len))?;
            let fm = cursor.read_u32_le()?;
            (cs, fm)
        } else {
            (0, 0)
        };
        entries.push(FaRawEntry {
            address,
            chunk_size,
            filter_mask,
        });
    }
    Ok(entries)
}

fn chunks_per_dim(dataset_shape: &[u64], chunk_dims: &[u32]) -> Result<Vec<u64>> {
    if chunk_dims.len() < dataset_shape.len() {
        return Err(Error::InvalidData(
            "fixed array chunk rank is smaller than the dataset rank".into(),
        ));
    }
    dataset_shape
        .iter()
        .zip(chunk_dims)
        .map(|(&extent, &chunk)| {
            if chunk == 0 {
                return Err(Error::InvalidData("chunk dimension has zero extent".into()));
            }
            Ok(extent.div_ceil(u64::from(chunk)))
        })
        .collect()
}

fn effective_fixed_array_chunks_per_dim(
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
) -> Result<(Vec<u64>, Vec<u64>)> {
    let cur_chunks_per_dim = chunks_per_dim(dataset_shape, chunk_dims)?;
    let fa_chunks_per_dim = match max_dims {
        Some(max_dims)
            if max_dims.len() == dataset_shape.len()
                && !max_dims.contains(&crate::messages::dataspace::UNLIMITED) =>
        {
            chunks_per_dim(max_dims, chunk_dims)?
                .into_iter()
                .zip(&cur_chunks_per_dim)
                .map(|(m, &c)| m.max(c))
                .collect()
        }
        _ => cur_chunks_per_dim.clone(),
    };
    Ok((cur_chunks_per_dim, fa_chunks_per_dim))
}

fn linear_target_offsets(
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<(usize, Vec<u64>)>> {
    let ndim = dataset_shape.len();
    let (cur_chunks_per_dim, fa_chunks_per_dim) =
        effective_fixed_array_chunks_per_dim(dataset_shape, max_dims, chunk_dims)?;

    if ndim == 0 {
        return Ok(vec![(0, Vec::new())]);
    }
    // An empty extent has no chunks to look up.
    if cur_chunks_per_dim.contains(&0) {
        return Ok(Vec::new());
    }

    let (first_chunk, last_chunk): (Vec<u64>, Vec<u64>) = match chunk_bounds {
        Some((first, last)) => (first.to_vec(), last.to_vec()),
        None => (
            vec![0u64; ndim],
            cur_chunks_per_dim
                .iter()
                .map(|count| count.saturating_sub(1))
                .collect(),
        ),
    };
    if first_chunk.len() != ndim || last_chunk.len() != ndim {
        return Err(Error::InvalidData(
            "fixed array chunk bounds do not match the dataset rank".into(),
        ));
    }

    let mut targets = Vec::new();
    let mut chunk_indices = first_chunk.clone();
    loop {
        let mut linear_idx = 0u64;
        let mut offsets = Vec::with_capacity(ndim);
        for ((chunk_index, count), chunk) in
            chunk_indices.iter().zip(&fa_chunks_per_dim).zip(chunk_dims)
        {
            linear_idx = linear_idx
                .checked_mul(*count)
                .and_then(|n| n.checked_add(*chunk_index))
                .ok_or_else(|| size_error("chunk index"))?;
            offsets.push(
                chunk_index
                    .checked_mul(u64::from(*chunk))
                    .ok_or_else(|| size_error("chunk offset"))?,
            );
        }
        let linear_idx = usize::try_from(linear_idx).map_err(|_| size_error("chunk index"))?;
        targets.push((linear_idx, offsets));

        if !advance_chunk_indices(&mut chunk_indices, &first_chunk, &last_chunk) {
            break;
        }
    }

    Ok(targets)
}

/// Start of each initialized page; pages follow the bitmap at `pages_start`.
fn page_offsets(
    geometry: &FaGeometry,
    page_bitmap: &[u8],
    pages_start: u64,
) -> Result<Vec<Option<u64>>> {
    let mut page_offsets = vec![None; geometry.num_pages()];
    let mut next_page_start = pages_start;
    for (page_idx, page_offset) in page_offsets.iter_mut().enumerate() {
        if page_is_initialized(page_bitmap, page_idx) {
            *page_offset = Some(next_page_start);
        }
        let page_len = geometry.run_bytes(geometry.entries_in_page(page_idx))?;
        next_page_start = add_u64(next_page_start, page_len, "page offset")?;
    }
    Ok(page_offsets)
}

fn page_is_initialized(bitmap: &[u8], page_idx: usize) -> bool {
    bitmap
        .get(page_idx / 8)
        .is_some_and(|byte| byte & (0x80 >> (page_idx % 8)) != 0)
}

fn check_fadb_prefix(bytes: &[u8]) -> Result<()> {
    let mut cursor = Cursor::new(bytes);
    let sig = cursor.read_bytes(4)?;
    if sig != FADB_SIGNATURE {
        return Err(Error::InvalidFixedArraySignature {
            context: "data block signature mismatch",
        });
    }
    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::Other(format!(
            "unsupported fixed array data block version {}",
            version
        )));
    }
    Ok(())
}

fn decode_fixed_array_raw_entry(
    run: &[u8],
    within: usize,
    is_filtered: bool,
    offset_size: u8,
    entry_size: u8,
) -> Result<FaRawEntry> {
    let tail = run
        .get(within..)
        .ok_or_else(|| Error::InvalidData("fixed array entry lies outside its block".into()))?;
    let mut cursor = Cursor::new(tail);
    read_entries(&mut cursor, 1, is_filtered, offset_size, entry_size)?
        .pop()
        .ok_or_else(|| Error::InvalidData("missing fixed array entry".into()))
}

fn push_fixed_array_entry(
    entries: &mut Vec<ChunkEntry>,
    run: &[u8],
    within: usize,
    offsets: Vec<u64>,
    is_filtered: bool,
    offset_size: u8,
    entry_size: u8,
) -> Result<()> {
    let raw = decode_fixed_array_raw_entry(run, within, is_filtered, offset_size, entry_size)?;
    if !Cursor::is_undefined_offset(raw.address, offset_size) {
        entries.push(ChunkEntry {
            address: raw.address,
            size: raw.chunk_size,
            filter_mask: raw.filter_mask,
            offsets,
        });
    }
    Ok(())
}

fn extract_unpaged_targets(
    block: &[u8],
    block_header_len: usize,
    geometry: &FaGeometry,
    header: &FaHeader,
    offset_size: u8,
    targets: Vec<(usize, Vec<u64>)>,
) -> Result<Vec<ChunkEntry>> {
    check_fadb_prefix(block)?;
    verify_trailing_checksum(block, "fixed array block")?;
    let is_filtered = header.client_id == 1;
    let mut entries = Vec::new();
    for (linear_idx, offsets) in targets {
        geometry.check_index(linear_idx)?;
        let within = add(
            block_header_len,
            geometry.entry_offset(linear_idx)?,
            "entry offset",
        )?;
        push_fixed_array_entry(
            &mut entries,
            block,
            within,
            offsets,
            is_filtered,
            offset_size,
            header.entry_size,
        )?;
    }
    Ok(entries)
}

fn collect_fixed_array_chunk_entries_bounded(
    data: &[u8],
    header: &FaHeader,
    offset_size: u8,
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    chunk_bounds: (&[u64], &[u64]),
) -> Result<Vec<ChunkEntry>> {
    let targets = linear_target_offsets(dataset_shape, max_dims, chunk_dims, Some(chunk_bounds))?;
    let block_header_len = add(6, usize::from(offset_size), "data block header")?;
    let geometry = FaGeometry::new(header, offset_size)?;
    let is_filtered = header.client_id == 1;

    let Some(per_page) = geometry.entries_per_page else {
        let block_len = geometry.block_len(block_header_len)?;
        let block_end = add_u64(header.data_block_address, block_len, "data block range")?;
        let block = span(data, header.data_block_address, block_end)?;
        return extract_unpaged_targets(
            block,
            block_header_len,
            &geometry,
            header,
            offset_size,
            targets,
        );
    };

    let head_len = add(block_header_len, geometry.bitmap_bytes(), "page bitmap")?;
    let head_total = add(head_len, 4, "page bitmap")?;
    let head_end = add_u64(header.data_block_address, head_total, "page bitmap")?;
    let head = span(data, header.data_block_address, head_end)?;
    check_fadb_prefix(head)?;
    verify_trailing_checksum(head, "fixed array block")?;
    let page_bitmap = head
        .get(block_header_len..head_len)
        .ok_or_else(|| Error::InvalidData("fixed array page bitmap is truncated".into()))?;
    let page_offsets = page_offsets(&geometry, page_bitmap, head_end)?;

    let mut pages: std::collections::BTreeMap<usize, &[u8]> = std::collections::BTreeMap::new();
    let mut entries = Vec::new();
    for (linear_idx, offsets) in targets {
        geometry.check_index(linear_idx)?;
        let page_idx = linear_idx.checked_div(per_page).unwrap_or(0);
        let Some(page_start) = page_offsets.get(page_idx).copied().flatten() else {
            continue;
        };
        let page = match pages.entry(page_idx) {
            std::collections::btree_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let page_len = geometry.run_bytes(geometry.entries_in_page(page_idx))?;
                let page_end = add_u64(page_start, page_len, "data block page range")?;
                let page = span(data, page_start, page_end)?;
                verify_trailing_checksum(page, "fixed array block")?;
                *entry.insert(page)
            }
        };
        let within = geometry.entry_offset(linear_idx.checked_rem(per_page).unwrap_or(0))?;
        push_fixed_array_entry(
            &mut entries,
            page,
            within,
            offsets,
            is_filtered,
            offset_size,
            header.entry_size,
        )?;
    }
    Ok(entries)
}

/// Look up the entries at `targets` (linear entry index, chunk offsets) from
/// random-access storage, batching all distinct required initialized pages via
/// `Storage::read_ranges_into` under a bounded byte budget.
fn collect_fixed_array_chunk_entries_at_storage(
    storage: &dyn Storage,
    header: &FaHeader,
    offset_size: u8,
    targets: Vec<(usize, Vec<u64>)>,
) -> Result<Vec<ChunkEntry>> {
    let block_header_len = add(6, usize::from(offset_size), "data block header")?;
    let geometry = FaGeometry::new(header, offset_size)?;
    let is_filtered = header.client_id == 1;

    let Some(per_page) = geometry.entries_per_page else {
        let block_len = geometry.block_len(block_header_len)?;
        crate::io::check_metadata_read_len(
            block_len,
            crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            None,
            "fixed array data block",
        )?;
        let block = storage.read_range(header.data_block_address, block_len)?;
        return extract_unpaged_targets(
            block.as_ref(),
            block_header_len,
            &geometry,
            header,
            offset_size,
            targets,
        );
    };

    let head_len = add(block_header_len, geometry.bitmap_bytes(), "page bitmap")?;
    let head_total = add(head_len, 4, "page bitmap")?;
    crate::io::check_metadata_read_len(
        head_total,
        crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
        None,
        "fixed array data block",
    )?;
    let head = storage.read_range(header.data_block_address, head_total)?;
    check_fadb_prefix(head.as_ref())?;
    verify_trailing_checksum(head.as_ref(), "fixed array block")?;
    let page_bitmap = head
        .as_ref()
        .get(block_header_len..head_len)
        .ok_or_else(|| Error::InvalidData("fixed array page bitmap is truncated".into()))?;
    let pages_start = add_u64(header.data_block_address, head_total, "page bitmap")?;
    let page_offsets = page_offsets(&geometry, page_bitmap, pages_start)?;

    let mut needed_pages: std::collections::BTreeMap<usize, (u64, usize)> =
        std::collections::BTreeMap::new();
    let mut page_targets: std::collections::BTreeMap<usize, Vec<(usize, usize)>> =
        std::collections::BTreeMap::new();
    for (target_slot, &(linear_idx, _)) in targets.iter().enumerate() {
        geometry.check_index(linear_idx)?;
        let page_idx = linear_idx.checked_div(per_page).unwrap_or(0);
        let Some(page_start) = page_offsets.get(page_idx).copied().flatten() else {
            continue;
        };
        if let std::collections::btree_map::Entry::Vacant(entry) = needed_pages.entry(page_idx) {
            let page_len = geometry.run_bytes(geometry.entries_in_page(page_idx))?;
            entry.insert((page_start, page_len));
        }
        let within = geometry.entry_offset(linear_idx.checked_rem(per_page).unwrap_or(0))?;
        page_targets
            .entry(page_idx)
            .or_default()
            .push((target_slot, within));
    }

    let page_keys: Vec<usize> = needed_pages.keys().copied().collect();
    let page_ranges: Vec<(u64, usize)> = needed_pages.into_values().collect();
    let mut resolved_raw: Vec<Option<(u64, u64, u32)>> = vec![None; targets.len()];
    for_each_metadata_batch_window(
        storage,
        &page_ranges,
        MAX_METADATA_BATCH_BYTES,
        "fixed array data block",
        |start, end, batch| {
            let window_len = end.saturating_sub(start);
            for local_idx in 0..window_len {
                let bytes = batch.slice(local_idx).ok_or_else(|| {
                    Error::InvalidData("fixed array page slice out of bounds".into())
                })?;
                verify_trailing_checksum(bytes, "fixed array block")?;
                let key_idx = add(start, local_idx, "page index")?;
                let page_idx = *page_keys.get(key_idx).ok_or_else(|| {
                    Error::InvalidData("fixed array page key out of bounds".into())
                })?;
                if let Some(slot_targets) = page_targets.get(&page_idx) {
                    for &(target_slot, within) in slot_targets {
                        let raw = decode_fixed_array_raw_entry(
                            bytes,
                            within,
                            is_filtered,
                            offset_size,
                            header.entry_size,
                        )?;
                        if !Cursor::is_undefined_offset(raw.address, offset_size) {
                            if let Some(slot) = resolved_raw.get_mut(target_slot) {
                                *slot = Some((raw.address, raw.chunk_size, raw.filter_mask));
                            }
                        }
                    }
                }
            }
            Ok(())
        },
    )?;

    let mut entries = Vec::new();
    for (raw_opt, (_linear_idx, offsets)) in resolved_raw.into_iter().zip(targets) {
        if let Some((address, size, filter_mask)) = raw_opt {
            entries.push(ChunkEntry {
                address,
                size,
                filter_mask,
                offsets,
            });
        }
    }
    Ok(entries)
}

/// Convert defined raw entries to chunk entries, in linear index order.
/// `is_filtered == Some(false)` reports unfiltered chunks with size 0.
fn raw_entries_to_chunks(
    raw_entries: &[FaRawEntry],
    offset_size: u8,
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    is_filtered: Option<bool>,
) -> Result<Vec<ChunkEntry>> {
    let ndim = dataset_shape.len();
    let (cur_chunks_per_dim, fa_chunks_per_dim) =
        effective_fixed_array_chunks_per_dim(dataset_shape, max_dims, chunk_dims)?;
    if cur_chunks_per_dim.contains(&0) {
        return Ok(Vec::new());
    }

    let mut entries = Vec::new();
    for (linear_idx, raw) in raw_entries.iter().enumerate() {
        // Skip undefined addresses (unallocated chunks).
        if Cursor::is_undefined_offset(raw.address, offset_size) {
            continue;
        }

        // Convert linear index (in max_dims chunk grid) to multi-dimensional chunk offsets.
        let mut remaining = u64::try_from(linear_idx).map_err(|_| size_error("chunk index"))?;
        let mut offsets = vec![0u64; ndim];
        let mut out_of_extent = false;
        for (((slot, fa_count), cur_count), chunk) in offsets
            .iter_mut()
            .zip(&fa_chunks_per_dim)
            .zip(&cur_chunks_per_dim)
            .zip(chunk_dims)
            .rev()
        {
            let chunk_index = remaining.checked_rem(*fa_count).unwrap_or(0);
            if chunk_index >= *cur_count {
                out_of_extent = true;
                break;
            }
            *slot = chunk_index
                .checked_mul(u64::from(*chunk))
                .ok_or_else(|| size_error("chunk offset"))?;
            remaining = remaining.checked_div(*fa_count).unwrap_or(0);
        }
        if out_of_extent {
            continue;
        }

        entries.push(ChunkEntry {
            address: raw.address,
            size: match is_filtered {
                Some(false) => 0,
                _ => raw.chunk_size,
            },
            filter_mask: raw.filter_mask,
            offsets,
        });
    }

    Ok(entries)
}

/// Collect chunk entries from a Fixed Array index.
///
/// Reads the FAHD header and FADB data block, then converts linear entry
/// indices to multi-dimensional chunk offsets.
#[expect(
    clippy::too_many_arguments,
    reason = "matches collect_extensible_array_chunk_entries signature including max_dims"
)]
pub fn collect_fixed_array_chunk_entries(
    data: &[u8],
    header_address: u64,
    offset_size: u8,
    length_size: u8,
    dataset_shape: &[u64],
    max_dims: Option<&[u64]>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<ChunkEntry>> {
    let header = parse_header(data, header_address, offset_size, length_size)?;

    if Cursor::is_undefined_offset(header.data_block_address, offset_size) {
        return Ok(Vec::new());
    }

    if let Some(bounds) = chunk_bounds {
        return collect_fixed_array_chunk_entries_bounded(
            data,
            &header,
            offset_size,
            dataset_shape,
            max_dims,
            chunk_dims,
            bounds,
        );
    }

    let raw_entries = parse_data_block(data, header.data_block_address, &header, offset_size)?;
    raw_entries_to_chunks(
        &raw_entries,
        offset_size,
        dataset_shape,
        max_dims,
        chunk_dims,
        None,
    )
}

/// Collect the entries of the chunks in `set` from a Fixed Array index,
/// reading only their entries.
#[expect(
    clippy::too_many_arguments,
    reason = "matches collect_extensible_array_chunk_entries_in_set_storage signature including max_dims"
)]
pub(crate) fn collect_fixed_array_chunk_entries_in_set_storage(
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
    if Cursor::is_undefined_offset(header.data_block_address, offset_size)
        || set.rank() != dataset_shape.len()
    {
        return Ok(Vec::new());
    }
    let (cur_chunks_per_dim, fa_chunks_per_dim) =
        effective_fixed_array_chunks_per_dim(dataset_shape, max_dims, chunk_dims)?;
    let mut targets = Vec::new();
    for chunk_indices in set.chunks() {
        if chunk_indices
            .iter()
            .zip(&cur_chunks_per_dim)
            .any(|(index, count)| index >= count)
        {
            continue;
        }
        let mut linear_idx = 0u64;
        for (&index, &count) in chunk_indices.iter().zip(&fa_chunks_per_dim) {
            linear_idx = linear_idx
                .checked_mul(count)
                .and_then(|n| n.checked_add(index))
                .ok_or_else(|| size_error("chunk index"))?;
        }
        let offsets = chunk_indices
            .iter()
            .zip(chunk_dims)
            .map(|(&index, &chunk)| {
                index
                    .checked_mul(u64::from(chunk))
                    .ok_or_else(|| size_error("chunk offset"))
            })
            .collect::<Result<Vec<u64>>>()?;
        let linear_idx = usize::try_from(linear_idx).map_err(|_| size_error("chunk index"))?;
        targets.push((linear_idx, offsets));
    }
    collect_fixed_array_chunk_entries_at_storage(storage, &header, offset_size, targets)
}

/// Collect chunk entries from a Fixed Array index using random-access storage.
#[expect(
    clippy::too_many_arguments,
    reason = "matches collect_extensible_array_chunk_entries_storage signature including max_dims"
)]
pub fn collect_fixed_array_chunk_entries_storage(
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

    if Cursor::is_undefined_offset(header.data_block_address, offset_size) {
        return Ok(Vec::new());
    }

    if let Some(bounds) = chunk_bounds {
        let targets = linear_target_offsets(dataset_shape, max_dims, chunk_dims, Some(bounds))?;
        return collect_fixed_array_chunk_entries_at_storage(
            storage,
            &header,
            offset_size,
            targets,
        );
    }

    let geometry = FaGeometry::new(&header, offset_size)?;
    let is_filtered = header.client_id == 1;
    let header_len = 4 + 1 + 1 + usize::from(offset_size);
    // Checked closed form: a wrapped length would read a short block and then
    // size the entry vector from the unwrapped count.
    let block_len = geometry.block_len(header_len)?;
    crate::io::check_metadata_read_len(
        block_len,
        crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
        None,
        "fixed array data block",
    )?;
    let block = storage.read_range(header.data_block_address, block_len)?;
    let raw_entries = parse_data_block(block.as_ref(), 0, &header, offset_size)?;
    raw_entries_to_chunks(
        &raw_entries,
        offset_size,
        dataset_shape,
        max_dims,
        chunk_dims,
        Some(is_filtered),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(entry_size: u8, page_bits: u8, num_entries: u64) -> FaHeader {
        FaHeader {
            client_id: 0,
            entry_size,
            page_bits,
            num_entries,
            data_block_address: 0,
        }
    }

    #[test]
    fn block_len_overflow_is_an_error_not_a_wrap() {
        // 2^61 entries of 8 bytes wraps a 64-bit length to 0.
        let geometry = FaGeometry::new(&header(8, 0, 1 << 61), 8).unwrap();
        assert!(geometry.block_len(14).is_err());
        // Paged: 2^62 entries in 2^10-entry pages is a closed form, no loop.
        let geometry = FaGeometry::new(&header(8, 10, 1 << 62), 8).unwrap();
        assert!(geometry.block_len(14).is_err());
    }

    #[test]
    fn paged_block_len_matches_the_page_walk() {
        for (num_entries, page_bits) in [(1025u64, 10u8), (2048, 10), (5000, 9), (7, 2)] {
            let geometry = FaGeometry::new(&header(8, page_bits, num_entries), 8).unwrap();
            let mut walked = 14 + geometry.bitmap_bytes() + 4;
            for page in 0..geometry.num_pages() {
                walked += geometry.entries_in_page(page) * 8 + 4;
            }
            assert_eq!(geometry.block_len(14).unwrap(), walked);
        }
    }

    #[test]
    fn page_bitmap_numbers_bits_from_most_significant_to_least() {
        let geometry = FaGeometry::new(&header(8, 10, 9 * 1024), 8).unwrap();
        let offsets = page_offsets(&geometry, &[0x81, 0x80], 100).unwrap();
        assert_eq!(offsets[0], Some(100));
        assert!(offsets[1..7].iter().all(Option::is_none));
        assert_eq!(offsets[7], Some(100 + 7 * (1024 * 8 + 4)));
        assert_eq!(offsets[8], Some(100 + 8 * (1024 * 8 + 4)));
    }

    #[test]
    fn page_bits_beyond_usize_mean_unpaged() {
        let geometry = FaGeometry::new(&header(8, 200, 4), 8).unwrap();
        assert!(geometry.entries_per_page.is_none());
        assert_eq!(geometry.block_len(14).unwrap(), 14 + 4 * 8 + 4);
    }

    #[test]
    fn entry_count_beyond_the_block_is_refused_before_allocation() {
        let mut cursor = Cursor::new(&[0u8; 16]);
        assert!(read_entries(&mut cursor, usize::MAX / 2, false, 8, 8).is_err());
    }

    #[test]
    fn filtered_entries_variable_width_sizes() {
        for width in 1u8..=8 {
            let mut bytes = Vec::new();
            let sizes = [u64::MAX >> (8 * (8 - width)), 1];
            for (index, size) in sizes.iter().enumerate() {
                bytes.extend_from_slice(&(0x1234u64 + index as u64).to_le_bytes());
                bytes.extend_from_slice(&size.to_le_bytes()[..usize::from(width)]);
                bytes.extend_from_slice(&(0x1020_3040u32 + index as u32).to_le_bytes());
            }
            let mut cursor = Cursor::new(&bytes);
            let entries = read_entries(&mut cursor, 2, true, 8, 12 + width).unwrap();
            for (index, entry) in entries.iter().enumerate() {
                assert_eq!(entry.address, 0x1234 + index as u64);
                assert_eq!(entry.chunk_size, sizes[index], "width {width}");
                assert_eq!(entry.filter_mask, 0x1020_3040 + index as u32);
            }
            assert_eq!(cursor.position(), bytes.len() as u64);
        }
    }

    #[test]
    fn filtered_entries_reject_invalid_size_widths() {
        for width in [0u8, 9] {
            let bytes = [0u8; 32];
            let mut cursor = Cursor::new(&bytes);
            let error = read_entries(&mut cursor, 1, true, 8, 12 + width).unwrap_err();
            assert!(matches!(error, Error::InvalidData(_)));
        }
    }

    #[test]
    fn filtered_entries_reject_truncated_size_and_mask() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x1234u64.to_le_bytes());
        bytes.extend_from_slice(&[0x56, 0x34, 0x12]);
        bytes.extend_from_slice(&0x1020_3040u32.to_le_bytes());
        for length in [8, 9, 10, 11, 12, 13, 14] {
            let mut cursor = Cursor::new(&bytes[..length]);
            assert!(read_entries(&mut cursor, 1, true, 8, 15).is_err());
        }
    }

    #[test]
    fn fahd_bad_signature() {
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(b"XXXX");
        let err = parse_header(&data, 0, 8, 8).unwrap_err();
        assert!(matches!(err, Error::InvalidFixedArraySignature { .. }));
    }

    #[test]
    fn fadb_bad_signature() {
        let header = FaHeader {
            client_id: 0,
            entry_size: 8,
            page_bits: 0,
            num_entries: 1,
            data_block_address: 0,
        };
        let mut data = vec![0u8; 64];
        data[0..4].copy_from_slice(b"XXXX");
        let err = parse_data_block(&data, 0, &header, 8).unwrap_err();
        assert!(matches!(err, Error::InvalidFixedArraySignature { .. }));
    }

    use crate::storage::BytesStorage;

    const DBLK_ADDR: u64 = 64;

    fn seal(mut buf: Vec<u8>) -> Vec<u8> {
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    fn fahd(num_entries: u64, page_bits: u8) -> Vec<u8> {
        let mut buf = b"FAHD".to_vec();
        buf.extend_from_slice(&[0, 0, 8, page_bits]);
        buf.extend_from_slice(&num_entries.to_le_bytes());
        buf.extend_from_slice(&DBLK_ADDR.to_le_bytes());
        seal(buf)
    }

    fn fadb_prefix() -> Vec<u8> {
        let mut buf = b"FADB".to_vec();
        buf.extend_from_slice(&[0, 0]);
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf
    }

    fn entry_bytes(first: u64, count: u64) -> Vec<u8> {
        (0..count)
            .flat_map(|i| (0x1000 + first + i).to_le_bytes())
            .collect()
    }

    /// Header at 0 and an unpaged data block of `count` entries at 64.
    fn unpaged_file(count: u64) -> Vec<u8> {
        let mut data = fahd(count, 0);
        data.resize(64, 0);
        let mut block = fadb_prefix();
        block.extend(entry_bytes(0, count));
        data.extend(seal(block));
        data
    }

    /// Header at 0 and a data block at 64 of 2^2-entry pages, of which pages
    /// 0 and 2 are initialized (bitmap bits numbered from the high bit).
    fn paged_file(count: u64) -> Vec<u8> {
        let mut data = fahd(count, 2);
        data.resize(64, 0);
        let mut block = fadb_prefix();
        block.push(0b1010_0000);
        data.extend(seal(block));
        for page in 0..count.div_ceil(4) {
            let first = page * 4;
            let entries = (count - first).min(4);
            let bytes = if page % 2 == 0 {
                entry_bytes(first, entries)
            } else {
                vec![0xff; usize::try_from(entries * 8).unwrap()]
            };
            data.extend(seal(bytes));
        }
        data
    }

    fn scan_all(
        data: &[u8],
        count: u64,
        bounds: Option<(&[u64], &[u64])>,
    ) -> Result<Vec<ChunkEntry>> {
        let in_memory =
            collect_fixed_array_chunk_entries(data, 0, 8, 8, &[count], None, &[1], bounds);
        let storage = BytesStorage::new(data.to_vec());
        let lazy = collect_fixed_array_chunk_entries_storage(
            &storage,
            0,
            8,
            8,
            &[count],
            None,
            &[1],
            bounds,
        );
        match (in_memory, lazy) {
            (Ok(a), Ok(b)) => {
                let addresses = |entries: &[ChunkEntry]| -> Vec<u64> {
                    entries.iter().map(|entry| entry.address).collect()
                };
                assert_eq!(addresses(&a), addresses(&b));
                Ok(a)
            }
            (Err(a), Err(b)) => {
                assert_eq!(a.to_string(), b.to_string());
                Err(a)
            }
            (a, b) => panic!("in-memory and storage scans disagree: {a:?} vs {b:?}"),
        }
    }

    fn addresses(entries: &[ChunkEntry]) -> Vec<u64> {
        entries.iter().map(|entry| entry.address).collect()
    }

    #[test]
    fn unpaged_block_reads_and_verifies() {
        let data = unpaged_file(5);
        let entries = scan_all(&data, 5, None).unwrap();
        assert_eq!(
            addresses(&entries),
            (0..5).map(|i| 0x1000 + i).collect::<Vec<_>>()
        );
        let entries = scan_all(&data, 5, Some((&[3], &[3]))).unwrap();
        assert_eq!(addresses(&entries), vec![0x1003]);
    }

    #[test]
    fn unpaged_block_bit_flips_fail_the_checksum() {
        let data = unpaged_file(5);
        // Prefix, entry, and the stored checksum itself.
        for offset in [DBLK_ADDR + 7, DBLK_ADDR + 14 + 9, DBLK_ADDR + 14 + 40] {
            let mut bad = data.clone();
            bad[usize::try_from(offset).unwrap()] ^= 0x04;
            for bounds in [None, Some((&[3u64][..], &[3u64][..]))] {
                let err = scan_all(&bad, 5, bounds).unwrap_err();
                assert!(
                    matches!(err, Error::ChecksumMismatch { .. }),
                    "{offset}: {err:?}"
                );
            }
        }
    }

    #[test]
    fn paged_block_reads_initialized_pages_only() {
        let data = paged_file(10);
        let entries = scan_all(&data, 10, None).unwrap();
        // Pages 0 (0-3) and 2 (8-9) are initialized; page 1 is garbage.
        assert_eq!(
            addresses(&entries),
            vec![0x1000, 0x1001, 0x1002, 0x1003, 0x1008, 0x1009]
        );
        for (idx, expected) in [(2u64, Some(0x1002)), (5, None), (9, Some(0x1009))] {
            let entries = scan_all(&data, 10, Some((&[idx], &[idx]))).unwrap();
            assert_eq!(
                addresses(&entries),
                expected.into_iter().collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn paged_block_bit_flips_fail_the_checksum() {
        let data = paged_file(10);
        let pages_start = DBLK_ADDR + 14 + 1 + 4;
        // Prefix/bitmap, first page, last (short) page.
        let cases = [
            (DBLK_ADDR + 8, Some((&[2u64][..], &[2u64][..]))),
            (DBLK_ADDR + 14, Some((&[2], &[2]))),
            (pages_start + 5, Some((&[2], &[2]))),
            (pages_start + 2 * 36 + 3, Some((&[9], &[9]))),
            (DBLK_ADDR + 8, None),
            (pages_start + 5, None),
            (pages_start + 2 * 36 + 3, None),
        ];
        for (offset, bounds) in cases {
            let mut bad = data.clone();
            bad[usize::try_from(offset).unwrap()] ^= 0x10;
            let err = scan_all(&bad, 10, bounds).unwrap_err();
            assert!(
                matches!(err, Error::ChecksumMismatch { .. }),
                "{offset}: {err:?}"
            );
        }
        // Corruption in an uninitialized page is never read.
        let mut garbage = data.clone();
        garbage[usize::try_from(pages_start + 36 + 2).unwrap()] ^= 0x10;
        assert!(scan_all(&garbage, 10, None).is_ok());
    }

    #[test]
    fn corrupted_header_fails_the_checksum() {
        let mut data = unpaged_file(5);
        data[9] ^= 0x01;
        let err = scan_all(&data, 5, None).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");
    }

    #[test]
    fn chunk_dims_are_validated() {
        let data = unpaged_file(5);
        for chunk_dims in [&[0u32][..], &[][..]] {
            for bounds in [None, Some((&[3u64][..], &[3u64][..]))] {
                let err = collect_fixed_array_chunk_entries(
                    &data,
                    0,
                    8,
                    8,
                    &[5],
                    None,
                    chunk_dims,
                    bounds,
                )
                .unwrap_err();
                assert!(matches!(err, Error::InvalidData(_)), "{err:?}");
                let storage = BytesStorage::new(data.clone());
                let err = collect_fixed_array_chunk_entries_storage(
                    &storage,
                    0,
                    8,
                    8,
                    &[5],
                    None,
                    chunk_dims,
                    bounds,
                )
                .unwrap_err();
                assert!(matches!(err, Error::InvalidData(_)), "{err:?}");
            }
        }
    }

    #[test]
    fn collect_fixed_array_storage_enforces_metadata_read_limit() {
        use crate::storage::RangeRequestStorage;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let mut hdr = Vec::new();
        hdr.extend_from_slice(&FAHD_SIGNATURE);
        hdr.push(0); // version
        hdr.push(0); // client_id
        hdr.push(8); // entry_size
        hdr.push(0); // page_bits (unpaged)
        hdr.extend_from_slice(&(32u64 << 20).to_le_bytes()); // 256 MiB block
        hdr.extend_from_slice(&64u64.to_le_bytes()); // data_block_address
        let csum = jenkins_lookup3(&hdr);
        hdr.extend_from_slice(&csum.to_le_bytes());

        let called = Arc::new(AtomicBool::new(false));
        let called_cb = Arc::clone(&called);
        let storage = RangeRequestStorage::new(1 << 30, move |off, len| {
            if off == 0 && len <= hdr.len() {
                return Ok(hdr[..len].to_vec());
            }
            if len > (64 << 20) {
                called_cb.store(true, Ordering::SeqCst);
            }
            Ok(vec![0u8; len.min(64)])
        });
        let err = collect_fixed_array_chunk_entries_storage(
            &storage,
            0,
            8,
            8,
            &[32 << 20],
            None,
            &[1],
            None,
        )
        .unwrap_err();
        assert!(matches!(err, Error::ResourceLimit(_)), "{err:?}");
        assert!(!called.load(Ordering::SeqCst));
    }

    use crate::io::tests::SpyStorage;

    fn chunk_summary(entries: &[ChunkEntry]) -> Vec<(u64, u64, u32, Vec<u64>)> {
        entries
            .iter()
            .map(|e| (e.address, e.size, e.filter_mask, e.offsets.clone()))
            .collect()
    }

    /// Build a paged Fixed Array with 32 entries (8 pages of 4 entries),
    /// initializing pages 0, 2, 4, 5, and 7 (bitmap 0b1010_1101).
    fn multi_page_file(filtered: bool) -> Vec<u8> {
        let count = 32u64;
        let entry_size = if filtered { 15u8 } else { 8u8 };
        let client_id = u8::from(filtered);
        let mut hdr = b"FAHD".to_vec();
        hdr.extend_from_slice(&[0, client_id, entry_size, 2]);
        hdr.extend_from_slice(&count.to_le_bytes());
        hdr.extend_from_slice(&DBLK_ADDR.to_le_bytes());
        let mut data = seal(hdr);
        data.resize(usize::try_from(DBLK_ADDR).unwrap(), 0);

        let mut block = b"FADB".to_vec();
        block.extend_from_slice(&[0, client_id]);
        block.extend_from_slice(&0u64.to_le_bytes());
        let bitmap = 0b1010_1101u8;
        block.push(bitmap);
        data.extend(seal(block));

        for page in 0..8usize {
            let first = (page as u64) * 4;
            let init = bitmap & (0x80 >> page) != 0;
            let mut page_buf = Vec::new();
            for i in 0..4u64 {
                if init {
                    let idx = first + i;
                    page_buf.extend_from_slice(&(0x1000 + idx).to_le_bytes());
                    if filtered {
                        let size = 64u64 + idx * 5;
                        page_buf.extend_from_slice(&size.to_le_bytes()[..3]);
                        let mask = (idx as u32) & 0x3;
                        page_buf.extend_from_slice(&mask.to_le_bytes());
                    }
                } else {
                    page_buf.extend(std::iter::repeat_n(0xffu8, usize::from(entry_size)));
                }
            }
            data.extend(seal(page_buf));
        }
        data
    }

    #[test]
    fn paged_fixed_array_queries_use_read_ranges_into_for_multi_page_reads() {
        let data = multi_page_file(false);
        let expected_bounded = collect_fixed_array_chunk_entries(
            &data,
            0,
            8,
            8,
            &[32],
            None,
            &[1],
            Some((&[0], &[31])),
        )
        .unwrap();
        assert_eq!(expected_bounded.len(), 20);

        // Bounded query spanning all 5 initialized pages: 2 read_range (FAHD + FADB head)
        // + 1 read_ranges_into of size 5 = 3 round-trips.
        let spy_bounded = SpyStorage::new(data.clone());
        let actual_bounded = collect_fixed_array_chunk_entries_storage(
            &spy_bounded,
            0,
            8,
            8,
            &[32],
            None,
            &[1],
            Some((&[0], &[31])),
        )
        .unwrap();
        assert_eq!(
            chunk_summary(&actual_bounded),
            chunk_summary(&expected_bounded)
        );
        assert_eq!(*spy_bounded.read_range_calls.lock().unwrap(), 2);
        assert_eq!(*spy_bounded.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(*spy_bounded.read_ranges_into_sizes.lock().unwrap(), vec![5]);
        assert_eq!(spy_bounded.total_round_trips(), 3);

        // ChunkSet query spanning 4 distinct initialized pages (0, 2, 4, 7) and 1 uninitialized (1).
        let set = ChunkSet::new(vec![vec![1, 5, 9, 17, 29]]);
        let spy_set = SpyStorage::new(data.clone());
        let actual_set = collect_fixed_array_chunk_entries_in_set_storage(
            &spy_set,
            0,
            8,
            8,
            &[32],
            None,
            &[1],
            &set,
        )
        .unwrap();
        assert_eq!(addresses(&actual_set), vec![0x1001, 0x1009, 0x1011, 0x101d]);
        assert_eq!(*spy_set.read_range_calls.lock().unwrap(), 2);
        assert_eq!(*spy_set.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(*spy_set.read_ranges_into_sizes.lock().unwrap(), vec![4]);
        assert_eq!(spy_set.total_round_trips(), 3);

        // Single-page query uses read_range (0 read_ranges_into calls).
        let spy_single = SpyStorage::new(data);
        let actual_single = collect_fixed_array_chunk_entries_storage(
            &spy_single,
            0,
            8,
            8,
            &[32],
            None,
            &[1],
            Some((&[0], &[3])),
        )
        .unwrap();
        assert_eq!(
            addresses(&actual_single),
            vec![0x1000, 0x1001, 0x1002, 0x1003]
        );
        assert_eq!(*spy_single.read_range_calls.lock().unwrap(), 3);
        assert!(spy_single.read_ranges_into_sizes.lock().unwrap().is_empty());
    }

    #[test]
    fn filtered_paged_fixed_array_queries_use_read_ranges_into_and_match_slice_scan() {
        let data = multi_page_file(true);
        let expected = collect_fixed_array_chunk_entries(
            &data,
            0,
            8,
            8,
            &[32],
            None,
            &[1],
            Some((&[0], &[31])),
        )
        .unwrap();
        assert_eq!(expected.len(), 20);

        let spy = SpyStorage::new(data);
        let actual = collect_fixed_array_chunk_entries_storage(
            &spy,
            0,
            8,
            8,
            &[32],
            None,
            &[1],
            Some((&[0], &[31])),
        )
        .unwrap();
        assert_eq!(chunk_summary(&actual), chunk_summary(&expected));
        assert_eq!(*spy.read_range_calls.lock().unwrap(), 2);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![5]);
    }

    #[test]
    fn fixed_array_max_dims_striding_matches_across_all_query_paths() {
        // 2-D dataset with current shape [4, 4], max_dims [8, 8], chunk_dims [2, 2] -> 4x4 FA grid.
        // Active chunks occupy slots (0,0)=0, (0,1)=1, (1,0)=4, (1,1)=5; slot 8 is stale (2,0).
        let count = 16u64;
        let mut hdr = b"FAHD".to_vec();
        hdr.extend_from_slice(&[0, 0, 8, 0]);
        hdr.extend_from_slice(&count.to_le_bytes());
        hdr.extend_from_slice(&DBLK_ADDR.to_le_bytes());
        let mut data = seal(hdr);
        data.resize(usize::try_from(DBLK_ADDR).unwrap(), 0);

        let mut block = b"FADB".to_vec();
        block.extend_from_slice(&[0, 0]);
        block.extend_from_slice(&0u64.to_le_bytes());
        for idx in 0..16u64 {
            let addr = match idx {
                0 => 0x2000,
                1 => 0x2001,
                4 => 0x2010,
                5 => 0x2011,
                8 => 0x2020,
                _ => u64::MAX,
            };
            block.extend_from_slice(&addr.to_le_bytes());
        }
        data.extend(seal(block));

        let expected = vec![
            (0x2000, 0, 0, vec![0, 0]),
            (0x2001, 0, 0, vec![0, 2]),
            (0x2010, 0, 0, vec![2, 0]),
            (0x2011, 0, 0, vec![2, 2]),
        ];
        let mem_all = collect_fixed_array_chunk_entries(
            &data,
            0,
            8,
            8,
            &[4, 4],
            Some(&[8, 8]),
            &[2, 2],
            None,
        )
        .unwrap();
        assert_eq!(chunk_summary(&mem_all), expected);

        let mem_bounded = collect_fixed_array_chunk_entries(
            &data,
            0,
            8,
            8,
            &[4, 4],
            Some(&[8, 8]),
            &[2, 2],
            Some((&[0, 0], &[1, 1])),
        )
        .unwrap();
        assert_eq!(chunk_summary(&mem_bounded), expected);

        let storage = BytesStorage::new(data);
        let st_all = collect_fixed_array_chunk_entries_storage(
            &storage,
            0,
            8,
            8,
            &[4, 4],
            Some(&[8, 8]),
            &[2, 2],
            None,
        )
        .unwrap();
        assert_eq!(chunk_summary(&st_all), expected);

        let st_bounded = collect_fixed_array_chunk_entries_storage(
            &storage,
            0,
            8,
            8,
            &[4, 4],
            Some(&[8, 8]),
            &[2, 2],
            Some((&[1, 0], &[1, 1])),
        )
        .unwrap();
        assert_eq!(chunk_summary(&st_bounded), expected[2..]);

        let set = ChunkSet::new(vec![vec![1], vec![0]]);
        let st_set = collect_fixed_array_chunk_entries_in_set_storage(
            &storage,
            0,
            8,
            8,
            &[4, 4],
            Some(&[8, 8]),
            &[2, 2],
            &set,
        )
        .unwrap();
        assert_eq!(chunk_summary(&st_set), expected[2..3]);
    }
}
