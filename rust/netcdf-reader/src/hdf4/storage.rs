//! Non-generic HDF4 special-element storage, chunking, and hyperslab engine.

use std::collections::HashSet;
use std::sync::OnceLock;

use hdf5_reader::storage::Storage;
use hdf5_reader::SecurityLimits;
use netcdf_core::byteswap::swap_endian_in_place;
use netcdf_core::{
    NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64,
    NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};

use crate::error::{Error, Result};
use crate::types::{
    checked_mul_u64, checked_shape_elements, checked_usize_from_u64, NcAttrValue, NcByteOrder,
    NcSliceInfo, NcSliceInfoElem, NcType, NcVariable,
};

use super::codecs::{
    decompress_stream, CompSpec, NbitParams, SzipParams, COMP_CODE_DEFLATE, COMP_CODE_NBIT,
    COMP_CODE_NONE, COMP_CODE_RLE, COMP_CODE_SKPHUFF, COMP_CODE_SZIP,
};
use super::dd::{DataDescriptor, DdIndex};
use super::tags::{
    decode_chunk_table, parse_vdata_header, read_u16_be, read_u32_be, ChunkTableEntry,
    DFTAG_COMPRESSED, DFTAG_LINKED, DFTAG_VH, DFTAG_VLINKED, DFTAG_VLINKED_DATA, DFTAG_VS,
};

pub(crate) const SPECIAL_LINKED: u16 = 1;
pub(crate) const SPECIAL_EXT: u16 = 2;
pub(crate) const SPECIAL_COMP: u16 = 3;
pub(crate) const SPECIAL_VLINKED: u16 = 4;
pub(crate) const SPECIAL_CHUNKED: u16 = 5;

const MAX_SPECIAL_DEPTH: usize = 8;
const MAX_SPECIAL_HEADER_BYTES: usize = 1024 * 1024;
const MAX_SPECIAL_HEADER_WINDOW_BYTES: usize = 4 * 1024 * 1024;
const MAX_CHUNK_IO_WINDOW_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct LinkedSpan {
    pub(crate) stream_start: u64,
    pub(crate) stream_end: u64,
    pub(crate) file_offset: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct ChunkDimDef {
    pub(crate) chunk_length: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct ChunkedSpec {
    pub(crate) dims: Vec<ChunkDimDef>,
    pub(crate) fill_value: Vec<u8>,
    pub(crate) chunk_table_ref: u16,
    pub(crate) comp: Option<CompSpec>,
}

/// Physical storage layout for an HDF4 SDS or Vdata payload.
#[derive(Debug)]
pub(crate) enum Hdf4VarLayout {
    Unwritten,
    Contiguous {
        offset: u64,
        length: u64,
    },
    Linked {
        logical_len: u64,
        spans: Vec<LinkedSpan>,
    },
    Compressed {
        uncomp_len: u64,
        data_ref: u16,
        comp: CompSpec,
    },
    Chunked {
        spec: ChunkedSpec,
        table: OnceLock<Vec<ChunkTableEntry>>,
    },
}

impl Hdf4VarLayout {
    pub(crate) fn chunk_shape(&self) -> Option<Vec<u64>> {
        match self {
            Self::Chunked { spec, .. } => Some(spec.dims.iter().map(|d| d.chunk_length).collect()),
            _ => None,
        }
    }

    pub(crate) fn deflate_level(&self) -> Option<u32> {
        match self {
            Self::Compressed { comp, .. } => comp.deflate_level_hint(),
            Self::Chunked { spec, .. } => spec.comp.and_then(CompSpec::deflate_level_hint),
            _ => None,
        }
    }
}

fn parse_comp_params(comp_type: u16, body: &[u8]) -> Result<CompSpec> {
    match comp_type {
        COMP_CODE_NONE => Ok(CompSpec::None),
        COMP_CODE_RLE => Ok(CompSpec::Rle),
        COMP_CODE_NBIT => {
            if body.len() < 16 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_COMP N-bit parameters truncated".to_string(),
                ));
            }
            let nt = read_u32_be(body, 0)?;
            let sign_ext = read_u16_be(body, 4)? != 0;
            let fill_one = read_u16_be(body, 6)? != 0;
            let start_bit = read_u32_be(body, 8)?;
            let bit_len = read_u32_be(body, 12)?;
            Ok(CompSpec::Nbit(NbitParams {
                nt,
                sign_ext,
                fill_one,
                start_bit,
                bit_len,
            }))
        }
        COMP_CODE_SKPHUFF => {
            if body.len() < 4 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_COMP Skipping-Huffman parameters truncated".to_string(),
                ));
            }
            let skip_size = usize::try_from(read_u32_be(body, 0)?).map_err(|_| {
                Error::InvalidData("HDF4 Skipping-Huffman skip_size exceeds usize".into())
            })?;
            Ok(CompSpec::Skphuff { skip_size })
        }
        COMP_CODE_DEFLATE => Ok(CompSpec::Deflate),
        COMP_CODE_SZIP => {
            if body.len() < 20 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_COMP SZIP parameters truncated".to_string(),
                ));
            }
            let options_mask = read_u32_be(body, 0)?;
            let pixels_per_block = read_u32_be(body, 4)?;
            let pixels_per_scanline = read_u32_be(body, 8)?;
            let bits_per_pixel = read_u32_be(body, 12)?;
            Ok(CompSpec::Szip(SzipParams {
                options_mask,
                pixels_per_block,
                pixels_per_scanline,
                bits_per_pixel,
            }))
        }
        other => Err(Error::UnsupportedFeature(format!(
            "unsupported HDF4 compression code {other}"
        ))),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared linked/vlinked table traversal parameterized by entry parser"
)]
fn parse_linked_table_spans(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    logical_len: u64,
    first_ref: u16,
    table_tag: u16,
    blk_tag: u16,
    entry_size: usize,
    parse_entry: fn(&[u8], u64) -> (u64, u16),
    limits: &SecurityLimits,
) -> Result<Vec<LinkedSpan>> {
    let max_tables = limits.max_visited_objects;
    let mut visited = HashSet::new();
    let mut spans = Vec::new();
    let mut cur_stream_off = 0u64;
    let mut cur_ref = first_ref;
    let mut table_count = 0usize;

    while cur_ref != 0 && cur_stream_off < logical_len {
        if !visited.insert(cur_ref) {
            return Err(Error::InvalidData(format!(
                "cycle detected in HDF4 linked table (tag={table_tag}) at ref={cur_ref}"
            )));
        }
        table_count += 1;
        if table_count > max_tables {
            return Err(Error::Hdf5(hdf5_reader::error::Error::ResourceLimit(
                format!("HDF4 linked table chain ({table_count}) exceeds limit ({max_tables})"),
            )));
        }
        let table_dd = dd_index.get(table_tag, cur_ref).ok_or_else(|| {
            Error::InvalidData(format!(
                "missing HDF4 linked table tag={table_tag} ref={cur_ref}"
            ))
        })?;
        let table_bytes = dd_index.read_dd_payload(storage, table_dd, 4 * 1024 * 1024)?;
        if table_bytes.len() < 2 {
            return Err(Error::InvalidData(format!(
                "HDF4 linked table (tag={table_tag}) shorter than 2 bytes"
            )));
        }
        let next_ref = read_u16_be(&table_bytes, 0)?;
        for entry in table_bytes[2..].chunks_exact(entry_size) {
            if cur_stream_off >= logical_len {
                break;
            }
            let remaining = logical_len.saturating_sub(cur_stream_off);
            let (declared_len, blk_ref) = parse_entry(entry, remaining);
            if blk_ref == 0 || declared_len == 0 {
                continue;
            }
            let blk_dd = dd_index.get(blk_tag, blk_ref).ok_or_else(|| {
                Error::InvalidData(format!(
                    "missing HDF4 linked block tag={blk_tag} ref={blk_ref}"
                ))
            })?;
            if blk_dd.is_unwritten() {
                continue;
            }
            let take = declared_len.min(u64::from(blk_dd.length)).min(remaining);
            if take == 0 {
                continue;
            }
            let file_offset = u64::from(blk_dd.offset);
            if file_offset.saturating_add(take) > storage.len() {
                return Err(Error::UnexpectedEof {
                    offset: file_offset,
                    needed: take,
                    available: storage.len().saturating_sub(file_offset),
                });
            }
            spans.push(LinkedSpan {
                stream_start: cur_stream_off,
                stream_end: cur_stream_off.saturating_add(take),
                file_offset,
            });
            cur_stream_off = cur_stream_off.saturating_add(take);
        }
        cur_ref = next_ref;
    }
    Ok(spans)
}

fn parse_linked_spans(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    logical_len: u64,
    first_link_ref: u16,
    limits: &SecurityLimits,
) -> Result<Vec<LinkedSpan>> {
    parse_linked_table_spans(
        storage,
        dd_index,
        logical_len,
        first_link_ref,
        DFTAG_LINKED,
        DFTAG_LINKED,
        2,
        |entry, remaining| (remaining, u16::from_be_bytes([entry[0], entry[1]])),
        limits,
    )
}

fn parse_vlinked_spans(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    logical_len: u64,
    first_ref: u16,
    limits: &SecurityLimits,
) -> Result<Vec<LinkedSpan>> {
    parse_linked_table_spans(
        storage,
        dd_index,
        logical_len,
        first_ref,
        DFTAG_VLINKED,
        DFTAG_VLINKED_DATA,
        6,
        |entry, _remaining| {
            let declared_len =
                u64::from(u32::from_be_bytes([entry[0], entry[1], entry[2], entry[3]]));
            let blk_ref = u16::from_be_bytes([entry[4], entry[5]]);
            (declared_len, blk_ref)
        },
        limits,
    )
}

fn parse_special_comp_header(hdr: &[u8]) -> Result<(u64, u16, CompSpec)> {
    if hdr.len() < 14 {
        return Err(Error::InvalidData(
            "HDF4 SPECIAL_COMP header shorter than 14 bytes".to_string(),
        ));
    }
    let uncomp_len = u64::from(read_u32_be(hdr, 4)?);
    let data_ref = read_u16_be(hdr, 8)?;
    let comp_type = read_u16_be(hdr, 12)?;
    let comp = parse_comp_params(comp_type, &hdr[14..])?;
    Ok((uncomp_len, data_ref, comp))
}

fn validate_dd_extent(
    storage_len: u64,
    dd: &DataDescriptor,
    max_bytes: usize,
    length_context: &str,
) -> Result<(u64, usize)> {
    let offset = u64::from(dd.offset);
    let length_u64 = u64::from(dd.length);
    if offset.saturating_add(length_u64) > storage_len {
        return Err(Error::UnexpectedEof {
            offset,
            needed: length_u64,
            available: storage_len.saturating_sub(offset),
        });
    }
    let len = checked_usize_from_u64(length_u64, length_context)?;
    if len > max_bytes {
        return Err(Error::InvalidData(format!(
            "HDF4 contiguous read ({len} bytes) exceeds limit ({max_bytes})"
        )));
    }
    Ok((offset, len))
}

/// Partition `ranges` (expected sorted by offset) into memory-bounded windows of
/// at most `max_window_bytes` (each window contains at least one range) and
/// invoke `on_item(index, bytes)` for each fetched range.
fn for_each_range_window<F>(
    storage: &dyn Storage,
    ranges: &[(u64, usize)],
    max_window_bytes: usize,
    context: &str,
    mut on_item: F,
) -> Result<()>
where
    F: FnMut(usize, &[u8]) -> Result<()>,
{
    let mut start = 0usize;
    while start < ranges.len() {
        let mut end = start;
        let mut window_bytes = 0usize;
        while let Some(&(_, len)) = ranges.get(end) {
            if end > start && window_bytes.saturating_add(len) > max_window_bytes {
                break;
            }
            window_bytes = window_bytes.checked_add(len).ok_or_else(|| {
                Error::InvalidData(format!("{context} window byte size overflow"))
            })?;
            end += 1;
        }
        let window = ranges
            .get(start..end)
            .ok_or_else(|| Error::InvalidData(format!("{context} range window out of bounds")))?;
        if let &[(offset, len)] = window {
            let buf = storage.read_range(offset, len)?;
            on_item(start, buf.as_ref())?;
        } else {
            let mut buf = Vec::new();
            buf.try_reserve_exact(window_bytes).map_err(|_| {
                Error::InvalidData(format!(
                    "cannot allocate {window_bytes} bytes for {context}"
                ))
            })?;
            buf.resize(window_bytes, 0);
            let mut spans = Vec::with_capacity(window.len());
            {
                let mut ops = Vec::with_capacity(window.len());
                let mut rest = buf.as_mut_slice();
                let mut pos = 0usize;
                for &(offset, len) in window {
                    let (head, tail) = rest.split_at_mut_checked(len).ok_or_else(|| {
                        Error::InvalidData(format!("{context} buffer split out of bounds"))
                    })?;
                    ops.push((offset, head));
                    spans.push((pos, pos + len));
                    pos += len;
                    rest = tail;
                }
                storage.read_ranges_into(&mut ops)?;
            }
            for (rel_idx, &(s, e)) in spans.iter().enumerate() {
                let slice = buf
                    .get(s..e)
                    .ok_or_else(|| Error::InvalidData(format!("{context} span out of bounds")))?;
                on_item(start + rel_idx, slice)?;
            }
        }
        start = end;
    }
    Ok(())
}

/// Parse an HDF4 DD into its physical [`Hdf4VarLayout`].
pub(crate) fn parse_dd_layout(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    dd: Option<&DataDescriptor>,
    limits: &SecurityLimits,
) -> Result<Hdf4VarLayout> {
    let Some(dd) = dd else {
        return Ok(Hdf4VarLayout::Unwritten);
    };
    if dd.is_unwritten() {
        return Ok(Hdf4VarLayout::Unwritten);
    }
    if !dd.is_special {
        let offset = u64::from(dd.offset);
        let length = u64::from(dd.length);
        if offset.saturating_add(length) > storage.len() {
            return Err(Error::UnexpectedEof {
                offset,
                needed: length,
                available: storage.len().saturating_sub(offset),
            });
        }
        return Ok(Hdf4VarLayout::Contiguous { offset, length });
    }

    let hdr = dd_index.read_dd_payload(storage, dd, MAX_SPECIAL_HEADER_BYTES)?;
    let sp_type = read_u16_be(&hdr, 0)?;
    match sp_type {
        SPECIAL_LINKED => {
            if hdr.len() < 16 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_LINKED header shorter than 16 bytes".to_string(),
                ));
            }
            let logical_len = u64::from(read_u32_be(&hdr, 2)?);
            let link_ref = read_u16_be(&hdr, 14)?;
            let spans = parse_linked_spans(storage, dd_index, logical_len, link_ref, limits)?;
            Ok(Hdf4VarLayout::Linked { logical_len, spans })
        }
        SPECIAL_VLINKED => {
            if hdr.len() < 8 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_VLINKED header shorter than 8 bytes".to_string(),
                ));
            }
            let logical_len = u64::from(read_u32_be(&hdr, 2)?);
            let first_ref = read_u16_be(&hdr, hdr.len() - 2)?;
            let spans = parse_vlinked_spans(storage, dd_index, logical_len, first_ref, limits)?;
            Ok(Hdf4VarLayout::Linked { logical_len, spans })
        }
        SPECIAL_EXT => Err(Error::UnsupportedFeature(
            "HDF4 external data elements (SPECIAL_EXT) are not supported".to_string(),
        )),
        SPECIAL_COMP => {
            let (uncomp_len, data_ref, comp) = parse_special_comp_header(&hdr)?;
            Ok(Hdf4VarLayout::Compressed {
                uncomp_len,
                data_ref,
                comp,
            })
        }
        SPECIAL_CHUNKED => {
            if hdr.len() < 39 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_CHUNKED header shorter than 39 bytes".to_string(),
                ));
            }
            let flag = read_u32_be(&hdr, 7)?;
            let _logical_len = u64::from(read_u32_be(&hdr, 11)?);
            let chunk_table_ref = read_u16_be(&hdr, 25)?;
            let ndims = usize::try_from(read_u32_be(&hdr, 31)?).map_err(|_| {
                Error::InvalidData("HDF4 SPECIAL_CHUNKED ndims exceeds usize".into())
            })?;
            let dims_end = 35usize
                .checked_add(ndims.checked_mul(12).ok_or_else(|| {
                    Error::InvalidData("HDF4 SPECIAL_CHUNKED dim table overflow".into())
                })?)
                .ok_or_else(|| Error::InvalidData("HDF4 SPECIAL_CHUNKED offset overflow".into()))?;
            if hdr.len() < dims_end + 4 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_CHUNKED dimension records truncated".to_string(),
                ));
            }
            let mut dims = Vec::with_capacity(ndims);
            let mut pos = 35usize;
            for _ in 0..ndims {
                let _dim_length = u64::from(read_u32_be(&hdr, pos + 4)?);
                let chunk_length = u64::from(read_u32_be(&hdr, pos + 8)?);
                if chunk_length == 0 {
                    return Err(Error::InvalidData(
                        "HDF4 chunk length must be non-zero".to_string(),
                    ));
                }
                dims.push(ChunkDimDef { chunk_length });
                pos += 12;
            }
            let fill_val_len = usize::try_from(read_u32_be(&hdr, pos)?).map_err(|_| {
                Error::InvalidData("HDF4 chunk fill value length exceeds usize".into())
            })?;
            pos += 4;
            let fill_end = pos.checked_add(fill_val_len).ok_or_else(|| {
                Error::InvalidData("HDF4 chunk fill value offset overflow".into())
            })?;
            let fill_value = hdr
                .get(pos..fill_end)
                .ok_or_else(|| {
                    Error::InvalidData("HDF4 SPECIAL_CHUNKED fill value truncated".into())
                })?
                .to_vec();
            pos = fill_end;

            let comp = if (flag & 0xFF) == u32::from(SPECIAL_COMP) && hdr.len() >= pos + 10 {
                let sub_sp = read_u16_be(&hdr, pos)?;
                if sub_sp == SPECIAL_COMP {
                    let comp_type = read_u16_be(&hdr, pos + 8)?;
                    Some(parse_comp_params(comp_type, &hdr[pos + 10..])?)
                } else {
                    None
                }
            } else {
                None
            };

            Ok(Hdf4VarLayout::Chunked {
                spec: ChunkedSpec {
                    dims,
                    fill_value,
                    chunk_table_ref,
                    comp,
                },
                table: OnceLock::new(),
            })
        }
        other => Err(Error::UnsupportedFeature(format!(
            "unsupported HDF4 special element type {other}"
        ))),
    }
}

/// Read the complete decoded bytes of any plain or special element `(base_tag, ref_id)`.
pub(crate) fn read_tag_ref_bytes(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    base_tag: u16,
    ref_id: u16,
    limits: &SecurityLimits,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    read_tag_ref_bytes_depth(storage, dd_index, base_tag, ref_id, limits, max_bytes, 0)
}

fn read_tag_ref_bytes_depth(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    base_tag: u16,
    ref_id: u16,
    limits: &SecurityLimits,
    max_bytes: usize,
    depth: usize,
) -> Result<Vec<u8>> {
    if depth >= MAX_SPECIAL_DEPTH {
        return Err(Error::InvalidData(
            "HDF4 special element nesting exceeds safety depth".to_string(),
        ));
    }
    let dd = dd_index.get(base_tag, ref_id).ok_or_else(|| {
        Error::InvalidData(format!(
            "missing HDF4 element (tag={base_tag}, ref={ref_id})"
        ))
    })?;
    let layout = parse_dd_layout(storage, dd_index, Some(dd), limits)?;
    read_layout_all_bytes_depth(storage, dd_index, &layout, limits, max_bytes, depth)
}

fn read_layout_all_bytes_depth(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    layout: &Hdf4VarLayout,
    limits: &SecurityLimits,
    max_bytes: usize,
    depth: usize,
) -> Result<Vec<u8>> {
    match layout {
        Hdf4VarLayout::Unwritten => Ok(Vec::new()),
        Hdf4VarLayout::Contiguous { offset, length } => {
            let len = checked_usize_from_u64(*length, "HDF4 contiguous element length")?;
            if len > max_bytes {
                return Err(Error::InvalidData(format!(
                    "HDF4 contiguous read ({len} bytes) exceeds limit ({max_bytes})"
                )));
            }
            Ok(storage.read_range(*offset, len)?.as_ref().to_vec())
        }
        Hdf4VarLayout::Linked { logical_len, spans } => {
            let len = checked_usize_from_u64(*logical_len, "HDF4 linked element length")?;
            if len > max_bytes {
                return Err(Error::InvalidData(format!(
                    "HDF4 linked read ({len} bytes) exceeds limit ({max_bytes})"
                )));
            }
            let mut out = vec![0u8; len];
            read_linked_range(storage, spans, 0, &mut out)?;
            Ok(out)
        }
        Hdf4VarLayout::Compressed {
            uncomp_len,
            data_ref,
            comp,
        } => {
            let expected = checked_usize_from_u64(*uncomp_len, "HDF4 compressed output size")?;
            if expected > max_bytes {
                return Err(Error::InvalidData(format!(
                    "HDF4 decompressed size ({expected} bytes) exceeds limit ({max_bytes})"
                )));
            }
            let comp_cap = expected.saturating_mul(2).saturating_add(1024 * 1024);
            let raw_comp = read_tag_ref_bytes_depth(
                storage,
                dd_index,
                DFTAG_COMPRESSED,
                *data_ref,
                limits,
                comp_cap,
                depth + 1,
            )?;
            decompress_stream(&raw_comp, comp, expected, max_bytes)
        }
        Hdf4VarLayout::Chunked { .. } => Err(Error::UnsupportedFeature(
            "nested chunked HDF4 elements are not supported".to_string(),
        )),
    }
}

/// Read a byte range `[stream_offset, stream_offset + dst.len())` from linked spans.
fn read_linked_range(
    storage: &dyn Storage,
    spans: &[LinkedSpan],
    stream_offset: u64,
    dst: &mut [u8],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let req_end = stream_offset
        .checked_add(dst.len() as u64)
        .ok_or_else(|| Error::InvalidData("HDF4 linked stream range overflow".into()))?;
    let mut overlaps: Vec<(u64, usize, usize)> = Vec::new();
    for span in spans {
        if span.stream_end <= stream_offset {
            continue;
        }
        if span.stream_start >= req_end {
            break;
        }
        let overlap_start = stream_offset.max(span.stream_start);
        let overlap_end = req_end.min(span.stream_end);
        let count = usize::try_from(overlap_end - overlap_start)
            .map_err(|_| Error::InvalidData("HDF4 linked overlap exceeds usize".into()))?;
        let dst_off = usize::try_from(overlap_start - stream_offset)
            .map_err(|_| Error::InvalidData("HDF4 linked dst offset exceeds usize".into()))?;
        let file_off = span.file_offset + (overlap_start - span.stream_start);
        overlaps.push((file_off, dst_off, count));
    }

    match overlaps.as_slice() {
        [] => Ok(()),
        &[(file_off, dst_off, count)] => {
            let slice = dst
                .get_mut(dst_off..dst_off + count)
                .ok_or_else(|| Error::InvalidData("HDF4 linked dst range out of bounds".into()))?;
            storage.read_range_into(file_off, slice)?;
            Ok(())
        }
        _ => {
            let mut ops: Vec<(u64, &mut [u8])> = Vec::with_capacity(overlaps.len());
            let mut cursor = 0usize;
            let mut rest = dst;
            for (file_off, dst_off, count) in overlaps {
                let skip = dst_off.checked_sub(cursor).ok_or_else(|| {
                    Error::InvalidData("HDF4 linked spans out of stream order".into())
                })?;
                let (_, after_skip) = rest.split_at_mut_checked(skip).ok_or_else(|| {
                    Error::InvalidData("HDF4 linked dst skip out of bounds".into())
                })?;
                let (span_dst, tail) = after_skip.split_at_mut_checked(count).ok_or_else(|| {
                    Error::InvalidData("HDF4 linked dst slice out of bounds".into())
                })?;
                ops.push((file_off, span_dst));
                cursor = dst_off + count;
                rest = tail;
            }
            ops.sort_by_key(|(off, _)| *off);
            storage.read_ranges_into(&mut ops)?;
            Ok(())
        }
    }
}

/// Default NetCDF fill pattern in the variable's `NcByteOrder`.
pub(crate) fn resolve_fill_pattern(
    var: &NcVariable,
    order: NcByteOrder,
    chunk_fill: Option<&[u8]>,
) -> Vec<u8> {
    let elem_size = var.dtype.size().unwrap_or(1);
    if let Some(attr) = var.attribute("_FillValue") {
        if let Some(bytes) = encode_attr_as_fill(&attr.value, &var.dtype, order) {
            if bytes.len() == elem_size {
                return bytes;
            }
        }
    }
    if let Some(cf) = chunk_fill {
        if cf.len() == elem_size {
            return cf.to_vec();
        }
    }
    default_fill_pattern(&var.dtype, order)
}

fn encode_attr_as_fill(val: &NcAttrValue, dtype: &NcType, order: NcByteOrder) -> Option<Vec<u8>> {
    let le = order == NcByteOrder::Little;
    match (val, dtype) {
        (NcAttrValue::Bytes(v), NcType::Byte) if !v.is_empty() => Some(vec![v[0] as u8]),
        (NcAttrValue::UBytes(v), NcType::UByte) if !v.is_empty() => Some(vec![v[0]]),
        (NcAttrValue::Chars(s), NcType::Char) => {
            Some(vec![s.as_bytes().first().copied().unwrap_or(0)])
        }
        (NcAttrValue::Shorts(v), NcType::Short) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::UShorts(v), NcType::UShort) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::Ints(v), NcType::Int) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::UInts(v), NcType::UInt) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::Int64s(v), NcType::Int64) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::UInt64s(v), NcType::UInt64) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::Floats(v), NcType::Float) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        (NcAttrValue::Doubles(v), NcType::Double) if !v.is_empty() => Some(if le {
            v[0].to_le_bytes().to_vec()
        } else {
            v[0].to_be_bytes().to_vec()
        }),
        _ => None,
    }
}

fn default_fill_pattern(dtype: &NcType, order: NcByteOrder) -> Vec<u8> {
    let le = order == NcByteOrder::Little;
    match dtype {
        NcType::Byte => vec![NC_FILL_BYTE as u8],
        NcType::UByte => vec![NC_FILL_UBYTE],
        NcType::Char => vec![NC_FILL_CHAR],
        NcType::Short => {
            if le {
                NC_FILL_SHORT.to_le_bytes().to_vec()
            } else {
                NC_FILL_SHORT.to_be_bytes().to_vec()
            }
        }
        NcType::UShort => {
            if le {
                NC_FILL_USHORT.to_le_bytes().to_vec()
            } else {
                NC_FILL_USHORT.to_be_bytes().to_vec()
            }
        }
        NcType::Int => {
            if le {
                NC_FILL_INT.to_le_bytes().to_vec()
            } else {
                NC_FILL_INT.to_be_bytes().to_vec()
            }
        }
        NcType::UInt => {
            if le {
                NC_FILL_UINT.to_le_bytes().to_vec()
            } else {
                NC_FILL_UINT.to_be_bytes().to_vec()
            }
        }
        NcType::Int64 => {
            if le {
                NC_FILL_INT64.to_le_bytes().to_vec()
            } else {
                NC_FILL_INT64.to_be_bytes().to_vec()
            }
        }
        NcType::UInt64 => {
            if le {
                NC_FILL_UINT64.to_le_bytes().to_vec()
            } else {
                NC_FILL_UINT64.to_be_bytes().to_vec()
            }
        }
        NcType::Float => {
            if le {
                NC_FILL_FLOAT.to_le_bytes().to_vec()
            } else {
                NC_FILL_FLOAT.to_be_bytes().to_vec()
            }
        }
        NcType::Double => {
            if le {
                NC_FILL_DOUBLE.to_le_bytes().to_vec()
            } else {
                NC_FILL_DOUBLE.to_be_bytes().to_vec()
            }
        }
        _ => vec![0u8],
    }
}

fn fill_pattern_buffer(dst: &mut [u8], pattern: &[u8]) {
    if dst.is_empty() || pattern.is_empty() {
        return;
    }
    if pattern.len() == 1 {
        dst.fill(pattern[0]);
        return;
    }
    for chunk in dst.chunks_exact_mut(pattern.len()) {
        chunk.copy_from_slice(pattern);
    }
}

#[derive(Debug, Clone)]
struct ResolvedAxis {
    start: u64,
    step: u64,
    count: usize,
    indexed: bool,
}

fn resolve_selection(
    shape: &[u64],
    selection: &NcSliceInfo,
) -> Result<(Vec<ResolvedAxis>, Vec<usize>, usize)> {
    if selection.selections.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "selection rank {} does not match variable rank {}",
            selection.selections.len(),
            shape.len()
        )));
    }
    let mut axes = Vec::with_capacity(shape.len());
    let mut result_shape = Vec::new();
    let mut result_elements = 1usize;

    for (dim, (sel, &dim_size)) in selection.selections.iter().zip(shape.iter()).enumerate() {
        match *sel {
            NcSliceInfoElem::Index(idx) => {
                if idx >= dim_size {
                    return Err(Error::InvalidData(format!(
                        "index {idx} out of bounds for dimension {dim} (size {dim_size})"
                    )));
                }
                axes.push(ResolvedAxis {
                    start: idx,
                    step: 1,
                    count: 1,
                    indexed: true,
                });
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if step == 0 {
                    return Err(Error::InvalidData("slice step cannot be 0".to_string()));
                }
                if start > dim_size {
                    return Err(Error::InvalidData(format!(
                        "slice start {start} out of bounds for dimension {dim} (size {dim_size})"
                    )));
                }
                let actual_end = if end == u64::MAX {
                    dim_size
                } else {
                    end.min(dim_size)
                };
                let count_u64 = if start >= actual_end {
                    0
                } else {
                    actual_end.saturating_sub(start).div_ceil(step)
                };
                let count = checked_usize_from_u64(count_u64, "HDF4 slice result dimension")?;
                result_shape.push(count);
                result_elements = result_elements.checked_mul(count).ok_or_else(|| {
                    Error::InvalidData("HDF4 slice result element count overflow".into())
                })?;
                axes.push(ResolvedAxis {
                    start,
                    step,
                    count,
                    indexed: false,
                });
            }
        }
    }
    Ok((axes, result_shape, result_elements))
}

fn row_major_strides_u64(dims: &[u64]) -> Result<Vec<u64>> {
    netcdf_core::row_major_strides(dims).map_err(Into::into)
}

pub(crate) fn load_chunk_table<'a>(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    spec: &ChunkedSpec,
    table_lock: &'a OnceLock<Vec<ChunkTableEntry>>,
    limits: &SecurityLimits,
) -> Result<&'a Vec<ChunkTableEntry>> {
    if let Some(cached) = table_lock.get() {
        return Ok(cached);
    }
    let vh_bytes = read_tag_ref_bytes(
        storage,
        dd_index,
        DFTAG_VH,
        spec.chunk_table_ref,
        limits,
        1024 * 1024,
    )?;
    let vh = parse_vdata_header(&vh_bytes)?;
    let vs_bytes = if vh.nentries == 0 {
        Vec::new()
    } else {
        read_tag_ref_bytes(
            storage,
            dd_index,
            DFTAG_VS,
            spec.chunk_table_ref,
            limits,
            64 * 1024 * 1024,
        )?
    };
    let entries = decode_chunk_table(&vh, &vs_bytes, spec.dims.len())?;
    let _ = table_lock.set(entries);
    table_lock
        .get()
        .ok_or_else(|| Error::InvalidData("HDF4 chunk table cache init failed".into()))
}

fn read_linear_byte_range(
    storage: &dyn Storage,
    layout: &Hdf4VarLayout,
    byte_off: u64,
    dst: &mut [u8],
) -> Result<()> {
    match layout {
        Hdf4VarLayout::Contiguous { offset, length } => {
            let end = byte_off.saturating_add(dst.len() as u64);
            if end > *length {
                return Err(Error::InvalidData(format!(
                    "HDF4 contiguous read range {byte_off}..{end} exceeds element length {length}"
                )));
            }
            storage.read_range_into(offset + byte_off, dst)?;
            Ok(())
        }
        Hdf4VarLayout::Linked { logical_len, spans } => {
            let end = byte_off.saturating_add(dst.len() as u64);
            if end > *logical_len {
                return Err(Error::InvalidData(format!(
                    "HDF4 linked read range {byte_off}..{end} exceeds length {logical_len}"
                )));
            }
            read_linked_range(storage, spans, byte_off, dst)
        }
        _ => Err(Error::InvalidData(
            "read_linear_byte_range called on non-linear layout".to_string(),
        )),
    }
}

/// Non-generic full-variable raw byte reader returning `(bytes, shape)` in `var`'s `NcByteOrder`.
pub(crate) fn read_var_raw_bytes(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    var: &NcVariable,
    layout: &Hdf4VarLayout,
    order: NcByteOrder,
    limits: &SecurityLimits,
    max_read_bytes: usize,
) -> Result<(Vec<u8>, Vec<usize>)> {
    let selection = NcSliceInfo::all(var.ndim());
    read_var_raw_bytes_slice(
        storage,
        dd_index,
        var,
        layout,
        &selection,
        order,
        limits,
        max_read_bytes,
    )
}

/// Non-generic hyperslab raw byte reader returning `(bytes, result_shape)` in `var`'s `NcByteOrder`.
#[expect(
    clippy::too_many_arguments,
    reason = "non-generic storage read entry passing parsed HDF4 metadata"
)]
pub(crate) fn read_var_raw_bytes_slice(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    var: &NcVariable,
    layout: &Hdf4VarLayout,
    selection: &NcSliceInfo,
    order: NcByteOrder,
    limits: &SecurityLimits,
    max_read_bytes: usize,
) -> Result<(Vec<u8>, Vec<usize>)> {
    let shape = var.shape();
    let (axes, result_shape, result_elements) = resolve_selection(&shape, selection)?;
    let elem_size = var.dtype.size()?;
    let total_bytes = result_elements.checked_mul(elem_size).ok_or_else(|| {
        Error::InvalidData(format!(
            "HDF4 variable '{}' selection byte size exceeds usize",
            var.name
        ))
    })?;
    if total_bytes > max_read_bytes {
        return Err(Error::InvalidData(format!(
            "HDF4 variable '{}' read requires {total_bytes} bytes, exceeding max_read_bytes ({max_read_bytes})",
            var.name
        )));
    }
    if result_elements == 0 {
        return Ok((Vec::new(), result_shape));
    }

    let is_full_slice = axes
        .iter()
        .all(|a| !a.indexed && a.start == 0 && a.step == 1)
        && axes.iter().zip(&shape).all(|(a, &d)| a.count as u64 == d);

    if let Hdf4VarLayout::Compressed { .. } = layout {
        let full_elems = checked_shape_elements(&shape, "HDF4 compressed element count")?;
        let full_bytes = checked_usize_from_u64(
            checked_mul_u64(full_elems, elem_size as u64, "HDF4 compressed byte length")?,
            "HDF4 compressed buffer size",
        )?;
        let mut decomp =
            read_layout_all_bytes_depth(storage, dd_index, layout, limits, max_read_bytes, 0)?;
        if decomp.len() < full_bytes {
            return Err(Error::InvalidData(format!(
                "HDF4 variable '{}' decompressed length {} < expected {full_bytes}",
                var.name,
                decomp.len()
            )));
        }
        if is_full_slice {
            decomp.truncate(total_bytes);
            return Ok((decomp, result_shape));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total_bytes).map_err(|_| {
            Error::InvalidData(format!(
                "cannot allocate {total_bytes} bytes for HDF4 variable '{}'",
                var.name
            ))
        })?;
        out.resize(total_bytes, 0);
        scatter_strided_from_slice(&decomp, &shape, &axes, elem_size, &mut out)?;
        return Ok((out, result_shape));
    }

    let chunk_fill = match layout {
        Hdf4VarLayout::Chunked { spec, .. } if !spec.fill_value.is_empty() => {
            Some(spec.fill_value.as_slice())
        }
        _ => None,
    };
    let fill_pattern = resolve_fill_pattern(var, order, chunk_fill);

    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {total_bytes} bytes for HDF4 variable '{}'",
            var.name
        ))
    })?;
    out.resize(total_bytes, 0);

    match layout {
        Hdf4VarLayout::Unwritten => {
            if fill_pattern.iter().any(|&b| b != 0) {
                fill_pattern_buffer(&mut out, &fill_pattern);
            }
        }
        Hdf4VarLayout::Contiguous { length, .. }
        | Hdf4VarLayout::Linked {
            logical_len: length,
            ..
        } => {
            let full_elems = checked_shape_elements(&shape, "HDF4 variable element count")?;
            let expected_full_bytes =
                checked_mul_u64(full_elems, elem_size as u64, "HDF4 variable byte length")?;
            if *length < expected_full_bytes && fill_pattern.iter().any(|&b| b != 0) {
                fill_pattern_buffer(&mut out, &fill_pattern);
            }
            if is_full_slice && *length >= expected_full_bytes {
                read_linear_byte_range(storage, layout, 0, &mut out)?;
            } else {
                extract_strided_linear(
                    storage,
                    layout,
                    *length,
                    &shape,
                    &axes,
                    elem_size,
                    &fill_pattern,
                    &mut out,
                )?;
            }
        }
        Hdf4VarLayout::Chunked { spec, table } => {
            if fill_pattern.iter().any(|&b| b != 0) {
                fill_pattern_buffer(&mut out, &fill_pattern);
            }
            let entries = load_chunk_table(storage, dd_index, spec, table, limits)?;
            read_chunked_hyperslab(
                storage, dd_index, spec, entries, &shape, &axes, elem_size, limits, &mut out,
            )?;
        }
        Hdf4VarLayout::Compressed { .. } => unreachable!(),
    }

    Ok((out, result_shape))
}

#[expect(
    clippy::too_many_arguments,
    reason = "hyperslab scatter across contiguous or linked HDF4 storage"
)]
fn extract_strided_linear(
    storage: &dyn Storage,
    layout: &Hdf4VarLayout,
    avail_bytes: u64,
    shape: &[u64],
    axes: &[ResolvedAxis],
    elem_size: usize,
    fill_pattern: &[u8],
    out: &mut [u8],
) -> Result<()> {
    if shape.is_empty() {
        let take = elem_size.min(avail_bytes as usize);
        if take == elem_size {
            read_linear_byte_range(storage, layout, 0, out)?;
        } else {
            fill_pattern_buffer(out, fill_pattern);
        }
        return Ok(());
    }

    let strides = row_major_strides_u64(shape)?;
    let mut tail_start = axes.len();
    while tail_start > 0 {
        let ax = &axes[tail_start - 1];
        if ax.indexed || ax.step != 1 {
            break;
        }
        tail_start -= 1;
        let is_full = ax.start == 0 && (ax.count as u64) == shape[tail_start];
        if !is_full {
            break;
        }
    }
    // Check if the innermost dimension is contiguous unit-stride; if so, merge trailing full dims.
    let tail_elems = axes[tail_start..]
        .iter()
        .try_fold(1usize, |acc, a| acc.checked_mul(a.count))
        .unwrap_or(1);
    let block_bytes = tail_elems.saturating_mul(elem_size);

    let outer_dims: Vec<usize> = axes[..tail_start].iter().map(|a| a.count).collect();
    let total_blocks = outer_dims
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .unwrap_or(0);
    let mut coords = vec![0usize; tail_start];

    for blk_idx in 0..total_blocks {
        let mut elem_off = 0u64;
        for d in 0..tail_start {
            let src_c = axes[d].start + (coords[d] as u64) * axes[d].step;
            elem_off = elem_off.saturating_add(src_c.saturating_mul(strides[d]));
        }
        if tail_start < axes.len() {
            elem_off =
                elem_off.saturating_add(axes[tail_start].start.saturating_mul(strides[tail_start]));
        }
        let byte_off = elem_off.saturating_mul(elem_size as u64);
        let dst_off = blk_idx * block_bytes;
        let dst_slice = &mut out[dst_off..dst_off + block_bytes];
        if byte_off.saturating_add(block_bytes as u64) <= avail_bytes {
            read_linear_byte_range(storage, layout, byte_off, dst_slice)?;
        } else {
            fill_pattern_buffer(dst_slice, fill_pattern);
        }

        for d in (0..tail_start).rev() {
            coords[d] += 1;
            if coords[d] < outer_dims[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

fn scatter_strided_from_slice(
    src: &[u8],
    shape: &[u64],
    axes: &[ResolvedAxis],
    elem_size: usize,
    out: &mut [u8],
) -> Result<()> {
    if shape.is_empty() {
        out.copy_from_slice(&src[..elem_size]);
        return Ok(());
    }
    let strides = row_major_strides_u64(shape)?;
    let ndim = axes.len();
    let total_out_elems = out.len() / elem_size;
    let mut coords = vec![0usize; ndim];
    for out_idx in 0..total_out_elems {
        let mut src_elem = 0u64;
        for d in 0..ndim {
            let src_c = axes[d].start + (coords[d] as u64) * axes[d].step;
            src_elem = src_elem.saturating_add(src_c.saturating_mul(strides[d]));
        }
        let src_off = (src_elem as usize) * elem_size;
        let dst_off = out_idx * elem_size;
        out[dst_off..dst_off + elem_size].copy_from_slice(&src[src_off..src_off + elem_size]);
        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < axes[d].count {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(())
}

struct IntersectingChunk {
    chk_tag: u16,
    chk_ref: u16,
    dd: DataDescriptor,
    axis_hits: Vec<Vec<(usize, usize)>>,
}

struct CompressedChunkTask {
    chunk_idx: usize,
    comp_offset: u64,
    comp_len: usize,
    expected: usize,
    comp: CompSpec,
}

struct ChunkScatterContext<'a> {
    chunk_bytes: usize,
    chunk_strides: &'a [usize],
    axis_out_stride: &'a [usize],
    elem_size: usize,
}

impl ChunkScatterContext<'_> {
    fn scatter(
        &self,
        chunk_payload: &[u8],
        chk_tag: u16,
        chk_ref: u16,
        axis_hits: &[Vec<(usize, usize)>],
        out: &mut [u8],
    ) -> Result<()> {
        if chunk_payload.len() < self.chunk_bytes {
            return Err(Error::InvalidData(format!(
                "HDF4 chunk (tag={chk_tag}, ref={chk_ref}) decoded {} bytes, expected {}",
                chunk_payload.len(),
                self.chunk_bytes
            )));
        }

        let ndim = axis_hits.len();
        let mut hit_idx = vec![0usize; ndim];
        loop {
            let mut src_elem = 0usize;
            let mut dst_elem = 0usize;
            for d in 0..ndim {
                let (lc, oc) = axis_hits[d][hit_idx[d]];
                src_elem += lc * self.chunk_strides[d];
                dst_elem += oc * self.axis_out_stride[d];
            }
            let src_off = src_elem * self.elem_size;
            let dst_off = dst_elem * self.elem_size;
            out[dst_off..dst_off + self.elem_size]
                .copy_from_slice(&chunk_payload[src_off..src_off + self.elem_size]);

            let mut carry = false;
            for d in (0..ndim).rev() {
                hit_idx[d] += 1;
                if hit_idx[d] < axis_hits[d].len() {
                    carry = true;
                    break;
                }
                hit_idx[d] = 0;
            }
            if !carry {
                break;
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hyperslab scatter over sparse/compressed HDF4 chunks"
)]
fn read_chunked_hyperslab(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    spec: &ChunkedSpec,
    entries: &[ChunkTableEntry],
    shape: &[u64],
    axes: &[ResolvedAxis],
    elem_size: usize,
    limits: &SecurityLimits,
    out: &mut [u8],
) -> Result<()> {
    read_chunked_hyperslab_with_budget(
        storage,
        dd_index,
        spec,
        entries,
        shape,
        axes,
        elem_size,
        limits,
        MAX_CHUNK_IO_WINDOW_BYTES,
        MAX_SPECIAL_HEADER_WINDOW_BYTES,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "hyperslab scatter parameterized by window budgets for testing"
)]
fn read_chunked_hyperslab_with_budget(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    spec: &ChunkedSpec,
    entries: &[ChunkTableEntry],
    shape: &[u64],
    axes: &[ResolvedAxis],
    elem_size: usize,
    limits: &SecurityLimits,
    chunk_window_bytes: usize,
    header_window_bytes: usize,
    out: &mut [u8],
) -> Result<()> {
    let ndim = spec.dims.len();
    if ndim != shape.len() || ndim != axes.len() {
        return Err(Error::InvalidData(
            "HDF4 chunked rank does not match variable rank".to_string(),
        ));
    }
    let chunk_shape_usize: Vec<usize> = spec
        .dims
        .iter()
        .map(|d| checked_usize_from_u64(d.chunk_length, "HDF4 chunk dimension"))
        .collect::<Result<_>>()?;
    let chunk_elems = chunk_shape_usize
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| Error::InvalidData("HDF4 chunk element count overflow".into()))?;
    let chunk_bytes = chunk_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidData("HDF4 chunk byte size overflow".into()))?;
    if (chunk_bytes as u64) > limits.max_chunk_bytes {
        return Err(Error::Hdf5(hdf5_reader::error::Error::ResourceLimit(
            format!(
                "HDF4 chunk byte size ({chunk_bytes}) exceeds SecurityLimits::max_chunk_bytes ({})",
                limits.max_chunk_bytes
            ),
        )));
    }
    let chunk_limit =
        usize::try_from(limits.max_chunk_bytes).map_or(chunk_bytes, |lim| chunk_bytes.min(lim));
    let chunk_strides = crate::scatter::row_major_strides(&chunk_shape_usize);

    let out_shape_all: Vec<usize> = axes
        .iter()
        .filter(|a| !a.indexed)
        .map(|a| a.count)
        .collect();
    let out_strides_all = crate::scatter::row_major_strides(&out_shape_all);
    let mut axis_out_stride = vec![0usize; ndim];
    let mut out_dim_idx = 0usize;
    for d in 0..ndim {
        if !axes[d].indexed {
            axis_out_stride[d] = out_strides_all[out_dim_idx];
            out_dim_idx += 1;
        }
    }

    let scatter_ctx = ChunkScatterContext {
        chunk_bytes,
        chunk_strides: &chunk_strides,
        axis_out_stride: &axis_out_stride,
        elem_size,
    };

    // Collect all intersecting written chunk descriptors before issuing I/O.
    let mut intersecting = Vec::new();
    for entry in entries {
        if entry.origin.len() != ndim {
            continue;
        }
        // Per-axis intersecting pairs (local_coord_in_chunk, output_coord_along_axis)
        let mut axis_hits: Vec<Vec<(usize, usize)>> = Vec::with_capacity(ndim);
        let mut intersects = true;
        for d in 0..ndim {
            let chunk_len = spec.dims[d].chunk_length;
            let c_start = entry.origin[d].saturating_mul(chunk_len);
            let c_end = c_start.saturating_add(chunk_len).min(shape[d]);
            let ax = &axes[d];
            if c_start >= c_end || ax.count == 0 {
                intersects = false;
                break;
            }
            let ax_first = ax.start;
            let ax_last = ax.start + ((ax.count as u64 - 1).saturating_mul(ax.step));
            if ax_last < c_start || ax_first >= c_end {
                intersects = false;
                break;
            }
            let k_min = if ax_first >= c_start {
                0usize
            } else {
                usize::try_from((c_start - ax_first).div_ceil(ax.step)).unwrap_or(usize::MAX)
            };
            let k_max_excl = usize::try_from(((c_end - 1) - ax_first) / ax.step + 1)
                .unwrap_or(ax.count)
                .min(ax.count);
            if k_min >= k_max_excl {
                intersects = false;
                break;
            }
            let mut hits = Vec::with_capacity(k_max_excl - k_min);
            for k in k_min..k_max_excl {
                let global_c = ax_first + (k as u64) * ax.step;
                let local_c = (global_c - c_start) as usize;
                let out_c = if ax.indexed { 0 } else { k };
                hits.push((local_c, out_c));
            }
            axis_hits.push(hits);
        }
        if !intersects {
            continue;
        }

        let dd = dd_index.get(entry.chk_tag, entry.chk_ref).ok_or_else(|| {
            Error::InvalidData(format!(
                "missing HDF4 element (tag={}, ref={})",
                entry.chk_tag, entry.chk_ref
            ))
        })?;
        if dd.is_unwritten() {
            continue;
        }

        intersecting.push(IntersectingChunk {
            chk_tag: entry.chk_tag,
            chk_ref: entry.chk_ref,
            dd: *dd,
            axis_hits,
        });
    }

    if intersecting.is_empty() {
        return Ok(());
    }

    // Single-chunk fast path avoids sorting and range-window allocation overhead.
    if intersecting.len() == 1 {
        let hit = &intersecting[0];
        let chunk_payload = read_tag_ref_bytes(
            storage,
            dd_index,
            hit.chk_tag,
            hit.chk_ref,
            limits,
            chunk_limit,
        )?;
        return scatter_ctx.scatter(
            &chunk_payload,
            hit.chk_tag,
            hit.chk_ref,
            &hit.axis_hits,
            out,
        );
    }

    let mut plain_chunks = Vec::new();
    let mut special_chunks = Vec::new();
    for hit in intersecting {
        if hit.dd.is_special {
            special_chunks.push(hit);
        } else {
            plain_chunks.push(hit);
        }
    }

    let storage_len = storage.len();

    // Plain contiguous chunks: validate bounds up front, sort by offset, and
    // read in memory-bounded windows via Storage::read_ranges_into.
    if !plain_chunks.is_empty() {
        plain_chunks.sort_by_key(|c| u64::from(c.dd.offset));
        let mut ranges = Vec::with_capacity(plain_chunks.len());
        for hit in &plain_chunks {
            let (offset, len) = validate_dd_extent(
                storage_len,
                &hit.dd,
                chunk_limit,
                "HDF4 contiguous element length",
            )?;
            if len < chunk_bytes {
                return Err(Error::InvalidData(format!(
                    "HDF4 chunk (tag={}, ref={}) decoded {len} bytes, expected {chunk_bytes}",
                    hit.chk_tag, hit.chk_ref
                )));
            }
            ranges.push((offset, len));
        }
        for_each_range_window(
            storage,
            &ranges,
            chunk_window_bytes,
            "HDF4 plain chunk read",
            |idx, payload| {
                let hit = &plain_chunks[idx];
                scatter_ctx.scatter(payload, hit.chk_tag, hit.chk_ref, &hit.axis_hits, out)
            },
        )?;
    }

    // Special chunks: two-pass batched fetch for SPECIAL_COMP, with fallback to
    // read_tag_ref_bytes for SPECIAL_LINKED / SPECIAL_VLINKED / nested special.
    if !special_chunks.is_empty() {
        special_chunks.sort_by_key(|c| u64::from(c.dd.offset));
        let mut header_ranges = Vec::with_capacity(special_chunks.len());
        for hit in &special_chunks {
            let hdr_len = usize::try_from(hit.dd.length).map_err(|_| {
                Error::InvalidData("HDF4 element length exceeds platform usize".into())
            })?;
            if hdr_len > MAX_SPECIAL_HEADER_BYTES {
                return Err(Error::InvalidData(format!(
                    "HDF4 element (tag={}, ref={}) length {hdr_len} exceeds limit {MAX_SPECIAL_HEADER_BYTES}",
                    hit.dd.base_tag, hit.dd.ref_id
                )));
            }
            let hdr_offset = u64::from(hit.dd.offset);
            if hdr_offset.saturating_add(hdr_len as u64) > storage_len {
                return Err(Error::UnexpectedEof {
                    offset: hdr_offset,
                    needed: hdr_len as u64,
                    available: storage_len.saturating_sub(hdr_offset),
                });
            }
            header_ranges.push((hdr_offset, hdr_len));
        }

        let mut compressed_tasks = Vec::new();
        let mut fallback_indices = Vec::new();

        // Pass 1: fetch special element headers in bounded offset-sorted windows.
        for_each_range_window(
            storage,
            &header_ranges,
            header_window_bytes,
            "HDF4 special chunk header read",
            |idx, hdr| {
                let sp_type = read_u16_be(hdr, 0)?;
                if sp_type != SPECIAL_COMP {
                    fallback_indices.push(idx);
                    return Ok(());
                }
                let (uncomp_len, data_ref, comp) = parse_special_comp_header(hdr)?;
                let expected = checked_usize_from_u64(uncomp_len, "HDF4 compressed output size")?;
                if expected > chunk_limit {
                    return Err(Error::InvalidData(format!(
                        "HDF4 decompressed size ({expected} bytes) exceeds limit ({chunk_limit})"
                    )));
                }
                let comp_cap = expected.saturating_mul(2).saturating_add(1024 * 1024);
                let comp_dd = dd_index.get(DFTAG_COMPRESSED, data_ref).ok_or_else(|| {
                    Error::InvalidData(format!(
                        "missing HDF4 element (tag={DFTAG_COMPRESSED}, ref={data_ref})"
                    ))
                })?;
                if comp_dd.is_special || comp_dd.is_unwritten() {
                    fallback_indices.push(idx);
                    return Ok(());
                }
                let (comp_offset, comp_len) = validate_dd_extent(
                    storage_len,
                    comp_dd,
                    comp_cap,
                    "HDF4 contiguous element length",
                )?;
                compressed_tasks.push(CompressedChunkTask {
                    chunk_idx: idx,
                    comp_offset,
                    comp_len,
                    expected,
                    comp,
                });
                Ok(())
            },
        )?;

        // Pass 2: fetch plain contiguous DFTAG_COMPRESSED payloads in bounded
        // offset-sorted windows, decompress, and scatter into `out`.
        if !compressed_tasks.is_empty() {
            compressed_tasks.sort_by_key(|t| t.comp_offset);
            let comp_ranges: Vec<(u64, usize)> = compressed_tasks
                .iter()
                .map(|t| (t.comp_offset, t.comp_len))
                .collect();
            for_each_range_window(
                storage,
                &comp_ranges,
                chunk_window_bytes,
                "HDF4 compressed chunk payload read",
                |task_idx, raw_comp| {
                    let task = &compressed_tasks[task_idx];
                    let decoded =
                        decompress_stream(raw_comp, &task.comp, task.expected, chunk_limit)?;
                    let hit = &special_chunks[task.chunk_idx];
                    scatter_ctx.scatter(&decoded, hit.chk_tag, hit.chk_ref, &hit.axis_hits, out)
                },
            )?;
        }

        // Fallback path for SPECIAL_LINKED, SPECIAL_VLINKED, unwritten or nested
        // special DFTAG_COMPRESSED descriptors.
        for idx in fallback_indices {
            let hit = &special_chunks[idx];
            let chunk_payload = read_tag_ref_bytes(
                storage,
                dd_index,
                hit.chk_tag,
                hit.chk_ref,
                limits,
                chunk_limit,
            )?;
            scatter_ctx.scatter(
                &chunk_payload,
                hit.chk_tag,
                hit.chk_ref,
                &hit.axis_hits,
                out,
            )?;
        }
    }

    Ok(())
}

macro_rules! impl_promote_bytes {
    ($fn_name:ident, $out_ty:ty, $doc:literal) => {
        #[doc = $doc]
        pub(crate) fn $fn_name(
            raw: &[u8],
            dtype: &NcType,
            order: NcByteOrder,
        ) -> Result<Vec<$out_ty>> {
            let le = order == NcByteOrder::Little;
            match dtype {
                NcType::Byte => Ok(raw.iter().map(|&b| (b as i8) as $out_ty).collect()),
                NcType::UByte => Ok(raw.iter().map(|&b| b as $out_ty).collect()),
                NcType::Short => Ok(raw
                    .chunks_exact(2)
                    .map(|c| {
                        (if le {
                            i16::from_le_bytes([c[0], c[1]])
                        } else {
                            i16::from_be_bytes([c[0], c[1]])
                        }) as $out_ty
                    })
                    .collect()),
                NcType::UShort => Ok(raw
                    .chunks_exact(2)
                    .map(|c| {
                        (if le {
                            u16::from_le_bytes([c[0], c[1]])
                        } else {
                            u16::from_be_bytes([c[0], c[1]])
                        }) as $out_ty
                    })
                    .collect()),
                NcType::Int => Ok(raw
                    .chunks_exact(4)
                    .map(|c| {
                        (if le {
                            i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        }) as $out_ty
                    })
                    .collect()),
                NcType::UInt => Ok(raw
                    .chunks_exact(4)
                    .map(|c| {
                        (if le {
                            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        }) as $out_ty
                    })
                    .collect()),
                NcType::Int64 => Ok(raw
                    .chunks_exact(8)
                    .map(|c| {
                        let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                        (if le {
                            i64::from_le_bytes(a)
                        } else {
                            i64::from_be_bytes(a)
                        }) as $out_ty
                    })
                    .collect()),
                NcType::UInt64 => Ok(raw
                    .chunks_exact(8)
                    .map(|c| {
                        let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                        (if le {
                            u64::from_le_bytes(a)
                        } else {
                            u64::from_be_bytes(a)
                        }) as $out_ty
                    })
                    .collect()),
                NcType::Float => Ok(raw
                    .chunks_exact(4)
                    .map(|c| {
                        (if le {
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        }) as $out_ty
                    })
                    .collect()),
                NcType::Double => Ok(raw
                    .chunks_exact(8)
                    .map(|c| {
                        let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                        (if le {
                            f64::from_le_bytes(a)
                        } else {
                            f64::from_be_bytes(a)
                        }) as $out_ty
                    })
                    .collect()),
                other => Err(Error::TypeMismatch {
                    expected: "numeric type".to_string(),
                    actual: format!("{other:?}"),
                }),
            }
        }
    };
}

impl_promote_bytes!(
    promote_bytes_to_f64,
    f64,
    "Non-generic promotion of packed numeric bytes in `order` to `Vec<f64>`."
);
impl_promote_bytes!(
    promote_bytes_to_f32,
    f32,
    "Non-generic promotion of packed numeric bytes in `order` to `Vec<f32>`."
);

/// Normalize `raw` in-place from `order` into big-endian so `NcReadType::decode_bulk_be_into`
/// can decode via SIMD regardless of source endianness.
pub(crate) fn normalize_to_be_if_needed(raw: &mut [u8], elem_size: usize, order: NcByteOrder) {
    if order == NcByteOrder::Little && elem_size > 1 {
        swap_endian_in_place(raw, elem_size);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use hdf5_reader::storage::{BytesStorage, StorageBuffer};

    use super::*;

    struct CountingStorage {
        inner: BytesStorage,
        read_range_calls: AtomicUsize,
        read_range_into_calls: AtomicUsize,
        read_ranges_into_calls: AtomicUsize,
        ranges_sorted: AtomicBool,
    }

    impl CountingStorage {
        fn new(bytes: Vec<u8>) -> Self {
            Self {
                inner: BytesStorage::new(bytes),
                read_range_calls: AtomicUsize::new(0),
                read_range_into_calls: AtomicUsize::new(0),
                read_ranges_into_calls: AtomicUsize::new(0),
                ranges_sorted: AtomicBool::new(true),
            }
        }
    }

    impl Storage for CountingStorage {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
            self.read_range_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.read_range(offset, len)
        }

        fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
            self.read_range_into_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.read_range_into(offset, dst)
        }

        fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> hdf5_reader::error::Result<()> {
            self.read_ranges_into_calls.fetch_add(1, Ordering::Relaxed);
            let sorted = ops.windows(2).all(|w| w[0].0 <= w[1].0);
            if !sorted {
                self.ranges_sorted.store(false, Ordering::Relaxed);
            }
            for (offset, dst) in ops.iter_mut() {
                self.inner.read_range_into(*offset, dst)?;
            }
            Ok(())
        }
    }

    #[test]
    fn linked_range_uses_read_ranges_into_for_multiple_spans_and_direct_for_single() {
        // Backing file has 3 spans laid out in reverse order of stream offset.
        let mut backing = vec![0u8; 64];
        backing[40..48].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        backing[20..28].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        backing[0..8].copy_from_slice(&[17, 18, 19, 20, 21, 22, 23, 24]);

        let spans = vec![
            LinkedSpan {
                stream_start: 0,
                stream_end: 8,
                file_offset: 40,
            },
            LinkedSpan {
                stream_start: 8,
                stream_end: 16,
                file_offset: 20,
            },
            LinkedSpan {
                stream_start: 16,
                stream_end: 24,
                file_offset: 0,
            },
        ];

        // Multi-span read across all 3 spans -> 1 sorted read_ranges_into call.
        let storage = CountingStorage::new(backing.clone());
        let mut out = vec![0u8; 20];
        read_linked_range(&storage, &spans, 2, &mut out).expect("multi-span linked read");
        assert_eq!(out, (3u8..=22u8).collect::<Vec<u8>>());
        assert_eq!(storage.read_ranges_into_calls.load(Ordering::Relaxed), 1);
        assert_eq!(storage.read_range_into_calls.load(Ordering::Relaxed), 0);
        assert!(storage.ranges_sorted.load(Ordering::Relaxed));

        // Single-span read -> direct read_range_into, 0 read_ranges_into calls.
        let storage_single = CountingStorage::new(backing);
        let mut out_single = vec![0u8; 4];
        read_linked_range(&storage_single, &spans, 10, &mut out_single)
            .expect("single-span linked read");
        assert_eq!(out_single, vec![11, 12, 13, 14]);
        assert_eq!(
            storage_single
                .read_ranges_into_calls
                .load(Ordering::Relaxed),
            0
        );
        assert_eq!(
            storage_single.read_range_into_calls.load(Ordering::Relaxed),
            1
        );
    }

    #[test]
    fn chunked_hyperslab_splits_windows_under_tight_memory_budget() {
        // Build minimal HDF4 file containing 4 plain 8-byte chunks (i32[2] each).
        let mut raw = Vec::new();
        raw.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
        raw.extend_from_slice(&4u16.to_be_bytes());
        raw.extend_from_slice(&0u32.to_be_bytes());
        let dd_start = raw.len();
        raw.resize(dd_start + 4 * 12, 0);

        for idx in 0..4usize {
            let ref_id = (10 + idx) as u16;
            let off = raw.len() as u32;
            let a = (idx as i32) * 10 + 1;
            let b = (idx as i32) * 10 + 2;
            raw.extend_from_slice(&a.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
            let slot = dd_start + idx * 12;
            raw[slot..slot + 2].copy_from_slice(&61u16.to_be_bytes());
            raw[slot + 2..slot + 4].copy_from_slice(&ref_id.to_be_bytes());
            raw[slot + 4..slot + 8].copy_from_slice(&off.to_be_bytes());
            raw[slot + 8..slot + 12].copy_from_slice(&8u32.to_be_bytes());
        }

        let limits = SecurityLimits::default();
        let storage = CountingStorage::new(raw);
        let dd_index = DdIndex::parse(&storage, &limits).expect("parse dd index");
        storage.read_range_calls.store(0, Ordering::Relaxed);

        let spec = ChunkedSpec {
            dims: vec![ChunkDimDef { chunk_length: 2 }],
            fill_value: Vec::new(),
            chunk_table_ref: 0,
            comp: None,
        };
        let entries: Vec<ChunkTableEntry> = (0..4u64)
            .rev()
            .map(|o| ChunkTableEntry {
                origin: vec![o],
                chk_tag: 61,
                chk_ref: (10 + o) as u16,
            })
            .collect();
        let axes = vec![ResolvedAxis {
            start: 0,
            step: 1,
            count: 8,
            indexed: false,
        }];
        let mut out = vec![0u8; 32];
        // Window budget = 16 bytes => 2 chunks per window => 2 read_ranges_into calls.
        read_chunked_hyperslab_with_budget(
            &storage,
            &dd_index,
            &spec,
            &entries,
            &[8],
            &axes,
            4,
            &limits,
            16,
            4096,
            &mut out,
        )
        .expect("windowed chunk read");

        assert_eq!(storage.read_ranges_into_calls.load(Ordering::Relaxed), 2);
        assert_eq!(storage.read_range_calls.load(Ordering::Relaxed), 0);
        assert!(storage.ranges_sorted.load(Ordering::Relaxed));

        let decoded: Vec<i32> = out
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded, vec![1, 2, 11, 12, 21, 22, 31, 32]);
    }
}
