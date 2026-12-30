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

fn parse_linked_spans(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    logical_len: u64,
    first_link_ref: u16,
    limits: &SecurityLimits,
) -> Result<Vec<LinkedSpan>> {
    let max_tables = limits.max_visited_objects.max(65_536);
    let mut visited = HashSet::new();
    let mut spans = Vec::new();
    let mut cur_stream_off = 0u64;
    let mut cur_ref = first_link_ref;
    let mut table_count = 0usize;

    while cur_ref != 0 && cur_stream_off < logical_len {
        if !visited.insert(cur_ref) {
            return Err(Error::InvalidData(format!(
                "cycle detected in HDF4 DFTAG_LINKED table at ref={cur_ref}"
            )));
        }
        table_count += 1;
        if table_count > max_tables {
            return Err(Error::InvalidData(format!(
                "HDF4 linked block table chain exceeds limit ({max_tables})"
            )));
        }
        let table_dd = dd_index.get(DFTAG_LINKED, cur_ref).ok_or_else(|| {
            Error::InvalidData(format!("missing HDF4 DFTAG_LINKED table ref={cur_ref}"))
        })?;
        let table_bytes = dd_index.read_dd_payload(storage, table_dd, 4 * 1024 * 1024)?;
        if table_bytes.len() < 2 {
            return Err(Error::InvalidData(
                "HDF4 DFTAG_LINKED table shorter than 2 bytes".to_string(),
            ));
        }
        let next_ref = read_u16_be(&table_bytes, 0)?;
        for entry in table_bytes[2..].chunks_exact(2) {
            if cur_stream_off >= logical_len {
                break;
            }
            let blk_ref = u16::from_be_bytes([entry[0], entry[1]]);
            if blk_ref == 0 {
                continue;
            }
            let blk_dd = dd_index.get(DFTAG_LINKED, blk_ref).ok_or_else(|| {
                Error::InvalidData(format!("missing HDF4 DFTAG_LINKED block ref={blk_ref}"))
            })?;
            if blk_dd.is_unwritten() {
                continue;
            }
            let remaining = logical_len.saturating_sub(cur_stream_off);
            let take = u64::from(blk_dd.length).min(remaining);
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

fn parse_vlinked_spans(
    storage: &dyn Storage,
    dd_index: &DdIndex,
    logical_len: u64,
    first_ref: u16,
    limits: &SecurityLimits,
) -> Result<Vec<LinkedSpan>> {
    let max_tables = limits.max_visited_objects.max(65_536);
    let mut visited = HashSet::new();
    let mut spans = Vec::new();
    let mut cur_stream_off = 0u64;
    let mut cur_ref = first_ref;
    let mut table_count = 0usize;

    while cur_ref != 0 && cur_stream_off < logical_len {
        if !visited.insert(cur_ref) {
            return Err(Error::InvalidData(format!(
                "cycle detected in HDF4 DFTAG_VLINKED table at ref={cur_ref}"
            )));
        }
        table_count += 1;
        if table_count > max_tables {
            return Err(Error::InvalidData(format!(
                "HDF4 VLINKED table chain exceeds limit ({max_tables})"
            )));
        }
        let table_dd = dd_index.get(DFTAG_VLINKED, cur_ref).ok_or_else(|| {
            Error::InvalidData(format!("missing HDF4 DFTAG_VLINKED table ref={cur_ref}"))
        })?;
        let table_bytes = dd_index.read_dd_payload(storage, table_dd, 4 * 1024 * 1024)?;
        if table_bytes.len() < 2 {
            return Err(Error::InvalidData(
                "HDF4 DFTAG_VLINKED table shorter than 2 bytes".to_string(),
            ));
        }
        let next_ref = read_u16_be(&table_bytes, 0)?;
        for entry in table_bytes[2..].chunks_exact(6) {
            if cur_stream_off >= logical_len {
                break;
            }
            let declared_len =
                u64::from(u32::from_be_bytes([entry[0], entry[1], entry[2], entry[3]]));
            let blk_ref = u16::from_be_bytes([entry[4], entry[5]]);
            if blk_ref == 0 || declared_len == 0 {
                continue;
            }
            let blk_dd = dd_index.get(DFTAG_VLINKED_DATA, blk_ref).ok_or_else(|| {
                Error::InvalidData(format!(
                    "missing HDF4 DFTAG_VLINKED_DATA block ref={blk_ref}"
                ))
            })?;
            if blk_dd.is_unwritten() {
                continue;
            }
            let remaining = logical_len.saturating_sub(cur_stream_off);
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

    let hdr = dd_index.read_dd_payload(storage, dd, 1024 * 1024)?;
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
            if hdr.len() < 14 {
                return Err(Error::InvalidData(
                    "HDF4 SPECIAL_COMP header shorter than 14 bytes".to_string(),
                ));
            }
            let uncomp_len = u64::from(read_u32_be(&hdr, 4)?);
            let data_ref = read_u16_be(&hdr, 8)?;
            let comp_type = read_u16_be(&hdr, 12)?;
            let comp = parse_comp_params(comp_type, &hdr[14..])?;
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
        storage.read_range_into(file_off, &mut dst[dst_off..dst_off + count])?;
    }
    Ok(())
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

fn row_major_strides_usize(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for d in (0..dims.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1].saturating_mul(dims[d + 1]);
    }
    strides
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
            fill_pattern_buffer(&mut out, &fill_pattern);
        }
        Hdf4VarLayout::Contiguous { length, .. }
        | Hdf4VarLayout::Linked {
            logical_len: length,
            ..
        } => {
            let full_elems = checked_shape_elements(&shape, "HDF4 variable element count")?;
            let expected_full_bytes =
                checked_mul_u64(full_elems, elem_size as u64, "HDF4 variable byte length")?;
            if *length < expected_full_bytes {
                fill_pattern_buffer(&mut out, &fill_pattern);
            }
            if axes
                .iter()
                .all(|a| !a.indexed && a.start == 0 && a.step == 1)
                && axes.iter().zip(&shape).all(|(a, &d)| a.count as u64 == d)
                && *length >= expected_full_bytes
            {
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
        Hdf4VarLayout::Compressed { .. } => {
            let full_elems = checked_shape_elements(&shape, "HDF4 compressed element count")?;
            let full_bytes = checked_usize_from_u64(
                checked_mul_u64(full_elems, elem_size as u64, "HDF4 compressed byte length")?,
                "HDF4 compressed buffer size",
            )?;
            let decomp =
                read_layout_all_bytes_depth(storage, dd_index, layout, limits, max_read_bytes, 0)?;
            if decomp.len() < full_bytes {
                return Err(Error::InvalidData(format!(
                    "HDF4 variable '{}' decompressed length {} < expected {full_bytes}",
                    var.name,
                    decomp.len()
                )));
            }
            if axes
                .iter()
                .all(|a| !a.indexed && a.start == 0 && a.step == 1)
                && axes.iter().zip(&shape).all(|(a, &d)| a.count as u64 == d)
            {
                out.copy_from_slice(&decomp[..total_bytes]);
            } else {
                scatter_strided_from_slice(&decomp, &shape, &axes, elem_size, &mut out)?;
            }
        }
        Hdf4VarLayout::Chunked { spec, table } => {
            fill_pattern_buffer(&mut out, &fill_pattern);
            let entries = load_chunk_table(storage, dd_index, spec, table, limits)?;
            read_chunked_hyperslab(
                storage, dd_index, spec, entries, &shape, &axes, elem_size, limits, &mut out,
            )?;
        }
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
        if !ax.indexed
            && ax.step == 1
            && (tail_start == axes.len() || ax.count as u64 == shape[tail_start - 1])
        {
            if tail_start == axes.len() {
                tail_start -= 1;
                continue;
            }
            if ax.start == 0 {
                tail_start -= 1;
                continue;
            }
        }
        break;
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
    let chunk_strides = row_major_strides_usize(&chunk_shape_usize);

    let out_shape_all: Vec<usize> = axes
        .iter()
        .filter(|a| !a.indexed)
        .map(|a| a.count)
        .collect();
    let out_strides_all = row_major_strides_usize(&out_shape_all);
    let mut axis_out_stride = vec![0usize; ndim];
    let mut out_dim_idx = 0usize;
    for d in 0..ndim {
        if !axes[d].indexed {
            axis_out_stride[d] = out_strides_all[out_dim_idx];
            out_dim_idx += 1;
        }
    }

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

        let chunk_payload = read_tag_ref_bytes(
            storage,
            dd_index,
            entry.chk_tag,
            entry.chk_ref,
            limits,
            chunk_bytes.max(1024 * 1024),
        )?;
        if chunk_payload.len() < chunk_bytes {
            return Err(Error::InvalidData(format!(
                "HDF4 chunk (tag={}, ref={}) decoded {} bytes, expected {chunk_bytes}",
                entry.chk_tag,
                entry.chk_ref,
                chunk_payload.len()
            )));
        }

        // Scatter intersecting elements from chunk_payload to out.
        let mut hit_idx = vec![0usize; ndim];
        loop {
            let mut src_elem = 0usize;
            let mut dst_elem = 0usize;
            for d in 0..ndim {
                let (lc, oc) = axis_hits[d][hit_idx[d]];
                src_elem += lc * chunk_strides[d];
                dst_elem += oc * axis_out_stride[d];
            }
            let src_off = src_elem * elem_size;
            let dst_off = dst_elem * elem_size;
            out[dst_off..dst_off + elem_size]
                .copy_from_slice(&chunk_payload[src_off..src_off + elem_size]);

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
    }
    Ok(())
}

/// Non-generic promotion of packed numeric bytes in `order` to `Vec<f64>`.
pub(crate) fn promote_bytes_to_f64(
    raw: &[u8],
    dtype: &NcType,
    order: NcByteOrder,
) -> Result<Vec<f64>> {
    let le = order == NcByteOrder::Little;
    match dtype {
        NcType::Byte => Ok(raw.iter().map(|&b| f64::from(b as i8)).collect()),
        NcType::UByte => Ok(raw.iter().map(|&b| f64::from(b)).collect()),
        NcType::Short => Ok(raw
            .chunks_exact(2)
            .map(|c| {
                f64::from(if le {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                })
            })
            .collect()),
        NcType::UShort => Ok(raw
            .chunks_exact(2)
            .map(|c| {
                f64::from(if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                })
            })
            .collect()),
        NcType::Int => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                f64::from(if le {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                })
            })
            .collect()),
        NcType::UInt => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                f64::from(if le {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                })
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
                }) as f64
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
                }) as f64
            })
            .collect()),
        NcType::Float => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                f64::from(if le {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                })
            })
            .collect()),
        NcType::Double => Ok(raw
            .chunks_exact(8)
            .map(|c| {
                let a = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                if le {
                    f64::from_le_bytes(a)
                } else {
                    f64::from_be_bytes(a)
                }
            })
            .collect()),
        other => Err(Error::TypeMismatch {
            expected: "numeric type".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

/// Non-generic promotion of packed numeric bytes in `order` to `Vec<f32>`.
pub(crate) fn promote_bytes_to_f32(
    raw: &[u8],
    dtype: &NcType,
    order: NcByteOrder,
) -> Result<Vec<f32>> {
    let le = order == NcByteOrder::Little;
    match dtype {
        NcType::Byte => Ok(raw.iter().map(|&b| f32::from(b as i8)).collect()),
        NcType::UByte => Ok(raw.iter().map(|&b| f32::from(b)).collect()),
        NcType::Short => Ok(raw
            .chunks_exact(2)
            .map(|c| {
                f32::from(if le {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                })
            })
            .collect()),
        NcType::UShort => Ok(raw
            .chunks_exact(2)
            .map(|c| {
                f32::from(if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                })
            })
            .collect()),
        NcType::Int => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                (if le {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                }) as f32
            })
            .collect()),
        NcType::UInt => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                (if le {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                }) as f32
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
                }) as f32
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
                }) as f32
            })
            .collect()),
        NcType::Float => Ok(raw
            .chunks_exact(4)
            .map(|c| {
                if le {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                }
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
                }) as f32
            })
            .collect()),
        other => Err(Error::TypeMismatch {
            expected: "numeric type".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

/// Normalize `raw` in-place from `order` into big-endian so `NcReadType::decode_bulk_be_into`
/// can decode via SIMD regardless of source endianness.
pub(crate) fn normalize_to_be_if_needed(raw: &mut [u8], elem_size: usize, order: NcByteOrder) {
    if order == NcByteOrder::Little && elem_size > 1 {
        swap_endian_in_place(raw, elem_size);
    }
}
