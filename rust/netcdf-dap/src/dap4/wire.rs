//! DAP4 chunked binary stream parser and variable payload decoder with optional CRC32 checks.

use crate::dap4::dmr::{parse_dap4_error, parse_dmr};
use crate::dap_common::{
    bounded_capacity, check_min_remaining, checked_element_count, crc32_dap4, decode_u16,
    decode_u32, decode_u64, min_var_wire_bytes, ByteCursor, ByteOrder,
};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{
    DapArray, DapData, DapDatasetMeta, DapDecodedDataset, DapGroup, DapPrimitive, DapStructRecord,
    DapVar, DapVarKind,
};

/// DAP4 chunk header bitflag: final chunk in the stream.
pub const CHUNK_END: u8 = 0x01;
/// DAP4 chunk header bitflag: payload contains a remote error message.
pub const CHUNK_ERR: u8 = 0x02;
/// DAP4 chunk header bitflag: multi-byte payload values are little-endian.
pub const CHUNK_LITTLE_ENDIAN: u8 = 0x04;
const KNOWN_CHUNK_FLAGS: u8 = CHUNK_END | CHUNK_ERR | CHUNK_LITTLE_ENDIAN;

/// Checksum validation policy when decoding DAP4 binary variable payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChecksumMode {
    /// Read the 4-byte IEEE 802.3 CRC32 trailer after each top-level variable and verify it.
    #[default]
    Verify,
    /// Read and skip the 4-byte CRC32 trailer after each top-level variable.
    Skip,
    /// Stream contains no per-variable CRC32 trailers (e.g. `dap4.checksum=false`).
    None,
}

/// Unpacked DAP4 chunked response split into its DMR XML text and binary data stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dap4ChunkStream {
    pub byte_order: ByteOrder,
    pub dmr_xml: String,
    pub data: Vec<u8>,
}

/// Decode a DAP4 `.dap` chunked binary stream into `(byte_order, dmr_xml, data_bytes)`.
pub fn decode_dap4_chunks(raw: &[u8], limits: &DapLimits) -> Result<Dap4ChunkStream> {
    let (byte_order, chunks, total_payload) = parse_dap4_chunk_slices(raw, limits)?;
    let (dmr_xml, data) = split_chunks_owned(&chunks, total_payload)?;
    Ok(Dap4ChunkStream {
        byte_order,
        dmr_xml,
        data,
    })
}

fn parse_dap4_chunk_slices<'a>(
    raw: &'a [u8],
    limits: &DapLimits,
) -> Result<(ByteOrder, Vec<&'a [u8]>, u64)> {
    limits.check_response_bytes(u64::try_from(raw.len()).unwrap_or(u64::MAX))?;

    let mut pos = 0usize;
    let mut chunk_index = 0usize;
    let mut byte_order = ByteOrder::Big;
    let mut saw_end = false;
    let mut chunks = Vec::new();
    let mut total_payload = 0u64;

    while pos < raw.len() {
        let header = raw.get(pos..pos + 4).ok_or_else(|| {
            Error::InvalidPayload(format!(
                "truncated DAP4 chunk header at offset {pos} ({} bytes remaining)",
                raw.len().saturating_sub(pos)
            ))
        })?;
        pos += 4;
        let flags = header.first().copied().unwrap_or(0);
        if flags & !KNOWN_CHUNK_FLAGS != 0 {
            return Err(Error::InvalidPayload(format!(
                "corrupt DAP4 chunk header with reserved flags 0x{flags:02x}"
            )));
        }
        let b1 = usize::from(header.get(1).copied().unwrap_or(0));
        let b2 = usize::from(header.get(2).copied().unwrap_or(0));
        let b3 = usize::from(header.get(3).copied().unwrap_or(0));
        let chunk_len = (b1 << 16) | (b2 << 8) | b3;
        limits.check_chunk_bytes(u64::try_from(chunk_len).unwrap_or(u64::MAX))?;

        total_payload = total_payload.saturating_add(u64::try_from(chunk_len).unwrap_or(u64::MAX));
        limits.check_response_bytes(total_payload)?;

        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| Error::InvalidPayload("DAP4 chunk offset overflow".to_string()))?;
        let body = raw.get(pos..end).ok_or_else(|| {
            Error::InvalidPayload(format!(
                "truncated DAP4 chunk body (need {chunk_len} bytes at {pos}, {} remaining)",
                raw.len().saturating_sub(pos)
            ))
        })?;
        pos = end;

        if chunk_index == 0 {
            byte_order = if flags & CHUNK_LITTLE_ENDIAN != 0 {
                ByteOrder::Little
            } else {
                ByteOrder::Big
            };
        }
        if flags & CHUNK_ERR != 0 {
            let msg = std::str::from_utf8(body).map_err(|_| {
                Error::InvalidPayload("DAP4 ERROR chunk is not valid UTF-8".to_string())
            })?;
            return Err(parse_dap4_error(msg, limits));
        }

        chunks.push(body);
        chunk_index += 1;
        if flags & CHUNK_END != 0 {
            saw_end = true;
            break;
        }
    }

    if !saw_end {
        return Err(Error::InvalidPayload(
            "truncated DAP4 chunk stream: missing LAST flag (0x01)".to_string(),
        ));
    }
    if pos < raw.len() {
        return Err(Error::InvalidPayload(format!(
            "unexpected {} trailing bytes after DAP4 LAST chunk",
            raw.len() - pos
        )));
    }
    if chunks.is_empty() {
        return Err(Error::InvalidPayload("empty DAP4 chunk stream".to_string()));
    }

    Ok((byte_order, chunks, total_payload))
}

/// Skip up to `max_delims` CRLF/LF delimiters separating DMR XML from binary variable data.
fn skip_dmr_delimiters(stream: &[u8], dmr_end: usize, max_delims: usize) -> (usize, usize) {
    let mut data_start = dmr_end;
    let mut consumed = 0usize;
    while consumed < max_delims {
        let rest = stream.get(data_start..).unwrap_or(&[]);
        if rest.starts_with(b"\r\n") {
            data_start += 2;
            consumed += 1;
        } else if rest.starts_with(b"\n") {
            data_start += 1;
            consumed += 1;
        } else {
            break;
        }
    }
    (data_start, consumed)
}

/// Skip trailing CRLF/LF delimiters within a single chunk boundary separating DMR XML
/// from binary variable data.
///
/// For a DMR-only chunk (only newlines follow `dmr_end`), up to two delimiters are consumed
/// strictly inside that chunk so subsequent binary chunks are never trimmed. When DMR and
/// binary payload share one chunk, at most one CRLF/LF delimiter is consumed so leading
/// `0x0A` or `0x0D 0x0A` payload bytes are preserved.
fn skip_dmr_delimiters_in_chunk(chunk: &[u8], dmr_end: usize) -> usize {
    let (after_two, _) = skip_dmr_delimiters(chunk, dmr_end, 2);
    if after_two == chunk.len() {
        after_two
    } else {
        skip_dmr_delimiters(chunk, dmr_end, 1).0
    }
}

fn split_chunks_owned(chunks: &[&[u8]], total_payload: u64) -> Result<(String, Vec<u8>)> {
    // Fast path: when the first chunk contains the complete DMR, copy only the
    // post-DMR payload bytes once (avoiding a 2x joined + split copy).
    if let Some(&first) = chunks.first() {
        if let Ok(dmr_end) = find_root_xml_end(first) {
            let dmr_xml = std::str::from_utf8(first.get(..dmr_end).unwrap_or(&[]))
                .map_err(|_| Error::InvalidDmr("DAP4 DMR chunk is not valid UTF-8".to_string()))?
                .to_string();
            let first_start = skip_dmr_delimiters_in_chunk(first, dmr_end);
            let first_data = first.get(first_start..).unwrap_or(&[]);
            let data_len = chunks
                .iter()
                .skip(1)
                .fold(first_data.len(), |acc, c| acc.saturating_add(c.len()));
            let mut data = Vec::with_capacity(data_len);
            data.extend_from_slice(first_data);
            for chunk in chunks.iter().skip(1) {
                data.extend_from_slice(chunk);
            }
            return Ok((dmr_xml, data));
        }
    }

    // Fallback when DMR itself spans multiple chunks: join once, track chunk boundaries,
    // and drain only up to the end of the DMR chunk so subsequent binary chunks stay intact.
    let mut joined = Vec::with_capacity(usize::try_from(total_payload).unwrap_or(0));
    let mut chunk_ends = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        joined.extend_from_slice(chunk);
        chunk_ends.push(joined.len());
    }
    let dmr_end = find_root_xml_end(&joined)?;
    let dmr_xml = std::str::from_utf8(joined.get(..dmr_end).unwrap_or(&[]))
        .map_err(|_| Error::InvalidDmr("DAP4 DMR chunk is not valid UTF-8".to_string()))?
        .to_string();
    let dmr_chunk_end = chunk_ends
        .into_iter()
        .find(|&end| end >= dmr_end)
        .unwrap_or(joined.len());
    let data_start =
        skip_dmr_delimiters_in_chunk(joined.get(..dmr_chunk_end).unwrap_or(&[]), dmr_end);
    joined.drain(..data_start);
    Ok((dmr_xml, joined))
}

/// Locate the byte offset immediately after the closing `>` (or `/>`) of the root XML element,
/// ignoring comments, processing instructions, DOCTYPE, CDATA, and quoted attribute values.
fn find_root_xml_end(stream: &[u8]) -> Result<usize> {
    let mut pos = 0usize;
    let mut depth = 0usize;
    let mut root_tag: Option<&[u8]> = None;

    while let Some(&b) = stream.get(pos) {
        if b != b'<' {
            pos += 1;
            continue;
        }
        let rest = stream.get(pos..).unwrap_or(&[]);
        if rest.starts_with(b"<!--") {
            let end = rest
                .windows(3)
                .position(|w| w == b"-->")
                .ok_or_else(|| Error::InvalidDmr("unterminated XML comment in DMR".to_string()))?;
            pos += end + 3;
            continue;
        }
        if rest.starts_with(b"<?") {
            let end = rest.windows(2).position(|w| w == b"?>").ok_or_else(|| {
                Error::InvalidDmr("unterminated processing instruction in DMR".to_string())
            })?;
            pos += end + 2;
            continue;
        }
        if rest.starts_with(b"<![CDATA[") {
            let inner = rest.get(9..).unwrap_or(&[]);
            let end = inner.windows(3).position(|w| w == b"]]>").ok_or_else(|| {
                Error::InvalidDmr("unterminated CDATA section in DMR".to_string())
            })?;
            pos += 9 + end + 3;
            continue;
        }
        if rest.starts_with(b"<!DOCTYPE") {
            let mut d = 0usize;
            let mut scan = pos;
            while let Some(&db) = stream.get(scan) {
                scan += 1;
                if db == b'<' {
                    d += 1;
                } else if db == b'>' {
                    d = d.saturating_sub(1);
                    if d == 0 {
                        break;
                    }
                }
            }
            if d != 0 {
                return Err(Error::InvalidDmr("unterminated DOCTYPE in DMR".to_string()));
            }
            pos = scan;
            continue;
        }
        if rest.starts_with(b"</") {
            let name_start = pos + 2;
            let name_end = scan_xml_name_end(stream, name_start);
            let close_name = stream.get(name_start..name_end).unwrap_or(&[]);
            let mut scan = name_end;
            while stream.get(scan).is_some_and(u8::is_ascii_whitespace) {
                scan += 1;
            }
            if stream.get(scan) != Some(&b'>') {
                return Err(Error::InvalidDmr(
                    "malformed closing tag in DMR stream".to_string(),
                ));
            }
            depth = depth.saturating_sub(1);
            pos = scan + 1;
            if depth == 0 {
                if root_tag != Some(close_name) {
                    return Err(Error::InvalidDmr(
                        "mismatched root closing tag in DMR stream".to_string(),
                    ));
                }
                return Ok(pos);
            }
            continue;
        }

        let name_start = pos + 1;
        let name_end = scan_xml_name_end(stream, name_start);
        if name_end == name_start {
            return Err(Error::InvalidDmr("empty XML tag name in DMR".to_string()));
        }
        let tag_name = stream.get(name_start..name_end).unwrap_or(&[]);
        if depth == 0 {
            let local = match tag_name.iter().rposition(|&c| c == b':') {
                Some(idx) => tag_name.get(idx + 1..).unwrap_or(tag_name),
                None => tag_name,
            };
            if local != b"Dataset" {
                return Err(Error::InvalidDmr(
                    "DAP4 DMR root element must be Dataset".to_string(),
                ));
            }
            root_tag = Some(tag_name);
        }
        let mut scan = name_end;
        let mut quote: Option<u8> = None;
        let mut self_closing = false;
        let mut closed = false;
        while let Some(&tb) = stream.get(scan) {
            scan += 1;
            if let Some(q) = quote {
                if tb == q {
                    quote = None;
                }
            } else if tb == b'"' || tb == b'\'' {
                quote = Some(tb);
            } else if tb == b'/' && stream.get(scan) == Some(&b'>') {
                scan += 1;
                self_closing = true;
                closed = true;
                break;
            } else if tb == b'>' {
                closed = true;
                break;
            }
        }
        if !closed {
            return Err(Error::InvalidDmr(
                "unterminated XML start tag in DMR".to_string(),
            ));
        }
        pos = scan;
        if !self_closing {
            depth += 1;
        } else if depth == 0 {
            return Ok(pos);
        }
    }

    Err(Error::InvalidDmr(
        "DAP4 stream missing closing Dataset tag in DMR chunk".to_string(),
    ))
}

fn scan_xml_name_end(bytes: &[u8], start: usize) -> usize {
    let mut pos = start;
    while let Some(&b) = bytes.get(pos) {
        if b.is_ascii_whitespace() || matches!(b, b'>' | b'/' | b'=' | b'<') {
            break;
        }
        pos += 1;
    }
    pos
}

/// Decode a complete DAP4 `.dap` HTTP response body.
pub fn decode_dap4_response(
    raw: &[u8],
    checksum_mode: ChecksumMode,
    limits: &DapLimits,
) -> Result<DapDecodedDataset> {
    let (byte_order, chunks, total_payload) = parse_dap4_chunk_slices(raw, limits)?;
    if let [single] = chunks.as_slice() {
        let dmr_end = find_root_xml_end(single)?;
        let dmr_xml = std::str::from_utf8(single.get(..dmr_end).unwrap_or(&[]))
            .map_err(|_| Error::InvalidDmr("DAP4 DMR chunk is not valid UTF-8".to_string()))?;
        let data_start = skip_dmr_delimiters_in_chunk(single, dmr_end);
        let data = single.get(data_start..).unwrap_or(&[]);
        let meta = parse_dmr(dmr_xml, limits)?;
        return decode_dap4_data(meta, data, byte_order, checksum_mode, limits);
    }
    let (dmr_xml, data) = split_chunks_owned(&chunks, total_payload)?;
    let meta = parse_dmr(&dmr_xml, limits)?;
    decode_dap4_data(meta, &data, byte_order, checksum_mode, limits)
}

/// Decode DAP4 binary variable payloads given an already-parsed [`DapDatasetMeta`].
pub fn decode_dap4_data(
    meta: DapDatasetMeta,
    data: &[u8],
    byte_order: ByteOrder,
    checksum_mode: ChecksumMode,
    limits: &DapLimits,
) -> Result<DapDecodedDataset> {
    limits.check_read_bytes(u64::try_from(data.len()).unwrap_or(u64::MAX))?;
    let mut cursor = ByteCursor::new(data);
    let mut variables = Vec::new();

    let mut ctx = DecodeCtx {
        byte_order,
        checksum_mode,
        limits,
    };
    decode_group(&mut cursor, &meta.root, "", &mut ctx, &mut variables, 0)?;

    if cursor.remaining() != 0 {
        return Err(Error::InvalidPayload(format!(
            "DAP4 binary payload has {} unexpected trailing bytes",
            cursor.remaining()
        )));
    }

    Ok(DapDecodedDataset {
        metadata: meta,
        variables,
    })
}

struct DecodeCtx<'a> {
    byte_order: ByteOrder,
    checksum_mode: ChecksumMode,
    limits: &'a DapLimits,
}

fn decode_group(
    cursor: &mut ByteCursor<'_>,
    group: &DapGroup,
    prefix: &str,
    ctx: &mut DecodeCtx<'_>,
    out: &mut Vec<(String, DapArray)>,
    depth: usize,
) -> Result<()> {
    ctx.limits.check_nesting_depth(depth)?;
    for var in &group.variables {
        let full_path = if prefix.is_empty() {
            format!("/{}", var.name)
        } else {
            format!("{prefix}/{}", var.name)
        };
        let var_start = cursor.position();
        let data = decode_var(cursor, var, ctx.byte_order, ctx.limits, depth)?;
        let var_bytes = cursor.slice_from(var_start);
        verify_variable_checksum(cursor, var, var_bytes, ctx.byte_order, ctx.checksum_mode)?;
        out.push((
            full_path,
            DapArray {
                name: var.name.clone(),
                shape: var.shape(),
                data,
            },
        ));
    }
    for child in &group.groups {
        let child_prefix = if prefix.is_empty() {
            format!("/{}", child.name)
        } else {
            format!("{prefix}/{}", child.name)
        };
        decode_group(cursor, child, &child_prefix, ctx, out, depth + 1)?;
    }
    Ok(())
}

fn verify_variable_checksum(
    cursor: &mut ByteCursor<'_>,
    var: &DapVar,
    var_bytes: &[u8],
    byte_order: ByteOrder,
    mode: ChecksumMode,
) -> Result<()> {
    match mode {
        ChecksumMode::None => Ok(()),
        ChecksumMode::Skip => {
            let _ = cursor.read_u32(byte_order, &var.name)?;
            Ok(())
        }
        ChecksumMode::Verify => {
            let wire_crc = cursor.read_u32(byte_order, &var.name)?;
            let actual = crc32_dap4(var_bytes);
            if actual != wire_crc {
                return Err(Error::ChecksumMismatch {
                    expected: wire_crc,
                    actual,
                });
            }
            if let Some(attr_crc) = var
                .attribute("_DAP4_Checksum_CRC32")
                .and_then(|a| a.value.as_crc32())
            {
                if actual != attr_crc {
                    return Err(Error::ChecksumMismatch {
                        expected: attr_crc,
                        actual,
                    });
                }
            }
            Ok(())
        }
    }
}

fn decode_var(
    cursor: &mut ByteCursor<'_>,
    var: &DapVar,
    byte_order: ByteOrder,
    limits: &DapLimits,
    depth: usize,
) -> Result<DapData> {
    limits.check_nesting_depth(depth)?;
    let count = checked_element_count(&var.shape(), limits, &var.name)?;
    match &var.kind {
        DapVarKind::Primitive(prim) => {
            decode_primitive_vec(cursor, *prim, count, byte_order, limits, &var.name)
        }
        DapVarKind::Opaque => {
            check_min_remaining(cursor, count, 8, &var.name)?;
            let mut items = Vec::with_capacity(bounded_capacity(count, cursor.remaining(), 8));
            for _ in 0..count {
                let raw_len = cursor.read_u64(byte_order, &var.name)?;
                let len = usize::try_from(raw_len).map_err(|_| {
                    Error::InvalidPayload(format!(
                        "Opaque length overflows usize in '{}'",
                        var.name
                    ))
                })?;
                limits.check_string_bytes(len)?;
                items.push(cursor.read_bytes(len, &var.name)?.to_vec());
            }
            Ok(DapData::Opaque(items))
        }
        DapVarKind::Enum {
            enum_ref,
            base_type,
            ..
        } => {
            let values =
                decode_primitive_vec(cursor, *base_type, count, byte_order, limits, &var.name)?;
            Ok(DapData::Enum {
                enum_name: enum_ref.clone(),
                values: Box::new(values),
            })
        }
        DapVarKind::Structure { fields } => {
            let min_elem = fields.iter().fold(0usize, |acc, f| {
                acc.saturating_add(min_var_wire_bytes(f, true))
            });
            check_min_remaining(cursor, count, min_elem, &var.name)?;
            let mut records =
                Vec::with_capacity(bounded_capacity(count, cursor.remaining(), min_elem));
            for _ in 0..count {
                records.push(decode_record(
                    cursor,
                    fields,
                    byte_order,
                    limits,
                    depth + 1,
                )?);
            }
            Ok(DapData::Structure(records))
        }
        DapVarKind::Sequence { fields } => {
            if count != 1 {
                return Err(Error::Unsupported(format!(
                    "dimensioned DAP4 Sequence '{}' (count={count}) is not supported",
                    var.name
                )));
            }
            let row_count_u64 = cursor.read_u64(byte_order, &var.name)?;
            limits.check_sequence_rows(row_count_u64)?;
            let row_count = usize::try_from(row_count_u64).map_err(|_| {
                Error::InvalidPayload(format!(
                    "Sequence row count overflows usize in '{}'",
                    var.name
                ))
            })?;
            let min_row = fields.iter().fold(0usize, |acc, f| {
                acc.saturating_add(min_var_wire_bytes(f, true))
            });
            check_min_remaining(cursor, row_count, min_row, &var.name)?;
            let mut rows =
                Vec::with_capacity(bounded_capacity(row_count, cursor.remaining(), min_row));
            for _ in 0..row_count {
                rows.push(decode_record(
                    cursor,
                    fields,
                    byte_order,
                    limits,
                    depth + 1,
                )?);
            }
            Ok(DapData::Sequence(rows))
        }
        DapVarKind::Grid { .. } => Err(Error::Unsupported(
            "DAP2 Grid type is not part of DAP4 wire payloads".to_string(),
        )),
    }
}

fn decode_record(
    cursor: &mut ByteCursor<'_>,
    fields: &[DapVar],
    byte_order: ByteOrder,
    limits: &DapLimits,
    depth: usize,
) -> Result<DapStructRecord> {
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        let data = decode_var(cursor, field, byte_order, limits, depth)?;
        out.push((field.name.clone(), data));
    }
    Ok(DapStructRecord { fields: out })
}

fn decode_primitive_vec(
    cursor: &mut ByteCursor<'_>,
    prim: DapPrimitive,
    count: usize,
    order: ByteOrder,
    limits: &DapLimits,
    name: &str,
) -> Result<DapData> {
    match prim {
        DapPrimitive::Int8 => {
            let raw = cursor.read_bytes(count, name)?;
            Ok(DapData::Int8(
                raw.iter().map(|&b| i8::from_ne_bytes([b])).collect(),
            ))
        }
        DapPrimitive::UInt8 | DapPrimitive::Byte | DapPrimitive::Char => {
            Ok(DapData::UInt8(cursor.read_bytes(count, name)?.to_vec()))
        }
        DapPrimitive::Int16 => Ok(DapData::Int16(cursor.read_array_packed(
            count,
            2,
            order,
            limits,
            name,
            |c, o| Ok(i16::from_ne_bytes(decode_u16(c, o)?.to_ne_bytes())),
        )?)),
        DapPrimitive::UInt16 => Ok(DapData::UInt16(
            cursor.read_array_packed(count, 2, order, limits, name, decode_u16)?,
        )),
        DapPrimitive::Int32 => Ok(DapData::Int32(cursor.read_array_packed(
            count,
            4,
            order,
            limits,
            name,
            |c, o| Ok(i32::from_ne_bytes(decode_u32(c, o)?.to_ne_bytes())),
        )?)),
        DapPrimitive::UInt32 => Ok(DapData::UInt32(
            cursor.read_array_packed(count, 4, order, limits, name, decode_u32)?,
        )),
        DapPrimitive::Int64 => Ok(DapData::Int64(cursor.read_array_packed(
            count,
            8,
            order,
            limits,
            name,
            |c, o| Ok(i64::from_ne_bytes(decode_u64(c, o)?.to_ne_bytes())),
        )?)),
        DapPrimitive::UInt64 => Ok(DapData::UInt64(
            cursor.read_array_packed(count, 8, order, limits, name, decode_u64)?,
        )),
        DapPrimitive::Float32 => Ok(DapData::Float32(cursor.read_array_packed(
            count,
            4,
            order,
            limits,
            name,
            |c, o| Ok(f32::from_bits(decode_u32(c, o)?)),
        )?)),
        DapPrimitive::Float64 => Ok(DapData::Float64(cursor.read_array_packed(
            count,
            8,
            order,
            limits,
            name,
            |c, o| Ok(f64::from_bits(decode_u64(c, o)?)),
        )?)),
        DapPrimitive::String | DapPrimitive::Url => {
            check_min_remaining(cursor, count, 8, name)?;
            let mut out = Vec::with_capacity(bounded_capacity(count, cursor.remaining(), 8));
            for _ in 0..count {
                let raw_len = cursor.read_u64(order, name)?;
                let len = usize::try_from(raw_len).map_err(|_| {
                    Error::InvalidPayload(format!("string length overflows usize in '{name}'"))
                })?;
                limits.check_string_bytes(len)?;
                let bytes = cursor.read_bytes(len, name)?;
                let s = std::str::from_utf8(bytes).map_err(|_| {
                    Error::InvalidPayload(format!("non-UTF-8 DAP4 string in '{name}'"))
                })?;
                out.push(s.to_string());
            }
            Ok(DapData::Strings(out))
        }
    }
}
