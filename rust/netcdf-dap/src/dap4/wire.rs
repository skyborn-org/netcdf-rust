//! DAP4 chunked binary stream parser and variable payload decoder with optional CRC32 checks.

use crate::dap4::dmr::{parse_dap4_error, parse_dmr};
use crate::dap_common::{
    checked_element_count, crc32_dap4, decode_u16, decode_u32, decode_u64, ByteCursor, ByteOrder,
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

    // Reassemble contiguous payload stream and split DMR XML from binary variable data.
    let mut joined = Vec::with_capacity(usize::try_from(total_payload).unwrap_or(0));
    for chunk in chunks {
        joined.extend_from_slice(chunk);
    }
    let (dmr_xml, data) = split_dmr_and_data(&joined)?;
    Ok(Dap4ChunkStream {
        byte_order,
        dmr_xml,
        data,
    })
}

fn split_dmr_and_data(stream: &[u8]) -> Result<(String, Vec<u8>)> {
    const CLOSE_TAG: &[u8] = b"</Dataset>";
    let Some(tag_pos) = stream.windows(CLOSE_TAG.len()).position(|w| w == CLOSE_TAG) else {
        return Err(Error::InvalidDmr(
            "DAP4 stream missing </Dataset> terminator in DMR chunk".to_string(),
        ));
    };
    let dmr_end = tag_pos + CLOSE_TAG.len();
    let dmr_bytes = stream.get(..dmr_end).unwrap_or(&[]);
    let dmr_xml = std::str::from_utf8(dmr_bytes)
        .map_err(|_| Error::InvalidDmr("DAP4 DMR chunk is not valid UTF-8".to_string()))?
        .to_string();

    // Consume standard CRLF/LF delimiter separating DMR XML from binary data.
    let mut data_start = dmr_end;
    for _ in 0..2 {
        let rest = stream.get(data_start..).unwrap_or(&[]);
        if rest.starts_with(b"\r\n") {
            data_start += 2;
        } else if rest.starts_with(b"\n") {
            data_start += 1;
        } else {
            break;
        }
    }
    let data = stream.get(data_start..).unwrap_or(&[]).to_vec();
    Ok((dmr_xml, data))
}

/// Decode a complete DAP4 `.dap` HTTP response body.
pub fn decode_dap4_response(
    raw: &[u8],
    checksum_mode: ChecksumMode,
    limits: &DapLimits,
) -> Result<DapDecodedDataset> {
    let stream = decode_dap4_chunks(raw, limits)?;
    let meta = parse_dmr(&stream.dmr_xml, limits)?;
    decode_dap4_data(meta, &stream.data, stream.byte_order, checksum_mode, limits)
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
            let mut items = Vec::with_capacity(count);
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
            let mut records = Vec::with_capacity(count);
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
            let row_count_u64 = cursor.read_u64(byte_order, &var.name)?;
            limits.check_sequence_rows(row_count_u64)?;
            let row_count = usize::try_from(row_count_u64).map_err(|_| {
                Error::InvalidPayload(format!(
                    "Sequence row count overflows usize in '{}'",
                    var.name
                ))
            })?;
            let mut rows = Vec::with_capacity(row_count);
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
            let mut out = Vec::with_capacity(count);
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
