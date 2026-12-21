//! DAP2 `.dods` response splitter and big-endian XDR binary payload decoder.

use crate::dap2::dds::parse_dds;
use crate::dap_common::{
    bounded_capacity, check_min_remaining, checked_byte_len, checked_element_count,
    min_var_wire_bytes, ByteCursor, ByteOrder,
};
use crate::error::{Error, Result};
use crate::limits::DapLimits;
use crate::model::{
    DapArray, DapData, DapDecodedDataset, DapPrimitive, DapStructRecord, DapVar, DapVarKind,
};

const START_OF_INSTANCE: u8 = 0x5A;
const END_OF_SEQUENCE: u8 = 0xA5;

/// Split a `.dods` response into its ASCII DDS header and raw XDR payload slice.
pub fn split_dods_response(raw: &[u8]) -> Result<(&str, &[u8])> {
    if let Some((pos, marker_len)) = find_data_marker(raw) {
        let header_bytes = raw.get(..pos).unwrap_or(&[]);
        let payload = raw.get(pos + marker_len..).unwrap_or(&[]);
        let header = std::str::from_utf8(header_bytes).map_err(|_| {
            Error::InvalidPayload("DAP2 .dods DDS header is not valid UTF-8".to_string())
        })?;
        return Ok((header, payload));
    }
    Err(Error::InvalidPayload(
        "DAP2 .dods response missing 'Data:\\n' marker".to_string(),
    ))
}

fn find_data_marker(raw: &[u8]) -> Option<(usize, usize)> {
    const MARKERS: &[&[u8]] = &[
        b"\nData:\r\n",
        b"\r\nData:\r\n",
        b"\nData:\n",
        b"\r\nData:\n",
    ];
    for idx in 0..raw.len() {
        let tail = raw.get(idx..)?;
        for marker in MARKERS {
            if tail.starts_with(marker) {
                return Some((idx, marker.len()));
            }
        }
    }
    if raw.starts_with(b"Data:\n") {
        return Some((0, 6));
    }
    if raw.starts_with(b"Data:\r\n") {
        return Some((0, 7));
    }
    None
}

/// Decode a complete DAP2 `.dods` response (ASCII DDS header + `\nData:\n` + big-endian XDR body).
pub fn decode_dods(raw: &[u8], limits: &DapLimits) -> Result<DapDecodedDataset> {
    limits.check_response_bytes(u64::try_from(raw.len()).unwrap_or(u64::MAX))?;
    let (dds_text, payload) = split_dods_response(raw)?;
    let meta = parse_dds(dds_text, limits)?;

    let mut cursor = ByteCursor::new(payload);
    let mut variables = Vec::with_capacity(meta.root.variables.len());
    for var in &meta.root.variables {
        let data = decode_var(&mut cursor, var, limits, 0)?;
        variables.push((
            var.name.clone(),
            DapArray {
                name: var.name.clone(),
                shape: var.shape(),
                data,
            },
        ));
    }
    if cursor.remaining() != 0 {
        return Err(Error::InvalidPayload(format!(
            "DAP2 .dods payload has {} unexpected trailing bytes",
            cursor.remaining()
        )));
    }

    Ok(DapDecodedDataset {
        metadata: meta,
        variables,
    })
}

fn decode_var(
    cursor: &mut ByteCursor<'_>,
    var: &DapVar,
    limits: &DapLimits,
    depth: usize,
) -> Result<DapData> {
    limits.check_nesting_depth(depth)?;
    match &var.kind {
        DapVarKind::Primitive(prim) => {
            if var.dims.is_empty() {
                decode_primitive_scalar(cursor, *prim, limits, &var.name)
            } else {
                let expected = checked_element_count(&var.shape(), limits, &var.name)?;
                decode_primitive_array(cursor, *prim, expected, limits, &var.name)
            }
        }
        DapVarKind::Structure { fields } => {
            if var.dims.is_empty() {
                Ok(DapData::Structure(vec![decode_record(
                    cursor,
                    fields,
                    limits,
                    depth + 1,
                )?]))
            } else {
                let expected = checked_element_count(&var.shape(), limits, &var.name)?;
                let wire_len = read_single_length(cursor, expected, &var.name)?;
                let min_elem = fields.iter().fold(0usize, |acc, f| {
                    acc.saturating_add(min_var_wire_bytes(f, false))
                });
                check_min_remaining(cursor, wire_len, min_elem, &var.name)?;
                let mut rows =
                    Vec::with_capacity(bounded_capacity(wire_len, cursor.remaining(), min_elem));
                for _ in 0..wire_len {
                    rows.push(decode_record(cursor, fields, limits, depth + 1)?);
                }
                Ok(DapData::Structure(rows))
            }
        }
        DapVarKind::Sequence { fields } => {
            let mut rows = Vec::new();
            loop {
                let marker = cursor.read_bytes(4, &var.name)?;
                match marker {
                    [START_OF_INSTANCE, 0, 0, 0] => {
                        let next_count = u64::try_from(rows.len() + 1).unwrap_or(u64::MAX);
                        limits.check_sequence_rows(next_count)?;
                        rows.push(decode_record(cursor, fields, limits, depth + 1)?);
                    }
                    [END_OF_SEQUENCE, 0, 0, 0] => break,
                    other => {
                        return Err(Error::InvalidPayload(format!(
                            "invalid DAP2 Sequence marker for '{}': {:02x?}",
                            var.name, other
                        )));
                    }
                }
            }
            Ok(DapData::Sequence(rows))
        }
        DapVarKind::Grid { array, maps } => {
            let primary = decode_var(cursor, array, limits, depth + 1)?;
            let mut decoded_maps = Vec::with_capacity(maps.len());
            for map_var in maps {
                let map_data = decode_var(cursor, map_var, limits, depth + 1)?;
                decoded_maps.push(DapArray {
                    name: map_var.name.clone(),
                    shape: map_var.shape(),
                    data: map_data,
                });
            }
            Ok(DapData::Grid {
                array: Box::new(primary),
                maps: decoded_maps,
            })
        }
        other => Err(Error::Unsupported(format!(
            "type {other:?} is not supported in DAP2 XDR payloads"
        ))),
    }
}

fn decode_record(
    cursor: &mut ByteCursor<'_>,
    fields: &[DapVar],
    limits: &DapLimits,
    depth: usize,
) -> Result<DapStructRecord> {
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        let data = decode_var(cursor, field, limits, depth)?;
        out.push((field.name.clone(), data));
    }
    Ok(DapStructRecord { fields: out })
}

fn read_single_length(cursor: &mut ByteCursor<'_>, expected: usize, name: &str) -> Result<usize> {
    let raw = cursor.read_u32(ByteOrder::Big, name)?;
    let count = usize::try_from(raw)
        .map_err(|_| Error::InvalidPayload(format!("array length overflows usize for '{name}'")))?;
    if count != expected {
        return Err(Error::InvalidPayload(format!(
            "array length mismatch for '{name}': DDS expects {expected}, XDR header has {count}"
        )));
    }
    Ok(count)
}

fn read_double_length(cursor: &mut ByteCursor<'_>, expected: usize, name: &str) -> Result<usize> {
    let first = cursor.read_u32(ByteOrder::Big, name)?;
    let second = cursor.read_u32(ByteOrder::Big, name)?;
    if first != second {
        return Err(Error::InvalidPayload(format!(
            "mismatched repeated XDR array length for '{name}': {first} != {second}"
        )));
    }
    let count = usize::try_from(first)
        .map_err(|_| Error::InvalidPayload(format!("array length overflows usize for '{name}'")))?;
    if count != expected {
        return Err(Error::InvalidPayload(format!(
            "array length mismatch for '{name}': DDS expects {expected}, XDR header has {count}"
        )));
    }
    Ok(count)
}

fn read_xdr_string(
    cursor: &mut ByteCursor<'_>,
    limits: &DapLimits,
    context: &str,
) -> Result<String> {
    let raw_len = cursor.read_u32(ByteOrder::Big, context)?;
    let len = usize::try_from(raw_len).map_err(|_| {
        Error::InvalidPayload(format!("string length overflows usize in '{context}'"))
    })?;
    limits.check_string_bytes(len)?;
    let data = cursor.read_bytes(len, context)?;
    cursor.skip_xdr_padding(len, context)?;
    String::from_utf8(data.to_vec())
        .map_err(|_| Error::InvalidPayload(format!("non-UTF-8 XDR string in '{context}'")))
}

fn decode_primitive_scalar(
    cursor: &mut ByteCursor<'_>,
    prim: DapPrimitive,
    limits: &DapLimits,
    name: &str,
) -> Result<DapData> {
    match prim {
        DapPrimitive::Byte => {
            let word = cursor.read_u32(ByteOrder::Big, name)?;
            let val = u8::try_from(word).map_err(|_| {
                Error::InvalidPayload(format!("scalar Byte out of range for '{name}': {word}"))
            })?;
            Ok(DapData::UInt8(vec![val]))
        }
        DapPrimitive::Int16 => {
            let word = i32::from_ne_bytes(cursor.read_u32(ByteOrder::Big, name)?.to_ne_bytes());
            let val = i16::try_from(word).map_err(|_| {
                Error::InvalidPayload(format!("scalar Int16 out of range for '{name}': {word}"))
            })?;
            Ok(DapData::Int16(vec![val]))
        }
        DapPrimitive::UInt16 => {
            let word = cursor.read_u32(ByteOrder::Big, name)?;
            let val = u16::try_from(word).map_err(|_| {
                Error::InvalidPayload(format!("scalar UInt16 out of range for '{name}': {word}"))
            })?;
            Ok(DapData::UInt16(vec![val]))
        }
        DapPrimitive::Int32 => Ok(DapData::Int32(vec![i32::from_ne_bytes(
            cursor.read_u32(ByteOrder::Big, name)?.to_ne_bytes(),
        )])),
        DapPrimitive::UInt32 => Ok(DapData::UInt32(
            vec![cursor.read_u32(ByteOrder::Big, name)?],
        )),
        DapPrimitive::Float32 => Ok(DapData::Float32(vec![f32::from_bits(
            cursor.read_u32(ByteOrder::Big, name)?,
        )])),
        DapPrimitive::Float64 => Ok(DapData::Float64(vec![f64::from_bits(
            cursor.read_u64(ByteOrder::Big, name)?,
        )])),
        DapPrimitive::String | DapPrimitive::Url => Ok(DapData::Strings(vec![read_xdr_string(
            cursor, limits, name,
        )?])),
        other => Err(Error::Unsupported(format!(
            "type {other:?} is not supported in DAP2"
        ))),
    }
}

fn decode_primitive_array(
    cursor: &mut ByteCursor<'_>,
    prim: DapPrimitive,
    expected: usize,
    limits: &DapLimits,
    name: &str,
) -> Result<DapData> {
    match prim {
        DapPrimitive::String | DapPrimitive::Url => {
            let count = read_single_length(cursor, expected, name)?;
            check_min_remaining(cursor, count, 4, name)?;
            let mut out = Vec::with_capacity(bounded_capacity(count, cursor.remaining(), 4));
            for _ in 0..count {
                out.push(read_xdr_string(cursor, limits, name)?);
            }
            Ok(DapData::Strings(out))
        }
        DapPrimitive::Byte => {
            let count = read_double_length(cursor, expected, name)?;
            let _ = checked_byte_len(count, 1, limits, name)?;
            let data = cursor.read_bytes(count, name)?;
            cursor.skip_xdr_padding(count, name)?;
            Ok(DapData::UInt8(data.to_vec()))
        }
        DapPrimitive::Int16 => {
            let count = read_double_length(cursor, expected, name)?;
            let total_bytes = checked_byte_len(count, 4, limits, name)?;
            let raw = cursor.read_bytes(total_bytes, name)?;
            let mut out = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(4) {
                let word = i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let val = i16::try_from(word).map_err(|_| {
                    Error::InvalidPayload(format!("{name}: Int16 element out of range: {word}"))
                })?;
                out.push(val);
            }
            Ok(DapData::Int16(out))
        }
        DapPrimitive::UInt16 => {
            let count = read_double_length(cursor, expected, name)?;
            let total_bytes = checked_byte_len(count, 4, limits, name)?;
            let raw = cursor.read_bytes(total_bytes, name)?;
            let mut out = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(4) {
                let word = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let val = u16::try_from(word).map_err(|_| {
                    Error::InvalidPayload(format!("{name}: UInt16 element out of range: {word}"))
                })?;
                out.push(val);
            }
            Ok(DapData::UInt16(out))
        }
        DapPrimitive::Int32
        | DapPrimitive::UInt32
        | DapPrimitive::Float32
        | DapPrimitive::Float64 => {
            let count = read_double_length(cursor, expected, name)?;
            match prim {
                DapPrimitive::Int32 => Ok(DapData::Int32(cursor.read_packed_vec::<i32>(
                    count,
                    ByteOrder::Big,
                    limits,
                    name,
                )?)),
                DapPrimitive::UInt32 => Ok(DapData::UInt32(cursor.read_packed_vec::<u32>(
                    count,
                    ByteOrder::Big,
                    limits,
                    name,
                )?)),
                DapPrimitive::Float32 => Ok(DapData::Float32(cursor.read_packed_vec::<f32>(
                    count,
                    ByteOrder::Big,
                    limits,
                    name,
                )?)),
                DapPrimitive::Float64 => Ok(DapData::Float64(cursor.read_packed_vec::<f64>(
                    count,
                    ByteOrder::Big,
                    limits,
                    name,
                )?)),
                other => Err(Error::Unsupported(format!(
                    "type {other:?} is not supported in DAP2"
                ))),
            }
        }
        other => Err(Error::Unsupported(format!(
            "type {other:?} is not supported in DAP2"
        ))),
    }
}
