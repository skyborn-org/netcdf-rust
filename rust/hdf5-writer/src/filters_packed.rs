//! Pure-Rust HDF5 N-Bit (ID 5) and ScaleOffset (ID 6, INT & FLOAT_DSCALE) encoders.
//!
//! Uses `hdf5_core::codec::MsbBitWriter` and matches the wire format decoded by
//! `hdf5-reader::filters::{nbit, scaleoffset}` and `HDFGroup/hdf5`.

use hdf5_core::codec::{low_mask_u8, MsbBitWriter};

use crate::{Error, Result};

const NBIT_CLASS_ATOMIC: u32 = 1;
const NBIT_CLASS_ARRAY: u32 = 2;
const NBIT_CLASS_COMPOUND: u32 = 3;
const NBIT_CLASS_NOOP: u32 = 4;
const NBIT_ORDER_LE: u32 = 0;
const NBIT_ORDER_BE: u32 = 1;
const MAX_DESC_DEPTH: usize = 32;

const SCALE_FLOAT_DSCALE: u32 = 0;
const SCALE_FLOAT_ESCALE: u32 = 1;
const SCALE_INT: u32 = 2;
const CLASS_INTEGER: u32 = 0;
const CLASS_FLOAT: u32 = 1;
const SIGN_UNSIGNED: u32 = 0;
const SIGN_SIGNED: u32 = 1;
const ORDER_LE: u32 = 0;
const ORDER_BE: u32 = 1;
const SO_HEADER_SIZE: usize = 21;
const SO_TOTAL_PARAMS: usize = 20;
const FILL_UNDEFINED: u32 = 0;
const FILL_PARAM_START: usize = 8;

#[derive(Clone, Copy)]
struct AtomicDesc {
    size: usize,
    order: u32,
    precision: usize,
    offset: usize,
}

enum NBitDesc {
    Atomic(AtomicDesc),
    Array {
        size: usize,
        base: Box<NBitDesc>,
    },
    Compound {
        size: usize,
        members: Vec<(usize, NBitDesc)>,
    },
    NoOp {
        size: usize,
    },
}

impl NBitDesc {
    fn size(&self) -> usize {
        match self {
            Self::Atomic(a) => a.size,
            Self::Array { size, .. } | Self::Compound { size, .. } | Self::NoOp { size } => *size,
        }
    }

    fn parse(params: &[u32], idx: &mut usize, depth: usize) -> Result<Self> {
        if depth > MAX_DESC_DEPTH {
            return Err(Error::InvalidDefinition(
                "nbit descriptor nesting exceeds maximum".into(),
            ));
        }
        let next = |i: &mut usize, what: &str| -> Result<u32> {
            let v = *params
                .get(*i)
                .ok_or_else(|| Error::InvalidDefinition(format!("nbit missing {what}")))?;
            *i += 1;
            Ok(v)
        };
        let class = next(idx, "class")?;
        match class {
            NBIT_CLASS_ATOMIC => {
                let size = next(idx, "atomic size")? as usize;
                let order = next(idx, "byte order")?;
                let precision = next(idx, "precision")? as usize;
                let offset = next(idx, "offset")? as usize;
                if size == 0 || precision == 0 || precision + offset > size * 8 {
                    return Err(Error::InvalidDefinition(
                        "invalid nbit atomic descriptor geometry".into(),
                    ));
                }
                if order != NBIT_ORDER_LE && order != NBIT_ORDER_BE {
                    return Err(Error::InvalidDefinition(format!(
                        "invalid nbit byte order {order}"
                    )));
                }
                Ok(Self::Atomic(AtomicDesc {
                    size,
                    order,
                    precision,
                    offset,
                }))
            }
            NBIT_CLASS_ARRAY => {
                let size = next(idx, "array size")? as usize;
                let base = Self::parse(params, idx, depth + 1)?;
                if base.size() == 0 || size % base.size() != 0 {
                    return Err(Error::InvalidDefinition(
                        "nbit array size incompatible with base".into(),
                    ));
                }
                Ok(Self::Array {
                    size,
                    base: Box::new(base),
                })
            }
            NBIT_CLASS_COMPOUND => {
                let size = next(idx, "compound size")? as usize;
                let count = next(idx, "member count")? as usize;
                let mut members = Vec::with_capacity(count.min(params.len() / 2));
                for _ in 0..count {
                    let off = next(idx, "member offset")? as usize;
                    let member = Self::parse(params, idx, depth + 1)?;
                    if off.saturating_add(member.size()) > size {
                        return Err(Error::InvalidDefinition(
                            "nbit compound member exceeds record size".into(),
                        ));
                    }
                    members.push((off, member));
                }
                Ok(Self::Compound { size, members })
            }
            NBIT_CLASS_NOOP => Ok(Self::NoOp {
                size: next(idx, "noop size")? as usize,
            }),
            other => Err(Error::InvalidDefinition(format!(
                "unknown nbit descriptor class {other}"
            ))),
        }
    }

    fn encode(&self, writer: &mut MsbBitWriter, bytes: &[u8]) {
        match self {
            Self::Atomic(desc) => encode_atomic(writer, bytes, *desc),
            Self::Array { size, base } => {
                let bsz = base.size();
                for i in 0..(*size / bsz) {
                    base.encode(writer, &bytes[i * bsz..(i + 1) * bsz]);
                }
            }
            Self::Compound { members, .. } => {
                for (off, member) in members {
                    member.encode(writer, &bytes[*off..*off + member.size()]);
                }
            }
            Self::NoOp { size } => {
                for &b in &bytes[..*size] {
                    writer.write_bits_u8(b, 8);
                }
            }
        }
    }
}

fn encode_atomic(writer: &mut MsbBitWriter, bytes: &[u8], desc: AtomicDesc) {
    let datatype_len = desc.size * 8;
    let emit_byte = |w: &mut MsbBitWriter, byte: u8, k: usize, begin: usize, end: usize| {
        let (bit_count, bit_offset) = if begin != end {
            if k == begin {
                let rem = (datatype_len - desc.precision - desc.offset) % 8;
                (if rem == 0 { 8 } else { 8 - rem }, 0)
            } else if k == end {
                let cnt = if desc.offset % 8 == 0 {
                    8
                } else {
                    8 - (desc.offset % 8)
                };
                (cnt, 8 - cnt)
            } else {
                (8, 0)
            }
        } else {
            (desc.precision, desc.offset % 8)
        };
        w.write_bits_u8((byte >> bit_offset) & low_mask_u8(bit_count), bit_count);
    };
    match desc.order {
        NBIT_ORDER_LE => {
            let sum = desc.precision + desc.offset;
            let begin = if sum % 8 != 0 { sum / 8 } else { sum / 8 - 1 };
            let end = desc.offset / 8;
            for k in (end..=begin).rev() {
                emit_byte(writer, bytes[k], k, begin, end);
            }
        }
        _ => {
            let begin = (datatype_len - desc.precision - desc.offset) / 8;
            let end = if desc.offset % 8 != 0 {
                (datatype_len - desc.offset) / 8
            } else {
                (datatype_len - desc.offset) / 8 - 1
            };
            for (k, &byte) in bytes.iter().enumerate().take(end + 1).skip(begin) {
                emit_byte(writer, byte, k, begin, end);
            }
        }
    }
}

pub(crate) fn validate_nbit(client_data: &[u32]) -> Result<()> {
    let &[param_count, no_op, _, ..] = client_data else {
        return Err(Error::InvalidDefinition(
            "nbit filter requires descriptor client data".into(),
        ));
    };
    if client_data.len() != param_count as usize {
        return Err(Error::InvalidDefinition(
            "nbit client data length mismatch".into(),
        ));
    }
    if no_op != 0 {
        return Ok(());
    }
    let mut idx = 3usize;
    let _ = NBitDesc::parse(client_data, &mut idx, 0)?;
    if idx != client_data.len() {
        return Err(Error::InvalidDefinition(
            "nbit client data has trailing parameters".into(),
        ));
    }
    Ok(())
}

pub(crate) fn compress_nbit(input: &[u8], client_data: &[u32]) -> Result<Vec<u8>> {
    validate_nbit(client_data)?;
    if client_data[1] != 0 {
        return Ok(input.to_vec());
    }
    let count = client_data[2] as usize;
    let mut idx = 3usize;
    let desc = NBitDesc::parse(client_data, &mut idx, 0)?;
    let size = desc.size();
    let expected = count
        .checked_mul(size)
        .ok_or_else(|| Error::InvalidDefinition("nbit input size overflow".into()))?;
    if input.len() != expected {
        return Err(Error::InvalidDefinition(format!(
            "nbit input length {} != expected {expected}",
            input.len()
        )));
    }
    let mut writer = MsbBitWriter::new();
    for i in 0..count {
        desc.encode(&mut writer, &input[i * size..(i + 1) * size]);
    }
    Ok(writer.finish())
}

fn native_order() -> u32 {
    if cfg!(target_endian = "little") {
        ORDER_LE
    } else {
        ORDER_BE
    }
}

pub(crate) fn validate_scaleoffset(client_data: &[u32]) -> Result<()> {
    if client_data.len() != SO_TOTAL_PARAMS {
        return Err(Error::InvalidDefinition(format!(
            "scaleoffset requires {SO_TOTAL_PARAMS} client data values, got {}",
            client_data.len()
        )));
    }
    let scale_type = client_data[0];
    let class = client_data[3];
    let size = client_data[4] as usize;
    if class == CLASS_FLOAT && scale_type == SCALE_FLOAT_ESCALE {
        return Err(Error::UnsupportedFeature(
            "scaleoffset float E-scale (explicitly unimplemented in upstream HDFGroup/hdf5 src/H5Zscaleoffset.c:1207-1209)".into(),
        ));
    }
    match class {
        CLASS_INTEGER => {
            if scale_type != SCALE_INT || !matches!(size, 1 | 2 | 4 | 8) {
                return Err(Error::InvalidDefinition(
                    "invalid integer scaleoffset parameters".into(),
                ));
            }
            if !matches!(client_data[5], SIGN_UNSIGNED | SIGN_SIGNED) {
                return Err(Error::InvalidDefinition(
                    "invalid integer scaleoffset sign code".into(),
                ));
            }
        }
        CLASS_FLOAT => {
            if scale_type != SCALE_FLOAT_DSCALE || !matches!(size, 4 | 8) {
                return Err(Error::InvalidDefinition(
                    "invalid float D-scale scaleoffset parameters".into(),
                ));
            }
        }
        _ => {
            return Err(Error::InvalidDefinition(
                "unsupported scaleoffset datatype class".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn compress_scaleoffset(input: &[u8], client_data: &[u32]) -> Result<Vec<u8>> {
    validate_scaleoffset(client_data)?;
    let scale_type = client_data[0];
    let scale_factor = i32::from_ne_bytes(client_data[1].to_ne_bytes());
    let elem_count = client_data[2] as usize;
    let class = client_data[3];
    let size = client_data[4] as usize;
    let sign = client_data[5];
    let order = client_data[6];
    let fill_available = client_data[7];

    let total = elem_count
        .checked_mul(size)
        .ok_or_else(|| Error::InvalidDefinition("scaleoffset size overflow".into()))?;
    if input.len() != total {
        return Err(Error::InvalidDefinition(format!(
            "scaleoffset input length {} != expected {total}",
            input.len()
        )));
    }
    let full_bits = size * 8;
    if scale_type != SCALE_FLOAT_DSCALE
        && usize::try_from(scale_factor).is_ok_and(|f| f == full_bits)
    {
        return Ok(input.to_vec());
    }

    let mut native = input.to_vec();
    if order != native_order() && size > 1 {
        for chunk in native.chunks_exact_mut(size) {
            chunk.reverse();
        }
    }

    let fill_bytes = if fill_available != FILL_UNDEFINED {
        Some(extract_fill(&client_data[FILL_PARAM_START..], size)?)
    } else {
        None
    };

    let (minval_u64, encoded_elems, minbits) = match class {
        CLASS_INTEGER => encode_so_integers(&native, size, sign, fill_bytes.as_deref())?,
        CLASS_FLOAT => encode_so_floats(&native, size, scale_factor, fill_bytes.as_deref())?,
        other => {
            return Err(Error::InvalidDefinition(format!(
                "unsupported scaleoffset datatype class {other}"
            )));
        }
    };

    let mut out = vec![0u8; SO_HEADER_SIZE];
    out[..4].copy_from_slice(&(minbits as u32).to_le_bytes());
    out[4] = 8;
    out[5..13].copy_from_slice(&minval_u64.to_le_bytes());

    if minbits == full_bits {
        out.extend_from_slice(&native);
    } else if minbits > 0 {
        let mut writer = MsbBitWriter::new();
        let skip = full_bits - minbits;
        let begin = if cfg!(target_endian = "little") {
            size - 1 - skip / 8
        } else {
            skip / 8
        };
        let first_bits = match skip % 8 {
            0 => 8,
            r => 8 - r,
        };
        for elem in &encoded_elems {
            if cfg!(target_endian = "little") {
                for k in (0..=begin).rev() {
                    let bc = if k == begin { first_bits } else { 8 };
                    writer.write_bits_u8(elem[k] & low_mask_u8(bc), bc);
                }
            } else {
                for (k, &byte) in elem.iter().enumerate().skip(begin) {
                    let bc = if k == begin { first_bits } else { 8 };
                    writer.write_bits_u8(byte & low_mask_u8(bc), bc);
                }
            }
        }
        out.extend_from_slice(&writer.finish());
    }
    Ok(out)
}

fn bits_needed_u64(max_val: u64, reserve_fill: bool) -> usize {
    if max_val == 0 && !reserve_fill {
        return 0;
    }
    let used = 64 - max_val.leading_zeros() as usize;
    if reserve_fill
        && used > 0
        && ((used == 64 && max_val == u64::MAX) || (used < 64 && max_val == ((1u64 << used) - 1)))
    {
        used + 1
    } else if reserve_fill && used == 0 {
        1
    } else {
        used
    }
}

fn encode_so_integers(
    native: &[u8],
    size: usize,
    sign: u32,
    fill: Option<&[u8]>,
) -> Result<(u64, Vec<Vec<u8>>, usize)> {
    let mut min_u = u64::MAX;
    let mut min_s = i64::MAX;
    let mut has_data = false;

    for chunk in native.chunks_exact(size) {
        if fill.is_some_and(|f| f == chunk) {
            continue;
        }
        has_data = true;
        if sign == SIGN_UNSIGNED {
            min_u = min_u.min(read_u64_native(chunk));
        } else {
            min_s = min_s.min(read_i64_native(chunk));
        }
    }
    if !has_data {
        min_u = 0;
        min_s = 0;
    }

    let mut max_delta = 0u64;
    let mut deltas = Vec::with_capacity(native.len() / size);
    for chunk in native.chunks_exact(size) {
        if fill.is_some_and(|f| f == chunk) {
            deltas.push(None);
            continue;
        }
        let d = if sign == SIGN_UNSIGNED {
            read_u64_native(chunk).wrapping_sub(min_u)
        } else {
            (read_i64_native(chunk).wrapping_sub(min_s)) as u64
        };
        max_delta = max_delta.max(d);
        deltas.push(Some(d));
    }
    let raw_minbits = bits_needed_u64(max_delta, fill.is_some());
    if raw_minbits > size * 8 {
        return Err(Error::InvalidDefinition(
            "scaleoffset integer range with fill value exceeds element bit width".into(),
        ));
    }
    let minbits = raw_minbits;
    let fill_marker = if minbits >= 64 {
        u64::MAX
    } else {
        (1u64 << minbits) - 1
    };
    let minval_u64 = if sign == SIGN_UNSIGNED {
        min_u
    } else {
        min_s as u64
    };
    if minbits == size * 8 {
        return Ok((minval_u64, Vec::new(), minbits));
    }
    let elems = deltas
        .into_iter()
        .map(|d| {
            let v = d.unwrap_or(fill_marker);
            write_u64_native(v, size)
        })
        .collect();
    Ok((minval_u64, elems, minbits))
}

fn encode_so_floats(
    native: &[u8],
    size: usize,
    scale_factor: i32,
    fill: Option<&[u8]>,
) -> Result<(u64, Vec<Vec<u8>>, usize)> {
    let scale = 10f64.powi(scale_factor);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::InvalidDefinition(format!(
            "scaleoffset float scale_factor {scale_factor} yields non-finite or zero scale"
        )));
    }
    let mut min_f32 = f32::INFINITY;
    let mut min_f64 = f64::INFINITY;
    let mut has_data = false;
    for chunk in native.chunks_exact(size) {
        if fill.is_some_and(|f| f == chunk) {
            continue;
        }
        if size == 4 {
            let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(Error::InvalidDefinition(
                    "scaleoffset float D-scale cannot encode non-finite non-fill value".into(),
                ));
            }
            has_data = true;
            min_f32 = min_f32.min(v);
        } else {
            let v = f64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            if !v.is_finite() {
                return Err(Error::InvalidDefinition(
                    "scaleoffset float D-scale cannot encode non-finite non-fill value".into(),
                ));
            }
            has_data = true;
            min_f64 = min_f64.min(v);
        }
    }
    let min_f = if !has_data {
        min_f32 = 0.0;
        0.0
    } else if size == 4 {
        f64::from(min_f32)
    } else {
        min_f64
    };

    let mut max_q = 0u64;
    let mut quants = Vec::with_capacity(native.len() / size);
    for chunk in native.chunks_exact(size) {
        if fill.is_some_and(|f| f == chunk) {
            quants.push(None);
            continue;
        }
        let val = if size == 4 {
            f64::from(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        } else {
            f64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        };
        let q_f = ((val - min_f) * scale).round();
        if !q_f.is_finite() || q_f < 0.0 || q_f > i64::MAX as f64 {
            return Err(Error::InvalidDefinition(
                "scaleoffset float D-scale residual overflows signed 64-bit range".into(),
            ));
        }
        let q = q_f as u64;
        max_q = max_q.max(q);
        quants.push(Some(q));
    }
    let raw_minbits = bits_needed_u64(max_q, fill.is_some());
    if raw_minbits > size * 8 {
        return Err(Error::InvalidDefinition(
            "scaleoffset float range with fill value exceeds element bit width".into(),
        ));
    }
    let minbits = raw_minbits;
    let fill_marker = if minbits >= 64 {
        u64::MAX
    } else {
        (1u64 << minbits) - 1
    };
    let minval_u64 = if size == 4 {
        u64::from(min_f32.to_bits())
    } else {
        min_f.to_bits()
    };
    if minbits == size * 8 {
        return Ok((minval_u64, Vec::new(), minbits));
    }
    let elems = quants
        .into_iter()
        .map(|q| write_u64_native(q.unwrap_or(fill_marker), size))
        .collect();
    Ok((minval_u64, elems, minbits))
}

fn extract_fill(params: &[u32], size: usize) -> Result<Vec<u8>> {
    if size > params.len() * 4 {
        return Err(Error::InvalidDefinition(
            "scaleoffset fill value truncated".into(),
        ));
    }
    let mut out = vec![0u8; size];
    if cfg!(target_endian = "little") {
        for (chunk, &w) in out.chunks_mut(4).zip(params) {
            chunk.copy_from_slice(&w.to_ne_bytes()[..chunk.len()]);
        }
    } else {
        for (chunk, &w) in out.rchunks_mut(4).zip(params) {
            let bytes = w.to_ne_bytes();
            chunk.copy_from_slice(&bytes[4 - chunk.len()..]);
        }
    }
    Ok(out)
}

fn read_u64_native(b: &[u8]) -> u64 {
    match b.len() {
        1 => u64::from(b[0]),
        2 => u64::from(u16::from_ne_bytes([b[0], b[1]])),
        4 => u64::from(u32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
        _ => u64::from_ne_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
    }
}

fn read_i64_native(b: &[u8]) -> i64 {
    match b.len() {
        1 => i64::from(i8::from_ne_bytes([b[0]])),
        2 => i64::from(i16::from_ne_bytes([b[0], b[1]])),
        4 => i64::from(i32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
        _ => i64::from_ne_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
    }
}

fn write_u64_native(v: u64, size: usize) -> Vec<u8> {
    let full = v.to_ne_bytes();
    if cfg!(target_endian = "little") {
        full[..size].to_vec()
    } else {
        full[8 - size..].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaleoffset_rejects_non_finite_values_overflow_scale_and_fill_collision() {
        let nan_bytes = f32::NAN.to_ne_bytes();
        assert!(encode_so_floats(&nan_bytes, 4, 2, None).is_err());

        let inf_bytes = f32::INFINITY.to_ne_bytes();
        assert!(encode_so_floats(&inf_bytes, 4, 2, None).is_err());

        let one_bytes = 1.0f32.to_ne_bytes();
        assert!(encode_so_floats(&one_bytes, 4, 400, None).is_err());
        assert!(encode_so_floats(&one_bytes, 4, -400, None).is_err());

        // Full u32 range plus fill value requires 33 bits and must fail cleanly.
        let mut full = Vec::new();
        full.extend_from_slice(&0u32.to_ne_bytes());
        full.extend_from_slice(&u32::MAX.to_ne_bytes());
        let fill = 7u32.to_ne_bytes();
        full.extend_from_slice(&fill);
        assert!(encode_so_integers(&full, 4, SIGN_UNSIGNED, Some(&fill)).is_err());

        // Full 64-bit unsigned and signed ranges with fill value require 65 bits and must fail cleanly.
        let mut full_u64 = Vec::new();
        full_u64.extend_from_slice(&0u64.to_ne_bytes());
        full_u64.extend_from_slice(&u64::MAX.to_ne_bytes());
        let fill_u64 = 1u64.to_ne_bytes();
        full_u64.extend_from_slice(&fill_u64);
        assert!(encode_so_integers(&full_u64, 8, SIGN_UNSIGNED, Some(&fill_u64)).is_err());

        let mut full_i64 = Vec::new();
        full_i64.extend_from_slice(&i64::MIN.to_ne_bytes());
        full_i64.extend_from_slice(&i64::MAX.to_ne_bytes());
        let fill_i64 = 0i64.to_ne_bytes();
        full_i64.extend_from_slice(&fill_i64);
        assert!(encode_so_integers(&full_i64, 8, SIGN_SIGNED, Some(&fill_i64)).is_err());

        // Non-max 64-bit delta with fill still fits in 64 bits (u64::MAX stays free for fill).
        assert_eq!(bits_needed_u64(1u64 << 63, true), 64);
        assert_eq!(bits_needed_u64(u64::MAX, true), 65);

        // f32 header minval matches exact f32 minimum (no f64 rounding skew).
        let vals = [1.000_000_1_f32, 1.000_000_2_f32, 1.000_000_3_f32];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let (minval_u64, _elems, _minbits) = encode_so_floats(&raw, 4, 3, None).unwrap();
        assert_eq!(minval_u64, u64::from(vals[0].to_bits()));
    }

    fn make_so_cd(
        scale_type: u32,
        scale_factor: i32,
        elem_count: usize,
        class: u32,
        size: usize,
        sign: u32,
        order: u32,
        fill_bytes: Option<&[u8]>,
    ) -> Vec<u32> {
        let mut cd = vec![0u32; SO_TOTAL_PARAMS];
        cd[0] = scale_type;
        cd[1] = u32::from_ne_bytes(scale_factor.to_ne_bytes());
        cd[2] = elem_count as u32;
        cd[3] = class;
        cd[4] = size as u32;
        cd[5] = sign;
        cd[6] = order;
        if let Some(fill) = fill_bytes {
            cd[7] = 1;
            if cfg!(target_endian = "little") {
                for (idx, chunk) in fill.chunks(4).enumerate() {
                    let mut word = [0u8; 4];
                    word[..chunk.len()].copy_from_slice(chunk);
                    cd[FILL_PARAM_START + idx] = u32::from_ne_bytes(word);
                }
            } else {
                for (idx, chunk) in fill.rchunks(4).enumerate() {
                    let mut word = [0u8; 4];
                    word[4 - chunk.len()..].copy_from_slice(chunk);
                    cd[FILL_PARAM_START + idx] = u32::from_ne_bytes(word);
                }
            }
        }
        cd
    }

    #[test]
    fn scaleoffset_full_width_minbits_round_trips_unshifted_bytes() {
        // Unsigned u16 without fill: delta = 32768 -> minbits = 16 == full_bits.
        let u16_vals = [100u16, 32_868u16];
        let u16_raw: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let cd_u16 = make_so_cd(
            SCALE_INT,
            0,
            u16_vals.len(),
            CLASS_INTEGER,
            2,
            SIGN_UNSIGNED,
            native_order(),
            None,
        );
        let enc_u16 = compress_scaleoffset(&u16_raw, &cd_u16).unwrap();
        assert_eq!(u32::from_le_bytes(enc_u16[..4].try_into().unwrap()), 16);
        assert_eq!(
            hdf5_reader::filters::scaleoffset::decompress(&enc_u16, &cd_u16).unwrap(),
            u16_raw
        );

        // Unsigned u16 with fill: max_delta = 32767 -> bits_needed(32767, true) = 16 == full_bits.
        let fill_u16 = 999u16.to_ne_bytes();
        let u16_fill_vals = [100u16, 32_867u16, 999u16];
        let u16_fill_raw: Vec<u8> = u16_fill_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let cd_u16_fill = make_so_cd(
            SCALE_INT,
            0,
            u16_fill_vals.len(),
            CLASS_INTEGER,
            2,
            SIGN_UNSIGNED,
            native_order(),
            Some(&fill_u16),
        );
        let enc_u16_fill = compress_scaleoffset(&u16_fill_raw, &cd_u16_fill).unwrap();
        assert_eq!(
            u32::from_le_bytes(enc_u16_fill[..4].try_into().unwrap()),
            16
        );
        assert_eq!(
            hdf5_reader::filters::scaleoffset::decompress(&enc_u16_fill, &cd_u16_fill).unwrap(),
            u16_fill_raw
        );

        // Signed i16 with non-native byte order.
        let other_order = if native_order() == ORDER_LE {
            ORDER_BE
        } else {
            ORDER_LE
        };
        let i16_vals = [-100i16, 32_668i16];
        let i16_raw: Vec<u8> = i16_vals
            .iter()
            .flat_map(|v| {
                let mut b = v.to_ne_bytes();
                b.reverse();
                b
            })
            .collect();
        let cd_i16 = make_so_cd(
            SCALE_INT,
            0,
            i16_vals.len(),
            CLASS_INTEGER,
            2,
            SIGN_SIGNED,
            other_order,
            None,
        );
        let enc_i16 = compress_scaleoffset(&i16_raw, &cd_i16).unwrap();
        assert_eq!(u32::from_le_bytes(enc_i16[..4].try_into().unwrap()), 16);
        assert_eq!(
            hdf5_reader::filters::scaleoffset::decompress(&enc_i16, &cd_i16).unwrap(),
            i16_raw
        );

        // Float f32 D-scale: quantized residual hits 32 bits == full_bits.
        let f32_vals = [1.0f32, 30_000_000.0f32];
        let f32_raw: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let cd_f32 = make_so_cd(
            SCALE_FLOAT_DSCALE,
            2,
            f32_vals.len(),
            CLASS_FLOAT,
            4,
            SIGN_SIGNED,
            native_order(),
            None,
        );
        let enc_f32 = compress_scaleoffset(&f32_raw, &cd_f32).unwrap();
        assert_eq!(u32::from_le_bytes(enc_f32[..4].try_into().unwrap()), 32);
        assert_eq!(
            hdf5_reader::filters::scaleoffset::decompress(&enc_f32, &cd_f32).unwrap(),
            f32_raw
        );

        // Float f32 D-scale with fill value at full width.
        let fill_f32 = (-999.0f32).to_ne_bytes();
        let f32_fill_vals = [1.0f32, 30_000_000.0f32, -999.0f32];
        let f32_fill_raw: Vec<u8> = f32_fill_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let cd_f32_fill = make_so_cd(
            SCALE_FLOAT_DSCALE,
            2,
            f32_fill_vals.len(),
            CLASS_FLOAT,
            4,
            SIGN_SIGNED,
            native_order(),
            Some(&fill_f32),
        );
        let enc_f32_fill = compress_scaleoffset(&f32_fill_raw, &cd_f32_fill).unwrap();
        assert_eq!(
            u32::from_le_bytes(enc_f32_fill[..4].try_into().unwrap()),
            32
        );
        assert_eq!(
            hdf5_reader::filters::scaleoffset::decompress(&enc_f32_fill, &cd_f32_fill).unwrap(),
            f32_fill_raw
        );

        // Float f64 D-scale hitting 64 bits == full_bits.
        let f64_vals = [0.0f64, 9_223_372_036_854_775_808.0f64];
        let f64_raw: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let cd_f64 = make_so_cd(
            SCALE_FLOAT_DSCALE,
            0,
            f64_vals.len(),
            CLASS_FLOAT,
            8,
            SIGN_SIGNED,
            native_order(),
            None,
        );
        let enc_f64 = compress_scaleoffset(&f64_raw, &cd_f64).unwrap();
        assert_eq!(u32::from_le_bytes(enc_f64[..4].try_into().unwrap()), 64);
        assert_eq!(
            hdf5_reader::filters::scaleoffset::decompress(&enc_f64, &cd_f64).unwrap(),
            f64_raw
        );
    }
}
