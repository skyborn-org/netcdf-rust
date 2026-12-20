//! HDF5 Datatype message (type 0x0003).
//!
//! The datatype message describes the type of each element in a dataset.
//! The first 4 bytes encode class (bits 0-3), version (bits 4-7), and
//! class-specific bit flags (bits 8-31). The remaining bytes carry
//! class-specific properties.
//!
//! Supported classes:
//! - 0: Fixed-point (integer)
//! - 1: Floating-point
//! - 2: Time (treated as opaque)
//! - 3: String
//! - 4: Bitfield
//! - 5: Opaque
//! - 6: Compound
//! - 7: Reference
//! - 8: Enum
//! - 9: Variable-length
//! - 10: Array

use crate::error::{ByteOrder, Error, Result};
use crate::io::Cursor;
pub use hdf5_core::{
    CompoundField, Datatype, DatatypeMessage, EnumMember, ReferenceType, StringEncoding,
    StringPadding, StringSize, VarLenKind,
};

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// Sub-width bit-field placement within an integer or bitfield storage word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BitLayout {
    pub(crate) bit_offset: u16,
    pub(crate) bit_precision: u16,
}

impl BitLayout {
    fn is_default(self, byte_size: u8) -> bool {
        self.bit_offset == 0 && self.bit_precision == u16::from(byte_size) * 8
    }
}

/// Recursive non-default bit-field layout attached to an atomic datatype or
/// composite (`Compound`, `Array`, `Enum`) datatype tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BitLayoutTree {
    Atomic(BitLayout),
    Array {
        elem: Box<BitLayoutTree>,
    },
    Compound {
        members: Vec<(usize, BitLayoutTree)>,
    },
    Enum {
        elem: Box<BitLayoutTree>,
    },
}

fn validate_bit_layout(
    class: &str,
    byte_size: u8,
    bit_offset: u16,
    bit_precision: u16,
) -> Result<Option<BitLayoutTree>> {
    let total_bits = u16::from(byte_size) * 8;
    if bit_precision == 0
        || u32::from(bit_offset) + u32::from(bit_precision) > u32::from(total_bits)
    {
        return Err(Error::InvalidData(format!(
            "{class} datatype has invalid bit layout (offset={bit_offset}, precision={bit_precision}, width={total_bits})"
        )));
    }
    let layout = BitLayout {
        bit_offset,
        bit_precision,
    };
    if layout.is_default(byte_size) {
        return Ok(None);
    }
    if !matches!(byte_size, 1 | 2 | 4 | 8) {
        return Err(Error::UnsupportedEncoding(format!(
            "non-default bit layout (offset={bit_offset}, precision={bit_precision}) on {byte_size}-byte {class} datatype is not supported"
        )));
    }
    Ok(Some(BitLayoutTree::Atomic(layout)))
}

/// Apply a recursive [`BitLayoutTree`] to raw element bytes (handling nested
/// `Compound`, `Array`, and `Enum` members while preserving member byte order
/// and byte offset).
pub(crate) fn apply_bit_layout_tree_to_buffer(
    dtype: &Datatype,
    tree: &BitLayoutTree,
    bytes: &mut [u8],
    output_native_endian: bool,
) -> Result<()> {
    match (dtype, tree) {
        (
            Datatype::FixedPoint { .. } | Datatype::Bitfield { .. },
            BitLayoutTree::Atomic(layout),
        ) => apply_atomic_bit_layout(dtype, *layout, bytes, output_native_endian),
        (Datatype::Enum { base, .. }, BitLayoutTree::Enum { elem }) => {
            apply_bit_layout_tree_to_buffer(base, elem, bytes, output_native_endian)
        }
        (Datatype::Array { base, dims }, BitLayoutTree::Array { elem }) => {
            let elem_count = dims.iter().try_fold(1usize, |acc, &d| {
                let d_usize = usize::try_from(d)
                    .map_err(|_| Error::InvalidData("array dim exceeds usize".into()))?;
                acc.checked_mul(d_usize)
                    .ok_or_else(|| Error::InvalidData("array element count overflow".into()))
            })?;
            let base_size = crate::datatype_api::dtype_element_size(base)?;
            let array_bytes = elem_count
                .checked_mul(base_size)
                .ok_or_else(|| Error::InvalidData("array byte size overflow".into()))?;
            if array_bytes == 0 || bytes.len() % array_bytes != 0 {
                return Err(Error::InvalidData(format!(
                    "bit-layout buffer length {} incompatible with {array_bytes}-byte array",
                    bytes.len()
                )));
            }
            for arr_slot in bytes.chunks_exact_mut(array_bytes) {
                for item in arr_slot.chunks_exact_mut(base_size) {
                    apply_bit_layout_tree_to_buffer(base, elem, item, output_native_endian)?;
                }
            }
            Ok(())
        }
        (Datatype::Compound { size, fields }, BitLayoutTree::Compound { members }) => {
            let rec_size = usize::try_from(*size)
                .map_err(|_| Error::InvalidData("compound size exceeds usize".into()))?;
            if rec_size == 0 || bytes.len() % rec_size != 0 {
                return Err(Error::InvalidData(format!(
                    "bit-layout buffer length {} incompatible with {rec_size}-byte compound",
                    bytes.len()
                )));
            }
            for rec in bytes.chunks_exact_mut(rec_size) {
                for (field_idx, sub_tree) in members {
                    let Some(field) = fields.get(*field_idx) else {
                        continue;
                    };
                    let start = usize::try_from(field.byte_offset)
                        .map_err(|_| Error::InvalidData("compound offset exceeds usize".into()))?;
                    let field_len = crate::datatype_api::dtype_element_size(&field.datatype)?;
                    let end = start
                        .checked_add(field_len)
                        .ok_or_else(|| Error::InvalidData("compound member end overflow".into()))?;
                    let slice = rec.get_mut(start..end).ok_or_else(|| {
                        Error::InvalidData("compound bit-layout member out of bounds".into())
                    })?;
                    apply_bit_layout_tree_to_buffer(
                        &field.datatype,
                        sub_tree,
                        slice,
                        output_native_endian,
                    )?;
                }
            }
            Ok(())
        }
        (other, _) => Err(Error::UnsupportedEncoding(format!(
            "bit layout tree cannot be applied to datatype {other:?}"
        ))),
    }
}

fn apply_atomic_bit_layout(
    dtype: &Datatype,
    layout: BitLayout,
    bytes: &mut [u8],
    output_native_endian: bool,
) -> Result<()> {
    let (byte_size, signed, byte_order) = match dtype {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } => (*size, *signed, *byte_order),
        Datatype::Bitfield { size, byte_order } => (*size, false, *byte_order),
        other => {
            return Err(Error::UnsupportedEncoding(format!(
                "bit layout cannot be applied to datatype {other:?}"
            )));
        }
    };
    let elem_size = usize::from(byte_size);
    if !matches!(byte_size, 1 | 2 | 4 | 8) || bytes.len() % elem_size != 0 {
        return Err(Error::InvalidData(format!(
            "bit-layout decode buffer length {} is incompatible with {byte_size}-byte elements",
            bytes.len()
        )));
    }
    let prec = u32::from(layout.bit_precision);
    let offset = u32::from(layout.bit_offset);
    let mask = if prec == 64 {
        u64::MAX
    } else {
        (1u64 << prec) - 1
    };
    let sign_shift = 64 - prec;
    let write_le = if output_native_endian {
        cfg!(target_endian = "little")
    } else {
        byte_order == ByteOrder::LittleEndian
    };

    for chunk in bytes.chunks_exact_mut(elem_size) {
        let word = match (elem_size, byte_order) {
            (1, _) => u64::from(chunk[0]),
            (2, ByteOrder::LittleEndian) => u64::from(u16::from_le_bytes([chunk[0], chunk[1]])),
            (2, ByteOrder::BigEndian) => u64::from(u16::from_be_bytes([chunk[0], chunk[1]])),
            (4, ByteOrder::LittleEndian) => {
                u64::from(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            }
            (4, ByteOrder::BigEndian) => {
                u64::from(u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            }
            (8, ByteOrder::LittleEndian) => u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
            (8, ByteOrder::BigEndian) => u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]),
            _ => unreachable!("validated byte_size in 1|2|4|8"),
        };
        let mut extracted = (word >> offset) & mask;
        if signed && prec < 64 {
            extracted = (((extracted as i64) << sign_shift) >> sign_shift) as u64;
        }
        match (elem_size, write_le) {
            (1, _) => chunk[0] = extracted as u8,
            (2, true) => chunk.copy_from_slice(&(extracted as u16).to_le_bytes()),
            (2, false) => chunk.copy_from_slice(&(extracted as u16).to_be_bytes()),
            (4, true) => chunk.copy_from_slice(&(extracted as u32).to_le_bytes()),
            (4, false) => chunk.copy_from_slice(&(extracted as u32).to_be_bytes()),
            (8, true) => chunk.copy_from_slice(&extracted.to_le_bytes()),
            (8, false) => chunk.copy_from_slice(&extracted.to_be_bytes()),
            _ => unreachable!("validated byte_size in 1|2|4|8"),
        }
    }
    Ok(())
}

/// Parse a datatype message starting at the current cursor position.
///
/// The `msg_size` is the total number of bytes allocated for this message
/// (used to skip any trailing padding).
pub fn parse(cursor: &mut Cursor<'_>, msg_size: usize) -> Result<DatatypeMessage> {
    let (msg, _bit_layout) = parse_with_bit_layout(cursor, msg_size)?;
    Ok(msg)
}

/// Parse a datatype message and also return any non-default bit-layout tree.
pub(crate) fn parse_with_bit_layout(
    cursor: &mut Cursor<'_>,
    msg_size: usize,
) -> Result<(DatatypeMessage, Option<BitLayoutTree>)> {
    let start = cursor.position();
    let (dt, size, bit_layout) = parse_datatype_description_at_depth(cursor, 0)?;

    let consumed = (cursor.position() - start) as usize;
    if consumed > msg_size {
        return Err(Error::InvalidData(format!(
            "datatype description of {consumed} bytes exceeds its {msg_size}-byte message"
        )));
    }
    cursor.skip(msg_size - consumed)?;

    Ok((DatatypeMessage { datatype: dt, size }, bit_layout))
}

/// Maximum nesting depth for composite datatypes (compound members, enum,
/// variable-length, and array bases). A malformed file cannot recurse the
/// parser into a stack overflow.
const MAX_DATATYPE_NESTING_DEPTH: usize = 32;

/// Parse a single datatype description (the 4-byte header + properties).
///
/// This is also called recursively for compound members, arrays, enums, etc.
pub fn parse_datatype_description(cursor: &mut Cursor<'_>) -> Result<(Datatype, u32)> {
    let (dt, size, _bit_layout) = parse_datatype_description_at_depth(cursor, 0)?;
    Ok((dt, size))
}

fn parse_datatype_description_at_depth(
    cursor: &mut Cursor<'_>,
    depth: usize,
) -> Result<(Datatype, u32, Option<BitLayoutTree>)> {
    if depth > MAX_DATATYPE_NESTING_DEPTH {
        return Err(Error::InvalidData(format!(
            "datatype nesting exceeds {MAX_DATATYPE_NESTING_DEPTH} levels"
        )));
    }
    let class_and_flags = cursor.read_u32_le()?;
    let class = (class_and_flags & 0x0F) as u8;
    let version = ((class_and_flags >> 4) & 0x0F) as u8;
    let class_flags = class_and_flags >> 8; // upper 24 bits
    let size = cursor.read_u32_le()?;

    let (dt, bit_layout) = match class {
        0 => parse_fixed_point(cursor, class_flags, size)?,
        1 => (parse_floating_point(cursor, class_flags, size)?, None),
        2 => (parse_time(cursor, size)?, None),
        3 => (parse_string(class_flags, size)?, None),
        4 => parse_bitfield(cursor, class_flags, size)?,
        5 => (parse_opaque(cursor, class_flags, size)?, None),
        6 => parse_compound(cursor, class_flags, size, version, depth)?,
        7 => (parse_reference(class_flags, version, size)?, None),
        8 => parse_enum(cursor, class_flags, size, version, depth)?,
        9 => (parse_varlen(cursor, class_flags, size, depth)?, None),
        10 => parse_array(cursor, size, version, depth)?,
        11 => (parse_complex(cursor, class_flags, size, depth)?, None),
        c => return Err(Error::UnsupportedDatatypeClass(c)),
    };

    Ok((dt, size, bit_layout))
}

/// Reject a zero element size. libhdf5 refuses to create these classes with
/// size 0, and a zero-width element makes every byte-length check of a read
/// vacuous (any number of elements times 0 bytes is 0 bytes).
fn nonzero_size(class: &str, size: u32) -> Result<u32> {
    if size == 0 {
        return Err(Error::InvalidData(format!("{class} datatype has size 0")));
    }
    Ok(size)
}

/// A nonzero element size that fits the `u8` size of the numeric datatypes,
/// instead of truncating it (256 would become 0, 264 would become 8).
fn small_size(class: &str, size: u32) -> Result<u8> {
    u8::try_from(nonzero_size(class, size)?).map_err(|_| {
        Error::UnsupportedEncoding(format!(
            "{class} datatype of {size} bytes; at most 255 bytes are supported"
        ))
    })
}

// ---------------------------------------------------------------------------
// Class 0: Fixed-point (integer)
// ---------------------------------------------------------------------------

fn parse_fixed_point(
    cursor: &mut Cursor<'_>,
    flags: u32,
    size: u32,
) -> Result<(Datatype, Option<BitLayoutTree>)> {
    // Bit 0 of class flags: byte order (0 = LE, 1 = BE)
    let byte_order = if (flags & 0x01) != 0 {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    };
    // Bit 3: signed (0 = unsigned, 1 = signed)
    let signed = (flags & 0x08) != 0;

    // Properties: bit offset (u16) + bit precision (u16)
    let bit_offset = cursor.read_u16_le()?;
    let bit_precision = cursor.read_u16_le()?;
    let byte_size = small_size("fixed-point", size)?;
    let bit_layout = validate_bit_layout("fixed-point", byte_size, bit_offset, bit_precision)?;

    Ok((
        Datatype::FixedPoint {
            size: byte_size,
            signed,
            byte_order,
        },
        bit_layout,
    ))
}

// ---------------------------------------------------------------------------
// Class 1: Floating-point
// ---------------------------------------------------------------------------

fn parse_floating_point(cursor: &mut Cursor<'_>, flags: u32, size: u32) -> Result<Datatype> {
    // Byte order: bit 0 low-order, bit 6 high-order
    //   00 = LE, 01 = BE, 10 = VAX, 11 = reserved
    let bo_lo = flags & 0x01;
    let bo_hi = (flags >> 6) & 0x01;
    let byte_order = match (bo_hi, bo_lo) {
        (0, 0) => ByteOrder::LittleEndian,
        (0, 1) => ByteOrder::BigEndian,
        (1, 0) => {
            return Err(Error::UnsupportedEncoding(
                "VAX floating-point byte order is not supported".into(),
            ));
        }
        other => {
            return Err(Error::UnsupportedEncoding(format!(
                "unsupported floating-point byte order flags ({}, {})",
                other.0, other.1
            )));
        }
    };

    // Properties: 12 bytes
    // bit offset (u16), bit precision (u16), exponent location (u8),
    // exponent size (u8), mantissa location (u8), mantissa size (u8),
    // exponent bias (u32)
    let bit_offset = cursor.read_u16_le()?;
    let bit_precision = cursor.read_u16_le()?;
    let exp_location = cursor.read_u8()?;
    let exp_size = cursor.read_u8()?;
    let mant_location = cursor.read_u8()?;
    let mant_size = cursor.read_u8()?;
    let exp_bias = cursor.read_u32_le()?;

    let byte_size = small_size("floating-point", size)?;
    let layout_tuple = (
        byte_size,
        bit_offset,
        bit_precision,
        exp_location,
        exp_size,
        mant_location,
        mant_size,
        exp_bias,
    );
    if layout_tuple == (2, 0, 16, 7, 8, 0, 7, 127) {
        return Ok(Datatype::BFloat16 { byte_order });
    }
    let is_standard_ieee = matches!(
        layout_tuple,
        (2, 0, 16, 10, 5, 0, 10, 15)
            | (4, 0, 32, 23, 8, 0, 23, 127)
            | (8, 0, 64, 52, 11, 0, 52, 1023)
            | (16, 0, 128, 112, 15, 0, 112, 16383)
    );
    if !is_standard_ieee {
        return Err(Error::UnsupportedEncoding(format!(
            "unsupported floating-point layout: size={byte_size}, bit_offset={bit_offset}, \
             bit_precision={bit_precision}, exp=({exp_location}, {exp_size}), \
             mant=({mant_location}, {mant_size}), bias={exp_bias}"
        )));
    }

    Ok(Datatype::FloatingPoint {
        size: byte_size,
        byte_order,
    })
}

// ---------------------------------------------------------------------------
// Class 2: Time (rarely used, treat as opaque)
// ---------------------------------------------------------------------------

fn parse_time(cursor: &mut Cursor<'_>, size: u32) -> Result<Datatype> {
    // Properties: bit precision (u16)
    let _bit_precision = cursor.read_u16_le()?;
    Ok(Datatype::Opaque {
        size: nonzero_size("time", size)?,
        tag: "HDF5_TIME".to_string(),
    })
}

// ---------------------------------------------------------------------------
// Class 3: String
// ---------------------------------------------------------------------------

fn parse_string(flags: u32, size: u32) -> Result<Datatype> {
    // Bits 0-3: padding type
    let padding = string_padding_from_bits(flags & 0x0F);

    // Bits 4-7: character set
    let encoding = string_encoding_from_bits((flags >> 4) & 0x0F);

    // No additional property bytes for string class.

    let string_size = if size == 0 {
        // Size 0 can indicate variable-length when used with vlen wrapper,
        // but for the string class itself we treat it as Variable.
        StringSize::Variable
    } else {
        StringSize::Fixed(size)
    };

    Ok(Datatype::String {
        size: string_size,
        encoding,
        padding,
    })
}

// ---------------------------------------------------------------------------
// Class 4: Bitfield
// ---------------------------------------------------------------------------

fn parse_bitfield(
    cursor: &mut Cursor<'_>,
    flags: u32,
    size: u32,
) -> Result<(Datatype, Option<BitLayoutTree>)> {
    let byte_order = if (flags & 0x01) != 0 {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    };

    // Properties: bit offset (u16) + bit precision (u16)
    let bit_offset = cursor.read_u16_le()?;
    let bit_precision = cursor.read_u16_le()?;
    let byte_size = small_size("bitfield", size)?;
    let bit_layout = validate_bit_layout("bitfield", byte_size, bit_offset, bit_precision)?;

    Ok((
        Datatype::Bitfield {
            size: byte_size,
            byte_order,
        },
        bit_layout,
    ))
}

// ---------------------------------------------------------------------------
// Class 5: Opaque
// ---------------------------------------------------------------------------

fn parse_opaque(cursor: &mut Cursor<'_>, flags: u32, size: u32) -> Result<Datatype> {
    let size = nonzero_size("opaque", size)?;
    // The class flags encode the length of the tag (in the lower bits).
    let tag_len = (flags & 0xFF) as usize;

    let tag = if tag_len > 0 {
        let tag_bytes = cursor.read_bytes(tag_len)?;
        // Trim trailing nulls
        let end = tag_bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        String::from_utf8_lossy(&tag_bytes[..end]).into_owned()
    } else {
        String::new()
    };

    // Pad to 8-byte alignment
    let padded = (tag_len + 7) & !7;
    if padded > tag_len {
        cursor.skip(padded - tag_len)?;
    }

    Ok(Datatype::Opaque { size, tag })
}

// ---------------------------------------------------------------------------
// Class 6: Compound
// ---------------------------------------------------------------------------

fn parse_compound(
    cursor: &mut Cursor<'_>,
    flags: u32,
    size: u32,
    version: u8,
    depth: usize,
) -> Result<(Datatype, Option<BitLayoutTree>)> {
    let size = nonzero_size("compound", size)?;
    // Lower 16 bits of class flags = number of members
    let n_members = (flags & 0xFFFF) as usize;
    let byte_offset_size = compound_member_offset_size(size);

    let mut fields = Vec::with_capacity(n_members);
    let mut bit_members = Vec::new();

    for field_idx in 0..n_members {
        let name_start = cursor.position();
        let name = cursor.read_null_terminated_string()?;

        if version < 3 {
            // V1/V2: the name, null terminator included, is padded to a multiple of
            // eight bytes counted from the start of the name, not from the start of the
            // buffer. A member whose datatype description is not a multiple of eight
            // bytes long (a fixed-length string's is 8, a float's 20) leaves the next
            // name off the buffer's 8-byte grid.
            let used = (cursor.position() - name_start) as usize;
            cursor.skip(used.next_multiple_of(8) - used)?;
        }

        let byte_offset = if version == 1 {
            // V1: byte offset is `size of offsets` (4 bytes)
            cursor.read_u32_le()?
        } else if version >= 3 {
            cursor.read_uvar(byte_offset_size)? as u32
        } else {
            // V2/V3: byte offset is 4 bytes
            cursor.read_u32_le()?
        };

        let inline_dims = if version == 1 {
            // V1: dimensionality (1 byte), reserved (3 bytes), dim perm (4 bytes),
            // reserved (4 bytes), dim sizes (4 * 4 = 16 bytes)
            let dimensionality = cursor.read_u8()?;
            cursor.skip(3)?; // reserved
            cursor.skip(4)?; // dimension permutation
            cursor.skip(4)?; // reserved
            let mut raw_dims = [0u32; 4];
            for slot in &mut raw_dims {
                *slot = cursor.read_u32_le()?;
            }
            if dimensionality > 4 {
                return Err(Error::InvalidData(format!(
                    "compound v1 member dimensionality {dimensionality} exceeds 4"
                )));
            }
            let dims = raw_dims[..usize::from(dimensionality)]
                .iter()
                .map(|&d| {
                    if d == 0 {
                        Err(Error::InvalidData(
                            "compound v1 member array has a zero-sized dimension".into(),
                        ))
                    } else {
                        Ok(u64::from(d))
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            (!dims.is_empty()).then_some(dims)
        } else {
            None
        };

        let (raw_member_dt, _member_size, raw_member_bits) =
            parse_datatype_description_at_depth(cursor, depth + 1)?;
        let (member_dt, member_bits) = if let Some(dims) = inline_dims {
            (
                Datatype::Array {
                    base: Box::new(raw_member_dt),
                    dims,
                },
                raw_member_bits.map(|elem| BitLayoutTree::Array {
                    elem: Box::new(elem),
                }),
            )
        } else {
            (raw_member_dt, raw_member_bits)
        };
        if let Some(tree) = member_bits {
            bit_members.push((field_idx, tree));
        }

        fields.push(CompoundField {
            name,
            byte_offset,
            datatype: member_dt,
        });
    }

    let layout = if bit_members.is_empty() {
        None
    } else {
        Some(BitLayoutTree::Compound {
            members: bit_members,
        })
    };
    Ok((Datatype::Compound { size, fields }, layout))
}

fn compound_member_offset_size(size: u32) -> usize {
    match size {
        0..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFF_FFFF => 3,
        _ => 4,
    }
}

// ---------------------------------------------------------------------------
// Class 7: Reference
// ---------------------------------------------------------------------------

fn parse_reference(flags: u32, version: u8, size: u32) -> Result<Datatype> {
    // Bit 0-3: reference type.
    // v0-v3: 0 = H5R_OBJECT, 1 = H5R_DATASET_REGION.
    // v4+ (HDF5 1.12+ H5T_STD_REF): 2 = unified/H5R_OBJECT2, 3 = H5R_DATASET_REGION2, 4 = H5R_ATTR.
    let ref_type = match (version >= 4, flags & 0x0F) {
        (_, 0) => ReferenceType::Object,
        (_, 1) => ReferenceType::DatasetRegion,
        (true, 2) => ReferenceType::Object2,
        (true, 3) => ReferenceType::DatasetRegion2,
        (true, 4) => ReferenceType::Attribute,
        _ => ReferenceType::Object,
    };

    Ok(Datatype::Reference {
        ref_type,
        size: small_size("reference", size)?,
    })
}

// ---------------------------------------------------------------------------
// Class 8: Enum
// ---------------------------------------------------------------------------

fn parse_enum(
    cursor: &mut Cursor<'_>,
    flags: u32,
    size: u32,
    version: u8,
    depth: usize,
) -> Result<(Datatype, Option<BitLayoutTree>)> {
    let size = nonzero_size("enum", size)?;
    let n_members = (flags & 0xFFFF) as usize;

    // Base type
    let (base_dt, base_size, base_bits) = parse_datatype_description_at_depth(cursor, depth + 1)?;
    if size != base_size {
        return Err(Error::InvalidData(format!(
            "enum datatype size ({size}) does not match base datatype size ({base_size})"
        )));
    }

    // Member names (null-terminated)
    let mut names = Vec::with_capacity(n_members);
    for _ in 0..n_members {
        let name_start = cursor.position();
        names.push(cursor.read_null_terminated_string()?);
        if version < 3 {
            // V1/V2 names include padding to a multiple of eight bytes,
            // relative to each name's start and including the null terminator.
            // V3 names have no padding.
            let used = (cursor.position() - name_start) as usize;
            cursor.skip(used.next_multiple_of(8) - used)?;
        }
    }

    // Member values (each is `size` bytes, matching the base type size)
    let member_value_size = size as usize;
    let mut members = Vec::with_capacity(n_members);
    for name in names {
        let value = cursor.read_bytes(member_value_size)?.to_vec();
        members.push(EnumMember { name, value });
    }

    let layout = base_bits.map(|elem| BitLayoutTree::Enum {
        elem: Box::new(elem),
    });
    Ok((
        Datatype::Enum {
            base: Box::new(base_dt),
            members,
        },
        layout,
    ))
}

// ---------------------------------------------------------------------------
// Class 9: Variable-length
// ---------------------------------------------------------------------------

fn parse_varlen(cursor: &mut Cursor<'_>, flags: u32, _size: u32, depth: usize) -> Result<Datatype> {
    // Bits 0-3: type (0 = sequence, 1 = string)
    let kind = match flags & 0x0F {
        0 => VarLenKind::Sequence,
        1 => VarLenKind::String,
        other => VarLenKind::Unknown(other as u8),
    };
    // Bits 4-7: padding type (for strings)
    let padding = string_padding_from_bits((flags >> 4) & 0x0F);
    // Bits 8-11: character set (for strings)
    let encoding = string_encoding_from_bits((flags >> 8) & 0x0F);

    // Base type follows
    let (base_dt, _base_size, base_bits) = parse_datatype_description_at_depth(cursor, depth + 1)?;
    if base_bits.is_some() {
        return Err(Error::UnsupportedEncoding(
            "non-default bit layout inside variable-length base datatype is not yet supported"
                .into(),
        ));
    }

    Ok(Datatype::VarLen {
        base: Box::new(base_dt),
        kind,
        encoding,
        padding,
    })
}

fn string_padding_from_bits(bits: u32) -> StringPadding {
    match bits {
        0 => StringPadding::NullTerminate,
        1 => StringPadding::NullPad,
        2 => StringPadding::SpacePad,
        _ => StringPadding::NullTerminate,
    }
}

fn string_encoding_from_bits(bits: u32) -> StringEncoding {
    match bits {
        0 => StringEncoding::Ascii,
        1 => StringEncoding::Utf8,
        _ => StringEncoding::Ascii,
    }
}

// ---------------------------------------------------------------------------
// Class 10: Array
// ---------------------------------------------------------------------------

fn parse_array(
    cursor: &mut Cursor<'_>,
    size: u32,
    version: u8,
    depth: usize,
) -> Result<(Datatype, Option<BitLayoutTree>)> {
    let size = nonzero_size("array", size)?;
    let rank = cursor.read_u8()? as usize;

    if version < 3 {
        // Version 1/2: 3 reserved bytes after rank
        cursor.skip(3)?;
    }

    let mut dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        let dim = cursor.read_u32_le()?;
        if dim == 0 {
            // libhdf5 rejects zero-sized array dimensions; the element would
            // be zero bytes wide.
            return Err(Error::InvalidData(
                "array datatype has a zero-sized dimension".into(),
            ));
        }
        dims.push(u64::from(dim));
    }

    if version < 3 {
        // Version 1: permutation indices (rank * u32) — skip them
        cursor.skip(rank * 4)?;
    }

    // Base type
    let (base_dt, base_size, base_bits) = parse_datatype_description_at_depth(cursor, depth + 1)?;
    let expected_size = dims
        .iter()
        .try_fold(u64::from(base_size), |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidData("array datatype byte size overflows u64".into()))?;
    if u64::from(size) != expected_size {
        return Err(Error::InvalidData(format!(
            "array datatype size ({size}) does not match expected size ({expected_size})"
        )));
    }
    let layout = base_bits.map(|elem| BitLayoutTree::Array {
        elem: Box::new(elem),
    });

    Ok((
        Datatype::Array {
            base: Box::new(base_dt),
            dims,
        },
        layout,
    ))
}

// ---------------------------------------------------------------------------
// Class 11: Complex (HDF5 2.0 H5T_COMPLEX)
// ---------------------------------------------------------------------------

fn parse_complex(
    cursor: &mut Cursor<'_>,
    _flags: u32,
    size: u32,
    depth: usize,
) -> Result<Datatype> {
    let total_size = nonzero_size("complex", size)?;
    let (base_dt, base_size, _bits) = parse_datatype_description_at_depth(cursor, depth + 1)?;
    let (component_size, byte_order) = match base_dt {
        Datatype::FloatingPoint {
            size: s,
            byte_order,
        } if matches!(s, 2 | 4 | 8) => (s, byte_order),
        other => {
            return Err(Error::UnsupportedEncoding(format!(
                "H5T_COMPLEX requires 2-, 4-, or 8-byte IEEE floating-point base, got {other:?}"
            )));
        }
    };
    if base_size != u32::from(component_size) || total_size != base_size.saturating_mul(2) {
        return Err(Error::InvalidData(format!(
            "H5T_COMPLEX size {total_size} does not match 2 * component size {component_size}"
        )));
    }
    Ok(Datatype::Complex {
        component_size,
        byte_order,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build the 4-byte class+version+flags word.
    fn class_word(class: u8, version: u8, flags: u32) -> u32 {
        (class as u32) | ((version as u32) << 4) | (flags << 8)
    }

    /// Encode `levels` nested v3 array datatypes around a 4-byte fixed-point
    /// base.
    fn nested_array_datatype(levels: usize) -> Vec<u8> {
        let mut data = Vec::new();
        for level in 0..levels {
            let depth_remaining = levels - level;
            let shift = u32::try_from(depth_remaining.min(29)).unwrap_or(29);
            let size = 4u32.saturating_mul(1u32 << shift);
            data.extend_from_slice(&class_word(10, 3, 0x00).to_le_bytes());
            data.extend_from_slice(&size.to_le_bytes());
            data.push(1); // rank
            data.extend_from_slice(&2u32.to_le_bytes()); // dim
        }
        // Fixed-point base.
        data.extend_from_slice(&class_word(0, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());
        data
    }

    #[test]
    fn deeply_nested_datatype_is_rejected() {
        let data = nested_array_datatype(64);
        let mut cursor = Cursor::new(&data);
        let err = parse(&mut cursor, data.len()).unwrap_err();
        assert!(
            err.to_string().contains("nesting exceeds"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn moderately_nested_datatype_parses() {
        let data = nested_array_datatype(4);
        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        let mut dt = &msg.datatype;
        for _ in 0..4 {
            match dt {
                Datatype::Array { base, dims } => {
                    assert_eq!(dims.as_slice(), &[2]);
                    dt = base;
                }
                other => panic!("expected Array, got {other:?}"),
            }
        }
        assert!(matches!(dt, Datatype::FixedPoint { size: 4, .. }));
    }

    #[test]
    fn parse_u32_le() {
        let mut data = Vec::new();
        // class=0 (fixed-point), version=1, flags: bit0=0 (LE), bit3=0 (unsigned)
        data.extend_from_slice(&class_word(0, 1, 0x00).to_le_bytes());
        // size = 4
        data.extend_from_slice(&4u32.to_le_bytes());
        // properties: bit offset=0, bit precision=32
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        assert_eq!(msg.size, 4);
        match &msg.datatype {
            Datatype::FixedPoint {
                size,
                signed,
                byte_order,
            } => {
                assert_eq!(*size, 4);
                assert!(!*signed);
                assert_eq!(*byte_order, ByteOrder::LittleEndian);
            }
            other => panic!("expected FixedPoint, got {:?}", other),
        }
    }

    #[test]
    fn parse_i64_be() {
        let mut data = Vec::new();
        // class=0 (fixed-point), version=1, flags: bit0=1 (BE), bit3=1 (signed)
        data.extend_from_slice(&class_word(0, 1, 0x09).to_le_bytes());
        // size = 8
        data.extend_from_slice(&8u32.to_le_bytes());
        // properties: bit offset=0, bit precision=64
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&64u16.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        assert_eq!(msg.size, 8);
        match &msg.datatype {
            Datatype::FixedPoint {
                size,
                signed,
                byte_order,
            } => {
                assert_eq!(*size, 8);
                assert!(*signed);
                assert_eq!(*byte_order, ByteOrder::BigEndian);
            }
            other => panic!("expected FixedPoint, got {:?}", other),
        }
    }

    #[test]
    fn parse_f32_le() {
        let mut data = Vec::new();
        // class=1 (float), version=1, flags: bit0=0 (LE), bit6=0
        data.extend_from_slice(&class_word(1, 1, 0x20).to_le_bytes());
        // size = 4
        data.extend_from_slice(&4u32.to_le_bytes());
        // properties: bit offset=0, bit precision=32
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());
        // exp location=23, exp size=8
        data.push(23);
        data.push(8);
        // mant location=0, mant size=23
        data.push(0);
        data.push(23);
        // exp bias=127
        data.extend_from_slice(&127u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        assert_eq!(msg.size, 4);
        match &msg.datatype {
            Datatype::FloatingPoint { size, byte_order } => {
                assert_eq!(*size, 4);
                assert_eq!(*byte_order, ByteOrder::LittleEndian);
            }
            other => panic!("expected FloatingPoint, got {:?}", other),
        }
    }

    #[test]
    fn parse_f64_be() {
        let mut data = Vec::new();
        // class=1 (float), version=1, flags: bit0=1 (BE), bit6=0
        data.extend_from_slice(&class_word(1, 1, 0x01).to_le_bytes());
        // size = 8
        data.extend_from_slice(&8u32.to_le_bytes());
        // properties
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&64u16.to_le_bytes());
        data.push(52);
        data.push(11);
        data.push(0);
        data.push(52);
        data.extend_from_slice(&1023u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        assert_eq!(msg.size, 8);
        match &msg.datatype {
            Datatype::FloatingPoint { size, byte_order } => {
                assert_eq!(*size, 8);
                assert_eq!(*byte_order, ByteOrder::BigEndian);
            }
            other => panic!("expected FloatingPoint, got {:?}", other),
        }
    }

    #[test]
    fn parse_string_fixed_ascii() {
        let mut data = Vec::new();
        // class=3 (string), version=1, flags: padding=0 (null-term), charset=0 (ascii)
        data.extend_from_slice(&class_word(3, 1, 0x00).to_le_bytes());
        // size = 32
        data.extend_from_slice(&32u32.to_le_bytes());
        // No property bytes for strings.

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        assert_eq!(msg.size, 32);
        match &msg.datatype {
            Datatype::String {
                size,
                encoding,
                padding,
            } => {
                assert_eq!(*size, StringSize::Fixed(32));
                assert_eq!(*encoding, StringEncoding::Ascii);
                assert_eq!(*padding, StringPadding::NullTerminate);
            }
            other => panic!("expected String, got {:?}", other),
        }
    }

    #[test]
    fn parse_string_utf8_space_pad() {
        let mut data = Vec::new();
        // class=3, version=1, flags: padding=2 (space-pad), charset=1 (utf8)
        // padding bits 0-3 = 2, charset bits 4-7 = 1
        let flags: u32 = 0x02 | (0x01 << 4);
        data.extend_from_slice(&class_word(3, 1, flags).to_le_bytes());
        data.extend_from_slice(&16u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::String {
                size,
                encoding,
                padding,
            } => {
                assert_eq!(*size, StringSize::Fixed(16));
                assert_eq!(*encoding, StringEncoding::Utf8);
                assert_eq!(*padding, StringPadding::SpacePad);
            }
            other => panic!("expected String, got {:?}", other),
        }
    }

    #[test]
    fn parse_varlen_string_preserves_flags() {
        let mut data = Vec::new();
        // class=9, version=1, flags: kind=string, padding=space-pad, charset=utf8
        let flags: u32 = 0x01 | (0x02 << 4) | (0x01 << 8);
        data.extend_from_slice(&class_word(9, 1, flags).to_le_bytes());
        data.extend_from_slice(&16u32.to_le_bytes());
        data.extend_from_slice(&class_word(0, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&8u16.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::VarLen {
                base,
                kind,
                encoding,
                padding,
            } => {
                assert_eq!(*kind, VarLenKind::String);
                assert_eq!(*encoding, StringEncoding::Utf8);
                assert_eq!(*padding, StringPadding::SpacePad);
                assert!(matches!(
                    base.as_ref(),
                    Datatype::FixedPoint {
                        size: 1,
                        signed: false,
                        byte_order: ByteOrder::LittleEndian
                    }
                ));
            }
            other => panic!("expected VarLen, got {:?}", other),
        }
    }

    #[test]
    fn parse_varlen_sequence_preserves_kind() {
        let mut data = Vec::new();
        data.extend_from_slice(&class_word(9, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&16u32.to_le_bytes());
        data.extend_from_slice(&class_word(0, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::VarLen { kind, base, .. } => {
                assert_eq!(*kind, VarLenKind::Sequence);
                assert!(matches!(
                    base.as_ref(),
                    Datatype::FixedPoint {
                        size: 4,
                        signed: false,
                        byte_order: ByteOrder::LittleEndian
                    }
                ));
            }
            other => panic!("expected VarLen, got {:?}", other),
        }
    }

    #[test]
    fn parse_reference_object() {
        let mut data = Vec::new();
        // class=7, version=1, flags: ref_type=0 (object)
        data.extend_from_slice(&class_word(7, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&8u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::Reference { ref_type, size } => {
                assert_eq!(*ref_type, ReferenceType::Object);
                assert_eq!(*size, 8);
            }
            other => panic!("expected Reference, got {:?}", other),
        }
    }

    #[test]
    fn parse_reference_region() {
        let mut data = Vec::new();
        // class=7, version=1, flags: ref_type=1 (dataset region)
        data.extend_from_slice(&class_word(7, 1, 0x01).to_le_bytes());
        data.extend_from_slice(&12u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::Reference { ref_type, size } => {
                assert_eq!(*ref_type, ReferenceType::DatasetRegion);
                assert_eq!(*size, 12);
            }
            other => panic!("expected Reference, got {:?}", other),
        }
    }

    /// A version 1 compound member: its name padded to a multiple of eight bytes, the
    /// byte offset, then dimensionality, reserved, permutation, reserved and four
    /// dimension sizes, then the member's own datatype description.
    fn compound_v1_member(data: &mut Vec<u8>, name: &str, offset: u32, member: &[u8]) {
        let mut padded = name.as_bytes().to_vec();
        padded.push(0);
        padded.resize(padded.len().next_multiple_of(8), 0);
        data.extend_from_slice(&padded);
        data.extend_from_slice(&offset.to_le_bytes());
        data.extend_from_slice(&[0u8; 28]);
        data.extend_from_slice(member);
    }

    #[test]
    fn parse_compound_v1_pads_names_relative_to_their_start() {
        // A float description is 20 bytes and a fixed string's is 8, so after the first
        // two members the third name starts four bytes off the buffer's 8-byte grid
        // (as in HEC-RAS attribute tables). Its padding must still be counted from the
        // start of the name.
        let mut float = Vec::new();
        float.extend_from_slice(&class_word(1, 1, 0x20).to_le_bytes());
        float.extend_from_slice(&4u32.to_le_bytes());
        float.extend_from_slice(&0u16.to_le_bytes());
        float.extend_from_slice(&32u16.to_le_bytes());
        float.extend_from_slice(&[23, 8, 0, 23]);
        float.extend_from_slice(&127u32.to_le_bytes());
        let mut string = Vec::new();
        string.extend_from_slice(&class_word(3, 1, 0x00).to_le_bytes());
        string.extend_from_slice(&16u32.to_le_bytes());
        let mut int = Vec::new();
        int.extend_from_slice(&class_word(0, 1, 0x08).to_le_bytes());
        int.extend_from_slice(&4u32.to_le_bytes());
        int.extend_from_slice(&0u16.to_le_bytes());
        int.extend_from_slice(&32u16.to_le_bytes());

        let mut data = Vec::new();
        data.extend_from_slice(&class_word(6, 1, 3).to_le_bytes());
        data.extend_from_slice(&24u32.to_le_bytes());
        compound_v1_member(&mut data, "x", 0, &float);
        compound_v1_member(&mut data, "name", 4, &string);
        compound_v1_member(&mut data, "count", 20, &int);

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::Compound { size, fields } => {
                assert_eq!(*size, 24);
                let names: Vec<_> = fields
                    .iter()
                    .map(|f| (f.name.as_str(), f.byte_offset))
                    .collect();
                assert_eq!(names, [("x", 0), ("name", 4), ("count", 20)]);
                assert!(matches!(
                    fields[2].datatype,
                    Datatype::FixedPoint {
                        size: 4,
                        signed: true,
                        ..
                    }
                ));
            }
            other => panic!("expected Compound, got {:?}", other),
        }
        assert_eq!(cursor.position() as usize, data.len());
    }

    #[test]
    fn parse_compound_v3_variable_member_offsets() {
        let mut data = Vec::new();
        data.extend_from_slice(&class_word(6, 3, 2).to_le_bytes());
        data.extend_from_slice(&16u32.to_le_bytes());

        data.extend_from_slice(b"dataset\0");
        data.push(0x00);
        data.extend_from_slice(&class_word(7, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&8u32.to_le_bytes());

        data.extend_from_slice(b"dimension\0");
        data.push(0x08);
        data.extend_from_slice(&class_word(0, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::Compound { size, fields } => {
                assert_eq!(*size, 16);
                assert_eq!(fields.len(), 2);
                assert_eq!(fields[0].name, "dataset");
                assert_eq!(fields[0].byte_offset, 0);
                assert_eq!(fields[1].name, "dimension");
                assert_eq!(fields[1].byte_offset, 8);
            }
            other => panic!("expected Compound, got {:?}", other),
        }
    }

    #[test]
    fn parse_enum_u8() {
        let mut data = Vec::new();
        // class=8 (enum), version=3, flags: n_members=2
        data.extend_from_slice(&class_word(8, 3, 2).to_le_bytes());
        // size = 1
        data.extend_from_slice(&1u32.to_le_bytes());

        // Base type: u8 (class=0, version=1, flags=0, size=1, props: offset=0 precision=8)
        data.extend_from_slice(&class_word(0, 1, 0).to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&8u16.to_le_bytes());

        // Member names
        data.extend_from_slice(b"OFF\0");
        data.extend_from_slice(b"ON\0");

        // Member values (1 byte each, matching size=1)
        data.push(0x00);
        data.push(0x01);

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::Enum { base, members } => {
                assert!(matches!(
                    base.as_ref(),
                    Datatype::FixedPoint {
                        size: 1,
                        signed: false,
                        ..
                    }
                ));
                assert_eq!(members.len(), 2);
                assert_eq!(members[0].name, "OFF");
                assert_eq!(members[0].value, vec![0x00]);
                assert_eq!(members[1].name, "ON");
                assert_eq!(members[1].value, vec![0x01]);
            }
            other => panic!("expected Enum, got {:?}", other),
        }
    }

    #[test]
    fn parse_enum_member_names_across_versions() {
        let expected = [
            ("bare", 2),
            ("urban", 3),
            ("vegetation", 1),
            ("water", 0),
            ("abcdefg", 4),
            ("abcdefgh", 5),
        ];
        for version in [1, 2, 3] {
            // Descriptions may also be nested at an unaligned buffer position.
            for prefix_len in [0, 3] {
                let mut data = vec![0; prefix_len];
                data.extend_from_slice(&class_word(8, version, 6).to_le_bytes());
                data.extend_from_slice(&1u32.to_le_bytes());
                data.extend_from_slice(&class_word(0, 1, 0).to_le_bytes());
                data.extend_from_slice(&1u32.to_le_bytes());
                data.extend_from_slice(&[0, 0, 8, 0]);

                // The u8 base description is 12 bytes, so the first name is
                // already off the buffer's 8-byte grid even without a prefix.
                if version < 3 {
                    data.extend_from_slice(b"bare\0\0\0\0urban\0\0\0");
                    data.extend_from_slice(b"vegetation\0\0\0\0\0\0water\0\0\0");
                    // Include names whose terminator ends on or crosses an
                    // 8-byte boundary.
                    data.extend_from_slice(b"abcdefg\0abcdefgh\0\0\0\0\0\0\0\0");
                } else {
                    data.extend_from_slice(b"bare\0urban\0vegetation\0water\0abcdefg\0abcdefgh\0");
                }
                data.extend_from_slice(&[2, 3, 1, 0, 4, 5]);
                let description_end = data.len();
                data.push(0xAB); // The next field must remain untouched.

                let mut cursor = Cursor::new(&data);
                cursor.skip(prefix_len).unwrap();
                let (datatype, size) = parse_datatype_description(&mut cursor).unwrap();
                assert_eq!(size, 1);
                assert_eq!(
                    datatype,
                    Datatype::Enum {
                        base: Box::new(Datatype::FixedPoint {
                            size: 1,
                            signed: false,
                            byte_order: ByteOrder::LittleEndian,
                        }),
                        members: expected
                            .iter()
                            .map(|&(name, value)| EnumMember {
                                name: name.into(),
                                value: vec![value],
                            })
                            .collect(),
                    },
                    "version {version}, prefix {prefix_len}"
                );
                assert_eq!(cursor.position() as usize, description_end);
                assert_eq!(cursor.read_u8().unwrap(), 0xAB);
            }
        }
    }

    #[test]
    fn parse_enum_rejects_truncated_name_padding() {
        for version in [1, 2] {
            let mut data = Vec::new();
            data.extend_from_slice(&class_word(8, version, 1).to_le_bytes());
            data.extend_from_slice(&1u32.to_le_bytes());
            data.extend_from_slice(&class_word(0, 1, 0).to_le_bytes());
            data.extend_from_slice(&1u32.to_le_bytes());
            data.extend_from_slice(&[0, 0, 8, 0]);
            // A name and value fit, but the required name padding is missing.
            data.extend_from_slice(b"x\0\x01");

            let mut cursor = Cursor::new(&data);
            assert!(matches!(
                parse_datatype_description(&mut cursor),
                Err(Error::UnexpectedEof { .. })
            ));
        }
    }

    #[test]
    fn bitfield_datatype_parses_size_and_byte_order() {
        let mut data = Vec::new();
        // class=4 (bitfield), version=1, flags: bit0=0 (LE)
        data.extend_from_slice(&class_word(4, 1, 0x00).to_le_bytes());
        data.extend_from_slice(&2u32.to_le_bytes());
        // properties: bit offset=0, bit precision=16
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&16u16.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, data.len()).unwrap();
        match &msg.datatype {
            Datatype::Bitfield { size, byte_order } => {
                assert_eq!(*size, 2);
                assert_eq!(*byte_order, ByteOrder::LittleEndian);
            }
            other => panic!("expected Bitfield, got {:?}", other),
        }
    }

    fn datatype_with_size(class: u8, flags: u32, size: u32, properties: &[u8]) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(&class_word(class, 1, flags).to_le_bytes());
        data.extend_from_slice(&size.to_le_bytes());
        data.extend_from_slice(properties);
        data
    }

    #[test]
    fn zero_width_datatypes_are_rejected() {
        let cases: [(&str, Vec<u8>); 7] = [
            ("fixed-point", datatype_with_size(0, 0, 0, &[0; 4])),
            ("floating-point", datatype_with_size(1, 0x20, 0, &[0; 12])),
            ("time", datatype_with_size(2, 0, 0, &[0; 2])),
            ("bitfield", datatype_with_size(4, 0, 0, &[0; 4])),
            ("opaque", datatype_with_size(5, 0, 0, &[])),
            ("compound", datatype_with_size(6, 0, 0, &[])),
            ("reference", datatype_with_size(7, 0, 0, &[])),
        ];
        for (class, data) in cases {
            let err = parse(&mut Cursor::new(&data), data.len()).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidData(message) if message == &format!("{class} datatype has size 0")),
                "{class}: {err}"
            );
        }
    }

    #[test]
    fn zero_sized_array_dimension_is_rejected() {
        let mut data = Vec::new();
        data.extend_from_slice(&class_word(10, 3, 0).to_le_bytes());
        data.extend_from_slice(&4u32.to_le_bytes()); // non-zero size so dimension check runs
        data.push(1); // rank
        data.extend_from_slice(&0u32.to_le_bytes()); // dimension 0
        data.extend_from_slice(&datatype_with_size(0, 0, 4, &[0, 0, 32, 0]));
        let err = parse(&mut Cursor::new(&data), data.len()).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidData(message) if message.contains("zero-sized dimension")),
            "{err}"
        );
    }

    #[test]
    fn numeric_datatype_sizes_are_not_truncated() {
        for size in [256u32, 264] {
            let data = datatype_with_size(0, 0, size, &[0; 4]);
            let err = parse(&mut Cursor::new(&data), data.len()).unwrap_err();
            assert!(matches!(err, Error::UnsupportedEncoding(_)), "{err}");
        }
        let props = [
            0,
            0,
            (255u16 * 8).to_le_bytes()[0],
            (255u16 * 8).to_le_bytes()[1],
        ];
        let data = datatype_with_size(0, 0, 255, &props);
        let msg = parse(&mut Cursor::new(&data), data.len()).unwrap();
        assert!(matches!(
            msg.datatype,
            Datatype::FixedPoint { size: 255, .. }
        ));
    }

    #[test]
    fn fixed_point_and_bitfield_preserve_and_apply_bit_layout() {
        // Unsigned 12-bit integer at bit offset 4 inside a 32-bit LE word.
        let mut props = Vec::new();
        props.extend_from_slice(&4u16.to_le_bytes());
        props.extend_from_slice(&12u16.to_le_bytes());
        let data = datatype_with_size(0, 0x00, 4, &props);
        let (msg, layout) = parse_with_bit_layout(&mut Cursor::new(&data), data.len()).unwrap();
        assert_eq!(
            layout,
            Some(BitLayoutTree::Atomic(BitLayout {
                bit_offset: 4,
                bit_precision: 12
            }))
        );
        let raw_words: [u32; 8] = [0x0, 0x10, 0x20, 0x640, 0x4000, 0x7ff0, 0xfff0, 0x70];
        let mut bytes: Vec<u8> = raw_words.iter().flat_map(|v| v.to_le_bytes()).collect();
        apply_bit_layout_tree_to_buffer(&msg.datatype, layout.as_ref().unwrap(), &mut bytes, true)
            .unwrap();
        let decoded: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded, vec![0, 1, 2, 100, 1024, 2047, 4095, 7]);

        // Signed 12-bit integer at bit offset 4 inside a 32-bit BE word.
        let be_data = datatype_with_size(0, 0x09, 4, &props);
        let (be_msg, be_layout) =
            parse_with_bit_layout(&mut Cursor::new(&be_data), be_data.len()).unwrap();
        let be_words: [u32; 8] = [0x0, 0x10, 0xfff0, 0x8000, 0x7ff0, 0xf9c0, 0x640, 0xff90];
        let mut be_bytes: Vec<u8> = be_words.iter().flat_map(|v| v.to_be_bytes()).collect();
        apply_bit_layout_tree_to_buffer(
            &be_msg.datatype,
            be_layout.as_ref().unwrap(),
            &mut be_bytes,
            false,
        )
        .unwrap();
        let decoded_signed: Vec<i32> = be_bytes
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded_signed, vec![0, 1, -1, -2048, 2047, -100, 100, -7]);

        // Bitfield preserves layout and masks without sign-extending.
        let bf_data = datatype_with_size(4, 0x00, 4, &props);
        let (bf_msg, bf_layout) =
            parse_with_bit_layout(&mut Cursor::new(&bf_data), bf_data.len()).unwrap();
        let mut bf_bytes = 0xFFFF_FFF0u32.to_le_bytes().to_vec();
        apply_bit_layout_tree_to_buffer(
            &bf_msg.datatype,
            bf_layout.as_ref().unwrap(),
            &mut bf_bytes,
            true,
        )
        .unwrap();
        assert_eq!(u32::from_ne_bytes(bf_bytes.try_into().unwrap()), 0x0FFF);

        // Out-of-bounds bit layout is rejected as InvalidData.
        let mut bad_props = Vec::new();
        bad_props.extend_from_slice(&28u16.to_le_bytes());
        bad_props.extend_from_slice(&8u16.to_le_bytes());
        let bad = datatype_with_size(0, 0, 4, &bad_props);
        assert!(matches!(
            parse(&mut Cursor::new(&bad), bad.len()),
            Err(Error::InvalidData(_))
        ));

        // Nested non-default bit layout inside Array is preserved and decoded.
        let mut arr = Vec::new();
        arr.extend_from_slice(&class_word(10, 3, 0).to_le_bytes());
        arr.extend_from_slice(&8u32.to_le_bytes());
        arr.push(1);
        arr.extend_from_slice(&2u32.to_le_bytes());
        arr.extend_from_slice(&data);
        let (arr_msg, arr_tree) = parse_with_bit_layout(&mut Cursor::new(&arr), arr.len()).unwrap();
        let arr_tree = arr_tree.expect("array should carry nested bit layout");
        let mut arr_bytes: Vec<u8> = [0x0050u32, 0xFFF0u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        apply_bit_layout_tree_to_buffer(&arr_msg.datatype, &arr_tree, &mut arr_bytes, true)
            .unwrap();
        let arr_decoded: Vec<u32> = arr_bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(arr_decoded, vec![5, 4095]);

        // Nested non-default bit layout inside Compound is preserved and decoded.
        let mut cmp = Vec::new();
        cmp.extend_from_slice(&class_word(6, 3, 1).to_le_bytes());
        cmp.extend_from_slice(&4u32.to_le_bytes());
        cmp.extend_from_slice(b"val\0");
        cmp.push(0); // 1-byte member offset for total size 4
        cmp.extend_from_slice(&data);
        let (cmp_msg, cmp_tree) = parse_with_bit_layout(&mut Cursor::new(&cmp), cmp.len()).unwrap();
        let cmp_tree = cmp_tree.expect("compound should carry nested bit layout");
        let mut cmp_bytes = 0x1230u32.to_le_bytes().to_vec();
        apply_bit_layout_tree_to_buffer(&cmp_msg.datatype, &cmp_tree, &mut cmp_bytes, true)
            .unwrap();
        assert_eq!(u32::from_ne_bytes(cmp_bytes.try_into().unwrap()), 0x123);

        // Nested non-default bit layout inside Enum is preserved and decoded.
        let mut enm = Vec::new();
        enm.extend_from_slice(&class_word(8, 3, 1).to_le_bytes());
        enm.extend_from_slice(&4u32.to_le_bytes());
        enm.extend_from_slice(&data);
        enm.extend_from_slice(b"ONE\0");
        enm.extend_from_slice(&0x10u32.to_le_bytes());
        let (enm_msg, enm_tree) = parse_with_bit_layout(&mut Cursor::new(&enm), enm.len()).unwrap();
        let enm_tree = enm_tree.expect("enum should carry nested bit layout");
        let mut enm_bytes = 0x0010u32.to_le_bytes().to_vec();
        apply_bit_layout_tree_to_buffer(&enm_msg.datatype, &enm_tree, &mut enm_bytes, true)
            .unwrap();
        assert_eq!(u32::from_ne_bytes(enm_bytes.try_into().unwrap()), 1);

        // Nested non-default bit layout inside VarLen remains unsupported.
        let mut vl = Vec::new();
        vl.extend_from_slice(&class_word(9, 1, 0).to_le_bytes());
        vl.extend_from_slice(&16u32.to_le_bytes());
        vl.extend_from_slice(&data);
        assert!(matches!(
            parse(&mut Cursor::new(&vl), vl.len()),
            Err(Error::UnsupportedEncoding(_))
        ));
    }

    #[test]
    fn vax_and_custom_float_layouts_are_rejected() {
        let mut ieee_f32 = Vec::new();
        ieee_f32.extend_from_slice(&0u16.to_le_bytes());
        ieee_f32.extend_from_slice(&32u16.to_le_bytes());
        ieee_f32.extend_from_slice(&[23, 8, 0, 23]);
        ieee_f32.extend_from_slice(&127u32.to_le_bytes());

        // VAX byte order: bo_hi=1 (bit 6), bo_lo=0 (bit 0).
        let vax = datatype_with_size(1, 0x40, 4, &ieee_f32);
        assert!(matches!(
            parse(&mut Cursor::new(&vax), vax.len()),
            Err(Error::UnsupportedEncoding(_))
        ));

        // Unknown byte order: bo_hi=1, bo_lo=1.
        let bad_bo = datatype_with_size(1, 0x41, 4, &ieee_f32);
        assert!(matches!(
            parse(&mut Cursor::new(&bad_bo), bad_bo.len()),
            Err(Error::UnsupportedEncoding(_))
        ));

        // Non-standard bit offset, precision, exponent, mantissa, and bias.
        let custom_variants = [
            (4u16, 28u16, 23u8, 8u8, 0u8, 23u8, 127u32),
            (0, 32, 22, 9, 0, 22, 127),
            (0, 32, 23, 8, 1, 22, 127),
            (0, 32, 23, 8, 0, 23, 128),
        ];
        for (bo, bp, el, es, ml, ms, bias) in custom_variants {
            let mut props = Vec::new();
            props.extend_from_slice(&bo.to_le_bytes());
            props.extend_from_slice(&bp.to_le_bytes());
            props.extend_from_slice(&[el, es, ml, ms]);
            props.extend_from_slice(&bias.to_le_bytes());
            let data = datatype_with_size(1, 0x20, 4, &props);
            assert!(
                matches!(
                    parse(&mut Cursor::new(&data), data.len()),
                    Err(Error::UnsupportedEncoding(_))
                ),
                "expected UnsupportedEncoding for {:?}",
                (bo, bp, el, es, ml, ms, bias)
            );
        }
    }

    #[test]
    fn parses_bfloat16_complex_and_v4_references() {
        // bfloat16 little-endian and big-endian.
        let mut bf_props = Vec::new();
        bf_props.extend_from_slice(&0u16.to_le_bytes());
        bf_props.extend_from_slice(&16u16.to_le_bytes());
        bf_props.extend_from_slice(&[7, 8, 0, 7]);
        bf_props.extend_from_slice(&127u32.to_le_bytes());
        let bf_le = datatype_with_size(1, 0x20, 2, &bf_props);
        let parsed = parse(&mut Cursor::new(&bf_le), bf_le.len()).unwrap();
        assert_eq!(
            parsed.datatype,
            Datatype::BFloat16 {
                byte_order: ByteOrder::LittleEndian
            }
        );
        let bf_be = datatype_with_size(1, 0x21, 2, &bf_props);
        let parsed_be = parse(&mut Cursor::new(&bf_be), bf_be.len()).unwrap();
        assert_eq!(
            parsed_be.datatype,
            Datatype::BFloat16 {
                byte_order: ByteOrder::BigEndian
            }
        );

        // HDF5 2.0 H5T_COMPLEX (class 11) with f32 components.
        let mut f32_props = Vec::new();
        f32_props.extend_from_slice(&0u16.to_le_bytes());
        f32_props.extend_from_slice(&32u16.to_le_bytes());
        f32_props.extend_from_slice(&[23, 8, 0, 23]);
        f32_props.extend_from_slice(&127u32.to_le_bytes());
        let f32_dt = datatype_with_size(1, 0x20, 4, &f32_props);
        let mut cplx = Vec::new();
        cplx.extend_from_slice(&class_word(11, 5, 0).to_le_bytes());
        cplx.extend_from_slice(&8u32.to_le_bytes());
        cplx.extend_from_slice(&f32_dt);
        let parsed_cplx = parse(&mut Cursor::new(&cplx), cplx.len()).unwrap();
        assert_eq!(
            parsed_cplx.datatype,
            Datatype::Complex {
                component_size: 4,
                byte_order: ByteOrder::LittleEndian
            }
        );

        // v4+ ReferenceType variants (Object2=2, DatasetRegion2=3, Attribute=4).
        for (rtype, expected) in [
            (2u32, ReferenceType::Object2),
            (3, ReferenceType::DatasetRegion2),
            (4, ReferenceType::Attribute),
        ] {
            let mut ref_dt = Vec::new();
            ref_dt.extend_from_slice(&class_word(7, 4, rtype).to_le_bytes());
            ref_dt.extend_from_slice(&64u32.to_le_bytes());
            let parsed_ref = parse(&mut Cursor::new(&ref_dt), ref_dt.len()).unwrap();
            assert_eq!(
                parsed_ref.datatype,
                Datatype::Reference {
                    ref_type: expected,
                    size: 64
                }
            );
        }

        // IEEE binary16 (_Float16) little-endian.
        let mut f16_props = Vec::new();
        f16_props.extend_from_slice(&0u16.to_le_bytes());
        f16_props.extend_from_slice(&16u16.to_le_bytes());
        f16_props.extend_from_slice(&[10, 5, 0, 10]);
        f16_props.extend_from_slice(&15u32.to_le_bytes());
        let f16_le = datatype_with_size(1, 0x20, 2, &f16_props);
        let parsed_f16 = parse(&mut Cursor::new(&f16_le), f16_le.len()).unwrap();
        assert_eq!(
            parsed_f16.datatype,
            Datatype::FloatingPoint {
                size: 2,
                byte_order: ByteOrder::LittleEndian
            }
        );
    }

    #[test]
    fn unsupported_class() {
        let mut data = Vec::new();
        // class=15 (invalid), version=1, flags=0
        data.extend_from_slice(&class_word(15, 1, 0).to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        assert!(parse(&mut cursor, data.len()).is_err());
    }

    #[test]
    fn compound_v1_inline_array_and_validation() {
        let mut f32_dt = Vec::new();
        f32_dt.extend_from_slice(&class_word(1, 1, 0x20).to_le_bytes());
        f32_dt.extend_from_slice(&4u32.to_le_bytes());
        f32_dt.extend_from_slice(&0u16.to_le_bytes());
        f32_dt.extend_from_slice(&32u16.to_le_bytes());
        f32_dt.extend_from_slice(&[23, 8, 0, 23]);
        f32_dt.extend_from_slice(&127u32.to_le_bytes());

        let build_cmp = |dimensionality: u8, dim0: u32| {
            let mut data = Vec::new();
            data.extend_from_slice(&class_word(6, 1, 1).to_le_bytes());
            data.extend_from_slice(&12u32.to_le_bytes());
            data.extend_from_slice(b"arr\0\0\0\0\0");
            data.extend_from_slice(&0u32.to_le_bytes());
            data.push(dimensionality);
            data.extend_from_slice(&[0u8; 11]); // reserved + perm + reserved
            data.extend_from_slice(&dim0.to_le_bytes());
            data.extend_from_slice(&[0u8; 12]);
            data.extend_from_slice(&f32_dt);
            data
        };

        let ok = build_cmp(1, 3);
        let msg = parse(&mut Cursor::new(&ok), ok.len()).unwrap();
        let Datatype::Compound { fields, .. } = msg.datatype else {
            panic!("expected Compound");
        };
        assert_eq!(
            fields[0].datatype,
            Datatype::Array {
                base: Box::new(Datatype::FloatingPoint {
                    size: 4,
                    byte_order: ByteOrder::LittleEndian,
                }),
                dims: vec![3],
            }
        );
        let bad_rank = build_cmp(5, 1);
        assert!(parse(&mut Cursor::new(&bad_rank), bad_rank.len()).is_err());
        let zero_dim = build_cmp(1, 0);
        assert!(parse(&mut Cursor::new(&zero_dim), zero_dim.len()).is_err());
    }

    #[test]
    fn compound_bit_layout_distinguishes_shared_byte_offset() {
        let mut f32_dt = Vec::new();
        f32_dt.extend_from_slice(&class_word(1, 1, 0x20).to_le_bytes());
        f32_dt.extend_from_slice(&4u32.to_le_bytes());
        f32_dt.extend_from_slice(&0u16.to_le_bytes());
        f32_dt.extend_from_slice(&32u16.to_le_bytes());
        f32_dt.extend_from_slice(&[23, 8, 0, 23]);
        f32_dt.extend_from_slice(&127u32.to_le_bytes());

        let mut packed_u32 = Vec::new();
        packed_u32.extend_from_slice(&class_word(0, 1, 0).to_le_bytes());
        packed_u32.extend_from_slice(&4u32.to_le_bytes());
        packed_u32.extend_from_slice(&4u16.to_le_bytes());
        packed_u32.extend_from_slice(&12u16.to_le_bytes());

        let mut cmp = Vec::new();
        cmp.extend_from_slice(&class_word(6, 3, 2).to_le_bytes());
        cmp.extend_from_slice(&4u32.to_le_bytes());
        cmp.extend_from_slice(b"f\0");
        cmp.push(0); // offset 0
        cmp.extend_from_slice(&f32_dt);
        cmp.extend_from_slice(b"b\0");
        cmp.push(0); // same byte_offset 0!
        cmp.extend_from_slice(&packed_u32);

        let (msg, tree) = parse_with_bit_layout(&mut Cursor::new(&cmp), cmp.len()).unwrap();
        let tree = tree.expect("compound must keep bit layout for second field");
        let mut bytes = 0x1230u32.to_le_bytes().to_vec();
        apply_bit_layout_tree_to_buffer(&msg.datatype, &tree, &mut bytes, true).unwrap();
        assert_eq!(u32::from_ne_bytes(bytes.try_into().unwrap()), 0x123);
    }

    #[test]
    fn enum_and_array_reject_zero_and_mismatched_sizes() {
        let mut u32_dt = Vec::new();
        u32_dt.extend_from_slice(&class_word(0, 1, 0).to_le_bytes());
        u32_dt.extend_from_slice(&4u32.to_le_bytes());
        u32_dt.extend_from_slice(&0u16.to_le_bytes());
        u32_dt.extend_from_slice(&32u16.to_le_bytes());

        for bad_size in [0u32, 8u32] {
            let mut enm = Vec::new();
            enm.extend_from_slice(&class_word(8, 3, 0).to_le_bytes());
            enm.extend_from_slice(&bad_size.to_le_bytes());
            enm.extend_from_slice(&u32_dt);
            assert!(parse(&mut Cursor::new(&enm), enm.len()).is_err());

            let mut arr = Vec::new();
            arr.extend_from_slice(&class_word(10, 3, 0).to_le_bytes());
            arr.extend_from_slice(&bad_size.to_le_bytes());
            arr.push(1); // rank 1
            arr.extend_from_slice(&3u32.to_le_bytes());
            arr.extend_from_slice(&u32_dt);
            assert!(parse(&mut Cursor::new(&arr), arr.len()).is_err());
        }
    }
}
