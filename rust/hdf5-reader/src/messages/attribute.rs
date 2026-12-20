//! HDF5 Attribute message (type 0x000C).
//!
//! Attributes are small named data items attached to any HDF5 object.
//! Each attribute has a name, datatype, dataspace, and raw data.

use crate::error::{Error, Result};
use crate::io::Cursor;

use super::dataspace::{self, DataspaceMessage, DataspaceType};
use super::datatype::{self, BitLayoutTree, Datatype, DatatypeMessage};
use super::shared::{self, SharedMessage};

/// Parsed attribute message.
#[derive(Debug, Clone)]
pub struct AttributeMessage {
    /// Attribute name.
    pub name: String,
    /// Datatype of the attribute value.
    pub datatype: Datatype,
    /// Dataspace describing the shape of the attribute data.
    pub dataspace: DataspaceMessage,
    /// Raw attribute data (un-decoded bytes).
    pub raw_data: Vec<u8>,
    /// Deferred shared datatype reference (attribute v2/v3 `flags & 0x01`).
    pub(crate) pending_shared_datatype: Option<SharedMessage>,
    /// Deferred shared dataspace reference (attribute v2/v3 `flags & 0x02`).
    pub(crate) pending_shared_dataspace: Option<SharedMessage>,
    /// Non-default datatype bit-layout tree pending deferred resolution.
    pub(crate) pending_bit_layout: Option<BitLayoutTree>,
    /// Expected datatype byte size when datatype is inline and dataspace is shared.
    pub(crate) inline_dtype_size: Option<u32>,
}

impl AttributeMessage {
    /// True when either datatype or dataspace requires object-header/SOHM resolution.
    pub(crate) fn has_pending_shared(&self) -> bool {
        self.pending_shared_datatype.is_some() || self.pending_shared_dataspace.is_some()
    }

    /// Finalize raw-data validation and bit-layout extraction after resolving any
    /// shared datatype and/or dataspace references.
    pub(crate) fn finalize_shared(
        &mut self,
        resolved_dt: Option<(DatatypeMessage, Option<BitLayoutTree>)>,
        resolved_ds: Option<DataspaceMessage>,
    ) -> Result<()> {
        let dtype_size = if let Some((dt_msg, bit_layout)) = resolved_dt {
            self.datatype = dt_msg.datatype;
            self.pending_bit_layout = bit_layout;
            dt_msg.size
        } else {
            self.inline_dtype_size.ok_or_else(|| {
                Error::InvalidData(format!(
                    "attribute '{}' missing resolved datatype size",
                    self.name
                ))
            })?
        };
        if let Some(ds_msg) = resolved_ds {
            self.dataspace = ds_msg;
        }
        let expected_len = attribute_raw_data_size(&self.dataspace, dtype_size)?;
        if self.raw_data.len() < expected_len {
            return Err(Error::InvalidData(format!(
                "shared attribute '{}' raw data truncated: need {expected_len} bytes, have {}",
                self.name,
                self.raw_data.len()
            )));
        }
        self.raw_data.truncate(expected_len);
        if let Some(tree) = self.pending_bit_layout.take() {
            datatype::apply_bit_layout_tree_to_buffer(
                &self.datatype,
                &tree,
                &mut self.raw_data,
                false,
            )?;
        }
        self.pending_shared_datatype = None;
        self.pending_shared_dataspace = None;
        Ok(())
    }
}

/// Parse an attribute message.
///
/// Attribute messages embed inline datatype and dataspace descriptions
/// followed by the raw data bytes.
pub fn parse(
    cursor: &mut Cursor<'_>,
    offset_size: u8,
    length_size: u8,
    msg_size: usize,
) -> Result<AttributeMessage> {
    // The embedded datatype, dataspace and data must lie within the message:
    // parse from the message's own bytes, never from the messages after it.
    let mut message = Cursor::new(cursor.read_bytes(msg_size)?);
    let version = message.read_u8()?;
    match version {
        1 => parse_v1(&mut message, offset_size, length_size),
        2 => parse_v2(&mut message, offset_size, length_size),
        3 => parse_v3(&mut message, offset_size, length_size),
        v => Err(Error::UnsupportedAttributeVersion(v)),
    }
}

fn parse_v1(cursor: &mut Cursor<'_>, offset_size: u8, length_size: u8) -> Result<AttributeMessage> {
    let _reserved = cursor.read_u8()?;
    let name_size = cursor.read_u16_le()? as usize;
    let datatype_size = cursor.read_u16_le()? as usize;
    let dataspace_size = cursor.read_u16_le()? as usize;

    // Name — padded to 8-byte boundary
    let name = cursor.read_fixed_string(name_size)?;
    let name_padded = (name_size + 7) & !7;
    if name_padded > name_size {
        cursor.skip(name_padded - name_size)?;
    }

    // Datatype — padded to 8
    let dt_start = cursor.position();
    let (dt_msg, bit_layout) = datatype::parse_with_bit_layout(cursor, datatype_size)?;
    if let Some(raw) = super::raw_bytes(cursor, dt_start, datatype_size) {
        super::record_attribute_datatype(&name, raw);
    }
    let dt_consumed = datatype_size; // parse() already handles its own size
    let dt_padded = (dt_consumed + 7) & !7;
    if dt_padded > dt_consumed {
        cursor.skip(dt_padded - dt_consumed)?;
    }

    // Dataspace — padded to 8
    let ds_msg = dataspace::parse(cursor, offset_size, length_size, dataspace_size)?;
    let ds_consumed = dataspace_size;
    let ds_padded = (ds_consumed + 7) & !7;
    if ds_padded > ds_consumed {
        cursor.skip(ds_padded - ds_consumed)?;
    }

    let raw_data = read_attribute_raw_data(cursor, &ds_msg, &dt_msg, bit_layout)?;

    Ok(AttributeMessage {
        name,
        datatype: dt_msg.datatype,
        dataspace: ds_msg,
        raw_data,
        pending_shared_datatype: None,
        pending_shared_dataspace: None,
        pending_bit_layout: None,
        inline_dtype_size: None,
    })
}

fn parse_v2(cursor: &mut Cursor<'_>, offset_size: u8, length_size: u8) -> Result<AttributeMessage> {
    let flags = cursor.read_u8()?;
    check_flags(flags, 2)?;
    let name_size = cursor.read_u16_le()? as usize;
    let datatype_size = cursor.read_u16_le()? as usize;
    let dataspace_size = cursor.read_u16_le()? as usize;
    let name = cursor.read_fixed_string(name_size)?;
    parse_v2_v3_body(
        cursor,
        flags,
        name,
        datatype_size,
        dataspace_size,
        offset_size,
        length_size,
    )
}

fn parse_v3(cursor: &mut Cursor<'_>, offset_size: u8, length_size: u8) -> Result<AttributeMessage> {
    let flags = cursor.read_u8()?;
    let name_size = cursor.read_u16_le()? as usize;
    let datatype_size = cursor.read_u16_le()? as usize;
    let dataspace_size = cursor.read_u16_le()? as usize;
    let _name_encoding = cursor.read_u8()?;
    check_flags(flags, 3)?;
    let name = cursor.read_fixed_string(name_size)?;
    parse_v2_v3_body(
        cursor,
        flags,
        name,
        datatype_size,
        dataspace_size,
        offset_size,
        length_size,
    )
}

fn parse_v2_v3_body(
    cursor: &mut Cursor<'_>,
    flags: u8,
    name: String,
    datatype_size: usize,
    dataspace_size: usize,
    offset_size: u8,
    length_size: u8,
) -> Result<AttributeMessage> {
    let shared_dt = (flags & 0x01) != 0;
    let shared_ds = (flags & 0x02) != 0;

    let (dt_msg, bit_layout, pending_shared_datatype) = if shared_dt {
        let sm = shared::parse(
            cursor,
            super::MSG_DATATYPE,
            offset_size,
            length_size,
            datatype_size,
        )?;
        (None, None, Some(sm))
    } else {
        let dt_start = cursor.position();
        let (dt_msg, bit_layout) = datatype::parse_with_bit_layout(cursor, datatype_size)?;
        if let Some(raw) = super::raw_bytes(cursor, dt_start, datatype_size) {
            super::record_attribute_datatype(&name, raw);
        }
        (Some(dt_msg), bit_layout, None)
    };

    let (ds_msg, pending_shared_dataspace) = if shared_ds {
        let sm = shared::parse(
            cursor,
            super::MSG_DATASPACE,
            offset_size,
            length_size,
            dataspace_size,
        )?;
        (None, Some(sm))
    } else {
        (
            Some(dataspace::parse(
                cursor,
                offset_size,
                length_size,
                dataspace_size,
            )?),
            None,
        )
    };

    if let (Some(dt_msg), Some(ds_msg)) = (&dt_msg, &ds_msg) {
        let raw_data = read_attribute_raw_data(cursor, ds_msg, dt_msg, bit_layout)?;
        return Ok(AttributeMessage {
            name,
            datatype: dt_msg.datatype.clone(),
            dataspace: ds_msg.clone(),
            raw_data,
            pending_shared_datatype: None,
            pending_shared_dataspace: None,
            pending_bit_layout: None,
            inline_dtype_size: None,
        });
    }

    let remaining = cursor.remaining() as usize;
    let raw_data = if remaining > 0 {
        cursor.read_bytes(remaining)?.to_vec()
    } else {
        Vec::new()
    };
    let inline_dtype_size = dt_msg.as_ref().map(|m| m.size);
    let placeholder_dt = dt_msg.map(|m| m.datatype).unwrap_or(Datatype::Opaque {
        size: 1,
        tag: "HDF5_SHARED_PENDING".into(),
    });
    let placeholder_ds = ds_msg.unwrap_or(DataspaceMessage {
        rank: 0,
        dims: Vec::new(),
        max_dims: None,
        dataspace_type: DataspaceType::Null,
    });
    Ok(AttributeMessage {
        name,
        datatype: placeholder_dt,
        dataspace: placeholder_ds,
        raw_data,
        pending_shared_datatype,
        pending_shared_dataspace,
        pending_bit_layout: bit_layout,
        inline_dtype_size,
    })
}

fn read_attribute_raw_data(
    cursor: &mut Cursor<'_>,
    ds_msg: &DataspaceMessage,
    dt_msg: &datatype::DatatypeMessage,
    bit_layout: Option<BitLayoutTree>,
) -> Result<Vec<u8>> {
    let data_size = attribute_raw_data_size(ds_msg, dt_msg.size)?;
    let mut raw_data = if data_size > 0 {
        cursor.read_bytes(data_size)?.to_vec()
    } else {
        vec![]
    };
    if let Some(tree) = bit_layout {
        // Preserve the datatype's byte order so Attribute::read_scalar/read_1d
        // does not double-swap big-endian values.
        datatype::apply_bit_layout_tree_to_buffer(&dt_msg.datatype, &tree, &mut raw_data, false)?;
    }
    Ok(raw_data)
}

/// Version 2 and 3 attribute flags: bit 0 marks a shared datatype, bit 1 a
/// shared dataspace; the other bits are reserved.
fn check_flags(flags: u8, version: u8) -> Result<()> {
    if flags & !0x03 != 0 {
        return Err(Error::InvalidData(format!(
            "reserved flags {flags:#04x} in attribute v{version}"
        )));
    }
    Ok(())
}

fn attribute_raw_data_size(ds_msg: &dataspace::DataspaceMessage, dtype_size: u32) -> Result<usize> {
    let elements = usize::try_from(ds_msg.num_elements()?).map_err(|_| {
        Error::InvalidData("attribute element count exceeds platform usize capacity".to_string())
    })?;
    elements.checked_mul(dtype_size as usize).ok_or_else(|| {
        Error::InvalidData("attribute raw data size exceeds platform usize capacity".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ByteOrder;
    use crate::messages::dataspace::DataspaceType;

    /// Build a minimal u32-LE datatype description (8 bytes total: 4 class/ver/flags + 4 size).
    fn u32_le_datatype() -> Vec<u8> {
        let mut buf = Vec::new();
        // class=0, version=1, flags=0 (LE unsigned)
        let class_word: u32 = 0x01 << 4;
        buf.extend_from_slice(&class_word.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes()); // size=4
                                                    // properties: offset=0, precision=32
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&32u16.to_le_bytes());
        buf
    }

    /// Build a scalar dataspace (v2, rank=0, type=scalar).
    fn scalar_dataspace() -> Vec<u8> {
        vec![0x02, 0x00, 0x00, 0x00]
    }

    /// A version 2 or 3 scalar u32 attribute "abc" = 99.
    fn attr(version: u8, flags: u8) -> Vec<u8> {
        let dt = u32_le_datatype();
        let ds = scalar_dataspace();
        let mut data = vec![version, flags];
        data.extend_from_slice(&4u16.to_le_bytes());
        data.extend_from_slice(&(dt.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds.len() as u16).to_le_bytes());
        if version == 3 {
            data.push(0x00); // ASCII name
        }
        data.extend_from_slice(b"abc\0");
        data.extend_from_slice(&dt);
        data.extend_from_slice(&ds);
        data.extend_from_slice(&99u32.to_le_bytes());
        data
    }

    #[test]
    fn reserved_and_shared_attribute_flags_are_refused() {
        for version in [2, 3] {
            let data = attr(version, 0);
            assert_eq!(
                parse(&mut Cursor::new(&data), 8, 8, data.len())
                    .unwrap()
                    .raw_data,
                99u32.to_le_bytes()
            );
            for flags in [0x04, 0x80] {
                let data = attr(version, flags);
                let err = parse(&mut Cursor::new(&data), 8, 8, data.len()).unwrap_err();
                assert!(
                    err.to_string().contains("reserved flags"),
                    "v{version}: {err}"
                );
            }
            // Shared datatype or dataspace (flags 0x01..=0x03) parse cleanly and defer resolution.
            for flags in [0x01, 0x02, 0x03] {
                let mut data = vec![version, flags];
                data.extend_from_slice(&4u16.to_le_bytes());
                let dt_bytes = if (flags & 0x01) != 0 {
                    vec![3, 1, 1, 2, 3, 4, 5, 6, 7, 8]
                } else {
                    u32_le_datatype()
                };
                let ds_bytes = if (flags & 0x02) != 0 {
                    vec![3, 2, 0, 0x10, 0, 0, 0, 0, 0, 0]
                } else {
                    scalar_dataspace()
                };
                data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
                data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
                if version == 3 {
                    data.push(0x00);
                }
                data.extend_from_slice(b"abc\0");
                data.extend_from_slice(&dt_bytes);
                data.extend_from_slice(&ds_bytes);
                data.extend_from_slice(&99u32.to_le_bytes());
                let msg = parse(&mut Cursor::new(&data), 8, 8, data.len()).unwrap();
                assert!(msg.has_pending_shared(), "v{version} flags={flags:#x}");
                assert_eq!(msg.pending_shared_datatype.is_some(), (flags & 0x01) != 0);
                assert_eq!(msg.pending_shared_dataspace.is_some(), (flags & 0x02) != 0);
                assert_eq!(msg.raw_data, 99u32.to_le_bytes());
            }
        }
    }

    #[test]
    fn attribute_is_parsed_within_its_message() {
        let data = attr(3, 0);

        // The value runs two bytes past the declared message size: an error,
        // not two bytes of the next message.
        let mut overrun = data.clone();
        overrun.extend_from_slice(&[0xaa; 8]);
        let mut cursor = Cursor::new(&overrun);
        assert!(parse(&mut cursor, 8, 8, data.len() - 2).is_err());

        // Trailing padding inside the message is skipped.
        let mut padded = data.clone();
        padded.extend_from_slice(&[0; 4]);
        padded.extend_from_slice(&[0xaa; 4]);
        let mut cursor = Cursor::new(&padded);
        let msg = parse(&mut cursor, 8, 8, data.len() + 4).unwrap();
        assert_eq!(msg.raw_data, 99u32.to_le_bytes());
        assert_eq!(cursor.position() as usize, data.len() + 4);
    }

    #[test]
    fn datatype_larger_than_its_message_is_refused() {
        let dt = u32_le_datatype();
        assert!(datatype::parse(&mut Cursor::new(&dt), dt.len()).is_ok());
        let err = datatype::parse(&mut Cursor::new(&dt), dt.len() - 4).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "{err}");
    }

    #[test]
    fn parse_v1_scalar_u32_attr() {
        let dt = u32_le_datatype();
        let ds = scalar_dataspace();

        let mut data = vec![
            0x01, // version 1
            0x00, // reserved
        ];
        // name size = 5 ("temp\0")
        data.extend_from_slice(&5u16.to_le_bytes());
        // datatype size
        data.extend_from_slice(&(dt.len() as u16).to_le_bytes());
        // dataspace size
        data.extend_from_slice(&(ds.len() as u16).to_le_bytes());

        // Name "temp\0" padded to 8 bytes
        data.extend_from_slice(b"temp\0\0\0\0");

        // Datatype (12 bytes), padded to 16
        data.extend_from_slice(&dt);
        data.extend_from_slice(&[0u8; 4]); // padding to 16

        // Dataspace (4 bytes), padded to 8
        data.extend_from_slice(&ds);
        data.extend_from_slice(&[0u8; 4]); // padding to 8

        // Raw data: 1 scalar element * 4 bytes
        data.extend_from_slice(&42u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.name, "temp");
        assert_eq!(msg.dataspace.dataspace_type, DataspaceType::Scalar);
        assert_eq!(msg.raw_data, 42u32.to_le_bytes());
        match &msg.datatype {
            Datatype::FixedPoint {
                size: 4,
                signed: false,
                byte_order: ByteOrder::LittleEndian,
            } => {}
            other => panic!("unexpected datatype: {:?}", other),
        }
    }

    fn v3_attr(flags: u8) -> Vec<u8> {
        let dt = u32_le_datatype();
        let ds = scalar_dataspace();
        let mut data = vec![0x03, flags];
        data.extend_from_slice(&4u16.to_le_bytes());
        data.extend_from_slice(&(dt.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds.len() as u16).to_le_bytes());
        data.push(0x00);
        data.extend_from_slice(b"abc\0");
        data.extend_from_slice(&dt);
        data.extend_from_slice(&ds);
        data.extend_from_slice(&99u32.to_le_bytes());
        data
    }

    #[test]
    fn shared_v3_attribute_encodings_defer_resolution_cleanly() {
        for flags in [1, 2, 3] {
            let mut data = vec![0x03, flags];
            data.extend_from_slice(&4u16.to_le_bytes());
            let dt_bytes = if (flags & 0x01) != 0 {
                vec![3, 2, 0x40, 0x10, 0, 0, 0, 0, 0, 0]
            } else {
                u32_le_datatype()
            };
            let ds_bytes = if (flags & 0x02) != 0 {
                vec![3, 1, 8, 7, 6, 5, 4, 3, 2, 1]
            } else {
                scalar_dataspace()
            };
            data.extend_from_slice(&(dt_bytes.len() as u16).to_le_bytes());
            data.extend_from_slice(&(ds_bytes.len() as u16).to_le_bytes());
            data.push(0x00);
            data.extend_from_slice(b"abc\0");
            data.extend_from_slice(&dt_bytes);
            data.extend_from_slice(&ds_bytes);
            data.extend_from_slice(&99u32.to_le_bytes());
            let msg = parse(&mut Cursor::new(&data), 8, 8, data.len()).unwrap();
            assert!(msg.has_pending_shared());
        }
    }

    #[test]
    fn attribute_datatype_bytes_are_recorded_only_while_capturing() {
        let data = v3_attr(0);
        parse(&mut Cursor::new(&data), 8, 8, data.len()).unwrap();

        let outer = crate::messages::RawCapture::start();
        let inner = crate::messages::RawCapture::start();
        parse(&mut Cursor::new(&data), 8, 8, data.len()).unwrap();
        let captured = inner.finish();
        assert_eq!(
            captured.attributes,
            vec![("abc".to_string(), u32_le_datatype())]
        );
        // The outer capture is active again and saw nothing of the inner one.
        parse(&mut Cursor::new(&data), 8, 8, data.len()).unwrap();
        assert_eq!(outer.finish().attributes.len(), 1);

        // A capture dropped without finishing leaves none active.
        drop(crate::messages::RawCapture::start());
        let after = crate::messages::RawCapture::start();
        assert!(after.finish().attributes.is_empty());
    }

    #[test]
    fn parse_v3_scalar_attr() {
        let dt = u32_le_datatype();
        let ds = scalar_dataspace();

        let mut data = vec![
            0x03, // version 3
            0x00, // flags
        ];
        // name size = 4 ("abc\0")
        data.extend_from_slice(&4u16.to_le_bytes());
        data.extend_from_slice(&(dt.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds.len() as u16).to_le_bytes());
        data.push(0x00); // ASCII name encoding

        // Name (not padded in v3)
        data.extend_from_slice(b"abc\0");

        // Datatype
        data.extend_from_slice(&dt);

        // Dataspace
        data.extend_from_slice(&ds);

        // Raw data
        data.extend_from_slice(&99u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.name, "abc");
        assert_eq!(msg.dataspace.dataspace_type, DataspaceType::Scalar);
        assert_eq!(msg.raw_data, 99u32.to_le_bytes());
    }

    #[test]
    fn parse_v3_utf8_name_attr() {
        let dt = u32_le_datatype();
        let ds = scalar_dataspace();

        let mut data = vec![
            0x03, // version 3
            0x00, // flags
        ];
        data.extend_from_slice(&2u16.to_le_bytes()); // "x\0"
        data.extend_from_slice(&(dt.len() as u16).to_le_bytes());
        data.extend_from_slice(&(ds.len() as u16).to_le_bytes());
        data.push(0x01); // UTF-8 name encoding
        data.extend_from_slice(b"x\0");
        data.extend_from_slice(&dt);
        data.extend_from_slice(&ds);
        data.extend_from_slice(&7u32.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse(&mut cursor, 8, 8, data.len()).unwrap();
        assert_eq!(msg.name, "x");
        assert_eq!(msg.dataspace.dataspace_type, DataspaceType::Scalar);
        assert_eq!(msg.raw_data, 7u32.to_le_bytes());
    }
}
