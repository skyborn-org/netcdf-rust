//! HDF5 object header message parsing.
//!
//! Each object header contains a sequence of messages identified by a 16-bit
//! type ID. This module dispatches to type-specific parsers and collects the
//! results into `HdfMessage` variants.

pub mod attribute;
pub mod attribute_info;
pub mod btree_k;
pub mod continuation;
pub mod dataspace;
pub mod datatype;
pub mod external_files;
pub mod file_space_info;
pub mod fill_value;
pub mod filter_pipeline;
pub mod group_info;
pub mod layout;
pub mod link;
pub mod link_info;
pub mod modification_time;
pub mod shared;
pub mod shared_table;
pub mod symbol_table_msg;

// Re-exports for convenience.
pub use dataspace::DataspaceMessage;
pub use datatype::Datatype;

use crate::error::{Error, Result};
use crate::io::Cursor;

/// Reject messages whose parsed payload overran `msg_size` and skip trailing padding.
pub(crate) fn finish_message(
    cursor: &mut Cursor<'_>,
    start: u64,
    msg_size: usize,
    name: &str,
) -> Result<()> {
    let consumed = cursor
        .position()
        .checked_sub(start)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::InvalidData(format!("{name} message length overflow")))?;
    if consumed > msg_size {
        return Err(Error::InvalidData(format!(
            "{name} message payload ({consumed} bytes) exceeds declared message size ({msg_size} bytes)"
        )));
    }
    if consumed < msg_size {
        cursor.skip(msg_size - consumed)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Message type IDs (from the HDF5 specification)
// ---------------------------------------------------------------------------

/// NIL message — padding in the header.
pub const MSG_NIL: u16 = 0x0000;
/// Dataspace message.
pub const MSG_DATASPACE: u16 = 0x0001;
/// Link info message (v2 groups).
pub const MSG_LINK_INFO: u16 = 0x0002;
/// Datatype message.
pub const MSG_DATATYPE: u16 = 0x0003;
/// Old fill value message (deprecated).
pub const MSG_FILL_VALUE_OLD: u16 = 0x0004;
/// Fill value message.
pub const MSG_FILL_VALUE: u16 = 0x0005;
/// Link message (v2 groups).
pub const MSG_LINK: u16 = 0x0006;
/// External data files message.
pub const MSG_EXTERNAL_FILES: u16 = 0x0007;
/// Data layout message.
pub const MSG_DATA_LAYOUT: u16 = 0x0008;
/// Bogus message (testing only, should never appear).
pub const MSG_BOGUS: u16 = 0x0009;
/// Group info message (v2 groups).
pub const MSG_GROUP_INFO: u16 = 0x000A;
/// Filter pipeline message.
pub const MSG_FILTER_PIPELINE: u16 = 0x000B;
/// Attribute message.
pub const MSG_ATTRIBUTE: u16 = 0x000C;
/// Object comment message.
pub const MSG_COMMENT: u16 = 0x000D;
/// Old modification time message (deprecated).
pub const MSG_MODIFICATION_TIME_OLD: u16 = 0x000E;
/// Shared message table message.
pub const MSG_SHARED_TABLE: u16 = 0x000F;
/// Object header continuation message.
pub const MSG_CONTINUATION: u16 = 0x0010;
/// Symbol table message (v1 groups).
pub const MSG_SYMBOL_TABLE: u16 = 0x0011;
/// Modification time message.
pub const MSG_MODIFICATION_TIME: u16 = 0x0012;
/// B-tree 'K' values message.
pub const MSG_BTREE_K: u16 = 0x0013;
/// Driver info message.
pub const MSG_DRIVER_INFO: u16 = 0x0014;
/// Attribute info message.
pub const MSG_ATTRIBUTE_INFO: u16 = 0x0015;
/// Object reference count message.
pub const MSG_REFERENCE_COUNT: u16 = 0x0016;
/// File space info message (`H5O_FSINFO_ID`).
pub const MSG_FILE_SPACE_INFO: u16 = 0x0017;
/// Metadata cache image message (`H5O_MDCI_MSG_ID`).
pub const MSG_MDCI: u16 = 0x0018;

// ---------------------------------------------------------------------------
// Unified message enum
// ---------------------------------------------------------------------------

/// A parsed HDF5 header message.
#[derive(Debug, Clone)]
pub enum HdfMessage {
    /// Nil (padding) — no payload.
    Nil,
    /// Dataspace (shape).
    Dataspace(dataspace::DataspaceMessage),
    /// Datatype (element type).
    Datatype(datatype::DatatypeMessage),
    /// Fill value (old or new).
    FillValue(fill_value::FillValueMessage),
    /// Data layout (compact / contiguous / chunked).
    DataLayout(layout::DataLayoutMessage),
    /// Filter pipeline (compression, shuffle, etc.).
    FilterPipeline(filter_pipeline::FilterPipelineMessage),
    /// Attribute (name + type + data).
    Attribute(attribute::AttributeMessage),
    /// Attribute info (dense attribute storage addresses).
    AttributeInfo(attribute_info::AttributeInfoMessage),
    /// Link (v2 group child).
    Link(link::LinkMessage),
    /// Link info (dense link storage addresses).
    LinkInfo(link_info::LinkInfoMessage),
    /// Group info (storage hints for v2 groups).
    GroupInfo(group_info::GroupInfoMessage),
    /// Symbol table (v1 group child navigation).
    SymbolTable(symbol_table_msg::SymbolTableMessage),
    /// Header continuation (pointer to more messages).
    Continuation(continuation::ContinuationMessage),
    /// Modification time.
    ModificationTime(modification_time::ModificationTimeMessage),
    /// B-tree K values.
    BTreeK(btree_k::BTreeKMessage),
    /// External data files.
    ExternalFiles(external_files::ExternalFilesMessage),
    /// Pointer to the file-level SOHM master table.
    SharedTable(shared_table::SharedTableMessage),
    /// Shared message wrapper.
    Shared(shared::SharedMessage),
    /// Object header continuation (marker only — the parser follows the
    /// continuation internally, but records that one was encountered).
    ObjectHeaderContinuation,
    /// Comment (plain text).
    Comment(String),
    /// Object reference count.
    ReferenceCount(u32),
    /// File space allocation info (`MSG_FILE_SPACE_INFO`, `0x0017`).
    FileSpaceInfo(file_space_info::FileSpaceInfoMessage),
    /// Unknown or unimplemented message type — raw bytes preserved.
    Unknown { type_id: u16, data: Vec<u8> },
}

/// Exact encodings recorded while a [`RawCapture`] is active.
#[derive(Debug, Default)]
pub(crate) struct CapturedEncodings {
    /// Payloads of datatype messages, in parse order.
    pub(crate) datatypes: Vec<Vec<u8>>,
    /// Attribute names with the bytes of their datatypes, in parse order.
    pub(crate) attributes: Vec<(String, Vec<u8>)>,
}

thread_local! {
    static CAPTURE: std::cell::RefCell<Option<CapturedEncodings>> =
        const { std::cell::RefCell::new(None) };
}

/// Records the exact datatype encodings parsed on the current thread until
/// [`RawCapture::finish`]. The parsed message types do not keep these bytes;
/// the raw accessors re-parse an object header inside a capture instead.
pub(crate) struct RawCapture {
    previous: Option<CapturedEncodings>,
    active: bool,
}

impl RawCapture {
    pub(crate) fn start() -> Self {
        let previous = CAPTURE.with(|c| c.replace(Some(CapturedEncodings::default())));
        RawCapture {
            previous,
            active: true,
        }
    }

    pub(crate) fn finish(mut self) -> CapturedEncodings {
        self.active = false;
        CAPTURE
            .with(|c| c.replace(self.previous.take()))
            .unwrap_or_default()
    }
}

impl Drop for RawCapture {
    fn drop(&mut self) {
        if self.active {
            CAPTURE.with(|c| c.replace(self.previous.take()));
        }
    }
}

pub(crate) fn record_datatype(raw: &[u8]) {
    CAPTURE.with(|c| {
        if let Some(captured) = c.borrow_mut().as_mut() {
            captured.datatypes.push(raw.to_vec());
        }
    });
}

pub(crate) fn record_attribute_datatype(name: &str, raw: &[u8]) {
    CAPTURE.with(|c| {
        if let Some(captured) = c.borrow_mut().as_mut() {
            captured.attributes.push((name.to_string(), raw.to_vec()));
        }
    });
}

/// The `len` bytes at the cursor's start position `start`, if present.
pub(crate) fn raw_bytes<'a>(cursor: &Cursor<'a>, start: u64, len: usize) -> Option<&'a [u8]> {
    let start = usize::try_from(start).ok()?;
    cursor.data().get(start..start.checked_add(len)?)
}

/// Parse a single header message given its type ID, size, and a cursor
/// positioned at the start of the message payload.
///
/// `offset_size` and `length_size` come from the superblock.
pub fn parse_message(
    type_id: u16,
    msg_size: usize,
    cursor: &mut Cursor<'_>,
    offset_size: u8,
    length_size: u8,
) -> Result<HdfMessage> {
    let (msg, _bit_layout) =
        parse_message_with_bit_layout(type_id, msg_size, cursor, offset_size, length_size)?;
    Ok(msg)
}

/// Parse a single header message, also returning any non-default top-level
/// datatype bit layout carried by a `MSG_DATATYPE` message.
pub(crate) fn parse_message_with_bit_layout(
    type_id: u16,
    msg_size: usize,
    cursor: &mut Cursor<'_>,
    offset_size: u8,
    length_size: u8,
) -> Result<(HdfMessage, Option<datatype::BitLayoutTree>)> {
    // Short-circuit for NIL (padding) messages.
    if type_id == MSG_NIL {
        if msg_size > 0 {
            cursor.skip(msg_size)?;
        }
        return Ok((HdfMessage::Nil, None));
    }

    match type_id {
        MSG_DATASPACE => {
            let msg = dataspace::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::Dataspace(msg), None))
        }
        MSG_DATATYPE => {
            let start = cursor.position();
            let (msg, bit_layout) = datatype::parse_with_bit_layout(cursor, msg_size)?;
            if let Some(raw) = raw_bytes(cursor, start, msg_size) {
                record_datatype(raw);
            }
            Ok((HdfMessage::Datatype(msg), bit_layout))
        }
        MSG_FILL_VALUE_OLD => {
            let msg = fill_value::parse_old(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::FillValue(msg), None))
        }
        MSG_FILL_VALUE => {
            let msg = fill_value::parse_new(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::FillValue(msg), None))
        }
        MSG_DATA_LAYOUT => {
            let msg = layout::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::DataLayout(msg), None))
        }
        MSG_FILTER_PIPELINE => {
            let msg = filter_pipeline::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::FilterPipeline(msg), None))
        }
        MSG_ATTRIBUTE => {
            let msg = attribute::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::Attribute(msg), None))
        }
        MSG_ATTRIBUTE_INFO => {
            let msg = attribute_info::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::AttributeInfo(msg), None))
        }
        MSG_LINK => {
            let msg = link::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::Link(msg), None))
        }
        MSG_LINK_INFO => {
            let msg = link_info::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::LinkInfo(msg), None))
        }
        MSG_GROUP_INFO => {
            let msg = group_info::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::GroupInfo(msg), None))
        }
        MSG_SYMBOL_TABLE => {
            let msg = symbol_table_msg::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::SymbolTable(msg), None))
        }
        MSG_CONTINUATION => {
            let msg = continuation::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::Continuation(msg), None))
        }
        MSG_MODIFICATION_TIME_OLD => {
            let msg = modification_time::parse_old(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::ModificationTime(msg), None))
        }
        MSG_MODIFICATION_TIME => {
            let msg = modification_time::parse_new(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::ModificationTime(msg), None))
        }
        MSG_BTREE_K => {
            let msg = btree_k::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::BTreeK(msg), None))
        }
        MSG_EXTERNAL_FILES => {
            let msg = external_files::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::ExternalFiles(msg), None))
        }
        MSG_SHARED_TABLE => {
            let msg = shared_table::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::SharedTable(msg), None))
        }
        MSG_COMMENT => {
            let comment = cursor.read_fixed_string(msg_size)?;
            Ok((HdfMessage::Comment(comment), None))
        }
        MSG_REFERENCE_COUNT => {
            let start = cursor.position();
            let count = cursor.read_u32_le()?;
            finish_message(cursor, start, msg_size, "reference count")?;
            Ok((HdfMessage::ReferenceCount(count), None))
        }
        MSG_FILE_SPACE_INFO => {
            let msg = file_space_info::parse(cursor, offset_size, length_size, msg_size)?;
            Ok((HdfMessage::FileSpaceInfo(msg), None))
        }
        _ => {
            // Unknown or unimplemented message — preserve raw bytes.
            let data = if msg_size > 0 {
                cursor.read_bytes(msg_size)?.to_vec()
            } else {
                vec![]
            };
            Ok((HdfMessage::Unknown { type_id, data }, None))
        }
    }
}

/// Returns a human-readable name for a message type ID.
pub fn message_type_name(type_id: u16) -> &'static str {
    match type_id {
        MSG_NIL => "NIL",
        MSG_DATASPACE => "Dataspace",
        MSG_LINK_INFO => "LinkInfo",
        MSG_DATATYPE => "Datatype",
        MSG_FILL_VALUE_OLD => "FillValue (old)",
        MSG_FILL_VALUE => "FillValue",
        MSG_LINK => "Link",
        MSG_EXTERNAL_FILES => "ExternalFiles",
        MSG_DATA_LAYOUT => "DataLayout",
        MSG_BOGUS => "Bogus",
        MSG_GROUP_INFO => "GroupInfo",
        MSG_FILTER_PIPELINE => "FilterPipeline",
        MSG_ATTRIBUTE => "Attribute",
        MSG_COMMENT => "Comment",
        MSG_MODIFICATION_TIME_OLD => "ModificationTime (old)",
        MSG_SHARED_TABLE => "SharedTable",
        MSG_CONTINUATION => "Continuation",
        MSG_SYMBOL_TABLE => "SymbolTable",
        MSG_MODIFICATION_TIME => "ModificationTime",
        MSG_BTREE_K => "BTreeK",
        MSG_DRIVER_INFO => "DriverInfo",
        MSG_ATTRIBUTE_INFO => "AttributeInfo",
        MSG_REFERENCE_COUNT => "ReferenceCount",
        MSG_FILE_SPACE_INFO => "FileSpaceInfo",
        MSG_MDCI => "MetadataCacheImage",
        _ => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nil_message() {
        let data = [0u8; 16];
        let mut cursor = Cursor::new(&data);
        let msg = parse_message(MSG_NIL, 16, &mut cursor, 8, 8).unwrap();
        assert!(matches!(msg, HdfMessage::Nil));
        assert_eq!(cursor.position(), 16);
    }

    #[test]
    fn parse_unknown_message() {
        let data = [0xAA, 0xBB, 0xCC, 0xDD];
        let mut cursor = Cursor::new(&data);
        let msg = parse_message(0xFFFF, 4, &mut cursor, 8, 8).unwrap();
        match msg {
            HdfMessage::Unknown { type_id, data } => {
                assert_eq!(type_id, 0xFFFF);
                assert_eq!(data, vec![0xAA, 0xBB, 0xCC, 0xDD]);
            }
            other => panic!("expected Unknown, got {:?}", other),
        }
    }

    #[test]
    fn parse_comment_message() {
        let data = b"hello world\0\0\0\0\0";
        let mut cursor = Cursor::new(data.as_ref());
        let msg = parse_message(MSG_COMMENT, 16, &mut cursor, 8, 8).unwrap();
        match msg {
            HdfMessage::Comment(s) => assert_eq!(s, "hello world"),
            other => panic!("expected Comment, got {:?}", other),
        }
    }

    #[test]
    fn parse_reference_count() {
        let data = 42u32.to_le_bytes();
        let mut cursor = Cursor::new(&data);
        let msg = parse_message(MSG_REFERENCE_COUNT, 4, &mut cursor, 8, 8).unwrap();
        match msg {
            HdfMessage::ReferenceCount(n) => assert_eq!(n, 42),
            other => panic!("expected ReferenceCount, got {:?}", other),
        }
    }

    #[test]
    fn parse_symbol_table_via_dispatch() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        data.extend_from_slice(&0x5678u64.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse_message(MSG_SYMBOL_TABLE, data.len(), &mut cursor, 8, 8).unwrap();
        match msg {
            HdfMessage::SymbolTable(st) => {
                assert_eq!(st.btree_address, 0x1234);
                assert_eq!(st.heap_address, 0x5678);
            }
            other => panic!("expected SymbolTable, got {:?}", other),
        }
    }

    #[test]
    fn parse_continuation_via_dispatch() {
        let mut data = Vec::new();
        data.extend_from_slice(&0xAAAAu64.to_le_bytes());
        data.extend_from_slice(&512u64.to_le_bytes());

        let mut cursor = Cursor::new(&data);
        let msg = parse_message(MSG_CONTINUATION, data.len(), &mut cursor, 8, 8).unwrap();
        match msg {
            HdfMessage::Continuation(c) => {
                assert_eq!(c.offset, 0xAAAA);
                assert_eq!(c.length, 512);
            }
            other => panic!("expected Continuation, got {:?}", other),
        }
    }

    #[test]
    fn message_type_names_cover_known_and_unknown_ids() {
        assert_eq!(message_type_name(MSG_DATASPACE), "Dataspace");
        assert_eq!(message_type_name(MSG_DATATYPE), "Datatype");
        assert_eq!(message_type_name(0x9999), "Unknown");
    }

    #[test]
    fn all_sixteen_message_parsers_reject_consumed_exceeding_msg_size() {
        // 1. link (hard link = 1 + 1 + 1 + 1 + 8 = 12 bytes)
        let mut hard_link = vec![1, 0, 1, b'x'];
        hard_link.extend_from_slice(&0x1000u64.to_le_bytes());
        assert!(link::parse(&mut Cursor::new(&hard_link), 8, 8, hard_link.len() - 1).is_err());

        // 2. dataspace (v2 scalar = 4 bytes)
        let ds = [2u8, 0, 0, 0];
        assert!(dataspace::parse(&mut Cursor::new(&ds), 8, 8, 2).is_err());

        // 3. shared (v2 committed = 2 + 8 = 10 bytes) + live attribute caller
        let mut sh = vec![2u8, 2];
        sh.extend_from_slice(&0x1000u64.to_le_bytes());
        assert!(shared::parse(&mut Cursor::new(&sh), MSG_DATATYPE, 8, 8, 5).is_err());
        let mut attr_overrun = vec![2u8, 0x01]; // v2, shared dt
        attr_overrun.extend_from_slice(&2u16.to_le_bytes()); // name_size = 2
        attr_overrun.extend_from_slice(&4u16.to_le_bytes()); // dt_size = 4 < 10
        attr_overrun.extend_from_slice(&4u16.to_le_bytes()); // ds_size = 4
        attr_overrun.extend_from_slice(b"a\0");
        attr_overrun.extend_from_slice(&sh);
        attr_overrun.extend_from_slice(&ds);
        assert!(
            attribute::parse(&mut Cursor::new(&attr_overrun), 8, 8, attr_overrun.len()).is_err()
        );

        // 4. layout (v3 compact = 4 bytes + 4 bytes data = 8 bytes)
        let mut lay = vec![3u8, 0, 4, 0, 1, 2, 3, 4];
        assert!(layout::parse(&mut Cursor::new(&lay), 8, 8, 6).is_err());
        lay.clear();

        // 5. fill_value::parse_new (v3 undefined = 2 bytes; v3 defined = 2+4+4 = 10 bytes)
        let fv = [3u8, 0x20, 4, 0, 0, 0, 1, 2, 3, 4];
        assert!(fill_value::parse_new(&mut Cursor::new(&fv), 8, 8, 6).is_err());

        // 6. filter_pipeline v1 and v2
        let mut fp1 = vec![1u8, 1, 0, 0, 0, 0, 0, 0];
        fp1.extend_from_slice(&1u16.to_le_bytes());
        fp1.extend_from_slice(&0u16.to_le_bytes());
        fp1.extend_from_slice(&0u16.to_le_bytes());
        fp1.extend_from_slice(&0u16.to_le_bytes());
        assert!(filter_pipeline::parse(&mut Cursor::new(&fp1), 8, 8, fp1.len() - 1).is_err());
        let mut fp2 = vec![2u8, 1];
        fp2.extend_from_slice(&1u16.to_le_bytes());
        fp2.extend_from_slice(&0u16.to_le_bytes());
        fp2.extend_from_slice(&1u16.to_le_bytes());
        fp2.extend_from_slice(&6u32.to_le_bytes());
        assert!(filter_pipeline::parse(&mut Cursor::new(&fp2), 8, 8, fp2.len() - 1).is_err());

        // 7. attribute_info (2 + 16 = 18 bytes)
        let mut ai = vec![0u8, 0];
        ai.extend_from_slice(&[0u8; 16]);
        assert!(attribute_info::parse(&mut Cursor::new(&ai), 8, 8, ai.len() - 1).is_err());

        // 8. link_info (2 + 16 = 18 bytes)
        let mut li = vec![0u8, 0];
        li.extend_from_slice(&[0u8; 16]);
        assert!(link_info::parse(&mut Cursor::new(&li), 8, 8, li.len() - 1).is_err());

        // 9. group_info (2 + 4 = 6 bytes)
        let gi = [0u8, 0x01, 8, 0, 6, 0];
        assert!(group_info::parse(&mut Cursor::new(&gi), 8, 8, gi.len() - 1).is_err());

        // 10. external_files (8 + 8 = 16 bytes)
        let ef = [0u8; 16];
        assert!(external_files::parse(&mut Cursor::new(&ef), 8, 8, ef.len() - 1).is_err());

        // 11. modification_time::parse_new (8 bytes)
        let mt = [1u8, 0, 0, 0, 1, 2, 3, 4];
        assert!(modification_time::parse_new(&mut Cursor::new(&mt), 8, 8, 4).is_err());

        // 12. btree_k (3 bytes)
        let bk = [0u8, 16, 0];
        assert!(btree_k::parse(&mut Cursor::new(&bk), 8, 8, 2).is_err());

        // 13. shared_table (1 + 8 + 1 = 10 bytes)
        let st = [0u8; 10];
        assert!(shared_table::parse(&mut Cursor::new(&st), 8, 8, 9).is_err());

        // 14. continuation (16 bytes)
        let cont = [0u8; 16];
        assert!(continuation::parse(&mut Cursor::new(&cont), 8, 8, 8).is_err());

        // 15. symbol_table_msg (16 bytes)
        let sym = [0u8; 16];
        assert!(symbol_table_msg::parse(&mut Cursor::new(&sym), 8, 8, 8).is_err());

        // 16. MSG_REFERENCE_COUNT (4 bytes)
        let rc = 1u32.to_le_bytes();
        assert!(parse_message(MSG_REFERENCE_COUNT, 2, &mut Cursor::new(&rc), 8, 8).is_err());
    }
}
