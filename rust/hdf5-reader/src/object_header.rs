//! HDF5 Object Header parser (v1 and v2).
//!
//! Object headers contain a collection of header messages that describe an
//! HDF5 object (group, dataset, committed datatype, etc.).  Two on-disk
//! formats exist:
//!
//! * **Version 1** (HDF5 < 1.8) — 16-byte fixed prefix, messages each have an
//!   8-byte envelope (type u16 + size u16 + flags u8 + reserved 3).
//! * **Version 2** (HDF5 >= 1.8) — begins with the `OHDR` signature, variable-
//!   length prefix, messages have a 4-or-6-byte envelope, and every chunk is
//!   checksummed with Jenkins lookup3.
//!
//! Continuation messages (type `0x0010`) cause the parser to follow an offset
//! to an additional chunk of messages (an `OCHK` block in v2, or a raw message
//! run in v1).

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

use std::collections::VecDeque;

use crate::checksum::jenkins_lookup3;
use crate::error::{Error, Result};
use crate::io::{u64_to_usize, usize_to_u64, Cursor};
use crate::messages::datatype::BitLayoutTree;
use crate::messages::shared::SharedMessage;
use crate::messages::{parse_message_with_bit_layout, HdfMessage};
use crate::storage::Storage;

/// Magic signature for v2 object headers.
const OHDR_SIGNATURE: [u8; 4] = *b"OHDR";

/// Magic signature for v2 continuation chunks.
const OCHK_SIGNATURE: [u8; 4] = *b"OCHK";

enum PeekSlice<'a> {
    Borrowed(&'a [u8]),
    Owned(crate::storage::StorageBuffer),
}

impl PeekSlice<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Owned(buf) => buf.as_ref(),
        }
    }
}

/// Upper bound on continuation chunks per object header; a malformed file
/// cannot make the parser loop unboundedly.
const MAX_HEADER_CONTINUATIONS: usize = 1024;

/// Default initial bounded peek window for reading an object header's prefix
/// and first chunk in a single storage read. Typical NetCDF-4/HDF5 headers fit
/// well within 4 KiB; larger chunk-0 headers fall back to an exact read.
pub const DEFAULT_OBJECT_HEADER_PEEK_BYTES: usize = 4096;

/// Maximum possible fixed + variable prefix length of a v2 object header:
/// 4 (sig) + 1 (version) + 1 (flags) + 16 (timestamps) + 4 (phase) + 8 (chunk0 size).
const MAX_V2_PREFIX_BYTES: usize = 34;

/// Guard a continuation-chunk visit: reject revisits (cycles) and enforce the
/// per-header chunk budget.
fn enter_continuation(visited: &mut std::collections::HashSet<u64>, offset: u64) -> Result<()> {
    if !visited.insert(offset) {
        return Err(Error::InvalidData(format!(
            "object header continuation cycle at offset {offset:#x}"
        )));
    }
    if visited.len() > MAX_HEADER_CONTINUATIONS {
        return Err(Error::InvalidData(format!(
            "object header exceeds {MAX_HEADER_CONTINUATIONS} continuation chunks"
        )));
    }
    Ok(())
}

/// Bytes of one object header still allowed to be read, across its chunks.
struct HeaderBudget {
    limit: usize,
    used: usize,
}

impl HeaderBudget {
    fn new(limit: usize) -> Self {
        Self { limit, used: 0 }
    }

    /// Account for a header chunk of `len` bytes before it is read.
    fn take(&mut self, len: usize) -> Result<()> {
        match self.used.checked_add(len) {
            Some(used) if used <= self.limit => {
                self.used = used;
                Ok(())
            }
            _ => Err(Error::ResourceLimit(format!(
                "object header exceeds the {} byte header limit",
                self.limit
            ))),
        }
    }
}

/// Header continuation message type id.
const MSG_TYPE_CONTINUATION: u16 = 0x0010;

/// Nil (padding) message type id.
const MSG_TYPE_NIL: u16 = 0x0000;

fn checked_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::InvalidData(format!(
            "{context} value {value} exceeds platform usize capacity"
        ))
    })
}

/// Borrow `data[start..end]`, failing instead of panicking when out of range.
fn checked_slice(data: &[u8], start: usize, end: usize) -> Result<&[u8]> {
    data.get(start..end).ok_or_else(|| Error::UnexpectedEof {
        offset: usize_to_u64(start),
        needed: usize_to_u64(end.saturating_sub(start)),
        available: usize_to_u64(data.len().saturating_sub(start)),
    })
}

/// Read the little-endian `u32` stored at `data[pos..pos + 4]`.
fn read_u32_le_at(data: &[u8], pos: usize) -> Result<u32> {
    let end = checked_add_usize(pos, 4, "object header checksum position")?;
    let bytes: [u8; 4] = checked_slice(data, pos, end)?
        .try_into()
        .map_err(|_| Error::InvalidData("object header checksum field is truncated".into()))?;
    Ok(u32::from_le_bytes(bytes))
}

fn checked_add_usize(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds platform usize capacity")))
}

/// Parsed object header with all its messages.
#[derive(Debug, Clone)]
pub struct ObjectHeader {
    /// Object header format version (1 or 2).
    pub version: u8,
    /// All parsed header messages, collected from every chunk.
    pub messages: Vec<HdfMessage>,
    /// Object reference count.
    pub reference_count: u32,
    /// Modification time in seconds since the UNIX epoch (v2 only, when the
    /// "times stored" flag is set).
    pub modification_time: Option<u32>,
    /// Non-default top-level bit layout for the object's datatype message, if any.
    pub(crate) datatype_bit_layout: Option<BitLayoutTree>,
}

impl ObjectHeader {
    /// Conservative estimate of heap bytes retained by this parsed header.
    pub fn approx_heap_bytes(&self) -> usize {
        use crate::messages::HdfMessage;

        let mut total = std::mem::size_of::<Self>().saturating_add(
            self.messages
                .capacity()
                .saturating_mul(std::mem::size_of::<HdfMessage>()),
        );
        for msg in &self.messages {
            let extra = match msg {
                HdfMessage::Attribute(attr) => attr
                    .name
                    .capacity()
                    .saturating_add(attr.raw_data.capacity())
                    .saturating_add(attr.dataspace.dims.capacity().saturating_mul(8)),
                HdfMessage::FillValue(fv) => fv.value.as_ref().map_or(0, Vec::capacity),
                HdfMessage::Link(link) => link.name.capacity().saturating_add(64),
                HdfMessage::Comment(s) => s.capacity(),
                HdfMessage::Unknown { data, .. } => data.capacity(),
                HdfMessage::FilterPipeline(fp) => fp
                    .filters
                    .capacity()
                    .saturating_mul(std::mem::size_of::<
                        crate::messages::filter_pipeline::FilterDescription,
                    >())
                    .saturating_add(fp.filters.iter().fold(0usize, |acc, f| {
                        acc.saturating_add(f.name.as_ref().map_or(0, String::capacity))
                            .saturating_add(f.client_data.capacity().saturating_mul(4))
                    })),
                HdfMessage::Dataspace(ds) => ds.dims.capacity().saturating_mul(8).saturating_add(
                    ds.max_dims
                        .as_ref()
                        .map_or(0, |m| m.capacity().saturating_mul(8)),
                ),
                HdfMessage::ExternalFiles(ef) => {
                    ef.slots.capacity().saturating_mul(std::mem::size_of::<
                        crate::messages::external_files::ExternalFileSlot,
                    >())
                }
                _ => 0,
            };
            total = total.saturating_add(extra);
        }
        total
    }

    /// Parse an object header at the given absolute file address.
    ///
    /// `data` is the entire file mapped into memory, `address` is the byte
    /// offset where the object header starts, and `offset_size` / `length_size`
    /// come from the superblock.
    pub fn parse_at(data: &[u8], address: u64, offset_size: u8, length_size: u8) -> Result<Self> {
        let mut cursor = Cursor::new(data);
        cursor.set_position(address);

        // Peek at the first four bytes to decide v1 vs v2.
        let sig = cursor.peek_bytes(4)?;
        if sig == OHDR_SIGNATURE {
            Self::parse_v2(&cursor, address, offset_size, length_size)
        } else {
            Self::parse_v1(&cursor, address, offset_size, length_size)
        }
    }

    /// Parse an object header from random-access storage.
    pub fn parse_at_storage(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Self> {
        Self::parse_at_storage_with_limit(storage, address, offset_size, length_size, usize::MAX)
    }

    /// [`ObjectHeader::parse_at_storage`], refusing with
    /// [`Error::ResourceLimit`] a header whose chunks, first and continuation,
    /// total more than `max_bytes`. Each chunk is checked before it is read.
    pub fn parse_at_storage_with_limit(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
        max_bytes: usize,
    ) -> Result<Self> {
        let mut budget = HeaderBudget::new(max_bytes);
        let remaining = storage.len().saturating_sub(address);
        let peek = if !storage.supports_speculative_peek() || remaining < 4 {
            storage.read_range(address, 4)?
        } else {
            let max_peek = DEFAULT_OBJECT_HEADER_PEEK_BYTES.min(max_bytes.max(MAX_V2_PREFIX_BYTES));
            let peek_len =
                usize::try_from(remaining.min(usize_to_u64(max_peek))).unwrap_or(max_peek);
            storage.read_range(address, peek_len)?
        };
        if peek.len() < 4 {
            return Err(Error::UnexpectedEof {
                offset: address,
                needed: 4,
                available: usize_to_u64(peek.len()),
            });
        }

        if peek.as_ref().get(..4) == Some(&OHDR_SIGNATURE[..]) {
            Self::parse_v2_storage(
                storage,
                address,
                offset_size,
                length_size,
                &mut budget,
                peek.as_ref(),
            )
        } else {
            Self::parse_v1_storage(
                storage,
                address,
                offset_size,
                length_size,
                &mut budget,
                peek.as_ref(),
            )
        }
    }

    /// Resolve shared messages by following references to other object headers.
    ///
    /// For `SharedInOhdr`, the referenced object header is parsed and the
    /// matching message type is extracted. `SharedInSohm` requires the
    /// storage-backed resolver because the SOHM table lives in file metadata.
    pub fn resolve_shared_messages(
        &mut self,
        data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<()> {
        let mut resolve_one =
            |shared: SharedMessage| -> Result<(HdfMessage, Option<BitLayoutTree>)> {
                match shared {
                SharedMessage::SharedInOhdr {
                    message_type,
                    address,
                } => {
                    let target_header = Self::parse_at(data, address, offset_size, length_size)?;
                    let target_bit_layout = if message_type == crate::messages::MSG_DATATYPE {
                        target_header.datatype_bit_layout.clone()
                    } else {
                        None
                    };
                    let Some(target_msg) = select_shared_message(target_header, message_type) else {
                        return Err(Error::InvalidData(format!(
                            "shared object header at {address:#x} contains no message of type {message_type:#x}"
                        )));
                    };
                    Ok((target_msg, target_bit_layout))
                }
                SharedMessage::SharedInSohm { .. } => Err(Error::Other(
                    "SOHM table lookup not yet supported — file uses shared object header messages"
                        .to_string(),
                )),
            }
            };
        self.resolve_shared_messages_with(&mut resolve_one)
    }

    /// Resolve shared messages using random-access storage and a SOHM resolver.
    pub(crate) fn resolve_shared_messages_storage_with_sohm<F>(
        &mut self,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        max_header_bytes: usize,
        mut resolve_sohm: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8], u16) -> Result<Option<(HdfMessage, Option<BitLayoutTree>)>>,
    {
        let mut resolve_one = |shared: SharedMessage| {
            Self::resolve_one_shared_storage(
                shared,
                storage,
                offset_size,
                length_size,
                max_header_bytes,
                &mut resolve_sohm,
            )
        };
        self.resolve_shared_messages_with(&mut resolve_one)
    }

    fn resolve_shared_messages_with<F>(&mut self, resolve_one: &mut F) -> Result<()>
    where
        F: FnMut(SharedMessage) -> Result<(HdfMessage, Option<BitLayoutTree>)>,
    {
        let old_messages = std::mem::take(&mut self.messages);
        let mut resolved = Vec::with_capacity(old_messages.len());
        for msg in old_messages {
            match msg {
                HdfMessage::Shared(shared) => {
                    let message_type = match &shared {
                        SharedMessage::SharedInOhdr { message_type, .. }
                        | SharedMessage::SharedInSohm { message_type, .. } => *message_type,
                    };
                    let (target_msg, target_bit_layout) = match resolve_one(shared) {
                        Ok(res) => res,
                        Err(err) => {
                            self.messages = resolved;
                            return Err(err);
                        }
                    };
                    if message_type == crate::messages::MSG_DATATYPE {
                        self.datatype_bit_layout = target_bit_layout;
                    }
                    resolved.push(target_msg);
                }
                HdfMessage::Attribute(mut attr) if attr.has_pending_shared() => {
                    if let Err(err) = Self::resolve_attribute_shared(&mut attr, &mut *resolve_one) {
                        self.messages = resolved;
                        return Err(err);
                    }
                    resolved.push(HdfMessage::Attribute(attr));
                }
                other => resolved.push(other),
            }
        }
        self.messages = resolved;
        Ok(())
    }

    /// Resolve pending shared datatype and/or dataspace references on an attribute message.
    pub(crate) fn resolve_attribute_shared<F>(
        attr: &mut crate::messages::attribute::AttributeMessage,
        resolve_one: &mut F,
    ) -> Result<()>
    where
        F: FnMut(SharedMessage) -> Result<(HdfMessage, Option<BitLayoutTree>)>,
    {
        let resolved_dt = if let Some(sm) = attr.pending_shared_datatype.take() {
            match resolve_one(sm)? {
                (HdfMessage::Datatype(dt_msg), bl) => Some((dt_msg, bl)),
                (other, _) => {
                    return Err(Error::InvalidData(format!(
                        "shared attribute '{}' datatype resolved to unexpected message {other:?}",
                        attr.name
                    )));
                }
            }
        } else {
            None
        };
        let resolved_ds = if let Some(sm) = attr.pending_shared_dataspace.take() {
            match resolve_one(sm)? {
                (HdfMessage::Dataspace(ds_msg), _) => Some(ds_msg),
                (other, _) => {
                    return Err(Error::InvalidData(format!(
                        "shared attribute '{}' dataspace resolved to unexpected message {other:?}",
                        attr.name
                    )));
                }
            }
        } else {
            None
        };
        attr.finalize_shared(resolved_dt, resolved_ds)
    }

    pub(crate) fn resolve_one_shared_storage<F>(
        shared: SharedMessage,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        max_header_bytes: usize,
        resolve_sohm: &mut F,
    ) -> Result<(HdfMessage, Option<BitLayoutTree>)>
    where
        F: FnMut(&[u8], u16) -> Result<Option<(HdfMessage, Option<BitLayoutTree>)>>,
    {
        match shared {
            SharedMessage::SharedInOhdr {
                message_type,
                address,
            } => {
                let target_header = Self::parse_at_storage_with_limit(
                    storage,
                    address,
                    offset_size,
                    length_size,
                    max_header_bytes,
                )?;
                let target_bit_layout = if message_type == crate::messages::MSG_DATATYPE {
                    target_header.datatype_bit_layout.clone()
                } else {
                    None
                };
                let Some(target_msg) = select_shared_message(target_header, message_type) else {
                    return Err(Error::InvalidData(format!(
                        "shared object header at {address:#x} contains no message of type {message_type:#x}"
                    )));
                };
                Ok((target_msg, target_bit_layout))
            }
            SharedMessage::SharedInSohm {
                message_type,
                heap_id,
            } => resolve_sohm(&heap_id, message_type)?.ok_or_else(|| {
                Error::Other(format!(
                    "SOHM entry for message type {message_type:#x} not found"
                ))
            }),
        }
    }

    // ------------------------------------------------------------------
    // Version 1
    // ------------------------------------------------------------------

    /// Parse a version-1 object header.
    ///
    /// Layout (16 bytes total):
    /// ```text
    ///   version          u8    (must be 1)
    ///   reserved         u8
    ///   num_messages     u16
    ///   ref_count        u32
    ///   header_data_size u32   (byte count of the message run)
    ///   reserved         u32   (alignment padding)
    /// ```
    fn parse_v1(base: &Cursor<'_>, address: u64, offset_size: u8, length_size: u8) -> Result<Self> {
        let mut cursor = base.at_offset(address)?;

        let version = cursor.read_u8()?;
        if version != 1 {
            return Err(Error::UnsupportedObjectHeaderVersion(version));
        }

        let _reserved = cursor.read_u8()?;
        let num_messages = cursor.read_u16_le()?;
        let reference_count = cursor.read_u32_le()?;
        let header_data_size = u64::from(cursor.read_u32_le()?);
        let _reserved2 = cursor.read_u32_le()?; // alignment padding

        // Messages start right after the 16-byte prefix.
        let messages_start = cursor.position();
        let messages_end = messages_start.saturating_add(header_data_size);

        let mut messages: Vec<HdfMessage> = Vec::with_capacity(usize::from(num_messages));
        let mut continuations: VecDeque<(u64, u64)> = VecDeque::new();
        let mut datatype_bit_layout: Option<BitLayoutTree> = None;

        Self::read_v1_messages(
            base,
            messages_start,
            messages_end,
            offset_size,
            length_size,
            &mut messages,
            &mut continuations,
            &mut datatype_bit_layout,
        )?;

        // Follow continuation messages in discovery (FIFO) order.
        let mut visited = std::collections::HashSet::new();
        while let Some((cont_offset, cont_length)) = continuations.pop_front() {
            enter_continuation(&mut visited, cont_offset)?;
            let cont_end = cont_offset.checked_add(cont_length).ok_or_else(|| {
                Error::InvalidData("v1 object header continuation end overflows u64".to_string())
            })?;
            Self::read_v1_messages(
                base,
                cont_offset,
                cont_end,
                offset_size,
                length_size,
                &mut messages,
                &mut continuations,
                &mut datatype_bit_layout,
            )?;
        }

        Ok(ObjectHeader {
            version: 1,
            messages,
            reference_count,
            modification_time: None,
            datatype_bit_layout,
        })
    }

    fn peek_or_read_prefix<'a>(
        storage: &dyn Storage,
        address: u64,
        len: usize,
        peek: &'a [u8],
    ) -> Result<PeekSlice<'a>> {
        if let Some(prefix) = peek.get(..len) {
            return Ok(PeekSlice::Borrowed(prefix));
        }
        Ok(PeekSlice::Owned(storage.read_range(address, len)?))
    }

    fn parse_v1_storage(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
        budget: &mut HeaderBudget,
        peek: &[u8],
    ) -> Result<Self> {
        let header_slice = Self::peek_or_read_prefix(storage, address, 16, peek)?;
        let mut cursor = Cursor::new(header_slice.as_slice());

        let version = cursor.read_u8()?;
        if version != 1 {
            return Err(Error::UnsupportedObjectHeaderVersion(version));
        }

        let _reserved = cursor.read_u8()?;
        let num_messages = cursor.read_u16_le()?;
        let reference_count = cursor.read_u32_le()?;
        let header_data_size = u64::from(cursor.read_u32_le()?);
        let _reserved2 = cursor.read_u32_le()?;

        let header_data_size = checked_usize(header_data_size, "v1 object header data size")?;
        let first_chunk_len =
            checked_add_usize(16, header_data_size, "v1 object header chunk length")?;
        budget.take(first_chunk_len)?;
        let first_chunk_slice = Self::peek_or_read_prefix(storage, address, first_chunk_len, peek)?;
        let mut messages = Vec::with_capacity(usize::from(num_messages));
        let mut continuations = VecDeque::new();
        let mut datatype_bit_layout: Option<BitLayoutTree> = None;
        Self::read_v1_messages_from_slice(
            checked_slice(first_chunk_slice.as_slice(), 16, first_chunk_len)?,
            offset_size,
            length_size,
            &mut messages,
            &mut continuations,
            &mut datatype_bit_layout,
        )?;

        let mut visited = std::collections::HashSet::new();
        while let Some((cont_offset, cont_length)) = continuations.pop_front() {
            enter_continuation(&mut visited, cont_offset)?;
            let cont_length = checked_usize(cont_length, "v1 object header continuation length")?;
            budget.take(cont_length)?;
            let chunk = storage.read_range(cont_offset, cont_length)?;
            Self::read_v1_messages_from_slice(
                chunk.as_ref(),
                offset_size,
                length_size,
                &mut messages,
                &mut continuations,
                &mut datatype_bit_layout,
            )?;
        }

        Ok(ObjectHeader {
            version: 1,
            messages,
            reference_count,
            modification_time: None,
            datatype_bit_layout,
        })
    }

    /// Read v1 header messages from `start..end`, appending to `messages`.
    /// Any continuation messages encountered are queued onto `continuations`
    /// in discovery order for the caller to follow.
    #[expect(
        clippy::too_many_arguments,
        reason = "tracks message output, FIFO continuation queue, and top-level bit layout"
    )]
    fn read_v1_messages(
        base: &Cursor<'_>,
        start: u64,
        end: u64,
        offset_size: u8,
        length_size: u8,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let mut cursor = base.at_offset(start)?;

        while cursor.position().saturating_add(8) <= end {
            let msg_type = cursor.read_u16_le()?;
            let msg_data_size = usize::from(cursor.read_u16_le()?);
            let msg_flags = cursor.read_u8()?;
            let _reserved = cursor.read_bytes(3)?; // 3 reserved bytes

            // Bounds-check the message data within this chunk.
            if cursor
                .position()
                .saturating_add(usize_to_u64(msg_data_size))
                > end
            {
                return Err(Error::InvalidData(format!(
                    "v1 message data ({} bytes) extends past header chunk end",
                    msg_data_size
                )));
            }

            if msg_type == MSG_TYPE_NIL {
                // Nil / padding — skip the data bytes.
                cursor.skip(msg_data_size)?;
                messages.push(HdfMessage::Nil);
                continue;
            }

            let msg_data = cursor.read_bytes(msg_data_size)?;
            let is_shared = (msg_flags & 0x02) != 0;

            if is_shared {
                // Shared message — the stored bytes are a shared-message
                // reference, not the message payload itself.
                let shared_msg = crate::messages::shared::parse(
                    &mut Cursor::new(msg_data),
                    msg_type,
                    offset_size,
                    length_size,
                    msg_data_size,
                )?;
                messages.push(HdfMessage::Shared(shared_msg));
            } else if msg_type == MSG_TYPE_CONTINUATION {
                // Parse the continuation message to get offset + length, then
                // enqueue it for later processing.
                let cont = crate::messages::continuation::parse(
                    &mut Cursor::new(msg_data),
                    offset_size,
                    length_size,
                    msg_data_size,
                )?;
                continuations.push_back((cont.offset, cont.length));
                messages.push(HdfMessage::ObjectHeaderContinuation);
            } else {
                let (parsed, bit_layout) = parse_message_with_bit_layout(
                    msg_type,
                    msg_data.len(),
                    &mut Cursor::new(msg_data),
                    offset_size,
                    length_size,
                )?;
                if bit_layout.is_some() {
                    *datatype_bit_layout = bit_layout;
                }
                messages.push(parsed);
            }
        }

        Ok(())
    }

    // ------------------------------------------------------------------
    // Version 2
    // ------------------------------------------------------------------

    /// Parse a version-2 object header.
    ///
    /// Layout:
    /// ```text
    ///   signature  4 bytes  ("OHDR")
    ///   version    u8       (must be 2)
    ///   flags      u8
    ///   [optional timestamps — 4 x u32 if bit 5 of flags]
    ///   [optional attr phase change — 2 x u16 if bit 4 of flags]
    ///   chunk0_size  1/2/4/8 bytes (encoded size depends on bits 0-1 of flags)
    ///   <messages for chunk 0>
    ///   checksum   u32      (Jenkins lookup3 from "OHDR" through last byte before checksum)
    /// ```
    fn parse_v2(base: &Cursor<'_>, address: u64, offset_size: u8, length_size: u8) -> Result<Self> {
        let mut cursor = base.at_offset(address)?;

        // ---- Fixed prefix ----
        let sig = cursor.read_bytes(4)?;
        if sig != OHDR_SIGNATURE {
            return Err(Error::InvalidObjectHeaderSignature);
        }
        let version = cursor.read_u8()?;
        if version != 2 {
            return Err(Error::UnsupportedObjectHeaderVersion(version));
        }
        let flags = cursor.read_u8()?;

        // Bit 5 — timestamps stored.
        let modification_time = if (flags & 0x20) != 0 {
            let _access_time = cursor.read_u32_le()?;
            let mod_time = cursor.read_u32_le()?;
            let _change_time = cursor.read_u32_le()?;
            let _birth_time = cursor.read_u32_le()?;
            Some(mod_time)
        } else {
            None
        };

        // Bit 4 — non-default attribute storage phase change values.
        if (flags & 0x10) != 0 {
            let _max_compact = cursor.read_u16_le()?;
            let _min_dense = cursor.read_u16_le()?;
        }

        // Chunk#0 size — width depends on bits 0-1 of flags.
        let size_field_width = 1usize << (flags & 0x03);
        let chunk0_data_size = cursor.read_uvar(size_field_width)?;

        // Bit 2 — attribute creation order tracked (affects per-message envelope).
        let creation_order_tracked = (flags & 0x04) != 0;

        // Messages for chunk 0 run from the current position for
        // `chunk0_data_size` bytes.  The last 4 bytes of that range are the
        // checksum.
        let messages_start = cursor.position();
        let chunk0_end = messages_start
            .checked_add(chunk0_data_size)
            .ok_or_else(|| Error::InvalidData("object header chunk size overflows".into()))?;

        // The checksum covers everything from "OHDR" through the last byte
        // before the checksum field.
        let checksum_start = u64_to_usize(address)?;
        let checksum_end = u64_to_usize(chunk0_end)?; // the checksum itself sits at chunk0_end
        let stored_checksum = {
            let mut ck = base.at_offset(chunk0_end)?;
            ck.read_u32_le()?
        };
        let checksummed = base
            .data()
            .get(checksum_start..checksum_end)
            .ok_or(Error::OffsetOutOfBounds(address))?;
        let computed = jenkins_lookup3(checksummed);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        let mut messages: Vec<HdfMessage> = Vec::new();
        let mut continuations: VecDeque<(u64, u64)> = VecDeque::new();
        let mut datatype_bit_layout: Option<BitLayoutTree> = None;

        Self::read_v2_messages(
            base,
            messages_start,
            chunk0_end,
            offset_size,
            length_size,
            creation_order_tracked,
            &mut messages,
            &mut continuations,
            &mut datatype_bit_layout,
        )?;

        // Follow continuation chunks in discovery (FIFO) order.
        let mut visited = std::collections::HashSet::new();
        while let Some((cont_offset, cont_length)) = continuations.pop_front() {
            enter_continuation(&mut visited, cont_offset)?;
            Self::read_v2_continuation_chunk(
                base,
                cont_offset,
                cont_length,
                offset_size,
                length_size,
                creation_order_tracked,
                &mut messages,
                &mut continuations,
                &mut datatype_bit_layout,
            )?;
        }

        Ok(ObjectHeader {
            version: 2,
            messages,
            reference_count: 0, // v2 does not store a reference count in the header
            modification_time,
            datatype_bit_layout,
        })
    }

    fn parse_v2_storage(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
        budget: &mut HeaderBudget,
        peek: &[u8],
    ) -> Result<Self> {
        let fixed_slice = Self::peek_or_read_prefix(storage, address, 6, peek)?;
        let mut cursor = Cursor::new(fixed_slice.as_slice());

        let sig = cursor.read_bytes(4)?;
        if sig != OHDR_SIGNATURE {
            return Err(Error::InvalidObjectHeaderSignature);
        }
        let version = cursor.read_u8()?;
        if version != 2 {
            return Err(Error::UnsupportedObjectHeaderVersion(version));
        }
        let flags = cursor.read_u8()?;

        let size_field_width = 1usize << (flags & 0x03);
        let mut prefix_len = 6usize;
        if (flags & 0x20) != 0 {
            prefix_len = checked_add_usize(prefix_len, 16, "v2 object header prefix length")?;
        }
        if (flags & 0x10) != 0 {
            prefix_len = checked_add_usize(prefix_len, 4, "v2 object header prefix length")?;
        }
        prefix_len = checked_add_usize(
            prefix_len,
            size_field_width,
            "v2 object header prefix length",
        )?;

        let prefix_slice = Self::peek_or_read_prefix(storage, address, prefix_len, peek)?;
        let mut cursor = Cursor::new(prefix_slice.as_slice());
        cursor.skip(6)?;

        let modification_time = if (flags & 0x20) != 0 {
            let _access_time = cursor.read_u32_le()?;
            let mod_time = cursor.read_u32_le()?;
            let _change_time = cursor.read_u32_le()?;
            let _birth_time = cursor.read_u32_le()?;
            Some(mod_time)
        } else {
            None
        };

        if (flags & 0x10) != 0 {
            let _max_compact = cursor.read_u16_le()?;
            let _min_dense = cursor.read_u16_le()?;
        }

        let chunk0_data_size = cursor.read_uvar(size_field_width)?;
        let creation_order_tracked = (flags & 0x04) != 0;
        let messages_start = checked_usize(cursor.position(), "v2 object header message start")?;
        let chunk0_data_size = checked_usize(chunk0_data_size, "v2 object header chunk0 size")?;
        let chunk0_end = checked_add_usize(
            messages_start,
            chunk0_data_size,
            "v2 object header chunk0 end",
        )?;

        let chunk_with_checksum_len =
            checked_add_usize(chunk0_end, 4, "v2 object header chunk0 checksum end")?;
        budget.take(chunk_with_checksum_len)?;
        let chunk_slice =
            Self::peek_or_read_prefix(storage, address, chunk_with_checksum_len, peek)?;
        let chunk_bytes = chunk_slice.as_slice();
        let stored_checksum = read_u32_le_at(chunk_bytes, chunk0_end)?;
        let computed = jenkins_lookup3(checked_slice(chunk_bytes, 0, chunk0_end)?);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        let mut messages = Vec::new();
        let mut continuations = VecDeque::new();
        let mut datatype_bit_layout: Option<BitLayoutTree> = None;
        Self::read_v2_messages_from_slice(
            checked_slice(chunk_bytes, messages_start, chunk0_end)?,
            offset_size,
            length_size,
            creation_order_tracked,
            &mut messages,
            &mut continuations,
            &mut datatype_bit_layout,
        )?;

        let mut visited = std::collections::HashSet::new();
        while let Some((cont_offset, cont_length)) = continuations.pop_front() {
            enter_continuation(&mut visited, cont_offset)?;
            budget.take(checked_usize(
                cont_length,
                "v2 object header continuation length",
            )?)?;
            Self::read_v2_continuation_chunk_storage(
                storage,
                cont_offset,
                cont_length,
                offset_size,
                length_size,
                creation_order_tracked,
                &mut messages,
                &mut continuations,
                &mut datatype_bit_layout,
            )?;
        }

        Ok(ObjectHeader {
            version: 2,
            messages,
            reference_count: 0,
            modification_time,
            datatype_bit_layout,
        })
    }

    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "tracks message output, FIFO continuation queue, and top-level bit layout"
    )]
    fn parse_and_push_message(
        msg_type: u16,
        msg_flags: u8,
        msg_data: &[u8],
        offset_size: u8,
        length_size: u8,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let msg_data_size = msg_data.len();
        let is_shared = (msg_flags & 0x02) != 0;
        if is_shared {
            let shared_msg = crate::messages::shared::parse(
                &mut Cursor::new(msg_data),
                msg_type,
                offset_size,
                length_size,
                msg_data_size,
            )?;
            messages.push(HdfMessage::Shared(shared_msg));
        } else if msg_type == MSG_TYPE_CONTINUATION {
            let cont = crate::messages::continuation::parse(
                &mut Cursor::new(msg_data),
                offset_size,
                length_size,
                msg_data_size,
            )?;
            continuations.push_back((cont.offset, cont.length));
            messages.push(HdfMessage::ObjectHeaderContinuation);
        } else {
            let (parsed, bit_layout) = parse_message_with_bit_layout(
                msg_type,
                msg_data_size,
                &mut Cursor::new(msg_data),
                offset_size,
                length_size,
            )?;
            if bit_layout.is_some() {
                *datatype_bit_layout = bit_layout;
            }
            messages.push(parsed);
        }
        Ok(())
    }

    /// Read v2 messages from `start..end`.
    #[expect(
        clippy::too_many_arguments,
        reason = "tracks message output, FIFO continuation queue, and top-level bit layout"
    )]
    fn read_v2_messages(
        base: &Cursor<'_>,
        start: u64,
        end: u64,
        offset_size: u8,
        length_size: u8,
        creation_order_tracked: bool,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let mut cursor = base.at_offset(start)?;

        // Minimum envelope: type(1) + size(2) + flags(1) = 4 bytes, optionally
        // +2 for creation order.
        let min_envelope: u64 = if creation_order_tracked { 6 } else { 4 };

        while cursor.position().saturating_add(min_envelope) <= end {
            let msg_type = u16::from(cursor.read_u8()?);
            let msg_data_size = usize::from(cursor.read_u16_le()?);
            let msg_flags = cursor.read_u8()?;

            if creation_order_tracked {
                let _creation_order = cursor.read_u16_le()?;
            }

            // Every message body, NIL included, must lie within this chunk.
            if cursor
                .position()
                .saturating_add(usize_to_u64(msg_data_size))
                > end
            {
                return Err(Error::InvalidData(format!(
                    "v2 message data ({} bytes) extends past chunk end",
                    msg_data_size
                )));
            }

            if msg_type == MSG_TYPE_NIL {
                if msg_data_size == 0 {
                    let tail = base
                        .data()
                        .get(u64_to_usize(cursor.position())?..u64_to_usize(end)?)
                        .ok_or(Error::OffsetOutOfBounds(end))?;
                    if tail.iter().all(|byte| *byte == 0) {
                        break;
                    }
                }
                cursor.skip(msg_data_size)?;
                messages.push(HdfMessage::Nil);
                continue;
            }

            let msg_data = cursor.read_bytes(msg_data_size)?;
            Self::parse_and_push_message(
                msg_type,
                msg_flags,
                msg_data,
                offset_size,
                length_size,
                messages,
                continuations,
                datatype_bit_layout,
            )?;
        }

        Ok(())
    }

    fn read_v1_messages_from_slice(
        data: &[u8],
        offset_size: u8,
        length_size: u8,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let mut cursor = Cursor::new(data);
        while cursor.remaining() >= 8 {
            let msg_type = cursor.read_u16_le()?;
            let msg_data_size = cursor.read_u16_le()? as usize;
            let msg_flags = cursor.read_u8()?;
            let _reserved = cursor.read_bytes(3)?;

            if cursor.remaining() < msg_data_size as u64 {
                return Err(Error::InvalidData(format!(
                    "v1 message data ({} bytes) extends past header chunk end",
                    msg_data_size
                )));
            }

            if msg_type == MSG_TYPE_NIL {
                cursor.skip(msg_data_size)?;
                messages.push(HdfMessage::Nil);
                continue;
            }

            let msg_data = cursor.read_bytes(msg_data_size)?;
            Self::parse_and_push_message(
                msg_type,
                msg_flags,
                msg_data,
                offset_size,
                length_size,
                messages,
                continuations,
                datatype_bit_layout,
            )?;
        }
        Ok(())
    }

    fn read_v2_messages_from_slice(
        data: &[u8],
        offset_size: u8,
        length_size: u8,
        creation_order_tracked: bool,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let mut cursor = Cursor::new(data);
        let min_envelope: u64 = if creation_order_tracked { 6 } else { 4 };

        while cursor.remaining() >= min_envelope {
            let msg_type = u16::from(cursor.read_u8()?);
            let msg_data_size = usize::from(cursor.read_u16_le()?);
            let msg_flags = cursor.read_u8()?;

            if creation_order_tracked {
                let _creation_order = cursor.read_u16_le()?;
            }

            if msg_type == MSG_TYPE_NIL {
                if msg_data_size == 0 {
                    let tail = data
                        .get(u64_to_usize(cursor.position())?..)
                        .ok_or(Error::OffsetOutOfBounds(cursor.position()))?;
                    if tail.iter().all(|byte| *byte == 0) {
                        break;
                    }
                }
                cursor.skip(msg_data_size)?;
                messages.push(HdfMessage::Nil);
                continue;
            }

            if cursor.remaining() < msg_data_size as u64 {
                return Err(Error::InvalidData(format!(
                    "v2 message data ({} bytes) extends past chunk end",
                    msg_data_size
                )));
            }

            let msg_data = cursor.read_bytes(msg_data_size)?;
            Self::parse_and_push_message(
                msg_type,
                msg_flags,
                msg_data,
                offset_size,
                length_size,
                messages,
                continuations,
                datatype_bit_layout,
            )?;
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "tracks message output, FIFO continuation queue, and top-level bit layout"
    )]
    fn read_v2_continuation_chunk_storage(
        storage: &dyn Storage,
        cont_offset: u64,
        cont_length: u64,
        offset_size: u8,
        length_size: u8,
        creation_order_tracked: bool,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let cont_length = checked_usize(cont_length, "v2 object header continuation length")?;
        let chunk = storage.read_range(cont_offset, cont_length)?;
        if chunk.len() < 8 || chunk.as_ref().get(..4) != Some(&OCHK_SIGNATURE[..]) {
            return Err(Error::InvalidObjectHeaderSignature);
        }
        let messages_end = chunk.len().saturating_sub(4);
        let stored_checksum = read_u32_le_at(chunk.as_ref(), messages_end)?;
        let computed = jenkins_lookup3(checked_slice(chunk.as_ref(), 0, messages_end)?);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        Self::read_v2_messages_from_slice(
            checked_slice(chunk.as_ref(), 4, messages_end)?,
            offset_size,
            length_size,
            creation_order_tracked,
            messages,
            continuations,
            datatype_bit_layout,
        )
    }

    /// Read and verify a v2 continuation chunk (`OCHK`).
    ///
    /// Layout:
    /// ```text
    ///   "OCHK"    4 bytes
    ///   messages  (cont_length - 4 - 4) bytes
    ///   checksum  u32
    /// ```
    #[expect(
        clippy::too_many_arguments,
        reason = "tracks message output, FIFO continuation queue, and top-level bit layout"
    )]
    fn read_v2_continuation_chunk(
        base: &Cursor<'_>,
        cont_offset: u64,
        cont_length: u64,
        offset_size: u8,
        length_size: u8,
        creation_order_tracked: bool,
        messages: &mut Vec<HdfMessage>,
        continuations: &mut VecDeque<(u64, u64)>,
        datatype_bit_layout: &mut Option<BitLayoutTree>,
    ) -> Result<()> {
        let mut cursor = base.at_offset(cont_offset)?;

        let sig = cursor.read_bytes(4)?;
        if sig != OCHK_SIGNATURE {
            return Err(Error::InvalidObjectHeaderSignature);
        }

        // The chunk holds at least its signature and its trailing checksum.
        if cont_length < 8 {
            return Err(Error::InvalidData(format!(
                "object header continuation of {cont_length} bytes is too short"
            )));
        }
        let chunk_end = cont_offset.checked_add(cont_length).ok_or_else(|| {
            Error::InvalidData("object header continuation range overflows".into())
        })?;
        // The last 4 bytes of the chunk are the checksum.
        let messages_end = chunk_end.saturating_sub(4);
        let messages_start = cursor.position(); // right after "OCHK"

        // Verify checksum: covers "OCHK" through the byte before the checksum.
        let checksum_start =
            usize::try_from(cont_offset).map_err(|_| Error::OffsetOutOfBounds(cont_offset))?;
        let checksum_end =
            usize::try_from(messages_end).map_err(|_| Error::OffsetOutOfBounds(messages_end))?;
        let stored_checksum = {
            let mut ck = base.at_offset(messages_end)?;
            ck.read_u32_le()?
        };
        let checksummed = base
            .data()
            .get(checksum_start..checksum_end)
            .ok_or(Error::OffsetOutOfBounds(cont_offset))?;
        let computed = jenkins_lookup3(checksummed);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        Self::read_v2_messages(
            base,
            messages_start,
            messages_end,
            offset_size,
            length_size,
            creation_order_tracked,
            messages,
            continuations,
            datatype_bit_layout,
        )
    }
}

fn select_shared_message(header: ObjectHeader, message_type: u16) -> Option<HdfMessage> {
    select_shared_message_at_index(header, message_type, 0)
}

pub(crate) fn select_shared_message_at_index(
    header: ObjectHeader,
    message_type: u16,
    index: usize,
) -> Option<HdfMessage> {
    let mut matched = 0usize;
    for message in header.messages {
        match message {
            HdfMessage::Nil | HdfMessage::ObjectHeaderContinuation | HdfMessage::Shared(_) => {
                continue;
            }
            other if message_matches_type(&other, message_type) => {
                if matched == index {
                    return Some(other);
                }
                matched = matched.saturating_add(1);
            }
            _ => {}
        }
    }
    None
}

fn message_matches_type(message: &HdfMessage, message_type: u16) -> bool {
    use crate::messages::*;

    if let HdfMessage::Unknown { type_id, .. } = message {
        return *type_id == message_type;
    }

    matches!(
        (message_type, message),
        (MSG_DATASPACE, HdfMessage::Dataspace(_))
            | (MSG_DATATYPE, HdfMessage::Datatype(_))
            | (MSG_FILL_VALUE, HdfMessage::FillValue(_))
            | (MSG_FILL_VALUE_OLD, HdfMessage::FillValue(_))
            | (MSG_DATA_LAYOUT, HdfMessage::DataLayout(_))
            | (MSG_FILTER_PIPELINE, HdfMessage::FilterPipeline(_))
            | (MSG_ATTRIBUTE, HdfMessage::Attribute(_))
            | (MSG_ATTRIBUTE_INFO, HdfMessage::AttributeInfo(_))
            | (MSG_LINK, HdfMessage::Link(_))
            | (MSG_LINK_INFO, HdfMessage::LinkInfo(_))
            | (MSG_GROUP_INFO, HdfMessage::GroupInfo(_))
            | (MSG_SYMBOL_TABLE, HdfMessage::SymbolTable(_))
            | (MSG_CONTINUATION, HdfMessage::Continuation(_))
            | (MSG_MODIFICATION_TIME, HdfMessage::ModificationTime(_))
            | (MSG_MODIFICATION_TIME_OLD, HdfMessage::ModificationTime(_))
            | (MSG_BTREE_K, HdfMessage::BTreeK(_))
            | (MSG_EXTERNAL_FILES, HdfMessage::ExternalFiles(_))
            | (MSG_SHARED_TABLE, HdfMessage::SharedTable(_))
            | (MSG_COMMENT, HdfMessage::Comment(_))
            | (MSG_REFERENCE_COUNT, HdfMessage::ReferenceCount(_))
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_nil_message_past_chunk_end_is_rejected() {
        // A NIL message claiming 100 bytes inside a chunk that ends after 8
        // bytes, with plenty of unrelated file data following the chunk.
        let mut data = vec![0u8, 100, 0, 0];
        data.extend_from_slice(&[1u8; 4]);
        data.extend_from_slice(&[0u8; 200]);
        let base = Cursor::new(&data);
        let mut messages = Vec::new();
        let mut continuations = VecDeque::new();
        let mut bit_layout = None;
        let err = ObjectHeader::read_v2_messages(
            &base,
            0,
            8,
            8,
            8,
            false,
            &mut messages,
            &mut continuations,
            &mut bit_layout,
        )
        .unwrap_err();
        assert!(err.to_string().contains("extends past chunk end"));
        assert!(messages.is_empty());
    }

    #[test]
    fn v2_nil_message_within_chunk_is_skipped() {
        // NIL(2 bytes of payload) followed by an all-zero tail ends the chunk.
        let data = vec![0u8, 2, 0, 0, 9, 9, 0, 0, 0, 0];
        let base = Cursor::new(&data);
        let mut messages = Vec::new();
        let mut continuations = VecDeque::new();
        let mut bit_layout = None;
        ObjectHeader::read_v2_messages(
            &base,
            0,
            10,
            8,
            8,
            false,
            &mut messages,
            &mut continuations,
            &mut bit_layout,
        )
        .unwrap();
        assert_eq!(messages.len(), 1);
    }
    use crate::checksum::jenkins_lookup3;
    use crate::storage::BytesStorage;

    #[test]
    fn v2_continuation_shorter_than_its_signature_and_checksum_is_an_error() {
        let data = *b"OCHK\0\0\0\0";
        let base = Cursor::new(&data);
        for cont_length in [0, 3, 7] {
            let result = ObjectHeader::read_v2_continuation_chunk(
                &base,
                0,
                cont_length,
                8,
                8,
                false,
                &mut Vec::new(),
                &mut VecDeque::new(),
                &mut None,
            );
            assert!(
                matches!(result, Err(Error::InvalidData(_))),
                "continuation of {cont_length} bytes"
            );
        }
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    /// Build a v1 object header containing the given pre-encoded messages.
    /// Each entry in `raw_messages` is `(type_id, flags, payload)`.
    fn build_v1_header(raw_messages: &[(u16, u8, &[u8])], ref_count: u32) -> Vec<u8> {
        // Compute total message data size.
        let data_size: usize = raw_messages
            .iter()
            .map(|(_, _, payload)| 8 + payload.len()) // 8-byte envelope per message
            .sum();

        let mut buf = Vec::new();
        // Version
        buf.push(1);
        // Reserved
        buf.push(0);
        // Number of messages
        buf.extend_from_slice(&(raw_messages.len() as u16).to_le_bytes());
        // Reference count
        buf.extend_from_slice(&ref_count.to_le_bytes());
        // Header data size
        buf.extend_from_slice(&(data_size as u32).to_le_bytes());
        // Reserved padding (4 bytes)
        buf.extend_from_slice(&[0u8; 4]);

        // Messages
        for (type_id, flags, payload) in raw_messages {
            buf.extend_from_slice(&type_id.to_le_bytes());
            buf.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            buf.push(*flags);
            buf.extend_from_slice(&[0u8; 3]); // reserved
            buf.extend_from_slice(payload);
        }

        buf
    }

    /// Build a v2 OHDR chunk#0 with the given raw messages.
    /// `flags` controls the header flags byte.  Timestamps and phase-change
    /// values are added automatically when the corresponding flag bits are set.
    /// Each entry in `raw_messages` is `(type_id, flags, payload)`.
    /// Returns the complete OHDR block including the trailing checksum.
    fn build_v2_header(
        header_flags: u8,
        raw_messages: &[(u8, u8, &[u8])],
        timestamps: Option<[u32; 4]>,
        phase_change: Option<(u16, u16)>,
    ) -> Vec<u8> {
        let creation_order = (header_flags & 0x04) != 0;

        // Compute message data size.
        let envelope_size: usize = if creation_order { 6 } else { 4 };
        let msg_data_size: usize = raw_messages
            .iter()
            .map(|(_, _, payload)| envelope_size + payload.len())
            .sum();

        let mut buf = Vec::new();
        // Signature
        buf.extend_from_slice(&OHDR_SIGNATURE);
        // Version
        buf.push(2);
        // Flags
        buf.push(header_flags);

        // Timestamps (bit 5)
        if let Some(ts) = timestamps {
            for &t in &ts {
                buf.extend_from_slice(&t.to_le_bytes());
            }
        }

        // Phase change (bit 4)
        if let Some((max_compact, min_dense)) = phase_change {
            buf.extend_from_slice(&max_compact.to_le_bytes());
            buf.extend_from_slice(&min_dense.to_le_bytes());
        }

        // Chunk#0 size field — encode using the width dictated by bits 0-1.
        let size_width = 1usize << (header_flags & 0x03);
        match size_width {
            1 => buf.push(msg_data_size as u8),
            2 => buf.extend_from_slice(&(msg_data_size as u16).to_le_bytes()),
            4 => buf.extend_from_slice(&(msg_data_size as u32).to_le_bytes()),
            8 => buf.extend_from_slice(&(msg_data_size as u64).to_le_bytes()),
            _ => unreachable!(),
        }

        // Messages
        for (type_id, mflags, payload) in raw_messages {
            buf.push(*type_id);
            buf.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            buf.push(*mflags);
            if creation_order {
                buf.extend_from_slice(&0u16.to_le_bytes());
            }
            buf.extend_from_slice(payload);
        }

        // Checksum — covers everything so far.
        let ck = jenkins_lookup3(&buf);
        buf.extend_from_slice(&ck.to_le_bytes());

        buf
    }

    /// Build a v2 OCHK continuation chunk containing the given raw messages.
    fn build_v2_ochk(raw_messages: &[(u8, u8, &[u8])], creation_order: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        // Signature
        buf.extend_from_slice(&OCHK_SIGNATURE);

        // Messages
        for (type_id, mflags, payload) in raw_messages {
            buf.push(*type_id);
            buf.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            buf.push(*mflags);
            if creation_order {
                buf.extend_from_slice(&0u16.to_le_bytes());
            }
            buf.extend_from_slice(payload);
        }

        // Checksum over everything before the checksum itself.
        let ck = jenkins_lookup3(&buf);
        buf.extend_from_slice(&ck.to_le_bytes());

        buf
    }

    #[test]
    fn parse_v1_storage_accepts_header_near_eof() {
        let header = build_v1_header(&[], 7);
        let mut file_data = vec![0xAA; 3];
        let address = file_data.len() as u64;
        file_data.extend_from_slice(&header);
        let storage = BytesStorage::new(file_data);

        let hdr = ObjectHeader::parse_at_storage(&storage, address, 8, 8).unwrap();

        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.reference_count, 7);
        assert!(hdr.messages.is_empty());
    }

    #[test]
    fn parse_v2_storage_accepts_header_near_eof() {
        let header = build_v2_header(0x00, &[], None, None);
        let mut file_data = vec![0xAA; 5];
        let address = file_data.len() as u64;
        file_data.extend_from_slice(&header);
        let storage = BytesStorage::new(file_data);

        let hdr = ObjectHeader::parse_at_storage(&storage, address, 8, 8).unwrap();

        assert_eq!(hdr.version, 2);
        assert!(hdr.messages.is_empty());
    }

    #[test]
    fn parse_v2_storage_rejects_oversized_chunk0_size() {
        let mut header = Vec::new();
        header.extend_from_slice(&OHDR_SIGNATURE);
        header.push(2);
        header.push(0x03);
        header.extend_from_slice(&u64::MAX.to_le_bytes());
        let storage = BytesStorage::new(header);

        let err = ObjectHeader::parse_at_storage(&storage, 0, 8, 8).unwrap_err();

        assert!(matches!(err, Error::InvalidData(_)));
    }

    // ------------------------------------------------------------------
    // Tests — Version 1
    // ------------------------------------------------------------------

    #[test]
    fn v1_empty_header() {
        let data = build_v1_header(&[], 1);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.reference_count, 1);
        assert!(hdr.messages.is_empty());
        assert!(hdr.modification_time.is_none());
    }

    #[test]
    fn v1_nil_message() {
        // A single nil message with 4 bytes of padding payload.
        let data = build_v1_header(&[(0x0000, 0, &[0u8; 4])], 1);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        assert!(matches!(hdr.messages[0], HdfMessage::Nil));
    }

    #[test]
    fn v1_unknown_message() {
        // An unknown message type should be stored as HdfMessage::Unknown.
        let payload = [0xAA, 0xBB, 0xCC];
        let data = build_v1_header(&[(0x00FF, 0, &payload)], 2);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.reference_count, 2);
        assert_eq!(hdr.messages.len(), 1);
        match &hdr.messages[0] {
            HdfMessage::Unknown { type_id, data } => {
                assert_eq!(*type_id, 0x00FF);
                assert_eq!(data.as_slice(), &payload);
            }
            other => panic!("expected Unknown, got {:?}", other),
        }
    }

    #[test]
    fn v1_symbol_table_message() {
        // Type 0x0011 — symbol table message.
        // Payload: btree address (8 bytes) + heap address (8 bytes).
        let mut payload = Vec::new();
        payload.extend_from_slice(&0x1000u64.to_le_bytes());
        payload.extend_from_slice(&0x2000u64.to_le_bytes());

        let data = build_v1_header(&[(0x0011, 0, &payload)], 1);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        match &hdr.messages[0] {
            HdfMessage::SymbolTable(st) => {
                assert_eq!(st.btree_address, 0x1000);
                assert_eq!(st.heap_address, 0x2000);
            }
            other => panic!("expected SymbolTable, got {:?}", other),
        }
    }

    #[test]
    fn v1_continuation_message() {
        // Build a continuation payload that points to a second chunk.
        // The second chunk contains one unknown message.
        let unknown_payload = [0xDD; 2];

        // Build the continuation target (a raw v1 message run, no header prefix).
        let mut cont_chunk = Vec::new();
        // message type 0x00FE
        cont_chunk.extend_from_slice(&0x00FEu16.to_le_bytes());
        // message data size
        cont_chunk.extend_from_slice(&(unknown_payload.len() as u16).to_le_bytes());
        // flags
        cont_chunk.push(0);
        // reserved
        cont_chunk.extend_from_slice(&[0u8; 3]);
        // payload
        cont_chunk.extend_from_slice(&unknown_payload);

        // We will place the continuation chunk after the main header.
        // First build the main header with a continuation message.
        let main_header_base_size = 16; // v1 prefix
                                        // The continuation message envelope = 8, payload = offset_size + length_size.
                                        // With offset_size=8, length_size=8, the continuation payload is 16 bytes.
        let cont_msg_envelope_size = 8 + 16; // 24
        let cont_chunk_offset = (main_header_base_size + cont_msg_envelope_size) as u64;

        let mut cont_payload = Vec::new();
        cont_payload.extend_from_slice(&cont_chunk_offset.to_le_bytes()); // offset
        cont_payload.extend_from_slice(&(cont_chunk.len() as u64).to_le_bytes()); // length

        let main_header = build_v1_header(&[(MSG_TYPE_CONTINUATION, 0, &cont_payload)], 1);

        // Concatenate main header + continuation chunk.
        let mut file_data = main_header;
        assert_eq!(file_data.len() as u64, cont_chunk_offset);
        file_data.extend_from_slice(&cont_chunk);

        let hdr = ObjectHeader::parse_at(&file_data, 0, 8, 8).unwrap();
        // Should have the continuation marker + the unknown message from the continuation chunk.
        assert_eq!(hdr.messages.len(), 2);
        assert!(matches!(
            hdr.messages[0],
            HdfMessage::ObjectHeaderContinuation
        ));
        match &hdr.messages[1] {
            HdfMessage::Unknown { type_id, data } => {
                assert_eq!(*type_id, 0x00FE);
                assert_eq!(data.as_slice(), &unknown_payload);
            }
            other => panic!("expected Unknown from continuation, got {:?}", other),
        }
    }

    #[test]
    fn v1_nonzero_address_offset() {
        // Place the header at a non-zero offset in the file.
        let prefix_pad = vec![0xFFu8; 64];
        let header = build_v1_header(&[(0x00AA, 0, &[0x01])], 3);

        let mut file_data = prefix_pad;
        file_data.extend_from_slice(&header);

        let hdr = ObjectHeader::parse_at(&file_data, 64, 8, 8).unwrap();
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.reference_count, 3);
        assert_eq!(hdr.messages.len(), 1);
    }

    #[test]
    fn v1_bad_version() {
        let mut data = build_v1_header(&[], 1);
        data[0] = 3; // corrupt version to 3
        let err = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap_err();
        assert!(matches!(err, Error::UnsupportedObjectHeaderVersion(3)));
    }

    // ------------------------------------------------------------------
    // Tests — Version 2
    // ------------------------------------------------------------------

    #[test]
    fn v2_empty_header() {
        // Flags=0 → 1-byte size field, no timestamps, no phase change, no creation order.
        let data = build_v2_header(0x00, &[], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.version, 2);
        assert!(hdr.messages.is_empty());
        assert!(hdr.modification_time.is_none());
    }

    #[test]
    fn v2_nil_message() {
        let data = build_v2_header(0x00, &[(0x00, 0, &[0u8; 3])], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        assert!(matches!(hdr.messages[0], HdfMessage::Nil));
    }

    #[test]
    fn v2_unknown_message() {
        let payload = [0x11, 0x22];
        let data = build_v2_header(0x00, &[(0xFE, 0, &payload)], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        match &hdr.messages[0] {
            HdfMessage::Unknown { type_id, data } => {
                assert_eq!(*type_id, 0x00FE);
                assert_eq!(data.as_slice(), &payload);
            }
            other => panic!("expected Unknown, got {:?}", other),
        }
    }

    #[test]
    fn v2_with_timestamps() {
        // Flags: bit 5 (timestamps) + bits 0-1 = 0 (1-byte size field).
        let flags = 0x20;
        let ts = [1000u32, 2000, 3000, 4000]; // access, modification, change, birth
        let data = build_v2_header(flags, &[], Some(ts), None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.modification_time, Some(2000));
    }

    #[test]
    fn v2_with_phase_change() {
        // Flags: bit 4 (phase change) + bits 0-1 = 0.
        let flags = 0x10;
        let data = build_v2_header(flags, &[], None, Some((8, 6)));
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert!(hdr.messages.is_empty());
    }

    #[test]
    fn v2_with_creation_order() {
        // Flags: bit 2 (creation order tracked) + bits 0-1 = 0.
        let flags = 0x04;
        let payload = [0xAA];
        let data = build_v2_header(flags, &[(0xFE, 0, &payload)], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        match &hdr.messages[0] {
            HdfMessage::Unknown { type_id, .. } => assert_eq!(*type_id, 0x00FE),
            other => panic!("expected Unknown, got {:?}", other),
        }
    }

    #[test]
    fn v2_2byte_size_field() {
        // bits 0-1 = 1 → 2-byte size field.
        let flags = 0x01;
        let payload = [0x42; 5];
        let data = build_v2_header(flags, &[(0xFE, 0, &payload)], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
    }

    #[test]
    fn v2_4byte_size_field() {
        // bits 0-1 = 2 → 4-byte size field.
        let flags = 0x02;
        let data = build_v2_header(flags, &[(0xFE, 0, &[0x01])], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
    }

    #[test]
    fn v2_8byte_size_field() {
        // bits 0-1 = 3 → 8-byte size field.
        let flags = 0x03;
        let data = build_v2_header(flags, &[(0xFE, 0, &[0x01])], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 1);
    }

    #[test]
    fn v2_checksum_mismatch() {
        let mut data = build_v2_header(0x00, &[(0xFE, 0, &[0x01])], None, None);
        // Corrupt the last byte (part of checksum).
        let last = data.len() - 1;
        data[last] ^= 0xFF;
        let err = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }));
    }

    #[test]
    fn v2_continuation_chunk() {
        // Build a continuation chunk (OCHK) that holds one unknown message.
        let unknown_payload = [0xCC; 3];
        let ochk = build_v2_ochk(&[(0xFD, 0, &unknown_payload)], false);

        // The continuation message payload is offset(8) + length(8) = 16 bytes.
        // We will compute the offset of the OCHK after building the main OHDR.
        // Strategy: build OHDR first with a placeholder, measure its size,
        // set the actual offset, then rebuild.

        // Placeholder continuation payload (will rewrite).
        let mut cont_payload = vec![0u8; 16];

        // Build OHDR with the continuation message.  The OHDR occupies:
        //   4 (sig) + 1 (ver) + 1 (flags) + 1 (size field, flags=0) + messages + 4 (checksum)
        // Message envelope: type(1) + size(2) + flags(1) = 4; payload = 16.
        // Total OHDR = 4 + 1 + 1 + 1 + 4 + 16 + 4 = 31 bytes.
        // The OCHK starts at byte 31.

        // We need the offset to be the byte where OCHK starts.
        // OHDR: sig(4) + ver(1) + flags(1) + size(1) + [envelope(4)+payload(16)] + checksum(4) = 31
        let ohdr_size = 4 + 1 + 1 + 1 + (4 + cont_payload.len()) + 4;
        let ochk_offset = ohdr_size as u64;

        // Rebuild continuation payload with correct offset.
        cont_payload.clear();
        cont_payload.extend_from_slice(&ochk_offset.to_le_bytes());
        cont_payload.extend_from_slice(&(ochk.len() as u64).to_le_bytes());

        let ohdr = build_v2_header(0x00, &[(0x10, 0, &cont_payload)], None, None);
        assert_eq!(ohdr.len(), ohdr_size);

        let mut file_data = ohdr;
        file_data.extend_from_slice(&ochk);

        let hdr = ObjectHeader::parse_at(&file_data, 0, 8, 8).unwrap();
        // Should have: continuation marker + unknown message from OCHK.
        assert_eq!(hdr.messages.len(), 2);
        assert!(matches!(
            hdr.messages[0],
            HdfMessage::ObjectHeaderContinuation
        ));
        match &hdr.messages[1] {
            HdfMessage::Unknown { type_id, data } => {
                assert_eq!(*type_id, 0x00FD);
                assert_eq!(data.as_slice(), &unknown_payload);
            }
            other => panic!("expected Unknown from OCHK, got {:?}", other),
        }
    }

    #[test]
    fn v1_continuation_cycle_is_rejected() {
        // A continuation chunk whose only message is a continuation pointing
        // back at itself must error instead of looping forever.
        let main_header_base_size = 16;
        let cont_msg_envelope_size = 8 + 16;
        let cont_chunk_offset = (main_header_base_size + cont_msg_envelope_size) as u64;

        // The self-referential chunk: one continuation message pointing at
        // this chunk's own offset.
        let mut cont_chunk = Vec::new();
        cont_chunk.extend_from_slice(&MSG_TYPE_CONTINUATION.to_le_bytes());
        cont_chunk.extend_from_slice(&16u16.to_le_bytes());
        cont_chunk.push(0);
        cont_chunk.extend_from_slice(&[0u8; 3]);
        let cont_chunk_len = (cont_chunk.len() + 16) as u64;
        cont_chunk.extend_from_slice(&cont_chunk_offset.to_le_bytes());
        cont_chunk.extend_from_slice(&cont_chunk_len.to_le_bytes());

        let mut cont_payload = Vec::new();
        cont_payload.extend_from_slice(&cont_chunk_offset.to_le_bytes());
        cont_payload.extend_from_slice(&cont_chunk_len.to_le_bytes());

        let main_header = build_v1_header(&[(MSG_TYPE_CONTINUATION, 0, &cont_payload)], 1);
        let mut file_data = main_header;
        assert_eq!(file_data.len() as u64, cont_chunk_offset);
        file_data.extend_from_slice(&cont_chunk);

        let err = ObjectHeader::parse_at(&file_data, 0, 8, 8).unwrap_err();
        assert!(
            err.to_string().contains("continuation cycle"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn v2_continuation_cycle_is_rejected() {
        // An OCHK whose only message is a continuation pointing back at the
        // same OCHK must error instead of looping forever.
        let mut cont_payload = vec![0u8; 16];
        let ohdr_size = 4 + 1 + 1 + 1 + (4 + cont_payload.len()) + 4;
        let ochk_offset = ohdr_size as u64;

        // Build the self-referential OCHK with a placeholder payload first to
        // learn its length, then rebuild with the real values.
        let placeholder = build_v2_ochk(&[(0x10, 0, &[0u8; 16])], false);
        let ochk_len = placeholder.len() as u64;
        let mut self_payload = Vec::new();
        self_payload.extend_from_slice(&ochk_offset.to_le_bytes());
        self_payload.extend_from_slice(&ochk_len.to_le_bytes());
        let ochk = build_v2_ochk(&[(0x10, 0, &self_payload)], false);
        assert_eq!(ochk.len() as u64, ochk_len);

        cont_payload.clear();
        cont_payload.extend_from_slice(&ochk_offset.to_le_bytes());
        cont_payload.extend_from_slice(&ochk_len.to_le_bytes());
        let ohdr = build_v2_header(0x00, &[(0x10, 0, &cont_payload)], None, None);
        assert_eq!(ohdr.len(), ohdr_size);

        let mut file_data = ohdr;
        file_data.extend_from_slice(&ochk);

        let err = ObjectHeader::parse_at(&file_data, 0, 8, 8).unwrap_err();
        assert!(
            err.to_string().contains("continuation cycle"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn v1_storage_continuation_cycle_is_rejected() {
        let main_header_base_size = 16;
        let cont_msg_envelope_size = 8 + 16;
        let cont_chunk_offset = (main_header_base_size + cont_msg_envelope_size) as u64;

        let mut cont_chunk = Vec::new();
        cont_chunk.extend_from_slice(&MSG_TYPE_CONTINUATION.to_le_bytes());
        cont_chunk.extend_from_slice(&16u16.to_le_bytes());
        cont_chunk.push(0);
        cont_chunk.extend_from_slice(&[0u8; 3]);
        let cont_chunk_len = (cont_chunk.len() + 16) as u64;
        cont_chunk.extend_from_slice(&cont_chunk_offset.to_le_bytes());
        cont_chunk.extend_from_slice(&cont_chunk_len.to_le_bytes());

        let mut cont_payload = Vec::new();
        cont_payload.extend_from_slice(&cont_chunk_offset.to_le_bytes());
        cont_payload.extend_from_slice(&cont_chunk_len.to_le_bytes());

        let mut file_data = build_v1_header(&[(MSG_TYPE_CONTINUATION, 0, &cont_payload)], 1);
        assert_eq!(file_data.len() as u64, cont_chunk_offset);
        file_data.extend_from_slice(&cont_chunk);
        let storage = BytesStorage::new(file_data);

        let err = ObjectHeader::parse_at_storage(&storage, 0, 8, 8).unwrap_err();
        assert!(
            err.to_string().contains("continuation cycle"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn storage_header_limit_counts_continuation_chunks() {
        // A 40-byte first chunk (prefix + one continuation message) and a
        // 1008-byte continuation chunk holding one nil message.
        let first_chunk_len = 16 + 8 + 16;
        let cont_chunk_len = 8 + 1000;
        let mut cont_payload = Vec::new();
        cont_payload.extend_from_slice(&(first_chunk_len as u64).to_le_bytes());
        cont_payload.extend_from_slice(&(cont_chunk_len as u64).to_le_bytes());
        let mut file_data = build_v1_header(&[(MSG_TYPE_CONTINUATION, 0, &cont_payload)], 1);
        assert_eq!(file_data.len(), first_chunk_len);
        file_data.extend_from_slice(&MSG_TYPE_NIL.to_le_bytes());
        file_data.extend_from_slice(&1000u16.to_le_bytes());
        file_data.extend_from_slice(&[0u8; 4 + 1000]);
        let storage = BytesStorage::new(file_data);
        let total = first_chunk_len + cont_chunk_len;

        for limit in [first_chunk_len - 1, total - 1] {
            let err =
                ObjectHeader::parse_at_storage_with_limit(&storage, 0, 8, 8, limit).unwrap_err();
            assert!(matches!(err, Error::ResourceLimit(_)), "{limit}: {err}");
        }
        let header = ObjectHeader::parse_at_storage_with_limit(&storage, 0, 8, 8, total).unwrap();
        assert_eq!(header.messages.len(), 2);
    }

    #[test]
    fn v2_storage_continuation_cycle_is_rejected() {
        let mut cont_payload = vec![0u8; 16];
        let ohdr_size = 4 + 1 + 1 + 1 + (4 + cont_payload.len()) + 4;
        let ochk_offset = ohdr_size as u64;

        let placeholder = build_v2_ochk(&[(0x10, 0, &[0u8; 16])], false);
        let ochk_len = placeholder.len() as u64;
        let mut self_payload = Vec::new();
        self_payload.extend_from_slice(&ochk_offset.to_le_bytes());
        self_payload.extend_from_slice(&ochk_len.to_le_bytes());
        let ochk = build_v2_ochk(&[(0x10, 0, &self_payload)], false);

        cont_payload.clear();
        cont_payload.extend_from_slice(&ochk_offset.to_le_bytes());
        cont_payload.extend_from_slice(&ochk_len.to_le_bytes());
        let mut file_data = build_v2_header(0x00, &[(0x10, 0, &cont_payload)], None, None);
        file_data.extend_from_slice(&ochk);
        let storage = BytesStorage::new(file_data);

        let err = ObjectHeader::parse_at_storage(&storage, 0, 8, 8).unwrap_err();
        assert!(
            err.to_string().contains("continuation cycle"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn v2_ochk_checksum_mismatch() {
        let unknown_payload = [0xCC; 3];
        let mut ochk = build_v2_ochk(&[(0xFD, 0, &unknown_payload)], false);
        // Corrupt OCHK checksum.
        let last = ochk.len() - 1;
        ochk[last] ^= 0xFF;

        let ohdr_size = 4 + 1 + 1 + 1 + (4 + 16) + 4; // 31
        let ochk_offset = ohdr_size as u64;

        let mut cont_payload = Vec::new();
        cont_payload.extend_from_slice(&ochk_offset.to_le_bytes());
        cont_payload.extend_from_slice(&(ochk.len() as u64).to_le_bytes());

        let ohdr = build_v2_header(0x00, &[(0x10, 0, &cont_payload)], None, None);
        let mut file_data = ohdr;
        file_data.extend_from_slice(&ochk);

        let err = ObjectHeader::parse_at(&file_data, 0, 8, 8).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }));
    }

    #[test]
    fn v2_multiple_messages() {
        // Two unknown messages in the same chunk.
        let p1 = [0x01, 0x02];
        let p2 = [0x03, 0x04, 0x05];
        let data = build_v2_header(0x00, &[(0xA0, 0, &p1), (0xA1, 0, &p2)], None, None);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 2);
        match &hdr.messages[0] {
            HdfMessage::Unknown { type_id, .. } => assert_eq!(*type_id, 0x00A0),
            other => panic!("expected Unknown 0xA0, got {:?}", other),
        }
        match &hdr.messages[1] {
            HdfMessage::Unknown { type_id, .. } => assert_eq!(*type_id, 0x00A1),
            other => panic!("expected Unknown 0xA1, got {:?}", other),
        }
    }

    #[test]
    fn v2_zero_length_nil_before_more_messages() {
        let p1 = [0xAA];
        let p2 = [0xBB];
        let data = build_v2_header(
            0x04,
            &[(0xFE, 0, &p1), (0x00, 0, &[]), (0xFD, 0, &p2)],
            None,
            None,
        );
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.messages.len(), 3);
        assert!(matches!(hdr.messages[0], HdfMessage::Unknown { .. }));
        assert!(matches!(hdr.messages[1], HdfMessage::Nil));
        assert!(matches!(hdr.messages[2], HdfMessage::Unknown { .. }));
    }

    #[test]
    fn v2_nonzero_address() {
        // Place the OHDR at offset 128 in a larger buffer.
        let prefix_pad = vec![0u8; 128];
        let ohdr = build_v2_header(0x00, &[(0xFE, 0, &[0x42])], None, None);

        let mut file_data = prefix_pad;
        file_data.extend_from_slice(&ohdr);

        let hdr = ObjectHeader::parse_at(&file_data, 128, 8, 8).unwrap();
        assert_eq!(hdr.version, 2);
        assert_eq!(hdr.messages.len(), 1);
    }

    #[test]
    fn v2_all_flags_combined() {
        // Combine timestamps (0x20) + phase change (0x10) + creation order (0x04) + 2-byte size (0x01).
        let flags = 0x20 | 0x10 | 0x04 | 0x01;
        let ts = [100u32, 200, 300, 400];
        let payload = [0xBB];
        let data = build_v2_header(flags, &[(0xFE, 0, &payload)], Some(ts), Some((12, 8)));
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.version, 2);
        assert_eq!(hdr.modification_time, Some(200));
        assert_eq!(hdr.messages.len(), 1);
    }

    #[test]
    fn v1_multiple_messages() {
        // Two messages in a single v1 header.
        let p1 = [0xAA; 4];
        let p2 = [0xBB; 8];
        let data = build_v1_header(&[(0x00FF, 0, &p1), (0x00FE, 0, &p2)], 5);
        let hdr = ObjectHeader::parse_at(&data, 0, 8, 8).unwrap();
        assert_eq!(hdr.version, 1);
        assert_eq!(hdr.reference_count, 5);
        assert_eq!(hdr.messages.len(), 2);
    }

    #[test]
    fn v1_4byte_offsets() {
        // Verify correct operation with 4-byte offset/length sizes.
        // Symbol table message with 4-byte addresses.
        let mut payload = Vec::new();
        payload.extend_from_slice(&0x1000u32.to_le_bytes());
        payload.extend_from_slice(&0x2000u32.to_le_bytes());

        let data = build_v1_header(&[(0x0011, 0, &payload)], 1);
        let hdr = ObjectHeader::parse_at(&data, 0, 4, 4).unwrap();
        assert_eq!(hdr.messages.len(), 1);
        match &hdr.messages[0] {
            HdfMessage::SymbolTable(st) => {
                assert_eq!(st.btree_address, 0x1000);
                assert_eq!(st.heap_address, 0x2000);
            }
            other => panic!("expected SymbolTable, got {:?}", other),
        }
    }

    #[test]
    fn select_shared_message_requires_matching_type() {
        let target = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Comment("unrelated".into())],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        assert!(select_shared_message(target, crate::messages::MSG_FILL_VALUE).is_none());

        let mut source = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Shared(SharedMessage::SharedInOhdr {
                message_type: crate::messages::MSG_FILL_VALUE,
                address: 0,
            })],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        let target_bytes = build_v2_header(0x00, &[(0x0D, 0, b"hello")], None, None);
        let err = source
            .resolve_shared_messages(&target_bytes, 8, 8)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "{err:?}");

        let storage = BytesStorage::new(target_bytes);
        let mut source_storage = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Shared(SharedMessage::SharedInOhdr {
                message_type: crate::messages::MSG_FILL_VALUE,
                address: 0,
            })],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        let err = source_storage
            .resolve_shared_messages_storage_with_sohm(&storage, 8, 8, 1024, |_, _| Ok(None))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)), "{err:?}");
    }

    #[test]
    fn resolve_shared_messages_propagates_checksum_and_eof_errors() {
        let mut corrupt = build_v2_header(0x00, &[(0x0D, 0, b"ok")], None, None);
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;

        let mut hdr = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Shared(SharedMessage::SharedInOhdr {
                message_type: crate::messages::MSG_COMMENT,
                address: 0,
            })],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        assert!(matches!(
            hdr.resolve_shared_messages(&corrupt, 8, 8),
            Err(Error::ChecksumMismatch { .. })
        ));

        let storage = BytesStorage::new(corrupt);
        let mut hdr_storage = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Shared(SharedMessage::SharedInOhdr {
                message_type: crate::messages::MSG_COMMENT,
                address: 0,
            })],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        assert!(matches!(
            hdr_storage
                .resolve_shared_messages_storage_with_sohm(&storage, 8, 8, 1024, |_, _| Ok(None)),
            Err(Error::ChecksumMismatch { .. })
        ));

        let mut hdr_eof = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Shared(SharedMessage::SharedInOhdr {
                message_type: crate::messages::MSG_COMMENT,
                address: 4096,
            })],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        assert!(matches!(
            hdr_eof.resolve_shared_messages(&[], 8, 8),
            Err(Error::UnexpectedEof { .. })
        ));
        let mut hdr_eof_storage = ObjectHeader {
            version: 2,
            messages: vec![HdfMessage::Shared(SharedMessage::SharedInOhdr {
                message_type: crate::messages::MSG_COMMENT,
                address: 4096,
            })],
            reference_count: 0,
            modification_time: None,
            datatype_bit_layout: None,
        };
        assert!(matches!(
            hdr_eof_storage.resolve_shared_messages_storage_with_sohm(
                &storage,
                8,
                8,
                1024,
                |_, _| Ok(None)
            ),
            Err(Error::UnexpectedEof { .. })
        ));
    }

    #[test]
    fn v1_and_v2_continuations_traverse_in_fifo_order() {
        // v1: main header lists continuation A (0x0D "A") then B (0x0D "B").
        let make_v1_msg = |type_id: u16, payload: &[u8]| {
            let mut m = Vec::new();
            m.extend_from_slice(&type_id.to_le_bytes());
            m.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            m.push(0);
            m.extend_from_slice(&[0u8; 3]);
            m.extend_from_slice(payload);
            m
        };
        let chunk_a = make_v1_msg(0x0D, b"A");
        let chunk_b = make_v1_msg(0x0D, b"B");
        let main_len = 16 + 2 * (8 + 16);
        let addr_a = main_len as u64;
        let addr_b = addr_a + chunk_a.len() as u64;
        let mut p_a = Vec::new();
        p_a.extend_from_slice(&addr_a.to_le_bytes());
        p_a.extend_from_slice(&(chunk_a.len() as u64).to_le_bytes());
        let mut p_b = Vec::new();
        p_b.extend_from_slice(&addr_b.to_le_bytes());
        p_b.extend_from_slice(&(chunk_b.len() as u64).to_le_bytes());
        let mut v1_file = build_v1_header(
            &[
                (MSG_TYPE_CONTINUATION, 0, &p_a),
                (MSG_TYPE_CONTINUATION, 0, &p_b),
            ],
            1,
        );
        v1_file.extend_from_slice(&chunk_a);
        v1_file.extend_from_slice(&chunk_b);
        let comments = |hdr: ObjectHeader| -> Vec<String> {
            hdr.messages
                .into_iter()
                .filter_map(|m| match m {
                    HdfMessage::Comment(s) => Some(s),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            comments(ObjectHeader::parse_at(&v1_file, 0, 8, 8).unwrap()),
            vec!["A", "B"]
        );
        let v1_storage = BytesStorage::new(v1_file);
        assert_eq!(
            comments(ObjectHeader::parse_at_storage(&v1_storage, 0, 8, 8).unwrap()),
            vec!["A", "B"]
        );

        // v2: main OHDR lists continuation A (0x0D "A") then B (0x0D "B").
        let ochk_a = build_v2_ochk(&[(0x0D, 0, b"A")], false);
        let ochk_b = build_v2_ochk(&[(0x0D, 0, b"B")], false);
        let ohdr_len = 4 + 1 + 1 + 1 + 2 * (4 + 16) + 4;
        let v2_addr_a = ohdr_len as u64;
        let v2_addr_b = v2_addr_a + ochk_a.len() as u64;
        let mut vp_a = Vec::new();
        vp_a.extend_from_slice(&v2_addr_a.to_le_bytes());
        vp_a.extend_from_slice(&(ochk_a.len() as u64).to_le_bytes());
        let mut vp_b = Vec::new();
        vp_b.extend_from_slice(&v2_addr_b.to_le_bytes());
        vp_b.extend_from_slice(&(ochk_b.len() as u64).to_le_bytes());
        let mut v2_file = build_v2_header(0x00, &[(0x10, 0, &vp_a), (0x10, 0, &vp_b)], None, None);
        v2_file.extend_from_slice(&ochk_a);
        v2_file.extend_from_slice(&ochk_b);
        assert_eq!(
            comments(ObjectHeader::parse_at(&v2_file, 0, 8, 8).unwrap()),
            vec!["A", "B"]
        );
        let v2_storage = BytesStorage::new(v2_file);
        assert_eq!(
            comments(ObjectHeader::parse_at_storage(&v2_storage, 0, 8, 8).unwrap()),
            vec!["A", "B"]
        );
    }

    #[test]
    fn resolve_shared_messages_resolves_attribute_refs() {
        let mut u32_dt = Vec::new();
        u32_dt.extend_from_slice(&(0x01u32 << 4).to_le_bytes());
        u32_dt.extend_from_slice(&4u32.to_le_bytes());
        u32_dt.extend_from_slice(&0u16.to_le_bytes());
        u32_dt.extend_from_slice(&32u16.to_le_bytes());
        let target_ohdr = build_v2_header(
            0x00,
            &[(crate::messages::MSG_DATATYPE as u8, 0, &u32_dt)],
            None,
            None,
        );

        let mut attr_payload = vec![2u8, 0x01]; // v2, shared datatype
        attr_payload.extend_from_slice(&2u16.to_le_bytes()); // name_size
        attr_payload.extend_from_slice(&10u16.to_le_bytes()); // shared dt v2 len
        attr_payload.extend_from_slice(&4u16.to_le_bytes()); // scalar ds len
        attr_payload.extend_from_slice(b"a\0");
        attr_payload.extend_from_slice(&[2u8, 2]);
        attr_payload.extend_from_slice(&0u64.to_le_bytes()); // committed OHDR at offset 0
        attr_payload.extend_from_slice(&[2u8, 0, 0, 0]); // scalar v2
        attr_payload.extend_from_slice(&42u32.to_le_bytes());

        let mut file = target_ohdr.clone();
        let src_addr = file.len() as u64;
        let src_ohdr = build_v2_header(
            0x00,
            &[(crate::messages::MSG_ATTRIBUTE as u8, 0, &attr_payload)],
            None,
            None,
        );
        file.extend_from_slice(&src_ohdr);

        let mut hdr = ObjectHeader::parse_at(&file, src_addr, 8, 8).unwrap();
        hdr.resolve_shared_messages(&file, 8, 8).unwrap();
        let HdfMessage::Attribute(attr) = &hdr.messages[0] else {
            panic!("expected Attribute");
        };
        assert!(!attr.has_pending_shared());
        assert!(matches!(
            attr.datatype,
            crate::messages::datatype::Datatype::FixedPoint { size: 4, .. }
        ));
        assert_eq!(attr.raw_data, 42u32.to_le_bytes());
    }

    #[test]
    fn storage_peek_parses_v1_and_v2_in_single_read_and_respects_budget() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

        struct CountingStorage {
            inner: BytesStorage,
            reads: AtomicUsize,
            max_end: AtomicU64,
            allow_peek: bool,
        }
        impl Storage for CountingStorage {
            fn len(&self) -> u64 {
                self.inner.len()
            }
            fn supports_speculative_peek(&self) -> bool {
                self.allow_peek
            }
            fn read_range(&self, offset: u64, len: usize) -> Result<crate::storage::StorageBuffer> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                self.max_end
                    .fetch_max(offset.saturating_add(len as u64), Ordering::SeqCst);
                self.inner.read_range(offset, len)
            }
        }

        // Small v2 header followed by a large unparsed tail (8 KiB).
        let p1 = [0xAAu8; 8];
        let mut v2_data = build_v2_header(0x00, &[(0xA0, 0, &p1)], None, None);
        let exact_v2_len = v2_data.len();
        v2_data.resize(exact_v2_len + 8192, 0x55);
        let v2_storage = CountingStorage {
            inner: BytesStorage::new(v2_data.clone()),
            reads: AtomicUsize::new(0),
            max_end: AtomicU64::new(0),
            allow_peek: true,
        };
        // Exact budget must succeed even though the peek reads past exact_v2_len,
        // and parsing must complete in a single storage.read_range call.
        let hdr =
            ObjectHeader::parse_at_storage_with_limit(&v2_storage, 0, 8, 8, exact_v2_len).unwrap();
        assert_eq!(hdr.version, 2);
        assert_eq!(v2_storage.reads.load(Ordering::SeqCst), 1);

        // When speculative peeking is disabled, zero bytes past exact_v2_len are read.
        let exact_storage = CountingStorage {
            inner: BytesStorage::new(v2_data),
            reads: AtomicUsize::new(0),
            max_end: AtomicU64::new(0),
            allow_peek: false,
        };
        let hdr_exact =
            ObjectHeader::parse_at_storage_with_limit(&exact_storage, 0, 8, 8, exact_v2_len)
                .unwrap();
        assert_eq!(hdr_exact.version, 2);
        assert_eq!(
            exact_storage.max_end.load(Ordering::SeqCst),
            exact_v2_len as u64
        );

        // One byte below exact budget must fail with ResourceLimit.
        let err = ObjectHeader::parse_at_storage_with_limit(&v2_storage, 0, 8, 8, exact_v2_len - 1)
            .unwrap_err();
        assert!(matches!(err, Error::ResourceLimit(_)));

        // Small v1 header followed by an unparsed tail.
        let mut v1_data = build_v1_header(&[(0x000D, 0, b"hi\0\0\0\0\0\0")], 1);
        let exact_v1_len = v1_data.len();
        v1_data.resize(exact_v1_len + 8192, 0x44);
        let v1_storage = CountingStorage {
            inner: BytesStorage::new(v1_data),
            reads: AtomicUsize::new(0),
            max_end: AtomicU64::new(0),
            allow_peek: true,
        };
        let hdr1 =
            ObjectHeader::parse_at_storage_with_limit(&v1_storage, 0, 8, 8, exact_v1_len).unwrap();
        assert_eq!(hdr1.version, 1);
        assert_eq!(v1_storage.reads.load(Ordering::SeqCst), 1);

        // Large v2 header exceeding DEFAULT_OBJECT_HEADER_PEEK_BYTES falls back cleanly.
        let big_payload = vec![0xBBu8; DEFAULT_OBJECT_HEADER_PEEK_BYTES + 256];
        let big_v2 = build_v2_header(0x01, &[(0xA1, 0, &big_payload)], None, None);
        let big_len = big_v2.len();
        let big_storage = CountingStorage {
            inner: BytesStorage::new(big_v2),
            reads: AtomicUsize::new(0),
            max_end: AtomicU64::new(0),
            allow_peek: true,
        };
        let hdr_big =
            ObjectHeader::parse_at_storage_with_limit(&big_storage, 0, 8, 8, big_len).unwrap();
        assert_eq!(hdr_big.version, 2);
        assert_eq!(big_storage.reads.load(Ordering::SeqCst), 2);
    }
}
