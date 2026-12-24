use hdf5_core::{SecurityLimits, SecurityState};

use crate::checksum::jenkins_lookup3;
use crate::error::{Error, Result};
use crate::filters::FilterRegistry;
use crate::fractal_heap::{FractalHeap, FractalHeapDirectBlockCache};
use crate::global_heap::{GlobalHeapCollection, GlobalHeapObject};
use crate::io::Cursor;
use crate::messages::attribute::AttributeMessage;
use crate::messages::attribute_info::AttributeInfoMessage;
use crate::messages::dataspace::DataspaceType;
use crate::messages::datatype::{Datatype, StringEncoding, StringPadding, StringSize, VarLenKind};
use crate::messages::HdfMessage;
use crate::object_header::ObjectHeader;
use crate::storage::Storage;
use crate::{btree_v2, messages, FileContext};

fn checked_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::InvalidData(format!(
            "{context} value {value} exceeds platform usize capacity"
        ))
    })
}

/// A parsed, high-level HDF5 attribute.
#[derive(Debug, Clone)]
pub struct Attribute {
    pub name: String,
    pub datatype: Datatype,
    pub shape: Vec<u64>,
    pub raw_data: Vec<u8>,
    pub decoded_strings: Option<Vec<String>>,
}

impl Attribute {
    /// Create from a parsed attribute message.
    pub fn from_message(msg: AttributeMessage) -> Self {
        Self::from_message_with_context(msg, None, 0)
    }

    /// Create from a parsed attribute message with optional file context for
    /// resolving variable-length byte attributes stored in the global heap.
    ///
    /// Assumes `length_size == offset_size`; use
    /// [`Attribute::from_message_with_sizes`] when they may differ.
    pub fn from_message_with_context(
        msg: AttributeMessage,
        file_data: Option<&[u8]>,
        offset_size: u8,
    ) -> Self {
        Self::from_message_with_sizes(msg, file_data, offset_size, offset_size)
    }

    /// Like [`Attribute::from_message_with_context`] with an explicit
    /// `length_size` for parsing global heap collections.
    pub fn from_message_with_sizes(
        msg: AttributeMessage,
        file_data: Option<&[u8]>,
        offset_size: u8,
        length_size: u8,
    ) -> Self {
        Self::from_message_with_sizes_and_limits(
            msg,
            file_data,
            offset_size,
            length_size,
            &SecurityLimits::default(),
        )
    }

    /// Like [`Attribute::from_message_with_sizes`] while enforcing `limits`
    /// on variable-length element counts, string sizes, and cumulative decoded bytes.
    pub fn from_message_with_sizes_and_limits(
        msg: AttributeMessage,
        file_data: Option<&[u8]>,
        offset_size: u8,
        length_size: u8,
        limits: &SecurityLimits,
    ) -> Self {
        let shape = match msg.dataspace.dataspace_type {
            DataspaceType::Scalar => vec![],
            DataspaceType::Null => vec![0],
            DataspaceType::Simple => msg.dataspace.dims.clone(),
        };
        let state = SecurityState::new();
        let decoded_strings = file_data.and_then(|file_data| {
            decoded_vlen_strings(
                &msg.datatype,
                &msg.raw_data,
                file_data,
                offset_size,
                length_size,
                msg.dataspace.num_elements().ok()?,
                limits,
                &state,
            )
        });
        let raw_data = if let (Some(file_data), Datatype::VarLen { base, kind, .. }) =
            (file_data, &msg.datatype)
        {
            if *kind == VarLenKind::String && is_byte_vlen(base) && shape.is_empty() {
                resolve_vlen_bytes(
                    &msg.raw_data,
                    file_data,
                    offset_size,
                    length_size,
                    limits,
                    &state,
                )
                .unwrap_or_else(|| msg.raw_data.clone())
            } else {
                msg.raw_data.clone()
            }
        } else {
            msg.raw_data.clone()
        };
        Attribute {
            name: msg.name,
            datatype: msg.datatype,
            shape,
            raw_data,
            decoded_strings,
        }
    }

    /// Total number of elements.
    pub fn num_elements(&self) -> Result<u64> {
        if self.shape.is_empty() {
            Ok(1) // scalar
        } else {
            self.shape.iter().try_fold(1u64, |acc, &dim| {
                acc.checked_mul(dim).ok_or_else(|| {
                    Error::InvalidData("attribute element count overflows u64".to_string())
                })
            })
        }
    }

    /// Read the attribute value as a scalar of the given type.
    pub fn read_scalar<T: crate::datatype_api::H5Type>(&self) -> Result<T> {
        T::from_bytes(&self.raw_data, &self.datatype)
    }

    /// Refuse a declared element count the stored payload cannot hold.
    fn check_payload(&self, n: usize, elem_size: usize) -> Result<()> {
        let needed = n.checked_mul(elem_size);
        if n > 0 && (elem_size == 0 || needed.is_none_or(|bytes| bytes > self.raw_data.len())) {
            return Err(Error::InvalidData(format!(
                "attribute '{}' declares {n} elements of {elem_size} bytes but holds {} bytes",
                self.name,
                self.raw_data.len()
            )));
        }
        Ok(())
    }

    /// Read the attribute as a 1-D vector of the given type.
    pub fn read_1d<T: crate::datatype_api::H5Type>(&self) -> Result<Vec<T>> {
        let elem_size = T::element_size(&self.datatype);
        let n = checked_usize(self.num_elements()?, "attribute element count")?;
        // The dataspace and datatype come from the file: a zero-size datatype
        // lets the element count reach 2^62 with no data. Size the result
        // from bytes actually present, never from the declared count alone.
        self.check_payload(n, elem_size)?;
        let mut result = Vec::with_capacity(n);
        for i in 0..n {
            let start = i * elem_size;
            let end = start + elem_size;
            if end > self.raw_data.len() {
                return Err(Error::InvalidData(format!(
                    "attribute data too short: need {} bytes, have {}",
                    end,
                    self.raw_data.len()
                )));
            }
            result.push(T::from_bytes(&self.raw_data[start..end], &self.datatype)?);
        }
        Ok(result)
    }

    /// Read the attribute as a string (for string-typed attributes).
    ///
    /// For variable-length strings, use `read_vlen_string()` with the file data
    /// and offset_size — this method will return an error directing you there.
    pub fn read_string(&self) -> Result<String> {
        if let Some(strings) = &self.decoded_strings {
            return match strings.len() {
                1 => Ok(strings[0].clone()),
                0 => Err(Error::InvalidData(format!(
                    "attribute '{}' contains no string elements",
                    self.name
                ))),
                count => Err(Error::InvalidData(format!(
                    "attribute '{}' contains {count} string elements; use read_strings()",
                    self.name
                ))),
            };
        }
        match &self.datatype {
            Datatype::VarLen {
                base,
                kind: VarLenKind::String,
                ..
            } if is_byte_vlen(base) => decode_varlen_byte_string(&self.raw_data),
            Datatype::String {
                size,
                encoding,
                padding,
            } => match size {
                StringSize::Fixed(len) => {
                    let len = *len as usize;
                    let bytes = if self.raw_data.len() < len {
                        &self.raw_data
                    } else {
                        &self.raw_data[..len]
                    };
                    decode_string(bytes, *padding, *encoding)
                }
                StringSize::Variable => {
                    // For inline vlen strings in attributes, try direct decode.
                    // If it looks like a global heap reference (>= 12 bytes for
                    // seq_len + addr + index), suggest read_vlen_string instead.
                    if self.raw_data.len() >= 12 {
                        // Try to decode directly first — some files inline the string
                        let trimmed = match padding {
                            StringPadding::NullTerminate => {
                                let end = self
                                    .raw_data
                                    .iter()
                                    .position(|&b| b == 0)
                                    .unwrap_or(self.raw_data.len());
                                &self.raw_data[..end]
                            }
                            _ => &self.raw_data,
                        };
                        if let Ok(s) = String::from_utf8(trimmed.to_vec()) {
                            if s.chars()
                                .all(|c| !c.is_control() || c == '\n' || c == '\r' || c == '\t')
                            {
                                return Ok(s);
                            }
                        }
                    }
                    decode_string(&self.raw_data, *padding, *encoding)
                }
            },
            _ => Err(Error::TypeMismatch {
                expected: "String".into(),
                actual: format!("{:?}", self.datatype),
            }),
        }
    }

    /// Read a variable-length string attribute from the global heap.
    ///
    /// Variable-length strings in HDF5 are stored as references into a global
    /// heap collection. Each reference is: `seq_len(u32) + heap_addr(offset_size) + index(u32)`.
    ///
    /// Assumes `length_size == offset_size`; see
    /// [`Attribute::read_vlen_string_with_sizes`].
    pub fn read_vlen_string(&self, file_data: &[u8], offset_size: u8) -> Result<String> {
        self.read_vlen_string_with_sizes(file_data, offset_size, offset_size)
    }

    /// Like [`Attribute::read_vlen_string`] with an explicit `length_size`.
    pub fn read_vlen_string_with_sizes(
        &self,
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<String> {
        if let Some(strings) = &self.decoded_strings {
            return match strings.len() {
                1 => Ok(strings[0].clone()),
                0 => Err(Error::InvalidData(format!(
                    "attribute '{}' contains no string elements",
                    self.name
                ))),
                count => Err(Error::InvalidData(format!(
                    "attribute '{}' contains {count} string elements; use read_vlen_strings()",
                    self.name
                ))),
            };
        }
        match &self.datatype {
            Datatype::String {
                size: StringSize::Variable,
                encoding,
                padding,
            } => {
                let ref_size = 4 + offset_size as usize + 4; // seq_len + addr + index
                if self.raw_data.len() < ref_size {
                    // Fallback: try direct decode
                    return decode_string(&self.raw_data, *padding, *encoding);
                }
                let bytes = read_one_vlen_string(
                    &self.raw_data,
                    0,
                    file_data,
                    offset_size,
                    length_size,
                    *padding,
                    *encoding,
                )?;
                Ok(bytes)
            }
            Datatype::String {
                size: StringSize::Fixed(_),
                ..
            } => self.read_string(),
            _ => Err(Error::TypeMismatch {
                expected: "String".into(),
                actual: format!("{:?}", self.datatype),
            }),
        }
    }

    /// Read an array of variable-length strings from the global heap.
    ///
    /// Assumes `length_size == offset_size`; see
    /// [`Attribute::read_vlen_strings_with_sizes`].
    pub fn read_vlen_strings(&self, file_data: &[u8], offset_size: u8) -> Result<Vec<String>> {
        self.read_vlen_strings_with_sizes(file_data, offset_size, offset_size)
    }

    /// Like [`Attribute::read_vlen_strings`] with an explicit `length_size`.
    pub fn read_vlen_strings_with_sizes(
        &self,
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<String>> {
        if let Some(strings) = &self.decoded_strings {
            return Ok(strings.clone());
        }
        match &self.datatype {
            Datatype::String {
                size: StringSize::Variable,
                encoding,
                padding,
            } => {
                let ref_size = 4 + offset_size as usize + 4;
                let n = checked_usize(self.num_elements()?, "attribute string element count")?;
                // Elements past the payload are not read, so never reserve them.
                let mut result = Vec::with_capacity(n.min(self.raw_data.len() / ref_size));
                for i in 0..n {
                    let offset = i * ref_size;
                    if offset + ref_size > self.raw_data.len() {
                        break;
                    }
                    result.push(read_one_vlen_string(
                        &self.raw_data,
                        offset,
                        file_data,
                        offset_size,
                        length_size,
                        *padding,
                        *encoding,
                    )?);
                }
                Ok(result)
            }
            Datatype::String {
                size: StringSize::Fixed(_),
                ..
            } => self.read_strings(),
            _ => Err(Error::TypeMismatch {
                expected: "String array".into(),
                actual: format!("{:?}", self.datatype),
            }),
        }
    }

    /// Read the attribute as a vector of strings.
    pub fn read_strings(&self) -> Result<Vec<String>> {
        if let Some(strings) = &self.decoded_strings {
            return Ok(strings.clone());
        }
        match &self.datatype {
            Datatype::String {
                size: StringSize::Fixed(len),
                encoding,
                padding,
            } => {
                let len = *len as usize;
                let n = checked_usize(self.num_elements()?, "attribute string element count")?;
                if len == 0 && n > 0 {
                    return Err(Error::InvalidData(format!(
                        "fixed-length string attribute '{}' has zero width",
                        self.name
                    )));
                }
                // Elements past the payload are not read, so never reserve them.
                let mut result =
                    Vec::with_capacity(n.min(self.raw_data.len().div_ceil(len.max(1))));
                for i in 0..n {
                    let start = i * len;
                    let end = (start + len).min(self.raw_data.len());
                    if start >= self.raw_data.len() {
                        break;
                    }
                    result.push(decode_string(
                        &self.raw_data[start..end],
                        *padding,
                        *encoding,
                    )?);
                }
                Ok(result)
            }
            _ => Err(Error::TypeMismatch {
                expected: "String array".into(),
                actual: format!("{:?}", self.datatype),
            }),
        }
    }

    /// Read an attribute as f64 (with automatic promotion from f16/bf16/f32 and int types).
    pub fn read_as_f64(&self) -> Result<f64> {
        match &self.datatype {
            Datatype::FloatingPoint { size: 2 | 4, .. } | Datatype::BFloat16 { .. } => {
                let v = self.read_scalar::<f32>()?;
                Ok(v as f64)
            }
            Datatype::FloatingPoint { size: 8, .. } => self.read_scalar::<f64>(),
            Datatype::FloatingPoint { size, .. } => Err(Error::TypeMismatch {
                expected: "f16, bf16, f32 or f64".into(),
                actual: format!("FloatingPoint(size={})", size),
            }),
            Datatype::FixedPoint { size, signed, .. } => {
                let val = match (size, signed) {
                    (1, true) => self.read_scalar::<i8>()? as f64,
                    (1, false) => self.read_scalar::<u8>()? as f64,
                    (2, true) => self.read_scalar::<i16>()? as f64,
                    (2, false) => self.read_scalar::<u16>()? as f64,
                    (4, true) => self.read_scalar::<i32>()? as f64,
                    (4, false) => self.read_scalar::<u32>()? as f64,
                    (8, true) => self.read_scalar::<i64>()? as f64,
                    (8, false) => self.read_scalar::<u64>()? as f64,
                    _ => {
                        return Err(Error::TypeMismatch {
                            expected: "numeric".into(),
                            actual: format!("FixedPoint(size={})", size),
                        })
                    }
                };
                Ok(val)
            }
            _ => Err(Error::TypeMismatch {
                expected: "numeric".into(),
                actual: format!("{:?}", self.datatype),
            }),
        }
    }
}

/// An attribute message together with the exact bytes of its datatype.
///
/// The value is kept as stored: nothing is decoded, and variable-length
/// values stay global heap references. [`RawAttribute::raw_datatype`] is the
/// datatype encoding before parsing normalizes it (padding and reserved
/// bits, compound member layout).
#[derive(Debug, Clone)]
pub struct RawAttribute {
    message: AttributeMessage,
    raw_datatype: Vec<u8>,
}

impl RawAttribute {
    /// The parsed attribute message.
    pub fn message(&self) -> &AttributeMessage {
        &self.message
    }

    /// The attribute's name.
    pub fn name(&self) -> &str {
        &self.message.name
    }

    /// The exact bytes of the attribute's datatype, as stored.
    pub fn raw_datatype(&self) -> &[u8] {
        &self.raw_datatype
    }

    /// The parsed message and the datatype bytes.
    pub fn into_parts(self) -> (AttributeMessage, Vec<u8>) {
        (self.message, self.raw_datatype)
    }
}

fn datatype_matches(raw: &[u8], datatype: &Datatype) -> bool {
    messages::datatype::parse(&mut Cursor::new(raw), raw.len())
        .is_ok_and(|parsed| parsed.datatype == *datatype)
}

/// The attributes of the object whose header is at `address`, each with the
/// exact bytes of its datatype. The header is parsed again inside a capture.
pub(crate) fn collect_raw_attributes(
    context: &crate::FileContext,
    address: u64,
) -> Result<Vec<RawAttribute>> {
    let (header, captured) = context.parse_header_capturing(address)?;
    let mut raw = captured.attributes;
    let capture = messages::RawCapture::start();
    let attributes = collect_attribute_messages_storage(
        &header,
        context.storage.as_ref(),
        context.superblock.offset_size,
        context.superblock.length_size,
        Some(context.filter_registry.as_ref()),
        context.security_limits.max_attrs_per_object,
        context.max_object_header_bytes,
        Some((&context.security_limits, context.security_state.as_ref())),
        |heap_id, msg_type| context.resolve_sohm_message(heap_id, msg_type),
    )?;
    raw.extend(capture.finish().attributes);

    let mut used = vec![false; raw.len()];
    let mut result = Vec::with_capacity(attributes.len());
    for message in attributes {
        let found = raw.iter().enumerate().position(|(i, (name, bytes))| {
            !used[i] && *name == message.name && datatype_matches(bytes, &message.datatype)
        });
        let Some(i) = found else {
            return Err(Error::InvalidData(format!(
                "datatype bytes of attribute '{}' not found",
                message.name
            )));
        };
        used[i] = true;
        result.push(RawAttribute {
            raw_datatype: std::mem::take(&mut raw[i].1),
            message,
        });
    }
    Ok(result)
}

#[expect(
    clippy::too_many_arguments,
    reason = "collects compact and dense attributes with shared-message and security resolution"
)]
pub(crate) fn collect_attribute_messages_storage<F>(
    header: &ObjectHeader,
    storage: &dyn Storage,
    offset_size: u8,
    length_size: u8,
    filter_registry: Option<&FilterRegistry>,
    max_attrs: usize,
    max_header_bytes: usize,
    security: Option<(&SecurityLimits, &SecurityState)>,
    mut resolve_sohm: F,
) -> Result<Vec<AttributeMessage>>
where
    F: FnMut(&[u8], u16) -> Result<Option<(HdfMessage, Option<messages::datatype::BitLayoutTree>)>>,
{
    let mut attributes = Vec::new();
    let mut attribute_info = None;

    for msg in &header.messages {
        match msg {
            HdfMessage::Attribute(attr) => {
                if attributes.len() >= max_attrs {
                    return Err(Error::ResourceLimit(format!(
                        "object attribute count exceeds max_attrs_per_object ({max_attrs})"
                    )));
                }
                attributes.push(attr.clone());
            }
            HdfMessage::AttributeInfo(info) => attribute_info = Some(info.clone()),
            _ => {}
        }
    }

    if let Some(info) = attribute_info {
        let remaining = max_attrs.saturating_sub(attributes.len());
        attributes.extend(load_dense_attribute_messages_storage(
            &info,
            storage,
            offset_size,
            length_size,
            filter_registry,
            remaining,
            max_attrs,
            max_header_bytes,
            security,
            &mut resolve_sohm,
        )?);
    }

    Ok(attributes)
}

#[expect(
    clippy::too_many_arguments,
    reason = "loads dense attributes from fractal heap with shared-message and security resolution"
)]
fn load_dense_attribute_messages_storage<F>(
    info: &AttributeInfoMessage,
    storage: &dyn Storage,
    offset_size: u8,
    length_size: u8,
    filter_registry: Option<&FilterRegistry>,
    remaining_attrs: usize,
    total_limit: usize,
    max_header_bytes: usize,
    security: Option<(&SecurityLimits, &SecurityState)>,
    resolve_sohm: &mut F,
) -> Result<Vec<AttributeMessage>>
where
    F: FnMut(&[u8], u16) -> Result<Option<(HdfMessage, Option<messages::datatype::BitLayoutTree>)>>,
{
    if Cursor::is_undefined_offset(info.fractal_heap_address, offset_size) {
        return Ok(Vec::new());
    }

    let heap = FractalHeap::parse_at_storage(
        storage,
        info.fractal_heap_address,
        offset_size,
        length_size,
    )?;

    let records =
        load_dense_attribute_records_storage(info, storage, offset_size, length_size, false)?;
    if records.len() > remaining_attrs {
        return Err(Error::ResourceLimit(format!(
            "object dense attribute count exceeds max_attrs_per_object ({total_limit})"
        )));
    }

    let mut attributes = Vec::with_capacity(records.len());
    let mut direct_block_cache = FractalHeapDirectBlockCache::default();
    for record in records {
        let heap_id = match record {
            btree_v2::BTreeV2Record::AttributeNameHash { heap_id, .. }
            | btree_v2::BTreeV2Record::AttributeCreationOrder { heap_id, .. } => heap_id,
            _ => continue,
        };

        let managed_bytes = heap.get_object_storage_cached_with_security(
            &heap_id,
            storage,
            offset_size,
            length_size,
            &mut direct_block_cache,
            filter_registry,
            security,
        )?;

        let mut attr_cursor = Cursor::new(&managed_bytes);
        let mut attr = messages::attribute::parse(
            &mut attr_cursor,
            offset_size,
            length_size,
            managed_bytes.len(),
        )?;
        if attr.has_pending_shared() {
            ObjectHeader::resolve_attribute_shared(&mut attr, &mut |shared| {
                ObjectHeader::resolve_one_shared_storage(
                    shared,
                    storage,
                    offset_size,
                    length_size,
                    max_header_bytes,
                    resolve_sohm,
                )
            })?;
        }
        attributes.push(attr);
    }

    Ok(attributes)
}

/// Check whether an object header (compact messages or dense attribute storage)
/// contains an attribute with the given `name`, without decoding attribute
/// payloads or allocating a full `Vec<Attribute>`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors collect_attribute_messages_storage for parity across compact and dense storage"
)]
pub(crate) fn has_attribute_storage(
    header: &ObjectHeader,
    name: &str,
    storage: &dyn Storage,
    offset_size: u8,
    length_size: u8,
    filter_registry: Option<&FilterRegistry>,
    max_attrs: usize,
    security: Option<(&SecurityLimits, &SecurityState)>,
) -> Result<bool> {
    let mut compact_count = 0usize;
    let mut attribute_info: Option<&AttributeInfoMessage> = None;

    for msg in &header.messages {
        match msg {
            HdfMessage::Attribute(attr) => {
                if compact_count >= max_attrs {
                    return Err(Error::ResourceLimit(format!(
                        "object attribute count exceeds max_attrs_per_object ({max_attrs})"
                    )));
                }
                compact_count += 1;
                if attr.name == name {
                    return Ok(true);
                }
            }
            HdfMessage::AttributeInfo(info) => attribute_info = Some(info),
            _ => {}
        }
    }

    let Some(info) = attribute_info else {
        return Ok(false);
    };
    if Cursor::is_undefined_offset(info.fractal_heap_address, offset_size) {
        return Ok(false);
    }

    let remaining = max_attrs.saturating_sub(compact_count);
    let target_hash = jenkins_lookup3(name.as_bytes());
    let records =
        load_dense_attribute_records_storage(info, storage, offset_size, length_size, true)?;
    if records.len() > remaining {
        return Err(Error::ResourceLimit(format!(
            "object dense attribute count exceeds max_attrs_per_object ({max_attrs})"
        )));
    }

    let mut candidate_heap_ids: Vec<&[u8]> = Vec::new();
    for record in &records {
        match record {
            btree_v2::BTreeV2Record::AttributeNameHash { hash, heap_id, .. } => {
                if *hash == target_hash {
                    candidate_heap_ids.push(heap_id.as_slice());
                }
            }
            btree_v2::BTreeV2Record::AttributeCreationOrder { heap_id, .. } => {
                candidate_heap_ids.push(heap_id.as_slice());
            }
            _ => {}
        }
    }

    if candidate_heap_ids.is_empty() {
        return Ok(false);
    }

    let heap = FractalHeap::parse_at_storage(
        storage,
        info.fractal_heap_address,
        offset_size,
        length_size,
    )?;
    let mut direct_block_cache = FractalHeapDirectBlockCache::default();
    for heap_id in candidate_heap_ids {
        let managed_bytes = heap.get_object_storage_cached_with_security(
            heap_id,
            storage,
            offset_size,
            length_size,
            &mut direct_block_cache,
            filter_registry,
            security,
        )?;
        let mut attr_cursor = Cursor::new(&managed_bytes);
        let attr = messages::attribute::parse(
            &mut attr_cursor,
            offset_size,
            length_size,
            managed_bytes.len(),
        )?;
        if attr.name == name {
            return Ok(true);
        }
    }

    Ok(false)
}

fn load_dense_attribute_records_storage(
    info: &AttributeInfoMessage,
    storage: &dyn Storage,
    offset_size: u8,
    length_size: u8,
    prefer_name_index: bool,
) -> Result<Vec<btree_v2::BTreeV2Record>> {
    let mut addrs = Vec::with_capacity(2);
    if prefer_name_index {
        // Prefer the name-hash B-tree so lookup only fetches fractal-heap
        // objects whose Jenkins lookup3 hash matches the target name.
        addrs.push(("name", info.btree_name_index_address));
        if let Some(creation_order_addr) = info.btree_creation_order_address {
            addrs.push(("creation-order", creation_order_addr));
        }
    } else {
        // Match compact-attribute and NetCDF enumeration order when the object
        // provides a creation-order index; the name index remains the fallback.
        if let Some(creation_order_addr) = info.btree_creation_order_address {
            addrs.push(("creation-order", creation_order_addr));
        }
        addrs.push(("name", info.btree_name_index_address));
    }

    let mut last_error = None;
    for (index_name, addr) in addrs {
        if Cursor::is_undefined_offset(addr, offset_size) {
            continue;
        }

        let header = match btree_v2::BTreeV2Header::parse_at_storage(
            storage,
            addr,
            offset_size,
            length_size,
        ) {
            Ok(header) => header,
            Err(err) => {
                last_error = Some(format!(
                    "failed to parse dense attribute {index_name} B-tree at {addr:#x}: {err}"
                ));
                continue;
            }
        };

        match btree_v2::collect_btree_v2_records_storage(
            storage,
            &header,
            offset_size,
            length_size,
            None,
            &[],
            None,
        ) {
            Ok(records) => return Ok(records),
            Err(err) => {
                last_error = Some(format!(
                    "failed to read dense attribute {index_name} B-tree at {addr:#x}: {err}"
                ));
            }
        }
    }

    if let Some(err) = last_error {
        Err(Error::InvalidData(format!(
            "failed to load dense attribute records: {err}"
        )))
    } else {
        Ok(Vec::new())
    }
}

fn vlen_ref_oob() -> Error {
    Error::InvalidData("variable-length reference offset out of bounds".to_string())
}

/// Global heap object indices are 16-bit; reject wider values instead of
/// silently aliasing them onto a different object.
fn vlen_object_index(raw: u32) -> Result<u16> {
    u16::try_from(raw)
        .map_err(|_| Error::InvalidData(format!("global heap object index {raw} exceeds 65535")))
}

/// Read one variable-length string from a vlen reference in raw_data.
fn slice_and_check_vlen_string<'a>(
    data: &'a [u8],
    seq_len: usize,
    limits: Option<(&SecurityLimits, &SecurityState)>,
) -> Result<&'a [u8]> {
    let slice = &data[..data.len().min(seq_len)];
    if let Some((limits, state)) = limits {
        if slice.len() > limits.max_string_bytes {
            return Err(Error::ResourceLimit(format!(
                "string attribute length {} exceeds max_string_bytes ({})",
                slice.len(),
                limits.max_string_bytes
            )));
        }
        state
            .try_reserve_alloc(slice.len(), limits)
            .map_err(Error::ResourceLimit)?;
    }
    Ok(slice)
}

#[expect(
    clippy::too_many_arguments,
    reason = "reads one vlen string from raw file bytes with optional security limits"
)]
fn read_one_vlen_string_with_limits(
    raw_data: &[u8],
    offset: usize,
    file_data: &[u8],
    offset_size: u8,
    length_size: u8,
    padding: StringPadding,
    encoding: StringEncoding,
    security: Option<(&SecurityLimits, &SecurityState)>,
) -> Result<String> {
    let mut cursor = Cursor::new(raw_data.get(offset..).ok_or_else(vlen_ref_oob)?);
    let seq_len = cursor.read_u32_le()? as usize;
    let heap_addr = cursor.read_offset(offset_size)?;
    let obj_index = vlen_object_index(cursor.read_u32_le()?)?;

    if Cursor::is_undefined_offset(heap_addr, offset_size) || obj_index == 0 {
        return Ok(String::new());
    }

    let mut heap_cursor = Cursor::new(file_data);
    heap_cursor.set_position(heap_addr);
    let collection = GlobalHeapCollection::parse(&mut heap_cursor, offset_size, length_size)?;

    match collection.get_object(obj_index) {
        Some(obj) => {
            let slice = slice_and_check_vlen_string(&obj.data, seq_len, security)?;
            decode_string(slice, padding, encoding)
        }
        None => Ok(String::new()),
    }
}

pub(crate) fn read_one_vlen_string(
    raw_data: &[u8],
    offset: usize,
    file_data: &[u8],
    offset_size: u8,
    length_size: u8,
    padding: StringPadding,
    encoding: StringEncoding,
) -> Result<String> {
    read_one_vlen_string_with_limits(
        raw_data,
        offset,
        file_data,
        offset_size,
        length_size,
        padding,
        encoding,
        None,
    )
}

pub(crate) fn read_one_vlen_string_storage(
    raw_data: &[u8],
    offset: usize,
    context: &FileContext,
    padding: StringPadding,
    encoding: StringEncoding,
) -> Result<String> {
    let offset_size = context.superblock.offset_size;
    let mut cursor = Cursor::new(raw_data.get(offset..).ok_or_else(vlen_ref_oob)?);
    let seq_len = cursor.read_u32_le()? as usize;
    let heap_addr = cursor.read_offset(offset_size)?;
    let obj_index = vlen_object_index(cursor.read_u32_le()?)?;

    if Cursor::is_undefined_offset(heap_addr, offset_size) || obj_index == 0 {
        return Ok(String::new());
    }

    let collection = context.global_heap(heap_addr)?;
    let data = &heap_object(&collection, heap_addr, obj_index)?.data;
    let slice = slice_and_check_vlen_string(
        data,
        seq_len,
        Some((&context.security_limits, context.security_state.as_ref())),
    )?;
    decode_string(slice, padding, encoding)
}

fn heap_object(
    collection: &GlobalHeapCollection,
    heap_addr: u64,
    obj_index: u16,
) -> Result<&GlobalHeapObject> {
    collection.get_object(obj_index).ok_or_else(|| {
        Error::InvalidData(format!(
            "variable-length data references missing object {obj_index} of the global heap \
             collection at {heap_addr:#x}"
        ))
    })
}

pub(crate) fn decoded_vlen_strings_storage(
    datatype: &Datatype,
    raw_data: &[u8],
    context: &FileContext,
    element_count: u64,
) -> Option<Vec<String>> {
    let (padding, encoding) = vlen_string_format(datatype)?;
    let ref_size = 4 + context.superblock.offset_size as usize + 4;
    let n = checked_usize(element_count, "attribute string element count").ok()?;
    if n > context.security_limits.max_vlen_elements {
        return None;
    }
    if raw_data.len() < n.checked_mul(ref_size)? {
        return None;
    }
    let mut result = Vec::with_capacity(n);
    for i in 0..n {
        result.push(
            read_one_vlen_string_storage(raw_data, i * ref_size, context, padding, encoding)
                .ok()?,
        );
    }
    Some(result)
}

#[expect(
    clippy::too_many_arguments,
    reason = "decodes vlen string attribute array while enforcing SecurityLimits"
)]
fn decoded_vlen_strings(
    datatype: &Datatype,
    raw_data: &[u8],
    file_data: &[u8],
    offset_size: u8,
    length_size: u8,
    element_count: u64,
    limits: &SecurityLimits,
    state: &SecurityState,
) -> Option<Vec<String>> {
    let (padding, encoding) = vlen_string_format(datatype)?;
    let ref_size = 4 + offset_size as usize + 4;
    let n = checked_usize(element_count, "attribute string element count").ok()?;
    if n > limits.max_vlen_elements {
        return None;
    }
    if raw_data.len() < n.checked_mul(ref_size)? {
        return None;
    }
    let mut result = Vec::with_capacity(n);
    for i in 0..n {
        result.push(
            read_one_vlen_string_with_limits(
                raw_data,
                i * ref_size,
                file_data,
                offset_size,
                length_size,
                padding,
                encoding,
                Some((limits, state)),
            )
            .ok()?,
        );
    }
    Some(result)
}

fn vlen_string_format(datatype: &Datatype) -> Option<(StringPadding, StringEncoding)> {
    match datatype {
        Datatype::String {
            size: StringSize::Variable,
            padding,
            encoding,
        } => Some((*padding, *encoding)),
        Datatype::VarLen {
            base,
            kind: VarLenKind::String,
            padding,
            encoding,
        } if is_byte_vlen(base) => Some((*padding, *encoding)),
        _ => None,
    }
}

/// Decode a byte slice into a String, handling padding and encoding.
///
/// HDF5 supports ASCII and UTF-8 string encodings. Both are valid UTF-8
/// (ASCII is a strict subset), so we decode uniformly via `from_utf8`.
pub(crate) fn decode_string(
    bytes: &[u8],
    padding: StringPadding,
    _encoding: StringEncoding,
) -> Result<String> {
    let trimmed = match padding {
        StringPadding::NullTerminate => {
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            &bytes[..end]
        }
        StringPadding::NullPad => {
            let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            &bytes[..end]
        }
        StringPadding::SpacePad => {
            let end = bytes.iter().rposition(|&b| b != b' ').map_or(0, |i| i + 1);
            &bytes[..end]
        }
    };

    String::from_utf8(trimmed.to_vec())
        .map_err(|e| Error::InvalidData(format!("invalid string data: {e}")))
}

fn is_byte_vlen(base: &Datatype) -> bool {
    base.is_vlen_string_base()
}

pub(crate) fn decode_varlen_byte_string(bytes: &[u8]) -> Result<String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8(bytes[..end].to_vec())
        .map_err(|e| Error::InvalidData(format!("invalid string data: {e}")))
}

pub(crate) fn resolve_vlen_bytes(
    raw_data: &[u8],
    file_data: &[u8],
    offset_size: u8,
    length_size: u8,
    limits: &SecurityLimits,
    state: &SecurityState,
) -> Option<Vec<u8>> {
    if raw_data.len() < 4 + offset_size as usize + 4 {
        return None;
    }

    let mut cursor = Cursor::new(raw_data);
    let seq_len = cursor.read_u32_le().ok()? as usize;
    let heap_addr = cursor.read_offset(offset_size).ok()?;
    let obj_index = vlen_object_index(cursor.read_u32_le().ok()?).ok()?;

    if Cursor::is_undefined_offset(heap_addr, offset_size) || obj_index == 0 {
        return Some(Vec::new());
    }

    let mut heap_cursor = Cursor::new(file_data);
    heap_cursor.set_position(heap_addr);
    let collection =
        GlobalHeapCollection::parse(&mut heap_cursor, offset_size, length_size).ok()?;
    let object = collection.get_object(obj_index)?;
    let slice = slice_and_check_vlen_string(&object.data, seq_len, Some((limits, state))).ok()?;
    Some(slice.to_vec())
}

pub(crate) fn resolve_vlen_bytes_storage(
    raw_data: &[u8],
    context: &FileContext,
) -> Result<Vec<u8>> {
    let offset_size = context.superblock.offset_size;
    let mut cursor = Cursor::new(raw_data);
    let seq_len = cursor.read_u32_le()? as usize;
    let heap_addr = cursor.read_offset(offset_size)?;
    let obj_index = vlen_object_index(cursor.read_u32_le()?)?;

    if Cursor::is_undefined_offset(heap_addr, offset_size) || obj_index == 0 {
        return Ok(Vec::new());
    }

    let collection = context.global_heap(heap_addr)?;
    let object = heap_object(&collection, heap_addr, obj_index)?;
    let out_len = object.data.len().min(seq_len);
    if out_len > context.security_limits.max_string_bytes {
        return Err(Error::ResourceLimit(format!(
            "vlen string length {out_len} exceeds max_string_bytes ({})",
            context.security_limits.max_string_bytes
        )));
    }
    context
        .security_state
        .try_reserve_alloc(out_len, &context.security_limits)
        .map_err(Error::ResourceLimit)?;
    Ok(object.data[..out_len].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ByteOrder;
    use crate::storage::BytesStorage;
    use std::f64::consts::PI;

    #[test]
    fn element_counts_beyond_the_payload_are_refused() {
        // 2^40 declared elements, 16 bytes stored: refused before reserving
        // space for the declared count.
        let attr = Attribute {
            name: "huge".to_string(),
            datatype: Datatype::FloatingPoint {
                size: 8,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![1 << 40],
            raw_data: vec![0; 16],
            decoded_strings: None,
        };
        assert!(matches!(attr.read_1d::<f64>(), Err(Error::InvalidData(_))));

        let attr = Attribute {
            name: "zero_width".to_string(),
            datatype: Datatype::String {
                size: StringSize::Fixed(0),
                encoding: StringEncoding::Ascii,
                padding: StringPadding::NullPad,
            },
            shape: vec![1 << 40],
            raw_data: Vec::new(),
            decoded_strings: None,
        };
        assert!(matches!(attr.read_strings(), Err(Error::InvalidData(_))));
    }

    #[test]
    fn scalar_f64_attribute() {
        let value: f64 = PI;
        let raw_data = value.to_le_bytes().to_vec();
        let attr = Attribute {
            name: "pi".to_string(),
            datatype: Datatype::FloatingPoint {
                size: 8,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![],
            raw_data,
            decoded_strings: None,
        };
        let val = attr.read_scalar::<f64>().unwrap();
        assert!((val - PI).abs() < 1e-10);
    }

    #[test]
    fn one_dimensional_i32_attribute() {
        let values = [1i32, 2, 3, 4];
        let mut raw_data = Vec::new();
        for v in &values {
            raw_data.extend_from_slice(&v.to_le_bytes());
        }
        let attr = Attribute {
            name: "data".to_string(),
            datatype: Datatype::FixedPoint {
                size: 4,
                signed: true,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![4],
            raw_data,
            decoded_strings: None,
        };
        let result = attr.read_1d::<i32>().unwrap();
        assert_eq!(result, vec![1, 2, 3, 4]);
    }

    #[test]
    fn string_attribute() {
        let attr = Attribute {
            name: "units".to_string(),
            datatype: Datatype::String {
                size: StringSize::Fixed(10),
                encoding: StringEncoding::Ascii,
                padding: StringPadding::NullPad,
            },
            shape: vec![],
            raw_data: b"meters\0\0\0\0".to_vec(),
            decoded_strings: None,
        };
        assert_eq!(attr.read_string().unwrap(), "meters");
    }

    #[test]
    fn varlen_byte_string_attribute() {
        let attr = Attribute {
            name: "name".to_string(),
            datatype: Datatype::VarLen {
                base: Box::new(Datatype::FixedPoint {
                    size: 1,
                    signed: false,
                    byte_order: ByteOrder::LittleEndian,
                }),
                kind: VarLenKind::String,
                encoding: StringEncoding::Utf8,
                padding: StringPadding::NullTerminate,
            },
            shape: vec![],
            raw_data: b"test_dataset".to_vec(),
            decoded_strings: None,
        };
        assert_eq!(attr.read_string().unwrap(), "test_dataset");
    }

    #[test]
    fn read_as_f64_from_int() {
        let raw_data = 42i32.to_le_bytes().to_vec();
        let attr = Attribute {
            name: "count".to_string(),
            datatype: Datatype::FixedPoint {
                size: 4,
                signed: true,
                byte_order: ByteOrder::LittleEndian,
            },
            shape: vec![],
            raw_data,
            decoded_strings: None,
        };
        let val = attr.read_as_f64().unwrap();
        assert!((val - 42.0).abs() < 1e-10);
    }

    #[test]
    fn dense_attribute_btree_errors_surface() {
        let info = AttributeInfoMessage {
            creation_order_tracked: false,
            creation_order_indexed: false,
            max_creation_index: None,
            fractal_heap_address: 0,
            btree_name_index_address: 0,
            btree_creation_order_address: None,
        };
        let storage = BytesStorage::new(Vec::new());

        let err = load_dense_attribute_records_storage(&info, &storage, 8, 8, false).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
        assert!(err.to_string().contains("dense attribute"));
        let err_name =
            load_dense_attribute_records_storage(&info, &storage, 8, 8, true).unwrap_err();
        assert!(matches!(err_name, Error::InvalidData(_)));
    }

    #[test]
    fn vlen_string_readers_slice_payload_to_seq_len_and_enforce_limits() {
        let payload = b"hello_trailing_garbage";
        let mut gcol = Vec::new();
        gcol.extend_from_slice(b"GCOL");
        gcol.push(1);
        gcol.extend_from_slice(&[0u8; 3]);
        let obj_padded = (payload.len() + 7) & !7;
        let col_size = 16 + 16 + obj_padded + 2;
        gcol.extend_from_slice(&(col_size as u64).to_le_bytes());
        gcol.extend_from_slice(&1u16.to_le_bytes());
        gcol.extend_from_slice(&1u16.to_le_bytes());
        gcol.extend_from_slice(&[0u8; 4]);
        gcol.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        gcol.extend_from_slice(payload);
        gcol.resize(gcol.len() + (obj_padded - payload.len()), 0);
        gcol.extend_from_slice(&0u16.to_le_bytes());

        // Reference: seq_len = 5 ("hello"), heap_addr = 0, obj_index = 1.
        let mut raw_ref = Vec::new();
        raw_ref.extend_from_slice(&5u32.to_le_bytes());
        raw_ref.extend_from_slice(&0u64.to_le_bytes());
        raw_ref.extend_from_slice(&1u32.to_le_bytes());

        let got = read_one_vlen_string(
            &raw_ref,
            0,
            &gcol,
            8,
            8,
            StringPadding::NullTerminate,
            StringEncoding::Utf8,
        )
        .unwrap();
        assert_eq!(got, "hello");

        let msg = AttributeMessage {
            name: "s".into(),
            datatype: Datatype::String {
                size: StringSize::Variable,
                padding: StringPadding::NullTerminate,
                encoding: StringEncoding::Utf8,
            },
            dataspace: crate::messages::dataspace::DataspaceMessage {
                dataspace_type: DataspaceType::Scalar,
                rank: 0,
                dims: vec![],
                max_dims: None,
            },
            pending_shared_datatype: None,
            pending_shared_dataspace: None,
            pending_bit_layout: None,
            inline_dtype_size: None,
            raw_data: raw_ref.clone(),
        };
        let ok_attr = Attribute::from_message_with_sizes_and_limits(
            msg.clone(),
            Some(&gcol),
            8,
            8,
            &SecurityLimits::default().with_max_string_bytes(5),
        );
        assert_eq!(ok_attr.decoded_strings, Some(vec!["hello".to_string()]));
        let blocked_attr = Attribute::from_message_with_sizes_and_limits(
            msg,
            Some(&gcol),
            8,
            8,
            &SecurityLimits::untrusted().with_max_string_bytes(4),
        );
        assert_eq!(blocked_attr.decoded_strings, None);

        // Verify storage path slices to seq_len too.
        let ctx = FileContext::new_for_test(std::sync::Arc::new(BytesStorage::new(gcol)), 8);
        let got_storage = read_one_vlen_string_storage(
            &raw_ref,
            0,
            &ctx,
            StringPadding::NullTerminate,
            StringEncoding::Utf8,
        )
        .unwrap();
        assert_eq!(got_storage, "hello");
    }

    #[test]
    fn load_dense_attribute_messages_resolves_shared_refs() {
        use crate::checksum::jenkins_lookup3;
        use crate::storage::BytesStorage;

        // Build committed u32 datatype OHDR v2 at offset 0.
        let mut u32_dt = Vec::new();
        u32_dt.extend_from_slice(&(0x01u32 << 4).to_le_bytes());
        u32_dt.extend_from_slice(&4u32.to_le_bytes());
        u32_dt.extend_from_slice(&0u16.to_le_bytes());
        u32_dt.extend_from_slice(&32u16.to_le_bytes());
        let mut ohdr = vec![b'O', b'H', b'D', b'R', 2, 0];
        let chunk0_len = 4 + u32_dt.len();
        ohdr.push(chunk0_len as u8);
        ohdr.push(messages::MSG_DATATYPE as u8);
        ohdr.extend_from_slice(&(u32_dt.len() as u16).to_le_bytes());
        ohdr.push(0); // flags
        ohdr.extend_from_slice(&u32_dt);
        let ohdr_csum = jenkins_lookup3(&ohdr);
        ohdr.extend_from_slice(&ohdr_csum.to_le_bytes());

        // Attribute v2 with shared datatype pointing to OHDR at offset 0.
        let mut attr_bytes = vec![2u8, 0x01];
        attr_bytes.extend_from_slice(&2u16.to_le_bytes());
        attr_bytes.extend_from_slice(&10u16.to_le_bytes());
        attr_bytes.extend_from_slice(&4u16.to_le_bytes());
        attr_bytes.extend_from_slice(b"s\0");
        attr_bytes.extend_from_slice(&[2u8, 2]);
        attr_bytes.extend_from_slice(&0u64.to_le_bytes());
        attr_bytes.extend_from_slice(&[2u8, 0, 0, 0]);
        attr_bytes.extend_from_slice(&99u32.to_le_bytes());

        let fhdr_addr = 128u64;
        let dblk_addr = 384u64;
        let bthd_addr = 1024u64;
        let btlf_addr = 1280u64;

        // Direct block (size 256, max_heap_size = 16 -> 2-byte block offset).
        let mut dblk = vec![0u8; 256];
        dblk[0..4].copy_from_slice(b"FHDB");
        dblk[4] = 0; // version
        dblk[5..13].copy_from_slice(&fhdr_addr.to_le_bytes());
        dblk[13..15].copy_from_slice(&0u16.to_le_bytes()); // block_offset
        let obj_off = 19usize; // after 4-byte checksum slot
        dblk[obj_off..obj_off + attr_bytes.len()].copy_from_slice(&attr_bytes);
        let dblk_csum = jenkins_lookup3(&dblk);
        dblk[15..19].copy_from_slice(&dblk_csum.to_le_bytes());

        // Fractal heap header (offset_size=8, length_size=8, flags=0x02 checksum direct blocks).
        let mut frhp = Vec::new();
        frhp.extend_from_slice(b"FRHP");
        frhp.push(0); // version
        frhp.extend_from_slice(&8u16.to_le_bytes()); // heap_id_len
        frhp.extend_from_slice(&0u16.to_le_bytes()); // io_filters_len
        frhp.push(0x02); // flags: checksum direct blocks
        frhp.extend_from_slice(&128u32.to_le_bytes()); // max_managed_object_size
        frhp.extend_from_slice(&0u64.to_le_bytes()); // next_huge_id
        frhp.extend_from_slice(&u64::MAX.to_le_bytes()); // btree_huge
        frhp.extend_from_slice(&0u64.to_le_bytes()); // free_space
        frhp.extend_from_slice(&u64::MAX.to_le_bytes()); // free_space_addr
        for _ in 0..8 {
            frhp.extend_from_slice(&0u64.to_le_bytes());
        }
        frhp.extend_from_slice(&4u16.to_le_bytes()); // table_width
        frhp.extend_from_slice(&256u64.to_le_bytes()); // starting_block_size
        frhp.extend_from_slice(&256u64.to_le_bytes()); // max_direct_block_size
        frhp.extend_from_slice(&16u16.to_le_bytes()); // max_heap_size (bits)
        frhp.extend_from_slice(&0u16.to_le_bytes()); // starting_row_root_indirect
        frhp.extend_from_slice(&dblk_addr.to_le_bytes()); // root_block_address
        frhp.extend_from_slice(&0u16.to_le_bytes()); // current_rows_in_root_indirect (0 => direct)
        let frhp_csum = jenkins_lookup3(&frhp);
        frhp.extend_from_slice(&frhp_csum.to_le_bytes());

        // Managed heap ID: flag=0x00, 2-byte offset (19), 2-byte len (attr_bytes.len()), pad.
        let mut heap_id = [0u8; 8];
        heap_id[1..3].copy_from_slice(&(obj_off as u16).to_le_bytes());
        heap_id[3..5].copy_from_slice(&(attr_bytes.len() as u16).to_le_bytes());

        // B-tree v2 type 8 (AttributeNameHash): heap_id(8) + flags(1) + creation_order(4) + hash(4) = 17 bytes.
        let mut rec = Vec::new();
        rec.extend_from_slice(&heap_id);
        rec.push(0);
        rec.extend_from_slice(&0u32.to_le_bytes());
        rec.extend_from_slice(&jenkins_lookup3(b"s").to_le_bytes());
        let mut bthd = Vec::new();
        bthd.extend_from_slice(b"BTHD");
        bthd.push(0);
        bthd.push(8); // AttributeNameHash
        bthd.extend_from_slice(&128u32.to_le_bytes());
        bthd.extend_from_slice(&(rec.len() as u16).to_le_bytes());
        bthd.extend_from_slice(&0u16.to_le_bytes()); // depth
        bthd.push(100);
        bthd.push(40);
        bthd.extend_from_slice(&btlf_addr.to_le_bytes());
        bthd.extend_from_slice(&1u16.to_le_bytes());
        bthd.extend_from_slice(&1u64.to_le_bytes());
        let bthd_csum = jenkins_lookup3(&bthd);
        bthd.extend_from_slice(&bthd_csum.to_le_bytes());

        let mut btlf = vec![0u8; 128];
        btlf[0..4].copy_from_slice(b"BTLF");
        btlf[4] = 0;
        btlf[5] = 8;
        let rec_end = 6 + rec.len();
        btlf[6..rec_end].copy_from_slice(&rec);
        let btlf_csum = jenkins_lookup3(&btlf[..rec_end]);
        btlf[rec_end..rec_end + 4].copy_from_slice(&btlf_csum.to_le_bytes());

        let mut img = vec![0u8; 2048];
        img[..ohdr.len()].copy_from_slice(&ohdr);
        img[fhdr_addr as usize..fhdr_addr as usize + frhp.len()].copy_from_slice(&frhp);
        img[dblk_addr as usize..dblk_addr as usize + dblk.len()].copy_from_slice(&dblk);
        img[bthd_addr as usize..bthd_addr as usize + bthd.len()].copy_from_slice(&bthd);
        img[btlf_addr as usize..btlf_addr as usize + btlf.len()].copy_from_slice(&btlf);

        let info = AttributeInfoMessage {
            creation_order_tracked: false,
            creation_order_indexed: false,
            max_creation_index: None,
            fractal_heap_address: fhdr_addr,
            btree_name_index_address: bthd_addr,
            btree_creation_order_address: None,
        };
        let storage = BytesStorage::new(img);
        let attrs = load_dense_attribute_messages_storage(
            &info,
            &storage,
            8,
            8,
            None,
            16,
            16,
            crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            None,
            &mut |_, _| Ok(None),
        )
        .unwrap();
        assert_eq!(attrs.len(), 1);
        assert!(
            !attrs[0].has_pending_shared(),
            "dense attr must resolve shared refs"
        );
        assert!(matches!(
            attrs[0].datatype,
            Datatype::FixedPoint { size: 4, .. }
        ));
        assert_eq!(attrs[0].raw_data, 99u32.to_le_bytes());
    }

    #[test]
    fn read_as_f64_supports_f16_and_bf16() {
        let f16_attr = Attribute {
            name: "f16".to_string(),
            datatype: Datatype::FloatingPoint {
                size: 2,
                byte_order: crate::error::ByteOrder::LittleEndian,
            },
            shape: vec![],
            raw_data: 0x3E00u16.to_le_bytes().to_vec(), // 1.5 in IEEE f16
            decoded_strings: None,
        };
        assert_eq!(f16_attr.read_as_f64().unwrap(), 1.5);

        let bf16_attr = Attribute {
            name: "bf16".to_string(),
            datatype: Datatype::BFloat16 {
                byte_order: crate::error::ByteOrder::LittleEndian,
            },
            shape: vec![],
            raw_data: 0x3FC0u16.to_le_bytes().to_vec(), // 1.5 in bfloat16
            decoded_strings: None,
        };
        assert_eq!(bf16_attr.read_as_f64().unwrap(), 1.5);
    }
}
