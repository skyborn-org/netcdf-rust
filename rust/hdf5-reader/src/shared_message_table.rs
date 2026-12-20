//! Shared object-header message table (SOHM).
//!
//! The superblock extension can point at a file-level `SMTB` table containing
//! one or more shared-message indexes. Each index is either an `SMLI` list or
//! a v2 B-tree with record type 7.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};
use parking_lot::Mutex;

use crate::btree_v2::{self, BTreeV2Record};
use crate::checksum::jenkins_lookup3;
use crate::error::{Error, Result};
use crate::filters::FilterRegistry;
use crate::fractal_heap::FractalHeap;
use crate::io::Cursor;
use crate::messages::datatype::BitLayoutTree;
use crate::messages::{parse_message_with_bit_layout, HdfMessage};
use crate::object_header::{select_shared_message_at_index, ObjectHeader};
use crate::storage::Storage;

const SMTB_SIGNATURE: [u8; 4] = *b"SMTB";
const SMLI_SIGNATURE: [u8; 4] = *b"SMLI";

/// File-level SOHM master table.
#[derive(Debug, Clone)]
pub(crate) struct SharedMessageTable {
    indexes: Vec<SharedMessageIndex>,
}

#[derive(Debug, Default)]
struct CachedSharedIndex {
    heap_ids: HashSet<Vec<u8>>,
    oh_entries: HashMap<(u64, u16), Vec<u16>>,
    #[cfg(test)]
    records: Vec<SharedMessageRecord>,
}

#[derive(Debug, Clone)]
struct SharedMessageIndex {
    index_type: SharedMessageIndexType,
    message_type_flags: u16,
    min_message_size: u32,
    list_cutoff: u16,
    btree_cutoff: u16,
    num_messages: u16,
    index_address: u64,
    fractal_heap_address: u64,
    cached_index: Arc<Mutex<Option<Arc<CachedSharedIndex>>>>,
    cached_heap: Arc<Mutex<Option<Arc<FractalHeap>>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SharedMessageIndexType {
    List,
    BTree,
}

#[derive(Debug, Clone)]
enum SharedMessageRecord {
    Heap {
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "retains on-disk SOHM lookup3 hash field")
        )]
        hash: u32,
        #[cfg_attr(
            not(test),
            expect(dead_code, reason = "retains on-disk SOHM reference count field")
        )]
        reference_count: u32,
        heap_id: Vec<u8>,
    },
    ObjectHeader {
        #[expect(dead_code, reason = "retains on-disk SOHM lookup3 hash field")]
        hash: u32,
        message_type: u16,
        object_header_index: u16,
        object_header_address: u64,
    },
}

impl SharedMessageTable {
    /// Parse a SOHM master table from storage.
    pub(crate) fn parse_at_storage(
        storage: &dyn Storage,
        address: u64,
        num_indices: u8,
        offset_size: u8,
    ) -> Result<Self> {
        let entry_len = 1 + 1 + 2 + 4 + 2 + 2 + 2 + usize::from(offset_size) * 2;
        let table_len = 4 + usize::from(num_indices) * entry_len + 4;
        let bytes = storage.read_range(address, table_len)?;
        let mut cursor = Cursor::new(bytes.as_ref());
        let sig = cursor.read_bytes(4)?;
        if sig != SMTB_SIGNATURE {
            return Err(Error::InvalidData(format!(
                "expected SMTB signature at offset {address:#x}"
            )));
        }

        let mut indexes = Vec::with_capacity(usize::from(num_indices));
        for _ in 0..num_indices {
            let version = cursor.read_u8()?;
            if version != 0 {
                return Err(Error::InvalidData(format!(
                    "unsupported SOHM index version: {version}"
                )));
            }
            let index_type = match cursor.read_u8()? {
                0 => SharedMessageIndexType::List,
                1 => SharedMessageIndexType::BTree,
                other => {
                    return Err(Error::InvalidData(format!(
                        "unsupported SOHM index type: {other}"
                    )))
                }
            };
            let message_type_flags = cursor.read_u16_le()?;
            let min_message_size = cursor.read_u32_le()?;
            let list_cutoff = cursor.read_u16_le()?;
            let btree_cutoff = cursor.read_u16_le()?;
            let num_messages = cursor.read_u16_le()?;
            let index_address = cursor.read_offset(offset_size)?;
            let fractal_heap_address = cursor.read_offset(offset_size)?;
            indexes.push(SharedMessageIndex {
                index_type,
                message_type_flags,
                min_message_size,
                list_cutoff,
                btree_cutoff,
                num_messages,
                index_address,
                fractal_heap_address,
                cached_index: Arc::new(Mutex::new(None)),
                cached_heap: Arc::new(Mutex::new(None)),
            });
        }

        let checksum_pos = usize::try_from(cursor.position())
            .map_err(|_| Error::InvalidData("SOHM checksum offset exceeds usize".into()))?;
        let stored_checksum = cursor.read_u32_le()?;
        let covered = bytes
            .as_ref()
            .get(..checksum_pos)
            .ok_or(Error::OffsetOutOfBounds(cursor.position()))?;
        let computed = jenkins_lookup3(covered);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        Ok(Self { indexes })
    }

    /// Resolve a SOHM heap ID into the concrete object-header message (and any
    /// non-default top-level datatype bit layout).
    #[expect(
        clippy::too_many_arguments,
        reason = "threads optional SecurityLimits/SecurityState into SOHM fractal heap resolution"
    )]
    pub(crate) fn resolve_heap_payload(
        &self,
        heap_id: &[u8],
        message_type: u16,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Option<Vec<u8>>> {
        let preferred_indexes: Vec<&SharedMessageIndex> = self
            .indexes
            .iter()
            .filter(|index| index.tracks_message_type(message_type))
            .collect();

        let indexes: Vec<&SharedMessageIndex> = if preferred_indexes.is_empty() {
            self.indexes.iter().collect()
        } else {
            preferred_indexes
        };

        for index in indexes {
            let cached = index.cached_entries(storage, offset_size, length_size)?;
            if !cached.heap_ids.contains(heap_id) {
                continue;
            }
            let heap = index.fractal_heap(storage, offset_size, length_size)?;
            let payload = heap.get_object_storage_with_security(
                heap_id,
                storage,
                offset_size,
                length_size,
                filter_registry,
                security,
            )?;
            return Ok(Some(payload));
        }

        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "threads optional SecurityLimits/SecurityState into SOHM fractal heap resolution"
    )]
    pub(crate) fn resolve_heap_message(
        &self,
        heap_id: &[u8],
        message_type: u16,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Option<(HdfMessage, Option<BitLayoutTree>)>> {
        let Some(payload) = self.resolve_heap_payload(
            heap_id,
            message_type,
            storage,
            offset_size,
            length_size,
            filter_registry,
            security,
        )?
        else {
            return Ok(None);
        };
        let mut cursor = Cursor::new(&payload);
        let parsed = parse_message_with_bit_layout(
            message_type,
            payload.len(),
            &mut cursor,
            offset_size,
            length_size,
        )?;
        Ok(Some(parsed))
    }

    /// Check whether any cached SOHM index records the given object-header
    /// shared message entry.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "exposes cached SOHM location==1 index lookup by (address, message_type)"
        )
    )]
    pub(crate) fn contains_object_header_entry(
        &self,
        object_header_address: u64,
        message_type: u16,
        object_header_index: u16,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<bool> {
        let preferred_indexes: Vec<&SharedMessageIndex> = self
            .indexes
            .iter()
            .filter(|index| index.tracks_message_type(message_type))
            .collect();
        let indexes: Vec<&SharedMessageIndex> = if preferred_indexes.is_empty() {
            self.indexes.iter().collect()
        } else {
            preferred_indexes
        };
        let key = (object_header_address, message_type);
        for index in indexes {
            let cached = index.cached_entries(storage, offset_size, length_size)?;
            if cached
                .oh_entries
                .get(&key)
                .is_some_and(|indices| indices.contains(&object_header_index))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Resolve a `location == 1` (`SharedMessageRecord::ObjectHeader`) entry
    /// from its target object header at `object_header_address`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "resolves SOHM location==1 records for callers that inspect index entries directly"
        )
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the storage-backed message resolution signature in this module"
    )]
    pub(crate) fn resolve_object_header_message(
        &self,
        object_header_address: u64,
        message_type: u16,
        object_header_index: u16,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        max_header_bytes: usize,
    ) -> Result<Option<(HdfMessage, Option<BitLayoutTree>)>> {
        let target_header = ObjectHeader::parse_at_storage_with_limit(
            storage,
            object_header_address,
            offset_size,
            length_size,
            max_header_bytes,
        )?;
        let bit_layout = if message_type == crate::messages::MSG_DATATYPE {
            target_header.datatype_bit_layout.clone()
        } else {
            None
        };
        Ok(select_shared_message_at_index(
            target_header,
            message_type,
            usize::from(object_header_index),
        )
        .map(|message| (message, bit_layout)))
    }
}

impl SharedMessageIndex {
    fn tracks_message_type(&self, message_type: u16) -> bool {
        let Some(bit) = shared_message_type_bit(message_type) else {
            return false;
        };
        (self.message_type_flags & (1u16 << bit)) != 0
    }

    fn cached_entries(
        &self,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Arc<CachedSharedIndex>> {
        let mut guard = self.cached_index.lock();
        if let Some(cached) = guard.as_ref() {
            return Ok(Arc::clone(cached));
        }
        let records = self.parse_records(storage, offset_size, length_size)?;
        let mut heap_ids = HashSet::new();
        let mut oh_entries: HashMap<(u64, u16), Vec<u16>> = HashMap::new();
        for record in &records {
            match record {
                SharedMessageRecord::Heap { heap_id, .. } => {
                    heap_ids.insert(heap_id.clone());
                }
                SharedMessageRecord::ObjectHeader {
                    message_type,
                    object_header_index,
                    object_header_address,
                    ..
                } => {
                    oh_entries
                        .entry((*object_header_address, *message_type))
                        .or_default()
                        .push(*object_header_index);
                }
            }
        }
        let cached = Arc::new(CachedSharedIndex {
            heap_ids,
            oh_entries,
            #[cfg(test)]
            records,
        });
        *guard = Some(Arc::clone(&cached));
        Ok(cached)
    }

    fn fractal_heap(
        &self,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Arc<FractalHeap>> {
        let mut guard = self.cached_heap.lock();
        if let Some(heap) = guard.as_ref() {
            return Ok(Arc::clone(heap));
        }
        if Cursor::is_undefined_offset(self.fractal_heap_address, offset_size) {
            return Err(Error::UndefinedAddress);
        }
        let heap = Arc::new(FractalHeap::parse_at_storage(
            storage,
            self.fractal_heap_address,
            offset_size,
            length_size,
        )?);
        *guard = Some(Arc::clone(&heap));
        Ok(heap)
    }

    #[cfg(test)]
    fn records(
        &self,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<SharedMessageRecord>> {
        Ok(self
            .cached_entries(storage, offset_size, length_size)?
            .records
            .clone())
    }

    fn parse_records(
        &self,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<SharedMessageRecord>> {
        let _ = (self.min_message_size, self.list_cutoff, self.btree_cutoff);
        match self.index_type {
            SharedMessageIndexType::List => {
                parse_record_list(storage, self.index_address, self.num_messages, offset_size)
            }
            SharedMessageIndexType::BTree => {
                let header = btree_v2::BTreeV2Header::parse_at_storage(
                    storage,
                    self.index_address,
                    offset_size,
                    length_size,
                )?;
                let records = btree_v2::collect_btree_v2_records_storage(
                    storage,
                    &header,
                    offset_size,
                    length_size,
                    None,
                    &[],
                    None,
                )?;
                records
                    .into_iter()
                    .filter_map(record_from_btree)
                    .collect::<Result<Vec<_>>>()
            }
        }
    }
}

/// Upper bound on the bytes of an SMLI list: signature, records, checksum.
///
/// A heap record is 17 bytes (location, hash, reference count, 8-byte heap ID);
/// an object-header record is 9 bytes (location, hash, reserved, message type,
/// object-header index) plus one file address.
fn list_max_len(num_records: u16, offset_size: u8) -> usize {
    let heap_record_len = 17usize;
    let object_header_record_len = 9usize.saturating_add(usize::from(offset_size));
    let max_record_len = heap_record_len.max(object_header_record_len);
    usize::from(num_records)
        .saturating_mul(max_record_len)
        .saturating_add(8)
}

fn parse_record_list(
    storage: &dyn Storage,
    address: u64,
    num_records: u16,
    offset_size: u8,
) -> Result<Vec<SharedMessageRecord>> {
    if num_records == 0 {
        return Ok(Vec::new());
    }
    let max_len = list_max_len(num_records, offset_size)
        .min(usize::try_from(storage.len().saturating_sub(address)).unwrap_or(usize::MAX));
    let bytes = storage.read_range(address, max_len)?;
    let mut cursor = Cursor::new(bytes.as_ref());
    let sig = cursor.read_bytes(4)?;
    if sig != SMLI_SIGNATURE {
        return Err(Error::InvalidData(format!(
            "expected SMLI signature at offset {address:#x}"
        )));
    }

    let mut records = Vec::with_capacity(usize::from(num_records));
    for _ in 0..num_records {
        records.push(parse_record(&mut cursor, offset_size)?);
    }

    let checksum_pos = usize::try_from(cursor.position())
        .map_err(|_| Error::InvalidData("SOHM checksum offset exceeds usize".into()))?;
    let stored_checksum = cursor.read_u32_le()?;
    let covered = bytes
        .as_ref()
        .get(..checksum_pos)
        .ok_or(Error::OffsetOutOfBounds(cursor.position()))?;
    let computed = jenkins_lookup3(covered);
    if computed != stored_checksum {
        return Err(Error::ChecksumMismatch {
            expected: stored_checksum,
            actual: computed,
        });
    }

    Ok(records)
}

fn parse_record(cursor: &mut Cursor<'_>, offset_size: u8) -> Result<SharedMessageRecord> {
    let btree_record = btree_v2::parse_sohm_record(cursor, offset_size, "SOHM")?;
    record_from_btree(btree_record)
        .transpose()?
        .ok_or_else(|| Error::InvalidData("unexpected non-SOHM record".into()))
}

fn record_from_btree(record: BTreeV2Record) -> Option<Result<SharedMessageRecord>> {
    match record {
        BTreeV2Record::SharedMessageHeap {
            hash,
            reference_count,
            heap_id,
        } => Some(Ok(SharedMessageRecord::Heap {
            hash,
            reference_count,
            heap_id,
        })),
        BTreeV2Record::SharedMessageObjectHeader {
            hash,
            message_type,
            object_header_index,
            object_header_address,
        } => Some(Ok(SharedMessageRecord::ObjectHeader {
            hash,
            message_type,
            object_header_index,
            object_header_address,
        })),
        _ => None,
    }
}

fn shared_message_type_bit(message_type: u16) -> Option<u8> {
    match message_type {
        crate::messages::MSG_DATASPACE => Some(0),
        crate::messages::MSG_DATATYPE => Some(1),
        crate::messages::MSG_FILL_VALUE | crate::messages::MSG_FILL_VALUE_OLD => Some(2),
        crate::messages::MSG_FILTER_PIPELINE => Some(3),
        crate::messages::MSG_ATTRIBUTE => Some(4),
        _ => None,
    }
}

pub(crate) type SharedMessageTableRef = Arc<SharedMessageTable>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::BytesStorage;

    #[test]
    fn parses_master_table() {
        let mut table = Vec::new();
        table.extend_from_slice(b"SMTB");
        table.push(0);
        table.push(0);
        table.extend_from_slice(&0x0002u16.to_le_bytes());
        table.extend_from_slice(&16u32.to_le_bytes());
        table.extend_from_slice(&8u16.to_le_bytes());
        table.extend_from_slice(&6u16.to_le_bytes());
        table.extend_from_slice(&1u16.to_le_bytes());
        table.extend_from_slice(&64u64.to_le_bytes());
        table.extend_from_slice(&128u64.to_le_bytes());
        let checksum = jenkins_lookup3(&table);
        table.extend_from_slice(&checksum.to_le_bytes());

        let storage = BytesStorage::new(table);
        let parsed = SharedMessageTable::parse_at_storage(&storage, 0, 1, 8).unwrap();
        assert_eq!(parsed.indexes.len(), 1);
        assert!(parsed.indexes[0].tracks_message_type(crate::messages::MSG_DATATYPE));
        assert_eq!(parsed.indexes[0].num_messages, 1);
        assert_eq!(parsed.indexes[0].index_address, 64);
        assert_eq!(parsed.indexes[0].fractal_heap_address, 128);
    }

    #[test]
    fn record_list_max_len_derives_from_offset_size() {
        // Heap records (17 bytes) dominate for small addresses.
        assert_eq!(list_max_len(2, 4), 8 + 2 * 17);
        assert_eq!(list_max_len(2, 8), 8 + 2 * 17);
        // An object-header record grows with the address width.
        assert_eq!(list_max_len(1, 16), 8 + 25);
        assert_eq!(
            list_max_len(u16::MAX, u8::MAX),
            8 + usize::from(u16::MAX) * 264
        );
    }

    #[test]
    fn record_list_at_end_of_storage_is_not_over_read() {
        // A 4-byte-offset object-header record (13 bytes) is shorter than the
        // 17-byte worst case; the list sits at the very end of the file.
        let mut list = Vec::new();
        list.extend_from_slice(b"SMLI");
        list.push(1);
        list.extend_from_slice(&0xAABB_CCDDu32.to_le_bytes());
        list.push(0);
        list.push(1);
        list.extend_from_slice(&3u16.to_le_bytes());
        list.extend_from_slice(&0x1000u32.to_le_bytes());
        let checksum = jenkins_lookup3(&list);
        list.extend_from_slice(&checksum.to_le_bytes());
        let storage = BytesStorage::new(list);
        let records = parse_record_list(&storage, 0, 1, 4).unwrap();
        assert!(matches!(
            records[0],
            SharedMessageRecord::ObjectHeader {
                object_header_index: 3,
                object_header_address: 0x1000,
                ..
            }
        ));
    }

    #[test]
    fn parses_record_list_heap_record() {
        let mut data = vec![0u8; 32];
        let mut list = Vec::new();
        list.extend_from_slice(b"SMLI");
        list.push(0);
        list.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        list.extend_from_slice(&2u32.to_le_bytes());
        list.extend_from_slice(&[8, 7, 6, 5, 4, 3, 2, 1]);
        let checksum = jenkins_lookup3(&list);
        list.extend_from_slice(&checksum.to_le_bytes());
        data.extend_from_slice(&list);

        let storage = BytesStorage::new(data);
        let records = parse_record_list(&storage, 32, 1, 8).unwrap();
        match &records[0] {
            SharedMessageRecord::Heap {
                hash,
                reference_count,
                heap_id,
            } => {
                assert_eq!(*hash, 0x1122_3344);
                assert_eq!(*reference_count, 2);
                assert_eq!(heap_id, &[8, 7, 6, 5, 4, 3, 2, 1]);
            }
            other => panic!("expected heap record, got {:?}", other),
        }
    }

    #[test]
    fn resolves_object_header_record_by_message_type_and_index() {
        // Minimal v2 object header with two Comment messages ("first", "second").
        let mut ohdr = Vec::new();
        ohdr.extend_from_slice(b"OHDR");
        ohdr.push(2);
        ohdr.push(0);
        let msg0 = b"first";
        let msg1 = b"second";
        ohdr.push((4 + msg0.len() + 4 + msg1.len()) as u8);
        for payload in [&msg0[..], &msg1[..]] {
            ohdr.push(crate::messages::MSG_COMMENT as u8);
            ohdr.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            ohdr.push(0);
            ohdr.extend_from_slice(payload);
        }
        let ck = jenkins_lookup3(&ohdr);
        ohdr.extend_from_slice(&ck.to_le_bytes());
        let storage = BytesStorage::new(ohdr);
        let table = SharedMessageTable { indexes: vec![] };
        let (msg, bit_layout) = table
            .resolve_object_header_message(0, crate::messages::MSG_COMMENT, 1, &storage, 8, 8, 1024)
            .unwrap()
            .expect("second comment message");
        assert!(bit_layout.is_none());
        assert!(matches!(msg, HdfMessage::Comment(s) if s == "second"));
        assert!(
            table
                .resolve_object_header_message(
                    0,
                    crate::messages::MSG_COMMENT,
                    2,
                    &storage,
                    8,
                    8,
                    1024,
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn resolves_libhdf5_smli_object_header_records() {
        let bytes = include_bytes!("../tests/fixtures/sohm_smli_oh.h5");
        let file = crate::Hdf5File::from_bytes(bytes).unwrap();
        let sb = file.superblock();
        let ext = ObjectHeader::parse_at_storage(
            file.storage(),
            sb.extension_address.expect("superblock extension"),
            sb.offset_size,
            sb.length_size,
        )
        .unwrap();
        let sm_msg = ext
            .messages
            .iter()
            .find_map(|m| match m {
                HdfMessage::SharedTable(t) => Some(t),
                _ => None,
            })
            .expect("shared message table message");
        let table = SharedMessageTable::parse_at_storage(
            file.storage(),
            sm_msg.table_address,
            sm_msg.num_indices,
            sb.offset_size,
        )
        .unwrap();
        assert_eq!(table.indexes.len(), 1);
        let records = table.indexes[0]
            .records(file.storage(), sb.offset_size, sb.length_size)
            .unwrap();
        let mut saw_dataspace = false;
        let mut saw_datatype = false;
        for record in records {
            if let SharedMessageRecord::ObjectHeader {
                message_type,
                object_header_index,
                object_header_address,
                ..
            } = record
            {
                let (msg, _) = table
                    .resolve_object_header_message(
                        object_header_address,
                        message_type,
                        object_header_index,
                        file.storage(),
                        sb.offset_size,
                        sb.length_size,
                        1024 * 1024,
                    )
                    .unwrap()
                    .expect("location==1 message should resolve");
                match (message_type, msg) {
                    (crate::messages::MSG_DATASPACE, HdfMessage::Dataspace(ds)) => {
                        assert_eq!(ds.dims, vec![4]);
                        saw_dataspace = true;
                    }
                    (crate::messages::MSG_DATATYPE, HdfMessage::Datatype(dt)) => {
                        assert!(matches!(
                            dt.datatype,
                            crate::messages::datatype::Datatype::Enum { .. }
                        ));
                        saw_datatype = true;
                    }
                    other => panic!("unexpected SOHM location==1 message: {other:?}"),
                }
            }
        }
        assert!(saw_dataspace && saw_datatype);
    }

    #[test]
    fn smli_index_is_parsed_once_across_500_lookups() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingBytes(BytesStorage, AtomicUsize);
        impl Storage for CountingBytes {
            fn len(&self) -> u64 {
                self.0.len()
            }
            fn read_range(&self, offset: u64, len: usize) -> Result<crate::storage::StorageBuffer> {
                self.1.fetch_add(1, Ordering::SeqCst);
                self.0.read_range(offset, len)
            }
        }

        let count = 500u16;
        let smtb_addr = 0u64;
        let smli_addr = 64u64;
        let mut list = Vec::new();
        list.extend_from_slice(b"SMLI");
        for i in 0..count {
            list.push(1);
            list.extend_from_slice(&u32::from(i).to_le_bytes());
            list.push(0);
            list.push(0x03);
            list.extend_from_slice(&i.to_le_bytes());
            list.extend_from_slice(&(0x2000u64 + u64::from(i) * 64).to_le_bytes());
        }
        let list_ck = jenkins_lookup3(&list);
        list.extend_from_slice(&list_ck.to_le_bytes());

        let mut table = Vec::new();
        table.extend_from_slice(b"SMTB");
        table.push(0);
        table.push(0);
        table.extend_from_slice(&0x0002u16.to_le_bytes());
        table.extend_from_slice(&16u32.to_le_bytes());
        table.extend_from_slice(&8u16.to_le_bytes());
        table.extend_from_slice(&6u16.to_le_bytes());
        table.extend_from_slice(&count.to_le_bytes());
        table.extend_from_slice(&smli_addr.to_le_bytes());
        table.extend_from_slice(&u64::MAX.to_le_bytes());
        let table_ck = jenkins_lookup3(&table);
        table.extend_from_slice(&table_ck.to_le_bytes());

        let mut image = vec![0u8; smli_addr as usize + list.len()];
        image[smtb_addr as usize..smtb_addr as usize + table.len()].copy_from_slice(&table);
        image[smli_addr as usize..smli_addr as usize + list.len()].copy_from_slice(&list);

        let spy = CountingBytes(BytesStorage::new(image), AtomicUsize::new(0));
        let parsed = SharedMessageTable::parse_at_storage(&spy, smtb_addr, 1, 8).unwrap();
        spy.1.store(0, Ordering::SeqCst);

        for i in 0..count {
            assert!(parsed
                .contains_object_header_entry(0x2000u64 + u64::from(i) * 64, 0x03, i, &spy, 8, 8,)
                .unwrap());
        }
        assert_eq!(
            spy.1.load(Ordering::SeqCst),
            1,
            "SMLI index must be parsed at most once across 500 lookups"
        );
    }
}
