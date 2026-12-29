//! HDF5 B-tree Version 2.
//!
//! V2 B-trees are used by newer-style groups and datasets for indexed link
//! storage, attribute storage, and chunked dataset indexing. The header
//! (`BTHD`) describes the tree parameters. Internal nodes (`BTIN`) and leaf
//! nodes (`BTLF`) contain the actual records.
//!
//! This module provides the header parse, record types, and a traversal
//! function that collects all records from a tree.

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

use std::collections::BTreeMap;

use crate::checksum::jenkins_lookup3;
use crate::chunk_index::ChunkQuery;
use crate::error::{Error, Result};
use crate::io::{record_non_overlapping_range, Cursor};
use crate::storage::Storage;

// ---------------------------------------------------------------------------
// Signatures
// ---------------------------------------------------------------------------

const BTHD_SIGNATURE: [u8; 4] = *b"BTHD";
const BTIN_SIGNATURE: [u8; 4] = *b"BTIN";
const BTLF_SIGNATURE: [u8; 4] = *b"BTLF";
const MAX_BTREE_V2_DEPTH: u16 = 64;
/// Upper bound on collected v2 B-tree records per traversal.
const MAX_BTREE_V2_COLLECTED_RECORDS: usize = 1_048_576;
/// Maximum byte budget allocated per `read_ranges_into` batch in v2 B-tree traversal.
const MAX_BTREE_V2_BATCH_BYTES: usize = 4 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

/// Parsed B-tree v2 header.
#[derive(Debug, Clone)]
pub struct BTreeV2Header {
    /// B-tree type (determines the record format).
    pub btree_type: u8,
    /// Size in bytes of each B-tree node (both internal and leaf).
    pub node_size: u32,
    /// Size in bytes of each record.
    pub record_size: u16,
    /// Depth of the tree (0 = root is a leaf).
    pub depth: u16,
    /// Percent full at which to split a node.
    pub split_percent: u8,
    /// Percent full at which to merge a node.
    pub merge_percent: u8,
    /// Address of the root node.
    pub root_node_address: u64,
    /// Number of records in the root node.
    pub num_records_in_root: u16,
    /// Total number of records in the entire tree.
    pub total_records: u64,
}

impl BTreeV2Header {
    /// Parse a B-tree v2 header at the current cursor position.
    ///
    /// Format:
    /// - Signature: `BTHD` (4 bytes)
    /// - Version: 0 (1 byte)
    /// - B-tree type (u8)
    /// - Node size (u32 LE)
    /// - Record size (u16 LE)
    /// - Depth (u16 LE)
    /// - Split percent (u8)
    /// - Merge percent (u8)
    /// - Root node address (`offset_size` bytes)
    /// - Number of records in root node (u16 LE)
    /// - Total number of records in tree (`length_size` bytes)
    /// - Checksum (u32 LE)
    pub fn parse(cursor: &mut Cursor, offset_size: u8, length_size: u8) -> Result<Self> {
        let start = cursor.position();

        let sig = cursor.read_bytes(4)?;
        if sig != BTHD_SIGNATURE {
            return Err(Error::InvalidBTreeV2Signature { context: "header" });
        }

        let version = cursor.read_u8()?;
        if version != 0 {
            return Err(Error::UnsupportedBTreeVersion(version));
        }

        let btree_type = cursor.read_u8()?;
        let node_size = cursor.read_u32_le()?;
        let record_size = cursor.read_u16_le()?;
        let depth = cursor.read_u16_le()?;
        let split_percent = cursor.read_u8()?;
        let merge_percent = cursor.read_u8()?;
        let root_node_address = cursor.read_offset(offset_size)?;
        let num_records_in_root = cursor.read_u16_le()?;
        let total_records = cursor.read_length(length_size)?;

        // Checksum covers everything from signature through total_records.
        let checksum_end = cursor.position();
        let stored_checksum = cursor.read_u32_le()?;

        let hashed = usize::try_from(start)
            .ok()
            .zip(usize::try_from(checksum_end).ok())
            .and_then(|(from, to)| cursor.data().get(from..to))
            .ok_or_else(|| {
                Error::InvalidData("B-tree v2 header checksum range is out of bounds".into())
            })?;
        let computed = jenkins_lookup3(hashed);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        Ok(BTreeV2Header {
            btree_type,
            node_size,
            record_size,
            depth,
            split_percent,
            merge_percent,
            root_node_address,
            num_records_in_root,
            total_records,
        })
    }

    /// Parse a B-tree v2 header from random-access storage.
    pub fn parse_at_storage(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Self> {
        let header_len = (4 + 1 + 1 + 4 + 2 + 2 + 1 + 1 + 2 + 4usize)
            .saturating_add(usize::from(offset_size))
            .saturating_add(usize::from(length_size));
        let bytes = storage.read_range(address, header_len)?;
        let mut cursor = Cursor::new(bytes.as_ref());
        Self::parse(&mut cursor, offset_size, length_size)
    }
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

/// A record from a B-tree v2.
///
/// The record format depends on the B-tree type field in the header.
#[derive(Debug, Clone)]
pub enum BTreeV2Record {
    /// Type 1: indirectly accessed, non-filtered huge fractal heap object.
    HugeIndirectNonFiltered {
        address: u64,
        length: u64,
        object_id: u64,
    },
    /// Type 2: indirectly accessed, filtered huge fractal heap object.
    HugeIndirectFiltered {
        address: u64,
        filtered_length: u64,
        filter_mask: u32,
        memory_length: u64,
        object_id: u64,
    },
    /// Type 3: directly accessed, non-filtered huge fractal heap object.
    HugeDirectNonFiltered { address: u64, length: u64 },
    /// Type 4: directly accessed, filtered huge fractal heap object.
    HugeDirectFiltered {
        address: u64,
        filtered_length: u64,
        filter_mask: u32,
        memory_length: u64,
    },
    /// Type 5: Link name for indexed group (hashed).
    LinkNameHash { hash: u32, heap_id: Vec<u8> },
    /// Type 6: Creation order for indexed group.
    CreationOrder { order: u64, heap_id: Vec<u8> },
    /// Type 8: Attribute name for indexed group (hashed).
    AttributeNameHash {
        hash: u32,
        flags: u8,
        creation_order: u32,
        heap_id: Vec<u8>,
    },
    /// Type 9: Attribute creation order.
    AttributeCreationOrder { order: u32, heap_id: Vec<u8> },
    /// Type 10: Non-filtered chunked dataset record (v2 chunk index).
    ChunkedNonFiltered { address: u64, offsets: Vec<u64> },
    /// Type 11: Filtered chunked dataset record (v2 chunk index).
    ChunkedFiltered {
        address: u64,
        chunk_size: u64,
        filter_mask: u32,
        offsets: Vec<u64>,
    },
    /// Type 7: shared object-header message stored in the SOHM heap.
    SharedMessageHeap {
        hash: u32,
        reference_count: u32,
        heap_id: Vec<u8>,
    },
    /// Type 7: shared object-header message stored in an object header.
    SharedMessageObjectHeader {
        hash: u32,
        message_type: u16,
        object_header_index: u16,
        object_header_address: u64,
    },
    /// Unknown/unsupported record type — raw bytes preserved.
    Unknown { record_type: u8, data: Vec<u8> },
}

// ---------------------------------------------------------------------------
// Record parsing
// ---------------------------------------------------------------------------

/// Parse a shared object-header message record shared by v2 B-tree type 7
/// and `SMLI` record lists.
///
/// Format (HDF5 File Format Spec III.C, no reserved bytes after `location`):
/// - heap (`location == 0`): `location(1) | hash(4) | ref_count(4) | heap_id(8)`
/// - object header (`location == 1`): `location(1) | hash(4) | reserved(1) | msg_type(1) | oh_index(2) | oh_addr(offset_size)`
pub(crate) fn parse_sohm_record(
    cursor: &mut Cursor<'_>,
    offset_size: u8,
    context: &str,
) -> Result<BTreeV2Record> {
    let location = cursor.read_u8()?;
    let hash = cursor.read_u32_le()?;
    match location {
        0 => {
            let reference_count = cursor.read_u32_le()?;
            let heap_id = cursor.read_bytes(8)?.to_vec();
            Ok(BTreeV2Record::SharedMessageHeap {
                hash,
                reference_count,
                heap_id,
            })
        }
        1 => {
            let _reserved = cursor.read_u8()?;
            let message_type = u16::from(cursor.read_u8()?);
            let object_header_index = cursor.read_u16_le()?;
            let object_header_address = cursor.read_offset(offset_size)?;
            Ok(BTreeV2Record::SharedMessageObjectHeader {
                hash,
                message_type,
                object_header_index,
                object_header_address,
            })
        }
        other => Err(Error::InvalidData(format!(
            "unknown {context} record location: {other}"
        ))),
    }
}

/// Parse a single record of the given B-tree type.
#[expect(
    clippy::too_many_arguments,
    reason = "internal B-tree v2 record parser"
)]
fn parse_record(
    cursor: &mut Cursor,
    btree_type: u8,
    record_size: u16,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    heap_id_len: usize,
) -> Result<BTreeV2Record> {
    let record_start = cursor.position();

    let record = match btree_type {
        // Type 1: indirectly accessed, non-filtered huge fractal heap object.
        1 => BTreeV2Record::HugeIndirectNonFiltered {
            address: cursor.read_offset(offset_size)?,
            length: cursor.read_length(length_size)?,
            object_id: cursor.read_length(length_size)?,
        },

        // Type 2: indirectly accessed, filtered huge fractal heap object.
        2 => BTreeV2Record::HugeIndirectFiltered {
            address: cursor.read_offset(offset_size)?,
            filtered_length: cursor.read_length(length_size)?,
            filter_mask: cursor.read_u32_le()?,
            memory_length: cursor.read_length(length_size)?,
            object_id: cursor.read_length(length_size)?,
        },

        // Type 3: directly accessed, non-filtered huge fractal heap object.
        3 => BTreeV2Record::HugeDirectNonFiltered {
            address: cursor.read_offset(offset_size)?,
            length: cursor.read_length(length_size)?,
        },

        // Type 4: directly accessed, filtered huge fractal heap object.
        4 => BTreeV2Record::HugeDirectFiltered {
            address: cursor.read_offset(offset_size)?,
            filtered_length: cursor.read_length(length_size)?,
            filter_mask: cursor.read_u32_le()?,
            memory_length: cursor.read_length(length_size)?,
        },

        // Type 5: link name hash
        5 => {
            let hash = cursor.read_u32_le()?;
            let heap_id = cursor.read_bytes(heap_id_len)?.to_vec();
            BTreeV2Record::LinkNameHash { hash, heap_id }
        }

        // Type 6: creation order
        6 => {
            let order = cursor.read_u64_le()?;
            let heap_id = cursor.read_bytes(heap_id_len)?.to_vec();
            BTreeV2Record::CreationOrder { order, heap_id }
        }

        // Type 7: shared object-header messages.
        7 => parse_sohm_record(cursor, offset_size, "SOHM B-tree")?,

        // Type 8: attribute name hash
        8 => {
            let heap_id = cursor.read_bytes(heap_id_len)?.to_vec();
            let flags = cursor.read_u8()?;
            let creation_order = cursor.read_u32_le()?;
            let hash = cursor.read_u32_le()?;
            BTreeV2Record::AttributeNameHash {
                hash,
                flags,
                creation_order,
                heap_id,
            }
        }

        // Type 9: attribute creation order
        9 => {
            let heap_id = cursor.read_bytes(heap_id_len)?.to_vec();
            let _flags = cursor.read_u8()?;
            let order = cursor.read_u32_le()?;
            BTreeV2Record::AttributeCreationOrder { order, heap_id }
        }

        // Type 10: non-filtered chunk
        10 => {
            // Chunk offsets are encoded as scaled 64-bit values.
            // The number of offset dimensions is calculated from the record size.
            // Each offset is 8 bytes in a type-10 record.
            let offset_bytes_available = record_payload_len(
                record_size,
                offset_size as usize,
                "B-tree v2 type-10 chunk record is shorter than its address",
            )?;
            let address = cursor.read_offset(offset_size)?;
            let num_offsets = offset_bytes_available / 8;
            let offsets = read_scaled_chunk_offsets(cursor, num_offsets, ndims, chunk_dims)?;
            BTreeV2Record::ChunkedNonFiltered { address, offsets }
        }

        // Type 11: filtered chunk. The on-disk chunk-size field width is not
        // the file's global length size — libhdf5 sizes it to the nominal
        // chunk byte count. We recover that width from the record size:
        //   record_size = address + chunk_size_field + filter_mask(4) + offsets
        // where the number of scaled 8-byte offsets equals the dimensionality.
        11 => {
            let ndims_val = ndims
                .map(|n| n as usize)
                .or_else(|| (!chunk_dims.is_empty()).then_some(chunk_dims.len()))
                .ok_or_else(|| {
                    Error::InvalidData(
                        "B-tree v2 type-11 chunk record needs a known dimensionality".to_string(),
                    )
                })?;
            let offsets_bytes = ndims_val
                .checked_mul(8)
                .ok_or_else(|| Error::InvalidData("chunk offset bytes overflow".to_string()))?;
            let fixed_size = usize::from(offset_size)
                .checked_add(4)
                .and_then(|size| size.checked_add(offsets_bytes))
                .ok_or_else(|| Error::InvalidData("chunk record size overflow".to_string()))?;
            let chunk_size_len =
                (record_size as usize)
                    .checked_sub(fixed_size)
                    .ok_or_else(|| {
                        Error::InvalidData(
                            "B-tree v2 type-11 chunk record is shorter than its fixed fields"
                                .to_string(),
                        )
                    })?;
            if chunk_size_len == 0 || chunk_size_len > 8 {
                return Err(Error::InvalidData(format!(
                    "B-tree v2 type-11 chunk-size field width {chunk_size_len} is out of range"
                )));
            }
            let address = cursor.read_offset(offset_size)?;
            // The chunk-size field is 1–8 bytes wide (sized to the chunk), not a "length".
            let chunk_size = cursor.read_uvar(chunk_size_len)?;
            let filter_mask = cursor.read_u32_le()?;
            let offsets = read_scaled_chunk_offsets(cursor, ndims_val, ndims, chunk_dims)?;
            BTreeV2Record::ChunkedFiltered {
                address,
                chunk_size,
                filter_mask,
                offsets,
            }
        }

        // Unknown type — read raw bytes.
        _ => {
            let data = cursor.read_bytes(record_size as usize)?.to_vec();
            return Ok(BTreeV2Record::Unknown {
                record_type: btree_type,
                data,
            });
        }
    };

    // Ensure we consumed no more than record_size bytes, then skip padding.
    let consumed = cursor.position().saturating_sub(record_start);
    let record_size = u64::from(record_size);
    if consumed > record_size {
        return Err(Error::InvalidData(format!(
            "B-tree v2 type-{btree_type} record consumed {consumed} bytes but record size is {record_size}"
        )));
    }
    if consumed < record_size {
        let padding = usize::try_from(record_size.saturating_sub(consumed)).map_err(|_| {
            Error::InvalidData("B-tree v2 record padding exceeds platform usize capacity".into())
        })?;
        cursor.skip(padding)?;
    }

    Ok(record)
}

/// Pre-allocation size for `count` entries, never larger than the bytes left in `cursor`.
fn bounded_capacity(count: u64, cursor: &Cursor<'_>) -> usize {
    usize::try_from(count.min(cursor.remaining())).unwrap_or(0)
}

/// Number of child pointers (one more than the record count) of an internal node.
fn child_pointer_count(num_records: u64) -> Result<usize> {
    usize::try_from(num_records)
        .ok()
        .and_then(|count| count.checked_add(1))
        .ok_or_else(|| {
            Error::InvalidData("B-tree v2 internal node record count exceeds usize capacity".into())
        })
}

fn record_payload_len(record_size: u16, fixed_size: usize, error_message: &str) -> Result<usize> {
    (record_size as usize)
        .checked_sub(fixed_size)
        .ok_or_else(|| Error::InvalidData(error_message.into()))
}

fn read_scaled_chunk_offsets(
    cursor: &mut Cursor,
    num_offsets: usize,
    ndims: Option<u32>,
    chunk_dims: &[u32],
) -> Result<Vec<u64>> {
    if let Some(ndims) = ndims {
        let ndims = usize::try_from(ndims)
            .map_err(|_| Error::InvalidData("B-tree v2 chunk rank exceeds usize".into()))?;
        if num_offsets != ndims {
            return Err(Error::InvalidData(format!(
                "B-tree v2 chunk record has {num_offsets} offsets for {ndims} dimensions"
            )));
        }
    }

    if !chunk_dims.is_empty() && num_offsets != chunk_dims.len() {
        return Err(Error::InvalidData(format!(
            "B-tree v2 chunk record has {num_offsets} offsets but {} chunk dimensions",
            chunk_dims.len()
        )));
    }

    let mut offsets = Vec::with_capacity(num_offsets);
    for dim in 0..num_offsets {
        let scaled = cursor.read_u64_le()?;
        let chunk_extent = chunk_dims.get(dim).copied().unwrap_or(1);
        let offset = scaled
            .checked_mul(u64::from(chunk_extent))
            .ok_or_else(|| Error::InvalidData("B-tree v2 chunk offset overflows u64".into()))?;
        offsets.push(offset);
    }
    Ok(offsets)
}

fn record_chunk_offsets(record: &BTreeV2Record) -> Option<&[u64]> {
    match record {
        BTreeV2Record::ChunkedNonFiltered { offsets, .. }
        | BTreeV2Record::ChunkedFiltered { offsets, .. } => Some(offsets),
        _ => None,
    }
}

fn record_matches_chunks(
    record: &BTreeV2Record,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
) -> bool {
    record_chunk_offsets(record).is_none_or(|offsets| chunks.matches(offsets, chunk_dims))
}

/// Whether child `child_index` of an internal node, whose records lie between
/// the node's records `child_index - 1` and `child_index`, may hold a chunk
/// the query collects.
fn child_may_match_chunks(
    records: &[BTreeV2Record],
    child_index: usize,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
) -> bool {
    if chunks.set.is_none() {
        return true;
    }
    let bound = |index: usize| records.get(index).map(record_chunk_offsets);
    let low = match child_index.checked_sub(1).map(bound) {
        Some(Some(None)) => return true,
        Some(Some(Some(offsets))) => Some(offsets),
        _ => None,
    };
    let high = match bound(child_index) {
        Some(None) => return true,
        Some(Some(offsets)) => Some(offsets),
        None => None,
    };
    chunks.may_contain_between(low, high, chunk_dims)
}

fn record_matches_link_name_hash(record: &BTreeV2Record, target_hash: Option<u32>) -> bool {
    match target_hash {
        Some(target_hash) => {
            matches!(record, BTreeV2Record::LinkNameHash { hash, .. } if *hash == target_hash)
        }
        None => true,
    }
}

fn record_matches_query(
    record: &BTreeV2Record,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
    link_name_hash: Option<u32>,
) -> bool {
    record_matches_link_name_hash(record, link_name_hash)
        && record_matches_chunks(record, chunk_dims, chunks)
}

fn link_name_hash(record: &BTreeV2Record) -> Option<u32> {
    match record {
        BTreeV2Record::LinkNameHash { hash, .. } => Some(*hash),
        _ => None,
    }
}

fn child_may_match_link_name_hash(
    records: &[BTreeV2Record],
    child_index: usize,
    target_hash: Option<u32>,
) -> bool {
    let Some(target_hash) = target_hash else {
        return true;
    };

    let lower_matches = child_index == 0
        || child_index
            .checked_sub(1)
            .and_then(|previous| records.get(previous))
            .and_then(link_name_hash)
            .is_none_or(|hash| target_hash >= hash);
    let upper_matches = child_index == records.len()
        || records
            .get(child_index)
            .and_then(link_name_hash)
            .is_none_or(|hash| target_hash <= hash);
    lower_matches && upper_matches
}

fn validate_btree_v2_depth(depth: u16) -> Result<()> {
    if depth > MAX_BTREE_V2_DEPTH {
        return Err(Error::InvalidData(format!(
            "B-tree v2 depth {depth} exceeds traversal limit {MAX_BTREE_V2_DEPTH}"
        )));
    }
    Ok(())
}

fn enter_btree_v2_node(
    visited: &mut BTreeMap<u64, u64>,
    address: u64,
    node_size: u32,
) -> Result<()> {
    record_non_overlapping_range(
        visited,
        address,
        u64::from(node_size),
        "B-tree v2 traversal",
    )
}

fn push_btree_v2_record(
    records: &mut Vec<BTreeV2Record>,
    record: BTreeV2Record,
    total_records: u64,
) -> Result<()> {
    let next = records.len().checked_add(1).ok_or_else(|| {
        Error::InvalidData("B-tree v2 collected record count overflows usize".into())
    })?;
    if next > MAX_BTREE_V2_COLLECTED_RECORDS {
        return Err(Error::InvalidData(format!(
            "B-tree v2 traversal exceeded record limit {MAX_BTREE_V2_COLLECTED_RECORDS}"
        )));
    }
    if u64::try_from(next).map_or(true, |n| n > total_records) {
        return Err(Error::InvalidData(format!(
            "B-tree v2 emitted more records than header total_records ({total_records})"
        )));
    }
    records.push(record);
    Ok(())
}

// ---------------------------------------------------------------------------
// Node parsing
// ---------------------------------------------------------------------------

/// Compute the number of bytes needed to represent `max_records` as an
/// unsigned integer (used for the record counts in internal nodes). Any byte
/// width is possible, as in libhdf5's `H5VM_limit_enc_size`.
fn num_records_size(max_records: u64) -> usize {
    ((max_records.max(1).ilog2() / 8) as usize).saturating_add(1)
}

/// Compute the maximum number of records that fit in a leaf node.
fn max_leaf_records(node_size: u32, record_size: u16) -> u64 {
    // Leaf node overhead: signature(4) + version(1) + type(1) + checksum(4) = 10
    let overhead = 10u32;
    if node_size <= overhead || record_size == 0 {
        return 0;
    }
    u64::from(node_size.saturating_sub(overhead))
        .checked_div(u64::from(record_size))
        .unwrap_or(0)
}

/// Compute the maximum number of records that fit in an internal node whose
/// child pointers take `pointer_size` bytes each.
fn max_internal_records(node_size: u32, record_size: u16, pointer_size: u64) -> u64 {
    // Internal node overhead: signature(4) + version(1) + type(1) + checksum(4) = 10
    // n * record_size + (n + 1) * pointer_size + overhead <= node_size
    let reserved = pointer_size.saturating_add(10);
    if u64::from(node_size) <= reserved || record_size == 0 {
        return 0;
    }
    u64::from(node_size)
        .saturating_sub(reserved)
        .checked_div(u64::from(record_size).saturating_add(pointer_size))
        .unwrap_or(0)
}

/// Widths of the two record counts stored beside each child pointer of an
/// internal node at `depth`: the records in the child, and, above depth 1, the
/// records in the child and everything below it.
///
/// As in libhdf5's `H5B2__hdr_init`, the first is sized for a full leaf at every
/// depth, because a leaf holds the most records, and the second for the most
/// records a subtree of that height can hold.
fn child_count_sizes(header: &BTreeV2Header, offset_size: u8, depth: u16) -> (usize, usize) {
    let leaf_records = max_leaf_records(header.node_size, header.record_size);
    let child_size = num_records_size(leaf_records);

    let mut subtree_records = leaf_records;
    let mut total_size = 0;
    for _ in 1..depth {
        let pointer_size =
            u64::from(offset_size).saturating_add(child_size.saturating_add(total_size) as u64);
        let records = max_internal_records(header.node_size, header.record_size, pointer_size);
        subtree_records = records
            .saturating_add(1)
            .saturating_mul(subtree_records)
            .saturating_add(records);
        total_size = num_records_size(subtree_records);
    }
    (child_size, total_size)
}

fn node_checksum_bounds(
    cursor: &Cursor<'_>,
    start: u64,
    node_size: u32,
    compact_end: u64,
    context: &'static str,
) -> Result<usize> {
    let start = usize::try_from(start)
        .map_err(|_| Error::InvalidData(format!("B-tree v2 {context} offset is too large")))?;
    let node_size = usize::try_from(node_size)
        .map_err(|_| Error::InvalidData(format!("B-tree v2 {context} size is too large")))?;
    if node_size < 10 {
        return Err(Error::InvalidData(format!(
            "B-tree v2 {context} node is too small: {node_size} bytes"
        )));
    }

    let checksum_pos = usize::try_from(compact_end)
        .map_err(|_| Error::InvalidData(format!("B-tree v2 {context} checksum is too large")))?;
    if checksum_pos < start {
        return Err(Error::InvalidData(format!(
            "B-tree v2 {context} payload starts before node"
        )));
    }
    let node_end = start
        .checked_add(node_size)
        .ok_or_else(|| Error::InvalidData(format!("B-tree v2 {context} size overflow")))?;

    if node_end > cursor.data().len() {
        return Err(Error::UnexpectedEof {
            offset: start as u64,
            needed: node_size as u64,
            available: cursor.data().len().saturating_sub(start) as u64,
        });
    }
    let checksum_end = checksum_pos
        .checked_add(4)
        .ok_or_else(|| Error::InvalidData(format!("B-tree v2 {context} checksum overflow")))?;
    if checksum_end > node_end {
        return Err(Error::InvalidData(format!(
            "B-tree v2 {context} contents exceed node size"
        )));
    }

    Ok(checksum_pos)
}

fn verify_node_checksum(
    cursor: &mut Cursor<'_>,
    start: u64,
    node_size: u32,
    compact_end: u64,
    context: &'static str,
) -> Result<()> {
    let checksum_pos = node_checksum_bounds(cursor, start, node_size, compact_end, context)?;
    cursor.set_position(checksum_pos as u64);
    let stored_checksum = cursor.read_u32_le()?;
    let start_index = usize::try_from(start)
        .map_err(|_| Error::InvalidData(format!("B-tree v2 {context} offset is too large")))?;
    let hashed = cursor
        .data()
        .get(start_index..checksum_pos)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "B-tree v2 {context} checksum range is out of bounds"
            ))
        })?;
    let computed = jenkins_lookup3(hashed);
    if computed != stored_checksum {
        return Err(Error::ChecksumMismatch {
            expected: stored_checksum,
            actual: computed,
        });
    }
    Ok(())
}

/// Parse a leaf node and collect its records.
#[expect(
    clippy::too_many_arguments,
    reason = "internal B-tree v2 leaf node parser"
)]
fn parse_leaf_node(
    cursor: &mut Cursor,
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
    link_name_hash: Option<u32>,
    num_records: u64,
    heap_id_len: usize,
    records: &mut Vec<BTreeV2Record>,
) -> Result<()> {
    let start = cursor.position();

    let sig = cursor.read_bytes(4)?;
    if sig != BTLF_SIGNATURE {
        return Err(Error::InvalidBTreeV2Signature {
            context: "leaf node",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::UnsupportedBTreeVersion(version));
    }

    let node_type = cursor.read_u8()?;
    if node_type != header.btree_type {
        return Err(Error::InvalidData(format!(
            "B-tree v2 leaf node type mismatch: header says {}, node says {}",
            header.btree_type, node_type
        )));
    }

    for _ in 0..num_records {
        let record = parse_record(
            cursor,
            header.btree_type,
            header.record_size,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            heap_id_len,
        )?;
        if record_matches_query(&record, chunk_dims, chunks, link_name_hash) {
            push_btree_v2_record(records, record, header.total_records)?;
        }
    }

    verify_node_checksum(
        cursor,
        start,
        header.node_size,
        cursor.position(),
        "leaf node",
    )?;

    Ok(())
}

struct ParsedInternalNode {
    node_records: Vec<BTreeV2Record>,
    child_addresses: Vec<u64>,
    child_nrecords: Vec<u64>,
}

struct InternalNodeLayout<'a> {
    header: &'a BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &'a [u32],
    num_records: u64,
    depth: u16,
    heap_id_len: usize,
}

struct InternalNodeQuery<'a> {
    header: &'a BTreeV2Header,
    offset_size: u8,
    chunk_dims: &'a [u32],
    chunks: ChunkQuery<'a>,
    link_name_hash: Option<u32>,
    depth: u16,
}

fn parse_internal_node_contents(
    cursor: &mut Cursor<'_>,
    layout: &InternalNodeLayout<'_>,
) -> Result<ParsedInternalNode> {
    let start = cursor.position();

    let sig = cursor.read_bytes(4)?;
    if sig != BTIN_SIGNATURE {
        return Err(Error::InvalidBTreeV2Signature {
            context: "internal node",
        });
    }

    let version = cursor.read_u8()?;
    if version != 0 {
        return Err(Error::UnsupportedBTreeVersion(version));
    }

    let node_type = cursor.read_u8()?;
    if node_type != layout.header.btree_type {
        return Err(Error::InvalidData(format!(
            "B-tree v2 internal node type mismatch: header says {}, node says {}",
            layout.header.btree_type, node_type
        )));
    }

    let (nrec_bytes, total_nrec_bytes) =
        child_count_sizes(layout.header, layout.offset_size, layout.depth);

    // Per the HDF5 spec the layout is:
    // record[0], record[1], ..., record[n-1],
    // child_ptr[0], nrec[0], total[0], ..., child_ptr[n], nrec[n], total[n]
    let mut node_records = Vec::with_capacity(bounded_capacity(layout.num_records, cursor));
    for _ in 0..layout.num_records {
        let record = parse_record(
            cursor,
            layout.header.btree_type,
            layout.header.record_size,
            layout.offset_size,
            layout.length_size,
            layout.ndims,
            layout.chunk_dims,
            layout.heap_id_len,
        )?;
        node_records.push(record);
    }

    // Read child node pointers (num_records + 1 of them).
    let num_children = child_pointer_count(layout.num_records)?;
    // A "total records" field is present for each child when depth > 1.
    let has_total_records = layout.depth > 1;

    let mut child_addresses = Vec::with_capacity(bounded_capacity(num_children as u64, cursor));
    let mut child_nrecords: Vec<u64> =
        Vec::with_capacity(bounded_capacity(num_children as u64, cursor));

    for _ in 0..num_children {
        child_addresses.push(cursor.read_offset(layout.offset_size)?);
        child_nrecords.push(cursor.read_uvar(nrec_bytes)?);
        if has_total_records {
            cursor.read_uvar(total_nrec_bytes)?;
        }
    }

    let compact_end = cursor.position();
    verify_node_checksum(
        cursor,
        start,
        layout.header.node_size,
        compact_end,
        "internal node",
    )?;

    Ok(ParsedInternalNode {
        node_records,
        child_addresses,
        child_nrecords,
    })
}

fn visit_internal_node_children(
    parsed: &ParsedInternalNode,
    query: &InternalNodeQuery<'_>,
    records: &mut Vec<BTreeV2Record>,
    mut visit_child: impl FnMut(u64, u64, u16, &mut Vec<BTreeV2Record>) -> Result<()>,
) -> Result<()> {
    // HDF5's v2 B-tree iterator visits child[i], then record[i], then the
    // final child. Internal-node records are real records, not only separators.
    let child_depth = query.depth.saturating_sub(1);
    for (i, ((record, &child_addr), &child_nrec)) in parsed
        .node_records
        .iter()
        .zip(&parsed.child_addresses)
        .zip(&parsed.child_nrecords)
        .enumerate()
    {
        if !Cursor::is_undefined_offset(child_addr, query.offset_size)
            && child_may_match_link_name_hash(&parsed.node_records, i, query.link_name_hash)
            && child_may_match_chunks(&parsed.node_records, i, query.chunk_dims, query.chunks)
        {
            visit_child(child_addr, child_nrec, child_depth, records)?;
        }

        if record_matches_query(record, query.chunk_dims, query.chunks, query.link_name_hash) {
            push_btree_v2_record(records, record.clone(), query.header.total_records)?;
        }
    }

    let final_child_index = parsed.node_records.len();
    let (Some(&final_child_addr), Some(&final_child_nrec)) = (
        parsed.child_addresses.get(final_child_index),
        parsed.child_nrecords.get(final_child_index),
    ) else {
        return Err(Error::InvalidData(
            "B-tree v2 internal node is missing its final child pointer".into(),
        ));
    };
    if !Cursor::is_undefined_offset(final_child_addr, query.offset_size)
        && child_may_match_link_name_hash(
            &parsed.node_records,
            final_child_index,
            query.link_name_hash,
        )
        && child_may_match_chunks(
            &parsed.node_records,
            final_child_index,
            query.chunk_dims,
            query.chunks,
        )
    {
        visit_child(final_child_addr, final_child_nrec, child_depth, records)?;
    }

    Ok(())
}

/// Parse an internal node, collecting child addresses and recursing.
#[expect(
    clippy::too_many_arguments,
    reason = "recursive B-tree v2 traversal state"
)]
fn parse_internal_node(
    data: &[u8],
    address: u64,
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
    link_name_hash: Option<u32>,
    num_records: u64,
    depth: u16,
    heap_id_len: usize,
    visited: &mut BTreeMap<u64, u64>,
    records: &mut Vec<BTreeV2Record>,
) -> Result<()> {
    if depth == 0 {
        return Err(Error::InvalidData(
            "B-tree v2 internal node traversal reached depth zero".into(),
        ));
    }
    enter_btree_v2_node(visited, address, header.node_size)?;

    let mut cursor = Cursor::new(data);
    cursor.set_position(address);

    let parsed = parse_internal_node_contents(
        &mut cursor,
        &InternalNodeLayout {
            header,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            num_records,
            depth,
            heap_id_len,
        },
    )?;

    visit_internal_node_children(
        &parsed,
        &InternalNodeQuery {
            header,
            offset_size,
            chunk_dims,
            chunks,
            link_name_hash,
            depth,
        },
        records,
        |child_addr, child_nrec, child_depth, records| {
            if child_depth == 0 {
                enter_btree_v2_node(visited, child_addr, header.node_size)?;
                let mut child_cursor = Cursor::new(data);
                child_cursor.set_position(child_addr);
                parse_leaf_node(
                    &mut child_cursor,
                    header,
                    offset_size,
                    length_size,
                    ndims,
                    chunk_dims,
                    chunks,
                    link_name_hash,
                    child_nrec,
                    heap_id_len,
                    records,
                )
            } else {
                parse_internal_node(
                    data,
                    child_addr,
                    header,
                    offset_size,
                    length_size,
                    ndims,
                    chunk_dims,
                    chunks,
                    link_name_hash,
                    child_nrec,
                    child_depth,
                    heap_id_len,
                    visited,
                    records,
                )
            }
        },
    )
}

// ---------------------------------------------------------------------------
// Public traversal
// ---------------------------------------------------------------------------

/// Collect all records from a B-tree v2 by traversing from the root.
///
/// `header` must be a previously parsed `BTreeV2Header`. `data` is the full
/// file buffer. `ndims` is needed for chunk index record types (10 and 11).
pub fn collect_btree_v2_records(
    data: &[u8],
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<BTreeV2Record>> {
    collect_btree_v2_records_with_link_hash(
        data,
        header,
        offset_size,
        length_size,
        ndims,
        chunk_dims,
        ChunkQuery {
            bounds: chunk_bounds,
            set: None,
        },
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal B-tree v2 record collector"
)]
fn collect_btree_v2_records_with_link_hash(
    data: &[u8],
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
    link_name_hash: Option<u32>,
) -> Result<Vec<BTreeV2Record>> {
    if Cursor::is_undefined_offset(header.root_node_address, offset_size) {
        return Ok(Vec::new());
    }

    if header.total_records == 0 || header.num_records_in_root == 0 {
        return Ok(Vec::new());
    }
    validate_btree_v2_depth(header.depth)?;

    // Determine heap_id_len from the record_size and btree_type.
    let heap_id_len = compute_heap_id_len(header);

    let mut records = Vec::new();
    let mut visited = BTreeMap::new();

    if header.depth == 0 {
        // Root is a leaf node.
        enter_btree_v2_node(&mut visited, header.root_node_address, header.node_size)?;
        let mut cursor = Cursor::new(data);
        cursor.set_position(header.root_node_address);
        parse_leaf_node(
            &mut cursor,
            header,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            chunks,
            link_name_hash,
            u64::from(header.num_records_in_root),
            heap_id_len,
            &mut records,
        )?;
    } else {
        // Root is an internal node.
        parse_internal_node(
            data,
            header.root_node_address,
            header,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            chunks,
            link_name_hash,
            u64::from(header.num_records_in_root),
            header.depth,
            heap_id_len,
            &mut visited,
            &mut records,
        )?;
    }

    Ok(records)
}

/// Collect link-name records whose stored hash matches `target_hash`.
#[cfg(test)]
pub(crate) fn collect_btree_v2_link_name_hash_records(
    data: &[u8],
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    target_hash: u32,
) -> Result<Vec<BTreeV2Record>> {
    collect_btree_v2_records_with_link_hash(
        data,
        header,
        offset_size,
        length_size,
        None,
        &[],
        ChunkQuery::default(),
        Some(target_hash),
    )
}

/// Collect the records of a B-tree v2 from random-access storage, skipping
/// children that cannot hold a chunk `query` collects.
pub(crate) fn collect_btree_v2_records_query_storage(
    storage: &dyn Storage,
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    query: ChunkQuery<'_>,
) -> Result<Vec<BTreeV2Record>> {
    collect_btree_v2_records_storage_with_link_hash(
        storage,
        header,
        offset_size,
        length_size,
        ndims,
        chunk_dims,
        query,
        None,
    )
}

/// Collect all records from a B-tree v2 using random-access storage.
pub fn collect_btree_v2_records_storage(
    storage: &dyn Storage,
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<BTreeV2Record>> {
    collect_btree_v2_records_storage_with_link_hash(
        storage,
        header,
        offset_size,
        length_size,
        ndims,
        chunk_dims,
        ChunkQuery {
            bounds: chunk_bounds,
            set: None,
        },
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal storage-backed B-tree v2 record collector"
)]
fn collect_btree_v2_records_storage_with_link_hash(
    storage: &dyn Storage,
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunks: ChunkQuery<'_>,
    link_name_hash: Option<u32>,
) -> Result<Vec<BTreeV2Record>> {
    if Cursor::is_undefined_offset(header.root_node_address, offset_size) {
        return Ok(Vec::new());
    }

    if header.total_records == 0 || header.num_records_in_root == 0 {
        return Ok(Vec::new());
    }
    validate_btree_v2_depth(header.depth)?;

    let node_len = usize::try_from(header.node_size).map_err(|_| {
        Error::InvalidData("B-tree v2 node size exceeds platform usize capacity".into())
    })?;
    crate::io::check_metadata_read_len(
        node_len,
        crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
        None,
        if header.depth == 0 {
            "B-tree v2 leaf node"
        } else {
            "B-tree v2 internal node"
        },
    )?;

    let ctx = BTreeV2StorageContext {
        storage,
        header,
        offset_size,
        length_size,
        ndims,
        chunk_dims,
        chunks,
        link_name_hash,
        heap_id_len: compute_heap_id_len(header),
        node_len,
        nodes_per_batch: MAX_BTREE_V2_BATCH_BYTES
            .checked_div(node_len.max(1))
            .unwrap_or(1)
            .max(1),
    };

    let mut visited = BTreeMap::new();
    let mut internal_emitted = 0usize;
    let mut slots = vec![BTreeV2Slot::Child {
        address: header.root_node_address,
        num_records: u64::from(header.num_records_in_root),
    }];

    for depth in (1..=header.depth).rev() {
        slots =
            expand_internal_level_storage(&ctx, depth, slots, &mut visited, &mut internal_emitted)?;
    }

    collect_leaf_level_storage(&ctx, slots, &mut visited)
}

/// Collect link-name records whose stored hash matches `target_hash`.
pub(crate) fn collect_btree_v2_link_name_hash_records_storage(
    storage: &dyn Storage,
    header: &BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    target_hash: u32,
) -> Result<Vec<BTreeV2Record>> {
    collect_btree_v2_records_storage_with_link_hash(
        storage,
        header,
        offset_size,
        length_size,
        None,
        &[],
        ChunkQuery::default(),
        Some(target_hash),
    )
}

struct BTreeV2StorageContext<'a> {
    storage: &'a dyn Storage,
    header: &'a BTreeV2Header,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &'a [u32],
    chunks: ChunkQuery<'a>,
    link_name_hash: Option<u32>,
    heap_id_len: usize,
    node_len: usize,
    nodes_per_batch: usize,
}

enum BTreeV2Slot {
    Child { address: u64, num_records: u64 },
    Record(BTreeV2Record),
}

enum V2BatchBytes {
    Single(crate::storage::StorageBuffer),
    Multi { buf: Vec<u8>, node_len: usize },
}

impl V2BatchBytes {
    fn slice(&self, index: usize) -> Option<&[u8]> {
        match self {
            Self::Single(buf) => (index == 0).then_some(buf.as_ref()),
            Self::Multi { buf, node_len } => {
                let start = index.checked_mul(*node_len)?;
                let end = start.checked_add(*node_len)?;
                buf.get(start..end)
            }
        }
    }
}

fn read_v2_node_batch(
    storage: &dyn Storage,
    addresses: &[u64],
    node_len: usize,
) -> Result<V2BatchBytes> {
    if let [address] = addresses {
        return Ok(V2BatchBytes::Single(
            storage.read_range(*address, node_len)?,
        ));
    }

    let total_bytes = addresses
        .len()
        .checked_mul(node_len)
        .ok_or_else(|| Error::InvalidData("B-tree v2 batch buffer size overflows usize".into()))?;
    let mut buf = vec![0u8; total_bytes];
    {
        let mut ops = Vec::with_capacity(addresses.len());
        let mut rest = buf.as_mut_slice();
        for &address in addresses {
            let (head, tail) = rest.split_at_mut_checked(node_len).ok_or_else(|| {
                Error::InvalidData("B-tree v2 batch buffer split out of bounds".into())
            })?;
            ops.push((address, head));
            rest = tail;
        }
        storage.read_ranges_into(&mut ops)?;
    }

    Ok(V2BatchBytes::Multi { buf, node_len })
}

fn check_btree_v2_record_budget(current: usize, total_records: u64) -> Result<usize> {
    let next = current.checked_add(1).ok_or_else(|| {
        Error::InvalidData("B-tree v2 collected record count overflows usize".into())
    })?;
    if next > MAX_BTREE_V2_COLLECTED_RECORDS {
        return Err(Error::InvalidData(format!(
            "B-tree v2 traversal exceeded record limit {MAX_BTREE_V2_COLLECTED_RECORDS}"
        )));
    }
    if u64::try_from(next).map_or(true, |n| n > total_records) {
        return Err(Error::InvalidData(format!(
            "B-tree v2 emitted more records than header total_records ({total_records})"
        )));
    }
    Ok(next)
}

fn expand_internal_level_storage(
    ctx: &BTreeV2StorageContext<'_>,
    depth: u16,
    slots: Vec<BTreeV2Slot>,
    visited: &mut BTreeMap<u64, u64>,
    internal_emitted: &mut usize,
) -> Result<Vec<BTreeV2Slot>> {
    let mut children: Vec<(u64, u64)> = Vec::new();
    for slot in &slots {
        if let BTreeV2Slot::Child {
            address,
            num_records,
        } = *slot
        {
            children.push((address, num_records));
        }
    }
    if children.is_empty() {
        return Ok(slots);
    }

    let mut next_slots = Vec::new();
    let mut slot_iter = slots.into_iter();
    let mut child_start = 0usize;

    while child_start < children.len() {
        let child_end = child_start
            .saturating_add(ctx.nodes_per_batch)
            .min(children.len());
        let chunk = children.get(child_start..child_end).ok_or_else(|| {
            Error::InvalidData("B-tree v2 internal frontier chunk out of bounds".into())
        })?;

        let mut addresses = Vec::with_capacity(chunk.len());
        for &(address, _) in chunk {
            enter_btree_v2_node(visited, address, ctx.header.node_size)?;
            addresses.push(address);
        }

        let batch_bytes = read_v2_node_batch(ctx.storage, &addresses, ctx.node_len)?;

        let mut consumed = 0usize;
        while consumed < chunk.len() {
            let Some(slot) = slot_iter.next() else {
                break;
            };
            match slot {
                BTreeV2Slot::Record(record) => next_slots.push(BTreeV2Slot::Record(record)),
                BTreeV2Slot::Child { num_records, .. } => {
                    let node_slice = batch_bytes.slice(consumed).ok_or_else(|| {
                        Error::InvalidData("B-tree v2 internal batch slice out of bounds".into())
                    })?;
                    consumed = consumed.saturating_add(1);

                    let mut cursor = Cursor::new(node_slice);
                    let parsed = parse_internal_node_contents(
                        &mut cursor,
                        &InternalNodeLayout {
                            header: ctx.header,
                            offset_size: ctx.offset_size,
                            length_size: ctx.length_size,
                            ndims: ctx.ndims,
                            chunk_dims: ctx.chunk_dims,
                            num_records,
                            depth,
                            heap_id_len: ctx.heap_id_len,
                        },
                    )?;

                    for (i, ((record, &child_addr), &child_nrec)) in parsed
                        .node_records
                        .iter()
                        .zip(&parsed.child_addresses)
                        .zip(&parsed.child_nrecords)
                        .enumerate()
                    {
                        if !Cursor::is_undefined_offset(child_addr, ctx.offset_size)
                            && child_may_match_link_name_hash(
                                &parsed.node_records,
                                i,
                                ctx.link_name_hash,
                            )
                            && child_may_match_chunks(
                                &parsed.node_records,
                                i,
                                ctx.chunk_dims,
                                ctx.chunks,
                            )
                        {
                            next_slots.push(BTreeV2Slot::Child {
                                address: child_addr,
                                num_records: child_nrec,
                            });
                        }

                        if record_matches_query(
                            record,
                            ctx.chunk_dims,
                            ctx.chunks,
                            ctx.link_name_hash,
                        ) {
                            *internal_emitted = check_btree_v2_record_budget(
                                *internal_emitted,
                                ctx.header.total_records,
                            )?;
                            next_slots.push(BTreeV2Slot::Record(record.clone()));
                        }
                    }

                    let final_child_index = parsed.node_records.len();
                    let (Some(&final_child_addr), Some(&final_child_nrec)) = (
                        parsed.child_addresses.get(final_child_index),
                        parsed.child_nrecords.get(final_child_index),
                    ) else {
                        return Err(Error::InvalidData(
                            "B-tree v2 internal node is missing its final child pointer".into(),
                        ));
                    };
                    if !Cursor::is_undefined_offset(final_child_addr, ctx.offset_size)
                        && child_may_match_link_name_hash(
                            &parsed.node_records,
                            final_child_index,
                            ctx.link_name_hash,
                        )
                        && child_may_match_chunks(
                            &parsed.node_records,
                            final_child_index,
                            ctx.chunk_dims,
                            ctx.chunks,
                        )
                    {
                        next_slots.push(BTreeV2Slot::Child {
                            address: final_child_addr,
                            num_records: final_child_nrec,
                        });
                    }
                }
            }
        }

        child_start = child_end;
    }

    for slot in slot_iter {
        if let BTreeV2Slot::Record(record) = slot {
            next_slots.push(BTreeV2Slot::Record(record));
        }
    }

    Ok(next_slots)
}

fn collect_leaf_level_storage(
    ctx: &BTreeV2StorageContext<'_>,
    slots: Vec<BTreeV2Slot>,
    visited: &mut BTreeMap<u64, u64>,
) -> Result<Vec<BTreeV2Record>> {
    let mut leaves: Vec<(u64, u64)> = Vec::new();
    for slot in &slots {
        if let BTreeV2Slot::Child {
            address,
            num_records,
        } = *slot
        {
            leaves.push((address, num_records));
        }
    }

    let mut records = Vec::new();
    let mut slot_iter = slots.into_iter();
    let mut leaf_start = 0usize;

    while leaf_start < leaves.len() {
        let leaf_end = leaf_start
            .saturating_add(ctx.nodes_per_batch)
            .min(leaves.len());
        let chunk = leaves.get(leaf_start..leaf_end).ok_or_else(|| {
            Error::InvalidData("B-tree v2 leaf frontier chunk out of bounds".into())
        })?;

        let mut addresses = Vec::with_capacity(chunk.len());
        for &(address, _) in chunk {
            enter_btree_v2_node(visited, address, ctx.header.node_size)?;
            addresses.push(address);
        }

        let batch_bytes = read_v2_node_batch(ctx.storage, &addresses, ctx.node_len)?;

        let mut consumed = 0usize;
        while consumed < chunk.len() {
            let Some(slot) = slot_iter.next() else {
                break;
            };
            match slot {
                BTreeV2Slot::Record(record) => {
                    push_btree_v2_record(&mut records, record, ctx.header.total_records)?;
                }
                BTreeV2Slot::Child { num_records, .. } => {
                    let node_slice = batch_bytes.slice(consumed).ok_or_else(|| {
                        Error::InvalidData("B-tree v2 leaf batch slice out of bounds".into())
                    })?;
                    consumed = consumed.saturating_add(1);

                    let mut cursor = Cursor::new(node_slice);
                    parse_leaf_node(
                        &mut cursor,
                        ctx.header,
                        ctx.offset_size,
                        ctx.length_size,
                        ctx.ndims,
                        ctx.chunk_dims,
                        ctx.chunks,
                        ctx.link_name_hash,
                        num_records,
                        ctx.heap_id_len,
                        &mut records,
                    )?;
                }
            }
        }

        leaf_start = leaf_end;
    }

    for slot in slot_iter {
        if let BTreeV2Slot::Record(record) = slot {
            push_btree_v2_record(&mut records, record, ctx.header.total_records)?;
        }
    }

    Ok(records)
}

/// Compute the heap ID length from the record size and tree type.
///
/// For link/attribute B-trees (types 5, 6, 8, 9), the heap ID occupies
/// the bytes not used by the fixed fields. For chunk types (10, 11) or
/// unknown types, return 0 (heap_id is not used).
fn compute_heap_id_len(header: &BTreeV2Header) -> usize {
    let rs = header.record_size as usize;
    match header.btree_type {
        5 => rs.saturating_sub(4),         // hash(4)
        6 => rs.saturating_sub(8),         // order(8)
        8 => rs.saturating_sub(4 + 1 + 4), // hash(4) + flags(1) + creation_order(4)
        9 => rs.saturating_sub(1 + 4),     // flags(1) + order(4)
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal BTHD with the given parameters.
    #[expect(
        clippy::too_many_arguments,
        reason = "test helper for building B-tree v2 headers"
    )]
    fn build_header(
        btree_type: u8,
        node_size: u32,
        record_size: u16,
        depth: u16,
        root_node_address: u64,
        num_records_in_root: u16,
        total_records: u64,
        offset_size: u8,
        length_size: u8,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"BTHD");
        buf.push(0); // version
        buf.push(btree_type);
        buf.extend_from_slice(&node_size.to_le_bytes());
        buf.extend_from_slice(&record_size.to_le_bytes());
        buf.extend_from_slice(&depth.to_le_bytes());
        buf.push(75); // split percent
        buf.push(40); // merge percent
        match offset_size {
            4 => buf.extend_from_slice(&(root_node_address as u32).to_le_bytes()),
            8 => buf.extend_from_slice(&root_node_address.to_le_bytes()),
            _ => panic!("unsupported"),
        }
        buf.extend_from_slice(&num_records_in_root.to_le_bytes());
        match length_size {
            4 => buf.extend_from_slice(&(total_records as u32).to_le_bytes()),
            8 => buf.extend_from_slice(&total_records.to_le_bytes()),
            _ => panic!("unsupported"),
        }
        // Compute and append checksum.
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    #[test]
    fn parse_header() {
        let data = build_header(5, 4096, 12, 0, 0x1000, 3, 3, 8, 8);
        let mut cursor = Cursor::new(&data);
        let hdr = BTreeV2Header::parse(&mut cursor, 8, 8).unwrap();

        assert_eq!(hdr.btree_type, 5);
        assert_eq!(hdr.node_size, 4096);
        assert_eq!(hdr.record_size, 12);
        assert_eq!(hdr.depth, 0);
        assert_eq!(hdr.split_percent, 75);
        assert_eq!(hdr.merge_percent, 40);
        assert_eq!(hdr.root_node_address, 0x1000);
        assert_eq!(hdr.num_records_in_root, 3);
        assert_eq!(hdr.total_records, 3);
    }

    #[test]
    fn bad_signature() {
        let mut data = build_header(5, 4096, 12, 0, 0x1000, 0, 0, 8, 8);
        data[0] = b'X';
        let mut cursor = Cursor::new(&data);
        assert!(matches!(
            BTreeV2Header::parse(&mut cursor, 8, 8),
            Err(Error::InvalidBTreeV2Signature { .. })
        ));
    }

    #[test]
    fn bad_checksum() {
        let mut data = build_header(5, 4096, 12, 0, 0x1000, 0, 0, 8, 8);
        // Corrupt a byte in the middle.
        data[6] = 0xFF;
        let mut cursor = Cursor::new(&data);
        assert!(matches!(
            BTreeV2Header::parse(&mut cursor, 8, 8),
            Err(Error::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn collect_empty_tree() {
        let header = BTreeV2Header {
            btree_type: 5,
            node_size: 4096,
            record_size: 12,
            depth: 0,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: u64::MAX,
            num_records_in_root: 0,
            total_records: 0,
        };
        let data = vec![0u8; 100];
        let records = collect_btree_v2_records(&data, &header, 8, 8, None, &[], None).unwrap();
        assert!(records.is_empty());
    }

    #[test]
    fn heap_id_len_uses_record_type_sizes() {
        // Type 5: record_size - 4
        let h5 = BTreeV2Header {
            btree_type: 5,
            record_size: 12,
            node_size: 0,
            depth: 0,
            split_percent: 0,
            merge_percent: 0,
            root_node_address: 0,
            num_records_in_root: 0,
            total_records: 0,
        };
        assert_eq!(compute_heap_id_len(&h5), 8);

        // Type 8: record_size - 9
        let h8 = BTreeV2Header {
            btree_type: 8,
            record_size: 17,
            ..h5
        };
        assert_eq!(compute_heap_id_len(&h8), 8);

        // Type 9: record_size - flags(1) - order(4)
        let h9 = BTreeV2Header {
            btree_type: 9,
            record_size: 13,
            ..h5
        };
        assert_eq!(compute_heap_id_len(&h9), 8);
    }

    #[test]
    fn parse_attribute_name_record_uses_on_disk_field_order() {
        let heap_id = [0x00, 0xbe, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x00];
        let mut data = heap_id.to_vec();
        data.push(0x02);
        data.extend_from_slice(&6u32.to_le_bytes());
        data.extend_from_slice(&0x0396_dda5u32.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let record = parse_record(&mut cursor, 8, data.len() as u16, 8, 8, None, &[], 8).unwrap();
        match record {
            BTreeV2Record::AttributeNameHash {
                hash,
                flags,
                creation_order,
                heap_id: parsed_heap_id,
            } => {
                assert_eq!(parsed_heap_id, heap_id);
                assert_eq!(flags, 0x02);
                assert_eq!(creation_order, 6);
                assert_eq!(hash, 0x0396_dda5);
            }
            other => panic!("expected attribute-name record, got {other:?}"),
        }
    }

    #[test]
    fn parse_attribute_creation_order_record_uses_on_disk_field_order() {
        let heap_id = [0x00, 0x16, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x00];
        let mut data = heap_id.to_vec();
        data.push(0x02);
        data.extend_from_slice(&7u32.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let record = parse_record(&mut cursor, 9, data.len() as u16, 8, 8, None, &[], 8).unwrap();
        match record {
            BTreeV2Record::AttributeCreationOrder {
                order,
                heap_id: parsed_heap_id,
            } => {
                assert_eq!(parsed_heap_id, heap_id);
                assert_eq!(order, 7);
            }
            other => panic!("expected attribute-creation-order record, got {other:?}"),
        }
    }

    #[test]
    fn max_leaf_records_accounts_for_node_overhead() {
        // node_size=4096, record_size=12, overhead=10
        // => (4096 - 10) / 12 = 340
        assert_eq!(max_leaf_records(4096, 12), 340);
    }

    #[test]
    fn record_count_size_scales_at_integer_boundaries() {
        assert_eq!(num_records_size(0), 1);
        assert_eq!(num_records_size(255), 1);
        assert_eq!(num_records_size(256), 2);
        assert_eq!(num_records_size(65535), 2);
        assert_eq!(num_records_size(65536), 3);
        assert_eq!(num_records_size(0xFF_FFFF), 3);
        assert_eq!(num_records_size(0x100_0000), 4);
        assert_eq!(num_records_size(u64::MAX), 8);
    }

    #[test]
    fn child_count_sizes_match_libhdf5() {
        // A dense link name index: 512-byte nodes of 11-byte records, so 45 to a leaf.
        let header = BTreeV2Header {
            btree_type: 5,
            node_size: 512,
            record_size: 11,
            depth: 0,
            split_percent: 100,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 0,
            total_records: 0,
        };
        assert_eq!(child_count_sizes(&header, 8, 1), (1, 0));
        // 24 records and 25 leaves hold 1149 records.
        assert_eq!(child_count_sizes(&header, 8, 2), (1, 2));
        // 22 records and 23 of those subtrees hold 26449.
        assert_eq!(child_count_sizes(&header, 8, 3), (1, 2));
        // And 23 of those hold 608349.
        assert_eq!(child_count_sizes(&header, 8, 4), (1, 3));
    }

    #[test]
    fn parse_huge_indirect_record() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        data.extend_from_slice(&99u64.to_le_bytes());
        data.extend_from_slice(&7u64.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let record = parse_record(&mut cursor, 1, data.len() as u16, 8, 8, None, &[], 0).unwrap();
        match record {
            BTreeV2Record::HugeIndirectNonFiltered {
                address,
                length,
                object_id,
            } => {
                assert_eq!(address, 0x1234);
                assert_eq!(length, 99);
                assert_eq!(object_id, 7);
            }
            other => panic!("expected huge record, got {:?}", other),
        }
    }

    #[test]
    fn parse_shared_heap_record() {
        let mut data = Vec::new();
        data.push(0);
        data.extend_from_slice(&0xAABB_CCDDu32.to_le_bytes());
        data.extend_from_slice(&3u32.to_le_bytes());
        data.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(data.len(), 17);
        let mut cursor = Cursor::new(&data);

        let record = parse_record(&mut cursor, 7, data.len() as u16, 8, 8, None, &[], 0).unwrap();
        match record {
            BTreeV2Record::SharedMessageHeap {
                hash,
                reference_count,
                heap_id,
            } => {
                assert_eq!(hash, 0xAABB_CCDD);
                assert_eq!(reference_count, 3);
                assert_eq!(heap_id, vec![1, 2, 3, 4, 5, 6, 7, 8]);
            }
            other => panic!("expected shared heap record, got {:?}", other),
        }
    }

    #[test]
    fn parse_shared_object_header_record() {
        let mut data = Vec::new();
        data.push(1);
        data.extend_from_slice(&0x42F6_D6D4u32.to_le_bytes());
        data.push(0);
        data.push(0x03);
        data.extend_from_slice(&2u16.to_le_bytes());
        data.extend_from_slice(&0x11Au64.to_le_bytes());
        assert_eq!(data.len(), 17);
        let mut cursor = Cursor::new(&data);

        let record = parse_record(&mut cursor, 7, data.len() as u16, 8, 8, None, &[], 0).unwrap();
        match record {
            BTreeV2Record::SharedMessageObjectHeader {
                hash,
                message_type,
                object_header_index,
                object_header_address,
            } => {
                assert_eq!(hash, 0x42F6_D6D4);
                assert_eq!(message_type, 0x03);
                assert_eq!(object_header_index, 2);
                assert_eq!(object_header_address, 0x11A);
            }
            other => panic!("expected shared object-header record, got {:?}", other),
        }
    }

    #[test]
    fn parse_record_rejects_known_record_that_exceeds_record_size() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        data.extend_from_slice(&99u64.to_le_bytes());
        data.extend_from_slice(&7u64.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let err = parse_record(&mut cursor, 1, 16, 8, 8, None, &[], 0).unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(message) if message.contains("consumed 24 bytes but record size is 16"))
        );
    }

    #[test]
    fn parse_chunk_record_rejects_size_shorter_than_address() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let err = parse_record(&mut cursor, 10, 4, 8, 8, None, &[], 0).unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(message) if message.contains("shorter than its address"))
        );
        assert_eq!(cursor.position(), 0);
    }

    #[test]
    fn parse_filtered_chunk_record_rejects_size_shorter_than_fixed_fields() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        data.extend_from_slice(&99u64.to_le_bytes());
        data.extend_from_slice(&0xAu32.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        // One dimension: fixed fields are address(8) + chunk_size(>=1) +
        // filter_mask(4) + offset(8) = 21+, so a 16-byte record is too short.
        let err = parse_record(&mut cursor, 11, 16, 8, 8, Some(1), &[], 0).unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(message) if message.contains("shorter than its fixed fields"))
        );
        assert_eq!(cursor.position(), 0);
    }

    #[test]
    fn parse_chunk_record_scales_offsets_by_chunk_dimensions() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        data.extend_from_slice(&2u64.to_le_bytes());
        data.extend_from_slice(&1u64.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let record = parse_record(
            &mut cursor,
            10,
            data.len() as u16,
            8,
            8,
            Some(2),
            &[5, 7],
            0,
        )
        .unwrap();
        match record {
            BTreeV2Record::ChunkedNonFiltered { address, offsets } => {
                assert_eq!(address, 0x1234);
                assert_eq!(offsets, vec![10, 7]);
            }
            other => panic!("expected non-filtered chunk record, got {:?}", other),
        }
    }

    #[test]
    fn parse_filtered_chunk_record_scales_offsets_by_chunk_dimensions() {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1234u64.to_le_bytes());
        data.extend_from_slice(&99u64.to_le_bytes());
        data.extend_from_slice(&0xAu32.to_le_bytes());
        data.extend_from_slice(&3u64.to_le_bytes());
        data.extend_from_slice(&4u64.to_le_bytes());
        let mut cursor = Cursor::new(&data);

        let record = parse_record(
            &mut cursor,
            11,
            data.len() as u16,
            8,
            8,
            Some(2),
            &[5, 7],
            0,
        )
        .unwrap();
        match record {
            BTreeV2Record::ChunkedFiltered {
                address,
                chunk_size,
                filter_mask,
                offsets,
            } => {
                assert_eq!(address, 0x1234);
                assert_eq!(chunk_size, 99);
                assert_eq!(filter_mask, 0xA);
                assert_eq!(offsets, vec![15, 28]);
            }
            other => panic!("expected filtered chunk record, got {:?}", other),
        }
    }

    #[test]
    fn parse_leaf_with_type5_records() {
        // Build a leaf node with 2 type-5 records (link name hash).
        // record_size = 12 (hash=4 + heap_id=8)
        let record_size: u16 = 12;
        let node_size: u32 = 4096;

        let header = BTreeV2Header {
            btree_type: 5,
            node_size,
            record_size,
            depth: 0,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0, // will point to our leaf
            num_records_in_root: 2,
            total_records: 2,
        };

        // Build the leaf node.
        let mut leaf = Vec::new();
        leaf.extend_from_slice(b"BTLF"); // signature
        leaf.push(0); // version
        leaf.push(5); // type

        // Record 1: hash=0xAABBCCDD, heap_id=[1,2,3,4,5,6,7,8]
        leaf.extend_from_slice(&0xAABBCCDDu32.to_le_bytes());
        leaf.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

        // Record 2: hash=0x11223344, heap_id=[9,10,11,12,13,14,15,16]
        leaf.extend_from_slice(&0x11223344u32.to_le_bytes());
        leaf.extend_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);

        // The checksum covers the populated node payload. The node allocation
        // may be larger and is padded after the checksum.
        let checksum = jenkins_lookup3(&leaf);
        leaf.extend_from_slice(&checksum.to_le_bytes());
        leaf.resize(node_size as usize, 0);

        let mut records = Vec::new();
        let mut cursor = Cursor::new(&leaf);
        parse_leaf_node(
            &mut cursor,
            &header,
            8,
            8,
            None,
            &[],
            ChunkQuery::default(),
            None,
            2,
            8, // heap_id_len
            &mut records,
        )
        .unwrap();

        assert_eq!(records.len(), 2);
        match &records[0] {
            BTreeV2Record::LinkNameHash { hash, heap_id } => {
                assert_eq!(*hash, 0xAABBCCDD);
                assert_eq!(heap_id, &[1, 2, 3, 4, 5, 6, 7, 8]);
            }
            _ => panic!("expected LinkNameHash"),
        }
        match &records[1] {
            BTreeV2Record::LinkNameHash { hash, heap_id } => {
                assert_eq!(*hash, 0x11223344);
                assert_eq!(heap_id, &[9, 10, 11, 12, 13, 14, 15, 16]);
            }
            _ => panic!("expected LinkNameHash"),
        }
    }

    fn build_type5_record(hash: u32, heap_id: [u8; 8]) -> Vec<u8> {
        let mut record = Vec::new();
        record.extend_from_slice(&hash.to_le_bytes());
        record.extend_from_slice(&heap_id);
        record
    }

    fn build_type5_leaf(records: &[(u32, [u8; 8])], node_size: usize) -> Vec<u8> {
        let mut leaf = Vec::new();
        leaf.extend_from_slice(b"BTLF");
        leaf.push(0);
        leaf.push(5);
        for &(hash, heap_id) in records {
            leaf.extend_from_slice(&build_type5_record(hash, heap_id));
        }
        let checksum = jenkins_lookup3(&leaf);
        leaf.extend_from_slice(&checksum.to_le_bytes());
        leaf.resize(node_size, 0);
        leaf
    }

    fn build_type5_internal(
        records: &[(u32, [u8; 8])],
        children: &[(u64, u8)],
        node_size: usize,
    ) -> Vec<u8> {
        assert_eq!(children.len(), records.len() + 1);

        let mut node = Vec::new();
        node.extend_from_slice(b"BTIN");
        node.push(0);
        node.push(5);
        for &(hash, heap_id) in records {
            node.extend_from_slice(&build_type5_record(hash, heap_id));
        }
        for &(address, child_records) in children {
            node.extend_from_slice(&address.to_le_bytes());
            node.push(child_records);
        }
        let checksum = jenkins_lookup3(&node);
        node.extend_from_slice(&checksum.to_le_bytes());
        node.resize(node_size, 0);
        node
    }

    fn link_hashes(records: &[BTreeV2Record]) -> Vec<u32> {
        records
            .iter()
            .map(|record| match record {
                BTreeV2Record::LinkNameHash { hash, .. } => *hash,
                other => panic!("expected LinkNameHash, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn collect_depth_one_tree_includes_internal_records_in_order() {
        // Mirrors HDF5 H5B2__iterate_node: recurse into child[i], visit
        // record[i], then recurse into the final child. Internal-node records
        // are callback records, not just separators.
        let node_size = 128usize;
        let left_addr = node_size as u64;
        let right_addr = (node_size * 2) as u64;
        let header = BTreeV2Header {
            btree_type: 5,
            node_size: node_size as u32,
            record_size: 12,
            depth: 1,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 1,
            total_records: 3,
        };

        let root = build_type5_internal(
            &[(20, [20; 8])],
            &[(left_addr, 1), (right_addr, 1)],
            node_size,
        );
        let left_leaf = build_type5_leaf(&[(10, [10; 8])], node_size);
        let right_leaf = build_type5_leaf(&[(30, [30; 8])], node_size);

        let mut data = vec![0; node_size * 3];
        data[0..node_size].copy_from_slice(&root);
        data[node_size..node_size * 2].copy_from_slice(&left_leaf);
        data[node_size * 2..node_size * 3].copy_from_slice(&right_leaf);

        let records = collect_btree_v2_records(&data, &header, 8, 8, None, &[], None).unwrap();
        assert_eq!(link_hashes(&records), vec![10, 20, 30]);

        let storage = crate::storage::BytesStorage::new(data);
        let records =
            collect_btree_v2_records_storage(&storage, &header, 8, 8, None, &[], None).unwrap();
        assert_eq!(link_hashes(&records), vec![10, 20, 30]);
    }

    #[test]
    fn collect_internal_child_record_count_above_u16() {
        // A node size large enough that a leaf can hold more than u16::MAX
        // records, so the per-child record count is wider than two bytes.
        let node_size = 1_000_000usize;
        let leaf_count = 70_000u32;
        assert!(max_leaf_records(node_size as u32, 12) > u64::from(u16::MAX));
        let header = BTreeV2Header {
            btree_type: 5,
            node_size: node_size as u32,
            record_size: 12,
            depth: 1,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 1,
            total_records: u64::from(leaf_count) + 1,
        };
        assert_eq!(child_count_sizes(&header, 8, 1).0, 3);

        let mut root = Vec::new();
        root.extend_from_slice(b"BTIN");
        root.push(0);
        root.push(5);
        root.extend_from_slice(&build_type5_record(u32::MAX, [0xEE; 8]));
        root.extend_from_slice(&(node_size as u64).to_le_bytes());
        root.extend_from_slice(&leaf_count.to_le_bytes()[..3]);
        root.extend_from_slice(&u64::MAX.to_le_bytes());
        root.extend_from_slice(&[0, 0, 0]);
        let checksum = jenkins_lookup3(&root);
        root.extend_from_slice(&checksum.to_le_bytes());
        root.resize(node_size, 0);

        let leaf_records: Vec<(u32, [u8; 8])> = (0..leaf_count).map(|i| (i, [1; 8])).collect();
        let leaf = build_type5_leaf(&leaf_records, node_size);
        let mut data = root;
        data.extend_from_slice(&leaf);

        let records = collect_btree_v2_records(&data, &header, 8, 8, None, &[], None).unwrap();
        assert_eq!(records.len(), leaf_count as usize + 1);
        assert_eq!(link_hashes(&records).last().copied(), Some(u32::MAX));

        let storage = crate::storage::BytesStorage::new(data);
        let records =
            collect_btree_v2_records_storage(&storage, &header, 8, 8, None, &[], None).unwrap();
        assert_eq!(records.len(), leaf_count as usize + 1);
    }

    #[test]
    fn child_pointer_count_and_capacity_are_bounded() {
        assert_eq!(child_pointer_count(0).unwrap(), 1);
        assert_eq!(child_pointer_count(70_000).unwrap(), 70_001);
        let cursor = Cursor::new(&[0u8; 16]);
        assert_eq!(bounded_capacity(u64::MAX, &cursor), 16);
        assert_eq!(bounded_capacity(4, &cursor), 4);
    }

    #[test]
    fn collect_rejects_depth_above_traversal_limit() {
        let header = BTreeV2Header {
            btree_type: 5,
            node_size: 128,
            record_size: 12,
            depth: MAX_BTREE_V2_DEPTH + 1,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 1,
            total_records: 1,
        };
        let data = vec![0; 128];

        let err = collect_btree_v2_records(&data, &header, 8, 8, None, &[], None).unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(message) if message.contains("exceeds traversal limit"))
        );
    }

    #[test]
    fn collect_rejects_revisited_leaf_node() {
        let node_size = 128usize;
        let leaf_addr = node_size as u64;
        let header = BTreeV2Header {
            btree_type: 5,
            node_size: node_size as u32,
            record_size: 12,
            depth: 1,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 1,
            total_records: 3,
        };

        let root = build_type5_internal(
            &[(20, [20; 8])],
            &[(leaf_addr, 1), (leaf_addr, 1)],
            node_size,
        );
        let leaf = build_type5_leaf(&[(10, [10; 8])], node_size);

        let mut data = vec![0; node_size * 2];
        data[0..node_size].copy_from_slice(&root);
        data[node_size..node_size * 2].copy_from_slice(&leaf);

        let err = collect_btree_v2_records(&data, &header, 8, 8, None, &[], None).unwrap_err();
        assert!(matches!(err, Error::InvalidData(message) if message.contains("revisits node")));

        let storage = crate::storage::BytesStorage::new(data);
        let err =
            collect_btree_v2_records_storage(&storage, &header, 8, 8, None, &[], None).unwrap_err();
        assert!(matches!(err, Error::InvalidData(message) if message.contains("revisits node")));
    }

    #[test]
    fn collect_link_name_hash_records_filters_leaf_records() {
        let record_size: u16 = 12;
        let node_size: u32 = 4096;
        let header = BTreeV2Header {
            btree_type: 5,
            node_size,
            record_size,
            depth: 0,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 2,
            total_records: 2,
        };

        let mut leaf = Vec::new();
        leaf.extend_from_slice(b"BTLF");
        leaf.push(0);
        leaf.push(5);
        leaf.extend_from_slice(&0x1111_1111u32.to_le_bytes());
        leaf.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        leaf.extend_from_slice(&0x2222_2222u32.to_le_bytes());
        leaf.extend_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
        let checksum = jenkins_lookup3(&leaf);
        leaf.extend_from_slice(&checksum.to_le_bytes());
        leaf.resize(node_size as usize, 0);

        let records =
            collect_btree_v2_link_name_hash_records(&leaf, &header, 8, 8, 0x2222_2222).unwrap();
        assert_eq!(records.len(), 1);
        match &records[0] {
            BTreeV2Record::LinkNameHash { hash, heap_id } => {
                assert_eq!(*hash, 0x2222_2222);
                assert_eq!(heap_id, &[9, 10, 11, 12, 13, 14, 15, 16]);
            }
            other => panic!("expected LinkNameHash, got {other:?}"),
        }
    }

    #[test]
    fn child_link_hash_filter_prunes_disjoint_hash_ranges() {
        let records = vec![
            BTreeV2Record::LinkNameHash {
                hash: 10,
                heap_id: vec![],
            },
            BTreeV2Record::LinkNameHash {
                hash: 20,
                heap_id: vec![],
            },
        ];

        assert!(child_may_match_link_name_hash(&records, 0, Some(10)));
        assert!(!child_may_match_link_name_hash(&records, 0, Some(15)));
        assert!(child_may_match_link_name_hash(&records, 1, Some(15)));
        assert!(!child_may_match_link_name_hash(&records, 2, Some(15)));
        assert!(child_may_match_link_name_hash(&records, 2, Some(20)));
    }

    #[test]
    fn collect_rejects_overlapping_nodes_and_excess_records() {
        let mut ranges = BTreeMap::new();
        enter_btree_v2_node(&mut ranges, 0, 64).unwrap();
        let err = enter_btree_v2_node(&mut ranges, 32, 64).unwrap_err();
        assert!(err.to_string().contains("overlapping"));

        let mut records = Vec::new();
        push_btree_v2_record(
            &mut records,
            BTreeV2Record::LinkNameHash {
                hash: 1,
                heap_id: vec![],
            },
            1,
        )
        .unwrap();
        let err = push_btree_v2_record(
            &mut records,
            BTreeV2Record::LinkNameHash {
                hash: 2,
                heap_id: vec![],
            },
            1,
        )
        .unwrap_err();
        assert!(err.to_string().contains("total_records"));
    }

    #[test]
    fn collect_btree_v2_records_storage_enforces_node_size_limit() {
        use crate::storage::RangeRequestStorage;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let called = Arc::new(AtomicBool::new(false));
        let called_cb = Arc::clone(&called);
        let storage = RangeRequestStorage::new(1 << 30, move |_off, len| {
            if len > (64 << 20) {
                called_cb.store(true, Ordering::SeqCst);
            }
            Ok(vec![0u8; len.min(64)])
        });
        let header = BTreeV2Header {
            btree_type: 1,
            node_size: 256 << 20, // 256 MiB
            record_size: 16,
            depth: 0,
            split_percent: 100,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: 1,
            total_records: 1,
        };
        let err =
            collect_btree_v2_records_storage(&storage, &header, 8, 8, None, &[], None).unwrap_err();
        assert!(matches!(err, Error::ResourceLimit(_)), "{err:?}");
        assert!(!called.load(Ordering::SeqCst));
    }

    use crate::btree_v1::tests::CountingLatencyStorage;

    fn build_type10_record(address: u64, chunk_idx: u64) -> Vec<u8> {
        let mut buf = Vec::with_capacity(16);
        buf.extend_from_slice(&address.to_le_bytes());
        buf.extend_from_slice(&chunk_idx.to_le_bytes());
        buf
    }

    fn build_type10_leaf(records: &[(u64, u64)], node_size: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"BTLF");
        buf.push(0);
        buf.push(10);
        for &(addr, chunk_idx) in records {
            buf.extend_from_slice(&build_type10_record(addr, chunk_idx));
        }
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.resize(node_size, 0);
        buf
    }

    fn build_type10_internal(
        header: &BTreeV2Header,
        depth: u16,
        records: &[(u64, u64)],
        children: &[(u64, u64, u64)], // (address, nrec, total_nrec)
    ) -> Vec<u8> {
        let (nrec_bytes, total_nrec_bytes) = child_count_sizes(header, 8, depth);
        let mut buf = Vec::new();
        buf.extend_from_slice(b"BTIN");
        buf.push(0);
        buf.push(10);
        for &(addr, chunk_idx) in records {
            buf.extend_from_slice(&build_type10_record(addr, chunk_idx));
        }
        for &(child_addr, child_nrec, child_total) in children {
            buf.extend_from_slice(&child_addr.to_le_bytes());
            buf.extend_from_slice(&child_nrec.to_le_bytes()[..nrec_bytes]);
            if depth > 1 {
                buf.extend_from_slice(&child_total.to_le_bytes()[..total_nrec_bytes]);
            }
        }
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.resize(header.node_size as usize, 0);
        buf
    }

    /// Build a depth-2 type-10 (chunked non-filtered) B-tree v2:
    /// 1 root (depth 2) -> `fanout` internal nodes (depth 1) -> `fanout^2` leaf nodes (depth 0).
    /// Every node contains strictly increasing 1-D chunk indices so exact in-order interleaving
    /// of root, internal, and leaf records is verifiable.
    fn build_depth_two_chunk_btree_v2(fanout: usize) -> (BTreeV2Header, Vec<u8>) {
        let node_size = 512usize;
        let num_internals = fanout;
        let num_leaves = fanout * fanout;
        let total_nodes = 1 + num_internals + num_leaves;

        // Records per leaf = 2; records per internal = fanout - 1; records in root = fanout - 1.
        let per_internal_total = (fanout * 2 + (fanout - 1)) as u64;
        let total_records = (num_internals as u64) * per_internal_total + (fanout - 1) as u64;

        let header = BTreeV2Header {
            btree_type: 10,
            node_size: node_size as u32,
            record_size: 16,
            depth: 2,
            split_percent: 75,
            merge_percent: 40,
            root_node_address: 0,
            num_records_in_root: (fanout - 1) as u16,
            total_records,
        };

        let mut data = vec![0u8; total_nodes * node_size];
        let mut next_chunk = 0u64;
        let mut root_records = Vec::with_capacity(fanout - 1);
        let mut root_children = Vec::with_capacity(fanout);

        for int_i in 0..num_internals {
            let mut int_records = Vec::with_capacity(fanout - 1);
            let mut int_children = Vec::with_capacity(fanout);

            for leaf_j in 0..fanout {
                let leaf_slot = 1 + num_internals + int_i * fanout + leaf_j;
                let leaf_addr = (leaf_slot * node_size) as u64;

                let c0 = next_chunk;
                let c1 = next_chunk + 1;
                next_chunk += 2;
                let leaf = build_type10_leaf(
                    &[(0x10_000 + c0 * 16, c0), (0x10_000 + c1 * 16, c1)],
                    node_size,
                );
                data[leaf_addr as usize..leaf_addr as usize + node_size].copy_from_slice(&leaf);
                int_children.push((leaf_addr, 2, 2));

                if leaf_j + 1 < fanout {
                    let sep = next_chunk;
                    next_chunk += 1;
                    int_records.push((0x10_000 + sep * 16, sep));
                }
            }

            let int_slot = 1 + int_i;
            let int_addr = (int_slot * node_size) as u64;
            let internal = build_type10_internal(&header, 1, &int_records, &int_children);
            data[int_addr as usize..int_addr as usize + node_size].copy_from_slice(&internal);
            root_children.push((int_addr, (fanout - 1) as u64, per_internal_total));

            if int_i + 1 < num_internals {
                let sep = next_chunk;
                next_chunk += 1;
                root_records.push((0x10_000 + sep * 16, sep));
            }
        }

        assert_eq!(next_chunk, total_records);
        let root = build_type10_internal(&header, 2, &root_records, &root_children);
        data[..node_size].copy_from_slice(&root);

        (header, data)
    }

    fn chunk_record_summary(records: &[BTreeV2Record]) -> Vec<(u64, u64)> {
        records
            .iter()
            .map(|r| match r {
                BTreeV2Record::ChunkedNonFiltered { address, offsets } => (offsets[0], *address),
                other => panic!("expected ChunkedNonFiltered, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn level_grouped_reads_preserve_in_order_output_across_depth_two_tree() {
        let (header, data) = build_depth_two_chunk_btree_v2(3);
        let expected = collect_btree_v2_records(&data, &header, 8, 8, Some(1), &[4], None).unwrap();
        assert_eq!(expected.len() as u64, header.total_records);

        let spy = CountingLatencyStorage::new(data, std::time::Duration::ZERO);
        let actual =
            collect_btree_v2_records_storage(&spy, &header, 8, 8, Some(1), &[4], None).unwrap();

        assert_eq!(
            chunk_record_summary(&actual),
            chunk_record_summary(&expected)
        );
        assert_eq!(*spy.read_range_calls.lock().unwrap(), 1);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![3, 9]);
        assert_eq!(spy.total_round_trips(), 3);
    }

    #[test]
    fn chunk_query_and_chunk_set_pruning_use_level_grouped_reads() {
        let (header, data) = build_depth_two_chunk_btree_v2(3);
        let full = collect_btree_v2_records(&data, &header, 8, 8, Some(1), &[4], None).unwrap();

        // Bounds query spanning branch 0 and branch 2 (chunks 0..=25 excluding none) vs narrow bounds.
        let first = [0u64];
        let last = [7u64];
        let expected_bounds =
            collect_btree_v2_records(&data, &header, 8, 8, Some(1), &[4], Some((&first, &last)))
                .unwrap();
        let spy_bounds = CountingLatencyStorage::new(data.clone(), std::time::Duration::ZERO);
        let actual_bounds = collect_btree_v2_records_storage(
            &spy_bounds,
            &header,
            8,
            8,
            Some(1),
            &[4],
            Some((&first, &last)),
        )
        .unwrap();
        assert_eq!(
            chunk_record_summary(&actual_bounds),
            chunk_record_summary(&expected_bounds)
        );

        // ChunkSet selecting chunks in branch 0 and branch 2 (skipping branch 1).
        let set = crate::chunk_index::ChunkSet::new(vec![vec![0, 18, 25]]);
        let expected_set: Vec<(u64, u64)> = chunk_record_summary(&full)
            .into_iter()
            .filter(|(off, _)| matches!(off / 4, 0 | 18 | 25))
            .collect();
        let spy_set = CountingLatencyStorage::new(data, std::time::Duration::ZERO);
        let actual_set = collect_btree_v2_records_query_storage(
            &spy_set,
            &header,
            8,
            8,
            Some(1),
            &[4],
            ChunkQuery {
                bounds: None,
                set: Some(&set),
            },
        )
        .unwrap();
        assert_eq!(chunk_record_summary(&actual_set), expected_set);
        assert_eq!(
            *spy_set.read_ranges_into_sizes.lock().unwrap(),
            vec![2, 4],
            "only the 2 matching internal nodes and 4 unpruned leaf nodes (out of 9) should be fetched"
        );
    }

    #[test]
    fn latency_injected_v2_chunk_discovery_reduces_round_trips_to_tree_depth() {
        let (header, data) = build_depth_two_chunk_btree_v2(4); // 1 root + 4 internals + 16 leaves = 21 nodes
        let expected = collect_btree_v2_records(&data, &header, 8, 8, Some(1), &[4], None).unwrap();

        let rtt = std::time::Duration::from_millis(2);
        let spy = CountingLatencyStorage::new(data, rtt);

        let started = std::time::Instant::now();
        let actual =
            collect_btree_v2_records_storage(&spy, &header, 8, 8, Some(1), &[4], None).unwrap();
        let elapsed = started.elapsed();

        assert_eq!(
            chunk_record_summary(&actual),
            chunk_record_summary(&expected)
        );
        assert_eq!(spy.total_round_trips(), 3);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![4, 16]);
        eprintln!(
            "btree_v2 21-node (depth 2) discovery: round_trips={} (sequential baseline=21), elapsed={elapsed:?}",
            spy.total_round_trips()
        );
    }
}
