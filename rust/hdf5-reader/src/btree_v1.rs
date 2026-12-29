//! HDF5 B-link Tree Version 1.
//!
//! V1 B-trees are used by old-style (v0/v1) groups for link name lookup
//! (type 0) and by chunked datasets for raw data chunk indexing (type 1).
//!
//! The tree is a B-link tree: each node carries left and right sibling
//! pointers. Keys bracket children — a node with N children has N+1 keys.
//! Leaf nodes (level 0) point to either symbol table nodes (SNODs) for
//! type 0 or raw data chunk addresses for type 1. Internal nodes point to
//! child B-tree nodes.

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

use crate::chunk_index::ChunkSet;
use crate::error::{Error, Result};
use crate::io::{record_non_overlapping_range, u64_to_usize, usize_to_u64, Cursor};
use crate::storage::Storage;

/// Signature bytes for a v1 B-tree node: ASCII `TREE`.
const BTREE_V1_SIGNATURE: [u8; 4] = *b"TREE";
const MAX_BTREE_V1_RECURSION_DEPTH: usize = 256;
/// Upper bound on collected v1 B-tree leaf entries per traversal.
const MAX_BTREE_V1_COLLECTED_ENTRIES: usize = 1_048_576;
/// Default HDF5 v1 B-tree `K` parameter when the superblock does not provide one.
const DEFAULT_BTREE_V1_K: u16 = 32;
/// Maximum byte budget allocated per `read_ranges_into` batch in v1 B-tree traversal.
const MAX_BTREE_V1_BATCH_BYTES: usize = 4 * 1024 * 1024;

fn check_btree_v1_entry_budget(current: usize, adding: usize) -> Result<()> {
    match current.checked_add(adding) {
        Some(total) if total <= MAX_BTREE_V1_COLLECTED_ENTRIES => Ok(()),
        _ => Err(Error::InvalidData(format!(
            "B-tree v1 traversal exceeded entry limit {MAX_BTREE_V1_COLLECTED_ENTRIES}"
        ))),
    }
}

fn btree_v1_node_byte_len(entries_used: u16, offset_size: u8, key_size: usize) -> Result<usize> {
    let header_len =
        8usize
            .checked_add(usize::from(offset_size).checked_mul(2).ok_or_else(|| {
                Error::InvalidData("B-tree v1 header size overflows usize".into())
            })?)
            .ok_or_else(|| Error::InvalidData("B-tree v1 header size overflows usize".into()))?;
    let entries = usize::from(entries_used);
    let keys_bytes = entries
        .checked_add(1)
        .and_then(|n| n.checked_mul(key_size))
        .ok_or_else(|| Error::InvalidData("B-tree v1 key bytes overflow usize".into()))?;
    let children_bytes = entries
        .checked_mul(usize::from(offset_size))
        .ok_or_else(|| Error::InvalidData("B-tree v1 child bytes overflow usize".into()))?;
    header_len
        .checked_add(keys_bytes)
        .and_then(|n| n.checked_add(children_bytes))
        .ok_or_else(|| Error::InvalidData("B-tree v1 node size overflows usize".into()))
}

/// A key within a v1 B-tree node.
#[derive(Debug, Clone)]
pub enum BTreeV1Key {
    /// Type 0 (group) key: offset into the local heap for the link name.
    Group { local_heap_offset: u64 },
    /// Type 1 (raw data chunk) key: chunk size, filter mask, and per-dimension
    /// offsets (including one extra for the dataset element offset).
    RawData {
        chunk_size: u32,
        filter_mask: u32,
        offsets: Vec<u64>,
    },
}

/// A parsed v1 B-tree node.
#[derive(Debug, Clone)]
pub struct BTreeV1Node {
    /// Node type: 0 = group, 1 = raw data chunk.
    pub node_type: u8,
    /// Node level: 0 = leaf, > 0 = internal.
    pub level: u8,
    /// Number of entries (children) actually in use.
    pub entries_used: u16,
    /// Address of the left sibling node (undefined if none).
    pub left_sibling: u64,
    /// Address of the right sibling node (undefined if none).
    pub right_sibling: u64,
    /// Keys bracketing the children. Length is `entries_used + 1`.
    pub keys: Vec<BTreeV1Key>,
    /// Child addresses. Length is `entries_used`.
    pub children: Vec<u64>,
}

impl BTreeV1Node {
    /// Parse a v1 B-tree node at the current cursor position.
    ///
    /// `ndims` is required for type-1 (raw data chunk) nodes — it is the
    /// number of dimensions of the dataset's dataspace. For type-0 (group)
    /// nodes pass `None`.
    ///
    /// Format:
    /// - Signature: `TREE` (4 bytes)
    /// - Node type (u8): 0 = group, 1 = raw data
    /// - Node level (u8)
    /// - Entries used (u16 LE)
    /// - Left sibling address (`offset_size` bytes)
    /// - Right sibling address (`offset_size` bytes)
    /// - Then interleaved keys and child pointers:
    ///   `key[0], child[0], key[1], child[1], ..., key[K-1], child[K-1], key[K]`
    ///   where K = entries_used.
    pub fn parse(
        cursor: &mut Cursor,
        offset_size: u8,
        length_size: u8,
        ndims: Option<u32>,
    ) -> Result<Self> {
        let sig = cursor.read_bytes(4)?;
        if sig != BTREE_V1_SIGNATURE {
            return Err(Error::InvalidBTreeSignature);
        }

        let node_type = cursor.read_u8()?;
        let level = cursor.read_u8()?;
        let entries_used = cursor.read_u16_le()?;
        let left_sibling = cursor.read_offset(offset_size)?;
        let right_sibling = cursor.read_offset(offset_size)?;

        let num_children = usize::from(entries_used);
        let num_keys = num_children.saturating_add(1);

        let mut keys = Vec::with_capacity(num_keys);
        let mut children = Vec::with_capacity(num_children);

        // Read interleaved keys and children:
        // key[0], child[0], key[1], child[1], ..., key[K-1], child[K-1], key[K]
        for i in 0..num_keys {
            let key = match node_type {
                0 => parse_group_key(cursor, length_size)?,
                1 => parse_raw_data_key(cursor, ndims)?,
                _ => {
                    return Err(Error::InvalidData(format!(
                        "unknown v1 B-tree node type: {node_type}"
                    )));
                }
            };
            keys.push(key);

            // Read child address after every key except the last.
            if i < num_children {
                let child_addr = cursor.read_offset(offset_size)?;
                children.push(child_addr);
            }
        }

        Ok(BTreeV1Node {
            node_type,
            level,
            entries_used,
            left_sibling,
            right_sibling,
            keys,
            children,
        })
    }
}

/// Parse a type-0 (group) key: just a length-sized offset into the local heap.
fn parse_group_key(cursor: &mut Cursor, length_size: u8) -> Result<BTreeV1Key> {
    let local_heap_offset = cursor.read_length(length_size)?;
    Ok(BTreeV1Key::Group { local_heap_offset })
}

/// Parse a type-1 (raw data chunk) key.
///
/// Format:
/// - chunk_size (u32 LE) — size of the chunk in bytes after filters
/// - filter_mask (u32 LE) — bit mask of filters to skip
/// - (ndims + 1) chunk-offset values per dimension (plus the trailing element
///   offset, typically 0)
///
/// Each chunk-offset value is **always 8 bytes**, independent of the
/// superblock's "size of offsets" field. The HDF5 format spec fixes these key
/// dimension offsets at 64 bits (see the "Version 1 B-trees" / raw-data chunk
/// key layout); reading them as `size_of_offsets` bytes corrupts the cursor
/// position on 32-bit-superblock files (`size_of_offsets = 4`), yielding a
/// garbage chunk address and a failed chunk decode.
fn parse_raw_data_key(cursor: &mut Cursor, ndims: Option<u32>) -> Result<BTreeV1Key> {
    let nd = ndims.ok_or_else(|| {
        Error::InvalidData("ndims required for raw data chunk B-tree keys".into())
    })?;

    let chunk_size = cursor.read_u32_le()?;
    let filter_mask = cursor.read_u32_le()?;

    let num_offsets = usize::try_from(nd)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| {
            Error::InvalidData("B-tree v1 ndims exceeds platform usize capacity".into())
        })?;
    let mut offsets = Vec::with_capacity(num_offsets.min(64));
    for _ in 0..num_offsets {
        // Fixed 64-bit dimension offset per the HDF5 spec — NOT size_of_offsets.
        offsets.push(cursor.read_u64_le()?);
    }

    Ok(BTreeV1Key::RawData {
        chunk_size,
        filter_mask,
        offsets,
    })
}

/// Walk a v1 B-tree and collect all (key, child_address) pairs from leaf nodes.
///
/// For leaf nodes (level 0), this returns one entry per child paired with the
/// key that precedes it (`key[i]` for `child[i]`). For internal nodes, this
/// recurses into each child node.
///
/// `data` must be the full file data (or at least the region containing the
/// B-tree nodes). `root_address` is the file offset of the root node.
pub fn collect_btree_v1_leaves(
    data: &[u8],
    root_address: u64,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<(BTreeV1Key, u64)>> {
    let mut results = Vec::new();
    let mut visited = BTreeMap::new();
    collect_recursive(
        BTreeV1CollectContext {
            data,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            chunk_bounds,
        },
        root_address,
        MAX_BTREE_V1_RECURSION_DEPTH,
        &mut visited,
        &mut results,
    )?;
    Ok(results)
}

/// Walk a v1 B-tree from random-access storage and collect leaf entries.
pub fn collect_btree_v1_leaves_storage(
    storage: &dyn Storage,
    root_address: u64,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
) -> Result<Vec<(BTreeV1Key, u64)>> {
    collect_btree_v1_leaves_storage_with_k(
        storage,
        root_address,
        offset_size,
        length_size,
        ndims,
        chunk_dims,
        chunk_bounds,
        None,
    )
}

/// Walk a v1 B-tree from random-access storage using an optional superblock `K`
/// hint for single-read node sizing.
#[expect(
    clippy::too_many_arguments,
    reason = "internal v1 B-tree storage walker with optional K hint"
)]
pub(crate) fn collect_btree_v1_leaves_storage_with_k(
    storage: &dyn Storage,
    root_address: u64,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &[u32],
    chunk_bounds: Option<(&[u64], &[u64])>,
    node_k: Option<u16>,
) -> Result<Vec<(BTreeV1Key, u64)>> {
    collect_levels_storage(
        BTreeV1CollectContextStorage {
            storage,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            chunk_bounds,
            chunk_set: None,
            node_k,
        },
        root_address,
    )
}

/// Walk a v1 chunk B-tree from random-access storage and collect the leaf
/// entries of the chunks in `set`, entering only the nodes whose key range
/// may hold a selected chunk (child `i` of a node holds the chunks from key
/// `i` up to key `i + 1`, as libhdf5's lookups assume).
#[expect(
    clippy::too_many_arguments,
    reason = "internal v1 chunk B-tree storage walker with optional K hint"
)]
pub(crate) fn collect_btree_v1_chunk_leaves_in_set_storage(
    storage: &dyn Storage,
    root_address: u64,
    offset_size: u8,
    length_size: u8,
    ndims: u32,
    chunk_dims: &[u32],
    set: &ChunkSet,
    node_k: Option<u16>,
) -> Result<Vec<(BTreeV1Key, u64)>> {
    collect_levels_storage(
        BTreeV1CollectContextStorage {
            storage,
            offset_size,
            length_size,
            ndims: Some(ndims),
            chunk_dims,
            chunk_bounds: None,
            chunk_set: Some(set),
            node_k,
        },
        root_address,
    )
}

#[derive(Clone, Copy)]
struct BTreeV1CollectContext<'a> {
    data: &'a [u8],
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &'a [u32],
    chunk_bounds: Option<(&'a [u64], &'a [u64])>,
}

#[derive(Clone, Copy)]
struct BTreeV1CollectContextStorage<'a> {
    storage: &'a dyn Storage,
    offset_size: u8,
    length_size: u8,
    ndims: Option<u32>,
    chunk_dims: &'a [u32],
    chunk_bounds: Option<(&'a [u64], &'a [u64])>,
    chunk_set: Option<&'a ChunkSet>,
    node_k: Option<u16>,
}

/// Recursive helper for tree traversal.
fn collect_recursive(
    context: BTreeV1CollectContext<'_>,
    address: u64,
    depth_remaining: usize,
    visited: &mut BTreeMap<u64, u64>,
    results: &mut Vec<(BTreeV1Key, u64)>,
) -> Result<()> {
    if Cursor::is_undefined_offset(address, context.offset_size) {
        return Ok(());
    }
    if depth_remaining == 0 {
        return Err(Error::InvalidData(
            "B-tree v1 traversal exceeded recursion limit".into(),
        ));
    }
    if visited.contains_key(&address) {
        return Err(Error::InvalidData(format!(
            "B-tree v1 traversal revisits node at offset {address:#x}"
        )));
    }

    if u64_to_usize(address)? >= context.data.len() {
        return Err(Error::OffsetOutOfBounds(address));
    }

    let mut cursor = Cursor::new(context.data);
    cursor.set_position(address);

    let node = BTreeV1Node::parse(
        &mut cursor,
        context.offset_size,
        context.length_size,
        context.ndims,
    )?;
    let node_len = cursor.position().saturating_sub(address);
    record_non_overlapping_range(visited, address, node_len, "B-tree v1 traversal")?;

    if node.level == 0 {
        // Leaf node — collect (key[i], child[i]) pairs.
        for (i, child_addr) in node.children.iter().enumerate() {
            let key = node.keys.get(i).ok_or_else(|| {
                Error::InvalidData("B-tree v1 node has fewer keys than children".into())
            })?;
            let include = match key {
                BTreeV1Key::RawData { offsets, .. } => {
                    context.chunk_bounds.is_none_or(|(first, last)| {
                        offsets
                            .iter()
                            .zip(context.chunk_dims.iter())
                            .enumerate()
                            .all(|(dim, (offset, chunk_dim))| {
                                let chunk_index =
                                    offset.checked_div(u64::from(*chunk_dim)).unwrap_or(0);
                                match (first.get(dim), last.get(dim)) {
                                    (Some(lo), Some(hi)) => {
                                        chunk_index >= *lo && chunk_index <= *hi
                                    }
                                    _ => false,
                                }
                            })
                    })
                }
                _ => true,
            };

            if include {
                check_btree_v1_entry_budget(results.len(), 1)?;
                results.push((key.clone(), *child_addr));
            }
        }
    } else {
        // Internal node — recurse only into children whose key interval may
        // overlap the requested chunk bounds.
        for (i, child_addr) in node.children.iter().enumerate() {
            if let Some(bounds) = context.chunk_bounds {
                let low = raw_data_key_offsets(node.keys.get(i));
                let high = raw_data_key_offsets(node.keys.get(i.saturating_add(1)));
                if !bounds_may_contain_between(bounds, low, high, context.chunk_dims) {
                    continue;
                }
            }
            collect_recursive(
                context,
                *child_addr,
                depth_remaining.saturating_sub(1),
                visited,
                results,
            )?;
        }
    }

    Ok(())
}

enum BTreeV1Slot {
    Node(u64),
    LeafEntries(Vec<(BTreeV1Key, u64)>),
}

enum V1InitialBatchBytes {
    Single(crate::storage::StorageBuffer),
    Multi {
        buf: Vec<u8>,
        spans: Vec<(usize, usize)>,
    },
}

impl V1InitialBatchBytes {
    fn slice(&self, index: usize) -> Option<&[u8]> {
        match self {
            Self::Single(buf) => (index == 0).then_some(buf.as_ref()),
            Self::Multi { buf, spans } => {
                let &(start, end) = spans.get(index)?;
                buf.get(start..end)
            }
        }
    }
}

fn btree_v1_header_len(offset_size: u8) -> usize {
    8usize.saturating_add(usize::from(offset_size).saturating_mul(2))
}

fn btree_v1_raw_data_key_size(ndims: Option<u32>) -> Result<usize> {
    let ndims = ndims.ok_or_else(|| {
        Error::InvalidData("ndims required for raw data chunk B-tree keys".into())
    })?;
    // chunk_size (4) + filter_mask (4), then (ndims + 1) dimension
    // offsets at a fixed 8 bytes each — NOT size_of_offsets (HDF5 spec).
    usize::try_from(ndims)
        .ok()
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(8))
        .ok_or_else(|| Error::InvalidData("B-tree v1 ndims exceeds platform usize capacity".into()))
}

fn btree_v1_speculative_node_len(
    context: BTreeV1CollectContextStorage<'_>,
    header_len: usize,
) -> usize {
    if !context.storage.supports_speculative_peek() && !context.storage.is_block_cached() {
        return header_len;
    }
    let k = match context.node_k {
        Some(k) if k > 0 => k,
        _ => DEFAULT_BTREE_V1_K,
    };
    let predicted_entries = k.saturating_mul(2);
    let predicted_key_size = match context.ndims {
        Some(ndims) => btree_v1_raw_data_key_size(Some(ndims)).ok(),
        None => Some(usize::from(context.length_size)),
    };
    predicted_key_size
        .and_then(|key_size| {
            btree_v1_node_byte_len(predicted_entries, context.offset_size, key_size).ok()
        })
        .unwrap_or(header_len)
        .clamp(header_len, crate::DEFAULT_MAX_OBJECT_HEADER_BYTES)
}

fn clamp_v1_initial_read_len(
    storage_len: u64,
    address: u64,
    header_len: usize,
    speculative_len: usize,
) -> usize {
    let available = storage_len.saturating_sub(address);
    if available < usize_to_u64(header_len) {
        header_len
    } else {
        speculative_len
            .min(usize::try_from(available).unwrap_or(usize::MAX))
            .max(header_len)
    }
}

fn read_v1_initial_batch(
    storage: &dyn Storage,
    reads: &[(u64, usize)],
) -> Result<V1InitialBatchBytes> {
    if let [(address, read_len)] = reads {
        return Ok(V1InitialBatchBytes::Single(
            storage.read_range(*address, *read_len)?,
        ));
    }

    let mut total_bytes = 0usize;
    let mut spans = Vec::with_capacity(reads.len());
    for &(_, read_len) in reads {
        let end = total_bytes.checked_add(read_len).ok_or_else(|| {
            Error::InvalidData("B-tree v1 batch buffer size overflows usize".into())
        })?;
        spans.push((total_bytes, end));
        total_bytes = end;
    }

    let mut buf = vec![0u8; total_bytes];
    {
        let mut ops = Vec::with_capacity(reads.len());
        let mut rest = buf.as_mut_slice();
        for &(address, read_len) in reads {
            let (head, tail) = rest.split_at_mut_checked(read_len).ok_or_else(|| {
                Error::InvalidData("B-tree v1 batch buffer split out of bounds".into())
            })?;
            ops.push((address, head));
            rest = tail;
        }
        storage.read_ranges_into(&mut ops)?;
    }

    Ok(V1InitialBatchBytes::Multi { buf, spans })
}

struct V1TailRequest {
    batch_index: usize,
    tail_offset: u64,
    initial_len: usize,
    node_len: usize,
}

fn read_v1_tail_batches(
    storage: &dyn Storage,
    initial_bytes: &V1InitialBatchBytes,
    requests: &[V1TailRequest],
) -> Result<BTreeMap<usize, Vec<u8>>> {
    let mut grown_nodes = BTreeMap::new();
    let mut start = 0usize;
    while start < requests.len() {
        let mut end = start;
        let mut batch_bytes = 0usize;
        while let Some(req) = requests.get(end) {
            let tail_len = req.node_len.saturating_sub(req.initial_len);
            if end > start && batch_bytes.saturating_add(tail_len) > MAX_BTREE_V1_BATCH_BYTES {
                break;
            }
            batch_bytes = batch_bytes.saturating_add(tail_len);
            end = end.saturating_add(1);
        }
        let sub = requests
            .get(start..end)
            .ok_or_else(|| Error::InvalidData("B-tree v1 tail batch slice out of bounds".into()))?;

        let mut bufs: Vec<(usize, u64, usize, Vec<u8>)> = Vec::with_capacity(sub.len());
        for req in sub {
            let prefix = initial_bytes.slice(req.batch_index).ok_or_else(|| {
                Error::InvalidData("B-tree v1 initial node slice out of bounds".into())
            })?;
            let mut node_buf = Vec::with_capacity(req.node_len);
            node_buf.extend_from_slice(prefix);
            node_buf.resize(req.node_len, 0);
            bufs.push((req.batch_index, req.tail_offset, req.initial_len, node_buf));
        }

        if let [(_, tail_offset, initial_len, node_buf)] = bufs.as_mut_slice() {
            if let Some(tail) = node_buf.get_mut(*initial_len..) {
                storage.read_range_into(*tail_offset, tail)?;
            }
        } else {
            let mut tail_ops = Vec::with_capacity(bufs.len());
            for (_, tail_offset, initial_len, node_buf) in &mut bufs {
                if let Some(tail) = node_buf.get_mut(*initial_len..) {
                    tail_ops.push((*tail_offset, tail));
                }
            }
            storage.read_ranges_into(&mut tail_ops)?;
        }

        for (batch_index, _, _, node_buf) in bufs {
            grown_nodes.insert(batch_index, node_buf);
        }
        start = end;
    }

    Ok(grown_nodes)
}

fn collect_v1_leaf_node_entries(
    context: BTreeV1CollectContextStorage<'_>,
    node: &BTreeV1Node,
    total_collected: &mut usize,
    out: &mut Vec<(BTreeV1Key, u64)>,
) -> Result<()> {
    for (i, child_addr) in node.children.iter().enumerate() {
        let key = node.keys.get(i).ok_or_else(|| {
            Error::InvalidData("B-tree v1 node has fewer keys than children".into())
        })?;
        let include = match key {
            BTreeV1Key::RawData { offsets, .. } => {
                context.chunk_bounds.is_none_or(|(first, last)| {
                    offsets
                        .iter()
                        .zip(context.chunk_dims.iter())
                        .enumerate()
                        .all(|(dim, (offset, chunk_dim))| {
                            let chunk_index =
                                offset.checked_div(u64::from(*chunk_dim)).unwrap_or(0);
                            match (first.get(dim), last.get(dim)) {
                                (Some(lo), Some(hi)) => chunk_index >= *lo && chunk_index <= *hi,
                                _ => false,
                            }
                        })
                })
            }
            _ => true,
        };

        let selected = match (key, context.chunk_set) {
            (BTreeV1Key::RawData { offsets, .. }, Some(set)) => {
                set.contains_offsets(offsets, context.chunk_dims)
            }
            _ => true,
        };

        if include && selected {
            check_btree_v1_entry_budget(*total_collected, 1)?;
            *total_collected = total_collected.saturating_add(1);
            out.push((key.clone(), *child_addr));
        }
    }
    Ok(())
}

fn collect_levels_storage(
    context: BTreeV1CollectContextStorage<'_>,
    root_address: u64,
) -> Result<Vec<(BTreeV1Key, u64)>> {
    if Cursor::is_undefined_offset(root_address, context.offset_size) {
        return Ok(Vec::new());
    }

    let header_len = btree_v1_header_len(context.offset_size);
    let speculative_len = btree_v1_speculative_node_len(context, header_len);
    let storage_len = context.storage.len();

    let mut visited = BTreeMap::new();
    let mut results = Vec::new();
    let mut total_collected = 0usize;
    let mut slots = vec![BTreeV1Slot::Node(root_address)];
    let mut depth = 0usize;

    while !slots.is_empty() {
        let mut level_nodes: Vec<(u64, usize)> = Vec::new();
        for slot in &slots {
            if let BTreeV1Slot::Node(address) = *slot {
                if Cursor::is_undefined_offset(address, context.offset_size) {
                    continue;
                }
                if depth >= MAX_BTREE_V1_RECURSION_DEPTH {
                    return Err(Error::InvalidData(
                        "B-tree v1 traversal exceeded recursion limit".into(),
                    ));
                }
                if visited.contains_key(&address) {
                    return Err(Error::InvalidData(format!(
                        "B-tree v1 traversal revisits node at offset {address:#x}"
                    )));
                }
                let read_len =
                    clamp_v1_initial_read_len(storage_len, address, header_len, speculative_len);
                level_nodes.push((address, read_len));
            }
        }

        if level_nodes.is_empty() {
            for slot in slots {
                if let BTreeV1Slot::LeafEntries(entries) = slot {
                    results.extend(entries);
                }
            }
            break;
        }

        let mut next_slots: Vec<BTreeV1Slot> = Vec::new();
        let mut slot_iter = slots.into_iter();
        let mut node_start = 0usize;

        while node_start < level_nodes.len() {
            let mut node_end = node_start;
            let mut batch_bytes = 0usize;
            while let Some(&(_, read_len)) = level_nodes.get(node_end) {
                if node_end > node_start
                    && batch_bytes.saturating_add(read_len) > MAX_BTREE_V1_BATCH_BYTES
                {
                    break;
                }
                batch_bytes = batch_bytes.saturating_add(read_len);
                node_end = node_end.saturating_add(1);
            }

            let chunk = level_nodes.get(node_start..node_end).ok_or_else(|| {
                Error::InvalidData("B-tree v1 frontier chunk out of bounds".into())
            })?;
            let initial_bytes = read_v1_initial_batch(context.storage, chunk)?;

            let mut node_lens = Vec::with_capacity(chunk.len());
            let mut tail_requests = Vec::new();
            for (idx, &(address, initial_len)) in chunk.iter().enumerate() {
                let prefix = initial_bytes.slice(idx).ok_or_else(|| {
                    Error::InvalidData("B-tree v1 initial read slice out of bounds".into())
                })?;
                let mut header_cursor = Cursor::new(prefix);
                let sig = header_cursor.read_bytes(4)?;
                if sig != BTREE_V1_SIGNATURE {
                    return Err(Error::InvalidBTreeSignature);
                }
                let node_type = header_cursor.read_u8()?;
                let _level = header_cursor.read_u8()?;
                let entries_used = header_cursor.read_u16_le()?;
                let key_size = match node_type {
                    0 => usize::from(context.length_size),
                    1 => btree_v1_raw_data_key_size(context.ndims)?,
                    _ => {
                        return Err(Error::InvalidData(format!(
                            "unknown v1 B-tree node type: {node_type}"
                        )));
                    }
                };
                let node_len = btree_v1_node_byte_len(entries_used, context.offset_size, key_size)?;
                record_non_overlapping_range(
                    &mut visited,
                    address,
                    usize_to_u64(node_len),
                    "B-tree v1 traversal",
                )?;
                node_lens.push(node_len);

                if node_len > initial_len {
                    let tail_offset = address
                        .checked_add(usize_to_u64(initial_len))
                        .ok_or(Error::OffsetOutOfBounds(address))?;
                    let tail_len = node_len.saturating_sub(initial_len);
                    let available = storage_len.saturating_sub(tail_offset);
                    if usize_to_u64(tail_len) > available {
                        return Err(Error::UnexpectedEof {
                            offset: tail_offset,
                            needed: usize_to_u64(tail_len),
                            available,
                        });
                    }
                    crate::io::check_metadata_read_len(
                        node_len,
                        crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
                        None,
                        "B-tree v1 node",
                    )?;
                    tail_requests.push(V1TailRequest {
                        batch_index: idx,
                        tail_offset,
                        initial_len,
                        node_len,
                    });
                }
            }

            let grown_nodes = if tail_requests.is_empty() {
                BTreeMap::new()
            } else {
                read_v1_tail_batches(context.storage, &initial_bytes, &tail_requests)?
            };

            let mut consumed_in_chunk = 0usize;
            while consumed_in_chunk < chunk.len() {
                let Some(slot) = slot_iter.next() else {
                    break;
                };
                match slot {
                    BTreeV1Slot::LeafEntries(entries) => {
                        if next_slots.is_empty() {
                            results.extend(entries);
                        } else {
                            next_slots.push(BTreeV1Slot::LeafEntries(entries));
                        }
                    }
                    BTreeV1Slot::Node(address) => {
                        if Cursor::is_undefined_offset(address, context.offset_size) {
                            continue;
                        }
                        let idx = consumed_in_chunk;
                        consumed_in_chunk = consumed_in_chunk.saturating_add(1);
                        let node_len = *node_lens.get(idx).ok_or_else(|| {
                            Error::InvalidData("B-tree v1 node length index out of bounds".into())
                        })?;
                        let node_slice = if let Some(grown) = grown_nodes.get(&idx) {
                            grown.as_slice()
                        } else {
                            initial_bytes
                                .slice(idx)
                                .and_then(|s| s.get(..node_len))
                                .ok_or_else(|| {
                                    Error::InvalidData(
                                        "B-tree v1 node buffer shorter than parsed node".into(),
                                    )
                                })?
                        };
                        let mut cursor = Cursor::new(node_slice);
                        let node = BTreeV1Node::parse(
                            &mut cursor,
                            context.offset_size,
                            context.length_size,
                            context.ndims,
                        )?;

                        if node.level == 0 {
                            if next_slots.is_empty() {
                                collect_v1_leaf_node_entries(
                                    context,
                                    &node,
                                    &mut total_collected,
                                    &mut results,
                                )?;
                            } else {
                                let mut leaf_entries = Vec::new();
                                collect_v1_leaf_node_entries(
                                    context,
                                    &node,
                                    &mut total_collected,
                                    &mut leaf_entries,
                                )?;
                                if !leaf_entries.is_empty() {
                                    next_slots.push(BTreeV1Slot::LeafEntries(leaf_entries));
                                }
                            }
                        } else {
                            for (i, child_addr) in node.children.iter().enumerate() {
                                if Cursor::is_undefined_offset(*child_addr, context.offset_size) {
                                    continue;
                                }
                                if context.chunk_set.is_some() || context.chunk_bounds.is_some() {
                                    let low = raw_data_key_offsets(node.keys.get(i));
                                    let high =
                                        raw_data_key_offsets(node.keys.get(i.saturating_add(1)));
                                    if let Some(set) = context.chunk_set {
                                        if !set.may_contain_between(low, high, context.chunk_dims) {
                                            continue;
                                        }
                                    }
                                    if let Some(bounds) = context.chunk_bounds {
                                        if !bounds_may_contain_between(
                                            bounds,
                                            low,
                                            high,
                                            context.chunk_dims,
                                        ) {
                                            continue;
                                        }
                                    }
                                }
                                next_slots.push(BTreeV1Slot::Node(*child_addr));
                            }
                        }
                    }
                }
            }

            node_start = node_end;
        }

        for slot in slot_iter {
            if let BTreeV1Slot::LeafEntries(entries) = slot {
                if next_slots.is_empty() {
                    results.extend(entries);
                } else {
                    next_slots.push(BTreeV1Slot::LeafEntries(entries));
                }
            }
        }

        slots = next_slots;
        depth = depth.saturating_add(1);
    }

    Ok(results)
}

/// Whether a chunk-index hyper-rectangle `first..=last` may contain any chunk
/// lying lexicographically within `low..=high` (inclusive; `None` is unbounded).
///
/// Conservatively returns `true` whenever key metadata is missing or ranks do
/// not match so pruning never skips a valid chunk.
fn bounds_may_contain_between(
    bounds: (&[u64], &[u64]),
    low: Option<&[u64]>,
    high: Option<&[u64]>,
    chunk_dims: &[u32],
) -> bool {
    let (first, last) = bounds;
    let ndim = first.len();
    if ndim == 0 || last.len() != ndim || chunk_dims.len() < ndim {
        return true;
    }
    if first.iter().zip(last).any(|(lo, hi)| lo > hi) {
        return false;
    }
    let scale = |offsets: &[u64]| -> Option<Vec<u64>> {
        let prefix = offsets.get(..ndim)?;
        let mut scaled = Vec::with_capacity(ndim);
        for (&offset, &chunk_dim) in prefix.iter().zip(chunk_dims) {
            if chunk_dim == 0 {
                return None;
            }
            scaled.push(offset.checked_div(u64::from(chunk_dim))?);
        }
        Some(scaled)
    };
    let low_idx = match low.map(scale) {
        Some(None) => return true,
        Some(Some(idx)) => idx,
        None => first.to_vec(),
    };
    let Some(first_hit) = first_box_point_at_or_after(&low_idx, first, last) else {
        return false;
    };
    match high.map(scale) {
        Some(None) | None => true,
        Some(Some(high_idx)) => first_hit <= high_idx,
    }
}

/// Smallest point in the inclusive box `first..=last` that is lexicographically
/// at or after `low`.
fn first_box_point_at_or_after(low: &[u64], first: &[u64], last: &[u64]) -> Option<Vec<u64>> {
    let ndim = first.len();
    let mut point = Vec::with_capacity(ndim);
    for dim in 0..ndim {
        let (&lo, &hi, &target) = (first.get(dim)?, last.get(dim)?, low.get(dim)?);
        if target < lo {
            point.push(lo);
            point.extend_from_slice(first.get(dim.saturating_add(1)..)?);
            return Some(point);
        }
        if target <= hi {
            point.push(target);
            continue;
        }
        for back in (0..dim).rev() {
            let (&back_hi, cur) = (last.get(back)?, point.get_mut(back)?);
            if *cur < back_hi {
                *cur = cur.saturating_add(1);
                point.truncate(back.saturating_add(1));
                point.extend_from_slice(first.get(back.saturating_add(1)..)?);
                return Some(point);
            }
        }
        return None;
    }
    Some(point)
}

fn raw_data_key_offsets(key: Option<&BTreeV1Key>) -> Option<&[u64]> {
    match key {
        Some(BTreeV1Key::RawData { offsets, .. }) => Some(offsets),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Build a v1 B-tree node (type 0, group) from the given parameters.
    #[expect(
        clippy::too_many_arguments,
        reason = "test helper for building v1 B-tree group nodes"
    )]
    fn build_group_node(
        level: u8,
        entries_used: u16,
        left_sibling: u64,
        right_sibling: u64,
        keys: &[u64],     // local heap offsets
        children: &[u64], // child addresses
        offset_size: u8,
        length_size: u8,
    ) -> Vec<u8> {
        assert_eq!(keys.len(), entries_used as usize + 1);
        assert_eq!(children.len(), entries_used as usize);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"TREE");
        buf.push(0); // type 0 = group
        buf.push(level);
        buf.extend_from_slice(&entries_used.to_le_bytes());
        push_offset(&mut buf, left_sibling, offset_size);
        push_offset(&mut buf, right_sibling, offset_size);

        for i in 0..keys.len() {
            push_length(&mut buf, keys[i], length_size);
            if i < children.len() {
                push_offset(&mut buf, children[i], offset_size);
            }
        }

        buf
    }

    /// Build a v1 B-tree node (type 1, raw data) from the given parameters.
    fn build_rawdata_node(
        level: u8,
        entries_used: u16,
        left_sibling: u64,
        right_sibling: u64,
        keys: &[(u32, u32, Vec<u64>)], // (chunk_size, filter_mask, offsets)
        children: &[u64],
        offset_size: u8,
    ) -> Vec<u8> {
        assert_eq!(keys.len(), entries_used as usize + 1);
        assert_eq!(children.len(), entries_used as usize);

        let mut buf = Vec::new();
        buf.extend_from_slice(b"TREE");
        buf.push(1); // type 1 = raw data
        buf.push(level);
        buf.extend_from_slice(&entries_used.to_le_bytes());
        push_offset(&mut buf, left_sibling, offset_size);
        push_offset(&mut buf, right_sibling, offset_size);

        for i in 0..keys.len() {
            let (cs, fm, ref offs) = keys[i];
            buf.extend_from_slice(&cs.to_le_bytes());
            buf.extend_from_slice(&fm.to_le_bytes());
            for &o in offs {
                // Chunk-key dimension offsets are ALWAYS 8 bytes, independent of
                // the superblock's size_of_offsets (HDF5 format spec). Child
                // pointers below remain offset_size-byte file addresses.
                buf.extend_from_slice(&o.to_le_bytes());
            }
            if i < children.len() {
                push_offset(&mut buf, children[i], offset_size);
            }
        }

        buf
    }

    fn push_offset(buf: &mut Vec<u8>, val: u64, size: u8) {
        match size {
            4 => buf.extend_from_slice(&(val as u32).to_le_bytes()),
            8 => buf.extend_from_slice(&val.to_le_bytes()),
            _ => panic!("unsupported offset size in test"),
        }
    }

    fn push_length(buf: &mut Vec<u8>, val: u64, size: u8) {
        match size {
            4 => buf.extend_from_slice(&(val as u32).to_le_bytes()),
            8 => buf.extend_from_slice(&val.to_le_bytes()),
            _ => panic!("unsupported length size in test"),
        }
    }

    #[test]
    fn parse_group_leaf_node() {
        let undef8 = 0xFFFF_FFFF_FFFF_FFFFu64;
        let data = build_group_node(
            0,                 // leaf
            2,                 // 2 entries
            undef8,            // no left sibling
            undef8,            // no right sibling
            &[0, 8, 16],       // 3 keys (offsets into local heap)
            &[0x1000, 0x2000], // 2 children (SNOD addresses)
            8,
            8,
        );

        let mut cursor = Cursor::new(&data);
        let node = BTreeV1Node::parse(&mut cursor, 8, 8, None).unwrap();

        assert_eq!(node.node_type, 0);
        assert_eq!(node.level, 0);
        assert_eq!(node.entries_used, 2);
        assert!(Cursor::is_undefined_offset(node.left_sibling, 8));
        assert!(Cursor::is_undefined_offset(node.right_sibling, 8));
        assert_eq!(node.keys.len(), 3);
        assert_eq!(node.children.len(), 2);

        match &node.keys[0] {
            BTreeV1Key::Group { local_heap_offset } => assert_eq!(*local_heap_offset, 0),
            _ => panic!("expected Group key"),
        }
        match &node.keys[1] {
            BTreeV1Key::Group { local_heap_offset } => assert_eq!(*local_heap_offset, 8),
            _ => panic!("expected Group key"),
        }
        assert_eq!(node.children[0], 0x1000);
        assert_eq!(node.children[1], 0x2000);
    }

    #[test]
    fn parse_rawdata_leaf_node() {
        let undef8 = 0xFFFF_FFFF_FFFF_FFFFu64;
        // 2D dataset, ndims=2, so keys have 3 offsets each (ndims+1)
        let data = build_rawdata_node(
            0, // leaf
            1, // 1 entry
            undef8,
            undef8,
            &[
                (1024, 0, vec![0, 0, 0]),   // key[0]: chunk at origin
                (1024, 0, vec![10, 20, 0]), // key[1]: next chunk boundary
            ],
            &[0x5000], // 1 child = chunk data address
            8,
        );

        let mut cursor = Cursor::new(&data);
        let node = BTreeV1Node::parse(&mut cursor, 8, 8, Some(2)).unwrap();

        assert_eq!(node.node_type, 1);
        assert_eq!(node.level, 0);
        assert_eq!(node.entries_used, 1);
        assert_eq!(node.keys.len(), 2);
        assert_eq!(node.children.len(), 1);

        match &node.keys[0] {
            BTreeV1Key::RawData {
                chunk_size,
                filter_mask,
                offsets,
            } => {
                assert_eq!(*chunk_size, 1024);
                assert_eq!(*filter_mask, 0);
                assert_eq!(offsets, &[0, 0, 0]);
            }
            _ => panic!("expected RawData key"),
        }

        assert_eq!(node.children[0], 0x5000);
    }

    /// Regression test for 32-bit-superblock files (`size_of_offsets = 4`):
    /// chunk-key dimension offsets are fixed 8-byte values, so the child chunk
    /// address (a 4-byte file offset here) must be read at the correct cursor
    /// position. Reading the dimension offsets as 4 bytes (the old bug)
    /// misaligns the cursor and yields a garbage child address.
    #[test]
    fn parse_rawdata_leaf_4byte() {
        let undef4 = 0xFFFF_FFFFu64;
        let data = build_rawdata_node(
            0,
            1,
            undef4,
            undef4,
            &[
                (512, 0x03, vec![0, 0]), // ndims=1, key has 2 offsets (each 8 bytes)
                (512, 0, vec![100, 0]),
            ],
            &[0x3000],
            4,
        );

        let mut cursor = Cursor::new(&data);
        let node = BTreeV1Node::parse(&mut cursor, 4, 4, Some(1)).unwrap();

        assert_eq!(node.node_type, 1);
        match &node.keys[0] {
            BTreeV1Key::RawData {
                chunk_size,
                filter_mask,
                offsets,
            } => {
                assert_eq!(*chunk_size, 512);
                assert_eq!(*filter_mask, 0x03);
                assert_eq!(offsets, &[0, 0]);
            }
            _ => panic!("expected RawData key"),
        }
        // The load-bearing assertion: the child chunk address is located only
        // when the 8-byte dimension offsets are parsed at full width.
        assert_eq!(node.children[0], 0x3000);
    }

    #[test]
    fn bad_signature() {
        let mut data = build_group_node(0, 0, u64::MAX, u64::MAX, &[0], &[], 8, 8);
        data[0] = b'X'; // corrupt
        let mut cursor = Cursor::new(&data);
        assert!(matches!(
            BTreeV1Node::parse(&mut cursor, 8, 8, None),
            Err(Error::InvalidBTreeSignature)
        ));
    }

    #[test]
    fn collect_leaves_single_leaf() {
        let undef8 = u64::MAX;
        // Put the leaf node at offset 0 in our fake file data.
        let node_data = build_group_node(0, 2, undef8, undef8, &[0, 5, 10], &[0x100, 0x200], 8, 8);

        let results = collect_btree_v1_leaves(&node_data, 0, 8, 8, None, &[], None).unwrap();

        assert_eq!(results.len(), 2);
        match &results[0].0 {
            BTreeV1Key::Group { local_heap_offset } => assert_eq!(*local_heap_offset, 0),
            _ => panic!("expected Group key"),
        }
        assert_eq!(results[0].1, 0x100);
        assert_eq!(results[1].1, 0x200);
    }

    #[test]
    fn collect_leaves_two_level_tree() {
        let undef8 = u64::MAX;

        // Build a two-level tree:
        //   Root (level 1) at offset 0, with 2 children
        //     Leaf A at offset 1000
        //     Leaf B at offset 2000

        let leaf_a = build_group_node(0, 1, undef8, undef8, &[0, 5], &[0xA00], 8, 8);

        let leaf_b = build_group_node(0, 1, undef8, undef8, &[10, 15], &[0xB00], 8, 8);

        let root = build_group_node(
            1,
            2,
            undef8,
            undef8,
            &[0, 5, 15],   // 3 keys for 2 children
            &[1000, 2000], // children at offsets 1000 and 2000
            8,
            8,
        );

        // Assemble into a single buffer: root at 0, leaf_a at 1000, leaf_b at 2000.
        let total_size = 3000 + leaf_b.len();
        let mut file_data = vec![0u8; total_size];
        file_data[..root.len()].copy_from_slice(&root);
        file_data[1000..1000 + leaf_a.len()].copy_from_slice(&leaf_a);
        file_data[2000..2000 + leaf_b.len()].copy_from_slice(&leaf_b);

        let results = collect_btree_v1_leaves(&file_data, 0, 8, 8, None, &[], None).unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].1, 0xA00);
        assert_eq!(results[1].1, 0xB00);
    }

    #[test]
    fn collect_rejects_revisited_node() {
        let undef8 = u64::MAX;
        let root = build_group_node(
            1,
            1,
            undef8,
            undef8,
            &[0, 8],
            &[0], // corrupt: child points back to the root node
            8,
            8,
        );

        let err = collect_btree_v1_leaves(&root, 0, 8, 8, None, &[], None).unwrap_err();
        assert!(matches!(err, Error::InvalidData(message) if message.contains("revisits node")));

        let storage = crate::storage::BytesStorage::new(root);
        let err = collect_btree_v1_leaves_storage(&storage, 0, 8, 8, None, &[], None).unwrap_err();
        assert!(matches!(err, Error::InvalidData(message) if message.contains("revisits node")));
    }

    #[test]
    fn collect_undefined_root() {
        // Undefined root address should produce empty results.
        let data = vec![0u8; 100];
        let results = collect_btree_v1_leaves(&data, u64::MAX, 8, 8, None, &[], None).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn collect_rejects_overlapping_nodes() {
        let undef8 = u64::MAX;
        let leaf_a = build_group_node(0, 1, undef8, undef8, &[0, 5], &[0xA00], 8, 8);
        // Place leaf_b starting inside leaf_a (offset 1016 < 1000 + leaf_a.len()).
        let leaf_b = build_group_node(0, 1, undef8, undef8, &[0, 5], &[0xB00], 8, 8);
        let root = build_group_node(1, 2, undef8, undef8, &[0, 5, 10], &[1000, 1016], 8, 8);
        let mut data = vec![0u8; 1200];
        data[..root.len()].copy_from_slice(&root);
        data[1000..1000 + leaf_a.len()].copy_from_slice(&leaf_a);
        data[1016..1016 + leaf_b.len()].copy_from_slice(&leaf_b);

        let err = collect_btree_v1_leaves(&data, 0, 8, 8, None, &[], None).unwrap_err();
        assert!(err.to_string().contains("overlapping"));
        let storage = crate::storage::BytesStorage::new(data);
        let err = collect_btree_v1_leaves_storage(&storage, 0, 8, 8, None, &[], None).unwrap_err();
        assert!(err.to_string().contains("overlapping"));
    }

    #[test]
    fn bounds_pruning_matches_brute_force_and_skips_unmatched_children() {
        let shape = [4u64, 3, 2];
        let chunk_dims = [2u32, 3, 4];
        let mut all = Vec::new();
        for a in 0..shape[0] {
            for b in 0..shape[1] {
                for c in 0..shape[2] {
                    all.push(vec![a, b, c]);
                }
            }
        }
        let offsets = |p: &[u64]| vec![p[0] * 2, p[1] * 3, p[2] * 4, 0];
        for &(first, last) in &[
            ([0u64, 0, 0], [0u64, 2, 1]),
            ([1, 1, 0], [2, 1, 0]),
            ([0, 0, 1], [3, 0, 1]),
            ([2, 2, 1], [3, 2, 1]),
        ] {
            for low in &all {
                for high in all.iter().filter(|h| *h >= low) {
                    let expected = all.iter().any(|p| {
                        p >= low && p <= high && (0..3).all(|d| p[d] >= first[d] && p[d] <= last[d])
                    });
                    assert_eq!(
                        bounds_may_contain_between(
                            (&first, &last),
                            Some(&offsets(low)),
                            Some(&offsets(high)),
                            &chunk_dims,
                        ),
                        expected,
                        "box={first:?}..={last:?} key={low:?}..={high:?}"
                    );
                }
            }
        }

        // Verify a 2-level raw-data B-tree skips the unmatched leaf node completely.
        let undef8 = u64::MAX;
        let leaf_a = build_rawdata_node(
            0,
            2,
            undef8,
            undef8,
            &[
                (16, 0, vec![0, 0]),
                (16, 0, vec![4, 0]),
                (16, 0, vec![8, 0]),
            ],
            &[0x1000, 0x2000],
            8,
        );
        let leaf_b = build_rawdata_node(
            0,
            2,
            undef8,
            undef8,
            &[
                (16, 0, vec![8, 0]),
                (16, 0, vec![12, 0]),
                (16, 0, vec![16, 0]),
            ],
            &[0x3000, 0x4000],
            8,
        );
        let root = build_rawdata_node(
            1,
            2,
            undef8,
            undef8,
            &[(0, 0, vec![0, 0]), (0, 0, vec![8, 0]), (0, 0, vec![16, 0])],
            &[512, 1024],
            8,
        );
        let mut image = vec![0u8; 1536];
        image[..root.len()].copy_from_slice(&root);
        image[512..512 + leaf_a.len()].copy_from_slice(&leaf_a);
        image[1024..1024 + leaf_b.len()].copy_from_slice(&leaf_b);

        struct Spy(crate::storage::BytesStorage, std::sync::Mutex<Vec<u64>>);
        impl Storage for Spy {
            fn len(&self) -> u64 {
                self.0.len()
            }
            fn read_range(&self, offset: u64, len: usize) -> Result<crate::storage::StorageBuffer> {
                self.1.lock().unwrap().push(offset);
                self.0.read_range(offset, len)
            }
            fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
                self.1.lock().unwrap().push(offset);
                self.0.read_range_into(offset, dst)
            }
        }
        let spy = Spy(
            crate::storage::BytesStorage::new(image.clone()),
            Default::default(),
        );
        let first = [0u64];
        let last = [0u64];
        let hits =
            collect_btree_v1_leaves_storage(&spy, 0, 8, 8, Some(1), &[4], Some((&first, &last)))
                .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].1, 0x1000);
        let offsets_read = spy.1.lock().unwrap().clone();
        assert!(
            offsets_read.iter().all(|&off| off < 1024),
            "unmatched child at offset 1024 must be pruned, reads={offsets_read:?}"
        );

        let mem_hits =
            collect_btree_v1_leaves(&image, 0, 8, 8, Some(1), &[4], Some((&first, &last))).unwrap();
        assert_eq!(mem_hits.len(), 1);
        assert_eq!(mem_hits[0].1, 0x1000);
    }

    #[test]
    fn collect_recursive_storage_rejects_oversized_node_before_tail_read() {
        let mut header = Vec::new();
        header.extend_from_slice(b"TREE");
        header.push(1); // raw data chunk node
        header.push(0); // leaf
        header.extend_from_slice(&1000u16.to_le_bytes()); // entries_used
        header.extend_from_slice(&u64::MAX.to_le_bytes());
        header.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(header.len(), 24);

        struct Spy(Vec<u8>, std::sync::Mutex<usize>);
        impl Storage for Spy {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_range(&self, offset: u64, len: usize) -> Result<crate::storage::StorageBuffer> {
                let start = offset as usize;
                Ok(crate::storage::StorageBuffer::from_vec(
                    self.0[start..start + len].to_vec(),
                ))
            }
            fn read_range_into(&self, _offset: u64, _dst: &mut [u8]) -> Result<()> {
                *self.1.lock().unwrap() += 1;
                Err(Error::UnexpectedEof {
                    offset: 24,
                    needed: 1,
                    available: 0,
                })
            }
        }
        let spy = Spy(header, Default::default());
        let err =
            collect_btree_v1_leaves_storage(&spy, 0, 8, 8, Some(255), &[1; 255], None).unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }), "{err:?}");
        assert_eq!(
            *spy.1.lock().unwrap(),
            0,
            "must not call read_range_into past EOF"
        );
    }

    pub(crate) struct CountingLatencyStorage {
        inner: crate::storage::BytesStorage,
        rtt: std::time::Duration,
        pub(crate) read_range_calls: std::sync::Mutex<usize>,
        pub(crate) read_range_into_calls: std::sync::Mutex<usize>,
        pub(crate) read_ranges_into_sizes: std::sync::Mutex<Vec<usize>>,
    }

    impl CountingLatencyStorage {
        pub(crate) fn new(data: Vec<u8>, rtt: std::time::Duration) -> Self {
            Self {
                inner: crate::storage::BytesStorage::new(data),
                rtt,
                read_range_calls: std::sync::Mutex::new(0),
                read_range_into_calls: std::sync::Mutex::new(0),
                read_ranges_into_sizes: std::sync::Mutex::new(Vec::new()),
            }
        }

        pub(crate) fn total_round_trips(&self) -> usize {
            *self.read_range_calls.lock().unwrap()
                + *self.read_range_into_calls.lock().unwrap()
                + self.read_ranges_into_sizes.lock().unwrap().len()
        }
    }

    impl Storage for CountingLatencyStorage {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn supports_speculative_peek(&self) -> bool {
            true
        }

        fn read_range(&self, offset: u64, len: usize) -> Result<crate::storage::StorageBuffer> {
            if !self.rtt.is_zero() {
                std::thread::sleep(self.rtt);
            }
            *self.read_range_calls.lock().unwrap() += 1;
            self.inner.read_range(offset, len)
        }

        fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            if !self.rtt.is_zero() {
                std::thread::sleep(self.rtt);
            }
            *self.read_range_into_calls.lock().unwrap() += 1;
            self.inner.read_range_into(offset, dst)
        }

        fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
            if !self.rtt.is_zero() {
                std::thread::sleep(self.rtt);
            }
            self.read_ranges_into_sizes.lock().unwrap().push(ops.len());
            self.inner.read_ranges_into(ops)
        }
    }

    /// Build a 3-level raw-data B-tree v1 (root -> `fanout` internals -> `fanout^2` leaves),
    /// with 2 chunks per leaf and stride 4 along a single dimension.
    fn build_three_level_rawdata_tree(fanout: usize) -> Vec<u8> {
        let undef8 = u64::MAX;
        let stride = 512usize;
        let num_internals = fanout;
        let num_leaves = fanout * fanout;
        let total_nodes = 1 + num_internals + num_leaves;
        let mut image = vec![0u8; total_nodes * stride];

        let mut internal_addrs = Vec::with_capacity(num_internals);
        let mut internal_first_keys = Vec::with_capacity(num_internals + 1);
        let mut next_chunk_idx = 0u64;

        for int_i in 0..num_internals {
            let mut leaf_addrs = Vec::with_capacity(fanout);
            let mut leaf_keys = Vec::with_capacity(fanout + 1);
            let int_start_chunk = next_chunk_idx;

            for leaf_j in 0..fanout {
                let leaf_slot = 1 + num_internals + int_i * fanout + leaf_j;
                let leaf_addr = (leaf_slot * stride) as u64;
                leaf_addrs.push(leaf_addr);
                leaf_keys.push((0, 0, vec![next_chunk_idx * 4, 0]));

                let c0 = next_chunk_idx;
                let c1 = next_chunk_idx + 1;
                let c_end = next_chunk_idx + 2;
                next_chunk_idx = c_end;

                let leaf = build_rawdata_node(
                    0,
                    2,
                    undef8,
                    undef8,
                    &[
                        (16, 0, vec![c0 * 4, 0]),
                        (16, 0, vec![c1 * 4, 0]),
                        (16, 0, vec![c_end * 4, 0]),
                    ],
                    &[0x10_000 + c0 * 16, 0x10_000 + c1 * 16],
                    8,
                );
                let start = leaf_addr as usize;
                image[start..start + leaf.len()].copy_from_slice(&leaf);
            }
            leaf_keys.push((0, 0, vec![next_chunk_idx * 4, 0]));

            let int_slot = 1 + int_i;
            let int_addr = (int_slot * stride) as u64;
            internal_addrs.push(int_addr);
            internal_first_keys.push((0, 0, vec![int_start_chunk * 4, 0]));

            let internal =
                build_rawdata_node(1, fanout as u16, undef8, undef8, &leaf_keys, &leaf_addrs, 8);
            let start = int_addr as usize;
            image[start..start + internal.len()].copy_from_slice(&internal);
        }
        internal_first_keys.push((0, 0, vec![next_chunk_idx * 4, 0]));

        let root = build_rawdata_node(
            2,
            num_internals as u16,
            undef8,
            undef8,
            &internal_first_keys,
            &internal_addrs,
            8,
        );
        image[..root.len()].copy_from_slice(&root);
        image
    }

    fn rawdata_summary(entries: &[(BTreeV1Key, u64)]) -> Vec<(u64, u64)> {
        entries
            .iter()
            .map(|(k, addr)| match k {
                BTreeV1Key::RawData { offsets, .. } => (offsets[0], *addr),
                _ => panic!("expected RawData key"),
            })
            .collect()
    }

    #[test]
    fn level_grouped_reads_use_read_ranges_into_once_per_level_for_v1_tree() {
        let image = build_three_level_rawdata_tree(3);
        let expected = collect_btree_v1_leaves(&image, 0, 8, 8, Some(1), &[4], None).unwrap();
        assert_eq!(expected.len(), 18);

        let spy = CountingLatencyStorage::new(image, std::time::Duration::ZERO);
        let actual = collect_btree_v1_leaves_storage(&spy, 0, 8, 8, Some(1), &[4], None).unwrap();

        assert_eq!(rawdata_summary(&actual), rawdata_summary(&expected));
        assert_eq!(*spy.read_range_calls.lock().unwrap(), 1);
        assert_eq!(*spy.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![3, 9]);
        assert_eq!(spy.total_round_trips(), 3);
    }

    #[test]
    fn oversized_v1_nodes_and_near_eof_nodes_parse_without_out_of_bounds() {
        let undef8 = u64::MAX;
        let leaf_a = build_rawdata_node(
            0,
            4,
            undef8,
            undef8,
            &[
                (16, 0, vec![0, 0]),
                (16, 0, vec![4, 0]),
                (16, 0, vec![8, 0]),
                (16, 0, vec![12, 0]),
                (16, 0, vec![16, 0]),
            ],
            &[0x1000, 0x2000, 0x3000, 0x4000],
            8,
        );
        let leaf_b = build_rawdata_node(
            0,
            4,
            undef8,
            undef8,
            &[
                (16, 0, vec![16, 0]),
                (16, 0, vec![20, 0]),
                (16, 0, vec![24, 0]),
                (16, 0, vec![28, 0]),
                (16, 0, vec![32, 0]),
            ],
            &[0x5000, 0x6000, 0x7000, 0x8000],
            8,
        );
        let leaf_a_addr = 512usize;
        let leaf_b_addr = leaf_a_addr + leaf_a.len();
        let root = build_rawdata_node(
            1,
            2,
            undef8,
            undef8,
            &[(0, 0, vec![0, 0]), (0, 0, vec![16, 0]), (0, 0, vec![32, 0])],
            &[leaf_a_addr as u64, leaf_b_addr as u64],
            8,
        );
        // Place leaf_b right against exact EOF with zero trailing bytes.
        let mut image = vec![0u8; leaf_b_addr + leaf_b.len()];
        image[..root.len()].copy_from_slice(&root);
        image[leaf_a_addr..leaf_a_addr + leaf_a.len()].copy_from_slice(&leaf_a);
        image[leaf_b_addr..leaf_b_addr + leaf_b.len()].copy_from_slice(&leaf_b);

        let expected = collect_btree_v1_leaves(&image, 0, 8, 8, Some(1), &[4], None).unwrap();
        assert_eq!(expected.len(), 8);

        // With K=1 (2*K = 2 entries < 4 entries_used), both leaves require a grouped tail read.
        let spy_small_k = CountingLatencyStorage::new(image.clone(), std::time::Duration::ZERO);
        let actual_small_k = collect_btree_v1_leaves_storage_with_k(
            &spy_small_k,
            0,
            8,
            8,
            Some(1),
            &[4],
            None,
            Some(1),
        )
        .unwrap();
        assert_eq!(rawdata_summary(&actual_small_k), rawdata_summary(&expected));
        assert_eq!(
            *spy_small_k.read_ranges_into_sizes.lock().unwrap(),
            vec![2, 2],
            "expected one initial grouped read and one grouped tail read for oversized leaves"
        );

        // With default K=32, speculative read exceeds remaining file length and must clamp cleanly.
        let spy_default_k = CountingLatencyStorage::new(image, std::time::Duration::ZERO);
        let actual_default_k =
            collect_btree_v1_leaves_storage(&spy_default_k, 0, 8, 8, Some(1), &[4], None).unwrap();
        assert_eq!(
            rawdata_summary(&actual_default_k),
            rawdata_summary(&expected)
        );
        assert_eq!(*spy_default_k.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(
            *spy_default_k.read_ranges_into_sizes.lock().unwrap(),
            vec![2]
        );
    }

    #[test]
    fn chunk_set_pruning_uses_level_grouped_reads_and_matches_full_walk() {
        let image = build_three_level_rawdata_tree(3);
        let full = collect_btree_v1_leaves(&image, 0, 8, 8, Some(1), &[4], None).unwrap();
        // Select chunks in branch 0 (chunk 0) and branch 2 (chunks 13 and 17), skipping branch 1.
        let set = ChunkSet::new(vec![vec![0, 13, 17]]);
        let expected: Vec<(u64, u64)> = rawdata_summary(&full)
            .into_iter()
            .filter(|(off, _)| matches!(off / 4, 0 | 13 | 17))
            .collect();

        let spy = CountingLatencyStorage::new(image, std::time::Duration::ZERO);
        let actual =
            collect_btree_v1_chunk_leaves_in_set_storage(&spy, 0, 8, 8, 1, &[4], &set, Some(32))
                .unwrap();

        assert_eq!(rawdata_summary(&actual), expected);
        assert_eq!(
            *spy.read_ranges_into_sizes.lock().unwrap(),
            vec![2, 3],
            "only the 2 matching internal nodes and 3 matching leaf nodes should be fetched"
        );
    }

    #[test]
    fn latency_injected_v1_chunk_discovery_reduces_round_trips_to_tree_depth() {
        let image = build_three_level_rawdata_tree(4); // 1 root + 4 internals + 16 leaves = 21 nodes
        let rtt = std::time::Duration::from_millis(2);
        let spy = CountingLatencyStorage::new(image, rtt);

        let started = std::time::Instant::now();
        let entries = collect_btree_v1_leaves_storage(&spy, 0, 8, 8, Some(1), &[4], None).unwrap();
        let elapsed = started.elapsed();

        assert_eq!(entries.len(), 32);
        assert_eq!(spy.total_round_trips(), 3);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![4, 16]);
        eprintln!(
            "btree_v1 21-node (depth 3) discovery: round_trips={} (sequential baseline=42), elapsed={elapsed:?}",
            spy.total_round_trips()
        );
    }
}
