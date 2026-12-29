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
    let mut results = Vec::new();
    let mut visited = BTreeMap::new();
    collect_recursive_storage(
        BTreeV1CollectContextStorage {
            storage,
            offset_size,
            length_size,
            ndims,
            chunk_dims,
            chunk_bounds,
            chunk_set: None,
        },
        root_address,
        MAX_BTREE_V1_RECURSION_DEPTH,
        &mut visited,
        &mut results,
    )?;
    Ok(results)
}

/// Walk a v1 chunk B-tree from random-access storage and collect the leaf
/// entries of the chunks in `set`, entering only the nodes whose key range
/// may hold a selected chunk (child `i` of a node holds the chunks from key
/// `i` up to key `i + 1`, as libhdf5's lookups assume).
pub(crate) fn collect_btree_v1_chunk_leaves_in_set_storage(
    storage: &dyn Storage,
    root_address: u64,
    offset_size: u8,
    length_size: u8,
    ndims: u32,
    chunk_dims: &[u32],
    set: &ChunkSet,
) -> Result<Vec<(BTreeV1Key, u64)>> {
    let mut results = Vec::new();
    let mut visited = BTreeMap::new();
    collect_recursive_storage(
        BTreeV1CollectContextStorage {
            storage,
            offset_size,
            length_size,
            ndims: Some(ndims),
            chunk_dims,
            chunk_bounds: None,
            chunk_set: Some(set),
        },
        root_address,
        MAX_BTREE_V1_RECURSION_DEPTH,
        &mut visited,
        &mut results,
    )?;
    Ok(results)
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

fn collect_recursive_storage(
    context: BTreeV1CollectContextStorage<'_>,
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

    let header_len = 8usize.saturating_add(usize::from(context.offset_size).saturating_mul(2));
    let header = context.storage.read_range(address, header_len)?;
    let mut header_cursor = Cursor::new(header.as_ref());
    let sig = header_cursor.read_bytes(4)?;
    if sig != BTREE_V1_SIGNATURE {
        return Err(Error::InvalidBTreeSignature);
    }

    let node_type = header_cursor.read_u8()?;
    let _level = header_cursor.read_u8()?;
    let entries_used = header_cursor.read_u16_le()?;
    let key_size = match node_type {
        0 => usize::from(context.length_size),
        1 => {
            let ndims = context.ndims.ok_or_else(|| {
                Error::InvalidData("ndims required for raw data chunk B-tree keys".into())
            })?;
            // chunk_size (4) + filter_mask (4), then (ndims + 1) dimension
            // offsets at a fixed 8 bytes each — NOT size_of_offsets (HDF5 spec).
            usize::try_from(ndims)
                .ok()
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_mul(8))
                .and_then(|n| n.checked_add(8))
                .ok_or_else(|| {
                    Error::InvalidData("B-tree v1 ndims exceeds platform usize capacity".into())
                })?
        }
        _ => {
            return Err(Error::InvalidData(format!(
                "unknown v1 B-tree node type: {node_type}"
            )));
        }
    };
    let node_len = btree_v1_node_byte_len(entries_used, context.offset_size, key_size)?;
    record_non_overlapping_range(
        visited,
        address,
        usize_to_u64(node_len),
        "B-tree v1 traversal",
    )?;
    let tail_offset = address
        .checked_add(usize_to_u64(header_len))
        .ok_or(Error::OffsetOutOfBounds(address))?;
    let tail_len = node_len.saturating_sub(header_len);
    let available = context.storage.len().saturating_sub(tail_offset);
    if usize_to_u64(tail_len) > available {
        return Err(Error::UnexpectedEof {
            offset: tail_offset,
            needed: usize_to_u64(tail_len),
            available,
        });
    }
    let mut node_bytes = Vec::with_capacity(node_len);
    node_bytes.extend_from_slice(header.as_ref());
    if tail_len > 0 {
        node_bytes.resize(node_len, 0);
        if let Some(tail) = node_bytes.get_mut(header_len..node_len) {
            context.storage.read_range_into(tail_offset, tail)?;
        }
    }
    let mut cursor = Cursor::new(&node_bytes);
    let node = BTreeV1Node::parse(
        &mut cursor,
        context.offset_size,
        context.length_size,
        context.ndims,
    )?;

    if node.level == 0 {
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

            let selected = match (key, context.chunk_set) {
                (BTreeV1Key::RawData { offsets, .. }, Some(set)) => {
                    set.contains_offsets(offsets, context.chunk_dims)
                }
                _ => true,
            };

            if include && selected {
                check_btree_v1_entry_budget(results.len(), 1)?;
                results.push((key.clone(), *child_addr));
            }
        }
    } else {
        for (i, child_addr) in node.children.iter().enumerate() {
            if context.chunk_set.is_some() || context.chunk_bounds.is_some() {
                let low = raw_data_key_offsets(node.keys.get(i));
                let high = raw_data_key_offsets(node.keys.get(i.saturating_add(1)));
                if let Some(set) = context.chunk_set {
                    if !set.may_contain_between(low, high, context.chunk_dims) {
                        continue;
                    }
                }
                if let Some(bounds) = context.chunk_bounds {
                    if !bounds_may_contain_between(bounds, low, high, context.chunk_dims) {
                        continue;
                    }
                }
            }
            collect_recursive_storage(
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
mod tests {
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
}
