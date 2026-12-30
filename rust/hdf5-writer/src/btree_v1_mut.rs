//! Incremental HDF5 v1 chunk B-tree lookup, localized mutation, node splitting,
//! and path copy-on-write (CoW) for SWMR writers.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom, Write};

use crate::{
    btree_v1_chunk_key_size, btree_v1_chunk_node_size, ChunkLocation, Error, Result,
    BTREE_V1_CHUNK_NODE_CAPACITY, BTREE_V1_RAW_DATA_NODE_TYPE, UNDEFINED_ADDRESS,
};

/// Maximum supported v1 B-tree depth (64^64 chunks vastly exceeds u64 address space).
const MAX_BTREE_V1_DEPTH: usize = 64;
/// Maximum cached/created nodes within a single incremental mutation session.
const MAX_MUTATOR_NODES: usize = 1_000_000;
/// Byte offset of `left_sibling` inside a v1 B-tree node header.
const LEFT_SIBLING_FIELD_OFFSET: u64 = 8;
/// Byte offset of `right_sibling` inside a v1 B-tree node header.
const RIGHT_SIBLING_FIELD_OFFSET: u64 = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
struct BTreeV1KeyEntry {
    chunk_size: u32,
    filter_mask: u32,
    /// Raw element offsets per dataset dimension (length == `rank`).
    elem_offsets: Vec<u64>,
    /// Trailing HDF5 element-size dimension offset (0 for chunk keys; may be
    /// non-zero in closing upper-bound keys written by `libhdf5`).
    trailing_offset: u64,
}

impl BTreeV1KeyEntry {
    fn cmp_coords(&self, other_elems: &[u64], other_trailing: u64) -> std::cmp::Ordering {
        self.elem_offsets
            .as_slice()
            .cmp(other_elems)
            .then_with(|| self.trailing_offset.cmp(&other_trailing))
    }

    fn coords_eq(&self, other: &Self) -> bool {
        self.elem_offsets == other.elem_offsets && self.trailing_offset == other.trailing_offset
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeRef {
    None,
    Disk(u64),
    Slot(usize),
}

#[derive(Debug, Clone)]
enum NodeChildren {
    Leaf(Vec<u64>),
    Internal(Vec<NodeRef>),
}

impl NodeChildren {
    fn len(&self) -> usize {
        match self {
            Self::Leaf(v) => v.len(),
            Self::Internal(v) => v.len(),
        }
    }
}

#[derive(Debug, Clone)]
struct MutNode {
    /// Original on-disk address, or `None` for newly allocated split/root nodes.
    orig_addr: Option<u64>,
    level: u8,
    left_sibling: NodeRef,
    right_sibling: NodeRef,
    /// Length is always `children.len() + 1`.
    keys: Vec<BTreeV1KeyEntry>,
    children: NodeChildren,
    dirty: bool,
}

/// Prepared flush plan for a [`BTreeV1Mutator`].
pub(crate) struct BTreeV1FlushPlan {
    /// New root address of the B-tree after applying all dirty/new nodes.
    pub(crate) new_root_addr: u64,
    /// `(file_offset, encoded_node_bytes)` for every dirty or newly created node.
    pub(crate) node_writes: Vec<(u64, Vec<u8>)>,
    /// `(file_offset, new_sibling_addr)` 8-byte patches for unmodified on-disk
    /// neighbors whose `left_sibling` or `right_sibling` pointer changed.
    pub(crate) sibling_patches: Vec<(u64, u64)>,
    /// Superseded on-disk node spans `(addr, node_size)` to defer-free after
    /// the OHDR root pointer is published (populated in SWMR CoW mode).
    pub(crate) old_nodes: Vec<(u64, u64)>,
}

/// Incremental reader/mutator for an existing HDF5 v1 raw-data chunk B-tree.
///
/// Nodes are loaded on demand along only the root-to-leaf paths touched by
/// lookups and upserts, cached in memory for the duration of a single slab
/// write, and flushed in a single pass.
pub(crate) struct BTreeV1Mutator {
    root: NodeRef,
    chunk_shape: Vec<u64>,
    key_size: usize,
    node_size_u64: u64,
    node_size: usize,
    nodes: Vec<MutNode>,
    addr_to_slot: BTreeMap<u64, usize>,
}

impl BTreeV1Mutator {
    pub(crate) fn new(root_addr: u64, chunk_shape: &[u64]) -> Result<Self> {
        if root_addr == UNDEFINED_ADDRESS {
            return Err(Error::InvalidDefinition(
                "BTreeV1Mutator requires a defined root address".into(),
            ));
        }
        for &dim in chunk_shape {
            if dim == 0 {
                return Err(Error::InvalidDefinition(
                    "chunk shape dimension must be non-zero".into(),
                ));
            }
        }
        let rank = chunk_shape.len();
        let key_size_u64 = btree_v1_chunk_key_size(rank)?;
        let key_size = usize::try_from(key_size_u64)
            .map_err(|_| Error::InvalidDefinition("v1 B-tree key size overflows usize".into()))?;
        let node_size_u64 = btree_v1_chunk_node_size(rank)?;
        let node_size = usize::try_from(node_size_u64)
            .map_err(|_| Error::InvalidDefinition("v1 B-tree node size overflows usize".into()))?;
        Ok(Self {
            root: NodeRef::Disk(root_addr),
            chunk_shape: chunk_shape.to_vec(),
            key_size,
            node_size_u64,
            node_size,
            nodes: Vec::new(),
            addr_to_slot: BTreeMap::new(),
        })
    }

    /// Look up a single chunk's location by scaled chunk coordinates, loading
    /// only nodes along its root-to-leaf path.
    pub(crate) fn lookup<F: Read + Seek>(
        &mut self,
        file: &mut F,
        file_len: u64,
        scaled_coords: &[u64],
    ) -> Result<Option<ChunkLocation>> {
        let target = self.scale_to_elem_offsets(scaled_coords)?;
        let mut cur = self.root;
        let mut visited_slots = BTreeSet::new();

        for _depth in 0..MAX_BTREE_V1_DEPTH {
            let slot = self.load_slot(file, file_len, cur)?;
            if !visited_slots.insert(slot) {
                return Err(Error::InvalidDefinition(
                    "cycle detected in v1 B-tree chunk index".into(),
                ));
            }
            let n = self.nodes[slot].children.len();
            if n == 0 {
                return Ok(None);
            }
            if self.nodes[slot].level == 0 {
                let found = self.nodes[slot].keys[..n]
                    .binary_search_by(|k| k.cmp_coords(target.as_slice(), 0));
                return match found {
                    Ok(idx) => {
                        let key = &self.nodes[slot].keys[idx];
                        let address = match &self.nodes[slot].children {
                            NodeChildren::Leaf(addrs) => addrs[idx],
                            NodeChildren::Internal(_) => {
                                return Err(Error::InvalidDefinition(
                                    "internal child storage in level-0 v1 B-tree node".into(),
                                ));
                            }
                        };
                        Ok(Some(ChunkLocation {
                            address,
                            size: u64::from(key.chunk_size),
                            filter_mask: key.filter_mask,
                        }))
                    }
                    Err(_) => Ok(None),
                };
            }

            // Internal node: short-circuit if target lies outside [keys[0], keys[n]).
            if self.nodes[slot].keys[0].cmp_coords(target.as_slice(), 0)
                == std::cmp::Ordering::Greater
                || self.nodes[slot].keys[n].cmp_coords(target.as_slice(), 0)
                    != std::cmp::Ordering::Greater
            {
                return Ok(None);
            }
            let child_idx = self.nodes[slot].keys[..n]
                .partition_point(|k| {
                    k.cmp_coords(target.as_slice(), 0) != std::cmp::Ordering::Greater
                })
                .saturating_sub(1);
            let child_ref = match &self.nodes[slot].children {
                NodeChildren::Internal(refs) => refs[child_idx],
                NodeChildren::Leaf(_) => {
                    return Err(Error::InvalidDefinition(
                        "leaf child storage in internal v1 B-tree node".into(),
                    ));
                }
            };
            let child_slot = self.load_slot(file, file_len, child_ref)?;
            if let NodeChildren::Internal(ref mut refs) = self.nodes[slot].children {
                refs[child_idx] = NodeRef::Slot(child_slot);
            }
            cur = NodeRef::Slot(child_slot);
        }

        Err(Error::InvalidDefinition(
            "v1 B-tree depth exceeded safety limit".into(),
        ))
    }

    /// Insert or update a single chunk entry in the cached tree.
    ///
    /// When `swmr_cow` is true, every ancestor along the modified root-to-leaf
    /// path is also marked dirty so the entire path is copied on write.
    pub(crate) fn upsert<F: Read + Seek>(
        &mut self,
        file: &mut F,
        file_len: u64,
        scaled_coords: &[u64],
        loc: ChunkLocation,
        swmr_cow: bool,
    ) -> Result<()> {
        let target = self.scale_to_elem_offsets(scaled_coords)?;
        let chunk_size = u32::try_from(loc.size).map_err(|_| {
            Error::UnsupportedFeature(
                "chunk byte length exceeds the 4-byte v1 B-tree chunk key field; use v4/v5 chunk indexing"
                    .into(),
            )
        })?;
        let new_key = BTreeV1KeyEntry {
            chunk_size,
            filter_mask: loc.filter_mask,
            elem_offsets: target,
            trailing_offset: 0,
        };

        // Descend from root to leaf, recording (parent_slot, child_idx).
        let mut path: Vec<(usize, usize)> = Vec::new();
        let mut visited_slots = BTreeSet::new();
        let mut cur = self.root;
        let leaf_slot = loop {
            if path.len() >= MAX_BTREE_V1_DEPTH {
                return Err(Error::InvalidDefinition(
                    "v1 B-tree depth exceeded safety limit".into(),
                ));
            }
            let slot = self.load_slot(file, file_len, cur)?;
            if !visited_slots.insert(slot) {
                return Err(Error::InvalidDefinition(
                    "cycle detected in v1 B-tree chunk index".into(),
                ));
            }
            if self.nodes[slot].level == 0 {
                break slot;
            }
            let n = self.nodes[slot].children.len();
            if n == 0 {
                return Err(Error::InvalidDefinition(
                    "empty internal v1 B-tree node".into(),
                ));
            }
            let child_idx = self.nodes[slot].keys[..n]
                .partition_point(|k| {
                    k.cmp_coords(new_key.elem_offsets.as_slice(), new_key.trailing_offset)
                        != std::cmp::Ordering::Greater
                })
                .saturating_sub(1);
            let child_ref = match &self.nodes[slot].children {
                NodeChildren::Internal(refs) => refs[child_idx],
                NodeChildren::Leaf(_) => {
                    return Err(Error::InvalidDefinition(
                        "leaf child storage in internal v1 B-tree node".into(),
                    ));
                }
            };
            let child_slot = self.load_slot(file, file_len, child_ref)?;
            if let NodeChildren::Internal(ref mut refs) = self.nodes[slot].children {
                refs[child_idx] = NodeRef::Slot(child_slot);
            }
            path.push((slot, child_idx));
            cur = NodeRef::Slot(child_slot);
        };

        // Update or insert in leaf_slot.
        let n = self.nodes[leaf_slot].children.len();
        let search = self.nodes[leaf_slot].keys[..n].binary_search_by(|k| {
            k.cmp_coords(new_key.elem_offsets.as_slice(), new_key.trailing_offset)
        });

        match search {
            Ok(idx) => {
                let unchanged = !swmr_cow
                    && self.nodes[leaf_slot].keys[idx] == new_key
                    && matches!(
                        &self.nodes[leaf_slot].children,
                        NodeChildren::Leaf(addrs) if addrs[idx] == loc.address
                    );
                if unchanged {
                    return Ok(());
                }
                self.nodes[leaf_slot].keys[idx] = new_key;
                match &mut self.nodes[leaf_slot].children {
                    NodeChildren::Leaf(addrs) => addrs[idx] = loc.address,
                    NodeChildren::Internal(_) => {
                        return Err(Error::InvalidDefinition(
                            "internal child storage in level-0 v1 B-tree node".into(),
                        ));
                    }
                }
                self.nodes[leaf_slot].dirty = true;
                if swmr_cow {
                    for &(parent_slot, _) in &path {
                        self.nodes[parent_slot].dirty = true;
                    }
                }
                return Ok(());
            }
            Err(ins_idx) => {
                self.nodes[leaf_slot].keys.insert(ins_idx, new_key);
                match &mut self.nodes[leaf_slot].children {
                    NodeChildren::Leaf(addrs) => addrs.insert(ins_idx, loc.address),
                    NodeChildren::Internal(_) => {
                        return Err(Error::InvalidDefinition(
                            "internal child storage in level-0 v1 B-tree node".into(),
                        ));
                    }
                }
                self.nodes[leaf_slot].dirty = true;

                let new_n = self.nodes[leaf_slot].children.len();
                let is_rightmost_leaf = self.nodes[leaf_slot].right_sibling == NodeRef::None;
                if is_rightmost_leaf && ins_idx + 1 == new_n {
                    let closing =
                        self.upper_bound_key(&self.nodes[leaf_slot].keys[ins_idx].elem_offsets)?;
                    if let Some(last) = self.nodes[leaf_slot].keys.last_mut() {
                        *last = closing;
                    }
                }
            }
        }

        // Split leaf if it exceeded capacity.
        let mut cur_slot = leaf_slot;
        let mut split_right: Option<(BTreeV1KeyEntry, usize)> =
            if self.nodes[cur_slot].children.len() > BTREE_V1_CHUNK_NODE_CAPACITY {
                Some(self.split_node(file, file_len, cur_slot)?)
            } else {
                None
            };

        // Propagate separator keys, min/closing key updates, splits, and SWMR dirty flags up path.
        for &(parent_slot, child_idx) in path.iter().rev() {
            if swmr_cow {
                self.nodes[parent_slot].dirty = true;
            }

            let cur_first_key = self.nodes[cur_slot].keys[0].clone();
            if !self.nodes[parent_slot].keys[child_idx].coords_eq(&cur_first_key) {
                self.nodes[parent_slot].keys[child_idx] = cur_first_key;
                self.nodes[parent_slot].dirty = true;
            }

            if let Some((sep_key, right_slot)) = split_right.take() {
                let right_closing = self.nodes[right_slot]
                    .keys
                    .last()
                    .ok_or_else(|| {
                        Error::InvalidDefinition("v1 B-tree split node missing closing key".into())
                    })?
                    .clone();
                self.nodes[parent_slot].keys.insert(child_idx + 1, sep_key);
                match &mut self.nodes[parent_slot].children {
                    NodeChildren::Internal(refs) => {
                        refs.insert(child_idx + 1, NodeRef::Slot(right_slot));
                    }
                    NodeChildren::Leaf(_) => {
                        return Err(Error::InvalidDefinition(
                            "leaf child storage in internal v1 B-tree node".into(),
                        ));
                    }
                }
                let parent_n = self.nodes[parent_slot].children.len();
                if child_idx + 2 == parent_n {
                    if let Some(last) = self.nodes[parent_slot].keys.last_mut() {
                        if !last.coords_eq(&right_closing) {
                            *last = right_closing;
                        }
                    }
                }
                self.nodes[parent_slot].dirty = true;

                if parent_n > BTREE_V1_CHUNK_NODE_CAPACITY {
                    split_right = Some(self.split_node(file, file_len, parent_slot)?);
                }
            } else {
                let cur_closing = self.nodes[cur_slot]
                    .keys
                    .last()
                    .ok_or_else(|| {
                        Error::InvalidDefinition("v1 B-tree node missing closing key".into())
                    })?
                    .clone();
                if !self.nodes[parent_slot].keys[child_idx + 1].coords_eq(&cur_closing) {
                    self.nodes[parent_slot].keys[child_idx + 1] = cur_closing;
                    self.nodes[parent_slot].dirty = true;
                }
            }

            cur_slot = parent_slot;
        }

        // Handle root split by creating a new root one level higher.
        if let Some((sep_key, right_slot)) = split_right {
            let old_level = self.nodes[cur_slot].level;
            let new_level = old_level
                .checked_add(1)
                .ok_or_else(|| Error::InvalidDefinition("v1 B-tree depth exceeds u8".into()))?;
            let left_first = self.nodes[cur_slot].keys[0].clone();
            let right_closing = self.nodes[right_slot]
                .keys
                .last()
                .ok_or_else(|| {
                    Error::InvalidDefinition("v1 B-tree root split missing closing key".into())
                })?
                .clone();
            let new_root_slot = self.push_node(MutNode {
                orig_addr: None,
                level: new_level,
                left_sibling: NodeRef::None,
                right_sibling: NodeRef::None,
                keys: vec![left_first, sep_key, right_closing],
                children: NodeChildren::Internal(vec![
                    NodeRef::Slot(cur_slot),
                    NodeRef::Slot(right_slot),
                ]),
                dirty: true,
            })?;
            self.root = NodeRef::Slot(new_root_slot);
        }

        Ok(())
    }

    /// Allocate addresses for all dirty/new nodes, serialize them, and compute
    /// any 8-byte sibling pointer patches required on unmodified neighbors.
    pub(crate) fn plan_flush<A>(
        &self,
        swmr_cow: bool,
        mut alloc_node: A,
    ) -> Result<BTreeV1FlushPlan>
    where
        A: FnMut(u64) -> Result<u64>,
    {
        let mut final_addrs: Vec<u64> = Vec::with_capacity(self.nodes.len());
        let mut dirty_slots: Vec<usize> = Vec::new();
        let mut old_nodes: Vec<(u64, u64)> = Vec::new();

        for (slot, node) in self.nodes.iter().enumerate() {
            if node.dirty {
                dirty_slots.push(slot);
                let addr = match node.orig_addr {
                    Some(orig) if !swmr_cow => orig,
                    Some(orig) => {
                        old_nodes.push((orig, self.node_size_u64));
                        alloc_node(self.node_size_u64)?
                    }
                    None => alloc_node(self.node_size_u64)?,
                };
                final_addrs.push(addr);
            } else {
                let orig = node.orig_addr.ok_or_else(|| {
                    Error::InvalidDefinition("clean v1 B-tree node has no on-disk address".into())
                })?;
                final_addrs.push(orig);
            }
        }

        let resolve_addr = |r: NodeRef| -> u64 {
            match r {
                NodeRef::None => UNDEFINED_ADDRESS,
                NodeRef::Disk(addr) => match self.addr_to_slot.get(&addr) {
                    Some(&slot) => final_addrs[slot],
                    None => addr,
                },
                NodeRef::Slot(slot) => final_addrs[slot],
            }
        };

        let resolve_clean_disk_addr = |r: NodeRef| -> Option<u64> {
            match r {
                NodeRef::None => None,
                NodeRef::Disk(addr) => match self.addr_to_slot.get(&addr) {
                    Some(&slot) if self.nodes[slot].dirty => None,
                    _ => Some(addr),
                },
                NodeRef::Slot(slot) => {
                    if self.nodes[slot].dirty {
                        None
                    } else {
                        self.nodes[slot].orig_addr
                    }
                }
            }
        };

        let mut sibling_patches: Vec<(u64, u64)> = Vec::new();
        let mut node_writes: Vec<(u64, Vec<u8>)> = Vec::with_capacity(dirty_slots.len());

        for &slot in &dirty_slots {
            let node = &self.nodes[slot];
            let my_addr = final_addrs[slot];
            if node.orig_addr != Some(my_addr) {
                if let Some(left_addr) = resolve_clean_disk_addr(node.left_sibling) {
                    let patch_off = left_addr
                        .checked_add(RIGHT_SIBLING_FIELD_OFFSET)
                        .ok_or_else(|| {
                            Error::InvalidDefinition(
                                "v1 B-tree sibling patch offset overflow".into(),
                            )
                        })?;
                    sibling_patches.push((patch_off, my_addr));
                }
                if let Some(right_addr) = resolve_clean_disk_addr(node.right_sibling) {
                    let patch_off = right_addr
                        .checked_add(LEFT_SIBLING_FIELD_OFFSET)
                        .ok_or_else(|| {
                            Error::InvalidDefinition(
                                "v1 B-tree sibling patch offset overflow".into(),
                            )
                        })?;
                    sibling_patches.push((patch_off, my_addr));
                }
            }

            let encoded = self.encode_node(node, &resolve_addr)?;
            node_writes.push((my_addr, encoded));
        }

        let new_root_addr = resolve_addr(self.root);
        Ok(BTreeV1FlushPlan {
            new_root_addr,
            node_writes,
            sibling_patches,
            old_nodes,
        })
    }

    fn split_node<F: Read + Seek>(
        &mut self,
        file: &mut F,
        file_len: u64,
        slot: usize,
    ) -> Result<(BTreeV1KeyEntry, usize)> {
        let total = self.nodes[slot].children.len();
        let mid = total / 2;
        let level = self.nodes[slot].level;
        let old_right_sib = self.nodes[slot].right_sibling;

        // Split keys: left keeps keys[0..=mid], right gets keys[mid..].
        let right_keys = self.nodes[slot].keys.split_off(mid);
        let sep_key = right_keys[0].clone();
        self.nodes[slot].keys.push(sep_key.clone());

        let right_children = match &mut self.nodes[slot].children {
            NodeChildren::Leaf(addrs) => NodeChildren::Leaf(addrs.split_off(mid)),
            NodeChildren::Internal(refs) => NodeChildren::Internal(refs.split_off(mid)),
        };

        let right_slot = self.push_node(MutNode {
            orig_addr: None,
            level,
            left_sibling: NodeRef::Slot(slot),
            right_sibling: old_right_sib,
            keys: right_keys,
            children: right_children,
            dirty: true,
        })?;
        self.nodes[slot].right_sibling = NodeRef::Slot(right_slot);
        self.nodes[slot].dirty = true;

        // If there is an existing right sibling, load it and update its
        // in-memory `left_sibling` so that if it is also modified later in this
        // slab, it serializes the new split neighbor rather than the old left node.
        if old_right_sib != NodeRef::None {
            let rs_slot = self.load_slot(file, file_len, old_right_sib)?;
            self.nodes[rs_slot].left_sibling = NodeRef::Slot(right_slot);
            self.nodes[right_slot].right_sibling = NodeRef::Slot(rs_slot);
        }

        Ok((sep_key, right_slot))
    }

    fn load_slot<F: Read + Seek>(
        &mut self,
        file: &mut F,
        file_len: u64,
        node_ref: NodeRef,
    ) -> Result<usize> {
        match node_ref {
            NodeRef::Slot(s) => Ok(s),
            NodeRef::None => Err(Error::InvalidDefinition(
                "attempted to load undefined v1 B-tree node address".into(),
            )),
            NodeRef::Disk(addr) => {
                if let Some(&slot) = self.addr_to_slot.get(&addr) {
                    return Ok(slot);
                }
                let node = self.read_node(file, file_len, addr)?;
                let slot = self.push_node(node)?;
                self.addr_to_slot.insert(addr, slot);
                Ok(slot)
            }
        }
    }

    fn push_node(&mut self, node: MutNode) -> Result<usize> {
        if self.nodes.len() >= MAX_MUTATOR_NODES {
            return Err(Error::InvalidDefinition(
                "v1 B-tree node count exceeded safety limit".into(),
            ));
        }
        let slot = self.nodes.len();
        self.nodes.push(node);
        Ok(slot)
    }

    fn read_node<F: Read + Seek>(&self, file: &mut F, file_len: u64, addr: u64) -> Result<MutNode> {
        let end = addr
            .checked_add(self.node_size_u64)
            .ok_or_else(|| Error::InvalidDefinition("v1 B-tree node offset overflow".into()))?;
        if end > file_len {
            return Err(Error::InvalidDefinition(format!(
                "v1 B-tree node at {addr:#x} extends past EOF ({file_len:#x})"
            )));
        }
        file.seek(SeekFrom::Start(addr))?;
        let mut buf = vec![0u8; self.node_size];
        file.read_exact(&mut buf)?;

        if &buf[..4] != b"TREE" || buf[4] != BTREE_V1_RAW_DATA_NODE_TYPE {
            return Err(Error::InvalidDefinition(format!(
                "invalid v1 B-tree chunk node at {addr:#x}"
            )));
        }
        let level = buf[5];
        let entries_used = usize::from(u16::from_le_bytes([buf[6], buf[7]]));
        if entries_used == 0 || entries_used > BTREE_V1_CHUNK_NODE_CAPACITY {
            return Err(Error::InvalidDefinition(format!(
                "invalid v1 B-tree entries_used ({entries_used}) at {addr:#x}"
            )));
        }
        let left_raw = read_u64_le(&buf, 8)?;
        let right_raw = read_u64_le(&buf, 16)?;
        let left_sibling = if left_raw == UNDEFINED_ADDRESS {
            NodeRef::None
        } else {
            NodeRef::Disk(left_raw)
        };
        let right_sibling = if right_raw == UNDEFINED_ADDRESS {
            NodeRef::None
        } else {
            NodeRef::Disk(right_raw)
        };

        let mut keys: Vec<BTreeV1KeyEntry> = Vec::with_capacity(entries_used + 1);
        let mut leaf_addrs = if level == 0 {
            Vec::with_capacity(entries_used)
        } else {
            Vec::new()
        };
        let mut child_refs = if level > 0 {
            Vec::with_capacity(entries_used)
        } else {
            Vec::new()
        };

        let rank = self.chunk_shape.len();
        let mut pos = 24usize;
        for i in 0..=entries_used {
            let key_end = pos
                .checked_add(self.key_size)
                .ok_or_else(|| Error::InvalidDefinition("v1 B-tree key offset overflow".into()))?;
            if key_end > buf.len() {
                return Err(Error::InvalidDefinition("truncated v1 B-tree key".into()));
            }
            let chunk_size = read_u32_le(&buf, pos)?;
            let filter_mask = read_u32_le(&buf, pos + 4)?;
            let mut elem_offsets = Vec::with_capacity(rank);
            for (d, &chunk_dim) in self.chunk_shape.iter().enumerate() {
                let off = read_u64_le(&buf, pos + 8 + d * 8)?;
                if i < entries_used && level == 0 && off % chunk_dim != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "v1 B-tree chunk offset {off} is not aligned to chunk dimension {chunk_dim}"
                    )));
                }
                elem_offsets.push(off);
            }
            let trailing_offset = read_u64_le(&buf, pos + 8 + rank * 8)?;
            if i > 0
                && keys[i - 1].cmp_coords(&elem_offsets, trailing_offset)
                    != std::cmp::Ordering::Less
            {
                return Err(Error::InvalidDefinition(format!(
                    "unsorted v1 B-tree chunk keys at {addr:#x}"
                )));
            }
            keys.push(BTreeV1KeyEntry {
                chunk_size,
                filter_mask,
                elem_offsets,
                trailing_offset,
            });
            pos = key_end;

            if i < entries_used {
                let child_end = pos.checked_add(8).ok_or_else(|| {
                    Error::InvalidDefinition("v1 B-tree child offset overflow".into())
                })?;
                if child_end > buf.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated v1 B-tree child address".into(),
                    ));
                }
                let child_addr = read_u64_le(&buf, pos)?;
                pos = child_end;
                if level == 0 {
                    leaf_addrs.push(child_addr);
                } else {
                    child_refs.push(NodeRef::Disk(child_addr));
                }
            }
        }

        let children = if level == 0 {
            NodeChildren::Leaf(leaf_addrs)
        } else {
            NodeChildren::Internal(child_refs)
        };

        Ok(MutNode {
            orig_addr: Some(addr),
            level,
            left_sibling,
            right_sibling,
            keys,
            children,
            dirty: false,
        })
    }

    fn encode_node<R>(&self, node: &MutNode, resolve_addr: &R) -> Result<Vec<u8>>
    where
        R: Fn(NodeRef) -> u64,
    {
        let n = node.children.len();
        if n == 0 || n > BTREE_V1_CHUNK_NODE_CAPACITY || node.keys.len() != n + 1 {
            return Err(Error::InvalidDefinition(
                "v1 B-tree node invariants violated during encoding".into(),
            ));
        }
        let entries_u16 = u16::try_from(n)
            .map_err(|_| Error::InvalidDefinition("v1 B-tree entries_used exceeds u16".into()))?;
        let mut buf = vec![0u8; self.node_size];
        let mut cursor = 0usize;
        let mut put = |bytes: &[u8]| {
            buf[cursor..cursor + bytes.len()].copy_from_slice(bytes);
            cursor += bytes.len();
        };

        put(b"TREE");
        put(&[BTREE_V1_RAW_DATA_NODE_TYPE, node.level]);
        put(&entries_u16.to_le_bytes());
        put(&resolve_addr(node.left_sibling).to_le_bytes());
        put(&resolve_addr(node.right_sibling).to_le_bytes());

        for i in 0..n {
            put_key(&mut buf, &mut cursor, &node.keys[i]);
            let child_addr = match &node.children {
                NodeChildren::Leaf(addrs) => addrs[i],
                NodeChildren::Internal(refs) => resolve_addr(refs[i]),
            };
            buf[cursor..cursor + 8].copy_from_slice(&child_addr.to_le_bytes());
            cursor += 8;
        }
        put_key(&mut buf, &mut cursor, &node.keys[n]);
        Ok(buf)
    }

    fn scale_to_elem_offsets(&self, scaled: &[u64]) -> Result<Vec<u64>> {
        if scaled.len() != self.chunk_shape.len() {
            return Err(Error::InvalidDefinition(
                "v1 B-tree chunk coordinate rank mismatch".into(),
            ));
        }
        let mut out = Vec::with_capacity(scaled.len());
        for (&s, &chunk_dim) in scaled.iter().zip(&self.chunk_shape) {
            let off = s.checked_mul(chunk_dim).ok_or_else(|| {
                Error::InvalidDefinition("v1 B-tree chunk key offset overflow".into())
            })?;
            out.push(off);
        }
        Ok(out)
    }

    fn upper_bound_key(&self, last_elem_offsets: &[u64]) -> Result<BTreeV1KeyEntry> {
        let mut bound = Vec::with_capacity(self.chunk_shape.len());
        for (&off, &chunk_dim) in last_elem_offsets.iter().zip(&self.chunk_shape) {
            let next = off.checked_add(chunk_dim).ok_or_else(|| {
                Error::InvalidDefinition("v1 B-tree closing key bound overflow".into())
            })?;
            bound.push(next);
        }
        Ok(BTreeV1KeyEntry {
            chunk_size: 0,
            filter_mask: 0,
            elem_offsets: bound,
            trailing_offset: 0,
        })
    }
}

/// Write an 8-byte little-endian address patch to `file` at `offset`.
pub(crate) fn apply_sibling_patches<F: Write + Seek>(
    file: &mut F,
    patches: &[(u64, u64)],
) -> Result<()> {
    for &(offset, addr) in patches {
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(&addr.to_le_bytes())?;
    }
    Ok(())
}

fn put_key(buf: &mut [u8], cursor: &mut usize, key: &BTreeV1KeyEntry) {
    buf[*cursor..*cursor + 4].copy_from_slice(&key.chunk_size.to_le_bytes());
    *cursor += 4;
    buf[*cursor..*cursor + 4].copy_from_slice(&key.filter_mask.to_le_bytes());
    *cursor += 4;
    for &off in &key.elem_offsets {
        buf[*cursor..*cursor + 8].copy_from_slice(&off.to_le_bytes());
        *cursor += 8;
    }
    buf[*cursor..*cursor + 8].copy_from_slice(&key.trailing_offset.to_le_bytes());
    *cursor += 8;
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| Error::InvalidDefinition("truncated v1 B-tree u32 field".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| Error::InvalidDefinition("truncated v1 B-tree u64 field".into()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}
