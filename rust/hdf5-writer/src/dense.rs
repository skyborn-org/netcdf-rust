//! HDF5 dense group-link and dense attribute storage encoders backed by
//! Fractal Heaps (`FRHP`/`FHDB`) and Version-2 B-trees (`BTHD`/`BTLF`).
//!
//! Also provides the shared `encode_btree_v2_tree` encoder reused by
//! `layout_v4` for type-10/type-11 chunk indexes.

use hdf5_core::jenkins_lookup3;

use crate::{align_u64, Error, Result, OFFSET_SIZE, UNDEFINED_ADDRESS};

/// Default HDF5 compact-to-dense link threshold (`max_compact = 8`).
pub const DEFAULT_MAX_COMPACT_LINKS: usize = 8;
/// Default HDF5 dense-to-compact link threshold (`min_dense = 6`).
pub const DEFAULT_MIN_DENSE_LINKS: usize = 6;
/// Default HDF5 compact-to-dense attribute threshold (`max_compact = 8`).
pub const DEFAULT_MAX_COMPACT_ATTRS: usize = 8;
/// Default HDF5 dense-to-compact attribute threshold (`min_dense = 6`).
pub const DEFAULT_MIN_DENSE_ATTRS: usize = 6;
/// Default B-tree v2 node byte size (matches HDF5 default `512`).
pub const DEFAULT_BTREE_V2_NODE_SIZE: u32 = 512;
/// Default starting direct block size for generated Fractal Heaps.
pub const DEFAULT_FRHP_STARTING_BLOCK_SIZE: u64 = 512;
/// Default maximum direct block size for generated Fractal Heaps.
pub const DEFAULT_FRHP_MAX_DIRECT_BLOCK_SIZE: u64 = 65_536;

/// Byte length of managed fractal heap IDs (`[0x00, offset(5 LE), len(2 LE)]`).
const MANAGED_HEAP_ID_LEN: u16 = 8;
/// Log2 of the maximum managed heap size (40 bits -> 5-byte offset field).
const FRHP_MAX_HEAP_SIZE_BITS: u16 = 40;
/// Width of the fractal heap doubling table.
const FRHP_TABLE_WIDTH: u16 = 4;
/// Flag bit enabling per-direct-block Jenkins lookup3 checksums.
const FRHP_FLAG_CHECKSUM_DIRECT_BLOCKS: u8 = 0x02;
/// B-tree v2 split/merge percentages matching `libhdf5` defaults.
const BTREE_V2_SPLIT_PERCENT: u8 = 100;
const BTREE_V2_MERGE_PERCENT: u8 = 40;

/// Tunable phase-change and sizing parameters for dense group-link and
/// dense attribute storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseStorageConfig {
    /// Emit dense link storage once a group has strictly more than this many links.
    pub max_compact_links: usize,
    /// Lower hysteresis threshold stored in Group Info messages.
    pub min_dense_links: usize,
    /// Emit dense attribute storage once an object has strictly more than this many attributes.
    pub max_compact_attrs: usize,
    /// Lower hysteresis threshold stored in Attribute Info messages.
    pub min_dense_attrs: usize,
    /// Minimum B-tree v2 node size in bytes.
    pub btree_node_size: u32,
    /// Initial Fractal Heap direct block size in bytes (power of two).
    pub frhp_starting_block_size: u64,
    /// Maximum Fractal Heap direct block size in bytes (power of two).
    pub frhp_max_direct_block_size: u64,
}

impl Default for DenseStorageConfig {
    fn default() -> Self {
        Self {
            max_compact_links: DEFAULT_MAX_COMPACT_LINKS,
            min_dense_links: DEFAULT_MIN_DENSE_LINKS,
            max_compact_attrs: DEFAULT_MAX_COMPACT_ATTRS,
            min_dense_attrs: DEFAULT_MIN_DENSE_ATTRS,
            btree_node_size: DEFAULT_BTREE_V2_NODE_SIZE,
            frhp_starting_block_size: DEFAULT_FRHP_STARTING_BLOCK_SIZE,
            frhp_max_direct_block_size: DEFAULT_FRHP_MAX_DIRECT_BLOCK_SIZE,
        }
    }
}

impl DenseStorageConfig {
    /// Validate power-of-two sizing constraints.
    pub fn validate(&self) -> Result<()> {
        if self.frhp_starting_block_size == 0 || !self.frhp_starting_block_size.is_power_of_two() {
            return Err(Error::InvalidDefinition(
                "frhp_starting_block_size must be a non-zero power of two".into(),
            ));
        }
        if self.frhp_max_direct_block_size < self.frhp_starting_block_size
            || !self.frhp_max_direct_block_size.is_power_of_two()
        {
            return Err(Error::InvalidDefinition(
                "frhp_max_direct_block_size must be a power of two >= frhp_starting_block_size"
                    .into(),
            ));
        }
        if self.btree_node_size < 64 {
            return Err(Error::InvalidDefinition(
                "btree_node_size must be at least 64 bytes".into(),
            ));
        }
        Ok(())
    }
}

/// Serialized dense metadata region containing a Fractal Heap and its
/// accompanying B-tree v2 indexes, ready to be written at `base_address`.
#[derive(Debug, Clone)]
pub(crate) struct DenseRegion {
    pub bytes: Vec<u8>,
    pub fractal_heap_addr: u64,
    pub btree_name_addr: u64,
    pub btree_order_addr: Option<u64>,
    pub max_creation_index: u64,
}

/// Encode a dense Link Info message (`0x0002`) pointing at `region`.
pub(crate) fn encode_dense_link_info_message(
    region: &DenseRegion,
    track_creation_order: bool,
) -> Vec<u8> {
    let flags = if track_creation_order { 0x03 } else { 0x00 };
    let mut out = Vec::with_capacity(34);
    out.push(0); // version 0
    out.push(flags);
    if track_creation_order {
        out.extend_from_slice(&region.max_creation_index.to_le_bytes());
    }
    out.extend_from_slice(&region.fractal_heap_addr.to_le_bytes());
    out.extend_from_slice(&region.btree_name_addr.to_le_bytes());
    if track_creation_order {
        out.extend_from_slice(
            &region
                .btree_order_addr
                .unwrap_or(UNDEFINED_ADDRESS)
                .to_le_bytes(),
        );
    }
    out
}

/// Encode a dense Attribute Info message (`0x0015`) pointing at `region`.
pub(crate) fn encode_dense_attribute_info_message(
    region: &DenseRegion,
    track_creation_order: bool,
) -> Result<Vec<u8>> {
    let flags = if track_creation_order { 0x03 } else { 0x00 };
    let mut out = Vec::with_capacity(28);
    out.push(0); // version 0
    out.push(flags);
    if track_creation_order {
        let max_ci = u16::try_from(region.max_creation_index).map_err(|_| {
            Error::UnsupportedFeature(
                "dense attribute max creation index exceeds u16 capacity".into(),
            )
        })?;
        out.extend_from_slice(&max_ci.to_le_bytes());
    }
    out.extend_from_slice(&region.fractal_heap_addr.to_le_bytes());
    out.extend_from_slice(&region.btree_name_addr.to_le_bytes());
    if track_creation_order {
        out.extend_from_slice(
            &region
                .btree_order_addr
                .unwrap_or(UNDEFINED_ADDRESS)
                .to_le_bytes(),
        );
    }
    Ok(out)
}

/// Encode a dense group-links region (`FRHP` + single `FHDB` + type-5 name
/// B-tree v2 + optional type-6 creation-order B-tree v2).
pub(crate) fn encode_dense_links_region(
    entries: &[(&str, Vec<u8>)],
    track_creation_order: bool,
    config: &DenseStorageConfig,
    base_address: u64,
) -> Result<DenseRegion> {
    config.validate()?;
    let payloads: Vec<&[u8]> = entries.iter().map(|(_, p)| p.as_slice()).collect();
    let (frhp_addr, heap_bytes, heap_ids) =
        encode_single_direct_block_fractal_heap(&payloads, config, base_address)?;

    let mut out = heap_bytes;
    // Type 5: Link Name Hash (`hash: u32 LE` + `heap_id[8]`).
    let mut by_hash: Vec<(u32, &str, [u8; 8])> = entries
        .iter()
        .zip(&heap_ids)
        .map(|((name, _), &hid)| (jenkins_lookup3(name.as_bytes()), *name, hid))
        .collect();
    by_hash.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    let type5_records: Vec<Vec<u8>> = by_hash
        .into_iter()
        .map(|(hash, _, hid)| {
            let mut rec = Vec::with_capacity(4 + 8);
            rec.extend_from_slice(&hash.to_le_bytes());
            rec.extend_from_slice(&hid);
            rec
        })
        .collect();
    let name_base = align_u64(base_address + out.len() as u64, 8);
    out.resize((name_base - base_address) as usize, 0);
    let (name_addr, name_bytes) =
        encode_btree_v2_tree(5, &type5_records, config.btree_node_size, name_base)?;
    out.extend_from_slice(&name_bytes);

    let order_addr = if track_creation_order {
        let type6_records: Vec<Vec<u8>> = heap_ids
            .iter()
            .enumerate()
            .map(|(co, hid)| {
                let mut rec = Vec::with_capacity(8 + 8);
                rec.extend_from_slice(&(co as u64).to_le_bytes());
                rec.extend_from_slice(hid);
                rec
            })
            .collect();
        let ord_base = align_u64(base_address + out.len() as u64, 8);
        out.resize((ord_base - base_address) as usize, 0);
        let (addr, bytes) =
            encode_btree_v2_tree(6, &type6_records, config.btree_node_size, ord_base)?;
        out.extend_from_slice(&bytes);
        Some(addr)
    } else {
        None
    };

    Ok(DenseRegion {
        bytes: out,
        fractal_heap_addr: frhp_addr,
        btree_name_addr: name_addr,
        btree_order_addr: order_addr,
        max_creation_index: entries.len() as u64,
    })
}

/// Encode a dense attributes region (`FRHP` + single `FHDB` + type-8 name
/// B-tree v2 + optional type-9 creation-order B-tree v2).
pub(crate) fn encode_dense_attrs_region(
    entries: &[(&str, u8, u32, Vec<u8>)],
    track_creation_order: bool,
    config: &DenseStorageConfig,
    base_address: u64,
) -> Result<DenseRegion> {
    config.validate()?;
    let payloads: Vec<&[u8]> = entries.iter().map(|(_, _, _, p)| p.as_slice()).collect();
    let (frhp_addr, heap_bytes, heap_ids) =
        encode_single_direct_block_fractal_heap(&payloads, config, base_address)?;

    let mut out = heap_bytes;
    // Type 8: Attribute Name Hash (`heap_id[8]` + `flags: u8` + `creation_order: u32` + `hash: u32`).
    let mut by_hash: Vec<(u32, &str, u8, u32, [u8; 8])> = entries
        .iter()
        .zip(&heap_ids)
        .map(|((name, flags, co, _), &hid)| {
            (jenkins_lookup3(name.as_bytes()), *name, *flags, *co, hid)
        })
        .collect();
    by_hash.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    let type8_records: Vec<Vec<u8>> = by_hash
        .into_iter()
        .map(|(hash, _, flags, co, hid)| {
            let mut rec = Vec::with_capacity(8 + 1 + 4 + 4);
            rec.extend_from_slice(&hid);
            rec.push(flags);
            rec.extend_from_slice(&co.to_le_bytes());
            rec.extend_from_slice(&hash.to_le_bytes());
            rec
        })
        .collect();
    let name_base = align_u64(base_address + out.len() as u64, 8);
    out.resize((name_base - base_address) as usize, 0);
    let (name_addr, name_bytes) =
        encode_btree_v2_tree(8, &type8_records, config.btree_node_size, name_base)?;
    out.extend_from_slice(&name_bytes);

    let max_co = entries
        .iter()
        .map(|(_, _, co, _)| u64::from(*co) + 1)
        .max()
        .unwrap_or(0);
    let order_addr = if track_creation_order {
        let mut by_co: Vec<(u32, u8, [u8; 8])> = entries
            .iter()
            .zip(&heap_ids)
            .map(|((_, flags, co, _), &hid)| (*co, *flags, hid))
            .collect();
        by_co.sort_by_key(|(co, _, _)| *co);
        let type9_records: Vec<Vec<u8>> = by_co
            .into_iter()
            .map(|(co, flags, hid)| {
                let mut rec = Vec::with_capacity(8 + 1 + 4);
                rec.extend_from_slice(&hid);
                rec.push(flags);
                rec.extend_from_slice(&co.to_le_bytes());
                rec
            })
            .collect();
        let ord_base = align_u64(base_address + out.len() as u64, 8);
        out.resize((ord_base - base_address) as usize, 0);
        let (addr, bytes) =
            encode_btree_v2_tree(9, &type9_records, config.btree_node_size, ord_base)?;
        out.extend_from_slice(&bytes);
        Some(addr)
    } else {
        None
    };

    Ok(DenseRegion {
        bytes: out,
        fractal_heap_addr: frhp_addr,
        btree_name_addr: name_addr,
        btree_order_addr: order_addr,
        max_creation_index: max_co,
    })
}

/// Encode a single-direct-block Fractal Heap (`FRHP` followed by `FHDB`)
/// returning `(frhp_addr, bytes, managed_heap_ids)`.
fn encode_single_direct_block_fractal_heap(
    objects: &[&[u8]],
    config: &DenseStorageConfig,
    base_address: u64,
) -> Result<(u64, Vec<u8>, Vec<[u8; 8]>)> {
    // FHDB prefix: sig(4) + ver(1) + heap_hdr_addr(8) + block_offset(5) + checksum(4) = 22 bytes.
    const FHDB_PREFIX_LEN: usize = 4 + 1 + 8 + 5 + 4;
    let payload_total = objects.iter().try_fold(0usize, |acc, obj| {
        acc.checked_add(obj.len())
            .ok_or_else(|| Error::InvalidDefinition("fractal heap payload overflow".into()))
    })?;
    let needed = FHDB_PREFIX_LEN
        .checked_add(payload_total)
        .ok_or_else(|| Error::InvalidDefinition("fractal heap block size overflow".into()))?;
    if needed > u16::MAX as usize + FHDB_PREFIX_LEN {
        return Err(Error::UnsupportedFeature(
            "dense fractal heap direct block exceeds managed single-block capacity".into(),
        ));
    }
    let mut block_size = config.frhp_starting_block_size as usize;
    while block_size < needed {
        block_size = block_size
            .checked_mul(2)
            .ok_or_else(|| Error::InvalidDefinition("fractal heap block size overflow".into()))?;
    }
    let max_direct = (config.frhp_max_direct_block_size as usize).max(block_size);
    let max_managed_obj =
        u32::try_from(max_direct.min(u16::MAX as usize)).unwrap_or(u16::MAX as u32);
    // Validate every object fits inside a single 2-byte managed heap ID length field.
    let mut offset = FHDB_PREFIX_LEN;
    let mut heap_ids = Vec::with_capacity(objects.len());
    for obj in objects {
        let len_u16 = u16::try_from(obj.len()).map_err(|_| {
            Error::UnsupportedFeature(
                "dense metadata message exceeds single managed fractal heap ID length (64 KiB)"
                    .into(),
            )
        })?;
        let mut hid = [0u8; 8];
        hid[0] = 0x00; // managed object, version 0
        let off_bytes = (offset as u64).to_le_bytes();
        hid[1..6].copy_from_slice(&off_bytes[..5]);
        hid[6..8].copy_from_slice(&len_u16.to_le_bytes());
        heap_ids.push(hid);
        offset += obj.len();
    }

    // FRHP header length (no io_filters): 4+1+2+2+1+4 + 12*8 + 2+8+8+2+2+8+2 + 4 = 146 bytes.
    const FRHP_LEN: usize = 146;
    let frhp_addr = base_address;
    let fhdb_addr = align_u64(base_address + FRHP_LEN as u64, 8);
    let managed_free = (block_size - offset) as u64;

    let mut frhp = Vec::with_capacity(FRHP_LEN);
    frhp.extend_from_slice(b"FRHP");
    frhp.push(0); // version
    frhp.extend_from_slice(&MANAGED_HEAP_ID_LEN.to_le_bytes());
    frhp.extend_from_slice(&0u16.to_le_bytes()); // io_filters_len
    frhp.push(FRHP_FLAG_CHECKSUM_DIRECT_BLOCKS);
    frhp.extend_from_slice(&max_managed_obj.to_le_bytes());
    frhp.extend_from_slice(&1u64.to_le_bytes()); // next_huge_id
    frhp.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes()); // btree_huge_objects_addr
    frhp.extend_from_slice(&managed_free.to_le_bytes()); // managed_free_space_amount
    frhp.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes()); // free_space_managed_addr
    frhp.extend_from_slice(&(block_size as u64).to_le_bytes()); // managed_space_amount
    frhp.extend_from_slice(&(block_size as u64).to_le_bytes()); // managed_alloc_amount
    frhp.extend_from_slice(&(offset as u64).to_le_bytes()); // managed_iter_offset
    frhp.extend_from_slice(&(objects.len() as u64).to_le_bytes()); // managed_objects_count
    frhp.extend_from_slice(&0u64.to_le_bytes()); // huge_objects_size
    frhp.extend_from_slice(&0u64.to_le_bytes()); // huge_objects_count
    frhp.extend_from_slice(&0u64.to_le_bytes()); // tiny_objects_size
    frhp.extend_from_slice(&0u64.to_le_bytes()); // tiny_objects_count
    frhp.extend_from_slice(&FRHP_TABLE_WIDTH.to_le_bytes());
    frhp.extend_from_slice(&(block_size as u64).to_le_bytes()); // starting_block_size
    frhp.extend_from_slice(&(max_direct as u64).to_le_bytes()); // max_direct_block_size
    frhp.extend_from_slice(&FRHP_MAX_HEAP_SIZE_BITS.to_le_bytes());
    frhp.extend_from_slice(&0u16.to_le_bytes()); // starting_row_root_indirect
    frhp.extend_from_slice(&fhdb_addr.to_le_bytes()); // root_block_address
    frhp.extend_from_slice(&0u16.to_le_bytes()); // current_rows_in_root_indirect (0 = direct)
    let frhp_csum = jenkins_lookup3(&frhp);
    frhp.extend_from_slice(&frhp_csum.to_le_bytes());
    debug_assert_eq!(frhp.len(), FRHP_LEN);

    let mut fhdb = vec![0u8; block_size];
    fhdb[0..4].copy_from_slice(b"FHDB");
    fhdb[4] = 0; // version
    fhdb[5..13].copy_from_slice(&frhp_addr.to_le_bytes());
    fhdb[13..18].copy_from_slice(&[0u8; 5]); // block_offset = 0
                                             // Bytes 18..22 hold the Jenkins lookup3 checksum of the block (with slot zeroed).
    let mut write_pos = FHDB_PREFIX_LEN;
    for obj in objects {
        fhdb[write_pos..write_pos + obj.len()].copy_from_slice(obj);
        write_pos += obj.len();
    }
    let fhdb_csum = jenkins_lookup3(&fhdb);
    fhdb[18..22].copy_from_slice(&fhdb_csum.to_le_bytes());

    let mut out = frhp;
    out.resize((fhdb_addr - base_address) as usize, 0);
    out.extend_from_slice(&fhdb);
    Ok((frhp_addr, out, heap_ids))
}

/// Encode a Version-2 B-tree (`BTHD` + single `BTLF` leaf node).
///
/// Automatically scales `node_size` up if needed so all `records` fit inside
/// one universally supported leaf node (depth 0).
pub(crate) fn encode_btree_v2_tree(
    btree_type: u8,
    records: &[Vec<u8>],
    min_node_size: u32,
    base_address: u64,
) -> Result<(u64, Vec<u8>)> {
    let record_size = records.first().map_or(0usize, Vec::len);
    for rec in records {
        if rec.len() != record_size {
            return Err(Error::InvalidDefinition(
                "B-tree v2 records must all share the same byte width".into(),
            ));
        }
    }
    let record_size_u16 = u16::try_from(record_size)
        .map_err(|_| Error::InvalidDefinition("B-tree v2 record size exceeds u16".into()))?;
    let num_records_u16 = u16::try_from(records.len()).map_err(|_| {
        Error::UnsupportedFeature("single-leaf B-tree v2 record count exceeds u16 capacity".into())
    })?;
    let min_leaf_bytes = 6usize
        .checked_add(records.len().saturating_mul(record_size))
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| Error::InvalidDefinition("B-tree v2 leaf node size overflow".into()))?;
    let node_size = (min_node_size as usize).max(min_leaf_bytes);
    let node_size_u32 = u32::try_from(node_size)
        .map_err(|_| Error::InvalidDefinition("B-tree v2 node size exceeds u32".into()))?;

    // BTHD length: sig(4)+ver(1)+type(1)+node_size(4)+rec_size(2)+depth(2)+split(1)+merge(1)
    //              + root_addr(8) + num_root(2) + total_records(8) + checksum(4) = 38 bytes.
    let bthd_len = 16usize + usize::from(OFFSET_SIZE) + 2 + 8 + 4;
    let leaf_addr = if records.is_empty() {
        UNDEFINED_ADDRESS
    } else {
        align_u64(base_address + bthd_len as u64, 8)
    };

    let mut bthd = Vec::with_capacity(bthd_len);
    bthd.extend_from_slice(b"BTHD");
    bthd.push(0); // version
    bthd.push(btree_type);
    bthd.extend_from_slice(&node_size_u32.to_le_bytes());
    bthd.extend_from_slice(&record_size_u16.to_le_bytes());
    bthd.extend_from_slice(&0u16.to_le_bytes()); // depth = 0 (root is leaf)
    bthd.push(BTREE_V2_SPLIT_PERCENT);
    bthd.push(BTREE_V2_MERGE_PERCENT);
    bthd.extend_from_slice(&leaf_addr.to_le_bytes());
    bthd.extend_from_slice(&num_records_u16.to_le_bytes());
    bthd.extend_from_slice(&(records.len() as u64).to_le_bytes());
    let bthd_csum = jenkins_lookup3(&bthd);
    bthd.extend_from_slice(&bthd_csum.to_le_bytes());

    let mut out = bthd;
    if !records.is_empty() {
        out.resize((leaf_addr - base_address) as usize, 0);
        let mut leaf = Vec::with_capacity(node_size);
        leaf.extend_from_slice(b"BTLF");
        leaf.push(0); // version
        leaf.push(btree_type);
        for rec in records {
            leaf.extend_from_slice(rec);
        }
        let leaf_csum = jenkins_lookup3(&leaf);
        leaf.extend_from_slice(&leaf_csum.to_le_bytes());
        leaf.resize(node_size, 0);
        out.extend_from_slice(&leaf);
    }
    Ok((base_address, out))
}
