//! Incremental HDF5 v2/v3 file updater for appending along unlimited
//! dimensions, applying chunk-scoped region updates, and adding datasets
//! without rewriting untouched chunk payloads.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use hdf5_core::{
    jenkins_lookup3, ByteOrder, CompoundField, Datatype, EnumMember, FillTime, FilterDescription,
    ReferenceType, StringEncoding, StringPadding, StringSize, VarLenKind, UNLIMITED,
};
use io_guard::{FileLockingMode, WriterGuards};

use crate::filters::{encode_chunk_slice, encode_chunks_indexed, reverse_write_filters};
use crate::streaming::{fill_slice_in_place, make_fill_buffer, StreamingDatasetDef};
use crate::{
    align_u64, checked_add_u64, checked_mul_u64, checked_usize, compound_member_offset_size,
    copy_chunk_rows, datatype_element_size, encode_attribute_message,
    encode_btree_v1_chunk_index_abs, encode_dataset_header_raw, encode_global_heap,
    encode_superblock_with_version, expected_data_len, increment_row_major_index, pad_sink_to,
    parent_path, path_basename, plan_attribute_list, row_major_strides,
    validate_writer_filters_raw, AllocTime, AttributeBuilder, ChunkLocation, HeaderMessage,
    HeapLayout, PlannedLayout, MSG_ATTRIBUTE_INFO, MSG_FLAG_SHARED, SUPERBLOCK_V2_SIZE,
    UNDEFINED_ADDRESS,
};
use crate::{Error, Result};

const MSG_DATASPACE: u8 = 0x01;
const MSG_LINK_INFO: u8 = 0x02;
const MSG_DATATYPE: u8 = 0x03;
const MSG_FILL_VALUE: u8 = 0x05;
const MSG_LINK: u8 = 0x06;
const MSG_DATA_LAYOUT: u8 = 0x08;
const MSG_FILTER_PIPELINE: u8 = 0x0b;
const MSG_ATTRIBUTE: u8 = 0x0c;
const MSG_CONTINUATION: u8 = 0x10;

/// Default v1 B-tree indexed-storage `K` parameter for superblock v2/v3 files.
const BTREE_V1_DEFAULT_K: usize = 32;
const BTREE_V1_MAX_CHILDREN: usize = BTREE_V1_DEFAULT_K * 2;
const MAX_HEADER_CHUNKS: usize = 256;
const MAX_BTREE_NODES: usize = 1_000_000;
const MAX_DATATYPE_DEPTH: usize = 16;

/// Parsed metadata for an existing attribute stored inside an `OHDR`.
#[derive(Debug, Clone)]
pub struct ExistingAttribute {
    pub name: String,
    pub datatype: Datatype,
    pub shape: Vec<u64>,
    pub raw_data: Vec<u8>,
}

/// Parsed metadata for an existing dataset discovered by [`Hdf5Appender`].
#[derive(Debug, Clone)]
pub struct ExistingDatasetInfo {
    pub path: String,
    pub address: u64,
    pub datatype: Datatype,
    pub element_size: usize,
    pub shape: Vec<u64>,
    pub max_shape: Option<Vec<u64>>,
    pub chunk_shape: Option<Vec<u64>>,
    pub filters: Vec<FilterDescription>,
    pub fill_value: Option<Vec<u8>>,
    pub fill_time: FillTime,
    pub attributes: Vec<ExistingAttribute>,
}

impl ExistingDatasetInfo {
    pub fn is_unlimited_dim(&self, dim: usize) -> bool {
        self.max_shape
            .as_ref()
            .and_then(|m| m.get(dim))
            .is_some_and(|&v| v == UNLIMITED)
    }

    pub fn attribute(&self, name: &str) -> Option<&ExistingAttribute> {
        self.attributes.iter().find(|a| a.name == name)
    }
}

#[derive(Debug, Clone)]
struct ParsedSuperblock {
    version: u8,
    consistency_flags: u8,
    extension_addr: u64,
    eof_address: u64,
    root_address: u64,
}

#[derive(Debug, Clone)]
struct ParsedMessage {
    type_id: u8,
    flags: u8,
    creation_order: Option<u16>,
    payload: Vec<u8>,
    /// Index into `ParsedHeader::chunks`.
    chunk_index: usize,
    /// File offset of the start of the message header.
    msg_offset: u64,
    /// Total byte length of the message header + payload.
    msg_total_len: usize,
    /// File offset of `payload[0]`.
    payload_offset: u64,
}

#[derive(Debug, Clone)]
struct ParsedHeaderChunk {
    /// Start address of the `OHDR` or `OCHK` block (checksum input starts here).
    address: u64,
    /// Byte length from `address` up to (excluding) the trailing 4-byte checksum.
    header_body_len: usize,
    /// File offset where message bytes begin inside this chunk.
    body_start: u64,
    /// Byte length of the message region inside this chunk.
    body_len: usize,
    is_ochk: bool,
    /// For `OCHK` chunks, the parent `MSG_CONTINUATION` payload offset pointing here.
    parent_cont_payload_offset: Option<u64>,
}

#[derive(Debug, Clone)]
struct ParsedHeader {
    address: u64,
    track_order: bool,
    chunks: Vec<ParsedHeaderChunk>,
    messages: Vec<ParsedMessage>,
}

#[derive(Debug, Clone)]
struct ParsedLink {
    name: String,
    target_address: u64,
    /// File offset of the 8-byte `target_address` field inside the group's `OHDR`.
    target_address_offset: u64,
}

#[derive(Debug, Clone)]
struct ParsedGroup {
    address: u64,
    links: Vec<ParsedLink>,
    header: ParsedHeader,
}

#[derive(Debug, Clone)]
struct ParsedDatasetLayout {
    chunk_shape: Option<Vec<u64>>,
    btree_address: u64,
    btree_address_offset: Option<u64>,
    contiguous_address: u64,
    is_compact: bool,
    dataspace_shape_offset: u64,
}

#[derive(Debug, Clone)]
struct DatasetEntry {
    info: ExistingDatasetInfo,
    layout: ParsedDatasetLayout,
    header: ParsedHeader,
}

/// Incremental updater over an existing HDF5 superblock v2/v3 file.
pub struct Hdf5Appender<F: Read + Write + Seek> {
    file: F,
    sb: ParsedSuperblock,
    groups: BTreeMap<String, ParsedGroup>,
    datasets: BTreeMap<String, DatasetEntry>,
    /// File offset cursor for new allocations (always >= `sb.eof_address`).
    eof: u64,
    guards: Option<WriterGuards>,
}

impl Hdf5Appender<File> {
    /// Open an existing HDF5 v2/v3 file path for incremental updates with
    /// exclusive in-process reader/writer isolation. Respects
    /// `HDF5_USE_FILE_LOCKING` (defaults to lockless `None`).
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        let (file, guards) = io_guard::open_writer_for_append(path.as_ref(), None)?;
        Self::open_with_guards(file, Some(guards))
    }

    /// Open an existing HDF5 v2/v3 file path with an explicit advisory lock mode.
    pub fn open_path_with_locking(
        path: impl AsRef<Path>,
        locking: FileLockingMode,
    ) -> Result<Self> {
        let (file, guards) = io_guard::open_writer_for_append(path.as_ref(), Some(locking))?;
        Self::open_with_guards(file, Some(guards))
    }

    /// Adopt an already-opened read-write [`File`] with exclusive in-process isolation.
    pub fn open_file(file: File) -> Result<Self> {
        Self::open_file_with_locking(file, None, None)
    }

    /// Adopt an already-opened read-write [`File`] with an explicit optional lock mode.
    pub fn open_file_with_locking(
        file: File,
        path: Option<&Path>,
        locking: Option<FileLockingMode>,
    ) -> Result<Self> {
        let guards = io_guard::guard_writer_file(&file, path, locking)?;
        Self::open_with_guards(file, Some(guards))
    }
}

impl<F: Read + Write + Seek> Hdf5Appender<F> {
    /// Open and index the metadata tree of an existing HDF5 v2/v3 file.
    /// Raw chunk payloads are never read on open.
    pub fn open(file: F) -> Result<Self> {
        Self::open_with_guards(file, None)
    }

    fn open_with_guards(mut file: F, guards: Option<WriterGuards>) -> Result<Self> {
        let actual_len = file.seek(SeekFrom::End(0))?;
        let sb = read_superblock(&mut file, actual_len)?;
        let eof = sb.eof_address.max(actual_len);
        let mut groups = BTreeMap::new();
        let mut datasets = BTreeMap::new();
        let mut visited = BTreeSet::new();
        walk_group(
            &mut file,
            actual_len,
            "",
            sb.root_address,
            &mut visited,
            &mut groups,
            &mut datasets,
        )?;
        Ok(Self {
            file,
            sb,
            groups,
            datasets,
            eof,
            guards,
        })
    }

    /// Active advisory write-locking mode, if opened via a guarded file constructor.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.guards
            .as_ref()
            .map_or(FileLockingMode::None, |g| g.locking_mode)
    }

    pub fn dataset_info(&self, path: &str) -> Option<&ExistingDatasetInfo> {
        let key = normalize_path(path);
        self.datasets.get(&key).map(|e| &e.info)
    }

    pub fn dataset_paths(&self) -> Vec<String> {
        self.datasets.keys().cloned().collect()
    }

    pub fn dataset_address(&self, path: &str) -> Option<u64> {
        let key = normalize_path(path);
        self.datasets.get(&key).map(|e| e.info.address)
    }

    pub fn group_paths(&self) -> Vec<String> {
        self.groups.keys().cloned().collect()
    }

    pub fn current_eof(&self) -> u64 {
        self.eof
    }

    /// Read raw bytes from a global heap object referenced by an attribute
    /// (used by NetCDF-4 discovery for `DIMENSION_LIST` object references).
    pub fn read_global_heap_object(
        &mut self,
        collection_addr: u64,
        obj_index: u16,
    ) -> Result<Vec<u8>> {
        let file_len = self.file.seek(SeekFrom::End(0))?;
        let hdr = read_exact_at(&mut self.file, file_len, collection_addr, 16)?;
        if &hdr[..4] != b"GCOL" || hdr[4] != 1 {
            return Err(Error::InvalidDefinition(
                "invalid global heap collection header".into(),
            ));
        }
        let collection_size = u64::from_le_bytes(
            hdr[8..16]
                .try_into()
                .map_err(|_| Error::InvalidDefinition("truncated global heap size".into()))?,
        );
        let body_len = collection_size
            .checked_sub(16)
            .ok_or_else(|| Error::InvalidDefinition("global heap collection too small".into()))?;
        let body = read_exact_at(
            &mut self.file,
            file_len,
            checked_add_u64(collection_addr, 16, "gcol body")?,
            checked_usize(body_len, "gcol body")?,
        )?;
        let mut pos = 0usize;
        while pos + 16 <= body.len() {
            let idx = u16::from_le_bytes([body[pos], body[pos + 1]]);
            let obj_len_u64 = u64::from_le_bytes([
                body[pos + 8],
                body[pos + 9],
                body[pos + 10],
                body[pos + 11],
                body[pos + 12],
                body[pos + 13],
                body[pos + 14],
                body[pos + 15],
            ]);
            let obj_len = checked_usize(obj_len_u64, "global heap object length")?;
            pos += 16;
            if idx == 0 {
                break;
            }
            let end = pos
                .checked_add(obj_len)
                .ok_or_else(|| Error::InvalidDefinition("global heap object overflow".into()))?;
            if end > body.len() {
                return Err(Error::InvalidDefinition(
                    "global heap object exceeds collection bounds".into(),
                ));
            }
            if idx == obj_index {
                return Ok(body[pos..end].to_vec());
            }
            let padded = usize::try_from(align_u64(obj_len_u64, 8))
                .map_err(|_| Error::InvalidDefinition("global heap alignment overflow".into()))?;
            pos = pos
                .checked_add(padded)
                .ok_or_else(|| Error::InvalidDefinition("global heap cursor overflow".into()))?;
        }
        Err(Error::InvalidDefinition(format!(
            "global heap object {obj_index} not found at {collection_addr:#x}"
        )))
    }

    /// Write an N-D hyperslab (`origin`, `slab_shape`) into an existing chunked
    /// or contiguous dataset, optionally extending unlimited dimensions.
    ///
    /// Untouched chunks on disk are never read, decompressed, or rewritten.
    pub fn write_slab(
        &mut self,
        path: &str,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();

        let rank = entry.info.shape.len();
        if origin.len() != rank || slab_shape.len() != rank {
            return Err(Error::InvalidDefinition(format!(
                "slab rank mismatch for dataset '{key}': expected {rank}"
            )));
        }
        let expected = expected_data_len(slab_shape, entry.info.element_size)?;
        if raw_bytes.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{key}' slab"),
                expected,
                actual: raw_bytes.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }

        let Some(chunk_shape) = entry.layout.chunk_shape.clone() else {
            return self.write_contiguous_slab(&entry, origin, slab_shape, raw_bytes);
        };

        let mut slab_end = Vec::with_capacity(rank);
        let mut new_shape = entry.info.shape.clone();
        let mut first_chunk = Vec::with_capacity(rank);
        let mut chunk_counts = Vec::with_capacity(rank);
        for d in 0..rank {
            let end = checked_add_u64(origin[d], slab_shape[d], "slab end")?;
            if entry.info.is_unlimited_dim(d) {
                if end > new_shape[d] {
                    new_shape[d] = end;
                }
            } else if end > entry.info.shape[d] {
                return Err(Error::InvalidDefinition(format!(
                    "slab range {}..{end} exceeds fixed dimension {d} size {} of dataset '{key}'",
                    origin[d], entry.info.shape[d]
                )));
            }
            let c_start = origin[d] / chunk_shape[d];
            let c_last = (end - 1) / chunk_shape[d];
            slab_end.push(end);
            first_chunk.push(c_start);
            chunk_counts.push(c_last - c_start + 1);
        }

        let file_len = self.file.seek(SeekFrom::End(0))?;
        let mut chunk_map = if entry.layout.btree_address == UNDEFINED_ADDRESS {
            BTreeMap::new()
        } else {
            read_btree_v1_chunks(
                &mut self.file,
                file_len,
                entry.layout.btree_address,
                &chunk_shape,
            )?
        };

        let chunk_elems = chunk_shape.iter().try_fold(1u64, |acc, &d| {
            checked_mul_u64(acc, d, "chunk element count")
        })?;
        let elem_u64 = u64::try_from(entry.info.element_size)
            .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
        let chunk_bytes = checked_usize(
            checked_mul_u64(chunk_elems, elem_u64, "chunk byte length")?,
            "chunk byte length",
        )?;
        let slab_strides = row_major_strides(slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(&chunk_shape, "chunk stride")?;
        let total_touched = checked_usize(
            chunk_counts
                .iter()
                .try_fold(1u64, |acc, &c| checked_mul_u64(acc, c, "slab chunk count"))?,
            "slab chunk count",
        )?;

        // Classify touched chunks into full-overwrite (no read needed) vs
        // partial-update (read only that single existing chunk if present).
        let mut full_jobs: Vec<(Vec<u64>, u64, u64, Vec<u64>)> = Vec::new();
        let mut partial_results: Vec<(Vec<u64>, Vec<u8>)> = Vec::new();
        let mut rel = vec![0u64; rank];

        for _ in 0..total_touched {
            let mut coords = Vec::with_capacity(rank);
            let mut counts = Vec::with_capacity(rank);
            let mut src_elem = 0u64;
            let mut dst_elem = 0u64;
            let mut covers_all = true;

            for d in 0..rank {
                let c_idx = first_chunk[d] + rel[d];
                coords.push(c_idx);
                let c_base = checked_mul_u64(c_idx, chunk_shape[d], "chunk base")?;
                let c_end = checked_add_u64(c_base, chunk_shape[d], "chunk end")?;
                let ov_start = origin[d].max(c_base);
                let ov_end = slab_end[d].min(c_end);
                let count = ov_end - ov_start;
                let s_off = ov_start - origin[d];
                let d_off = ov_start - c_base;
                src_elem = checked_add_u64(
                    src_elem,
                    checked_mul_u64(s_off, slab_strides[d], "slab src offset")?,
                    "slab src offset",
                )?;
                dst_elem = checked_add_u64(
                    dst_elem,
                    checked_mul_u64(d_off, chunk_strides[d], "chunk dst offset")?,
                    "chunk dst offset",
                )?;
                counts.push(count);
                let valid_dim = if entry.info.is_unlimited_dim(d) {
                    chunk_shape[d]
                } else {
                    entry.info.shape[d]
                        .saturating_sub(c_base)
                        .min(chunk_shape[d])
                };
                if d_off != 0 || count != valid_dim {
                    covers_all = false;
                }
            }

            if covers_all || !chunk_map.contains_key(&coords) {
                full_jobs.push((coords, src_elem, dst_elem, counts));
            } else {
                let existing = chunk_map[&coords];
                let stored_len = checked_usize(u64::from(existing.size), "existing chunk size")?;
                let stored = read_exact_at(&mut self.file, file_len, existing.address, stored_len)?;
                let mut decoded = reverse_write_filters(
                    &stored,
                    &entry.info.filters,
                    existing.filter_mask,
                    entry.info.element_size,
                    chunk_bytes,
                )?;
                if decoded.len() != chunk_bytes {
                    return Err(Error::InvalidDefinition(format!(
                        "decoded chunk size mismatch in dataset '{key}': expected {chunk_bytes} bytes, got {}",
                        decoded.len()
                    )));
                }
                copy_chunk_rows(
                    raw_bytes,
                    &mut decoded,
                    entry.info.element_size,
                    &slab_strides,
                    &chunk_strides,
                    &counts,
                    0,
                    src_elem,
                    dst_elem,
                    0,
                )?;
                partial_results.push((coords, decoded));
            }
            increment_row_major_index(&mut rel, &chunk_counts);
        }

        // Encode all full/new chunks in parallel with Rayon.
        let mut new_encoded: Vec<(Vec<u64>, Vec<u8>)> =
            Vec::with_capacity(full_jobs.len() + partial_results.len());
        if !full_jobs.is_empty() {
            let encoded = encode_chunks_indexed(full_jobs.len(), chunk_bytes, |scratch, idx| {
                let (_, src_elem, dst_elem, ref counts) = full_jobs[idx];
                let is_full = counts.iter().zip(&chunk_shape).all(|(&c, &cd)| c == cd);
                if scratch.raw_chunk.len() != chunk_bytes {
                    scratch.raw_chunk.resize(chunk_bytes, 0);
                }
                if !is_full {
                    fill_slice_in_place(
                        &mut scratch.raw_chunk,
                        entry.info.fill_value.as_deref(),
                        entry.info.element_size,
                    );
                }
                copy_chunk_rows(
                    raw_bytes,
                    &mut scratch.raw_chunk,
                    entry.info.element_size,
                    &slab_strides,
                    &chunk_strides,
                    counts,
                    0,
                    src_elem,
                    dst_elem,
                    0,
                )?;
                let mut out = Vec::new();
                scratch.apply_raw_chunk_into(
                    &entry.info.filters,
                    entry.info.element_size,
                    &mut out,
                )?;
                Ok(out)
            })?;
            for ((coords, _, _, _), payload) in full_jobs.into_iter().zip(encoded) {
                new_encoded.push((coords, payload));
            }
        }
        if !partial_results.is_empty() {
            let refs: Vec<&[u8]> = partial_results.iter().map(|(_, b)| b.as_slice()).collect();
            let encoded = encode_chunk_slice(
                &refs,
                &entry.info.filters,
                entry.info.element_size,
                chunk_bytes,
            )?;
            for ((coords, _), payload) in partial_results.into_iter().zip(encoded) {
                new_encoded.push((coords, payload));
            }
        }

        // Write touched chunks (overwrite unfiltered same-size chunks in place;
        // append new/filtered chunks at EOF so existing chunks stay untouched).
        let mut cursor = align_u64(self.eof, 8);
        for (coords, payload) in new_encoded {
            let size = u32::try_from(payload.len()).map_err(|_| {
                Error::UnsupportedFeature(
                    "encoded chunk byte length exceeds the 4-byte chunk index size field".into(),
                )
            })?;
            let existing_loc = chunk_map.get(&coords).copied();
            let target_addr = match existing_loc {
                Some(prev)
                    if entry.info.filters.is_empty()
                        && usize::try_from(prev.size).ok() == Some(payload.len()) =>
                {
                    prev.address
                }
                _ => {
                    let addr = cursor;
                    cursor = checked_add_u64(
                        cursor,
                        u64::try_from(payload.len()).map_err(|_| {
                            Error::InvalidDefinition("chunk length overflow".into())
                        })?,
                        "appended chunk end",
                    )?;
                    addr
                }
            };
            self.file.seek(SeekFrom::Start(target_addr))?;
            self.file.write_all(&payload)?;
            chunk_map.insert(
                coords,
                ChunkLocation {
                    address: target_addr,
                    size,
                    filter_mask: 0,
                },
            );
        }

        // Append updated v1 B-tree index at EOF (leaving old chunk data untouched).
        let btree_addr = align_u64(cursor, 8);
        let btree_entries: Vec<(Vec<u64>, ChunkLocation)> = chunk_map.into_iter().collect();
        let btree_bytes =
            encode_btree_v1_chunk_index_abs(&chunk_shape, &btree_entries, btree_addr)?;
        self.file.seek(SeekFrom::Start(btree_addr))?;
        self.file.write_all(&btree_bytes)?;
        let new_eof = align_u64(
            checked_add_u64(
                btree_addr,
                u64::try_from(btree_bytes.len())
                    .map_err(|_| Error::InvalidDefinition("B-tree length overflow".into()))?,
                "B-tree end",
            )?,
            8,
        );

        // Patch dataset dataspace dims + btree_address in-place (fixed 8-byte fields).
        let btree_offset = entry.layout.btree_address_offset.ok_or_else(|| {
            Error::InvalidDefinition(format!("dataset '{key}' has no patchable B-tree address"))
        })?;
        self.patch_dataset_shape_and_btree(&key, &new_shape, btree_offset, btree_addr)?;

        let ds_addr = entry.info.address;
        for ds in self.datasets.values_mut() {
            if ds.info.address == ds_addr {
                ds.info.shape = new_shape.clone();
                ds.layout.btree_address = btree_addr;
            }
        }
        self.update_eof(new_eof)
    }

    /// Extend a dataset's logical dataspace shape along unlimited dimensions
    /// without allocating or rewriting chunks (used to synchronize sibling
    /// unlimited variables when another variable extends the shared dimension).
    pub fn extend_dataset_shape(&mut self, path: &str, new_shape: &[u64]) -> Result<()> {
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        if new_shape.len() != entry.info.shape.len() {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{key}' shape rank mismatch: expected {}, got {}",
                entry.info.shape.len(),
                new_shape.len()
            )));
        }
        for (d, (&old_dim, &new_dim)) in entry.info.shape.iter().zip(new_shape).enumerate() {
            if new_dim < old_dim {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' dimension {d} cannot shrink from {old_dim} to {new_dim}"
                )));
            }
            if !entry.info.is_unlimited_dim(d) && new_dim != old_dim {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{key}' fixed dimension {d} cannot change from {old_dim} to {new_dim}"
                )));
            }
        }
        if new_shape == entry.info.shape.as_slice() {
            return Ok(());
        }
        let shape_offset = entry.layout.dataspace_shape_offset;
        self.file.seek(SeekFrom::Start(shape_offset))?;
        for &dim in new_shape {
            self.file.write_all(&dim.to_le_bytes())?;
        }
        self.recompute_chunk_checksum_for_offset(&entry.header, shape_offset)?;
        let ds_addr = entry.info.address;
        for ds in self.datasets.values_mut() {
            if ds.info.address == ds_addr {
                ds.info.shape = new_shape.to_vec();
                for msg in &mut ds.header.messages {
                    if msg.type_id == MSG_DATASPACE && shape_offset >= msg.payload_offset {
                        if let Ok(base) = usize::try_from(shape_offset - msg.payload_offset) {
                            for (i, &dim) in new_shape.iter().enumerate() {
                                let pos = base + i * 8;
                                if pos + 8 <= msg.payload.len() {
                                    msg.payload[pos..pos + 8].copy_from_slice(&dim.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Extend a 1-D unlimited dataset (such as a hidden NetCDF-4 dimension
    /// scale) by appending zero-filled elements without rewriting existing chunks.
    pub fn extend_unlimited_zeros(&mut self, path: &str, new_len: u64) -> Result<()> {
        let key = normalize_path(path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        if entry.info.shape.len() != 1 || !entry.info.is_unlimited_dim(0) {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{key}' is not a 1-D unlimited dataset"
            )));
        }
        let old_len = entry.info.shape[0];
        if new_len <= old_len {
            return Ok(());
        }
        let add_elems = checked_usize(new_len - old_len, "dimension scale extension")?;
        let zeros = make_fill_buffer(
            add_elems.saturating_mul(entry.info.element_size),
            entry.info.fill_value.as_deref(),
            entry.info.element_size,
        );
        self.write_slab(&key, &[old_len], &[new_len - old_len], &zeros)
    }

    /// Add a brand-new dataset (with optional `raw_data` or empty for lazy
    /// `no_fill`) to an existing root or nested group, without moving or
    /// rewriting existing datasets' chunks.
    ///
    /// Returns the object header address of the newly created dataset.
    pub fn add_dataset(
        &mut self,
        def: &StreamingDatasetDef,
        raw_data: Option<&[u8]>,
        target_addresses: &BTreeMap<String, u64>,
    ) -> Result<u64> {
        def.validate()?;
        let key = normalize_path(&def.name);
        if self.datasets.contains_key(&key) || self.groups.contains_key(&key) {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 object '{key}' already exists"
            )));
        }
        let element_size = datatype_element_size(&def.datatype)?;
        let filters =
            validate_writer_filters_raw(&def.layout, &def.shape, &def.filters, element_size)?;
        let fill_time = def.fill_time.unwrap_or(FillTime::IfSet);
        let alloc_time = def.alloc_time.unwrap_or(match def.layout {
            PlannedLayout::Compact => AllocTime::Early,
            PlannedLayout::Contiguous => AllocTime::Late,
            PlannedLayout::Chunked { .. } => AllocTime::Incremental,
        });

        // Ensure parent groups exist (create any missing intermediate groups at EOF).
        if let Some(parent) = parent_path(&key) {
            self.ensure_group_path(parent)?;
        }

        let mut cursor = align_u64(self.eof, 8);

        // Emit raw data / chunks / B-tree at EOF.
        let materialize_early_fill = raw_data.is_none()
            && alloc_time == AllocTime::Early
            && fill_time == FillTime::Always
            && !def.shape.contains(&0);
        let early_fill_buf = if materialize_early_fill {
            let expected = expected_data_len(&def.shape, element_size)?;
            Some(make_fill_buffer(
                expected,
                def.fill_value.as_deref(),
                element_size,
            ))
        } else {
            None
        };
        let effective_raw = raw_data.or(early_fill_buf.as_deref());
        let (layout_address, contiguous_size, _chunk_shape) = match &def.layout {
            PlannedLayout::Contiguous => {
                let expected = expected_data_len(&def.shape, element_size)?;
                let size_u64 = u64::try_from(expected)
                    .map_err(|_| Error::InvalidDefinition("contiguous size overflow".into()))?;
                let addr = match effective_raw {
                    Some(bytes) => {
                        if bytes.len() != expected {
                            return Err(Error::DataLengthMismatch {
                                context: format!("dataset '{key}'"),
                                expected,
                                actual: bytes.len(),
                            });
                        }
                        if bytes.is_empty() {
                            UNDEFINED_ADDRESS
                        } else {
                            let addr = cursor;
                            self.file.seek(SeekFrom::Start(addr))?;
                            self.file.write_all(bytes)?;
                            cursor = align_u64(checked_add_u64(addr, size_u64, "data end")?, 8);
                            addr
                        }
                    }
                    None if def.fill_value.is_some() || fill_time == FillTime::Never => {
                        UNDEFINED_ADDRESS
                    }
                    None => {
                        return Err(Error::InvalidDefinition(format!(
                            "dataset '{key}' has no raw data"
                        )));
                    }
                };
                (addr, size_u64, None)
            }
            PlannedLayout::Chunked { chunk_shape } => {
                let addr = match effective_raw {
                    Some(bytes) if !def.shape.contains(&0) => {
                        let expected = expected_data_len(&def.shape, element_size)?;
                        if bytes.len() != expected {
                            return Err(Error::DataLengthMismatch {
                                context: format!("dataset '{key}'"),
                                expected,
                                actual: bytes.len(),
                            });
                        }
                        let (chunks_bytes, entries) = crate::encode_chunked_raw_abs(
                            bytes,
                            &def.shape,
                            chunk_shape,
                            element_size,
                            &filters,
                            def.fill_value.as_deref(),
                            cursor,
                        )?;
                        let data_end = checked_add_u64(
                            cursor,
                            u64::try_from(chunks_bytes.len()).map_err(|_| {
                                Error::InvalidDefinition("chunk bytes overflow".into())
                            })?,
                            "chunk data end",
                        )?;
                        self.file.seek(SeekFrom::Start(cursor))?;
                        self.file.write_all(&chunks_bytes)?;
                        let btree_addr = align_u64(data_end, 8);
                        let btree_bytes =
                            encode_btree_v1_chunk_index_abs(chunk_shape, &entries, btree_addr)?;
                        self.file.seek(SeekFrom::Start(btree_addr))?;
                        self.file.write_all(&btree_bytes)?;
                        cursor = align_u64(
                            checked_add_u64(
                                btree_addr,
                                u64::try_from(btree_bytes.len()).map_err(|_| {
                                    Error::InvalidDefinition("B-tree overflow".into())
                                })?,
                                "B-tree end",
                            )?,
                            8,
                        );
                        btree_addr
                    }
                    _ => UNDEFINED_ADDRESS,
                };
                (addr, 0u64, Some(chunk_shape.clone()))
            }
            PlannedLayout::Compact => {
                return Err(Error::UnsupportedFeature(
                    "appending compact datasets is not supported".into(),
                ));
            }
        };

        // Plan attributes + fresh global heap collection at EOF (never mutates existing heaps).
        let mut targets = target_addresses.clone();
        for (p, entry) in &self.datasets {
            targets.entry(p.clone()).or_insert(entry.info.address);
        }
        for (p, g) in &self.groups {
            targets.entry(p.clone()).or_insert(g.address);
        }
        let mut heap_objects = Vec::new();
        let planned_attrs =
            plan_attribute_list(def.attributes.iter(), &targets, &mut heap_objects)?;
        let global_heap = encode_global_heap(&heap_objects)?;
        let heap_addr = if global_heap.bytes.is_empty() {
            0
        } else {
            let addr = cursor;
            self.file.seek(SeekFrom::Start(addr))?;
            self.file.write_all(&global_heap.bytes)?;
            cursor = align_u64(
                checked_add_u64(
                    addr,
                    u64::try_from(global_heap.bytes.len())
                        .map_err(|_| Error::InvalidDefinition("global heap overflow".into()))?,
                    "global heap end",
                )?,
                8,
            );
            addr
        };
        let heap = global_heap.layout(heap_addr);

        let header_bytes = encode_dataset_header_raw(
            &def.datatype,
            &def.shape,
            def.max_shape.as_deref(),
            &def.layout,
            &filters,
            def.fill_value.as_deref(),
            fill_time,
            alloc_time,
            contiguous_size,
            &[],
            layout_address,
            &planned_attrs,
            heap,
        )?;
        let dataset_addr = cursor;
        self.file.seek(SeekFrom::Start(dataset_addr))?;
        self.file.write_all(&header_bytes)?;
        cursor = align_u64(
            checked_add_u64(
                dataset_addr,
                u64::try_from(header_bytes.len())
                    .map_err(|_| Error::InvalidDefinition("dataset header overflow".into()))?,
                "dataset header end",
            )?,
            8,
        );
        self.eof = cursor;

        // Relocate parent group header with the new hard link appended.
        let parent_key = parent_path(&key).unwrap_or("").to_string();
        let link_name = path_basename(&key).to_string();
        let link_payload = self.encode_group_link_message(&parent_key, &link_name, dataset_addr)?;
        self.append_group_message(&parent_key, MSG_LINK, link_payload)?;

        // Re-index the newly written dataset header for subsequent operations.
        self.update_eof(self.eof)?;
        let file_len = self.eof;
        let mut dummy_groups = BTreeMap::new();
        let mut dummy_datasets = BTreeMap::new();
        let mut active_stack = BTreeSet::new();
        walk_object(
            &mut self.file,
            file_len,
            &key,
            dataset_addr,
            &mut active_stack,
            &mut dummy_groups,
            &mut dummy_datasets,
        )?;
        if let Some(entry) = dummy_datasets.remove(&key) {
            self.datasets.insert(key, entry);
        }

        Ok(dataset_addr)
    }

    /// Append `(target_address, dim_index)` to a dimension scale's
    /// `REFERENCE_LIST` attribute by updating the scale header in place via an
    /// `OCHK` continuation block, keeping the scale's base `OHDR` address
    /// stable so every existing `DIMENSION_LIST` and hard link stays valid.
    pub fn append_reference_list_entry(
        &mut self,
        scale_path: &str,
        target_address: u64,
        dim_index: u32,
    ) -> Result<()> {
        let key = normalize_path(scale_path);
        let entry = self
            .datasets
            .get(&key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dimension scale '{key}' not found")))?
            .clone();

        // Reject dense attribute storage (MSG_ATTRIBUTE_INFO with defined fractal heap).
        let mut attr_info_max_ci_offset: Option<(u64, u16)> = None;
        for msg in &entry.header.messages {
            if msg.type_id == MSG_ATTRIBUTE_INFO {
                let p = &msg.payload;
                if p.len() < 18 || p[0] != 0 {
                    return Err(Error::UnsupportedFeature(
                        "unsupported MSG_ATTRIBUTE_INFO in dimension scale header".into(),
                    ));
                }
                let flags = p[1];
                let fheap_off = if (flags & 0x01) != 0 { 10usize } else { 2usize };
                if fheap_off + 8 > p.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated MSG_ATTRIBUTE_INFO fractal heap address".into(),
                    ));
                }
                let fheap = u64::from_le_bytes([
                    p[fheap_off],
                    p[fheap_off + 1],
                    p[fheap_off + 2],
                    p[fheap_off + 3],
                    p[fheap_off + 4],
                    p[fheap_off + 5],
                    p[fheap_off + 6],
                    p[fheap_off + 7],
                ]);
                if fheap != UNDEFINED_ADDRESS {
                    return Err(Error::UnsupportedFeature(
                        "dense attribute storage (MSG_ATTRIBUTE_INFO) is not supported by append_reference_list_entry".into(),
                    ));
                }
                if (flags & 0x01) != 0 {
                    let max_ci = u16::from_le_bytes([p[2], p[3]]);
                    attr_info_max_ci_offset = Some((
                        checked_add_u64(msg.payload_offset, 2, "max_ci offset")?,
                        max_ci,
                    ));
                }
            }
        }

        let mut entries: Vec<(u64, u32)> = Vec::new();
        let mut existing_ref_msg: Option<&ParsedMessage> = None;
        let mut max_creation_order: Option<u16> = None;
        for msg in &entry.header.messages {
            if let Some(co) = msg.creation_order {
                max_creation_order = Some(max_creation_order.map_or(co, |m| m.max(co)));
            }
            if msg.type_id != MSG_ATTRIBUTE {
                continue;
            }
            if (msg.flags & MSG_FLAG_SHARED) != 0 {
                return Err(Error::UnsupportedFeature(
                    "shared attribute messages are not supported by append_reference_list_entry"
                        .into(),
                ));
            }
            let attr = parse_attribute_message(&msg.payload)?;
            if attr.name == "REFERENCE_LIST" {
                if existing_ref_msg.is_some() {
                    return Err(Error::InvalidDefinition(
                        "duplicate REFERENCE_LIST attribute in dimension scale header".into(),
                    ));
                }
                validate_reference_list_layout(&attr.datatype, &attr.raw_data)?;
                for chunk in attr.raw_data.chunks_exact(16) {
                    let addr = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let dim = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                    entries.push((addr, dim));
                }
                existing_ref_msg = Some(msg);
            }
        }
        entries.push((target_address, dim_index));

        // Encode updated inline REFERENCE_LIST attribute.
        let mut raw = Vec::with_capacity(entries.len() * 16);
        for (addr, dim) in &entries {
            let start = raw.len();
            raw.extend_from_slice(&addr.to_le_bytes());
            raw.extend_from_slice(&dim.to_le_bytes());
            raw.resize(start + 16, 0);
        }
        let attr_builder = AttributeBuilder::new(
            "REFERENCE_LIST",
            crate::reference_list_datatype(),
            vec![u64::try_from(entries.len()).unwrap_or(0)],
            raw,
        );
        let mut dummy_heap = Vec::new();
        let planned = plan_attribute_list(
            std::iter::once(&attr_builder),
            &BTreeMap::new(),
            &mut dummy_heap,
        )?;
        let attr_payload = encode_attribute_message(&planned[0], HeapLayout::PLACEHOLDER)?;
        let track_order = entry.header.track_order;
        let hdr_len = if track_order { 6usize } else { 4usize };
        let cont_msg_len = hdr_len + 16;

        let new_attr_co = if track_order {
            if let Some(prev) = existing_ref_msg.and_then(|m| m.creation_order) {
                Some(prev)
            } else if let Some((_, max_ci)) = attr_info_max_ci_offset {
                Some(max_ci)
            } else {
                Some(max_creation_order.map_or(0, |m| m.saturating_add(1)))
            }
        } else {
            None
        };

        let file_len = self.file.seek(SeekFrom::End(0))?;

        // Choose which chunk to modify and which message(s) to move into the new OCHK.
        // Fast path: if the existing REFERENCE_LIST sits alone in an OCHK chunk,
        // redirect the parent MSG_CONTINUATION directly to the new OCHK so chain
        // depth stays bounded at 1.
        if let Some(ref_msg) = existing_ref_msg {
            let ci = ref_msg.chunk_index;
            let chunk = &entry.header.chunks[ci];
            let chunk_non_nil_count = entry
                .header
                .messages
                .iter()
                .filter(|m| m.chunk_index == ci && m.type_id != 0)
                .count();
            if chunk.is_ochk && chunk_non_nil_count == 1 {
                if let Some(parent_cont_off) = chunk.parent_cont_payload_offset {
                    let ochk = encode_ochk_block(
                        &[RawHeaderMessage {
                            type_id: MSG_ATTRIBUTE,
                            flags: 0,
                            creation_order: new_attr_co,
                            payload: attr_payload,
                        }],
                        track_order,
                    )?;
                    let ochk_addr = align_u64(self.eof, 8);
                    self.file.seek(SeekFrom::Start(ochk_addr))?;
                    self.file.write_all(&ochk)?;
                    let new_eof = align_u64(
                        checked_add_u64(
                            ochk_addr,
                            u64::try_from(ochk.len()).map_err(|_| {
                                Error::InvalidDefinition("OCHK block overflow".into())
                            })?,
                            "OCHK block end",
                        )?,
                        8,
                    );
                    let mut cont_payload = [0u8; 16];
                    cont_payload[..8].copy_from_slice(&ochk_addr.to_le_bytes());
                    cont_payload[8..16].copy_from_slice(&(ochk.len() as u64).to_le_bytes());
                    self.file.seek(SeekFrom::Start(parent_cont_off))?;
                    self.file.write_all(&cont_payload)?;
                    self.recompute_chunk_checksum_for_offset(&entry.header, parent_cont_off)?;
                    self.update_eof(new_eof)?;
                    self.refresh_dataset_by_address(&key, entry.info.address)?;
                    return Ok(());
                }
            }
        }

        // General path: evict either the existing REFERENCE_LIST message or the
        // largest non-continuation attribute message into a new OCHK block along
        // with the updated REFERENCE_LIST, leaving a MSG_CONTINUATION (+ optional
        // MSG_NIL) in the exact same fixed-size chunk slot.
        let mut target_chunk_idx = None;
        let mut evict_offsets: BTreeSet<u64> = BTreeSet::new();

        if let Some(ref_msg) = existing_ref_msg {
            let ci = ref_msg.chunk_index;
            let mut freed = ref_msg.msg_total_len;
            evict_offsets.insert(ref_msg.msg_offset);
            let mut needed_extra =
                freed < cont_msg_len || (freed > cont_msg_len && freed - cont_msg_len < hdr_len);
            if needed_extra {
                for m in &entry.header.messages {
                    if m.chunk_index == ci
                        && !evict_offsets.contains(&m.msg_offset)
                        && m.type_id != MSG_CONTINUATION
                    {
                        evict_offsets.insert(m.msg_offset);
                        freed += m.msg_total_len;
                        needed_extra = freed < cont_msg_len
                            || (freed > cont_msg_len && freed - cont_msg_len < hdr_len);
                        if !needed_extra {
                            break;
                        }
                    }
                }
            }
            if !needed_extra {
                target_chunk_idx = Some(ci);
            } else {
                evict_offsets.clear();
            }
        }

        if target_chunk_idx.is_none() {
            // Pick the largest single attribute (prefer) or non-continuation message
            // that leaves room for MSG_CONTINUATION (and valid MSG_NIL/exact fit).
            let mut candidates: Vec<&ParsedMessage> = entry
                .header
                .messages
                .iter()
                .filter(|m| m.type_id == MSG_ATTRIBUTE && m.msg_total_len >= cont_msg_len)
                .collect();
            candidates.sort_by_key(|m| std::cmp::Reverse(m.msg_total_len));
            for cand in candidates {
                let rem = cand.msg_total_len - cont_msg_len;
                if rem == 0 || rem >= hdr_len {
                    target_chunk_idx = Some(cand.chunk_index);
                    evict_offsets.insert(cand.msg_offset);
                    break;
                }
            }
        }

        let Some(ci) = target_chunk_idx else {
            return Err(Error::UnsupportedFeature(format!(
                "dimension scale '{key}' header has no message large enough to host an OCHK continuation"
            )));
        };

        let chunk = &entry.header.chunks[ci];
        let chunk_raw = read_exact_at(&mut self.file, file_len, chunk.body_start, chunk.body_len)?;
        let mut kept_raw = Vec::with_capacity(chunk.body_len);
        let mut evicted_raw: Vec<RawHeaderMessage> = Vec::new();
        let mut pos = 0usize;
        while pos + hdr_len <= chunk_raw.len() {
            let type_id = chunk_raw[pos];
            let size = usize::from(u16::from_le_bytes([chunk_raw[pos + 1], chunk_raw[pos + 2]]));
            let flags = chunk_raw[pos + 3];
            let co = if track_order {
                Some(u16::from_le_bytes([chunk_raw[pos + 4], chunk_raw[pos + 5]]))
            } else {
                None
            };
            let total = hdr_len + size;
            if pos + total > chunk_raw.len() {
                break;
            }
            let msg_abs = checked_add_u64(
                chunk.body_start,
                u64::try_from(pos).unwrap_or(0),
                "message offset",
            )?;
            if evict_offsets.contains(&msg_abs) {
                if existing_ref_msg.is_none_or(|rm| rm.msg_offset != msg_abs) {
                    evicted_raw.push(RawHeaderMessage {
                        type_id,
                        flags,
                        creation_order: co,
                        payload: chunk_raw[pos + hdr_len..pos + total].to_vec(),
                    });
                }
            } else {
                kept_raw.extend_from_slice(&chunk_raw[pos..pos + total]);
            }
            pos += total;
        }
        evicted_raw.push(RawHeaderMessage {
            type_id: MSG_ATTRIBUTE,
            flags: 0,
            creation_order: new_attr_co,
            payload: attr_payload,
        });

        let ochk = encode_ochk_block(&evicted_raw, track_order)?;
        let ochk_addr = align_u64(self.eof, 8);
        self.file.seek(SeekFrom::Start(ochk_addr))?;
        self.file.write_all(&ochk)?;
        let new_eof = align_u64(
            checked_add_u64(
                ochk_addr,
                u64::try_from(ochk.len())
                    .map_err(|_| Error::InvalidDefinition("OCHK block overflow".into()))?,
                "OCHK block end",
            )?,
            8,
        );

        let mut cont_payload = [0u8; 16];
        cont_payload[..8].copy_from_slice(&ochk_addr.to_le_bytes());
        cont_payload[8..16].copy_from_slice(&(ochk.len() as u64).to_le_bytes());
        push_raw_header_message(
            &mut kept_raw,
            &RawHeaderMessage {
                type_id: MSG_CONTINUATION,
                flags: 0,
                creation_order: track_order.then_some(0),
                payload: cont_payload.to_vec(),
            },
            track_order,
        )?;
        if kept_raw.len() > chunk.body_len {
            return Err(Error::InvalidDefinition(
                "in-place OCHK continuation rewrite exceeded chunk capacity".into(),
            ));
        }
        let rem = chunk.body_len - kept_raw.len();
        if rem >= hdr_len {
            push_raw_header_message(
                &mut kept_raw,
                &RawHeaderMessage {
                    type_id: 0,
                    flags: 0,
                    creation_order: track_order.then_some(0),
                    payload: vec![0u8; rem - hdr_len],
                },
                track_order,
            )?;
        } else {
            kept_raw.resize(chunk.body_len, 0);
        }
        self.file.seek(SeekFrom::Start(chunk.body_start))?;
        self.file.write_all(&kept_raw)?;
        self.recompute_chunk_checksum_for_offset(&entry.header, chunk.body_start)?;

        if existing_ref_msg.is_none() {
            if let Some((max_ci_off, max_ci)) = attr_info_max_ci_offset {
                let next_ci = max_ci.checked_add(1).ok_or_else(|| {
                    Error::InvalidDefinition(
                        "MSG_ATTRIBUTE_INFO maximum creation index overflow".into(),
                    )
                })?;
                self.file.seek(SeekFrom::Start(max_ci_off))?;
                self.file.write_all(&next_ci.to_le_bytes())?;
                self.recompute_chunk_checksum_for_offset(&entry.header, max_ci_off)?;
            }
        }

        self.update_eof(new_eof)?;
        self.refresh_dataset_by_address(&key, entry.info.address)?;
        Ok(())
    }

    fn refresh_dataset_by_address(&mut self, primary_key: &str, address: u64) -> Result<()> {
        let file_len = self.file.seek(SeekFrom::End(0))?;
        let mut dummy_groups = BTreeMap::new();
        let mut dummy_datasets = BTreeMap::new();
        let mut active_stack = BTreeSet::new();
        walk_object(
            &mut self.file,
            file_len,
            primary_key,
            address,
            &mut active_stack,
            &mut dummy_groups,
            &mut dummy_datasets,
        )?;
        if let Some(updated) = dummy_datasets.remove(primary_key) {
            let matching_keys: Vec<String> = self
                .datasets
                .iter()
                .filter(|(_, e)| e.info.address == address)
                .map(|(k, _)| k.clone())
                .collect();
            for k in matching_keys {
                let mut cloned = updated.clone();
                cloned.info.path.clone_from(&k);
                self.datasets.insert(k, cloned);
            }
        }
        Ok(())
    }

    /// Flush all changes and return the underlying file/sink.
    pub fn finish(mut self) -> Result<F> {
        self.update_eof(self.eof)?;
        self.file.flush()?;
        Ok(self.file)
    }

    fn write_contiguous_slab(
        &mut self,
        entry: &DatasetEntry,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        if entry.layout.is_compact {
            return Err(Error::UnsupportedFeature(format!(
                "incremental append cannot modify compact dataset '{}'",
                entry.info.path
            )));
        }
        if entry.layout.contiguous_address == UNDEFINED_ADDRESS {
            return Err(Error::InvalidDefinition(format!(
                "contiguous dataset '{}' has no allocated storage",
                entry.info.path
            )));
        }
        let rank = entry.info.shape.len();
        if rank == 0 {
            self.file
                .seek(SeekFrom::Start(entry.layout.contiguous_address))?;
            self.file.write_all(raw_bytes)?;
            return Ok(());
        }
        for d in 0..rank {
            let end = checked_add_u64(origin[d], slab_shape[d], "contiguous slab end")?;
            if end > entry.info.shape[d] {
                return Err(Error::InvalidDefinition(format!(
                    "contiguous slab range {}..{end} exceeds dimension {d} size {}",
                    origin[d], entry.info.shape[d]
                )));
            }
        }
        let dst_strides = row_major_strides(&entry.info.shape, "dataset stride")?;
        let src_strides = row_major_strides(slab_shape, "slab stride")?;
        let elem = entry.info.element_size;

        // Fast path when the slab occupies a contiguous slice of the last dimensions.
        let row_bytes = checked_usize(
            checked_mul_u64(
                slab_shape[rank - 1],
                u64::try_from(elem)
                    .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?,
                "row byte length",
            )?,
            "row byte length",
        )?;
        let outer_count = checked_usize(
            slab_shape[..rank - 1]
                .iter()
                .try_fold(1u64, |acc, &d| checked_mul_u64(acc, d, "outer count"))?,
            "outer count",
        )?;
        let mut coords = vec![0u64; rank - 1];
        for row_idx in 0..outer_count {
            let mut src_elem = 0u64;
            let mut dst_elem = origin[rank - 1];
            for d in 0..rank - 1 {
                src_elem = checked_add_u64(
                    src_elem,
                    checked_mul_u64(coords[d], src_strides[d], "src stride")?,
                    "src offset",
                )?;
                dst_elem = checked_add_u64(
                    dst_elem,
                    checked_mul_u64(origin[d] + coords[d], dst_strides[d], "dst stride")?,
                    "dst offset",
                )?;
            }
            let src_byte = checked_usize(
                checked_mul_u64(src_elem, u64::try_from(elem).unwrap_or(0), "src byte")?,
                "src byte",
            )?;
            let dst_addr = checked_add_u64(
                entry.layout.contiguous_address,
                checked_mul_u64(dst_elem, u64::try_from(elem).unwrap_or(0), "dst byte")?,
                "dst addr",
            )?;
            self.file.seek(SeekFrom::Start(dst_addr))?;
            self.file
                .write_all(&raw_bytes[src_byte..src_byte + row_bytes])?;
            if row_idx + 1 < outer_count {
                increment_row_major_index(&mut coords, &slab_shape[..rank - 1]);
            }
        }
        Ok(())
    }

    fn ensure_group_path(&mut self, path: &str) -> Result<()> {
        let mut current = String::new();
        for component in path.split('/').filter(|s| !s.is_empty()) {
            let next = if current.is_empty() {
                component.to_string()
            } else {
                format!("{current}/{component}")
            };
            if !self.groups.contains_key(&next) {
                let parent_track_order = self
                    .groups
                    .get(&current)
                    .is_some_and(|g| g.header.track_order);
                let link_info_msg =
                    crate::encode_link_info_message_with_order(parent_track_order, 0);
                let messages = vec![
                    HeaderMessage::new(MSG_LINK_INFO, link_info_msg),
                    HeaderMessage::new(0x0a, crate::encode_group_info_message()),
                ];
                let header =
                    crate::encode_object_header_v2_with_order(&messages, parent_track_order)?;
                let addr = align_u64(self.eof, 8);
                self.file.seek(SeekFrom::Start(addr))?;
                self.file.write_all(&header)?;
                self.eof = align_u64(
                    checked_add_u64(
                        addr,
                        u64::try_from(header.len()).map_err(|_| {
                            Error::InvalidDefinition("group header overflow".into())
                        })?,
                        "group header end",
                    )?,
                    8,
                );
                let link_payload = self.encode_group_link_message(&current, component, addr)?;
                self.append_group_message(&current, MSG_LINK, link_payload)?;
                let mut visited = BTreeSet::new();
                let mut dummy_ds = BTreeMap::new();
                walk_group(
                    &mut self.file,
                    self.eof,
                    &next,
                    addr,
                    &mut visited,
                    &mut self.groups,
                    &mut dummy_ds,
                )?;
            }
            current = next;
        }
        Ok(())
    }

    fn encode_group_link_message(
        &self,
        group_key: &str,
        link_name: &str,
        target_addr: u64,
    ) -> Result<Vec<u8>> {
        let next_co = self.groups.get(group_key).and_then(|group| {
            group
                .header
                .messages
                .iter()
                .find(|m| m.type_id == MSG_LINK_INFO)
                .and_then(|m| {
                    if m.payload.len() >= 10 && m.payload[0] == 0 && (m.payload[1] & 0x01) != 0 {
                        Some(u64::from_le_bytes([
                            m.payload[2],
                            m.payload[3],
                            m.payload[4],
                            m.payload[5],
                            m.payload[6],
                            m.payload[7],
                            m.payload[8],
                            m.payload[9],
                        ]))
                    } else {
                        None
                    }
                })
        });
        crate::encode_hard_link_message_with_order(link_name, target_addr, next_co)
    }

    fn append_group_message(
        &mut self,
        group_key: &str,
        type_id: u8,
        payload: Vec<u8>,
    ) -> Result<()> {
        let group = self
            .groups
            .get(group_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("group '{group_key}' not found")))?
            .clone();
        let mut messages: Vec<HeaderMessage> = group
            .header
            .messages
            .iter()
            .map(|m| {
                let mut msg_payload = m.payload.clone();
                if type_id == MSG_LINK
                    && m.type_id == MSG_LINK_INFO
                    && msg_payload.len() >= 10
                    && msg_payload[0] == 0
                    && (msg_payload[1] & 0x01) != 0
                {
                    let cur = u64::from_le_bytes([
                        msg_payload[2],
                        msg_payload[3],
                        msg_payload[4],
                        msg_payload[5],
                        msg_payload[6],
                        msg_payload[7],
                        msg_payload[8],
                        msg_payload[9],
                    ]);
                    let next = cur.checked_add(1).ok_or_else(|| {
                        Error::InvalidDefinition("group creation order index overflow".into())
                    })?;
                    msg_payload[2..10].copy_from_slice(&next.to_le_bytes());
                }
                Ok(HeaderMessage {
                    type_id: m.type_id,
                    flags: m.flags,
                    payload: msg_payload,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        messages.push(HeaderMessage::new(type_id, payload));
        let new_header =
            crate::encode_object_header_v2_with_order(&messages, group.header.track_order)?;
        let new_addr = align_u64(self.eof, 8);
        self.file.seek(SeekFrom::Start(new_addr))?;
        self.file.write_all(&new_header)?;
        self.eof = align_u64(
            checked_add_u64(
                new_addr,
                u64::try_from(new_header.len())
                    .map_err(|_| Error::InvalidDefinition("group header overflow".into()))?,
                "group header end",
            )?,
            8,
        );

        if group_key.is_empty() {
            self.sb.root_address = new_addr;
        } else {
            let parent_key = parent_path(group_key).unwrap_or("").to_string();
            let leaf = path_basename(group_key).to_string();
            self.patch_group_link_target(&parent_key, &leaf, new_addr)?;
        }

        // Re-parse the updated group header so subsequent appends stay consistent.
        let mut visited = BTreeSet::new();
        let parsed = parse_object_header(&mut self.file, self.eof, new_addr, &mut visited)?;
        let links = extract_links(&parsed)?;
        self.groups.insert(
            group_key.to_string(),
            ParsedGroup {
                address: new_addr,
                links,
                header: parsed,
            },
        );
        Ok(())
    }

    fn patch_group_link_target(
        &mut self,
        parent_key: &str,
        link_name: &str,
        new_addr: u64,
    ) -> Result<()> {
        let group = self
            .groups
            .get(parent_key)
            .ok_or_else(|| {
                Error::InvalidDefinition(format!("parent group '{parent_key}' not found"))
            })?
            .clone();
        let link = group
            .links
            .iter()
            .find(|l| l.name == link_name)
            .ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "link '{link_name}' not found in group '{parent_key}'"
                ))
            })?;
        let offset = link.target_address_offset;
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(&new_addr.to_le_bytes())?;
        self.recompute_chunk_checksum_for_offset(&group.header, offset)?;
        if let Some(g) = self.groups.get_mut(parent_key) {
            if let Some(entry) = g.links.iter_mut().find(|l| l.name == link_name) {
                entry.target_address = new_addr;
            }
            for msg in &mut g.header.messages {
                if msg.type_id == MSG_LINK && offset >= msg.payload_offset {
                    let rel = usize::try_from(offset - msg.payload_offset).ok();
                    if let Some(pos) = rel {
                        if pos + 8 <= msg.payload.len() {
                            msg.payload[pos..pos + 8].copy_from_slice(&new_addr.to_le_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn patch_dataset_shape_and_btree(
        &mut self,
        key: &str,
        new_shape: &[u64],
        btree_offset: u64,
        btree_addr: u64,
    ) -> Result<()> {
        let entry = self
            .datasets
            .get(key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dataset '{key}' not found")))?
            .clone();
        let shape_offset = entry.layout.dataspace_shape_offset;
        self.file.seek(SeekFrom::Start(shape_offset))?;
        for &dim in new_shape {
            self.file.write_all(&dim.to_le_bytes())?;
        }
        self.file.seek(SeekFrom::Start(btree_offset))?;
        self.file.write_all(&btree_addr.to_le_bytes())?;
        let shape_chunk = find_header_chunk_index(&entry.header, shape_offset)?;
        let btree_chunk = find_header_chunk_index(&entry.header, btree_offset)?;
        self.recompute_chunk_checksum(&entry.header.chunks[shape_chunk])?;
        if btree_chunk != shape_chunk {
            self.recompute_chunk_checksum(&entry.header.chunks[btree_chunk])?;
        }
        // Keep cached message payloads synchronized with on-disk patches.
        let ds_addr = entry.info.address;
        for ds in self.datasets.values_mut() {
            if ds.info.address != ds_addr {
                continue;
            }
            for msg in &mut ds.header.messages {
                if msg.type_id == MSG_DATASPACE && shape_offset >= msg.payload_offset {
                    if let Ok(base) = usize::try_from(shape_offset - msg.payload_offset) {
                        for (i, &dim) in new_shape.iter().enumerate() {
                            let pos = base + i * 8;
                            if pos + 8 <= msg.payload.len() {
                                msg.payload[pos..pos + 8].copy_from_slice(&dim.to_le_bytes());
                            }
                        }
                    }
                } else if msg.type_id == MSG_DATA_LAYOUT && btree_offset >= msg.payload_offset {
                    if let Ok(pos) = usize::try_from(btree_offset - msg.payload_offset) {
                        if pos + 8 <= msg.payload.len() {
                            msg.payload[pos..pos + 8].copy_from_slice(&btree_addr.to_le_bytes());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn recompute_chunk_checksum_for_offset(
        &mut self,
        header: &ParsedHeader,
        offset: u64,
    ) -> Result<()> {
        let idx = find_header_chunk_index(header, offset)?;
        self.recompute_chunk_checksum(&header.chunks[idx])
    }

    fn recompute_chunk_checksum(&mut self, chunk: &ParsedHeaderChunk) -> Result<()> {
        let file_len = self.file.seek(SeekFrom::End(0))?;
        let body = read_exact_at(
            &mut self.file,
            file_len,
            chunk.address,
            chunk.header_body_len,
        )?;
        let checksum = jenkins_lookup3(&body);
        self.file.seek(SeekFrom::Start(checked_add_u64(
            chunk.address,
            u64::try_from(chunk.header_body_len)
                .map_err(|_| Error::InvalidDefinition("header length overflow".into()))?,
            "header checksum offset",
        )?))?;
        self.file.write_all(&checksum.to_le_bytes())?;
        Ok(())
    }

    fn update_eof(&mut self, new_eof: u64) -> Result<()> {
        let physical_len = self.file.seek(SeekFrom::End(0))?;
        let target_eof = align_u64(new_eof.max(self.eof).max(physical_len), 8);
        if physical_len < target_eof {
            self.file.seek(SeekFrom::Start(physical_len))?;
            let _ = pad_sink_to(&mut self.file, physical_len, target_eof)?;
        }
        self.eof = target_eof;
        self.sb.eof_address = self.eof;
        let sb_bytes = encode_superblock_with_version(
            self.sb.version,
            self.sb.consistency_flags,
            self.sb.extension_addr,
            self.sb.root_address,
            self.sb.eof_address,
        );
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&sb_bytes)?;
        Ok(())
    }
}

fn normalize_path(path: &str) -> String {
    path.trim_matches('/').to_string()
}

fn read_exact_at<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>> {
    let len_u64 =
        u64::try_from(len).map_err(|_| Error::InvalidDefinition("read length overflow".into()))?;
    let end = checked_add_u64(offset, len_u64, "file read end")?;
    if end > file_len {
        return Err(Error::InvalidDefinition(format!(
            "read range {offset:#x}..{end:#x} exceeds file size {file_len:#x}"
        )));
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_superblock<F: Read + Seek>(file: &mut F, file_len: u64) -> Result<ParsedSuperblock> {
    if file_len < u64::try_from(SUPERBLOCK_V2_SIZE).unwrap_or(48) {
        return Err(Error::InvalidDefinition(
            "file is shorter than HDF5 superblock v2/v3".into(),
        ));
    }
    let sb = read_exact_at(file, file_len, 0, SUPERBLOCK_V2_SIZE)?;
    if sb[..8] != crate::HDF5_MAGIC {
        return Err(Error::InvalidDefinition(
            "missing HDF5 file signature".into(),
        ));
    }
    let version = sb[8];
    if version != 2 && version != 3 {
        return Err(Error::UnsupportedFeature(format!(
            "incremental append requires HDF5 superblock v2 or v3, got v{version}"
        )));
    }
    if sb[9] != 8 || sb[10] != 8 {
        return Err(Error::UnsupportedFeature(
            "incremental append requires 8-byte HDF5 offsets and lengths".into(),
        ));
    }
    let consistency_flags = sb[11];
    let base_addr = u64::from_le_bytes([
        sb[12], sb[13], sb[14], sb[15], sb[16], sb[17], sb[18], sb[19],
    ]);
    if base_addr != 0 {
        return Err(Error::UnsupportedFeature(
            "incremental append requires base address 0".into(),
        ));
    }
    let extension_addr = u64::from_le_bytes([
        sb[20], sb[21], sb[22], sb[23], sb[24], sb[25], sb[26], sb[27],
    ]);
    let eof_address = u64::from_le_bytes([
        sb[28], sb[29], sb[30], sb[31], sb[32], sb[33], sb[34], sb[35],
    ]);
    let root_address = u64::from_le_bytes([
        sb[36], sb[37], sb[38], sb[39], sb[40], sb[41], sb[42], sb[43],
    ]);
    let expected_sum = u32::from_le_bytes([sb[44], sb[45], sb[46], sb[47]]);
    let actual_sum = jenkins_lookup3(&sb[..44]);
    if actual_sum != expected_sum {
        return Err(Error::InvalidDefinition(
            "HDF5 superblock checksum mismatch".into(),
        ));
    }
    Ok(ParsedSuperblock {
        version,
        consistency_flags,
        extension_addr,
        eof_address,
        root_address,
    })
}

fn parse_object_header<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    address: u64,
    visited: &mut BTreeSet<u64>,
) -> Result<ParsedHeader> {
    if !visited.insert(address) {
        return Err(Error::InvalidDefinition(
            "cycle detected in HDF5 object headers".into(),
        ));
    }
    let prefix = read_exact_at(file, file_len, address, 6)?;
    if &prefix[..4] != b"OHDR" || prefix[4] != 2 {
        return Err(Error::UnsupportedFeature(format!(
            "incremental append requires HDF5 v2 object headers (at {address:#x})"
        )));
    }
    let flags = prefix[5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let mut cursor = 6u64;
    if (flags & 0x20) != 0 {
        cursor = checked_add_u64(cursor, 16, "OHDR timestamps")?;
    }
    if (flags & 0x10) != 0 {
        cursor = checked_add_u64(cursor, 4, "OHDR phase change")?;
    }
    let size_bytes = read_exact_at(
        file,
        file_len,
        checked_add_u64(address, cursor, "OHDR size")?,
        size_width,
    )?;
    let chunk0_size = read_uvar_le(&size_bytes)?;
    cursor = checked_add_u64(
        cursor,
        u64::try_from(size_width).unwrap_or(0),
        "OHDR chunk0",
    )?;
    let chunk0_offset = checked_add_u64(address, cursor, "OHDR chunk0 offset")?;
    let chunk0_len = checked_usize(chunk0_size, "OHDR chunk0 size")?;
    let chunk0 = read_exact_at(file, file_len, chunk0_offset, chunk0_len)?;

    let body_len = checked_usize(
        checked_add_u64(cursor, chunk0_size, "OHDR body")?,
        "OHDR body",
    )?;
    let sum_bytes = read_exact_at(
        file,
        file_len,
        checked_add_u64(
            address,
            u64::try_from(body_len).unwrap_or(0),
            "OHDR checksum",
        )?,
        4,
    )?;
    let expected_sum = u32::from_le_bytes([sum_bytes[0], sum_bytes[1], sum_bytes[2], sum_bytes[3]]);
    let full_body = read_exact_at(file, file_len, address, body_len)?;
    if jenkins_lookup3(&full_body) != expected_sum {
        return Err(Error::InvalidDefinition(format!(
            "OHDR checksum mismatch at {address:#x}"
        )));
    }

    let track_order = (flags & 0x04) != 0;
    let mut chunks = vec![ParsedHeaderChunk {
        address,
        header_body_len: body_len,
        body_start: chunk0_offset,
        body_len: chunk0_len,
        is_ochk: false,
        parent_cont_payload_offset: None,
    }];
    let mut messages = Vec::new();
    let mut continuations = Vec::new();
    parse_header_messages(
        &chunk0,
        chunk0_offset,
        0,
        track_order,
        &mut messages,
        &mut continuations,
    )?;

    let mut chunk_visited = BTreeSet::new();
    chunk_visited.insert(address);
    let mut chunk_count = 0usize;
    while let Some((cont_addr, cont_size, parent_cont_payload_offset)) = continuations.pop() {
        chunk_count += 1;
        if chunk_count > MAX_HEADER_CHUNKS {
            return Err(Error::InvalidDefinition(
                "object header continuation count exceeded safety bound".into(),
            ));
        }
        if !chunk_visited.insert(cont_addr) {
            return Err(Error::InvalidDefinition(
                "cycle detected in object header continuations".into(),
            ));
        }
        let cont_len = checked_usize(cont_size, "OCHK length")?;
        if cont_len < 8 {
            return Err(Error::InvalidDefinition("OCHK block too short".into()));
        }
        let cont = read_exact_at(file, file_len, cont_addr, cont_len)?;
        if &cont[..4] != b"OCHK" {
            return Err(Error::InvalidDefinition("invalid OCHK signature".into()));
        }
        let chk_pos = cont_len - 4;
        let exp = u32::from_le_bytes([
            cont[chk_pos],
            cont[chk_pos + 1],
            cont[chk_pos + 2],
            cont[chk_pos + 3],
        ]);
        if jenkins_lookup3(&cont[..chk_pos]) != exp {
            return Err(Error::InvalidDefinition("OCHK checksum mismatch".into()));
        }
        let body_start = checked_add_u64(cont_addr, 4, "OCHK messages")?;
        let chunk_idx = chunks.len();
        chunks.push(ParsedHeaderChunk {
            address: cont_addr,
            header_body_len: chk_pos,
            body_start,
            body_len: chk_pos - 4,
            is_ochk: true,
            parent_cont_payload_offset: Some(parent_cont_payload_offset),
        });
        parse_header_messages(
            &cont[4..chk_pos],
            body_start,
            chunk_idx,
            track_order,
            &mut messages,
            &mut continuations,
        )?;
    }

    Ok(ParsedHeader {
        address,
        track_order,
        chunks,
        messages,
    })
}

#[derive(Debug)]
struct RawHeaderMessage {
    type_id: u8,
    flags: u8,
    creation_order: Option<u16>,
    payload: Vec<u8>,
}

fn push_raw_header_message(
    dst: &mut Vec<u8>,
    msg: &RawHeaderMessage,
    track_order: bool,
) -> Result<()> {
    let size = u16::try_from(msg.payload.len()).map_err(|_| {
        Error::UnsupportedFeature("header message payload exceeds u16 capacity".into())
    })?;
    dst.push(msg.type_id);
    dst.extend_from_slice(&size.to_le_bytes());
    dst.push(msg.flags);
    if track_order {
        let co = msg.creation_order.unwrap_or(0);
        dst.extend_from_slice(&co.to_le_bytes());
    }
    dst.extend_from_slice(&msg.payload);
    Ok(())
}

fn encode_ochk_block(messages: &[RawHeaderMessage], track_order: bool) -> Result<Vec<u8>> {
    let mut bytes = Vec::from(&b"OCHK"[..]);
    for msg in messages {
        push_raw_header_message(&mut bytes, msg, track_order)?;
    }
    let checksum = jenkins_lookup3(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok(bytes)
}

fn find_header_chunk_index(header: &ParsedHeader, offset: u64) -> Result<usize> {
    header
        .chunks
        .iter()
        .position(|c| {
            let end = c
                .address
                .saturating_add(u64::try_from(c.header_body_len).unwrap_or(u64::MAX));
            offset >= c.address && offset < end
        })
        .ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "offset {offset:#x} does not fall inside any chunk of object header {:#x}",
                header.address
            ))
        })
}

fn validate_reference_list_layout(datatype: &Datatype, raw_data: &[u8]) -> Result<()> {
    let Datatype::Compound { size, fields } = datatype else {
        return Err(Error::UnsupportedFeature(
            "REFERENCE_LIST attribute must use compound datatype".into(),
        ));
    };
    if *size != 16 {
        return Err(Error::UnsupportedFeature(format!(
            "REFERENCE_LIST compound entry size {size} is not supported (expected 16)"
        )));
    }
    let has_ref_field = fields.iter().any(|f| {
        f.byte_offset == 0
            && matches!(
                f.datatype,
                Datatype::Reference {
                    ref_type: ReferenceType::Object,
                    size: 8,
                }
            )
    });
    let has_dim_field = fields.iter().any(|f| {
        f.byte_offset == 8
            && matches!(
                f.datatype,
                Datatype::FixedPoint {
                    size: 4,
                    signed: false,
                    byte_order: ByteOrder::LittleEndian,
                }
            )
    });
    if !has_ref_field || !has_dim_field {
        return Err(Error::UnsupportedFeature(
            "REFERENCE_LIST compound layout does not match { object_ref(8) @ 0, u32 le @ 8 }"
                .into(),
        ));
    }
    if raw_data.len() % 16 != 0 {
        return Err(Error::InvalidDefinition(format!(
            "REFERENCE_LIST raw byte length {} is not a multiple of 16",
            raw_data.len()
        )));
    }
    Ok(())
}

fn parse_header_messages(
    block: &[u8],
    base_offset: u64,
    chunk_index: usize,
    track_order: bool,
    messages: &mut Vec<ParsedMessage>,
    continuations: &mut Vec<(u64, u64, u64)>,
) -> Result<()> {
    let hdr_len = if track_order { 6usize } else { 4usize };
    let mut pos = 0usize;
    while pos + hdr_len <= block.len() {
        let type_id = block[pos];
        let size = usize::from(u16::from_le_bytes([block[pos + 1], block[pos + 2]]));
        let flags = block[pos + 3];
        let creation_order = if track_order {
            Some(u16::from_le_bytes([block[pos + 4], block[pos + 5]]))
        } else {
            None
        };
        let payload_start = pos + hdr_len;
        let payload_end = payload_start
            .checked_add(size)
            .ok_or_else(|| Error::InvalidDefinition("header message overflow".into()))?;
        if payload_end > block.len() {
            return Err(Error::InvalidDefinition(
                "header message exceeds chunk boundary".into(),
            ));
        }
        let payload = &block[payload_start..payload_end];
        let payload_offset = checked_add_u64(
            base_offset,
            u64::try_from(payload_start).unwrap_or(0),
            "message offset",
        )?;
        if type_id == MSG_CONTINUATION {
            if payload.len() < 16 {
                return Err(Error::InvalidDefinition(
                    "truncated continuation message".into(),
                ));
            }
            let addr = u64::from_le_bytes([
                payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
                payload[7],
            ]);
            let len = u64::from_le_bytes([
                payload[8],
                payload[9],
                payload[10],
                payload[11],
                payload[12],
                payload[13],
                payload[14],
                payload[15],
            ]);
            continuations.push((addr, len, payload_offset));
        } else if type_id != 0 {
            let msg_offset = checked_add_u64(
                base_offset,
                u64::try_from(pos).unwrap_or(0),
                "message header offset",
            )?;
            messages.push(ParsedMessage {
                type_id,
                flags,
                creation_order,
                payload: payload.to_vec(),
                chunk_index,
                msg_offset,
                msg_total_len: hdr_len + size,
                payload_offset,
            });
        }
        pos = payload_end;
    }
    Ok(())
}

fn walk_group<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    path: &str,
    address: u64,
    active_stack: &mut BTreeSet<u64>,
    groups: &mut BTreeMap<String, ParsedGroup>,
    datasets: &mut BTreeMap<String, DatasetEntry>,
) -> Result<()> {
    if !active_stack.insert(address) {
        return Err(Error::InvalidDefinition(
            "cycle detected in HDF5 object graph".into(),
        ));
    }
    let res = (|| -> Result<()> {
        let mut header_visited = BTreeSet::new();
        let header = parse_object_header(file, file_len, address, &mut header_visited)?;
        for msg in &header.messages {
            if msg.type_id == MSG_LINK_INFO {
                if (msg.flags & MSG_FLAG_SHARED) != 0 {
                    return Err(Error::UnsupportedFeature(
                        "shared link-info messages are not supported by incremental append".into(),
                    ));
                }
                if msg.payload.len() >= 18 {
                    let flags = msg.payload[1];
                    let off = if (flags & 0x01) != 0 { 10usize } else { 2usize };
                    if off + 8 <= msg.payload.len() {
                        let fheap = u64::from_le_bytes([
                            msg.payload[off],
                            msg.payload[off + 1],
                            msg.payload[off + 2],
                            msg.payload[off + 3],
                            msg.payload[off + 4],
                            msg.payload[off + 5],
                            msg.payload[off + 6],
                            msg.payload[off + 7],
                        ]);
                        if fheap != UNDEFINED_ADDRESS {
                            return Err(Error::UnsupportedFeature(
                                "incremental append requires compact group link storage".into(),
                            ));
                        }
                    }
                }
            }
        }
        let links = extract_links(&header)?;
        groups.insert(
            path.to_string(),
            ParsedGroup {
                address,
                links: links.clone(),
                header,
            },
        );
        for link in links {
            let child_path = if path.is_empty() {
                link.name
            } else {
                format!("{path}/{}", link.name)
            };
            walk_object(
                file,
                file_len,
                &child_path,
                link.target_address,
                active_stack,
                groups,
                datasets,
            )?;
        }
        Ok(())
    })();
    active_stack.remove(&address);
    res
}

fn walk_object<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    path: &str,
    address: u64,
    active_stack: &mut BTreeSet<u64>,
    groups: &mut BTreeMap<String, ParsedGroup>,
    datasets: &mut BTreeMap<String, DatasetEntry>,
) -> Result<()> {
    if active_stack.contains(&address) {
        return Err(Error::InvalidDefinition(
            "cycle detected in HDF5 object graph".into(),
        ));
    }
    let mut peek_visited = BTreeSet::new();
    let header = parse_object_header(file, file_len, address, &mut peek_visited)?;
    let has_dataspace = header.messages.iter().any(|m| m.type_id == MSG_DATASPACE);
    let has_datatype = header.messages.iter().any(|m| m.type_id == MSG_DATATYPE);
    if has_dataspace && has_datatype {
        let entry = build_dataset_entry(file, file_len, path, header)?;
        datasets.insert(path.to_string(), entry);
        Ok(())
    } else if has_datatype {
        // Committed (named) datatype object; do not recurse as a group.
        Ok(())
    } else {
        walk_group(
            file,
            file_len,
            path,
            address,
            active_stack,
            groups,
            datasets,
        )
    }
}

fn extract_links(header: &ParsedHeader) -> Result<Vec<ParsedLink>> {
    let mut links = Vec::new();
    for msg in &header.messages {
        if msg.type_id != MSG_LINK {
            continue;
        }
        if (msg.flags & MSG_FLAG_SHARED) != 0 {
            return Err(Error::UnsupportedFeature(
                "shared link messages are not supported by incremental append".into(),
            ));
        }
        let p = &msg.payload;
        if p.len() < 2 || p[0] != 1 {
            return Err(Error::UnsupportedFeature(
                "unsupported HDF5 link message version".into(),
            ));
        }
        let flags = p[1];
        let mut pos = 2usize;
        let link_type = if (flags & 0x08) != 0 {
            if pos >= p.len() {
                return Err(Error::InvalidDefinition("truncated link type".into()));
            }
            let t = p[pos];
            pos += 1;
            t
        } else {
            0
        };
        if link_type != 0 {
            continue;
        }
        if (flags & 0x04) != 0 {
            pos = pos.saturating_add(8);
        }
        if (flags & 0x10) != 0 {
            pos = pos.saturating_add(1);
        }
        let len_width = 1usize << usize::from(flags & 0x03);
        if pos + len_width > p.len() {
            return Err(Error::InvalidDefinition(
                "truncated link name length".into(),
            ));
        }
        let name_len = checked_usize(read_uvar_le(&p[pos..pos + len_width])?, "link name length")?;
        pos += len_width;
        if pos + name_len + 8 > p.len() {
            return Err(Error::InvalidDefinition("truncated link entry".into()));
        }
        let name = std::str::from_utf8(&p[pos..pos + name_len])
            .map_err(|_| Error::InvalidDefinition("link name is not valid UTF-8".into()))?
            .to_string();
        pos += name_len;
        let target_address = u64::from_le_bytes([
            p[pos],
            p[pos + 1],
            p[pos + 2],
            p[pos + 3],
            p[pos + 4],
            p[pos + 5],
            p[pos + 6],
            p[pos + 7],
        ]);
        let target_address_offset = checked_add_u64(
            msg.payload_offset,
            u64::try_from(pos).unwrap_or(0),
            "link target offset",
        )?;
        links.push(ParsedLink {
            name,
            target_address,
            target_address_offset,
        });
    }
    Ok(links)
}

fn resolve_shared_datatype_payload<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    payload: &[u8],
) -> Result<Vec<u8>> {
    if payload.len() < 10 {
        return Err(Error::InvalidDefinition(
            "truncated shared datatype message".into(),
        ));
    }
    let version = payload[0];
    let shared_type = payload[1];
    let addr = match (version, shared_type) {
        (1, _) => {
            if payload.len() < 16 {
                return Err(Error::InvalidDefinition(
                    "truncated v1 shared datatype message".into(),
                ));
            }
            u64::from_le_bytes([
                payload[8],
                payload[9],
                payload[10],
                payload[11],
                payload[12],
                payload[13],
                payload[14],
                payload[15],
            ])
        }
        (2, 0 | 2) | (3, 2) => u64::from_le_bytes([
            payload[2], payload[3], payload[4], payload[5], payload[6], payload[7], payload[8],
            payload[9],
        ]),
        _ => {
            return Err(Error::UnsupportedFeature(format!(
                "shared datatype message v{version} type {shared_type} is not supported by incremental append"
            )));
        }
    };
    let mut visited = BTreeSet::new();
    let target_hdr = parse_object_header(file, file_len, addr, &mut visited)?;
    let dt_msg = target_hdr
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATATYPE)
        .ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "committed datatype header at {addr:#x} missing datatype message"
            ))
        })?;
    if (dt_msg.flags & MSG_FLAG_SHARED) != 0 {
        return Err(Error::UnsupportedFeature(
            "nested shared datatype references are not supported by incremental append".into(),
        ));
    }
    Ok(dt_msg.payload.clone())
}

fn build_dataset_entry<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    path: &str,
    header: ParsedHeader,
) -> Result<DatasetEntry> {
    let ds_msg = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATASPACE)
        .ok_or_else(|| Error::InvalidDefinition("dataset missing dataspace message".into()))?;
    if (ds_msg.flags & MSG_FLAG_SHARED) != 0 {
        return Err(Error::UnsupportedFeature(
            "shared dataspace messages are not supported by incremental append".into(),
        ));
    }
    let (shape, max_shape, shape_rel_off) = parse_dataspace_v2(&ds_msg.payload)?;
    let dataspace_shape_offset = checked_add_u64(
        ds_msg.payload_offset,
        u64::try_from(shape_rel_off).unwrap_or(0),
        "dataspace shape offset",
    )?;

    let dt_msg = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATATYPE)
        .ok_or_else(|| Error::InvalidDefinition("dataset missing datatype message".into()))?;
    let dt_payload = if (dt_msg.flags & MSG_FLAG_SHARED) != 0 {
        resolve_shared_datatype_payload(file, file_len, &dt_msg.payload)?
    } else {
        dt_msg.payload.clone()
    };
    let (datatype, _) = parse_datatype_message(&dt_payload, 0)?;
    let element_size = datatype_element_size(&datatype)?;

    let (fill_value, fill_time) = match header.messages.iter().find(|m| m.type_id == MSG_FILL_VALUE)
    {
        Some(fv_msg) => {
            if (fv_msg.flags & MSG_FLAG_SHARED) != 0 {
                return Err(Error::UnsupportedFeature(
                    "shared fill-value messages are not supported by incremental append".into(),
                ));
            }
            parse_fill_value_message(&fv_msg.payload)?
        }
        None => (None, FillTime::IfSet),
    };
    let filters = match header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_FILTER_PIPELINE)
    {
        Some(fp_msg) => {
            if (fp_msg.flags & MSG_FLAG_SHARED) != 0 {
                return Err(Error::UnsupportedFeature(
                    "shared filter-pipeline messages are not supported by incremental append"
                        .into(),
                ));
            }
            parse_filter_pipeline_message(&fp_msg.payload)?
        }
        None => Vec::new(),
    };
    let layout_msg = header
        .messages
        .iter()
        .find(|m| m.type_id == MSG_DATA_LAYOUT)
        .ok_or_else(|| Error::InvalidDefinition("dataset missing layout message".into()))?;
    if (layout_msg.flags & MSG_FLAG_SHARED) != 0 {
        return Err(Error::UnsupportedFeature(
            "shared data-layout messages are not supported by incremental append".into(),
        ));
    }
    let layout = parse_layout_v3(layout_msg, dataspace_shape_offset)?;

    let mut attributes = Vec::new();
    for msg in &header.messages {
        if msg.type_id == MSG_ATTRIBUTE {
            if (msg.flags & MSG_FLAG_SHARED) != 0 {
                return Err(Error::UnsupportedFeature(
                    "shared attribute messages (SOHM) are not supported by incremental append"
                        .into(),
                ));
            }
            attributes.push(parse_attribute_message(&msg.payload)?);
        }
    }

    Ok(DatasetEntry {
        info: ExistingDatasetInfo {
            path: path.to_string(),
            address: header.address,
            datatype,
            element_size,
            shape,
            max_shape,
            chunk_shape: layout.chunk_shape.clone(),
            filters,
            fill_value,
            fill_time,
            attributes,
        },
        layout,
        header,
    })
}

fn parse_dataspace_v2(payload: &[u8]) -> Result<(Vec<u64>, Option<Vec<u64>>, usize)> {
    if payload.len() < 4 || payload[0] != 2 {
        return Err(Error::UnsupportedFeature(
            "incremental append requires v2 dataspace messages".into(),
        ));
    }
    let rank = usize::from(payload[1]);
    let has_max = (payload[2] & 0x01) != 0;
    let mut pos = 4usize;
    let shape_off = pos;
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        if pos + 8 > payload.len() {
            return Err(Error::InvalidDefinition(
                "truncated dataspace dimension".into(),
            ));
        }
        shape.push(u64::from_le_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
            payload[pos + 4],
            payload[pos + 5],
            payload[pos + 6],
            payload[pos + 7],
        ]));
        pos += 8;
    }
    let max_shape = if has_max {
        let mut ms = Vec::with_capacity(rank);
        for _ in 0..rank {
            if pos + 8 > payload.len() {
                return Err(Error::InvalidDefinition(
                    "truncated dataspace max dimension".into(),
                ));
            }
            ms.push(u64::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
                payload[pos + 4],
                payload[pos + 5],
                payload[pos + 6],
                payload[pos + 7],
            ]));
            pos += 8;
        }
        Some(ms)
    } else {
        None
    };
    Ok((shape, max_shape, shape_off))
}

fn parse_fill_value_message(payload: &[u8]) -> Result<(Option<Vec<u8>>, FillTime)> {
    if payload.len() < 2 {
        return Ok((None, FillTime::IfSet));
    }
    let version = payload[0];
    if version == 3 {
        let flags = payload[1];
        let fill_time = match (flags >> 2) & 0x03 {
            0 => FillTime::Always,
            1 => FillTime::Never,
            2 => FillTime::IfSet,
            _ => FillTime::IfSet,
        };
        if (flags & 0x10) != 0 || (flags & 0x20) == 0 {
            return Ok((None, fill_time));
        }
        if payload.len() < 6 {
            return Err(Error::InvalidDefinition("truncated fill value size".into()));
        }
        let size = checked_usize(
            u64::from(u32::from_le_bytes([
                payload[2], payload[3], payload[4], payload[5],
            ])),
            "fill value size",
        )?;
        if 6 + size > payload.len() {
            return Err(Error::InvalidDefinition(
                "truncated fill value bytes".into(),
            ));
        }
        Ok((Some(payload[6..6 + size].to_vec()), fill_time))
    } else if version == 2 && payload.len() >= 4 {
        let fill_time = match payload[2] {
            0 => FillTime::Always,
            1 => FillTime::Never,
            2 => FillTime::IfSet,
            _ => FillTime::IfSet,
        };
        if payload[3] == 0 {
            return Ok((None, fill_time));
        }
        if payload.len() < 8 {
            return Err(Error::InvalidDefinition("truncated v2 fill value".into()));
        }
        let size = checked_usize(
            u64::from(u32::from_le_bytes([
                payload[4], payload[5], payload[6], payload[7],
            ])),
            "fill value size",
        )?;
        if 8 + size > payload.len() {
            return Err(Error::InvalidDefinition(
                "truncated v2 fill value bytes".into(),
            ));
        }
        Ok((Some(payload[8..8 + size].to_vec()), fill_time))
    } else {
        Ok((None, FillTime::IfSet))
    }
}

fn parse_filter_pipeline_message(payload: &[u8]) -> Result<Vec<FilterDescription>> {
    if payload.len() < 2 || payload[0] != 2 {
        return Err(Error::UnsupportedFeature(
            "incremental append requires v2 filter pipeline messages".into(),
        ));
    }
    let n = usize::from(payload[1]);
    let mut pos = 2usize;
    let mut filters = Vec::with_capacity(n);
    for _ in 0..n {
        if pos + 6 > payload.len() {
            return Err(Error::InvalidDefinition("truncated filter entry".into()));
        }
        let id = u16::from_le_bytes([payload[pos], payload[pos + 1]]);
        pos += 2;
        let name_len = if id >= 256 {
            let nl = usize::from(u16::from_le_bytes([payload[pos], payload[pos + 1]]));
            pos += 2;
            nl
        } else {
            0
        };
        if pos + 4 > payload.len() {
            return Err(Error::InvalidDefinition("truncated filter header".into()));
        }
        pos += 2; // flags
        let client_count = usize::from(u16::from_le_bytes([payload[pos], payload[pos + 1]]));
        pos += 2;
        let name = if name_len > 0 {
            if pos + name_len > payload.len() {
                return Err(Error::InvalidDefinition("truncated filter name".into()));
            }
            let s = std::str::from_utf8(&payload[pos..pos + name_len])
                .map_err(|_| Error::InvalidDefinition("invalid filter name UTF-8".into()))?
                .trim_end_matches('\0')
                .to_string();
            pos += name_len;
            Some(s)
        } else {
            None
        };
        let mut client_data = Vec::with_capacity(client_count);
        for _ in 0..client_count {
            if pos + 4 > payload.len() {
                return Err(Error::InvalidDefinition(
                    "truncated filter client data".into(),
                ));
            }
            client_data.push(u32::from_le_bytes([
                payload[pos],
                payload[pos + 1],
                payload[pos + 2],
                payload[pos + 3],
            ]));
            pos += 4;
        }
        filters.push(FilterDescription {
            id,
            name,
            client_data,
        });
    }
    Ok(filters)
}

fn parse_layout_v3(
    msg: &ParsedMessage,
    dataspace_shape_offset: u64,
) -> Result<ParsedDatasetLayout> {
    let p = &msg.payload;
    if p.len() < 2 || p[0] != 3 {
        return Err(Error::UnsupportedFeature(
            "incremental append requires v3 data layout messages".into(),
        ));
    }
    match p[1] {
        0 => {
            if p.len() < 4 {
                return Err(Error::InvalidDefinition(
                    "truncated compact layout message".into(),
                ));
            }
            let size = usize::from(u16::from_le_bytes([p[2], p[3]]));
            if 4 + size > p.len() {
                return Err(Error::InvalidDefinition(
                    "compact layout data exceeds message bounds".into(),
                ));
            }
            Ok(ParsedDatasetLayout {
                chunk_shape: None,
                btree_address: UNDEFINED_ADDRESS,
                btree_address_offset: None,
                contiguous_address: UNDEFINED_ADDRESS,
                is_compact: true,
                dataspace_shape_offset,
            })
        }
        1 => {
            if p.len() < 18 {
                return Err(Error::InvalidDefinition(
                    "truncated contiguous layout".into(),
                ));
            }
            let addr = u64::from_le_bytes([p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]]);
            let _size =
                u64::from_le_bytes([p[10], p[11], p[12], p[13], p[14], p[15], p[16], p[17]]);
            Ok(ParsedDatasetLayout {
                chunk_shape: None,
                btree_address: UNDEFINED_ADDRESS,
                btree_address_offset: None,
                contiguous_address: addr,
                is_compact: false,
                dataspace_shape_offset,
            })
        }
        2 => {
            if p.len() < 11 {
                return Err(Error::InvalidDefinition("truncated chunked layout".into()));
            }
            let ndims = usize::from(p[2]);
            if ndims == 0 {
                return Err(Error::InvalidDefinition(
                    "invalid zero-dim chunk layout".into(),
                ));
            }
            let btree_address =
                u64::from_le_bytes([p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10]]);
            let btree_address_offset = checked_add_u64(msg.payload_offset, 3, "btree offset")?;
            let rank = ndims - 1;
            let mut pos = 11usize;
            let mut chunk_shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                if pos + 4 > p.len() {
                    return Err(Error::InvalidDefinition("truncated chunk dim".into()));
                }
                let dim = u64::from(u32::from_le_bytes([
                    p[pos],
                    p[pos + 1],
                    p[pos + 2],
                    p[pos + 3],
                ]));
                if dim == 0 {
                    return Err(Error::InvalidDefinition(
                        "chunk layout dimension must be non-zero".into(),
                    ));
                }
                chunk_shape.push(dim);
                pos += 4;
            }
            Ok(ParsedDatasetLayout {
                chunk_shape: Some(chunk_shape),
                btree_address,
                btree_address_offset: Some(btree_address_offset),
                contiguous_address: UNDEFINED_ADDRESS,
                is_compact: false,
                dataspace_shape_offset,
            })
        }
        other => Err(Error::UnsupportedFeature(format!(
            "incremental append does not support HDF5 layout class {other}"
        ))),
    }
}

fn parse_attribute_message(payload: &[u8]) -> Result<ExistingAttribute> {
    if payload.len() < 9 || payload[0] != 3 {
        return Err(Error::UnsupportedFeature(
            "unsupported attribute message version".into(),
        ));
    }
    if (payload[1] & 0x03) != 0 {
        return Err(Error::UnsupportedFeature(
            "attribute messages with shared datatype or dataspace are not supported".into(),
        ));
    }
    let name_size = usize::from(u16::from_le_bytes([payload[2], payload[3]]));
    let dt_size = usize::from(u16::from_le_bytes([payload[4], payload[5]]));
    let ds_size = usize::from(u16::from_le_bytes([payload[6], payload[7]]));
    let mut pos = 9usize;
    if pos + name_size + dt_size + ds_size > payload.len() {
        return Err(Error::InvalidDefinition(
            "truncated attribute message".into(),
        ));
    }
    let name = std::str::from_utf8(&payload[pos..pos + name_size])
        .map_err(|_| Error::InvalidDefinition("invalid attribute name UTF-8".into()))?
        .trim_end_matches('\0')
        .to_string();
    pos += name_size;
    let (datatype, _) = parse_datatype_message(&payload[pos..pos + dt_size], 0)?;
    pos += dt_size;
    let ds_bytes = &payload[pos..pos + ds_size];
    let shape = if ds_bytes.len() >= 4 && ds_bytes[0] == 2 {
        match ds_bytes[3] {
            0 | 2 => Vec::new(),
            _ => parse_dataspace_v2(ds_bytes)?.0,
        }
    } else {
        Vec::new()
    };
    pos += ds_size;
    Ok(ExistingAttribute {
        name,
        datatype,
        shape,
        raw_data: payload[pos..].to_vec(),
    })
}

fn parse_datatype_message(data: &[u8], depth: usize) -> Result<(Datatype, usize)> {
    if depth > MAX_DATATYPE_DEPTH {
        return Err(Error::InvalidDefinition("datatype nesting too deep".into()));
    }
    if data.len() < 8 {
        return Err(Error::InvalidDefinition(
            "truncated datatype message".into(),
        ));
    }
    let word = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let class = u8::try_from(word & 0x0f)
        .map_err(|_| Error::InvalidDefinition("datatype class overflow".into()))?;
    let version = u8::try_from((word >> 4) & 0x0f)
        .map_err(|_| Error::InvalidDefinition("datatype version overflow".into()))?;
    let flags = word >> 8;
    let size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let order = if (flags & 0x01) == 0 {
        ByteOrder::LittleEndian
    } else {
        ByteOrder::BigEndian
    };

    match class {
        0 => Ok((
            Datatype::FixedPoint {
                size: u8::try_from(size)
                    .map_err(|_| Error::InvalidDefinition("fixed-point size overflow".into()))?,
                signed: (flags & 0x08) != 0,
                byte_order: order,
            },
            12.min(data.len()),
        )),
        1 => Ok((
            Datatype::FloatingPoint {
                size: u8::try_from(size)
                    .map_err(|_| Error::InvalidDefinition("floating-point size overflow".into()))?,
                byte_order: order,
            },
            20.min(data.len()),
        )),
        3 => {
            let padding = match flags & 0x0f {
                0 => StringPadding::NullTerminate,
                1 => StringPadding::NullPad,
                _ => StringPadding::SpacePad,
            };
            let encoding = if ((flags >> 4) & 0x0f) == 0 {
                StringEncoding::Ascii
            } else {
                StringEncoding::Utf8
            };
            Ok((
                Datatype::String {
                    size: StringSize::Fixed(size),
                    encoding,
                    padding,
                },
                8,
            ))
        }
        4 => Ok((
            Datatype::Bitfield {
                size: u8::try_from(size)
                    .map_err(|_| Error::InvalidDefinition("bitfield size overflow".into()))?,
                byte_order: order,
            },
            12.min(data.len()),
        )),
        5 => {
            let tag_len = usize::try_from(flags & 0xff).unwrap_or(0);
            let tag = if tag_len > 0 && 8 + tag_len <= data.len() {
                std::str::from_utf8(&data[8..8 + tag_len])
                    .unwrap_or("")
                    .trim_end_matches('\0')
                    .to_string()
            } else {
                String::new()
            };
            let consumed =
                8 + usize::try_from(align_u64(u64::try_from(tag_len).unwrap_or(0), 8)).unwrap_or(0);
            Ok((Datatype::Opaque { size, tag }, consumed.min(data.len())))
        }
        6 => {
            let n_fields = usize::try_from(flags & 0xffff).unwrap_or(0);
            let mut pos = 8usize;
            let mut fields = Vec::with_capacity(n_fields);
            for _ in 0..n_fields {
                if pos >= data.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated compound member definition".into(),
                    ));
                }
                let Some(rel_nul) = data[pos..].iter().position(|&b| b == 0) else {
                    return Err(Error::InvalidDefinition(
                        "unterminated compound member name".into(),
                    ));
                };
                let name = std::str::from_utf8(&data[pos..pos + rel_nul])
                    .map_err(|_| Error::InvalidDefinition("invalid compound field UTF-8".into()))?
                    .to_string();
                let name_total = rel_nul + 1;
                pos += if version == 3 {
                    name_total
                } else {
                    usize::try_from(align_u64(u64::try_from(name_total).unwrap_or(0), 8))
                        .unwrap_or(name_total)
                };
                let off_width = if version == 3 {
                    compound_member_offset_size(size)
                } else {
                    4
                };
                if pos + off_width > data.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated compound member offset".into(),
                    ));
                }
                let byte_offset = u32::try_from(read_uvar_le(&data[pos..pos + off_width])?)
                    .map_err(|_| {
                        Error::InvalidDefinition("compound member offset overflow".into())
                    })?;
                pos += off_width;
                if version == 1 {
                    // v1 compound member carries rank(1) + reserved(3) + perm(4) + dims(16).
                    if pos + 24 > data.len() {
                        return Err(Error::InvalidDefinition(
                            "truncated v1 compound member layout".into(),
                        ));
                    }
                    pos += 24;
                } else if version != 2 && version != 3 {
                    return Err(Error::UnsupportedFeature(format!(
                        "unsupported compound datatype version {version}"
                    )));
                }
                let (field_dt, consumed) = parse_datatype_message(&data[pos..], depth + 1)?;
                pos += consumed;
                fields.push(CompoundField {
                    name,
                    byte_offset,
                    datatype: field_dt,
                });
            }
            Ok((Datatype::Compound { size, fields }, pos))
        }
        7 => Ok((
            Datatype::Reference {
                ref_type: if (flags & 0x0f) == 1 {
                    ReferenceType::DatasetRegion
                } else {
                    ReferenceType::Object
                },
                size: u8::try_from(size).unwrap_or(8),
            },
            8,
        )),
        8 => {
            let n_members = usize::try_from(flags & 0xffff).unwrap_or(0);
            let (base, consumed) = parse_datatype_message(&data[8..], depth + 1)?;
            let mut pos = 8 + consumed;
            let mut names = Vec::with_capacity(n_members);
            for _ in 0..n_members {
                if pos >= data.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated enum member name".into(),
                    ));
                }
                let Some(rel_nul) = data[pos..].iter().position(|&b| b == 0) else {
                    return Err(Error::InvalidDefinition(
                        "unterminated enum member name".into(),
                    ));
                };
                let name = std::str::from_utf8(&data[pos..pos + rel_nul])
                    .map_err(|_| Error::InvalidDefinition("invalid enum member UTF-8".into()))?
                    .to_string();
                let name_total = rel_nul + 1;
                pos += if version == 3 {
                    name_total
                } else {
                    usize::try_from(align_u64(u64::try_from(name_total).unwrap_or(0), 8))
                        .unwrap_or(name_total)
                };
                names.push(name);
            }
            let val_size = checked_usize(u64::from(size), "enum value size")?;
            let mut members = Vec::with_capacity(n_members);
            for name in names {
                if pos + val_size > data.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated enum member value".into(),
                    ));
                }
                members.push(EnumMember {
                    name,
                    value: data[pos..pos + val_size].to_vec(),
                });
                pos += val_size;
            }
            Ok((
                Datatype::Enum {
                    base: Box::new(base),
                    members,
                },
                pos,
            ))
        }
        9 => {
            let kind = match flags & 0x0f {
                0 => VarLenKind::Sequence,
                1 => VarLenKind::String,
                other => VarLenKind::Unknown(u8::try_from(other).unwrap_or(0)),
            };
            let padding = match (flags >> 4) & 0x0f {
                0 => StringPadding::NullTerminate,
                1 => StringPadding::NullPad,
                _ => StringPadding::SpacePad,
            };
            let encoding = if ((flags >> 8) & 0x0f) == 0 {
                StringEncoding::Ascii
            } else {
                StringEncoding::Utf8
            };
            let (base, consumed) = parse_datatype_message(&data[8..], depth + 1)?;
            Ok((
                Datatype::VarLen {
                    base: Box::new(base),
                    kind,
                    encoding,
                    padding,
                },
                8 + consumed,
            ))
        }
        10 => {
            if data.len() < 9 {
                return Err(Error::InvalidDefinition(
                    "truncated array datatype header".into(),
                ));
            }
            let rank = usize::from(data[8]);
            let mut pos = if version == 2 { 12usize } else { 9usize };
            if version != 2 && version != 3 {
                return Err(Error::UnsupportedFeature(format!(
                    "unsupported array datatype version {version}"
                )));
            }
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                if pos + 4 > data.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated array datatype dimension".into(),
                    ));
                }
                dims.push(u64::from(u32::from_le_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                ])));
                pos += 4;
            }
            if version == 2 {
                // Skip legacy permutation indices.
                let perm_bytes = rank.saturating_mul(4);
                if pos + perm_bytes > data.len() {
                    return Err(Error::InvalidDefinition(
                        "truncated v2 array permutation indices".into(),
                    ));
                }
                pos += perm_bytes;
            }
            let (base, consumed) = parse_datatype_message(&data[pos..], depth + 1)?;
            Ok((
                Datatype::Array {
                    base: Box::new(base),
                    dims,
                },
                pos + consumed,
            ))
        }
        _ => Err(Error::UnsupportedFeature(format!(
            "datatype class {class} is not supported by incremental append inspector"
        ))),
    }
}

fn read_btree_v1_chunks<F: Read + Seek>(
    file: &mut F,
    file_len: u64,
    root_addr: u64,
    chunk_shape: &[u64],
) -> Result<BTreeMap<Vec<u64>, ChunkLocation>> {
    let rank = chunk_shape.len();
    let key_size = checked_usize(crate::btree_v1_chunk_key_size(rank)?, "btree key size")?;
    let node_size = checked_usize(crate::btree_v1_chunk_node_size(rank)?, "btree node size")?;
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_addr];
    let mut chunks = BTreeMap::new();
    let mut nodes_seen = 0usize;

    while let Some(addr) = stack.pop() {
        if addr == UNDEFINED_ADDRESS {
            continue;
        }
        if !visited.insert(addr) {
            return Err(Error::InvalidDefinition(
                "cycle detected in v1 B-tree chunk index".into(),
            ));
        }
        nodes_seen += 1;
        if nodes_seen > MAX_BTREE_NODES {
            return Err(Error::InvalidDefinition(
                "v1 B-tree node count exceeded safety limit".into(),
            ));
        }
        let buf = read_exact_at(file, file_len, addr, node_size)?;
        if &buf[..4] != b"TREE" || buf[4] != 1 {
            return Err(Error::InvalidDefinition(format!(
                "invalid v1 B-tree chunk node at {addr:#x}"
            )));
        }
        let level = buf[5];
        let entries_used = usize::from(u16::from_le_bytes([buf[6], buf[7]]));
        if entries_used > BTREE_V1_MAX_CHILDREN {
            return Err(Error::InvalidDefinition(
                "v1 B-tree entries_used exceeds capacity".into(),
            ));
        }
        let mut pos = 24usize;
        for _ in 0..entries_used {
            let key_end = pos + key_size;
            if key_end + 8 > buf.len() {
                return Err(Error::InvalidDefinition("truncated v1 B-tree entry".into()));
            }
            let chunk_bytes =
                u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            let filter_mask =
                u32::from_le_bytes([buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]]);
            let mut scaled = Vec::with_capacity(rank);
            for (d, &chunk_dim) in chunk_shape.iter().enumerate().take(rank) {
                if chunk_dim == 0 {
                    return Err(Error::InvalidDefinition(
                        "chunk shape dimension must be non-zero".into(),
                    ));
                }
                let off_pos = pos + 8 + d * 8;
                let elem_off = u64::from_le_bytes([
                    buf[off_pos],
                    buf[off_pos + 1],
                    buf[off_pos + 2],
                    buf[off_pos + 3],
                    buf[off_pos + 4],
                    buf[off_pos + 5],
                    buf[off_pos + 6],
                    buf[off_pos + 7],
                ]);
                if elem_off % chunk_dim != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "v1 B-tree chunk offset {elem_off} is not aligned to chunk dimension {chunk_dim}"
                    )));
                }
                scaled.push(elem_off / chunk_dim);
            }
            let child_addr = u64::from_le_bytes([
                buf[key_end],
                buf[key_end + 1],
                buf[key_end + 2],
                buf[key_end + 3],
                buf[key_end + 4],
                buf[key_end + 5],
                buf[key_end + 6],
                buf[key_end + 7],
            ]);
            pos = key_end + 8;
            if level == 0 {
                chunks.insert(
                    scaled,
                    ChunkLocation {
                        address: child_addr,
                        size: chunk_bytes,
                        filter_mask,
                    },
                );
            } else {
                stack.push(child_addr);
            }
        }
    }
    Ok(chunks)
}

fn read_uvar_le(bytes: &[u8]) -> Result<u64> {
    let mut padded = [0u8; 8];
    if bytes.len() > 8 {
        return Err(Error::InvalidDefinition(
            "variable-width integer exceeds u64".into(),
        ));
    }
    padded[..bytes.len()].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(padded))
}
