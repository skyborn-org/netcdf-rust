//! HDF5 Fractal Heap (FRHP).
//!
//! Fractal heaps are the storage mechanism for link messages and attribute
//! messages in new-style (v2) groups and datasets. They use a doubling-table
//! scheme with direct and indirect blocks. Objects are addressed by a
//! heap ID that encodes the offset and length within the heap.
//!
//! This module parses the heap header and provides object extraction for
//! managed, tiny, and unfiltered huge object IDs.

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

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};

use crate::checksum::jenkins_lookup3;
use crate::error::{Error, Result};
use crate::filters::{self, FilterRegistry};
use crate::io::Cursor;
use crate::messages::filter_pipeline::FilterPipelineMessage;
use crate::storage::Storage;

/// Signature bytes for a fractal heap header: ASCII `FRHP`.
const FRHP_SIGNATURE: [u8; 4] = *b"FRHP";

/// Signature bytes for a direct block: ASCII `FHDB`.
const _FHDB_SIGNATURE: [u8; 4] = *b"FHDB";

/// Signature bytes for an indirect block: ASCII `FHIB`.
const FHIB_SIGNATURE: [u8; 4] = *b"FHIB";
const MAX_FRACTAL_HEAP_INDIRECT_DEPTH: usize = 64;
const MAX_FRACTAL_HEAP_INDIRECT_ROWS: u16 = 64;

/// Parsed fractal heap header.
#[derive(Debug, Clone)]
pub struct FractalHeap {
    /// Size in bytes of heap IDs used to reference objects.
    pub heap_id_len: u16,
    /// Size in bytes of I/O filter info (0 if none).
    pub io_filters_len: u16,
    /// Heap status flags.
    pub flags: u8,
    /// Maximum size of a managed object (larger objects become "huge").
    pub max_managed_object_size: u64,
    /// Next huge object ID to assign.
    pub next_huge_id: u64,
    /// Address of the B-tree v2 used for huge objects.
    pub btree_huge_objects_address: u64,
    /// Address of the free-space manager for managed blocks.
    pub free_space_managed_address: u64,
    /// Total managed space in bytes.
    pub managed_space_amount: u64,
    /// Total managed allocated space in bytes.
    pub managed_alloc_amount: u64,
    /// Iterator offset for managed free-space.
    pub managed_iter_offset: u64,
    /// Number of managed objects.
    pub managed_objects_count: u64,
    /// Total size of huge objects in bytes.
    pub huge_objects_size: u64,
    /// Number of huge objects.
    pub huge_objects_count: u64,
    /// Total size of tiny objects in bytes.
    pub tiny_objects_size: u64,
    /// Number of tiny objects.
    pub tiny_objects_count: u64,
    /// Width of the doubling table (number of direct blocks per row).
    pub table_width: u16,
    /// Size in bytes of the starting (smallest) direct block.
    pub starting_block_size: u64,
    /// Maximum direct block size before switching to indirect blocks.
    pub max_direct_block_size: u64,
    /// Log2 of the maximum managed heap size (used for heap ID encoding).
    pub max_heap_size: u16,
    /// Starting row of the root indirect block (for doubling table).
    pub starting_row_root_indirect: u16,
    /// Address of the root block (direct or indirect).
    pub root_block_address: u64,
    /// Current number of rows in the root indirect block.
    pub current_rows_in_root_indirect: u16,
    /// Filtered root direct block size (present only when io_filters_len > 0).
    pub io_filter_size: Option<u64>,
    /// Filter mask for root direct block (present only when io_filters_len > 0).
    pub io_filter_mask: Option<u32>,
    /// Encoded filter pipeline for heap blocks/huge objects.
    pub io_filter_info: Vec<u8>,
}

/// Cache of verified direct blocks for repeated object lookups in one heap.
#[derive(Debug, Default)]
pub struct FractalHeapDirectBlockCache {
    blocks: HashMap<DirectBlockCacheKey, Arc<Vec<u8>>>,
}

type DirectBlockCacheKey = (u64, u64, Option<u64>, u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectBlockLocation {
    address: u64,
    block_offset_in_heap: u64,
    block_size: u64,
    filtered_size: Option<u64>,
    filter_mask: u32,
}

struct IndirectTraversalContext<'a> {
    offset_size: u8,
    length_size: u8,
    visited: &'a mut HashSet<u64>,
}

#[derive(Debug, Clone, Copy)]
struct HugeObjectLocation {
    address: u64,
    disk_length: u64,
    filter_mask: u32,
    memory_length: Option<u64>,
}

impl FractalHeapDirectBlockCache {
    fn get_verified_block_storage(
        &mut self,
        heap: &FractalHeap,
        location: DirectBlockLocation,
        storage: &dyn Storage,
        offset_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Arc<Vec<u8>>> {
        let key = (
            location.address,
            location.block_size,
            location.filtered_size,
            location.filter_mask,
        );
        if let Some(block) = self.blocks.get(&key) {
            return Ok(block.clone());
        }

        let block = heap.load_direct_block_storage(
            location,
            storage,
            offset_size,
            filter_registry,
            security,
        )?;
        heap.verify_direct_block_bytes(&block, offset_size)?;
        let block = Arc::new(block);
        self.blocks.insert(key, block.clone());
        Ok(block)
    }
}

impl FractalHeap {
    /// Parse a fractal heap header at the current cursor position.
    ///
    /// Format:
    /// - Signature: `FRHP` (4 bytes)
    /// - Version: 0 (1 byte)
    /// - Heap ID length (u16 LE)
    /// - I/O filters encoded length (u16 LE)
    /// - Flags (u8)
    /// - Max managed object size (u32 LE)
    /// - Next huge object ID (`length_size` bytes)
    /// - B-tree address for huge objects (`offset_size` bytes)
    /// - Managed free-space amount (`length_size` bytes)
    /// - Free-space manager address (`offset_size` bytes)
    /// - Managed space amount (`length_size` bytes)
    /// - Managed alloc amount (`length_size` bytes)
    /// - Managed free-space iterator offset (`length_size` bytes)
    /// - Managed objects count (`length_size` bytes)
    /// - Huge objects size (`length_size` bytes)
    /// - Huge objects count (`length_size` bytes)
    /// - Tiny objects size (`length_size` bytes)
    /// - Tiny objects count (`length_size` bytes)
    /// - Table width (u16 LE)
    /// - Starting block size (`length_size` bytes)
    /// - Maximum direct block size (`length_size` bytes)
    /// - Max heap size (u16 LE)
    /// - Starting row of root indirect block (u16 LE)
    /// - Root block address (`offset_size` bytes)
    /// - Current rows in root indirect block (u16 LE)
    /// - If io_filters_len > 0: filtered root direct block size (`length_size`), filter mask (u32 LE)
    /// - Checksum (u32 LE)
    pub fn parse(cursor: &mut Cursor, offset_size: u8, length_size: u8) -> Result<Self> {
        let start = cursor.position();

        let sig = cursor.read_bytes(4)?;
        if sig != FRHP_SIGNATURE {
            return Err(Error::InvalidFractalHeapSignature);
        }

        let version = cursor.read_u8()?;
        if version != 0 {
            return Err(Error::UnsupportedFractalHeapVersion(version));
        }

        let heap_id_len = cursor.read_u16_le()?;
        let io_filters_len = cursor.read_u16_le()?;
        let flags = cursor.read_u8()?;

        let max_managed_object_size = cursor.read_u32_le()? as u64;
        let next_huge_id = cursor.read_length(length_size)?;
        let btree_huge_objects_address = cursor.read_offset(offset_size)?;
        let _managed_free_space_amount = cursor.read_length(length_size)?;
        let free_space_managed_address = cursor.read_offset(offset_size)?;
        let managed_space_amount = cursor.read_length(length_size)?;
        let managed_alloc_amount = cursor.read_length(length_size)?;
        let managed_iter_offset = cursor.read_length(length_size)?;
        let managed_objects_count = cursor.read_length(length_size)?;
        let huge_objects_size = cursor.read_length(length_size)?;
        let huge_objects_count = cursor.read_length(length_size)?;
        let tiny_objects_size = cursor.read_length(length_size)?;
        let tiny_objects_count = cursor.read_length(length_size)?;

        let table_width = cursor.read_u16_le()?;
        let starting_block_size = cursor.read_length(length_size)?;
        let max_direct_block_size = cursor.read_length(length_size)?;
        let max_heap_size = cursor.read_u16_le()?;
        let starting_row_root_indirect = cursor.read_u16_le()?;
        let root_block_address = cursor.read_offset(offset_size)?;
        let current_rows_in_root_indirect = cursor.read_u16_le()?;

        let (io_filter_size, io_filter_mask) = if io_filters_len > 0 {
            let size = cursor.read_length(length_size)?;
            let mask = cursor.read_u32_le()?;
            (Some(size), Some(mask))
        } else {
            (None, None)
        };
        let io_filter_info = if io_filters_len > 0 {
            cursor.read_bytes(usize::from(io_filters_len))?.to_vec()
        } else {
            Vec::new()
        };

        // Verify checksum.
        let checksum_end = cursor.position();
        let stored_checksum = cursor.read_u32_le()?;
        let hashed = usize::try_from(start)
            .ok()
            .zip(usize::try_from(checksum_end).ok())
            .and_then(|(from, to)| cursor.data().get(from..to))
            .ok_or_else(|| {
                Error::InvalidData("fractal heap header checksum range is out of bounds".into())
            })?;
        let computed = jenkins_lookup3(hashed);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }

        Ok(FractalHeap {
            heap_id_len,
            io_filters_len,
            flags,
            max_managed_object_size,
            next_huge_id,
            btree_huge_objects_address,
            free_space_managed_address,
            managed_space_amount,
            managed_alloc_amount,
            managed_iter_offset,
            managed_objects_count,
            huge_objects_size,
            huge_objects_count,
            tiny_objects_size,
            tiny_objects_count,
            table_width,
            starting_block_size,
            max_direct_block_size,
            max_heap_size,
            starting_row_root_indirect,
            root_block_address,
            current_rows_in_root_indirect,
            io_filter_size,
            io_filter_mask,
            io_filter_info,
        })
    }

    /// Parse a fractal heap header from random-access storage.
    pub fn parse_at_storage(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Self> {
        // The header size depends on `io_filters_len`, which sits right after
        // the signature (4), version (1) and heap ID length (2).
        let prefix = storage.read_range(address, 9)?;
        let io_filters_len = prefix
            .get(7..9)
            .and_then(|bytes| <[u8; 2]>::try_from(bytes).ok())
            .map(u16::from_le_bytes)
            .ok_or_else(|| Error::InvalidData("fractal heap header is truncated".into()))?;
        let offsets = usize::from(offset_size);
        let lengths = usize::from(length_size);
        // Fixed fields: 22 bytes, twelve lengths and three offsets, plus the
        // trailing checksum (4).
        let mut header_len = (22 + 4usize)
            .saturating_add(lengths.saturating_mul(12))
            .saturating_add(offsets.saturating_mul(3));
        if io_filters_len > 0 {
            // Filtered root direct block size, filter mask and encoded pipeline.
            header_len = header_len
                .saturating_add(lengths)
                .saturating_add(4)
                .saturating_add(usize::from(io_filters_len));
        }
        let available = storage.len().saturating_sub(address);
        let len = usize::try_from(available.min(header_len as u64)).map_err(|_| {
            Error::InvalidData("fractal heap header exceeds platform usize capacity".into())
        })?;
        let bytes = storage.read_range(address, len)?;
        let mut cursor = Cursor::new(bytes.as_ref());
        Self::parse(&mut cursor, offset_size, length_size)
    }

    /// Extract any fractal heap object given a heap ID.
    pub fn get_object(
        &self,
        heap_id: &[u8],
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<u8>> {
        self.get_object_with_registry(heap_id, file_data, offset_size, length_size, None)
    }

    /// Extract any fractal heap object using a caller-provided filter registry
    /// for filtered managed and huge objects.
    pub fn get_object_with_registry(
        &self,
        heap_id: &[u8],
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
    ) -> Result<Vec<u8>> {
        let limits = SecurityLimits::default();
        let state = SecurityState::new();
        self.get_object_with_security(
            heap_id,
            file_data,
            offset_size,
            length_size,
            filter_registry,
            Some((&limits, &state)),
        )
    }

    pub(crate) fn get_object_with_security(
        &self,
        heap_id: &[u8],
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        match self.heap_id_kind(heap_id)? {
            HeapIdKind::Managed => self.get_managed_object_impl(
                heap_id,
                file_data,
                offset_size,
                length_size,
                filter_registry,
                security,
            ),
            HeapIdKind::Huge => self.get_huge_object(
                heap_id,
                file_data,
                offset_size,
                length_size,
                filter_registry,
                security,
            ),
            HeapIdKind::Tiny => self.decode_tiny_object(heap_id),
        }
    }

    /// Extract any fractal heap object from random-access storage.
    pub fn get_object_storage(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<u8>> {
        self.get_object_storage_with_registry(heap_id, storage, offset_size, length_size, None)
    }

    /// Extract any fractal heap object from random-access storage using a
    /// caller-provided filter registry for filtered managed and huge objects.
    pub fn get_object_storage_with_registry(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
    ) -> Result<Vec<u8>> {
        self.get_object_storage_with_security(
            heap_id,
            storage,
            offset_size,
            length_size,
            filter_registry,
            None,
        )
    }

    pub(crate) fn get_object_storage_with_security(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let mut cache = FractalHeapDirectBlockCache::default();
        self.get_object_storage_cached_with_security(
            heap_id,
            storage,
            offset_size,
            length_size,
            &mut cache,
            filter_registry,
            security,
        )
    }

    /// Extract any fractal heap object from storage, reusing verified direct
    /// blocks across managed object lookups.
    pub fn get_object_storage_cached(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        direct_block_cache: &mut FractalHeapDirectBlockCache,
    ) -> Result<Vec<u8>> {
        self.get_object_storage_cached_with_registry(
            heap_id,
            storage,
            offset_size,
            length_size,
            direct_block_cache,
            None,
        )
    }

    /// Extract any fractal heap object from storage while reusing verified
    /// direct blocks and a caller-provided filter registry.
    pub fn get_object_storage_cached_with_registry(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        direct_block_cache: &mut FractalHeapDirectBlockCache,
        filter_registry: Option<&FilterRegistry>,
    ) -> Result<Vec<u8>> {
        self.get_object_storage_cached_with_security(
            heap_id,
            storage,
            offset_size,
            length_size,
            direct_block_cache,
            filter_registry,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper threading optional SecurityLimits/SecurityState into heap decoding"
    )]
    pub(crate) fn get_object_storage_cached_with_security(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        direct_block_cache: &mut FractalHeapDirectBlockCache,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        match self.heap_id_kind(heap_id)? {
            HeapIdKind::Managed => self.get_managed_object_storage_cached_impl(
                heap_id,
                storage,
                offset_size,
                length_size,
                direct_block_cache,
                filter_registry,
                security,
            ),
            HeapIdKind::Huge => self.get_huge_object_storage(
                heap_id,
                storage,
                offset_size,
                length_size,
                filter_registry,
                security,
            ),
            HeapIdKind::Tiny => self.decode_tiny_object(heap_id),
        }
    }

    /// Extract a fractal heap object. Kept for existing callers; now also
    /// handles tiny and huge IDs.
    pub fn get_managed_object(
        &self,
        heap_id: &[u8],
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<u8>> {
        self.get_object_with_registry(heap_id, file_data, offset_size, length_size, None)
    }

    /// Extract a fractal heap object from random-access storage. Kept for
    /// existing callers; now also handles tiny and huge IDs.
    pub fn get_managed_object_storage(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Vec<u8>> {
        self.get_object_storage_with_registry(heap_id, storage, offset_size, length_size, None)
    }

    fn get_managed_object_impl(
        &self,
        heap_id: &[u8],
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let (heap_offset, obj_length) = self.decode_managed_heap_id(heap_id)?;

        if obj_length == 0 {
            return Ok(Vec::new());
        }

        let location = self.find_direct_block(heap_offset, file_data, offset_size, length_size)?;
        let block = self.load_direct_block(file_data, location, filter_registry, security)?;
        self.verify_direct_block_bytes(&block, offset_size)?;
        let offset_in_block = heap_offset
            .checked_sub(location.block_offset_in_heap)
            .ok_or_else(|| {
                Error::InvalidData("fractal heap object precedes direct block".into())
            })?;
        let data_start = usize::try_from(offset_in_block)
            .map_err(|_| Error::InvalidData("fractal heap object offset exceeds usize".into()))?;
        let len = usize::try_from(obj_length).map_err(|_| {
            Error::InvalidData("fractal heap object exceeds platform usize capacity".into())
        })?;
        let data_end = data_start
            .checked_add(len)
            .ok_or(Error::OffsetOutOfBounds(location.address))?;

        if data_end > block.len() {
            return Err(Error::UnexpectedEof {
                offset: location
                    .address
                    .checked_add(offset_in_block)
                    .ok_or(Error::OffsetOutOfBounds(location.address))?,
                needed: obj_length,
                available: block.len().saturating_sub(data_start) as u64,
            });
        }

        block
            .get(data_start..data_end)
            .map(<[u8]>::to_vec)
            .ok_or(Error::OffsetOutOfBounds(location.address))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper threading optional SecurityLimits/SecurityState into direct block cache"
    )]
    fn get_managed_object_storage_cached_impl(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        direct_block_cache: &mut FractalHeapDirectBlockCache,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let (heap_offset, obj_length) = self.decode_managed_heap_id(heap_id)?;
        if obj_length == 0 {
            return Ok(Vec::new());
        }

        let location = self.find_direct_block_storage(
            heap_offset,
            storage,
            offset_size,
            length_size,
            security,
        )?;
        let block = direct_block_cache.get_verified_block_storage(
            self,
            location,
            storage,
            offset_size,
            filter_registry,
            security,
        )?;
        let offset_in_block = heap_offset
            .checked_sub(location.block_offset_in_heap)
            .ok_or_else(|| {
                Error::InvalidData("fractal heap object precedes direct block".into())
            })?;
        let start = usize::try_from(offset_in_block)
            .map_err(|_| Error::InvalidData("fractal heap object offset exceeds usize".into()))?;
        let len = usize::try_from(obj_length).map_err(|_| {
            Error::InvalidData("fractal heap object exceeds platform usize capacity".into())
        })?;
        let end = start
            .checked_add(len)
            .ok_or(Error::OffsetOutOfBounds(location.address))?;
        if end > block.len() {
            let data_start = location
                .address
                .checked_add(offset_in_block)
                .ok_or(Error::OffsetOutOfBounds(location.address))?;
            return Err(Error::UnexpectedEof {
                offset: data_start,
                needed: obj_length,
                available: block.len().saturating_sub(start) as u64,
            });
        }
        block
            .get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or(Error::OffsetOutOfBounds(location.address))
    }

    fn get_huge_object(
        &self,
        heap_id: &[u8],
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let location = self.resolve_huge_object_location(
            heap_id,
            Some(file_data),
            None,
            offset_size,
            length_size,
        )?;
        let start = usize::try_from(location.address)
            .map_err(|_| Error::OffsetOutOfBounds(location.address))?;
        let len = usize::try_from(location.disk_length).map_err(|_| {
            Error::InvalidData("huge fractal heap object exceeds platform usize capacity".into())
        })?;
        let end = start
            .checked_add(len)
            .ok_or(Error::OffsetOutOfBounds(location.address))?;
        if end > file_data.len() {
            return Err(Error::UnexpectedEof {
                offset: location.address,
                needed: location.disk_length,
                available: file_data.len().saturating_sub(start) as u64,
            });
        }
        let bytes = file_data
            .get(start..end)
            .ok_or(Error::OffsetOutOfBounds(location.address))?;
        self.decode_huge_object_bytes(bytes, location, filter_registry, security)
    }

    fn get_huge_object_storage(
        &self,
        heap_id: &[u8],
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let location = self.resolve_huge_object_location(
            heap_id,
            None,
            Some(storage),
            offset_size,
            length_size,
        )?;
        let len = usize::try_from(location.disk_length).map_err(|_| {
            Error::InvalidData("huge fractal heap object exceeds platform usize capacity".into())
        })?;
        crate::io::check_metadata_read_len(
            len,
            crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            security,
            "fractal heap huge object",
        )?;
        let bytes = storage.read_range(location.address, len)?;
        self.decode_huge_object_bytes(bytes.as_ref(), location, filter_registry, security)
    }

    fn decode_huge_object_bytes(
        &self,
        bytes: &[u8],
        location: HugeObjectLocation,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        if let Some(memory_length) = location.memory_length {
            self.apply_heap_filters(
                bytes,
                location.filter_mask,
                memory_length,
                "filtered fractal heap huge object",
                filter_registry,
                security,
            )
        } else {
            if let Some((limits, state)) = security {
                state
                    .try_reserve_alloc(bytes.len(), limits)
                    .map_err(Error::ResourceLimit)?;
            }
            Ok(bytes.to_vec())
        }
    }

    fn load_direct_block(
        &self,
        file_data: &[u8],
        location: DirectBlockLocation,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let read_len = location.filtered_size.unwrap_or(location.block_size);
        let start = usize::try_from(location.address)
            .map_err(|_| Error::OffsetOutOfBounds(location.address))?;
        let len = usize::try_from(read_len).map_err(|_| {
            Error::InvalidData("fractal heap direct block size exceeds platform usize".into())
        })?;
        let end = start
            .checked_add(len)
            .ok_or(Error::OffsetOutOfBounds(location.address))?;
        if end > file_data.len() {
            return Err(Error::UnexpectedEof {
                offset: location.address,
                needed: read_len,
                available: file_data.len().saturating_sub(start) as u64,
            });
        }
        let raw = file_data
            .get(start..end)
            .ok_or(Error::OffsetOutOfBounds(location.address))?;
        self.decode_direct_block_bytes(raw, location, filter_registry, security)
    }

    fn load_direct_block_storage(
        &self,
        location: DirectBlockLocation,
        storage: &dyn Storage,
        _offset_size: u8,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let read_len = location.filtered_size.unwrap_or(location.block_size);
        let len = usize::try_from(read_len).map_err(|_| {
            Error::InvalidData("fractal heap direct block size exceeds platform usize".into())
        })?;
        crate::io::check_metadata_read_len(
            len,
            crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
            security,
            "fractal heap direct block",
        )?;
        let bytes = storage.read_range(location.address, len)?;
        self.decode_direct_block_bytes(bytes.as_ref(), location, filter_registry, security)
    }

    fn decode_direct_block_bytes(
        &self,
        raw: &[u8],
        location: DirectBlockLocation,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let block = if location.filtered_size.is_some() {
            self.apply_heap_filters(
                raw,
                location.filter_mask,
                location.block_size,
                "filtered fractal heap direct block",
                filter_registry,
                security,
            )?
        } else {
            if let Some((limits, state)) = security {
                state
                    .try_reserve_alloc(raw.len(), limits)
                    .map_err(Error::ResourceLimit)?;
            }
            raw.to_vec()
        };
        let expected = usize::try_from(location.block_size).map_err(|_| {
            Error::InvalidData("fractal heap direct block size exceeds platform usize".into())
        })?;
        if block.len() != expected {
            return Err(Error::InvalidData(format!(
                "fractal heap direct block has {} bytes, expected {} bytes",
                block.len(),
                expected
            )));
        }
        Ok(block)
    }

    fn apply_heap_filters(
        &self,
        bytes: &[u8],
        filter_mask: u32,
        expected_len: u64,
        context: &str,
        filter_registry: Option<&FilterRegistry>,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<Vec<u8>> {
        let pipeline = self.filter_pipeline()?;
        let expected = usize::try_from(expected_len).map_err(|_| {
            Error::InvalidData(format!("{context} size exceeds platform usize capacity"))
        })?;
        if let Some((limits, state)) = security {
            state
                .try_reserve_alloc(expected, limits)
                .map_err(Error::ResourceLimit)?;
        }
        let filter_output_limit = expected.checked_add(1).ok_or_else(|| {
            Error::InvalidData(format!(
                "{context} filter output limit exceeds platform usize capacity"
            ))
        })?;
        let mut decoded = Vec::new();
        filters::apply_pipeline_into_with_security(
            bytes,
            &pipeline.filters,
            filter_mask,
            1,
            filter_registry,
            Some(filter_output_limit),
            security.map(|(limits, _)| limits),
            &mut decoded,
        )?;
        if decoded.len() != expected {
            return Err(Error::InvalidData(format!(
                "{context} decoded to {} bytes, expected {} bytes",
                decoded.len(),
                expected
            )));
        }
        Ok(decoded)
    }

    fn filter_pipeline(&self) -> Result<FilterPipelineMessage> {
        if self.io_filters_len == 0 {
            return Err(Error::InvalidData(
                "fractal heap object is marked filtered but the heap has no filter pipeline".into(),
            ));
        }
        let mut cursor = Cursor::new(&self.io_filter_info);
        crate::messages::filter_pipeline::parse(&mut cursor, 0, 0, self.io_filter_info.len())
    }

    fn resolve_huge_object_location(
        &self,
        heap_id: &[u8],
        file_data: Option<&[u8]>,
        storage: Option<&dyn Storage>,
        offset_size: u8,
        length_size: u8,
    ) -> Result<HugeObjectLocation> {
        let direct_unfiltered_len = 1usize
            .saturating_add(usize::from(offset_size))
            .saturating_add(usize::from(length_size));
        let direct_filtered_len = direct_unfiltered_len
            .saturating_add(4)
            .saturating_add(usize::from(length_size));
        let id_body = heap_id.get(1..).unwrap_or_default();

        if self.io_filters_len > 0 && heap_id.len() >= direct_filtered_len {
            let mut cursor = Cursor::new(id_body);
            let address = cursor.read_offset(offset_size)?;
            let disk_length = cursor.read_length(length_size)?;
            let filter_mask = cursor.read_u32_le()?;
            let memory_length = cursor.read_length(length_size)?;
            return Ok(HugeObjectLocation {
                address,
                disk_length,
                filter_mask,
                memory_length: Some(memory_length),
            });
        }

        if self.io_filters_len == 0 && heap_id.len() >= direct_unfiltered_len {
            let mut cursor = Cursor::new(id_body);
            let address = cursor.read_offset(offset_size)?;
            let disk_length = cursor.read_length(length_size)?;
            return Ok(HugeObjectLocation {
                address,
                disk_length,
                filter_mask: 0,
                memory_length: None,
            });
        }

        // HDF5 (H5HFhuge.c) keys an indirect huge object by
        // min(id_len - 1, sizeof(hsize_t)) bytes.
        let key_len = (heap_id.len().saturating_sub(1))
            .min(usize::from(length_size))
            .min(8);
        if key_len == 0 {
            return Err(Error::InvalidData(
                "huge fractal heap ID is too short".into(),
            ));
        }
        if Cursor::is_undefined_offset(self.btree_huge_objects_address, offset_size) {
            return Err(Error::UndefinedAddress);
        }

        let mut key_cursor = Cursor::new(id_body);
        let object_id = key_cursor.read_uvar(key_len)?;

        let header = if let Some(storage) = storage {
            crate::btree_v2::BTreeV2Header::parse_at_storage(
                storage,
                self.btree_huge_objects_address,
                offset_size,
                length_size,
            )?
        } else {
            let data = file_data.ok_or_else(|| {
                Error::InvalidData("fractal heap huge object lookup has no data source".into())
            })?;
            let mut cursor = Cursor::new(data);
            cursor.set_position(self.btree_huge_objects_address);
            crate::btree_v2::BTreeV2Header::parse(&mut cursor, offset_size, length_size)?
        };

        let records = if let Some(storage) = storage {
            crate::btree_v2::collect_btree_v2_records_storage(
                storage,
                &header,
                offset_size,
                length_size,
                None,
                &[],
                None,
            )?
        } else {
            crate::btree_v2::collect_btree_v2_records(
                file_data.ok_or_else(|| {
                    Error::InvalidData("fractal heap huge object lookup has no data source".into())
                })?,
                &header,
                offset_size,
                length_size,
                None,
                &[],
                None,
            )?
        };

        for record in records {
            match record {
                crate::btree_v2::BTreeV2Record::HugeIndirectNonFiltered {
                    address,
                    length,
                    object_id: record_id,
                } if record_id == object_id => {
                    return Ok(HugeObjectLocation {
                        address,
                        disk_length: length,
                        filter_mask: 0,
                        memory_length: None,
                    })
                }
                crate::btree_v2::BTreeV2Record::HugeIndirectFiltered {
                    object_id: record_id,
                    address,
                    filtered_length,
                    filter_mask,
                    memory_length,
                } if record_id == object_id => {
                    return Ok(HugeObjectLocation {
                        address,
                        disk_length: filtered_length,
                        filter_mask,
                        memory_length: Some(memory_length),
                    });
                }
                _ => {}
            }
        }

        Err(Error::InvalidData(format!(
            "huge fractal heap object ID {} not found",
            object_id
        )))
    }

    fn decode_tiny_object(&self, heap_id: &[u8]) -> Result<Vec<u8>> {
        let extended = self.heap_id_len > 18;
        let (data_start, len) = if extended {
            let (Some(&first), Some(&second)) = (heap_id.first(), heap_id.get(1)) else {
                return Err(Error::InvalidData(
                    "extended tiny heap ID is too short".into(),
                ));
            };
            let encoded = (u16::from(first & 0x0F) << 8) | u16::from(second);
            (2usize, usize::from(encoded).saturating_add(1))
        } else {
            let first = heap_id
                .first()
                .copied()
                .ok_or_else(|| Error::InvalidData("tiny heap ID is empty".into()))?;
            (1usize, usize::from(first & 0x0F).saturating_add(1))
        };
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| Error::InvalidData("tiny heap object length overflows".into()))?;
        if data_end > heap_id.len() {
            return Err(Error::InvalidData(format!(
                "tiny heap object needs {} bytes, heap ID has {}",
                data_end,
                heap_id.len()
            )));
        }
        heap_id
            .get(data_start..data_end)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| Error::InvalidData("tiny heap object exceeds heap ID".into()))
    }

    fn heap_id_kind(&self, heap_id: &[u8]) -> Result<HeapIdKind> {
        let first = heap_id
            .first()
            .copied()
            .ok_or_else(|| Error::InvalidData("empty fractal heap ID".into()))?;
        let version = first >> 6;
        if version != 0 {
            return Err(Error::InvalidData(format!(
                "unsupported fractal heap ID version {}",
                version
            )));
        }
        match (first >> 4) & 0x03 {
            0 => Ok(HeapIdKind::Managed),
            1 => Ok(HeapIdKind::Huge),
            2 => Ok(HeapIdKind::Tiny),
            other => Err(Error::InvalidData(format!(
                "unknown fractal heap ID type {}",
                other
            ))),
        }
    }

    fn decode_managed_heap_id(&self, heap_id: &[u8]) -> Result<(u64, u64)> {
        let (offset_bytes, length_bytes) = self.managed_id_widths();
        let needed = offset_bytes.saturating_add(length_bytes).saturating_add(1);
        let Some(body) = heap_id.get(1..needed) else {
            return Err(Error::InvalidData(format!(
                "managed fractal heap ID too short: need {} bytes, have {}",
                needed,
                heap_id.len()
            )));
        };
        let mut cursor = Cursor::new(body);
        let heap_offset = cursor.read_uvar(offset_bytes)?;
        let obj_length = cursor.read_uvar(length_bytes)?;
        Ok((heap_offset, obj_length))
    }

    fn managed_id_widths(&self) -> (usize, usize) {
        let offset_bytes = usize::from(self.max_heap_size).div_ceil(8).max(1);
        let max_len = self.max_direct_block_size.min(self.max_managed_object_size);
        let length_bytes = bytes_needed_to_encode(max_len).max(1);
        (offset_bytes, length_bytes)
    }

    /// Find the direct block containing a given heap offset.
    ///
    /// Returns (block_file_address, block_offset_within_heap, block_size).
    fn find_direct_block(
        &self,
        heap_offset: u64,
        file_data: &[u8],
        offset_size: u8,
        length_size: u8,
    ) -> Result<DirectBlockLocation> {
        if Cursor::is_undefined_offset(self.root_block_address, offset_size) {
            return Err(Error::UndefinedAddress);
        }

        if self.current_rows_in_root_indirect == 0 {
            // Root block is a direct block.
            // The entire managed space is in this one block.
            Ok(DirectBlockLocation {
                address: self.root_block_address,
                block_offset_in_heap: 0,
                block_size: self.starting_block_size,
                filtered_size: self.io_filter_size,
                filter_mask: self.io_filter_mask.unwrap_or(0),
            })
        } else {
            // Root block is an indirect block — traverse the doubling table.
            let mut visited = HashSet::new();
            let mut ctx = IndirectTraversalContext {
                offset_size,
                length_size,
                visited: &mut visited,
            };
            self.find_direct_block_via_indirect_with(
                self.root_block_address,
                heap_offset,
                self.current_rows_in_root_indirect,
                MAX_FRACTAL_HEAP_INDIRECT_DEPTH,
                &mut ctx,
                &|indirect_address, block_len| {
                    let addr = usize::try_from(indirect_address)
                        .map_err(|_| Error::OffsetOutOfBounds(indirect_address))?;
                    let sig = addr
                        .checked_add(4)
                        .and_then(|end| file_data.get(addr..end))
                        .ok_or(Error::OffsetOutOfBounds(indirect_address))?;
                    check_indirect_signature(sig, indirect_address)?;
                    addr.checked_add(block_len)
                        .and_then(|end| file_data.get(addr..end))
                        .ok_or(Error::OffsetOutOfBounds(indirect_address))
                },
            )
        }
    }

    fn find_direct_block_storage(
        &self,
        heap_offset: u64,
        storage: &dyn Storage,
        offset_size: u8,
        length_size: u8,
        security: Option<(&SecurityLimits, &SecurityState)>,
    ) -> Result<DirectBlockLocation> {
        if Cursor::is_undefined_offset(self.root_block_address, offset_size) {
            return Err(Error::UndefinedAddress);
        }

        if self.current_rows_in_root_indirect == 0 {
            Ok(DirectBlockLocation {
                address: self.root_block_address,
                block_offset_in_heap: 0,
                block_size: self.starting_block_size,
                filtered_size: self.io_filter_size,
                filter_mask: self.io_filter_mask.unwrap_or(0),
            })
        } else {
            let mut visited = HashSet::new();
            let mut ctx = IndirectTraversalContext {
                offset_size,
                length_size,
                visited: &mut visited,
            };
            self.find_direct_block_via_indirect_with(
                self.root_block_address,
                heap_offset,
                self.current_rows_in_root_indirect,
                MAX_FRACTAL_HEAP_INDIRECT_DEPTH,
                &mut ctx,
                &|indirect_address, block_len| {
                    let sig = storage.read_range(indirect_address, 4)?;
                    check_indirect_signature(sig.as_ref(), indirect_address)?;
                    crate::io::check_metadata_read_len(
                        block_len,
                        crate::DEFAULT_MAX_OBJECT_HEADER_BYTES,
                        security,
                        "fractal heap indirect block",
                    )?;
                    let available = storage.len().saturating_sub(indirect_address);
                    let needed = u64::try_from(block_len).map_err(|_| {
                        Error::InvalidData(
                            "fractal heap indirect block length overflows u64".into(),
                        )
                    })?;
                    if needed > available {
                        return Err(Error::UnexpectedEof {
                            offset: indirect_address,
                            needed,
                            available,
                        });
                    }
                    storage.read_range(indirect_address, block_len)
                },
            )
        }
    }

    /// Traverse an indirect block to find the direct block for a given offset.
    fn find_direct_block_via_indirect_with<B, F>(
        &self,
        indirect_address: u64,
        heap_offset: u64,
        nrows: u16,
        depth_remaining: usize,
        ctx: &mut IndirectTraversalContext<'_>,
        load_block: &F,
    ) -> Result<DirectBlockLocation>
    where
        B: AsRef<[u8]>,
        F: Fn(u64, usize) -> Result<B>,
    {
        self.enter_indirect_block(indirect_address, nrows, depth_remaining, ctx.visited)?;

        let offset_size = ctx.offset_size;
        let length_size = ctx.length_size;
        let block_len = self.indirect_block_len_usize(nrows, offset_size, length_size)?;
        let block = load_block(indirect_address, block_len)?;
        self.verify_indirect_block_bytes(block.as_ref())?;

        // The doubling table has `table_width` entries per row.
        // Row 0 and 1 have blocks of size `starting_block_size`.
        // Row r (for r >= 1) has blocks of size `starting_block_size * 2^(r-1)`.
        //
        // We iterate through the rows to find which block contains the
        // target offset, then decode the matching entry from the verified
        // indirect block buffer.
        let width = u64::from(self.table_width);
        let mut running_offset: u64 = 0;

        for row in 0..u64::from(nrows) {
            let block_size = self.block_size_for_row_checked(row)?;
            let is_direct = block_size <= self.max_direct_block_size;

            for col in 0..width {
                let block_end = running_offset.checked_add(block_size).ok_or_else(|| {
                    Error::InvalidData("fractal heap indirect block offset overflows u64".into())
                })?;
                if heap_offset >= running_offset && heap_offset < block_end {
                    let entry_index = row
                        .checked_mul(width)
                        .and_then(|value| value.checked_add(col))
                        .ok_or_else(|| {
                            Error::InvalidData("fractal heap entry index overflows u64".into())
                        })?;

                    // Indirect block layout: signature(4) + version(1) +
                    // heap_header_addr(offset_size) + block_offset(max_heap_size/8 rounded up)
                    // Then direct-block entries, optionally with filtered size
                    // and mask, followed by child indirect-block addresses.
                    let iblock_header_size = self.indirect_block_header_size(offset_size);

                    if is_direct {
                        let entry_size = self.direct_block_entry_size(offset_size, length_size);
                        let entry_offset =
                            entry_index.checked_mul(entry_size).ok_or_else(|| {
                                Error::InvalidData(
                                    "fractal heap direct entry offset overflows u64".into(),
                                )
                            })?;
                        let entry_rel =
                            iblock_header_size
                                .checked_add(entry_offset)
                                .ok_or_else(|| {
                                    Error::InvalidData(
                                        "fractal heap direct entry address overflows u64".into(),
                                    )
                                })?;
                        let entry_len = usize::try_from(entry_size).map_err(|_| {
                            Error::InvalidData(
                                "fractal heap direct entry size exceeds platform usize".into(),
                            )
                        })?;
                        let entry_rel_usize = usize::try_from(entry_rel).map_err(|_| {
                            Error::InvalidData(
                                "fractal heap direct entry offset exceeds platform usize".into(),
                            )
                        })?;
                        let entry_bytes = entry_rel_usize
                            .checked_add(entry_len)
                            .and_then(|end| block.as_ref().get(entry_rel_usize..end))
                            .ok_or_else(|| {
                                Error::InvalidData(
                                    "fractal heap direct entry exceeds indirect block".into(),
                                )
                            })?;
                        let mut cursor = Cursor::new(entry_bytes);
                        let block_address = cursor.read_offset(offset_size)?;
                        if Cursor::is_undefined_offset(block_address, offset_size) {
                            return Err(Error::UndefinedAddress);
                        }
                        let (filtered_size, filter_mask) = if self.io_filters_len > 0 {
                            (
                                Some(cursor.read_length(length_size)?),
                                cursor.read_u32_le()?,
                            )
                        } else {
                            (None, 0)
                        };
                        return Ok(DirectBlockLocation {
                            address: block_address,
                            block_offset_in_heap: running_offset,
                            block_size,
                            filtered_size,
                            filter_mask,
                        });
                    }

                    // Need to recurse into a sub-indirect block.
                    let direct_count = self
                        .max_direct_block_rows_checked()?
                        .checked_mul(width)
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "fractal heap direct entry count overflows u64".into(),
                            )
                        })?;
                    let indirect_index =
                        entry_index.checked_sub(direct_count).ok_or_else(|| {
                            Error::InvalidData(
                                "fractal heap indirect entry precedes direct entries".into(),
                            )
                        })?;
                    let direct_entry_bytes = direct_count
                        .checked_mul(self.direct_block_entry_size(offset_size, length_size))
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "fractal heap direct entry table size overflows u64".into(),
                            )
                        })?;
                    let indirect_entry_offset = indirect_index
                        .checked_mul(u64::from(offset_size))
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "fractal heap indirect entry offset overflows u64".into(),
                            )
                        })?;
                    let entry_rel = iblock_header_size
                        .checked_add(direct_entry_bytes)
                        .and_then(|pos| pos.checked_add(indirect_entry_offset))
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "fractal heap indirect entry address overflows u64".into(),
                            )
                        })?;
                    let entry_rel_usize = usize::try_from(entry_rel).map_err(|_| {
                        Error::InvalidData(
                            "fractal heap indirect entry offset exceeds platform usize".into(),
                        )
                    })?;
                    let entry_bytes = entry_rel_usize
                        .checked_add(usize::from(offset_size))
                        .and_then(|end| block.as_ref().get(entry_rel_usize..end))
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "fractal heap indirect entry exceeds indirect block".into(),
                            )
                        })?;
                    let mut cursor = Cursor::new(entry_bytes);
                    let block_address = cursor.read_offset(offset_size)?;
                    if Cursor::is_undefined_offset(block_address, offset_size) {
                        return Err(Error::UndefinedAddress);
                    }
                    // Determine how many rows the sub-indirect has, and drop the
                    // parent buffer before recursing so deep chains do not hold
                    // ancestor buffers in memory.
                    let sub_rows = self.rows_for_block_size_checked(block_size)?;
                    drop(block);
                    let mut location = self.find_direct_block_via_indirect_with(
                        block_address,
                        heap_offset.saturating_sub(running_offset),
                        sub_rows,
                        depth_remaining.saturating_sub(1),
                        ctx,
                        load_block,
                    )?;
                    location.block_offset_in_heap = location
                        .block_offset_in_heap
                        .checked_add(running_offset)
                        .ok_or_else(|| {
                            Error::InvalidData("fractal heap block offset overflows u64".into())
                        })?;
                    return Ok(location);
                }
                running_offset = block_end;
            }
        }

        Err(Error::InvalidData(format!(
            "fractal heap offset {} not found in doubling table",
            heap_offset
        )))
    }

    fn enter_indirect_block(
        &self,
        indirect_address: u64,
        nrows: u16,
        depth_remaining: usize,
        visited: &mut HashSet<u64>,
    ) -> Result<()> {
        if depth_remaining == 0 {
            return Err(Error::InvalidData(
                "fractal heap indirect traversal exceeded recursion limit".into(),
            ));
        }
        if nrows > MAX_FRACTAL_HEAP_INDIRECT_ROWS {
            return Err(Error::InvalidData(format!(
                "fractal heap indirect block has {} rows, limit is {}",
                nrows, MAX_FRACTAL_HEAP_INDIRECT_ROWS
            )));
        }
        if !visited.insert(indirect_address) {
            return Err(Error::InvalidData(format!(
                "fractal heap indirect traversal revisits block at offset {:#x}",
                indirect_address
            )));
        }
        Ok(())
    }

    /// Compute the block size for a given row in the doubling table.
    fn block_size_for_row_checked(&self, row: u64) -> Result<u64> {
        if row == 0 {
            Ok(self.starting_block_size)
        } else {
            let shift = u32::try_from(row.saturating_sub(1))
                .map_err(|_| Error::InvalidData("fractal heap indirect row exceeds u32".into()))?;
            let factor = 1u64.checked_shl(shift).ok_or_else(|| {
                Error::InvalidData("fractal heap indirect row shift overflows u64".into())
            })?;
            self.starting_block_size.checked_mul(factor).ok_or_else(|| {
                Error::InvalidData("fractal heap indirect block size overflows u64".into())
            })
        }
    }

    /// Compute how many rows of the doubling table fit in a block of the
    /// given total size.
    fn rows_for_block_size_checked(&self, total_size: u64) -> Result<u16> {
        let mut rows = 0u16;
        let mut accum = 0u64;
        let width = u64::from(self.table_width);
        loop {
            if rows >= MAX_FRACTAL_HEAP_INDIRECT_ROWS {
                break;
            }
            let bs = self.block_size_for_row_checked(u64::from(rows))?;
            let row_total = bs.checked_mul(width).ok_or_else(|| {
                Error::InvalidData("fractal heap indirect row size overflows u64".into())
            })?;
            let next = accum.checked_add(row_total).ok_or_else(|| {
                Error::InvalidData("fractal heap indirect table size overflows u64".into())
            })?;
            if next > total_size {
                break;
            }
            accum = next;
            rows = rows.checked_add(1).ok_or_else(|| {
                Error::InvalidData("fractal heap indirect row count overflows u16".into())
            })?;
        }
        Ok(rows)
    }

    fn max_direct_block_rows_checked(&self) -> Result<u64> {
        let mut rows = 0u64;
        loop {
            if rows >= u64::from(MAX_FRACTAL_HEAP_INDIRECT_ROWS) {
                break;
            }
            if self.block_size_for_row_checked(rows)? > self.max_direct_block_size {
                break;
            }
            rows = rows.saturating_add(1);
        }
        Ok(rows)
    }

    fn direct_block_entry_size(&self, offset_size: u8, length_size: u8) -> u64 {
        let mut size = u64::from(offset_size);
        if self.io_filters_len > 0 {
            size = size
                .saturating_add(u64::from(length_size))
                .saturating_add(4);
        }
        size
    }

    /// Size in bytes of an unfiltered direct block header.
    fn direct_block_header_size(&self, offset_size: u8) -> usize {
        // Signature(4) + Version(1) + Heap header address(offset_size) +
        // Block offset within heap (max_heap_size bits, rounded up to bytes) +
        // optional Checksum(4).
        let offset_bytes = usize::from(self.max_heap_size).div_ceil(8);
        let checksum_bytes = if self.direct_blocks_are_checksummed() {
            4
        } else {
            0
        };
        (4 + 1usize)
            .saturating_add(usize::from(offset_size))
            .saturating_add(offset_bytes)
            .saturating_add(checksum_bytes)
    }

    fn direct_blocks_are_checksummed(&self) -> bool {
        self.flags & 0x02 != 0
    }

    fn direct_block_checksum_pos(&self, offset_size: u8) -> Option<usize> {
        self.direct_blocks_are_checksummed()
            .then(|| self.direct_block_header_size(offset_size).saturating_sub(4))
    }

    /// Size in bytes of an indirect block's fixed header: signature (4),
    /// version (1), heap header address and block offset within the heap.
    fn indirect_block_header_size(&self, offset_size: u8) -> u64 {
        u64::from(offset_size)
            .saturating_add(u64::from(self.max_heap_size).div_ceil(8))
            .saturating_add(5)
    }

    /// Total size in bytes of an indirect block with `nrows` rows, including
    /// its trailing checksum.
    fn indirect_block_len(&self, nrows: u16, offset_size: u8, length_size: u8) -> Result<u64> {
        let overflow =
            || Error::InvalidData("fractal heap indirect block size overflows u64".into());
        let width = u64::from(self.table_width);
        let rows = u64::from(nrows);
        let direct_rows = rows.min(self.max_direct_block_rows_checked()?);
        let indirect_rows = rows.saturating_sub(direct_rows);
        let direct_bytes = direct_rows
            .checked_mul(width)
            .and_then(|entries| {
                entries.checked_mul(self.direct_block_entry_size(offset_size, length_size))
            })
            .ok_or_else(overflow)?;
        let indirect_bytes = indirect_rows
            .checked_mul(width)
            .and_then(|entries| entries.checked_mul(u64::from(offset_size)))
            .ok_or_else(overflow)?;
        self.indirect_block_header_size(offset_size)
            .checked_add(direct_bytes)
            .and_then(|len| len.checked_add(indirect_bytes))
            .and_then(|len| len.checked_add(4))
            .ok_or_else(overflow)
    }

    fn indirect_block_len_usize(
        &self,
        nrows: u16,
        offset_size: u8,
        length_size: u8,
    ) -> Result<usize> {
        usize::try_from(self.indirect_block_len(nrows, offset_size, length_size)?).map_err(|_| {
            Error::InvalidData("fractal heap indirect block exceeds platform usize capacity".into())
        })
    }

    /// Verify an indirect block's version and its trailing Jenkins lookup3
    /// checksum, which covers every byte before the checksum field.
    fn verify_indirect_block_bytes(&self, block: &[u8]) -> Result<()> {
        let too_short = || Error::InvalidData("fractal heap indirect block is truncated".into());
        let version = block.get(4).copied().ok_or_else(too_short)?;
        if version != 0 {
            return Err(Error::UnsupportedFractalHeapVersion(version));
        }
        let checksum_pos = block.len().checked_sub(4).ok_or_else(too_short)?;
        let stored_checksum = block
            .get(checksum_pos..)
            .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
            .map(u32::from_le_bytes)
            .ok_or_else(too_short)?;
        let computed = jenkins_lookup3(block.get(..checksum_pos).ok_or_else(too_short)?);
        if computed != stored_checksum {
            return Err(Error::ChecksumMismatch {
                expected: stored_checksum,
                actual: computed,
            });
        }
        Ok(())
    }

    fn verify_direct_block_bytes(&self, block: &[u8], offset_size: u8) -> Result<()> {
        if block.len() < self.direct_block_header_size(offset_size) {
            return Err(Error::InvalidData(format!(
                "fractal heap direct block has {} bytes, expected at least {}",
                block.len(),
                self.direct_block_header_size(offset_size)
            )));
        }
        if block.get(..4) != Some(&_FHDB_SIGNATURE[..]) {
            return Err(Error::InvalidData(
                "invalid fractal heap direct block signature".into(),
            ));
        }
        let version = block
            .get(4)
            .copied()
            .ok_or_else(|| Error::InvalidData("fractal heap direct block is truncated".into()))?;
        if version != 0 {
            return Err(Error::UnsupportedFractalHeapVersion(version));
        }
        if let Some(checksum_pos) = self.direct_block_checksum_pos(offset_size) {
            let checksum_range = checksum_pos..checksum_pos.saturating_add(4);
            let stored_checksum = block
                .get(checksum_range.clone())
                .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
                .map(u32::from_le_bytes)
                .ok_or_else(|| {
                    Error::InvalidData("fractal heap direct block is truncated".into())
                })?;
            let mut checksum_data = block.to_vec();
            if let Some(field) = checksum_data.get_mut(checksum_range) {
                field.fill(0);
            }
            let computed = jenkins_lookup3(&checksum_data);
            if computed != stored_checksum {
                return Err(Error::ChecksumMismatch {
                    expected: stored_checksum,
                    actual: computed,
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeapIdKind {
    Managed,
    Huge,
    Tiny,
}

fn check_indirect_signature(sig: &[u8], indirect_address: u64) -> Result<()> {
    if sig != FHIB_SIGNATURE {
        return Err(Error::InvalidData(format!(
            "expected FHIB signature at offset {indirect_address:#x}, got {sig:?}"
        )));
    }
    Ok(())
}

fn bytes_needed_to_encode(value: u64) -> usize {
    if u8::try_from(value).is_ok() {
        1
    } else if u16::try_from(value).is_ok() {
        2
    } else if value <= 0x00FF_FFFF {
        3
    } else if u32::try_from(value).is_ok() {
        4
    } else if value <= 0x00FF_FFFF_FFFF {
        5
    } else if value <= 0x0000_FFFF_FFFF_FFFF {
        6
    } else if value <= 0x00FF_FFFF_FFFF_FFFF {
        7
    } else {
        8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{Storage, StorageBuffer};
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    fn base_heap() -> FractalHeap {
        FractalHeap {
            heap_id_len: 8,
            io_filters_len: 0,
            flags: 0x02,
            max_managed_object_size: 128,
            next_huge_id: 0,
            btree_huge_objects_address: u64::MAX,
            free_space_managed_address: 0,
            managed_space_amount: 0,
            managed_alloc_amount: 0,
            managed_iter_offset: 0,
            managed_objects_count: 0,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size: 256,
            max_direct_block_size: 4096,
            max_heap_size: 16,
            starting_row_root_indirect: 0,
            root_block_address: 0,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: Vec::new(),
        }
    }

    fn deflate_filter_info() -> Vec<u8> {
        let mut data = vec![0x02, 0x01];
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&6u32.to_le_bytes());
        data
    }

    fn zlib_compress(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    fn filtered_heap_with_info(filter_info: Vec<u8>) -> FractalHeap {
        let mut heap = base_heap();
        heap.io_filters_len = filter_info.len() as u16;
        heap.io_filter_info = filter_info;
        heap
    }

    fn direct_block_with_object(heap: &FractalHeap, block_size: usize, obj: &[u8]) -> Vec<u8> {
        let offset_size = 8;
        let mut block = vec![0u8; block_size];
        block[0..4].copy_from_slice(b"FHDB");
        block[4] = 0;
        let obj_offset = heap.direct_block_header_size(offset_size);
        block[obj_offset..obj_offset + obj.len()].copy_from_slice(obj);
        if let Some(checksum_pos) = heap.direct_block_checksum_pos(offset_size) {
            let mut checksum_data = block.clone();
            checksum_data[checksum_pos..checksum_pos + 4].fill(0);
            let checksum = jenkins_lookup3(&checksum_data);
            block[checksum_pos..checksum_pos + 4].copy_from_slice(&checksum.to_le_bytes());
        }
        block
    }

    /// Pad an indirect block body to its full size for `nrows` rows and append
    /// the trailing Jenkins lookup3 checksum over all preceding bytes.
    fn seal_indirect_block(heap: &FractalHeap, nrows: u16, mut body: Vec<u8>) -> Vec<u8> {
        let len = usize::try_from(heap.indirect_block_len(nrows, 8, 8).unwrap()).unwrap();
        assert!(body.len() <= len - 4);
        body.resize(len - 4, 0);
        let checksum = jenkins_lookup3(&body);
        body.extend_from_slice(&checksum.to_le_bytes());
        body
    }

    /// Build a heap with a single indirect root block and one direct entry.
    fn heap_with_indirect_root() -> (FractalHeap, Vec<u8>, u64) {
        let mut heap = base_heap();
        let indirect_address = 512u64;
        heap.root_block_address = indirect_address;
        heap.current_rows_in_root_indirect = 1;
        let header_size = heap.indirect_block_header_size(8) as usize;
        let mut body = vec![0u8; header_size + 8];
        body[0..4].copy_from_slice(b"FHIB");
        body[header_size..header_size + 8].copy_from_slice(&1024u64.to_le_bytes());
        let indirect = seal_indirect_block(&heap, 1, body);
        let mut file_data = vec![0u8; 512 + indirect.len()];
        file_data[512..].copy_from_slice(&indirect);
        (heap, file_data, indirect_address)
    }

    #[test]
    fn indirect_block_checksum_accepts_valid_and_rejects_bit_flip() {
        let (heap, file_data, _) = heap_with_indirect_root();
        let location = heap.find_direct_block(0, &file_data, 8, 8).unwrap();
        assert_eq!(location.address, 1024);
        let storage = crate::storage::BytesStorage::new(file_data.clone());
        assert_eq!(
            heap.find_direct_block_storage(0, &storage, 8, 8, None)
                .unwrap()
                .address,
            1024
        );

        // Flip one bit inside the checksummed range (a child address byte).
        let mut corrupted = file_data;
        let flip = 512 + heap.indirect_block_header_size(8) as usize;
        corrupted[flip] ^= 0x01;
        let err = heap.find_direct_block(0, &corrupted, 8, 8).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");
        let storage = crate::storage::BytesStorage::new(corrupted);
        let err = heap
            .find_direct_block_storage(0, &storage, 8, 8, None)
            .unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");
    }

    #[test]
    fn indirect_block_checksum_field_corruption_is_rejected() {
        let (heap, mut file_data, _) = heap_with_indirect_root();
        let last = file_data.len() - 1;
        file_data[last] ^= 0x80;
        let err = heap.find_direct_block(0, &file_data, 8, 8).unwrap_err();
        assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err:?}");
    }

    #[test]
    fn indirect_block_unsupported_version_is_rejected() {
        let (heap, mut file_data, _) = heap_with_indirect_root();
        file_data[512 + 4] = 1;
        let err = heap.find_direct_block(0, &file_data, 8, 8).unwrap_err();
        assert!(
            matches!(err, Error::UnsupportedFractalHeapVersion(1)),
            "{err:?}"
        );
    }

    #[test]
    fn indirect_block_truncated_by_file_end_is_rejected() {
        let (heap, mut file_data, _) = heap_with_indirect_root();
        file_data.truncate(file_data.len() - 2);
        let err = heap.find_direct_block(0, &file_data, 8, 8).unwrap_err();
        assert!(matches!(err, Error::OffsetOutOfBounds(_)), "{err:?}");
        let storage = crate::storage::BytesStorage::new(file_data);
        let err = heap
            .find_direct_block_storage(0, &storage, 8, 8, None)
            .unwrap_err();
        assert!(matches!(err, Error::UnexpectedEof { .. }), "{err:?}");
    }

    fn build_header_bytes(io_filter_info: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"FRHP");
        buf.push(0);
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&(io_filter_info.len() as u16).to_le_bytes());
        buf.push(0x02);
        buf.extend_from_slice(&128u32.to_le_bytes());
        // next huge id, huge btree address, free amount, free-space address,
        // managed space/alloc/iter/count, huge size/count, tiny size/count.
        for _ in 0..12 {
            buf.extend_from_slice(&0u64.to_le_bytes());
        }
        // The two offsets (btree and free-space addresses) are undefined.
        for field in [1usize, 3] {
            let at = 14 + field * 8;
            buf[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        }
        buf.extend_from_slice(&4u16.to_le_bytes()); // table width
        buf.extend_from_slice(&256u64.to_le_bytes()); // starting block size
        buf.extend_from_slice(&4096u64.to_le_bytes()); // max direct block size
        buf.extend_from_slice(&16u16.to_le_bytes()); // max heap size
        buf.extend_from_slice(&0u16.to_le_bytes()); // starting row
        buf.extend_from_slice(&1000u64.to_le_bytes()); // root block address
        buf.extend_from_slice(&0u16.to_le_bytes()); // current rows
        if !io_filter_info.is_empty() {
            buf.extend_from_slice(&77u64.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(io_filter_info);
        }
        let checksum = jenkins_lookup3(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    #[test]
    fn parse_at_storage_reads_header_larger_than_256_bytes() {
        let info = vec![0xAB; 400];
        let header = build_header_bytes(&info);
        assert!(header.len() > 256);
        let mut file_data = vec![0u8; 64];
        file_data.extend_from_slice(&header);
        let storage = crate::storage::BytesStorage::new(file_data);
        let heap = FractalHeap::parse_at_storage(&storage, 64, 8, 8).unwrap();
        assert_eq!(heap.io_filters_len, 400);
        assert_eq!(heap.io_filter_info, info);
        assert_eq!(heap.io_filter_size, Some(77));
        assert_eq!(heap.root_block_address, 1000);

        let plain = build_header_bytes(&[]);
        let storage = crate::storage::BytesStorage::new(plain);
        let heap = FractalHeap::parse_at_storage(&storage, 0, 8, 8).unwrap();
        assert_eq!(heap.io_filters_len, 0);
        assert!(heap.io_filter_info.is_empty());
    }

    #[test]
    fn parse_at_storage_rejects_truncated_header() {
        let mut header = build_header_bytes(&[0xAB; 400]);
        header.truncate(header.len() - 10);
        let storage = crate::storage::BytesStorage::new(header);
        assert!(FractalHeap::parse_at_storage(&storage, 0, 8, 8).is_err());
    }

    struct CountingStorage {
        data: Vec<u8>,
        reads: Arc<Mutex<Vec<(u64, usize)>>>,
    }

    impl Storage for CountingStorage {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
            self.reads.lock().unwrap().push((offset, len));
            let start = usize::try_from(offset).map_err(|_| Error::OffsetOutOfBounds(offset))?;
            let end = start
                .checked_add(len)
                .ok_or(Error::OffsetOutOfBounds(offset))?;
            if end > self.data.len() {
                return Err(Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: self.len().saturating_sub(offset),
                });
            }
            Ok(StorageBuffer::from_vec(self.data[start..end].to_vec()))
        }
    }

    #[test]
    fn block_size_for_row_scales_by_table_width() {
        let heap = FractalHeap {
            heap_id_len: 8,
            io_filters_len: 0,
            flags: 0x02,
            max_managed_object_size: 0,
            next_huge_id: 0,
            btree_huge_objects_address: 0,
            free_space_managed_address: 0,
            managed_space_amount: 0,
            managed_alloc_amount: 0,
            managed_iter_offset: 0,
            managed_objects_count: 0,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size: 256,
            max_direct_block_size: 4096,
            max_heap_size: 16,
            starting_row_root_indirect: 0,
            root_block_address: 0,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: Vec::new(),
        };

        assert_eq!(heap.block_size_for_row_checked(0).unwrap(), 256);
        assert_eq!(heap.block_size_for_row_checked(1).unwrap(), 256); // 256 * 2^0
        assert_eq!(heap.block_size_for_row_checked(2).unwrap(), 512); // 256 * 2^1
        assert_eq!(heap.block_size_for_row_checked(3).unwrap(), 1024); // 256 * 2^2
    }

    #[test]
    fn find_direct_block_rejects_indirect_row_count_above_limit() {
        let mut heap = base_heap();
        heap.root_block_address = 0;
        heap.current_rows_in_root_indirect = MAX_FRACTAL_HEAP_INDIRECT_ROWS + 1;

        let err = heap.find_direct_block(0, &[], 8, 8).unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(ref message) if message.contains("limit")),
            "{err:?}"
        );

        let storage = crate::storage::BytesStorage::new(Vec::new());
        let err = heap
            .find_direct_block_storage(0, &storage, 8, 8, None)
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(ref message) if message.contains("limit")),
            "{err:?}"
        );
    }

    #[test]
    fn find_direct_block_rejects_cyclic_indirect_block() {
        let mut heap = base_heap();
        let indirect_address = 512u64;
        heap.table_width = 1;
        heap.starting_block_size = 256;
        heap.max_direct_block_size = 256;
        heap.max_heap_size = 64;
        heap.root_block_address = indirect_address;
        heap.current_rows_in_root_indirect = 3;

        let offset_size = 8u8;
        let length_size = 8u8;
        let offset_bytes = usize::from(heap.max_heap_size).div_ceil(8);
        let iblock_header_size = 4 + 1 + usize::from(offset_size) + offset_bytes;
        let direct_count = usize::try_from(
            heap.max_direct_block_rows_checked().unwrap() * u64::from(heap.table_width),
        )
        .unwrap();
        let direct_entry_size =
            usize::try_from(heap.direct_block_entry_size(offset_size, length_size)).unwrap();
        let indirect_entry_pos = iblock_header_size + direct_count * direct_entry_size;
        let mut indirect = vec![0u8; indirect_entry_pos + usize::from(offset_size)];
        indirect[0..4].copy_from_slice(b"FHIB");
        indirect[4] = 0;
        indirect[indirect_entry_pos..indirect_entry_pos + usize::from(offset_size)]
            .copy_from_slice(&indirect_address.to_le_bytes());

        let indirect = seal_indirect_block(&heap, 3, indirect);
        let mut file_data = vec![0u8; indirect_address as usize + indirect.len()];
        file_data[indirect_address as usize..indirect_address as usize + indirect.len()]
            .copy_from_slice(&indirect);

        let err = heap
            .find_direct_block(600, &file_data, offset_size, length_size)
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(ref message) if message.contains("revisits block")),
            "{err:?}"
        );

        let storage = crate::storage::BytesStorage::new(file_data);
        let err = heap
            .find_direct_block_storage(600, &storage, offset_size, length_size, None)
            .unwrap_err();
        assert!(
            matches!(err, Error::InvalidData(ref message) if message.contains("revisits block")),
            "{err:?}"
        );
    }

    #[test]
    fn get_tiny_object() {
        let heap = base_heap();
        let heap_id = [0x20 | 3, b't', b'i', b'n', b'y'];
        let result = heap.get_object(&heap_id, &[], 8, 8).unwrap();
        assert_eq!(result, b"tiny");
    }

    #[test]
    fn get_huge_direct_object() {
        let heap = base_heap();
        let mut file_data = vec![0u8; 128];
        file_data[64..68].copy_from_slice(b"huge");

        let mut heap_id = Vec::new();
        heap_id.push(0x10);
        heap_id.extend_from_slice(&64u64.to_le_bytes());
        heap_id.extend_from_slice(&4u64.to_le_bytes());

        let result = heap.get_object(&heap_id, &file_data, 8, 8).unwrap();
        assert_eq!(result, b"huge");
    }

    #[test]
    fn get_filtered_huge_direct_object() {
        let heap = filtered_heap_with_info(deflate_filter_info());
        let payload = b"filtered huge payload";
        let compressed = zlib_compress(payload);
        let address = 64u64;
        let mut file_data = vec![0u8; address as usize + compressed.len()];
        file_data[address as usize..].copy_from_slice(&compressed);

        let mut heap_id = Vec::new();
        heap_id.push(0x10);
        heap_id.extend_from_slice(&address.to_le_bytes());
        heap_id.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        heap_id.extend_from_slice(&0u32.to_le_bytes());
        heap_id.extend_from_slice(&(payload.len() as u64).to_le_bytes());

        let result = heap.get_object(&heap_id, &file_data, 8, 8).unwrap();
        assert_eq!(result, payload);
    }

    #[test]
    fn get_filtered_managed_object_direct_root() {
        let mut heap = filtered_heap_with_info(deflate_filter_info());
        let block_address = 1000u64;
        let obj_data = b"filtered managed";
        let block = direct_block_with_object(&heap, heap.starting_block_size as usize, obj_data);
        let compressed = zlib_compress(&block);
        heap.root_block_address = block_address;
        heap.io_filter_size = Some(compressed.len() as u64);
        heap.io_filter_mask = Some(0);

        let file_size = block_address as usize + compressed.len();
        let mut file_data = vec![0u8; file_size];
        file_data[block_address as usize..].copy_from_slice(&compressed);

        let obj_offset = heap.direct_block_header_size(8) as u16;
        let mut heap_id = vec![0x00];
        heap_id.extend_from_slice(&obj_offset.to_le_bytes());
        heap_id.push(obj_data.len() as u8);

        let result = heap.get_object(&heap_id, &file_data, 8, 8).unwrap();
        assert_eq!(result, obj_data);
    }

    #[test]
    fn get_filtered_managed_object_from_indirect_block() {
        let mut heap = filtered_heap_with_info(deflate_filter_info());
        let indirect_address = 512u64;
        let block_address = 1000u64;
        let obj_data = b"filtered child";
        let block = direct_block_with_object(&heap, heap.starting_block_size as usize, obj_data);
        let compressed = zlib_compress(&block);

        heap.root_block_address = indirect_address;
        heap.current_rows_in_root_indirect = 1;

        let offset_bytes = usize::from(heap.max_heap_size).div_ceil(8);
        let iblock_header_size = 4 + 1 + 8 + offset_bytes;
        let direct_entry_size = 8 + 8 + 4;
        let mut indirect = vec![0u8; iblock_header_size + direct_entry_size * 4];
        indirect[0..4].copy_from_slice(b"FHIB");
        indirect[4] = 0;
        let entry_pos = iblock_header_size;
        indirect[entry_pos..entry_pos + 8].copy_from_slice(&block_address.to_le_bytes());
        indirect[entry_pos + 8..entry_pos + 16]
            .copy_from_slice(&(compressed.len() as u64).to_le_bytes());
        indirect[entry_pos + 16..entry_pos + 20].copy_from_slice(&0u32.to_le_bytes());
        let indirect = seal_indirect_block(&heap, 1, indirect);

        let file_size = block_address as usize + compressed.len();
        let mut file_data = vec![0u8; file_size];
        file_data[indirect_address as usize..indirect_address as usize + indirect.len()]
            .copy_from_slice(&indirect);
        file_data[block_address as usize..].copy_from_slice(&compressed);
        let storage = crate::storage::BytesStorage::new(file_data);

        let obj_offset = heap.direct_block_header_size(8) as u16;
        let mut heap_id = vec![0x00];
        heap_id.extend_from_slice(&obj_offset.to_le_bytes());
        heap_id.push(obj_data.len() as u8);

        let result = heap.get_object_storage(&heap_id, &storage, 8, 8).unwrap();
        assert_eq!(result, obj_data);
    }

    #[test]
    fn direct_block_header_size_includes_optional_fields() {
        let heap = FractalHeap {
            heap_id_len: 8,
            io_filters_len: 0,
            flags: 0x02,
            max_managed_object_size: 0,
            next_huge_id: 0,
            btree_huge_objects_address: 0,
            free_space_managed_address: 0,
            managed_space_amount: 0,
            managed_alloc_amount: 0,
            managed_iter_offset: 0,
            managed_objects_count: 0,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size: 256,
            max_direct_block_size: 4096,
            max_heap_size: 16,
            starting_row_root_indirect: 0,
            root_block_address: 0,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: Vec::new(),
        };

        // sig(4) + ver(1) + addr(8) + offset_bytes(2) + checksum(4) = 19
        assert_eq!(heap.direct_block_header_size(8), 19);

        // With 4-byte offsets: sig(4) + ver(1) + addr(4) + offset_bytes(2) + checksum(4) = 15
        assert_eq!(heap.direct_block_header_size(4), 15);
    }

    #[test]
    fn get_managed_object_direct_root() {
        // Set up a fractal heap where the root is a direct block.
        let offset_size: u8 = 8;
        let max_heap_size: u16 = 16;
        let starting_block_size: u64 = 256;

        // Direct block header size: sig(4) + ver(1) + addr(8) + offset_bytes(2) + checksum(4) = 19
        // (no I/O filters => checksum present)
        let db_header_size = 19usize;

        // Place the direct block at file offset 1000.
        let block_address: u64 = 1000;

        let heap = FractalHeap {
            heap_id_len: 8,
            io_filters_len: 0,
            flags: 0x02,
            max_managed_object_size: 128,
            next_huge_id: 0,
            btree_huge_objects_address: u64::MAX,
            free_space_managed_address: 0,
            managed_space_amount: starting_block_size,
            managed_alloc_amount: starting_block_size,
            managed_iter_offset: 0,
            managed_objects_count: 1,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size,
            max_direct_block_size: 4096,
            max_heap_size,
            starting_row_root_indirect: 0,
            root_block_address: block_address,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: Vec::new(),
        };

        // Build file data with the direct block.
        let file_size = block_address as usize + starting_block_size as usize + 100;
        let mut file_data = vec![0u8; file_size];

        // Write direct block header at block_address.
        let ba = block_address as usize;
        file_data[ba..ba + 4].copy_from_slice(b"FHDB");
        file_data[ba + 4] = 0; // version
                               // heap header address (8 bytes) — doesn't matter for this test
                               // block offset (2 bytes) — 0

        // Write object data at its direct-block offset, after the block header.
        let obj_data = b"test object data";
        let obj_start = ba + db_header_size;
        file_data[obj_start..obj_start + obj_data.len()].copy_from_slice(obj_data);
        let checksum_pos = ba + db_header_size - 4;
        let mut checksum_data = file_data[ba..ba + starting_block_size as usize].to_vec();
        checksum_data[checksum_pos - ba..checksum_pos - ba + 4].fill(0);
        let checksum = jenkins_lookup3(&checksum_data);
        file_data[checksum_pos..checksum_pos + 4].copy_from_slice(&checksum.to_le_bytes());

        // Build heap ID for managed object at its direct-block offset, length=16.
        // Type nibble = 0, offset = direct block header size (16 bits), length = 16.
        let heap_id = [0x00, db_header_size as u8, 0x00, 0x10];

        let result = heap
            .get_managed_object(&heap_id, &file_data, offset_size, 8)
            .unwrap();
        assert_eq!(result, obj_data);
    }

    #[test]
    fn get_object_storage_cached_reads_direct_block_once() {
        let offset_size: u8 = 8;
        let max_heap_size: u16 = 16;
        let starting_block_size: u64 = 256;
        let db_header_size = 19usize;
        let block_address: u64 = 1000;

        let heap = FractalHeap {
            heap_id_len: 8,
            io_filters_len: 0,
            flags: 0x02,
            max_managed_object_size: 128,
            next_huge_id: 0,
            btree_huge_objects_address: u64::MAX,
            free_space_managed_address: 0,
            managed_space_amount: starting_block_size,
            managed_alloc_amount: starting_block_size,
            managed_iter_offset: 0,
            managed_objects_count: 2,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size,
            max_direct_block_size: 4096,
            max_heap_size,
            starting_row_root_indirect: 0,
            root_block_address: block_address,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: Vec::new(),
        };

        let file_size = block_address as usize + starting_block_size as usize;
        let mut file_data = vec![0u8; file_size];
        let ba = block_address as usize;
        file_data[ba..ba + 4].copy_from_slice(b"FHDB");
        file_data[ba + 4] = 0;

        let obj1_offset = db_header_size;
        let obj2_offset = db_header_size + 16;
        file_data[ba + obj1_offset..ba + obj1_offset + 4].copy_from_slice(b"one!");
        file_data[ba + obj2_offset..ba + obj2_offset + 4].copy_from_slice(b"two!");

        let checksum_pos = ba + db_header_size - 4;
        let mut checksum_data = file_data[ba..ba + starting_block_size as usize].to_vec();
        checksum_data[checksum_pos - ba..checksum_pos - ba + 4].fill(0);
        let checksum = jenkins_lookup3(&checksum_data);
        file_data[checksum_pos..checksum_pos + 4].copy_from_slice(&checksum.to_le_bytes());

        let reads = Arc::new(Mutex::new(Vec::new()));
        let storage = CountingStorage {
            data: file_data,
            reads: reads.clone(),
        };
        let mut cache = FractalHeapDirectBlockCache::default();
        let heap_id1 = [0x00, obj1_offset as u8, 0x00, 0x04];
        let heap_id2 = [0x00, obj2_offset as u8, 0x00, 0x04];

        assert_eq!(
            heap.get_object_storage_cached(&heap_id1, &storage, offset_size, 8, &mut cache)
                .unwrap(),
            b"one!"
        );
        assert_eq!(
            heap.get_object_storage_cached(&heap_id2, &storage, offset_size, 8, &mut cache)
                .unwrap(),
            b"two!"
        );

        let direct_block_reads = reads
            .lock()
            .unwrap()
            .iter()
            .filter(|&&(offset, len)| {
                offset == block_address && len == starting_block_size as usize
            })
            .count();
        assert_eq!(direct_block_reads, 1);
    }

    fn build_direct_block_at(
        heap: &FractalHeap,
        block_size: usize,
        block_offset_in_heap: u64,
        obj_offset_in_block: usize,
        obj: &[u8],
    ) -> Vec<u8> {
        let offset_size = 8u8;
        let mut block = vec![0u8; block_size];
        block[0..4].copy_from_slice(b"FHDB");
        block[4] = 0;
        let offset_bytes = usize::from(heap.max_heap_size).div_ceil(8);
        let offset_pos = 5 + usize::from(offset_size);
        let encoded_offset = block_offset_in_heap.to_le_bytes();
        block[offset_pos..offset_pos + offset_bytes]
            .copy_from_slice(&encoded_offset[..offset_bytes]);
        block[obj_offset_in_block..obj_offset_in_block + obj.len()].copy_from_slice(obj);
        if let Some(checksum_pos) = heap.direct_block_checksum_pos(offset_size) {
            let mut checksum_data = block.clone();
            checksum_data[checksum_pos..checksum_pos + 4].fill(0);
            let checksum = jenkins_lookup3(&checksum_data);
            block[checksum_pos..checksum_pos + 4].copy_from_slice(&checksum.to_le_bytes());
        }
        block
    }

    fn encode_managed_id(
        max_heap_size: u16,
        offset: u64,
        len: u64,
        length_bytes: usize,
    ) -> Vec<u8> {
        let offset_bytes = usize::from(max_heap_size).div_ceil(8).max(1);
        let mut id = vec![0u8; 1 + offset_bytes + length_bytes];
        id[0] = 0x00;
        let off_le = offset.to_le_bytes();
        id[1..1 + offset_bytes].copy_from_slice(&off_le[..offset_bytes]);
        let len_le = len.to_le_bytes();
        id[1 + offset_bytes..].copy_from_slice(&len_le[..length_bytes]);
        id
    }

    #[test]
    fn child_indirect_blocks_return_objects_across_multiple_depths() {
        // table_width=2, starting_block_size=256, max_direct_block_size=512:
        // Row 0: 2 x 256  (direct, offsets 0..512)
        // Row 1: 2 x 256  (direct, offsets 512..1024)
        // Row 2: 2 x 512  (direct, offsets 1024..2048)
        // Row 3: 2 x 1024 (child indirect, sub_rows=2, offsets 2048..4096)
        // Row 4: 2 x 2048 (child indirect, sub_rows=3, offsets 4096..8192)
        // Row 5: 2 x 4096 (child indirect, sub_rows=4, offsets 8192..16384)
        let offset_size = 8u8;
        let length_size = 8u8;
        for filtered in [false, true] {
            let mut heap = if filtered {
                filtered_heap_with_info(deflate_filter_info())
            } else {
                base_heap()
            };
            heap.table_width = 2;
            heap.starting_block_size = 256;
            heap.max_direct_block_size = 512;
            heap.max_heap_size = 24;
            heap.max_managed_object_size = 128;
            heap.current_rows_in_root_indirect = 6;
            heap.root_block_address = 128;

            let iblock_hdr = heap.indirect_block_header_size(offset_size) as usize;
            let direct_entry_size = heap.direct_block_entry_size(offset_size, length_size) as usize;
            let root_rows = 6u16;
            let child_l1_rows = heap.rows_for_block_size_checked(1024).unwrap();
            let child_l2_rows = heap.rows_for_block_size_checked(4096).unwrap();
            let grand_rows = heap.rows_for_block_size_checked(1024).unwrap();
            assert_eq!(child_l1_rows, 2);
            assert_eq!(child_l2_rows, 4);
            assert_eq!(grand_rows, 2);

            let root_len = heap
                .indirect_block_len_usize(root_rows, offset_size, length_size)
                .unwrap();
            let child_l1_len = heap
                .indirect_block_len_usize(child_l1_rows, offset_size, length_size)
                .unwrap();
            let child_l2_len = heap
                .indirect_block_len_usize(child_l2_rows, offset_size, length_size)
                .unwrap();
            let grand_len = heap
                .indirect_block_len_usize(grand_rows, offset_size, length_size)
                .unwrap();

            let root_addr = 128u64;
            let child_l1_addr = root_addr + root_len as u64 + 32;
            let child_l1_db_addr = child_l1_addr + child_l1_len as u64 + 32;
            let child_l2_addr = child_l1_db_addr + 512;
            let grand_addr = child_l2_addr + child_l2_len as u64 + 32;
            let grand_db_addr = grand_addr + grand_len as u64 + 32;

            let obj_offset_in_block = heap.direct_block_header_size(offset_size) + 12;
            let payload_l1 = b"depth-one child indirect payload";
            let payload_l2 = b"depth-two grandchild indirect payload";

            // Heap offset inside child_l1 (row 3 col 1 -> base 2048+1024=3072, child row 1 col 0 -> +512).
            let l1_heap_base = 3072u64 + 512;
            let l1_raw =
                build_direct_block_at(&heap, 256, l1_heap_base, obj_offset_in_block, payload_l1);
            let l1_stored = if filtered {
                zlib_compress(&l1_raw)
            } else {
                l1_raw
            };

            // Heap offset inside grand indirect block under child_l2 (row 5 col 0 -> base 8192,
            // child_l2 row 3 col 0 -> +2048, grand row 0 col 1 -> +256 => 10496).
            let l2_heap_base = 8192u64 + 2048 + 256;
            let l2_raw =
                build_direct_block_at(&heap, 256, l2_heap_base, obj_offset_in_block, payload_l2);
            let l2_stored = if filtered {
                zlib_compress(&l2_raw)
            } else {
                l2_raw
            };

            let mut file_data = vec![0u8; grand_db_addr as usize + 512];
            let write_iblock = |buf: &mut [u8],
                                addr: u64,
                                nrows: u16,
                                direct_entries: &[(usize, u64, u64)],
                                indirect_entries: &[(usize, u64)]| {
                let mut block = vec![
                    0u8;
                    heap.indirect_block_len_usize(nrows, offset_size, length_size)
                        .unwrap()
                ];
                block[0..4].copy_from_slice(b"FHIB");
                block[4] = 0;
                for &(slot, target, stored_len) in direct_entries {
                    let pos = iblock_hdr + slot * direct_entry_size;
                    block[pos..pos + 8].copy_from_slice(&target.to_le_bytes());
                    if filtered {
                        block[pos + 8..pos + 16].copy_from_slice(&stored_len.to_le_bytes());
                        block[pos + 16..pos + 20].copy_from_slice(&0u32.to_le_bytes());
                    }
                }
                let direct_count = heap.max_direct_block_rows_checked().unwrap() as usize
                    * usize::from(heap.table_width);
                let indirect_base = iblock_hdr + direct_count * direct_entry_size;
                for &(slot, target) in indirect_entries {
                    let pos = indirect_base + slot * 8;
                    block[pos..pos + 8].copy_from_slice(&target.to_le_bytes());
                }
                let csum_pos = block.len() - 4;
                let csum = jenkins_lookup3(&block[..csum_pos]);
                block[csum_pos..].copy_from_slice(&csum.to_le_bytes());
                let start = addr as usize;
                buf[start..start + block.len()].copy_from_slice(&block);
            };

            // Root: indirect slot 1 -> child_l1 (row 3 col 1), indirect slot 4 -> child_l2 (row 5 col 0).
            write_iblock(
                &mut file_data,
                root_addr,
                root_rows,
                &[],
                &[(1, child_l1_addr), (4, child_l2_addr)],
            );
            // child_l1: row 1 col 0 is direct slot 2.
            write_iblock(
                &mut file_data,
                child_l1_addr,
                child_l1_rows,
                &[(2, child_l1_db_addr, l1_stored.len() as u64)],
                &[],
            );
            file_data[child_l1_db_addr as usize..child_l1_db_addr as usize + l1_stored.len()]
                .copy_from_slice(&l1_stored);

            // child_l2: row 3 col 0 is indirect slot 0 -> grand.
            write_iblock(
                &mut file_data,
                child_l2_addr,
                child_l2_rows,
                &[],
                &[(0, grand_addr)],
            );
            // grand: row 0 col 1 is direct slot 1.
            write_iblock(
                &mut file_data,
                grand_addr,
                grand_rows,
                &[(1, grand_db_addr, l2_stored.len() as u64)],
                &[],
            );
            file_data[grand_db_addr as usize..grand_db_addr as usize + l2_stored.len()]
                .copy_from_slice(&l2_stored);

            let id_l1 = encode_managed_id(
                heap.max_heap_size,
                l1_heap_base + obj_offset_in_block as u64,
                payload_l1.len() as u64,
                1,
            );
            let id_l2 = encode_managed_id(
                heap.max_heap_size,
                l2_heap_base + obj_offset_in_block as u64,
                payload_l2.len() as u64,
                1,
            );

            assert_eq!(
                heap.get_managed_object(&id_l1, &file_data, offset_size, length_size)
                    .unwrap(),
                payload_l1
            );
            assert_eq!(
                heap.get_managed_object(&id_l2, &file_data, offset_size, length_size)
                    .unwrap(),
                payload_l2
            );

            let reads = Arc::new(Mutex::new(Vec::new()));
            let storage = CountingStorage {
                data: file_data,
                reads,
            };
            let mut cache = FractalHeapDirectBlockCache::default();
            assert_eq!(
                heap.get_object_storage_cached(
                    &id_l1,
                    &storage,
                    offset_size,
                    length_size,
                    &mut cache
                )
                .unwrap(),
                payload_l1
            );
            assert_eq!(
                heap.get_object_storage_cached(
                    &id_l2,
                    &storage,
                    offset_size,
                    length_size,
                    &mut cache
                )
                .unwrap(),
                payload_l2
            );
        }
    }

    #[test]
    fn find_direct_block_slice_and_storage_match_for_filtered_and_multi_depth_indirect_blocks() {
        let offset_size = 8u8;
        let length_size = 8u8;
        for filtered in [false, true] {
            let mut heap = if filtered {
                filtered_heap_with_info(deflate_filter_info())
            } else {
                base_heap()
            };
            heap.table_width = 2;
            heap.starting_block_size = 256;
            heap.max_direct_block_size = 512;
            heap.max_heap_size = 24;
            heap.max_managed_object_size = 128;
            heap.current_rows_in_root_indirect = 6;
            heap.root_block_address = 128;

            let iblock_hdr = heap.indirect_block_header_size(offset_size) as usize;
            let direct_entry_size = heap.direct_block_entry_size(offset_size, length_size) as usize;
            let root_rows = 6u16;
            let child_l1_rows = heap.rows_for_block_size_checked(1024).unwrap();
            let child_l2_rows = heap.rows_for_block_size_checked(4096).unwrap();
            let grand_rows = heap.rows_for_block_size_checked(1024).unwrap();

            let root_len = heap
                .indirect_block_len_usize(root_rows, offset_size, length_size)
                .unwrap();
            let child_l1_len = heap
                .indirect_block_len_usize(child_l1_rows, offset_size, length_size)
                .unwrap();
            let child_l2_len = heap
                .indirect_block_len_usize(child_l2_rows, offset_size, length_size)
                .unwrap();
            let grand_len = heap
                .indirect_block_len_usize(grand_rows, offset_size, length_size)
                .unwrap();

            let root_addr = 128u64;
            let root_db_addr = root_addr + root_len as u64 + 32;
            let child_l1_addr = root_db_addr + 64;
            let child_l1_db_addr = child_l1_addr + child_l1_len as u64 + 32;
            let child_l2_addr = child_l1_db_addr + 64;
            let grand_addr = child_l2_addr + child_l2_len as u64 + 32;
            let grand_db_addr = grand_addr + grand_len as u64 + 32;

            let mut file_data = vec![0u8; grand_db_addr as usize + 64];
            let write_iblock = |buf: &mut [u8],
                                addr: u64,
                                nrows: u16,
                                direct_entries: &[(usize, u64, u64, u32)],
                                indirect_entries: &[(usize, u64)]| {
                let mut block = vec![
                    0u8;
                    heap.indirect_block_len_usize(nrows, offset_size, length_size)
                        .unwrap()
                ];
                block[0..4].copy_from_slice(b"FHIB");
                block[4] = 0;
                for &(slot, target, stored_len, mask) in direct_entries {
                    let pos = iblock_hdr + slot * direct_entry_size;
                    block[pos..pos + 8].copy_from_slice(&target.to_le_bytes());
                    if filtered {
                        block[pos + 8..pos + 16].copy_from_slice(&stored_len.to_le_bytes());
                        block[pos + 16..pos + 20].copy_from_slice(&mask.to_le_bytes());
                    }
                }
                let direct_count = heap.max_direct_block_rows_checked().unwrap() as usize
                    * usize::from(heap.table_width);
                let indirect_base = iblock_hdr + direct_count * direct_entry_size;
                for &(slot, target) in indirect_entries {
                    let pos = indirect_base + slot * 8;
                    block[pos..pos + 8].copy_from_slice(&target.to_le_bytes());
                }
                let csum_pos = block.len() - 4;
                let csum = jenkins_lookup3(&block[..csum_pos]);
                block[csum_pos..].copy_from_slice(&csum.to_le_bytes());
                let start = addr as usize;
                buf[start..start + block.len()].copy_from_slice(&block);
            };

            // Root: direct slot 4 (row 2 col 0, offset 1024..1536),
            // indirect slot 1 -> child_l1 (row 3 col 1), indirect slot 4 -> child_l2 (row 5 col 0).
            write_iblock(
                &mut file_data,
                root_addr,
                root_rows,
                &[(4, root_db_addr, 177, 0x01)],
                &[(1, child_l1_addr), (4, child_l2_addr)],
            );
            // child_l1: row 1 col 0 is direct slot 2 (offset 3072 + 512 = 3584).
            write_iblock(
                &mut file_data,
                child_l1_addr,
                child_l1_rows,
                &[(2, child_l1_db_addr, 111, 0x02)],
                &[],
            );
            // child_l2: row 3 col 0 is indirect slot 0 -> grand.
            write_iblock(
                &mut file_data,
                child_l2_addr,
                child_l2_rows,
                &[],
                &[(0, grand_addr)],
            );
            // grand: row 0 col 1 is direct slot 1 (offset 8192 + 2048 + 256 = 10496).
            write_iblock(
                &mut file_data,
                grand_addr,
                grand_rows,
                &[(1, grand_db_addr, 99, 0x04)],
                &[],
            );

            let reads = Arc::new(Mutex::new(Vec::new()));
            let storage = CountingStorage {
                data: file_data.clone(),
                reads: Arc::clone(&reads),
            };

            let cases = [
                (
                    1024u64 + 17,
                    DirectBlockLocation {
                        address: root_db_addr,
                        block_offset_in_heap: 1024,
                        block_size: 512,
                        filtered_size: filtered.then_some(177),
                        filter_mask: if filtered { 0x01 } else { 0 },
                    },
                    2usize,
                ),
                (
                    3584u64 + 19,
                    DirectBlockLocation {
                        address: child_l1_db_addr,
                        block_offset_in_heap: 3584,
                        block_size: 256,
                        filtered_size: filtered.then_some(111),
                        filter_mask: if filtered { 0x02 } else { 0 },
                    },
                    4usize,
                ),
                (
                    10496u64 + 23,
                    DirectBlockLocation {
                        address: grand_db_addr,
                        block_offset_in_heap: 10496,
                        block_size: 256,
                        filtered_size: filtered.then_some(99),
                        filter_mask: if filtered { 0x04 } else { 0 },
                    },
                    6usize,
                ),
            ];

            for (heap_offset, expected, expected_storage_reads) in cases {
                reads.lock().unwrap().clear();
                let from_slice = heap
                    .find_direct_block(heap_offset, &file_data, offset_size, length_size)
                    .unwrap();
                let from_storage = heap
                    .find_direct_block_storage(
                        heap_offset,
                        &storage,
                        offset_size,
                        length_size,
                        None,
                    )
                    .unwrap();
                assert_eq!(from_slice, expected);
                assert_eq!(from_storage, from_slice);
                // Each indirect block performs only the 4-byte signature read
                // and full block read; entries are decoded from the verified buffer.
                assert_eq!(reads.lock().unwrap().len(), expected_storage_reads);
            }
        }
    }

    #[test]
    fn apply_heap_filters_enforces_security_limits() {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        let plain = vec![0u8; 4096];
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::best());
        enc.write_all(&plain).unwrap();
        let compressed = enc.finish().unwrap();

        // Build a minimal v1 filter pipeline message containing deflate (id = 1).
        let mut pipeline = Vec::new();
        pipeline.push(2); // version
        pipeline.push(1); // 1 filter
        pipeline.extend_from_slice(&1u16.to_le_bytes()); // FILTER_DEFLATE
        pipeline.extend_from_slice(&0u16.to_le_bytes()); // flags
        pipeline.extend_from_slice(&0u16.to_le_bytes()); // num_client_data

        let heap = FractalHeap {
            heap_id_len: 8,
            io_filters_len: pipeline.len() as u16,
            flags: 0,
            max_managed_object_size: 4096,
            next_huge_id: 0,
            btree_huge_objects_address: u64::MAX,
            free_space_managed_address: u64::MAX,
            managed_space_amount: 0,
            managed_alloc_amount: 0,
            managed_iter_offset: 0,
            managed_objects_count: 0,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size: 4096,
            max_direct_block_size: 4096,
            max_heap_size: 32,
            starting_row_root_indirect: 0,
            root_block_address: u64::MAX,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: pipeline,
        };

        let ratio_limits = SecurityLimits::untrusted().with_max_filter_expansion_ratio(4);
        let state = SecurityState::new();
        let err = heap.apply_heap_filters(
            &compressed,
            0,
            plain.len() as u64,
            "test filtered block",
            None,
            Some((&ratio_limits, &state)),
        );
        assert!(err.is_err());

        let alloc_limits = SecurityLimits::untrusted().with_max_total_alloc_bytes(1024);
        let alloc_state = SecurityState::new();
        let err = heap.apply_heap_filters(
            &compressed,
            0,
            plain.len() as u64,
            "test filtered block",
            None,
            Some((&alloc_limits, &alloc_state)),
        );
        assert!(matches!(err, Err(Error::ResourceLimit(_))));

        // In-memory direct block and huge object paths must also honor security limits.
        let loc = DirectBlockLocation {
            address: 0,
            block_size: plain.len() as u64,
            block_offset_in_heap: 0,
            filtered_size: Some(compressed.len() as u64),
            filter_mask: 0,
        };
        let direct_state = SecurityState::new();
        assert!(heap
            .load_direct_block(&compressed, loc, None, Some((&ratio_limits, &direct_state)))
            .is_err());
        let huge_loc = HugeObjectLocation {
            address: 0,
            disk_length: compressed.len() as u64,
            memory_length: Some(plain.len() as u64),
            filter_mask: 0,
        };
        let huge_state = SecurityState::new();
        assert!(matches!(
            heap.decode_huge_object_bytes(
                &compressed,
                huge_loc,
                None,
                Some((&alloc_limits, &huge_state)),
            ),
            Err(Error::ResourceLimit(_))
        ));
    }

    #[test]
    fn get_huge_object_storage_enforces_limit_and_indirect_key_len() {
        use crate::storage::RangeRequestStorage;
        use std::sync::atomic::{AtomicBool, Ordering};

        let called = Arc::new(AtomicBool::new(false));
        let called_cb = Arc::clone(&called);
        let storage = RangeRequestStorage::new(1 << 30, move |_off, len| {
            if len > (64 << 20) {
                called_cb.store(true, Ordering::SeqCst);
            }
            Ok(vec![0u8; len.min(64)])
        });
        let heap = FractalHeap {
            heap_id_len: 17,
            io_filters_len: 0,
            flags: 0,
            max_managed_object_size: 4096,
            next_huge_id: 0,
            btree_huge_objects_address: u64::MAX,
            free_space_managed_address: u64::MAX,
            managed_space_amount: 0,
            managed_alloc_amount: 0,
            managed_iter_offset: 0,
            managed_objects_count: 0,
            huge_objects_size: 0,
            huge_objects_count: 0,
            tiny_objects_size: 0,
            tiny_objects_count: 0,
            table_width: 4,
            starting_block_size: 4096,
            max_direct_block_size: 4096,
            max_heap_size: 32,
            starting_row_root_indirect: 0,
            root_block_address: u64::MAX,
            current_rows_in_root_indirect: 0,
            io_filter_size: None,
            io_filter_mask: None,
            io_filter_info: Vec::new(),
        };
        // Direct huge object ID: flag=0x10 (huge), addr=0, disk_length=256 MiB.
        let mut huge_id = vec![0x10u8];
        huge_id.extend_from_slice(&0u64.to_le_bytes());
        huge_id.extend_from_slice(&(256u64 << 20).to_le_bytes());
        let err = heap
            .get_object_storage(&huge_id, &storage, 8, 8)
            .unwrap_err();
        assert!(matches!(err, Error::ResourceLimit(_)), "{err:?}");
        assert!(!called.load(Ordering::SeqCst));

        // Indirect huge object with length_size = 4 ignores trailing nonzero pad bytes.
        let mut bt_rec = Vec::new();
        bt_rec.extend_from_slice(&0x100u64.to_le_bytes()); // address
        bt_rec.extend_from_slice(&12u32.to_le_bytes()); // length
        bt_rec.extend_from_slice(&7u32.to_le_bytes()); // object_id = 7
        let mut bthd = Vec::new();
        bthd.extend_from_slice(b"BTHD");
        bthd.push(0); // version
        bthd.push(1); // type 1: huge indirect non-filtered
        bthd.extend_from_slice(&128u32.to_le_bytes()); // node_size
        bthd.extend_from_slice(&(bt_rec.len() as u16).to_le_bytes()); // record_size
        bthd.extend_from_slice(&0u16.to_le_bytes()); // depth = 0
        bthd.push(100); // split_percent
        bthd.push(40); // merge_percent
        bthd.extend_from_slice(&64u64.to_le_bytes()); // root_node_address
        bthd.extend_from_slice(&1u16.to_le_bytes()); // num_records_in_root
        bthd.extend_from_slice(&1u32.to_le_bytes()); // total_records (length_size = 4)
        let bthd_csum = jenkins_lookup3(&bthd);
        bthd.extend_from_slice(&bthd_csum.to_le_bytes());

        let mut btlf = vec![0u8; 128];
        btlf[0..4].copy_from_slice(b"BTLF");
        btlf[4] = 0;
        btlf[5] = 1;
        let rec_end = 6 + bt_rec.len();
        btlf[6..rec_end].copy_from_slice(&bt_rec);
        let btlf_csum = jenkins_lookup3(&btlf[..rec_end]);
        btlf[rec_end..rec_end + 4].copy_from_slice(&btlf_csum.to_le_bytes());

        let mut img = vec![0u8; 512];
        img[..bthd.len()].copy_from_slice(&bthd);
        img[64..64 + btlf.len()].copy_from_slice(&btlf);
        let mut indirect_heap = heap;
        indirect_heap.heap_id_len = 9;
        indirect_heap.btree_huge_objects_address = 0;
        let mut indirect_id = vec![0x10u8];
        indirect_id.extend_from_slice(&7u32.to_le_bytes()); // 4-byte ID
        indirect_id.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]); // trailing pad
        let loc = indirect_heap
            .resolve_huge_object_location(&indirect_id, Some(&img), None, 8, 4)
            .unwrap();
        assert_eq!(loc.address, 0x100);
        assert_eq!(loc.disk_length, 12);
    }
}
