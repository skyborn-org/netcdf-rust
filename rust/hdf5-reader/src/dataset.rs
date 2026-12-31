use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};

thread_local! {
    /// Reusable per-thread decoded-chunk scratch buffer for uncached streaming scans.
    static CHUNK_DECODE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

struct PreparedChunkRead {
    chunk_shape: Vec<u64>,
    dataset_strides: Vec<usize>,
    chunk_strides: Vec<usize>,
    entries: Vec<chunk_index::ChunkEntry>,
    full_chunk_coverage: bool,
}

struct FullChunkReadPlan {
    elem_size: usize,
    total_elements: usize,
    total_bytes: usize,
    prepared: PreparedChunkRead,
}

enum FullChunkReadStart<T> {
    Done(ArrayD<T>),
    Ready(FullChunkReadPlan),
}

pub(crate) struct PreparedChunkSliceRead {
    pub(crate) chunk_shape: Vec<u64>,
    pub(crate) overlapping: Vec<chunk_index::ChunkEntry>,
    pub(crate) result_total_bytes: usize,
    pub(crate) result_strides: Vec<usize>,
    pub(crate) chunk_strides: Vec<usize>,
    pub(crate) use_unit_stride_fast_path: bool,
    pub(crate) fully_covered_unit_stride: bool,
}

/// Default maximum gap between adjacent physical chunk offsets to coalesce into one read (64 KiB).
pub const DEFAULT_COALESCE_MAX_GAP_BYTES: u64 = 64 * 1024;
/// Default maximum span length for a single coalesced physical chunk read (4 MiB).
pub const DEFAULT_COALESCE_MAX_SPAN_BYTES: u64 = 4 * 1024 * 1024;

/// A contiguous physical byte range covering one or more chunk entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CoalescedSpan {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) entries: Vec<usize>,
}

/// Group chunk entries sorted by ascending physical offset into coalesced read spans.
pub(crate) fn coalesce_chunk_reads(
    entries: &[chunk_index::ChunkEntry],
    max_gap_bytes: u64,
    max_span_bytes: u64,
) -> Vec<CoalescedSpan> {
    let mut order: Vec<(u64, u64, usize)> = Vec::with_capacity(entries.len());
    let mut singles = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        if entry.size == 0 {
            singles.push(CoalescedSpan {
                start: entry.address,
                end: entry.address,
                entries: vec![idx],
            });
            continue;
        }
        if let Some(end) = entry.address.checked_add(entry.size) {
            order.push((entry.address, end, idx));
        } else {
            singles.push(CoalescedSpan {
                start: entry.address,
                end: entry.address,
                entries: vec![idx],
            });
        }
    }
    order.sort_unstable_by_key(|&(start, _, idx)| (start, idx));

    let mut spans: Vec<CoalescedSpan> = Vec::with_capacity(order.len());
    for (start, end, idx) in order {
        let merge = spans.last().is_some_and(|prev| {
            let new_end = prev.end.max(end);
            start <= prev.end.saturating_add(max_gap_bytes)
                && new_end.saturating_sub(prev.start) <= max_span_bytes
        });
        if merge {
            if let Some(prev) = spans.last_mut() {
                prev.end = prev.end.max(end);
                prev.entries.push(idx);
            }
        } else {
            spans.push(CoalescedSpan {
                start,
                end,
                entries: vec![idx],
            });
        }
    }
    spans.extend(singles);
    spans
}

use lru::LruCache;
use ndarray::{ArrayD, IxDyn};
use parking_lot::Mutex;
use smallvec::SmallVec;

use crate::attribute_api::{
    collect_attribute_messages_storage, decode_string, decoded_vlen_strings_storage,
    read_one_vlen_string_storage, resolve_vlen_bytes_storage, Attribute,
};
use crate::cache::{
    fnv_finish, fnv_mix_u64, global_shared_chunk_cache, ChunkCache, ChunkCacheAutoPolicy,
    ChunkCacheConfig, ChunkCacheStats, ChunkKey, SharedFileIdentity,
};
use crate::chunk_index;
use crate::datatype_api::H5Type;
use crate::error::{ByteOrder, Error, Result};
use crate::filters::{self, FilterRegistry};
use crate::io::Cursor;
use crate::local_heap::LocalHeap;
use crate::manifest::{datatype_byte_order, ChunkManifest, ManifestChunk, ManifestLayout};
use crate::messages::attribute::AttributeMessage;
use crate::messages::dataspace::{DataspaceMessage, DataspaceType};
use crate::messages::datatype::{Datatype, StringSize, VarLenKind};
use crate::messages::external_files::ExternalFilesMessage;
use crate::messages::fill_value::{FillTime, FillValueMessage};
use crate::messages::filter_pipeline::FilterPipelineMessage;
use crate::messages::layout::{ChunkIndexing, DataLayout};
use crate::messages::HdfMessage;
use crate::object_header::ObjectHeader;
use crate::storage::DynStorage;
use crate::FileContext;
use hdf5_core::FilterDescription;

#[cfg(feature = "rayon")]
type GatherPool<'a> = Option<&'a crate::parallel::ThreadPool>;
#[cfg(not(feature = "rayon"))]
type GatherPool<'a> = Option<&'a ()>;

/// Number of decoded chunk-index entries kept per dataset handle.
const CHUNK_ENTRY_CACHE_SLOTS: NonZeroUsize = match NonZeroUsize::new(32) {
    Some(v) => v,
    None => NonZeroUsize::MIN,
};
const HOT_FULL_DATASET_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Copy)]
struct FlatBufferPtr {
    ptr: *mut u8,
    len: usize,
}

#[derive(Clone, Copy)]
struct ChunkCopyLayout<'a> {
    chunk_offsets: &'a [u64],
    chunk_shape: &'a [u64],
    dataset_shape: &'a [u64],
    dataset_strides: &'a [usize],
    chunk_strides: &'a [usize],
    elem_size: usize,
}

#[derive(Clone, Copy)]
struct UnitStrideCopyLayout<'a> {
    chunk_offsets: &'a [u64],
    chunk_shape: &'a [u64],
    dataset_shape: &'a [u64],
    resolved: &'a ResolvedSelection,
    chunk_strides: &'a [usize],
    result_strides: &'a [usize],
    elem_size: usize,
}

#[derive(Clone, Copy)]
struct ContiguousSliceDirectLayout<'a> {
    dataset_strides: &'a [usize],
    result_strides: &'a [usize],
    elem_size: usize,
    result_total_bytes: usize,
}

#[derive(Clone)]
struct ResolvedExternalRawSlot {
    logical_offset: u64,
    storage: DynStorage,
    file_offset: u64,
    size: u64,
}

pub(crate) struct DatasetParseContext {
    pub(crate) context: Arc<FileContext>,
}

#[derive(Clone, Copy)]
struct ChunkEntrySelection<'a> {
    shape: &'a [u64],
    ndim: usize,
    elem_size: usize,
    chunk_bounds: Option<(&'a [u64], &'a [u64])>,
}

// SAFETY: `FlatBufferPtr` has no safe dereference operations. Callers of its
// unsafe methods must keep the allocation alive and coordinate disjoint writes.
unsafe impl Send for FlatBufferPtr {}

// SAFETY: sharing the pointer does not itself access the allocation. Every
// access remains unsafe and requires callers to guarantee disjoint writes.
unsafe impl Sync for FlatBufferPtr {}

impl FlatBufferPtr {
    #[cfg(feature = "rayon")]
    #[inline(always)]
    unsafe fn copy_chunk(self, chunk_data: &[u8], layout: ChunkCopyLayout<'_>) -> Result<()> {
        // SAFETY: the caller upholds this method's allocation-lifetime and
        // disjoint-write requirements.
        unsafe { copy_chunk_to_flat_with_strides_ptr(chunk_data, self, layout) }
    }

    #[cfg(feature = "rayon")]
    #[inline(always)]
    unsafe fn copy_selected<C: AsRef<[(usize, usize)]>>(
        self,
        chunk_data: &[u8],
        dim_indices: &[C],
        chunk_strides: &[usize],
        result_strides: &[usize],
        elem_size: usize,
        ndim: usize,
    ) -> Result<()> {
        // SAFETY: the caller upholds this method's allocation-lifetime and
        // disjoint-write requirements.
        unsafe {
            copy_selected_elements_ptr(
                chunk_data,
                self.ptr,
                self.len,
                dim_indices,
                chunk_strides,
                result_strides,
                elem_size,
                ndim,
            )
        }
    }

    #[cfg(feature = "rayon")]
    #[inline(always)]
    unsafe fn copy_unit_stride_chunk_overlap(
        self,
        chunk_data: &[u8],
        layout: UnitStrideCopyLayout<'_>,
    ) -> Result<()> {
        // SAFETY: the caller upholds this method's allocation-lifetime and
        // disjoint-write requirements.
        unsafe { copy_unit_stride_chunk_overlap_ptr(chunk_data, self, layout) }
    }
}

/// Hyperslab selection for reading slices of datasets.
#[derive(Debug, Clone)]
pub struct SliceInfo {
    pub selections: Vec<SliceInfoElem>,
}

/// A single dimension's selection.
#[derive(Debug, Clone)]
pub enum SliceInfoElem {
    /// Select a single index (reduces dimensionality).
    Index(u64),
    /// Select a range with optional step.
    Slice { start: u64, end: u64, step: u64 },
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedSelectionDim {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) step: u64,
    pub(crate) count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ChunkEntryCacheKey {
    index_address: u64,
    first_chunk: SmallVec<[u64; 4]>,
    last_chunk: SmallVec<[u64; 4]>,
}

impl ResolvedSelectionDim {
    fn chunk_index_range(&self, chunk_extent: u64) -> Option<(u64, u64)> {
        if self.count == 0 {
            return None;
        }

        Some((self.start / chunk_extent, (self.end - 1) / chunk_extent))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedSelection {
    pub(crate) dims: Vec<ResolvedSelectionDim>,
    pub(crate) result_shape: Vec<usize>,
    pub(crate) result_elements: usize,
}

impl ResolvedSelection {
    pub(crate) fn result_dims_with_collapsed(&self) -> Vec<usize> {
        self.dims.iter().map(|dim| dim.count).collect()
    }

    pub(crate) fn is_unit_stride(&self) -> bool {
        self.dims.iter().all(|dim| dim.step == 1)
    }
}

impl SliceInfo {
    /// Create a selection that reads everything.
    pub fn all(ndim: usize) -> Self {
        SliceInfo {
            selections: vec![
                SliceInfoElem::Slice {
                    start: 0,
                    end: u64::MAX,
                    step: 1,
                };
                ndim
            ],
        }
    }
}

pub(crate) fn checked_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::InvalidData(format!(
            "{context} value {value} exceeds platform usize capacity"
        ))
    })
}

pub(crate) fn checked_mul_usize(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds platform usize capacity")))
}

pub(crate) fn checked_add_usize(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds platform usize capacity")))
}

fn checked_mul_u64(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds u64 capacity")))
}

fn checked_add_u64(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidData(format!("{context} exceeds u64 capacity")))
}

fn checked_shape_elements_usize(shape: &[u64], context: &str) -> Result<usize> {
    let mut total = 1usize;
    for &dim in shape {
        total = checked_mul_usize(total, checked_usize(dim, context)?, context)?;
    }
    Ok(total)
}

fn full_dataset_chunk_bounds(
    shape: &[u64],
    chunk_shape: &[u64],
) -> Result<Option<(Vec<u64>, Vec<u64>)>> {
    validate_chunk_shape(shape, chunk_shape)?;
    if shape.contains(&0) {
        return Ok(None);
    }

    let first_chunk = vec![0u64; shape.len()];
    let last_chunk = shape
        .iter()
        .zip(chunk_shape.iter())
        .map(|(&dim, &chunk)| dim.div_ceil(chunk) - 1)
        .collect();
    Ok(Some((first_chunk, last_chunk)))
}

fn validate_chunk_shape(shape: &[u64], chunk_shape: &[u64]) -> Result<()> {
    if chunk_shape.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "chunk rank {} does not match dataset rank {}",
            chunk_shape.len(),
            shape.len()
        )));
    }
    if let Some((dim, _)) = chunk_shape
        .iter()
        .enumerate()
        .find(|(_, chunk)| **chunk == 0)
    {
        return Err(Error::InvalidData(format!(
            "chunk dimension {dim} has zero extent"
        )));
    }
    Ok(())
}

fn validate_decoded_chunk_len(
    entry: &chunk_index::ChunkEntry,
    chunk_shape: &[u64],
    elem_size: usize,
    actual_len: usize,
) -> Result<()> {
    let expected_len = decoded_chunk_expected_len(chunk_shape, elem_size)?;
    if actual_len != expected_len {
        return Err(Error::InvalidData(format!(
            "chunk at offsets {:?} decoded to {} bytes, expected {} bytes",
            entry.offsets, actual_len, expected_len
        )));
    }
    Ok(())
}

fn decoded_chunk_expected_len(chunk_shape: &[u64], elem_size: usize) -> Result<usize> {
    let chunk_elements = checked_shape_elements_usize(chunk_shape, "decoded chunk element count")?;
    checked_mul_usize(chunk_elements, elem_size, "decoded chunk byte length")
}

/// Chunk entries from the leaf keys of a v1 chunk B-tree.
fn btree_v1_chunk_entries(
    leaves: &[(crate::btree_v1::BTreeV1Key, u64)],
    ndim: usize,
) -> Result<Vec<chunk_index::ChunkEntry>> {
    let mut entries = Vec::with_capacity(leaves.len());
    for (key, chunk_addr) in leaves {
        match key {
            crate::btree_v1::BTreeV1Key::RawData {
                chunk_size,
                filter_mask,
                offsets,
            } => {
                entries.push(chunk_index::ChunkEntry {
                    address: *chunk_addr,
                    size: *chunk_size as u64,
                    filter_mask: *filter_mask,
                    offsets: offsets[..ndim].to_vec(),
                });
            }
            _ => {
                return Err(Error::InvalidData(
                    "expected raw data key in chunk B-tree".into(),
                ))
            }
        }
    }
    Ok(entries)
}

// HDF5 can retain allocated chunks wholly outside the current logical extent.
// Ignore only well-formed, grid-aligned stale entries; malformed ranks/alignment
// remain visible to the existing strict validator. Never inflate an ignored chunk.
fn clip_stale_chunks(entries: &mut Vec<chunk_index::ChunkEntry>, shape: &[u64], chunks: &[u32]) {
    entries.retain(|e| {
        let well_formed = e.offsets.len() == shape.len()
            && chunks.len() == shape.len()
            && e.offsets
                .iter()
                .zip(chunks)
                .all(|(&n, &c)| c != 0 && n % u64::from(c) == 0);
        !(well_formed && e.offsets.iter().zip(shape).any(|(&n, &bound)| n >= bound))
    });
}

fn validate_chunk_grid_coverage(
    entries: &mut [chunk_index::ChunkEntry],
    shape: &[u64],
    chunk_shape: &[u64],
    first_chunk: &[u64],
    last_chunk: &[u64],
) -> Result<bool> {
    validate_chunk_shape(shape, chunk_shape)?;
    if first_chunk.len() != shape.len() || last_chunk.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "chunk grid bounds rank does not match dataset rank {}",
            shape.len()
        )));
    }

    if shape.contains(&0) {
        if entries.is_empty() {
            return Ok(true);
        }
        return Err(Error::InvalidData(
            "chunk index contains entries for an empty dataset".into(),
        ));
    }

    for dim in 0..shape.len() {
        if first_chunk[dim] > last_chunk[dim] {
            return Err(Error::InvalidData(format!(
                "invalid chunk grid bounds for dimension {dim}: {} > {}",
                first_chunk[dim], last_chunk[dim]
            )));
        }
    }

    entries.sort_by(|a, b| a.offsets.cmp(&b.offsets));

    for i in 0..entries.len() {
        validate_chunk_entry_offsets(&entries[i], shape, chunk_shape, first_chunk, last_chunk)?;
        if i > 0 && entries[i].offsets == entries[i - 1].offsets {
            return Err(Error::InvalidData(format!(
                "duplicate chunk output offsets {:?} (addresses {:#x} and {:#x})",
                entries[i].offsets,
                entries[i - 1].address,
                entries[i].address
            )));
        }
    }

    let mut entry_idx = 0usize;
    let mut expected = first_chunk.to_vec();
    loop {
        let expected_offsets: Vec<u64> = expected
            .iter()
            .enumerate()
            .map(|(dim, chunk_index)| chunk_index * chunk_shape[dim])
            .collect();

        if entry_idx >= entries.len() || entries[entry_idx].offsets != expected_offsets {
            return Ok(false);
        }
        entry_idx += 1;

        if !advance_chunk_index(&mut expected, first_chunk, last_chunk) {
            break;
        }
    }

    Ok(entry_idx == entries.len())
}

fn validate_chunk_entry_offsets(
    entry: &chunk_index::ChunkEntry,
    shape: &[u64],
    chunk_shape: &[u64],
    first_chunk: &[u64],
    last_chunk: &[u64],
) -> Result<()> {
    if entry.offsets.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "chunk at address {:#x} has rank {}, expected {}",
            entry.address,
            entry.offsets.len(),
            shape.len()
        )));
    }

    for dim in 0..shape.len() {
        let offset = entry.offsets[dim];
        if offset >= shape[dim] {
            return Err(Error::InvalidData(format!(
                "chunk at address {:#x} has out-of-bounds offset {} for dimension {} of size {}",
                entry.address, offset, dim, shape[dim]
            )));
        }
        if offset % chunk_shape[dim] != 0 {
            return Err(Error::InvalidData(format!(
                "chunk at address {:#x} has non-grid offset {} for dimension {} with chunk extent {}",
                entry.address, offset, dim, chunk_shape[dim]
            )));
        }

        let chunk_index = offset / chunk_shape[dim];
        if chunk_index < first_chunk[dim] || chunk_index > last_chunk[dim] {
            return Err(Error::InvalidData(format!(
                "chunk at address {:#x} has offset {:?} outside requested chunk grid",
                entry.address, entry.offsets
            )));
        }
    }

    Ok(())
}

fn advance_chunk_index(index: &mut [u64], first_chunk: &[u64], last_chunk: &[u64]) -> bool {
    if index.is_empty() {
        return false;
    }

    for dim in (0..index.len()).rev() {
        if index[dim] < last_chunk[dim] {
            index[dim] += 1;
            if dim + 1 < index.len() {
                index[(dim + 1)..].copy_from_slice(&first_chunk[(dim + 1)..]);
            }
            return true;
        }
    }

    false
}

fn extract_attr_fill_value(
    attributes: &[AttributeMessage],
    datatype: &Datatype,
    offset_size: u8,
) -> Option<FillValueMessage> {
    attributes
        .iter()
        .find(|attr| {
            attr.name == "_FillValue"
                && matches!(attr.dataspace.num_elements(), Ok(1))
                && crate::datatype_api::dtype_element_size_with_offset(datatype, offset_size)
                    .is_ok_and(|n| n != 0 && attr.raw_data.len() == n)
        })
        .map(|attr| FillValueMessage {
            defined: !attr.raw_data.is_empty(),
            fill_time: FillTime::IfSet,
            value: Some(attr.raw_data.clone()),
        })
}

pub(crate) fn check_encoded_chunk_budget(
    raw_len_u64: u64,
    max_chunk_bytes: usize,
    security: &hdf5_core::SecurityLimits,
    context: &str,
) -> Result<usize> {
    security
        .check_chunk_bytes(raw_len_u64, context)
        .map_err(Error::ResourceLimit)?;
    let cap = u64::try_from(max_chunk_bytes).unwrap_or(u64::MAX);
    if raw_len_u64 > cap {
        return Err(Error::ResourceLimit(format!(
            "{context}: encoded chunk of {raw_len_u64} bytes exceeds the {max_chunk_bytes} byte chunk limit"
        )));
    }
    usize::try_from(raw_len_u64).map_err(|_| {
        Error::ResourceLimit(format!(
            "{context}: chunk of {raw_len_u64} bytes exceeds platform addressable size"
        ))
    })
}

pub(crate) fn check_chunk_budget(
    chunk_shape: &[u64],
    elem_size: usize,
    max_chunk_bytes: usize,
) -> Result<(usize, usize)> {
    // Compute in u64 first so HDF5 2.0 >4 GiB chunks reject cleanly with
    // ResourceLimit instead of overflowing usize on narrow platforms.
    let expected_len_u64 = chunk_shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .and_then(|elems| elems.checked_mul(u64::try_from(elem_size).ok()?))
        .ok_or_else(|| {
            Error::ResourceLimit(
                "decoded chunk byte length overflows u64 and exceeds chunk limit".into(),
            )
        })?;
    let cap = u64::try_from(max_chunk_bytes).unwrap_or(u64::MAX);
    // Chunk dimensions come from the file and are not bounded by the
    // dataset extent, so a tiny dataset can declare a huge chunk. Refuse it
    // before the cache, the raw read or any filter allocates for it.
    if expected_len_u64 > cap {
        return Err(Error::ResourceLimit(format!(
            "decoded chunk of {expected_len_u64} bytes exceeds the {max_chunk_bytes} byte chunk limit"
        )));
    }
    let expected_len = usize::try_from(expected_len_u64).map_err(|_| {
        Error::ResourceLimit(format!(
            "decoded chunk of {expected_len_u64} bytes exceeds platform addressable size"
        ))
    })?;
    let filter_output_limit =
        checked_add_usize(expected_len, 1, "decoded chunk filter output limit")?;
    Ok((expected_len, filter_output_limit))
}

pub(crate) fn row_major_strides(shape: &[u64], context: &str) -> Result<Vec<usize>> {
    let ndim = shape.len();
    if ndim == 0 {
        return Ok(Vec::new());
    }

    let mut strides = vec![1usize; ndim];
    for i in (0..ndim - 1).rev() {
        let next_extent = checked_usize(shape[i + 1], context)?;
        strides[i] = checked_mul_usize(strides[i + 1], next_extent, context)?;
    }
    Ok(strides)
}

/// Convert an allocation of maybe-uninitialized bytes without copying it.
///
/// # Safety
///
/// Every element of `buffer` must have been initialized.
unsafe fn assume_init_u8_vec(mut buffer: Vec<MaybeUninit<u8>>) -> Vec<u8> {
    let ptr = buffer.as_mut_ptr() as *mut u8;
    let len = buffer.len();
    let capacity = buffer.capacity();
    std::mem::forget(buffer);
    // SAFETY: guaranteed by the caller; `u8` and `MaybeUninit<u8>` have the
    // same layout, and ownership of the allocation was transferred by forget.
    unsafe { Vec::from_raw_parts(ptr, len, capacity) }
}

/// `len` uninitialised slots, or an error when the allocation cannot be satisfied: a corrupt
/// dataspace (one dimension of 2.8e14) asked for petabytes and aborted the process instead of
/// failing the read (ModernViewer MV-110 fuzzing).
fn try_uninit_vec<T>(len: usize) -> Result<Vec<MaybeUninit<T>>> {
    let mut buffer: Vec<MaybeUninit<T>> = Vec::new();
    buffer.try_reserve_exact(len).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {len} elements of {} bytes for the selection; the dataspace may be corrupt",
            std::mem::size_of::<T>()
        ))
    })?;
    // SAFETY: the capacity is reserved and `MaybeUninit` needs no initialisation.
    unsafe { buffer.set_len(len) };
    Ok(buffer)
}

/// `len` zero bytes, failing like [`try_uninit_vec`] instead of aborting.
fn try_zeroed_bytes(len: usize) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {len} bytes for the selection; the dataspace may be corrupt"
        ))
    })?;
    buffer.resize(len, 0);
    Ok(buffer)
}

/// Convert an allocation of maybe-uninitialized values without copying it.
///
/// # Safety
///
/// Every element of `buffer` must have been initialized.
unsafe fn assume_init_vec<T>(mut buffer: Vec<MaybeUninit<T>>) -> Vec<T> {
    let ptr = buffer.as_mut_ptr() as *mut T;
    let len = buffer.len();
    let capacity = buffer.capacity();
    std::mem::forget(buffer);
    // SAFETY: guaranteed by the caller; `T` and `MaybeUninit<T>` have the
    // same layout, and ownership of the allocation was transferred by forget.
    unsafe { Vec::from_raw_parts(ptr, len, capacity) }
}

pub(crate) fn normalize_selection(
    selection: &SliceInfo,
    shape: &[u64],
) -> Result<ResolvedSelection> {
    if selection.selections.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "slice has {} dimensions but dataset has {}",
            selection.selections.len(),
            shape.len()
        )));
    }

    let mut dims = Vec::with_capacity(shape.len());
    let mut result_shape = Vec::new();
    let mut result_elements = 1usize;

    for (i, sel) in selection.selections.iter().enumerate() {
        let dim_size = shape[i];
        match sel {
            SliceInfoElem::Index(idx) => {
                if *idx >= dim_size {
                    return Err(Error::SliceOutOfBounds {
                        dim: i,
                        index: *idx,
                        size: dim_size,
                    });
                }
                dims.push(ResolvedSelectionDim {
                    start: *idx,
                    end: *idx + 1,
                    step: 1,
                    count: 1,
                });
            }
            SliceInfoElem::Slice { start, end, step } => {
                if *step == 0 {
                    return Err(Error::InvalidData("slice step cannot be 0".into()));
                }
                if *start > dim_size {
                    return Err(Error::SliceOutOfBounds {
                        dim: i,
                        index: *start,
                        size: dim_size,
                    });
                }

                let actual_end = if *end == u64::MAX {
                    dim_size
                } else {
                    (*end).min(dim_size)
                };
                let count_u64 = if *start >= actual_end {
                    0
                } else {
                    (actual_end - *start).div_ceil(*step)
                };
                let count = checked_usize(count_u64, "slice element count")?;

                dims.push(ResolvedSelectionDim {
                    start: *start,
                    end: actual_end,
                    step: *step,
                    count,
                });
                result_shape.push(count);
                result_elements =
                    checked_mul_usize(result_elements, count, "slice result element count")?;
            }
        }
    }

    Ok(ResolvedSelection {
        dims,
        result_shape,
        result_elements,
    })
}

fn selection_dim_is_full_unit(dim: &ResolvedSelectionDim, dim_size: u64) -> bool {
    dim.step == 1
        && dim.start == 0
        && dim.end == dim_size
        && u64::try_from(dim.count).ok() == Some(dim_size)
}

pub(crate) fn selection_covers_full_dataset(resolved: &ResolvedSelection, shape: &[u64]) -> bool {
    resolved.result_shape.len() == shape.len()
        && resolved
            .dims
            .iter()
            .zip(shape.iter())
            .all(|(dim, &dim_size)| selection_dim_is_full_unit(dim, dim_size))
}

fn contiguous_slice_tail_start(shape: &[u64], resolved: &ResolvedSelection) -> usize {
    let ndim = shape.len();
    if ndim == 0 {
        return 0;
    }

    let mut tail_start = if resolved.dims[ndim - 1].step == 1 {
        ndim - 1
    } else {
        ndim
    };

    while tail_start > 0 {
        let prev = tail_start - 1;
        let later_dims_are_full =
            (tail_start..ndim).all(|d| selection_dim_is_full_unit(&resolved.dims[d], shape[d]));
        if resolved.dims[prev].step == 1 && later_dims_are_full {
            tail_start = prev;
        } else {
            break;
        }
    }

    tail_start
}

fn contiguous_slice_block_elements(
    resolved: &ResolvedSelection,
    tail_start: usize,
) -> Result<usize> {
    let mut elements = 1usize;
    for dim in &resolved.dims[tail_start..] {
        elements = checked_mul_usize(elements, dim.count, "contiguous slice block elements")?;
    }
    Ok(elements)
}

fn result_strides_for_dims(result_dims: &[usize]) -> Result<Vec<usize>> {
    let ndim = result_dims.len();
    let mut result_strides = vec![1usize; ndim];
    for d in (0..ndim.saturating_sub(1)).rev() {
        result_strides[d] =
            checked_mul_usize(result_strides[d + 1], result_dims[d + 1], "result stride")?;
    }
    Ok(result_strides)
}

/// A dataset within an HDF5 file.
#[derive(Clone)]
pub struct Dataset {
    pub(crate) context: Arc<FileContext>,
    pub(crate) name: String,
    pub(crate) data_address: u64,
    pub(crate) dataspace: DataspaceMessage,
    /// Physical extent when this handle exposes a larger, fill-padded shape.
    storage_dims: Option<Vec<u64>>,
    chunk_shape: Option<Vec<u64>>,
    pub(crate) datatype: Datatype,
    bit_layout: Option<crate::messages::datatype::BitLayoutTree>,
    pub(crate) layout: DataLayout,
    pub(crate) fill_value: Arc<OnceLock<Option<FillValueMessage>>>,
    header_fill_time: FillTime,
    pub(crate) filters: Option<FilterPipelineMessage>,
    pub(crate) external_files: Option<ExternalFilesMessage>,
    pub(crate) attributes: Arc<OnceLock<Arc<[AttributeMessage]>>>,
    pub(crate) chunk_cache: Arc<ChunkCache>,
    chunk_entry_cache: Arc<Mutex<LruCache<ChunkEntryCacheKey, Arc<Vec<chunk_index::ChunkEntry>>>>>,
    full_chunk_entries: Arc<OnceLock<Arc<Vec<chunk_index::ChunkEntry>>>>,
    full_dataset_bytes: Arc<OnceLock<Arc<Vec<u8>>>>,
    external_slots: Arc<OnceLock<Arc<Vec<ResolvedExternalRawSlot>>>>,
    raw_datatype: Arc<OnceLock<Vec<u8>>>,
    shared_var_hash: Arc<OnceLock<u64>>,
    pub(crate) filter_registry: Arc<FilterRegistry>,
    _header_lease: Option<Arc<crate::header_cache::HeaderLease>>,
}

/// Raw, unfiltered chunk payload and filter mask as stored on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawChunk {
    /// Per-chunk HDF5 filter mask (bit `i` set means filter `i` was skipped).
    pub filter_mask: u32,
    /// Raw (possibly compressed/filtered) bytes from storage.
    pub data: Vec<u8>,
}

/// Batched raw chunk metadata and optional compressed payloads returned by
/// [`Dataset::read_raw_chunks`].
///
/// `manifest.chunks` holds the selected (allocated) chunks with absolute file
/// offsets (including any HDF5 user block); when `include_bytes == true`,
/// `payloads` contains the 1:1 on-disk raw byte buffers.
#[derive(Debug, Clone)]
pub struct RawChunkBatch {
    pub manifest: ChunkManifest,
    pub payloads: Option<Vec<Vec<u8>>>,
}

/// One decoded chunk from a chunked dataset.
pub struct DatasetChunk {
    offsets: Vec<u64>,
    shape: Vec<u64>,
    filter_mask: u32,
    bytes: Arc<Vec<u8>>,
}

impl DatasetChunk {
    /// Dataset coordinates of the first element in this chunk.
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Logical chunk shape from the dataset layout.
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// HDF5 filter mask recorded for this chunk.
    pub fn filter_mask(&self) -> u32 {
        self.filter_mask
    }

    /// Decoded logical bytes for this chunk.
    pub fn bytes(&self) -> &[u8] {
        self.bytes.as_ref()
    }
}

/// Iterator over decoded chunks in a chunked dataset.
pub struct DatasetChunkIterator {
    dataset: Dataset,
    entries: Vec<chunk_index::ChunkEntry>,
    index_address: u64,
    chunk_shape: Vec<u64>,
    elem_size: usize,
    next: usize,
}

impl Iterator for DatasetChunkIterator {
    type Item = Result<DatasetChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        let entry = self.entries.get(self.next)?;
        self.next += 1;

        Some(
            self.dataset
                .load_exact_chunk_data(entry, self.index_address, &self.chunk_shape, self.elem_size)
                .map(|bytes| DatasetChunk {
                    offsets: entry.offsets.clone(),
                    shape: self.chunk_shape.clone(),
                    filter_mask: entry.filter_mask,
                    bytes,
                }),
        )
    }
}

pub(crate) struct DatasetTemplate {
    name: String,
    data_address: u64,
    dataspace: DataspaceMessage,
    storage_dims: Option<Vec<u64>>,
    chunk_shape: Option<Vec<u64>>,
    datatype: Datatype,
    bit_layout: Option<crate::messages::datatype::BitLayoutTree>,
    layout: DataLayout,
    fill_value: Arc<OnceLock<Option<FillValueMessage>>>,
    header_fill_time: FillTime,
    filters: Option<FilterPipelineMessage>,
    external_files: Option<ExternalFilesMessage>,
    attributes: Arc<OnceLock<Arc<[AttributeMessage]>>>,
    chunk_entry_cache: Arc<Mutex<LruCache<ChunkEntryCacheKey, Arc<Vec<chunk_index::ChunkEntry>>>>>,
    full_chunk_entries: Arc<OnceLock<Arc<Vec<chunk_index::ChunkEntry>>>>,
    full_dataset_bytes: Arc<OnceLock<Arc<Vec<u8>>>>,
    external_slots: Arc<OnceLock<Arc<Vec<ResolvedExternalRawSlot>>>>,
    raw_datatype: Arc<OnceLock<Vec<u8>>>,
    shared_var_hash: Arc<OnceLock<u64>>,
}

impl Dataset {
    #[cfg(test)]
    pub(crate) fn new_for_test(
        context: Arc<FileContext>,
        name: &str,
        datatype: Datatype,
        dims: Vec<u64>,
        layout: DataLayout,
    ) -> Self {
        let rank = dims.len() as u8;
        Dataset {
            chunk_cache: context.chunk_cache.clone(),
            filter_registry: context.filter_registry.clone(),
            context,
            name: name.to_string(),
            data_address: 0,
            storage_dims: None,
            chunk_shape: match &layout {
                DataLayout::Chunked { dims, .. } => {
                    Some(dims.iter().map(|&d| u64::from(d)).collect())
                }
                _ => None,
            },
            dataspace: DataspaceMessage {
                rank,
                dims,
                max_dims: None,
                dataspace_type: DataspaceType::Simple,
            },
            datatype,
            bit_layout: None,
            layout,
            fill_value: Arc::new(OnceLock::from(None)),
            header_fill_time: FillTime::IfSet,
            filters: None,
            external_files: None,
            attributes: Arc::new(OnceLock::from(Arc::<[AttributeMessage]>::from(Vec::new()))),
            chunk_entry_cache: Arc::new(Mutex::new(LruCache::new(CHUNK_ENTRY_CACHE_SLOTS))),
            full_chunk_entries: Arc::new(OnceLock::new()),
            full_dataset_bytes: Arc::new(OnceLock::new()),
            external_slots: Arc::new(OnceLock::new()),
            raw_datatype: Arc::new(OnceLock::new()),
            shared_var_hash: Arc::new(OnceLock::new()),
            _header_lease: None,
        }
    }

    pub(crate) fn from_template(context: Arc<FileContext>, template: Arc<DatasetTemplate>) -> Self {
        let chunk_cache = context.chunk_cache_for_dataset(template.data_address);
        let header_lease = context.header_cache.lease(template.data_address);
        Dataset {
            chunk_cache,
            filter_registry: context.filter_registry.clone(),
            context,
            name: template.name.clone(),
            data_address: template.data_address,
            dataspace: template.dataspace.clone(),
            storage_dims: template.storage_dims.clone(),
            chunk_shape: template.chunk_shape.clone(),
            datatype: template.datatype.clone(),
            bit_layout: template.bit_layout.clone(),
            layout: template.layout.clone(),
            fill_value: template.fill_value.clone(),
            header_fill_time: template.header_fill_time,
            filters: template.filters.clone(),
            external_files: template.external_files.clone(),
            attributes: template.attributes.clone(),
            chunk_entry_cache: template.chunk_entry_cache.clone(),
            full_chunk_entries: template.full_chunk_entries.clone(),
            full_dataset_bytes: template.full_dataset_bytes.clone(),
            external_slots: template.external_slots.clone(),
            raw_datatype: template.raw_datatype.clone(),
            shared_var_hash: template.shared_var_hash.clone(),
            _header_lease: header_lease,
        }
    }

    pub(crate) fn template(&self) -> Arc<DatasetTemplate> {
        Arc::new(DatasetTemplate {
            name: self.name.clone(),
            data_address: self.data_address,
            dataspace: self.dataspace.clone(),
            storage_dims: self.storage_dims.clone(),
            chunk_shape: self.chunk_shape.clone(),
            datatype: self.datatype.clone(),
            bit_layout: self.bit_layout.clone(),
            layout: self.layout.clone(),
            fill_value: self.fill_value.clone(),
            header_fill_time: self.header_fill_time,
            filters: self.filters.clone(),
            external_files: self.external_files.clone(),
            attributes: self.attributes.clone(),
            chunk_entry_cache: self.chunk_entry_cache.clone(),
            full_chunk_entries: self.full_chunk_entries.clone(),
            full_dataset_bytes: self.full_dataset_bytes.clone(),
            external_slots: self.external_slots.clone(),
            raw_datatype: self.raw_datatype.clone(),
            shared_var_hash: self.shared_var_hash.clone(),
        })
    }

    pub(crate) fn from_parsed_header(
        context: DatasetParseContext,
        address: u64,
        name: String,
        header: &ObjectHeader,
    ) -> Result<Self> {
        let mut dataspace: Option<DataspaceMessage> = None;
        let mut datatype: Option<Datatype> = None;
        let mut layout: Option<DataLayout> = None;
        let mut fill_value: Option<FillValueMessage> = None;
        let mut filter_pipeline: Option<FilterPipelineMessage> = None;
        let mut external_files: Option<ExternalFilesMessage> = None;

        for msg in &header.messages {
            match msg {
                HdfMessage::Dataspace(ds) => dataspace = Some(ds.clone()),
                HdfMessage::Datatype(dt) => datatype = Some(dt.datatype.clone()),
                HdfMessage::DataLayout(dl) => layout = Some(dl.layout.clone()),
                HdfMessage::FillValue(fv) => fill_value = Some(fv.clone()),
                HdfMessage::FilterPipeline(fp) => filter_pipeline = Some(fp.clone()),
                HdfMessage::ExternalFiles(ef) => external_files = Some(ef.clone()),
                _ => {}
            }
        }

        let dataspace =
            dataspace.ok_or_else(|| Error::InvalidData("dataset missing dataspace".into()))?;
        let dt = datatype.ok_or_else(|| Error::InvalidData("dataset missing datatype".into()))?;
        let layout =
            layout.ok_or_else(|| Error::InvalidData("dataset missing data layout".into()))?;
        let layout = normalize_layout(layout, &dataspace);
        let chunk_shape = match &layout {
            DataLayout::Chunked { dims, .. } => Some(dims.iter().map(|&d| u64::from(d)).collect()),
            _ => None,
        };
        let header_fill_time = fill_value
            .as_ref()
            .map_or(FillTime::IfSet, |fv| fv.fill_time);
        let has_header_fill_value = fill_value.as_ref().is_some_and(|fv| fv.value.is_some());
        let attributes_cell: Arc<OnceLock<Arc<[AttributeMessage]>>> = Arc::new(OnceLock::new());
        let fill_value_cell: Arc<OnceLock<Option<FillValueMessage>>> = Arc::new(OnceLock::new());
        if has_header_fill_value {
            let _ = fill_value_cell.set(fill_value);
        }
        if !context.context.lazy_metadata {
            let attributes = collect_attribute_messages_storage(
                header,
                context.context.storage.as_ref(),
                context.context.superblock.offset_size,
                context.context.superblock.length_size,
                Some(context.context.filter_registry.as_ref()),
                context.context.security_limits.max_attrs_per_object,
                context.context.max_object_header_bytes,
                Some((
                    &context.context.security_limits,
                    context.context.security_state.as_ref(),
                )),
                |heap_id, msg_type| context.context.resolve_sohm_message(heap_id, msg_type),
            )?;
            if !has_header_fill_value {
                let fallback = extract_attr_fill_value(
                    &attributes,
                    &dt,
                    context.context.superblock.offset_size,
                );
                let _ = fill_value_cell.set(fallback);
            }
            let _ = attributes_cell.set(attributes.into());
        }

        let chunk_cache = context.context.chunk_cache_for_dataset(address);
        let header_lease = context.context.header_cache.lease(address);
        Ok(Dataset {
            context: context.context.clone(),
            name,
            data_address: address,
            dataspace,
            storage_dims: None,
            chunk_shape,
            datatype: dt,
            bit_layout: header.datatype_bit_layout.clone(),
            layout,
            fill_value: fill_value_cell,
            header_fill_time,
            filters: filter_pipeline,
            external_files,
            attributes: attributes_cell,
            chunk_cache,
            chunk_entry_cache: Arc::new(Mutex::new(LruCache::new(CHUNK_ENTRY_CACHE_SLOTS))),
            full_chunk_entries: Arc::new(OnceLock::new()),
            full_dataset_bytes: Arc::new(OnceLock::new()),
            external_slots: Arc::new(OnceLock::new()),
            raw_datatype: Arc::new(OnceLock::new()),
            shared_var_hash: Arc::new(OnceLock::new()),
            filter_registry: context.context.filter_registry.clone(),
            _header_lease: header_lease,
        })
    }

    /// Dataset name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Underlying random-access storage backing this dataset.
    pub fn storage(&self) -> &dyn crate::storage::Storage {
        self.context.storage.as_ref()
    }

    /// The object header address used to parse this dataset.
    /// Useful as an opaque identifier or for NC4 data_offset.
    pub fn address(&self) -> u64 {
        self.data_address
    }

    /// Shape of the dataset (dimensions).
    pub fn shape(&self) -> &[u64] {
        &self.dataspace.dims
    }

    /// Expose a larger logical extent, filling elements outside the stored
    /// extent with the dataset's fill value. Only unlimited axes of chunked
    /// datasets may grow. The file and other handles remain unchanged.
    ///
    /// This supports NetCDF dimensions shared by datasets of different lengths.
    /// Read limits apply to the padded selection, including slice reads.
    pub fn with_padded_shape(mut self, shape: &[u64]) -> Result<Self> {
        if shape == self.shape() {
            return Ok(self);
        }
        let valid = shape.len() == self.ndim()
            && shape.iter().enumerate().all(|(axis, &extent)| {
                let stored = self.dataspace.dims[axis];
                extent == stored
                    || (extent > stored
                        && self.max_dims().and_then(|dims| dims.get(axis)) == Some(&u64::MAX))
            });
        if !valid || !matches!(self.layout, DataLayout::Chunked { .. }) {
            return Err(Error::InvalidData(
                "padded shape may only extend unlimited axes of a chunked dataset".into(),
            ));
        }
        if self.storage_dims.is_none() {
            self.storage_dims = Some(self.dataspace.dims.clone());
        }
        self.dataspace.dims = shape.to_vec();
        // These caches describe the logical extent; decoded chunk bytes remain
        // shared and are padded only after loading from the physical chunk cache.
        self.chunk_entry_cache = Arc::new(Mutex::new(LruCache::new(CHUNK_ENTRY_CACHE_SLOTS)));
        self.full_chunk_entries = Arc::new(OnceLock::new());
        self.full_dataset_bytes = Arc::new(OnceLock::new());
        Ok(self)
    }

    /// Datatype of the dataset.
    pub fn dtype(&self) -> &Datatype {
        &self.datatype
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.dataspace.dims.len()
    }

    pub(crate) fn offset_size(&self) -> u8 {
        self.context.superblock.offset_size
    }

    fn length_size(&self) -> u8 {
        self.context.superblock.length_size
    }

    /// Maximum dimension sizes, if defined. `u64::MAX` indicates unlimited.
    pub fn max_dims(&self) -> Option<&[u64]> {
        self.dataspace.max_dims.as_deref()
    }

    /// Chunk dimensions, if the dataset is chunked.
    pub fn chunks(&self) -> Option<Vec<u32>> {
        match &self.layout {
            DataLayout::Chunked { dims, .. } => Some(dims.clone()),
            _ => None,
        }
    }

    /// Native chunk dimensions as `u64`, if the dataset is chunked.
    pub fn chunk_shape(&self) -> Option<&[u64]> {
        self.chunk_shape.as_deref()
    }

    /// Physical `(address, byte_size)` extent for a contiguous internal dataset, if applicable.
    pub fn contiguous_extent(&self) -> Option<(u64, u64)> {
        if self.external_files.is_some() {
            return None;
        }
        match &self.layout {
            DataLayout::Contiguous { address, size } => {
                if Cursor::is_undefined_offset(*address, self.offset_size()) || *size == 0 {
                    None
                } else {
                    Some((*address, *size))
                }
            }
            _ => None,
        }
    }

    /// Physical storage layout kind without enumerating chunk B-tree entries.
    pub fn layout_kind(&self) -> ManifestLayout {
        match &self.layout {
            DataLayout::Contiguous { .. } if self.external_files.is_some() => {
                ManifestLayout::External
            }
            DataLayout::Contiguous { .. } => ManifestLayout::Contiguous,
            DataLayout::Chunked { .. } => ManifestLayout::Chunked,
            DataLayout::Compact { .. } => ManifestLayout::Compact,
            DataLayout::Virtual { .. } => ManifestLayout::Virtual,
        }
    }

    /// Filter pipeline configured on this dataset, if any.
    pub fn filters(&self) -> &[FilterDescription] {
        self.filters
            .as_ref()
            .map(|fp| fp.filters.as_slice())
            .unwrap_or(&[])
    }

    /// Byte order of the dataset's datatype, if endianness applies.
    pub fn byte_order(&self) -> Option<ByteOrder> {
        datatype_byte_order(&self.datatype)
    }

    /// Fill-value write timing recorded in the dataset's object header message.
    pub fn fill_time(&self) -> FillTime {
        self.header_fill_time
    }

    /// Iterate over decoded chunks for a chunked dataset.
    pub fn iter_chunks(&self) -> Result<DatasetChunkIterator> {
        let DataLayout::Chunked {
            address,
            dims,
            chunk_indexing,
            ..
        } = &self.layout
        else {
            return Err(Error::InvalidData(format!(
                "dataset '{}' is not chunked",
                self.name
            )));
        };

        if Cursor::is_undefined_offset(*address, self.offset_size()) {
            return Ok(DatasetChunkIterator {
                dataset: self.clone(),
                entries: Vec::new(),
                index_address: *address,
                chunk_shape: dims.iter().map(|&d| d as u64).collect(),
                elem_size: self.raw_element_size()?,
                next: 0,
            });
        }

        let ndim = self.ndim();
        let shape = &self.dataspace.dims;
        let elem_size = self.raw_element_size()?;
        let chunk_shape: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        validate_chunk_shape(shape, &chunk_shape)?;
        let entries = self.collect_chunk_entries(
            *address,
            dims,
            chunk_indexing.as_ref(),
            ChunkEntrySelection {
                shape,
                ndim,
                elem_size,
                chunk_bounds: None,
            },
        )?;

        Ok(DatasetChunkIterator {
            dataset: self.clone(),
            entries,
            index_address: *address,
            chunk_shape,
            elem_size,
            next: 0,
        })
    }

    /// Return current chunk-cache statistics for this dataset's handle.
    pub fn chunk_cache_stats(&self) -> ChunkCacheStats {
        self.chunk_cache.stats()
    }

    /// Return the active chunk-cache configuration for this dataset handle.
    pub fn chunk_cache_config(&self) -> ChunkCacheConfig {
        self.chunk_cache.config()
    }

    /// Override this dataset handle with its own dedicated chunk cache
    /// (`nc_set_var_chunk_cache` / `H5Pset_chunk_cache` equivalent).
    ///
    /// Other dataset handles and the parent file cache are not affected.
    pub fn set_chunk_cache(
        &mut self,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        let cache = ChunkCache::with_config(ChunkCacheConfig {
            max_bytes,
            max_slots,
            preemption,
            ..ChunkCacheConfig::default()
        })?;
        self.chunk_cache = Arc::new(cache);
        Ok(())
    }

    /// Builder variant of [`Dataset::set_chunk_cache`].
    pub fn with_chunk_cache(mut self, config: ChunkCacheConfig) -> Result<Self> {
        self.chunk_cache = Arc::new(ChunkCache::with_config(config)?);
        Ok(self)
    }

    /// Auto-size and install a dedicated chunk cache tuned for reading along
    /// `fastest_axis` within `budget_bytes`.
    pub fn auto_size_chunk_cache(
        &mut self,
        fastest_axis: usize,
        budget_bytes: usize,
        policy: ChunkCacheAutoPolicy,
    ) -> Result<ChunkCacheConfig> {
        let elem_size = self.raw_element_size()?;
        let chunk_shape = self.chunk_shape.as_deref().unwrap_or(&self.dataspace.dims);
        let config = ChunkCache::auto_size_for_access(
            &self.dataspace.dims,
            chunk_shape,
            elem_size,
            fastest_axis,
            budget_bytes,
            policy,
        )?;
        self.chunk_cache = Arc::new(ChunkCache::with_config(config)?);
        Ok(config)
    }

    fn chunk_cache_dataset_addr(&self) -> u64 {
        self.chunk_layout_info()
            .map(|(index_address, ..)| index_address)
            .unwrap_or(self.data_address)
    }

    #[inline(never)]
    fn compute_shared_var_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        h = fnv_mix_u64(h, self.data_address);
        h = fnv_mix_u64(h, self.chunk_cache_dataset_addr());
        h = fnv_mix_u64(h, self.context.superblock.base_address);
        h = fnv_mix_u64(h, self.context.superblock.eof_address);
        h = fnv_mix_u64(
            h,
            self.context
                .superblock
                .root_object_header_address
                .unwrap_or(u64::MAX),
        );
        h = fnv_mix_u64(h, self.dataspace.dims.len() as u64);
        for &d in &self.dataspace.dims {
            h = fnv_mix_u64(h, d);
        }
        if let Some(ref cshape) = self.chunk_shape {
            h = fnv_mix_u64(h, cshape.len() as u64);
            for &cd in cshape {
                h = fnv_mix_u64(h, cd);
            }
        }
        h = fnv_mix_u64(h, self.raw_element_size().unwrap_or(0) as u64);
        h = fnv_mix_u64(
            h,
            u64::from(self.filter_registry.legacy_fletcher32_fallback()),
        );
        if let Some(ref fp) = self.filters {
            h = fnv_mix_u64(h, fp.filters.len() as u64);
            for f in &fp.filters {
                h = fnv_mix_u64(h, u64::from(f.id));
                h = fnv_mix_u64(h, f.client_data.len() as u64);
                for &cd in &f.client_data {
                    h = fnv_mix_u64(h, u64::from(cd));
                }
            }
        }
        fnv_finish(h)
    }

    /// Compute the `(file_identity, var_hash)` prefix for the process-wide
    /// [`crate::SharedChunkCache`], or `None` when cross-handle caching is
    /// disabled or unsafe for this dataset.
    #[inline(never)]
    fn shared_cache_context(&self) -> Option<(SharedFileIdentity, u64)> {
        if self.chunk_cache.capacity_bytes() == 0 {
            return None;
        }
        let file_id = self.context.shared_file_id?;
        if !global_shared_chunk_cache().is_enabled() {
            return None;
        }
        let var_hash = *self
            .shared_var_hash
            .get_or_init(|| self.compute_shared_var_hash());
        Some((file_id, var_hash))
    }

    #[inline(never)]
    fn lookup_chunk_hit(&self, dataset_addr: u64, chunk_offsets: &[u64]) -> Option<Arc<Vec<u8>>> {
        let key = ChunkKey {
            dataset_addr,
            chunk_offsets: smallvec::SmallVec::from_slice(chunk_offsets),
        };
        if let Some(cached) = self.chunk_cache.get_hit_only(&key) {
            return Some(cached);
        }
        if let Some((file_id, var_hash)) = self.shared_cache_context() {
            if let Some(shared) =
                global_shared_chunk_cache().get_hit_only(file_id, var_hash, chunk_offsets)
            {
                self.chunk_cache.insert_arc(key, Arc::clone(&shared));
                return Some(shared);
            }
        }
        None
    }

    /// Look up a decoded chunk in this dataset's chunk cache (or shared cache)
    /// without recording a miss.
    pub fn lookup_cached_chunk(&self, chunk_offsets: &[u64]) -> Option<Arc<Vec<u8>>> {
        self.lookup_chunk_hit(self.chunk_cache_dataset_addr(), chunk_offsets)
    }

    /// Decode a preloaded raw chunk through this dataset's filter pipeline,
    /// enforcing `max_chunk_bytes` and exact decoded chunk byte length, and
    /// store the post-filter, pre-`bit_layout` bytes in the chunk cache.
    pub fn decode_and_cache_raw_chunk(
        &self,
        raw: &[u8],
        chunk_offsets: &[u64],
        filter_mask: u32,
        chunk_shape: &[u64],
        elem_size: usize,
    ) -> Result<Arc<Vec<u8>>> {
        let cache_key = ChunkKey {
            dataset_addr: self.chunk_cache_dataset_addr(),
            chunk_offsets: smallvec::SmallVec::from_slice(chunk_offsets),
        };
        let (expected_len, filter_output_limit) =
            check_chunk_budget(chunk_shape, elem_size, self.context.max_chunk_bytes)?;
        self.context
            .security_state
            .try_reserve_alloc(expected_len, &self.context.security_limits)
            .map_err(Error::ResourceLimit)?;
        let decoded = if let Some(ref pipeline) = self.filters {
            let mut out = Vec::new();
            filters::apply_pipeline_into_with_security(
                raw,
                &pipeline.filters,
                filter_mask,
                elem_size,
                Some(&self.filter_registry),
                Some(filter_output_limit),
                Some(&self.context.security_limits),
                &mut out,
            )?;
            if out.len() != expected_len {
                return Err(Error::InvalidData(format!(
                    "decoded chunk has {} bytes, expected {expected_len} bytes",
                    out.len()
                )));
            }
            out
        } else {
            if raw.len() != expected_len {
                return Err(Error::InvalidData(format!(
                    "unfiltered chunk has {} bytes, expected {expected_len} bytes",
                    raw.len()
                )));
            }
            raw.to_vec()
        };
        let arc = Arc::new(decoded);
        if let Some((file_id, var_hash)) = self.shared_cache_context() {
            global_shared_chunk_cache().insert_arc(
                file_id,
                var_hash,
                chunk_offsets,
                Arc::clone(&arc),
            );
        }
        Ok(self.chunk_cache.insert_arc(cache_key, arc))
    }

    /// Read the raw on-disk bytes and filter mask for a single chunk at grid
    /// coordinates `chunk_coords` without decoding filters or touching the
    /// decoded chunk cache (`H5Dread_chunk` equivalent).
    ///
    /// Returns `Ok(None)` when the chunk is sparse / unallocated.
    pub fn read_raw_chunk(&self, chunk_coords: &[u64]) -> Result<Option<RawChunk>> {
        let DataLayout::Chunked {
            address,
            dims,
            chunk_indexing,
            ..
        } = &self.layout
        else {
            return Err(Error::InvalidData(format!(
                "dataset '{}' is not chunked",
                self.name
            )));
        };

        let shape = &self.dataspace.dims;
        let ndim = shape.len();
        if chunk_coords.len() != ndim {
            return Err(Error::InvalidData(format!(
                "dataset '{}' expected {ndim} chunk coordinate(s), got {}",
                self.name,
                chunk_coords.len()
            )));
        }

        let chunk_shape: Vec<u64> = dims.iter().map(|&d| u64::from(d)).collect();
        validate_chunk_shape(shape, &chunk_shape)?;
        for (dim, (&coord, (&extent, &chunk_dim))) in chunk_coords
            .iter()
            .zip(shape.iter().zip(&chunk_shape))
            .enumerate()
        {
            let grid_extent = extent.div_ceil(chunk_dim);
            if coord >= grid_extent {
                return Err(Error::SliceOutOfBounds {
                    dim,
                    index: coord,
                    size: grid_extent,
                });
            }
        }

        if Cursor::is_undefined_offset(*address, self.offset_size()) {
            return Ok(None);
        }

        let elem_size = self.raw_element_size()?;
        let set = chunk_index::ChunkSet::new(chunk_coords.iter().map(|&c| vec![c]).collect());
        let entries = self.collect_chunk_entries_in_set(
            *address,
            dims,
            chunk_indexing.as_ref(),
            shape,
            elem_size,
            &set,
        )?;
        let Some(entry) = entries.first() else {
            return Ok(None);
        };
        if Cursor::is_undefined_offset(entry.address, self.offset_size()) {
            return Ok(None);
        }
        let read_len = if entry.size > 0 {
            check_encoded_chunk_budget(
                entry.size,
                self.context.max_chunk_bytes,
                &self.context.security_limits,
                "raw chunk read",
            )?
        } else {
            let (expected, _) =
                check_chunk_budget(&chunk_shape, elem_size, self.context.max_chunk_bytes)?;
            expected
        };
        let bytes = self.context.read_range_with_limit(
            entry.address,
            read_len,
            self.context.max_chunk_bytes,
            "raw chunk read",
        )?;
        Ok(Some(RawChunk {
            filter_mask: entry.filter_mask,
            data: bytes.to_vec(),
        }))
    }

    /// Read batched raw on-disk chunk metadata and optional compressed payload
    /// bytes without decoding filters or touching the decoded chunk cache.
    ///
    /// When `chunk_coords` is `None`, returns all allocated chunks from the
    /// dataset's manifest. When `Some(coords)`, validates every requested grid
    /// coordinate against `chunk_grid_shape` and returns only allocated chunks
    /// matching `coords` (omitting sparse/unallocated chunks). When
    /// `include_bytes` is `true`, performs a single offset-sorted batched
    /// [`crate::storage::Storage::read_ranges_into`] pass enforcing
    /// `max_chunk_bytes`, `max_read_bytes`, and `security_limits` before
    /// allocation.
    #[inline(never)]
    pub fn read_raw_chunks(
        &self,
        chunk_coords: Option<&[Vec<u64>]>,
        include_bytes: bool,
    ) -> Result<RawChunkBatch> {
        let mut manifest = self.chunk_manifest()?;
        let ndim = manifest.chunk_grid_shape.len();
        let base_addr = self.context.superblock.base_address;

        if manifest.layout == ManifestLayout::Compact {
            if !manifest.dataset_shape.contains(&0) {
                if let Some(ref inline) = manifest.inline_data {
                    manifest.chunks.push(ManifestChunk {
                        chunk_coords: vec![0u64; ndim],
                        offsets: vec![0u64; ndim],
                        offset: 0,
                        length: inline.len() as u64,
                        filter_mask: 0,
                    });
                }
            }
            if let Some(req) = chunk_coords {
                manifest.filter_chunks_by_coords(req)?;
            }
            let payloads = if include_bytes {
                if manifest.chunks.is_empty() {
                    Some(Vec::new())
                } else if let Some(ref inline) = manifest.inline_data {
                    let len = check_encoded_chunk_budget(
                        inline.len() as u64,
                        self.context.max_chunk_bytes,
                        &self.context.security_limits,
                        "batched raw chunk read",
                    )?;
                    if len > self.context.max_read_bytes {
                        return Err(Error::ResourceLimit(format!(
                            "batched raw chunk read ({len} bytes) exceeds max_read_bytes ({})",
                            self.context.max_read_bytes
                        )));
                    }
                    self.context
                        .security_state
                        .try_reserve_alloc(len, &self.context.security_limits)
                        .map_err(Error::ResourceLimit)?;
                    let mut copy = Vec::new();
                    copy.try_reserve_exact(len).map_err(|err| {
                        Error::ResourceLimit(format!(
                            "batched raw chunk allocation failed for {len} bytes: {err}"
                        ))
                    })?;
                    copy.extend_from_slice(inline);
                    Some(vec![copy])
                } else {
                    Some(Vec::new())
                }
            } else {
                None
            };
            return Ok(RawChunkBatch { manifest, payloads });
        }

        if let Some(req) = chunk_coords {
            manifest.filter_chunks_by_coords(req)?;
        }

        if !include_bytes || manifest.chunks.is_empty() {
            for c in &mut manifest.chunks {
                c.offset = c.offset.saturating_add(base_addr);
            }
            return Ok(RawChunkBatch {
                manifest,
                payloads: include_bytes.then(Vec::new),
            });
        }

        let buffers = self.read_manifest_chunk_payloads(&manifest.chunks)?;
        for c in &mut manifest.chunks {
            c.offset = c.offset.saturating_add(base_addr);
        }
        Ok(RawChunkBatch {
            manifest,
            payloads: Some(buffers),
        })
    }

    /// Read raw on-disk chunk payloads for an explicit slice of resolved
    /// [`ManifestChunk`] entries without re-traversing the HDF5 chunk index.
    ///
    /// Offsets in `chunks` must be relative to the superblock base address
    /// (matching [`Dataset::chunk_manifest`]). Payloads are read in a single
    /// offset-sorted [`crate::storage::Storage::read_ranges_into`] pass while
    /// enforcing `max_chunk_bytes`, `max_read_bytes`, and `security_limits`
    /// before allocation.
    pub fn read_raw_chunks_from_manifest(&self, chunks: &[ManifestChunk]) -> Result<Vec<RawChunk>> {
        let payloads = self.read_manifest_chunk_payloads(chunks)?;
        Ok(chunks
            .iter()
            .zip(payloads)
            .map(|(chunk, data)| RawChunk {
                filter_mask: chunk.filter_mask,
                data,
            })
            .collect())
    }

    fn read_manifest_chunk_payloads(&self, chunks: &[ManifestChunk]) -> Result<Vec<Vec<u8>>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        let mut total_bytes = 0usize;
        let mut lengths: Vec<usize> = Vec::with_capacity(chunks.len());
        for c in chunks {
            let len = check_encoded_chunk_budget(
                c.length,
                self.context.max_chunk_bytes,
                &self.context.security_limits,
                "batched raw chunk read",
            )?;
            total_bytes = total_bytes.checked_add(len).ok_or_else(|| {
                Error::ResourceLimit("batched raw chunk read size overflow".into())
            })?;
            if total_bytes > self.context.max_read_bytes {
                return Err(Error::ResourceLimit(format!(
                    "batched raw chunk read ({total_bytes} bytes) exceeds max_read_bytes ({})",
                    self.context.max_read_bytes
                )));
            }
            lengths.push(len);
        }
        self.context
            .security_state
            .try_reserve_alloc(total_bytes, &self.context.security_limits)
            .map_err(Error::ResourceLimit)?;

        let mut buffers: Vec<Vec<u8>> = lengths
            .iter()
            .map(|&len| {
                let mut v = Vec::new();
                v.try_reserve_exact(len).map_err(|err| {
                    Error::ResourceLimit(format!(
                        "batched raw chunk allocation failed for {len} bytes: {err}"
                    ))
                })?;
                v.resize(len, 0);
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut read_order: Vec<usize> = (0..chunks.len()).collect();
        read_order.sort_by_key(|&i| chunks[i].offset);
        let mut sorted_bufs: Vec<(u64, Vec<u8>)> = Vec::with_capacity(chunks.len());
        for &idx in &read_order {
            let buf = std::mem::take(&mut buffers[idx]);
            sorted_bufs.push((chunks[idx].offset, buf));
        }
        {
            let mut ops: Vec<(u64, &mut [u8])> = sorted_bufs
                .iter_mut()
                .map(|(off, buf)| (*off, buf.as_mut_slice()))
                .collect();
            self.context.storage.read_ranges_into(&mut ops)?;
        }
        for (&idx, (_, buf)) in read_order.iter().zip(sorted_bufs.into_iter()) {
            buffers[idx] = buf;
        }
        Ok(buffers)
    }

    /// Extract a metadata-only [`ChunkManifest`] for this dataset without
    /// reading any chunk payload bytes.
    pub fn chunk_manifest(&self) -> Result<ChunkManifest> {
        let shape = self.dataspace.dims.clone();
        let ndim = shape.len();
        let element_size = self.raw_element_size()?;
        let byte_order = datatype_byte_order(&self.datatype);
        let fill_value = self.try_fill_value()?.and_then(|fv| fv.value.clone());
        let filters = self
            .filters
            .as_ref()
            .map(|fp| fp.filters.clone())
            .unwrap_or_default();

        match &self.layout {
            DataLayout::Chunked {
                address,
                dims,
                chunk_indexing,
                ..
            } => {
                let chunk_shape: Vec<u64> = dims.iter().map(|&d| u64::from(d)).collect();
                validate_chunk_shape(&shape, &chunk_shape)?;
                let chunk_grid_shape: Vec<u64> = shape
                    .iter()
                    .zip(&chunk_shape)
                    .map(|(&extent, &cd)| extent.div_ceil(cd))
                    .collect();
                let mut chunks = Vec::new();
                if !Cursor::is_undefined_offset(*address, self.offset_size()) {
                    let entries = self.collect_chunk_entries(
                        *address,
                        dims,
                        chunk_indexing.as_ref(),
                        ChunkEntrySelection {
                            shape: &shape,
                            ndim,
                            elem_size: element_size,
                            chunk_bounds: None,
                        },
                    )?;
                    let default_chunk_bytes = chunk_shape
                        .iter()
                        .try_fold(1u64, |acc, &d| checked_mul_u64(acc, d, "chunk elements"))
                        .and_then(|elems| {
                            checked_mul_u64(elems, element_size as u64, "unfiltered chunk size")
                        })?;
                    chunks.reserve(entries.len());
                    for entry in entries {
                        if Cursor::is_undefined_offset(entry.address, self.offset_size()) {
                            continue;
                        }
                        if entry.offsets.len() != ndim {
                            return Err(Error::InvalidData(
                                "chunk offset rank does not match dataset rank".into(),
                            ));
                        }
                        let chunk_coords: Vec<u64> = entry
                            .offsets
                            .iter()
                            .zip(&chunk_shape)
                            .map(|(&off, &cd)| off.checked_div(cd).unwrap_or(0))
                            .collect();
                        let length = if entry.size > 0 {
                            entry.size
                        } else {
                            default_chunk_bytes
                        };
                        chunks.push(ManifestChunk {
                            chunk_coords,
                            offsets: entry.offsets,
                            offset: entry.address,
                            length,
                            filter_mask: entry.filter_mask,
                        });
                    }
                    chunks.sort_by(|a, b| a.chunk_coords.cmp(&b.chunk_coords));
                }
                Ok(ChunkManifest {
                    dataset_name: self.name.clone(),
                    dataset_shape: shape,
                    chunk_grid_shape,
                    chunk_shape,
                    datatype: self.datatype.clone(),
                    byte_order,
                    element_size,
                    fill_value,
                    layout: ManifestLayout::Chunked,
                    filters,
                    chunks,
                    inline_data: None,
                })
            }
            DataLayout::Contiguous { address, size } => {
                let chunk_grid_shape = if shape.contains(&0) {
                    shape.iter().map(|&d| u64::from(d > 0)).collect()
                } else {
                    vec![1u64; ndim]
                };
                if self.external_files.is_some() {
                    return Ok(ChunkManifest {
                        dataset_name: self.name.clone(),
                        chunk_shape: shape.clone(),
                        dataset_shape: shape,
                        chunk_grid_shape,
                        datatype: self.datatype.clone(),
                        byte_order,
                        element_size,
                        fill_value,
                        layout: ManifestLayout::External,
                        filters,
                        chunks: Vec::new(),
                        inline_data: None,
                    });
                }
                let chunks = if Cursor::is_undefined_offset(*address, self.offset_size())
                    || *size == 0
                    || shape.contains(&0)
                {
                    Vec::new()
                } else {
                    vec![ManifestChunk {
                        chunk_coords: vec![0u64; ndim],
                        offsets: vec![0u64; ndim],
                        offset: *address,
                        length: *size,
                        filter_mask: 0,
                    }]
                };
                Ok(ChunkManifest {
                    dataset_name: self.name.clone(),
                    chunk_shape: shape.clone(),
                    dataset_shape: shape,
                    chunk_grid_shape,
                    datatype: self.datatype.clone(),
                    byte_order,
                    element_size,
                    fill_value,
                    layout: ManifestLayout::Contiguous,
                    filters,
                    chunks,
                    inline_data: None,
                })
            }
            DataLayout::Compact { data } => {
                let chunk_grid_shape = if shape.contains(&0) {
                    shape.iter().map(|&d| u64::from(d > 0)).collect()
                } else {
                    vec![1u64; ndim]
                };
                Ok(ChunkManifest {
                    dataset_name: self.name.clone(),
                    chunk_shape: shape.clone(),
                    dataset_shape: shape,
                    chunk_grid_shape,
                    datatype: self.datatype.clone(),
                    byte_order,
                    element_size,
                    fill_value,
                    layout: ManifestLayout::Compact,
                    filters,
                    chunks: Vec::new(),
                    inline_data: Some(data.clone()),
                })
            }
            DataLayout::Virtual { .. } => Ok(ChunkManifest {
                dataset_name: self.name.clone(),
                chunk_shape: shape.clone(),
                dataset_shape: shape,
                chunk_grid_shape: vec![0u64; ndim],
                datatype: self.datatype.clone(),
                byte_order,
                element_size,
                fill_value,
                layout: ManifestLayout::Virtual,
                filters,
                chunks: Vec::new(),
                inline_data: None,
            }),
        }
    }

    /// Fill value, if defined. In lazy metadata mode, resolves a `_FillValue`
    /// attribute fallback on first access.
    pub fn fill_value(&self) -> Option<&FillValueMessage> {
        self.try_fill_value().ok().flatten()
    }

    /// Fallible variant of [`Dataset::fill_value`] for lazy metadata mode.
    pub fn try_fill_value(&self) -> Result<Option<&FillValueMessage>> {
        if let Some(fv) = self.fill_value.get() {
            return Ok(fv.as_ref());
        }
        let attrs = self.load_raw_attributes()?;
        let fallback = extract_attr_fill_value(attrs, &self.datatype, self.offset_size());
        Ok(self.fill_value.get_or_init(|| fallback).as_ref())
    }

    fn load_raw_attributes(&self) -> Result<&Arc<[AttributeMessage]>> {
        if let Some(attrs) = self.attributes.get() {
            return Ok(attrs);
        }
        let header = self.context.get_or_parse_header(self.data_address)?;
        let parsed = collect_attribute_messages_storage(
            header.as_ref(),
            self.context.storage.as_ref(),
            self.offset_size(),
            self.length_size(),
            Some(self.context.filter_registry.as_ref()),
            self.context.security_limits.max_attrs_per_object,
            self.context.max_object_header_bytes,
            Some((
                &self.context.security_limits,
                self.context.security_state.as_ref(),
            )),
            |heap_id, msg_type| self.context.resolve_sohm_message(heap_id, msg_type),
        )?;
        Ok(self.attributes.get_or_init(|| parsed.into()))
    }

    /// Dataset attributes.
    pub fn attributes(&self) -> Vec<Attribute> {
        self.try_attributes().unwrap_or_default()
    }

    /// Fallible variant of [`Dataset::attributes`] that surfaces errors in lazy metadata mode.
    pub fn try_attributes(&self) -> Result<Vec<Attribute>> {
        Ok(self
            .load_raw_attributes()?
            .iter()
            .map(|a| attribute_from_message_storage(a, self.context.as_ref()))
            .collect())
    }

    /// Borrow the parsed HDF5 attribute messages on this dataset without
    /// cloning payloads or eagerly decoding variable-length strings.
    pub fn attribute_messages(&self) -> Result<&[AttributeMessage]> {
        Ok(self.load_raw_attributes()?.as_ref())
    }

    /// Borrow a single parsed HDF5 attribute message by name without cloning.
    pub fn attribute_message(&self, name: &str) -> Result<&AttributeMessage> {
        self.load_raw_attributes()?
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| Error::AttributeNotFound(name.to_string()))
    }

    /// Check whether this dataset has an attribute with the given `name`.
    pub fn has_attribute(&self, name: &str) -> Result<bool> {
        Ok(self.load_raw_attributes()?.iter().any(|a| a.name == name))
    }

    /// The exact bytes of the dataset's datatype message, as stored: the
    /// encoding [`Dataset::dtype`] was parsed from, including fields that
    /// parsing normalizes (padding and reserved bits, compound member layout).
    /// For a committed datatype, the bytes of the committed type's message.
    /// The object header is parsed again on first use.
    pub fn raw_datatype(&self) -> Result<Vec<u8>> {
        if let Some(raw) = self.raw_datatype.get() {
            return Ok(raw.clone());
        }
        let (_, captured) = self.context.parse_header_capturing(self.data_address)?;
        let mut datatypes = captured.datatypes.into_iter();
        let raw = match (datatypes.next(), datatypes.next()) {
            (Some(raw), None) => raw,
            (None, _) => return Err(Error::InvalidData("dataset has no datatype message".into())),
            _ => {
                return Err(Error::InvalidData(
                    "dataset has more than one datatype message".into(),
                ))
            }
        };
        Ok(self.raw_datatype.get_or_init(|| raw).clone())
    }

    /// The dataset's attributes as stored, each with the exact bytes of its
    /// datatype (see [`crate::RawAttribute`]). Values are not decoded; the
    /// object header is parsed again for each call.
    pub fn raw_attributes(&self) -> Result<Vec<crate::RawAttribute>> {
        crate::attribute_api::collect_raw_attributes(&self.context, self.data_address)
    }

    /// Find an attribute by name.
    pub fn attribute(&self, name: &str) -> Result<Attribute> {
        self.try_attribute(name)
    }

    /// Fallible variant of [`Dataset::attribute`] for lazy metadata mode.
    pub fn try_attribute(&self, name: &str) -> Result<Attribute> {
        self.load_raw_attributes()?
            .iter()
            .find(|a| a.name == name)
            .map(|a| attribute_from_message_storage(a, self.context.as_ref()))
            .ok_or_else(|| Error::AttributeNotFound(name.to_string()))
    }

    /// Read a scalar string dataset or single string element.
    ///
    /// Use [`Dataset::read_strings`] when the dataset contains multiple strings.
    pub fn read_string(&self) -> Result<String> {
        let mut strings = self.read_strings()?;
        match strings.len() {
            1 => Ok(strings.swap_remove(0)),
            0 => Err(Error::InvalidData(format!(
                "dataset '{}' contains no string elements",
                self.name
            ))),
            count => Err(Error::InvalidData(format!(
                "dataset '{}' contains {count} string elements; use read_strings()",
                self.name
            ))),
        }
    }

    /// Read all string elements from a string-typed dataset.
    pub fn read_strings(&self) -> Result<Vec<String>> {
        match &self.datatype {
            Datatype::String {
                size: StringSize::Fixed(len),
                encoding,
                padding,
            } => {
                let elem_size = *len as usize;
                let max_str = self.context.security_limits.max_string_bytes;
                if elem_size > max_str {
                    return Err(Error::ResourceLimit(format!(
                        "fixed string dataset '{}' element length {elem_size} exceeds max_string_bytes ({max_str})",
                        self.name
                    )));
                }
                let count = checked_usize(self.num_elements()?, "dataset string element count")?;
                self.check_vlen_element_limit(count)?;
                let expected_bytes =
                    checked_mul_usize(count, elem_size, "dataset string byte size")?;
                let raw = self.read_raw_bytes()?;
                if raw.len() < expected_bytes {
                    return Err(Error::InvalidData(format!(
                        "dataset '{}' string data too short: need {} bytes, have {}",
                        self.name,
                        expected_bytes,
                        raw.len()
                    )));
                }

                let mut strings = Vec::with_capacity(count);
                for i in 0..count {
                    let start = i * elem_size;
                    let end = start + elem_size;
                    strings.push(decode_string(&raw[start..end], *padding, *encoding)?);
                }
                Ok(strings)
            }
            Datatype::String {
                size: StringSize::Variable,
                encoding,
                padding,
            } => {
                let count = checked_usize(self.num_elements()?, "dataset string element count")?;
                self.check_vlen_element_limit(count)?;
                let ref_size = 4 + self.offset_size() as usize + 4;
                let expected_bytes =
                    checked_mul_usize(count, ref_size, "dataset string reference byte size")?;
                let raw = self.read_raw_bytes()?;
                if raw.len() < expected_bytes {
                    return Err(Error::InvalidData(format!(
                        "dataset '{}' vlen string data too short: need {} bytes, have {}",
                        self.name,
                        expected_bytes,
                        raw.len()
                    )));
                }

                self.prefetch_vlen_global_heaps(&raw[..expected_bytes]);
                let mut strings = Vec::with_capacity(count);
                for i in 0..count {
                    let offset = i * ref_size;
                    strings.push(read_one_vlen_string_storage(
                        &raw,
                        offset,
                        self.context.as_ref(),
                        *padding,
                        *encoding,
                    )?);
                }
                Ok(strings)
            }
            Datatype::VarLen {
                base,
                kind: VarLenKind::String,
                encoding,
                padding,
            } => {
                if !base.is_vlen_string_base() {
                    return Err(Error::TypeMismatch {
                        expected: "String dataset".into(),
                        actual: format!("{:?}", self.datatype),
                    });
                }

                let count = checked_usize(self.num_elements()?, "dataset string element count")?;
                self.check_vlen_element_limit(count)?;
                let ref_size = 4 + self.offset_size() as usize + 4;
                let expected_bytes =
                    checked_mul_usize(count, ref_size, "dataset string reference byte size")?;
                let raw = self.read_raw_bytes()?;
                if raw.len() < expected_bytes {
                    return Err(Error::InvalidData(format!(
                        "dataset '{}' vlen byte string data too short: need {} bytes, have {}",
                        self.name,
                        expected_bytes,
                        raw.len()
                    )));
                }

                self.prefetch_vlen_global_heaps(&raw[..expected_bytes]);
                let mut strings = Vec::with_capacity(count);
                for i in 0..count {
                    let offset = i * ref_size;
                    let ref_bytes = &raw[offset..offset + ref_size];
                    let value = resolve_vlen_bytes_storage(ref_bytes, self.context.as_ref())?;
                    strings.push(decode_string(&value, *padding, *encoding)?);
                }
                Ok(strings)
            }
            _ => Err(Error::TypeMismatch {
                expected: "String dataset".into(),
                actual: format!("{:?}", self.datatype),
            }),
        }
    }

    fn check_vlen_element_limit(&self, count: usize) -> Result<()> {
        let max_vlen = self.context.security_limits.max_vlen_elements;
        if count > max_vlen {
            return Err(Error::ResourceLimit(format!(
                "vlen string dataset '{}' has {count} elements, exceeding max_vlen_elements ({max_vlen})",
                self.name
            )));
        }
        Ok(())
    }

    /// Total number of elements in the dataset.
    pub fn num_elements(&self) -> Result<u64> {
        Ok(self.dataspace.num_elements()?)
    }

    /// Refuse a read of `elements` elements whose decoded bytes exceed the
    /// file's read limit, before anything is allocated for it.
    pub(crate) fn check_read_budget(&self, elements: u64) -> Result<()> {
        let limit = self
            .context
            .max_read_bytes
            .min(self.context.security_limits.max_total_alloc_bytes);
        if limit == usize::MAX {
            return Ok(());
        }
        let elem_size = u64::try_from(self.raw_element_size()?).unwrap_or(u64::MAX);
        let bytes = elements.saturating_mul(elem_size);
        if bytes > u64::try_from(limit).unwrap_or(u64::MAX) {
            return Err(Error::ResourceLimit(format!(
                "read of {elements} elements ({bytes} bytes) exceeds the {limit} byte read limit"
            )));
        }
        Ok(())
    }

    /// [`Dataset::check_read_budget`] for the whole dataset.
    fn check_full_read_budget(&self) -> Result<()> {
        self.check_read_budget(self.num_elements()?)
    }

    /// Read the entire dataset into an n-dimensional array.
    pub fn read_array<T: H5Type>(&self) -> Result<ArrayD<T>> {
        let result = self
            .check_full_read_budget()
            .and_then(|()| match &self.layout {
                DataLayout::Compact { data } => self.read_compact::<T>(data),
                DataLayout::Contiguous { address, size } => {
                    self.read_contiguous::<T>(*address, *size)
                }
                DataLayout::Chunked {
                    address,
                    dims,
                    element_size,
                    chunk_indexing,
                } => self.read_chunked::<T>(*address, dims, *element_size, chunk_indexing.as_ref()),
                DataLayout::Virtual {
                    heap_address,
                    heap_index,
                } => self.read_virtual_array::<T>(*heap_address, *heap_index),
            });
        result.map_err(|e| e.with_context(&self.name))
    }

    /// Read the entire dataset into a caller-provided typed buffer.
    pub fn read_into<T: H5Type>(&self, dst: &mut [T]) -> Result<()> {
        let result = (|| {
            let element_count = checked_usize(self.num_elements()?, "dataset element count")?;
            if dst.len() != element_count {
                return Err(Error::InvalidData(format!(
                    "destination has {} elements, dataset requires {}",
                    dst.len(),
                    element_count
                )));
            }

            let elem_size = self.raw_element_size()?;
            if self.bit_layout.is_none()
                && T::native_copy_compatible(&self.datatype)
                && std::mem::size_of::<T>() == elem_size
            {
                // SAFETY: `dst` is a live, contiguous mutable slice, and the
                // checked byte length exactly covers its initialized elements.
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst.as_mut_ptr() as *mut u8,
                        checked_mul_usize(dst.len(), elem_size, "destination byte length")?,
                    )
                };
                return self.read_raw_bytes_into_inner(dst_bytes);
            }

            let array = self.read_array::<T>()?;
            let values = array.as_slice_memory_order().ok_or_else(|| {
                Error::InvalidData("decoded array is not contiguous in memory order".into())
            })?;
            dst.clone_from_slice(values);
            Ok(())
        })();

        result.map_err(|e| e.with_context(&self.name))
    }

    /// Read the entire dataset using internal chunk-level parallelism when possible.
    ///
    /// Non-chunked datasets fall back to `read_array`.
    #[cfg(feature = "rayon")]
    pub fn read_array_parallel<T: H5Type>(&self) -> Result<ArrayD<T>> {
        self.check_full_read_budget()?;
        match &self.layout {
            DataLayout::Chunked {
                address,
                dims,
                element_size,
                chunk_indexing,
            } => self.read_chunked_parallel::<T>(
                *address,
                dims,
                *element_size,
                chunk_indexing.as_ref(),
            ),
            _ => self.read_array::<T>(),
        }
    }

    /// Read the entire dataset using the provided Rayon thread pool.
    ///
    /// Non-chunked datasets fall back to `read_array`.
    #[cfg(feature = "rayon")]
    pub fn read_array_in_pool<T: H5Type>(
        &self,
        pool: &crate::parallel::ThreadPool,
    ) -> Result<ArrayD<T>> {
        self.check_full_read_budget()?;
        match &self.layout {
            DataLayout::Chunked {
                address,
                dims,
                element_size,
                chunk_indexing,
            } => {
                let mut out: Option<Result<ArrayD<T>>> = None;
                crate::parallel::run_in_pool_erased(pool, &mut || {
                    out = Some(self.read_chunked_parallel::<T>(
                        *address,
                        dims,
                        *element_size,
                        chunk_indexing.as_ref(),
                    ));
                });
                match out {
                    Some(res) => res,
                    None => Err(Error::InvalidData(
                        "thread pool task did not execute".into(),
                    )),
                }
            }
            _ => self.read_array::<T>(),
        }
    }

    /// Read a hyperslab of the dataset using chunk-level parallelism when possible.
    ///
    /// Chunked datasets decompress overlapping chunks in parallel via Rayon.
    /// Non-chunked layouts fall back to `read_slice`.
    #[cfg(feature = "rayon")]
    pub fn read_slice_parallel<T: H5Type>(&self, selection: &SliceInfo) -> Result<ArrayD<T>> {
        let resolved = normalize_selection(selection, &self.dataspace.dims)?;
        self.check_read_budget(resolved.result_elements as u64)?;

        match &self.layout {
            DataLayout::Chunked {
                address,
                dims,
                element_size,
                chunk_indexing,
            } => self.read_chunked_slice_parallel::<T>(
                *address,
                dims,
                *element_size,
                chunk_indexing.as_ref(),
                selection,
                &resolved,
            ),
            DataLayout::Virtual {
                heap_address,
                heap_index,
            } => self.read_virtual_slice::<T>(*heap_address, *heap_index, selection),
            _ => self.read_slice::<T>(selection),
        }
    }

    /// Read a hyperslab of the dataset.
    pub fn read_slice<T: H5Type>(&self, selection: &SliceInfo) -> Result<ArrayD<T>> {
        let resolved = normalize_selection(selection, &self.dataspace.dims)?;
        self.check_read_budget(resolved.result_elements as u64)?;

        match &self.layout {
            DataLayout::Contiguous { address, size } => {
                self.read_contiguous_slice::<T>(*address, *size, &resolved)
            }
            DataLayout::Compact { data } => self.read_compact_slice::<T>(data, selection),
            DataLayout::Chunked {
                address,
                dims,
                element_size,
                chunk_indexing,
            } => self.read_chunked_slice::<T>(
                *address,
                dims,
                *element_size,
                chunk_indexing.as_ref(),
                selection,
                &resolved,
            ),
            DataLayout::Virtual {
                heap_address,
                heap_index,
            } => self.read_virtual_slice::<T>(*heap_address, *heap_index, selection),
        }
    }

    fn read_compact<T: H5Type>(&self, data: &[u8]) -> Result<ArrayD<T>> {
        self.validate_allocated_raw_data_len("compact", data.len())?;
        self.decode_raw_data::<T>(data)
    }

    /// Check an encoded chunk byte length against `max_chunk_bytes` and `SecurityLimits`.
    pub fn check_encoded_chunk_budget(&self, raw_len: u64, context: &str) -> Result<usize> {
        check_encoded_chunk_budget(
            raw_len,
            self.context.max_chunk_bytes,
            &self.context.security_limits,
            context,
        )
    }

    /// Check a decoded chunk shape against `max_chunk_bytes` and `SecurityLimits`.
    pub fn check_decoded_chunk_budget(
        &self,
        chunk_shape: &[u64],
        elem_size: usize,
    ) -> Result<usize> {
        let (expected_len, _) =
            check_chunk_budget(chunk_shape, elem_size, self.context.max_chunk_bytes)?;
        self.context
            .security_limits
            .check_chunk_bytes(
                u64::try_from(expected_len).unwrap_or(u64::MAX),
                "decoded chunk",
            )
            .map_err(Error::ResourceLimit)?;
        Ok(expected_len)
    }

    #[inline]
    pub(crate) fn chunk_cache_capacity_bytes(&self) -> usize {
        self.chunk_cache.capacity_bytes()
    }

    #[inline]
    pub(crate) fn reserve_alloc(&self, bytes: usize) -> Result<()> {
        self.context
            .security_state
            .try_reserve_alloc(bytes, &self.context.security_limits)
            .map_err(Error::ResourceLimit)
    }

    /// Read a hyperslab as raw on-disk element bytes without datatype conversion.
    pub fn read_raw_slice_bytes(&self, selection: &SliceInfo) -> Result<Vec<u8>> {
        let result: Result<Vec<u8>> = (|| {
            let shape = &self.dataspace.dims;
            let resolved = normalize_selection(selection, shape)?;
            self.check_read_budget(resolved.result_elements as u64)?;
            let elem_size = self.raw_element_size()?;
            let result_total_bytes = checked_mul_usize(
                resolved.result_elements,
                elem_size,
                "raw slice result size in bytes",
            )?;
            if resolved.result_elements == 0 {
                return Ok(Vec::new());
            }
            if selection_covers_full_dataset(&resolved, shape) {
                return self.read_raw_bytes();
            }
            match &self.layout {
                DataLayout::Compact { data } => {
                    self.validate_allocated_raw_data_len("compact", data.len())?;
                    self.reserve_alloc(result_total_bytes)?;
                    self.gather_compact_slice_bytes(data, &resolved, elem_size, result_total_bytes)
                }
                DataLayout::Contiguous { address, size } => {
                    if self.external_files.is_none()
                        && (Cursor::is_undefined_offset(*address, self.offset_size()) || *size == 0)
                    {
                        self.reserve_alloc(result_total_bytes)?;
                        return self.make_output_buffer(result_total_bytes);
                    }
                    if self.external_files.is_none() {
                        self.validate_allocated_raw_data_len(
                            "contiguous",
                            checked_usize(*size, "contiguous dataset size")?,
                        )?;
                    }
                    self.reserve_alloc(result_total_bytes)?;
                    let dataset_strides = row_major_strides(shape, "contiguous dataset stride")?;
                    let result_dims = resolved.result_dims_with_collapsed();
                    let result_strides = result_strides_for_dims(&result_dims)?;
                    self.read_contiguous_slice_bytes_direct(
                        *address,
                        *size,
                        &resolved,
                        ContiguousSliceDirectLayout {
                            dataset_strides: &dataset_strides,
                            result_strides: &result_strides,
                            elem_size,
                            result_total_bytes,
                        },
                    )
                }
                DataLayout::Chunked {
                    address,
                    dims,
                    chunk_indexing,
                    ..
                } => {
                    if Cursor::is_undefined_offset(*address, self.offset_size()) {
                        self.reserve_alloc(result_total_bytes)?;
                        return self.make_output_buffer(result_total_bytes);
                    }
                    let prep = self.prepare_chunk_slice_read(
                        *address,
                        dims,
                        chunk_indexing.as_ref(),
                        elem_size,
                        &resolved,
                    )?;
                    self.reserve_alloc(result_total_bytes)?;
                    self.read_chunked_slice_bytes_from_prep(*address, elem_size, &resolved, &prep)
                }
                DataLayout::Virtual {
                    heap_address,
                    heap_index,
                } => self.read_virtual_slice_raw_bytes(*heap_address, *heap_index, &resolved),
            }
        })();
        result.map_err(|e| e.with_context(&self.name))
    }

    fn gather_compact_slice_bytes(
        &self,
        data: &[u8],
        resolved: &ResolvedSelection,
        elem_size: usize,
        result_total_bytes: usize,
    ) -> Result<Vec<u8>> {
        let shape = &self.dataspace.dims;
        let ndim = shape.len();
        if ndim == 0 {
            return Ok(data[..elem_size].to_vec());
        }
        let dataset_strides = row_major_strides(shape, "compact dataset stride")?;
        let result_dims = resolved.result_dims_with_collapsed();
        let result_strides = result_strides_for_dims(&result_dims)?;
        let mut out = self.make_output_buffer(result_total_bytes)?;
        let mut coords = vec![0usize; ndim];
        for _ in 0..resolved.result_elements {
            let mut src_elem = 0usize;
            let mut dst_elem = 0usize;
            for d in 0..ndim {
                let c = coords[d];
                let s_idx = checked_add_u64(
                    resolved.dims[d].start,
                    checked_mul_u64(
                        u64::try_from(c).map_err(|_| {
                            Error::InvalidData("compact slice coord exceeds u64".into())
                        })?,
                        resolved.dims[d].step,
                        "compact slice coord",
                    )?,
                    "compact slice coord",
                )?;
                let s_idx = checked_usize(s_idx, "compact slice index")?;
                src_elem = checked_add_usize(
                    src_elem,
                    checked_mul_usize(s_idx, dataset_strides[d], "compact src")?,
                    "compact src",
                )?;
                dst_elem = checked_add_usize(
                    dst_elem,
                    checked_mul_usize(c, result_strides[d], "compact dst")?,
                    "compact dst",
                )?;
            }
            let src_start = checked_mul_usize(src_elem, elem_size, "compact src byte")?;
            let dst_start = checked_mul_usize(dst_elem, elem_size, "compact dst byte")?;
            let src = data
                .get(src_start..src_start + elem_size)
                .ok_or_else(|| Error::InvalidData("compact slice source out of bounds".into()))?;
            let dst = out
                .get_mut(dst_start..dst_start + elem_size)
                .ok_or_else(|| Error::InvalidData("compact slice dst out of bounds".into()))?;
            dst.copy_from_slice(src);
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < resolved.dims[d].count {
                    break;
                }
                coords[d] = 0;
            }
        }
        Ok(out)
    }

    /// Read the dataset as logical element bytes.
    ///
    /// The returned bytes are after layout handling, chunk decompression, filter
    /// decoding, external raw-data resolution, and fill-value materialization.
    /// Numeric values remain in the dataset datatype's byte order.
    pub fn read_raw_bytes(&self) -> Result<Vec<u8>> {
        let result: Result<Vec<u8>> = (|| {
            self.check_full_read_budget()?;
            let total_bytes = self.raw_byte_len()?;
            let mut output = try_zeroed_bytes(total_bytes)?;
            self.read_raw_bytes_into_inner(&mut output)?;
            Ok(output)
        })();

        result.map_err(|e| e.with_context(&self.name))
    }

    /// Number of logical raw bytes in the entire dataset.
    pub fn raw_byte_len(&self) -> Result<usize> {
        let elem_size = self.raw_element_size()?;
        let total_elements = checked_usize(self.num_elements()?, "dataset element count")?;
        checked_mul_usize(total_elements, elem_size, "dataset size in bytes")
    }

    /// Read logical raw bytes into a caller-provided buffer.
    ///
    /// The destination length must match [`Dataset::raw_byte_len`]. Numeric
    /// values remain in the dataset datatype's byte order.
    pub fn read_raw_bytes_into(&self, dst: &mut [u8]) -> Result<()> {
        let result: Result<()> = (|| {
            let total_bytes = self.raw_byte_len()?;
            if dst.len() != total_bytes {
                return Err(Error::InvalidData(format!(
                    "destination has {} bytes, dataset requires {}",
                    dst.len(),
                    total_bytes
                )));
            }
            self.read_raw_bytes_into_inner(dst)
        })();

        result.map_err(|e| e.with_context(&self.name))
    }

    /// Read logical raw bytes converted to native-endian numeric fields.
    pub fn read_native_bytes(&self) -> Result<Vec<u8>> {
        let result: Result<Vec<u8>> = (|| {
            self.check_full_read_budget()?;
            let total_bytes = self.raw_byte_len()?;
            let mut output = try_zeroed_bytes(total_bytes)?;
            self.read_raw_bytes_into_inner(&mut output)?;
            self.decode_native_bytes(&mut output)?;
            Ok(output)
        })();

        result.map_err(|e| e.with_context(&self.name))
    }

    /// Read logical raw bytes into a buffer and convert numeric fields to native endian.
    pub fn read_native_bytes_into(&self, dst: &mut [u8]) -> Result<()> {
        let result: Result<()> = (|| {
            let total_bytes = self.raw_byte_len()?;
            if dst.len() != total_bytes {
                return Err(Error::InvalidData(format!(
                    "destination has {} bytes, dataset requires {}",
                    dst.len(),
                    total_bytes
                )));
            }
            self.read_raw_bytes_into_inner(dst)?;
            self.decode_native_bytes(dst)
        })();

        result.map_err(|e| e.with_context(&self.name))
    }

    fn read_raw_bytes_into_inner(&self, dst: &mut [u8]) -> Result<()> {
        match &self.layout {
            DataLayout::Compact { data } => {
                self.validate_allocated_raw_data_len("compact", data.len())?;
                dst.copy_from_slice(data);
                Ok(())
            }
            DataLayout::Contiguous { address, size } => {
                self.read_contiguous_bytes_into(*address, *size, dst)
            }
            DataLayout::Chunked {
                address,
                dims,
                element_size: _,
                chunk_indexing,
            } => self.read_chunked_bytes_into(*address, dims, chunk_indexing.as_ref(), dst),
            DataLayout::Virtual {
                heap_address,
                heap_index,
            } => self.read_virtual_bytes_into(*heap_address, *heap_index, dst),
        }
    }

    /// Size in bytes of one HDF5 variable-length reference in this file.
    pub fn vlen_reference_size(&self) -> usize {
        4 + self.offset_size() as usize + 4
    }

    /// Size in bytes of one logical raw element in this file.
    ///
    /// Variable-length strings and sequences are stored as global-heap
    /// references whose width depends on the file offset size.
    pub fn raw_element_size(&self) -> Result<usize> {
        raw_element_size_for_datatype(&self.datatype, self.vlen_reference_size())
    }

    /// Prefetch the specified global heap collection addresses into the file's
    /// cache using a speculative 4 KiB multi-range read.
    pub fn prefetch_global_heaps(&self, addresses: &[u64]) {
        self.context.prefetch_global_heaps(addresses);
    }

    /// Scan a contiguous raw element buffer matching this dataset's datatype for
    /// top-level variable-length global heap references (including nested compound
    /// and array datatypes) and prefetch their uncached collections.
    pub fn prefetch_vlen_global_heaps(&self, raw: &[u8]) {
        if self.context.storage.is_zero_copy() || !datatype_contains_vlen(&self.datatype) {
            return;
        }
        let Ok(elem_size) = self.raw_element_size() else {
            return;
        };
        if elem_size == 0 || raw.len() < elem_size {
            return;
        }
        let offset_size = self.offset_size();
        let ref_size = self.vlen_reference_size();
        let mut addresses = Vec::with_capacity(raw.len() / elem_size);
        for elem in raw.chunks_exact(elem_size) {
            collect_vlen_heap_addresses_from_value(
                &self.datatype,
                elem,
                offset_size,
                ref_size,
                &mut addresses,
            );
        }
        self.context.prefetch_global_heaps(&addresses);
    }

    /// Scan an iterator of raw element slices matching this dataset's datatype for
    /// top-level variable-length global heap references and prefetch their uncached
    /// collections.
    pub fn prefetch_vlen_global_heaps_for_elements<'a>(
        &self,
        elements: impl IntoIterator<Item = &'a [u8]>,
    ) {
        if self.context.storage.is_zero_copy() || !datatype_contains_vlen(&self.datatype) {
            return;
        }
        let offset_size = self.offset_size();
        let ref_size = self.vlen_reference_size();
        let mut addresses = Vec::new();
        for elem in elements {
            collect_vlen_heap_addresses_from_value(
                &self.datatype,
                elem,
                offset_size,
                ref_size,
                &mut addresses,
            );
        }
        self.context.prefetch_global_heaps(&addresses);
    }

    /// Resolve one HDF5 variable-length reference into logical element bytes.
    ///
    /// `base_element_size` is the byte width of one value in the vlen sequence.
    /// The sequence length stored in the reference is interpreted as an element
    /// count and multiplied by this size.
    pub fn resolve_vlen_reference_bytes(
        &self,
        reference: &[u8],
        base_element_size: usize,
    ) -> Result<Vec<u8>> {
        self.context
            .resolve_vlen_reference_bytes(reference, base_element_size)
            .map_err(|err| err.with_context(&self.name))
    }

    /// Resolve a variable-length global heap reference belonging to dataset
    /// metadata (such as `DIMENSION_LIST`), bounded by `max_object_header_bytes`
    /// and [`crate::SecurityLimits`].
    pub fn resolve_vlen_reference_metadata_bytes(
        &self,
        reference: &[u8],
        base_element_size: usize,
    ) -> Result<Vec<u8>> {
        self.context
            .resolve_vlen_reference_bytes_with_limit(
                reference,
                base_element_size,
                self.context.max_object_header_bytes,
            )
            .map_err(|err| err.with_context(&self.name))
    }

    fn read_contiguous<T: H5Type>(&self, address: u64, size: u64) -> Result<ArrayD<T>> {
        if self.external_files.is_some() {
            let elem_size = self.raw_element_size()?;
            let total_elements = checked_usize(self.num_elements()?, "dataset element count")?;
            let total_bytes =
                checked_mul_usize(total_elements, elem_size, "dataset size in bytes")?;
            let raw = self.read_external_range(0, total_bytes)?;
            return self.decode_raw_data::<T>(&raw);
        }

        if Cursor::is_undefined_offset(address, self.offset_size()) || size == 0 {
            // Dataset with no data written — return fill values
            return self.make_fill_array::<T>();
        }

        let sz = checked_usize(size, "contiguous dataset size")?;
        self.validate_allocated_raw_data_len("contiguous", sz)?;
        if !self.context.storage.is_zero_copy() {
            let elem_size = self.raw_element_size()?;
            if self.can_copy_native::<T>(elem_size) {
                let total_elements = checked_usize(self.num_elements()?, "dataset element count")?;
                let total_bytes =
                    checked_mul_usize(total_elements, elem_size, "dataset size in bytes")?;
                if total_bytes == sz {
                    let mut values: Vec<MaybeUninit<T>> = try_uninit_vec::<T>(total_elements)?;
                    // SAFETY: `MaybeUninit<u8>` has alignment 1 and `values` covers
                    // `total_elements * size_of::<T>() == total_bytes` contiguous bytes.
                    let raw_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            values.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                            total_bytes,
                        )
                    };
                    self.context
                        .storage
                        .read_range_into_uninit(address, raw_dst)?;
                    let mut shape = Vec::with_capacity(self.dataspace.dims.len());
                    for &dim in &self.dataspace.dims {
                        shape.push(checked_usize(dim, "dataset dimension")?);
                    }
                    // SAFETY: `read_range_into_uninit` initialized all `total_bytes`,
                    // and `can_copy_native::<T>` guarantees native-endian valid bit patterns.
                    let values = unsafe { assume_init_vec(values) };
                    return ArrayD::from_shape_vec(IxDyn(&shape), values)
                        .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
                }
            }
        }
        let raw = self.context.read_range(address, sz)?;
        self.decode_raw_data::<T>(raw.as_ref())
    }

    fn read_contiguous_bytes_into(&self, address: u64, size: u64, dst: &mut [u8]) -> Result<()> {
        if self.external_files.is_some() {
            return self.read_external_range_into(0, dst);
        }

        if Cursor::is_undefined_offset(address, self.offset_size()) || size == 0 {
            self.fill_output_buffer(dst);
            return Ok(());
        }

        let sz = checked_usize(size, "contiguous dataset size")?;
        self.validate_allocated_raw_data_len("contiguous", sz)?;
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() != sz {
            return Err(Error::InvalidData(format!(
                "contiguous dataset destination has {} bytes, dataset has {sz}",
                dst.len()
            )));
        }
        self.context.storage.read_range_into(address, dst)
    }

    fn cache_full_dataset_ptr(&self, ptr: *const u8, total_bytes: usize) -> Result<()> {
        let mut cached_bytes = try_uninit_vec::<u8>(total_bytes)?;
        // SAFETY: caller proved full chunk coverage initialized all `total_bytes`
        // at `ptr`, and both allocations are live and distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, cached_bytes.as_mut_ptr().cast::<u8>(), total_bytes);
        }
        // SAFETY: `copy_nonoverlapping` just initialized all `total_bytes` elements.
        let cached_bytes = unsafe { assume_init_u8_vec(cached_bytes) };
        let _ = self.full_dataset_bytes.set(Arc::new(cached_bytes));
        Ok(())
    }

    fn read_external_range(&self, logical_offset: usize, len: usize) -> Result<Vec<u8>> {
        let mut output = vec![0u8; len];
        self.read_external_range_into(logical_offset, &mut output)?;
        Ok(output)
    }

    fn read_external_range_into(&self, logical_offset: usize, dst: &mut [u8]) -> Result<()> {
        self.fill_output_buffer(dst);
        if dst.is_empty() {
            return Ok(());
        }

        let request_start = u64::try_from(logical_offset).map_err(|_| {
            Error::InvalidData("external dataset offset exceeds u64 capacity".to_string())
        })?;
        let request_len = u64::try_from(dst.len()).map_err(|_| {
            Error::InvalidData("external dataset length exceeds u64 capacity".to_string())
        })?;
        let request_end = request_start
            .checked_add(request_len)
            .ok_or_else(|| Error::InvalidData("external dataset range overflows".into()))?;

        for slot in self.external_raw_slots()?.iter() {
            let slot_end = slot.logical_offset.saturating_add(slot.size);
            let overlap_start = request_start.max(slot.logical_offset);
            let overlap_end = request_end.min(slot_end);
            if overlap_start >= overlap_end {
                continue;
            }

            let read_offset = slot
                .file_offset
                .checked_add(overlap_start - slot.logical_offset)
                .ok_or_else(|| Error::InvalidData("external file read offset overflows".into()))?;
            let read_len = checked_usize(overlap_end - overlap_start, "external read length")?;
            let dst_start = checked_usize(overlap_start - request_start, "external read dst")?;
            let dst_end = checked_add_usize(dst_start, read_len, "external read dst end")?;
            let bytes = slot.storage.read_range(read_offset, read_len)?;
            dst[dst_start..dst_end].copy_from_slice(bytes.as_ref());
        }

        Ok(())
    }

    fn external_raw_slots(&self) -> Result<Arc<Vec<ResolvedExternalRawSlot>>> {
        if let Some(slots) = self.external_slots.get() {
            return Ok(slots.clone());
        }

        let slots = Arc::new(self.load_external_raw_slots()?);
        Ok(self.external_slots.get_or_init(|| slots).clone())
    }

    /// Whether a fully materialized dataset of `bytes` may be retained in the
    /// hot full-dataset cache: it must fit both the fixed hot limit and the
    /// configured chunk-cache byte budget (a zero budget disables retention).
    fn hot_full_dataset_fits(&self, bytes: usize) -> bool {
        let budget = self.chunk_cache.capacity_bytes();
        budget != 0 && bytes <= HOT_FULL_DATASET_CACHE_MAX_BYTES.min(budget)
    }

    fn load_external_raw_slots(&self) -> Result<Vec<ResolvedExternalRawSlot>> {
        let Some(external_files) = self.external_files.as_ref() else {
            return Ok(Vec::new());
        };

        let heap = LocalHeap::parse_at_storage(
            self.context.storage.as_ref(),
            external_files.heap_address,
            self.offset_size(),
            self.length_size(),
        )?;

        let mut logical_offset = 0u64;
        let mut slots = Vec::with_capacity(external_files.slots.len());
        for slot in &external_files.slots {
            let filename = heap.get_string_storage_with_security(
                slot.name_offset,
                self.context.storage.as_ref(),
                Some((
                    &self.context.security_limits,
                    self.context.security_state.as_ref(),
                )),
            )?;
            let storage = self
                .context
                .resolve_external_file(&filename)?
                .ok_or_else(|| {
                    Error::Other(format!(
                        "external raw data file '{filename}' could not be resolved"
                    ))
                })?;
            let size = if Cursor::is_undefined_offset(slot.size, self.length_size()) {
                u64::MAX.saturating_sub(logical_offset)
            } else {
                slot.size
            };

            slots.push(ResolvedExternalRawSlot {
                logical_offset,
                storage,
                file_offset: slot.offset,
                size,
            });

            if Cursor::is_undefined_offset(slot.size, self.length_size()) {
                break;
            }
            logical_offset = logical_offset.checked_add(slot.size).ok_or_else(|| {
                Error::InvalidData("external raw data logical offset overflows".into())
            })?;
        }

        Ok(slots)
    }

    fn prepare_full_chunk_read(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        elem_size: usize,
    ) -> Result<PreparedChunkRead> {
        let ndim = self.ndim();
        let shape = &self.dataspace.dims;
        let chunk_shape: Vec<u64> = chunk_dims.iter().map(|&d| d as u64).collect();
        validate_chunk_shape(shape, &chunk_shape)?;
        let dataset_strides = row_major_strides(shape, "dataset stride")?;
        let chunk_strides = row_major_strides(&chunk_shape, "chunk stride")?;

        let mut entries = self.collect_chunk_entries(
            index_address,
            chunk_dims,
            chunk_indexing,
            ChunkEntrySelection {
                shape,
                ndim,
                elem_size,
                chunk_bounds: None,
            },
        )?;

        let full_chunk_coverage = match full_dataset_chunk_bounds(shape, &chunk_shape)? {
            Some((first_chunk, last_chunk)) => validate_chunk_grid_coverage(
                &mut entries,
                shape,
                &chunk_shape,
                &first_chunk,
                &last_chunk,
            )?,
            None if entries.is_empty() => true,
            None => {
                return Err(Error::InvalidData(
                    "chunk index contains entries for an empty dataset".into(),
                ))
            }
        };

        Ok(PreparedChunkRead {
            chunk_shape,
            dataset_strides,
            chunk_strides,
            entries,
            full_chunk_coverage,
        })
    }

    pub(crate) fn prepare_chunk_slice_read(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        elem_size: usize,
        resolved: &ResolvedSelection,
    ) -> Result<PreparedChunkSliceRead> {
        let ndim = self.ndim();
        let shape = &self.dataspace.dims;
        let chunk_shape: Vec<u64> = chunk_dims.iter().map(|&d| d as u64).collect();
        validate_chunk_shape(shape, &chunk_shape)?;
        let mut first_chunk = vec![0u64; ndim];
        let mut last_chunk = vec![0u64; ndim];
        for d in 0..ndim {
            let (first, last) = resolved.dims[d]
                .chunk_index_range(chunk_shape[d])
                .ok_or_else(|| {
                    Error::InvalidData("chunk index range for empty selection".to_string())
                })?;
            first_chunk[d] = first;
            last_chunk[d] = last;
        }

        let mut overlapping = self.collect_chunk_entries(
            index_address,
            chunk_dims,
            chunk_indexing,
            ChunkEntrySelection {
                shape,
                ndim,
                elem_size,
                chunk_bounds: Some((&first_chunk, &last_chunk)),
            },
        )?;
        let fully_covered_grid = validate_chunk_grid_coverage(
            &mut overlapping,
            shape,
            &chunk_shape,
            &first_chunk,
            &last_chunk,
        )?;

        let result_total_bytes = checked_mul_usize(
            resolved.result_elements,
            elem_size,
            "slice result size in bytes",
        )?;
        // Compute result strides (including collapsed dims — they have count=1).
        let result_dims = resolved.result_dims_with_collapsed();
        let mut result_strides = vec![1usize; ndim];
        for d in (0..ndim.saturating_sub(1)).rev() {
            result_strides[d] =
                checked_mul_usize(result_strides[d + 1], result_dims[d + 1], "result stride")?;
        }
        let mut chunk_strides = vec![1usize; ndim];
        for d in (0..ndim.saturating_sub(1)).rev() {
            chunk_strides[d] = checked_mul_usize(
                chunk_strides[d + 1],
                chunk_shape[d + 1] as usize,
                "chunk stride",
            )?;
        }
        let use_unit_stride_fast_path = resolved.is_unit_stride();
        let fully_covered_unit_stride = use_unit_stride_fast_path && fully_covered_grid;

        Ok(PreparedChunkSliceRead {
            chunk_shape,
            overlapping,
            result_total_bytes,
            result_strides,
            chunk_strides,
            use_unit_stride_fast_path,
            fully_covered_unit_stride,
        })
    }

    #[inline]
    pub(crate) fn can_copy_native<T: H5Type>(&self, elem_size: usize) -> bool {
        self.bit_layout.is_none()
            && T::native_copy_compatible(&self.datatype)
            && std::mem::size_of::<T>() == elem_size
    }

    fn begin_typed_full_chunk_read<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
    ) -> Result<FullChunkReadStart<T>> {
        if Cursor::is_undefined_offset(index_address, self.offset_size()) {
            return self.make_fill_array::<T>().map(FullChunkReadStart::Done);
        }

        let elem_size = self.raw_element_size()?;
        let total_elements = checked_usize(self.num_elements()?, "dataset element count")?;
        let total_bytes = checked_mul_usize(total_elements, elem_size, "dataset size in bytes")?;

        if self.hot_full_dataset_fits(total_bytes) {
            if let Some(cached_bytes) = self.full_dataset_bytes.get() {
                return self
                    .decode_raw_data::<T>(cached_bytes)
                    .map(FullChunkReadStart::Done);
            }
        }

        let prepared =
            self.prepare_full_chunk_read(index_address, chunk_dims, chunk_indexing, elem_size)?;
        Ok(FullChunkReadStart::Ready(FullChunkReadPlan {
            elem_size,
            total_elements,
            total_bytes,
            prepared,
        }))
    }

    /// Copy all full chunks directly into a caller-allocated flat byte buffer.
    ///
    /// # Safety
    /// Caller guarantees `flat` points to a valid writable allocation covering the
    /// dataset's full byte length for the duration of this call, and `prep.entries`
    /// has validated unique chunk offsets.
    #[inline(never)]
    unsafe fn copy_full_chunks_into_flat(
        &self,
        index_address: u64,
        prep: &PreparedChunkRead,
        elem_size: usize,
        flat: FlatBufferPtr,
        parallel: bool,
    ) -> Result<()> {
        let shape = &self.dataspace.dims;
        #[cfg(feature = "rayon")]
        if parallel {
            return self.visit_chunks_parallel(
                &prep.entries,
                index_address,
                &prep.chunk_shape,
                elem_size,
                &|entry, data| {
                    // SAFETY: caller guarantees `flat` is live and `prep.entries`
                    // has unique chunk offsets, so parallel copies write disjoint ranges.
                    unsafe {
                        flat.copy_chunk(
                            data,
                            ChunkCopyLayout {
                                chunk_offsets: &entry.offsets,
                                chunk_shape: &prep.chunk_shape,
                                dataset_shape: shape,
                                dataset_strides: &prep.dataset_strides,
                                chunk_strides: &prep.chunk_strides,
                                elem_size,
                            },
                        )
                    }
                },
            );
        }
        let _ = parallel;
        self.visit_chunks(
            &prep.entries,
            index_address,
            &prep.chunk_shape,
            elem_size,
            &mut |entry, chunk_data| {
                // SAFETY: caller guarantees `flat` is live and `prep.entries` has
                // unique chunk offsets; helper checks every byte range.
                unsafe {
                    copy_chunk_to_flat_with_strides_ptr(
                        chunk_data,
                        flat,
                        ChunkCopyLayout {
                            chunk_offsets: &entry.offsets,
                            chunk_shape: &prep.chunk_shape,
                            dataset_shape: shape,
                            dataset_strides: &prep.dataset_strides,
                            chunk_strides: &prep.chunk_strides,
                            elem_size,
                        },
                    )
                }
            },
        )
    }

    #[inline(never)]
    fn read_chunked_raw_bytes_from_plan(
        &self,
        index_address: u64,
        prep: &PreparedChunkRead,
        elem_size: usize,
        total_bytes: usize,
        parallel: bool,
    ) -> Result<Vec<u8>> {
        if prep.full_chunk_coverage {
            let mut flat_data = try_uninit_vec::<u8>(total_bytes)?;
            let flat = FlatBufferPtr {
                ptr: flat_data.as_mut_ptr() as *mut u8,
                len: flat_data.len(),
            };
            // SAFETY: `flat_data` covers `total_bytes` and `prep.entries` has
            // validated unique chunk offsets.
            unsafe {
                self.copy_full_chunks_into_flat(index_address, prep, elem_size, flat, parallel)?;
            }
            // SAFETY: exact, duplicate-free chunk-grid coverage was validated
            // above and every chunk was copied successfully.
            let flat_data = unsafe { assume_init_u8_vec(flat_data) };
            if self.hot_full_dataset_fits(total_bytes) {
                let _ = self.full_dataset_bytes.set(Arc::new(flat_data.clone()));
            }
            return Ok(flat_data);
        }

        let mut flat_data = self.make_output_buffer(total_bytes)?;
        let flat = FlatBufferPtr {
            ptr: flat_data.as_mut_ptr(),
            len: flat_data.len(),
        };
        // SAFETY: `flat_data` is initialized for `total_bytes` and `prep.entries`
        // has validated unique chunk offsets.
        unsafe {
            self.copy_full_chunks_into_flat(index_address, prep, elem_size, flat, parallel)?;
        }
        Ok(flat_data)
    }

    fn read_chunked_typed_impl<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        parallel: bool,
    ) -> Result<ArrayD<T>> {
        let plan = match self.begin_typed_full_chunk_read::<T>(
            index_address,
            chunk_dims,
            chunk_indexing,
        )? {
            FullChunkReadStart::Done(array) => return Ok(array),
            FullChunkReadStart::Ready(plan) => plan,
        };
        let shape = &self.dataspace.dims;
        let prep = &plan.prepared;
        let elem_size = plan.elem_size;
        let total_bytes = plan.total_bytes;
        if prep.full_chunk_coverage && self.can_copy_native::<T>(elem_size) {
            let mut result_values: Vec<MaybeUninit<T>> = try_uninit_vec::<T>(plan.total_elements)?;
            let flat = FlatBufferPtr {
                ptr: result_values.as_mut_ptr() as *mut u8,
                len: checked_mul_usize(
                    result_values.len(),
                    std::mem::size_of::<T>(),
                    "typed dataset size in bytes",
                )?,
            };
            // SAFETY: `result_values` has `total_bytes` capacity and `prep.entries`
            // has validated unique chunk offsets.
            unsafe {
                self.copy_full_chunks_into_flat(index_address, prep, elem_size, flat, parallel)?;
            }
            if self.hot_full_dataset_fits(total_bytes) {
                self.cache_full_dataset_ptr(flat.ptr, total_bytes)?;
            }
            let mut result_shape = Vec::with_capacity(shape.len());
            for &dim in shape {
                result_shape.push(checked_usize(dim, "dataset dimension")?);
            }
            // SAFETY: exact, duplicate-free chunk-grid coverage was validated
            // above and every chunk was copied successfully.
            let result_values = unsafe { assume_init_vec(result_values) };
            return ArrayD::from_shape_vec(IxDyn(&result_shape), result_values)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }

        let flat_data = self.read_chunked_raw_bytes_from_plan(
            index_address,
            prep,
            elem_size,
            total_bytes,
            parallel,
        )?;
        self.decode_raw_data::<T>(&flat_data)
    }

    fn read_chunked<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        _element_size: u32,
        chunk_indexing: Option<&ChunkIndexing>,
    ) -> Result<ArrayD<T>> {
        self.read_chunked_typed_impl(index_address, chunk_dims, chunk_indexing, false)
    }

    fn read_chunked_bytes_into(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        dst: &mut [u8],
    ) -> Result<()> {
        if Cursor::is_undefined_offset(index_address, self.offset_size()) {
            self.fill_output_buffer(dst);
            return Ok(());
        }

        let shape = &self.dataspace.dims;
        let elem_size = self.raw_element_size()?;

        if dst.len() <= HOT_FULL_DATASET_CACHE_MAX_BYTES {
            if let Some(cached_bytes) = self.full_dataset_bytes.get() {
                if cached_bytes.len() == dst.len() {
                    dst.copy_from_slice(cached_bytes.as_slice());
                    return Ok(());
                }
            }
        }

        let PreparedChunkRead {
            chunk_shape,
            dataset_strides,
            chunk_strides,
            entries,
            full_chunk_coverage,
        } = self.prepare_full_chunk_read(index_address, chunk_dims, chunk_indexing, elem_size)?;

        if !full_chunk_coverage {
            self.fill_output_buffer(dst);
        }
        let copy_one = |entry: &chunk_index::ChunkEntry,
                        chunk_data: &[u8],
                        buf: FlatBufferPtr|
         -> Result<()> {
            // SAFETY: validated chunk offsets are unique, so concurrent calls
            // write disjoint ranges; `dst` remains live through completion.
            unsafe {
                copy_chunk_to_flat_with_strides_ptr(
                    chunk_data,
                    buf,
                    ChunkCopyLayout {
                        chunk_offsets: &entry.offsets,
                        chunk_shape: &chunk_shape,
                        dataset_shape: shape,
                        dataset_strides: &dataset_strides,
                        chunk_strides: &chunk_strides,
                        elem_size,
                    },
                )?;
            }
            if self.chunk_cache.capacity_bytes() > 0 {
                self.chunk_cache.mark_fully_read(&ChunkKey {
                    dataset_addr: index_address,
                    chunk_offsets: SmallVec::from_slice(&entry.offsets),
                });
                if let Some((file_id, var_hash)) = self.shared_cache_context() {
                    global_shared_chunk_cache().mark_fully_read(file_id, var_hash, &entry.offsets);
                }
            }
            Ok(())
        };
        let flat = FlatBufferPtr {
            ptr: dst.as_mut_ptr(),
            len: dst.len(),
        };
        #[cfg(feature = "rayon")]
        self.visit_chunks_parallel(
            &entries,
            index_address,
            &chunk_shape,
            elem_size,
            &|entry, chunk_data| copy_one(entry, chunk_data, flat),
        )?;
        #[cfg(not(feature = "rayon"))]
        self.visit_chunks(
            &entries,
            index_address,
            &chunk_shape,
            elem_size,
            &mut |entry, chunk_data| copy_one(entry, chunk_data, flat),
        )?;

        if full_chunk_coverage && self.hot_full_dataset_fits(dst.len()) {
            let _ = self.full_dataset_bytes.set(Arc::new(dst.to_vec()));
        }

        Ok(())
    }

    #[cfg(feature = "rayon")]
    fn read_chunked_parallel<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        _element_size: u32,
        chunk_indexing: Option<&ChunkIndexing>,
    ) -> Result<ArrayD<T>> {
        self.read_chunked_typed_impl(index_address, chunk_dims, chunk_indexing, true)
    }

    /// Collect all chunk entries by dispatching on the chunk indexing type.
    ///
    /// Shared by `read_chunked` and `read_chunked_slice`.
    fn collect_chunk_entries(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        selection: ChunkEntrySelection<'_>,
    ) -> Result<Vec<chunk_index::ChunkEntry>> {
        if selection.chunk_bounds.is_none() {
            if let Some(cached) = self.full_chunk_entries.get() {
                return Ok((**cached).clone());
            }
        }

        let cache_key =
            selection
                .chunk_bounds
                .map(|(first_chunk, last_chunk)| ChunkEntryCacheKey {
                    index_address,
                    first_chunk: SmallVec::from_slice(first_chunk),
                    last_chunk: SmallVec::from_slice(last_chunk),
                });

        if let Some(ref key) = cache_key {
            let mut cache = self.chunk_entry_cache.lock();
            if let Some(cached) = cache.get(key) {
                return Ok((**cached).clone());
            }
        }

        let storage_shape = self.storage_dims.as_deref().unwrap_or(selection.shape);
        let mut entries = match chunk_indexing {
            None => {
                // V1-V3: B-tree v1 chunk indexing
                self.collect_btree_v1_entries(
                    index_address,
                    selection.ndim,
                    chunk_dims,
                    selection.chunk_bounds,
                )
            }
            Some(ChunkIndexing::SingleChunk {
                filtered_size,
                filters,
            }) => Ok(vec![chunk_index::single_chunk_entry(
                index_address,
                *filtered_size,
                *filters,
                selection.ndim,
            )]),
            Some(ChunkIndexing::BTreeV2) => chunk_index::collect_v2_chunk_entries_storage(
                self.context.storage.as_ref(),
                index_address,
                self.offset_size(),
                self.length_size(),
                selection.ndim as u32,
                chunk_dims,
                selection.chunk_bounds,
            ),
            Some(ChunkIndexing::Implicit) => chunk_index::collect_implicit_chunk_entries(
                index_address,
                storage_shape,
                chunk_dims,
                selection.elem_size,
                selection.chunk_bounds,
                self.context.storage.len(),
            ),
            Some(ChunkIndexing::FixedArray { .. }) => {
                crate::fixed_array::collect_fixed_array_chunk_entries_storage(
                    self.context.storage.as_ref(),
                    index_address,
                    self.offset_size(),
                    self.length_size(),
                    storage_shape,
                    chunk_dims,
                    selection.chunk_bounds,
                )
            }
            Some(ChunkIndexing::ExtensibleArray { .. }) => {
                crate::extensible_array::collect_extensible_array_chunk_entries_storage(
                    self.context.storage.as_ref(),
                    index_address,
                    self.offset_size(),
                    self.length_size(),
                    storage_shape,
                    self.dataspace.max_dims.as_deref(),
                    chunk_dims,
                    selection.chunk_bounds,
                )
            }
        }?;

        clip_stale_chunks(&mut entries, storage_shape, chunk_dims);

        if let Some(key) = cache_key {
            let mut cache = self.chunk_entry_cache.lock();
            cache.put(key, Arc::new(entries.clone()));
        } else {
            let _ = self.full_chunk_entries.set(Arc::new(entries.clone()));
        }

        Ok(entries)
    }

    /// Collect chunk entries from a B-tree v1 index.
    fn collect_btree_v1_entries(
        &self,
        btree_address: u64,
        ndim: usize,
        chunk_dims: &[u32],
        chunk_bounds: Option<(&[u64], &[u64])>,
    ) -> Result<Vec<chunk_index::ChunkEntry>> {
        let leaves = crate::btree_v1::collect_btree_v1_leaves_storage_with_k(
            self.context.storage.as_ref(),
            btree_address,
            self.offset_size(),
            self.length_size(),
            Some(ndim as u32),
            chunk_dims,
            chunk_bounds,
            Some(self.context.superblock.indexed_storage_k),
        )?;
        btree_v1_chunk_entries(&leaves, ndim)
    }

    /// Collect the entries of the chunks in `set`, looking up only those
    /// chunks (B-trees enter only the nodes whose key range may hold one), so
    /// the work scales with the number of selected chunks rather than the
    /// span between them. Stale chunks are dropped as in
    /// [`Dataset::collect_chunk_entries`]; the result is not cached.
    fn collect_chunk_entries_in_set(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        shape: &[u64],
        elem_size: usize,
        set: &chunk_index::ChunkSet,
    ) -> Result<Vec<chunk_index::ChunkEntry>> {
        let storage = self.context.storage.as_ref();
        let ndim = shape.len();
        let storage_shape = self.storage_dims.as_deref().unwrap_or(shape);
        let mut entries = match chunk_indexing {
            None => btree_v1_chunk_entries(
                &crate::btree_v1::collect_btree_v1_chunk_leaves_in_set_storage(
                    storage,
                    index_address,
                    self.offset_size(),
                    self.length_size(),
                    ndim as u32,
                    chunk_dims,
                    set,
                    Some(self.context.superblock.indexed_storage_k),
                )?,
                ndim,
            ),
            Some(ChunkIndexing::SingleChunk {
                filtered_size,
                filters,
            }) => Ok(vec![chunk_index::single_chunk_entry(
                index_address,
                *filtered_size,
                *filters,
                ndim,
            )]),
            Some(ChunkIndexing::BTreeV2) => chunk_index::collect_v2_chunk_entries_in_set_storage(
                storage,
                index_address,
                self.offset_size(),
                self.length_size(),
                ndim as u32,
                chunk_dims,
                set,
            ),
            Some(ChunkIndexing::Implicit) => chunk_index::collect_implicit_chunk_entries_in_set(
                index_address,
                storage_shape,
                chunk_dims,
                elem_size,
                set,
            ),
            Some(ChunkIndexing::FixedArray { .. }) => {
                crate::fixed_array::collect_fixed_array_chunk_entries_in_set_storage(
                    storage,
                    index_address,
                    self.offset_size(),
                    self.length_size(),
                    storage_shape,
                    chunk_dims,
                    set,
                )
            }
            Some(ChunkIndexing::ExtensibleArray { .. }) => {
                crate::extensible_array::collect_extensible_array_chunk_entries_in_set_storage(
                    storage,
                    index_address,
                    self.offset_size(),
                    self.length_size(),
                    storage_shape,
                    self.dataspace.max_dims.as_deref(),
                    chunk_dims,
                    set,
                )
            }
        }?;
        clip_stale_chunks(&mut entries, storage_shape, chunk_dims);
        entries.retain(|entry| set.contains_offsets(&entry.offsets, chunk_dims));
        Ok(entries)
    }

    /// Read a strided range of rows and a list of columns of a 2-D chunked
    /// dataset, as a `rows x columns.len()` array.
    ///
    /// `rows` is `(start, end, step)` with `end` exclusive; `columns` may be in
    /// any order and repeat. The chunk index is queried once, for the chunks
    /// holding selected elements only, and each chunk is decoded at most once,
    /// copying only the selected elements. A few columns of a wide dataset
    /// can be read without materializing the full row range. Returns `Ok(None)`
    /// for datasets that are not 2-D and chunked; read those with
    /// [`Dataset::read_slice`].
    pub fn read_rows_columns_chunked<T: H5Type>(
        &self,
        rows: (u64, u64, u64),
        columns: &[u64],
    ) -> Result<Option<ArrayD<T>>> {
        self.read_rows_columns_impl(rows, columns, false, None)
    }
    /// [`Dataset::read_rows_columns_chunked`], decoding chunks in parallel on
    /// the current Rayon pool.
    #[cfg(feature = "rayon")]
    pub fn read_rows_columns_chunked_parallel<T: H5Type>(
        &self,
        rows: (u64, u64, u64),
        columns: &[u64],
    ) -> Result<Option<ArrayD<T>>> {
        self.read_rows_columns_impl(rows, columns, true, None)
    }
    /// [`Dataset::read_rows_columns_chunked`], decoding chunks in parallel on
    /// `pool`. The pool is entered only when chunks need decoding, so reads
    /// served from the chunk cache stay on the calling thread.
    #[cfg(feature = "rayon")]
    pub fn read_rows_columns_chunked_in_pool<T: H5Type>(
        &self,
        rows: (u64, u64, u64),
        columns: &[u64],
        pool: &crate::parallel::ThreadPool,
    ) -> Result<Option<ArrayD<T>>> {
        self.read_rows_columns_impl(rows, columns, true, Some(pool))
    }
    fn read_rows_columns_impl<T: H5Type>(
        &self,
        rows: (u64, u64, u64),
        columns: &[u64],
        parallel: bool,
        pool: GatherPool<'_>,
    ) -> Result<Option<ArrayD<T>>> {
        let Some((output, count, nr)) =
            self.read_rows_columns_raw_bytes(rows, columns, parallel, pool)?
        else {
            return Ok(None);
        };
        self.decode_buffer_with_shape::<T>(&output, count, &[nr, columns.len()])
            .map(Some)
    }

    #[inline(never)]
    fn read_rows_columns_raw_bytes(
        &self,
        rows: (u64, u64, u64),
        columns: &[u64],
        parallel: bool,
        pool: GatherPool<'_>,
    ) -> Result<Option<(Vec<u8>, usize, usize)>> {
        #[cfg(not(feature = "rayon"))]
        let _ = (parallel, pool);
        let DataLayout::Chunked {
            address,
            dims,
            chunk_indexing,
            ..
        } = &self.layout
        else {
            return Ok(None);
        };
        let shape = &self.dataspace.dims;
        if shape.len() != 2 {
            return Ok(None);
        }
        let chunk_shape: Vec<u64> = dims.iter().map(|&n| u64::from(n)).collect();
        validate_chunk_shape(shape, &chunk_shape)?;
        if rows.2 == 0
            || rows.0 > rows.1
            || rows.1 > shape[0]
            || columns.iter().any(|&c| c >= shape[1])
        {
            return Err(Error::InvalidData("invalid row/column selection".into()));
        }
        let nr = checked_usize((rows.1 - rows.0).div_ceil(rows.2), "selected rows")?;
        let count = checked_mul_usize(nr, columns.len(), "gather elements")?;
        self.check_read_budget(count as u64)?;
        let elem_size = self.raw_element_size()?;
        let len = checked_mul_usize(count, elem_size, "gather bytes")?;
        let mut output = self.make_output_buffer(len)?;
        if nr == 0
            || columns.is_empty()
            || Cursor::is_undefined_offset(*address, self.offset_size())
        {
            return Ok(Some((output, count, nr)));
        }
        let mut groups = std::collections::BTreeMap::<u64, Vec<(usize, u64)>>::new();
        for (i, &c) in columns.iter().enumerate() {
            groups.entry(c / chunk_shape[1]).or_default().push((i, c));
        }
        let first_row = rows.0 / chunk_shape[0];
        let last_selected = rows.0 + ((rows.1 - rows.0 - 1) / rows.2) * rows.2;
        let last_row = last_selected / chunk_shape[0];
        // The row chunks holding a selected row: all of them when the step
        // is at most the chunk height, else the chunk of each selected row.
        let row_chunks: Vec<u64> = if rows.2 <= chunk_shape[0] {
            (first_row..=last_row).collect()
        } else {
            (0..nr as u64)
                .map(|i| (rows.0 + i * rows.2) / chunk_shape[0])
                .collect()
        };
        // Look up the selected chunks only, in one index query: the work
        // scales with the number of selected chunks, not with the span
        // between them, for every chunk index type.
        let set = chunk_index::ChunkSet::new(vec![row_chunks, groups.keys().copied().collect()]);
        let entries = self.collect_chunk_entries_in_set(
            *address,
            dims,
            chunk_indexing.as_ref(),
            shape,
            elem_size,
            &set,
        )?;
        let mut by_column = std::collections::BTreeMap::<u64, Vec<chunk_index::ChunkEntry>>::new();
        for entry in entries {
            if entry.offsets.len() != 2 {
                return Err(Error::InvalidData("chunk rank mismatch".into()));
            }
            let col = entry.offsets[1] / chunk_shape[1];
            by_column.entry(col).or_default().push(entry);
        }
        for (column_chunk, selected) in groups {
            let first = [first_row, column_chunk];
            let last = [last_row, column_chunk];
            let mut entries = by_column.remove(&column_chunk).unwrap_or_default();
            validate_chunk_grid_coverage(&mut entries, shape, &chunk_shape, &first, &last)?;
            let gather_chunk = |entry: &chunk_index::ChunkEntry,
                                mut direct: Option<&mut [u8]>|
             -> Result<Vec<(usize, Vec<u8>)>> {
                let mut pieces = Vec::new();
                let chunk_start = entry.offsets[0];
                let chunk_end = chunk_start
                    .checked_add(chunk_shape[0])
                    .ok_or_else(|| Error::InvalidData("chunk range overflow".into()))?
                    .min(rows.1);
                let first_selected = if chunk_start <= rows.0 {
                    rows.0
                } else {
                    rows.0
                        .checked_add(
                            (chunk_start - rows.0)
                                .div_ceil(rows.2)
                                .checked_mul(rows.2)
                                .ok_or_else(|| Error::InvalidData("row overflow".into()))?,
                        )
                        .ok_or_else(|| Error::InvalidData("row overflow".into()))?
                };
                if first_selected >= chunk_end {
                    return Ok(pieces);
                }
                let data = self.load_exact_chunk_data(entry, *address, &chunk_shape, elem_size)?;
                let mut row = first_selected;
                while row < chunk_end {
                    let out_row = checked_usize((row - rows.0) / rows.2, "output row")?;
                    let mut row_data = if direct.is_none() {
                        Vec::with_capacity(selected.len() * elem_size)
                    } else {
                        Vec::new()
                    };
                    for &(out_col, col) in &selected {
                        let local = (row - chunk_start)
                            .checked_mul(chunk_shape[1])
                            .and_then(|n| n.checked_add(col - entry.offsets[1]))
                            .ok_or_else(|| {
                                Error::InvalidData("chunk gather offset overflow".into())
                            })?;
                        let src = checked_mul_usize(
                            checked_usize(local, "chunk element")?,
                            elem_size,
                            "chunk byte offset",
                        )?;
                        let source = data
                            .get(src..src + elem_size)
                            .ok_or_else(|| Error::InvalidData("chunk gather bounds".into()))?;
                        if let Some(ref mut target) = direct {
                            let dst = (out_row * columns.len() + out_col) * elem_size;
                            target[dst..dst + elem_size].copy_from_slice(source);
                        } else {
                            row_data.extend_from_slice(source);
                        }
                    }
                    if direct.is_none() {
                        pieces.push((out_row, row_data));
                    }
                    let Some(next) = row.checked_add(rows.2) else {
                        break;
                    };
                    row = next;
                }
                Ok(pieces)
            };
            #[cfg(feature = "rayon")]
            let mut scatter = |pieces: Vec<(usize, Vec<u8>)>| {
                for (row, data) in pieces {
                    for (i, &(col, _)) in selected.iter().enumerate() {
                        let dst = (row * columns.len() + col) * elem_size;
                        output[dst..dst + elem_size]
                            .copy_from_slice(&data[i * elem_size..(i + 1) * elem_size]);
                    }
                }
            };
            #[cfg(feature = "rayon")]
            let use_parallel = parallel
                && entries.len() > 1
                && entries.first().is_some_and(|e| {
                    !self.chunk_cache.contains(&ChunkKey {
                        dataset_addr: *address,
                        chunk_offsets: SmallVec::from_slice(&e.offsets),
                    })
                });
            #[cfg(feature = "rayon")]
            if use_parallel {
                let pieces = crate::parallel::par_try_map_in_pool(pool, entries.len(), &|idx| {
                    gather_chunk(&entries[idx], None)
                })?;
                for piece in pieces {
                    scatter(piece);
                }
                continue;
            }
            for entry in &entries {
                gather_chunk(entry, Some(&mut output))?;
            }
        }
        Ok(Some((output, count, nr)))
    }
    /// Read the whole dataset like [`Dataset::read_array`], without inserting
    /// chunks into (or evicting them from) the file's chunk cache and without
    /// keeping a copy of the result. Useful for one-off reads of large
    /// datasets that should not displace cached chunks. Header and chunk-index
    /// caches are still used.
    pub fn read_array_uncached<T: H5Type>(&self) -> Result<ArrayD<T>> {
        let mut dataset = Self::from_template(self.context.clone(), self.template());
        dataset.chunk_cache = Arc::new(ChunkCache::new(0, 1));
        dataset.full_dataset_bytes = Arc::new(OnceLock::new());
        dataset.read_array::<T>()
    }
    /// [`Dataset::read_array_uncached`], decoding chunks in parallel.
    #[cfg(feature = "rayon")]
    pub fn read_array_uncached_parallel<T: H5Type>(&self) -> Result<ArrayD<T>> {
        let mut dataset = Self::from_template(self.context.clone(), self.template());
        dataset.chunk_cache = Arc::new(ChunkCache::new(0, 1));
        dataset.full_dataset_bytes = Arc::new(OnceLock::new());
        dataset.read_array_parallel::<T>()
    }

    fn visit_chunks(
        &self,
        entries: &[chunk_index::ChunkEntry],
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        on_chunk: &mut dyn FnMut(&chunk_index::ChunkEntry, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let (expected_len, filter_output_limit) =
            check_chunk_budget(chunk_shape, elem_size, self.context.max_chunk_bytes)?;
        if self.chunk_cache.capacity_bytes() == 0 {
            self.context
                .security_state
                .try_reserve_alloc(expected_len, &self.context.security_limits)
                .map_err(Error::ResourceLimit)?;
        }
        if entries.len() == 1 {
            let res = self.with_exact_chunk_bytes(
                &entries[0],
                None,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            );
            if self.should_release_ranges() {
                self.release_storage_range(
                    entries[0].address,
                    entries[0].address.saturating_add(entries[0].size),
                );
            }
            return res;
        }
        let spans = coalesce_chunk_reads(
            entries,
            DEFAULT_COALESCE_MAX_GAP_BYTES,
            DEFAULT_COALESCE_MAX_SPAN_BYTES,
        );
        for span in &spans {
            if let Some(span_len) = Self::span_len_nonzero(span.start, span.end) {
                self.context.storage.prefetch_range(span.start, span_len);
            }
            let res = self.visit_coalesced_span(
                entries,
                span,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            );
            if self.should_release_ranges() {
                self.release_storage_range(span.start, span.end);
            }
            res?;
        }
        Ok(())
    }

    #[cfg(feature = "rayon")]
    fn visit_chunks_parallel(
        &self,
        entries: &[chunk_index::ChunkEntry],
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        on_chunk: &(dyn Fn(&chunk_index::ChunkEntry, &[u8]) -> Result<()> + Sync),
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let (expected_len, filter_output_limit) =
            check_chunk_budget(chunk_shape, elem_size, self.context.max_chunk_bytes)?;
        if self.chunk_cache.capacity_bytes() == 0 {
            self.context
                .security_state
                .try_reserve_alloc(expected_len, &self.context.security_limits)
                .map_err(Error::ResourceLimit)?;
        }
        if entries.len() == 1 {
            let res = self.with_exact_chunk_bytes(
                &entries[0],
                None,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                &mut |entry, bytes| on_chunk(entry, bytes),
            );
            if self.should_release_ranges() {
                self.release_storage_range(
                    entries[0].address,
                    entries[0].address.saturating_add(entries[0].size),
                );
            }
            return res;
        }
        let spans = coalesce_chunk_reads(
            entries,
            DEFAULT_COALESCE_MAX_GAP_BYTES,
            DEFAULT_COALESCE_MAX_SPAN_BYTES,
        );
        for span in &spans {
            if let Some(span_len) = Self::span_len_nonzero(span.start, span.end) {
                self.context.storage.prefetch_range(span.start, span_len);
            }
        }
        if spans.len() >= crate::parallel::current_num_threads() || entries.len() == spans.len() {
            return crate::parallel::par_try_for_each_index(spans.len(), &|idx| {
                let span = &spans[idx];
                let res = self.visit_coalesced_span(
                    entries,
                    span,
                    dataset_addr,
                    chunk_shape,
                    elem_size,
                    expected_len,
                    filter_output_limit,
                    &mut |entry, bytes| on_chunk(entry, bytes),
                );
                if self.should_release_ranges() {
                    self.release_storage_range(span.start, span.end);
                }
                res
            });
        }
        if spans.len() >= 2 {
            return crate::parallel::par_try_for_each_index(spans.len(), &|idx| {
                let span = &spans[idx];
                let res = self.visit_coalesced_span_parallel(
                    entries,
                    span,
                    dataset_addr,
                    chunk_shape,
                    elem_size,
                    expected_len,
                    filter_output_limit,
                    on_chunk,
                );
                if self.should_release_ranges() {
                    self.release_storage_range(span.start, span.end);
                }
                res
            });
        }
        for span in &spans {
            let res = self.visit_coalesced_span_parallel(
                entries,
                span,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            );
            if self.should_release_ranges() {
                self.release_storage_range(span.start, span.end);
            }
            res?;
        }
        Ok(())
    }

    #[cfg(feature = "rayon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal parallel coalesced span reader"
    )]
    fn visit_coalesced_span_parallel(
        &self,
        entries: &[chunk_index::ChunkEntry],
        span: &CoalescedSpan,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        expected_len: usize,
        filter_output_limit: usize,
        on_chunk: &(dyn Fn(&chunk_index::ChunkEntry, &[u8]) -> Result<()> + Sync),
    ) -> Result<()> {
        if self.chunk_cache.capacity_bytes() == 0 {
            return self.visit_uncached_chunk_run_parallel(
                entries,
                &span.entries,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            );
        }

        let mut hits: Vec<(usize, Arc<Vec<u8>>)> = Vec::new();
        let mut miss_runs: Vec<&[usize]> = Vec::new();
        let mut run_start: Option<usize> = None;
        for (pos, &idx) in span.entries.iter().enumerate() {
            if let Some(cached) = self.lookup_chunk_hit(dataset_addr, &entries[idx].offsets) {
                if let Some(start) = run_start.take() {
                    miss_runs.push(&span.entries[start..pos]);
                }
                hits.push((idx, cached));
            } else if run_start.is_none() {
                run_start = Some(pos);
            }
        }
        if let Some(start) = run_start {
            miss_runs.push(&span.entries[start..]);
        }

        crate::parallel::par_try_for_each_index(hits.len(), &|pos| {
            let (idx, cached) = &hits[pos];
            let entry = &entries[*idx];
            let data = self.finalize_cached_chunk(entry, chunk_shape, elem_size, cached)?;
            on_chunk(entry, &data)
        })?;
        for run in miss_runs {
            self.visit_uncached_chunk_run_parallel(
                entries,
                run,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "rayon")]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal parallel uncached run reader"
    )]
    fn visit_uncached_chunk_run_parallel(
        &self,
        entries: &[chunk_index::ChunkEntry],
        run: &[usize],
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        expected_len: usize,
        filter_output_limit: usize,
        on_chunk: &(dyn Fn(&chunk_index::ChunkEntry, &[u8]) -> Result<()> + Sync),
    ) -> Result<()> {
        if run.len() > 1 {
            if let Some((run_start_addr, span_buf)) = self.try_read_contiguous_run(entries, run)? {
                let slice = span_buf.as_ref();
                return crate::parallel::par_try_for_each_index(run.len(), &|pos| {
                    let entry = &entries[run[pos]];
                    let raw = slice_chunk_from_span(entry, run_start_addr, slice)?;
                    self.with_exact_chunk_bytes(
                        entry,
                        Some(raw),
                        dataset_addr,
                        chunk_shape,
                        elem_size,
                        expected_len,
                        filter_output_limit,
                        &mut |e, bytes| on_chunk(e, bytes),
                    )
                });
            }
        }
        crate::parallel::par_try_for_each_index(run.len(), &|pos| {
            self.with_exact_chunk_bytes(
                &entries[run[pos]],
                None,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                &mut |e, bytes| on_chunk(e, bytes),
            )
        })
    }

    #[expect(clippy::too_many_arguments, reason = "internal coalesced span helper")]
    pub(crate) fn visit_coalesced_span(
        &self,
        entries: &[chunk_index::ChunkEntry],
        span: &CoalescedSpan,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        expected_len: usize,
        filter_output_limit: usize,
        on_chunk: &mut dyn FnMut(&chunk_index::ChunkEntry, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if self.chunk_cache.capacity_bytes() == 0 {
            return self.visit_uncached_chunk_run(
                entries,
                &span.entries,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            );
        }

        // Split the span around resident chunks with a single cache lookup per
        // entry so hits skip the second lock and misses stay coalesced.
        let mut run_start: Option<usize> = None;
        for (pos, &idx) in span.entries.iter().enumerate() {
            if let Some(cached) = self.lookup_chunk_hit(dataset_addr, &entries[idx].offsets) {
                if let Some(start) = run_start.take() {
                    self.visit_uncached_chunk_run(
                        entries,
                        &span.entries[start..pos],
                        dataset_addr,
                        chunk_shape,
                        elem_size,
                        expected_len,
                        filter_output_limit,
                        on_chunk,
                    )?;
                }
                let entry = &entries[idx];
                let data = self.finalize_cached_chunk(entry, chunk_shape, elem_size, &cached)?;
                on_chunk(entry, &data)?;
            } else if run_start.is_none() {
                run_start = Some(pos);
            }
        }
        if let Some(start) = run_start {
            self.visit_uncached_chunk_run(
                entries,
                &span.entries[start..],
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            )?;
        }
        Ok(())
    }

    fn try_read_contiguous_run(
        &self,
        entries: &[chunk_index::ChunkEntry],
        run: &[usize],
    ) -> Result<Option<(u64, crate::storage::StorageBuffer)>> {
        for &idx in run {
            let entry = &entries[idx];
            if entry.size > 0 {
                check_encoded_chunk_budget(
                    entry.size,
                    self.context.max_chunk_bytes,
                    &self.context.security_limits,
                    "encoded chunk read",
                )?;
            }
        }
        let run_start_addr = entries[run[0]].address;
        let run_end_addr = run.iter().try_fold(run_start_addr, |acc, &idx| {
            let entry = &entries[idx];
            if entry.size == 0 || entry.address < run_start_addr {
                return None;
            }
            entry.address.checked_add(entry.size).map(|e| acc.max(e))
        });
        let Some(sub_end) = run_end_addr.filter(|&end| end > run_start_addr) else {
            return Ok(None);
        };
        let span_len = checked_usize(sub_end - run_start_addr, "coalesced chunk span length")?;
        let chunk_cap = self.context.max_chunk_bytes.min(
            usize::try_from(self.context.security_limits.effective_max_chunk_bytes())
                .unwrap_or(usize::MAX),
        );
        let span_cap = chunk_cap.min(self.context.max_read_bytes);
        if span_len > span_cap {
            return Ok(None);
        }
        if !self.context.storage.is_zero_copy() {
            self.reserve_alloc(span_len)?;
        }
        let span_buf = self.context.storage.read_range(run_start_addr, span_len)?;
        Ok(Some((run_start_addr, span_buf)))
    }

    fn read_single_chunk_raw(
        &self,
        entry: &chunk_index::ChunkEntry,
        expected_len: usize,
    ) -> Result<crate::storage::StorageBuffer> {
        let raw_len = if entry.size > 0 {
            entry.size
        } else {
            u64::try_from(expected_len).unwrap_or(u64::MAX)
        };
        let size = check_encoded_chunk_budget(
            raw_len,
            self.context.max_chunk_bytes,
            &self.context.security_limits,
            "encoded chunk read",
        )?;
        if !self.context.storage.is_zero_copy() {
            self.reserve_alloc(size)?;
        }
        let chunk_limit = self.context.max_chunk_bytes.min(
            usize::try_from(self.context.security_limits.effective_max_chunk_bytes())
                .unwrap_or(usize::MAX),
        );
        self.context
            .read_range_with_limit(entry.address, size, chunk_limit, "encoded chunk read")
    }

    fn fetch_miss_run(
        &self,
        entries: &[chunk_index::ChunkEntry],
        run: &[usize],
        expected_len: usize,
        segments: &mut Vec<crate::slice_plan::PrefetchedSegment>,
        total_bytes: &mut usize,
    ) -> Result<()> {
        if run.len() > 1 {
            if let Some((start_addr, buf)) = self.try_read_contiguous_run(entries, run)? {
                *total_bytes = total_bytes.saturating_add(buf.len());
                segments.push(crate::slice_plan::PrefetchedSegment::Contiguous {
                    start_addr,
                    buf,
                    entry_indices: run.to_vec(),
                });
                return Ok(());
            }
        }
        for &idx in run {
            let buf = self.read_single_chunk_raw(&entries[idx], expected_len)?;
            *total_bytes = total_bytes.saturating_add(buf.len());
            segments.push(crate::slice_plan::PrefetchedSegment::Individual {
                entry_idx: idx,
                buf,
            });
        }
        Ok(())
    }

    pub(crate) fn fetch_coalesced_span(
        &self,
        entries: &[chunk_index::ChunkEntry],
        span: &CoalescedSpan,
        dataset_addr: u64,
        expected_len: usize,
    ) -> Result<crate::slice_plan::PrefetchedSpan> {
        let mut segments = Vec::new();
        let mut total_bytes = 0usize;
        if self.chunk_cache.capacity_bytes() == 0 {
            self.fetch_miss_run(
                entries,
                &span.entries,
                expected_len,
                &mut segments,
                &mut total_bytes,
            )?;
        } else {
            let mut run_start: Option<usize> = None;
            for (pos, &idx) in span.entries.iter().enumerate() {
                if let Some(cached) = self.lookup_chunk_hit(dataset_addr, &entries[idx].offsets) {
                    if let Some(start) = run_start.take() {
                        self.fetch_miss_run(
                            entries,
                            &span.entries[start..pos],
                            expected_len,
                            &mut segments,
                            &mut total_bytes,
                        )?;
                    }
                    total_bytes = total_bytes.saturating_add(cached.len());
                    segments.push(crate::slice_plan::PrefetchedSegment::Cached {
                        entry_idx: idx,
                        data: cached,
                    });
                } else if run_start.is_none() {
                    run_start = Some(pos);
                }
            }
            if let Some(start) = run_start {
                self.fetch_miss_run(
                    entries,
                    &span.entries[start..],
                    expected_len,
                    &mut segments,
                    &mut total_bytes,
                )?;
            }
        }
        let release_on_drop = self
            .should_release_ranges()
            .then_some((span.start, span.end));
        Ok(crate::slice_plan::PrefetchedSpan {
            segments,
            total_bytes,
            release_on_drop,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal prefetched span decoder"
    )]
    pub(crate) fn decode_prefetched_span(
        &self,
        entries: &[chunk_index::ChunkEntry],
        prefetched: crate::slice_plan::PrefetchedSpan,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        expected_len: usize,
        filter_output_limit: usize,
        on_chunk: &mut dyn FnMut(&chunk_index::ChunkEntry, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let crate::slice_plan::PrefetchedSpan {
            segments,
            total_bytes: _,
            release_on_drop,
        } = prefetched;
        let res = (|| {
            for seg in &segments {
                match seg {
                    crate::slice_plan::PrefetchedSegment::Cached { entry_idx, data } => {
                        let entry = &entries[*entry_idx];
                        let out =
                            self.finalize_cached_chunk(entry, chunk_shape, elem_size, data)?;
                        on_chunk(entry, &out)?;
                    }
                    crate::slice_plan::PrefetchedSegment::Contiguous {
                        start_addr,
                        buf,
                        entry_indices,
                    } => {
                        let slice = buf.as_ref();
                        for &idx in entry_indices {
                            let entry = &entries[idx];
                            let raw = slice_chunk_from_span(entry, *start_addr, slice)?;
                            self.with_exact_chunk_bytes(
                                entry,
                                Some(raw),
                                dataset_addr,
                                chunk_shape,
                                elem_size,
                                expected_len,
                                filter_output_limit,
                                on_chunk,
                            )?;
                        }
                    }
                    crate::slice_plan::PrefetchedSegment::Individual { entry_idx, buf } => {
                        let entry = &entries[*entry_idx];
                        self.with_exact_chunk_bytes(
                            entry,
                            Some(buf.as_ref()),
                            dataset_addr,
                            chunk_shape,
                            elem_size,
                            expected_len,
                            filter_output_limit,
                            on_chunk,
                        )?;
                    }
                }
            }
            Ok(())
        })();
        drop(segments);
        if let Some((start, end)) = release_on_drop {
            self.release_storage_range(start, end);
        }
        res
    }

    #[expect(clippy::too_many_arguments, reason = "internal uncached run reader")]
    fn visit_uncached_chunk_run(
        &self,
        entries: &[chunk_index::ChunkEntry],
        run: &[usize],
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        expected_len: usize,
        filter_output_limit: usize,
        on_chunk: &mut dyn FnMut(&chunk_index::ChunkEntry, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if run.len() > 1 {
            if let Some((run_start_addr, span_buf)) = self.try_read_contiguous_run(entries, run)? {
                let slice = span_buf.as_ref();
                for &idx in run {
                    let entry = &entries[idx];
                    let raw = slice_chunk_from_span(entry, run_start_addr, slice)?;
                    self.with_exact_chunk_bytes(
                        entry,
                        Some(raw),
                        dataset_addr,
                        chunk_shape,
                        elem_size,
                        expected_len,
                        filter_output_limit,
                        on_chunk,
                    )?;
                }
                return Ok(());
            }
        }
        for &idx in run {
            self.with_exact_chunk_bytes(
                &entries[idx],
                None,
                dataset_addr,
                chunk_shape,
                elem_size,
                expected_len,
                filter_output_limit,
                on_chunk,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal chunk decode dispatcher"
    )]
    fn with_exact_chunk_bytes(
        &self,
        entry: &chunk_index::ChunkEntry,
        preloaded: Option<&[u8]>,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        expected_len: usize,
        filter_output_limit: usize,
        on_chunk: &mut dyn FnMut(&chunk_index::ChunkEntry, &[u8]) -> Result<()>,
    ) -> Result<()> {
        // Zero-allocation steady-state path for uncached chunk reads, including
        // unlimited datasets (edge chunks are masked in place inside scratch).
        if self.chunk_cache.capacity_bytes() == 0 {
            let owned_raw;
            let raw: &[u8] = if let Some(bytes) = preloaded {
                bytes
            } else {
                owned_raw = self.read_single_chunk_raw(entry, expected_len)?;
                owned_raw.as_ref()
            };
            let needs_mask = self.storage_dims.as_deref().is_some_and(|stored| {
                chunk_exceeds_storage_dims(&entry.offsets, chunk_shape, stored)
            });
            if let Some(ref pipeline) = self.filters {
                return CHUNK_DECODE_BUF.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    filters::apply_pipeline_into_with_security(
                        raw,
                        &pipeline.filters,
                        entry.filter_mask,
                        elem_size,
                        Some(&self.filter_registry),
                        Some(filter_output_limit),
                        Some(&self.context.security_limits),
                        &mut buf,
                    )?;
                    validate_decoded_chunk_len(entry, chunk_shape, elem_size, buf.len())?;
                    if needs_mask {
                        if let Some(stored) = self.storage_dims.as_deref() {
                            self.mask_edge_chunk_in_place(
                                &mut buf,
                                &entry.offsets,
                                chunk_shape,
                                stored,
                                elem_size,
                            )?;
                        }
                    }
                    on_chunk(entry, &buf)
                });
            }
            validate_decoded_chunk_len(entry, chunk_shape, elem_size, raw.len())?;
            if needs_mask {
                if let Some(stored) = self.storage_dims.as_deref() {
                    return CHUNK_DECODE_BUF.with(|cell| {
                        let mut buf = cell.borrow_mut();
                        buf.clear();
                        buf.extend_from_slice(raw);
                        self.mask_edge_chunk_in_place(
                            &mut buf,
                            &entry.offsets,
                            chunk_shape,
                            stored,
                            elem_size,
                        )?;
                        on_chunk(entry, &buf)
                    });
                }
            }
            return on_chunk(entry, raw);
        }

        let data = self.load_exact_chunk_data_with_bytes(
            entry,
            dataset_addr,
            chunk_shape,
            elem_size,
            preloaded,
        )?;
        on_chunk(entry, &data)
    }

    fn load_chunk_data_with_bytes(
        &self,
        entry: &chunk_index::ChunkEntry,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        preloaded: Option<&[u8]>,
    ) -> Result<Arc<Vec<u8>>> {
        let cache_key = ChunkKey {
            dataset_addr,
            chunk_offsets: smallvec::SmallVec::from_slice(&entry.offsets),
        };
        let (expected_len, filter_output_limit) =
            check_chunk_budget(chunk_shape, elem_size, self.context.max_chunk_bytes)?;

        let load_and_decode = || -> Result<Vec<u8>> {
            let owned_raw;
            let raw: &[u8] = if let Some(bytes) = preloaded {
                bytes
            } else {
                owned_raw = self.read_single_chunk_raw(entry, expected_len)?;
                owned_raw.as_ref()
            };

            if let Some(ref pipeline) = self.filters {
                self.context
                    .security_state
                    .try_reserve_alloc(expected_len, &self.context.security_limits)
                    .map_err(Error::ResourceLimit)?;
                let mut decoded = Vec::new();
                filters::apply_pipeline_into_with_security(
                    raw,
                    &pipeline.filters,
                    entry.filter_mask,
                    elem_size,
                    Some(&self.filter_registry),
                    Some(filter_output_limit),
                    Some(&self.context.security_limits),
                    &mut decoded,
                )?;
                if decoded.len() > expected_len {
                    self.context
                        .security_state
                        .try_reserve_alloc(
                            decoded.len().saturating_sub(expected_len),
                            &self.context.security_limits,
                        )
                        .map_err(Error::ResourceLimit)?;
                }
                Ok(decoded)
            } else {
                self.context
                    .security_state
                    .try_reserve_alloc(raw.len(), &self.context.security_limits)
                    .map_err(Error::ResourceLimit)?;
                Ok(raw.to_vec())
            }
        };

        let shared_ctx = self.shared_cache_context();
        self.chunk_cache.get_or_insert_arc_with(cache_key, || {
            if let Some((file_id, var_hash)) = shared_ctx {
                global_shared_chunk_cache().get_or_insert_with(
                    file_id,
                    var_hash,
                    &entry.offsets,
                    load_and_decode,
                )
            } else {
                load_and_decode().map(Arc::new)
            }
        })
    }

    fn load_exact_chunk_data(
        &self,
        entry: &chunk_index::ChunkEntry,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
    ) -> Result<Arc<Vec<u8>>> {
        self.load_exact_chunk_data_with_bytes(entry, dataset_addr, chunk_shape, elem_size, None)
    }

    fn load_exact_chunk_data_with_bytes(
        &self,
        entry: &chunk_index::ChunkEntry,
        dataset_addr: u64,
        chunk_shape: &[u64],
        elem_size: usize,
        preloaded: Option<&[u8]>,
    ) -> Result<Arc<Vec<u8>>> {
        let data = self.load_chunk_data_with_bytes(
            entry,
            dataset_addr,
            chunk_shape,
            elem_size,
            preloaded,
        )?;
        self.finalize_cached_chunk(entry, chunk_shape, elem_size, &data)
    }

    fn finalize_cached_chunk(
        &self,
        entry: &chunk_index::ChunkEntry,
        chunk_shape: &[u64],
        elem_size: usize,
        data: &Arc<Vec<u8>>,
    ) -> Result<Arc<Vec<u8>>> {
        validate_decoded_chunk_len(entry, chunk_shape, elem_size, data.len())?;
        let Some(stored) = self.storage_dims.as_deref() else {
            return Ok(Arc::clone(data));
        };
        if !chunk_exceeds_storage_dims(&entry.offsets, chunk_shape, stored) {
            return Ok(Arc::clone(data));
        }
        // A physical edge chunk can contain old bytes beyond its dataspace.
        // Never expose those bytes when the logical extent grows.
        let mut padded = data.as_ref().clone();
        self.mask_edge_chunk_in_place(&mut padded, &entry.offsets, chunk_shape, stored, elem_size)?;
        Ok(Arc::new(padded))
    }

    fn mask_edge_chunk_in_place(
        &self,
        data: &mut [u8],
        offsets: &[u64],
        chunk_shape: &[u64],
        stored: &[u64],
        elem_size: usize,
    ) -> Result<()> {
        if elem_size == 0 || stored.is_empty() {
            return Ok(());
        }
        let mut strides: SmallVec<[usize; 4]> = SmallVec::from_elem(1usize, stored.len());
        for axis in (0..stored.len().saturating_sub(1)).rev() {
            strides[axis] = checked_mul_usize(
                strides[axis + 1],
                checked_usize(chunk_shape[axis + 1], "edge mask chunk dim")?,
                "edge mask stride",
            )?;
        }
        let fill = self.make_output_buffer(elem_size)?;
        mask_edge_subslab(
            data,
            offsets,
            chunk_shape,
            &strides,
            stored,
            &fill,
            elem_size,
            0,
            0,
        );
        Ok(())
    }

    /// Chunked slice: only read chunks that overlap the selection.
    ///
    /// Resolves each `SliceInfoElem` to concrete ranges, computes the chunk
    /// grid range per dimension, and only decompresses overlapping chunks.
    /// Copy unit-stride chunk overlaps directly into a caller-allocated flat byte buffer.
    ///
    /// # Safety
    /// Caller guarantees `flat` points to a valid writable allocation covering the
    /// selection's byte length for the duration of this call, and `prep.overlapping`
    /// has validated unique chunk offsets.
    #[inline(never)]
    unsafe fn copy_unit_stride_slice_into_flat(
        &self,
        index_address: u64,
        prep: &PreparedChunkSliceRead,
        elem_size: usize,
        resolved: &ResolvedSelection,
        flat: FlatBufferPtr,
        parallel: bool,
    ) -> Result<()> {
        let shape = &self.dataspace.dims;
        #[cfg(feature = "rayon")]
        if parallel {
            return self.visit_chunks_parallel(
                &prep.overlapping,
                index_address,
                &prep.chunk_shape,
                elem_size,
                &|entry, chunk_data| {
                    // SAFETY: caller guarantees `flat` is live and `prep.overlapping`
                    // has unique chunk offsets, so parallel copies write disjoint ranges.
                    unsafe {
                        flat.copy_unit_stride_chunk_overlap(
                            chunk_data,
                            UnitStrideCopyLayout {
                                chunk_offsets: &entry.offsets,
                                chunk_shape: &prep.chunk_shape,
                                dataset_shape: shape,
                                resolved,
                                chunk_strides: &prep.chunk_strides,
                                result_strides: &prep.result_strides,
                                elem_size,
                            },
                        )
                    }
                },
            );
        }
        let _ = parallel;
        self.visit_chunks(
            &prep.overlapping,
            index_address,
            &prep.chunk_shape,
            elem_size,
            &mut |entry, chunk_data| {
                // SAFETY: caller guarantees `flat` is live and `prep.overlapping`
                // has unique chunk offsets; helper checks every byte range.
                unsafe {
                    copy_unit_stride_chunk_overlap_ptr(
                        chunk_data,
                        flat,
                        UnitStrideCopyLayout {
                            chunk_offsets: &entry.offsets,
                            chunk_shape: &prep.chunk_shape,
                            dataset_shape: shape,
                            resolved,
                            chunk_strides: &prep.chunk_strides,
                            result_strides: &prep.result_strides,
                            elem_size,
                        },
                    )
                }
            },
        )
    }

    fn read_chunked_slice<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        _element_size: u32,
        chunk_indexing: Option<&ChunkIndexing>,
        _selection: &SliceInfo,
        resolved: &ResolvedSelection,
    ) -> Result<ArrayD<T>> {
        if resolved.result_elements == 0 {
            return self.make_fill_array_from_shape::<T>(0, &resolved.result_shape);
        }

        if Cursor::is_undefined_offset(index_address, self.offset_size()) {
            return self
                .make_fill_array_from_shape::<T>(resolved.result_elements, &resolved.result_shape);
        }

        let shape = &self.dataspace.dims;
        let elem_size = self.raw_element_size()?;

        if let Some(array) = self.try_read_single_chunk_unit_stride_2d::<T>(
            index_address,
            chunk_dims,
            chunk_indexing,
            shape,
            elem_size,
            resolved,
        )? {
            return Ok(array);
        }

        let prep = self.prepare_chunk_slice_read(
            index_address,
            chunk_dims,
            chunk_indexing,
            elem_size,
            resolved,
        )?;

        if prep.fully_covered_unit_stride && self.can_copy_native::<T>(elem_size) {
            let mut result_values: Vec<MaybeUninit<T>> =
                try_uninit_vec::<T>(resolved.result_elements)?;
            let flat = FlatBufferPtr {
                ptr: result_values.as_mut_ptr() as *mut u8,
                len: checked_mul_usize(
                    result_values.len(),
                    std::mem::size_of::<T>(),
                    "typed slice result size in bytes",
                )?,
            };
            // SAFETY: `result_values` has the exact required byte length and
            // `prep.overlapping` has validated unique chunk offsets.
            unsafe {
                self.copy_unit_stride_slice_into_flat(
                    index_address,
                    &prep,
                    elem_size,
                    resolved,
                    flat,
                    false,
                )?;
            }
            // SAFETY: the fully-covered selection gate proves that the
            // successful overlap copies initialized every result element.
            let result_values = unsafe { assume_init_vec(result_values) };
            return ArrayD::from_shape_vec(IxDyn(&resolved.result_shape), result_values)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }

        let result_buf =
            self.read_chunked_slice_bytes_from_prep(index_address, elem_size, resolved, &prep)?;
        self.decode_buffer_with_shape::<T>(
            &result_buf,
            resolved.result_elements,
            &resolved.result_shape,
        )
    }

    fn read_chunked_slice_bytes_from_prep(
        &self,
        index_address: u64,
        elem_size: usize,
        resolved: &ResolvedSelection,
        prep: &PreparedChunkSliceRead,
    ) -> Result<Vec<u8>> {
        let ndim = self.ndim();
        let shape = &self.dataspace.dims;

        if prep.fully_covered_unit_stride {
            let mut result_buf = try_uninit_vec::<u8>(prep.result_total_bytes)?;
            let flat = FlatBufferPtr {
                ptr: result_buf.as_mut_ptr() as *mut u8,
                len: result_buf.len(),
            };
            // SAFETY: `result_buf` covers `prep.result_total_bytes` and
            // `prep.overlapping` has validated unique chunk offsets.
            unsafe {
                self.copy_unit_stride_slice_into_flat(
                    index_address,
                    prep,
                    elem_size,
                    resolved,
                    flat,
                    false,
                )?;
            }

            // SAFETY: the fully-covered selection gate proves that the
            // successful overlap copies initialized every result byte.
            return Ok(unsafe { assume_init_u8_vec(result_buf) });
        }

        let mut result_buf = self.make_output_buffer(prep.result_total_bytes)?;

        // For each overlapping chunk: decompress and copy matching elements.
        for entry in &prep.overlapping {
            let chunk_data =
                self.load_exact_chunk_data(entry, index_address, &prep.chunk_shape, elem_size)?;

            if prep.use_unit_stride_fast_path {
                copy_unit_stride_chunk_overlap(
                    &chunk_data,
                    &mut result_buf,
                    UnitStrideCopyLayout {
                        chunk_offsets: &entry.offsets,
                        chunk_shape: &prep.chunk_shape,
                        dataset_shape: shape,
                        resolved,
                        chunk_strides: &prep.chunk_strides,
                        result_strides: &prep.result_strides,
                        elem_size,
                    },
                )?;
                continue;
            }

            // For each dimension, compute which elements within this chunk fall
            // within the selection.
            let dim_indices = collect_selected_chunk_indices(
                &entry.offsets,
                &prep.chunk_shape,
                shape,
                resolved,
                ndim,
            )?;

            // Iterate over the cartesian product of matching indices.
            copy_selected_elements(
                &chunk_data,
                &mut result_buf,
                &dim_indices,
                &prep.chunk_strides,
                &prep.result_strides,
                elem_size,
                ndim,
            )?;
        }

        Ok(result_buf)
    }

    fn try_read_single_chunk_unit_stride_2d<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        chunk_indexing: Option<&ChunkIndexing>,
        shape: &[u64],
        elem_size: usize,
        resolved: &ResolvedSelection,
    ) -> Result<Option<ArrayD<T>>> {
        if shape.len() != 2
            || chunk_dims.len() != 2
            || resolved.dims.len() != 2
            || resolved.result_shape.len() != 2
            || !resolved.is_unit_stride()
            || std::mem::size_of::<T>() != elem_size
            || self.bit_layout.is_some()
            || !T::native_copy_compatible(&self.datatype)
        {
            return Ok(None);
        }

        let chunk_shape = [u64::from(chunk_dims[0]), u64::from(chunk_dims[1])];
        validate_chunk_shape(shape, &chunk_shape)?;

        let row_dim = &resolved.dims[0];
        let col_dim = &resolved.dims[1];
        let Some((first_row_chunk, last_row_chunk)) = row_dim.chunk_index_range(chunk_shape[0])
        else {
            return Ok(None);
        };
        let Some((first_col_chunk, last_col_chunk)) = col_dim.chunk_index_range(chunk_shape[1])
        else {
            return Ok(None);
        };
        if first_row_chunk != last_row_chunk || first_col_chunk != last_col_chunk {
            return Ok(None);
        }

        let first_chunk = [first_row_chunk, first_col_chunk];
        let last_chunk = first_chunk;
        let expected_offsets = [
            checked_mul_u64(first_row_chunk, chunk_shape[0], "single chunk row offset")?,
            checked_mul_u64(
                first_col_chunk,
                chunk_shape[1],
                "single chunk column offset",
            )?,
        ];

        let entries = self.collect_chunk_entries(
            index_address,
            chunk_dims,
            chunk_indexing,
            ChunkEntrySelection {
                shape,
                ndim: 2,
                elem_size,
                chunk_bounds: Some((&first_chunk, &last_chunk)),
            },
        )?;

        if entries.is_empty() {
            return self
                .make_fill_array_from_shape::<T>(resolved.result_elements, &resolved.result_shape)
                .map(Some);
        }

        if entries.len() != 1 || entries[0].offsets.as_slice() != expected_offsets.as_slice() {
            return Ok(None);
        }

        let entry = &entries[0];
        let chunk_data =
            self.load_exact_chunk_data(entry, index_address, &chunk_shape, elem_size)?;

        let row_start = checked_usize(
            row_dim.start - expected_offsets[0],
            "single chunk slice row start",
        )?;
        let col_start = checked_usize(
            col_dim.start - expected_offsets[1],
            "single chunk slice column start",
        )?;
        let row_count = row_dim.count;
        let col_count = col_dim.count;
        let chunk_cols = checked_usize(chunk_shape[1], "single chunk column extent")?;
        let row_bytes = checked_mul_usize(col_count, elem_size, "single chunk slice row bytes")?;

        let mut result_values: Vec<MaybeUninit<T>> = try_uninit_vec::<T>(resolved.result_elements)?;
        let result_ptr = result_values.as_mut_ptr() as *mut u8;
        let result_len = checked_mul_usize(
            result_values.len(),
            std::mem::size_of::<T>(),
            "typed slice result size in bytes",
        )?;

        for row in 0..row_count {
            let chunk_row = checked_add_usize(row_start, row, "single chunk slice source row")?;
            let src_elem = checked_add_usize(
                checked_mul_usize(chunk_row, chunk_cols, "single chunk slice source row")?,
                col_start,
                "single chunk slice source element",
            )?;
            let dst_elem = checked_mul_usize(row, col_count, "single chunk slice destination row")?;

            let src_start =
                checked_mul_usize(src_elem, elem_size, "single chunk slice source byte offset")?;
            let dst_start = checked_mul_usize(
                dst_elem,
                elem_size,
                "single chunk slice destination byte offset",
            )?;
            let src_end =
                checked_add_usize(src_start, row_bytes, "single chunk slice source byte end")?;
            let dst_end = checked_add_usize(
                dst_start,
                row_bytes,
                "single chunk slice destination byte end",
            )?;

            if src_end > chunk_data.len() || dst_end > result_len {
                return Err(Error::InvalidData(format!(
                    "single chunk unit-stride slice out of bounds: source range {}..{} of {} bytes, destination range {}..{} of {} bytes",
                    src_start,
                    src_end,
                    chunk_data.len(),
                    dst_start,
                    dst_end,
                    result_len
                )));
            }

            // SAFETY: the source and destination ranges were checked above;
            // their allocations are live and distinct.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    chunk_data.as_ptr().add(src_start),
                    result_ptr.add(dst_start),
                    row_bytes,
                );
            }
        }

        // SAFETY: this fast path covers one complete unit-stride selection and
        // the row loop initialized every checked destination range.
        let result_values = unsafe { assume_init_vec(result_values) };
        ArrayD::from_shape_vec(IxDyn(&resolved.result_shape), result_values)
            .map(Some)
            .map_err(|e| Error::InvalidData(format!("array shape error: {e}")))
    }

    /// Parallel variant of `read_chunked_slice`: decompresses overlapping chunks
    /// in parallel using Rayon, then copies selected elements into the result buffer.
    ///
    /// Each chunk writes to a disjoint region of the result buffer (chunks don't
    /// overlap in output space), so this is safe to parallelize.
    #[cfg(feature = "rayon")]
    #[inline(never)]
    fn read_chunked_slice_bytes_parallel_from_prep(
        &self,
        index_address: u64,
        elem_size: usize,
        resolved: &ResolvedSelection,
        prep: &PreparedChunkSliceRead,
    ) -> Result<Vec<u8>> {
        if prep.fully_covered_unit_stride {
            let mut result_buf = try_uninit_vec::<u8>(prep.result_total_bytes)?;
            let flat = FlatBufferPtr {
                ptr: result_buf.as_mut_ptr() as *mut u8,
                len: result_buf.len(),
            };
            // SAFETY: `result_buf` covers `prep.result_total_bytes` and
            // `prep.overlapping` has validated unique chunk offsets.
            unsafe {
                self.copy_unit_stride_slice_into_flat(
                    index_address,
                    prep,
                    elem_size,
                    resolved,
                    flat,
                    true,
                )?;
            }
            // SAFETY: the fully-covered selection gate proves that all
            // successful parallel copies initialized every result byte.
            return Ok(unsafe { assume_init_u8_vec(result_buf) });
        }

        let ndim = self.ndim();
        let shape = &self.dataspace.dims;
        let mut result_buf = self.make_output_buffer(prep.result_total_bytes)?;
        let flat = FlatBufferPtr {
            ptr: result_buf.as_mut_ptr(),
            len: result_buf.len(),
        };

        self.visit_chunks_parallel(
            &prep.overlapping,
            index_address,
            &prep.chunk_shape,
            elem_size,
            &|entry, chunk_data| {
                if prep.use_unit_stride_fast_path {
                    // SAFETY: validated chunk offsets are unique, so parallel
                    // overlap copies write disjoint ranges; `result_buf`
                    // remains live through collect.
                    unsafe {
                        flat.copy_unit_stride_chunk_overlap(
                            chunk_data,
                            UnitStrideCopyLayout {
                                chunk_offsets: &entry.offsets,
                                chunk_shape: &prep.chunk_shape,
                                dataset_shape: shape,
                                resolved,
                                chunk_strides: &prep.chunk_strides,
                                result_strides: &prep.result_strides,
                                elem_size,
                            },
                        )?;
                    }
                    return Ok(());
                }

                let dim_indices = collect_selected_chunk_indices(
                    &entry.offsets,
                    &prep.chunk_shape,
                    shape,
                    resolved,
                    ndim,
                )?;

                // SAFETY: each chunk writes to disjoint output positions because
                // chunks occupy non-overlapping regions of the dataset grid and
                // the selection maps each dataset coordinate to a unique result index.
                unsafe {
                    flat.copy_selected(
                        chunk_data,
                        &dim_indices,
                        &prep.chunk_strides,
                        &prep.result_strides,
                        elem_size,
                        ndim,
                    )?;
                }

                Ok(())
            },
        )?;

        Ok(result_buf)
    }

    #[cfg(feature = "rayon")]
    fn read_chunked_slice_parallel<T: H5Type>(
        &self,
        index_address: u64,
        chunk_dims: &[u32],
        _element_size: u32,
        chunk_indexing: Option<&ChunkIndexing>,
        _selection: &SliceInfo,
        resolved: &ResolvedSelection,
    ) -> Result<ArrayD<T>> {
        if resolved.result_elements == 0 {
            return self.make_fill_array_from_shape::<T>(0, &resolved.result_shape);
        }

        if Cursor::is_undefined_offset(index_address, self.offset_size()) {
            return self
                .make_fill_array_from_shape::<T>(resolved.result_elements, &resolved.result_shape);
        }

        let elem_size = self.raw_element_size()?;
        let prep = self.prepare_chunk_slice_read(
            index_address,
            chunk_dims,
            chunk_indexing,
            elem_size,
            resolved,
        )?;

        if prep.fully_covered_unit_stride && self.can_copy_native::<T>(elem_size) {
            let mut result_values: Vec<MaybeUninit<T>> =
                try_uninit_vec::<T>(resolved.result_elements)?;
            let flat = FlatBufferPtr {
                ptr: result_values.as_mut_ptr() as *mut u8,
                len: checked_mul_usize(
                    result_values.len(),
                    std::mem::size_of::<T>(),
                    "typed slice result size in bytes",
                )?,
            };
            // SAFETY: `result_values` has the exact required byte length and
            // `prep.overlapping` has validated unique chunk offsets.
            unsafe {
                self.copy_unit_stride_slice_into_flat(
                    index_address,
                    &prep,
                    elem_size,
                    resolved,
                    flat,
                    true,
                )?;
            }
            // SAFETY: the fully-covered selection gate proves that all
            // successful parallel copies initialized the result.
            let result_values = unsafe { assume_init_vec(result_values) };
            return ArrayD::from_shape_vec(IxDyn(&resolved.result_shape), result_values)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }

        let result_buf = self.read_chunked_slice_bytes_parallel_from_prep(
            index_address,
            elem_size,
            resolved,
            &prep,
        )?;
        self.decode_buffer_with_shape::<T>(
            &result_buf,
            resolved.result_elements,
            &resolved.result_shape,
        )
    }

    fn read_contiguous_slice<T: H5Type>(
        &self,
        address: u64,
        size: u64,
        resolved: &ResolvedSelection,
    ) -> Result<ArrayD<T>> {
        if resolved.result_elements == 0 {
            return self.make_fill_array_from_shape::<T>(0, &resolved.result_shape);
        }

        if self.external_files.is_none()
            && (Cursor::is_undefined_offset(address, self.offset_size()) || size == 0)
        {
            return self
                .make_fill_array_from_shape::<T>(resolved.result_elements, &resolved.result_shape);
        }
        if self.external_files.is_none() {
            self.validate_allocated_raw_data_len(
                "contiguous",
                checked_usize(size, "contiguous dataset size")?,
            )?;
        }

        let shape = &self.dataspace.dims;
        if selection_covers_full_dataset(resolved, shape) {
            return self.read_contiguous::<T>(address, size);
        }

        let elem_size = self.raw_element_size()?;
        let result_total_bytes = checked_mul_usize(
            resolved.result_elements,
            elem_size,
            "contiguous slice result size in bytes",
        )?;
        let dataset_strides = row_major_strides(shape, "contiguous dataset stride")?;
        let result_dims = resolved.result_dims_with_collapsed();
        let result_strides = result_strides_for_dims(&result_dims)?;
        let direct_layout = ContiguousSliceDirectLayout {
            dataset_strides: &dataset_strides,
            result_strides: &result_strides,
            elem_size,
            result_total_bytes,
        };
        if self.external_files.is_none() && self.can_copy_native::<T>(elem_size) {
            let mut result_values: Vec<MaybeUninit<T>> =
                try_uninit_vec::<T>(resolved.result_elements)?;
            // SAFETY: `MaybeUninit<u8>` has alignment 1 and `result_values`
            // covers `resolved.result_elements * size_of::<T>() == result_total_bytes`
            // contiguous bytes.
            let raw_dst = unsafe {
                std::slice::from_raw_parts_mut(
                    result_values.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                    result_total_bytes,
                )
            };
            self.read_contiguous_slice_into_uninit(
                address,
                size,
                resolved,
                direct_layout,
                raw_dst,
            )?;
            // SAFETY: `read_contiguous_slice_into_uninit` initialized every byte
            // in `raw_dst`, and `can_copy_native::<T>` guarantees native-endian
            // valid bit patterns for `T`.
            let result_values = unsafe { assume_init_vec(result_values) };
            return ArrayD::from_shape_vec(IxDyn(&resolved.result_shape), result_values)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }
        let result_buf =
            self.read_contiguous_slice_bytes_direct(address, size, resolved, direct_layout)?;

        self.decode_buffer_with_shape::<T>(
            &result_buf,
            resolved.result_elements,
            &resolved.result_shape,
        )
    }

    fn read_contiguous_slice_bytes_direct(
        &self,
        address: u64,
        size: u64,
        resolved: &ResolvedSelection,
        layout: ContiguousSliceDirectLayout<'_>,
    ) -> Result<Vec<u8>> {
        let mut result_buf = try_uninit_vec::<u8>(layout.result_total_bytes)?;
        self.read_contiguous_slice_into_uninit(address, size, resolved, layout, &mut result_buf)?;
        // SAFETY: `read_contiguous_slice_into_uninit` initialized every byte of `result_buf`.
        Ok(unsafe { assume_init_u8_vec(result_buf) })
    }

    fn read_contiguous_slice_into_uninit(
        &self,
        address: u64,
        size: u64,
        resolved: &ResolvedSelection,
        layout: ContiguousSliceDirectLayout<'_>,
        result_buf: &mut [MaybeUninit<u8>],
    ) -> Result<()> {
        if result_buf.len() != layout.result_total_bytes {
            return Err(Error::InvalidData(format!(
                "contiguous slice destination has {} bytes, expected {} bytes",
                result_buf.len(),
                layout.result_total_bytes
            )));
        }
        let shape = &self.dataspace.dims;
        let ndim = shape.len();
        if resolved.dims.len() != ndim
            || layout.dataset_strides.len() != ndim
            || layout.result_strides.len() != ndim
        {
            return Err(Error::InvalidData(format!(
                "contiguous slice layout rank does not match dataset rank {ndim}"
            )));
        }

        let storage_len = if self.external_files.is_some() {
            checked_mul_usize(
                checked_usize(self.num_elements()?, "dataset element count")?,
                layout.elem_size,
                "external dataset size",
            )?
        } else {
            checked_usize(size, "contiguous dataset size")?
        };
        let tail_start = contiguous_slice_tail_start(shape, resolved);
        let block_elements = contiguous_slice_block_elements(resolved, tail_start)?;
        let block_bytes = checked_mul_usize(
            block_elements,
            layout.elem_size,
            "contiguous slice block size in bytes",
        )?;
        let is_external = self.external_files.is_some();
        let prefix_blocks =
            resolved.dims[..tail_start]
                .iter()
                .try_fold(1usize, |acc, dim| -> Result<usize> {
                    checked_mul_usize(acc, dim.count, "contiguous slice block count")
                })?;
        let mut counters = vec![0usize; tail_start];
        let mut blocks: Vec<(u64, usize)> = if is_external {
            Vec::new()
        } else {
            Vec::with_capacity(prefix_blocks)
        };
        let mut external_buf = if is_external {
            self.make_output_buffer(layout.result_total_bytes)?
        } else {
            Vec::new()
        };

        for _ in 0..prefix_blocks {
            let mut source_elem = 0usize;
            let mut result_elem = 0usize;

            for (d, &counter) in counters.iter().enumerate().take(tail_start) {
                let ordinal = u64::try_from(counter).map_err(|_| {
                    Error::InvalidData("contiguous slice ordinal exceeds u64".to_string())
                })?;
                let coord = checked_add_u64(
                    resolved.dims[d].start,
                    checked_mul_u64(
                        ordinal,
                        resolved.dims[d].step,
                        "contiguous slice coordinate",
                    )?,
                    "contiguous slice coordinate",
                )?;
                let coord = checked_usize(coord, "contiguous slice source index")?;
                let source_term =
                    checked_mul_usize(coord, layout.dataset_strides[d], "contiguous slice source")?;
                let result_term = checked_mul_usize(
                    counter,
                    layout.result_strides[d],
                    "contiguous slice result",
                )?;
                source_elem =
                    checked_add_usize(source_elem, source_term, "contiguous slice source")?;
                result_elem =
                    checked_add_usize(result_elem, result_term, "contiguous slice result")?;
            }

            for (d, &dataset_stride) in layout
                .dataset_strides
                .iter()
                .enumerate()
                .take(ndim)
                .skip(tail_start)
            {
                let coord = checked_usize(resolved.dims[d].start, "contiguous slice source index")?;
                let source_term =
                    checked_mul_usize(coord, dataset_stride, "contiguous slice source")?;
                source_elem =
                    checked_add_usize(source_elem, source_term, "contiguous slice source")?;
            }

            let source_start = checked_mul_usize(
                source_elem,
                layout.elem_size,
                "contiguous slice source byte offset",
            )?;
            let source_end = checked_add_usize(
                source_start,
                block_bytes,
                "contiguous slice source byte end",
            )?;
            if source_end > storage_len {
                return Err(Error::InvalidData(format!(
                    "contiguous slice range {}..{} exceeds dataset storage size {}",
                    source_start, source_end, storage_len
                )));
            }

            let dst_start = checked_mul_usize(
                result_elem,
                layout.elem_size,
                "contiguous slice destination byte offset",
            )?;
            let dst_end = checked_add_usize(
                dst_start,
                block_bytes,
                "contiguous slice destination byte end",
            )?;
            if dst_end > layout.result_total_bytes {
                return Err(Error::InvalidData(format!(
                    "contiguous slice destination range {}..{} exceeds result size {}",
                    dst_start, dst_end, layout.result_total_bytes
                )));
            }

            if is_external {
                self.read_external_range_into(source_start, &mut external_buf[dst_start..dst_end])?;
            } else {
                let file_offset = checked_add_u64(
                    address,
                    u64::try_from(source_start).map_err(|_| {
                        Error::InvalidData("contiguous logical offset exceeds u64 capacity".into())
                    })?,
                    "contiguous read file offset",
                )?;
                blocks.push((file_offset, dst_start));
            }

            let mut carry = true;
            for d in (0..tail_start).rev() {
                if carry {
                    counters[d] += 1;
                    if counters[d] < resolved.dims[d].count {
                        carry = false;
                    } else {
                        counters[d] = 0;
                    }
                }
            }
        }

        if is_external {
            // SAFETY: `external_buf` and `result_buf` have identical length
            // `layout.result_total_bytes` and are distinct allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    external_buf.as_ptr(),
                    result_buf.as_mut_ptr().cast::<u8>(),
                    layout.result_total_bytes,
                );
            }
            return Ok(());
        }

        #[cfg(feature = "rayon")]
        let use_parallel = blocks.len() >= 2
            && layout.result_total_bytes >= 64 * 1024
            && !self.context.storage.is_zero_copy();
        #[cfg(feature = "rayon")]
        if use_parallel {
            let base_ptr = result_buf.as_mut_ptr() as usize;
            let total_len = result_buf.len();
            crate::parallel::par_try_for_each_index(blocks.len(), &|pos| {
                let (file_offset, dst_start) = blocks[pos];
                let dst_end = checked_add_usize(
                    dst_start,
                    block_bytes,
                    "contiguous slice destination byte end",
                )?;
                if dst_end > total_len {
                    return Err(Error::InvalidData(
                        "contiguous slice destination out of bounds".into(),
                    ));
                }
                // SAFETY: each block writes a disjoint `dst_start..dst_end` span
                // inside `result_buf`, which outlives the parallel iteration.
                let slot = unsafe {
                    std::slice::from_raw_parts_mut(
                        (base_ptr as *mut MaybeUninit<u8>).add(dst_start),
                        block_bytes,
                    )
                };
                self.context
                    .storage
                    .read_range_into_uninit(file_offset, slot)
            })?;
            return Ok(());
        }

        for (file_offset, dst_start) in blocks {
            self.context.storage.read_range_into_uninit(
                file_offset,
                &mut result_buf[dst_start..dst_start + block_bytes],
            )?;
        }
        Ok(())
    }

    fn read_compact_slice<T: H5Type>(
        &self,
        data: &[u8],
        selection: &SliceInfo,
    ) -> Result<ArrayD<T>> {
        let full = self.read_compact::<T>(data)?;
        slice_array(&full, selection, &self.dataspace.dims)
    }

    pub(crate) fn read_raw_bytes_into_slice(&self, dst: &mut [u8]) -> Result<()> {
        self.read_raw_bytes_into_inner(dst)
    }

    pub(crate) fn is_chunked_layout(&self) -> bool {
        matches!(self.layout, DataLayout::Chunked { .. })
    }

    /// Returns `true` when this dataset uses a non-trivial datatype bit layout
    /// (bit offset/precision requiring post-cache unpacking).
    pub fn has_bit_layout(&self) -> bool {
        self.bit_layout.is_some()
    }

    pub(crate) fn chunk_layout_info(&self) -> Option<(u64, &[u32], Option<&ChunkIndexing>)> {
        match &self.layout {
            DataLayout::Chunked {
                address,
                dims,
                chunk_indexing,
                ..
            } => Some((*address, dims.as_slice(), chunk_indexing.as_ref())),
            _ => None,
        }
    }

    pub(crate) fn max_chunk_bytes(&self) -> usize {
        self.context.max_chunk_bytes
    }

    fn span_len_nonzero(start: u64, end: u64) -> Option<usize> {
        usize::try_from(end.saturating_sub(start))
            .ok()
            .filter(|&len| len > 0)
    }

    pub(crate) fn prefetch_storage_range(&self, start: u64, end: u64) {
        if self.context.storage.storage_medium() == io_guard::StorageMedium::TapeOrOffline {
            return;
        }
        if let Some(len) = Self::span_len_nonzero(start, end) {
            self.context.storage.prefetch_range(start, len);
        }
    }

    pub(crate) fn should_release_ranges(&self) -> bool {
        self.context.cache_advice.should_release_ranges()
    }

    pub(crate) fn release_storage_range(&self, start: u64, end: u64) {
        if let Some(len) = Self::span_len_nonzero(start, end) {
            self.context.storage.release_range(start, len);
        }
    }

    pub(crate) fn decode_buffer_with_shape<T: H5Type>(
        &self,
        raw: &[u8],
        n: usize,
        shape: &[usize],
    ) -> Result<ArrayD<T>> {
        let elem_size = self.raw_element_size()?;
        let expected_bytes = checked_mul_usize(n, elem_size, "decoded buffer byte length")?;
        if raw.len() != expected_bytes {
            return Err(Error::InvalidData(format!(
                "decoded buffer has {} bytes, expected {} bytes",
                raw.len(),
                expected_bytes
            )));
        }

        let unpacked;
        let raw = if let Some(layout) = &self.bit_layout {
            let mut copy = raw.to_vec();
            crate::messages::datatype::apply_bit_layout_tree_to_buffer(
                &self.datatype,
                layout,
                &mut copy,
                false,
            )?;
            unpacked = copy;
            unpacked.as_slice()
        } else {
            raw
        };

        if let Some(elements) = T::decode_vec(raw, &self.datatype, n) {
            let elements = elements?;
            return ArrayD::from_shape_vec(IxDyn(shape), elements)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }

        let mut elements = Vec::with_capacity(n);
        for i in 0..n {
            let start = checked_mul_usize(i, elem_size, "decoded element byte offset")?;
            let end = checked_mul_usize(i + 1, elem_size, "decoded element end offset")?;
            elements.push(T::from_bytes(&raw[start..end], &self.datatype)?);
        }

        ArrayD::from_shape_vec(IxDyn(shape), elements)
            .map_err(|e| Error::InvalidData(format!("array shape error: {e}")))
    }

    pub(crate) fn decode_raw_data<T: H5Type>(&self, raw: &[u8]) -> Result<ArrayD<T>> {
        let n = checked_usize(self.num_elements()?, "dataset element count")?;
        let mut shape = Vec::with_capacity(self.dataspace.dims.len());
        for &dim in &self.dataspace.dims {
            shape.push(checked_usize(dim, "dataset dimension")?);
        }
        self.decode_buffer_with_shape::<T>(raw, n, &shape)
    }

    fn make_fill_array<T: H5Type>(&self) -> Result<ArrayD<T>> {
        let n = checked_usize(self.num_elements()?, "dataset element count")?;
        let mut shape = Vec::with_capacity(self.dataspace.dims.len());
        for &dim in &self.dataspace.dims {
            shape.push(checked_usize(dim, "dataset dimension")?);
        }
        self.make_fill_array_from_shape::<T>(n, &shape)
    }

    fn make_fill_array_from_shape<T: H5Type>(
        &self,
        element_count: usize,
        shape: &[usize],
    ) -> Result<ArrayD<T>> {
        let elem_size = self.raw_element_size()?;
        let total_bytes = checked_mul_usize(element_count, elem_size, "fill result size in bytes")?;
        let fill = self.make_output_buffer(total_bytes)?;
        self.decode_buffer_with_shape::<T>(&fill, element_count, shape)
    }

    fn tiling_fill_bytes(&self, len: usize) -> Option<&[u8]> {
        let fill_bytes = self.fill_value()?.value.as_deref()?;
        (!fill_bytes.is_empty() && len % fill_bytes.len() == 0).then_some(fill_bytes)
    }

    fn make_output_buffer(&self, total_bytes: usize) -> Result<Vec<u8>> {
        if let Some(fill_bytes) = self.tiling_fill_bytes(total_bytes) {
            let mut buf = try_uninit_vec::<u8>(total_bytes)?;
            for slot in buf.chunks_exact_mut(fill_bytes.len()) {
                // SAFETY: `slot.len() == fill_bytes.len()`, distinct allocations.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        fill_bytes.as_ptr(),
                        slot.as_mut_ptr().cast::<u8>(),
                        fill_bytes.len(),
                    );
                }
            }
            // SAFETY: every `fill_bytes.len()` chunk covering `total_bytes` was written.
            return Ok(unsafe { assume_init_u8_vec(buf) });
        }
        try_zeroed_bytes(total_bytes)
    }

    pub(crate) fn fill_output_buffer(&self, buf: &mut [u8]) {
        if let Some(fill_bytes) = self.tiling_fill_bytes(buf.len()) {
            for chunk in buf.chunks_exact_mut(fill_bytes.len()) {
                chunk.copy_from_slice(fill_bytes);
            }
        } else {
            buf.fill(0);
        }
    }

    fn validate_allocated_raw_data_len(&self, storage_kind: &str, actual_len: usize) -> Result<()> {
        let expected_len = self.raw_byte_len()?;
        if actual_len != expected_len {
            return Err(Error::InvalidData(format!(
                "{storage_kind} raw data has {actual_len} bytes, expected {expected_len} bytes"
            )));
        }
        Ok(())
    }

    fn decode_native_bytes(&self, bytes: &mut [u8]) -> Result<()> {
        if let Some(layout) = &self.bit_layout {
            return crate::messages::datatype::apply_bit_layout_tree_to_buffer(
                &self.datatype,
                layout,
                bytes,
                true,
            );
        }
        self.convert_to_native_endian(bytes)
    }

    fn convert_to_native_endian(&self, bytes: &mut [u8]) -> Result<()> {
        let count = checked_usize(self.num_elements()?, "dataset element count")?;
        convert_datatype_to_native_endian(&self.datatype, self.vlen_reference_size(), bytes, count)
    }
}

pub(crate) fn dataset_shape(dataset: &Dataset) -> &[u64] {
    &dataset.dataspace.dims
}

#[cfg(feature = "rayon")]
pub(crate) fn visit_chunks_parallel_pub(
    dataset: &Dataset,
    entries: &[chunk_index::ChunkEntry],
    dataset_addr: u64,
    chunk_shape: &[u64],
    elem_size: usize,
    on_chunk: &(dyn Fn(&chunk_index::ChunkEntry, &[u8]) -> Result<()> + Sync),
) -> Result<()> {
    dataset.visit_chunks_parallel(entries, dataset_addr, chunk_shape, elem_size, on_chunk)
}

pub(crate) fn visit_chunks_pub(
    dataset: &Dataset,
    entries: &[chunk_index::ChunkEntry],
    dataset_addr: u64,
    chunk_shape: &[u64],
    elem_size: usize,
    on_chunk: &mut dyn FnMut(&chunk_index::ChunkEntry, &[u8]) -> Result<()>,
) -> Result<()> {
    dataset.visit_chunks(entries, dataset_addr, chunk_shape, elem_size, on_chunk)
}

fn native_byte_order() -> ByteOrder {
    if cfg!(target_endian = "little") {
        ByteOrder::LittleEndian
    } else {
        ByteOrder::BigEndian
    }
}

fn convert_datatype_to_native_endian(
    dtype: &Datatype,
    vlen_reference_size: usize,
    bytes: &mut [u8],
    count: usize,
) -> Result<()> {
    match dtype {
        Datatype::FixedPoint {
            size, byte_order, ..
        }
        | Datatype::FloatingPoint { size, byte_order }
        | Datatype::Bitfield { size, byte_order } => {
            swap_elements_to_native(bytes, count, *size as usize, *byte_order)
        }
        Datatype::BFloat16 { byte_order } => swap_elements_to_native(bytes, count, 2, *byte_order),
        Datatype::Complex {
            component_size,
            byte_order,
        } => {
            let total_components = checked_mul_usize(count, 2, "complex component count")?;
            swap_elements_to_native(
                bytes,
                total_components,
                usize::from(*component_size),
                *byte_order,
            )
        }
        Datatype::Enum { base, .. } => {
            convert_datatype_to_native_endian(base, vlen_reference_size, bytes, count)
        }
        Datatype::Array { base, dims } => {
            let array_count = dims.iter().try_fold(1usize, |acc, &dim| {
                checked_mul_usize(
                    acc,
                    checked_usize(dim, "array datatype dimension")?,
                    "array datatype element count",
                )
            })?;
            let total_count =
                checked_mul_usize(count, array_count, "array datatype total element count")?;
            convert_datatype_to_native_endian(base, vlen_reference_size, bytes, total_count)
        }
        Datatype::Compound { size, fields } => {
            let record_size = *size as usize;
            let required = checked_mul_usize(count, record_size, "compound byte length")?;
            if bytes.len() < required {
                return Err(Error::InvalidData(format!(
                    "compound native-endian conversion needs {required} bytes, got {}",
                    bytes.len()
                )));
            }

            for record in 0..count {
                let record_start =
                    checked_mul_usize(record, record_size, "compound record byte offset")?;
                for field in fields {
                    let field_offset = field.byte_offset as usize;
                    let field_size =
                        raw_element_size_for_datatype(&field.datatype, vlen_reference_size)?;
                    let field_start = checked_add_usize(
                        record_start,
                        field_offset,
                        "compound field byte offset",
                    )?;
                    let field_end =
                        checked_add_usize(field_start, field_size, "compound field byte end")?;
                    if field_end > bytes.len() || field_offset + field_size > record_size {
                        return Err(Error::InvalidData(format!(
                            "compound field '{}' range exceeds record size",
                            field.name
                        )));
                    }
                    convert_datatype_to_native_endian(
                        &field.datatype,
                        vlen_reference_size,
                        &mut bytes[field_start..field_end],
                        1,
                    )?;
                }
            }
            Ok(())
        }
        Datatype::String { .. }
        | Datatype::VarLen { .. }
        | Datatype::Opaque { .. }
        | Datatype::Reference { .. } => Ok(()),
    }
}

fn swap_elements_to_native(
    bytes: &mut [u8],
    count: usize,
    elem_size: usize,
    byte_order: ByteOrder,
) -> Result<()> {
    let required = checked_mul_usize(count, elem_size, "native-endian byte length")?;
    if bytes.len() < required {
        return Err(Error::InvalidData(format!(
            "native-endian conversion needs {required} bytes, got {}",
            bytes.len()
        )));
    }

    if elem_size <= 1 || byte_order == native_byte_order() {
        return Ok(());
    }

    for chunk in bytes[..required].chunks_exact_mut(elem_size) {
        chunk.reverse();
    }
    Ok(())
}

fn attribute_from_message_storage(message: &AttributeMessage, context: &FileContext) -> Attribute {
    let decoded_strings = message
        .dataspace
        .num_elements()
        .ok()
        .and_then(|element_count| {
            decoded_vlen_strings_storage(
                &message.datatype,
                &message.raw_data,
                context,
                element_count,
            )
        });
    let raw_data = match &message.datatype {
        Datatype::VarLen {
            base,
            kind: VarLenKind::String,
            ..
        } if base.is_vlen_string_base() && matches!(message.dataspace.num_elements(), Ok(1)) => {
            resolve_vlen_bytes_storage(&message.raw_data, context)
                .unwrap_or_else(|_| message.raw_data.clone())
        }
        _ => message.raw_data.clone(),
    };

    Attribute {
        name: message.name.clone(),
        datatype: message.datatype.clone(),
        shape: match message.dataspace.dataspace_type {
            DataspaceType::Scalar => vec![],
            DataspaceType::Null => vec![0],
            DataspaceType::Simple => message.dataspace.dims.clone(),
        },
        raw_data,
        decoded_strings,
    }
}

fn normalize_layout(layout: DataLayout, dataspace: &DataspaceMessage) -> DataLayout {
    match layout {
        DataLayout::Chunked {
            address,
            mut dims,
            mut element_size,
            chunk_indexing,
        } if dims.len() == dataspace.dims.len() + 1 => {
            if let Some(legacy_element_size) = dims.pop() {
                if element_size == 0 {
                    element_size = legacy_element_size;
                }
            }
            DataLayout::Chunked {
                address,
                dims,
                element_size,
                chunk_indexing,
            }
        }
        other => other,
    }
}

fn datatype_contains_vlen(dtype: &Datatype) -> bool {
    match dtype {
        Datatype::String {
            size: StringSize::Variable,
            ..
        }
        | Datatype::VarLen { .. } => true,
        Datatype::Compound { fields, .. } => fields
            .iter()
            .any(|field| datatype_contains_vlen(&field.datatype)),
        Datatype::Array { base, .. } => datatype_contains_vlen(base),
        _ => false,
    }
}

fn collect_vlen_heap_addresses_from_value(
    dtype: &Datatype,
    bytes: &[u8],
    offset_size: u8,
    ref_size: usize,
    out: &mut Vec<u64>,
) {
    match dtype {
        Datatype::String {
            size: StringSize::Variable,
            ..
        }
        | Datatype::VarLen { .. } => {
            if bytes.len() < ref_size {
                return;
            }
            let mut cursor = Cursor::new(bytes);
            if cursor.skip(4).is_err() {
                return;
            }
            let Ok(heap_addr) = cursor.read_offset(offset_size) else {
                return;
            };
            let Ok(obj_index) = cursor.read_u32_le() else {
                return;
            };
            if heap_addr != 0
                && obj_index != 0
                && !Cursor::is_undefined_offset(heap_addr, offset_size)
            {
                out.push(heap_addr);
            }
        }
        Datatype::Compound { fields, .. } => {
            for field in fields {
                if !datatype_contains_vlen(&field.datatype) {
                    continue;
                }
                let start = field.byte_offset as usize;
                let Ok(len) = raw_element_size_for_datatype(&field.datatype, ref_size) else {
                    continue;
                };
                let Some(end) = start.checked_add(len) else {
                    continue;
                };
                if let Some(field_bytes) = bytes.get(start..end) {
                    collect_vlen_heap_addresses_from_value(
                        &field.datatype,
                        field_bytes,
                        offset_size,
                        ref_size,
                        out,
                    );
                }
            }
        }
        Datatype::Array { base, dims } => {
            if !datatype_contains_vlen(base) {
                return;
            }
            let Ok(elem_size) = raw_element_size_for_datatype(base, ref_size) else {
                return;
            };
            if elem_size == 0 {
                return;
            }
            let Ok(count) = dims.iter().try_fold(1usize, |acc, &dim| {
                let dim = checked_usize(dim, "array datatype dimension")?;
                checked_mul_usize(acc, dim, "array datatype element count")
            }) else {
                return;
            };
            for elem_bytes in bytes.chunks_exact(elem_size).take(count) {
                collect_vlen_heap_addresses_from_value(
                    base,
                    elem_bytes,
                    offset_size,
                    ref_size,
                    out,
                );
            }
        }
        _ => {}
    }
}

fn raw_element_size_for_datatype(dtype: &Datatype, vlen_reference_size: usize) -> Result<usize> {
    match dtype {
        Datatype::String {
            size: StringSize::Variable,
            ..
        }
        | Datatype::VarLen { .. } => Ok(vlen_reference_size),
        Datatype::Array { base, dims } => {
            let base_size = raw_element_size_for_datatype(base, vlen_reference_size)?;
            let count = dims.iter().try_fold(1usize, |acc, &dim| {
                let dim = checked_usize(dim, "array datatype dimension")?;
                checked_mul_usize(acc, dim, "array datatype element count")
            })?;
            checked_mul_usize(base_size, count, "array datatype byte size")
        }
        Datatype::Enum { base, .. } => raw_element_size_for_datatype(base, vlen_reference_size),
        Datatype::FixedPoint { size, .. }
        | Datatype::FloatingPoint { size, .. }
        | Datatype::Bitfield { size, .. }
        | Datatype::Reference { size, .. } => Ok(*size as usize),
        Datatype::BFloat16 { .. } => Ok(2),
        Datatype::Complex { component_size, .. } => Ok(usize::from(*component_size) * 2),
        Datatype::String {
            size: StringSize::Fixed(len),
            ..
        } => Ok(*len as usize),
        Datatype::Compound { size, .. } | Datatype::Opaque { size, .. } => Ok(*size as usize),
    }
}

#[cfg(test)]
/// Copy a chunk's data into the flat output buffer at the correct position.
fn copy_chunk_to_flat(
    chunk_data: &[u8],
    flat: &mut [u8],
    chunk_offsets: &[u64],
    chunk_shape: &[u64],
    dataset_shape: &[u64],
    elem_size: usize,
) -> Result<()> {
    let dataset_strides = row_major_strides(dataset_shape, "dataset stride")
        .expect("dataset strides should fit in usize");
    let chunk_strides =
        row_major_strides(chunk_shape, "chunk stride").expect("chunk strides should fit in usize");
    copy_chunk_to_flat_with_strides(
        chunk_data,
        flat,
        ChunkCopyLayout {
            chunk_offsets,
            chunk_shape,
            dataset_shape,
            dataset_strides: &dataset_strides,
            chunk_strides: &chunk_strides,
            elem_size,
        },
    )
}

#[cfg(test)]
fn copy_chunk_to_flat_with_strides(
    chunk_data: &[u8],
    flat: &mut [u8],
    layout: ChunkCopyLayout<'_>,
) -> Result<()> {
    // SAFETY: the mutable slice supplies a live, exclusively borrowed output
    // allocation, and the pointer helper checks every source and destination
    // range.
    unsafe {
        copy_chunk_to_flat_with_strides_ptr(
            chunk_data,
            FlatBufferPtr {
                ptr: flat.as_mut_ptr(),
                len: flat.len(),
            },
            layout,
        )
    }
}

#[inline(always)]
unsafe fn copy_chunk_to_flat_with_strides_ptr(
    chunk_data: &[u8],
    flat: FlatBufferPtr,
    layout: ChunkCopyLayout<'_>,
) -> Result<()> {
    let ndim = layout.dataset_shape.len();
    if layout.chunk_offsets.len() != ndim
        || layout.chunk_shape.len() != ndim
        || layout.dataset_strides.len() != ndim
        || layout.chunk_strides.len() != ndim
    {
        return Err(Error::InvalidData(format!(
            "chunk copy layout rank does not match dataset rank {ndim}"
        )));
    }

    if ndim == 0 {
        if chunk_data.len() < layout.elem_size || flat.len < layout.elem_size {
            return Err(Error::InvalidData(format!(
                "scalar chunk copy requires {} bytes, got source {} and destination {}",
                layout.elem_size,
                chunk_data.len(),
                flat.len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(chunk_data.as_ptr(), flat.ptr, layout.elem_size);
        }
        return Ok(());
    }

    // Total elements in this chunk (clamped to dataset boundaries)
    let mut actual_chunk_shape = Vec::with_capacity(ndim);
    for i in 0..ndim {
        if layout.chunk_offsets[i] >= layout.dataset_shape[i] {
            return Err(Error::InvalidData(format!(
                "chunk offset {} is outside dimension {} of size {}",
                layout.chunk_offsets[i], i, layout.dataset_shape[i]
            )));
        }
        let remaining = layout.dataset_shape[i] - layout.chunk_offsets[i];
        actual_chunk_shape.push(checked_usize(
            remaining.min(layout.chunk_shape[i]),
            "actual chunk extent",
        )?);
    }

    let row_elems = *actual_chunk_shape.last().unwrap_or(&1);
    let row_bytes = checked_mul_usize(row_elems, layout.elem_size, "chunk row bytes")?;
    let mut dataset_origin = 0usize;
    for (d, offset) in layout.chunk_offsets.iter().enumerate() {
        let offset = checked_usize(*offset, "chunk offset")?;
        let term = checked_mul_usize(offset, layout.dataset_strides[d], "chunk origin")?;
        dataset_origin = checked_add_usize(dataset_origin, term, "chunk origin")?;
    }

    if ndim == 1 {
        let dst_start = checked_mul_usize(dataset_origin, layout.elem_size, "chunk dst offset")?;
        let dst_end = checked_add_usize(dst_start, row_bytes, "chunk dst end")?;
        if row_bytes > chunk_data.len() || dst_end > flat.len {
            return Err(Error::InvalidData(format!(
                "chunk copy out of bounds: source row needs {} bytes from {} bytes, destination range {}..{} exceeds {} bytes",
                row_bytes,
                chunk_data.len(),
                dst_start,
                dst_end,
                flat.len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(chunk_data.as_ptr(), flat.ptr.add(dst_start), row_bytes);
        }
        return Ok(());
    }

    let outer_dims = &actual_chunk_shape[..ndim - 1];
    let total_rows = checked_product_usize(outer_dims, "chunk row count")?;
    let mut outer_idx = vec![0usize; ndim - 1];

    for _ in 0..total_rows {
        let mut chunk_row = 0usize;
        let mut dataset_row = dataset_origin;
        for (d, outer) in outer_idx.iter().copied().enumerate() {
            let chunk_term = checked_mul_usize(outer, layout.chunk_strides[d], "chunk row")?;
            let dataset_term = checked_mul_usize(outer, layout.dataset_strides[d], "dataset row")?;
            chunk_row = checked_add_usize(chunk_row, chunk_term, "chunk row")?;
            dataset_row = checked_add_usize(dataset_row, dataset_term, "dataset row")?;
        }

        let src_start = checked_mul_usize(chunk_row, layout.elem_size, "chunk src offset")?;
        let dst_start = checked_mul_usize(dataset_row, layout.elem_size, "chunk dst offset")?;
        let src_end = checked_add_usize(src_start, row_bytes, "chunk src end")?;
        let dst_end = checked_add_usize(dst_start, row_bytes, "chunk dst end")?;
        if src_end > chunk_data.len() || dst_end > flat.len {
            return Err(Error::InvalidData(format!(
                "chunk copy out of bounds: source range {}..{} of {} bytes, destination range {}..{} of {} bytes",
                src_start,
                src_end,
                chunk_data.len(),
                dst_start,
                dst_end,
                flat.len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(
                chunk_data.as_ptr().add(src_start),
                flat.ptr.add(dst_start),
                row_bytes,
            );
        }

        let mut carry = true;
        for d in (0..outer_idx.len()).rev() {
            if carry {
                outer_idx[d] += 1;
                if outer_idx[d] < outer_dims[d] {
                    carry = false;
                } else {
                    outer_idx[d] = 0;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn checked_product_usize(values: &[usize], context: &str) -> Result<usize> {
    let mut product = 1usize;
    for &value in values {
        product = checked_mul_usize(product, value, context)?;
    }
    Ok(product)
}

pub(crate) fn unit_stride_chunk_overlap_plan(
    chunk_offsets: &[u64],
    chunk_shape: &[u64],
    dataset_shape: &[u64],
    resolved: &ResolvedSelection,
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let ndim = dataset_shape.len();
    let mut overlap_counts = Vec::with_capacity(ndim);
    let mut chunk_local_start = Vec::with_capacity(ndim);
    let mut result_start = Vec::with_capacity(ndim);

    for d in 0..ndim {
        let chunk_start = chunk_offsets[d];
        let chunk_end = chunk_start
            .saturating_add(chunk_shape[d])
            .min(dataset_shape[d]);
        let dim = &resolved.dims[d];
        let overlap_start = chunk_start.max(dim.start);
        let overlap_end = chunk_end.min(dim.end);
        if overlap_start >= overlap_end {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        overlap_counts.push(checked_usize(
            overlap_end - overlap_start,
            "chunk overlap size",
        )?);
        chunk_local_start.push(checked_usize(
            overlap_start - chunk_start,
            "chunk overlap start",
        )?);
        result_start.push(checked_usize(
            overlap_start - dim.start,
            "slice result overlap start",
        )?);
    }

    Ok((overlap_counts, chunk_local_start, result_start))
}

#[inline(always)]
fn copy_unit_stride_chunk_overlap(
    chunk_data: &[u8],
    result_buf: &mut [u8],
    layout: UnitStrideCopyLayout<'_>,
) -> Result<()> {
    // SAFETY: the mutable slice supplies a live, exclusively borrowed output
    // allocation, and the pointer helper checks every source and destination
    // range.
    unsafe {
        copy_unit_stride_chunk_overlap_ptr(
            chunk_data,
            FlatBufferPtr {
                ptr: result_buf.as_mut_ptr(),
                len: result_buf.len(),
            },
            layout,
        )
    }
}

/// Copy a unit-step rectangular overlap from a chunk into the result buffer.
///
/// This is the hot path for contiguous hyperslab reads over chunked datasets:
/// rather than copying one element at a time, it copies contiguous runs along
/// the innermost dimension with a single memcpy per output row.
///
/// # Safety
///
/// The caller must guarantee that `[result_ptr .. result_ptr + result_len)` is
/// valid for writes. Concurrent callers must write to disjoint byte ranges.
#[inline(always)]
unsafe fn copy_unit_stride_chunk_overlap_ptr(
    chunk_data: &[u8],
    result: FlatBufferPtr,
    layout: UnitStrideCopyLayout<'_>,
) -> Result<()> {
    let ndim = layout.dataset_shape.len();
    if layout.chunk_offsets.len() != ndim
        || layout.chunk_shape.len() != ndim
        || layout.resolved.dims.len() != ndim
        || layout.chunk_strides.len() != ndim
        || layout.result_strides.len() != ndim
    {
        return Err(Error::InvalidData(format!(
            "unit-stride copy layout rank does not match dataset rank {ndim}"
        )));
    }

    if ndim == 0 {
        if chunk_data.len() < layout.elem_size || result.len < layout.elem_size {
            return Err(Error::InvalidData(format!(
                "scalar slice copy requires {} bytes, got source {} and destination {}",
                layout.elem_size,
                chunk_data.len(),
                result.len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(chunk_data.as_ptr(), result.ptr, layout.elem_size);
        }
        return Ok(());
    }

    let (overlap_counts, chunk_local_start, result_start) = unit_stride_chunk_overlap_plan(
        layout.chunk_offsets,
        layout.chunk_shape,
        layout.dataset_shape,
        layout.resolved,
    )?;
    if overlap_counts.is_empty() {
        return Ok(());
    }

    let row_elems = *overlap_counts.last().unwrap_or(&1);
    let row_bytes = checked_mul_usize(row_elems, layout.elem_size, "unit-stride slice row bytes")?;

    let mut chunk_origin = 0usize;
    let mut result_origin = 0usize;
    for d in 0..ndim {
        let chunk_term = checked_mul_usize(
            chunk_local_start[d],
            layout.chunk_strides[d],
            "chunk overlap origin",
        )?;
        let result_term = checked_mul_usize(
            result_start[d],
            layout.result_strides[d],
            "slice result origin",
        )?;
        chunk_origin = checked_add_usize(chunk_origin, chunk_term, "chunk overlap origin")?;
        result_origin = checked_add_usize(result_origin, result_term, "slice result origin")?;
    }

    if ndim == 1 {
        let src_start = checked_mul_usize(chunk_origin, layout.elem_size, "slice src offset")?;
        let dst_start = checked_mul_usize(result_origin, layout.elem_size, "slice dst offset")?;
        let src_end = checked_add_usize(src_start, row_bytes, "slice src end")?;
        let dst_end = checked_add_usize(dst_start, row_bytes, "slice dst end")?;
        if src_end > chunk_data.len() || dst_end > result.len {
            return Err(Error::InvalidData(format!(
                "unit-stride slice copy out of bounds: source range {}..{} of {} bytes, destination range {}..{} of {} bytes",
                src_start,
                src_end,
                chunk_data.len(),
                dst_start,
                dst_end,
                result.len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(
                chunk_data.as_ptr().add(src_start),
                result.ptr.add(dst_start),
                row_bytes,
            );
        }
        return Ok(());
    }

    let outer_counts = &overlap_counts[..ndim - 1];
    let total_rows = checked_product_usize(outer_counts, "unit-stride slice row count")?;
    let mut outer_idx = vec![0usize; ndim - 1];

    for _ in 0..total_rows {
        let mut chunk_row = chunk_origin;
        let mut result_row = result_origin;
        for (d, outer) in outer_idx.iter().copied().enumerate() {
            let chunk_term = checked_mul_usize(outer, layout.chunk_strides[d], "slice chunk row")?;
            let result_term =
                checked_mul_usize(outer, layout.result_strides[d], "slice result row")?;
            chunk_row = checked_add_usize(chunk_row, chunk_term, "slice chunk row")?;
            result_row = checked_add_usize(result_row, result_term, "slice result row")?;
        }

        let src_start = checked_mul_usize(chunk_row, layout.elem_size, "slice src offset")?;
        let dst_start = checked_mul_usize(result_row, layout.elem_size, "slice dst offset")?;
        let src_end = checked_add_usize(src_start, row_bytes, "slice src end")?;
        let dst_end = checked_add_usize(dst_start, row_bytes, "slice dst end")?;
        if src_end > chunk_data.len() || dst_end > result.len {
            return Err(Error::InvalidData(format!(
                "unit-stride slice copy out of bounds: source range {}..{} of {} bytes, destination range {}..{} of {} bytes",
                src_start,
                src_end,
                chunk_data.len(),
                dst_start,
                dst_end,
                result.len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(
                chunk_data.as_ptr().add(src_start),
                result.ptr.add(dst_start),
                row_bytes,
            );
        }

        let mut carry = true;
        for d in (0..outer_idx.len()).rev() {
            if carry {
                outer_idx[d] += 1;
                if outer_idx[d] < outer_counts[d] {
                    carry = false;
                } else {
                    outer_idx[d] = 0;
                }
            }
        }
    }

    Ok(())
}

fn slice_chunk_from_span<'a>(
    entry: &chunk_index::ChunkEntry,
    run_start_addr: u64,
    slice: &'a [u8],
) -> Result<&'a [u8]> {
    let rel_start = checked_usize(entry.address - run_start_addr, "coalesced chunk offset")?;
    let size = checked_usize(entry.size, "encoded chunk size")?;
    let rel_end = checked_add_usize(rel_start, size, "coalesced chunk end")?;
    slice
        .get(rel_start..rel_end)
        .ok_or_else(|| Error::InvalidData("coalesced chunk span out of bounds".into()))
}

fn chunk_exceeds_storage_dims(offsets: &[u64], chunk_shape: &[u64], stored: &[u64]) -> bool {
    stored
        .iter()
        .enumerate()
        .any(|(axis, &extent)| offsets[axis].saturating_add(chunk_shape[axis]) > extent)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal recursive edge-chunk masker"
)]
fn mask_edge_subslab(
    data: &mut [u8],
    offsets: &[u64],
    chunk_shape: &[u64],
    strides: &[usize],
    stored: &[u64],
    fill: &[u8],
    elem_size: usize,
    axis: usize,
    base_elem: usize,
) {
    if (axis..stored.len()).all(|d| offsets[d].saturating_add(chunk_shape[d]) <= stored[d]) {
        return;
    }
    let dim_len = chunk_shape[axis];
    let stride = strides[axis];
    for idx in 0..dim_len {
        let elem_base = base_elem + (idx as usize) * stride;
        if offsets[axis].saturating_add(idx) >= stored[axis] {
            let start = elem_base * elem_size;
            let end = start + stride * elem_size;
            for slot in data[start..end].chunks_exact_mut(elem_size) {
                slot.copy_from_slice(fill);
            }
        } else if axis + 1 < stored.len() {
            mask_edge_subslab(
                data,
                offsets,
                chunk_shape,
                strides,
                stored,
                fill,
                elem_size,
                axis + 1,
                elem_base,
            );
        }
    }
}

type DimChunkIndices = SmallVec<[SmallVec<[(usize, usize); 8]>; 4]>;

fn collect_selected_chunk_indices(
    chunk_offsets: &[u64],
    chunk_shape: &[u64],
    shape: &[u64],
    resolved: &ResolvedSelection,
    ndim: usize,
) -> Result<DimChunkIndices> {
    let mut dim_indices: DimChunkIndices = SmallVec::with_capacity(ndim);
    for d in 0..ndim {
        let chunk_start = chunk_offsets[d];
        let chunk_end = chunk_start.saturating_add(chunk_shape[d]).min(shape[d]);
        let dim = &resolved.dims[d];
        let sel_start = dim.start;
        let sel_end = dim.end;
        let sel_step = dim.step;
        let mut indices: SmallVec<[(usize, usize); 8]> = SmallVec::new();

        let first_sel = if sel_start >= chunk_start {
            Some(sel_start)
        } else {
            let steps_to_skip = (chunk_start - sel_start).div_ceil(sel_step);
            steps_to_skip
                .checked_mul(sel_step)
                .and_then(|off| sel_start.checked_add(off))
        };

        if let Some(mut sel_idx) = first_sel {
            while sel_idx < sel_end && sel_idx < chunk_end {
                let chunk_local = checked_usize(sel_idx - chunk_start, "chunk-local index")?;
                let result_dim_idx =
                    checked_usize((sel_idx - dim.start) / sel_step, "result index")?;
                indices.push((chunk_local, result_dim_idx));
                let Some(next) = sel_idx.checked_add(sel_step) else {
                    break;
                };
                sel_idx = next;
            }
        }
        dim_indices.push(indices);
    }
    Ok(dim_indices)
}

/// Copy selected elements from a chunk into the result buffer.
///
/// `dim_indices[d]` is a list of `(chunk_local_idx, result_dim_idx)` pairs for dimension `d`.
#[inline(always)]
fn copy_selected_elements<C: AsRef<[(usize, usize)]>>(
    chunk_data: &[u8],
    result_buf: &mut [u8],
    dim_indices: &[C],
    chunk_strides: &[usize],
    result_strides: &[usize],
    elem_size: usize,
    ndim: usize,
) -> Result<()> {
    if dim_indices.len() != ndim || chunk_strides.len() != ndim || result_strides.len() != ndim {
        return Err(Error::InvalidData(format!(
            "selected-element copy layout rank does not match rank {ndim}"
        )));
    }

    // Check for empty selection
    if dim_indices.iter().any(|v| v.as_ref().is_empty()) {
        return Ok(());
    }

    // Recursive cartesian-product iteration, but unrolled iteratively.
    let counts: Vec<usize> = dim_indices.iter().map(|v| v.as_ref().len()).collect();
    let total = checked_product_usize(&counts, "selected-element copy count")?;
    let mut counters = vec![0usize; ndim];

    for _ in 0..total {
        let mut chunk_flat = 0;
        let mut result_flat = 0;
        for d in 0..ndim {
            let (cl, ri) = dim_indices[d].as_ref()[counters[d]];
            let chunk_term = checked_mul_usize(cl, chunk_strides[d], "selected chunk offset")?;
            let result_term = checked_mul_usize(ri, result_strides[d], "selected result offset")?;
            chunk_flat = checked_add_usize(chunk_flat, chunk_term, "selected chunk offset")?;
            result_flat = checked_add_usize(result_flat, result_term, "selected result offset")?;
        }

        let src_start = checked_mul_usize(chunk_flat, elem_size, "selected source byte offset")?;
        let dst_start =
            checked_mul_usize(result_flat, elem_size, "selected destination byte offset")?;
        let src_end = checked_add_usize(src_start, elem_size, "selected source byte end")?;
        let dst_end = checked_add_usize(dst_start, elem_size, "selected destination byte end")?;

        if src_end > chunk_data.len() || dst_end > result_buf.len() {
            return Err(Error::InvalidData(format!(
                "selected-element copy out of bounds: source range {}..{} of {} bytes, destination range {}..{} of {} bytes",
                src_start,
                src_end,
                chunk_data.len(),
                dst_start,
                dst_end,
                result_buf.len()
            )));
        }
        result_buf[dst_start..dst_end].copy_from_slice(&chunk_data[src_start..src_end]);

        // Increment counters (row-major)
        let mut carry = true;
        for d in (0..ndim).rev() {
            if carry {
                counters[d] += 1;
                if counters[d] < dim_indices[d].as_ref().len() {
                    carry = false;
                } else {
                    counters[d] = 0;
                }
            }
        }
    }

    Ok(())
}

/// Copy selected elements from a chunk into a raw output pointer.
///
/// This is the pointer-based variant of `copy_selected_elements`, suitable for
/// parallel use where multiple threads write to disjoint regions of the same buffer.
///
/// # Safety
///
/// The caller must guarantee that no two concurrent calls write to the same
/// byte range within `[result_ptr .. result_ptr + result_len)`.
#[cfg(feature = "rayon")]
#[expect(
    clippy::too_many_arguments,
    reason = "parallel raw-pointer element copy helper"
)]
#[inline(always)]
unsafe fn copy_selected_elements_ptr<C: AsRef<[(usize, usize)]>>(
    chunk_data: &[u8],
    result_ptr: *mut u8,
    result_len: usize,
    dim_indices: &[C],
    chunk_strides: &[usize],
    result_strides: &[usize],
    elem_size: usize,
    ndim: usize,
) -> Result<()> {
    if dim_indices.len() != ndim || chunk_strides.len() != ndim || result_strides.len() != ndim {
        return Err(Error::InvalidData(format!(
            "selected-element copy layout rank does not match rank {ndim}"
        )));
    }

    if dim_indices.iter().any(|v| v.as_ref().is_empty()) {
        return Ok(());
    }

    let counts: Vec<usize> = dim_indices.iter().map(|v| v.as_ref().len()).collect();
    let total = checked_product_usize(&counts, "selected-element copy count")?;
    let mut counters = vec![0usize; ndim];

    for _ in 0..total {
        let mut chunk_flat = 0;
        let mut result_flat = 0;
        for d in 0..ndim {
            let (cl, ri) = dim_indices[d].as_ref()[counters[d]];
            let chunk_term = checked_mul_usize(cl, chunk_strides[d], "selected chunk offset")?;
            let result_term = checked_mul_usize(ri, result_strides[d], "selected result offset")?;
            chunk_flat = checked_add_usize(chunk_flat, chunk_term, "selected chunk offset")?;
            result_flat = checked_add_usize(result_flat, result_term, "selected result offset")?;
        }

        let src_start = checked_mul_usize(chunk_flat, elem_size, "selected source byte offset")?;
        let dst_start =
            checked_mul_usize(result_flat, elem_size, "selected destination byte offset")?;
        let src_end = checked_add_usize(src_start, elem_size, "selected source byte end")?;
        let dst_end = checked_add_usize(dst_start, elem_size, "selected destination byte end")?;

        if src_end > chunk_data.len() || dst_end > result_len {
            return Err(Error::InvalidData(format!(
                "selected-element copy out of bounds: source range {}..{} of {} bytes, destination range {}..{} of {} bytes",
                src_start,
                src_end,
                chunk_data.len(),
                dst_start,
                dst_end,
                result_len
            )));
        }
        // SAFETY: both ranges were checked immediately above, and the source
        // slice and caller-owned output allocation are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(
                chunk_data.as_ptr().add(src_start),
                result_ptr.add(dst_start),
                elem_size,
            );
        }

        let mut carry = true;
        for d in (0..ndim).rev() {
            if carry {
                counters[d] += 1;
                if counters[d] < dim_indices[d].as_ref().len() {
                    carry = false;
                } else {
                    counters[d] = 0;
                }
            }
        }
    }

    Ok(())
}

/// Slice an ndarray according to a SliceInfo selection.
fn slice_array<T: H5Type + Clone>(
    array: &ArrayD<T>,
    selection: &SliceInfo,
    shape: &[u64],
) -> Result<ArrayD<T>> {
    // Build result shape
    let mut result_shape = Vec::new();

    for (i, sel) in selection.selections.iter().enumerate() {
        let dim_size = shape[i];
        match sel {
            SliceInfoElem::Index(idx) => {
                if *idx >= dim_size {
                    return Err(Error::SliceOutOfBounds {
                        dim: i,
                        index: *idx,
                        size: dim_size,
                    });
                }
                // Don't add to result_shape — this dimension is collapsed
            }
            SliceInfoElem::Slice { start, end, step } => {
                let dim_size = checked_usize(dim_size, "slice dimension size")?;
                let actual_end = if *end == u64::MAX {
                    dim_size
                } else {
                    checked_usize(*end, "slice end")?.min(dim_size)
                };
                let actual_start = checked_usize(*start, "slice start")?;
                let actual_step = checked_usize(*step, "slice step")?;
                if actual_step == 0 {
                    return Err(Error::InvalidData("slice step cannot be 0".into()));
                }
                if actual_start > dim_size {
                    return Err(Error::SliceOutOfBounds {
                        dim: i,
                        index: *start,
                        size: shape[i],
                    });
                }
                let n = actual_end
                    .checked_sub(actual_start)
                    .map_or(0, |span| span.div_ceil(actual_step));
                result_shape.push(n);
            }
        }
    }

    // Extract elements manually (ndarray's slicing API is complex with dynamic dims)
    let ndim = shape.len();
    let total = checked_product_usize(&result_shape, "slice result element count")?;
    let mut elements = Vec::with_capacity(total);

    // Generate all indices in the result
    let mut result_idx = vec![0usize; result_shape.len()];

    for _ in 0..total {
        // Map result index to source index
        let mut src_idx = Vec::with_capacity(ndim);
        let mut ri = 0;
        for sel in selection.selections.iter() {
            match sel {
                SliceInfoElem::Index(idx) => {
                    src_idx.push(checked_usize(*idx, "slice source index")?);
                }
                SliceInfoElem::Slice { start, step, .. } => {
                    let start = checked_usize(*start, "slice start")?;
                    let step = checked_usize(*step, "slice step")?;
                    let offset =
                        checked_mul_usize(result_idx[ri], step, "slice source index offset")?;
                    src_idx.push(checked_add_usize(start, offset, "slice source index")?);
                    ri += 1;
                }
            }
        }

        elements.push(array[IxDyn(&src_idx)].clone());

        // Increment result index
        if !result_shape.is_empty() {
            let mut carry = true;
            for d in (0..result_shape.len()).rev() {
                if carry {
                    result_idx[d] += 1;
                    if result_idx[d] < result_shape[d] {
                        carry = false;
                    } else {
                        result_idx[d] = 0;
                    }
                }
            }
        }
    }

    ArrayD::from_shape_vec(IxDyn(&result_shape), elements)
        .map_err(|e| Error::InvalidData(format!("slice shape error: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::BytesStorage;

    /// Buffers sized from a corrupt dataspace fail the read instead of aborting.
    #[test]
    fn impossible_selection_buffers_are_errors() {
        assert!(try_uninit_vec::<u64>(usize::MAX / 4).is_err());
        assert!(try_zeroed_bytes(usize::MAX / 2).is_err());
        assert_eq!(try_uninit_vec::<u64>(3).unwrap().len(), 3);
        assert_eq!(try_zeroed_bytes(5).unwrap(), vec![0u8; 5]);
    }
    fn test_context_with_storage(storage: DynStorage, offset_size: u8) -> Arc<FileContext> {
        FileContext::new_for_test(storage, offset_size)
    }

    fn test_context_with_offset_size(bytes: Vec<u8>, offset_size: u8) -> Arc<FileContext> {
        test_context_with_storage(Arc::new(BytesStorage::new(bytes)), offset_size)
    }

    fn test_context(bytes: Vec<u8>) -> Arc<FileContext> {
        test_context_with_offset_size(bytes, 8)
    }

    fn fixed_u16_dataset(layout: DataLayout, storage_bytes: Vec<u8>) -> Dataset {
        let context = test_context(storage_bytes);
        Dataset {
            context: context.clone(),
            name: "short".to_string(),
            data_address: 0,
            storage_dims: None,
            chunk_shape: match &layout {
                DataLayout::Chunked { dims, .. } => {
                    Some(dims.iter().map(|&d| u64::from(d)).collect())
                }
                _ => None,
            },
            dataspace: DataspaceMessage {
                rank: 1,
                dims: vec![3],
                max_dims: None,
                dataspace_type: DataspaceType::Simple,
            },
            datatype: Datatype::FixedPoint {
                size: 2,
                signed: false,
                byte_order: ByteOrder::LittleEndian,
            },
            bit_layout: None,
            layout,
            fill_value: Arc::new(OnceLock::from(None)),
            header_fill_time: FillTime::IfSet,
            filters: None,
            external_files: None,
            attributes: Arc::new(OnceLock::from(Arc::<[AttributeMessage]>::from(Vec::new()))),
            chunk_cache: context.chunk_cache.clone(),
            chunk_entry_cache: Arc::new(Mutex::new(LruCache::new(CHUNK_ENTRY_CACHE_SLOTS))),
            full_chunk_entries: Arc::new(OnceLock::new()),
            full_dataset_bytes: Arc::new(OnceLock::new()),
            external_slots: Arc::new(OnceLock::new()),
            raw_datatype: Arc::new(OnceLock::new()),
            shared_var_hash: Arc::new(OnceLock::new()),
            filter_registry: context.filter_registry.clone(),
            _header_lease: None,
        }
    }

    fn vlen_string_dataset(
        layout: DataLayout,
        storage_bytes: Vec<u8>,
        offset_size: u8,
        fill_value: Option<FillValueMessage>,
    ) -> Dataset {
        let context = test_context_with_offset_size(storage_bytes, offset_size);
        Dataset {
            context: context.clone(),
            name: "vlen".to_string(),
            data_address: 0,
            storage_dims: None,
            chunk_shape: match &layout {
                DataLayout::Chunked { dims, .. } => {
                    Some(dims.iter().map(|&d| u64::from(d)).collect())
                }
                _ => None,
            },
            dataspace: DataspaceMessage {
                rank: 1,
                dims: vec![2],
                max_dims: None,
                dataspace_type: DataspaceType::Simple,
            },
            datatype: Datatype::String {
                size: StringSize::Variable,
                encoding: crate::messages::datatype::StringEncoding::Ascii,
                padding: crate::messages::datatype::StringPadding::NullTerminate,
            },
            bit_layout: None,
            layout,
            header_fill_time: fill_value
                .as_ref()
                .map_or(FillTime::IfSet, |fv| fv.fill_time),
            fill_value: Arc::new(OnceLock::from(fill_value)),
            filters: None,
            external_files: None,
            attributes: Arc::new(OnceLock::from(Arc::<[AttributeMessage]>::from(Vec::new()))),
            chunk_cache: context.chunk_cache.clone(),
            chunk_entry_cache: Arc::new(Mutex::new(LruCache::new(CHUNK_ENTRY_CACHE_SLOTS))),
            full_chunk_entries: Arc::new(OnceLock::new()),
            full_dataset_bytes: Arc::new(OnceLock::new()),
            external_slots: Arc::new(OnceLock::new()),
            raw_datatype: Arc::new(OnceLock::new()),
            shared_var_hash: Arc::new(OnceLock::new()),
            filter_registry: context.filter_registry.clone(),
            _header_lease: None,
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RawElement(Vec<u8>);

    impl H5Type for RawElement {
        fn hdf5_type() -> Datatype {
            Datatype::Opaque {
                size: 0,
                tag: "raw".to_string(),
            }
        }

        fn from_bytes(bytes: &[u8], _dtype: &Datatype) -> Result<Self> {
            Ok(Self(bytes.to_vec()))
        }

        fn element_size(dtype: &Datatype) -> usize {
            crate::datatype_api::dtype_element_size(dtype).unwrap_or(0)
        }
    }

    #[test]
    fn slice_array_start_past_end_is_empty() {
        let array = ArrayD::from_shape_vec(IxDyn(&[10]), (0u8..10).collect()).unwrap();
        let sel = SliceInfo {
            selections: vec![SliceInfoElem::Slice {
                start: 5,
                end: 2,
                step: 1,
            }],
        };
        let out = slice_array(&array, &sel, &[10]).unwrap();
        assert_eq!(out.shape(), &[0]);
    }

    #[test]
    fn slice_info_all() {
        let s = SliceInfo::all(3);
        assert_eq!(s.selections.len(), 3);
    }

    #[test]
    fn raw_element_size_uses_file_vlen_reference_width() {
        let dtype = Datatype::VarLen {
            base: Box::new(Datatype::FixedPoint {
                size: 1,
                signed: false,
                byte_order: crate::error::ByteOrder::LittleEndian,
            }),
            kind: VarLenKind::Sequence,
            encoding: crate::messages::datatype::StringEncoding::Ascii,
            padding: crate::messages::datatype::StringPadding::NullTerminate,
        };

        assert_eq!(raw_element_size_for_datatype(&dtype, 12).unwrap(), 12);
        assert_eq!(
            raw_element_size_for_datatype(
                &Datatype::Array {
                    base: Box::new(dtype),
                    dims: vec![2, 3],
                },
                12,
            )
            .unwrap(),
            72
        );
    }

    #[test]
    fn chunked_vlen_slice_uses_file_reference_width() {
        for (offset_size, ref_size) in [(2u8, 10usize), (4u8, 12usize)] {
            let chunk_bytes: Vec<u8> = (0..(2 * ref_size)).map(|i| (i + 1) as u8).collect();
            let dataset = vlen_string_dataset(
                DataLayout::Chunked {
                    address: 0,
                    dims: vec![2],
                    element_size: 16,
                    chunk_indexing: Some(ChunkIndexing::Implicit),
                },
                chunk_bytes.clone(),
                offset_size,
                None,
            );

            let selection = SliceInfo {
                selections: vec![SliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                }],
            };
            let array = dataset.read_slice::<RawElement>(&selection).unwrap();
            let values: Vec<_> = array.iter().cloned().collect();

            assert_eq!(values[0].0, chunk_bytes[..ref_size]);
            assert_eq!(values[1].0, chunk_bytes[ref_size..2 * ref_size]);
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn parallel_chunked_vlen_slice_uses_file_reference_width() {
        for (offset_size, ref_size) in [(2u8, 10usize), (4u8, 12usize)] {
            let chunk_bytes: Vec<u8> = (0..(2 * ref_size)).map(|i| (i + 1) as u8).collect();
            let dataset = vlen_string_dataset(
                DataLayout::Chunked {
                    address: 0,
                    dims: vec![2],
                    element_size: 16,
                    chunk_indexing: Some(ChunkIndexing::Implicit),
                },
                chunk_bytes.clone(),
                offset_size,
                None,
            );

            let selection = SliceInfo {
                selections: vec![SliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                }],
            };
            let array = dataset
                .read_slice_parallel::<RawElement>(&selection)
                .unwrap();
            let values: Vec<_> = array.iter().cloned().collect();

            assert_eq!(values[0].0, chunk_bytes[..ref_size]);
            assert_eq!(values[1].0, chunk_bytes[ref_size..2 * ref_size]);
        }
    }

    #[test]
    fn undefined_chunked_vlen_slice_fill_uses_file_reference_width() {
        for (offset_size, ref_size, undefined_address) in
            [(2u8, 10usize, 0xFFFF), (4u8, 12usize, 0xFFFF_FFFF)]
        {
            let fill_bytes = vec![0xA5; ref_size];
            let dataset = vlen_string_dataset(
                DataLayout::Chunked {
                    address: undefined_address,
                    dims: vec![2],
                    element_size: 16,
                    chunk_indexing: Some(ChunkIndexing::Implicit),
                },
                Vec::new(),
                offset_size,
                Some(FillValueMessage {
                    defined: true,
                    fill_time: FillTime::IfSet,
                    value: Some(fill_bytes.clone()),
                }),
            );

            let selection = SliceInfo {
                selections: vec![SliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                }],
            };
            let array = dataset.read_slice::<RawElement>(&selection).unwrap();
            let values: Vec<_> = array.iter().cloned().collect();

            assert_eq!(values[0].0, fill_bytes);
            assert_eq!(values[1].0, fill_bytes);
        }
    }

    #[test]
    fn array_raw_element_size_rejects_overflow() {
        let dtype = Datatype::Array {
            base: Box::new(Datatype::FixedPoint {
                size: 8,
                signed: false,
                byte_order: crate::error::ByteOrder::LittleEndian,
            }),
            dims: vec![u64::MAX, 2],
        };

        let err = raw_element_size_for_datatype(&dtype, 12).unwrap_err();
        assert!(err.to_string().contains("array datatype"));
    }

    #[test]
    fn padded_views_hide_stale_edge_bytes_and_do_not_reuse_physical_extent_caches() {
        let mut dataset = fixed_u16_dataset(
            DataLayout::Chunked {
                address: 0,
                dims: vec![4],
                element_size: 2,
                chunk_indexing: Some(ChunkIndexing::SingleChunk {
                    filtered_size: 8,
                    filters: 0,
                }),
            },
            vec![1, 0, 2, 0, 3, 0, 99, 0],
        );
        dataset.dataspace.max_dims = Some(vec![u64::MAX]);
        dataset.fill_value = Arc::new(OnceLock::from(Some(FillValueMessage {
            defined: true,
            fill_time: FillTime::IfSet,
            value: Some(vec![9, 0]),
        })));
        assert_eq!(
            dataset.read_array::<u16>().unwrap().as_slice().unwrap(),
            [1, 2, 3]
        );
        let padded = dataset.clone().with_padded_shape(&[8]).unwrap();
        assert_eq!(
            padded.read_array::<u16>().unwrap().as_slice().unwrap(),
            [1, 2, 3, 9, 9, 9, 9, 9]
        );
        assert_eq!(
            dataset.read_array::<u16>().unwrap().as_slice().unwrap(),
            [1, 2, 3]
        );
        assert!(dataset.clone().with_padded_shape(&[2]).is_err());
        assert!(dataset.with_padded_shape(&[3, 4]).is_err());
    }

    #[test]
    fn dataset_num_elements_rejects_overflow() {
        let mut dataset = fixed_u16_dataset(DataLayout::Compact { data: vec![] }, Vec::new());
        dataset.dataspace.dims = vec![u64::MAX, 2];

        let err = dataset.num_elements().unwrap_err();
        assert!(err.to_string().contains("element count"));
    }

    #[test]
    fn compact_raw_data_requires_exact_logical_length() {
        let dataset = fixed_u16_dataset(
            DataLayout::Compact {
                data: vec![1, 0, 2, 0, 3],
            },
            Vec::new(),
        );

        let err = dataset.read_array::<u16>().unwrap_err();
        assert!(
            matches!(err, Error::Context { .. })
                && err
                    .to_string()
                    .contains("compact raw data has 5 bytes, expected 6 bytes"),
            "expected compact raw length error, got: {err}"
        );
    }

    #[test]
    fn contiguous_raw_data_requires_exact_logical_length() {
        let dataset = fixed_u16_dataset(
            DataLayout::Contiguous {
                address: 0,
                size: 5,
            },
            vec![1, 0, 2, 0, 3],
        );

        let err = dataset.read_raw_bytes().unwrap_err();
        assert!(
            matches!(err, Error::Context { .. })
                && err
                    .to_string()
                    .contains("contiguous raw data has 5 bytes, expected 6 bytes"),
            "expected contiguous raw length error, got: {err}"
        );
    }

    #[test]
    fn copy_chunk_1d() {
        let chunk_data = vec![1u8, 2, 3, 4]; // 4 elements of 1 byte each
        let mut flat = vec![0u8; 8];
        let chunk_offsets = vec![2u64]; // starts at index 2
        let chunk_shape = vec![4u64];
        let dataset_shape = vec![8u64];

        copy_chunk_to_flat(
            &chunk_data,
            &mut flat,
            &chunk_offsets,
            &chunk_shape,
            &dataset_shape,
            1,
        )
        .unwrap();
        assert_eq!(flat, vec![0, 0, 1, 2, 3, 4, 0, 0]);
    }

    #[test]
    fn copy_chunk_2d_rowwise() {
        let chunk_data = vec![1u8, 2, 3, 4, 5, 6];
        let mut flat = vec![0u8; 16];
        let chunk_offsets = vec![1u64, 1u64];
        let chunk_shape = vec![2u64, 3u64];
        let dataset_shape = vec![4u64, 4u64];

        copy_chunk_to_flat(
            &chunk_data,
            &mut flat,
            &chunk_offsets,
            &chunk_shape,
            &dataset_shape,
            1,
        )
        .unwrap();

        assert_eq!(flat, vec![0, 0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6, 0, 0, 0, 0,]);
    }

    #[test]
    fn copy_unit_stride_chunk_overlap_2d_partial() {
        let chunk_data: Vec<u8> = (1..=16).collect();
        let mut result = vec![0u8; 6];
        let chunk_offsets = vec![0u64, 0u64];
        let chunk_shape = vec![4u64, 4u64];
        let dataset_shape = vec![4u64, 4u64];
        let resolved = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 1,
                    end: 3,
                    step: 1,
                    count: 2,
                },
                ResolvedSelectionDim {
                    start: 1,
                    end: 4,
                    step: 1,
                    count: 3,
                },
            ],
            result_shape: vec![2, 3],
            result_elements: 6,
        };
        let chunk_strides = vec![4usize, 1usize];
        let result_strides = vec![3usize, 1usize];

        copy_unit_stride_chunk_overlap(
            &chunk_data,
            &mut result,
            UnitStrideCopyLayout {
                chunk_offsets: &chunk_offsets,
                chunk_shape: &chunk_shape,
                dataset_shape: &dataset_shape,
                resolved: &resolved,
                chunk_strides: &chunk_strides,
                result_strides: &result_strides,
                elem_size: 1,
            },
        )
        .unwrap();

        assert_eq!(result, vec![6, 7, 8, 10, 11, 12]);
    }

    fn chunk_entry(offsets: &[u64], address: u64) -> chunk_index::ChunkEntry {
        chunk_index::ChunkEntry {
            address,
            size: 0,
            filter_mask: 0,
            offsets: offsets.to_vec(),
        }
    }

    #[test]
    fn stale_chunk_clipping_preserves_strict_malformed_validation() {
        let mut entries = vec![chunk_entry(&[0, 0], 0x1000), chunk_entry(&[0, 2], 0x2000)];
        clip_stale_chunks(&mut entries, &[2, 2], &[2, 2]);
        assert_eq!(entries.len(), 1);
        assert!(
            validate_chunk_grid_coverage(&mut entries, &[2, 2], &[2, 2], &[0, 0], &[0, 0]).unwrap()
        );
        for offsets in [&[0, 3][..], &[0][..]] {
            let mut bad = vec![chunk_entry(offsets, 0x3000)];
            clip_stale_chunks(&mut bad, &[2, 2], &[2, 2]);
            assert_eq!(bad.len(), 1);
            assert!(
                validate_chunk_grid_coverage(&mut bad, &[2, 2], &[2, 2], &[0, 0], &[0, 0]).is_err()
            );
        }
    }

    #[test]
    fn chunk_grid_coverage_detects_missing_chunk() {
        let mut entries = vec![
            chunk_entry(&[0, 0], 0x1000),
            chunk_entry(&[0, 2], 0x2000),
            chunk_entry(&[2, 0], 0x3000),
        ];

        let complete =
            validate_chunk_grid_coverage(&mut entries, &[4, 4], &[2, 2], &[0, 0], &[1, 1]).unwrap();

        assert!(!complete);
    }

    #[test]
    fn chunk_grid_coverage_rejects_duplicate_offsets() {
        let mut entries = vec![
            chunk_entry(&[0, 0], 0x1000),
            chunk_entry(&[0, 0], 0x2000),
            chunk_entry(&[0, 2], 0x3000),
            chunk_entry(&[2, 0], 0x4000),
        ];

        let err = validate_chunk_grid_coverage(&mut entries, &[4, 4], &[2, 2], &[0, 0], &[1, 1])
            .unwrap_err();

        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn decoded_chunk_len_requires_exact_size() {
        let entry = chunk_entry(&[0, 0], 0x1000);

        validate_decoded_chunk_len(&entry, &[2, 3], 4, 24).unwrap();
        let err = validate_decoded_chunk_len(&entry, &[2, 3], 4, 23).unwrap_err();

        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn copy_chunk_errors_on_short_row() {
        let chunk_data = vec![1u8, 2, 3, 4, 5];
        let mut flat = vec![0u8; 16];
        let chunk_offsets = vec![1u64, 1u64];
        let chunk_shape = vec![2u64, 3u64];
        let dataset_shape = vec![4u64, 4u64];

        let err = copy_chunk_to_flat(
            &chunk_data,
            &mut flat,
            &chunk_offsets,
            &chunk_shape,
            &dataset_shape,
            1,
        )
        .unwrap_err();

        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn copy_unit_stride_chunk_overlap_errors_on_short_row() {
        let chunk_data: Vec<u8> = (1..=7).collect();
        let mut result = vec![0u8; 6];
        let chunk_offsets = vec![0u64, 0u64];
        let chunk_shape = vec![4u64, 4u64];
        let dataset_shape = vec![4u64, 4u64];
        let resolved = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 1,
                    end: 3,
                    step: 1,
                    count: 2,
                },
                ResolvedSelectionDim {
                    start: 1,
                    end: 4,
                    step: 1,
                    count: 3,
                },
            ],
            result_shape: vec![2, 3],
            result_elements: 6,
        };
        let chunk_strides = vec![4usize, 1usize];
        let result_strides = vec![3usize, 1usize];

        let err = copy_unit_stride_chunk_overlap(
            &chunk_data,
            &mut result,
            UnitStrideCopyLayout {
                chunk_offsets: &chunk_offsets,
                chunk_shape: &chunk_shape,
                dataset_shape: &dataset_shape,
                resolved: &resolved,
                chunk_strides: &chunk_strides,
                result_strides: &result_strides,
                elem_size: 1,
            },
        )
        .unwrap_err();

        assert!(matches!(err, Error::InvalidData(_)));
    }

    // ------------------------------------------------------------------
    // validate_chunk_grid_coverage: the gate for the uninitialized-output
    // fast path. It must return Ok(true) only for an exact, gap-free,
    // duplicate-free tiling; otherwise the caller falls back to a
    // zero-initialized buffer, so returning false (not true) on a missing
    // chunk is what keeps the assume_init path sound.
    // ------------------------------------------------------------------

    #[test]
    fn grid_coverage_true_for_exact_tiling() {
        // 4x6 dataset, 2x3 chunks -> a full 2x2 chunk grid.
        let shape = [4u64, 6];
        let chunk_shape = [2u64, 3];
        let mut entries = vec![
            chunk_entry(&[0, 0], 0x100),
            chunk_entry(&[0, 3], 0x200),
            chunk_entry(&[2, 0], 0x300),
            chunk_entry(&[2, 3], 0x400),
        ];
        let covered =
            validate_chunk_grid_coverage(&mut entries, &shape, &chunk_shape, &[0, 0], &[1, 1])
                .unwrap();
        assert!(covered);
    }

    #[test]
    fn grid_coverage_false_when_a_chunk_is_missing() {
        // Drop the last chunk: coverage is incomplete, so the fast path must
        // be declined (Ok(false)), never Ok(true).
        let shape = [4u64, 6];
        let chunk_shape = [2u64, 3];
        let mut entries = vec![
            chunk_entry(&[0, 0], 0x100),
            chunk_entry(&[0, 3], 0x200),
            chunk_entry(&[2, 0], 0x300),
        ];
        let covered =
            validate_chunk_grid_coverage(&mut entries, &shape, &chunk_shape, &[0, 0], &[1, 1])
                .unwrap();
        assert!(!covered);
    }

    #[test]
    fn grid_coverage_rejects_duplicate_chunks() {
        let shape = [4u64, 6];
        let chunk_shape = [2u64, 3];
        let mut entries = vec![
            chunk_entry(&[0, 0], 0x100),
            chunk_entry(&[0, 0], 0x999),
            chunk_entry(&[0, 3], 0x200),
            chunk_entry(&[2, 0], 0x300),
            chunk_entry(&[2, 3], 0x400),
        ];
        let err =
            validate_chunk_grid_coverage(&mut entries, &shape, &chunk_shape, &[0, 0], &[1, 1])
                .unwrap_err();
        assert!(matches!(err, Error::InvalidData(msg) if msg.contains("duplicate chunk")));
    }

    #[test]
    fn grid_coverage_rejects_out_of_grid_offsets() {
        // An offset not aligned to the chunk grid must be rejected outright.
        let shape = [4u64, 6];
        let chunk_shape = [2u64, 3];
        let mut entries = vec![
            chunk_entry(&[0, 0], 0x100),
            chunk_entry(&[1, 3], 0x200), // row offset 1 is not a multiple of 2
            chunk_entry(&[2, 0], 0x300),
            chunk_entry(&[2, 3], 0x400),
        ];
        let err =
            validate_chunk_grid_coverage(&mut entries, &shape, &chunk_shape, &[0, 0], &[1, 1])
                .unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn coalesce_chunk_reads_merges_adjacent_and_respects_span_limit() {
        let mut e0 = chunk_entry(&[0, 0], 0x400);
        e0.size = 100;
        let mut e1 = chunk_entry(&[0, 3], 0x100);
        e1.size = 100;
        let mut e2 = chunk_entry(&[2, 0], 0x180); // gap of 28 bytes after e1
        e2.size = 100;
        let mut e3 = chunk_entry(&[2, 3], 0x10000); // beyond gap limit
        e3.size = 64;

        let entries = [e0, e1, e2, e3];
        let spans = coalesce_chunk_reads(&entries, 64, 512);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].start, 0x100);
        assert_eq!(spans[0].end, 0x180 + 100);
        assert_eq!(spans[0].entries, vec![1, 2]);
        assert_eq!(spans[1].entries, vec![0]);
        assert_eq!(spans[2].entries, vec![3]);

        // Tighter span cap splits e1 and e2 back apart.
        let split = coalesce_chunk_reads(&entries, 64, 150);
        assert_eq!(split.len(), 4);
    }

    #[test]
    fn coalesced_chunk_visit_reduces_storage_reads_and_exposes_chunk_shape() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingBytesStorage {
            inner: BytesStorage,
            reads: AtomicUsize,
        }

        impl crate::storage::Storage for CountingBytesStorage {
            fn len(&self) -> u64 {
                self.inner.len()
            }

            fn read_range(&self, offset: u64, len: usize) -> Result<crate::storage::StorageBuffer> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.inner.read_range(offset, len)
            }
        }

        // 4 contiguous 4-byte u16[2] chunks starting at offset 0.
        let raw: Vec<u8> = (0u16..8).flat_map(|v| v.to_le_bytes()).collect();
        let storage = Arc::new(CountingBytesStorage {
            inner: BytesStorage::new(raw),
            reads: AtomicUsize::new(0),
        });
        let mut dataset = fixed_u16_dataset(
            DataLayout::Chunked {
                address: 0,
                dims: vec![2],
                element_size: 2,
                chunk_indexing: Some(ChunkIndexing::Implicit),
            },
            Vec::new(),
        );
        dataset.context = test_context_with_storage(storage.clone(), 8);
        assert_eq!(dataset.chunk_shape(), Some(&[2u64][..]));

        let mut entries = Vec::new();
        for i in 0u64..4 {
            entries.push(chunk_index::ChunkEntry {
                address: i * 4,
                size: 4,
                filter_mask: 0,
                offsets: vec![i * 2],
            });
        }
        let mut out = vec![0u8; 16];
        dataset
            .visit_chunks(&entries, 0, &[2], 2, &mut |entry, data| {
                let start = (entry.offsets[0] as usize) * 2;
                out[start..start + 4].copy_from_slice(data);
                Ok(())
            })
            .unwrap();
        assert_eq!(storage.reads.load(Ordering::Relaxed), 1);
        assert_eq!(
            out,
            (0u16..8).flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn strided_chunk_overlap_handles_extreme_steps_without_overflow() {
        let max_step = ResolvedSelection {
            dims: vec![ResolvedSelectionDim {
                start: 0,
                end: 4,
                step: u64::MAX,
                count: 1,
            }],
            result_shape: vec![1],
            result_elements: 1,
        };
        let first_chunk = collect_selected_chunk_indices(&[0], &[2], &[4], &max_step, 1).unwrap();
        assert_eq!(first_chunk[0].as_slice(), &[(0, 0)]);
        let second_chunk = collect_selected_chunk_indices(&[2], &[2], &[4], &max_step, 1).unwrap();
        assert!(second_chunk[0].is_empty());

        let near_max_step = ResolvedSelection {
            dims: vec![ResolvedSelectionDim {
                start: 1,
                end: 4,
                step: u64::MAX - 1,
                count: 1,
            }],
            result_shape: vec![1],
            result_elements: 1,
        };
        let skipped = collect_selected_chunk_indices(&[2], &[2], &[4], &near_max_step, 1).unwrap();
        assert!(skipped[0].is_empty());

        let unit = ResolvedSelection {
            dims: vec![ResolvedSelectionDim {
                start: u64::MAX - 2,
                end: u64::MAX,
                step: 1,
                count: 2,
            }],
            result_shape: vec![2],
            result_elements: 2,
        };
        let (counts, local_start, result_start) =
            unit_stride_chunk_overlap_plan(&[u64::MAX - 1], &[4], &[u64::MAX], &unit).unwrap();
        assert_eq!(counts, vec![1]);
        assert_eq!(local_start, vec![0]);
        assert_eq!(result_start, vec![1]);
    }

    #[test]
    fn read_strings_enforces_limits_before_reading_and_decode_chunk_reserves_budget() {
        let mut ctx = test_context_with_storage(Arc::new(BytesStorage::new(vec![0u8; 64])), 8);
        let ctx_mut = Arc::get_mut(&mut ctx).unwrap();
        ctx_mut.security_limits = crate::SecurityLimits::untrusted()
            .with_max_string_bytes(8)
            .with_max_vlen_elements(2)
            .with_max_total_alloc_bytes(16);

        let too_wide = Dataset::new_for_test(
            Arc::clone(&ctx),
            "wide",
            Datatype::String {
                size: StringSize::Fixed(16),
                padding: crate::messages::datatype::StringPadding::NullTerminate,
                encoding: crate::messages::datatype::StringEncoding::Utf8,
            },
            vec![1],
            DataLayout::Contiguous {
                address: 0,
                size: 16,
            },
        );
        assert!(matches!(
            too_wide.read_strings(),
            Err(Error::ResourceLimit(_))
        ));

        let too_many = Dataset::new_for_test(
            Arc::clone(&ctx),
            "many",
            Datatype::String {
                size: StringSize::Variable,
                padding: crate::messages::datatype::StringPadding::NullTerminate,
                encoding: crate::messages::datatype::StringEncoding::Utf8,
            },
            vec![4],
            DataLayout::Contiguous {
                address: 0,
                size: 64,
            },
        );
        assert!(matches!(
            too_many.read_strings(),
            Err(Error::ResourceLimit(_))
        ));

        let chunked = Dataset::new_for_test(
            ctx,
            "raw_chunk",
            Datatype::FixedPoint {
                size: 4,
                signed: true,
                byte_order: ByteOrder::LittleEndian,
            },
            vec![8],
            DataLayout::Compact { data: Vec::new() },
        );
        assert!(matches!(
            chunked.decode_and_cache_raw_chunk(&[0u8; 32], &[0], 0, &[8], 4),
            Err(Error::ResourceLimit(_))
        ));
    }

    #[test]
    fn cached_chunk_alloc_budget_charges_once_per_miss_and_zero_on_hits() {
        let mut backing = vec![0u8; 48];
        for (idx, chunk) in backing.chunks_exact_mut(16).enumerate() {
            chunk.fill((idx + 1) as u8);
        }
        let mut ctx = test_context_with_storage(Arc::new(BytesStorage::new(backing)), 8);
        let ctx_mut = Arc::get_mut(&mut ctx).unwrap();
        ctx_mut.security_limits = crate::SecurityLimits::untrusted().with_max_total_alloc_bytes(32);

        let ds = Dataset::new_for_test(
            ctx,
            "cached_budget",
            Datatype::FixedPoint {
                size: 4,
                signed: true,
                byte_order: ByteOrder::LittleEndian,
            },
            vec![12],
            DataLayout::Compact { data: Vec::new() },
        );
        let c0 = chunk_index::ChunkEntry {
            address: 0,
            size: 16,
            filter_mask: 0,
            offsets: vec![0],
        };
        let c1 = chunk_index::ChunkEntry {
            address: 16,
            size: 16,
            filter_mask: 0,
            offsets: vec![4],
        };
        let c2 = chunk_index::ChunkEntry {
            address: 32,
            size: 16,
            filter_mask: 0,
            offsets: vec![8],
        };

        // First miss on c0 charges 16 bytes; repeated reads hit cache and charge 0.
        for _ in 0..4 {
            let data = ds
                .load_chunk_data_with_bytes(&c0, 0, &[4], 4, None)
                .unwrap();
            assert_eq!(data.len(), 16);
        }
        // visit_chunks on cached dataset must not pre-charge before consulting cache.
        let mut seen = 0usize;
        ds.visit_chunks(
            std::slice::from_ref(&c0),
            0,
            &[4],
            4,
            &mut |_entry, bytes| {
                seen += bytes.len();
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(seen, 16);

        // Second distinct chunk brings cumulative allocation to exactly 32 == limit.
        ds.visit_chunks(
            std::slice::from_ref(&c1),
            0,
            &[4],
            4,
            &mut |_entry, bytes| {
                assert_eq!(bytes[0], 2);
                Ok(())
            },
        )
        .unwrap();
        // Re-reading both cached chunks continues to succeed (0 extra bytes charged).
        assert_eq!(
            ds.load_chunk_data_with_bytes(&c0, 0, &[4], 4, None)
                .unwrap()[0],
            1
        );
        assert_eq!(
            ds.load_chunk_data_with_bytes(&c1, 0, &[4], 4, None)
                .unwrap()[0],
            2
        );
        // Third distinct chunk exceeds the 32-byte budget.
        assert!(matches!(
            ds.load_chunk_data_with_bytes(&c2, 0, &[4], 4, None),
            Err(Error::ResourceLimit(_))
        ));
    }
}
