//! Zero-copy hyperslab slice planning, offset-sorted coalesced span execution,
//! contiguous trailing-dimension direct scatter, and fused element-wise decode.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::chunk_index::ChunkEntry;
#[cfg(feature = "rayon")]
use crate::dataset::visit_chunks_parallel_pub;
use crate::dataset::{
    check_chunk_budget, checked_add_usize, checked_mul_usize, checked_product_usize, checked_usize,
    coalesce_chunk_reads, dataset_shape, normalize_selection, selection_covers_full_dataset,
    unit_stride_chunk_overlap_plan, visit_chunks_pub, CoalescedSpan, Dataset,
    PreparedChunkSliceRead, ResolvedSelection, SliceInfo,
};
use crate::datatype_api::H5Type;
use crate::error::{Error, Result};
use crate::io::Cursor;
use crate::messages::layout::ChunkIndexing;
use crate::storage::StorageBuffer;

pub use crate::dataset::{DEFAULT_COALESCE_MAX_GAP_BYTES, DEFAULT_COALESCE_MAX_SPAN_BYTES};

/// Compute `(max_gap_bytes, max_span_bytes)` for decoupled prefetch pipelines,
/// honoring tight caller-supplied `max_prefetch_bytes` caps while preserving
/// multi-MiB sequential coalescing under default budgets.
#[inline]
pub fn decoupled_coalesce_bounds(max_prefetch_bytes: usize) -> (u64, u64) {
    let max_span = DEFAULT_COALESCE_MAX_SPAN_BYTES
        .min(u64::try_from(max_prefetch_bytes).unwrap_or(u64::MAX).max(1));
    let max_gap = DEFAULT_COALESCE_MAX_GAP_BYTES.min(max_span / 4);
    (max_gap, max_span)
}

#[cfg(feature = "rayon")]
const FILL_PAR_MIN_ELEMS: usize = 65_536;
#[cfg(feature = "rayon")]
const FILL_PAR_CHUNK_ELEMS: usize = 16_384;

/// Raw writable buffer pointer passed across disjoint parallel span tasks.
#[derive(Clone, Copy)]
struct SendMutPtr {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `SendMutPtr` exposes no safe dereference. Callers guarantee the buffer
// outlives every task and concurrent tasks write strictly disjoint byte ranges.
unsafe impl Send for SendMutPtr {}
// SAFETY: same disjoint-write and lifetime contract as `Send` above.
unsafe impl Sync for SendMutPtr {}

/// Destination sink written directly from each decoded chunk buffer.
trait ChunkEmitter {
    fn src_elem_size(&self) -> usize;
    fn dst_elem_size(&self) -> usize;

    /// # Safety
    /// `src` must have at least `count * src_elem_size()` readable bytes and `dst`
    /// must point to at least `count * dst_elem_size()` writable bytes, disjoint
    /// from `src`.
    unsafe fn emit_run(&mut self, src: &[u8], dst: *mut u8, count: usize);
}

struct RawBytesEmitter {
    elem_size: usize,
}

impl ChunkEmitter for RawBytesEmitter {
    #[inline(always)]
    fn src_elem_size(&self) -> usize {
        self.elem_size
    }

    #[inline(always)]
    fn dst_elem_size(&self) -> usize {
        self.elem_size
    }

    #[inline(always)]
    unsafe fn emit_run(&mut self, src: &[u8], dst: *mut u8, count: usize) {
        let bytes = count * self.elem_size;
        // SAFETY: caller verified `src.len() >= bytes` and `dst` has `bytes` writable disjoint bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, bytes);
        }
    }
}

struct DecodedEmitter<Out, F> {
    src_elem_size: usize,
    decode_run: F,
    _marker: std::marker::PhantomData<Out>,
}

impl<Out: Copy, F: Fn(&[u8], &mut [MaybeUninit<Out>])> ChunkEmitter for DecodedEmitter<Out, F> {
    #[inline(always)]
    fn src_elem_size(&self) -> usize {
        self.src_elem_size
    }

    #[inline(always)]
    fn dst_elem_size(&self) -> usize {
        std::mem::size_of::<Out>()
    }

    #[inline(always)]
    unsafe fn emit_run(&mut self, src: &[u8], dst: *mut u8, count: usize) {
        // SAFETY: caller guarantees `dst` holds `count` aligned writable slots of `Out`
        // disjoint from `src`; `MaybeUninit<Out>` has the exact layout of `Out`.
        let out_slice =
            unsafe { std::slice::from_raw_parts_mut(dst.cast::<MaybeUninit<Out>>(), count) };
        (self.decode_run)(src, out_slice);
    }
}

/// Raw compressed or cache-resident segment fetched ahead of parallel decode.
pub(crate) enum PrefetchedSegment {
    Contiguous {
        start_addr: u64,
        buf: StorageBuffer,
        entry_indices: Vec<usize>,
    },
    Individual {
        entry_idx: usize,
        buf: StorageBuffer,
    },
    Cached {
        entry_idx: usize,
        data: Arc<Vec<u8>>,
    },
}

/// Raw chunk span payload fetched on an I/O producer thread for parallel
/// decompression and direct scatter on consumer workers.
pub struct PrefetchedSpan {
    pub(crate) segments: Vec<PrefetchedSegment>,
    pub(crate) total_bytes: usize,
    pub(crate) release_on_drop: Option<(u64, u64)>,
}

impl PrefetchedSpan {
    /// Total raw compressed (or cached) bytes held by this prefetched span.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

/// Precomputed offset-sorted, coalesced chunk read plan for one hyperslab selection.
///
/// Enables flat cross-file work-stealing and single-allocation direct scatter into
/// caller-owned buffers without intermediate per-file arrays.
pub struct ChunkSlicePlan {
    dataset_addr: u64,
    chunk_shape: Vec<u64>,
    dataset_shape: Vec<u64>,
    overlapping: Vec<ChunkEntry>,
    spans: Vec<CoalescedSpan>,
    resolved: ResolvedSelection,
    result_strides: Vec<usize>,
    chunk_strides: Vec<usize>,
    elem_size: usize,
    expected_chunk_len: usize,
    filter_output_limit: usize,
    use_unit_stride_fast_path: bool,
    fully_covered_unit_stride: bool,
    fill_bytes: Option<Vec<u8>>,
    scratch_reserved: AtomicBool,
}

impl ChunkSlicePlan {
    /// True when every selected element is guaranteed written by a present chunk
    /// along a unit-stride selection, allowing callers to skip pre-filling gaps.
    #[inline]
    pub fn is_fully_covered(&self) -> bool {
        self.fully_covered_unit_stride
    }

    /// Number of offset-sorted coalesced physical read spans.
    #[inline]
    pub fn span_count(&self) -> usize {
        self.spans.len()
    }

    /// Byte range `(start, end)` of coalesced span `span_idx`.
    #[inline]
    pub fn span_bounds(&self, span_idx: usize) -> Option<(u64, u64)> {
        self.spans.get(span_idx).map(|s| (s.start, s.end))
    }

    /// Number of logical elements produced by the planned selection.
    #[inline]
    pub fn result_elements(&self) -> usize {
        self.resolved.result_elements
    }

    /// Output shape of the planned selection.
    #[inline]
    pub fn result_shape(&self) -> &[usize] {
        &self.resolved.result_shape
    }

    /// Raw element byte width on disk.
    #[inline]
    pub fn elem_size(&self) -> usize {
        self.elem_size
    }

    /// Raw HDF5 fill-value bytes, if the dataset declares one.
    #[inline]
    pub fn fill_bytes(&self) -> Option<&[u8]> {
        self.fill_bytes.as_deref()
    }

    /// Issue advisory prefetch hints for every coalesced span.
    pub fn prefetch_all(&self, dataset: &Dataset) {
        for span in &self.spans {
            dataset.prefetch_storage_range(span.start, span.end);
        }
    }

    /// Decode this dataset's fill value bytes into `T` (or zero bytes when absent).
    pub fn decode_fill_value<T: H5Type + Copy>(&self) -> T {
        let width = std::mem::size_of::<T>();
        if let Some(fill) = self.fill_bytes.as_deref().filter(|f| f.len() == width) {
            let mut proto = MaybeUninit::<T>::uninit();
            // SAFETY: `fill.len() == size_of::<T>()` and `T` is native-copy-compatible
            // (enforced when building `ChunkSlicePlan`).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    fill.as_ptr(),
                    proto.as_mut_ptr().cast::<u8>(),
                    width,
                );
                return proto.assume_init();
            }
        }
        // SAFETY: zero bit pattern is valid for all native-copy numeric `H5Type`s.
        unsafe { MaybeUninit::<T>::zeroed().assume_init() }
    }

    /// Fill an uninitialized typed slice with this dataset's exact fill value (or zero bytes).
    pub fn fill_uninit_slice<T: H5Type + Copy + Send + Sync>(
        &self,
        dst: &mut [MaybeUninit<T>],
        parallel: bool,
    ) -> Result<()> {
        let width = std::mem::size_of::<T>();
        if dst.is_empty() || width == 0 {
            return Ok(());
        }
        let byte_len = checked_mul_usize(dst.len(), width, "fill uninit slice byte length")?;
        // SAFETY: `MaybeUninit<T>` has identical byte size to `[MaybeUninit<u8>; size_of::<T>()]`,
        // and `dst` is exclusively borrowed for this call.
        let dst_bytes = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), byte_len)
        };
        if let Some(fill) = self
            .fill_bytes
            .as_deref()
            .filter(|f| !f.is_empty() && f.len() == width)
        {
            // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` have identical size and alignment.
            let pattern = unsafe {
                std::slice::from_raw_parts(fill.as_ptr().cast::<MaybeUninit<u8>>(), fill.len())
            };
            fill_uninit_bytes_with_uninit_pattern(dst_bytes, pattern, parallel);
            return Ok(());
        }
        fill_uninit_bytes_zero(dst_bytes, parallel);
        Ok(())
    }

    /// Fill an initialized typed slice with this dataset's exact fill value (or zero bytes).
    pub fn fill_slice<T: H5Type>(&self, dst: &mut [T], parallel: bool) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let width = std::mem::size_of::<T>();
        let byte_len = checked_mul_usize(dst.len(), width, "fill slice byte length")?;
        // SAFETY: `ChunkSlicePlan` is only constructed for native-copy-compatible `T`
        // whose representation is plain bytes with no drop invariants.
        let dst_bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), byte_len) };
        if let Some(fill) = self
            .fill_bytes
            .as_deref()
            .filter(|f| !f.is_empty() && byte_len % f.len() == 0)
        {
            fill_bytes_with_pattern(dst_bytes, fill, parallel);
            return Ok(());
        }
        fill_bytes_with_pattern(dst_bytes, &[0u8], parallel);
        Ok(())
    }

    fn validate_target_strides<'a>(
        &'a self,
        dst_strides: Option<&'a [usize]>,
    ) -> Result<&'a [usize]> {
        let target_strides = dst_strides.unwrap_or(&self.result_strides);
        if target_strides.len() != self.dataset_shape.len() {
            return Err(Error::InvalidData(format!(
                "destination strides length {} does not match dataset rank {}",
                target_strides.len(),
                self.dataset_shape.len()
            )));
        }
        Ok(target_strides)
    }

    fn reserve_uncached_scratch_once(&self, dataset: &Dataset) -> Result<()> {
        if dataset.chunk_cache_capacity_bytes() == 0
            && !self.scratch_reserved.swap(true, Ordering::AcqRel)
        {
            dataset
                .reserve_alloc(self.expected_chunk_len)
                .inspect_err(|_| {
                    self.scratch_reserved.store(false, Ordering::Release);
                })?;
        }
        Ok(())
    }

    /// Decode and scatter all chunks belonging to `span_idx` directly into
    /// `[dst_ptr, dst_ptr + dst_byte_len)`.
    ///
    /// When `dst_strides` is `None`, the plan's own contiguous row-major strides
    /// are used. When `remap` is `Some((axis, map))`, local output index `i`
    /// along `axis` is redirected to `map[i]` in the destination buffer.
    ///
    /// # Safety
    /// The caller must guarantee that `[dst_ptr, dst_ptr + dst_byte_len)` stays
    /// alive and writable for the entire call, and that concurrent span executions
    /// write to strictly disjoint byte ranges.
    pub unsafe fn execute_span_into_raw(
        &self,
        dataset: &Dataset,
        span_idx: usize,
        dst_ptr: *mut u8,
        dst_byte_len: usize,
        dst_strides: Option<&[usize]>,
        remap: Option<(usize, &[usize])>,
    ) -> Result<()> {
        let span = self
            .spans
            .get(span_idx)
            .ok_or_else(|| Error::InvalidData(format!("span index {span_idx} out of range")))?;
        let target_strides = self.validate_target_strides(dst_strides)?;
        if !span.entries.is_empty() {
            self.reserve_uncached_scratch_once(dataset)?;
        }
        let dst = SendMutPtr {
            ptr: dst_ptr,
            len: dst_byte_len,
        };
        let mut emitter = RawBytesEmitter {
            elem_size: self.elem_size,
        };
        let res = dataset.visit_coalesced_span(
            &self.overlapping,
            span,
            self.dataset_addr,
            &self.chunk_shape,
            self.elem_size,
            self.expected_chunk_len,
            self.filter_output_limit,
            &mut |entry, chunk_data| {
                // SAFETY: caller upholds buffer lifetime and disjoint-write invariants;
                // `scatter_chunk` validates all source and destination byte bounds.
                unsafe {
                    scatter_chunk(
                        chunk_data,
                        dst,
                        entry,
                        &self.chunk_shape,
                        &self.dataset_shape,
                        &self.resolved,
                        &self.chunk_strides,
                        target_strides,
                        self.use_unit_stride_fast_path,
                        remap,
                        &mut emitter,
                    )
                }
            },
        );
        if dataset.should_release_ranges() {
            dataset.release_storage_range(span.start, span.end);
        }
        res
    }

    /// Fetch raw compressed bytes for `span_idx` without running decompression,
    /// enabling bounded producer-consumer prefetch decoupling.
    pub fn fetch_span(&self, dataset: &Dataset, span_idx: usize) -> Result<PrefetchedSpan> {
        let span = self
            .spans
            .get(span_idx)
            .ok_or_else(|| Error::InvalidData(format!("span index {span_idx} out of range")))?;
        dataset.fetch_coalesced_span(
            &self.overlapping,
            span,
            self.dataset_addr,
            self.expected_chunk_len,
        )
    }

    /// Decode and scatter a previously fetched [`PrefetchedSpan`] directly into
    /// `[dst_ptr, dst_ptr + dst_byte_len)`.
    ///
    /// Releases raw buffers before invoking `release_range` under
    /// [`crate::CacheAdvice::StreamEvict`].
    ///
    /// # Safety
    /// Same lifetime and disjoint-write contract as [`Self::execute_span_into_raw`].
    pub unsafe fn decode_prefetched_span_into_raw(
        &self,
        dataset: &Dataset,
        prefetched: PrefetchedSpan,
        dst_ptr: *mut u8,
        dst_byte_len: usize,
        dst_strides: Option<&[usize]>,
        remap: Option<(usize, &[usize])>,
    ) -> Result<()> {
        let target_strides = self.validate_target_strides(dst_strides)?;
        if !prefetched.segments.is_empty() {
            self.reserve_uncached_scratch_once(dataset)?;
        }
        let dst = SendMutPtr {
            ptr: dst_ptr,
            len: dst_byte_len,
        };
        let mut emitter = RawBytesEmitter {
            elem_size: self.elem_size,
        };
        dataset.decode_prefetched_span(
            &self.overlapping,
            prefetched,
            self.dataset_addr,
            &self.chunk_shape,
            self.elem_size,
            self.expected_chunk_len,
            self.filter_output_limit,
            &mut |entry, chunk_data| {
                // SAFETY: caller upholds buffer lifetime and disjoint-write invariants;
                // `scatter_chunk` validates all source and destination byte bounds.
                unsafe {
                    scatter_chunk(
                        chunk_data,
                        dst,
                        entry,
                        &self.chunk_shape,
                        &self.dataset_shape,
                        &self.resolved,
                        &self.chunk_strides,
                        target_strides,
                        self.use_unit_stride_fast_path,
                        remap,
                        &mut emitter,
                    )
                }
            },
        )
    }

    /// Execute all offset-sorted coalesced spans through the bounded I/O-CPU
    /// decoupled prefetch pipeline into `[dst_ptr, dst_ptr + dst_byte_len)`.
    ///
    /// # Safety
    /// Same lifetime and disjoint-write contract as [`Self::execute_span_into_raw`].
    pub unsafe fn execute_decoupled_into_raw(
        &self,
        dataset: &Dataset,
        io_concurrency: usize,
        compute_threads: usize,
        max_prefetch_bytes: usize,
        dst_ptr: *mut u8,
        dst_byte_len: usize,
    ) -> Result<()> {
        let dst = SendMutPtr {
            ptr: dst_ptr,
            len: dst_byte_len,
        };
        crate::prefetch::run_bounded_prefetch_pipeline(
            self.spans.len(),
            io_concurrency,
            compute_threads,
            max_prefetch_bytes,
            |span_idx| {
                let prefetched = self.fetch_span(dataset, span_idx)?;
                let bytes = prefetched.total_bytes();
                Ok(Some((prefetched, bytes)))
            },
            |prefetched| {
                let target = dst;
                // SAFETY: caller upholds buffer lifetime and disjoint-write invariants;
                // `decode_prefetched_span_into_raw` validates source and destination bounds.
                unsafe {
                    self.decode_prefetched_span_into_raw(
                        dataset, prefetched, target.ptr, target.len, None, None,
                    )
                }
            },
        )
    }
}

fn fill_bytes_maybe_par(
    dst: &mut [u8],
    parallel: bool,
    elem_scale: usize,
    fill_chunk: &(dyn Fn(&mut [u8]) + Sync),
) {
    #[cfg(feature = "rayon")]
    if parallel && dst.len() >= FILL_PAR_MIN_ELEMS.saturating_mul(elem_scale.max(1)) {
        netcdf_parallel::par_for_each_byte_chunk_mut(
            dst,
            FILL_PAR_CHUNK_ELEMS.saturating_mul(elem_scale.max(1)),
            &|_, chunk| fill_chunk(chunk),
        );
        return;
    }
    let _ = (parallel, elem_scale);
    fill_chunk(dst);
}

fn fill_uninit_bytes_maybe_par(
    dst: &mut [MaybeUninit<u8>],
    parallel: bool,
    elem_scale: usize,
    fill_chunk: &(dyn Fn(&mut [MaybeUninit<u8>]) + Sync),
) {
    #[cfg(feature = "rayon")]
    if parallel && dst.len() >= FILL_PAR_MIN_ELEMS.saturating_mul(elem_scale.max(1)) {
        netcdf_parallel::par_for_each_uninit_byte_chunk_mut(
            dst,
            FILL_PAR_CHUNK_ELEMS.saturating_mul(elem_scale.max(1)),
            fill_chunk,
        );
        return;
    }
    let _ = (parallel, elem_scale);
    fill_chunk(dst);
}

fn fill_bytes_with_pattern(dst: &mut [u8], pattern: &[u8], parallel: bool) {
    let plen = pattern.len();
    if plen == 0 || dst.is_empty() {
        return;
    }
    if plen == 1 {
        let byte = pattern[0];
        fill_bytes_maybe_par(dst, parallel, 4, &|chunk| chunk.fill(byte));
        return;
    }
    fill_bytes_maybe_par(dst, parallel, plen, &|chunk| {
        for slot in chunk.chunks_exact_mut(plen) {
            slot.copy_from_slice(pattern);
        }
    });
}

fn fill_uninit_bytes_zero(dst: &mut [MaybeUninit<u8>], parallel: bool) {
    if dst.is_empty() {
        return;
    }
    fill_uninit_bytes_maybe_par(dst, parallel, 4, &|chunk| {
        // SAFETY: `chunk` is a valid exclusive slice of `MaybeUninit<u8>`.
        unsafe {
            std::ptr::write_bytes(chunk.as_mut_ptr(), 0, chunk.len());
        }
    });
}

fn fill_uninit_bytes_with_uninit_pattern(
    dst: &mut [MaybeUninit<u8>],
    pattern: &[MaybeUninit<u8>],
    parallel: bool,
) {
    let plen = pattern.len();
    if plen == 0 || dst.is_empty() {
        return;
    }
    if plen == 1 {
        let byte = pattern[0];
        fill_uninit_bytes_maybe_par(dst, parallel, 4, &|chunk| chunk.fill(byte));
        return;
    }
    fill_uninit_bytes_maybe_par(dst, parallel, plen, &|chunk| {
        for slot in chunk.chunks_exact_mut(plen) {
            slot.copy_from_slice(pattern);
        }
    });
}

fn fill_slice_init<T: Copy + Send + Sync>(dst: &mut [T], value: T, parallel: bool) {
    let width = std::mem::size_of::<T>();
    if dst.is_empty() || width == 0 {
        return;
    }
    let Some(byte_len) = dst.len().checked_mul(width) else {
        dst.fill(value);
        return;
    };
    // SAFETY: Any `T: Copy` can be read as `[MaybeUninit<u8>; size_of::<T>()]`
    // without violating validity invariants for uninitialized padding bytes.
    let pattern =
        unsafe { std::slice::from_raw_parts((&raw const value).cast::<MaybeUninit<u8>>(), width) };
    // SAFETY: `dst` is exclusively borrowed, `T: Copy` has no drop glue, and
    // `byte_len == dst.len() * width`; copying the exact `MaybeUninit<u8>` bytes
    // of `value` into each slot preserves valid `T` values and uninit padding.
    let dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), byte_len)
    };
    fill_uninit_bytes_with_uninit_pattern(dst_bytes, pattern, parallel);
}

#[inline]
fn compute_collapse_start(
    overlap_counts: &[usize],
    chunk_local_start: &[usize],
    result_start: &[usize],
    chunk_shape: &[u64],
    chunk_strides: &[usize],
    dst_strides: &[usize],
    remap_axis: Option<usize>,
) -> usize {
    let ndim = overlap_counts.len();
    let mut k = ndim.saturating_sub(1);
    if ndim == 0
        || dst_strides.len() != ndim
        || (dst_strides[ndim - 1] != 1 && overlap_counts[ndim - 1] != 1)
    {
        return k;
    }
    while k > 0 {
        if remap_axis == Some(k) || remap_axis == Some(k - 1) {
            break;
        }
        let ok = chunk_local_start[k] == 0
            && result_start[k] == 0
            && usize::try_from(chunk_shape[k]).ok() == Some(overlap_counts[k])
            && chunk_strides[k - 1] == dst_strides[k - 1];
        if !ok {
            break;
        }
        k -= 1;
    }
    k
}

#[inline]
fn increment_odometer(idx: &mut [usize], bounds: &[usize]) {
    for d in (0..idx.len()).rev() {
        idx[d] += 1;
        if idx[d] < bounds[d] {
            break;
        }
        idx[d] = 0;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-copy scatter kernel"
)]
unsafe fn scatter_chunk<E: ChunkEmitter>(
    chunk_data: &[u8],
    dst: SendMutPtr,
    entry: &ChunkEntry,
    chunk_shape: &[u64],
    dataset_shape: &[u64],
    resolved: &ResolvedSelection,
    chunk_strides: &[usize],
    dst_strides: &[usize],
    use_unit_stride: bool,
    remap: Option<(usize, &[usize])>,
    emitter: &mut E,
) -> Result<()> {
    let ndim = dataset_shape.len();
    if dst_strides.len() != ndim || chunk_strides.len() != ndim || chunk_shape.len() != ndim {
        return Err(Error::InvalidData(format!(
            "scatter stride rank mismatch for dataset rank {ndim}"
        )));
    }
    let src_esz = emitter.src_elem_size();
    let dst_esz = emitter.dst_elem_size();

    if ndim == 0 {
        if chunk_data.len() < src_esz || dst.len < dst_esz {
            return Err(Error::InvalidData(
                "scalar chunk scatter out of bounds".into(),
            ));
        }
        // SAFETY: source and destination lengths were just validated.
        unsafe {
            emitter.emit_run(&chunk_data[..src_esz], dst.ptr, 1);
        }
        return Ok(());
    }

    let remap_axis = remap.map(|(ax, _)| ax);
    let overlap_plan = if use_unit_stride && remap_axis != Some(ndim - 1) {
        Some(unit_stride_chunk_overlap_plan(
            &entry.offsets,
            chunk_shape,
            dataset_shape,
            resolved,
        )?)
    } else {
        None
    };

    if let Some((overlap_counts, chunk_local_start, result_start)) = overlap_plan {
        if overlap_counts.is_empty() {
            return Ok(());
        }
        if dst_strides[ndim - 1] == 1 || overlap_counts[ndim - 1] == 1 {
            let collapse_from = compute_collapse_start(
                &overlap_counts,
                &chunk_local_start,
                &result_start,
                chunk_shape,
                chunk_strides,
                dst_strides,
                remap_axis,
            );
            let block_elems = checked_mul_usize(
                overlap_counts[collapse_from],
                chunk_strides[collapse_from],
                "coalesced scatter block elements",
            )?;
            if block_elems == 0 {
                return Ok(());
            }
            let src_block_bytes =
                checked_mul_usize(block_elems, src_esz, "scatter src block bytes")?;
            let dst_block_bytes =
                checked_mul_usize(block_elems, dst_esz, "scatter dst block bytes")?;

            let mut chunk_origin = 0usize;
            let mut dst_origin = 0usize;
            for d in collapse_from..ndim {
                chunk_origin = checked_add_usize(
                    chunk_origin,
                    checked_mul_usize(
                        chunk_local_start[d],
                        chunk_strides[d],
                        "scatter src origin",
                    )?,
                    "scatter src origin",
                )?;
                dst_origin = checked_add_usize(
                    dst_origin,
                    checked_mul_usize(result_start[d], dst_strides[d], "scatter dst origin")?,
                    "scatter dst origin",
                )?;
            }

            if collapse_from == 0 {
                let src_start = checked_mul_usize(chunk_origin, src_esz, "scatter src offset")?;
                let dst_start = checked_mul_usize(dst_origin, dst_esz, "scatter dst offset")?;
                let src_end = checked_add_usize(src_start, src_block_bytes, "scatter src end")?;
                let dst_end = checked_add_usize(dst_start, dst_block_bytes, "scatter dst end")?;
                if src_end > chunk_data.len() || dst_end > dst.len {
                    return Err(Error::InvalidData(
                        "contiguous chunk scatter out of bounds".into(),
                    ));
                }
                // SAFETY: both byte ranges were verified above and are disjoint.
                unsafe {
                    emitter.emit_run(
                        &chunk_data[src_start..src_end],
                        dst.ptr.add(dst_start),
                        block_elems,
                    );
                }
                return Ok(());
            }

            let outer_counts = &overlap_counts[..collapse_from];
            let total_blocks = checked_product_usize(outer_counts, "scatter outer block count")?;
            let mut outer_idx = vec![0usize; collapse_from];
            for _ in 0..total_blocks {
                let mut chunk_pos = chunk_origin;
                let mut dst_pos = dst_origin;
                for d in 0..collapse_from {
                    let c_local = chunk_local_start[d] + outer_idx[d];
                    let r_local = result_start[d] + outer_idx[d];
                    let r_mapped = match remap {
                        Some((ax, map)) if ax == d => *map.get(r_local).ok_or_else(|| {
                            Error::InvalidData("remap index out of bounds".into())
                        })?,
                        _ => r_local,
                    };
                    chunk_pos = checked_add_usize(
                        chunk_pos,
                        checked_mul_usize(c_local, chunk_strides[d], "scatter src block")?,
                        "scatter src block",
                    )?;
                    dst_pos = checked_add_usize(
                        dst_pos,
                        checked_mul_usize(r_mapped, dst_strides[d], "scatter dst block")?,
                        "scatter dst block",
                    )?;
                }
                let src_start = checked_mul_usize(chunk_pos, src_esz, "scatter src offset")?;
                let dst_start = checked_mul_usize(dst_pos, dst_esz, "scatter dst offset")?;
                let src_end = checked_add_usize(src_start, src_block_bytes, "scatter src end")?;
                let dst_end = checked_add_usize(dst_start, dst_block_bytes, "scatter dst end")?;
                if src_end > chunk_data.len() || dst_end > dst.len {
                    return Err(Error::InvalidData(
                        "unit-stride chunk scatter out of bounds".into(),
                    ));
                }
                // SAFETY: both byte ranges were verified above and are disjoint.
                unsafe {
                    emitter.emit_run(
                        &chunk_data[src_start..src_end],
                        dst.ptr.add(dst_start),
                        block_elems,
                    );
                }
                increment_odometer(&mut outer_idx, outer_counts);
            }
            return Ok(());
        }
    }

    // Strided or trailing-axis-remapped fallback: direct element-wise scatter.
    let mut axes = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let c_start = entry.offsets[d];
        let c_end = c_start.saturating_add(chunk_shape[d]).min(dataset_shape[d]);
        let dim = &resolved.dims[d];
        let first = if dim.start >= c_start {
            dim.start
        } else {
            let skip = (c_start - dim.start).div_ceil(dim.step);
            let Some(idx) = skip
                .checked_mul(dim.step)
                .and_then(|off| dim.start.checked_add(off))
            else {
                return Ok(());
            };
            idx
        };
        let mut pairs = Vec::new();
        let mut sel_idx = first;
        while sel_idx < dim.end && sel_idx < c_end {
            let c_local = checked_usize(sel_idx - c_start, "chunk-local index")?;
            let r_local = checked_usize((sel_idx - dim.start) / dim.step, "result index")?;
            let r_mapped = match remap {
                Some((ax, map)) if ax == d => *map
                    .get(r_local)
                    .ok_or_else(|| Error::InvalidData("remap index out of bounds".into()))?,
                _ => r_local,
            };
            pairs.push((c_local, r_mapped));
            let Some(next) = sel_idx.checked_add(dim.step) else {
                break;
            };
            sel_idx = next;
        }
        if pairs.is_empty() {
            return Ok(());
        }
        axes.push(pairs);
    }

    let counts: Vec<usize> = axes.iter().map(Vec::len).collect();
    let total = checked_product_usize(&counts, "strided scatter element count")?;
    let mut counters = vec![0usize; ndim];
    for _ in 0..total {
        let mut c_flat = 0usize;
        let mut d_flat = 0usize;
        for d in 0..ndim {
            let (cl, rm) = axes[d][counters[d]];
            c_flat = checked_add_usize(
                c_flat,
                checked_mul_usize(cl, chunk_strides[d], "strided src")?,
                "strided src",
            )?;
            d_flat = checked_add_usize(
                d_flat,
                checked_mul_usize(rm, dst_strides[d], "strided dst")?,
                "strided dst",
            )?;
        }
        let src_start = checked_mul_usize(c_flat, src_esz, "strided src offset")?;
        let dst_start = checked_mul_usize(d_flat, dst_esz, "strided dst offset")?;
        let src_end = checked_add_usize(src_start, src_esz, "strided src end")?;
        let dst_end = checked_add_usize(dst_start, dst_esz, "strided dst end")?;
        if src_end > chunk_data.len() || dst_end > dst.len {
            return Err(Error::InvalidData(
                "strided chunk scatter out of bounds".into(),
            ));
        }
        // SAFETY: source and destination element bounds were checked above.
        unsafe {
            emitter.emit_run(&chunk_data[src_start..src_end], dst.ptr.add(dst_start), 1);
        }
        increment_odometer(&mut counters, &counts);
    }
    Ok(())
}

struct PreparedDecodedSlice<'a> {
    index_address: u64,
    chunk_dims: &'a [u32],
    chunk_indexing: Option<&'a ChunkIndexing>,
    shape: &'a [u64],
    resolved: ResolvedSelection,
    elem_size: usize,
}

fn alloc_uninit_vec<T>(len: usize, context: &str) -> Result<Vec<MaybeUninit<T>>> {
    let mut buf = Vec::<MaybeUninit<T>>::new();
    buf.try_reserve_exact(len).map_err(|_| {
        Error::ResourceLimit(format!("failed to allocate {len} elements for {context}"))
    })?;
    // SAFETY: `MaybeUninit<T>` requires no initialization; callers populate every
    // element before converting to `Vec<T>`.
    unsafe {
        buf.set_len(len);
    }
    Ok(buf)
}

fn alloc_filled_vec<T: Copy + Send + Sync>(
    len: usize,
    value: T,
    parallel: bool,
    context: &str,
) -> Result<Vec<T>> {
    let mut buf = Vec::<T>::new();
    buf.try_reserve_exact(len).map_err(|_| {
        Error::ResourceLimit(format!("failed to allocate {len} elements for {context}"))
    })?;
    buf.resize(len, value);
    let _ = parallel;
    Ok(buf)
}

impl Dataset {
    /// Build an offset-sorted, coalesced chunk execution plan for zero-copy
    /// direct scatter into caller-owned buffers.
    ///
    /// Returns `Ok(None)` when the dataset is non-chunked, requires datatype
    /// conversion, has no allocated chunk index, or selects zero elements.
    pub fn prepare_chunk_slice_plan<T: H5Type>(
        &self,
        selection: &SliceInfo,
        max_gap_bytes: u64,
        max_span_bytes: u64,
    ) -> Result<Option<ChunkSlicePlan>> {
        let shape = dataset_shape(self);
        let resolved = normalize_selection(selection, shape)?;
        self.check_read_budget(resolved.result_elements as u64)?;
        if resolved.result_elements == 0 {
            return Ok(None);
        }
        let Some((index_address, chunk_dims, chunk_indexing)) = self.chunk_layout_info() else {
            return Ok(None);
        };
        if Cursor::is_undefined_offset(index_address, self.offset_size()) {
            return Ok(None);
        }
        let elem_size = self.raw_element_size()?;
        if !self.can_copy_native::<T>(elem_size) {
            return Ok(None);
        }
        let PreparedChunkSliceRead {
            chunk_shape,
            overlapping,
            result_total_bytes: _,
            result_strides,
            chunk_strides,
            use_unit_stride_fast_path,
            fully_covered_unit_stride,
        } = self.prepare_chunk_slice_read(
            index_address,
            chunk_dims,
            chunk_indexing,
            elem_size,
            &resolved,
        )?;
        let (expected_chunk_len, filter_output_limit) =
            check_chunk_budget(&chunk_shape, elem_size, self.max_chunk_bytes())?;
        let spans = coalesce_chunk_reads(&overlapping, max_gap_bytes, max_span_bytes);
        let fill_bytes = self.fill_value().and_then(|fv| fv.value.clone());
        Ok(Some(ChunkSlicePlan {
            dataset_addr: index_address,
            chunk_shape,
            dataset_shape: shape.to_vec(),
            overlapping,
            spans,
            resolved,
            result_strides,
            chunk_strides,
            elem_size,
            expected_chunk_len,
            filter_output_limit,
            use_unit_stride_fast_path,
            fully_covered_unit_stride,
            fill_bytes,
            scratch_reserved: AtomicBool::new(false),
        }))
    }

    /// Read a hyperslab through the bounded I/O-CPU decoupled prefetch pipeline
    /// when multiple offset-sorted spans exist and `io_concurrency < compute_threads`.
    ///
    /// Returns `(array, true)` when the decoupled pipeline executed, or
    /// `(array, false)` when falling back to the standard coupled fast path.
    pub fn read_slice_decoupled<T: H5Type + Copy + Send + Sync>(
        &self,
        selection: &SliceInfo,
        io_concurrency: usize,
        compute_threads: usize,
        max_prefetch_bytes: usize,
    ) -> Result<(ndarray::ArrayD<T>, bool)> {
        let eff_io = io_concurrency.max(1);
        let eff_threads = compute_threads.max(1);
        if eff_io < eff_threads {
            let (max_gap, max_span) = decoupled_coalesce_bounds(max_prefetch_bytes);
            if let Some(plan) = self.prepare_chunk_slice_plan::<T>(selection, max_gap, max_span)? {
                let total = plan.result_elements();
                if total > 0 && plan.span_count() > 1 {
                    let shape = plan.result_shape().to_vec();
                    let byte_len = checked_mul_usize(
                        total,
                        std::mem::size_of::<T>(),
                        "decoupled slice dst bytes",
                    )?;
                    let mut buf = alloc_uninit_vec::<T>(total, "decoupled slice")?;
                    if !plan.is_fully_covered() {
                        plan.fill_uninit_slice(&mut buf, eff_threads > 1)?;
                    }
                    // SAFETY: `buf` stays live for the duration of the pipeline and disjoint
                    // chunk coordinates prevent concurrent aliasing.
                    unsafe {
                        plan.execute_decoupled_into_raw(
                            self,
                            eff_io,
                            eff_threads,
                            max_prefetch_bytes,
                            buf.as_mut_ptr().cast::<u8>(),
                            byte_len,
                        )?;
                    }
                    let mut raw_buf = std::mem::ManuallyDrop::new(buf);
                    // SAFETY: `MaybeUninit<T>` has the layout of `T` and every slot was populated
                    // either by `fill_uninit_slice` or by complete chunk coverage.
                    let out = unsafe {
                        Vec::from_raw_parts(
                            raw_buf.as_mut_ptr().cast::<T>(),
                            total,
                            raw_buf.capacity(),
                        )
                    };
                    let arr = ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape), out)
                        .map_err(|e| Error::InvalidData(format!("array shape error: {e}")))?;
                    return Ok((arr, true));
                }
            }
        }
        let arr = if eff_threads > 1 {
            #[cfg(feature = "rayon")]
            {
                self.read_slice_parallel::<T>(selection)?
            }
            #[cfg(not(feature = "rayon"))]
            {
                self.read_slice::<T>(selection)?
            }
        } else {
            self.read_slice::<T>(selection)?
        };
        Ok((arr, false))
    }

    /// Read a hyperslab directly into a caller-owned typed slice.
    pub fn read_slice_into<T: H5Type>(&self, selection: &SliceInfo, dst: &mut [T]) -> Result<()> {
        self.read_slice_into_impl(selection, dst, false)
    }

    /// Read a hyperslab directly into `dst`, decoding overlapping chunks in parallel via Rayon.
    #[cfg(feature = "rayon")]
    pub fn read_slice_into_parallel<T: H5Type>(
        &self,
        selection: &SliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        self.read_slice_into_impl(selection, dst, true)
    }

    /// Read a hyperslab directly into `dst` inside the provided Rayon thread pool.
    #[cfg(feature = "rayon")]
    pub fn read_slice_into_in_pool<T: H5Type>(
        &self,
        selection: &SliceInfo,
        dst: &mut [T],
        pool: &netcdf_parallel::ThreadPool,
    ) -> Result<()> {
        let mut out: Option<Result<()>> = None;
        netcdf_parallel::run_in_pool_erased(pool, &mut || {
            out = Some(self.read_slice_into_impl(selection, dst, true));
        });
        match out {
            Some(res) => res,
            None => Err(Error::InvalidData(
                "thread pool task did not execute".into(),
            )),
        }
    }

    /// Read a hyperslab inside the provided Rayon thread pool.
    #[cfg(feature = "rayon")]
    pub fn read_slice_in_pool<T: H5Type>(
        &self,
        selection: &SliceInfo,
        pool: &netcdf_parallel::ThreadPool,
    ) -> Result<ndarray::ArrayD<T>> {
        let mut out: Option<Result<ndarray::ArrayD<T>>> = None;
        netcdf_parallel::run_in_pool_erased(pool, &mut || {
            out = Some(self.read_slice_parallel::<T>(selection));
        });
        match out {
            Some(res) => res,
            None => Err(Error::InvalidData(
                "thread pool task did not execute".into(),
            )),
        }
    }

    /// # Safety
    /// Caller guarantees `dst_ptr..dst_ptr + byte_len` is valid for writes across
    /// disjoint chunk coordinates for the duration of this call.
    #[inline(never)]
    unsafe fn execute_chunk_plan_into_raw_erased(
        &self,
        plan: &ChunkSlicePlan,
        dst_ptr: SendMutPtr,
        parallel: bool,
    ) -> Result<()> {
        plan.prefetch_all(self);
        #[cfg(feature = "rayon")]
        if parallel && plan.span_count() > 1 {
            return netcdf_parallel::par_try_for_each_index(plan.span_count(), &|idx| {
                let target = dst_ptr;
                // SAFETY: caller upholds buffer lifetime and disjoint-write invariants.
                unsafe { plan.execute_span_into_raw(self, idx, target.ptr, target.len, None, None) }
            });
        }
        let _ = parallel;
        for idx in 0..plan.span_count() {
            // SAFETY: caller upholds exclusive access and disjoint-write invariants.
            unsafe {
                plan.execute_span_into_raw(self, idx, dst_ptr.ptr, dst_ptr.len, None, None)?;
            }
        }
        Ok(())
    }

    fn read_slice_into_impl<T: H5Type>(
        &self,
        selection: &SliceInfo,
        dst: &mut [T],
        parallel: bool,
    ) -> Result<()> {
        let shape = dataset_shape(self);
        let resolved = normalize_selection(selection, shape)?;
        self.check_read_budget(resolved.result_elements as u64)?;
        if dst.len() != resolved.result_elements {
            return Err(Error::InvalidData(format!(
                "destination has {} elements, selection requires {}",
                dst.len(),
                resolved.result_elements
            )));
        }
        if resolved.result_elements == 0 {
            return Ok(());
        }

        let elem_size = self.raw_element_size()?;
        if !self.is_chunked_layout()
            && self.can_copy_native::<T>(elem_size)
            && selection_covers_full_dataset(&resolved, shape)
        {
            let byte_len = checked_mul_usize(dst.len(), elem_size, "slice destination bytes")?;
            // SAFETY: `dst` is a live exclusive slice and `T` is native-copy-compatible.
            let dst_bytes =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), byte_len) };
            return self.read_raw_bytes_into_slice(dst_bytes);
        }

        if let Some(plan) = self.prepare_chunk_slice_plan::<T>(
            selection,
            DEFAULT_COALESCE_MAX_GAP_BYTES,
            DEFAULT_COALESCE_MAX_SPAN_BYTES,
        )? {
            if !plan.is_fully_covered() {
                plan.fill_slice(dst, parallel)?;
            }
            let byte_len = checked_mul_usize(dst.len(), elem_size, "slice destination bytes")?;
            let dst_ptr = SendMutPtr {
                ptr: dst.as_mut_ptr().cast::<u8>(),
                len: byte_len,
            };
            // SAFETY: `dst` outlives this call and spans write disjoint chunk coordinates.
            return unsafe { self.execute_chunk_plan_into_raw_erased(&plan, dst_ptr, parallel) };
        }

        let arr = if parallel {
            #[cfg(feature = "rayon")]
            {
                self.read_slice_parallel::<T>(selection)?
            }
            #[cfg(not(feature = "rayon"))]
            {
                self.read_slice::<T>(selection)?
            }
        } else {
            self.read_slice::<T>(selection)?
        };
        let values = arr
            .as_slice_memory_order()
            .ok_or_else(|| Error::InvalidData("decoded slice is not contiguous".into()))?;
        dst.clone_from_slice(values);
        Ok(())
    }

    fn prepare_decoded_slice<'a>(
        &'a self,
        selection: &SliceInfo,
        expected_raw_elem_size: usize,
    ) -> Result<Option<PreparedDecodedSlice<'a>>> {
        if self.has_bit_layout() {
            return Ok(None);
        }
        let Some((index_address, chunk_dims, chunk_indexing)) = self.chunk_layout_info() else {
            return Ok(None);
        };
        let shape = dataset_shape(self);
        let resolved = normalize_selection(selection, shape)?;
        self.check_read_budget(resolved.result_elements as u64)?;
        let elem_size = self.raw_element_size()?;
        if elem_size != expected_raw_elem_size {
            return Err(Error::InvalidData(format!(
                "raw element width {elem_size} does not match expected {expected_raw_elem_size}"
            )));
        }
        Ok(Some(PreparedDecodedSlice {
            index_address,
            chunk_dims,
            chunk_indexing,
            shape,
            resolved,
            elem_size,
        }))
    }

    fn execute_decoded_chunks<Out, F>(
        &self,
        prep: &PreparedDecodedSlice<'_>,
        chunk_plan: &PreparedChunkSliceRead,
        dst_ptr: SendMutPtr,
        decode_run: &F,
        parallel: bool,
    ) -> Result<()>
    where
        Out: Copy + Send + Sync,
        F: Fn(&[u8], &mut [MaybeUninit<Out>]) + Sync,
    {
        let on_chunk = |entry: &ChunkEntry, chunk_data: &[u8]| {
            let mut emitter = DecodedEmitter {
                src_elem_size: prep.elem_size,
                decode_run,
                _marker: std::marker::PhantomData::<Out>,
            };
            // SAFETY: `dst_ptr` stays live for the entire visit call and validated
            // chunk coordinates map to strictly disjoint output regions.
            unsafe {
                scatter_chunk(
                    chunk_data,
                    dst_ptr,
                    entry,
                    &chunk_plan.chunk_shape,
                    prep.shape,
                    &prep.resolved,
                    &chunk_plan.chunk_strides,
                    &chunk_plan.result_strides,
                    chunk_plan.use_unit_stride_fast_path,
                    None,
                    &mut emitter,
                )
            }
        };
        #[cfg(feature = "rayon")]
        if parallel && chunk_plan.overlapping.len() > 1 {
            return visit_chunks_parallel_pub(
                self,
                &chunk_plan.overlapping,
                prep.index_address,
                &chunk_plan.chunk_shape,
                prep.elem_size,
                &on_chunk,
            );
        }
        let _ = parallel;
        let mut on_chunk_mut = on_chunk;
        visit_chunks_pub(
            self,
            &chunk_plan.overlapping,
            prep.index_address,
            &chunk_plan.chunk_shape,
            prep.elem_size,
            &mut on_chunk_mut,
        )
    }

    /// Fused single-pass hyperslab decode directly from chunk buffers into `dst`.
    ///
    /// Returns `Ok(true)` when the fused chunked path handled the read, or
    /// `Ok(false)` when the caller should fall back to standard typed decoding
    /// (e.g., non-chunked or N-bit packed layouts).
    pub fn try_read_slice_decoded_into<Out, F>(
        &self,
        selection: &SliceInfo,
        dst: &mut [Out],
        expected_raw_elem_size: usize,
        fill_decoded: Out,
        decode_run: F,
        parallel: bool,
    ) -> Result<bool>
    where
        Out: Copy + Send + Sync,
        F: Fn(&[u8], &mut [MaybeUninit<Out>]) + Sync,
    {
        let Some(prep) = self.prepare_decoded_slice(selection, expected_raw_elem_size)? else {
            return Ok(false);
        };
        if dst.len() != prep.resolved.result_elements {
            return Err(Error::InvalidData(format!(
                "destination has {} elements, selection requires {}",
                dst.len(),
                prep.resolved.result_elements
            )));
        }
        if prep.resolved.result_elements == 0 {
            return Ok(true);
        }
        if Cursor::is_undefined_offset(prep.index_address, self.offset_size()) {
            fill_slice_init(dst, fill_decoded, parallel);
            return Ok(true);
        }
        let chunk_plan = self.prepare_chunk_slice_read(
            prep.index_address,
            prep.chunk_dims,
            prep.chunk_indexing,
            prep.elem_size,
            &prep.resolved,
        )?;
        if !chunk_plan.fully_covered_unit_stride {
            fill_slice_init(dst, fill_decoded, parallel);
        }
        let dst_byte_len =
            checked_mul_usize(dst.len(), std::mem::size_of::<Out>(), "decoded dst bytes")?;
        let dst_ptr = SendMutPtr {
            ptr: dst.as_mut_ptr().cast::<u8>(),
            len: dst_byte_len,
        };
        self.execute_decoded_chunks(&prep, &chunk_plan, dst_ptr, &decode_run, parallel)?;
        Ok(true)
    }

    /// Fused single-pass hyperslab decode that validates layout eligibility and
    /// `max_read_bytes` before allocating the output buffer.
    ///
    /// Returns `Ok(None)` when the caller should fall back to standard typed
    /// decoding (e.g., non-chunked or N-bit packed layouts).
    pub fn try_read_slice_decoded<Out, F>(
        &self,
        selection: &SliceInfo,
        expected_raw_elem_size: usize,
        fill_decoded: Out,
        decode_run: F,
        parallel: bool,
    ) -> Result<Option<ndarray::ArrayD<Out>>>
    where
        Out: Copy + Send + Sync,
        F: Fn(&[u8], &mut [MaybeUninit<Out>]) + Sync,
    {
        let Some(prep) = self.prepare_decoded_slice(selection, expected_raw_elem_size)? else {
            return Ok(None);
        };
        let total = prep.resolved.result_elements;
        let shape = prep.resolved.result_shape.clone();
        if total == 0 {
            return ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape), Vec::new())
                .map(Some)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }
        let dst_byte_len =
            checked_mul_usize(total, std::mem::size_of::<Out>(), "decoded dst bytes")?;
        if Cursor::is_undefined_offset(prep.index_address, self.offset_size()) {
            let buf = alloc_filled_vec(total, fill_decoded, parallel, "decoded slice")?;
            return ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape), buf)
                .map(Some)
                .map_err(|e| Error::InvalidData(format!("array shape error: {e}")));
        }
        let chunk_plan = self.prepare_chunk_slice_read(
            prep.index_address,
            prep.chunk_dims,
            prep.chunk_indexing,
            prep.elem_size,
            &prep.resolved,
        )?;
        let mut buf = alloc_uninit_vec::<Out>(total, "decoded slice")?;
        if !chunk_plan.fully_covered_unit_stride {
            fill_slice_init(&mut buf, MaybeUninit::new(fill_decoded), parallel);
        }
        let dst_ptr = SendMutPtr {
            ptr: buf.as_mut_ptr().cast::<u8>(),
            len: dst_byte_len,
        };
        self.execute_decoded_chunks(&prep, &chunk_plan, dst_ptr, &decode_run, parallel)?;
        let mut raw_buf = std::mem::ManuallyDrop::new(buf);
        // SAFETY: `MaybeUninit<Out>` has the exact layout of `Out`; every slot was
        // initialized either by `fill_slice_init` or by full chunk coverage.
        let out = unsafe {
            Vec::from_raw_parts(
                raw_buf.as_mut_ptr().cast::<Out>(),
                total,
                raw_buf.capacity(),
            )
        };
        ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&shape), out)
            .map(Some)
            .map_err(|e| Error::InvalidData(format!("array shape error: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::ResolvedSelectionDim;

    #[test]
    fn trailing_collapse_handles_full_cropped_non_aligned_and_remapped() {
        // Full (1, 32, 192, 288) chunk into (10, 32, 192, 288) destination collapses to dim 0.
        let chunk_shape = [1u64, 32, 192, 288];
        let chunk_strides = [32 * 192 * 288, 192 * 288, 288, 1];
        let dst_strides = chunk_strides;
        assert_eq!(
            compute_collapse_start(
                &[1, 32, 192, 288],
                &[0, 0, 0, 0],
                &[3, 0, 0, 0],
                &chunk_shape,
                &chunk_strides,
                &dst_strides,
                None,
            ),
            0
        );

        // Cropped dim 1 (16 of 32) still collapses dims 2..4 into one contiguous slab at dim 1.
        assert_eq!(
            compute_collapse_start(
                &[1, 16, 192, 288],
                &[0, 4, 0, 0],
                &[1, 0, 0, 0],
                &chunk_shape,
                &chunk_strides,
                &[16 * 192 * 288, 192 * 288, 288, 1],
                None,
            ),
            1
        );

        // Non-aligned crop on innermost dim stays at row-by-row copy (dim 3).
        assert_eq!(
            compute_collapse_start(
                &[1, 32, 192, 100],
                &[0, 0, 0, 0],
                &[0, 0, 0, 0],
                &chunk_shape,
                &chunk_strides,
                &[32 * 192 * 100, 192 * 100, 100, 1],
                None,
            ),
            3
        );

        // Remapping axis 0 prevents collapsing dim 0, while preserving full dims 1..4 plane copy.
        assert_eq!(
            compute_collapse_start(
                &[1, 32, 192, 288],
                &[0, 0, 0, 0],
                &[0, 0, 0, 0],
                &chunk_shape,
                &chunk_strides,
                &dst_strides,
                Some(0),
            ),
            1
        );

        // Remapping axis 1 prevents collapsing across dim 1, preserving (lat, lon) plane copy.
        assert_eq!(
            compute_collapse_start(
                &[1, 32, 192, 288],
                &[0, 0, 0, 0],
                &[0, 0, 0, 0],
                &chunk_shape,
                &chunk_strides,
                &dst_strides,
                Some(1),
            ),
            2
        );
    }

    #[test]
    fn scatter_chunk_supports_direct_remapped_strided_and_fused_decode() {
        // 2D chunk of i16 LE values: shape [2, 4]
        let mut raw = Vec::new();
        for v in 0i16..8i16 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let entry = ChunkEntry {
            address: 0,
            size: raw.len() as u64,
            filter_mask: 0,
            offsets: vec![0, 0],
        };
        let resolved = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 0,
                    end: 2,
                    step: 1,
                    count: 2,
                },
                ResolvedSelectionDim {
                    start: 0,
                    end: 4,
                    step: 1,
                    count: 4,
                },
            ],
            result_shape: vec![2, 4],
            result_elements: 8,
        };

        // Trailing-axis remap reverses row elements element-by-element cleanly.
        let mut out_raw = vec![0u8; 16];
        let remap = [3usize, 2, 1, 0];
        let mut raw_emitter = RawBytesEmitter { elem_size: 2 };
        // SAFETY: `out_raw` is exclusively owned, properly sized (16 bytes), and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: out_raw.as_mut_ptr(),
                    len: out_raw.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved,
                &[4, 1],
                &[4, 1],
                true,
                Some((1, &remap)),
                &mut raw_emitter,
            )
            .unwrap();
        }
        let decoded: Vec<i16> = out_raw
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded, vec![3, 2, 1, 0, 7, 6, 5, 4]);

        // Fused decode scales directly into f32 with zero intermediate buffer.
        let mut out_f32 = vec![0.0f32; 8];
        let mut dec_emitter = DecodedEmitter {
            src_elem_size: 2,
            decode_run: |src: &[u8], dst: &mut [MaybeUninit<f32>]| {
                for (b, slot) in src.chunks_exact(2).zip(dst.iter_mut()) {
                    slot.write(f32::from(i16::from_le_bytes([b[0], b[1]])) * 0.5 + 10.0);
                }
            },
            _marker: std::marker::PhantomData::<f32>,
        };
        // SAFETY: `out_f32` is exclusively owned, 8 aligned `f32` slots, and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: out_f32.as_mut_ptr().cast::<u8>(),
                    len: out_f32.len() * std::mem::size_of::<f32>(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved,
                &[4, 1],
                &[4, 1],
                true,
                None,
                &mut dec_emitter,
            )
            .unwrap();
        }
        assert_eq!(
            out_f32,
            vec![10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5]
        );
    }

    #[test]
    fn scatter_chunk_strided_u64_max_step_does_not_overflow_or_loop() {
        let mut raw = Vec::new();
        for v in 0i16..8i16 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let resolved = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 1,
                    end: 10,
                    step: u64::MAX,
                    count: 1,
                },
                ResolvedSelectionDim {
                    start: 2,
                    end: 10,
                    step: u64::MAX,
                    count: 1,
                },
            ],
            result_shape: vec![1, 1],
            result_elements: 1,
        };
        // Chunk starting at [0, 0] contains index (1, 2) -> value 6; `sel_idx + u64::MAX` must break.
        let hit_entry = ChunkEntry {
            address: 0,
            size: raw.len() as u64,
            filter_mask: 0,
            offsets: vec![0, 0],
        };
        let mut out_raw = vec![0u8; 2];
        let mut emitter = RawBytesEmitter { elem_size: 2 };
        // SAFETY: `out_raw` is exclusively owned (2 bytes) and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: out_raw.as_mut_ptr(),
                    len: out_raw.len(),
                },
                &hit_entry,
                &[2, 4],
                &[10, 10],
                &resolved,
                &[4, 1],
                &[1, 1],
                false,
                None,
                &mut emitter,
            )
            .unwrap();
        }
        assert_eq!(i16::from_le_bytes([out_raw[0], out_raw[1]]), 6);

        // Chunk starting past `dim.start` must return `Ok(())` cleanly when `skip * step + start` overflows.
        let miss_entry = ChunkEntry {
            address: 0,
            size: raw.len() as u64,
            filter_mask: 0,
            offsets: vec![2, 0],
        };
        let mut untouched = vec![0xAAu8; 2];
        // SAFETY: `untouched` is exclusively owned (2 bytes) and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: untouched.as_mut_ptr(),
                    len: untouched.len(),
                },
                &miss_entry,
                &[2, 4],
                &[10, 10],
                &resolved,
                &[4, 1],
                &[1, 1],
                false,
                None,
                &mut emitter,
            )
            .unwrap();
        }
        assert_eq!(untouched, vec![0xAA, 0xAA]);
    }

    #[test]
    fn scatter_chunk_strided_col_major_dilated_partial_edge_and_trailing_index_parity() {
        // 2D chunked dataset shape = [2, 4], chunk_shape = [2, 4] of i16 LE values 0..8
        let mut raw = Vec::new();
        for v in 0i16..8i16 {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let entry = ChunkEntry {
            address: 0,
            size: raw.len() as u64,
            filter_mask: 0,
            offsets: vec![0, 0],
        };
        let resolved_full = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 0,
                    end: 2,
                    step: 1,
                    count: 2,
                },
                ResolvedSelectionDim {
                    start: 0,
                    end: 4,
                    step: 1,
                    count: 4,
                },
            ],
            result_shape: vec![2, 4],
            result_elements: 8,
        };

        let mut emitter = RawBytesEmitter { elem_size: 2 };

        // 1. Wrong rank dst_strides must return Err(InvalidData).
        let mut scratch = vec![0u8; 16];
        // SAFETY: `scratch` is exclusively owned, 16 bytes, and disjoint from `raw`.
        let err = unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: scratch.as_mut_ptr(),
                    len: scratch.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_full,
                &[4, 1],
                &[1],
                true,
                None,
                &mut emitter,
            )
        }
        .unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));

        // 2. Column-major dst_strides = [1, 2] must match element-wise reference bit-for-bit.
        let mut col_actual = vec![0u8; 16];
        let mut col_ref = vec![0u8; 16];
        // SAFETY: `col_actual` and `col_ref` are exclusively owned, 16 bytes each, and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: col_actual.as_mut_ptr(),
                    len: col_actual.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_full,
                &[4, 1],
                &[1, 2],
                true,
                None,
                &mut emitter,
            )
            .unwrap();
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: col_ref.as_mut_ptr(),
                    len: col_ref.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_full,
                &[4, 1],
                &[1, 2],
                false,
                None,
                &mut emitter,
            )
            .unwrap();
        }
        assert_eq!(col_actual, col_ref);
        let col_i16: Vec<i16> = col_actual
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(col_i16, vec![0, 4, 1, 5, 2, 6, 3, 7]);

        // 3. Dilated dst_strides = [8, 2] (leaving untouched sentinel slots) must not overwrite gaps.
        let mut dil_actual = vec![0xFFu8; 32];
        let mut dil_ref = vec![0xFFu8; 32];
        // SAFETY: `dil_actual` and `dil_ref` are exclusively owned, 32 bytes each, and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: dil_actual.as_mut_ptr(),
                    len: dil_actual.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_full,
                &[4, 1],
                &[8, 2],
                true,
                None,
                &mut emitter,
            )
            .unwrap();
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: dil_ref.as_mut_ptr(),
                    len: dil_ref.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_full,
                &[4, 1],
                &[8, 2],
                false,
                None,
                &mut emitter,
            )
            .unwrap();
        }
        assert_eq!(dil_actual, dil_ref);

        // 4. Trailing-index selection (overlap_counts[ndim - 1] == 1, dst_strides = [1, 0])
        //    must stay on the fast block-copy path and match element-wise reference.
        let resolved_trail = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 0,
                    end: 2,
                    step: 1,
                    count: 2,
                },
                ResolvedSelectionDim {
                    start: 2,
                    end: 3,
                    step: 1,
                    count: 1,
                },
            ],
            result_shape: vec![2],
            result_elements: 2,
        };
        let mut trail_actual = vec![0u8; 4];
        let mut trail_ref = vec![0u8; 4];
        // SAFETY: `trail_actual` and `trail_ref` are exclusively owned, 4 bytes each, and disjoint from `raw`.
        unsafe {
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: trail_actual.as_mut_ptr(),
                    len: trail_actual.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_trail,
                &[4, 1],
                &[1, 0],
                true,
                None,
                &mut emitter,
            )
            .unwrap();
            scatter_chunk(
                &raw,
                SendMutPtr {
                    ptr: trail_ref.as_mut_ptr(),
                    len: trail_ref.len(),
                },
                &entry,
                &[2, 4],
                &[2, 4],
                &resolved_trail,
                &[4, 1],
                &[1, 0],
                false,
                None,
                &mut emitter,
            )
            .unwrap();
        }
        assert_eq!(trail_actual, trail_ref);
        let trail_i16: Vec<i16> = trail_actual
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(trail_i16, vec![2, 6]);

        // 5. compute_collapse_start must not collapse when innermost dst_strides != 1 && overlap_counts != 1.
        assert_eq!(
            compute_collapse_start(&[2, 4], &[0, 0], &[0, 0], &[2, 4], &[4, 1], &[8, 2], None,),
            1
        );
        // Trailing-index chunk of shape [2, 1] collapses cleanly to dim 0.
        assert_eq!(
            compute_collapse_start(&[2, 1], &[0, 0], &[0, 0], &[2, 1], &[1, 1], &[1, 0], None,),
            0
        );
    }

    #[test]
    fn fill_slice_init_and_try_read_slice_decoded_into_handle_padded_structs_and_zst() {
        use std::sync::Arc;

        use crate::error::ByteOrder;
        use crate::messages::datatype::Datatype;
        use crate::messages::layout::DataLayout;
        use crate::storage::BytesStorage;
        use crate::{FileContext, SliceInfoElem};

        #[repr(C)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Padded {
            tag: u8,
            // 7 bytes of uninitialized padding between `tag` and `val`.
            val: u64,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct ZeroSized;

        let fill = Padded {
            tag: 0x5A,
            val: 0x0123_4567_89AB_CDEF,
        };
        for &parallel in &[false, true] {
            let mut buf = vec![Padded { tag: 0, val: 0 }; 32];
            fill_slice_init(&mut buf, fill, parallel);
            assert!(buf.iter().all(|v| *v == fill));

            let mut zst_buf = [ZeroSized; 8];
            fill_slice_init(&mut zst_buf, ZeroSized, parallel);
        }

        // Empty-pattern guard must be a safe no-op (never panic in chunks_exact_mut(0)).
        let mut raw = [0xAAu8; 8];
        fill_bytes_with_pattern(&mut raw, &[], false);
        assert_eq!(raw, [0xAAu8; 8]);
        let mut uninit = [MaybeUninit::<u8>::uninit(); 8];
        fill_uninit_bytes_with_uninit_pattern(&mut uninit, &[], false);

        // End-to-end public safe API check: `try_read_slice_decoded_into` with padded `Out`
        // over an unallocated chunked dataset exercises `fill_slice_init` directly.
        let ctx = FileContext::new_for_test(Arc::new(BytesStorage::new(vec![0u8; 64])), 8);
        let ds = Dataset::new_for_test(
            ctx,
            "sparse_chunked",
            Datatype::FixedPoint {
                size: 2,
                signed: true,
                byte_order: ByteOrder::LittleEndian,
            },
            vec![16],
            DataLayout::Chunked {
                address: u64::MAX,
                dims: vec![4],
                element_size: 2,
                chunk_indexing: None,
            },
        );
        let sel = SliceInfo {
            selections: vec![SliceInfoElem::Slice {
                start: 0,
                end: 16,
                step: 1,
            }],
        };
        let mut decoded = vec![Padded { tag: 0, val: 0 }; 16];
        let handled = ds
            .try_read_slice_decoded_into(&sel, &mut decoded, 2, fill, |_src, _dst| {}, true)
            .unwrap();
        assert!(handled);
        assert!(decoded.iter().all(|v| *v == fill));
    }
}
