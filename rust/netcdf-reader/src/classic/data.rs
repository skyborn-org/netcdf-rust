//! Data reading for classic (CDF-1/2/5) NetCDF files.
//!
//! Two layout types:
//! - **Non-record variables**: contiguous data at the offset stored in the variable header.
//! - **Record variables**: data is interleaved across records. Each record contains one
//!   slice from every record variable, in the order they appear in the header. The total
//!   record size is the sum of all record variables' vsize values (each padded to 4-byte
//!   boundary in CDF-1/2).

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

use std::any::TypeId;
use std::mem::MaybeUninit;

use ndarray::{ArrayD, IxDyn};

use crate::error::{Error, Result};
use crate::types::{NcType, NcVariable};

use super::storage::ClassicStorage;

/// Compile-time-folded check verifying `T` is one of the built-in numeric
/// classic types (no padding, no `Drop`, every bit pattern valid).
#[inline]
fn is_builtin_numeric<T: 'static>() -> bool {
    let id = TypeId::of::<T>();
    id == TypeId::of::<i8>()
        || id == TypeId::of::<u8>()
        || id == TypeId::of::<i16>()
        || id == TypeId::of::<u16>()
        || id == TypeId::of::<i32>()
        || id == TypeId::of::<u32>()
        || id == TypeId::of::<i64>()
        || id == TypeId::of::<u64>()
        || id == TypeId::of::<f32>()
        || id == TypeId::of::<f64>()
}

/// Fallibly allocate `len` uninitialized slots without zero-filling.
pub(super) fn try_uninit_vec<T>(len: usize) -> Result<Vec<MaybeUninit<T>>> {
    let mut buffer: Vec<MaybeUninit<T>> = Vec::new();
    buffer.try_reserve_exact(len).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {len} elements of {} bytes for classic read",
            std::mem::size_of::<T>()
        ))
    })?;
    // SAFETY: capacity for `len` slots is reserved and `MaybeUninit` needs no initialization.
    unsafe { buffer.set_len(len) };
    Ok(buffer)
}

/// Convert an allocation of initialized `MaybeUninit<T>` values without copying.
///
/// # Safety
///
/// Every element of `buffer` must have been initialized.
pub(super) unsafe fn assume_init_vec<T>(mut buffer: Vec<MaybeUninit<T>>) -> Vec<T> {
    let ptr = buffer.as_mut_ptr().cast::<T>();
    let len = buffer.len();
    let capacity = buffer.capacity();
    std::mem::forget(buffer);
    // SAFETY: caller guarantees all `len` elements are initialized, and `T` and
    // `MaybeUninit<T>` share identical layout and alignment.
    unsafe { Vec::from_raw_parts(ptr, len, capacity) }
}

/// Ensure `raw` holds at least `count * elem_size` bytes and return that exact prefix.
#[inline]
fn validate_decode_slice<'a>(
    raw: &'a [u8],
    count: usize,
    elem_size: usize,
    type_name: &str,
) -> Result<&'a [u8]> {
    let total_bytes = count.checked_mul(elem_size).ok_or_else(|| {
        Error::InvalidData("classic decode byte count exceeds platform usize".to_string())
    })?;
    if raw.len() < total_bytes {
        return Err(Error::InvalidData(format!(
            "need {total_bytes} bytes for {count} elements of {type_name}, got {}",
            raw.len()
        )));
    }
    raw.get(..total_bytes).ok_or_else(|| {
        Error::InvalidData(format!(
            "need {total_bytes} bytes for {count} elements of {type_name}, got {}",
            raw.len()
        ))
    })
}

/// Read `dst.len()` elements starting at `offset` directly into initialized `dst`.
pub(super) fn read_and_decode_range_into<T: NcReadType>(
    storage: &ClassicStorage,
    offset: u64,
    dst: &mut [T],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let byte_len = variable_data_bytes::<T>("classic read", dst.len())?;
    if let Some(file_bytes) = storage.as_bytes() {
        let start = crate::types::checked_usize_from_u64(offset, "classic byte offset")?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| Error::InvalidData("classic byte range exceeds usize".to_string()))?;
        return T::decode_bulk_be_into(subslice(file_bytes, start, end)?, dst);
    }
    if is_builtin_numeric::<T>() {
        // SAFETY: `is_builtin_numeric::<T>()` guarantees `T` is a plain numeric
        // primitive (no padding, no Drop, every bit pattern valid).
        let raw_dst =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), byte_len) };
        storage.read_range_into(offset, raw_dst)?;
        if T::element_size() > 1 {
            netcdf_core::byteswap::be_to_native_in_place(raw_dst, T::element_size());
        }
        return Ok(());
    }
    let data = storage.read_range(offset, byte_len)?;
    T::decode_bulk_be_into(data.as_ref(), dst)
}

/// Read `dst.len()` elements starting at `offset` directly into uninitialized `dst`.
///
/// Guarantees every slot in `dst` is initialized on `Ok(())`.
pub(super) fn read_and_decode_range_into_uninit<T: NcReadType>(
    storage: &ClassicStorage,
    offset: u64,
    dst: &mut [MaybeUninit<T>],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let byte_len = variable_data_bytes::<T>("classic read", dst.len())?;
    if let Some(file_bytes) = storage.as_bytes() {
        let start = crate::types::checked_usize_from_u64(offset, "classic byte offset")?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| Error::InvalidData("classic byte range exceeds usize".to_string()))?;
        return T::decode_bulk_be_into_uninit(subslice(file_bytes, start, end)?, dst);
    }
    if is_builtin_numeric::<T>() {
        // SAFETY: `is_builtin_numeric::<T>()` guarantees `T` is a plain numeric
        // primitive (no padding, all bit patterns valid), and `MaybeUninit<T>`
        // matches `T`'s size and alignment.
        let uninit_bytes = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), byte_len)
        };
        storage.read_range_into_uninit(offset, uninit_bytes)?;
        if T::element_size() > 1 {
            // SAFETY: `read_range_into_uninit` filled all `byte_len` bytes on `Ok(())`.
            let init_bytes =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), byte_len) };
            netcdf_core::byteswap::be_to_native_in_place(init_bytes, T::element_size());
        }
        return Ok(());
    }
    let data = storage.read_range(offset, byte_len)?;
    T::decode_bulk_be_into_uninit(data.as_ref(), dst)
}

/// Destination slot abstraction sharing slab/span readers across `&mut [T]` and
/// `&mut [MaybeUninit<T>]` without duplicating I/O or coalescing logic.
pub(super) trait NcSlot<T: NcReadType>: Sized {
    fn decode_slice(raw: &[u8], dst: &mut [Self]) -> Result<()>;
    fn read_range(storage: &ClassicStorage, offset: u64, dst: &mut [Self]) -> Result<()>;

    /// Whether `&mut [Self]` can be viewed directly as initialized `&mut [u8]`
    /// for zero-copy multi-range reads followed by in-place byte-swapping.
    fn supports_direct_bytes() -> bool {
        false
    }

    /// Reinterpret initialized built-in numeric `&mut [Self]` as `&mut [u8]`.
    fn as_direct_bytes_mut(_dst: &mut [Self]) -> Option<&mut [u8]> {
        None
    }

    /// Byte-swap big-endian elements in place after a direct zero-copy read.
    fn finish_direct_bytes(_dst: &mut [Self]) {}
}

impl<T: NcReadType> NcSlot<T> for T {
    fn decode_slice(raw: &[u8], dst: &mut [Self]) -> Result<()> {
        T::decode_bulk_be_into(raw, dst)
    }

    fn read_range(storage: &ClassicStorage, offset: u64, dst: &mut [Self]) -> Result<()> {
        read_and_decode_range_into(storage, offset, dst)
    }

    fn supports_direct_bytes() -> bool {
        is_builtin_numeric::<T>()
    }

    fn as_direct_bytes_mut(dst: &mut [Self]) -> Option<&mut [u8]> {
        if !is_builtin_numeric::<T>() {
            return None;
        }
        let byte_len = dst.len().checked_mul(T::element_size())?;
        // SAFETY: `is_builtin_numeric::<T>()` guarantees `T` is a plain numeric
        // primitive (no padding, no Drop, every bit pattern valid), and `dst`
        // holds initialized `T` values.
        Some(unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), byte_len) })
    }

    fn finish_direct_bytes(dst: &mut [Self]) {
        if T::element_size() > 1 {
            if let Some(raw) = Self::as_direct_bytes_mut(dst) {
                netcdf_core::byteswap::be_to_native_in_place(raw, T::element_size());
            }
        }
    }
}

impl<T: NcReadType> NcSlot<T> for MaybeUninit<T> {
    fn decode_slice(raw: &[u8], dst: &mut [Self]) -> Result<()> {
        T::decode_bulk_be_into_uninit(raw, dst)
    }

    fn read_range(storage: &ClassicStorage, offset: u64, dst: &mut [Self]) -> Result<()> {
        read_and_decode_range_into_uninit(storage, offset, dst)
    }
}

/// Read `len` bytes at `offset` into reusable `scratch` without zero-fill and
/// return the initialized byte slice.
fn read_window_into_scratch<'a>(
    storage: &ClassicStorage,
    offset: u64,
    len: usize,
    scratch: &'a mut Vec<MaybeUninit<u8>>,
) -> Result<&'a [u8]> {
    if scratch.len() < len {
        let extra = len.saturating_sub(scratch.len());
        scratch.try_reserve(extra).map_err(|_| {
            Error::InvalidData(format!(
                "cannot allocate {len} bytes for classic coalesced window"
            ))
        })?;
        // SAFETY: capacity is reserved for `len` slots and `MaybeUninit` needs no initialization.
        unsafe { scratch.set_len(len) };
    }
    let dst = scratch.get_mut(..len).ok_or_else(|| {
        Error::InvalidData("classic coalesced window buffer too small".to_string())
    })?;
    storage.read_range_into_uninit(offset, dst)?;
    // SAFETY: `read_range_into_uninit` filled all `len` bytes on `Ok(())`.
    Ok(unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), len) })
}

/// Sub-slice within a coalesced multi-range window.
pub(super) struct WindowSlice {
    pub(super) rel_offset: usize,
    pub(super) byte_len: usize,
    pub(super) dst_start: usize,
    pub(super) dst_elements: usize,
}

enum QueuedRangeKind {
    Direct {
        dst_start: usize,
        dst_elements: usize,
    },
    Window {
        slice_start: usize,
        slice_end: usize,
    },
}

struct QueuedRangeOp {
    offset: u64,
    byte_len: usize,
    kind: QueuedRangeKind,
}

/// Memory-bounded multi-range reader that dispatches planned coalesced windows
/// and direct ranges in bounded groups through [`ClassicStorage::read_ranges_into`].
///
/// Single-range groups stay on the zero-overhead `NcSlot::read_range` /
/// `read_range_into_uninit` fast paths. Multi-range groups share one reusable
/// staging slab capped by `budget_bytes`, while initialized built-in numeric
/// `&mut [T]` destinations perform direct zero-copy reads for 1-to-1 ranges.
///
/// Heavy allocation, slice assembly, `read_ranges_into` dispatch, and in-place
/// byte-swapping live in non-generic `#[inline(never)]` helpers so code size
/// does not multiply across every `(T, S)` instantiation.
pub(super) struct ClassicMultiRangeReader {
    budget_bytes: usize,
    queued_bytes: usize,
    is_range_backing: bool,
    ops: Vec<QueuedRangeOp>,
    window_slices: Vec<WindowSlice>,
    staging_slab: Vec<u8>,
    single_scratch: Vec<MaybeUninit<u8>>,
}

impl ClassicMultiRangeReader {
    pub(super) fn for_storage(storage: &ClassicStorage) -> Self {
        let is_range = storage.is_range_backing();
        let budget = if is_range {
            MULTI_RANGE_STAGING_BUDGET_BYTES
        } else {
            COALESCE_MAX_WINDOW_BYTES
        };
        Self {
            budget_bytes: budget.max(1),
            queued_bytes: 0,
            is_range_backing: is_range,
            ops: Vec::new(),
            window_slices: Vec::new(),
            staging_slab: Vec::new(),
            single_scratch: Vec::new(),
        }
    }

    fn should_flush_before(&self, next_bytes: usize) -> bool {
        !self.ops.is_empty()
            && (self.queued_bytes.saturating_add(next_bytes) > self.budget_bytes
                || self.ops.len() >= MULTI_RANGE_MAX_OPS)
    }

    fn should_flush_after(&self) -> bool {
        self.queued_bytes >= self.budget_bytes || self.ops.len() >= MULTI_RANGE_MAX_OPS
    }

    fn clear_queue(&mut self) {
        self.ops.clear();
        self.window_slices.clear();
        self.queued_bytes = 0;
    }

    #[inline(never)]
    fn execute_multi_range_io(
        &mut self,
        storage: &ClassicStorage,
        mut direct_dst: Option<&mut [u8]>,
        elem_size: usize,
    ) -> Result<usize> {
        let direct_capable = direct_dst.is_some();
        let mut total_staging_bytes = 0usize;
        for op in &self.ops {
            let needs_staging = match op.kind {
                QueuedRangeKind::Direct { .. } => !direct_capable,
                QueuedRangeKind::Window { .. } => true,
            };
            if needs_staging {
                total_staging_bytes =
                    total_staging_bytes
                        .checked_add(op.byte_len)
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "classic multi-range staging size exceeds usize".into(),
                            )
                        })?;
            }
        }

        if self.staging_slab.len() < total_staging_bytes {
            let extra = total_staging_bytes.saturating_sub(self.staging_slab.len());
            self.staging_slab.try_reserve(extra).map_err(|_| {
                Error::InvalidData(format!(
                    "cannot allocate {total_staging_bytes} bytes for classic multi-range staging"
                ))
            })?;
            self.staging_slab.resize(total_staging_bytes, 0);
        }

        {
            let mut rem_direct: Option<&mut [u8]> = direct_dst.as_deref_mut();
            let mut rem_direct_byte_off = 0usize;
            let mut rem_staging = subslice_mut(&mut self.staging_slab, 0, total_staging_bytes)?;
            let mut io_ops: Vec<(u64, &mut [u8])> = Vec::with_capacity(self.ops.len());

            for op in &self.ops {
                match op.kind {
                    QueuedRangeKind::Direct {
                        dst_start,
                        dst_elements,
                    } if direct_capable => {
                        let byte_start = dst_start.checked_mul(elem_size).ok_or_else(|| {
                            Error::InvalidData("classic direct byte offset overflow".into())
                        })?;
                        let byte_len = dst_elements.checked_mul(elem_size).ok_or_else(|| {
                            Error::InvalidData("classic direct byte length overflow".into())
                        })?;
                        if byte_len != op.byte_len {
                            return Err(Error::InvalidData(format!(
                                "classic direct byte length {byte_len} does not match expected {}",
                                op.byte_len
                            )));
                        }
                        let skip =
                            byte_start.checked_sub(rem_direct_byte_off).ok_or_else(|| {
                                Error::InvalidData(
                                    "classic direct destination offsets must be monotonic".into(),
                                )
                            })?;
                        let cur = rem_direct.take().ok_or_else(|| {
                            Error::InvalidData(
                                "classic direct byte view unavailable for slot".into(),
                            )
                        })?;
                        let (_, after_skip) = cur.split_at_mut_checked(skip).ok_or_else(|| {
                            Error::InvalidData(
                                "classic direct destination offset out of bounds".into(),
                            )
                        })?;
                        let (slot_bytes, tail) =
                            after_skip.split_at_mut_checked(byte_len).ok_or_else(|| {
                                Error::InvalidData(
                                    "classic direct destination length out of bounds".into(),
                                )
                            })?;
                        rem_direct = Some(tail);
                        rem_direct_byte_off =
                            byte_start.checked_add(byte_len).ok_or_else(|| {
                                Error::InvalidData(
                                    "classic direct destination offset overflow".into(),
                                )
                            })?;
                        io_ops.push((op.offset, slot_bytes));
                    }
                    QueuedRangeKind::Direct { .. } | QueuedRangeKind::Window { .. } => {
                        let (buf, tail) = rem_staging
                            .split_at_mut_checked(op.byte_len)
                            .ok_or_else(|| {
                                Error::InvalidData("classic staging buffer too small".into())
                            })?;
                        rem_staging = tail;
                        io_ops.push((op.offset, buf));
                    }
                }
            }

            storage.read_ranges_into(&mut io_ops)?;
        }

        // Perform in-place big-endian conversion for direct numeric reads.
        if elem_size > 1 {
            if let Some(full_bytes) = direct_dst {
                for op in &self.ops {
                    if let QueuedRangeKind::Direct {
                        dst_start,
                        dst_elements,
                    } = op.kind
                    {
                        let byte_start = dst_start.checked_mul(elem_size).ok_or_else(|| {
                            Error::InvalidData("classic direct byte offset overflow".into())
                        })?;
                        let byte_len = dst_elements.checked_mul(elem_size).ok_or_else(|| {
                            Error::InvalidData("classic direct byte length overflow".into())
                        })?;
                        let byte_end = byte_start.checked_add(byte_len).ok_or_else(|| {
                            Error::InvalidData("classic direct byte end overflow".into())
                        })?;
                        let raw = subslice_mut(full_bytes, byte_start, byte_end)?;
                        netcdf_core::byteswap::be_to_native_in_place(raw, elem_size);
                    }
                }
            }
        }

        Ok(total_staging_bytes)
    }

    #[inline(never)]
    fn push_direct_op(
        &mut self,
        offset: u64,
        byte_len: usize,
        dst_start: usize,
        dst_elements: usize,
    ) {
        self.ops.push(QueuedRangeOp {
            offset,
            byte_len,
            kind: QueuedRangeKind::Direct {
                dst_start,
                dst_elements,
            },
        });
        self.queued_bytes = self.queued_bytes.saturating_add(byte_len);
    }

    #[inline(never)]
    fn push_window_op(
        &mut self,
        offset: u64,
        byte_len: usize,
        fill_slices: &mut dyn FnMut(&mut Vec<WindowSlice>) -> Result<()>,
    ) -> Result<()> {
        let slice_start = self.window_slices.len();
        fill_slices(&mut self.window_slices)?;
        let slice_end = self.window_slices.len();
        if slice_end > slice_start {
            self.ops.push(QueuedRangeOp {
                offset,
                byte_len,
                kind: QueuedRangeKind::Window {
                    slice_start,
                    slice_end,
                },
            });
            self.queued_bytes = self.queued_bytes.saturating_add(byte_len);
        }
        Ok(())
    }

    /// Queue a 1-to-1 direct range read, flushing the current group if adding
    /// this range would exceed the memory or op-count budget.
    pub(super) fn push_direct<T: NcReadType, S: NcSlot<T>>(
        &mut self,
        storage: &ClassicStorage,
        dst: &mut [S],
        offset: u64,
        byte_len: usize,
        dst_start: usize,
        dst_elements: usize,
    ) -> Result<()> {
        if byte_len == 0 || dst_elements == 0 {
            return Ok(());
        }
        // On local positional files, avoid staging uninitialized destinations
        // (`MaybeUninit<T>`) through a zero-filled slab + extra copy.
        if !self.is_range_backing && !S::supports_direct_bytes() {
            if !self.ops.is_empty() {
                self.flush::<T, S>(storage, dst)?;
            }
            let dst_end = dst_start.checked_add(dst_elements).ok_or_else(|| {
                Error::InvalidData("classic destination range exceeds usize".into())
            })?;
            return S::read_range(storage, offset, subslice_mut(dst, dst_start, dst_end)?);
        }
        if self.should_flush_before(byte_len) {
            self.flush::<T, S>(storage, dst)?;
        }
        self.push_direct_op(offset, byte_len, dst_start, dst_elements);
        if self.should_flush_after() {
            self.flush::<T, S>(storage, dst)?;
        }
        Ok(())
    }

    /// Queue a coalesced window read whose sub-slices are populated by `fill_slices`.
    pub(super) fn push_window<T: NcReadType, S: NcSlot<T>>(
        &mut self,
        storage: &ClassicStorage,
        dst: &mut [S],
        offset: u64,
        byte_len: usize,
        fill_slices: &mut dyn FnMut(&mut Vec<WindowSlice>) -> Result<()>,
    ) -> Result<()> {
        if byte_len == 0 {
            return Ok(());
        }
        if self.should_flush_before(byte_len) {
            self.flush::<T, S>(storage, dst)?;
        }
        self.push_window_op(offset, byte_len, fill_slices)?;
        if self.should_flush_after() {
            self.flush::<T, S>(storage, dst)?;
        }
        Ok(())
    }

    /// Execute any remaining queued operations in the final group.
    pub(super) fn finish<T: NcReadType, S: NcSlot<T>>(
        &mut self,
        storage: &ClassicStorage,
        dst: &mut [S],
    ) -> Result<()> {
        self.flush::<T, S>(storage, dst)
    }

    fn flush<T: NcReadType, S: NcSlot<T>>(
        &mut self,
        storage: &ClassicStorage,
        dst: &mut [S],
    ) -> Result<()> {
        if self.ops.is_empty() {
            return Ok(());
        }
        let res = self.flush_inner::<T, S>(storage, dst);
        self.clear_queue();
        res
    }

    fn flush_inner<T: NcReadType, S: NcSlot<T>>(
        &mut self,
        storage: &ClassicStorage,
        dst: &mut [S],
    ) -> Result<()> {
        if self.ops.len() == 1 {
            let op = &self.ops[0];
            return match op.kind {
                QueuedRangeKind::Direct {
                    dst_start,
                    dst_elements,
                } => {
                    let dst_end = dst_start.checked_add(dst_elements).ok_or_else(|| {
                        Error::InvalidData("classic destination range exceeds usize".into())
                    })?;
                    S::read_range(storage, op.offset, subslice_mut(dst, dst_start, dst_end)?)
                }
                QueuedRangeKind::Window {
                    slice_start,
                    slice_end,
                } => {
                    let raw = read_window_into_scratch(
                        storage,
                        op.offset,
                        op.byte_len,
                        &mut self.single_scratch,
                    )?;
                    decode_window_slices::<T, S>(
                        raw,
                        &self.window_slices[slice_start..slice_end],
                        dst,
                    )
                }
            };
        }

        let direct_capable = S::supports_direct_bytes();
        let total_staging_bytes = {
            let direct_dst = S::as_direct_bytes_mut(dst);
            self.execute_multi_range_io(storage, direct_dst, T::element_size())?
        };
        if total_staging_bytes == 0 {
            return Ok(());
        }

        let mut slab_offset = 0usize;
        for op in &self.ops {
            match op.kind {
                QueuedRangeKind::Direct {
                    dst_start,
                    dst_elements,
                } if !direct_capable => {
                    let slab_end = slab_offset.checked_add(op.byte_len).ok_or_else(|| {
                        Error::InvalidData("classic staging offset exceeds usize".into())
                    })?;
                    let dst_end = dst_start.checked_add(dst_elements).ok_or_else(|| {
                        Error::InvalidData("classic destination range exceeds usize".into())
                    })?;
                    S::decode_slice(
                        subslice(&self.staging_slab, slab_offset, slab_end)?,
                        subslice_mut(dst, dst_start, dst_end)?,
                    )?;
                    slab_offset = slab_end;
                }
                QueuedRangeKind::Window {
                    slice_start,
                    slice_end,
                } => {
                    let slab_end = slab_offset.checked_add(op.byte_len).ok_or_else(|| {
                        Error::InvalidData("classic staging offset exceeds usize".into())
                    })?;
                    let raw = subslice(&self.staging_slab, slab_offset, slab_end)?;
                    decode_window_slices::<T, S>(
                        raw,
                        &self.window_slices[slice_start..slice_end],
                        dst,
                    )?;
                    slab_offset = slab_end;
                }
                QueuedRangeKind::Direct { .. } => {}
            }
        }
        Ok(())
    }
}

fn decode_window_slices<T: NcReadType, S: NcSlot<T>>(
    raw: &[u8],
    slices: &[WindowSlice],
    dst: &mut [S],
) -> Result<()> {
    for s in slices {
        let rel_end = s.rel_offset.checked_add(s.byte_len).ok_or_else(|| {
            Error::InvalidData("classic coalesced slice end exceeds usize".into())
        })?;
        let dst_end = s
            .dst_start
            .checked_add(s.dst_elements)
            .ok_or_else(|| Error::InvalidData("classic destination range exceeds usize".into()))?;
        S::decode_slice(
            subslice(raw, s.rel_offset, rel_end)?,
            subslice_mut(dst, s.dst_start, dst_end)?,
        )?;
    }
    Ok(())
}

/// Trait for types that can be read from classic NetCDF data.
pub trait NcReadType: Clone + Default + Send + 'static {
    /// The NetCDF type this Rust type corresponds to.
    fn nc_type() -> NcType;

    /// Read a single element from big-endian bytes.
    fn from_be_bytes(bytes: &[u8]) -> Result<Self>;

    /// Size in bytes of one element.
    fn element_size() -> usize;

    /// Bulk decode `count` elements from a contiguous big-endian byte slice.
    ///
    /// Default implementation falls back to per-element decoding. Types with
    /// multi-byte elements override this with an optimized bulk path using
    /// `chunks_exact` + byte-swap (on LE hosts) or `copy_nonoverlapping`
    /// (on BE hosts).
    fn decode_bulk_be(raw: &[u8], count: usize) -> Result<Vec<Self>> {
        let elem_size = Self::element_size();
        let needed = count.checked_mul(elem_size).ok_or_else(|| {
            Error::InvalidData("classic decode byte count exceeds platform usize".to_string())
        })?;
        if raw.len() < needed {
            return Err(Error::InvalidData(format!(
                "need {} bytes for {} elements, got {}",
                needed,
                count,
                raw.len()
            )));
        }
        let bytes = raw.get(..needed).unwrap_or_default();
        let mut values = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(elem_size.max(1)) {
            values.push(Self::from_be_bytes(chunk)?);
        }
        Ok(values)
    }

    /// Bulk decode elements from a contiguous big-endian byte slice into a
    /// caller-provided destination buffer.
    fn decode_bulk_be_into(raw: &[u8], dst: &mut [Self]) -> Result<()> {
        let elem_size = Self::element_size();
        let bytes =
            validate_decode_slice(raw, dst.len(), elem_size, std::any::type_name::<Self>())?;
        for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(elem_size.max(1))) {
            *out = Self::from_be_bytes(chunk)?;
        }
        Ok(())
    }

    /// Bulk decode elements from a contiguous big-endian byte slice into an
    /// uninitialized destination buffer, initializing every slot on `Ok(())`.
    fn decode_bulk_be_into_uninit(raw: &[u8], dst: &mut [MaybeUninit<Self>]) -> Result<()> {
        let elem_size = Self::element_size();
        let bytes =
            validate_decode_slice(raw, dst.len(), elem_size, std::any::type_name::<Self>())?;
        for (out, chunk) in dst.iter_mut().zip(bytes.chunks_exact(elem_size.max(1))) {
            out.write(Self::from_be_bytes(chunk)?);
        }
        Ok(())
    }
}

macro_rules! impl_nc_read_type {
    ($ty:ty, $nc_type:path, $size:literal) => {
        impl NcReadType for $ty {
            fn nc_type() -> NcType {
                $nc_type
            }

            fn from_be_bytes(bytes: &[u8]) -> Result<Self> {
                let arr = bytes
                    .get(..$size)
                    .and_then(|head| <[u8; $size]>::try_from(head).ok())
                    .ok_or_else(|| {
                        Error::InvalidData(format!(
                            "need {} bytes for {}, got {}",
                            $size,
                            stringify!($ty),
                            bytes.len()
                        ))
                    })?;
                Ok(<$ty>::from_be_bytes(arr))
            }

            fn element_size() -> usize {
                $size
            }

            fn decode_bulk_be(raw: &[u8], count: usize) -> Result<Vec<Self>> {
                let _ = validate_decode_slice(raw, count, $size, stringify!($ty))?;
                let mut values = try_uninit_vec::<$ty>(count)?;
                Self::decode_bulk_be_into_uninit(raw, &mut values)?;
                // SAFETY: `decode_bulk_be_into_uninit` initialized all `count` slots.
                Ok(unsafe { assume_init_vec(values) })
            }

            fn decode_bulk_be_into(raw: &[u8], dst: &mut [Self]) -> Result<()> {
                let bytes = validate_decode_slice(raw, dst.len(), $size, stringify!($ty))?;
                let total_bytes = bytes.len();
                if total_bytes == 0 {
                    return Ok(());
                }
                // SAFETY: `$ty` is a plain numeric primitive with no padding and
                // `dst` holds `total_bytes` writable bytes.
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), total_bytes)
                };
                if $size == 1 {
                    dst_bytes.copy_from_slice(bytes);
                } else {
                    netcdf_core::byteswap::copy_be_to_native(bytes, dst_bytes, $size);
                }
                Ok(())
            }

            fn decode_bulk_be_into_uninit(raw: &[u8], dst: &mut [MaybeUninit<Self>]) -> Result<()> {
                let bytes = validate_decode_slice(raw, dst.len(), $size, stringify!($ty))?;
                let total_bytes = bytes.len();
                if total_bytes == 0 {
                    return Ok(());
                }
                // SAFETY: `$ty` is a plain numeric primitive with no padding and
                // `MaybeUninit<$ty>` matches its size and alignment.
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        dst.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                        total_bytes,
                    )
                };
                if $size == 1 {
                    // SAFETY: `bytes` has `total_bytes` readable bytes and `dst_bytes`
                    // has `total_bytes` non-overlapping writable bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            dst_bytes.as_mut_ptr().cast::<u8>(),
                            total_bytes,
                        );
                    }
                } else {
                    let written =
                        netcdf_core::byteswap::copy_be_to_native_uninit(bytes, dst_bytes, $size);
                    debug_assert_eq!(written, total_bytes);
                }
                Ok(())
            }
        }
    };
}

impl_nc_read_type!(i8, NcType::Byte, 1);
impl_nc_read_type!(i16, NcType::Short, 2);
impl_nc_read_type!(i32, NcType::Int, 4);
impl_nc_read_type!(f32, NcType::Float, 4);
impl_nc_read_type!(f64, NcType::Double, 8);
impl_nc_read_type!(u8, NcType::UByte, 1);
impl_nc_read_type!(u16, NcType::UShort, 2);
impl_nc_read_type!(u32, NcType::UInt, 4);
impl_nc_read_type!(i64, NcType::Int64, 8);
impl_nc_read_type!(u64, NcType::UInt64, 8);

/// Largest inter-record gap (bytes) merged into one range read on positional storage.
pub(super) const COALESCE_MAX_GAP_BYTES: u64 = 64 * 1024;
/// Largest single coalesced read window (bytes) issued on positional storage.
pub(super) const COALESCE_MAX_WINDOW_BYTES: usize = 4 * 1024 * 1024;
/// Fixed staging memory budget per multi-range group on dynamic range storage.
pub(super) const MULTI_RANGE_STAGING_BUDGET_BYTES: usize = 4 * COALESCE_MAX_WINDOW_BYTES;
/// Maximum number of range operations dispatched in a single multi-range group.
const MULTI_RANGE_MAX_OPS: usize = 512;

/// Reject classic reads whose decoded buffer would exceed `max_read_bytes`.
pub(crate) fn check_read_budget(bytes: usize, max_read_bytes: usize, context: &str) -> Result<()> {
    if bytes > max_read_bytes {
        return Err(Error::InvalidData(format!(
            "{context} requires {bytes} bytes, exceeding max_read_bytes limit of {max_read_bytes}"
        )));
    }
    Ok(())
}

pub(super) fn subslice<T>(data: &[T], start: usize, end: usize) -> Result<&[T]> {
    data.get(start..end).ok_or_else(|| {
        Error::InvalidData(format!(
            "range {start}..{end} is out of bounds for length {}",
            data.len()
        ))
    })
}

pub(super) fn subslice_mut<T>(data: &mut [T], start: usize, end: usize) -> Result<&mut [T]> {
    let len = data.len();
    data.get_mut(start..end).ok_or_else(|| {
        Error::InvalidData(format!(
            "range {start}..{end} is out of bounds for length {len}"
        ))
    })
}

/// Read the entire data for a non-record variable into an ndarray.
///
/// The data is located at a contiguous region starting at `var.data_offset`
/// with total size `var.data_size`.
pub fn read_non_record_variable<T: NcReadType>(
    file_data: &[u8],
    var: &NcVariable,
) -> Result<ArrayD<T>> {
    if var.is_record_var {
        return Err(Error::InvalidData(
            "use read_record_variable for record variables".to_string(),
        ));
    }

    let offset = crate::types::checked_usize_from_u64(var.data_offset, "variable data offset")?;
    let total_elements = checked_non_record_element_count(var)?;
    let elem_size = T::element_size();
    let total_bytes = total_elements.checked_mul(elem_size).ok_or_else(|| {
        Error::InvalidData(format!(
            "variable '{}' size in bytes exceeds platform usize",
            var.name
        ))
    })?;

    let end = offset.checked_add(total_bytes).ok_or_else(|| {
        Error::InvalidData(format!(
            "variable '{}' byte range exceeds platform usize",
            var.name
        ))
    })?;
    if end > file_data.len() {
        return Err(Error::InvalidData(format!(
            "variable '{}' data extends beyond file: offset={}, size={}, file_len={}",
            var.name,
            offset,
            total_bytes,
            file_data.len()
        )));
    }

    let data_slice = subslice(file_data, offset, end)?;
    let values = T::decode_bulk_be(data_slice, total_elements)?;

    let shape = checked_variable_shape(var)?;
    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)))
}

/// Read the entire data for a non-record variable from range-backed storage.
pub(crate) fn read_non_record_variable_from_storage<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    max_read_bytes: usize,
) -> Result<ArrayD<T>> {
    if var.is_record_var {
        return Err(Error::InvalidData(
            "use read_record_variable_from_storage for record variables".to_string(),
        ));
    }

    let total_elements = checked_non_record_element_count(var)?;
    let total_bytes = variable_data_bytes::<T>(var.name.as_str(), total_elements)?;
    check_read_budget(
        total_bytes,
        max_read_bytes,
        &format!("variable '{}'", var.name),
    )?;
    let mut values = try_uninit_vec::<T>(total_elements)?;
    read_and_decode_range_into_uninit::<T>(storage, var.data_offset, &mut values)?;
    // SAFETY: `read_and_decode_range_into_uninit` initialized all `total_elements` slots.
    let values = unsafe { assume_init_vec(values) };
    let shape = checked_variable_shape(var)?;

    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)))
}

/// Read the entire data for a non-record variable using Rayon for large reads.
#[cfg(feature = "rayon")]
pub(crate) fn read_non_record_variable_parallel_from_storage<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    max_read_bytes: usize,
) -> Result<ArrayD<T>> {
    if var.is_record_var {
        return Err(Error::InvalidData(
            "use read_record_variable_parallel_from_storage for record variables".to_string(),
        ));
    }

    let total_elements = checked_non_record_element_count(var)?;
    let total_bytes = variable_data_bytes::<T>(var.name.as_str(), total_elements)?;
    check_read_budget(
        total_bytes,
        max_read_bytes,
        &format!("variable '{}'", var.name),
    )?;
    let policy = storage.parallel_read_policy();
    if total_bytes < policy.min_bytes || total_elements == 0 {
        return read_non_record_variable_from_storage(storage, var, max_read_bytes);
    }

    // The parallel path allocates the whole result up front, so validate the
    // declared byte range fits in storage before dispatching; the serial path
    // already bounds-checks per read.
    let end = var
        .data_offset
        .checked_add(total_bytes as u64)
        .ok_or_else(|| {
            Error::InvalidData(format!("variable '{}' byte range exceeds u64", var.name))
        })?;
    if end > storage.len() {
        return Err(Error::InvalidData(format!(
            "variable '{}' data extends beyond file: needs {end} bytes, have {}",
            var.name,
            storage.len()
        )));
    }

    let values = read_contiguous_range_parallel::<T>(
        storage,
        var.data_offset,
        total_elements,
        policy.target_chunk_bytes,
    )?;
    let shape = checked_variable_shape(var)?;

    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)))
}

/// Read the entire data for a non-record variable into a caller-provided buffer.
pub fn read_non_record_variable_into<T: NcReadType>(
    file_data: &[u8],
    var: &NcVariable,
    dst: &mut [T],
) -> Result<()> {
    if var.is_record_var {
        return Err(Error::InvalidData(
            "use read_record_variable_into for record variables".to_string(),
        ));
    }

    let total_elements = checked_non_record_element_count(var)?;
    if dst.len() != total_elements {
        return Err(Error::InvalidData(format!(
            "destination has {} elements, variable '{}' requires {}",
            dst.len(),
            var.name,
            total_elements
        )));
    }

    let offset = crate::types::checked_usize_from_u64(var.data_offset, "variable data offset")?;
    let elem_size = T::element_size();
    let total_bytes = total_elements.checked_mul(elem_size).ok_or_else(|| {
        Error::InvalidData(format!(
            "variable '{}' size in bytes exceeds platform usize",
            var.name
        ))
    })?;

    let end = offset.checked_add(total_bytes).ok_or_else(|| {
        Error::InvalidData(format!(
            "variable '{}' byte range exceeds platform usize",
            var.name
        ))
    })?;
    if end > file_data.len() {
        return Err(Error::InvalidData(format!(
            "variable '{}' data extends beyond file: offset={}, size={}, file_len={}",
            var.name,
            offset,
            total_bytes,
            file_data.len()
        )));
    }

    T::decode_bulk_be_into(subslice(file_data, offset, end)?, dst)
}

/// Read a non-record variable from range-backed storage into a caller-provided buffer.
pub(crate) fn read_non_record_variable_into_from_storage<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    dst: &mut [T],
) -> Result<()> {
    if var.is_record_var {
        return Err(Error::InvalidData(
            "use read_record_variable_into_from_storage for record variables".to_string(),
        ));
    }

    let total_elements = checked_non_record_element_count(var)?;
    if dst.len() != total_elements {
        return Err(Error::InvalidData(format!(
            "destination has {} elements, variable '{}' requires {}",
            dst.len(),
            var.name,
            total_elements
        )));
    }

    read_and_decode_range_into::<T>(storage, var.data_offset, dst)
}

/// Read the entire data for a record variable into an ndarray.
///
/// Record variables are interleaved: for each of `numrecs` records, every record
/// variable contributes `record_size` bytes (padded to 4-byte alignment for CDF-1/2).
/// The `record_stride` is the total size of one record across all record variables.
///
/// Parameters:
/// - `file_data`: the raw file bytes
/// - `var`: the record variable to read
/// - `numrecs`: number of records (from the file header)
/// - `record_stride`: total bytes per record (sum of all record variables' padded vsizes)
pub fn read_record_variable<T: NcReadType>(
    file_data: &[u8],
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
) -> Result<ArrayD<T>> {
    if !var.is_record_var {
        return Err(Error::InvalidData(
            "use read_non_record_variable for non-record variables".to_string(),
        ));
    }

    // Shape: the first dimension is the unlimited dimension, replaced by numrecs.
    let shape = checked_record_shape(var, numrecs)?;
    let elements_per_record = checked_record_elements_per_record(var)?;
    let bytes_per_record = variable_data_bytes::<T>(var.name.as_str(), elements_per_record)?;
    let record_count = shape.first().copied().ok_or_else(|| {
        Error::InvalidData("record variable must have at least one dimension".to_string())
    })?;
    let total_elements = record_count
        .checked_mul(elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' element count exceeds platform usize",
                var.name
            ))
        })?;

    // Validate that every record fits in the file before allocating, so a
    // crafted `numrecs` cannot force a huge up-front allocation.
    validate_record_span(
        var,
        numrecs,
        record_stride,
        bytes_per_record as u64,
        file_data.len() as u64,
    )?;

    let mut values = try_uninit_vec::<T>(total_elements)?;
    read_record_variable_into_slots::<T, MaybeUninit<T>>(
        file_data,
        var,
        numrecs,
        record_stride,
        &mut values,
    )?;
    // SAFETY: `read_record_variable_into_slots` initialized all `total_elements` slots.
    let values = unsafe { assume_init_vec(values) };

    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)))
}

struct PreparedRecordRead {
    shape: Vec<usize>,
    total_elements: usize,
    #[cfg(feature = "rayon")]
    elements_per_record: usize,
    #[cfg(feature = "rayon")]
    bytes_per_record: usize,
    #[cfg(feature = "rayon")]
    numrecs_usize: usize,
    #[cfg(feature = "rayon")]
    logical_bytes: usize,
}

fn prepare_record_variable_read<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    max_read_bytes: usize,
) -> Result<PreparedRecordRead> {
    let shape = checked_record_shape(var, numrecs)?;
    let elements_per_record = checked_record_elements_per_record(var)?;
    let bytes_per_record = variable_data_bytes::<T>(var.name.as_str(), elements_per_record)?;
    let numrecs_usize = crate::types::checked_usize_from_u64(numrecs, "record count")?;
    let total_elements = numrecs_usize
        .checked_mul(elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' element count exceeds platform usize",
                var.name
            ))
        })?;
    let logical_bytes = numrecs_usize.checked_mul(bytes_per_record).ok_or_else(|| {
        Error::InvalidData(format!(
            "record variable '{}' logical byte count exceeds platform usize",
            var.name
        ))
    })?;
    check_read_budget(
        logical_bytes,
        max_read_bytes,
        &format!("record variable '{}'", var.name),
    )?;
    validate_record_span(
        var,
        numrecs,
        record_stride,
        bytes_per_record as u64,
        storage.len(),
    )?;

    Ok(PreparedRecordRead {
        shape,
        total_elements,
        #[cfg(feature = "rayon")]
        elements_per_record,
        #[cfg(feature = "rayon")]
        bytes_per_record,
        #[cfg(feature = "rayon")]
        numrecs_usize,
        #[cfg(feature = "rayon")]
        logical_bytes,
    })
}

/// Read the entire data for a record variable from range-backed storage.
pub(crate) fn read_record_variable_from_storage<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    max_read_bytes: usize,
) -> Result<ArrayD<T>> {
    if !var.is_record_var {
        return Err(Error::InvalidData(
            "use read_non_record_variable_from_storage for non-record variables".to_string(),
        ));
    }

    let plan =
        prepare_record_variable_read::<T>(storage, var, numrecs, record_stride, max_read_bytes)?;

    let mut values = try_uninit_vec::<T>(plan.total_elements)?;
    read_record_variable_into_slots_from_storage::<T, MaybeUninit<T>>(
        storage,
        var,
        numrecs,
        record_stride,
        &mut values,
    )?;
    // SAFETY: `read_record_variable_into_slots_from_storage` initialized all slots.
    let values = unsafe { assume_init_vec(values) };

    ArrayD::from_shape_vec(IxDyn(&plan.shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)))
}

/// Read the entire data for a record variable using Rayon for large reads.
#[cfg(feature = "rayon")]
pub(crate) fn read_record_variable_parallel_from_storage<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    max_read_bytes: usize,
) -> Result<ArrayD<T>> {
    if !var.is_record_var {
        return Err(Error::InvalidData(
            "use read_non_record_variable_parallel_from_storage for non-record variables"
                .to_string(),
        ));
    }

    let PreparedRecordRead {
        shape,
        total_elements,
        elements_per_record,
        bytes_per_record,
        numrecs_usize,
        logical_bytes,
    } = prepare_record_variable_read::<T>(storage, var, numrecs, record_stride, max_read_bytes)?;
    let policy = storage.parallel_read_policy();
    // Dynamic range backings (such as HttpRangeStorage) manage their own
    // internal concurrency inside `read_ranges_into`; avoid multiplying Rayon
    // worker threads by HTTP worker threads.
    if storage.is_range_backing() || logical_bytes < policy.min_bytes || numrecs_usize <= 1 {
        let mut values = try_uninit_vec::<T>(total_elements)?;
        read_record_variable_into_slots_from_storage::<T, MaybeUninit<T>>(
            storage,
            var,
            numrecs,
            record_stride,
            &mut values,
        )?;
        // SAFETY: `read_record_variable_into_slots_from_storage` initialized all slots.
        let values = unsafe { assume_init_vec(values) };
        return ArrayD::from_shape_vec(IxDyn(&shape), values)
            .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)));
    }

    let records_per_chunk = policy
        .target_chunk_bytes
        .checked_div(bytes_per_record)
        .unwrap_or(1)
        .max(1);
    let elements_per_chunk = records_per_chunk
        .checked_mul(elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData(
                "classic record chunk element count exceeds platform usize".to_string(),
            )
        })?;
    let mut values = try_uninit_vec::<T>(total_elements)?;
    let chunk_plan = RecordChunkReadPlan {
        var,
        record_stride,
        elements_per_record,
        bytes_per_record,
    };
    let chunk_count = total_elements.div_ceil(elements_per_chunk);
    let dst_base = SendDataPtr(values.as_mut_ptr());
    crate::try_for_each_indexed(chunk_count, true, |chunk| {
        let start_elem = chunk.checked_mul(elements_per_chunk).ok_or_else(|| {
            Error::InvalidData("classic record chunk offset exceeds platform usize".to_string())
        })?;
        let chunk_len = total_elements
            .saturating_sub(start_elem)
            .min(elements_per_chunk);
        let base = dst_base;
        // SAFETY: each chunk index owns the disjoint range `start_elem..start_elem + chunk_len`
        // within `values`, which outlives this parallel loop.
        let dst = unsafe { std::slice::from_raw_parts_mut(base.0.add(start_elem), chunk_len) };
        let first_record = chunk.checked_mul(records_per_chunk).ok_or_else(|| {
            Error::InvalidData("classic record chunk offset exceeds platform usize".to_string())
        })?;
        let records = dst.len().checked_div(elements_per_record).ok_or_else(|| {
            Error::InvalidData("classic record elements per record is zero".to_string())
        })?;
        read_record_chunk_into::<T, MaybeUninit<T>>(
            storage,
            &chunk_plan,
            first_record as u64,
            records,
            dst,
        )
    })?;
    // SAFETY: every disjoint chunk covering `values` succeeded and initialized all slots.
    let values = unsafe { assume_init_vec(values) };

    ArrayD::from_shape_vec(IxDyn(&shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {}", e)))
}

/// Read the entire data for a record variable into a caller-provided buffer.
pub fn read_record_variable_into<T: NcReadType>(
    file_data: &[u8],
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    dst: &mut [T],
) -> Result<()> {
    read_record_variable_into_slots::<T, T>(file_data, var, numrecs, record_stride, dst)
}

fn read_record_variable_into_slots<T: NcReadType, S: NcSlot<T>>(
    file_data: &[u8],
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    dst: &mut [S],
) -> Result<()> {
    if !var.is_record_var {
        return Err(Error::InvalidData(
            "use read_non_record_variable_into for non-record variables".to_string(),
        ));
    }

    let elem_size = T::element_size();
    let base_offset =
        crate::types::checked_usize_from_u64(var.data_offset, "record variable data offset")?;
    let numrecs_usize = crate::types::checked_usize_from_u64(numrecs, "record count")?;
    let record_stride_usize = crate::types::checked_usize_from_u64(record_stride, "record stride")?;

    if var.dimensions.is_empty() {
        return Err(Error::InvalidData(
            "record variable must have at least one dimension".to_string(),
        ));
    }

    let elements_per_record = checked_record_elements_per_record(var)?;
    let bytes_per_record = elements_per_record.checked_mul(elem_size).ok_or_else(|| {
        Error::InvalidData(format!(
            "record variable '{}' bytes per record exceed platform usize",
            var.name
        ))
    })?;
    let total_elements = numrecs_usize
        .checked_mul(elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' element count exceeds platform usize",
                var.name
            ))
        })?;
    if dst.len() != total_elements {
        return Err(Error::InvalidData(format!(
            "destination has {} elements, variable '{}' requires {}",
            dst.len(),
            var.name,
            total_elements
        )));
    }

    for rec in 0..numrecs_usize {
        let rec_offset = base_offset
            .checked_add(rec.checked_mul(record_stride_usize).ok_or_else(|| {
                Error::InvalidData(format!(
                    "record variable '{}' byte offset exceeds platform usize",
                    var.name
                ))
            })?)
            .ok_or_else(|| {
                Error::InvalidData(format!(
                    "record variable '{}' byte offset exceeds platform usize",
                    var.name
                ))
            })?;
        let rec_end = rec_offset.checked_add(bytes_per_record).ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' record range exceeds platform usize",
                var.name
            ))
        })?;
        if rec_end > file_data.len() {
            return Err(Error::InvalidData(format!(
                "record {} for variable '{}' extends beyond file",
                rec, var.name
            )));
        }

        let dst_start = rec.checked_mul(elements_per_record).ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' destination offset exceeds platform usize",
                var.name
            ))
        })?;
        let dst_end = dst_start.checked_add(elements_per_record).ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' destination range exceeds platform usize",
                var.name
            ))
        })?;
        S::decode_slice(
            subslice(file_data, rec_offset, rec_end)?,
            subslice_mut(dst, dst_start, dst_end)?,
        )?;
    }

    Ok(())
}

/// Read a record variable from range-backed storage into a caller-provided buffer.
pub(crate) fn read_record_variable_into_from_storage<T: NcReadType>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    dst: &mut [T],
) -> Result<()> {
    read_record_variable_into_slots_from_storage::<T, T>(storage, var, numrecs, record_stride, dst)
}

fn read_record_variable_into_slots_from_storage<T: NcReadType, S: NcSlot<T>>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    dst: &mut [S],
) -> Result<()> {
    if !var.is_record_var {
        return Err(Error::InvalidData(
            "use read_non_record_variable_into_from_storage for non-record variables".to_string(),
        ));
    }

    if var.dimensions.is_empty() {
        return Err(Error::InvalidData(
            "record variable must have at least one dimension".to_string(),
        ));
    }

    let elements_per_record = checked_record_elements_per_record(var)?;
    let bytes_per_record = variable_data_bytes::<T>(var.name.as_str(), elements_per_record)?;
    let numrecs_usize = crate::types::checked_usize_from_u64(numrecs, "record count")?;
    let total_elements = numrecs_usize
        .checked_mul(elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' element count exceeds platform usize",
                var.name
            ))
        })?;
    if dst.len() != total_elements {
        return Err(Error::InvalidData(format!(
            "destination has {} elements, variable '{}' requires {}",
            dst.len(),
            var.name,
            total_elements
        )));
    }

    let plan = RecordRangeReadPlan {
        base_offset: var.data_offset,
        record_stride,
        elements_per_record,
        bytes_per_record,
    };
    read_strided_record_slabs_into::<T, S>(storage, &plan, 0, 1, numrecs_usize, dst)
}

pub(super) struct RecordRangeReadPlan {
    pub(super) base_offset: u64,
    pub(super) record_stride: u64,
    pub(super) elements_per_record: usize,
    pub(super) bytes_per_record: usize,
}

/// Read `records` contiguous inner record slabs spaced by `record_step * record_stride`.
///
/// Uses direct slice decoding for in-memory/mmap storage (zero per-record `Arc`
/// clones or temporary allocations) and coalesces nearby slabs into bounded
/// range windows on positional storage.
pub(super) fn read_strided_record_slabs_into<T: NcReadType, S: NcSlot<T>>(
    storage: &ClassicStorage,
    plan: &RecordRangeReadPlan,
    first_record: u64,
    record_step: u64,
    records: usize,
    dst: &mut [S],
) -> Result<()> {
    if records == 0 || plan.elements_per_record == 0 {
        return Ok(());
    }

    let expected_elements = records
        .checked_mul(plan.elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData("classic record read element count exceeds platform usize".into())
        })?;
    if dst.len() != expected_elements {
        return Err(Error::InvalidData(format!(
            "classic record read destination has {} elements, expected {expected_elements}",
            dst.len()
        )));
    }

    let eff_stride = record_step
        .checked_mul(plan.record_stride)
        .ok_or_else(|| Error::InvalidData("classic record stride exceeds u64".into()))?;
    let first_offset = plan
        .base_offset
        .checked_add(
            first_record
                .checked_mul(plan.record_stride)
                .ok_or_else(|| {
                    Error::InvalidData("classic record byte offset exceeds u64".into())
                })?,
        )
        .ok_or_else(|| Error::InvalidData("classic record byte offset exceeds u64".into()))?;

    // Fast path 1: contiguous packed records (single direct read + in-place swap).
    if eff_stride == plan.bytes_per_record as u64 {
        return S::read_range(storage, first_offset, dst);
    }

    // Fast path 2: in-memory or mmap backing borrows the file slice directly.
    if let Some(file_bytes) = storage.as_bytes() {
        let eff_stride_usize =
            crate::types::checked_usize_from_u64(eff_stride, "classic effective record stride")?;
        let start_base =
            crate::types::checked_usize_from_u64(first_offset, "classic record byte offset")?;
        for ordinal in 0..records {
            let rec_start = start_base
                .checked_add(ordinal.checked_mul(eff_stride_usize).ok_or_else(|| {
                    Error::InvalidData("classic record byte offset exceeds platform usize".into())
                })?)
                .ok_or_else(|| {
                    Error::InvalidData("classic record byte offset exceeds platform usize".into())
                })?;
            let rec_end = rec_start
                .checked_add(plan.bytes_per_record)
                .ok_or_else(|| {
                    Error::InvalidData("classic record byte range exceeds platform usize".into())
                })?;
            let dst_start = ordinal
                .checked_mul(plan.elements_per_record)
                .ok_or_else(|| {
                    Error::InvalidData("classic record destination offset exceeds usize".into())
                })?;
            let dst_end = dst_start
                .checked_add(plan.elements_per_record)
                .ok_or_else(|| {
                    Error::InvalidData("classic record destination range exceeds usize".into())
                })?;
            S::decode_slice(
                subslice(file_bytes, rec_start, rec_end)?,
                subslice_mut(dst, dst_start, dst_end)?,
            )?;
        }
        return Ok(());
    }

    // Fast path 3: positional/range storage coalescing nearby record slabs into
    // bounded multi-range groups.
    let gap = eff_stride.saturating_sub(plan.bytes_per_record as u64);
    let can_coalesce = gap <= COALESCE_MAX_GAP_BYTES
        && plan.bytes_per_record <= COALESCE_MAX_WINDOW_BYTES
        && eff_stride <= COALESCE_MAX_WINDOW_BYTES as u64;
    let mut reader = ClassicMultiRangeReader::for_storage(storage);
    if can_coalesce && eff_stride > 0 {
        let eff_stride_usize =
            crate::types::checked_usize_from_u64(eff_stride, "classic effective record stride")?;
        let max_extra = COALESCE_MAX_WINDOW_BYTES.saturating_sub(plan.bytes_per_record);
        let batch_cap = (max_extra.checked_div(eff_stride_usize).unwrap_or(0))
            .saturating_add(1)
            .max(1);
        let mut ordinal = 0usize;
        while ordinal < records {
            let batch = records.saturating_sub(ordinal).min(batch_cap);
            let win_start = first_offset
                .checked_add((ordinal as u64).checked_mul(eff_stride).ok_or_else(|| {
                    Error::InvalidData("classic coalesced window offset exceeds u64".into())
                })?)
                .ok_or_else(|| {
                    Error::InvalidData("classic coalesced window offset exceeds u64".into())
                })?;
            if batch == 1 {
                let dst_start = ordinal
                    .checked_mul(plan.elements_per_record)
                    .ok_or_else(|| {
                        Error::InvalidData("classic destination offset exceeds usize".into())
                    })?;
                reader.push_direct::<T, S>(
                    storage,
                    dst,
                    win_start,
                    plan.bytes_per_record,
                    dst_start,
                    plan.elements_per_record,
                )?;
                ordinal = ordinal.saturating_add(1);
                continue;
            }
            let win_bytes = (batch.saturating_sub(1))
                .checked_mul(eff_stride_usize)
                .and_then(|span| span.checked_add(plan.bytes_per_record))
                .ok_or_else(|| {
                    Error::InvalidData("classic coalesced window size exceeds usize".into())
                })?;
            reader.push_window::<T, S>(storage, dst, win_start, win_bytes, &mut |slices| {
                for inner in 0..batch {
                    let rel_offset = inner.checked_mul(eff_stride_usize).ok_or_else(|| {
                        Error::InvalidData("classic coalesced record offset exceeds usize".into())
                    })?;
                    let dst_ordinal = ordinal.checked_add(inner).ok_or_else(|| {
                        Error::InvalidData("classic destination ordinal exceeds usize".into())
                    })?;
                    let dst_start = dst_ordinal
                        .checked_mul(plan.elements_per_record)
                        .ok_or_else(|| {
                            Error::InvalidData("classic destination offset exceeds usize".into())
                        })?;
                    slices.push(WindowSlice {
                        rel_offset,
                        byte_len: plan.bytes_per_record,
                        dst_start,
                        dst_elements: plan.elements_per_record,
                    });
                }
                Ok(())
            })?;
            ordinal = ordinal.saturating_add(batch);
        }
        return reader.finish::<T, S>(storage, dst);
    }

    // Fallback: sparse large-stride records dispatched in memory-bounded groups.
    for ordinal in 0..records {
        let rec_offset = first_offset
            .checked_add((ordinal as u64).checked_mul(eff_stride).ok_or_else(|| {
                Error::InvalidData("classic record byte offset exceeds u64".into())
            })?)
            .ok_or_else(|| Error::InvalidData("classic record byte offset exceeds u64".into()))?;
        let dst_start = ordinal
            .checked_mul(plan.elements_per_record)
            .ok_or_else(|| {
                Error::InvalidData("classic record destination offset exceeds usize".into())
            })?;
        reader.push_direct::<T, S>(
            storage,
            dst,
            rec_offset,
            plan.bytes_per_record,
            dst_start,
            plan.elements_per_record,
        )?;
    }

    reader.finish::<T, S>(storage, dst)
}

/// Compute the record stride: total bytes per record across all record variables.
///
/// Each record variable's per-record contribution is its unpadded
/// `record_size` (derived from its dimensions), padded to a 4-byte boundary —
/// except in the spec's special case of exactly one record variable, whose
/// records are packed without padding.
pub fn compute_record_stride(variables: &[NcVariable]) -> Result<u64> {
    let mut record_vars = variables.iter().filter(|v| v.is_record_var);
    let (first, second) = (record_vars.next(), record_vars.next());
    if let (Some(only), None) = (first, second) {
        return Ok(only.record_size);
    }
    variables
        .iter()
        .filter(|v| v.is_record_var)
        .try_fold(0u64, |stride, v| {
            let size = v.record_size;
            // Pad each variable's per-record size to 4-byte boundary.
            let rem = size % 4;
            let padded = if rem == 0 {
                size
            } else {
                size.checked_add(4u64.saturating_sub(rem)).ok_or_else(|| {
                    Error::InvalidData(format!(
                        "record variable '{}' padded record size exceeds u64",
                        v.name
                    ))
                })?
            };
            stride
                .checked_add(padded)
                .ok_or_else(|| Error::InvalidData("record stride exceeds u64".to_string()))
        })
}

fn checked_non_record_element_count(var: &NcVariable) -> Result<usize> {
    let mut total = 1u64;
    for dim in &var.dimensions {
        total = total.checked_mul(dim.size).ok_or_else(|| {
            Error::InvalidData("variable element count overflows u64".to_string())
        })?;
    }
    crate::types::checked_usize_from_u64(total, "variable element count")
}

pub(crate) fn checked_variable_shape(var: &NcVariable) -> Result<Vec<usize>> {
    var.shape()
        .iter()
        .map(|&s| crate::types::checked_usize_from_u64(s, "variable dimension"))
        .collect::<Result<Vec<_>>>()
}

fn checked_record_shape(var: &NcVariable, numrecs: u64) -> Result<Vec<usize>> {
    let mut shape: Vec<usize> = var
        .shape()
        .iter()
        .map(|&s| crate::types::checked_usize_from_u64(s, "record variable dimension"))
        .collect::<Result<Vec<_>>>()?;
    if shape.is_empty() {
        return Err(Error::InvalidData(
            "record variable must have at least one dimension".to_string(),
        ));
    }
    if let Some(first) = shape.first_mut() {
        *first = crate::types::checked_usize_from_u64(numrecs, "record count")?;
    }
    Ok(shape)
}

fn checked_record_elements_per_record(var: &NcVariable) -> Result<usize> {
    let mut elements = 1usize;
    for dim in var.dimensions.iter().skip(1) {
        let size = crate::types::checked_usize_from_u64(dim.size, "record variable dimension")?;
        elements = elements.checked_mul(size).ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' elements per record exceed platform usize",
                var.name
            ))
        })?;
    }
    Ok(elements)
}

pub(crate) fn variable_data_bytes<T: NcReadType>(
    var_name: &str,
    element_count: usize,
) -> Result<usize> {
    element_count.checked_mul(T::element_size()).ok_or_else(|| {
        Error::InvalidData(format!(
            "variable '{var_name}' size in bytes exceeds platform usize"
        ))
    })
}

/// Validate that all `numrecs` records fit within `available` bytes before a
/// caller allocates the whole result buffer, so a crafted record count cannot
/// force a huge up-front allocation ahead of the per-record bounds checks.
pub(crate) fn validate_record_span(
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    bytes_per_record: u64,
    available: u64,
) -> Result<()> {
    if numrecs == 0 {
        return Ok(());
    }
    let last_record_start = record_byte_offset(var, numrecs.saturating_sub(1), record_stride)?;
    let end = last_record_start
        .checked_add(bytes_per_record)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' data extent exceeds u64",
                var.name
            ))
        })?;
    if end > available {
        return Err(Error::InvalidData(format!(
            "record variable '{}' needs {end} bytes but only {available} are available",
            var.name
        )));
    }
    Ok(())
}

pub(crate) fn record_byte_offset(var: &NcVariable, record: u64, record_stride: u64) -> Result<u64> {
    var.data_offset
        .checked_add(record.checked_mul(record_stride).ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' byte offset exceeds u64",
                var.name
            ))
        })?)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' byte offset exceeds u64",
                var.name
            ))
        })
}

#[cfg(feature = "rayon")]
pub(crate) fn read_contiguous_range_parallel<T: NcReadType>(
    storage: &ClassicStorage,
    base_offset: u64,
    total_elements: usize,
    target_chunk_bytes: usize,
) -> Result<Vec<T>> {
    if total_elements == 0 {
        return Ok(Vec::new());
    }

    let elem_size = T::element_size();
    let elements_per_chunk = target_chunk_bytes
        .checked_div(elem_size)
        .unwrap_or(1)
        .max(1);
    let mut values = try_uninit_vec::<T>(total_elements)?;
    let chunk_count = total_elements.div_ceil(elements_per_chunk);
    let dst_base = SendDataPtr(values.as_mut_ptr());
    crate::try_for_each_indexed(chunk_count, true, |chunk| {
        let start_element = chunk.checked_mul(elements_per_chunk).ok_or_else(|| {
            Error::InvalidData("classic parallel chunk offset exceeds platform usize".to_string())
        })?;
        let chunk_len = total_elements
            .saturating_sub(start_element)
            .min(elements_per_chunk);
        let base = dst_base;
        // SAFETY: each chunk index owns the disjoint range `start_element..start_element + chunk_len`
        // within `values`, which outlives this parallel loop.
        let dst = unsafe { std::slice::from_raw_parts_mut(base.0.add(start_element), chunk_len) };
        let byte_offset = crate::types::checked_mul_u64(
            start_element as u64,
            elem_size as u64,
            "classic parallel byte offset",
        )?;
        let offset = base_offset.checked_add(byte_offset).ok_or_else(|| {
            Error::InvalidData("classic parallel byte offset exceeds u64".to_string())
        })?;
        read_and_decode_range_into_uninit::<T>(storage, offset, dst)
    })?;
    // SAFETY: every disjoint chunk covering `values` succeeded and initialized all slots.
    Ok(unsafe { assume_init_vec(values) })
}

#[cfg(feature = "rayon")]
struct SendDataPtr<T>(*mut T);

#[cfg(feature = "rayon")]
impl<T> Clone for SendDataPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "rayon")]
impl<T> Copy for SendDataPtr<T> {}

// SAFETY: only used to address disjoint chunk sub-slices of an exclusively
// borrowed slice that outlives the scoped `try_for_each_indexed` call.
#[cfg(feature = "rayon")]
unsafe impl<T: Send> Send for SendDataPtr<T> {}

// SAFETY: each parallel index accesses a strictly disjoint range of elements.
#[cfg(feature = "rayon")]
unsafe impl<T: Send> Sync for SendDataPtr<T> {}

#[cfg(feature = "rayon")]
struct RecordChunkReadPlan<'a> {
    var: &'a NcVariable,
    record_stride: u64,
    elements_per_record: usize,
    bytes_per_record: usize,
}

#[cfg(feature = "rayon")]
fn read_record_chunk_into<T: NcReadType, S: NcSlot<T>>(
    storage: &ClassicStorage,
    plan: &RecordChunkReadPlan<'_>,
    first_record: u64,
    records: usize,
    dst: &mut [S],
) -> Result<()> {
    if records == 0 {
        return Ok(());
    }

    let expected_elements = records
        .checked_mul(plan.elements_per_record)
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "record variable '{}' chunk element count exceeds platform usize",
                plan.var.name
            ))
        })?;
    if dst.len() != expected_elements {
        return Err(Error::InvalidData(format!(
            "record variable '{}' chunk destination has {} elements, expected {}",
            plan.var.name,
            dst.len(),
            expected_elements
        )));
    }

    let range_plan = RecordRangeReadPlan {
        base_offset: plan.var.data_offset,
        record_stride: plan.record_stride,
        elements_per_record: plan.elements_per_record,
        bytes_per_record: plan.bytes_per_record,
    };
    read_strided_record_slabs_into::<T, S>(storage, &range_plan, first_record, 1, records, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NcDimension;

    #[test]
    fn read_non_record_1d_float() {
        // Create a fake file with 3 floats starting at offset 100.
        let mut file_data = vec![0u8; 200];
        let values = [1.0f32, 2.0f32, 3.0f32];
        for (i, &v) in values.iter().enumerate() {
            let bytes = v.to_be_bytes();
            file_data[100 + i * 4..100 + i * 4 + 4].copy_from_slice(&bytes);
        }

        let var = NcVariable {
            name: "temp".to_string(),
            dimensions: vec![NcDimension {
                name: "x".to_string(),
                size: 3,
                is_unlimited: false,
            }],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 100,
            _data_size: 12,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let arr: ArrayD<f32> = read_non_record_variable(&file_data, &var).unwrap();
        assert_eq!(arr.shape(), &[3]);
        assert_eq!(arr[[0]], 1.0f32);
        assert_eq!(arr[[1]], 2.0f32);
        assert_eq!(arr[[2]], 3.0f32);
    }

    #[test]
    fn non_record_variable_into_copies_values() {
        let mut file_data = vec![0u8; 200];
        let values = [1.0f32, 2.0f32, 3.0f32];
        for (i, &v) in values.iter().enumerate() {
            file_data[100 + i * 4..100 + i * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }

        let var = NcVariable {
            name: "temp".to_string(),
            dimensions: vec![NcDimension {
                name: "x".to_string(),
                size: 3,
                is_unlimited: false,
            }],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 100,
            _data_size: 12,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let mut dst = [0.0f32; 3];
        read_non_record_variable_into(&file_data, &var, &mut dst).unwrap();
        assert_eq!(dst, values);
    }

    #[test]
    fn read_non_record_2d_int() {
        // 2x3 array of i32 at offset 0
        let values: Vec<i32> = vec![10, 20, 30, 40, 50, 60];
        let mut file_data = Vec::new();
        for &v in &values {
            file_data.extend_from_slice(&v.to_be_bytes());
        }

        let var = NcVariable {
            name: "grid".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "y".to_string(),
                    size: 2,
                    is_unlimited: false,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 3,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Int,
            attributes: vec![],
            data_offset: 0,
            _data_size: 24,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let arr: ArrayD<i32> = read_non_record_variable(&file_data, &var).unwrap();
        assert_eq!(arr.shape(), &[2, 3]);
        assert_eq!(arr[[0, 0]], 10);
        assert_eq!(arr[[0, 2]], 30);
        assert_eq!(arr[[1, 0]], 40);
        assert_eq!(arr[[1, 2]], 60);
    }

    #[test]
    fn read_non_record_variable_into_rejects_wrong_destination_len() {
        let var = NcVariable {
            name: "grid".to_string(),
            dimensions: vec![NcDimension {
                name: "x".to_string(),
                size: 3,
                is_unlimited: false,
            }],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 0,
            _data_size: 12,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let mut dst = [0.0f32; 2];
        let err = read_non_record_variable_into(&[0; 12], &var, &mut dst).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn record_stride_sums_padded_record_variables() {
        let vars = vec![
            NcVariable {
                name: "a".to_string(),
                dimensions: vec![],
                dtype: NcType::Float,
                attributes: vec![],
                data_offset: 0,
                _data_size: 0,
                is_record_var: true,
                record_size: 20, // 5 floats
                chunk_shape: None,
            },
            NcVariable {
                name: "b".to_string(),
                dimensions: vec![],
                dtype: NcType::Short,
                attributes: vec![],
                data_offset: 0,
                _data_size: 0,
                is_record_var: true,
                record_size: 6, // 3 shorts -> padded to 8
                chunk_shape: None,
            },
            NcVariable {
                name: "c".to_string(),
                dimensions: vec![],
                dtype: NcType::Double,
                attributes: vec![],
                data_offset: 0,
                _data_size: 100,
                is_record_var: false, // not a record var, should be excluded
                record_size: 0,
                chunk_shape: None,
            },
        ];
        // a: 20 (already 4-aligned), b: 6 -> 8 = total 28
        assert_eq!(compute_record_stride(&vars).unwrap(), 28);
    }

    #[test]
    fn record_stride_rejects_padded_size_overflow() {
        // Two record variables so per-variable padding applies (a lone
        // record variable is packed without padding).
        let vars = vec![
            NcVariable {
                name: "huge".to_string(),
                dimensions: vec![],
                dtype: NcType::Byte,
                attributes: vec![],
                data_offset: 0,
                _data_size: 0,
                is_record_var: true,
                record_size: u64::MAX,
                chunk_shape: None,
            },
            NcVariable {
                name: "small".to_string(),
                dimensions: vec![],
                dtype: NcType::Byte,
                attributes: vec![],
                data_offset: 0,
                _data_size: 0,
                is_record_var: true,
                record_size: 4,
                chunk_shape: None,
            },
        ];

        let err = compute_record_stride(&vars).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn record_stride_rejects_sum_overflow() {
        let vars = vec![
            NcVariable {
                name: "a".to_string(),
                dimensions: vec![],
                dtype: NcType::Byte,
                attributes: vec![],
                data_offset: 0,
                _data_size: 0,
                is_record_var: true,
                record_size: u64::MAX - 7,
                chunk_shape: None,
            },
            NcVariable {
                name: "b".to_string(),
                dimensions: vec![],
                dtype: NcType::Byte,
                attributes: vec![],
                data_offset: 0,
                _data_size: 0,
                is_record_var: true,
                record_size: 8,
                chunk_shape: None,
            },
        ];

        let err = compute_record_stride(&vars).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn record_variable_reads_all_records() {
        // Single record variable "temp" with shape [time, x] where x=2.
        // 3 records, each with 2 floats = 8 bytes per record.
        // Record stride = 8 (only one record var, already 4-aligned).
        let mut file_data = vec![0u8; 200];
        let base = 100usize;
        let record_values: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        for (rec, vals) in record_values.iter().enumerate() {
            for (i, &v) in vals.iter().enumerate() {
                let offset = base + rec * 8 + i * 4;
                file_data[offset..offset + 4].copy_from_slice(&v.to_be_bytes());
            }
        }

        let var = NcVariable {
            name: "temp".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "time".to_string(),
                    size: 0, // unlimited
                    is_unlimited: true,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 100,
            _data_size: 0,
            is_record_var: true,
            record_size: 8,
            chunk_shape: None,
        };

        let arr: ArrayD<f32> = read_record_variable(&file_data, &var, 3, 8).unwrap();
        assert_eq!(arr.shape(), &[3, 2]);
        assert_eq!(arr[[0, 0]], 1.0);
        assert_eq!(arr[[0, 1]], 2.0);
        assert_eq!(arr[[1, 0]], 3.0);
        assert_eq!(arr[[2, 1]], 6.0);
    }

    #[test]
    fn record_variable_into_copies_values() {
        let mut file_data = vec![0u8; 200];
        let base = 100usize;
        let record_values: Vec<Vec<f32>> = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        for (rec, vals) in record_values.iter().enumerate() {
            for (i, &v) in vals.iter().enumerate() {
                let offset = base + rec * 8 + i * 4;
                file_data[offset..offset + 4].copy_from_slice(&v.to_be_bytes());
            }
        }

        let var = NcVariable {
            name: "temp".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "time".to_string(),
                    size: 0,
                    is_unlimited: true,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 100,
            _data_size: 0,
            is_record_var: true,
            record_size: 8,
            chunk_shape: None,
        };

        let mut dst = [0.0f32; 6];
        read_record_variable_into(&file_data, &var, 3, 8, &mut dst).unwrap();
        assert_eq!(dst, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn read_record_variable_into_rejects_wrong_destination_len() {
        let var = NcVariable {
            name: "temp".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "time".to_string(),
                    size: 0,
                    is_unlimited: true,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: true,
            record_size: 8,
            chunk_shape: None,
        };

        let mut dst = [0.0f32; 5];
        let err = read_record_variable_into(&[0; 24], &var, 3, 8, &mut dst).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn read_non_record_variable_rejects_element_count_overflow() {
        let var = NcVariable {
            name: "huge".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "y".to_string(),
                    size: u64::MAX,
                    is_unlimited: false,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        };

        let err = read_non_record_variable::<f32>(&[], &var).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn read_record_variable_rejects_elements_per_record_overflow() {
        let var = NcVariable {
            name: "huge_record".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "time".to_string(),
                    size: 0,
                    is_unlimited: true,
                },
                NcDimension {
                    name: "y".to_string(),
                    size: usize::MAX as u64,
                    is_unlimited: false,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: true,
            record_size: 4,
            chunk_shape: None,
        };

        let err = read_record_variable::<f32>(&[], &var, 1, 4).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }

    #[test]
    fn read_record_variable_rejects_record_offset_overflow() {
        let var = NcVariable {
            name: "huge_record".to_string(),
            dimensions: vec![
                NcDimension {
                    name: "time".to_string(),
                    size: 0,
                    is_unlimited: true,
                },
                NcDimension {
                    name: "x".to_string(),
                    size: 1,
                    is_unlimited: false,
                },
            ],
            dtype: NcType::Float,
            attributes: vec![],
            data_offset: u64::MAX,
            _data_size: 0,
            is_record_var: true,
            record_size: 4,
            chunk_shape: None,
        };

        let err = read_record_variable::<f32>(&[], &var, 1, 4).unwrap_err();
        assert!(matches!(err, Error::InvalidData(_)));
    }
}
