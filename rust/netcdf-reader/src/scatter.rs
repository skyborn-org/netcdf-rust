//! Pure-Rust strided scatter, vectorized bucket scatter, and in-place axis
//! reversal kernels compiled once inside `netcdf-reader` at `opt-level = 3`.
//!
//! Only the sealed set of unpadded fixed-width numeric scalar types
//! (`i8`/`u8`, `i16`/`u16`, `i32`/`u32`/`f32`, `i64`/`u64`/`f64`) implements
//! [`ScatterScalar`] with `POD_WIDTH = Some(width)`, routing through
//! non-generic `#[inline(never)]` `MaybeUninit`-typed byte/width cores so
//! downstream crates tuned for size (such as `opt-level = "z"` FFI glue)
//! neither duplicate machine code nor downgrade inner loops to size-optimized
//! codegen. Non-POD types (`String`, `Option<NcValue>`) always run the safe
//! generic `Clone` path.

use std::mem::{needs_drop, size_of, MaybeUninit};

use ndarray::{ArrayD, Axis};
use netcdf_core::NcValue;

use crate::{Error, Result};

mod private {
    pub trait Sealed {}
}

/// Sealed trait identifying scalar element types eligible for
/// [`scatter_slab_strided`] and [`scatter_vectorized_bucket_strided`].
///
/// Only unpadded fixed-width numeric POD primitives expose `POD_WIDTH = Some(_)`.
pub trait ScatterScalar: Clone + private::Sealed {
    /// Byte width when `Self` is an unpadded numeric `Copy` primitive whose
    /// `Clone` is strictly bitwise copy, or `None` to force generic `Clone`.
    const POD_WIDTH: Option<usize>;
}

macro_rules! impl_pod_scalar {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl private::Sealed for $ty {}
            impl ScatterScalar for $ty {
                const POD_WIDTH: Option<usize> = Some(size_of::<$ty>());
            }
        )+
    };
}

impl_pod_scalar!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

impl private::Sealed for String {}
impl ScatterScalar for String {
    const POD_WIDTH: Option<usize> = None;
}

impl private::Sealed for Option<NcValue> {}
impl ScatterScalar for Option<NcValue> {
    const POD_WIDTH: Option<usize> = None;
}

/// Compute row-major (C-order) element strides for `shape`.
pub fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

/// View a slice of `T` as `&[MaybeUninit<u8>]` (sound even with padding bytes).
fn slice_as_uninit_bytes<T>(src: &[T]) -> &[MaybeUninit<u8>] {
    let byte_len = src.len().saturating_mul(size_of::<T>());
    // SAFETY: `MaybeUninit<u8>` imposes no initialization requirement (padding
    // bytes are valid), and `src` spans `src.len() * size_of::<T>()` bytes.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<MaybeUninit<u8>>(), byte_len) }
}

/// View a mutable slice of `T` as `&mut [MaybeUninit<u8>]` (sound even with padding bytes).
fn slice_as_uninit_bytes_mut<T>(dst: &mut [T]) -> &mut [MaybeUninit<u8>] {
    let byte_len = dst.len().saturating_mul(size_of::<T>());
    // SAFETY: `MaybeUninit<u8>` imposes no initialization requirement, and `dst`
    // provides exclusive access across `dst.len() * size_of::<T>()` bytes.
    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<u8>>(), byte_len) }
}

/// Non-generic contiguous in-place axis reversal compiled once at `opt-level = 3`.
#[inline(never)]
pub fn reverse_axis_in_place_bytes(
    data: &mut [MaybeUninit<u8>],
    shape: &[usize],
    elem_bytes: usize,
    axis: usize,
) {
    let len = shape[axis];
    if len <= 1 || elem_bytes == 0 || shape.contains(&0) {
        return;
    }
    let outer: usize = shape[..axis].iter().copied().product();
    let inner: usize = shape[axis + 1..].iter().copied().product();
    let row_bytes = inner.saturating_mul(elem_bytes);
    let outer_bytes = len.saturating_mul(row_bytes);
    if row_bytes == 0 || outer_bytes == 0 || outer.saturating_mul(outer_bytes) > data.len() {
        return;
    }
    for o in 0..outer {
        let base = o * outer_bytes;
        let mut lo = 0usize;
        let mut hi = len - 1;
        while lo < hi {
            let lo_off = base + lo * row_bytes;
            let hi_off = base + hi * row_bytes;
            let (left, right) = data.split_at_mut(hi_off);
            left[lo_off..lo_off + row_bytes].swap_with_slice(&mut right[..row_bytes]);
            lo += 1;
            hi -= 1;
        }
    }
}

/// Reverse `axis` of `arr` in place with zero heap allocation.
pub fn reverse_axis_in_place<T>(arr: &mut ArrayD<T>, axis: usize) {
    let len = arr.shape()[axis];
    if len <= 1 {
        return;
    }
    if !needs_drop::<T>() {
        let shape = arr.shape().to_vec();
        if let Some(slice) = arr.as_slice_mut() {
            let bytes = slice_as_uninit_bytes_mut(slice);
            reverse_axis_in_place_bytes(bytes, &shape, size_of::<T>(), axis);
            return;
        }
    }
    for mut lane in arr.lanes_mut(Axis(axis)) {
        let mut lo = 0;
        let mut hi = len - 1;
        while lo < hi {
            lane.swap(lo, hi);
            lo += 1;
            hi -= 1;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive strided slab scatter carrying strides and axis index maps"
)]
fn scatter_slab_strided_core<T: Copy>(
    slab: &[T],
    out: &mut [T],
    slab_strides: &[usize],
    out_strides: &[usize],
    axis_maps: &[Vec<usize>],
    local_lists: &[Vec<usize>],
    depth: usize,
    slab_base: usize,
    out_base: usize,
) {
    if depth == axis_maps.len() {
        out[out_base] = slab[slab_base];
        return;
    }
    let s_stride = slab_strides[depth];
    let o_stride = out_strides[depth];
    if depth + 1 == axis_maps.len() && s_stride == 1 && o_stride == 1 {
        for (&o, &l) in axis_maps[depth].iter().zip(local_lists[depth].iter()) {
            out[out_base + o] = slab[slab_base + l];
        }
        return;
    }
    for (&o, &l) in axis_maps[depth].iter().zip(local_lists[depth].iter()) {
        scatter_slab_strided_core(
            slab,
            out,
            slab_strides,
            out_strides,
            axis_maps,
            local_lists,
            depth + 1,
            slab_base + l * s_stride,
            out_base + o * o_stride,
        );
    }
}

/// Non-generic strided slab scatter compiled once for widths 1/2/4/8 at `opt-level = 3`.
///
/// Elements are typed as `MaybeUninit<W>` so copying potential padding bytes
/// never triggers undefined behavior.
///
/// # Safety
/// `slab_bytes` and `out_bytes` must be properly aligned for `elem_bytes` when
/// `elem_bytes` is `1`, `2`, `4`, or `8`, and have lengths divisible by `elem_bytes`.
#[inline(never)]
pub unsafe fn scatter_slab_strided_bytes(
    slab_bytes: &[MaybeUninit<u8>],
    out_bytes: &mut [MaybeUninit<u8>],
    elem_bytes: usize,
    slab_strides: &[usize],
    out_strides: &[usize],
    axis_maps: &[Vec<usize>],
    local_lists: &[Vec<usize>],
) -> bool {
    macro_rules! dispatch_width {
        ($w:ty) => {{
            let s_len = slab_bytes.len() / size_of::<$w>();
            let o_len = out_bytes.len() / size_of::<$w>();
            // SAFETY: caller guarantees alignment and exact byte length multiple for `$w`;
            // `MaybeUninit<$w>` permits uninitialized padding bytes.
            let s = unsafe {
                std::slice::from_raw_parts(slab_bytes.as_ptr().cast::<MaybeUninit<$w>>(), s_len)
            };
            // SAFETY: caller guarantees exclusive alignment and length multiple for `$w`;
            // `MaybeUninit<$w>` permits uninitialized padding bytes.
            let o = unsafe {
                std::slice::from_raw_parts_mut(
                    out_bytes.as_mut_ptr().cast::<MaybeUninit<$w>>(),
                    o_len,
                )
            };
            scatter_slab_strided_core(
                s,
                o,
                slab_strides,
                out_strides,
                axis_maps,
                local_lists,
                0,
                0,
                0,
            );
            true
        }};
    }
    match elem_bytes {
        1 => dispatch_width!(u8),
        2 => dispatch_width!(u16),
        4 => dispatch_width!(u32),
        8 => dispatch_width!(u64),
        _ => false,
    }
}

/// Scatter elements from a contiguous `slab` slice into a contiguous `out`
/// slice according to precomputed per-axis output and local coordinate maps.
#[expect(
    clippy::too_many_arguments,
    reason = "internal recursive flat-stride scatter"
)]
pub fn scatter_slab_strided<T: ScatterScalar>(
    slab: &[T],
    out: &mut [T],
    slab_strides: &[usize],
    out_strides: &[usize],
    axis_maps: &[Vec<usize>],
    local_lists: &[Vec<usize>],
    depth: usize,
    slab_base: usize,
    out_base: usize,
) {
    if depth == 0 && slab_base == 0 && out_base == 0 {
        if let Some(width) = T::POD_WIDTH {
            // SAFETY: `ScatterScalar` is sealed to unpadded numeric POD types whose
            // size and alignment equal the matching unsigned width primitive.
            let handled = unsafe {
                scatter_slab_strided_bytes(
                    slice_as_uninit_bytes(slab),
                    slice_as_uninit_bytes_mut(out),
                    width,
                    slab_strides,
                    out_strides,
                    axis_maps,
                    local_lists,
                )
            };
            if handled {
                return;
            }
        }
    }
    if depth == axis_maps.len() {
        out[out_base] = slab[slab_base].clone();
        return;
    }
    let s_stride = slab_strides[depth];
    let o_stride = out_strides[depth];
    if depth + 1 == axis_maps.len() && s_stride == 1 && o_stride == 1 {
        for (&o, &l) in axis_maps[depth].iter().zip(local_lists[depth].iter()) {
            out[out_base + o] = slab[slab_base + l].clone();
        }
        return;
    }
    for (&o, &l) in axis_maps[depth].iter().zip(local_lists[depth].iter()) {
        scatter_slab_strided(
            slab,
            out,
            slab_strides,
            out_strides,
            axis_maps,
            local_lists,
            depth + 1,
            slab_base + l * s_stride,
            out_base + o * o_stride,
        );
    }
}

/// Scatter elements from a possibly non-contiguous `slab` array into `out`.
pub fn scatter_slab_recursive<T: Clone>(
    slab: &ArrayD<T>,
    out: &mut ArrayD<T>,
    axis_maps: &[Vec<usize>],
    local_lists: &[Vec<usize>],
    depth: usize,
    slab_idx: &mut Vec<usize>,
    out_idx: &mut Vec<usize>,
) {
    if depth == axis_maps.len() {
        out[out_idx.as_slice()] = slab[slab_idx.as_slice()].clone();
        return;
    }
    for (&o, &l) in axis_maps[depth].iter().zip(local_lists[depth].iter()) {
        out_idx[depth] = o;
        slab_idx[depth] = l;
        scatter_slab_recursive(
            slab,
            out,
            axis_maps,
            local_lists,
            depth + 1,
            slab_idx,
            out_idx,
        );
    }
}

fn precompute_slice_offsets(
    slab_strides: &[usize],
    out_strides: &[usize],
    slice_axes_meta: &[(usize, usize, usize, bool)],
    slice_total: usize,
) -> Vec<(usize, usize)> {
    let mut slice_offsets = Vec::with_capacity(slice_total);
    for s_i in 0..slice_total {
        let mut rem_s = s_i;
        let mut s_off = 0usize;
        let mut o_off = 0usize;
        for &(ax_i, out_ax, len, rev) in slice_axes_meta {
            let coord = rem_s % len;
            rem_s /= len;
            let slab_c = if rev { len - 1 - coord } else { coord };
            s_off += slab_c * slab_strides[ax_i];
            o_off += coord * out_strides[out_ax];
        }
        slice_offsets.push((s_off, o_off));
    }
    slice_offsets
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes precomputed bucket metadata without allocating wrapper structs"
)]
fn scatter_vectorized_core<T: Clone>(
    slab_slice: &[T],
    out_slice: &mut [T],
    slab_strides: &[usize],
    out_strides: &[usize],
    vec_strides: &[usize],
    insert_pos: usize,
    vec_raw_axes: &[usize],
    vec_indices: &[&[usize]],
    vec_span_starts: &[usize],
    pts: &[usize],
    slice_offsets: &[(usize, usize)],
) {
    let vec_rank = vec_strides.len();
    for &pt in pts {
        let mut rem_pt = pt;
        let mut out_pt_base = 0usize;
        for (d, &stride) in vec_strides.iter().enumerate().take(vec_rank) {
            let coord = rem_pt / stride;
            rem_pt %= stride;
            out_pt_base += coord * out_strides[insert_pos + d];
        }
        let mut slab_pt_base = 0usize;
        for (k, &ax_i) in vec_raw_axes.iter().enumerate() {
            slab_pt_base += (vec_indices[k][pt] - vec_span_starts[k]) * slab_strides[ax_i];
        }
        for &(s_off, o_off) in slice_offsets {
            out_slice[out_pt_base + o_off] = slab_slice[slab_pt_base + s_off].clone();
        }
    }
}

/// Non-generic vectorized bucket scatter compiled once for widths 1/2/4/8 at `opt-level = 3`.
///
/// Elements are typed as `MaybeUninit<W>` so copying potential padding bytes
/// never triggers undefined behavior.
///
/// # Safety
/// Same alignment and length-multiple requirements as [`scatter_slab_strided_bytes`].
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "passes precomputed bucket metadata without allocating wrapper structs"
)]
pub unsafe fn scatter_vectorized_bucket_bytes(
    slab_bytes: &[MaybeUninit<u8>],
    out_bytes: &mut [MaybeUninit<u8>],
    elem_bytes: usize,
    slab_strides: &[usize],
    out_strides: &[usize],
    vec_strides: &[usize],
    insert_pos: usize,
    vec_raw_axes: &[usize],
    vec_indices: &[&[usize]],
    vec_span_starts: &[usize],
    pts: &[usize],
    slice_axes_meta: &[(usize, usize, usize, bool)],
    slice_total: usize,
) -> bool {
    let slice_offsets =
        precompute_slice_offsets(slab_strides, out_strides, slice_axes_meta, slice_total);
    macro_rules! dispatch_width {
        ($w:ty) => {{
            let s_len = slab_bytes.len() / size_of::<$w>();
            let o_len = out_bytes.len() / size_of::<$w>();
            // SAFETY: caller guarantees alignment and exact byte length multiple for `$w`;
            // `MaybeUninit<$w>` permits uninitialized padding bytes.
            let s = unsafe {
                std::slice::from_raw_parts(slab_bytes.as_ptr().cast::<MaybeUninit<$w>>(), s_len)
            };
            // SAFETY: caller guarantees exclusive alignment and length multiple for `$w`;
            // `MaybeUninit<$w>` permits uninitialized padding bytes.
            let o = unsafe {
                std::slice::from_raw_parts_mut(
                    out_bytes.as_mut_ptr().cast::<MaybeUninit<$w>>(),
                    o_len,
                )
            };
            scatter_vectorized_core(
                s,
                o,
                slab_strides,
                out_strides,
                vec_strides,
                insert_pos,
                vec_raw_axes,
                vec_indices,
                vec_span_starts,
                pts,
                &slice_offsets,
            );
            true
        }};
    }
    match elem_bytes {
        1 => dispatch_width!(u8),
        2 => dispatch_width!(u16),
        4 => dispatch_width!(u32),
        8 => dispatch_width!(u64),
        _ => false,
    }
}

/// Scatter one bucket of vectorized points between contiguous row-major slices.
///
/// `slice_axes_meta` holds `(slab_axis, out_axis, len, reversed)` for each
/// sliced (non-vectorized) axis.
#[expect(
    clippy::too_many_arguments,
    reason = "passes precomputed bucket metadata without allocating wrapper structs"
)]
pub fn scatter_vectorized_bucket_strided<T: ScatterScalar>(
    slab_slice: &[T],
    out_slice: &mut [T],
    slab_strides: &[usize],
    out_strides: &[usize],
    vec_strides: &[usize],
    insert_pos: usize,
    vec_raw_axes: &[usize],
    vec_indices: &[&[usize]],
    vec_span_starts: &[usize],
    pts: &[usize],
    slice_axes_meta: &[(usize, usize, usize, bool)],
    slice_total: usize,
) {
    if let Some(width) = T::POD_WIDTH {
        // SAFETY: `ScatterScalar` is sealed to unpadded numeric POD types whose
        // size and alignment equal the matching unsigned width primitive.
        let handled = unsafe {
            scatter_vectorized_bucket_bytes(
                slice_as_uninit_bytes(slab_slice),
                slice_as_uninit_bytes_mut(out_slice),
                width,
                slab_strides,
                out_strides,
                vec_strides,
                insert_pos,
                vec_raw_axes,
                vec_indices,
                vec_span_starts,
                pts,
                slice_axes_meta,
                slice_total,
            )
        };
        if handled {
            return;
        }
    }
    let slice_offsets =
        precompute_slice_offsets(slab_strides, out_strides, slice_axes_meta, slice_total);
    scatter_vectorized_core(
        slab_slice,
        out_slice,
        slab_strides,
        out_strides,
        vec_strides,
        insert_pos,
        vec_raw_axes,
        vec_indices,
        vec_span_starts,
        pts,
        &slice_offsets,
    );
}

/// Fallback vectorized bucket scatter for non-contiguous `ArrayD` buffers.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors scatter_vectorized_bucket_strided for non-contiguous buffers"
)]
pub fn scatter_vectorized_bucket_indexed<T: Clone>(
    slab: &ArrayD<T>,
    out: &mut ArrayD<T>,
    axis_count: usize,
    out_rank: usize,
    vec_strides: &[usize],
    insert_pos: usize,
    vec_raw_axes: &[usize],
    vec_indices: &[&[usize]],
    vec_span_starts: &[usize],
    pts: &[usize],
    slice_axes_meta: &[(usize, usize, usize, bool)],
    slice_total: usize,
) {
    let mut slab_idx = vec![0usize; axis_count];
    let mut out_idx = vec![0usize; out_rank];
    for &pt in pts {
        let mut rem_pt = pt;
        for (d, &stride) in vec_strides.iter().enumerate() {
            out_idx[insert_pos + d] = rem_pt / stride;
            rem_pt %= stride;
        }
        for (k, &ax_i) in vec_raw_axes.iter().enumerate() {
            slab_idx[ax_i] = vec_indices[k][pt] - vec_span_starts[k];
        }
        for s_i in 0..slice_total {
            let mut rem_s = s_i;
            for &(ax_i, out_ax, len, rev) in slice_axes_meta {
                let coord = rem_s % len;
                rem_s /= len;
                slab_idx[ax_i] = if rev { len - 1 - coord } else { coord };
                out_idx[out_ax] = coord;
            }
            out[out_idx.as_slice()] = slab[slab_idx.as_slice()].clone();
        }
    }
}

/// Non-generic mapped-slot fill compiled once at `opt-level = 3`.
#[inline(never)]
pub fn fill_mapped_slots_bytes(
    out_bytes: &mut [MaybeUninit<u8>],
    out_shape: &[usize],
    out_strides: &[usize],
    out_c_ax: usize,
    out_map: &[usize],
    fill_bytes: &[MaybeUninit<u8>],
) {
    let elem_bytes = fill_bytes.len();
    if elem_bytes == 0 || out_map.is_empty() || out_shape.contains(&0) {
        return;
    }
    let outer_count: usize = out_shape[..out_c_ax].iter().copied().product();
    if outer_count == 0 {
        return;
    }
    let inner_len = out_strides[out_c_ax];
    let inner_bytes = inner_len.saturating_mul(elem_bytes);
    if inner_bytes == 0 {
        return;
    }
    let outer_bytes = out_shape[out_c_ax].saturating_mul(inner_bytes);
    for outer in 0..outer_count {
        let base = outer.saturating_mul(outer_bytes);
        for &out_pos in out_map {
            let start = base.saturating_add(out_pos.saturating_mul(inner_bytes));
            let slot = &mut out_bytes[start..start + inner_bytes];
            for chunk in slot.chunks_exact_mut(elem_bytes) {
                chunk.copy_from_slice(fill_bytes);
            }
        }
    }
}

/// Fill mapped slices along `out_c_ax` with `value` in an uninitialized buffer.
pub fn fill_mapped_slots<T: Copy>(
    out: &mut [MaybeUninit<T>],
    out_shape: &[usize],
    out_strides: &[usize],
    out_c_ax: usize,
    out_map: &[usize],
    value: T,
) {
    let out_bytes = slice_as_uninit_bytes_mut(out);
    let fill_bytes = slice_as_uninit_bytes(std::slice::from_ref(&value));
    fill_mapped_slots_bytes(
        out_bytes,
        out_shape,
        out_strides,
        out_c_ax,
        out_map,
        fill_bytes,
    );
}

/// Non-generic piece scatter into a raw byte buffer, compiled once at `opt-level = 3`.
///
/// # Safety
/// Callers must ensure `out_ptr` is valid for writes across `out_byte_len`
/// bytes for the duration of this call, and that concurrent callers write
/// strictly disjoint coordinates.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "non-generic raw-byte scatter entrypoint"
)]
pub unsafe fn scatter_piece_bytes_into_ptr(
    src_bytes: &[MaybeUninit<u8>],
    piece_shape: &[usize],
    elem_bytes: usize,
    out_ptr: *mut u8,
    out_byte_len: usize,
    out_shape: &[usize],
    out_strides: &[usize],
    out_c_ax: Option<usize>,
    mapping: &[(usize, usize)],
) -> Result<()> {
    let Some(c_ax) = out_c_ax else {
        if src_bytes.len() > out_byte_len {
            return Err(Error::InvalidData(
                "piece scatter exceeds output buffer".to_string(),
            ));
        }
        // SAFETY: caller guarantees disjoint writable output slice of `out_byte_len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src_bytes.as_ptr().cast::<u8>(),
                out_ptr,
                src_bytes.len(),
            );
        }
        return Ok(());
    };

    if piece_shape.contains(&0) || out_shape.contains(&0) || mapping.is_empty() || elem_bytes == 0 {
        return Ok(());
    }
    let outer_count: usize = piece_shape[..c_ax].iter().copied().product();
    let inner_len = out_strides[c_ax];
    let src_outer_stride = piece_shape[c_ax].saturating_mul(inner_len);
    let dst_outer_stride = out_shape[c_ax].saturating_mul(inner_len);
    let inner_bytes = inner_len.checked_mul(elem_bytes).ok_or_else(|| {
        Error::InvalidData("inner scatter byte count overflows usize".to_string())
    })?;
    if outer_count == 0 || inner_bytes == 0 {
        return Ok(());
    }

    for outer in 0..outer_count {
        let src_base = outer.saturating_mul(src_outer_stride);
        let dst_base = outer.saturating_mul(dst_outer_stride);
        for (piece_pos, &(out_pos, _)) in mapping.iter().enumerate() {
            let src_start_bytes = src_base
                .saturating_add(piece_pos.saturating_mul(inner_len))
                .checked_mul(elem_bytes)
                .ok_or_else(|| {
                    Error::InvalidData("scatter src offset overflows usize".to_string())
                })?;
            let src_end_bytes = src_start_bytes
                .checked_add(inner_bytes)
                .ok_or_else(|| Error::InvalidData("scatter src end overflows usize".to_string()))?;
            let dst_start_bytes = dst_base
                .saturating_add(out_pos.saturating_mul(inner_len))
                .checked_mul(elem_bytes)
                .ok_or_else(|| {
                    Error::InvalidData("scatter dst offset overflows usize".to_string())
                })?;
            let dst_end = dst_start_bytes
                .checked_add(inner_bytes)
                .ok_or_else(|| Error::InvalidData("scatter dst end overflows usize".to_string()))?;
            if dst_end > out_byte_len || src_end_bytes > src_bytes.len() {
                return Err(Error::InvalidData(
                    "piece scatter out of bounds".to_string(),
                ));
            }
            // SAFETY: distinct `out_pos` entries guarantee disjoint writes across tasks.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_bytes.as_ptr().add(src_start_bytes).cast::<u8>(),
                    out_ptr.add(dst_start_bytes),
                    inner_bytes,
                );
            }
        }
    }
    Ok(())
}

/// Copy a contiguous decoded piece into disjoint mapped positions of a raw
/// byte output allocation.
///
/// # Safety
/// Callers must ensure `out_ptr` is valid for writes across `out_byte_len`
/// bytes for the duration of this call, properly aligned for `T` (or byte-copy
/// compatible), and that concurrent callers write strictly disjoint
/// coordinates.
pub unsafe fn scatter_piece_into_ptr<T: Copy>(
    piece: &ArrayD<T>,
    out_ptr: *mut u8,
    out_byte_len: usize,
    out_shape: &[usize],
    out_strides: &[usize],
    out_c_ax: Option<usize>,
    mapping: &[(usize, usize)],
) -> Result<()> {
    let src_slice = piece
        .as_slice_memory_order()
        .ok_or_else(|| Error::InvalidData("decoded piece is not contiguous".to_string()))?;
    let src_bytes = slice_as_uninit_bytes(src_slice);
    // SAFETY: forwarding caller's disjoint output write guarantee.
    unsafe {
        scatter_piece_bytes_into_ptr(
            src_bytes,
            piece.shape(),
            size_of::<T>(),
            out_ptr,
            out_byte_len,
            out_shape,
            out_strides,
            out_c_ax,
            mapping,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_length_outer_axis_is_noop_for_fill_scatter_and_reverse() {
        let mut empty_out: Vec<MaybeUninit<f64>> = Vec::new();
        fill_mapped_slots(&mut empty_out, &[0, 4, 3], &[12, 3, 1], 1, &[0, 1], 0.0);

        let mut empty_bytes: Vec<MaybeUninit<u8>> = Vec::new();
        reverse_axis_in_place_bytes(&mut empty_bytes, &[0, 4, 3], 8, 1);

        let empty_piece = ArrayD::<f64>::zeros(ndarray::IxDyn(&[0, 2, 3]));
        let mut dummy_byte = 0u8;
        // SAFETY: zero-length piece writes zero bytes.
        unsafe {
            scatter_piece_into_ptr(
                &empty_piece,
                &mut dummy_byte as *mut u8,
                0,
                &[0, 4, 3],
                &[12, 3, 1],
                Some(1),
                &[(0, 0), (1, 1)],
            )
            .unwrap();
        }
    }
}
