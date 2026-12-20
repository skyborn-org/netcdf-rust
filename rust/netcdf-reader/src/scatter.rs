//! Pure-Rust strided scatter, vectorized bucket scatter, and in-place axis
//! reversal kernels kept in `netcdf-reader` so they always compile at
//! `opt-level = 3` even when Python FFI glue crates are tuned for size.

use std::mem::MaybeUninit;

use ndarray::{ArrayD, Axis};

use crate::{Error, Result};

/// Compute row-major (C-order) element strides for `shape`.
pub fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

/// Reverse `axis` of `arr` in place with zero heap allocation.
pub fn reverse_axis_in_place<T>(arr: &mut ArrayD<T>, axis: usize) {
    let len = arr.shape()[axis];
    if len <= 1 {
        return;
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

/// Scatter elements from a contiguous `slab` slice into a contiguous `out`
/// slice according to precomputed per-axis output and local coordinate maps.
#[expect(
    clippy::too_many_arguments,
    reason = "internal recursive flat-stride scatter"
)]
pub fn scatter_slab_strided<T: Clone>(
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

/// Scatter one bucket of vectorized points between contiguous row-major slices.
///
/// `slice_axes_meta` holds `(slab_axis, out_axis, len, reversed)` for each
/// sliced (non-vectorized) axis.
#[expect(
    clippy::too_many_arguments,
    reason = "passes precomputed bucket metadata without allocating wrapper structs"
)]
pub fn scatter_vectorized_bucket_strided<T: Clone>(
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
    let vec_rank = vec_strides.len();
    let mut slice_offsets: Vec<(usize, usize)> = Vec::with_capacity(slice_total);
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
        for &(s_off, o_off) in &slice_offsets {
            out_slice[out_pt_base + o_off] = slab_slice[slab_pt_base + s_off].clone();
        }
    }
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

/// Fill mapped slices along `out_c_ax` with `value` in an uninitialized buffer.
pub fn fill_mapped_slots<T: Copy>(
    out: &mut [MaybeUninit<T>],
    out_shape: &[usize],
    out_strides: &[usize],
    out_c_ax: usize,
    out_map: &[usize],
    value: T,
) {
    let outer_count = out_shape[..out_c_ax]
        .iter()
        .copied()
        .product::<usize>()
        .max(1);
    let inner_len = out_strides[out_c_ax];
    let outer_stride = out_shape[out_c_ax].saturating_mul(inner_len);
    for outer in 0..outer_count {
        let base = outer.saturating_mul(outer_stride);
        for &out_pos in out_map {
            let start = base.saturating_add(out_pos.saturating_mul(inner_len));
            out[start..start + inner_len].fill(MaybeUninit::new(value));
        }
    }
}

/// Copy a contiguous decoded piece into disjoint mapped positions of a raw
/// byte output allocation.
///
/// # Safety
///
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
    let elem_bytes = std::mem::size_of::<T>();
    let src_slice = piece
        .as_slice_memory_order()
        .ok_or_else(|| Error::InvalidData("decoded piece is not contiguous".to_string()))?;
    let Some(c_ax) = out_c_ax else {
        let byte_len = src_slice
            .len()
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::InvalidData("piece byte count overflows usize".to_string()))?;
        if byte_len > out_byte_len {
            return Err(Error::InvalidData(
                "piece scatter exceeds output buffer".to_string(),
            ));
        }
        // SAFETY: caller guarantees disjoint writable output slice of `out_byte_len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src_slice.as_ptr().cast::<u8>(), out_ptr, byte_len);
        }
        return Ok(());
    };

    let piece_shape = piece.shape();
    let outer_count = piece_shape[..c_ax]
        .iter()
        .copied()
        .product::<usize>()
        .max(1);
    let inner_len = out_strides[c_ax];
    let src_outer_stride = piece_shape[c_ax].saturating_mul(inner_len);
    let dst_outer_stride = out_shape[c_ax].saturating_mul(inner_len);
    let inner_bytes = inner_len.checked_mul(elem_bytes).ok_or_else(|| {
        Error::InvalidData("inner scatter byte count overflows usize".to_string())
    })?;

    for outer in 0..outer_count {
        let src_base = outer.saturating_mul(src_outer_stride);
        let dst_base = outer.saturating_mul(dst_outer_stride);
        for (piece_pos, &(out_pos, _)) in mapping.iter().enumerate() {
            let src_start = src_base.saturating_add(piece_pos.saturating_mul(inner_len));
            let dst_start_bytes = dst_base
                .saturating_add(out_pos.saturating_mul(inner_len))
                .checked_mul(elem_bytes)
                .ok_or_else(|| {
                    Error::InvalidData("scatter dst offset overflows usize".to_string())
                })?;
            let dst_end = dst_start_bytes
                .checked_add(inner_bytes)
                .ok_or_else(|| Error::InvalidData("scatter dst end overflows usize".to_string()))?;
            if dst_end > out_byte_len || src_start + inner_len > src_slice.len() {
                return Err(Error::InvalidData(
                    "piece scatter out of bounds".to_string(),
                ));
            }
            // SAFETY: distinct `out_pos` entries guarantee disjoint writes across tasks.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_slice.as_ptr().add(src_start).cast::<u8>(),
                    out_ptr.add(dst_start_bytes),
                    inner_bytes,
                );
            }
        }
    }
    Ok(())
}
