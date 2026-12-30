//! Cross-variable batched read planner (`read_batch` / `Batch` / `get_varn`).
//!
//! Resolves every requested hyperslab (or disjoint hyperslab list) to physical
//! file spans or chunk entries without reading payloads, deduplicates chunks
//! shared across requests, sorts and coalesces nearby byte ranges up to a
//! configurable gap threshold, bounds in-flight memory by splitting into
//! offset-ordered waves, and executes batched positional reads (`preadv` on
//! Unix file storage) with optional Rayon chunk decoding.

use std::collections::HashMap;
#[cfg(feature = "netcdf4")]
use std::collections::HashSet;
#[cfg(feature = "netcdf4")]
use std::sync::Arc;

use ndarray::{ArrayD, Axis, IxDyn};

use crate::error::{Error, Result};
use crate::types::{NcSliceInfo, NcSliceInfoElem, NcType, NcVariable};
use crate::{NcFile, NcFileInner};

#[cfg(feature = "netcdf4")]
use hdf5_reader::{
    plan_coalesced_ranges, CoalescePolicy, CoalescedGroup, DEFAULT_COALESCE_MAX_GAP_BYTES,
    DEFAULT_COALESCE_MAX_SPAN_BYTES,
};

#[cfg(not(feature = "netcdf4"))]
pub const DEFAULT_COALESCE_MAX_GAP_BYTES: u64 = 64 * 1024;
#[cfg(not(feature = "netcdf4"))]
pub const DEFAULT_COALESCE_MAX_SPAN_BYTES: u64 = 4 * 1024 * 1024;

/// Default memory ceiling for one offset-ordered batch fetch wave (64 MiB).
pub const DEFAULT_BATCH_MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// Tunable policy controlling coalescing, memory bounds, and decode parallelism
/// for [`NcFile::read_batch`] and [`Batch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchPolicy {
    /// Merge nearby ranges separated by at most this many bytes.
    pub max_gap_bytes: u64,
    /// Upper bound on one merged fetch span (a larger single item stays alone).
    pub max_coalesced_bytes: usize,
    /// Memory budget for raw fetched bytes kept live in a single wave.
    pub max_memory_bytes: usize,
    /// Maximum concurrency hint for range-backed backends.
    pub max_concurrency: usize,
    /// Decode unique HDF5 chunks in parallel via Rayon when available.
    pub use_parallel_decode: bool,
}

impl Default for BatchPolicy {
    fn default() -> Self {
        Self {
            max_gap_bytes: DEFAULT_COALESCE_MAX_GAP_BYTES,
            max_coalesced_bytes: usize::try_from(DEFAULT_COALESCE_MAX_SPAN_BYTES)
                .unwrap_or(usize::MAX),
            max_memory_bytes: DEFAULT_BATCH_MAX_MEMORY_BYTES,
            max_concurrency: 8,
            use_parallel_decode: true,
        }
    }
}

/// Identifier returned by [`Batch::post_get`] corresponding to the index in
/// the output vector returned by [`Batch::wait_all`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub usize);

/// Selection attached to one [`ReadRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchSelection {
    /// Read the entire variable.
    Full,
    /// Read one hyperslab (with optional output axes reversed for negative strides).
    Slice {
        selection: NcSliceInfo,
        flip_axes: Vec<usize>,
    },
    /// Read a list of disjoint hyperslabs (`ncmpi_get_varn` semantics).
    MultiSlice(Vec<(NcSliceInfo, Vec<usize>)>),
}

/// One queued variable read request inside a batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadRequest {
    pub variable: String,
    pub selection: BatchSelection,
}

impl ReadRequest {
    /// Read the full extent of `variable`.
    pub fn full(variable: impl Into<String>) -> Self {
        Self {
            variable: variable.into(),
            selection: BatchSelection::Full,
        }
    }

    /// Read a single hyperslab from `variable`.
    pub fn slice(variable: impl Into<String>, selection: NcSliceInfo) -> Self {
        Self {
            variable: variable.into(),
            selection: BatchSelection::Slice {
                selection,
                flip_axes: Vec::new(),
            },
        }
    }

    /// Read a single hyperslab and reverse each axis in `flip_axes`.
    pub fn slice_flipped(
        variable: impl Into<String>,
        selection: NcSliceInfo,
        flip_axes: Vec<usize>,
    ) -> Self {
        Self {
            variable: variable.into(),
            selection: BatchSelection::Slice {
                selection,
                flip_axes,
            },
        }
    }

    /// Read multiple disjoint hyperslabs from `variable` (`get_varn`).
    pub fn varn(variable: impl Into<String>, selections: Vec<NcSliceInfo>) -> Self {
        Self {
            variable: variable.into(),
            selection: BatchSelection::MultiSlice(
                selections.into_iter().map(|s| (s, Vec::new())).collect(),
            ),
        }
    }

    /// Read multiple disjoint hyperslabs with per-selection negative-stride axis flips.
    pub fn varn_flipped(
        variable: impl Into<String>,
        selections: Vec<(NcSliceInfo, Vec<usize>)>,
    ) -> Self {
        Self {
            variable: variable.into(),
            selection: BatchSelection::MultiSlice(selections),
        }
    }
}

/// Typed array payload returned per request from [`NcFile::read_batch`].
#[derive(Debug, Clone)]
pub enum BatchValue {
    Byte(ArrayD<i8>),
    UByte(ArrayD<u8>),
    Char(ArrayD<u8>),
    Short(ArrayD<i16>),
    UShort(ArrayD<u16>),
    Int(ArrayD<i32>),
    UInt(ArrayD<u32>),
    Int64(ArrayD<i64>),
    UInt64(ArrayD<u64>),
    Float(ArrayD<f32>),
    Double(ArrayD<f64>),
    /// Results of a [`BatchSelection::MultiSlice`] (`get_varn`) request, in order.
    Multi(Vec<BatchValue>),
}

/// Non-blocking-style builder (`ncmpi_iget_*` + `ncmpi_wait_all` semantics).
pub struct Batch<'f> {
    file: &'f NcFile,
    requests: Vec<ReadRequest>,
    policy: BatchPolicy,
}

impl<'f> Batch<'f> {
    pub(crate) fn new(file: &'f NcFile) -> Self {
        Self {
            file,
            requests: Vec::new(),
            policy: BatchPolicy::default(),
        }
    }

    /// Override the coalescing, memory-budget, and decode policy.
    pub fn with_policy(mut self, policy: BatchPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Queue a [`ReadRequest`] and return its [`RequestId`].
    pub fn post(&mut self, request: ReadRequest) -> RequestId {
        let id = RequestId(self.requests.len());
        self.requests.push(request);
        id
    }

    /// Queue a variable read with a [`BatchSelection`].
    pub fn post_get(
        &mut self,
        variable: impl Into<String>,
        selection: BatchSelection,
    ) -> RequestId {
        self.post(ReadRequest {
            variable: variable.into(),
            selection,
        })
    }

    /// Queue a full-variable read.
    pub fn post_get_full(&mut self, variable: impl Into<String>) -> RequestId {
        self.post(ReadRequest::full(variable))
    }

    /// Queue a multi-hyperslab (`get_varn`) read.
    pub fn post_get_varn(
        &mut self,
        variable: impl Into<String>,
        selections: Vec<NcSliceInfo>,
    ) -> RequestId {
        self.post(ReadRequest::varn(variable, selections))
    }

    /// Execute all queued requests as one planned batch, failing on first error.
    pub fn wait_all(self) -> Result<Vec<BatchValue>> {
        self.file.read_batch(&self.requests, self.policy)
    }

    /// Execute all queued requests while preserving per-request errors.
    pub fn wait_all_collect(self) -> Vec<Result<BatchValue>> {
        self.file.read_batch_collect(&self.requests, self.policy)
    }
}

/// Resolved 1-D positive-step slice specification `(start, step, count)`.
#[derive(Debug, Clone, Copy)]
struct ResolvedAxis {
    start: u64,
    step: u64,
    count: usize,
    indexed: bool,
}

#[derive(Debug, Clone)]
struct LeafRequest {
    req_idx: usize,
    sub_idx: Option<usize>,
    variable: String,
    selection: NcSliceInfo,
    flip_axes: Vec<usize>,
    is_full: bool,
}

fn flatten_requests(requests: &[ReadRequest]) -> Vec<LeafRequest> {
    let mut leaves = Vec::new();
    for (req_idx, req) in requests.iter().enumerate() {
        match &req.selection {
            BatchSelection::Full => leaves.push(LeafRequest {
                req_idx,
                sub_idx: None,
                variable: req.variable.clone(),
                selection: NcSliceInfo {
                    selections: Vec::new(),
                },
                flip_axes: Vec::new(),
                is_full: true,
            }),
            BatchSelection::Slice {
                selection,
                flip_axes,
            } => leaves.push(LeafRequest {
                req_idx,
                sub_idx: None,
                variable: req.variable.clone(),
                selection: selection.clone(),
                flip_axes: flip_axes.clone(),
                is_full: false,
            }),
            BatchSelection::MultiSlice(items) => {
                for (sub_idx, (selection, flip_axes)) in items.iter().enumerate() {
                    leaves.push(LeafRequest {
                        req_idx,
                        sub_idx: Some(sub_idx),
                        variable: req.variable.clone(),
                        selection: selection.clone(),
                        flip_axes: flip_axes.clone(),
                        is_full: false,
                    });
                }
            }
        }
    }
    leaves
}

fn resolve_axes(
    shape: &[u64],
    selection: &NcSliceInfo,
    is_full: bool,
) -> Result<(Vec<ResolvedAxis>, Vec<usize>)> {
    if is_full {
        let mut axes = Vec::with_capacity(shape.len());
        let mut out_shape = Vec::with_capacity(shape.len());
        for &dim in shape {
            let count = usize::try_from(dim)
                .map_err(|_| Error::InvalidData("dimension length exceeds usize".into()))?;
            axes.push(ResolvedAxis {
                start: 0,
                step: 1,
                count,
                indexed: false,
            });
            out_shape.push(count);
        }
        return Ok((axes, out_shape));
    }
    if selection.selections.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "selection rank {} does not match variable rank {}",
            selection.selections.len(),
            shape.len()
        )));
    }
    let mut axes = Vec::with_capacity(shape.len());
    let mut out_shape = Vec::new();
    for (dim_idx, (elem, &extent)) in selection.selections.iter().zip(shape).enumerate() {
        match *elem {
            NcSliceInfoElem::Index(idx) => {
                if idx >= extent {
                    return Err(Error::InvalidData(format!(
                        "slice index {idx} out of bounds for axis {dim_idx} with size {extent}"
                    )));
                }
                axes.push(ResolvedAxis {
                    start: idx,
                    step: 1,
                    count: 1,
                    indexed: true,
                });
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if step == 0 {
                    return Err(Error::InvalidData(
                        "slice step must be non-zero".to_string(),
                    ));
                }
                let actual_end = end.min(extent);
                let count_u64 = if start >= actual_end {
                    0
                } else {
                    (actual_end - start - 1) / step + 1
                };
                let count = usize::try_from(count_u64)
                    .map_err(|_| Error::InvalidData("slice extent exceeds usize".into()))?;
                axes.push(ResolvedAxis {
                    start,
                    step,
                    count,
                    indexed: false,
                });
                out_shape.push(count);
            }
        }
    }
    Ok((axes, out_shape))
}

fn flip_array_axes<T: Clone>(mut array: ArrayD<T>, flip_axes: &[usize]) -> Result<ArrayD<T>> {
    for &ax in flip_axes {
        if ax >= array.ndim() {
            return Err(Error::InvalidData(format!(
                "flip axis {ax} out of bounds for rank {}",
                array.ndim()
            )));
        }
        array.invert_axis(Axis(ax));
    }
    if !array.is_standard_layout() {
        array = array.as_standard_layout().into_owned();
    }
    Ok(array)
}

fn row_major_strides_u64(shape: &[u64]) -> Vec<u64> {
    let mut strides = vec![1u64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

fn checked_product_usize(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::InvalidData("batch output element count overflows usize".into()))
    })
}

fn flip_batch_value(value: BatchValue, flip_axes: &[usize]) -> Result<BatchValue> {
    if flip_axes.is_empty() {
        return Ok(value);
    }
    Ok(match value {
        BatchValue::Byte(a) => BatchValue::Byte(flip_array_axes(a, flip_axes)?),
        BatchValue::UByte(a) => BatchValue::UByte(flip_array_axes(a, flip_axes)?),
        BatchValue::Char(a) => BatchValue::Char(flip_array_axes(a, flip_axes)?),
        BatchValue::Short(a) => BatchValue::Short(flip_array_axes(a, flip_axes)?),
        BatchValue::UShort(a) => BatchValue::UShort(flip_array_axes(a, flip_axes)?),
        BatchValue::Int(a) => BatchValue::Int(flip_array_axes(a, flip_axes)?),
        BatchValue::UInt(a) => BatchValue::UInt(flip_array_axes(a, flip_axes)?),
        BatchValue::Int64(a) => BatchValue::Int64(flip_array_axes(a, flip_axes)?),
        BatchValue::UInt64(a) => BatchValue::UInt64(flip_array_axes(a, flip_axes)?),
        BatchValue::Float(a) => BatchValue::Float(flip_array_axes(a, flip_axes)?),
        BatchValue::Double(a) => BatchValue::Double(flip_array_axes(a, flip_axes)?),
        BatchValue::Multi(vs) => BatchValue::Multi(vs),
    })
}

fn read_leaf_fallback(file: &NcFile, leaf: &LeafRequest) -> Result<BatchValue> {
    let var = file.variable(&leaf.variable)?;
    let dtype = var.dtype.clone();
    let val = if leaf.is_full {
        match dtype {
            NcType::Byte => BatchValue::Byte(file.read_variable::<i8>(&leaf.variable)?),
            NcType::UByte => BatchValue::UByte(file.read_variable::<u8>(&leaf.variable)?),
            NcType::Char => BatchValue::Char(file.read_char_bytes(&leaf.variable)?),
            NcType::Short => BatchValue::Short(file.read_variable::<i16>(&leaf.variable)?),
            NcType::UShort => BatchValue::UShort(file.read_variable::<u16>(&leaf.variable)?),
            NcType::Int => BatchValue::Int(file.read_variable::<i32>(&leaf.variable)?),
            NcType::UInt => BatchValue::UInt(file.read_variable::<u32>(&leaf.variable)?),
            NcType::Int64 => BatchValue::Int64(file.read_variable::<i64>(&leaf.variable)?),
            NcType::UInt64 => BatchValue::UInt64(file.read_variable::<u64>(&leaf.variable)?),
            NcType::Float => BatchValue::Float(file.read_variable::<f32>(&leaf.variable)?),
            NcType::Double => BatchValue::Double(file.read_variable::<f64>(&leaf.variable)?),
            other => {
                return Err(Error::UnsupportedFeature(format!(
                    "batch read does not support datatype {other:?}"
                )));
            }
        }
    } else {
        match dtype {
            NcType::Byte => {
                BatchValue::Byte(file.read_variable_slice::<i8>(&leaf.variable, &leaf.selection)?)
            }
            NcType::UByte => {
                BatchValue::UByte(file.read_variable_slice::<u8>(&leaf.variable, &leaf.selection)?)
            }
            NcType::Char => {
                BatchValue::Char(file.read_char_slice(&leaf.variable, &leaf.selection)?)
            }
            NcType::Short => {
                BatchValue::Short(file.read_variable_slice::<i16>(&leaf.variable, &leaf.selection)?)
            }
            NcType::UShort => BatchValue::UShort(
                file.read_variable_slice::<u16>(&leaf.variable, &leaf.selection)?,
            ),
            NcType::Int => {
                BatchValue::Int(file.read_variable_slice::<i32>(&leaf.variable, &leaf.selection)?)
            }
            NcType::UInt => {
                BatchValue::UInt(file.read_variable_slice::<u32>(&leaf.variable, &leaf.selection)?)
            }
            NcType::Int64 => {
                BatchValue::Int64(file.read_variable_slice::<i64>(&leaf.variable, &leaf.selection)?)
            }
            NcType::UInt64 => BatchValue::UInt64(
                file.read_variable_slice::<u64>(&leaf.variable, &leaf.selection)?,
            ),
            NcType::Float => {
                BatchValue::Float(file.read_variable_slice::<f32>(&leaf.variable, &leaf.selection)?)
            }
            NcType::Double => BatchValue::Double(
                file.read_variable_slice::<f64>(&leaf.variable, &leaf.selection)?,
            ),
            other => {
                return Err(Error::UnsupportedFeature(format!(
                    "batch read does not support datatype {other:?}"
                )));
            }
        }
    };
    flip_batch_value(val, &leaf.flip_axes)
}

fn decode_typed_bytes(
    dtype: &NcType,
    raw: Vec<u8>,
    shape: Vec<usize>,
    big_endian: bool,
) -> Result<BatchValue> {
    macro_rules! decode_num {
        ($ty:ty, $variant:ident, $width:expr) => {{
            let count = raw.len() / $width;
            let byte_len = count * $width;
            let mut out = Vec::<$ty>::with_capacity(count);
            if byte_len > 0 {
                // SAFETY: `out.spare_capacity_mut()` has capacity for `count` elements
                // (`byte_len` bytes) and `MaybeUninit<u8>` matches byte layout.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        out.spare_capacity_mut()
                            .as_mut_ptr()
                            .cast::<std::mem::MaybeUninit<u8>>(),
                        byte_len,
                    )
                };
                let needs_swap = if big_endian {
                    cfg!(target_endian = "little")
                } else {
                    cfg!(target_endian = "big")
                };
                if needs_swap {
                    netcdf_core::byteswap::copy_swap_endian_uninit(&raw[..byte_len], dst, $width);
                } else {
                    // SAFETY: `raw[..byte_len]` has `byte_len` readable bytes and `dst`
                    // is non-overlapping and valid for writing `byte_len` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            raw.as_ptr(),
                            dst.as_mut_ptr().cast::<u8>(),
                            byte_len,
                        );
                    }
                }
                // SAFETY: all `count` elements in `out` were initialized above.
                unsafe {
                    out.set_len(count);
                }
            }
            let array = ArrayD::from_shape_vec(IxDyn(&shape), out)
                .map_err(|e| Error::InvalidData(format!("batch shape error: {e}")))?;
            Ok(BatchValue::$variant(array))
        }};
    }
    match dtype {
        NcType::Byte => {
            let count = raw.len();
            let mut out = Vec::<i8>::with_capacity(count);
            if count > 0 {
                // SAFETY: `i8` and `u8` have identical layout and `out` has capacity `count`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        raw.as_ptr(),
                        out.as_mut_ptr().cast::<u8>(),
                        count,
                    );
                    out.set_len(count);
                }
            }
            let array = ArrayD::from_shape_vec(IxDyn(&shape), out)
                .map_err(|e| Error::InvalidData(format!("batch shape error: {e}")))?;
            Ok(BatchValue::Byte(array))
        }
        NcType::UByte => {
            let array = ArrayD::from_shape_vec(IxDyn(&shape), raw)
                .map_err(|e| Error::InvalidData(format!("batch shape error: {e}")))?;
            Ok(BatchValue::UByte(array))
        }
        NcType::Char => {
            let array = ArrayD::from_shape_vec(IxDyn(&shape), raw)
                .map_err(|e| Error::InvalidData(format!("batch shape error: {e}")))?;
            Ok(BatchValue::Char(array))
        }
        NcType::Short => decode_num!(i16, Short, 2),
        NcType::UShort => decode_num!(u16, UShort, 2),
        NcType::Int => decode_num!(i32, Int, 4),
        NcType::UInt => decode_num!(u32, UInt, 4),
        NcType::Int64 => decode_num!(i64, Int64, 8),
        NcType::UInt64 => decode_num!(u64, UInt64, 8),
        NcType::Float => decode_num!(f32, Float, 4),
        NcType::Double => decode_num!(f64, Double, 8),
        other => Err(Error::UnsupportedFeature(format!(
            "batch read does not support datatype {other:?}"
        ))),
    }
}

/// Scatter one decoded contiguous byte chunk into a leaf output byte buffer.
fn scatter_chunk_into_output(
    chunk_bytes: &[u8],
    chunk_origin: &[u64],
    chunk_shape: &[u64],
    axes: &[ResolvedAxis],
    out_shape: &[usize],
    elem_size: usize,
    out_buf: &mut [u8],
) {
    let ndim = axes.len();
    if ndim == 0 {
        let len = elem_size.min(chunk_bytes.len()).min(out_buf.len());
        out_buf[..len].copy_from_slice(&chunk_bytes[..len]);
        return;
    }
    let chunk_strides = row_major_strides_u64(chunk_shape);
    let mut out_strides = vec![1usize; out_shape.len()];
    let mut out_dim_idx = 0usize;
    let mut out_strides_full = vec![0usize; ndim];
    for d in (0..out_shape.len().saturating_sub(1)).rev() {
        out_strides[d] = out_strides[d + 1].saturating_mul(out_shape[d + 1]);
    }
    for d in 0..ndim {
        if !axes[d].indexed {
            out_strides_full[d] = out_strides[out_dim_idx];
            out_dim_idx += 1;
        }
    }

    // Intersect each axis with [chunk_origin[d], chunk_origin[d] + chunk_shape[d]).
    let mut ranges: Vec<(usize, usize, u64)> = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let ax = axes[d];
        if ax.count == 0 {
            return;
        }
        let c_start = chunk_origin[d];
        let c_end = c_start.saturating_add(chunk_shape[d]);
        let first_sel = if ax.start >= c_start {
            0usize
        } else {
            let delta = c_start - ax.start;
            let skip = delta.div_ceil(ax.step);
            match usize::try_from(skip) {
                Ok(s) if s < ax.count => s,
                _ => return,
            }
        };
        let last_excl = {
            let cur = ax
                .start
                .saturating_add((first_sel as u64).saturating_mul(ax.step));
            if cur >= c_end {
                return;
            }
            let max_steps = (c_end - 1 - cur) / ax.step + 1;
            let count_u64 = (ax.count - first_sel) as u64;
            first_sel + max_steps.min(count_u64) as usize
        };
        ranges.push((first_sel, last_excl, ax.start.saturating_sub(c_start)));
    }

    // Iterate over outer dims and copy inner dim runs.
    let inner_dim = ndim - 1;
    let inner_step = axes[inner_dim].step;
    let (in_lo, in_hi, _) = ranges[inner_dim];
    let inner_contiguous = inner_step == 1 && !axes[inner_dim].indexed;

    let mut cur = vec![0usize; ndim];
    for (d, &(lo, _, _)) in ranges.iter().enumerate() {
        cur[d] = lo;
    }

    loop {
        let mut src_elem = 0u64;
        let mut dst_elem = 0usize;
        for d in 0..inner_dim {
            let rel = axes[d]
                .start
                .saturating_add((cur[d] as u64).saturating_mul(axes[d].step))
                .saturating_sub(chunk_origin[d]);
            src_elem = src_elem.saturating_add(rel.saturating_mul(chunk_strides[d]));
            dst_elem = dst_elem.saturating_add(cur[d].saturating_mul(out_strides_full[d]));
        }
        if inner_contiguous {
            let rel_in = axes[inner_dim]
                .start
                .saturating_add(in_lo as u64)
                .saturating_sub(chunk_origin[inner_dim]);
            let s0 = (src_elem.saturating_add(rel_in) as usize).saturating_mul(elem_size);
            let d0 = dst_elem.saturating_add(in_lo).saturating_mul(elem_size);
            let nbytes = (in_hi - in_lo).saturating_mul(elem_size);
            if s0.saturating_add(nbytes) <= chunk_bytes.len()
                && d0.saturating_add(nbytes) <= out_buf.len()
            {
                out_buf[d0..d0 + nbytes].copy_from_slice(&chunk_bytes[s0..s0 + nbytes]);
            }
        } else {
            for k in in_lo..in_hi {
                let rel_in = axes[inner_dim]
                    .start
                    .saturating_add((k as u64).saturating_mul(inner_step))
                    .saturating_sub(chunk_origin[inner_dim]);
                let s0 = (src_elem.saturating_add(rel_in) as usize).saturating_mul(elem_size);
                let d_idx = if axes[inner_dim].indexed {
                    dst_elem
                } else {
                    dst_elem.saturating_add(k.saturating_mul(out_strides_full[inner_dim]))
                };
                let d0 = d_idx.saturating_mul(elem_size);
                if s0.saturating_add(elem_size) <= chunk_bytes.len()
                    && d0.saturating_add(elem_size) <= out_buf.len()
                {
                    out_buf[d0..d0 + elem_size].copy_from_slice(&chunk_bytes[s0..s0 + elem_size]);
                }
            }
        }

        // Increment outer coordinates.
        let mut advance = inner_dim;
        let mut done = false;
        loop {
            if advance == 0 {
                done = true;
                break;
            }
            advance -= 1;
            cur[advance] += 1;
            if cur[advance] < ranges[advance].1 {
                break;
            }
            cur[advance] = ranges[advance].0;
        }
        if done {
            break;
        }
    }
}

#[cfg(not(feature = "netcdf4"))]
struct CoalescedSlice {
    request_index: usize,
    rel_offset: usize,
    len: usize,
}

#[cfg(not(feature = "netcdf4"))]
struct CoalescedGroup {
    fetch_offset: u64,
    fetch_len: usize,
    slices: Vec<CoalescedSlice>,
}

#[cfg(not(feature = "netcdf4"))]
struct CoalescePolicy {
    max_gap_bytes: u64,
    max_coalesced_bytes: usize,
    max_concurrency: usize,
}

#[cfg(not(feature = "netcdf4"))]
fn plan_coalesced_ranges(
    ranges: &[(u64, usize)],
    total_len: u64,
    policy: CoalescePolicy,
) -> Result<Vec<CoalescedGroup>> {
    let _ = (
        total_len,
        policy.max_gap_bytes,
        policy.max_coalesced_bytes,
        policy.max_concurrency,
    );
    Ok(ranges
        .iter()
        .enumerate()
        .filter(|(_, (_, len))| *len > 0)
        .map(|(idx, &(off, len))| CoalescedGroup {
            fetch_offset: off,
            fetch_len: len,
            slices: vec![CoalescedSlice {
                request_index: idx,
                rel_offset: 0,
                len,
            }],
        })
        .collect())
}

fn split_groups_into_waves(
    groups: Vec<CoalescedGroup>,
    max_memory_bytes: usize,
) -> Vec<Vec<CoalescedGroup>> {
    let budget = max_memory_bytes.max(1);
    let mut waves = Vec::new();
    let mut current = Vec::new();
    let mut used = 0usize;
    for g in groups {
        if !current.is_empty() && used.saturating_add(g.fetch_len) > budget {
            waves.push(std::mem::take(&mut current));
            used = 0;
        }
        used = used.saturating_add(g.fetch_len);
        current.push(g);
    }
    if !current.is_empty() {
        waves.push(current);
    }
    waves
}

#[cfg(feature = "netcdf4")]
fn expected_intersecting_chunk_count(axes: &[ResolvedAxis], chunk_shape: &[u64]) -> Option<usize> {
    let mut count = 1usize;
    for (ax, &cd) in axes.iter().zip(chunk_shape.iter()) {
        if ax.count == 0 || cd == 0 {
            return Some(0);
        }
        let c_first = ax.start / cd;
        let last_elem = ax
            .start
            .saturating_add(((ax.count - 1) as u64).saturating_mul(ax.step));
        let c_last = last_elem / cd;
        let axis_chunks = if ax.step >= cd {
            ax.count
        } else {
            let mut hits = 0usize;
            for c in c_first..=c_last {
                let c_start = c.saturating_mul(cd);
                let c_end = c_start.saturating_add(cd);
                let first_sel = if ax.start >= c_start {
                    0u64
                } else {
                    (c_start - ax.start).div_ceil(ax.step)
                };
                if first_sel < ax.count as u64 {
                    let elem = ax.start.saturating_add(first_sel.saturating_mul(ax.step));
                    if elem < c_end {
                        hits += 1;
                    }
                }
            }
            hits
        };
        count = count.checked_mul(axis_chunks)?;
    }
    Some(count)
}

#[cfg(feature = "netcdf4")]
fn is_batch_numeric_dtype(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
            | NcType::Float
            | NcType::Double
    )
}

struct ClassicSpanItem {
    leaf_idx: usize,
    rec_origin: u64,
    dst_slot: usize,
}

enum ClassicDirectBuf {
    Byte(Vec<i8>),
    UByte(Vec<u8>),
    Char(Vec<u8>),
    Short(Vec<i16>),
    UShort(Vec<u16>),
    Int(Vec<i32>),
    UInt(Vec<u32>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
    Float(Vec<f32>),
    Double(Vec<f64>),
}

fn alloc_zeroed_checked(bytes: usize, max_read_bytes: usize, label: &str) -> Result<Vec<u8>> {
    if bytes > max_read_bytes {
        return Err(Error::InvalidData(format!(
            "{label} ({bytes} bytes) exceeds max_read_bytes ({max_read_bytes})"
        )));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(bytes)
        .map_err(|_| Error::InvalidData(format!("failed to allocate {bytes} bytes for {label}")))?;
    buf.resize(bytes, 0);
    Ok(buf)
}

fn reserve_batch_output_bytes(
    total_elems: usize,
    elem_size: usize,
    reserved_out_bytes: &mut usize,
    max_read_bytes: usize,
) -> Result<usize> {
    let out_bytes = total_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidData("batch output byte count overflows usize".into()))?;
    if out_bytes > max_read_bytes {
        return Err(Error::InvalidData(format!(
            "batch output ({out_bytes} bytes) exceeds max_read_bytes ({max_read_bytes})"
        )));
    }
    let next_reserved = reserved_out_bytes
        .checked_add(out_bytes)
        .ok_or_else(|| Error::InvalidData("batch cumulative output size overflows usize".into()))?;
    if next_reserved > max_read_bytes {
        return Err(Error::InvalidData(format!(
            "batch cumulative output ({next_reserved} bytes) exceeds max_read_bytes ({max_read_bytes})"
        )));
    }
    *reserved_out_bytes = next_reserved;
    Ok(out_bytes)
}

impl ClassicDirectBuf {
    fn new(dtype: &NcType, total_elems: usize) -> Result<Option<Self>> {
        macro_rules! alloc_vec {
            ($variant:ident, $init:expr) => {{
                let mut v = Vec::new();
                v.try_reserve_exact(total_elems).map_err(|_| {
                    Error::InvalidData(format!(
                        "failed to allocate {total_elems} elements for classic batch output"
                    ))
                })?;
                v.resize(total_elems, $init);
                Self::$variant(v)
            }};
        }
        Ok(Some(match dtype {
            NcType::Byte => alloc_vec!(Byte, 0),
            NcType::UByte => alloc_vec!(UByte, 0),
            NcType::Char => alloc_vec!(Char, 0),
            NcType::Short => alloc_vec!(Short, 0),
            NcType::UShort => alloc_vec!(UShort, 0),
            NcType::Int => alloc_vec!(Int, 0),
            NcType::UInt => alloc_vec!(UInt, 0),
            NcType::Int64 => alloc_vec!(Int64, 0),
            NcType::UInt64 => alloc_vec!(UInt64, 0),
            NcType::Float => alloc_vec!(Float, 0.0),
            NcType::Double => alloc_vec!(Double, 0.0),
            _ => return Ok(None),
        }))
    }

    fn write_be_at(&mut self, elem_offset: usize, count: usize, raw: &[u8]) {
        macro_rules! decode_at {
            ($vec:expr, $ty:ty, $width:expr) => {{
                let dst = &mut $vec[elem_offset..elem_offset + count];
                let byte_len = count.saturating_mul($width);
                if byte_len > 0 && raw.len() >= byte_len {
                    // SAFETY: `$ty` is a primitive numeric scalar with no padding, and `dst`
                    // contains `count` initialized elements (`byte_len` bytes).
                    let dst_bytes = unsafe {
                        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), byte_len)
                    };
                    netcdf_core::byteswap::copy_be_to_native(&raw[..byte_len], dst_bytes, $width);
                }
            }};
        }
        match self {
            Self::Byte(v) => {
                if count > 0 {
                    // SAFETY: `i8` and `u8` have identical layout and `raw` has at least `count` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            raw.as_ptr(),
                            v[elem_offset..elem_offset + count]
                                .as_mut_ptr()
                                .cast::<u8>(),
                            count,
                        );
                    }
                }
            }
            Self::UByte(v) | Self::Char(v) => {
                v[elem_offset..elem_offset + count].copy_from_slice(&raw[..count]);
            }
            Self::Short(v) => decode_at!(v, i16, 2),
            Self::UShort(v) => decode_at!(v, u16, 2),
            Self::Int(v) => decode_at!(v, i32, 4),
            Self::UInt(v) => decode_at!(v, u32, 4),
            Self::Int64(v) => decode_at!(v, i64, 8),
            Self::UInt64(v) => decode_at!(v, u64, 8),
            Self::Float(v) => decode_at!(v, f32, 4),
            Self::Double(v) => decode_at!(v, f64, 8),
        }
    }

    fn into_batch_value(self, shape: Vec<usize>) -> Result<BatchValue> {
        macro_rules! wrap {
            ($v:expr, $variant:ident) => {{
                let arr = ArrayD::from_shape_vec(IxDyn(&shape), $v)
                    .map_err(|e| Error::InvalidData(format!("batch shape error: {e}")))?;
                Ok(BatchValue::$variant(arr))
            }};
        }
        match self {
            Self::Byte(v) => wrap!(v, Byte),
            Self::UByte(v) => wrap!(v, UByte),
            Self::Char(v) => wrap!(v, Char),
            Self::Short(v) => wrap!(v, Short),
            Self::UShort(v) => wrap!(v, UShort),
            Self::Int(v) => wrap!(v, Int),
            Self::UInt(v) => wrap!(v, UInt),
            Self::Int64(v) => wrap!(v, Int64),
            Self::UInt64(v) => wrap!(v, UInt64),
            Self::Float(v) => wrap!(v, Float),
            Self::Double(v) => wrap!(v, Double),
        }
    }
}

fn axes_are_full_contiguous(axes: &[ResolvedAxis], shape: &[u64], skip_first: bool) -> bool {
    let start = usize::from(skip_first);
    if start > axes.len() || axes.len() != shape.len() {
        return false;
    }
    axes[start..]
        .iter()
        .zip(&shape[start..])
        .all(|(ax, &dim)| !ax.indexed && ax.start == 0 && ax.step == 1 && ax.count as u64 == dim)
}

fn execute_classic_batch(
    classic: &crate::classic::ClassicFile,
    file: &NcFile,
    leaves: &[LeafRequest],
    policy: BatchPolicy,
) -> Result<Vec<BatchValue>> {
    struct LeafState<'a> {
        var: &'a NcVariable,
        axes: Vec<ResolvedAxis>,
        out_shape: Vec<usize>,
        elem_size: usize,
        slot_elems: usize,
        direct_buf: Option<ClassicDirectBuf>,
        out_buf: Vec<u8>,
        fallback: bool,
    }

    let mut states = Vec::with_capacity(leaves.len());
    let mut spans: Vec<ClassicSpanItem> = Vec::new();
    let mut ranges: Vec<(u64, usize)> = Vec::new();
    let mut reserved_out_bytes = 0usize;
    let record_stride = classic.record_stride;
    let numrecs = classic.numrecs;

    for (leaf_idx, leaf) in leaves.iter().enumerate() {
        let var = file.variable(&leaf.variable)?;
        let Ok(elem_size) = var.dtype.size() else {
            states.push(LeafState {
                var,
                axes: Vec::new(),
                out_shape: Vec::new(),
                elem_size: 0,
                slot_elems: 0,
                direct_buf: None,
                out_buf: Vec::new(),
                fallback: true,
            });
            continue;
        };
        let mut shape = var.shape();
        if var.is_record_var && !shape.is_empty() {
            shape[0] = numrecs;
        }
        let (axes, out_shape) = resolve_axes(&shape, &leaf.selection, leaf.is_full)?;
        let total_elems = checked_product_usize(&out_shape)?;
        let slot_elems = if var.is_record_var && !shape.is_empty() {
            shape[1..].iter().try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|v| acc.checked_mul(v))
            })
        } else {
            Some(total_elems)
        };
        let is_direct = total_elems == 0
            || (slot_elems.is_some()
                && axes_are_full_contiguous(&axes, &shape, var.is_record_var && !shape.is_empty()));
        let out_bytes = reserve_batch_output_bytes(
            total_elems,
            elem_size,
            &mut reserved_out_bytes,
            classic.max_read_bytes,
        )?;
        let direct_buf = if is_direct {
            ClassicDirectBuf::new(&var.dtype, total_elems)?
        } else {
            None
        };
        let out_buf = if direct_buf.is_some() {
            Vec::new()
        } else {
            alloc_zeroed_checked(out_bytes, classic.max_read_bytes, "classic batch output")?
        };
        let slot_elems = slot_elems.unwrap_or(0);

        if total_elems > 0 {
            if !var.is_record_var {
                let len = usize::try_from(var._data_size).map_err(|_| {
                    Error::InvalidData("classic variable size exceeds usize".into())
                })?;
                if len == 0 {
                    return Err(Error::InvalidData(format!(
                        "classic fixed variable '{}' byte size overflowed or is zero for {total_elems} elements",
                        var.name
                    )));
                }
                spans.push(ClassicSpanItem {
                    leaf_idx,
                    rec_origin: 0,
                    dst_slot: 0,
                });
                ranges.push((var.data_offset, len));
            } else if let Some(ax0) = axes.first() {
                let rec_len = usize::try_from(var.record_size)
                    .map_err(|_| Error::InvalidData("classic record size exceeds usize".into()))?;
                if rec_len > 0 {
                    for k in 0..ax0.count {
                        let rec = ax0
                            .start
                            .saturating_add((k as u64).saturating_mul(ax0.step));
                        let off = var
                            .data_offset
                            .checked_add(rec.checked_mul(record_stride).ok_or_else(|| {
                                Error::InvalidData("classic record offset overflow".into())
                            })?)
                            .ok_or_else(|| {
                                Error::InvalidData("classic record offset overflow".into())
                            })?;
                        spans.push(ClassicSpanItem {
                            leaf_idx,
                            rec_origin: rec,
                            dst_slot: k,
                        });
                        ranges.push((off, rec_len));
                    }
                }
            }
        }

        states.push(LeafState {
            var,
            axes,
            out_shape,
            elem_size,
            slot_elems,
            direct_buf,
            out_buf,
            fallback: false,
        });
    }

    if !ranges.is_empty() {
        let mut apply_slice = |span: &ClassicSpanItem, raw: &[u8]| {
            let st = &mut states[span.leaf_idx];
            if let Some(direct) = st.direct_buf.as_mut() {
                let elem_offset = span.dst_slot.saturating_mul(st.slot_elems);
                let need_bytes = st.slot_elems.saturating_mul(st.elem_size);
                if need_bytes <= raw.len() {
                    direct.write_be_at(elem_offset, st.slot_elems, &raw[..need_bytes]);
                    return;
                }
            }
            if st.var.is_record_var {
                let mut shape = st.var.shape();
                shape[0] = 1;
                let mut origin = vec![0u64; shape.len()];
                origin[0] = span.rec_origin;
                scatter_chunk_into_output(
                    raw,
                    &origin,
                    &shape,
                    &st.axes,
                    &st.out_shape,
                    st.elem_size,
                    &mut st.out_buf,
                );
            } else {
                let shape = st.var.shape();
                let origin = vec![0u64; shape.len()];
                scatter_chunk_into_output(
                    raw,
                    &origin,
                    &shape,
                    &st.axes,
                    &st.out_shape,
                    st.elem_size,
                    &mut st.out_buf,
                );
            }
        };

        if let Some(backing) = classic.storage.as_bytes() {
            for (span, &(off, len)) in spans.iter().zip(ranges.iter()) {
                let start = usize::try_from(off).map_err(|_| {
                    Error::InvalidData("classic byte offset exceeds platform usize".into())
                })?;
                let end = start.checked_add(len).ok_or_else(|| {
                    Error::InvalidData("classic byte range exceeds platform usize".into())
                })?;
                let raw = backing.get(start..end).ok_or(Error::UnexpectedEof {
                    offset: off,
                    needed: len as u64,
                    available: backing.len().saturating_sub(start) as u64,
                })?;
                apply_slice(span, raw);
            }
        } else {
            let coalesce = CoalescePolicy {
                max_gap_bytes: policy.max_gap_bytes,
                max_coalesced_bytes: policy.max_coalesced_bytes,
                max_concurrency: policy.max_concurrency.max(1),
            };
            let groups = plan_coalesced_ranges(&ranges, classic.storage.len(), coalesce)
                .map_err(|e| Error::InvalidData(e.to_string()))?;
            let waves = split_groups_into_waves(groups, policy.max_memory_bytes);
            let mut single_buf = Vec::new();
            let mut wave_buffers: Vec<Vec<u8>> = Vec::new();
            for wave in waves {
                if wave.len() == 1 {
                    let g = &wave[0];
                    single_buf.clear();
                    if single_buf.capacity() < g.fetch_len {
                        single_buf
                            .try_reserve_exact(g.fetch_len - single_buf.capacity())
                            .map_err(|_| {
                                Error::InvalidData(format!(
                                    "cannot allocate {} bytes for classic batch read",
                                    g.fetch_len
                                ))
                            })?;
                    }
                    if g.fetch_len > 0 {
                        let spare = single_buf
                            .spare_capacity_mut()
                            .get_mut(..g.fetch_len)
                            .ok_or_else(|| {
                                Error::InvalidData("classic batch buffer too small".into())
                            })?;
                        classic
                            .storage
                            .read_range_into_uninit(g.fetch_offset, spare)?;
                        // SAFETY: `read_range_into_uninit` filled all `g.fetch_len` bytes on `Ok(())`.
                        unsafe { single_buf.set_len(g.fetch_len) };
                    }
                    for slice in &g.slices {
                        let span = spans.get(slice.request_index).ok_or_else(|| {
                            Error::InvalidData("invalid coalesced span index".into())
                        })?;
                        let end = slice.rel_offset.checked_add(slice.len).ok_or_else(|| {
                            Error::InvalidData("coalesced slice bounds overflow".into())
                        })?;
                        let raw = single_buf.get(slice.rel_offset..end).ok_or_else(|| {
                            Error::InvalidData("coalesced slice exceeds fetched buffer".into())
                        })?;
                        apply_slice(span, raw);
                    }
                } else {
                    if wave_buffers.len() < wave.len() {
                        wave_buffers.resize_with(wave.len(), Vec::new);
                    }
                    for (b, g) in wave_buffers.iter_mut().zip(wave.iter()) {
                        b.clear();
                        if b.capacity() < g.fetch_len {
                            b.try_reserve_exact(g.fetch_len - b.capacity())
                                .map_err(|_| {
                                    Error::InvalidData(format!(
                                        "cannot allocate {} bytes for classic batch read",
                                        g.fetch_len
                                    ))
                                })?;
                        }
                        b.resize(g.fetch_len, 0);
                    }
                    let mut ops: Vec<(u64, &mut [u8])> = wave
                        .iter()
                        .zip(wave_buffers.iter_mut())
                        .map(|(g, b)| (g.fetch_offset, b.as_mut_slice()))
                        .collect();
                    classic.storage.read_ranges_into(&mut ops)?;
                    for (group, buf) in wave.iter().zip(wave_buffers.iter()) {
                        for slice in &group.slices {
                            let span = spans.get(slice.request_index).ok_or_else(|| {
                                Error::InvalidData("invalid coalesced span index".into())
                            })?;
                            let end = slice.rel_offset.checked_add(slice.len).ok_or_else(|| {
                                Error::InvalidData("coalesced slice bounds overflow".into())
                            })?;
                            let raw = buf.get(slice.rel_offset..end).ok_or_else(|| {
                                Error::InvalidData("coalesced slice exceeds fetched buffer".into())
                            })?;
                            apply_slice(span, raw);
                        }
                    }
                }
            }
        }
    }

    let mut out = Vec::with_capacity(leaves.len());
    for (st, leaf) in states.into_iter().zip(leaves.iter()) {
        if st.fallback {
            out.push(read_leaf_fallback(file, leaf)?);
        } else if let Some(direct) = st.direct_buf {
            let val = direct.into_batch_value(st.out_shape)?;
            out.push(flip_batch_value(val, &leaf.flip_axes)?);
        } else {
            let val = decode_typed_bytes(&st.var.dtype, st.out_buf, st.out_shape, true)?;
            out.push(flip_batch_value(val, &leaf.flip_axes)?);
        }
    }
    Ok(out)
}

#[cfg(feature = "netcdf4")]
fn insert_unique_leaf_chunk_coord<'a>(
    seen: &mut HashSet<&'a [u64]>,
    offsets: &'a [u64],
    variable: &str,
) -> Result<()> {
    if !seen.insert(offsets) {
        return Err(Error::InvalidData(format!(
            "duplicate chunk offsets {offsets:?} in manifest for variable '{variable}'"
        )));
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
type UncachedChunkRanges = (Vec<usize>, Vec<(u64, usize)>);

#[cfg(feature = "netcdf4")]
fn collect_uncached_chunk_ranges(
    entries: &[(bool, u64, usize, &[u64])],
) -> Result<UncachedChunkRanges> {
    let mut fetch_chunk_ids = Vec::new();
    let mut fetch_ranges = Vec::new();
    for (idx, &(is_cached, file_offset, stored_len, chunk_offsets)) in entries.iter().enumerate() {
        if !is_cached {
            if stored_len == 0 {
                return Err(Error::InvalidData(format!(
                    "allocated chunk at offsets {chunk_offsets:?} has zero stored length"
                )));
            }
            fetch_chunk_ids.push(idx);
            fetch_ranges.push((file_offset, stored_len));
        }
    }
    Ok((fetch_chunk_ids, fetch_ranges))
}

#[cfg(feature = "netcdf4")]
fn execute_nc4_batch(
    nc4: &crate::nc4::Nc4File,
    file: &NcFile,
    leaves: &[LeafRequest],
    policy: BatchPolicy,
) -> Result<Vec<BatchValue>> {
    use hdf5_reader::{ByteOrder, Dataset, ManifestLayout};

    #[derive(Clone, Hash, PartialEq, Eq)]
    struct UniqueChunkKey {
        dataset_addr: u64,
        chunk_offsets: Vec<u64>,
    }

    struct UniqueChunkPlan {
        dataset: Dataset,
        chunk_offsets: Vec<u64>,
        chunk_shape: Vec<u64>,
        elem_size: usize,
        file_offset: u64,
        stored_len: usize,
        filter_mask: u32,
        decoded: Option<Arc<Vec<u8>>>,
    }

    struct LeafPlan {
        dtype: NcType,
        big_endian: bool,
        axes: Vec<ResolvedAxis>,
        out_shape: Vec<usize>,
        elem_size: usize,
        out_buf: Vec<u8>,
        chunk_indices: Vec<usize>,
        fallback: bool,
    }

    let mut unique_map: HashMap<UniqueChunkKey, usize> = HashMap::new();
    let mut unique_chunks: Vec<UniqueChunkPlan> = Vec::new();
    let mut leaf_plans: Vec<LeafPlan> = Vec::with_capacity(leaves.len());
    let mut reserved_out_bytes = 0usize;

    for leaf in leaves {
        let var = file.variable(&leaf.variable)?;
        let Ok(elem_size) = var.dtype.size() else {
            leaf_plans.push(LeafPlan {
                dtype: var.dtype.clone(),
                big_endian: false,
                axes: Vec::new(),
                out_shape: Vec::new(),
                elem_size: 0,
                out_buf: Vec::new(),
                chunk_indices: Vec::new(),
                fallback: true,
            });
            continue;
        };
        let ds = match nc4.dataset(&leaf.variable) {
            Ok(d) => d,
            Err(_) => {
                leaf_plans.push(LeafPlan {
                    dtype: var.dtype.clone(),
                    big_endian: false,
                    axes: Vec::new(),
                    out_shape: Vec::new(),
                    elem_size,
                    out_buf: Vec::new(),
                    chunk_indices: Vec::new(),
                    fallback: true,
                });
                continue;
            }
        };
        let manifest = match ds.chunk_manifest() {
            Ok(m) => m,
            Err(_) => {
                leaf_plans.push(LeafPlan {
                    dtype: var.dtype.clone(),
                    big_endian: false,
                    axes: Vec::new(),
                    out_shape: Vec::new(),
                    elem_size,
                    out_buf: Vec::new(),
                    chunk_indices: Vec::new(),
                    fallback: true,
                });
                continue;
            }
        };
        let supported_layout = manifest.layout == ManifestLayout::Chunked
            && !ds.has_bit_layout()
            && manifest.element_size == elem_size
            && is_batch_numeric_dtype(&var.dtype)
            && matches!(
                manifest.datatype,
                hdf5_reader::Datatype::FixedPoint { .. }
                    | hdf5_reader::Datatype::FloatingPoint { .. }
            );
        if !supported_layout {
            leaf_plans.push(LeafPlan {
                dtype: var.dtype.clone(),
                big_endian: false,
                axes: Vec::new(),
                out_shape: Vec::new(),
                elem_size,
                out_buf: Vec::new(),
                chunk_indices: Vec::new(),
                fallback: true,
            });
            continue;
        }
        let big_endian = matches!(manifest.byte_order, Some(ByteOrder::BigEndian));
        let (axes, out_shape) =
            resolve_axes(&manifest.dataset_shape, &leaf.selection, leaf.is_full)?;
        let total_elems = checked_product_usize(&out_shape)?;
        let out_bytes = reserve_batch_output_bytes(
            total_elems,
            elem_size,
            &mut reserved_out_bytes,
            nc4.hdf5.max_read_bytes(),
        )?;
        let mut chunk_indices = Vec::new();
        let mut sparse_hit = false;

        if total_elems > 0 {
            // Track unique intersecting chunks to detect corrupt duplicate
            // B-tree entries and fall back cleanly on sparse/unallocated holes.
            let mut covered_chunks = 0usize;
            let mut seen_leaf_coords: HashSet<&[u64]> = HashSet::new();
            for chunk in &manifest.chunks {
                let mut intersects = true;
                for (d, ax) in axes.iter().enumerate() {
                    let c_start = chunk.offsets[d];
                    let c_end = c_start.saturating_add(manifest.chunk_shape[d]);
                    let s_start = ax.start;
                    let s_end = if ax.count == 0 {
                        ax.start
                    } else {
                        ax.start
                            .saturating_add(((ax.count - 1) as u64).saturating_mul(ax.step))
                            .saturating_add(1)
                    };
                    if s_end <= c_start || s_start >= c_end {
                        intersects = false;
                        break;
                    }
                    // Verify at least one stepped element lands inside [c_start, c_end).
                    if ax.start < c_start {
                        let skip = (c_start - ax.start).div_ceil(ax.step);
                        if skip >= ax.count as u64 {
                            intersects = false;
                            break;
                        }
                        let hit = ax.start.saturating_add(skip.saturating_mul(ax.step));
                        if hit >= c_end {
                            intersects = false;
                            break;
                        }
                    }
                }
                if !intersects {
                    continue;
                }
                insert_unique_leaf_chunk_coord(
                    &mut seen_leaf_coords,
                    chunk.offsets.as_slice(),
                    &leaf.variable,
                )?;
                covered_chunks += 1;
                let key = UniqueChunkKey {
                    dataset_addr: ds.address(),
                    chunk_offsets: chunk.offsets.clone(),
                };
                let idx = if let Some(&existing) = unique_map.get(&key) {
                    existing
                } else {
                    let stored_len =
                        ds.check_encoded_chunk_budget(chunk.length, "batch encoded chunk read")?;
                    let _ = ds.check_decoded_chunk_budget(&manifest.chunk_shape, elem_size)?;
                    let cached = ds.lookup_cached_chunk(&chunk.offsets);
                    let new_idx = unique_chunks.len();
                    unique_chunks.push(UniqueChunkPlan {
                        dataset: ds.clone(),
                        chunk_offsets: chunk.offsets.clone(),
                        chunk_shape: manifest.chunk_shape.clone(),
                        elem_size,
                        file_offset: chunk.offset,
                        stored_len,
                        filter_mask: chunk.filter_mask,
                        decoded: cached,
                    });
                    unique_map.insert(key, new_idx);
                    new_idx
                };
                chunk_indices.push(idx);
            }
            // Fall back cleanly if any intersecting chunk is sparse/unallocated so
            // dataset fill values are applied with exact fidelity.
            let expected_hits = expected_intersecting_chunk_count(&axes, &manifest.chunk_shape);
            if expected_hits != Some(covered_chunks) {
                sparse_hit = true;
            }
        }
        let out_buf = if sparse_hit {
            chunk_indices.clear();
            Vec::new()
        } else {
            nc4.hdf5.try_reserve_alloc(out_bytes)?;
            alloc_zeroed_checked(out_bytes, nc4.hdf5.max_read_bytes(), "batch output")?
        };
        leaf_plans.push(LeafPlan {
            dtype: var.dtype.clone(),
            big_endian,
            axes,
            out_shape,
            elem_size,
            out_buf,
            chunk_indices,
            fallback: sparse_hit,
        });
    }

    // Build fetch list strictly for uncached unique chunks (each chunk read & decoded at most once).
    let chunk_meta: Vec<(bool, u64, usize, &[u64])> = unique_chunks
        .iter()
        .map(|c| {
            (
                c.decoded.is_some(),
                c.file_offset,
                c.stored_len,
                c.chunk_offsets.as_slice(),
            )
        })
        .collect();
    let (fetch_chunk_ids, fetch_ranges) = collect_uncached_chunk_ranges(&chunk_meta)?;

    if !fetch_ranges.is_empty() {
        let coalesce = CoalescePolicy {
            max_gap_bytes: policy.max_gap_bytes,
            max_coalesced_bytes: policy.max_coalesced_bytes,
            max_concurrency: policy.max_concurrency.max(1),
        };
        let groups = plan_coalesced_ranges(&fetch_ranges, nc4.hdf5.storage_len(), coalesce)
            .map_err(|e| Error::InvalidData(e.to_string()))?;
        let waves = split_groups_into_waves(groups, policy.max_memory_bytes);
        let mut wave_buffers: Vec<Vec<u8>> = Vec::new();
        for wave in waves {
            if wave_buffers.len() < wave.len() {
                wave_buffers.resize_with(wave.len(), Vec::new);
            }
            for (b, g) in wave_buffers.iter_mut().zip(wave.iter()) {
                if g.fetch_len > nc4.hdf5.max_read_bytes() {
                    return Err(Error::Hdf5(hdf5_reader::error::Error::ResourceLimit(
                        format!(
                            "batch chunk span ({} bytes) exceeds max_read_bytes ({})",
                            g.fetch_len,
                            nc4.hdf5.max_read_bytes()
                        ),
                    )));
                }
                nc4.hdf5.try_reserve_alloc(g.fetch_len)?;
                b.clear();
                if b.capacity() < g.fetch_len {
                    b.try_reserve_exact(g.fetch_len - b.capacity())
                        .map_err(|_| {
                            Error::Hdf5(hdf5_reader::error::Error::ResourceLimit(format!(
                                "cannot allocate {} bytes for batch chunk read",
                                g.fetch_len
                            )))
                        })?;
                }
                b.resize(g.fetch_len, 0);
            }
            let mut ops: Vec<(u64, &mut [u8])> = wave
                .iter()
                .zip(wave_buffers.iter_mut())
                .map(|(g, b)| (g.fetch_offset, b.as_mut_slice()))
                .collect();
            nc4.hdf5.read_ranges_into(&mut ops)?;

            let mut decode_jobs: Vec<(usize, &[u8])> = Vec::new();
            for (group, buf) in wave.iter().zip(wave_buffers.iter()) {
                for slice in &group.slices {
                    let chunk_idx = *fetch_chunk_ids.get(slice.request_index).ok_or_else(|| {
                        Error::InvalidData("invalid coalesced chunk index".into())
                    })?;
                    let end = slice.rel_offset.checked_add(slice.len).ok_or_else(|| {
                        Error::InvalidData("coalesced chunk slice bounds overflow".into())
                    })?;
                    let raw = buf.get(slice.rel_offset..end).ok_or_else(|| {
                        Error::InvalidData("coalesced chunk slice exceeds fetched buffer".into())
                    })?;
                    decode_jobs.push((chunk_idx, raw));
                }
            }

            let decode_one = |&(chunk_idx, raw): &(usize, &[u8])| -> Result<(usize, Arc<Vec<u8>>)> {
                let plan = &unique_chunks[chunk_idx];
                let data = plan.dataset.decode_and_cache_raw_chunk(
                    raw,
                    &plan.chunk_offsets,
                    plan.filter_mask,
                    &plan.chunk_shape,
                    plan.elem_size,
                )?;
                Ok((chunk_idx, data))
            };

            #[cfg(feature = "rayon")]
            let decoded_results: Vec<Result<(usize, Arc<Vec<u8>>)>> =
                if policy.use_parallel_decode && decode_jobs.len() > 1 {
                    crate::parallel::par_map_indexed(decode_jobs.len(), &|pos| {
                        decode_one(&decode_jobs[pos])
                    })
                } else {
                    decode_jobs.iter().map(decode_one).collect()
                };

            #[cfg(not(feature = "rayon"))]
            let decoded_results: Vec<Result<(usize, Arc<Vec<u8>>)>> =
                decode_jobs.iter().map(decode_one).collect();

            for res in decoded_results {
                let (chunk_idx, data) = res?;
                unique_chunks[chunk_idx].decoded = Some(data);
            }
        }
    }

    let mut out = Vec::with_capacity(leaves.len());
    for (plan, leaf) in leaf_plans.into_iter().zip(leaves.iter()) {
        if plan.fallback {
            out.push(read_leaf_fallback(file, leaf)?);
            continue;
        }
        let mut out_buf = plan.out_buf;
        for chunk_idx in plan.chunk_indices {
            let chunk = &unique_chunks[chunk_idx];
            let decoded = chunk.decoded.as_ref().ok_or_else(|| {
                Error::InvalidData(format!(
                    "missing decoded payload for chunk {:?}",
                    chunk.chunk_offsets
                ))
            })?;
            scatter_chunk_into_output(
                decoded.as_slice(),
                &chunk.chunk_offsets,
                &chunk.chunk_shape,
                &plan.axes,
                &plan.out_shape,
                plan.elem_size,
                &mut out_buf,
            );
        }
        let val = decode_typed_bytes(&plan.dtype, out_buf, plan.out_shape, plan.big_endian)?;
        out.push(flip_batch_value(val, &leaf.flip_axes)?);
    }
    Ok(out)
}

fn assemble_results(
    requests: &[ReadRequest],
    leaves: &[LeafRequest],
    mut leaf_values: Vec<BatchValue>,
) -> Vec<BatchValue> {
    let mut multi_buckets: HashMap<usize, Vec<(usize, BatchValue)>> = HashMap::new();
    let mut single_slots: Vec<Option<BatchValue>> = vec![None; requests.len()];
    for (leaf, val) in leaves.iter().zip(leaf_values.drain(..)) {
        if let Some(sub) = leaf.sub_idx {
            multi_buckets
                .entry(leaf.req_idx)
                .or_default()
                .push((sub, val));
        } else {
            single_slots[leaf.req_idx] = Some(val);
        }
    }
    let mut out = Vec::with_capacity(requests.len());
    for (idx, req) in requests.iter().enumerate() {
        match req.selection {
            BatchSelection::MultiSlice(ref items) => {
                let mut entries = multi_buckets.remove(&idx).unwrap_or_default();
                entries.sort_by_key(|(sub, _)| *sub);
                debug_assert_eq!(entries.len(), items.len());
                out.push(BatchValue::Multi(
                    entries.into_iter().map(|(_, v)| v).collect(),
                ));
            }
            _ => {
                if let Some(v) = single_slots[idx].take() {
                    out.push(v);
                }
            }
        }
    }
    out
}

impl NcFile {
    /// Start building a cross-variable batched read request (`Batch::post_get` +
    /// `Batch::wait_all`).
    pub fn batch(&self) -> Batch<'_> {
        Batch::new(self)
    }

    /// Execute multiple variable/selection reads in a single offset-sorted,
    /// chunk-deduplicated, range-coalesced batch.
    pub fn read_batch(
        &self,
        requests: &[ReadRequest],
        policy: BatchPolicy,
    ) -> Result<Vec<BatchValue>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let leaves = flatten_requests(requests);
        let leaf_values = match &self.inner {
            NcFileInner::Classic(classic) => execute_classic_batch(classic, self, &leaves, policy)?,
            #[cfg(feature = "netcdf4")]
            NcFileInner::Nc4(nc4) => execute_nc4_batch(nc4, self, &leaves, policy)?,
            #[cfg(feature = "hdf4")]
            NcFileInner::Hdf4(_) => {
                let mut out = Vec::with_capacity(leaves.len());
                for leaf in &leaves {
                    out.push(read_leaf_fallback(self, leaf)?);
                }
                out
            }
        };
        Ok(assemble_results(requests, &leaves, leaf_values))
    }

    /// Execute `requests`, collecting per-request errors instead of failing the
    /// whole batch on the first bad request.
    pub fn read_batch_collect(
        &self,
        requests: &[ReadRequest],
        policy: BatchPolicy,
    ) -> Vec<Result<BatchValue>> {
        match self.read_batch(requests, policy) {
            Ok(values) => values.into_iter().map(Ok).collect(),
            Err(_) => requests
                .iter()
                .map(|req| {
                    self.read_batch(std::slice::from_ref(req), policy)
                        .and_then(|mut v| {
                            v.pop()
                                .ok_or_else(|| Error::InvalidData("empty batch result".into()))
                        })
                })
                .collect(),
        }
    }
}

#[cfg(all(test, feature = "netcdf4"))]
mod tests {
    use super::*;

    #[test]
    fn duplicate_chunk_coords_and_zero_length_chunks_fail_explicitly() {
        let mut seen = HashSet::new();
        let c0 = [0u64, 0u64];
        let c1 = [0u64, 0u64];
        insert_unique_leaf_chunk_coord(&mut seen, &c0, "v").unwrap();
        let dup = insert_unique_leaf_chunk_coord(&mut seen, &c1, "v");
        assert!(dup.is_err(), "duplicate chunk offsets must be rejected");

        let zero_err = collect_uncached_chunk_ranges(&[(false, 1024, 0, &c0)]);
        assert!(zero_err.is_err(), "zero stored_len chunk must be rejected");

        let (ids, ranges) =
            collect_uncached_chunk_ranges(&[(true, 512, 0, &c0), (false, 2048, 64, &[4, 0])])
                .unwrap();
        assert_eq!(ids, vec![1]);
        assert_eq!(ranges, vec![(2048, 64)]);
    }

    #[test]
    fn output_budget_and_classic_size_overflow_fail_explicitly() {
        let read_cap_err = reserve_batch_output_bytes(4, 8, &mut 0, 16);
        assert!(matches!(read_cap_err, Err(Error::InvalidData(_))));
        let overflow_err = reserve_batch_output_bytes(usize::MAX / 2 + 1, 4, &mut 0, usize::MAX);
        assert!(matches!(overflow_err, Err(Error::InvalidData(_))));
        let mut used = 0;
        assert_eq!(reserve_batch_output_bytes(2, 4, &mut used, 12).unwrap(), 8);
        assert!(matches!(
            reserve_batch_output_bytes(2, 4, &mut used, 12),
            Err(Error::InvalidData(_))
        ));

        // Build a minimal classic CDF-1 file with a fixed variable and test budget + _data_size=0.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"CDF\x01");
        bytes.extend_from_slice(&0u32.to_be_bytes());
        bytes.extend_from_slice(&10u32.to_be_bytes()); // NC_DIMENSION
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(b"x\0\0\0");
        bytes.extend_from_slice(&4u32.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes()); // ABSENT attrs
        bytes.extend_from_slice(&11u32.to_be_bytes()); // NC_VARIABLE
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(b"v\0\0\0");
        bytes.extend_from_slice(&1u32.to_be_bytes()); // 1 dim
        bytes.extend_from_slice(&0u32.to_be_bytes()); // dimid 0
        bytes.extend_from_slice(&0u64.to_be_bytes()); // ABSENT var attrs
        bytes.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
        bytes.extend_from_slice(&16u32.to_be_bytes());
        let off_pos = bytes.len();
        bytes.extend_from_slice(&0u32.to_be_bytes());
        let base = bytes.len() as u32;
        bytes[off_pos..off_pos + 4].copy_from_slice(&base.to_be_bytes());
        bytes.resize(bytes.len() + 16, 0);

        // BatchPolicy::max_memory_bytes bounds raw wave scratch, not caller-requested output.
        let classic = NcFile::from_bytes(&bytes).unwrap();
        let small_wave = BatchPolicy {
            max_memory_bytes: 4,
            ..BatchPolicy::default()
        };
        assert_eq!(
            classic
                .read_batch(&[ReadRequest::full("v")], small_wave)
                .unwrap()
                .len(),
            1
        );

        // OpenOptions::max_read_bytes enforces the output byte cap.
        let mut capped =
            crate::classic::ClassicFile::from_bytes(&bytes, crate::NcFormat::Classic).unwrap();
        capped.max_read_bytes = 8;
        let capped_file = NcFile {
            inner: NcFileInner::Classic(capped),
            format: crate::NcFormat::Classic,
        };
        assert!(matches!(
            capped_file.read_batch(&[ReadRequest::full("v")], BatchPolicy::default()),
            Err(Error::InvalidData(_))
        ));

        let mut overflowed =
            crate::classic::ClassicFile::from_bytes(&bytes, crate::NcFormat::Classic).unwrap();
        overflowed.root_group.variables[0]._data_size = 0;
        let overflow_file = NcFile {
            inner: NcFileInner::Classic(overflowed),
            format: crate::NcFormat::Classic,
        };
        assert!(matches!(
            overflow_file.read_batch(&[ReadRequest::full("v")], BatchPolicy::default()),
            Err(Error::InvalidData(_))
        ));
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn nc4_chunked_read_enforces_security_limits() {
        let bytes = include_bytes!("../../../testdata/netcdf4/nc4_compressed.nc");
        let probe = NcFile::from_bytes(bytes).unwrap();
        let var_name = probe.variables().unwrap()[0].name().to_string();

        let opts = crate::NcOpenOptions::default()
            .with_security_limits(crate::SecurityLimits::untrusted().with_max_chunk_bytes(1));
        let nc = NcFile::from_bytes_with_options(bytes, opts).unwrap();
        let err = nc
            .read_batch(&[ReadRequest::full(&var_name)], BatchPolicy::default())
            .unwrap_err();
        assert!(err.is_resource_limit(), "expected ResourceLimit, got {err}");
    }
}
