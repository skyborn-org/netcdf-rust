//! Rust-native negative-step reversal and chunk-bucketed sparse scatter for
//! `OuterIndexer` and `VectorizedIndexer` selections.

use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::{ArrayD, Axis, IxDyn};
use netcdf_core::{NcSliceInfo, NcSliceInfoElem, NcType, NcValue};
use netcdf_reader::{NcFile, NcReadable};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::{array_to_object_py, empty_object_array_py, nc_err_to_py, typed_value_to_py};

/// Normalized selection along one axis with exact Python semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AxisSelection {
    /// Scalar index; axis is dropped from the output.
    Index(usize),
    /// Regular slice stored in ascending `[start, end)` order; `reversed` flips the output axis.
    Slice {
        start: usize,
        end: usize,
        step: usize,
        reversed: bool,
    },
    /// Arbitrary 1D fancy index list (unsorted and duplicate indices allowed).
    Indices(Vec<usize>),
}

impl AxisSelection {
    pub(crate) fn output_len(&self) -> Option<usize> {
        match self {
            Self::Index(_) => None,
            Self::Slice {
                start, end, step, ..
            } => {
                if *end > *start {
                    Some(((*end - *start - 1) / *step) + 1)
                } else {
                    Some(0)
                }
            }
            Self::Indices(v) => Some(v.len()),
        }
    }
}

/// Normalized vectorized selection metadata shared across typed/char/object readers.
#[derive(Debug, Clone)]
pub(crate) struct VectorizedPlan {
    pub(crate) axes: Vec<VecAxis>,
    pub(crate) out_shape: Vec<usize>,
    pub(crate) insert_pos: usize,
    pub(crate) vec_shape: Vec<usize>,
    pub(crate) vec_len: usize,
}

/// Target variable handle and layout metadata passed into indexed readers.
pub(crate) struct VarReadTarget<'a> {
    pub(crate) file: &'a Arc<NcFile>,
    pub(crate) full_path: String,
    #[expect(
        dead_code,
        reason = "retained for multi-file callers sharing VarReadTarget"
    )]
    pub(crate) shape: &'a [u64],
    pub(crate) chunk_shape: Option<&'a [u64]>,
    pub(crate) threads: Option<usize>,
}

/// Normalized selection along one axis for a `VectorizedIndexer`.
#[derive(Debug, Clone)]
pub(crate) enum VecAxis {
    Slice {
        start: usize,
        end: usize,
        step: usize,
        reversed: bool,
    },
    /// Flattened C-order index array broadcast to `vec_shape`.
    VecIndex(Vec<usize>),
}

/// Normalize a scalar index (supporting negative wrap-around).
pub(crate) fn normalize_index(raw: i64, dim_len: usize, axis: usize) -> PyResult<usize> {
    let dim_i128 = i128::try_from(dim_len)
        .map_err(|_| PyValueError::new_err("dimension length exceeds i128"))?;
    let mut idx = i128::from(raw);
    if idx < 0 {
        idx += dim_i128;
    }
    if idx < 0 || idx >= dim_i128 {
        return Err(PyValueError::new_err(format!(
            "index {raw} out of bounds for axis {axis} of size {dim_len}"
        )));
    }
    usize::try_from(idx).map_err(|_| PyValueError::new_err("index exceeds usize"))
}

/// Normalize `(start, stop, step)` matching Python `slice(start, stop, step).indices(dim_len)`.
pub(crate) fn normalize_python_slice(
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
    dim_len: usize,
) -> PyResult<AxisSelection> {
    if step == 0 {
        return Err(PyValueError::new_err("slice step cannot be zero"));
    }
    let len = i128::try_from(dim_len)
        .map_err(|_| PyValueError::new_err("dimension length exceeds i128"))?;
    let step_i = i128::from(step);
    if step_i > 0 {
        let mut s = start.map(i128::from).unwrap_or(0);
        let mut e = stop.map(i128::from).unwrap_or(len);
        if s < 0 {
            s += len;
        }
        if e < 0 {
            e += len;
        }
        s = s.clamp(0, len);
        e = e.clamp(0, len);
        if e <= s {
            return Ok(AxisSelection::Slice {
                start: 0,
                end: 0,
                step: 1,
                reversed: false,
            });
        }
        let step_u = usize::try_from(step_i)
            .map_err(|_| PyValueError::new_err("slice step exceeds usize"))?;
        Ok(AxisSelection::Slice {
            start: usize::try_from(s)
                .map_err(|_| PyValueError::new_err("slice start exceeds usize"))?,
            end: usize::try_from(e)
                .map_err(|_| PyValueError::new_err("slice end exceeds usize"))?,
            step: step_u,
            reversed: false,
        })
    } else {
        let mut s = start.map(i128::from).unwrap_or(len - 1);
        let mut e = stop.map(i128::from).unwrap_or(-1);
        if start.is_some() && s < 0 {
            s += len;
        }
        if stop.is_some() && e < 0 {
            e += len;
        }
        if s >= len {
            s = len - 1;
        }
        if s < -1 {
            s = -1;
        }
        if e >= len {
            e = len - 1;
        }
        if e < -1 {
            e = -1;
        }
        if s <= e || dim_len == 0 {
            return Ok(AxisSelection::Slice {
                start: 0,
                end: 0,
                step: 1,
                reversed: false,
            });
        }
        let abs_step = step_i.unsigned_abs();
        let steps_minus_one = (s - e - 1).unsigned_abs() / abs_step;
        let last = s - i128::try_from(steps_minus_one * abs_step)
            .map_err(|_| PyValueError::new_err("slice span exceeds i128"))?;
        let step_u = usize::try_from(abs_step)
            .map_err(|_| PyValueError::new_err("slice step exceeds usize"))?;
        Ok(AxisSelection::Slice {
            start: usize::try_from(last)
                .map_err(|_| PyValueError::new_err("slice start exceeds usize"))?,
            end: usize::try_from(s + 1)
                .map_err(|_| PyValueError::new_err("slice end exceeds usize"))?,
            step: step_u,
            reversed: true,
        })
    }
}

fn extract_i64_indices(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(arr) = obj.cast::<PyArray1<i64>>() {
        let ro = arr.readonly();
        if let Ok(slice) = ro.as_slice() {
            return Ok(slice.to_vec());
        }
        return Ok(ro.as_array().iter().copied().collect());
    }
    obj.extract::<Vec<i64>>()
}

/// Parse outer axis tuples: `("i", idx)`, `("s", start, stop, step)`, or `("a", indices)`.
pub(crate) fn parse_outer_axes(
    axes_obj: Vec<Bound<'_, PyAny>>,
    shape: &[u64],
    var_name: &str,
) -> PyResult<(Vec<AxisSelection>, Vec<usize>)> {
    if axes_obj.len() != shape.len() {
        return Err(PyValueError::new_err(format!(
            "selection rank {} does not match variable '{var_name}' rank {}",
            axes_obj.len(),
            shape.len()
        )));
    }
    let mut parsed = Vec::with_capacity(axes_obj.len());
    let mut out_shape = Vec::with_capacity(axes_obj.len());
    for (axis, item) in axes_obj.into_iter().enumerate() {
        let dim_len = usize::try_from(shape[axis])
            .map_err(|_| PyValueError::new_err("dimension length exceeds usize"))?;
        let tup = item
            .cast::<PyTuple>()
            .map_err(|_| PyTypeError::new_err("each axis spec must be a tuple"))?;
        let tag: String = tup.get_item(0)?.extract()?;
        let sel = match tag.as_str() {
            "i" => {
                if tup.len() != 2 {
                    return Err(PyValueError::new_err("('i', idx) requires length 2"));
                }
                let raw: i64 = tup.get_item(1)?.extract()?;
                AxisSelection::Index(normalize_index(raw, dim_len, axis)?)
            }
            "s" => {
                if tup.len() != 4 {
                    return Err(PyValueError::new_err(
                        "('s', start, stop, step) requires length 4",
                    ));
                }
                let start: Option<i64> = tup.get_item(1)?.extract()?;
                let stop: Option<i64> = tup.get_item(2)?.extract()?;
                let step: i64 = tup.get_item(3)?.extract()?;
                normalize_python_slice(start, stop, step, dim_len)?
            }
            "a" => {
                if tup.len() != 2 {
                    return Err(PyValueError::new_err("('a', indices) requires length 2"));
                }
                let raw_vec = extract_i64_indices(&tup.get_item(1)?)?;
                let mut norm = Vec::with_capacity(raw_vec.len());
                for r in raw_vec {
                    norm.push(normalize_index(r, dim_len, axis)?);
                }
                AxisSelection::Indices(norm)
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported axis tag {other:?}; expected 'i', 's', or 'a'"
                )));
            }
        };
        if let Some(len) = sel.output_len() {
            out_shape.push(len);
        }
        parsed.push(sel);
    }
    Ok((parsed, out_shape))
}

/// Parse vectorized axis tuples: `("s", start, stop, step)` or `("v", flat_indices)`.
pub(crate) fn parse_vectorized_axes(
    axes_obj: Vec<Bound<'_, PyAny>>,
    vec_shape: Vec<usize>,
    shape: &[u64],
    var_name: &str,
) -> PyResult<VectorizedPlan> {
    if axes_obj.len() != shape.len() {
        return Err(PyValueError::new_err(format!(
            "selection rank {} does not match variable '{var_name}' rank {}",
            axes_obj.len(),
            shape.len()
        )));
    }
    let vec_len = vec_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| PyValueError::new_err("vectorized index shape overflows usize"))?;
    let mut axes = Vec::with_capacity(axes_obj.len());
    let mut vec_positions = Vec::new();
    for (axis, item) in axes_obj.into_iter().enumerate() {
        let dim_len = usize::try_from(shape[axis])
            .map_err(|_| PyValueError::new_err("dimension length exceeds usize"))?;
        let tup = item
            .cast::<PyTuple>()
            .map_err(|_| PyTypeError::new_err("each axis spec must be a tuple"))?;
        let tag: String = tup.get_item(0)?.extract()?;
        match tag.as_str() {
            "s" => {
                if tup.len() != 4 {
                    return Err(PyValueError::new_err(
                        "('s', start, stop, step) requires length 4",
                    ));
                }
                let start: Option<i64> = tup.get_item(1)?.extract()?;
                let stop: Option<i64> = tup.get_item(2)?.extract()?;
                let step: i64 = tup.get_item(3)?.extract()?;
                let AxisSelection::Slice {
                    start,
                    end,
                    step,
                    reversed,
                } = normalize_python_slice(start, stop, step, dim_len)?
                else {
                    return Err(PyRuntimeError::new_err("expected slice normalization"));
                };
                axes.push(VecAxis::Slice {
                    start,
                    end,
                    step,
                    reversed,
                });
            }
            "v" => {
                if tup.len() != 2 {
                    return Err(PyValueError::new_err("('v', indices) requires length 2"));
                }
                let raw_vec = extract_i64_indices(&tup.get_item(1)?)?;
                if raw_vec.len() != vec_len {
                    return Err(PyValueError::new_err(format!(
                        "vectorized index length {} does not match vec_shape product {vec_len}",
                        raw_vec.len()
                    )));
                }
                let mut norm = Vec::with_capacity(raw_vec.len());
                for r in raw_vec {
                    norm.push(normalize_index(r, dim_len, axis)?);
                }
                vec_positions.push(axis);
                axes.push(VecAxis::VecIndex(norm));
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported vectorized axis tag {other:?}; expected 's' or 'v'"
                )));
            }
        }
    }

    let contiguous =
        if let (Some(&first), Some(&last)) = (vec_positions.first(), vec_positions.last()) {
            last - first + 1 == vec_positions.len()
        } else {
            true
        };
    let insert_pos = if contiguous {
        vec_positions.first().copied().unwrap_or(0)
    } else {
        0
    };
    let mut out_shape = Vec::with_capacity(axes.len() + vec_shape.len());
    let mut inserted = false;
    for (i, ax) in axes.iter().enumerate() {
        if !inserted && i == insert_pos {
            out_shape.extend_from_slice(&vec_shape);
            inserted = true;
        }
        if let VecAxis::Slice {
            start, end, step, ..
        } = ax
        {
            let len = if *end > *start {
                ((*end - *start - 1) / *step) + 1
            } else {
                0
            };
            out_shape.push(len);
        }
    }
    if !inserted {
        out_shape.extend_from_slice(&vec_shape);
    }
    Ok(VectorizedPlan {
        axes,
        out_shape,
        insert_pos,
        vec_shape,
        vec_len,
    })
}

/// Reverse `axis` of `arr` in place with zero heap allocation.
pub(crate) fn reverse_axis_in_place<T>(arr: &mut ArrayD<T>, axis: usize) {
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

/// Group sorted unique indices into minimal `[start, end)` read spans.
///
/// When a chunk length is known, indices sharing the same `idx / chunk_len`
/// bucket coalesce into one span so each chunk is decoded at most once.
/// When unchunked, only adjacent indices coalesce so wide gaps are skipped.
pub(crate) fn chunk_buckets(indices: &[usize], chunk_len: Option<usize>) -> Vec<(usize, usize)> {
    if indices.is_empty() {
        return Vec::new();
    }
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let chunk = chunk_len.filter(|&c| c > 0);
    let mut spans = Vec::new();
    let mut span_start = sorted[0];
    let mut span_end = sorted[0] + 1;
    let mut prev_bucket = chunk.map(|c| sorted[0] / c);
    for &idx in &sorted[1..] {
        let same_span = match (chunk, prev_bucket) {
            (Some(c), Some(b)) => idx / c == b,
            _ => idx == span_end,
        };
        if same_span {
            span_end = idx + 1;
        } else {
            spans.push((span_start, span_end));
            span_start = idx;
            span_end = idx + 1;
            prev_bucket = chunk.map(|c| idx / c);
        }
    }
    spans.push((span_start, span_end));
    spans
}

pub(crate) struct AxisPlan {
    elem_buckets: Vec<NcSliceInfoElem>,
    /// For each output index on this axis, `(bucket_idx, local_offset)`.
    out_map: Vec<(usize, usize)>,
    is_dropped: bool,
}

pub(crate) fn build_axis_plan(sel: &AxisSelection, chunk_len: Option<usize>) -> PyResult<AxisPlan> {
    match sel {
        AxisSelection::Index(i) => Ok(AxisPlan {
            elem_buckets: vec![NcSliceInfoElem::Index(
                u64::try_from(*i).map_err(|_| PyValueError::new_err("index exceeds u64"))?,
            )],
            out_map: Vec::new(),
            is_dropped: true,
        }),
        AxisSelection::Slice {
            start,
            end,
            step,
            reversed,
        } => {
            let elem = NcSliceInfoElem::Slice {
                start: u64::try_from(*start)
                    .map_err(|_| PyValueError::new_err("start exceeds u64"))?,
                end: u64::try_from(*end).map_err(|_| PyValueError::new_err("end exceeds u64"))?,
                step: u64::try_from(*step)
                    .map_err(|_| PyValueError::new_err("step exceeds u64"))?,
            };
            let len = if *end > *start {
                ((*end - *start - 1) / *step) + 1
            } else {
                0
            };
            let out_map = (0..len)
                .map(|k| (0, if *reversed { len - 1 - k } else { k }))
                .collect();
            Ok(AxisPlan {
                elem_buckets: vec![elem],
                out_map,
                is_dropped: false,
            })
        }
        AxisSelection::Indices(raw) => {
            let spans = chunk_buckets(raw, chunk_len);
            let elem_buckets = spans
                .iter()
                .map(|&(s, e)| {
                    Ok(NcSliceInfoElem::Slice {
                        start: u64::try_from(s)
                            .map_err(|_| PyValueError::new_err("start exceeds u64"))?,
                        end: u64::try_from(e)
                            .map_err(|_| PyValueError::new_err("end exceeds u64"))?,
                        step: 1,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            let mut out_map = Vec::with_capacity(raw.len());
            for &idx in raw {
                let b_idx = spans
                    .binary_search_by(|&(s, e)| {
                        if idx < s {
                            std::cmp::Ordering::Greater
                        } else if idx >= e {
                            std::cmp::Ordering::Less
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .map_err(|_| PyRuntimeError::new_err("index missing from bucket map"))?;
                out_map.push((b_idx, idx - spans[b_idx].0));
            }
            Ok(AxisPlan {
                elem_buckets,
                out_map,
                is_dropped: false,
            })
        }
    }
}

/// Convert `AxisSelection` slice into `NcSliceInfo` when no axis is `Indices`.
pub(crate) fn basic_slice_info(axes: &[AxisSelection]) -> Option<(NcSliceInfo, Vec<usize>)> {
    let mut elems = Vec::with_capacity(axes.len());
    let mut rev_axes = Vec::new();
    let mut out_axis = 0usize;
    for sel in axes {
        match sel {
            AxisSelection::Indices(_) => return None,
            AxisSelection::Index(i) => {
                elems.push(NcSliceInfoElem::Index(u64::try_from(*i).ok()?));
            }
            AxisSelection::Slice {
                start,
                end,
                step,
                reversed,
            } => {
                elems.push(NcSliceInfoElem::Slice {
                    start: u64::try_from(*start).ok()?,
                    end: u64::try_from(*end).ok()?,
                    step: u64::try_from(*step).ok()?,
                });
                if *reversed {
                    rev_axes.push(out_axis);
                }
                out_axis += 1;
            }
        }
    }
    Some((NcSliceInfo { selections: elems }, rev_axes))
}

fn read_slab_generic<T>(
    file: &NcFile,
    path: &str,
    sel: &NcSliceInfo,
    threads: Option<usize>,
) -> netcdf_reader::Result<ArrayD<T>>
where
    T: NcReadable,
{
    netcdf_planner::run_with_threads(threads, || {
        if threads == Some(1) {
            file.read_variable_slice::<T>(path, sel)
        } else {
            file.read_variable_slice_parallel::<T>(path, sel)
        }
    })
}

pub(crate) fn checked_shape_elems(shape: &[usize]) -> PyResult<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| PyValueError::new_err("output element count overflows usize"))
    })
}

pub(crate) fn row_major_strides_checked(shape: &[usize]) -> PyResult<Vec<usize>> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1]
            .checked_mul(shape[i + 1])
            .ok_or_else(|| PyValueError::new_err("output stride overflows usize"))?;
    }
    Ok(strides)
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1].saturating_mul(shape[i + 1]);
    }
    strides
}

fn bucket_worker_count(total: usize, threads: Option<usize>) -> usize {
    if total <= 1 || threads == Some(1) {
        return 1;
    }
    threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
        .clamp(1, 8)
        .min(total)
}

fn fetch_slabs_bounded<T: Send>(
    selections: &[NcSliceInfo],
    workers: usize,
    read_slab: &(impl Fn(&NcSliceInfo, Option<usize>) -> netcdf_reader::Result<ArrayD<T>> + Sync),
    threads: Option<usize>,
) -> PyResult<Vec<ArrayD<T>>> {
    if workers <= 1 || selections.len() <= 1 {
        return selections
            .iter()
            .map(|sel| read_slab(sel, threads).map_err(nc_err_to_py))
            .collect();
    }
    let inner_threads = Some(1);
    let mut results = Vec::with_capacity(selections.len());
    for batch in selections.chunks(workers) {
        let batch_out: Vec<PyResult<ArrayD<T>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|sel| scope.spawn(move || read_slab(sel, inner_threads).map_err(nc_err_to_py)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(PyRuntimeError::new_err("bucket reader panicked")))
                })
                .collect()
        });
        for item in batch_out {
            results.push(item?);
        }
    }
    Ok(results)
}

fn slice_output_shape(sel: &NcSliceInfo) -> PyResult<Vec<usize>> {
    let mut shape = Vec::new();
    for elem in &sel.selections {
        if let NcSliceInfoElem::Slice { start, end, step } = elem {
            let count = if *end > *start && *step > 0 {
                ((*end - *start - 1) / *step) + 1
            } else {
                0
            };
            shape.push(
                usize::try_from(count)
                    .map_err(|_| PyValueError::new_err("slice output dimension exceeds usize"))?,
            );
        }
    }
    Ok(shape)
}

fn read_char_slab(
    file: &NcFile,
    path: &str,
    sel: &NcSliceInfo,
    threads: Option<usize>,
) -> netcdf_reader::Result<ArrayD<u8>> {
    netcdf_planner::run_with_threads(threads, || {
        if threads == Some(1) {
            file.read_char_slice(path, sel)
        } else {
            file.read_char_slice_parallel(path, sel)
        }
    })
}

fn read_strings_slab(
    file: &NcFile,
    path: &str,
    sel: &NcSliceInfo,
    threads: Option<usize>,
) -> netcdf_reader::Result<ArrayD<String>> {
    let shape =
        slice_output_shape(sel).map_err(|e| netcdf_reader::Error::InvalidData(e.to_string()))?;
    let strings =
        netcdf_planner::run_with_threads(threads, || file.read_variable_strings_slice(path, sel))?;
    ArrayD::from_shape_vec(IxDyn(&shape), strings)
        .map_err(|e| netcdf_reader::Error::InvalidData(e.to_string()))
}

fn read_user_defined_slab(
    file: &NcFile,
    path: &str,
    sel: &NcSliceInfo,
    threads: Option<usize>,
) -> netcdf_reader::Result<ArrayD<Option<NcValue>>> {
    let values = netcdf_planner::run_with_threads(threads, || {
        file.read_variable_user_defined_slice(path, sel)
    })?;
    Ok(values.mapv(Some))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal recursive flat-stride scatter"
)]
fn scatter_slab_strided<T: Clone>(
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

fn scatter_slab_recursive<T: Clone>(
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

struct OuterBucketJob {
    sel: NcSliceInfo,
    out_lists: Vec<Vec<usize>>,
    local_lists: Vec<Vec<usize>>,
}

pub(crate) fn iterate_buckets_outer<T: Clone + Send>(
    plans: &[AxisPlan],
    out: &mut ArrayD<T>,
    read_slab: &(impl Fn(&NcSliceInfo) -> netcdf_reader::Result<ArrayD<T>> + Sync),
) -> PyResult<()> {
    iterate_buckets_outer_with_threads(plans, out, None, &|sel, _| read_slab(sel))
}

fn iterate_buckets_outer_with_threads<T: Clone + Send>(
    plans: &[AxisPlan],
    out: &mut ArrayD<T>,
    threads: Option<usize>,
    read_slab: &(impl Fn(&NcSliceInfo, Option<usize>) -> netcdf_reader::Result<ArrayD<T>> + Sync),
) -> PyResult<()> {
    let bucket_counts: Vec<usize> = plans.iter().map(|p| p.elem_buckets.len()).collect();
    let total_combos = bucket_counts
        .iter()
        .try_fold(1usize, |acc, &n| acc.checked_mul(n))
        .ok_or_else(|| PyValueError::new_err("bucket combination count overflows usize"))?;
    let mut combo = vec![0usize; plans.len()];
    let kept_count = plans.iter().filter(|p| !p.is_dropped).count();
    let mut jobs: Vec<OuterBucketJob> = Vec::with_capacity(total_combos);

    for idx in 0..total_combos {
        let mut rem = idx;
        for ax in (0..plans.len()).rev() {
            combo[ax] = rem % bucket_counts[ax];
            rem /= bucket_counts[ax];
        }
        let mut out_lists: Vec<Vec<usize>> = Vec::with_capacity(kept_count);
        let mut local_lists: Vec<Vec<usize>> = Vec::with_capacity(kept_count);
        let mut skip = false;
        for (ax, p) in plans.iter().enumerate() {
            if p.is_dropped {
                continue;
            }
            let target_b = combo[ax];
            let mut o_vec = Vec::new();
            let mut l_vec = Vec::new();
            for (o_pos, &(b, l)) in p.out_map.iter().enumerate() {
                if b == target_b {
                    o_vec.push(o_pos);
                    l_vec.push(l);
                }
            }
            if o_vec.is_empty() {
                skip = true;
                break;
            }
            out_lists.push(o_vec);
            local_lists.push(l_vec);
        }
        if skip {
            continue;
        }
        let elems: Vec<NcSliceInfoElem> = plans
            .iter()
            .enumerate()
            .map(|(ax, p)| p.elem_buckets[combo[ax]].clone())
            .collect();
        jobs.push(OuterBucketJob {
            sel: NcSliceInfo { selections: elems },
            out_lists,
            local_lists,
        });
    }

    let workers = bucket_worker_count(jobs.len(), threads);
    let out_strides = row_major_strides(out.shape());
    let batch_size = workers.max(1);
    let mut sels = Vec::with_capacity(batch_size);
    for job_batch in jobs.chunks(batch_size) {
        sels.clear();
        sels.extend(job_batch.iter().map(|j| j.sel.clone()));
        let slabs = fetch_slabs_bounded(&sels, workers, read_slab, threads)?;
        for (job, slab) in job_batch.iter().zip(slabs) {
            if let (Some(slab_slice), Some(out_slice)) = (slab.as_slice(), out.as_slice_mut()) {
                let slab_strides = row_major_strides(slab.shape());
                scatter_slab_strided(
                    slab_slice,
                    out_slice,
                    &slab_strides,
                    &out_strides,
                    &job.out_lists,
                    &job.local_lists,
                    0,
                    0,
                    0,
                );
            } else {
                let mut slab_idx = vec![0usize; kept_count];
                let mut out_idx = vec![0usize; kept_count];
                scatter_slab_recursive(
                    &slab,
                    out,
                    &job.out_lists,
                    &job.local_lists,
                    0,
                    &mut slab_idx,
                    &mut out_idx,
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn read_outer_with_reader<'py, T>(
    py: Python<'py>,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    read_slab: impl Fn(&NcSliceInfo) -> netcdf_reader::Result<ArrayD<T>> + Send + Sync,
) -> PyResult<ArrayD<T>>
where
    T: Clone + Default + Send,
{
    read_outer_with_threads(py, axes, out_shape, chunk_shape, None, |sel, _| {
        read_slab(sel)
    })
}

fn read_outer_with_threads<'py, T>(
    py: Python<'py>,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    read_slab: impl Fn(&NcSliceInfo, Option<usize>) -> netcdf_reader::Result<ArrayD<T>> + Send + Sync,
) -> PyResult<ArrayD<T>>
where
    T: Clone + Default + Send,
{
    if out_shape.contains(&0) {
        return Ok(ArrayD::<T>::default(IxDyn(out_shape)));
    }
    if let Some((slice_info, rev_axes)) = basic_slice_info(axes) {
        let mut arr = py
            .detach(|| read_slab(&slice_info, threads))
            .map_err(nc_err_to_py)?;
        for ax in rev_axes {
            reverse_axis_in_place(&mut arr, ax);
        }
        return Ok(arr);
    }

    let plans: Vec<AxisPlan> = axes
        .iter()
        .enumerate()
        .map(|(i, sel)| {
            let chunk_len = chunk_shape
                .and_then(|cs| cs.get(i))
                .and_then(|&c| usize::try_from(c).ok());
            build_axis_plan(sel, chunk_len)
        })
        .collect::<PyResult<_>>()?;

    let mut out = ArrayD::<T>::default(IxDyn(out_shape));
    py.detach(|| iterate_buckets_outer_with_threads(&plans, &mut out, threads, &read_slab))?;
    Ok(out)
}

pub(crate) fn read_outer_typed<'py, T>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + Clone + Default + Send,
{
    if out_shape.contains(&0) {
        return Ok(ArrayD::<T>::default(IxDyn(out_shape))
            .into_pyarray(py)
            .into_any()
            .unbind());
    }
    if out_shape.is_empty() && axes.is_empty() {
        return crate::read_full_typed::<T>(py, file, &full_path, threads);
    }
    let file_ref = Arc::clone(file);
    let path_ref = full_path;
    let arr = read_outer_with_threads(py, axes, out_shape, chunk_shape, threads, move |sel, t| {
        read_slab_generic::<T>(&file_ref, &path_ref, sel, t)
    })?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

pub(crate) fn read_outer_char<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let file_ref = Arc::clone(file);
    let path_ref = full_path;
    let arr = read_outer_with_threads(py, axes, out_shape, chunk_shape, threads, move |sel, t| {
        read_char_slab(&file_ref, &path_ref, sel, t)
    })?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

/// Read vectorized selection by grouping points by chunk bucket so each touched chunk is read once.
fn read_vectorized_with_threads<'py, T>(
    py: Python<'py>,
    plan: &VectorizedPlan,
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    read_slab: impl Fn(&NcSliceInfo, Option<usize>) -> netcdf_reader::Result<ArrayD<T>> + Send + Sync,
) -> PyResult<ArrayD<T>>
where
    T: Clone + Default + Send,
{
    let VectorizedPlan {
        axes,
        out_shape,
        insert_pos,
        vec_shape,
        vec_len,
    } = plan;
    let insert_pos = *insert_pos;
    let vec_len = *vec_len;
    if out_shape.contains(&0) {
        return Ok(ArrayD::<T>::default(IxDyn(out_shape)));
    }
    // Map each vectorized axis to its chunk spans and each point to a bucket tuple.
    let mut vec_spans: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut vec_raw_axes: Vec<usize> = Vec::new();
    for (ax_i, ax) in axes.iter().enumerate() {
        if let VecAxis::VecIndex(vals) = ax {
            let chunk_len = chunk_shape
                .and_then(|cs| cs.get(ax_i))
                .and_then(|&c| usize::try_from(c).ok());
            vec_spans.push(chunk_buckets(vals, chunk_len));
            vec_raw_axes.push(ax_i);
        }
    }

    let mut groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
    for pt in 0..vec_len {
        let mut key = Vec::with_capacity(vec_raw_axes.len());
        for (vi, &ax_i) in vec_raw_axes.iter().enumerate() {
            let VecAxis::VecIndex(vals) = &axes[ax_i] else {
                return Err(PyRuntimeError::new_err("expected vectorized axis"));
            };
            let idx = vals[pt];
            let b = vec_spans[vi]
                .binary_search_by(|&(s, e)| {
                    if idx < s {
                        std::cmp::Ordering::Greater
                    } else if idx >= e {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .map_err(|_| PyRuntimeError::new_err("vectorized index missing from span"))?;
            key.push(b);
        }
        groups.entry(key).or_default().push(pt);
    }

    let mut slice_axes_meta: Vec<(usize, usize, usize, bool)> = Vec::new();
    {
        let mut out_ax = 0usize;
        let mut inserted = false;
        for (i, ax) in axes.iter().enumerate() {
            if !inserted && i == insert_pos {
                out_ax += vec_shape.len();
                inserted = true;
            }
            if let VecAxis::Slice {
                start,
                end,
                step,
                reversed,
            } = ax
            {
                let len = ((*end - *start - 1) / *step) + 1;
                slice_axes_meta.push((i, out_ax, len, *reversed));
                out_ax += 1;
            }
        }
    }

    let vec_rank = vec_shape.len();
    let vec_strides = row_major_strides(vec_shape);
    let out_strides = row_major_strides(out_shape);
    let slice_total = slice_axes_meta
        .iter()
        .try_fold(1usize, |acc, &(_, _, l, _)| acc.checked_mul(l))
        .ok_or_else(|| PyValueError::new_err("slice output size overflows usize"))?;

    let mut jobs: Vec<(Vec<usize>, Vec<usize>, NcSliceInfo)> = Vec::with_capacity(groups.len());
    for (bucket_key, pts) in groups {
        let mut elems = Vec::with_capacity(axes.len());
        let mut vi = 0usize;
        for ax in axes {
            match ax {
                VecAxis::Slice {
                    start, end, step, ..
                } => {
                    elems.push(NcSliceInfoElem::Slice {
                        start: u64::try_from(*start)
                            .map_err(|_| PyValueError::new_err("start exceeds u64"))?,
                        end: u64::try_from(*end)
                            .map_err(|_| PyValueError::new_err("end exceeds u64"))?,
                        step: u64::try_from(*step)
                            .map_err(|_| PyValueError::new_err("step exceeds u64"))?,
                    });
                }
                VecAxis::VecIndex(_) => {
                    let (s, e) = vec_spans[vi][bucket_key[vi]];
                    elems.push(NcSliceInfoElem::Slice {
                        start: u64::try_from(s)
                            .map_err(|_| PyValueError::new_err("start exceeds u64"))?,
                        end: u64::try_from(e)
                            .map_err(|_| PyValueError::new_err("end exceeds u64"))?,
                        step: 1,
                    });
                    vi += 1;
                }
            }
        }
        jobs.push((bucket_key, pts, NcSliceInfo { selections: elems }));
    }

    let mut out = ArrayD::<T>::default(IxDyn(out_shape));
    let workers = bucket_worker_count(jobs.len(), threads);
    let batch_size = workers.max(1);
    let mut sels = Vec::with_capacity(batch_size);
    py.detach(|| -> PyResult<()> {
        for job_batch in jobs.chunks(batch_size) {
            sels.clear();
            sels.extend(job_batch.iter().map(|(_, _, sel)| sel.clone()));
            let slabs = fetch_slabs_bounded(&sels, workers, &read_slab, threads)?;
            for ((bucket_key, pts, _), slab) in job_batch.iter().zip(slabs) {
                let slab_strides = row_major_strides(slab.shape());
                let (Some(slab_slice), Some(out_slice)) = (slab.as_slice(), out.as_slice_mut())
                else {
                    let mut slab_idx = vec![0usize; axes.len()];
                    let mut out_idx = vec![0usize; out_shape.len()];
                    for &pt in pts {
                        let mut rem_pt = pt;
                        for d in 0..vec_rank {
                            out_idx[insert_pos + d] = rem_pt / vec_strides[d];
                            rem_pt %= vec_strides[d];
                        }
                        for (k, &ax_i) in vec_raw_axes.iter().enumerate() {
                            let VecAxis::VecIndex(vals) = &axes[ax_i] else {
                                return Err(PyRuntimeError::new_err("expected vectorized axis"));
                            };
                            slab_idx[ax_i] = vals[pt] - vec_spans[k][bucket_key[k]].0;
                        }
                        for s_i in 0..slice_total {
                            let mut rem_s = s_i;
                            for &(ax_i, out_ax, len, rev) in &slice_axes_meta {
                                let coord = rem_s % len;
                                rem_s /= len;
                                slab_idx[ax_i] = if rev { len - 1 - coord } else { coord };
                                out_idx[out_ax] = coord;
                            }
                            out[out_idx.as_slice()] = slab[slab_idx.as_slice()].clone();
                        }
                    }
                    continue;
                };

                // Precompute flat slice offsets once per bucket instead of recomputing per point.
                let mut slice_offsets: Vec<(usize, usize)> = Vec::with_capacity(slice_total);
                for s_i in 0..slice_total {
                    let mut rem_s = s_i;
                    let mut s_off = 0usize;
                    let mut o_off = 0usize;
                    for &(ax_i, out_ax, len, rev) in &slice_axes_meta {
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
                    for d in 0..vec_rank {
                        let coord = rem_pt / vec_strides[d];
                        rem_pt %= vec_strides[d];
                        out_pt_base += coord * out_strides[insert_pos + d];
                    }
                    let mut slab_pt_base = 0usize;
                    for (k, &ax_i) in vec_raw_axes.iter().enumerate() {
                        let VecAxis::VecIndex(vals) = &axes[ax_i] else {
                            return Err(PyRuntimeError::new_err("expected vectorized axis"));
                        };
                        slab_pt_base +=
                            (vals[pt] - vec_spans[k][bucket_key[k]].0) * slab_strides[ax_i];
                    }
                    for &(s_off, o_off) in &slice_offsets {
                        out_slice[out_pt_base + o_off] = slab_slice[slab_pt_base + s_off].clone();
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

pub(crate) fn read_vectorized_typed<'py, T>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    plan: &VectorizedPlan,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + Clone + Default + Send,
{
    let file_ref = Arc::clone(target.file);
    let path_ref = target.full_path;
    let threads = target.threads;
    let arr =
        read_vectorized_with_threads(py, plan, target.chunk_shape, threads, move |sel, t| {
            read_slab_generic::<T>(&file_ref, &path_ref, sel, t)
        })?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

pub(crate) fn read_vectorized_char<'py>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    plan: &VectorizedPlan,
) -> PyResult<Py<PyAny>> {
    let file_ref = Arc::clone(target.file);
    let path_ref = target.full_path;
    let threads = target.threads;
    let arr =
        read_vectorized_with_threads(py, plan, target.chunk_shape, threads, move |sel, t| {
            read_char_slab(&file_ref, &path_ref, sel, t)
        })?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

pub(crate) fn read_outer_object<'py>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    dtype: &NcType,
    axes: &[AxisSelection],
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    if out_shape.contains(&0) {
        return empty_object_array_py(py, out_shape);
    }
    let file_cloned = Arc::clone(target.file);
    let full_path = target.full_path;
    let threads = target.threads;
    match dtype {
        NcType::String => {
            let arr = read_outer_with_threads(
                py,
                axes,
                out_shape,
                target.chunk_shape,
                threads,
                move |sel, t| read_strings_slab(&file_cloned, &full_path, sel, t),
            )?;
            array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
        }
        _ => {
            let values = read_outer_with_threads(
                py,
                axes,
                out_shape,
                target.chunk_shape,
                threads,
                move |sel, t| read_user_defined_slab(&file_cloned, &full_path, sel, t),
            )?;
            array_to_object_py(py, &values, |v| match v {
                Some(inner) => typed_value_to_py(py, inner, dtype),
                None => Err(PyRuntimeError::new_err(
                    "missing user-defined slice element",
                )),
            })
        }
    }
}

pub(crate) fn read_vectorized_object<'py>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    dtype: &NcType,
    plan: &VectorizedPlan,
) -> PyResult<Py<PyAny>> {
    if plan.out_shape.contains(&0) {
        return empty_object_array_py(py, &plan.out_shape);
    }
    let file_cloned = Arc::clone(target.file);
    let full_path = target.full_path;
    let threads = target.threads;
    match dtype {
        NcType::String => {
            let arr = read_vectorized_with_threads(
                py,
                plan,
                target.chunk_shape,
                threads,
                move |sel, t| read_strings_slab(&file_cloned, &full_path, sel, t),
            )?;
            array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
        }
        _ => {
            let values = read_vectorized_with_threads(
                py,
                plan,
                target.chunk_shape,
                threads,
                move |sel, t| read_user_defined_slab(&file_cloned, &full_path, sel, t),
            )?;
            array_to_object_py(py, &values, |v| match v {
                Some(inner) => typed_value_to_py(py, inner, dtype),
                None => Err(PyRuntimeError::new_err(
                    "missing user-defined slice element",
                )),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_slice_normalization_handles_negative_steps() {
        assert_eq!(
            normalize_python_slice(None, None, -1, 5).unwrap(),
            AxisSelection::Slice {
                start: 0,
                end: 5,
                step: 1,
                reversed: true
            }
        );
        assert_eq!(
            normalize_python_slice(Some(4), Some(0), -2, 6).unwrap(),
            AxisSelection::Slice {
                start: 2,
                end: 5,
                step: 2,
                reversed: true
            }
        );
        assert_eq!(
            normalize_python_slice(Some(1), Some(4), -1, 6).unwrap(),
            AxisSelection::Slice {
                start: 0,
                end: 0,
                step: 1,
                reversed: false
            }
        );
        assert!(normalize_python_slice(None, None, 0, 5).is_err());
    }

    #[test]
    fn chunk_buckets_coalesce_within_chunks_and_split_gaps() {
        assert_eq!(
            chunk_buckets(&[9, 1, 0, 1, 8, 25], Some(4)),
            vec![(0, 2), (8, 10), (25, 26)]
        );
        assert_eq!(
            chunk_buckets(&[5, 2, 3, 10], None),
            vec![(2, 4), (5, 6), (10, 11)]
        );
        assert!(chunk_buckets(&[], Some(4)).is_empty());
    }

    #[test]
    fn reverse_axis_in_place_flips_target_axis_only() {
        let mut arr = ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1, 2, 3, 4, 5, 6]).unwrap();
        reverse_axis_in_place(&mut arr, 1);
        assert_eq!(arr.as_slice().unwrap(), &[3, 2, 1, 6, 5, 4]);
        reverse_axis_in_place(&mut arr, 0);
        assert_eq!(arr.as_slice().unwrap(), &[6, 5, 4, 3, 2, 1]);
    }
}
