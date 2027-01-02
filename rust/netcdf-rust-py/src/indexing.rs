//! Rust-native negative-step reversal and chunk-bucketed sparse scatter for
//! `OuterIndexer` and `VectorizedIndexer` selections.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::ffi_detach::detach_scoped;

use ndarray::{ArrayD, IxDyn};
use netcdf_core::{NcSliceInfo, NcSliceInfoElem, NcType, NcValue};
use netcdf_reader::scatter::{
    reverse_axis_in_place, row_major_strides, scatter_slab_recursive, scatter_slab_strided,
    scatter_vectorized_bucket_indexed, scatter_vectorized_bucket_strided, ScatterScalar,
};
use netcdf_reader::{NcFile, NcReadable};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::{
    array_to_object_py, empty_object_array_py, empty_udt_array_py, nc_err_to_py, read_strings_py,
    read_structured_or_dict_py, typed_value_to_py, udt_values_slice_to_py, validate_udt_modes,
};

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
    pub(crate) shape: &'a [u64],
    pub(crate) chunk_shape: Option<&'a [u64]>,
    pub(crate) threads: Option<usize>,
    pub(crate) io_cap: Option<usize>,
    pub(crate) decoupled_cfg: Option<(usize, usize, usize)>,
    pub(crate) counter: Option<&'a std::sync::atomic::AtomicU64>,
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

fn read_slab_generic_with_io<T>(
    file: &NcFile,
    path: &str,
    sel: &NcSliceInfo,
    threads: Option<usize>,
    decoupled_cfg: Option<(usize, usize, usize)>,
    counter: Option<&std::sync::atomic::AtomicU64>,
) -> netcdf_reader::Result<ArrayD<T>>
where
    T: NcReadable + Copy + Send + Sync,
{
    if let Some((io_conc, eff_threads, prefetch_bytes)) = decoupled_cfg {
        let eff_t = threads.unwrap_or(eff_threads).max(1);
        if io_conc < eff_t {
            let (arr, used_pipeline) = netcdf_planner::run_with_threads(Some(eff_t), || {
                file.read_variable_slice_decoupled::<T>(path, sel, io_conc, eff_t, prefetch_bytes)
            })?;
            if used_pipeline {
                if let Some(c) = counter {
                    c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            return Ok(arr);
        }
    }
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

pub(crate) fn cap_threads_by_io(threads: Option<usize>, io_cap: Option<usize>) -> Option<usize> {
    match io_cap {
        Some(cap) => {
            let base = threads
                .or_else(netcdf_planner::current_scoped_threads)
                .unwrap_or_else(netcdf_planner::effective_parallelism);
            Some(base.min(cap.max(1)).max(1))
        }
        None => threads,
    }
}

fn bucket_worker_count(total: usize, threads: Option<usize>, io_cap: Option<usize>) -> usize {
    let eff = threads.or_else(netcdf_planner::current_scoped_threads);
    if total <= 1 || eff == Some(1) {
        return 1;
    }
    let base = eff
        .unwrap_or_else(netcdf_planner::effective_parallelism)
        .clamp(1, 8)
        .min(total);
    match io_cap {
        Some(cap) => base.min(cap.max(1)),
        None => base,
    }
}

type SlabReader<'a, T> =
    dyn Fn(&NcSliceInfo, Option<usize>) -> netcdf_reader::Result<ArrayD<T>> + Sync + 'a;

fn fetch_slabs_bounded<T: Send>(
    selections: &[NcSliceInfo],
    workers: usize,
    read_slab: &SlabReader<'_, T>,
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

struct OuterBucketJob {
    sel: NcSliceInfo,
    out_lists: Vec<Vec<usize>>,
    local_lists: Vec<Vec<usize>>,
}

pub(crate) fn iterate_buckets_outer<T: ScatterScalar + Send>(
    plans: &[AxisPlan],
    out: &mut ArrayD<T>,
    threads: Option<usize>,
    read_slab: &(dyn Fn(&NcSliceInfo) -> netcdf_reader::Result<ArrayD<T>> + Sync),
) -> PyResult<()> {
    iterate_buckets_outer_with_threads(plans, out, threads, None, threads, &|sel, t| {
        netcdf_planner::run_with_resolved(t, || read_slab(sel))
    })
}

fn build_outer_bucket_jobs(plans: &[AxisPlan]) -> PyResult<(Vec<OuterBucketJob>, usize)> {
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
    Ok((jobs, kept_count))
}

fn build_outer_axis_plans(
    axes: &[AxisSelection],
    chunk_shape: Option<&[u64]>,
) -> PyResult<Vec<AxisPlan>> {
    axes.iter()
        .enumerate()
        .map(|(i, sel)| {
            let chunk_len = chunk_shape
                .and_then(|cs| cs.get(i))
                .and_then(|&c| usize::try_from(c).ok());
            build_axis_plan(sel, chunk_len)
        })
        .collect()
}

#[inline(never)]
fn iterate_buckets_outer_with_threads<T: ScatterScalar + Send>(
    plans: &[AxisPlan],
    out: &mut ArrayD<T>,
    threads: Option<usize>,
    io_cap: Option<usize>,
    io_threads: Option<usize>,
    read_slab: &SlabReader<'_, T>,
) -> PyResult<()> {
    let (jobs, kept_count) = build_outer_bucket_jobs(plans)?;
    let workers = bucket_worker_count(jobs.len(), threads, io_cap);
    let out_strides = row_major_strides(out.shape());
    let batch_size = workers.max(1);
    let mut sels = Vec::with_capacity(batch_size);
    for job_batch in jobs.chunks(batch_size) {
        sels.clear();
        sels.extend(job_batch.iter().map(|j| j.sel.clone()));
        let slabs = fetch_slabs_bounded(&sels, workers, read_slab, io_threads)?;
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
    threads: Option<usize>,
    io_cap: Option<usize>,
    read_slab: impl Fn(&NcSliceInfo) -> netcdf_reader::Result<ArrayD<T>> + Send + Sync,
) -> PyResult<ArrayD<T>>
where
    T: ScatterScalar + Default + Send,
{
    read_outer_with_threads(
        py,
        axes,
        out_shape,
        chunk_shape,
        threads,
        io_cap,
        &|sel, t| netcdf_planner::run_with_resolved(t, || read_slab(sel)),
    )
}

#[inline(never)]
pub(crate) fn read_outer_with_threads<'py, T>(
    py: Python<'py>,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    io_cap: Option<usize>,
    read_slab: &SlabReader<'_, T>,
) -> PyResult<ArrayD<T>>
where
    T: ScatterScalar + Default + Send,
{
    read_outer_with_mode(
        py,
        axes,
        out_shape,
        chunk_shape,
        threads,
        io_cap,
        false,
        read_slab,
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared outer-slice dispatcher distinguishing coupled vs decoupled slab readers"
)]
fn read_outer_with_mode<'py, T>(
    py: Python<'py>,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    io_cap: Option<usize>,
    allow_decoupled: bool,
    read_slab: &SlabReader<'_, T>,
) -> PyResult<ArrayD<T>>
where
    T: ScatterScalar + Default + Send,
{
    if out_shape.contains(&0) {
        return Ok(ArrayD::<T>::default(IxDyn(out_shape)));
    }
    let io_threads = if allow_decoupled {
        threads
    } else {
        cap_threads_by_io(threads, io_cap)
    };
    if let Some((slice_info, rev_axes)) = basic_slice_info(axes) {
        let mut arr = detach_scoped(py, io_threads, || read_slab(&slice_info, io_threads))
            .map_err(nc_err_to_py)?;
        for ax in rev_axes {
            reverse_axis_in_place(&mut arr, ax);
        }
        return Ok(arr);
    }

    let plans = build_outer_axis_plans(axes, chunk_shape)?;
    let mut out = ArrayD::<T>::default(IxDyn(out_shape));
    detach_scoped(py, threads, || {
        iterate_buckets_outer_with_threads(&plans, &mut out, threads, io_cap, io_threads, read_slab)
    })?;
    Ok(out)
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "extends read_outer_typed with optional decoupled prefetch configuration and telemetry counter"
)]
pub(crate) fn read_outer_typed_with_io<'py, T>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    decoupled_cfg: Option<(usize, usize, usize)>,
    counter: Option<&std::sync::atomic::AtomicU64>,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + ScatterScalar + Default + Copy + Send + Sync,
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
    let reader = move |sel: &NcSliceInfo, t: Option<usize>| {
        read_slab_generic_with_io::<T>(&file_ref, &path_ref, sel, t, decoupled_cfg, counter)
    };
    let io_cap = decoupled_cfg.map(|(io, _, _)| io);
    let arr = read_outer_with_mode(
        py,
        axes,
        out_shape,
        chunk_shape,
        threads,
        io_cap,
        decoupled_cfg.is_some(),
        &reader,
    )?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

#[expect(
    clippy::too_many_arguments,
    reason = "extends read_outer_char with optional I/O concurrency ceiling"
)]
pub(crate) fn read_outer_char<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    axes: &[AxisSelection],
    out_shape: &[usize],
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    io_cap: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let file_ref = Arc::clone(file);
    let path_ref = full_path;
    let reader =
        move |sel: &NcSliceInfo, t: Option<usize>| read_char_slab(&file_ref, &path_ref, sel, t);
    let arr = read_outer_with_threads(py, axes, out_shape, chunk_shape, threads, io_cap, &reader)?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

struct VectorizedDispatch<'a> {
    vec_spans: Vec<Vec<(usize, usize)>>,
    vec_raw_axes: Vec<usize>,
    slice_axes_meta: Vec<(usize, usize, usize, bool)>,
    vec_strides: Vec<usize>,
    out_strides: Vec<usize>,
    slice_total: usize,
    jobs: Vec<(Vec<usize>, Vec<usize>, NcSliceInfo)>,
    vec_indices: Vec<&'a [usize]>,
}

fn prepare_vectorized_dispatch<'a>(
    plan: &'a VectorizedPlan,
    chunk_shape: Option<&[u64]>,
) -> PyResult<VectorizedDispatch<'a>> {
    let VectorizedPlan {
        axes,
        out_shape,
        insert_pos,
        vec_shape,
        vec_len,
    } = plan;
    let insert_pos = *insert_pos;
    let vec_len = *vec_len;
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

    let vec_indices: Vec<&'a [usize]> = vec_raw_axes
        .iter()
        .map(|&ax_i| match &axes[ax_i] {
            VecAxis::VecIndex(vals) => Ok(vals.as_slice()),
            _ => Err(PyRuntimeError::new_err("expected vectorized axis")),
        })
        .collect::<PyResult<_>>()?;

    Ok(VectorizedDispatch {
        vec_spans,
        vec_raw_axes,
        slice_axes_meta,
        vec_strides,
        out_strides,
        slice_total,
        jobs,
        vec_indices,
    })
}

/// Read vectorized selection by grouping points by chunk bucket so each touched chunk is read once.
#[inline(never)]
fn read_vectorized_with_threads<'py, T>(
    py: Python<'py>,
    plan: &VectorizedPlan,
    chunk_shape: Option<&[u64]>,
    threads: Option<usize>,
    io_cap: Option<usize>,
    read_slab: &SlabReader<'_, T>,
) -> PyResult<ArrayD<T>>
where
    T: ScatterScalar + Default + Send,
{
    if plan.out_shape.contains(&0) {
        return Ok(ArrayD::<T>::default(IxDyn(&plan.out_shape)));
    }
    let dispatch = prepare_vectorized_dispatch(plan, chunk_shape)?;
    let mut out = ArrayD::<T>::default(IxDyn(&plan.out_shape));
    let workers = bucket_worker_count(dispatch.jobs.len(), threads, io_cap);
    let batch_size = workers.max(1);
    let mut sels = Vec::with_capacity(batch_size);
    let mut vec_span_starts = vec![0usize; dispatch.vec_raw_axes.len()];
    detach_scoped(py, threads, || -> PyResult<()> {
        for job_batch in dispatch.jobs.chunks(batch_size) {
            sels.clear();
            sels.extend(job_batch.iter().map(|(_, _, sel)| sel.clone()));
            let slabs = fetch_slabs_bounded(&sels, workers, read_slab, threads)?;
            for ((bucket_key, pts, _), slab) in job_batch.iter().zip(slabs) {
                for (k, start_slot) in vec_span_starts.iter_mut().enumerate() {
                    *start_slot = dispatch.vec_spans[k][bucket_key[k]].0;
                }
                let slab_strides = row_major_strides(slab.shape());
                if let (Some(slab_slice), Some(out_slice)) = (slab.as_slice(), out.as_slice_mut()) {
                    scatter_vectorized_bucket_strided(
                        slab_slice,
                        out_slice,
                        &slab_strides,
                        &dispatch.out_strides,
                        &dispatch.vec_strides,
                        plan.insert_pos,
                        &dispatch.vec_raw_axes,
                        &dispatch.vec_indices,
                        &vec_span_starts,
                        pts,
                        &dispatch.slice_axes_meta,
                        dispatch.slice_total,
                    );
                } else {
                    scatter_vectorized_bucket_indexed(
                        &slab,
                        &mut out,
                        plan.axes.len(),
                        plan.out_shape.len(),
                        &dispatch.vec_strides,
                        plan.insert_pos,
                        &dispatch.vec_raw_axes,
                        &dispatch.vec_indices,
                        &vec_span_starts,
                        pts,
                        &dispatch.slice_axes_meta,
                        dispatch.slice_total,
                    );
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

#[inline(never)]
pub(crate) fn read_vectorized_typed<'py, T>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    plan: &VectorizedPlan,
) -> PyResult<Py<PyAny>>
where
    T: NcReadable + numpy::Element + ScatterScalar + Default + Copy + Send + Sync,
{
    let file_ref = Arc::clone(target.file);
    let path_ref = target.full_path;
    let threads = target.threads;
    let decoupled_cfg = target.decoupled_cfg;
    let counter = target.counter;
    let reader = move |sel: &NcSliceInfo, t: Option<usize>| {
        read_slab_generic_with_io::<T>(&file_ref, &path_ref, sel, t, decoupled_cfg, counter)
    };
    let arr = read_vectorized_with_threads(
        py,
        plan,
        target.chunk_shape,
        threads,
        target.io_cap,
        &reader,
    )?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

pub(crate) fn read_vectorized_char<'py>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    plan: &VectorizedPlan,
) -> PyResult<Py<PyAny>> {
    let file_ref = Arc::clone(target.file);
    let path_ref = target.full_path;
    let threads = cap_threads_by_io(target.threads, target.io_cap);
    let reader =
        move |sel: &NcSliceInfo, t: Option<usize>| read_char_slab(&file_ref, &path_ref, sel, t);
    let arr = read_vectorized_with_threads(
        py,
        plan,
        target.chunk_shape,
        threads,
        target.io_cap,
        &reader,
    )?;
    Ok(arr.into_pyarray(py).into_any().unbind())
}

fn udt_option_values_to_py<'py>(
    py: Python<'py>,
    dtype: &NcType,
    values: &ArrayD<Option<NcValue>>,
    out_shape: &[usize],
    decode_complex: bool,
    compound_mode: &str,
    enum_mode: &str,
) -> PyResult<Py<PyAny>> {
    let mut refs = Vec::with_capacity(values.len());
    for item in values.iter() {
        let inner = item
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("missing user-defined slice element"))?;
        refs.push(inner);
    }
    udt_values_slice_to_py(
        py,
        dtype,
        &refs,
        out_shape,
        decode_complex,
        compound_mode,
        enum_mode,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards outer selection target together with complex, compound, and enum decode modes"
)]
pub(crate) fn read_outer_object_with_modes<'py>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    dtype: &NcType,
    axes: &[AxisSelection],
    out_shape: &[usize],
    decode_complex: bool,
    compound_mode: &str,
    enum_mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_udt_modes(compound_mode, enum_mode)?;
    if out_shape.contains(&0) {
        return empty_udt_array_py(
            py,
            dtype,
            out_shape,
            decode_complex,
            compound_mode,
            enum_mode,
        );
    }
    let file_cloned = Arc::clone(target.file);
    let full_path = target.full_path;
    let threads = cap_threads_by_io(target.threads, target.io_cap);
    let io_cap = target.io_cap;
    if out_shape.is_empty() && axes.is_empty() {
        return match dtype {
            NcType::String => read_strings_py(
                py,
                &file_cloned,
                full_path,
                target.shape,
                None,
                out_shape,
                threads,
            ),
            _ => read_structured_or_dict_py(
                py,
                &file_cloned,
                full_path,
                dtype,
                None,
                out_shape,
                threads,
                decode_complex,
                compound_mode,
                enum_mode,
            ),
        };
    }
    match dtype {
        NcType::String => {
            let reader = move |sel: &NcSliceInfo, t: Option<usize>| {
                read_strings_slab(&file_cloned, &full_path, sel, t)
            };
            let arr = read_outer_with_threads(
                py,
                axes,
                out_shape,
                target.chunk_shape,
                threads,
                io_cap,
                &reader,
            )?;
            array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
        }
        _ => {
            let reader = move |sel: &NcSliceInfo, t: Option<usize>| {
                read_user_defined_slab(&file_cloned, &full_path, sel, t)
            };
            let values = read_outer_with_threads(
                py,
                axes,
                out_shape,
                target.chunk_shape,
                threads,
                io_cap,
                &reader,
            )?;
            udt_option_values_to_py(
                py,
                dtype,
                &values,
                out_shape,
                decode_complex,
                compound_mode,
                enum_mode,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards vectorized selection target together with complex, compound, and enum decode modes"
)]
pub(crate) fn read_vectorized_object<'py>(
    py: Python<'py>,
    target: VarReadTarget<'_>,
    dtype: &NcType,
    plan: &VectorizedPlan,
    decode_complex: bool,
    compound_mode: &str,
    enum_mode: &str,
) -> PyResult<Py<PyAny>> {
    validate_udt_modes(compound_mode, enum_mode)?;
    if plan.out_shape.contains(&0) {
        return empty_udt_array_py(
            py,
            dtype,
            &plan.out_shape,
            decode_complex,
            compound_mode,
            enum_mode,
        );
    }
    let file_cloned = Arc::clone(target.file);
    let full_path = target.full_path;
    let threads = cap_threads_by_io(target.threads, target.io_cap);
    let io_cap = target.io_cap;
    match dtype {
        NcType::String => {
            let reader = move |sel: &NcSliceInfo, t: Option<usize>| {
                read_strings_slab(&file_cloned, &full_path, sel, t)
            };
            let arr = read_vectorized_with_threads(
                py,
                plan,
                target.chunk_shape,
                threads,
                io_cap,
                &reader,
            )?;
            array_to_object_py(py, &arr, |s| Ok(s.into_pyobject(py)?.into_any().unbind()))
        }
        _ => {
            let reader = move |sel: &NcSliceInfo, t: Option<usize>| {
                read_user_defined_slab(&file_cloned, &full_path, sel, t)
            };
            let values = read_vectorized_with_threads(
                py,
                plan,
                target.chunk_shape,
                threads,
                io_cap,
                &reader,
            )?;
            udt_option_values_to_py(
                py,
                dtype,
                &values,
                &plan.out_shape,
                decode_complex,
                compound_mode,
                enum_mode,
            )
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

    #[test]
    fn bucket_worker_count_honors_io_cap() {
        assert_eq!(bucket_worker_count(8, Some(4), None), 4);
        assert_eq!(bucket_worker_count(8, Some(4), Some(1)), 1);
        assert_eq!(bucket_worker_count(8, Some(6), Some(2)), 2);
        assert_eq!(bucket_worker_count(8, Some(4), Some(0)), 1);
        assert_eq!(bucket_worker_count(1, Some(4), Some(2)), 1);
        assert_eq!(bucket_worker_count(8, Some(1), Some(4)), 1);
    }
}
