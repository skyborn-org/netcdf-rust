//! Parallel pure-Rust multi-file metadata scanner and cross-file virtual slice reader (`MfNcStore`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use ndarray::{ArrayD, IxDyn};
use netcdf_core::{NcAttribute, NcDimension, NcFormat, NcType, NcVariable};
use netcdf_reader::{NcFile, NcReadable};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::cf::calendar_str;
use crate::indexing::{
    basic_slice_info, build_axis_plan, iterate_buckets_outer, parse_outer_axes,
    read_outer_with_reader, reverse_axis_in_place, AxisSelection,
};
use crate::{
    attrs_to_py_dict, dims_to_py_list, empty_object_array_py, format_str, group_by_path,
    make_open_options, nc_err_to_py, qualify_var_path, validate_num_threads, var_to_py_tuple,
};

struct FileMetadata {
    format: NcFormat,
    dimensions: Vec<NcDimension>,
    variables: Vec<NcVariable>,
    attributes: Vec<NcAttribute>,
    children: Vec<String>,
}

struct HandleCache {
    slots: Vec<Option<Arc<NcFile>>>,
    lru: VecDeque<usize>,
    cap: usize,
}

impl HandleCache {
    fn new(n_files: usize, cap: usize) -> Self {
        Self {
            slots: vec![None; n_files],
            lru: VecDeque::with_capacity(cap.min(n_files)),
            cap: cap.max(1),
        }
    }

    fn touch(&mut self, idx: usize) {
        if let Some(pos) = self.lru.iter().position(|&x| x == idx) {
            self.lru.remove(pos);
        }
        self.lru.push_back(idx);
    }

    fn insert(&mut self, idx: usize, file: Arc<NcFile>) {
        if self.slots[idx].is_some() {
            self.slots[idx] = Some(file);
            self.touch(idx);
            return;
        }
        while self.lru.len() >= self.cap {
            if let Some(evict) = self.lru.pop_front() {
                self.slots[evict] = None;
            }
        }
        self.slots[idx] = Some(file);
        self.lru.push_back(idx);
    }

    fn get(&mut self, idx: usize) -> Option<Arc<NcFile>> {
        let found = self.slots[idx].clone()?;
        self.touch(idx);
        Some(found)
    }
}

fn default_open_cap(n_files: usize) -> usize {
    const DEFAULT_MAX_CACHED_HANDLES: usize = 256;
    n_files.clamp(1, DEFAULT_MAX_CACHED_HANDLES)
}

fn effective_workers(num_threads: Option<usize>, n_tasks: usize) -> usize {
    let base = num_threads.unwrap_or_else(netcdf_planner::active_rayon_threads);
    base.max(1).min(n_tasks.max(1))
}

fn prefix_starts(lens: &[usize]) -> PyResult<Vec<usize>> {
    let mut starts = Vec::with_capacity(lens.len());
    let mut acc = 0usize;
    for &len in lens {
        starts.push(acc);
        acc = acc
            .checked_add(len)
            .ok_or_else(|| PyValueError::new_err("concatenated axis length overflows usize"))?;
    }
    Ok(starts)
}

fn extract_group_meta(file: &NcFile, group_path: Option<&str>) -> PyResult<FileMetadata> {
    let group = group_by_path(file, group_path)?;
    Ok(FileMetadata {
        format: file.format(),
        dimensions: group.dimensions.clone(),
        variables: group.variables.clone(),
        attributes: group.attributes.clone(),
        children: group.groups.iter().map(|g| g.name.clone()).collect(),
    })
}

fn map_file_range(
    axis_vals: &[usize],
    file_starts: &[usize],
    file_lens: &[usize],
) -> Vec<(usize, Vec<(usize, usize)>)> {
    let n_files = file_lens.len();
    let mut per_file: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_files];
    for (out_pos, &global_idx) in axis_vals.iter().enumerate() {
        let mut resolved = match file_starts.binary_search(&global_idx) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        while resolved + 1 < n_files && global_idx >= file_starts[resolved] + file_lens[resolved] {
            resolved += 1;
        }
        if resolved < n_files && global_idx >= file_starts[resolved] {
            let local = global_idx - file_starts[resolved];
            if local < file_lens[resolved] {
                per_file[resolved].push((out_pos, local));
            }
        }
    }
    per_file
        .into_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

fn axis_to_global_indices(sel: &AxisSelection) -> Vec<usize> {
    match sel {
        AxisSelection::Index(i) => vec![*i],
        AxisSelection::Slice {
            start,
            end,
            step,
            reversed,
        } => {
            let mut idxs: Vec<usize> = (*start..*end).step_by(*step).collect();
            if *reversed {
                idxs.reverse();
            }
            idxs
        }
        AxisSelection::Indices(v) => v.clone(),
    }
}

fn build_local_axes(
    parsed_axes: &[AxisSelection],
    concat_axis: usize,
    local_vals: &[usize],
    drop_concat: bool,
) -> (Vec<AxisSelection>, Vec<usize>) {
    let mut local_axes = parsed_axes.to_vec();
    let mut local_shape = Vec::with_capacity(parsed_axes.len());
    for (ax_i, sel) in local_axes.iter_mut().enumerate() {
        if ax_i == concat_axis {
            *sel = if drop_concat {
                AxisSelection::Index(local_vals[0])
            } else {
                AxisSelection::Indices(local_vals.to_vec())
            };
        }
        if let Some(len) = sel.output_len() {
            local_shape.push(len);
        }
    }
    (local_axes, local_shape)
}

fn out_concat_position(axes: &[AxisSelection], concat_axis: usize) -> Option<usize> {
    if matches!(axes[concat_axis], AxisSelection::Index(_)) {
        None
    } else {
        Some(
            axes[..concat_axis]
                .iter()
                .filter(|a| !matches!(a, AxisSelection::Index(_)))
                .count(),
        )
    }
}

#[derive(Clone, Copy)]
struct OpenSpec {
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    lossy_metadata: bool,
    max_read_bytes: Option<usize>,
}

impl OpenSpec {
    fn to_options(self) -> netcdf_reader::NcOpenOptions {
        make_open_options(
            self.chunk_cache_bytes,
            self.chunk_cache_slots,
            self.lossy_metadata,
            self.max_read_bytes,
        )
    }
}

type ConcatPiece<T> = (Vec<(usize, usize)>, ArrayD<T>);

/// Parallel pure-Rust multi-file NetCDF metadata scanner and virtual cross-file reader.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct MfNcStore {
    paths: Vec<String>,
    group_path: Option<String>,
    open_spec: OpenSpec,
    num_threads: Option<usize>,
    metas: Vec<FileMetadata>,
    cache: Mutex<HandleCache>,
}

impl MfNcStore {
    fn open_or_get(&self, idx: usize) -> PyResult<Arc<NcFile>> {
        {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| PyRuntimeError::new_err("MfNcStore handle cache poisoned"))?;
            if let Some(h) = guard.get(idx) {
                return Ok(h);
            }
        }
        let file = Arc::new(
            NcFile::open_with_options(&self.paths[idx], self.open_spec.to_options())
                .map_err(nc_err_to_py)?,
        );
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| PyRuntimeError::new_err("MfNcStore handle cache poisoned"))?;
        guard.insert(idx, Arc::clone(&file));
        Ok(file)
    }

    fn effective_threads(&self) -> Option<usize> {
        self.num_threads
            .or_else(netcdf_planner::current_scoped_threads)
    }

    fn read_concat_typed<'py, T>(
        &self,
        py: Python<'py>,
        full_path: &str,
        concat_axis: usize,
        file_lens: &[usize],
        axes: &[AxisSelection],
        out_shape: &[usize],
    ) -> PyResult<ArrayD<T>>
    where
        T: NcReadable + Clone + Default + Send + Sync,
    {
        if out_shape.contains(&0) {
            return Ok(ArrayD::<T>::default(IxDyn(out_shape)));
        }
        let file_starts = prefix_starts(file_lens)?;
        let global_vals = axis_to_global_indices(&axes[concat_axis]);
        let touched = map_file_range(&global_vals, &file_starts, file_lens);
        let out_c_ax = out_concat_position(axes, concat_axis);
        let drop_concat = out_c_ax.is_none();
        let workers = effective_workers(self.effective_threads(), touched.len());

        let pieces: Vec<ConcatPiece<T>> = py.detach(|| -> PyResult<_> {
            let next = AtomicUsize::new(0);
            let aborted = AtomicBool::new(false);
            let slots: Vec<Mutex<Option<ConcatPiece<T>>>> =
                (0..touched.len()).map(|_| Mutex::new(None)).collect();
            let first_err: Mutex<Option<PyErr>> = Mutex::new(None);

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        if aborted.load(Ordering::Relaxed) {
                            break;
                        }
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        if pos >= touched.len() {
                            break;
                        }
                        let (f_idx, ref mapping) = touched[pos];
                        let res = (|| -> PyResult<ArrayD<T>> {
                            let file = self.open_or_get(f_idx)?;
                            let local_vals: Vec<usize> = mapping.iter().map(|&(_, l)| l).collect();
                            let (local_axes, local_shape) =
                                build_local_axes(axes, concat_axis, &local_vals, drop_concat);
                            let var = file.variable(full_path).map_err(nc_err_to_py)?;
                            let chunk_shape = var.chunk_shape().map(|c| c.to_vec());
                            if let Some((sl_info, rev)) = basic_slice_info(&local_axes) {
                                let mut arr = file
                                    .read_variable_slice::<T>(full_path, &sl_info)
                                    .map_err(nc_err_to_py)?;
                                for r in rev {
                                    reverse_axis_in_place(&mut arr, r);
                                }
                                return Ok(arr);
                            }
                            let plans = local_axes
                                .iter()
                                .enumerate()
                                .map(|(i, sel)| {
                                    let chunk_len = chunk_shape
                                        .as_deref()
                                        .and_then(|cs| cs.get(i))
                                        .and_then(|&c| usize::try_from(c).ok());
                                    build_axis_plan(sel, chunk_len)
                                })
                                .collect::<PyResult<Vec<_>>>()?;
                            let mut local_out = ArrayD::<T>::default(IxDyn(&local_shape));
                            iterate_buckets_outer(&plans, &mut local_out, &|sl| {
                                file.read_variable_slice::<T>(full_path, sl)
                            })?;
                            Ok(local_out)
                        })();
                        match res {
                            Ok(arr) => {
                                if let Ok(mut g) = slots[pos].lock() {
                                    *g = Some((mapping.clone(), arr));
                                }
                            }
                            Err(e) => {
                                aborted.store(true, Ordering::Relaxed);
                                if let Ok(mut eg) = first_err.lock() {
                                    if eg.is_none() {
                                        *eg = Some(e);
                                    }
                                }
                                break;
                            }
                        }
                    });
                }
            });

            if let Some(err) = first_err.into_inner().ok().flatten() {
                return Err(err);
            }
            let mut collected = Vec::with_capacity(touched.len());
            for slot in slots {
                if let Some(pair) = slot.into_inner().ok().flatten() {
                    collected.push(pair);
                }
            }
            Ok(collected)
        })?;

        if let Some(c_ax) = out_c_ax {
            let mut out = ArrayD::<T>::default(IxDyn(out_shape));
            for (mapping, piece) in &pieces {
                for (piece_pos, &(out_pos, _)) in mapping.iter().enumerate() {
                    let src_view = piece.index_axis(ndarray::Axis(c_ax), piece_pos);
                    out.index_axis_mut(ndarray::Axis(c_ax), out_pos)
                        .assign(&src_view);
                }
            }
            Ok(out)
        } else {
            pieces
                .into_iter()
                .next()
                .map(|(_, arr)| arr)
                .ok_or_else(|| PyRuntimeError::new_err("no file matched concat index"))
        }
    }
}

#[pymethods]
impl MfNcStore {
    #[staticmethod]
    #[pyo3(signature = (
        paths,
        group_path=None,
        chunk_cache_bytes=67108864,
        chunk_cache_slots=521,
        lossy_metadata=false,
        max_open_files=None,
        max_read_bytes=None,
        num_threads=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors NcFileHandle::open options plus multi-file handle cap"
    )]
    fn open(
        py: Python<'_>,
        paths: Vec<String>,
        group_path: Option<String>,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        lossy_metadata: bool,
        max_open_files: Option<usize>,
        max_read_bytes: Option<usize>,
        num_threads: Option<usize>,
    ) -> PyResult<Self> {
        if paths.is_empty() {
            return Err(PyValueError::new_err("paths must be non-empty"));
        }
        if max_open_files == Some(0) {
            return Err(PyValueError::new_err("max_open_files must be positive"));
        }
        let checked_threads = validate_num_threads(num_threads)?;
        let open_spec = OpenSpec {
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
        };
        let cache_cap = max_open_files.unwrap_or_else(|| default_open_cap(paths.len()));
        let workers = effective_workers(
            checked_threads.or_else(netcdf_planner::current_scoped_threads),
            paths.len(),
        );

        let (metas, cache) = py.detach(|| -> PyResult<_> {
            let next = AtomicUsize::new(0);
            let aborted = AtomicBool::new(false);
            let meta_slots: Vec<Mutex<Option<FileMetadata>>> =
                (0..paths.len()).map(|_| Mutex::new(None)).collect();
            let handle_slots: Vec<Mutex<Option<Arc<NcFile>>>> =
                (0..paths.len()).map(|_| Mutex::new(None)).collect();
            let first_err: Mutex<Option<PyErr>> = Mutex::new(None);
            let grp_ref = group_path.as_deref();

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        if aborted.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if idx >= paths.len() {
                            break;
                        }
                        let opened = NcFile::open_with_options(&paths[idx], open_spec.to_options())
                            .map_err(nc_err_to_py)
                            .and_then(|file| {
                                let meta = extract_group_meta(&file, grp_ref)?;
                                Ok((file, meta))
                            });
                        match opened {
                            Ok((file, meta)) => {
                                if let Ok(mut mg) = meta_slots[idx].lock() {
                                    *mg = Some(meta);
                                }
                                if idx < cache_cap {
                                    if let Ok(mut hg) = handle_slots[idx].lock() {
                                        *hg = Some(Arc::new(file));
                                    }
                                }
                            }
                            Err(err) => {
                                aborted.store(true, Ordering::Relaxed);
                                if let Ok(mut eg) = first_err.lock() {
                                    if eg.is_none() {
                                        *eg = Some(err);
                                    }
                                }
                                break;
                            }
                        }
                    });
                }
            });

            if let Some(err) = first_err.into_inner().ok().flatten() {
                return Err(err);
            }
            let mut metas = Vec::with_capacity(paths.len());
            for slot in meta_slots {
                metas.push(
                    slot.into_inner()
                        .ok()
                        .flatten()
                        .ok_or_else(|| PyRuntimeError::new_err("missing scanned file metadata"))?,
                );
            }
            let mut cache = HandleCache::new(paths.len(), cache_cap);
            for (idx, slot) in handle_slots.into_iter().enumerate() {
                if let Some(h) = slot.into_inner().ok().flatten() {
                    cache.insert(idx, h);
                }
            }
            Ok((metas, cache))
        })?;

        Ok(Self {
            paths,
            group_path,
            open_spec,
            num_threads: checked_threads,
            metas,
            cache: Mutex::new(cache),
        })
    }

    #[getter]
    fn paths(&self) -> Vec<String> {
        self.paths.clone()
    }

    #[getter]
    fn num_files(&self) -> usize {
        self.paths.len()
    }

    #[getter]
    fn group_path(&self) -> Option<String> {
        self.group_path.clone()
    }

    /// Return scanned metadata for every file in input order:
    /// `(path, format, dims, vars, attrs, child_groups)`.
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let mut out = Vec::with_capacity(self.metas.len());
        for (path, meta) in self.paths.iter().zip(self.metas.iter()) {
            let dims = dims_to_py_list(py, &meta.dimensions)?;
            let vars_vec: Vec<Bound<'py, PyTuple>> = meta
                .variables
                .iter()
                .map(|v| var_to_py_tuple(py, v))
                .collect::<PyResult<_>>()?;
            let vars = PyList::new(py, vars_vec)?;
            let attrs = attrs_to_py_dict(py, &meta.attributes)?;
            let children = PyList::new(py, &meta.children)?;
            out.push(PyTuple::new(
                py,
                [
                    path.clone().into_pyobject(py)?.into_any(),
                    format_str(meta.format).into_pyobject(py)?.into_any(),
                    dims.into_any(),
                    vars.into_any(),
                    attrs.into_any(),
                    children.into_any(),
                ],
            )?);
        }
        Ok(PyList::new(py, out)?.unbind())
    }

    /// Return discovered CF time coordinate metadata dicts for each file.
    fn cf_time_coordinates<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let mut out = Vec::with_capacity(self.metas.len());
        for meta in &self.metas {
            let mut file_times = Vec::new();
            for v in &meta.variables {
                if let Some(dim) = v.coordinate_dimension() {
                    if let Ok(Some(tref)) = netcdf_reader::cf::time_ref_from_variable(v) {
                        let d = PyDict::new(py);
                        d.set_item("name", &v.name)?;
                        d.set_item("dimension", &dim.name)?;
                        d.set_item("size", dim.size)?;
                        let units = v
                            .attribute("units")
                            .and_then(|a| a.value.as_string())
                            .unwrap_or_default();
                        d.set_item("units", units)?;
                        d.set_item("calendar", calendar_str(tref.calendar))?;
                        file_times.push(d);
                    }
                }
            }
            out.push(PyList::new(py, file_times)?);
        }
        Ok(PyList::new(py, out)?.unbind())
    }

    /// Dispatch a cross-file outer/basic slice directly across overlapping files in Rust.
    #[pyo3(signature = (name, concat_axis, file_lengths, axes))]
    fn read_concat_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        concat_axis: usize,
        file_lengths: Vec<usize>,
        axes: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if file_lengths.len() != self.paths.len() {
            return Err(PyValueError::new_err(
                "file_lengths length must match number of files",
            ));
        }
        let first_var = self.metas[0]
            .variables
            .iter()
            .find(|v| v.name == name)
            .ok_or_else(|| PyKeyError::new_err(format!("variable '{name}' not found")))?;
        let base_shape = first_var.shape();
        if concat_axis >= base_shape.len() {
            return Err(PyValueError::new_err(format!(
                "concat_axis {concat_axis} out of range for rank {}",
                base_shape.len()
            )));
        }
        let mut virtual_shape = base_shape;
        let total_concat: u64 = file_lengths
            .iter()
            .try_fold(0u64, |acc, &l| acc.checked_add(u64::try_from(l).ok()?))
            .ok_or_else(|| PyValueError::new_err("virtual concat length overflows u64"))?;
        virtual_shape[concat_axis] = total_concat;

        let full_path = qualify_var_path(self.group_path.as_deref().unwrap_or(""), name);
        let (parsed_axes, out_shape) = parse_outer_axes(axes, &virtual_shape, &full_path)?;
        let dtype = first_var.dtype.clone();

        macro_rules! dispatch {
            ($ty:ty) => {{
                let arr = self.read_concat_typed::<$ty>(
                    py,
                    &full_path,
                    concat_axis,
                    &file_lengths,
                    &parsed_axes,
                    &out_shape,
                )?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }};
        }

        match dtype {
            NcType::Byte => dispatch!(i8),
            NcType::UByte => dispatch!(u8),
            NcType::Short => dispatch!(i16),
            NcType::UShort => dispatch!(u16),
            NcType::Int => dispatch!(i32),
            NcType::UInt => dispatch!(u32),
            NcType::Int64 => dispatch!(i64),
            NcType::UInt64 => dispatch!(u64),
            NcType::Float => dispatch!(f32),
            NcType::Double => dispatch!(f64),
            NcType::Char => {
                if out_shape.contains(&0) {
                    return Ok(ArrayD::<u8>::default(IxDyn(&out_shape))
                        .into_pyarray(py)
                        .into_any()
                        .unbind());
                }
                let file_starts = prefix_starts(&file_lengths)?;
                let global_vals = axis_to_global_indices(&parsed_axes[concat_axis]);
                let touched = map_file_range(&global_vals, &file_starts, &file_lengths);
                let out_c_ax = out_concat_position(&parsed_axes, concat_axis);
                let mut out = ArrayD::<u8>::default(IxDyn(&out_shape));
                for (f_idx, mapping) in touched {
                    let file = self.open_or_get(f_idx)?;
                    let local_vals: Vec<usize> = mapping.iter().map(|&(_, l)| l).collect();
                    let (local_axes, local_shape) = build_local_axes(
                        &parsed_axes,
                        concat_axis,
                        &local_vals,
                        out_c_ax.is_none(),
                    );
                    let var = file.variable(&full_path).map_err(nc_err_to_py)?;
                    let cs = var.chunk_shape().map(|c| c.to_vec());
                    let piece = read_outer_with_reader(
                        py,
                        &local_axes,
                        &local_shape,
                        cs.as_deref(),
                        |sl| file.read_char_slice(&full_path, sl),
                    )?;
                    if let Some(c_ax) = out_c_ax {
                        for (p_i, &(o_i, _)) in mapping.iter().enumerate() {
                            out.index_axis_mut(ndarray::Axis(c_ax), o_i)
                                .assign(&piece.index_axis(ndarray::Axis(c_ax), p_i));
                        }
                    } else {
                        return Ok(piece.into_pyarray(py).into_any().unbind());
                    }
                }
                Ok(out.into_pyarray(py).into_any().unbind())
            }
            NcType::String
            | NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => {
                if out_shape.contains(&0) {
                    return empty_object_array_py(py, &out_shape);
                }
                let file_starts = prefix_starts(&file_lengths)?;
                let global_vals = axis_to_global_indices(&parsed_axes[concat_axis]);
                let touched = map_file_range(&global_vals, &file_starts, &file_lengths);
                let out_c_ax = out_concat_position(&parsed_axes, concat_axis);
                let total_out = out_shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| PyValueError::new_err("output size overflows usize"))?;
                let mut out_items: Vec<Option<Py<PyAny>>> = (0..total_out).map(|_| None).collect();
                let mut out_strides = vec![1usize; out_shape.len()];
                for i in (0..out_shape.len()).rev().skip(1) {
                    out_strides[i] = out_strides[i + 1] * out_shape[i + 1];
                }
                for (f_idx, mapping) in touched {
                    let file = self.open_or_get(f_idx)?;
                    let var = file.variable(&full_path).map_err(nc_err_to_py)?;
                    let lshape = var.shape();
                    let local_vals: Vec<usize> = mapping.iter().map(|&(_, l)| l).collect();
                    let (local_axes, local_out_shape) = build_local_axes(
                        &parsed_axes,
                        concat_axis,
                        &local_vals,
                        out_c_ax.is_none(),
                    );
                    let piece_obj = crate::indexing::read_outer_object(
                        py,
                        crate::indexing::VarReadTarget {
                            file: &file,
                            full_path: full_path.clone(),
                            shape: &lshape,
                            chunk_shape: None,
                            threads: self.effective_threads(),
                        },
                        &dtype,
                        &local_axes,
                        &local_out_shape,
                    )?;
                    let Some(c_ax) = out_c_ax else {
                        return Ok(piece_obj);
                    };
                    let flat_piece: Vec<Py<PyAny>> =
                        piece_obj.bind(py).call_method0("ravel")?.extract()?;
                    let mut p_strides = vec![1usize; local_out_shape.len()];
                    for i in (0..local_out_shape.len()).rev().skip(1) {
                        p_strides[i] = p_strides[i + 1] * local_out_shape[i + 1];
                    }
                    for (p_flat, item) in flat_piece.into_iter().enumerate() {
                        let mut rem = p_flat;
                        let mut o_flat = 0usize;
                        for d in 0..local_out_shape.len() {
                            let c = rem / p_strides[d];
                            rem %= p_strides[d];
                            let o_c = if d == c_ax { mapping[c].0 } else { c };
                            o_flat += o_c * out_strides[d];
                        }
                        out_items[o_flat] = Some(item);
                    }
                }
                let final_items: Vec<Py<PyAny>> = out_items
                    .into_iter()
                    .map(|x| x.unwrap_or_else(|| py.None()))
                    .collect();
                let arr = ArrayD::from_shape_vec(IxDyn(&out_shape), final_items)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }
        }
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MfNcStore>()?;
    Ok(())
}
