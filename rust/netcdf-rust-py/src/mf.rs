//! Parallel pure-Rust multi-file metadata scanner and cross-file virtual
//! slice reader (`MfNcStore`) governed by `netcdf_planner::PlannedSession`.

use std::collections::{BTreeMap, VecDeque};
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::ffi_detach::{detach_scoped, detach_serial};

use ndarray::{ArrayD, IxDyn};
use netcdf_core::{
    NcAttribute, NcDimension, NcFormat, NcSliceInfo, NcSliceInfoElem, NcStorageMode, NcType,
    NcVariable,
};
use netcdf_planner::{
    AutoStreamMode, MultiFilePlan, MultiFileRequest, PlannedSession as RsPlannedSession,
    ResourceBudget as RsResourceBudget,
};
use netcdf_reader::scatter::{
    fill_mapped_slots, reverse_axis_in_place, scatter_piece_into_ptr, ScatterScalar,
};
use netcdf_reader::{
    complex_compound_kind, ChunkSlicePlan, ComplexKind, Dataset, NcFile, NcReadable,
    DEFAULT_COALESCE_MAX_GAP_BYTES, DEFAULT_COALESCE_MAX_SPAN_BYTES,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::cf::calendar_str;
use crate::indexing::{
    basic_slice_info, build_axis_plan, checked_shape_elems, iterate_buckets_outer,
    parse_outer_axes, read_outer_with_reader, row_major_strides_checked, AxisSelection,
};
use crate::planner::{multifile_plan_to_dict, policy_from_py_opt, PlannedSession};
use crate::{
    apply_cache_preemption, attrs_to_py_dict, bytes_to_numpy_array, complex_kind_tag,
    dims_to_py_list, empty_object_array_py, empty_udt_array_py, format_str, group_by_path,
    make_open_options, nc_err_to_py, parse_storage_mode, qualify_var_path, storage_mode_str,
    validate_num_threads, validate_preemption, var_to_py_tuple, ManifestSummary,
};

fn complex_kinds_py_dict<'py>(
    py: Python<'py>,
    vars: &[NcVariable],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for v in vars {
        if let Some(tag) = complex_kind_tag(&v.dtype) {
            d.set_item(&v.name, tag)?;
        }
    }
    Ok(d)
}

struct FileMetadata {
    format: NcFormat,
    dimensions: Vec<NcDimension>,
    variables: Vec<NcVariable>,
    attributes: Vec<NcAttribute>,
    children: Vec<String>,
    manifests: BTreeMap<String, ManifestSummary>,
}

struct FdState {
    live: usize,
    peak: usize,
    release_epoch: u64,
}

struct FdTracker {
    cap: usize,
    state: Mutex<FdState>,
    cv: Condvar,
}

impl FdTracker {
    fn new(cap: usize) -> Arc<Self> {
        Arc::new(Self {
            cap: cap.max(1),
            state: Mutex::new(FdState {
                live: 0,
                peak: 0,
                release_epoch: 0,
            }),
            cv: Condvar::new(),
        })
    }

    fn release_slot(&self) {
        let mut st = lock_unpoisoned(&self.state);
        st.live = st.live.saturating_sub(1);
        st.release_epoch = st.release_epoch.wrapping_add(1);
        self.cv.notify_all();
    }
}

struct FdReservation {
    tracker: Arc<FdTracker>,
}

impl Drop for FdReservation {
    fn drop(&mut self) {
        self.tracker.release_slot();
    }
}

struct TrackedNcFile {
    file: Arc<NcFile>,
    leases: AtomicUsize,
    // Declaration order guarantees `file` closes before `_slot` releases the FD slot.
    _slot: FdReservation,
}

impl std::ops::Deref for TrackedNcFile {
    type Target = NcFile;
    fn deref(&self) -> &NcFile {
        &self.file
    }
}

struct LeasedNcFile {
    inner: Arc<TrackedNcFile>,
}

impl LeasedNcFile {
    fn from_initial(arc: Arc<TrackedNcFile>) -> Self {
        Self { inner: arc }
    }

    fn acquire(arc: Arc<TrackedNcFile>) -> Self {
        arc.leases.fetch_add(1, Ordering::AcqRel);
        Self { inner: arc }
    }

    fn file_arc(&self) -> &Arc<NcFile> {
        &self.inner.file
    }
}

impl std::ops::Deref for LeasedNcFile {
    type Target = NcFile;
    fn deref(&self) -> &NcFile {
        &self.inner.file
    }
}

impl Drop for LeasedNcFile {
    fn drop(&mut self) {
        if self.inner.leases.fetch_sub(1, Ordering::AcqRel) == 1 {
            let tracker = &self.inner._slot.tracker;
            let mut st = lock_unpoisoned(&tracker.state);
            st.release_epoch = st.release_epoch.wrapping_add(1);
            tracker.cv.notify_all();
        }
    }
}

struct HandleCache {
    slots: Vec<Option<Arc<TrackedNcFile>>>,
    lru: VecDeque<usize>,
    cap: usize,
    peak_live: usize,
}

impl HandleCache {
    fn new(n_files: usize, cap: usize) -> Self {
        Self {
            slots: vec![None; n_files],
            lru: VecDeque::with_capacity(cap.min(n_files)),
            cap: cap.max(1),
            peak_live: 0,
        }
    }

    fn permute(&mut self, order: &[usize]) {
        let n = order.len();
        let mut old_to_new = vec![0usize; n];
        for (new_idx, &old_idx) in order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }
        let mut old_slots = std::mem::take(&mut self.slots);
        self.slots.reserve(n);
        for &old_idx in order {
            self.slots.push(old_slots[old_idx].take());
        }
        for slot_idx in &mut self.lru {
            *slot_idx = old_to_new[*slot_idx];
        }
    }

    fn touch(&mut self, idx: usize) {
        if let Some(pos) = self.lru.iter().position(|&x| x == idx) {
            self.lru.remove(pos);
        }
        self.lru.push_back(idx);
    }

    fn evict_one_unleased(&mut self) -> Option<Arc<TrackedNcFile>> {
        let pos = self.lru.iter().position(|&slot_idx| {
            self.slots[slot_idx]
                .as_ref()
                .is_some_and(|h| h.leases.load(Ordering::Acquire) == 0)
        })?;
        let slot_idx = self.lru.remove(pos)?;
        self.slots[slot_idx].take()
    }

    fn insert(&mut self, idx: usize, file: Arc<TrackedNcFile>) -> Vec<Arc<TrackedNcFile>> {
        let mut dropped = Vec::new();
        if let Some(old) = self.slots[idx].replace(file) {
            dropped.push(old);
            self.touch(idx);
            return dropped;
        }
        while self.lru.len() >= self.cap {
            if let Some(ev) = self.evict_one_unleased() {
                dropped.push(ev);
            } else {
                break;
            }
        }
        self.lru.push_back(idx);
        if self.lru.len() > self.peak_live {
            self.peak_live = self.lru.len();
        }
        dropped
    }

    fn get_leased(&mut self, idx: usize) -> Option<LeasedNcFile> {
        let found = self.slots[idx].clone()?;
        // Increment lease count while holding `MfState` lock so `evict_one_unleased`
        // can never observe `leases == 0` for a handle about to be returned.
        let leased = LeasedNcFile::acquire(found);
        self.touch(idx);
        Some(leased)
    }

    fn clear(&mut self) -> Vec<Arc<TrackedNcFile>> {
        self.lru.clear();
        let mut dropped = Vec::new();
        for slot in &mut self.slots {
            if let Some(handle) = slot.take() {
                dropped.push(handle);
            }
        }
        dropped
    }
}

struct MfState {
    paths: Vec<String>,
    metas: Vec<FileMetadata>,
    cache: HandleCache,
    generation: u64,
}

#[derive(Debug, Clone, Default)]
struct MfTelemetry {
    files_scanned: usize,
    waves_executed: u64,
    spans_executed: u64,
    shrink_events: u64,
    coalesce_events: u64,
    last_batch_window: usize,
    last_pool_threads: usize,
    peak_observed_rss_bytes: u64,
    decoupled_pipeline_runs: u64,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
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

fn extract_group_meta(
    file: &NcFile,
    group_path: Option<&str>,
    collect_manifests: bool,
) -> PyResult<FileMetadata> {
    let group = group_by_path(file, group_path)?;
    let prefix = group_path.unwrap_or("").trim_matches('/');
    let mut manifests = BTreeMap::new();
    if collect_manifests {
        for var in &group.variables {
            let full_path = qualify_var_path(prefix, &var.name);
            let summary = match file.chunk_manifest(&full_path) {
                Ok(Some(manifest)) => ManifestSummary::from_hdf5(&manifest),
                Ok(None) => ManifestSummary::from_classic_var(var),
                Err(_) => ManifestSummary::from_classic_var(var),
            };
            manifests.insert(var.name.clone(), summary);
        }
    }
    Ok(FileMetadata {
        format: file.format(),
        dimensions: group.dimensions.clone(),
        variables: group.variables.clone(),
        attributes: group.attributes.clone(),
        children: group.groups.iter().map(|g| g.name.clone()).collect(),
        manifests,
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

fn validate_permutation(order: &[usize], expected: usize) -> PyResult<()> {
    if order.len() != expected {
        return Err(PyValueError::new_err(format!(
            "order length {} does not match file count {expected}",
            order.len()
        )));
    }
    let mut seen = vec![false; expected];
    for &idx in order {
        if idx >= expected {
            return Err(PyValueError::new_err(format!(
                "order index {idx} out of bounds for {expected} files"
            )));
        }
        if seen[idx] {
            return Err(PyValueError::new_err(format!(
                "duplicate index {idx} in reorder permutation"
            )));
        }
        seen[idx] = true;
    }
    Ok(())
}

#[derive(Clone)]
struct OpenSpec {
    chunk_cache_bytes: usize,
    chunk_cache_slots: usize,
    lossy_metadata: bool,
    max_read_bytes: Option<usize>,
    storage_mode: NcStorageMode,
    chunk_cache_preemption: Option<f64>,
    max_chunk_bytes: Option<usize>,
    max_object_header_bytes: Option<usize>,
    max_metadata_cache_bytes: Option<usize>,
    security: Option<crate::security::PySecurityLimits>,
    offline_storage_policy: netcdf_reader::OfflineStoragePolicy,
    remote: Option<Arc<crate::remote::RemoteMfSpec>>,
}

impl OpenSpec {
    fn open_file(&self, path: &str) -> PyResult<NcFile> {
        let is_remote = crate::remote::is_remote_mf_url(path);
        let eff_mode = if is_remote {
            NcStorageMode::BlockCache
        } else {
            self.storage_mode
        };
        let mut opts = make_open_options(
            self.chunk_cache_bytes,
            self.chunk_cache_slots,
            self.lossy_metadata,
            self.max_read_bytes,
            eff_mode,
        );
        crate::security::apply_security_opt(
            &mut opts,
            self.security,
            self.max_chunk_bytes,
            self.max_object_header_bytes,
            self.max_metadata_cache_bytes,
        );
        let file = if is_remote {
            crate::remote::open_remote_ncfile(path, self.remote.as_deref(), opts)?
        } else {
            NcFile::open_with_offline_policy(path, opts, self.offline_storage_policy)
                .map_err(nc_err_to_py)?
        };
        apply_cache_preemption(
            &file,
            self.chunk_cache_bytes,
            self.chunk_cache_slots,
            self.chunk_cache_preemption,
        )?;
        Ok(file)
    }
}

#[derive(Clone, Copy)]
struct SendOutPtr {
    ptr: *mut u8,
    byte_len: usize,
}

// SAFETY: `SendOutPtr` provides no safe dereference. Callers keep the backing
// allocation alive across all tasks and guarantee disjoint write coordinates.
unsafe impl Send for SendOutPtr {}
// SAFETY: same lifetime and disjoint-write contract as `Send` above.
unsafe impl Sync for SendOutPtr {}

enum FileDest {
    Direct {
        elem_offset: usize,
        elem_len: usize,
    },
    Mapped {
        axis: usize,
        out_map: Vec<usize>,
        dst_strides: Vec<usize>,
    },
}

struct RegularConcatJob {
    sl_info: NcSliceInfo,
    dest: FileDest,
}

enum WaveJobKind {
    Chunked {
        dataset: Box<Dataset>,
        plan: Box<ChunkSlicePlan>,
        dest: FileDest,
        _lease: LeasedNcFile,
    },
    FallbackDirect {
        file: LeasedNcFile,
        sl_info: NcSliceInfo,
        elem_offset: usize,
        elem_len: usize,
    },
    FallbackScatter {
        file: LeasedNcFile,
        mapping: Vec<(usize, usize)>,
        local_axes: Vec<AxisSelection>,
        local_shape: Vec<usize>,
    },
}

struct ChunkedDest<'a> {
    ptr: *mut u8,
    len: usize,
    strides: Option<&'a [usize]>,
    remap: Option<(usize, &'a [usize])>,
}

fn chunked_dest_raw(dest: &FileDest, out_buf: SendOutPtr, elem_bytes: usize) -> ChunkedDest<'_> {
    match dest {
        FileDest::Direct {
            elem_offset,
            elem_len,
        } => {
            let boff = elem_offset * elem_bytes;
            let blen = elem_len * elem_bytes;
            ChunkedDest {
                // SAFETY: bounds checked by `out_elems` calculation.
                ptr: unsafe { out_buf.ptr.add(boff) },
                len: blen,
                strides: None,
                remap: None,
            }
        }
        FileDest::Mapped {
            axis,
            out_map,
            dst_strides,
        } => ChunkedDest {
            ptr: out_buf.ptr,
            len: out_buf.byte_len,
            strides: Some(dst_strides.as_slice()),
            remap: Some((*axis, out_map.as_slice())),
        },
    }
}

struct ConcatTypeOps {
    elem_bytes: usize,
    prepare_plan: fn(
        &NcFile,
        &str,
        &NcSliceInfo,
        u64,
        u64,
    ) -> netcdf_reader::Result<Option<(Dataset, ChunkSlicePlan)>>,
    fill_uninit_direct: fn(&ChunkSlicePlan, SendOutPtr, usize, usize, bool) -> PyResult<()>,
    fill_slice_default: fn(SendOutPtr, usize, usize),
    fill_mapped:
        fn(Option<&ChunkSlicePlan>, SendOutPtr, usize, &[usize], &[usize], usize, &[usize]),
    read_fallback_direct: fn(&NcFile, &str, &NcSliceInfo, SendOutPtr, usize, usize) -> PyResult<()>,
    read_fallback_scatter: fn(
        &NcFile,
        &str,
        &[AxisSelection],
        &[usize],
        SendOutPtr,
        &[usize],
        &[usize],
        Option<usize>,
        &[(usize, usize)],
    ) -> PyResult<()>,
}

fn fill_slice_zero(out_buf: SendOutPtr, byte_offset: usize, byte_len: usize) {
    if byte_len == 0 {
        return;
    }
    // SAFETY: `byte_offset + byte_len <= out_buf.byte_len`, disjoint from all other jobs in the wave,
    // and every supported scalar (`i8..f64`) has all-zero-bits `Default`.
    unsafe {
        std::ptr::write_bytes(out_buf.ptr.add(byte_offset), 0, byte_len);
    }
}

fn concat_type_ops<T>() -> ConcatTypeOps
where
    T: NcReadable + ScatterScalar + Copy + Default + Send + Sync,
{
    fn fill_uninit_direct<T: NcReadable + Copy + Send + Sync>(
        plan: &ChunkSlicePlan,
        out_buf: SendOutPtr,
        elem_offset: usize,
        elem_len: usize,
        parallel: bool,
    ) -> PyResult<()> {
        // SAFETY: `out_buf` originates from an aligned `Vec<MaybeUninit<T>>` of length
        // `out_elems`, and `[elem_offset, elem_offset + elem_len)` is bounds-checked and
        // disjoint from all other jobs in the wave.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                out_buf.ptr.cast::<MaybeUninit<T>>().add(elem_offset),
                elem_len,
            )
        };
        plan.fill_uninit_slice(dst, parallel)
            .map_err(|e| crate::exceptions::h5_err_to_limit_or_runtime(&e))
    }

    fn fill_mapped<T: NcReadable + Copy + Default>(
        plan: Option<&ChunkSlicePlan>,
        out_buf: SendOutPtr,
        out_elems: usize,
        out_shape: &[usize],
        out_strides: &[usize],
        c_ax: usize,
        out_map: &[usize],
    ) {
        let fill_val = plan.map_or_else(T::default, ChunkSlicePlan::decode_fill_value::<T>);
        // SAFETY: `out_buf` originates from an aligned `Vec<MaybeUninit<T>>` of length
        // `out_elems`, and mapped coordinates are disjoint from all other writers.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(out_buf.ptr.cast::<MaybeUninit<T>>(), out_elems)
        };
        fill_mapped_slots(dst, out_shape, out_strides, c_ax, out_map, fill_val);
    }

    fn read_fallback_direct<T: NcReadable>(
        file: &NcFile,
        full_path: &str,
        sl_info: &NcSliceInfo,
        out_buf: SendOutPtr,
        elem_offset: usize,
        elem_len: usize,
    ) -> PyResult<()> {
        // SAFETY: region was pre-initialized with `T::default()` via `fill_slice_default`
        // and is disjoint from every other job.
        let dst_slice = unsafe {
            std::slice::from_raw_parts_mut(out_buf.ptr.cast::<T>().add(elem_offset), elem_len)
        };
        file.read_variable_slice_into::<T>(full_path, sl_info, dst_slice)
            .map_err(nc_err_to_py)
    }

    fn read_fallback_scatter<T: NcReadable + ScatterScalar + Copy + Default + Send + Sync>(
        file: &NcFile,
        full_path: &str,
        local_axes: &[AxisSelection],
        local_shape: &[usize],
        out_buf: SendOutPtr,
        out_shape: &[usize],
        out_strides: &[usize],
        out_c_ax: Option<usize>,
        mapping: &[(usize, usize)],
    ) -> PyResult<()> {
        let piece = MfNcStore::read_local_fallback::<T>(file, full_path, local_axes, local_shape)?;
        // SAFETY: `mapping` writes strictly disjoint `out_pos` slots.
        unsafe {
            scatter_piece_into_ptr(
                &piece,
                out_buf.ptr,
                out_buf.byte_len,
                out_shape,
                out_strides,
                out_c_ax,
                mapping,
            )
        }
        .map_err(nc_err_to_py)
    }

    ConcatTypeOps {
        elem_bytes: std::mem::size_of::<T>(),
        prepare_plan: NcFile::prepare_chunk_slice_plan::<T>,
        fill_uninit_direct: fill_uninit_direct::<T>,
        fill_slice_default: fill_slice_zero,
        fill_mapped: fill_mapped::<T>,
        read_fallback_direct: read_fallback_direct::<T>,
        read_fallback_scatter: read_fallback_scatter::<T>,
    }
}

struct ConcatContext {
    touched: Vec<(usize, Vec<(usize, usize)>)>,
    out_c_ax: Option<usize>,
    drop_concat: bool,
    out_elems: usize,
    out_strides: Vec<usize>,
    out_byte_len: usize,
    rev_non_concat: Vec<usize>,
    flat_threads: usize,
    parallel: bool,
    may_use_pipeline: bool,
    max_gap_bytes: u64,
    max_span_bytes: u64,
    per_file_ws: u128,
    max_wave_cap: usize,
    cur_wave: usize,
}

fn empty_typed_array_py<'py>(
    py: Python<'py>,
    dtype: &NcType,
    out_shape: &[usize],
) -> PyResult<Py<PyAny>> {
    let Some(descr) = crate::scalar_nc_type_numpy_descr(dtype) else {
        return empty_object_array_py(py, out_shape);
    };
    crate::bytes_to_numpy_array(
        py,
        &[],
        descr.into_pyobject(py)?.into_any().unbind(),
        out_shape,
    )
}

struct WritablePyBuf {
    view: pyo3::ffi::Py_buffer,
}

impl WritablePyBuf {
    fn acquire(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        // SAFETY: `Py_buffer` is a plain C struct safe to zero-initialize before `PyObject_GetBuffer`.
        let mut view: pyo3::ffi::Py_buffer = unsafe { std::mem::zeroed() };
        // SAFETY: `obj` is a live Python object and `view` is writable stack storage.
        let rc = unsafe {
            pyo3::ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                &mut view,
                pyo3::ffi::PyBUF_WRITABLE | pyo3::ffi::PyBUF_C_CONTIGUOUS,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        Ok(Self { view })
    }

    fn as_mut_ptr(&self) -> *mut u8 {
        self.view.buf.cast::<u8>()
    }

    fn byte_len(&self) -> usize {
        usize::try_from(self.view.len).unwrap_or(0)
    }
}

impl Drop for WritablePyBuf {
    fn drop(&mut self) {
        // SAFETY: `self.view` was acquired via `PyObject_GetBuffer` and is always dropped while holding the GIL.
        unsafe {
            pyo3::ffi::PyBuffer_Release(&mut self.view);
        }
    }
}

fn reverse_axis_bytes_in_place(buf: &mut [u8], shape: &[usize], axis: usize, elem_bytes: usize) {
    let axis_len = shape.get(axis).copied().unwrap_or(0);
    if axis_len <= 1 || elem_bytes == 0 {
        return;
    }
    let inner_bytes = shape[axis + 1..].iter().fold(elem_bytes, |acc, &d| acc * d);
    if inner_bytes == 0 {
        return;
    }
    let outer_count = shape[..axis].iter().fold(1usize, |acc, &d| acc * d);
    let block_bytes = axis_len * inner_bytes;
    for o in 0..outer_count {
        let base = o * block_bytes;
        for i in 0..(axis_len / 2) {
            let j = axis_len - 1 - i;
            let off_i = base + i * inner_bytes;
            let off_j = base + j * inner_bytes;
            let (left, right) = buf.split_at_mut(off_j);
            left[off_i..off_i + inner_bytes].swap_with_slice(&mut right[..inner_bytes]);
        }
    }
}

fn parse_concat_selection(
    base_shape: Vec<u64>,
    concat_axis: usize,
    file_lengths: &[usize],
    full_path: &str,
    axes: Vec<Bound<'_, PyAny>>,
) -> PyResult<(Vec<AxisSelection>, Vec<usize>)> {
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
    parse_outer_axes(axes, &virtual_shape, full_path)
}

enum FlatWorkItem {
    Span {
        file_idx: usize,
        span_start: u64,
        job_idx: usize,
        span_idx: usize,
    },
    Fallback {
        file_idx: usize,
        job_idx: usize,
    },
}

fn non_concat_reversed_out_axes(axes: &[AxisSelection], concat_axis: usize) -> Vec<usize> {
    let mut rev = Vec::new();
    let mut out_axis = 0usize;
    for (ax_i, sel) in axes.iter().enumerate() {
        if let AxisSelection::Slice { reversed, .. } = sel {
            if *reversed && ax_i != concat_axis {
                rev.push(out_axis);
            }
            out_axis += 1;
        } else if !matches!(sel, AxisSelection::Index(_)) {
            out_axis += 1;
        }
    }
    rev
}

fn build_regular_concat_job(
    axes: &[AxisSelection],
    concat_axis: usize,
    mapping: &[(usize, usize)],
    out_c_ax: Option<usize>,
    out_strides: &[usize],
    out_elems: usize,
) -> Option<RegularConcatJob> {
    let mut selections = Vec::with_capacity(axes.len());
    for (ax_i, sel) in axes.iter().enumerate() {
        if ax_i == concat_axis {
            continue;
        }
        match sel {
            AxisSelection::Indices(_) => return None,
            AxisSelection::Index(i) => {
                selections.push((ax_i, NcSliceInfoElem::Index(u64::try_from(*i).ok()?)));
            }
            AxisSelection::Slice {
                start, end, step, ..
            } => {
                selections.push((
                    ax_i,
                    NcSliceInfoElem::Slice {
                        start: u64::try_from(*start).ok()?,
                        end: u64::try_from(*end).ok()?,
                        step: u64::try_from(*step).ok()?,
                    },
                ));
            }
        }
    }

    let (concat_elem, dest) = match out_c_ax {
        None => {
            let local = mapping.first()?.1;
            (
                NcSliceInfoElem::Index(u64::try_from(local).ok()?),
                FileDest::Direct {
                    elem_offset: 0,
                    elem_len: out_elems,
                },
            )
        }
        Some(c_ax) => {
            if mapping.is_empty() {
                return None;
            }
            let mut pairs = mapping.to_vec();
            pairs.sort_unstable_by_key(|&(_, l)| l);
            let step = if pairs.len() == 1 {
                1usize
            } else {
                let d0 = pairs[1].1.checked_sub(pairs[0].1)?;
                if d0 == 0 || !pairs.windows(2).all(|w| w[1].1 == w[0].1 + d0) {
                    return None;
                }
                d0
            };
            let first = pairs.first()?.1;
            let last = pairs.last()?.1;
            let elem = NcSliceInfoElem::Slice {
                start: u64::try_from(first).ok()?,
                end: u64::try_from(last.checked_add(1)?).ok()?,
                step: u64::try_from(step).ok()?,
            };
            let out_map: Vec<usize> = pairs.into_iter().map(|(o, _)| o).collect();
            let contiguous_leading =
                c_ax == 0 && out_map.windows(2).all(|w| w[1] == w[0].saturating_add(1));
            let file_dest = if contiguous_leading {
                let plane = *out_strides.first()?;
                let base = out_map[0];
                FileDest::Direct {
                    elem_offset: base.checked_mul(plane)?,
                    elem_len: out_map.len().checked_mul(plane)?,
                }
            } else {
                let mut dst_strides = vec![0usize; axes.len()];
                let mut out_d = 0usize;
                for (ax_i, sel) in axes.iter().enumerate() {
                    if !matches!(sel, AxisSelection::Index(_)) {
                        dst_strides[ax_i] = *out_strides.get(out_d)?;
                        out_d += 1;
                    }
                }
                FileDest::Mapped {
                    axis: concat_axis,
                    out_map,
                    dst_strides,
                }
            };
            (elem, file_dest)
        }
    };

    let mut full_sels = Vec::with_capacity(axes.len());
    let mut non_concat_iter = selections.into_iter();
    for ax_i in 0..axes.len() {
        if ax_i == concat_axis {
            full_sels.push(concat_elem.clone());
        } else {
            full_sels.push(non_concat_iter.next()?.1);
        }
    }
    Some(RegularConcatJob {
        sl_info: NcSliceInfo {
            selections: full_sels,
        },
        dest,
    })
}

fn coalesce_bounds_for_session(session: &RsPlannedSession, workers: usize) -> (u64, u64) {
    let budget_bytes = session.budget_bytes();
    let per_worker = (budget_bytes / (u128::try_from(workers.max(1)).unwrap_or(1) * 4))
        .clamp(64 * 1024, u128::from(DEFAULT_COALESCE_MAX_SPAN_BYTES));
    let max_span = u64::try_from(per_worker).unwrap_or(DEFAULT_COALESCE_MAX_SPAN_BYTES);
    let max_gap = DEFAULT_COALESCE_MAX_GAP_BYTES.min(max_span / 4);
    (max_gap, max_span)
}

fn estimate_single_file_bytes(out_shape: &[usize], elem_bytes: usize, touched_len: usize) -> u128 {
    let total_elems = out_shape.iter().fold(1u128, |acc, &d| {
        acc.saturating_mul(u128::try_from(d).unwrap_or(u128::MAX))
    });
    let total_bytes = total_elems.saturating_mul(u128::try_from(elem_bytes.max(1)).unwrap_or(1));
    (total_bytes / u128::try_from(touched_len.max(1)).unwrap_or(1)).max(1)
}

/// Parallel pure-Rust multi-file NetCDF metadata scanner and virtual cross-file
/// reader governed by `PlannedSession`.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct MfNcStore {
    group_path: Option<String>,
    open_spec: OpenSpec,
    session: Arc<RsPlannedSession>,
    plan: MultiFilePlan,
    flat_threads: usize,
    tracker: Arc<FdTracker>,
    wave_mu: Mutex<()>,
    state: Mutex<MfState>,
    telemetry: Mutex<MfTelemetry>,
    handles_opened_after_scan: AtomicU64,
}

impl MfNcStore {
    fn open_or_get(&self, idx: usize) -> PyResult<LeasedNcFile> {
        let (path, gen) = {
            let mut guard = lock_unpoisoned(&self.state);
            if idx >= guard.paths.len() {
                return Err(PyIndexError::new_err(format!(
                    "file index {idx} out of range for {} files",
                    guard.paths.len()
                )));
            }
            if let Some(leased) = guard.cache.get_leased(idx) {
                return Ok(leased);
            }
            (guard.paths[idx].clone(), guard.generation)
        };
        let reservation = loop {
            let epoch = {
                let mut st = lock_unpoisoned(&self.tracker.state);
                if st.live < self.tracker.cap {
                    st.live += 1;
                    if st.live > st.peak {
                        st.peak = st.live;
                    }
                    break FdReservation {
                        tracker: Arc::clone(&self.tracker),
                    };
                }
                st.release_epoch
            };
            let evicted = {
                let mut guard = lock_unpoisoned(&self.state);
                if guard.generation == gen {
                    if let Some(leased) = guard.cache.get_leased(idx) {
                        return Ok(leased);
                    }
                }
                guard.cache.evict_one_unleased()
            };
            let evicted_none = evicted.is_none();
            drop(evicted);
            let mut st = lock_unpoisoned(&self.tracker.state);
            if st.live < self.tracker.cap {
                st.live += 1;
                if st.live > st.peak {
                    st.peak = st.live;
                }
                break FdReservation {
                    tracker: Arc::clone(&self.tracker),
                };
            }
            if evicted_none && st.release_epoch == epoch {
                drop(self.tracker.cv.wait(st).unwrap_or_else(|e| e.into_inner()));
            }
        };
        let nc_file = self.open_spec.open_file(&path)?;
        let tracked = Arc::new(TrackedNcFile {
            file: Arc::new(nc_file),
            leases: AtomicUsize::new(1),
            _slot: reservation,
        });
        self.handles_opened_after_scan
            .fetch_add(1, Ordering::Relaxed);
        let evicted_on_insert = {
            let mut guard = lock_unpoisoned(&self.state);
            if guard.generation == gen
                && idx < guard.cache.slots.len()
                && guard.paths.get(idx).map(String::as_str) == Some(&path)
            {
                guard.cache.insert(idx, Arc::clone(&tracked))
            } else {
                Vec::new()
            }
        };
        drop(evicted_on_insert);
        Ok(LeasedNcFile::from_initial(tracked))
    }

    fn open_or_get_detached(&self, py: Python<'_>, idx: usize) -> PyResult<LeasedNcFile> {
        detach_serial(py, || self.open_or_get(idx))
    }

    fn read_file_slice_in_group<'py>(
        &self,
        py: Python<'py>,
        file_idx: usize,
        group_path: Option<&str>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let file = self.open_or_get_detached(py, file_idx)?;
        let (shape, dtype, chunk_shape) = detach_serial(py, || -> PyResult<_> {
            let var = file.variable(&full_path).map_err(nc_err_to_py)?;
            Ok((
                var.shape(),
                var.dtype.clone(),
                var.chunk_shape().map(|c| c.to_vec()),
            ))
        })?;
        let (parsed_axes, out_shape) = parse_outer_axes(axes, &shape, &full_path)?;

        macro_rules! dispatch_single {
            ($ty:ty) => {
                self.read_single_typed::<$ty>(
                    py,
                    &file,
                    &full_path,
                    chunk_shape.as_deref(),
                    &parsed_axes,
                    &out_shape,
                )
            };
        }

        match dtype {
            NcType::Byte => dispatch_single!(i8),
            NcType::UByte => dispatch_single!(u8),
            NcType::Short => dispatch_single!(i16),
            NcType::UShort => dispatch_single!(u16),
            NcType::Int => dispatch_single!(i32),
            NcType::UInt => dispatch_single!(u32),
            NcType::Int64 => dispatch_single!(i64),
            NcType::UInt64 => dispatch_single!(u64),
            NcType::Float => dispatch_single!(f32),
            NcType::Double => dispatch_single!(f64),
            NcType::Char => {
                let arr = read_outer_with_reader(
                    py,
                    &parsed_axes,
                    &out_shape,
                    chunk_shape.as_deref(),
                    Some(self.flat_threads.max(1)),
                    self.plan.io_concurrency,
                    |sl| file.read_char_slice(&full_path, sl),
                )?;
                Ok(arr.into_pyarray(py).into_any().unbind())
            }
            NcType::String
            | NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
            | NcType::VLen { .. } => crate::indexing::read_outer_object_with_modes(
                py,
                crate::indexing::VarReadTarget {
                    file: file.file_arc(),
                    full_path,
                    shape: &shape,
                    chunk_shape: chunk_shape.as_deref(),
                    threads: Some(self.flat_threads.max(1)),
                    io_cap: self.plan.io_concurrency,
                    decoupled_cfg: None,
                    counter: None,
                },
                &dtype,
                &parsed_axes,
                &out_shape,
                decode_complex,
                "dict",
                "object",
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared char-array concat helper across root and explicit group paths"
    )]
    fn read_concat_char_mapped<'py>(
        &self,
        py: Python<'py>,
        full_path: &str,
        concat_axis: usize,
        parsed_axes: &[AxisSelection],
        out_shape: &[usize],
        touched: &[(usize, Vec<(usize, usize)>)],
        out_c_ax: Option<usize>,
        file_indices: Option<&[usize]>,
    ) -> PyResult<Py<PyAny>> {
        let mut out = ArrayD::<u8>::default(IxDyn(out_shape));
        for (pos, mapping) in touched {
            let f_idx = file_indices.map_or(*pos, |idxs| idxs[*pos]);
            let file = self.open_or_get_detached(py, f_idx)?;
            let local_vals: Vec<usize> = mapping.iter().map(|&(_, l)| l).collect();
            let (local_axes, local_shape) =
                build_local_axes(parsed_axes, concat_axis, &local_vals, out_c_ax.is_none());
            let cs = detach_serial(py, || -> PyResult<_> {
                let var = file.variable(full_path).map_err(nc_err_to_py)?;
                Ok(var.chunk_shape().map(|c| c.to_vec()))
            })?;
            let piece = read_outer_with_reader(
                py,
                &local_axes,
                &local_shape,
                cs.as_deref(),
                Some(self.flat_threads.max(1)),
                self.plan.io_concurrency,
                |sl| file.read_char_slice(full_path, sl),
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

    #[expect(
        clippy::too_many_arguments,
        reason = "shared object-array concat helper across root and explicit group paths"
    )]
    fn read_concat_object_mapped<'py>(
        &self,
        py: Python<'py>,
        full_path: &str,
        dtype: &NcType,
        concat_axis: usize,
        parsed_axes: &[AxisSelection],
        out_shape: &[usize],
        touched: &[(usize, Vec<(usize, usize)>)],
        out_c_ax: Option<usize>,
        file_indices: Option<&[usize]>,
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        let total_out = checked_shape_elems(out_shape)?;
        let out_strides = row_major_strides_checked(out_shape)?;
        let complex_spec = if decode_complex {
            complex_compound_kind(dtype).map(|kind| match kind {
                ComplexKind::C64 => (8usize, "=c8"),
                ComplexKind::C128 => (16usize, "=c16"),
            })
        } else {
            None
        };
        let mut out_complex_raw = if let Some((elem_bytes, _)) = complex_spec {
            let total_bytes = total_out.checked_mul(elem_bytes).ok_or_else(|| {
                PyValueError::new_err("complex concat byte count overflows usize")
            })?;
            vec![0u8; total_bytes]
        } else {
            Vec::new()
        };
        let mut out_items: Vec<Option<Py<PyAny>>> = if complex_spec.is_some() {
            Vec::new()
        } else {
            (0..total_out).map(|_| None).collect()
        };
        for (pos, mapping) in touched {
            let f_idx = file_indices.map_or(*pos, |idxs| idxs[*pos]);
            let file = self.open_or_get_detached(py, f_idx)?;
            let lshape = detach_serial(py, || -> PyResult<_> {
                let var = file.variable(full_path).map_err(nc_err_to_py)?;
                Ok(var.shape())
            })?;
            let local_vals: Vec<usize> = mapping.iter().map(|&(_, l)| l).collect();
            let (local_axes, local_out_shape) =
                build_local_axes(parsed_axes, concat_axis, &local_vals, out_c_ax.is_none());
            let piece_obj = crate::indexing::read_outer_object_with_modes(
                py,
                crate::indexing::VarReadTarget {
                    file: file.file_arc(),
                    full_path: full_path.to_string(),
                    shape: &lshape,
                    chunk_shape: None,
                    threads: Some(self.flat_threads.max(1)),
                    io_cap: self.plan.io_concurrency,
                    decoupled_cfg: None,
                    counter: None,
                },
                dtype,
                &local_axes,
                &local_out_shape,
                decode_complex,
                "dict",
                "object",
            )?;
            let Some(c_ax) = out_c_ax else {
                return Ok(piece_obj);
            };
            let p_strides = row_major_strides_checked(&local_out_shape)?;
            let map_o_flat = |p_flat: usize| {
                let mut rem = p_flat;
                let mut o_flat = 0usize;
                for d in 0..local_out_shape.len() {
                    let c = rem / p_strides[d];
                    rem %= p_strides[d];
                    let o_c = if d == c_ax { mapping[c].0 } else { c };
                    o_flat += o_c * out_strides[d];
                }
                o_flat
            };
            if let Some((elem_bytes, _)) = complex_spec {
                let piece_elems = checked_shape_elems(&local_out_shape)?;
                let expected_bytes = piece_elems
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| PyValueError::new_err("complex piece byte length overflow"))?;
                let piece_bytes: Vec<u8> = piece_obj.bind(py).call_method0("tobytes")?.extract()?;
                if piece_bytes.len() != expected_bytes {
                    return Err(PyRuntimeError::new_err(format!(
                        "unexpected complex piece byte length: expected {expected_bytes}, got {}",
                        piece_bytes.len()
                    )));
                }
                for p_flat in 0..piece_elems {
                    let o_flat = map_o_flat(p_flat);
                    let src = p_flat * elem_bytes;
                    let dst = o_flat * elem_bytes;
                    out_complex_raw[dst..dst + elem_bytes]
                        .copy_from_slice(&piece_bytes[src..src + elem_bytes]);
                }
            } else {
                let flat_piece: Vec<Py<PyAny>> =
                    piece_obj.bind(py).call_method0("ravel")?.extract()?;
                for (p_flat, item) in flat_piece.into_iter().enumerate() {
                    let o_flat = map_o_flat(p_flat);
                    out_items[o_flat] = Some(item);
                }
            }
        }
        if let Some((_, descr_tag)) = complex_spec {
            return bytes_to_numpy_array(
                py,
                &out_complex_raw,
                descr_tag.into_pyobject(py)?.into_any().unbind(),
                out_shape,
            );
        }
        let final_items: Vec<Py<PyAny>> = out_items
            .into_iter()
            .map(|x| x.unwrap_or_else(|| py.None()))
            .collect();
        let arr = ArrayD::from_shape_vec(IxDyn(out_shape), final_items)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py).into_any().unbind())
    }

    fn prepare_concat_context(
        &self,
        concat_axis: usize,
        file_lens: &[usize],
        file_indices: Option<&[usize]>,
        axes: &[AxisSelection],
        out_shape: &[usize],
        elem_bytes: usize,
    ) -> PyResult<ConcatContext> {
        let file_starts = prefix_starts(file_lens)?;
        let global_vals = axis_to_global_indices(&axes[concat_axis]);
        let mut touched = map_file_range(&global_vals, &file_starts, file_lens);
        if let Some(idxs) = file_indices {
            for (f_idx, _) in &mut touched {
                *f_idx = idxs[*f_idx];
            }
        }
        let out_c_ax = out_concat_position(axes, concat_axis);
        let drop_concat = out_c_ax.is_none();
        if drop_concat && touched.is_empty() {
            return Err(PyRuntimeError::new_err("no file matched concat index"));
        }
        let out_elems = checked_shape_elems(out_shape)?;
        let out_strides = row_major_strides_checked(out_shape)?;
        let out_byte_len = out_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| PyValueError::new_err("output byte count overflows usize"))?;
        let rev_non_concat = non_concat_reversed_out_axes(axes, concat_axis);
        let flat_threads = self.flat_threads.max(1);
        let parallel = flat_threads > 1;
        let may_use_pipeline = self.plan.io_concurrency.is_some_and(|c| c < flat_threads);
        let (max_gap_bytes, max_span_bytes) =
            coalesce_bounds_for_session(&self.session, flat_threads);
        let per_file_ws = estimate_single_file_bytes(out_shape, elem_bytes, touched.len());
        let max_wave_cap = self.plan.max_open_files.min(touched.len().max(1)).max(1);
        let cur_wave = self.plan.initial_batch_files.clamp(1, max_wave_cap);
        Ok(ConcatContext {
            touched,
            out_c_ax,
            drop_concat,
            out_elems,
            out_strides,
            out_byte_len,
            rev_non_concat,
            flat_threads,
            parallel,
            may_use_pipeline,
            max_gap_bytes,
            max_span_bytes,
            per_file_ws,
            max_wave_cap,
            cur_wave,
        })
    }

    fn run_concat_waves(
        &self,
        ctx: &mut ConcatContext,
        full_path: &str,
        concat_axis: usize,
        axes: &[AxisSelection],
        out_shape: &[usize],
        out_ptr: SendOutPtr,
        ops: &ConcatTypeOps,
    ) -> PyResult<()> {
        let governor = self
            .session
            .batch_governor(ctx.touched.len().max(1), ctx.per_file_ws, true)
            .ok();
        let mut covered_concat = ctx.out_c_ax.map(|c_ax| vec![false; out_shape[c_ax]]);
        let mut offset = 0usize;
        while offset < ctx.touched.len() {
            let _wave_guard = lock_unpoisoned(&self.wave_mu);
            let wave_len = ctx.cur_wave.min(ctx.touched.len() - offset).max(1);
            let wave = &ctx.touched[offset..offset + wave_len];
            let mut jobs: Vec<WaveJobKind> = Vec::with_capacity(wave.len());
            let mut work: Vec<FlatWorkItem> = Vec::new();

            for (f_idx, mapping) in wave {
                let file = self.open_or_get(*f_idx)?;
                if let Some(reg) = build_regular_concat_job(
                    axes,
                    concat_axis,
                    mapping,
                    ctx.out_c_ax,
                    &ctx.out_strides,
                    ctx.out_elems,
                ) {
                    if let Some((dataset, plan)) = (ops.prepare_plan)(
                        &file,
                        full_path,
                        &reg.sl_info,
                        ctx.max_gap_bytes,
                        ctx.max_span_bytes,
                    )
                    .map_err(nc_err_to_py)?
                    {
                        if !plan.is_fully_covered() {
                            match &reg.dest {
                                FileDest::Direct {
                                    elem_offset,
                                    elem_len,
                                } => {
                                    (ops.fill_uninit_direct)(
                                        &plan,
                                        out_ptr,
                                        *elem_offset,
                                        *elem_len,
                                        ctx.parallel,
                                    )?;
                                }
                                FileDest::Mapped { out_map, .. } => {
                                    if let Some(c_ax) = ctx.out_c_ax {
                                        (ops.fill_mapped)(
                                            Some(&plan),
                                            out_ptr,
                                            ctx.out_elems,
                                            out_shape,
                                            &ctx.out_strides,
                                            c_ax,
                                            out_map,
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(cov) = covered_concat.as_mut() {
                            for &(out_pos, _) in mapping {
                                cov[out_pos] = true;
                            }
                        }
                        if !ctx.may_use_pipeline
                            && self.plan.io_prefetch_bytes > 0
                            && self.plan.storage_medium
                                != netcdf_reader::StorageMedium::TapeOrOffline
                            && self.plan.io_concurrency.is_none_or(|c| c > 1)
                        {
                            plan.prefetch_all(&dataset);
                        }
                        let job_idx = jobs.len();
                        for span_idx in 0..plan.span_count() {
                            let span_start = plan.span_bounds(span_idx).map_or(0, |(s, _)| s);
                            work.push(FlatWorkItem::Span {
                                file_idx: *f_idx,
                                span_start,
                                job_idx,
                                span_idx,
                            });
                        }
                        jobs.push(WaveJobKind::Chunked {
                            dataset: Box::new(dataset),
                            plan: Box::new(plan),
                            dest: reg.dest,
                            _lease: file,
                        });
                        continue;
                    }
                    if let FileDest::Direct {
                        elem_offset,
                        elem_len,
                    } = reg.dest
                    {
                        (ops.fill_slice_default)(
                            out_ptr,
                            elem_offset * ops.elem_bytes,
                            elem_len * ops.elem_bytes,
                        );
                        if let Some(cov) = covered_concat.as_mut() {
                            for &(out_pos, _) in mapping {
                                cov[out_pos] = true;
                            }
                        }
                        let job_idx = jobs.len();
                        work.push(FlatWorkItem::Fallback {
                            file_idx: *f_idx,
                            job_idx,
                        });
                        jobs.push(WaveJobKind::FallbackDirect {
                            file,
                            sl_info: reg.sl_info,
                            elem_offset,
                            elem_len,
                        });
                        continue;
                    }
                }

                let local_vals: Vec<usize> = mapping.iter().map(|&(_, l)| l).collect();
                let (mut local_axes, local_shape) =
                    build_local_axes(axes, concat_axis, &local_vals, ctx.drop_concat);
                for (ax_i, sel) in local_axes.iter_mut().enumerate() {
                    if ax_i != concat_axis {
                        if let AxisSelection::Slice { reversed, .. } = sel {
                            *reversed = false;
                        }
                    }
                }
                if let Some(cov) = covered_concat.as_mut() {
                    for &(out_pos, _) in mapping {
                        cov[out_pos] = true;
                    }
                }
                let job_idx = jobs.len();
                work.push(FlatWorkItem::Fallback {
                    file_idx: *f_idx,
                    job_idx,
                });
                jobs.push(WaveJobKind::FallbackScatter {
                    file,
                    mapping: mapping.clone(),
                    local_axes,
                    local_shape,
                });
            }

            let spans_in_wave = work
                .iter()
                .filter(|item| matches!(item, FlatWorkItem::Span { .. }))
                .count();
            let observed_pool_threads = AtomicUsize::new(1);
            let mut ran_pipeline = false;
            let run_fallback = |job: &WaveJobKind, out_buf: SendOutPtr| -> PyResult<()> {
                match job {
                    WaveJobKind::FallbackDirect {
                        file,
                        sl_info,
                        elem_offset,
                        elem_len,
                    } => (ops.read_fallback_direct)(
                        file,
                        full_path,
                        sl_info,
                        out_buf,
                        *elem_offset,
                        *elem_len,
                    ),
                    WaveJobKind::FallbackScatter {
                        file,
                        mapping,
                        local_axes,
                        local_shape,
                    } => (ops.read_fallback_scatter)(
                        file,
                        full_path,
                        local_axes,
                        local_shape,
                        out_buf,
                        out_shape,
                        &ctx.out_strides,
                        ctx.out_c_ax,
                        mapping,
                    ),
                    WaveJobKind::Chunked { .. } => Ok(()),
                }
            };
            let pipeline_io = self
                .plan
                .io_concurrency
                .filter(|&c| c < ctx.flat_threads && work.len() > 1);
            netcdf_planner::run_with_resolved(Some(ctx.flat_threads), || {
                observed_pool_threads.store(
                    if ctx.parallel {
                        netcdf_reader::active_rayon_threads()
                    } else {
                        1
                    },
                    Ordering::Relaxed,
                );
                if let Some(io_conc) = pipeline_io {
                    ran_pipeline = true;
                    let mut order: Vec<usize> = (0..work.len()).collect();
                    order.sort_unstable_by_key(|&idx| match work[idx] {
                        FlatWorkItem::Span {
                            file_idx,
                            span_start,
                            ..
                        } => (file_idx, 0u8, span_start),
                        FlatWorkItem::Fallback { file_idx, job_idx } => {
                            (file_idx, 1u8, u64::try_from(job_idx).unwrap_or(0))
                        }
                    });
                    netcdf_reader::run_bounded_prefetch_pipeline(
                        order.len(),
                        io_conc,
                        ctx.flat_threads,
                        self.plan.io_prefetch_bytes,
                        |pos| {
                            let out_buf = out_ptr;
                            match work[order[pos]] {
                                FlatWorkItem::Span {
                                    job_idx, span_idx, ..
                                } => match &jobs[job_idx] {
                                    WaveJobKind::Chunked { dataset, plan, .. } => {
                                        let prefetched =
                                            plan.fetch_span(dataset, span_idx).map_err(|e| {
                                                crate::exceptions::h5_err_to_limit_or_runtime(&e)
                                            })?;
                                        let bytes = prefetched.total_bytes();
                                        Ok(Some(((job_idx, prefetched), bytes)))
                                    }
                                    _ => Ok(None),
                                },
                                FlatWorkItem::Fallback { job_idx, .. } => {
                                    run_fallback(&jobs[job_idx], out_buf)?;
                                    Ok(None)
                                }
                            }
                        },
                        |(job_idx, prefetched)| {
                            let out_buf = out_ptr;
                            if let WaveJobKind::Chunked {
                                dataset,
                                plan,
                                dest,
                                ..
                            } = &jobs[job_idx]
                            {
                                let target = chunked_dest_raw(dest, out_buf, ops.elem_bytes);
                                // SAFETY: `out_uninit` outlives the pipeline and disjoint
                                // file/chunk coordinates prevent concurrent aliasing.
                                unsafe {
                                    plan.decode_prefetched_span_into_raw(
                                        dataset,
                                        prefetched,
                                        target.ptr,
                                        target.len,
                                        target.strides,
                                        target.remap,
                                    )
                                }
                                .map_err(|e| crate::exceptions::h5_err_to_limit_or_runtime(&e))?;
                            }
                            Ok(())
                        },
                    )
                } else {
                    netcdf_reader::try_for_each_indexed(work.len(), ctx.parallel, |idx| {
                        let out_buf = out_ptr;
                        match work[idx] {
                            FlatWorkItem::Span {
                                job_idx, span_idx, ..
                            } => match &jobs[job_idx] {
                                WaveJobKind::Chunked {
                                    dataset,
                                    plan,
                                    dest,
                                    ..
                                } => {
                                    let target = chunked_dest_raw(dest, out_buf, ops.elem_bytes);
                                    // SAFETY: `out_uninit` outlives the pool call and disjoint
                                    // file/chunk coordinates prevent concurrent aliasing.
                                    unsafe {
                                        plan.execute_span_into_raw(
                                            dataset,
                                            span_idx,
                                            target.ptr,
                                            target.len,
                                            target.strides,
                                            target.remap,
                                        )
                                    }
                                    .map_err(|e| crate::exceptions::h5_err_to_limit_or_runtime(&e))
                                }
                                _ => Ok(()),
                            },
                            FlatWorkItem::Fallback { job_idx, .. } => {
                                run_fallback(&jobs[job_idx], out_buf)
                            }
                        }
                    })
                }
            })?;

            drop(jobs);
            drop(_wave_guard);
            offset = offset.saturating_add(wave_len);

            let mut tel = lock_unpoisoned(&self.telemetry);
            tel.waves_executed = tel.waves_executed.saturating_add(1);
            tel.spans_executed = tel
                .spans_executed
                .saturating_add(u64::try_from(spans_in_wave).unwrap_or(0));
            if ran_pipeline {
                tel.decoupled_pipeline_runs = tel.decoupled_pipeline_runs.saturating_add(1);
            }
            tel.last_batch_window = wave_len;
            tel.last_pool_threads = observed_pool_threads.load(Ordering::Relaxed);
            drop(tel);

            if offset < ctx.touched.len() {
                if let Some(ref gov) = governor {
                    let est_ws = u128::try_from(wave_len)
                        .unwrap_or(u128::MAX)
                        .saturating_mul(ctx.per_file_ws);
                    let wave_u64 = u64::try_from(wave_len).unwrap_or(u64::MAX);
                    if let Ok(adj) = self.session.step_governor_live(gov, &[wave_u64], est_ws) {
                        let mut tel = lock_unpoisoned(&self.telemetry);
                        let sess_tel = self.session.telemetry();
                        tel.peak_observed_rss_bytes = tel
                            .peak_observed_rss_bytes
                            .max(sess_tel.peak_observed_rss_bytes);
                        match adj.action {
                            netcdf_planner::BatchAction::Shrink => {
                                tel.shrink_events = tel.shrink_events.saturating_add(1);
                            }
                            netcdf_planner::BatchAction::Coalesce => {
                                tel.coalesce_events = tel.coalesce_events.saturating_add(1);
                            }
                            netcdf_planner::BatchAction::Hold => {}
                        }
                        drop(tel);
                        if let Some(&next_w) = adj.next_batch.first() {
                            let next_usize = usize::try_from(next_w).unwrap_or(ctx.max_wave_cap);
                            ctx.cur_wave = next_usize.clamp(1, ctx.max_wave_cap);
                        }
                    }
                }
            }
        }

        if let (Some(c_ax), Some(cov)) = (ctx.out_c_ax, covered_concat.as_deref()) {
            let missing: Vec<usize> = cov
                .iter()
                .enumerate()
                .filter_map(|(i, &hit)| (!hit).then_some(i))
                .collect();
            if !missing.is_empty() {
                (ops.fill_mapped)(
                    None,
                    out_ptr,
                    ctx.out_elems,
                    out_shape,
                    &ctx.out_strides,
                    c_ax,
                    &missing,
                );
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single non-generic GIL-detached wave runner shared across all scalar dtypes"
    )]
    fn run_concat_waves_detached(
        &self,
        py: Python<'_>,
        ctx: &mut ConcatContext,
        full_path: &str,
        concat_axis: usize,
        axes: &[AxisSelection],
        out_shape: &[usize],
        out_ptr: SendOutPtr,
        ops: &ConcatTypeOps,
    ) -> PyResult<()> {
        detach_scoped(py, None, || {
            self.run_concat_waves(ctx, full_path, concat_axis, axes, out_shape, out_ptr, ops)
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single non-generic concat scalar reader shared across all 10 scalar dtypes"
    )]
    #[inline(never)]
    fn read_concat_scalar<'py>(
        &self,
        py: Python<'py>,
        full_path: &str,
        dtype: &NcType,
        ops: ConcatTypeOps,
        concat_axis: usize,
        file_lens: &[usize],
        file_indices: Option<&[usize]>,
        axes: &[AxisSelection],
        out_shape: &[usize],
    ) -> PyResult<Py<PyAny>> {
        if out_shape.contains(&0) {
            return empty_typed_array_py(py, dtype, out_shape);
        }
        let descr = crate::scalar_nc_type_numpy_descr(dtype)
            .ok_or_else(|| PyValueError::new_err("unsupported scalar dtype for concat read"))?;
        let mut ctx = self.prepare_concat_context(
            concat_axis,
            file_lens,
            file_indices,
            axes,
            out_shape,
            ops.elem_bytes,
        )?;
        let np = py.import("numpy")?;
        let py_shape = PyTuple::new(py, out_shape)?;
        let py_arr = np.call_method1("empty", (py_shape, descr))?;
        {
            let py_buf = WritablePyBuf::acquire(&py_arr)?;
            if py_buf.byte_len() != ctx.out_byte_len {
                return Err(PyRuntimeError::new_err(
                    "numpy.empty returned unexpected buffer byte length",
                ));
            }
            let np_ptr = py_buf.as_mut_ptr();
            let mut aligned_backing: Option<Vec<u64>> = None;
            let target_ptr = if (np_ptr as usize).is_multiple_of(ops.elem_bytes.max(1)) {
                np_ptr
            } else {
                let words = ctx.out_byte_len.div_ceil(8);
                let mut backing: Vec<u64> = Vec::new();
                backing.try_reserve_exact(words).map_err(|e| {
                    PyRuntimeError::new_err(format!("output allocation failed: {e}"))
                })?;
                backing.resize(words, 0);
                let p = backing.as_mut_ptr().cast::<u8>();
                aligned_backing = Some(backing);
                p
            };
            let out_ptr = SendOutPtr {
                ptr: target_ptr,
                byte_len: ctx.out_byte_len,
            };
            self.run_concat_waves_detached(
                py,
                &mut ctx,
                full_path,
                concat_axis,
                axes,
                out_shape,
                out_ptr,
                &ops,
            )?;
            if !ctx.rev_non_concat.is_empty() {
                // SAFETY: `target_ptr` is uniquely owned and initialized across `ctx.out_byte_len` bytes.
                let buf = unsafe { std::slice::from_raw_parts_mut(target_ptr, ctx.out_byte_len) };
                for r in ctx.rev_non_concat {
                    reverse_axis_bytes_in_place(buf, out_shape, r, ops.elem_bytes);
                }
            }
            if aligned_backing.is_some() {
                // SAFETY: `py_buf` holds a uniquely owned writable NumPy buffer of `ctx.out_byte_len` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(target_ptr, np_ptr, ctx.out_byte_len);
                }
            }
        }
        Ok(py_arr.unbind())
    }

    fn build_local_axis_plans(
        file: &NcFile,
        full_path: &str,
        local_axes: &[AxisSelection],
    ) -> PyResult<Vec<crate::indexing::AxisPlan>> {
        let var = file.variable(full_path).map_err(nc_err_to_py)?;
        let chunk_shape = var.chunk_shape().map(|c| c.to_vec());
        local_axes
            .iter()
            .enumerate()
            .map(|(i, sel)| {
                let chunk_len = chunk_shape
                    .as_deref()
                    .and_then(|cs| cs.get(i))
                    .and_then(|&c| usize::try_from(c).ok());
                build_axis_plan(sel, chunk_len)
            })
            .collect()
    }

    #[inline(never)]
    fn read_local_fallback<T: NcReadable + ScatterScalar + Default + Send + Sync>(
        file: &NcFile,
        full_path: &str,
        local_axes: &[AxisSelection],
        local_shape: &[usize],
    ) -> PyResult<ArrayD<T>> {
        if let Some((sl_info, rev)) = basic_slice_info(local_axes) {
            let mut arr = file
                .read_variable_slice::<T>(full_path, &sl_info)
                .map_err(nc_err_to_py)?;
            for r in rev {
                reverse_axis_in_place(&mut arr, r);
            }
            return Ok(arr);
        }
        let plans = Self::build_local_axis_plans(file, full_path, local_axes)?;
        let mut local_out = ArrayD::<T>::default(IxDyn(local_shape));
        iterate_buckets_outer(&plans, &mut local_out, Some(1), &|sl| {
            file.read_variable_slice::<T>(full_path, sl)
        })?;
        Ok(local_out)
    }

    fn single_read_params(&self) -> (usize, Option<(usize, usize, usize)>) {
        let threads = self.flat_threads.max(1);
        let decoupled_cfg = self
            .plan
            .io_concurrency
            .map(|c| c.max(1))
            .filter(|&c| c < threads)
            .map(|c| (c, threads, self.plan.io_prefetch_bytes));
        (threads, decoupled_cfg)
    }

    fn record_decoupled_runs(&self, runs: u64) {
        if runs > 0 {
            let mut tel = lock_unpoisoned(&self.telemetry);
            tel.decoupled_pipeline_runs = tel.decoupled_pipeline_runs.saturating_add(runs);
        }
    }

    #[inline(never)]
    fn read_single_typed<'py, T>(
        &self,
        py: Python<'py>,
        file: &LeasedNcFile,
        full_path: &str,
        chunk_shape: Option<&[u64]>,
        axes: &[AxisSelection],
        out_shape: &[usize],
    ) -> PyResult<Py<PyAny>>
    where
        T: NcReadable + ScatterScalar + Copy + Default + Send + Sync + numpy::Element,
    {
        let (threads, decoupled_cfg) = self.single_read_params();
        let single_runs = AtomicU64::new(0);
        let res = crate::indexing::read_outer_typed_with_io::<T>(
            py,
            file.file_arc(),
            full_path.to_string(),
            axes,
            out_shape,
            chunk_shape,
            Some(threads),
            decoupled_cfg,
            Some(&single_runs),
        )?;
        self.record_decoupled_runs(single_runs.load(Ordering::Relaxed));
        Ok(res)
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "shared concat dispatcher across root and explicit group paths"
    )]
    fn dispatch_concat_slice<'py>(
        &self,
        py: Python<'py>,
        full_path: &str,
        dtype: &NcType,
        concat_axis: usize,
        file_lengths: &[usize],
        file_indices: Option<&[usize]>,
        parsed_axes: &[AxisSelection],
        out_shape: &[usize],
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        if out_shape.contains(&0) {
            if !matches!(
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
                    | NcType::Char
            ) {
                return empty_udt_array_py(py, dtype, out_shape, decode_complex, "dict", "object");
            }
            return empty_typed_array_py(py, dtype, out_shape);
        }
        let ops = match dtype {
            NcType::Byte => Some(concat_type_ops::<i8>()),
            NcType::UByte => Some(concat_type_ops::<u8>()),
            NcType::Short => Some(concat_type_ops::<i16>()),
            NcType::UShort => Some(concat_type_ops::<u16>()),
            NcType::Int => Some(concat_type_ops::<i32>()),
            NcType::UInt => Some(concat_type_ops::<u32>()),
            NcType::Int64 => Some(concat_type_ops::<i64>()),
            NcType::UInt64 => Some(concat_type_ops::<u64>()),
            NcType::Float => Some(concat_type_ops::<f32>()),
            NcType::Double => Some(concat_type_ops::<f64>()),
            _ => None,
        };
        if let Some(ops) = ops {
            return self.read_concat_scalar(
                py,
                full_path,
                dtype,
                ops,
                concat_axis,
                file_lengths,
                file_indices,
                parsed_axes,
                out_shape,
            );
        }

        match dtype {
            NcType::Char => {
                let file_starts = prefix_starts(file_lengths)?;
                let global_vals = axis_to_global_indices(&parsed_axes[concat_axis]);
                let touched = map_file_range(&global_vals, &file_starts, file_lengths);
                let out_c_ax = out_concat_position(parsed_axes, concat_axis);
                self.read_concat_char_mapped(
                    py,
                    full_path,
                    concat_axis,
                    parsed_axes,
                    out_shape,
                    &touched,
                    out_c_ax,
                    file_indices,
                )
            }
            _ => {
                let file_starts = prefix_starts(file_lengths)?;
                let global_vals = axis_to_global_indices(&parsed_axes[concat_axis]);
                let touched = map_file_range(&global_vals, &file_starts, file_lengths);
                let out_c_ax = out_concat_position(parsed_axes, concat_axis);
                self.read_concat_object_mapped(
                    py,
                    full_path,
                    dtype,
                    concat_axis,
                    parsed_axes,
                    out_shape,
                    &touched,
                    out_c_ax,
                    file_indices,
                    decode_complex,
                )
            }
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
        storage_mode="auto",
        chunk_cache_preemption=None,
        outer_workers=None,
        scan_io_cap=None,
        io_concurrency=None,
        io_prefetch_bytes=None,
        rlimit_nofile=None,
        max_mem_bytes=None,
        ledger_dir=None,
        policy=None,
        session=None,
        collect_manifests=true,
        max_chunk_bytes=None,
        max_object_header_bytes=None,
        max_metadata_cache_bytes=None,
        security=None,
        remote_config=None,
        storage_options=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "exposes unified multi-file planner contracts directly to Python"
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
        storage_mode: &str,
        chunk_cache_preemption: Option<f64>,
        outer_workers: Option<usize>,
        scan_io_cap: Option<usize>,
        io_concurrency: Option<usize>,
        io_prefetch_bytes: Option<usize>,
        rlimit_nofile: Option<usize>,
        max_mem_bytes: Option<u128>,
        ledger_dir: Option<PathBuf>,
        policy: Option<&Bound<'_, PyAny>>,
        session: Option<PyRef<'_, PlannedSession>>,
        collect_manifests: bool,
        max_chunk_bytes: Option<usize>,
        max_object_header_bytes: Option<usize>,
        max_metadata_cache_bytes: Option<usize>,
        security: Option<&Bound<'_, PyAny>>,
        remote_config: Option<&Bound<'_, PyAny>>,
        storage_options: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if paths.is_empty() {
            return Err(PyValueError::new_err("paths must be non-empty"));
        }
        if max_open_files == Some(0) {
            return Err(PyValueError::new_err("max_open_files must be positive"));
        }
        if io_concurrency == Some(0) {
            return Err(PyValueError::new_err(
                "io_concurrency must be positive when set",
            ));
        }
        if io_prefetch_bytes == Some(0) {
            return Err(PyValueError::new_err(
                "io_prefetch_bytes must be positive when set",
            ));
        }
        let checked_threads = validate_num_threads(num_threads)?;
        let mode = parse_storage_mode(storage_mode)?;
        let w0 = validate_preemption(chunk_cache_preemption)?;
        let parsed_security = crate::security::parse_security_arg(security)?;
        let resolved_session = match session {
            Some(sess) => sess.inner_arc(),
            None => {
                let parsed_policy = policy_from_py_opt(policy)?;
                let budget = RsResourceBudget {
                    max_mem_bytes,
                    num_threads: checked_threads.or_else(netcdf_planner::current_scoped_threads),
                    num_workers: None,
                    auto_stream: AutoStreamMode::Auto,
                    shared_mmap_bytes: 0,
                    extra_private_bytes: 0,
                    clamp_low_ram: false,
                    prefer_physical_cores: false,
                    prefetch_buffers: 1,
                    io_concurrency,
                    io_prefetch_bytes,
                    ledger_dir,
                    policy: parsed_policy,
                };
                Arc::new(
                    RsPlannedSession::new(budget)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )
            }
        };

        let mf_req = MultiFileRequest {
            file_count: paths.len(),
            chunk_cache_bytes,
            chunk_cache_slots,
            max_open_files,
            rlimit_nofile,
            outer_workers,
            scan_io_cap,
            io_concurrency,
            io_prefetch_bytes,
            storage_fs_kind: None,
            storage_is_rotational: None,
            storage_medium: None,
        };
        let mut plan = resolved_session
            .plan_multifile(&mf_req)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        plan.scan_workers = plan.scan_workers.min(plan.max_open_files).max(1);
        let active_policy = resolved_session.budget().policy;
        let explicit_prefetch = io_prefetch_bytes
            .or(resolved_session.budget().io_prefetch_bytes)
            .is_some();

        let any_remote = paths.iter().any(|p| crate::remote::is_remote_mf_url(p));
        let remote_spec = if any_remote || remote_config.is_some() || storage_options.is_some() {
            let parsed_remote =
                crate::remote::parse_http_and_object_store_config(remote_config, storage_options)?;
            Some(Arc::new(crate::remote::RemoteMfSpec {
                http: parsed_remote.http,
                object_store: parsed_remote.object_store,
                has_extra_py_opts: parsed_remote.has_extra_py_opts,
                has_non_http_opts: parsed_remote.has_non_http_opts,
                py_remote_config: remote_config
                    .filter(|o| !o.is_none())
                    .map(|o| o.clone().unbind()),
                py_storage_options: storage_options
                    .filter(|o| !o.is_none())
                    .map(|o| o.clone().unbind()),
            }))
        } else {
            None
        };

        let open_spec = OpenSpec {
            chunk_cache_bytes: plan.per_file_chunk_cache_bytes,
            chunk_cache_slots: plan.per_file_chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            storage_mode: mode,
            chunk_cache_preemption: w0,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            security: parsed_security,
            offline_storage_policy: active_policy.offline_storage_policy,
            remote: remote_spec,
        };
        let mut scan_workers = plan.scan_workers;

        // Single-pass metadata + chunk_manifest scan. Every descriptor is
        // dropped immediately when its scan finishes (open_file_count == 0).
        // Probe `paths[0]` serially first so tape/offline or rotational media
        // drop `scan_workers` before fanning out opens across `paths[1..]`.
        let any_tape = AtomicBool::new(false);
        let any_rotational = AtomicBool::new(false);
        let any_non_rotational = AtomicBool::new(false);
        let any_network = AtomicBool::new(false);
        let any_fuse = AtomicBool::new(false);
        let any_local = AtomicBool::new(false);
        let record_and_extract = |file: &NcFile, grp_ref: Option<&str>| {
            match file.filesystem_kind() {
                netcdf_reader::FilesystemKind::Network => {
                    any_network.store(true, Ordering::Relaxed);
                }
                netcdf_reader::FilesystemKind::Fuse => {
                    any_fuse.store(true, Ordering::Relaxed);
                }
                netcdf_reader::FilesystemKind::Local => {
                    any_local.store(true, Ordering::Relaxed);
                }
                netcdf_reader::FilesystemKind::Unknown => {}
            }
            match file.storage_medium() {
                netcdf_reader::StorageMedium::TapeOrOffline => {
                    any_tape.store(true, Ordering::Relaxed);
                }
                netcdf_reader::StorageMedium::Rotational => {
                    any_rotational.store(true, Ordering::Relaxed);
                }
                netcdf_reader::StorageMedium::SolidState => {
                    any_non_rotational.store(true, Ordering::Relaxed);
                }
                netcdf_reader::StorageMedium::Unknown => {}
            }
            extract_group_meta(file, grp_ref, collect_manifests)
        };
        let files_scanned = paths.len();
        let tracker = FdTracker::new(plan.max_open_files);
        let cache = Mutex::new(HandleCache::new(files_scanned, plan.max_open_files));
        let seed_remote_handle = |idx: usize, path: &str, file: NcFile| {
            if !crate::remote::is_remote_mf_url(path) {
                return;
            }
            let reservation = {
                let mut st = lock_unpoisoned(&tracker.state);
                if st.live < tracker.cap {
                    st.live += 1;
                    if st.live > st.peak {
                        st.peak = st.live;
                    }
                    Some(FdReservation {
                        tracker: Arc::clone(&tracker),
                    })
                } else {
                    None
                }
            };
            if let Some(slot) = reservation {
                let tracked = Arc::new(TrackedNcFile {
                    file: Arc::new(file),
                    leases: AtomicUsize::new(0),
                    _slot: slot,
                });
                let dropped = lock_unpoisoned(&cache).insert(idx, tracked);
                drop(dropped);
            }
        };
        let metas = detach_scoped(py, None, || -> PyResult<_> {
            let grp_ref = group_path.as_deref();
            let first_file = open_spec.open_file(&paths[0])?;
            let first_meta = record_and_extract(&first_file, grp_ref)?;
            seed_remote_handle(0, &paths[0], first_file);
            if any_tape.load(Ordering::Relaxed) {
                scan_workers = 1;
            } else if any_rotational.load(Ordering::Relaxed)
                && plan.io_concurrency.is_none()
                && active_policy.auto_detect_storage_io
            {
                scan_workers = scan_workers.min(active_policy.rotational_io_concurrency.max(1));
            }
            let mut metas = Vec::with_capacity(paths.len());
            metas.push(first_meta);
            if paths.len() == 1 {
                return Ok(metas);
            }
            let remaining = paths.len() - 1;
            let next = AtomicUsize::new(0);
            let aborted = AtomicBool::new(false);
            let meta_slots: Vec<Mutex<Option<FileMetadata>>> =
                (0..remaining).map(|_| Mutex::new(None)).collect();
            let first_err: Mutex<Option<PyErr>> = Mutex::new(None);
            let eff_scan = scan_workers.min(remaining).max(1);

            std::thread::scope(|scope| {
                for _ in 0..eff_scan {
                    scope.spawn(|| loop {
                        if aborted.load(Ordering::Relaxed) {
                            break;
                        }
                        let local_idx = next.fetch_add(1, Ordering::Relaxed);
                        if local_idx >= remaining {
                            break;
                        }
                        let file_idx = local_idx + 1;
                        let opened = open_spec.open_file(&paths[file_idx]).and_then(|file| {
                            let meta = record_and_extract(&file, grp_ref)?;
                            Ok((file, meta))
                        });
                        match opened {
                            Ok((file, meta)) => {
                                seed_remote_handle(file_idx, &paths[file_idx], file);
                                let mut mg = lock_unpoisoned(&meta_slots[local_idx]);
                                *mg = Some(meta);
                            }
                            Err(err) => {
                                aborted.store(true, Ordering::Relaxed);
                                let mut eg = lock_unpoisoned(&first_err);
                                if eg.is_none() {
                                    *eg = Some(err);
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
            for slot in meta_slots {
                metas.push(
                    slot.into_inner()
                        .ok()
                        .flatten()
                        .ok_or_else(|| PyRuntimeError::new_err("missing scanned file metadata"))?,
                );
            }
            Ok(metas)
        })?;

        let max_flat_threads = plan.budget_cpus.max(1);
        let available_for_inner = (max_flat_threads / plan.outer_workers.max(1)).max(1);
        let flat_threads = match checked_threads.or(resolved_session.budget().num_threads) {
            Some(requested) => requested.clamp(1, max_flat_threads),
            None => available_for_inner,
        };
        let detected_medium = if any_tape.load(Ordering::Relaxed) {
            netcdf_reader::StorageMedium::TapeOrOffline
        } else if any_rotational.load(Ordering::Relaxed) {
            netcdf_reader::StorageMedium::Rotational
        } else if any_non_rotational.load(Ordering::Relaxed) {
            netcdf_reader::StorageMedium::SolidState
        } else {
            netcdf_reader::StorageMedium::Unknown
        };
        plan.storage_medium = detected_medium;
        plan.scan_workers = scan_workers;
        if detected_medium == netcdf_reader::StorageMedium::TapeOrOffline {
            let cap = active_policy.tape_io_concurrency.max(1);
            plan.scan_workers = 1;
            plan.io_concurrency = Some(cap);
            if !explicit_prefetch {
                plan.io_prefetch_bytes = plan
                    .io_prefetch_bytes
                    .min(netcdf_planner::session::TAPE_AUTO_PREFETCH_CAP_BYTES)
                    .max(1);
            }
            if active_policy.offline_storage_policy
                == netcdf_reader::OfflineStoragePolicy::WarnSequential
            {
                let msg = format!(
                    "Detected tape/offline storage medium; serializing metadata scans (scan_workers=1) and forcing sequential I/O (io_concurrency={cap})."
                );
                plan.warnings.push(msg.clone());
                crate::emit_runtime_warning(py, &msg)?;
            }
        } else if plan.io_concurrency.is_none() {
            let fs_kind = if any_network.load(Ordering::Relaxed) {
                netcdf_reader::FilesystemKind::Network
            } else if any_fuse.load(Ordering::Relaxed) {
                netcdf_reader::FilesystemKind::Fuse
            } else if any_local.load(Ordering::Relaxed) {
                netcdf_reader::FilesystemKind::Local
            } else {
                netcdf_reader::FilesystemKind::Unknown
            };
            plan.io_concurrency = resolved_session.resolve_auto_io_concurrency_for_medium(
                fs_kind,
                detected_medium,
                flat_threads,
            );
        }

        let cache = cache.into_inner().unwrap_or_else(|e| e.into_inner());
        let sess_tel = resolved_session.telemetry();
        let telemetry = MfTelemetry {
            files_scanned,
            waves_executed: 0,
            spans_executed: 0,
            shrink_events: 0,
            coalesce_events: 0,
            last_batch_window: plan.initial_batch_files,
            last_pool_threads: 0,
            peak_observed_rss_bytes: sess_tel.peak_observed_rss_bytes,
            decoupled_pipeline_runs: 0,
        };

        Ok(Self {
            group_path,
            open_spec,
            session: resolved_session,
            plan,
            flat_threads,
            tracker,
            wave_mu: Mutex::new(()),
            state: Mutex::new(MfState {
                paths,
                metas,
                cache,
                generation: 0,
            }),
            telemetry: Mutex::new(telemetry),
            handles_opened_after_scan: AtomicU64::new(0),
        })
    }

    #[getter]
    fn paths(&self) -> Vec<String> {
        lock_unpoisoned(&self.state).paths.clone()
    }

    #[getter]
    fn num_files(&self) -> usize {
        lock_unpoisoned(&self.state).paths.len()
    }

    #[getter]
    fn group_path(&self) -> Option<String> {
        self.group_path.clone()
    }

    #[getter]
    fn open_file_count(&self) -> usize {
        lock_unpoisoned(&self.tracker.state).live
    }

    fn peak_open_file_count(&self) -> usize {
        lock_unpoisoned(&self.tracker.state).peak
    }

    #[getter]
    fn max_open_files(&self) -> usize {
        self.plan.max_open_files
    }

    #[getter]
    fn per_file_chunk_cache_bytes(&self) -> usize {
        self.plan.per_file_chunk_cache_bytes
    }

    #[getter]
    fn total_chunk_cache_bytes(&self) -> usize {
        self.plan.total_chunk_cache_bytes
    }

    #[getter]
    fn scan_workers(&self) -> usize {
        self.plan.scan_workers
    }

    #[getter]
    fn file_workers(&self) -> usize {
        self.plan.file_workers
    }

    #[getter]
    fn inner_rayon_threads(&self) -> usize {
        self.plan.inner_rayon_threads
    }

    #[getter]
    fn flat_threads(&self) -> usize {
        self.flat_threads
    }

    #[getter]
    fn io_concurrency(&self) -> Option<usize> {
        self.plan.io_concurrency
    }

    #[getter]
    fn io_prefetch_bytes(&self) -> usize {
        self.plan.io_prefetch_bytes
    }

    #[getter]
    fn storage_mode(&self) -> &'static str {
        storage_mode_str(self.open_spec.storage_mode)
    }

    #[getter]
    fn storage_medium(&self) -> &'static str {
        self.plan.storage_medium.as_str()
    }

    /// Permute scanned files and metadata in memory without re-opening or re-statting.
    fn reorder(&self, order: Vec<usize>) -> PyResult<()> {
        let mut guard = lock_unpoisoned(&self.state);
        let n = guard.paths.len();
        validate_permutation(&order, n)?;
        let old_paths = std::mem::take(&mut guard.paths);
        let old_metas = std::mem::take(&mut guard.metas);
        let mut path_opts: Vec<Option<String>> = old_paths.into_iter().map(Some).collect();
        let mut meta_opts: Vec<Option<FileMetadata>> = old_metas.into_iter().map(Some).collect();
        guard.paths.reserve(n);
        guard.metas.reserve(n);
        for &idx in &order {
            let p = path_opts[idx]
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("internal reorder slot missing path"))?;
            let m = meta_opts[idx]
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("internal reorder slot missing meta"))?;
            guard.paths.push(p);
            guard.metas.push(m);
        }
        guard.generation = guard.generation.wrapping_add(1);
        guard.cache.permute(&order);
        Ok(())
    }

    /// Return scanned metadata for every file in current order:
    /// `(path, format, dims, vars, attrs, child_groups)`.
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let guard = lock_unpoisoned(&self.state);
        let mut out = Vec::with_capacity(guard.metas.len());
        for (path, meta) in guard.paths.iter().zip(guard.metas.iter()) {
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

    /// Return a map of complex compound variable names to `"c64"` / `"c128"` tags
    /// from the already-scanned store metadata (zero extra file I/O).
    #[pyo3(signature = ())]
    fn complex_variable_kinds<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let guard = lock_unpoisoned(&self.state);
        if let Some(first) = guard.metas.first() {
            return Ok(complex_kinds_py_dict(py, &first.variables)?.unbind());
        }
        Ok(PyDict::new(py).unbind())
    }

    /// Return single-pass `chunk_manifest` summaries collected per file without payload reads.
    fn chunk_manifests<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let guard = lock_unpoisoned(&self.state);
        let mut out = Vec::with_capacity(guard.metas.len());
        for meta in &guard.metas {
            let d = PyDict::new(py);
            for (name, summary) in &meta.manifests {
                d.set_item(name, summary.to_py_dict(py)?)?;
            }
            out.push(d);
        }
        Ok(PyList::new(py, out)?.unbind())
    }

    /// Return a map of complex compound variable names to `"c64"` / `"c128"` tags
    /// from the already-scanned store metadata (zero extra file I/O).
    #[pyo3(signature = ())]
    fn complex_variable_kinds<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let guard = lock_unpoisoned(&self.state);
        if let Some(first) = guard.metas.first() {
            return Ok(complex_kinds_py_dict(py, &first.variables)?.unbind());
        }
        Ok(PyDict::new(py).unbind())
    }

    /// Return active planner decisions and runtime multi-file telemetry.
    fn plan_summary<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let plan_obj = multifile_plan_to_dict(py, &self.plan)?;
        let d = plan_obj.bind(py);
        let open_count = lock_unpoisoned(&self.tracker.state).live;
        let tel = lock_unpoisoned(&self.telemetry).clone();
        d.set_item("open_file_count", open_count)?;
        d.set_item("files_scanned", tel.files_scanned)?;
        d.set_item("waves_executed", tel.waves_executed)?;
        d.set_item("spans_executed", tel.spans_executed)?;
        d.set_item("flat_threads", self.flat_threads)?;
        d.set_item("last_pool_threads", tel.last_pool_threads)?;
        d.set_item("decoupled_pipeline_runs", tel.decoupled_pipeline_runs)?;
        d.set_item("shrink_events", tel.shrink_events)?;
        d.set_item("coalesce_events", tel.coalesce_events)?;
        d.set_item("last_batch_window", tel.last_batch_window)?;
        d.set_item("peak_observed_rss_bytes", tel.peak_observed_rss_bytes)?;
        d.set_item(
            "handles_opened_after_scan",
            self.handles_opened_after_scan.load(Ordering::Relaxed),
        )?;
        d.set_item(
            "storage_mode",
            storage_mode_str(self.open_spec.storage_mode),
        )?;
        Ok(plan_obj)
    }

    /// Return discovered CF time coordinate metadata dicts for each file.
    fn cf_time_coordinates<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let guard = lock_unpoisoned(&self.state);
        let mut out = Vec::with_capacity(guard.metas.len());
        for meta in &guard.metas {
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

    /// Return a map of complex compound variable names to `"c64"` / `"c128"` tags
    /// from the already-scanned store metadata (zero extra file I/O).
    #[pyo3(signature = ())]
    fn complex_variable_kinds<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let guard = lock_unpoisoned(&self.state);
        if let Some(first) = guard.metas.first() {
            return Ok(complex_kinds_py_dict(py, &first.variables)?.unbind());
        }
        Ok(PyDict::new(py).unbind())
    }

    /// Read an outer/basic slice of a variable from a single file index via
    /// the bounded LRU handle pool (zero duplicate store open or `os.stat`).
    #[pyo3(signature = (file_idx, name, axes, decode_complex=true))]
    fn read_file_slice<'py>(
        &self,
        py: Python<'py>,
        file_idx: usize,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        self.read_file_slice_in_group(
            py,
            file_idx,
            self.group_path.as_deref(),
            name,
            axes,
            decode_complex,
        )
    }

    /// Read an outer/basic slice of a variable inside an explicit NetCDF-4
    /// group path using the same shared bounded LRU handle pool.
    #[pyo3(signature = (file_idx, group_path, name, axes, decode_complex=true))]
    fn read_group_file_slice<'py>(
        &self,
        py: Python<'py>,
        file_idx: usize,
        group_path: Option<&str>,
        name: &str,
        axes: Vec<Bound<'py, PyAny>>,
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        self.read_file_slice_in_group(py, file_idx, group_path, name, axes, decode_complex)
    }

    /// Execute coalesced multi-variable / multi-slice reads against one file
    /// and group through the shared bounded handle pool in a single GIL-free call.
    #[pyo3(signature = (file_idx, requests, group_path=None, on_error="raise", max_gap_bytes=DEFAULT_COALESCE_MAX_GAP_BYTES, max_coalesced_bytes=None, max_memory_bytes=None, use_parallel_decode=false))]
    #[expect(
        clippy::too_many_arguments,
        clippy::type_complexity,
        reason = "mirrors NcFileHandle::read_many batch control interface"
    )]
    fn read_batch_chunks<'py>(
        &self,
        py: Python<'py>,
        file_idx: usize,
        requests: Vec<(
            String,
            Option<Vec<(bool, u64, u64, u64)>>,
            Vec<usize>,
            Option<Vec<(Vec<(bool, u64, u64, u64)>, Vec<usize>)>>,
        )>,
        group_path: Option<&str>,
        on_error: &str,
        max_gap_bytes: u64,
        max_coalesced_bytes: Option<usize>,
        max_memory_bytes: Option<usize>,
        use_parallel_decode: bool,
    ) -> PyResult<Py<PyList>> {
        let file = self.open_or_get_detached(py, file_idx)?;
        crate::batch_manifest::read_many_impl(
            py,
            file.file_arc(),
            requests,
            group_path,
            on_error,
            max_gap_bytes,
            max_coalesced_bytes,
            max_memory_bytes,
            use_parallel_decode,
            Some(self.flat_threads.max(1)),
            self.plan.io_concurrency,
        )
    }

    /// Recursively discover group trees across all files in parallel while
    /// enforcing bounded open handles (`max_open_files`).
    #[pyo3(signature = (group_filter=None, policy="strict"))]
    fn discover_tree_metadata<'py>(
        &self,
        py: Python<'py>,
        group_filter: Option<Vec<String>>,
        policy: &str,
    ) -> PyResult<Py<PyDict>> {
        if policy != "strict" && policy != "union" {
            return Err(PyValueError::new_err(format!(
                "policy must be 'strict' or 'union', got {policy:?}"
            )));
        }
        let paths = lock_unpoisoned(&self.state).paths.clone();
        let open_spec = self.open_spec.clone();
        let window = self.plan.max_open_files.max(1);
        let workers_cap = self.plan.scan_workers.min(window).max(1);
        let filters: Option<Vec<String>> = group_filter.map(|items| {
            items
                .into_iter()
                .map(|s| {
                    let trimmed = s.trim_matches('/');
                    if trimmed.is_empty() {
                        "/".to_string()
                    } else {
                        format!("/{trimmed}")
                    }
                })
                .collect()
        });

        let scanned: Vec<(String, BTreeMap<String, FileMetadata>)> =
            detach_scoped(py, None, || -> PyResult<_> {
                enum TreeFile {
                    Leased(LeasedNcFile),
                    Owned(Box<NcFile>),
                }
                impl std::ops::Deref for TreeFile {
                    type Target = NcFile;
                    fn deref(&self) -> &NcFile {
                        match self {
                            Self::Leased(l) => l,
                            Self::Owned(f) => f,
                        }
                    }
                }
                let scan_one =
                    |global_idx: usize,
                     p: &str|
                     -> PyResult<(String, BTreeMap<String, FileMetadata>)> {
                        let file = if crate::remote::is_remote_mf_url(p) {
                            TreeFile::Leased(self.open_or_get(global_idx)?)
                        } else {
                            TreeFile::Owned(Box::new(open_spec.open_file(p)?))
                        };
                        let root = file.group("/").map_err(nc_err_to_py)?;
                        let mut tree = BTreeMap::new();
                        collect_recursive(&file, root, "/", &filters, &mut tree);
                        Ok((p.to_string(), tree))
                    };
                fn matches_group_filter(path: &str, filters: &Option<Vec<String>>) -> bool {
                    let Some(ref list) = filters else {
                        return true;
                    };
                    list.iter().any(|f| {
                        if f == "/" {
                            return path == "/";
                        }
                        path == f
                            || path
                                .strip_prefix(f.as_str())
                                .is_some_and(|rest| rest.starts_with('/'))
                    })
                }

                fn collect_recursive(
                    file: &NcFile,
                    group: &netcdf_core::NcGroup,
                    full_path: &str,
                    filters: &Option<Vec<String>>,
                    out: &mut BTreeMap<String, FileMetadata>,
                ) {
                    if matches_group_filter(full_path, filters) {
                        out.insert(
                            full_path.to_string(),
                            FileMetadata {
                                format: file.format(),
                                dimensions: group.dimensions.clone(),
                                variables: group.variables.clone(),
                                attributes: group.attributes.clone(),
                                children: group.groups.iter().map(|g| g.name.clone()).collect(),
                                manifests: BTreeMap::new(),
                            },
                        );
                    }
                    for sub in &group.groups {
                        let child_path = if full_path == "/" {
                            format!("/{}", sub.name)
                        } else {
                            format!("{full_path}/{}", sub.name)
                        };
                        collect_recursive(file, sub, &child_path, filters, out);
                    }
                }

                let mut all = Vec::with_capacity(paths.len());
                for (chunk_idx, chunk) in paths.chunks(window).enumerate() {
                    let base_idx = chunk_idx * window;
                    let workers = workers_cap.min(chunk.len()).max(1);
                    if workers > 1 && chunk.len() > 1 {
                        type TreeScanSlot =
                            Option<PyResult<(String, BTreeMap<String, FileMetadata>)>>;
                        let next_idx = AtomicUsize::new(0);
                        let slots: Mutex<Vec<TreeScanSlot>> =
                            Mutex::new((0..chunk.len()).map(|_| None).collect());
                        std::thread::scope(|scope| {
                            for _ in 0..workers {
                                scope.spawn(|| loop {
                                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                    if i >= chunk.len() {
                                        break;
                                    }
                                    let p = &chunk[i];
                                    let res = scan_one(base_idx + i, p);
                                    lock_unpoisoned(&slots)[i] = Some(res);
                                });
                            }
                        });
                        let finalized = slots.into_inner().unwrap_or_else(|e| e.into_inner());
                        for entry in finalized.into_iter().flatten() {
                            all.push(entry?);
                        }
                    } else {
                        for (i, p) in chunk.iter().enumerate() {
                            all.push(scan_one(base_idx + i, p)?);
                        }
                    }
                }
                Ok(all)
            })?;

        // Gather union of all group paths in sorted order.
        let mut all_groups: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for (_p, tree) in &scanned {
            for k in tree.keys() {
                all_groups.insert(k.clone());
            }
        }

        if policy == "strict" && scanned.len() > 1 {
            let ref_keys: std::collections::BTreeSet<&str> =
                scanned[0].1.keys().map(String::as_str).collect();
            for (path, tree) in &scanned[1..] {
                let cur_keys: std::collections::BTreeSet<&str> =
                    tree.keys().map(String::as_str).collect();
                if cur_keys != ref_keys {
                    let missing: Vec<&str> = ref_keys.difference(&cur_keys).copied().collect();
                    let extra: Vec<&str> = cur_keys.difference(&ref_keys).copied().collect();
                    return Err(PyValueError::new_err(format!(
                        "group hierarchy mismatch in {path:?}: missing={missing:?}, extra={extra:?}"
                    )));
                }
            }
        }

        let groups_dict = PyDict::new(py);
        let presence_dict = PyDict::new(py);
        let missing_dict = PyDict::new(py);
        let complex_kinds_dict = PyDict::new(py);
        let group_paths_list = PyList::empty(py);
        for gpath in &all_groups {
            group_paths_list.append(gpath)?;
            let meta_list = PyList::empty(py);
            let pres_list = PyList::empty(py);
            let miss_list = PyList::empty(py);
            let mut recorded_complex = false;
            for (f_idx, (path, tree)) in scanned.iter().enumerate() {
                if let Some(meta) = tree.get(gpath) {
                    if !recorded_complex {
                        complex_kinds_dict
                            .set_item(gpath, complex_kinds_py_dict(py, &meta.variables)?)?;
                        recorded_complex = true;
                    }
                    let dims = dims_to_py_list(py, &meta.dimensions)?;
                    let vars_vec: Vec<Bound<'py, PyTuple>> = meta
                        .variables
                        .iter()
                        .map(|v| var_to_py_tuple(py, v))
                        .collect::<PyResult<_>>()?;
                    let vars = PyList::new(py, vars_vec)?;
                    let attrs = attrs_to_py_dict(py, &meta.attributes)?;
                    let children = PyList::new(py, &meta.children)?;
                    meta_list.append(PyTuple::new(
                        py,
                        [
                            path.clone().into_pyobject(py)?.into_any(),
                            format_str(meta.format).into_pyobject(py)?.into_any(),
                            dims.into_any(),
                            vars.into_any(),
                            attrs.into_any(),
                            children.into_any(),
                        ],
                    )?)?;
                    pres_list.append(f_idx)?;
                } else {
                    miss_list.append(path)?;
                }
            }
            groups_dict.set_item(gpath, meta_list)?;
            presence_dict.set_item(gpath, pres_list)?;
            if !miss_list.is_empty() {
                missing_dict.set_item(gpath, miss_list)?;
            }
        }

        let out = PyDict::new(py);
        out.set_item("group_paths", group_paths_list)?;
        out.set_item("groups", groups_dict)?;
        out.set_item("presence", presence_dict)?;
        out.set_item("missing_groups", missing_dict)?;
        out.set_item("complex_kinds", complex_kinds_dict)?;
        out.set_item("policy", policy)?;
        out.set_item("num_files", scanned.len())?;
        Ok(out.unbind())
    }

    /// Read a concatenated outer/basic slice of a variable inside an explicit
    /// group path across an arbitrary subset of file indices using the shared
    /// bounded handle pool.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors public Python read_group_concat_slice signature"
    )]
    #[pyo3(signature = (group_path, name, file_indices, concat_axis, file_lengths, axes, decode_complex=true))]
    fn read_group_concat_slice<'py>(
        &self,
        py: Python<'py>,
        group_path: Option<&str>,
        name: &str,
        file_indices: Vec<usize>,
        concat_axis: usize,
        file_lengths: Vec<usize>,
        axes: Vec<Bound<'py, PyAny>>,
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        if file_indices.is_empty() || file_indices.len() != file_lengths.len() {
            return Err(PyValueError::new_err(
                "file_indices and file_lengths must be non-empty and match in length",
            ));
        }
        let full_path = qualify_var_path(group_path.unwrap_or(""), name);
        let (base_shape, dtype) = {
            let first_file = self.open_or_get_detached(py, file_indices[0])?;
            detach_serial(py, || -> PyResult<_> {
                let first_var = first_file.variable(&full_path).map_err(nc_err_to_py)?;
                Ok((first_var.shape(), first_var.dtype.clone()))
            })?
        };
        let (parsed_axes, out_shape) =
            parse_concat_selection(base_shape, concat_axis, &file_lengths, &full_path, axes)?;
        self.dispatch_concat_slice(
            py,
            &full_path,
            &dtype,
            concat_axis,
            &file_lengths,
            Some(&file_indices),
            &parsed_axes,
            &out_shape,
            decode_complex,
        )
    }

    /// Dispatch a cross-file outer/basic slice directly across overlapping files in Rust.
    #[pyo3(signature = (name, concat_axis, file_lengths, axes, decode_complex=true))]
    fn read_concat_slice<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        concat_axis: usize,
        file_lengths: Vec<usize>,
        axes: Vec<Bound<'py, PyAny>>,
        decode_complex: bool,
    ) -> PyResult<Py<PyAny>> {
        let (base_shape, dtype) = {
            let guard = lock_unpoisoned(&self.state);
            if file_lengths.len() != guard.paths.len() {
                return Err(PyValueError::new_err(
                    "file_lengths length must match number of files",
                ));
            }
            let first_var = guard.metas[0]
                .variables
                .iter()
                .find(|v| v.name == name)
                .ok_or_else(|| PyKeyError::new_err(format!("variable '{name}' not found")))?;
            (first_var.shape(), first_var.dtype.clone())
        };
        let full_path = qualify_var_path(self.group_path.as_deref().unwrap_or(""), name);
        let (parsed_axes, out_shape) =
            parse_concat_selection(base_shape, concat_axis, &file_lengths, &full_path, axes)?;
        self.dispatch_concat_slice(
            py,
            &full_path,
            &dtype,
            concat_axis,
            &file_lengths,
            None,
            &parsed_axes,
            &out_shape,
            decode_complex,
        )
    }

    /// Evict all cached file handles and release their FD tracker slots.
    /// Idempotent and safe to call multiple times or during garbage collection.
    fn close(&self) {
        let dropped = {
            let mut guard = lock_unpoisoned(&self.state);
            guard.generation = guard.generation.wrapping_add(1);
            guard.cache.clear()
        };
        drop(dropped);
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MfNcStore>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_classic_file() -> Arc<NcFile> {
        let mut bytes = vec![0u8; 32];
        bytes[..4].copy_from_slice(b"CDF\x01");
        Arc::new(NcFile::from_bytes(&bytes).expect("minimal classic file"))
    }

    struct TestLeasePool {
        tracker: Arc<FdTracker>,
        cache: Mutex<HandleCache>,
        dummy_file: Arc<NcFile>,
    }

    impl TestLeasePool {
        fn new(n_files: usize, cap: usize) -> Self {
            Self {
                tracker: FdTracker::new(cap),
                cache: Mutex::new(HandleCache::new(n_files, cap)),
                dummy_file: minimal_classic_file(),
            }
        }

        fn acquire(&self, idx: usize) -> LeasedNcFile {
            {
                let mut cache = lock_unpoisoned(&self.cache);
                if let Some(leased) = cache.get_leased(idx) {
                    return leased;
                }
            }
            let reservation = loop {
                let epoch = lock_unpoisoned(&self.tracker.state).release_epoch;
                let evicted = {
                    let mut cache = lock_unpoisoned(&self.cache);
                    if let Some(leased) = cache.get_leased(idx) {
                        return leased;
                    }
                    cache.evict_one_unleased()
                };
                let evicted_none = evicted.is_none();
                drop(evicted);
                let mut st = lock_unpoisoned(&self.tracker.state);
                if st.live < self.tracker.cap {
                    st.live += 1;
                    if st.live > st.peak {
                        st.peak = st.live;
                    }
                    break FdReservation {
                        tracker: Arc::clone(&self.tracker),
                    };
                }
                if evicted_none && st.release_epoch == epoch {
                    drop(self.tracker.cv.wait(st).unwrap_or_else(|e| e.into_inner()));
                }
            };
            let tracked = Arc::new(TrackedNcFile {
                file: Arc::clone(&self.dummy_file),
                leases: AtomicUsize::new(1),
                _slot: reservation,
            });
            let evicted = {
                let mut cache = lock_unpoisoned(&self.cache);
                cache.insert(idx, Arc::clone(&tracked))
            };
            drop(evicted);
            LeasedNcFile::from_initial(tracked)
        }
    }

    #[test]
    fn leased_nc_file_simultaneous_drop_wakes_waiter_without_deadlock() {
        for _ in 0..256 {
            let pool = Arc::new(TestLeasePool::new(2, 1));
            let l1 = pool.acquire(0);
            let l2 = pool.acquire(0);
            let barrier = Arc::new(std::sync::Barrier::new(3));

            let b1 = Arc::clone(&barrier);
            let t1 = std::thread::spawn(move || {
                b1.wait();
                drop(l1);
            });
            let b2 = Arc::clone(&barrier);
            let t2 = std::thread::spawn(move || {
                b2.wait();
                drop(l2);
            });
            let p3 = Arc::clone(&pool);
            let b3 = Arc::clone(&barrier);
            let t3 = std::thread::spawn(move || {
                b3.wait();
                let l3 = p3.acquire(1);
                drop(l3);
            });

            t1.join().unwrap();
            t2.join().unwrap();
            t3.join().unwrap();
        }
    }

    #[test]
    fn leased_nc_file_concurrent_stress_10000_iterations_no_deadlock() {
        let pool = Arc::new(TestLeasePool::new(4, 1));
        let threads: Vec<_> = (0..4)
            .map(|tid| {
                let pool = Arc::clone(&pool);
                std::thread::spawn(move || {
                    for iter in 0..2_500 {
                        let idx = (tid + iter) % 4;
                        let lease = pool.acquire(idx);
                        assert_eq!(lease.format(), netcdf_core::NcFormat::Classic);
                        drop(lease);
                    }
                })
            })
            .collect();
        for handle in threads {
            handle.join().unwrap();
        }
    }

    #[test]
    fn handle_cache_clear_releases_fd_slots_and_is_idempotent() {
        let pool = TestLeasePool::new(3, 3);
        let l0 = pool.acquire(0);
        let l1 = pool.acquire(1);
        drop(l0);
        drop(l1);
        assert_eq!(lock_unpoisoned(&pool.tracker.state).live, 2);

        let dropped = lock_unpoisoned(&pool.cache).clear();
        assert_eq!(dropped.len(), 2);
        drop(dropped);
        assert_eq!(lock_unpoisoned(&pool.tracker.state).live, 0);

        let dropped_again = lock_unpoisoned(&pool.cache).clear();
        assert!(dropped_again.is_empty());
        assert_eq!(lock_unpoisoned(&pool.tracker.state).live, 0);
    }
}
