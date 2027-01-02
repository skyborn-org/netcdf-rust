//! Read-side HDF5 Virtual Dataset (VDS) resolution and hyperslab gathering.
//!
//! Reads layout v4 class 3 (`Virtual`) datasets across regular hyperslab
//! concatenation, `H5S_SEL_ALL`, and `%b` unlimited block templates. Missing
//! source files or datasets yield the virtual dataset's declared fill value.

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use hdf5_core::{
    decode_virtual_mappings, expand_vds_block_template, has_printf_block_token, VirtualMapping,
    VirtualSelection, UNLIMITED,
};
use ndarray::{ArrayD, IxDyn};

use crate::dataset::{
    normalize_selection, row_major_strides, Dataset, ResolvedSelection, ResolvedSelectionDim,
    SliceInfo, SliceInfoElem,
};
use crate::datatype_api::H5Type;
use crate::error::{Error, Result};
use crate::{open_external_file_within_base, Hdf5File};

const MAX_VDS_DEPTH: usize = 8;

thread_local! {
    static VDS_RECURSION_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct VdsDepthGuard;

impl VdsDepthGuard {
    fn enter() -> Result<Self> {
        let next = VDS_RECURSION_DEPTH.with(|cell| {
            let current = cell.get();
            let updated = current.checked_add(1)?;
            if updated > MAX_VDS_DEPTH {
                return None;
            }
            cell.set(updated);
            Some(updated)
        });
        if next.is_none() {
            return Err(Error::InvalidData(format!(
                "virtual dataset recursion depth exceeded limit {MAX_VDS_DEPTH}"
            )));
        }
        Ok(Self)
    }
}

impl Drop for VdsDepthGuard {
    fn drop(&mut self) {
        VDS_RECURSION_DEPTH.with(|cell| cell.set(cell.get().saturating_sub(1)));
    }
}

fn is_missing_dataset_err(err: &Error) -> bool {
    match err {
        Error::DatasetNotFound(_) | Error::GroupNotFound(_) => true,
        Error::Context { source, .. } => is_missing_dataset_err(source),
        _ => false,
    }
}

impl Dataset {
    /// Load and decode the virtual-dataset mapping table stored in the global heap.
    pub(crate) fn load_virtual_mappings(
        &self,
        heap_address: u64,
        heap_index: u32,
    ) -> Result<Vec<VirtualMapping>> {
        let idx = u16::try_from(heap_index)
            .map_err(|_| Error::InvalidData("VDS global-heap index exceeds u16".into()))?;
        let collection = self.context.global_heap(heap_address)?;
        let object = collection.get_object(idx).ok_or_else(|| {
            Error::InvalidData(format!(
                "missing VDS mapping object {idx} at global heap {heap_address:#x}"
            ))
        })?;
        decode_virtual_mappings(&object.data).map_err(|e| Error::InvalidData(e.to_string()))
    }

    /// Read an entire virtual dataset into an `ArrayD<T>`, filling unavailable
    /// source regions with the declared fill value (or `T::default()`).
    pub(crate) fn read_virtual_array<T: H5Type>(
        &self,
        heap_address: u64,
        heap_index: u32,
    ) -> Result<ArrayD<T>> {
        let shape: Vec<u64> = self.dataspace.dims.clone();
        let shape_usize: Vec<usize> = shape
            .iter()
            .map(|&d| {
                usize::try_from(d)
                    .map_err(|_| Error::InvalidData("VDS dimension overflows usize".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let elem_size = self.raw_element_size()?;
        let total_elems = shape_usize.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| Error::InvalidData("VDS element count overflows usize".into()))
        })?;
        self.check_read_budget(total_elems as u64)?;
        let total_bytes = total_elems
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS byte size overflows usize".into()))?;
        self.reserve_alloc(total_bytes)?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(total_bytes)
            .map_err(|_| Error::ResourceLimit("failed to allocate VDS read buffer".into()))?;
        raw.resize(total_bytes, 0);
        self.read_virtual_bytes_into(heap_address, heap_index, &mut raw)?;
        let arr = self.decode_raw_data::<T>(&raw)?;
        if arr.shape() == shape_usize.as_slice() {
            Ok(arr)
        } else {
            arr.into_shape_with_order(IxDyn(&shape_usize))
                .map_err(|e| Error::InvalidData(format!("VDS reshape failed: {e}")))
        }
    }

    pub(crate) fn read_virtual_slice_raw_bytes(
        &self,
        heap_address: u64,
        heap_index: u32,
        resolved: &ResolvedSelection,
    ) -> Result<Vec<u8>> {
        self.check_read_budget(resolved.result_elements as u64)?;
        if resolved.result_elements == 0 {
            return Ok(Vec::new());
        }
        let elem_size = self.raw_element_size()?;
        let total_bytes = resolved
            .result_elements
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS slice byte size overflows usize".into()))?;
        self.reserve_alloc(total_bytes)?;
        let mut raw = Vec::new();
        raw.try_reserve_exact(total_bytes)
            .map_err(|_| Error::ResourceLimit("failed to allocate VDS slice buffer".into()))?;
        raw.resize(total_bytes, 0);
        self.read_virtual_slice_bytes_into(heap_address, heap_index, resolved, &mut raw)?;
        Ok(raw)
    }

    /// Read a slice of a virtual dataset by reading only intersecting source hyperslabs.
    pub(crate) fn read_virtual_slice<T: H5Type>(
        &self,
        heap_address: u64,
        heap_index: u32,
        selection: &SliceInfo,
    ) -> Result<ArrayD<T>> {
        let resolved = normalize_selection(selection, &self.dataspace.dims)?;
        if resolved.result_elements == 0 {
            self.check_read_budget(0)?;
            return self.decode_buffer_with_shape::<T>(&[], 0, &resolved.result_shape);
        }
        let raw = self.read_virtual_slice_raw_bytes(heap_address, heap_index, &resolved)?;
        self.decode_buffer_with_shape::<T>(&raw, resolved.result_elements, &resolved.result_shape)
    }

    /// Gather raw logical bytes for an entire virtual dataset into `dst`.
    /// Missing source files or datasets preserve the virtual fill value.
    pub(crate) fn read_virtual_bytes_into(
        &self,
        heap_address: u64,
        heap_index: u32,
        dst: &mut [u8],
    ) -> Result<()> {
        let vshape = &self.dataspace.dims;
        let mut dims = Vec::with_capacity(vshape.len());
        let mut result_shape = Vec::with_capacity(vshape.len());
        let mut result_elements = 1usize;
        for &d in vshape {
            let count = usize::try_from(d)
                .map_err(|_| Error::InvalidData("VDS dimension overflows usize".into()))?;
            result_elements = result_elements
                .checked_mul(count)
                .ok_or_else(|| Error::InvalidData("VDS element count overflows usize".into()))?;
            dims.push(ResolvedSelectionDim {
                start: 0,
                end: d,
                step: 1,
                count,
            });
            result_shape.push(count);
        }
        let resolved = ResolvedSelection {
            dims,
            result_shape,
            result_elements,
        };
        self.read_virtual_slice_bytes_into(heap_address, heap_index, &resolved, dst)
    }

    fn read_virtual_slice_bytes_into(
        &self,
        heap_address: u64,
        heap_index: u32,
        resolved: &ResolvedSelection,
        dst: &mut [u8],
    ) -> Result<()> {
        let _guard = VdsDepthGuard::enter()?;
        let elem_size = self.raw_element_size()?;
        let fv_msg = self.fill_value();
        let fill = fv_msg.and_then(|fv| fv.value.as_deref());
        fill_raw_buffer(dst, fill, elem_size)?;

        let vshape = &self.dataspace.dims;
        if vshape.contains(&0) || dst.is_empty() || resolved.result_elements == 0 {
            return Ok(());
        }
        let mappings = self.load_virtual_mappings(heap_address, heap_index)?;
        let dst_dims: Vec<u64> = resolved
            .dims
            .iter()
            .map(|d| u64::try_from(d.count).unwrap_or(u64::MAX))
            .collect();
        let dst_strides = row_major_strides(&dst_dims, "VDS slice stride")?;

        for mapping in &mappings {
            if let Some(unlim_axis) = mapping.virtual_selection.unlimited_axis() {
                if let VirtualSelection::Hyperslab {
                    start,
                    stride,
                    count,
                    block,
                } = &mapping.virtual_selection
                {
                    let rank = vshape.len();
                    if start.len() != rank
                        || stride.len() != rank
                        || count.len() != rank
                        || block.len() != rank
                        || unlim_axis >= rank
                        || resolved.dims.len() != rank
                    {
                        return Err(Error::InvalidData(format!(
                            "VDS UNLIMITED hyperslab rank ({}) does not match virtual dataspace rank ({rank})",
                            start.len()
                        )));
                    }
                    let mut block_idx = 0u64;
                    while let Some(offset) = block_idx.checked_mul(stride[unlim_axis]) {
                        let Some(v_start) = start[unlim_axis].checked_add(offset) else {
                            break;
                        };
                        if v_start >= vshape[unlim_axis] {
                            break;
                        }
                        let block_len = block[unlim_axis].min(vshape[unlim_axis] - v_start);
                        let v_end = v_start.saturating_add(block_len);
                        let sel_dim = &resolved.dims[unlim_axis];
                        if stride[unlim_axis] > 0 && v_start >= sel_dim.end {
                            break;
                        }
                        if !axis_range_intersects_selection(v_start, v_end, sel_dim) {
                            let Some(next_idx) = block_idx.checked_add(1) else {
                                break;
                            };
                            block_idx = next_idx;
                            continue;
                        }
                        let expanded_file =
                            expand_vds_block_template(&mapping.source_file, block_idx)
                                .map_err(|e| Error::InvalidData(e.to_string()))?;
                        let mut concrete_start = start.clone();
                        concrete_start[unlim_axis] = v_start;
                        let mut concrete_count = count.clone();
                        concrete_count[unlim_axis] = 1;
                        let mut concrete_block = block.clone();
                        concrete_block[unlim_axis] = block_len;
                        let expanded_sel = VirtualSelection::Hyperslab {
                            start: concrete_start,
                            stride: stride.clone(),
                            count: concrete_count,
                            block: concrete_block,
                        };
                        self.apply_virtual_mapping(
                            &expanded_file,
                            &mapping.source_dataset,
                            &mapping.source_selection,
                            &expanded_sel,
                            vshape,
                            resolved,
                            &dst_strides,
                            elem_size,
                            dst,
                        )?;
                        let Some(next_idx) = block_idx.checked_add(1) else {
                            break;
                        };
                        block_idx = next_idx;
                    }
                }
                continue;
            }
            if has_printf_block_token(&mapping.source_file) {
                continue;
            }
            self.apply_virtual_mapping(
                &mapping.source_file,
                &mapping.source_dataset,
                &mapping.source_selection,
                &mapping.virtual_selection,
                vshape,
                resolved,
                &dst_strides,
                elem_size,
                dst,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "copies one resolved source mapping into the virtual destination byte buffer"
    )]
    fn apply_virtual_mapping(
        &self,
        source_file: &str,
        source_dataset: &str,
        source_selection: &VirtualSelection,
        virtual_selection: &VirtualSelection,
        vshape: &[u64],
        resolved: &ResolvedSelection,
        dst_strides: &[usize],
        elem_size: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let (v_start, v_stride, v_count, v_block) = expand_selection(virtual_selection, vshape)?;
        let rank = vshape.len();
        if !selection_bbox_intersects_virtual(
            &v_start, &v_stride, &v_count, &v_block, vshape, resolved,
        ) {
            return Ok(());
        }

        let Some(src_h5) = self.open_vds_source(source_file)? else {
            return Ok(());
        };
        let ds_path = if source_dataset.starts_with('/') {
            source_dataset.to_string()
        } else {
            format!("/{source_dataset}")
        };
        let src_ds = match src_h5.dataset(&ds_path) {
            Ok(ds) => ds,
            Err(err) if is_missing_dataset_err(&err) => return Ok(()),
            Err(err) => return Err(err),
        };
        if src_ds.dtype() != self.dtype() {
            return Err(Error::InvalidData(format!(
                "VDS source '{source_file}:{ds_path}' datatype {:?} does not match virtual datatype {:?}",
                src_ds.dtype(),
                self.dtype()
            )));
        }
        if src_ds.raw_element_size()? != elem_size {
            return Err(Error::InvalidData(format!(
                "VDS source '{source_file}:{ds_path}' element size does not match virtual dataset"
            )));
        }
        let sshape = src_ds.shape();
        let (s_start, s_stride, s_count, s_block) = expand_selection(source_selection, sshape)?;

        if s_start.len() != rank {
            return Err(Error::InvalidData(format!(
                "VDS source '{source_file}:{ds_path}' rank {} does not match virtual rank {rank}",
                s_start.len()
            )));
        }

        // Fast path: single contiguous block mapping reads only the exact intersecting source slice.
        if v_count.iter().all(|&c| c == 1) && s_count.iter().all(|&c| c == 1) && v_block == s_block
        {
            validate_single_block_bounds(&v_start, &v_block, vshape, "virtual")?;
            validate_single_block_bounds(&s_start, &s_block, sshape, "source")?;
            if v_block.contains(&0) {
                return Ok(());
            }
            let Some((dst_start, hit_counts, src_sels)) =
                intersect_single_block_mapping(&v_start, &s_start, &v_block, resolved)
            else {
                return Ok(());
            };
            let src_bytes = src_ds.read_raw_slice_bytes(&SliceInfo {
                selections: src_sels,
            })?;
            let src_slice_strides = row_major_strides(&hit_counts, "VDS source slice stride")?;
            copy_strided_block(
                &src_bytes,
                &vec![0u64; rank],
                &src_slice_strides,
                dst,
                &dst_start,
                dst_strides,
                &hit_counts,
                elem_size,
            )?;
            return Ok(());
        }

        // General regular-hyperslab path: read only the bounding source hyperslab.
        let max_elems = self
            .context
            .max_read_bytes
            .min(self.context.security_limits.max_total_alloc_bytes)
            / elem_size.max(1);
        let v_coords =
            collect_hyperslab_coords(&v_start, &v_stride, &v_count, &v_block, vshape, max_elems)?;
        let s_coords =
            collect_hyperslab_coords(&s_start, &s_stride, &s_count, &s_block, sshape, max_elems)?;
        if v_coords.len() != s_coords.len() {
            return Err(Error::InvalidData(format!(
                "VDS mapping '{source_file}:{ds_path}' selection element count mismatch (source {}, virtual {})",
                s_coords.len(),
                v_coords.len()
            )));
        }
        let mut matched_pairs: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
        for (vc, sc) in v_coords.into_iter().zip(s_coords.into_iter()) {
            if let Some(dst_coord) = map_virtual_coord_to_dst(&vc, resolved) {
                matched_pairs.push((sc, dst_coord));
            }
        }
        if matched_pairs.is_empty() {
            return Ok(());
        }
        let mut s_min = vec![u64::MAX; rank];
        let mut s_max = vec![0u64; rank];
        for (sc, _) in &matched_pairs {
            for d in 0..rank {
                s_min[d] = s_min[d].min(sc[d]);
                s_max[d] = s_max[d].max(sc[d]);
            }
        }
        let mut src_sels = Vec::with_capacity(rank);
        let mut src_box_dims = Vec::with_capacity(rank);
        for d in 0..rank {
            let end = s_max[d]
                .checked_add(1)
                .ok_or_else(|| Error::InvalidData("VDS source bbox overflows u64".into()))?;
            src_box_dims.push(end - s_min[d]);
            src_sels.push(SliceInfoElem::Slice {
                start: s_min[d],
                end,
                step: 1,
            });
        }
        let src_bytes = src_ds.read_raw_slice_bytes(&SliceInfo {
            selections: src_sels,
        })?;
        let s_strides = row_major_strides(&src_box_dims, "VDS source bbox stride")?;
        for (sc, dst_coord) in matched_pairs {
            let rel_s: Vec<u64> = (0..rank).map(|d| sc[d] - s_min[d]).collect();
            let s_idx = linear_index(&rel_s, &s_strides)?;
            let v_idx = linear_index(&dst_coord, dst_strides)?;
            let sb = s_idx
                .checked_mul(elem_size)
                .ok_or_else(|| Error::InvalidData("VDS source offset overflow".into()))?;
            let se = sb
                .checked_add(elem_size)
                .ok_or_else(|| Error::InvalidData("VDS source end overflow".into()))?;
            let vb = v_idx
                .checked_mul(elem_size)
                .ok_or_else(|| Error::InvalidData("VDS target offset overflow".into()))?;
            let ve = vb
                .checked_add(elem_size)
                .ok_or_else(|| Error::InvalidData("VDS target end overflow".into()))?;
            let src = src_bytes
                .get(sb..se)
                .ok_or_else(|| Error::InvalidData("VDS source byte range out of bounds".into()))?;
            let target = dst
                .get_mut(vb..ve)
                .ok_or_else(|| Error::InvalidData("VDS target byte range out of bounds".into()))?;
            target.copy_from_slice(src);
        }
        Ok(())
    }

    fn record_external_file_open(&self) -> Result<()> {
        self.context
            .security_state
            .try_record_external_file_open(&self.context.security_limits)
            .map_err(Error::ResourceLimit)
    }

    fn open_vds_source(&self, source_file: &str) -> Result<Option<Hdf5File>> {
        if source_file == "." {
            return Ok(Some(Hdf5File {
                context: Arc::clone(&self.context),
            }));
        }
        let is_abs = hdf5_core::vds::is_absolute_or_rooted_vds_path(source_file);
        if is_abs && !self.context.allow_vds_absolute_paths {
            return Ok(None);
        }
        if !is_abs
            && self.context.external_link_resolver.is_none()
            && hdf5_core::vds::has_parent_dir_traversal(source_file)
        {
            return Err(Error::InvalidData(format!(
                "virtual dataset source path must stay within the resolver base directory: {source_file}"
            )));
        }
        let cache_key = format!("vds:{source_file}");
        if let Some(cached) = self
            .context
            .external_link_cache
            .lock()
            .get(&cache_key)
            .cloned()
        {
            return Ok(Some(cached));
        }
        let opened: Option<Hdf5File> = if let Some(resolver) =
            self.context.external_link_resolver.as_ref()
        {
            if resolver.filesystem_base_dir().is_some() {
                return self.context.resolve_external_link_file(source_file);
            }
            self.context
                .security_state
                .check_external_file_open(&self.context.security_limits)
                .map_err(Error::ResourceLimit)?;
            let Some(file) = resolver.resolve_external_link(source_file)? else {
                return Ok(None);
            };
            self.record_external_file_open()?;
            Some(file)
        } else if is_abs {
            let path = Path::new(source_file);
            if !path.is_absolute() || !path.exists() {
                return Ok(None);
            }
            self.context
                .security_state
                .check_external_file_open(&self.context.security_limits)
                .map_err(Error::ResourceLimit)?;
            let file = io_guard::open_file_with_retry(path, self.context.file_open_policy.retry)?;
            self.record_external_file_open()?;
            Some(
                self.context
                    .open_child_file_at_path(file, path, Path::new("."))?,
            )
        } else {
            let Some(base_dir) = self.context.base_dir.as_deref() else {
                return Ok(None);
            };
            let rel = crate::normalize_resolver_path(source_file, "virtual dataset source")?;
            let Some(file) = open_external_file_within_base(
                base_dir,
                &rel,
                "virtual dataset source",
                source_file,
            )?
            else {
                return Ok(None);
            };
            self.record_external_file_open()?;
            let target_path = base_dir.join(&rel);
            Some(
                self.context
                    .open_child_file_at_path(file, &target_path, base_dir)?,
            )
        };
        if let Some(ref file) = opened {
            self.context
                .external_link_cache
                .lock()
                .insert(cache_key, file.clone());
        }
        Ok(opened)
    }
}

fn axis_range_intersects_selection(
    range_start: u64,
    range_end: u64,
    dim: &ResolvedSelectionDim,
) -> bool {
    if dim.count == 0 || range_start >= range_end {
        return false;
    }
    let ov_start = range_start.max(dim.start);
    let ov_end = range_end.min(dim.end);
    if ov_start >= ov_end {
        return false;
    }
    let skip = if dim.start >= ov_start {
        0
    } else {
        (ov_start - dim.start).div_ceil(dim.step)
    };
    if skip >= dim.count as u64 {
        return false;
    }
    let Some(hit) = skip
        .checked_mul(dim.step)
        .and_then(|off| dim.start.checked_add(off))
    else {
        return false;
    };
    hit < ov_end
}

fn selection_bbox_intersects_virtual(
    v_start: &[u64],
    v_stride: &[u64],
    v_count: &[u64],
    v_block: &[u64],
    vshape: &[u64],
    resolved: &ResolvedSelection,
) -> bool {
    if v_start.len() != vshape.len() || resolved.dims.len() != vshape.len() {
        return true;
    }
    for d in 0..vshape.len() {
        if v_count[d] == 0 || v_block[d] == 0 {
            return false;
        }
        let span_end = v_count[d]
            .saturating_sub(1)
            .saturating_mul(v_stride[d])
            .saturating_add(v_block[d]);
        let Some(map_end) = v_start[d].checked_add(span_end) else {
            return true;
        };
        if !axis_range_intersects_selection(v_start[d], map_end.min(vshape[d]), &resolved.dims[d]) {
            return false;
        }
    }
    true
}

fn intersect_single_block_mapping(
    v_start: &[u64],
    s_start: &[u64],
    block: &[u64],
    resolved: &ResolvedSelection,
) -> Option<(Vec<u64>, Vec<u64>, Vec<SliceInfoElem>)> {
    let rank = v_start.len();
    let mut dst_start = Vec::with_capacity(rank);
    let mut hit_counts = Vec::with_capacity(rank);
    let mut src_sels = Vec::with_capacity(rank);
    for d in 0..rank {
        let dim = &resolved.dims[d];
        if dim.count == 0 || block[d] == 0 {
            return None;
        }
        let map_start = v_start[d];
        let map_end = map_start.checked_add(block[d])?;
        let ov_start = map_start.max(dim.start);
        let ov_end = map_end.min(dim.end);
        if ov_start >= ov_end {
            return None;
        }
        let first_sel_idx = if dim.start >= ov_start {
            0
        } else {
            (ov_start - dim.start).div_ceil(dim.step)
        };
        if first_sel_idx >= dim.count as u64 {
            return None;
        }
        let first_v = dim
            .start
            .checked_add(first_sel_idx.checked_mul(dim.step)?)?;
        if first_v >= ov_end {
            return None;
        }
        let last_sel_idx = ((ov_end - 1 - dim.start) / dim.step).min((dim.count - 1) as u64);
        let count = last_sel_idx - first_sel_idx + 1;
        let last_v = dim.start + last_sel_idx * dim.step;
        let src_first = s_start[d].checked_add(first_v - map_start)?;
        let src_last = s_start[d].checked_add(last_v - map_start)?;
        dst_start.push(first_sel_idx);
        hit_counts.push(count);
        src_sels.push(SliceInfoElem::Slice {
            start: src_first,
            end: src_last.checked_add(1)?,
            step: dim.step,
        });
    }
    Some((dst_start, hit_counts, src_sels))
}

fn map_virtual_coord_to_dst(vc: &[u64], resolved: &ResolvedSelection) -> Option<Vec<u64>> {
    let mut dst_coord = Vec::with_capacity(vc.len());
    for (d, &v) in vc.iter().enumerate() {
        let dim = &resolved.dims[d];
        if v < dim.start || v >= dim.end {
            return None;
        }
        let off = v - dim.start;
        if off % dim.step != 0 {
            return None;
        }
        let idx = off / dim.step;
        if idx >= dim.count as u64 {
            return None;
        }
        dst_coord.push(idx);
    }
    Some(dst_coord)
}

fn fill_raw_buffer(dst: &mut [u8], fill_value: Option<&[u8]>, elem_size: usize) -> Result<()> {
    let Some(fv) = fill_value else {
        dst.fill(0);
        return Ok(());
    };
    if elem_size == 0 || dst.is_empty() {
        return Ok(());
    }
    if fv.len() != elem_size {
        return Err(Error::InvalidData(format!(
            "VDS fill value length ({}) does not match element size ({elem_size})",
            fv.len()
        )));
    }
    for chunk in dst.chunks_exact_mut(elem_size) {
        chunk.copy_from_slice(fv);
    }
    Ok(())
}

type ExpandedSelection = (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>);

fn expand_selection(sel: &VirtualSelection, shape: &[u64]) -> Result<ExpandedSelection> {
    match sel {
        VirtualSelection::All => Ok((
            vec![0; shape.len()],
            vec![1; shape.len()],
            vec![1; shape.len()],
            shape.to_vec(),
        )),
        VirtualSelection::Hyperslab {
            start,
            stride,
            count,
            block,
        } => {
            if start.len() != shape.len()
                || stride.len() != shape.len()
                || count.len() != shape.len()
                || block.len() != shape.len()
            {
                return Err(Error::InvalidData(
                    "VDS selection rank does not match dataspace rank".into(),
                ));
            }
            if count.contains(&UNLIMITED) {
                return Err(Error::InvalidData(
                    "unexpanded UNLIMITED VDS selection encountered".into(),
                ));
            }
            Ok((start.clone(), stride.clone(), count.clone(), block.clone()))
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "copies a single contiguous N-D hyperslab block across row-major strides"
)]
fn copy_strided_block(
    src: &[u8],
    src_start: &[u64],
    src_strides: &[usize],
    dst: &mut [u8],
    dst_start: &[u64],
    dst_strides: &[usize],
    copy_shape: &[u64],
    elem_size: usize,
) -> Result<()> {
    let rank = copy_shape.len();
    if rank == 0 {
        let s0 = linear_index(src_start, src_strides)?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS source offset overflow".into()))?;
        let s0_end = s0
            .checked_add(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS source end overflow".into()))?;
        let d0 = linear_index(dst_start, dst_strides)?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS target offset overflow".into()))?;
        let d0_end = d0
            .checked_add(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS target end overflow".into()))?;
        let sb = src
            .get(s0..s0_end)
            .ok_or_else(|| Error::InvalidData("VDS source byte range out of bounds".into()))?;
        let db = dst
            .get_mut(d0..d0_end)
            .ok_or_else(|| Error::InvalidData("VDS target byte range out of bounds".into()))?;
        db.copy_from_slice(sb);
        return Ok(());
    }
    let row_elems = usize::try_from(copy_shape[rank - 1])
        .map_err(|_| Error::InvalidData("VDS row width overflows usize".into()))?;
    let row_bytes = row_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidData("VDS row bytes overflow".into()))?;
    if rank == 1 {
        let s0 = linear_index(src_start, src_strides)?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS source offset overflow".into()))?;
        let s0_end = s0
            .checked_add(row_bytes)
            .ok_or_else(|| Error::InvalidData("VDS source end overflow".into()))?;
        let d0 = linear_index(dst_start, dst_strides)?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS target offset overflow".into()))?;
        let d0_end = d0
            .checked_add(row_bytes)
            .ok_or_else(|| Error::InvalidData("VDS target end overflow".into()))?;
        if let (Some(sb), Some(db)) = (src.get(s0..s0_end), dst.get_mut(d0..d0_end)) {
            db.copy_from_slice(sb);
        }
        return Ok(());
    }
    let outer_dims = &copy_shape[..rank - 1];
    let outer_rows = outer_dims.iter().try_fold(1usize, |acc, &d| {
        let du = usize::try_from(d)
            .map_err(|_| Error::InvalidData("VDS outer dim overflows usize".into()))?;
        acc.checked_mul(du)
            .ok_or_else(|| Error::InvalidData("VDS outer row count overflows usize".into()))
    })?;
    let mut coord = vec![0u64; rank - 1];
    let mut s_pos = src_start.to_vec();
    let mut d_pos = dst_start.to_vec();
    for _ in 0..outer_rows {
        for axis in 0..rank - 1 {
            s_pos[axis] = src_start[axis] + coord[axis];
            d_pos[axis] = dst_start[axis] + coord[axis];
        }
        let s_off = linear_index(&s_pos, src_strides)?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS source offset overflow".into()))?;
        let s_end = s_off
            .checked_add(row_bytes)
            .ok_or_else(|| Error::InvalidData("VDS source end overflow".into()))?;
        let d_off = linear_index(&d_pos, dst_strides)?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS target offset overflow".into()))?;
        let d_end = d_off
            .checked_add(row_bytes)
            .ok_or_else(|| Error::InvalidData("VDS target end overflow".into()))?;
        if let (Some(sb), Some(db)) = (src.get(s_off..s_end), dst.get_mut(d_off..d_end)) {
            db.copy_from_slice(sb);
        }
        for axis in (0..rank - 1).rev() {
            coord[axis] += 1;
            if coord[axis] < outer_dims[axis] {
                break;
            }
            coord[axis] = 0;
        }
    }
    Ok(())
}

fn collect_hyperslab_coords(
    start: &[u64],
    stride: &[u64],
    count: &[u64],
    block: &[u64],
    shape: &[u64],
    max_elems: usize,
) -> Result<Vec<Vec<u64>>> {
    let rank = shape.len();
    let mut per_axis = Vec::with_capacity(rank);
    for d in 0..rank {
        let axis_elems = count[d]
            .checked_mul(block[d])
            .ok_or_else(|| Error::InvalidData("VDS hyperslab axis count overflow".into()))?;
        let axis_cap = usize::try_from(axis_elems)
            .map_err(|_| Error::ResourceLimit("VDS hyperslab axis exceeds usize".into()))?;
        if axis_cap > max_elems {
            return Err(Error::ResourceLimit(format!(
                "VDS hyperslab axis ({axis_cap} elems) exceeds limit ({max_elems})"
            )));
        }
        let mut axis_coords = Vec::new();
        axis_coords
            .try_reserve_exact(axis_cap)
            .map_err(|_| Error::ResourceLimit("failed to allocate VDS axis coordinates".into()))?;
        for c in 0..count[d] {
            let step = c
                .checked_mul(stride[d])
                .ok_or_else(|| Error::InvalidData("VDS hyperslab stride overflow".into()))?;
            let base = start[d]
                .checked_add(step)
                .ok_or_else(|| Error::InvalidData("VDS hyperslab start overflow".into()))?;
            for b in 0..block[d] {
                let idx = base
                    .checked_add(b)
                    .ok_or_else(|| Error::InvalidData("VDS hyperslab index overflow".into()))?;
                if idx >= shape[d] {
                    return Err(Error::InvalidData(format!(
                        "VDS hyperslab index {idx} out of bounds for axis {d} length {}",
                        shape[d]
                    )));
                }
                axis_coords.push(idx);
            }
        }
        per_axis.push(axis_coords);
    }
    let total = per_axis.iter().try_fold(1usize, |acc, v| {
        acc.checked_mul(v.len())
            .ok_or_else(|| Error::InvalidData("VDS coordinate expansion overflow".into()))
    })?;
    if total > max_elems {
        return Err(Error::ResourceLimit(format!(
            "VDS coordinate expansion ({total} elems) exceeds limit ({max_elems})"
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| Error::ResourceLimit("failed to allocate VDS coordinates".into()))?;
    if total == 0 {
        return Ok(out);
    }
    let mut idx = vec![0usize; rank];
    loop {
        out.push((0..rank).map(|d| per_axis[d][idx[d]]).collect());
        let mut carry = true;
        for d in (0..rank).rev() {
            if carry {
                idx[d] += 1;
                if idx[d] < per_axis[d].len() {
                    carry = false;
                } else {
                    idx[d] = 0;
                }
            }
        }
        if carry {
            break;
        }
    }
    Ok(out)
}

fn linear_index(coords: &[u64], strides: &[usize]) -> Result<usize> {
    let mut acc = 0usize;
    for (&c, &st) in coords.iter().zip(strides) {
        let cu = usize::try_from(c)
            .map_err(|_| Error::InvalidData("VDS coord overflows usize".into()))?;
        let term = cu
            .checked_mul(st)
            .ok_or_else(|| Error::InvalidData("VDS linear offset overflow".into()))?;
        acc = acc
            .checked_add(term)
            .ok_or_else(|| Error::InvalidData("VDS linear index overflow".into()))?;
    }
    Ok(acc)
}

fn validate_single_block_bounds(
    start: &[u64],
    block: &[u64],
    shape: &[u64],
    side: &str,
) -> Result<()> {
    for d in 0..shape.len() {
        if block[d] == 0 {
            continue;
        }
        let end = start[d].checked_add(block[d]).ok_or_else(|| {
            Error::InvalidData(format!("VDS {side} hyperslab overflow on axis {d}"))
        })?;
        if end > shape[d] {
            return Err(Error::InvalidData(format!(
                "VDS hyperslab index {} out of bounds for axis {d} length {}",
                end.saturating_sub(1),
                shape[d]
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_and_slow_hyperslab_paths_both_reject_out_of_bounds() {
        let fast = validate_single_block_bounds(&[2], &[4], &[5], "source");
        let slow = collect_hyperslab_coords(&[2], &[1], &[1], &[4], &[5], 16);
        assert!(matches!(fast, Err(Error::InvalidData(_))));
        assert!(matches!(slow, Err(Error::InvalidData(_))));

        assert!(validate_single_block_bounds(&[1], &[4], &[5], "source").is_ok());
        assert_eq!(
            collect_hyperslab_coords(&[1], &[1], &[1], &[4], &[5], 16)
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn open_vds_source_enforces_external_file_open_limit() {
        let dir = tempfile::tempdir().unwrap();
        let src_a = dir.path().join("src_a.h5");
        let src_b = dir.path().join("src_b.h5");
        std::fs::write(&src_a, b"not-hdf5").unwrap();
        std::fs::write(&src_b, b"not-hdf5").unwrap();

        let make_ds = |limits: hdf5_core::SecurityLimits| {
            let mut ctx = crate::FileContext::new_for_test(
                Arc::new(crate::storage::BytesStorage::new(Vec::new())),
                8,
            );
            let ctx_mut = Arc::get_mut(&mut ctx).unwrap();
            ctx_mut.base_dir = Some(dir.path().to_path_buf());
            ctx_mut.security_limits = limits;
            Dataset::new_for_test(
                ctx,
                "v",
                crate::messages::datatype::Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: crate::error::ByteOrder::LittleEndian,
                },
                vec![4],
                crate::messages::layout::DataLayout::Compact { data: Vec::new() },
            )
        };

        let ds = make_ds(hdf5_core::SecurityLimits::untrusted().with_max_external_file_opens(1));
        // Missing/sparse VDS sources must not consume external_file_opens quota.
        assert!(ds.open_vds_source("missing_a.h5").unwrap().is_none());
        assert!(ds.open_vds_source("missing_b.h5").unwrap().is_none());
        // First real file consumes slot 1 (then fails superblock parsing on dummy bytes).
        assert!(!matches!(
            ds.open_vds_source("src_a.h5"),
            Err(Error::ResourceLimit(_))
        ));
        // Second real file exceeds limit 1.
        assert!(matches!(
            ds.open_vds_source("src_b.h5"),
            Err(Error::ResourceLimit(_))
        ));

        // Default limits permit more than 256 legitimate VDS source opens.
        let default_ds = make_ds(hdf5_core::SecurityLimits::default());
        for _ in 0..300 {
            assert!(!matches!(
                default_ds.open_vds_source("src_a.h5"),
                Err(Error::ResourceLimit(_))
            ));
        }
    }

    #[test]
    fn vds_caches_valid_sources_skips_non_intersecting_and_enforces_alloc_limit() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("src_data.h5");
        std::fs::write(
            &src_path,
            include_bytes!("../../../testdata/hdf5/simple_contiguous.h5"),
        )
        .unwrap();

        let make_vds = |limits: hdf5_core::SecurityLimits| {
            let mut ctx = crate::FileContext::new_for_test(
                Arc::new(crate::storage::BytesStorage::new(Vec::new())),
                8,
            );
            let ctx_mut = Arc::get_mut(&mut ctx).unwrap();
            ctx_mut.base_dir = Some(dir.path().to_path_buf());
            ctx_mut.security_limits = limits;
            Dataset::new_for_test(
                ctx,
                "v",
                crate::messages::datatype::Datatype::FloatingPoint {
                    size: 8,
                    byte_order: crate::error::ByteOrder::LittleEndian,
                },
                vec![8, 5],
                crate::messages::layout::DataLayout::Compact { data: Vec::new() },
            )
        };

        // simple_contiguous.h5 holds `/data` with shape [4, 5] of f64.
        // Two mappings pointing to `src_data.h5` with `max_external_file_opens=1`:
        // caching the valid handle allows repeated mappings without exhausting external opens.
        let mappings = vec![
            VirtualMapping {
                source_file: "src_data.h5".to_string(),
                source_dataset: "/data".to_string(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::Hyperslab {
                    start: vec![0, 0],
                    stride: vec![1, 1],
                    count: vec![1, 1],
                    block: vec![4, 5],
                },
            },
            VirtualMapping {
                source_file: "src_data.h5".to_string(),
                source_dataset: "/data".to_string(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::Hyperslab {
                    start: vec![4, 0],
                    stride: vec![1, 1],
                    count: vec![1, 1],
                    block: vec![4, 5],
                },
            },
        ];

        let ds_ok =
            make_vds(hdf5_core::SecurityLimits::untrusted().with_max_external_file_opens(1));
        assert!(ds_ok.open_vds_source("src_data.h5").unwrap().is_some());
        assert!(ds_ok.open_vds_source("src_data.h5").unwrap().is_some());

        // Bbox intersection skips mapping 0 when slicing rows [4..8, 0..5] and reads [4, 5] f64s.
        let resolved_hi = ResolvedSelection {
            dims: vec![
                ResolvedSelectionDim {
                    start: 4,
                    end: 8,
                    step: 1,
                    count: 4,
                },
                ResolvedSelectionDim {
                    start: 0,
                    end: 5,
                    step: 1,
                    count: 5,
                },
            ],
            result_shape: vec![4, 5],
            result_elements: 20,
        };
        assert!(!selection_bbox_intersects_virtual(
            &[0, 0],
            &[1, 1],
            &[1, 1],
            &[4, 5],
            &[8, 5],
            &resolved_hi
        ));
        assert!(selection_bbox_intersects_virtual(
            &[4, 0],
            &[1, 1],
            &[1, 1],
            &[4, 5],
            &[8, 5],
            &resolved_hi
        ));

        let mut dst = vec![0u8; 20 * 8];
        for m in &mappings {
            ds_ok
                .apply_virtual_mapping(
                    &m.source_file,
                    &m.source_dataset,
                    &m.source_selection,
                    &m.virtual_selection,
                    &[8, 5],
                    &resolved_hi,
                    &[5, 1],
                    8,
                    &mut dst,
                )
                .unwrap();
        }
        let vals: Vec<f64> = dst
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let src_h5 = Hdf5File::open(&src_path).unwrap();
        let expected: Vec<f64> = src_h5
            .dataset("/data")
            .unwrap()
            .read_array::<f64>()
            .unwrap()
            .into_raw_vec_and_offset()
            .0;
        assert_eq!(vals, expected);

        // Tight max_total_alloc_bytes rejects VDS buffer allocation via reserve_alloc.
        let ds_tight =
            make_vds(hdf5_core::SecurityLimits::untrusted().with_max_total_alloc_bytes(16));
        let err = ds_tight
            .read_virtual_slice_raw_bytes(0, 1, &resolved_hi)
            .unwrap_err();
        assert!(err.is_resource_limit(), "expected ResourceLimit, got {err}");
    }

    fn build_gcol_with_vds_mappings(mappings: &[VirtualMapping]) -> Vec<u8> {
        let payload = hdf5_core::encode_virtual_mappings(mappings).unwrap();
        let mut gcol = Vec::new();
        gcol.extend_from_slice(b"GCOL");
        gcol.push(1); // version
        gcol.extend_from_slice(&[0u8; 3]); // reserved
        gcol.extend_from_slice(&0u64.to_le_bytes()); // collection_size placeholder
        gcol.extend_from_slice(&1u16.to_le_bytes()); // object index 1
        gcol.extend_from_slice(&1u16.to_le_bytes()); // reference count
        gcol.extend_from_slice(&[0u8; 4]); // reserved
        gcol.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        gcol.extend_from_slice(&payload);
        let pad = (8 - (payload.len() % 8)) % 8;
        gcol.resize(gcol.len() + pad, 0);
        // Free-space sentinel object (index 0).
        gcol.resize(gcol.len() + 16, 0);
        let total_len = gcol.len() as u64;
        gcol[8..16].copy_from_slice(&total_len.to_le_bytes());
        gcol
    }

    fn is_invalid_data_error(err: &Error) -> bool {
        match err {
            Error::InvalidData(_) => true,
            Error::Context { source, .. } => is_invalid_data_error(source),
            _ => false,
        }
    }

    #[test]
    fn scalar_vds_reads_end_to_end() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("scalar_src.h5");
        std::fs::write(
            &src_path,
            include_bytes!("../../../testdata/hdf5/scalar_dataset.h5"),
        )
        .unwrap();

        let mappings = vec![VirtualMapping {
            source_file: "scalar_src.h5".to_string(),
            source_dataset: "/value".to_string(),
            source_selection: VirtualSelection::All,
            virtual_selection: VirtualSelection::All,
        }];
        let gcol = build_gcol_with_vds_mappings(&mappings);
        let mut ctx =
            crate::FileContext::new_for_test(Arc::new(crate::storage::BytesStorage::new(gcol)), 8);
        Arc::get_mut(&mut ctx).unwrap().base_dir = Some(dir.path().to_path_buf());
        let vds_ds = Dataset::new_for_test(
            ctx,
            "scalar_v",
            crate::messages::datatype::Datatype::FloatingPoint {
                size: 8,
                byte_order: crate::error::ByteOrder::LittleEndian,
            },
            vec![],
            crate::messages::layout::DataLayout::Virtual {
                heap_address: 0,
                heap_index: 1,
            },
        );

        let src_h5 = Hdf5File::open(&src_path).unwrap();
        let src_arr = src_h5
            .dataset("/value")
            .unwrap()
            .read_array::<f64>()
            .unwrap();
        let raw = vds_ds.read_raw_bytes().unwrap();
        assert_eq!(raw, src_arr[[]].to_le_bytes());

        let arr = vds_ds.read_array::<f64>().unwrap();
        assert!(arr.shape().is_empty());
        assert_eq!(arr[[]].to_bits(), src_arr[[]].to_bits());

        // Bounds checks in rank-0 copy_strided_block reject truncated buffers.
        let mut small_dst = [0u8; 4];
        let err_dst =
            copy_strided_block(&[0u8; 8], &[], &[], &mut small_dst, &[], &[], &[], 8).unwrap_err();
        assert!(is_invalid_data_error(&err_dst));
        let mut full_dst = [0u8; 8];
        let err_src =
            copy_strided_block(&[0u8; 4], &[], &[], &mut full_dst, &[], &[], &[], 8).unwrap_err();
        assert!(is_invalid_data_error(&err_src));
    }

    #[test]
    fn unlimited_vds_mapping_with_mismatched_rank_returns_invalid_data() {
        let dir = tempfile::tempdir().unwrap();
        let make_vds = |vshape: Vec<u64>, mappings: Vec<VirtualMapping>| {
            let gcol = build_gcol_with_vds_mappings(&mappings);
            let mut ctx = crate::FileContext::new_for_test(
                Arc::new(crate::storage::BytesStorage::new(gcol)),
                8,
            );
            Arc::get_mut(&mut ctx).unwrap().base_dir = Some(dir.path().to_path_buf());
            Dataset::new_for_test(
                ctx,
                "bad_unlim_vds",
                crate::messages::datatype::Datatype::FloatingPoint {
                    size: 8,
                    byte_order: crate::error::ByteOrder::LittleEndian,
                },
                vshape,
                crate::messages::layout::DataLayout::Virtual {
                    heap_address: 0,
                    heap_index: 1,
                },
            )
        };

        // 1-D virtual dataset with 2-D UNLIMITED mapping (unlim_axis = 1 >= vshape.len()).
        let ds_1d_with_2d = make_vds(
            vec![10],
            vec![VirtualMapping {
                source_file: "part_%b.h5".to_string(),
                source_dataset: "/data".to_string(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::Hyperslab {
                    start: vec![0, 0],
                    stride: vec![1, 1],
                    count: vec![1, UNLIMITED],
                    block: vec![1, 2],
                },
            }],
        );
        let err = ds_1d_with_2d.read_raw_bytes().unwrap_err();
        assert!(
            is_invalid_data_error(&err),
            "expected InvalidData, got {err}"
        );

        // 2-D virtual dataset with 1-D UNLIMITED mapping (start.len() < vshape.len()).
        let ds_2d_with_1d = make_vds(
            vec![10, 4],
            vec![VirtualMapping {
                source_file: "part_%b.h5".to_string(),
                source_dataset: "/data".to_string(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::Hyperslab {
                    start: vec![0],
                    stride: vec![1],
                    count: vec![UNLIMITED],
                    block: vec![2],
                },
            }],
        );
        let err = ds_2d_with_1d.read_raw_bytes().unwrap_err();
        assert!(
            is_invalid_data_error(&err),
            "expected InvalidData, got {err}"
        );

        // Scalar rank-0 virtual dataset with 1-D UNLIMITED mapping.
        let ds_scalar_with_1d = make_vds(
            vec![],
            vec![VirtualMapping {
                source_file: "part_%b.h5".to_string(),
                source_dataset: "/data".to_string(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::Hyperslab {
                    start: vec![0],
                    stride: vec![1],
                    count: vec![UNLIMITED],
                    block: vec![1],
                },
            }],
        );
        let err = ds_scalar_with_1d.read_raw_bytes().unwrap_err();
        assert!(
            is_invalid_data_error(&err),
            "expected InvalidData, got {err}"
        );
    }
}
