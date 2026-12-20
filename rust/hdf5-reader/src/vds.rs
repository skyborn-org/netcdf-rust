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

use crate::dataset::{row_major_strides, Dataset, SliceInfo, SliceInfoElem};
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
        let total_bytes = total_elems
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidData("VDS byte size overflows usize".into()))?;
        if total_bytes > self.context.max_read_bytes {
            return Err(Error::ResourceLimit(format!(
                "VDS read size ({total_bytes} bytes) exceeds max_read_bytes ({})",
                self.context.max_read_bytes
            )));
        }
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

    /// Read a slice of a virtual dataset by reading the full logical slice window.
    pub(crate) fn read_virtual_slice<T: H5Type>(
        &self,
        heap_address: u64,
        heap_index: u32,
        selection: &SliceInfo,
    ) -> Result<ArrayD<T>> {
        let full = self.read_virtual_array::<T>(heap_address, heap_index)?;
        let rank = full.ndim();
        let mut idx_ranges = Vec::with_capacity(rank);
        for (d, elem) in selection.selections.iter().enumerate() {
            let dim_len = full.shape()[d];
            match *elem {
                SliceInfoElem::Index(i) => {
                    let pos = usize::try_from(i).map_err(|_| {
                        Error::InvalidData("VDS slice index overflows usize".into())
                    })?;
                    if pos >= dim_len {
                        return Err(Error::InvalidData(format!(
                            "VDS slice index {pos} out of bounds for dim length {dim_len}"
                        )));
                    }
                    idx_ranges.push(vec![pos]);
                }
                SliceInfoElem::Slice { start, end, step } => {
                    if step == 0 {
                        return Err(Error::InvalidData("VDS slice step must be non-zero".into()));
                    }
                    let st = usize::try_from(start).unwrap_or(dim_len).min(dim_len);
                    let en = usize::try_from(end).unwrap_or(dim_len).min(dim_len);
                    let sp = usize::try_from(step).unwrap_or(usize::MAX).max(1);
                    let mut v = Vec::new();
                    let mut cur = st;
                    while cur < en {
                        v.push(cur);
                        cur = cur.saturating_add(sp);
                    }
                    idx_ranges.push(v);
                }
            }
        }
        let out_shape: Vec<usize> = selection
            .selections
            .iter()
            .zip(&idx_ranges)
            .filter_map(|(sel, r)| matches!(sel, SliceInfoElem::Slice { .. }).then_some(r.len()))
            .collect();
        let out_elems = out_shape.iter().copied().product::<usize>();
        let mut out = Vec::with_capacity(out_elems);
        let mut coords = vec![0usize; rank];
        let mut pos = vec![0usize; rank];
        if out_elems > 0 {
            loop {
                for d in 0..rank {
                    pos[d] = idx_ranges[d][coords[d]];
                }
                out.push(full[IxDyn(&pos)].clone());
                let mut carry = true;
                for d in (0..rank).rev() {
                    if carry {
                        coords[d] += 1;
                        if coords[d] < idx_ranges[d].len() {
                            carry = false;
                        } else {
                            coords[d] = 0;
                        }
                    }
                }
                if carry {
                    break;
                }
            }
        }
        ArrayD::from_shape_vec(IxDyn(&out_shape), out)
            .map_err(|e| Error::InvalidData(format!("VDS slice reshape failed: {e}")))
    }

    /// Gather raw logical bytes for an entire virtual dataset into `dst`.
    /// Missing source files or datasets preserve the virtual fill value.
    pub(crate) fn read_virtual_bytes_into(
        &self,
        heap_address: u64,
        heap_index: u32,
        dst: &mut [u8],
    ) -> Result<()> {
        let _guard = VdsDepthGuard::enter()?;
        let elem_size = self.raw_element_size()?;
        let fv_msg = self.fill_value();
        let fill = fv_msg.and_then(|fv| fv.value.as_deref());
        fill_raw_buffer(dst, fill, elem_size)?;

        let vshape = &self.dataspace.dims;
        if vshape.contains(&0) || dst.is_empty() {
            return Ok(());
        }
        let mappings = self.load_virtual_mappings(heap_address, heap_index)?;
        let v_strides = row_major_strides(vshape, "VDS stride")?;

        for mapping in &mappings {
            if let Some(unlim_axis) = mapping.virtual_selection.unlimited_axis() {
                if let VirtualSelection::Hyperslab {
                    start,
                    stride,
                    count,
                    block,
                } = &mapping.virtual_selection
                {
                    let mut block_idx = 0u64;
                    while let Some(offset) = block_idx.checked_mul(stride[unlim_axis]) {
                        let Some(v_start) = start[unlim_axis].checked_add(offset) else {
                            break;
                        };
                        if v_start >= vshape[unlim_axis] {
                            break;
                        }
                        let expanded_file =
                            expand_vds_block_template(&mapping.source_file, block_idx)
                                .map_err(|e| Error::InvalidData(e.to_string()))?;
                        let mut concrete_start = start.clone();
                        concrete_start[unlim_axis] = v_start;
                        let mut concrete_count = count.clone();
                        concrete_count[unlim_axis] = 1;
                        let mut concrete_block = block.clone();
                        concrete_block[unlim_axis] =
                            concrete_block[unlim_axis].min(vshape[unlim_axis] - v_start);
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
                            &v_strides,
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
                &v_strides,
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
        v_strides: &[usize],
        elem_size: usize,
        dst: &mut [u8],
    ) -> Result<()> {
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
        let src_bytes = src_ds.read_raw_bytes()?;
        let s_strides = row_major_strides(sshape, "VDS source stride")?;

        let (v_start, v_stride, v_count, v_block) = expand_selection(virtual_selection, vshape)?;
        let (s_start, s_stride, s_count, s_block) = expand_selection(source_selection, sshape)?;

        let rank = vshape.len();
        if s_start.len() != rank {
            return Err(Error::InvalidData(format!(
                "VDS source '{source_file}:{ds_path}' rank {} does not match virtual rank {rank}",
                s_start.len()
            )));
        }
        // Fast path: single contiguous block copy when both selections are single full-inner blocks.
        if v_count.iter().all(|&c| c == 1) && s_count.iter().all(|&c| c == 1) && v_block == s_block
        {
            validate_single_block_bounds(&v_start, &v_block, vshape, "virtual")?;
            validate_single_block_bounds(&s_start, &s_block, sshape, "source")?;
            if !v_block.contains(&0) {
                copy_strided_block(
                    &src_bytes, &s_start, &s_strides, dst, &v_start, v_strides, &v_block, elem_size,
                )?;
            }
            return Ok(());
        }

        // General regular-hyperslab element-wise copy fallback.
        let max_elems = self.context.max_read_bytes / elem_size.max(1);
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
        for i in 0..v_coords.len() {
            let s_idx = linear_index(&s_coords[i], &s_strides)?;
            let v_idx = linear_index(&v_coords[i], v_strides)?;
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
        let path = Path::new(source_file);
        let is_abs = hdf5_core::vds::is_absolute_or_rooted_vds_path(source_file);
        if is_abs && !self.context.allow_vds_absolute_paths {
            return Ok(None);
        }
        if let Some(resolver) = self.context.external_link_resolver.as_ref() {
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
            return Ok(Some(file));
        }
        if is_abs {
            if !path.is_absolute() || !path.exists() {
                return Ok(None);
            }
            self.context
                .security_state
                .check_external_file_open(&self.context.security_limits)
                .map_err(Error::ResourceLimit)?;
            let file = io_guard::open_file_with_retry(path, self.context.file_open_policy.retry)?;
            self.record_external_file_open()?;
            return self
                .context
                .open_child_file_at_path(file, path, Path::new("."))
                .map(Some);
        }
        if hdf5_core::vds::has_parent_dir_traversal(source_file) {
            return Err(Error::InvalidData(format!(
                "virtual dataset source path must stay within the resolver base directory: {source_file}"
            )));
        }
        let Some(base_dir) = self.context.base_dir.as_deref() else {
            return Ok(None);
        };
        let rel = crate::normalize_resolver_path(source_file, "virtual dataset source")?;
        let Some(file) =
            open_external_file_within_base(base_dir, &rel, "virtual dataset source", source_file)?
        else {
            return Ok(None);
        };
        self.record_external_file_open()?;
        let target_path = base_dir.join(&rel);
        self.context
            .open_child_file_at_path(file, &target_path, base_dir)
            .map(Some)
    }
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
            if start.len() != shape.len() {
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
}
