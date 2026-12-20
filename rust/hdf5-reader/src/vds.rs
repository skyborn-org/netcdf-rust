//! Read-side HDF5 Virtual Dataset (VDS) resolution and hyperslab gathering.
//!
//! Reads layout v4 class 3 (`Virtual`) datasets across regular hyperslab
//! concatenation, `H5S_SEL_ALL`, and `%b` unlimited block templates. Missing
//! source files or datasets yield the virtual dataset's declared fill value.

use std::path::Path;

use hdf5_core::{
    decode_virtual_mappings, expand_vds_block_template, has_printf_block_token, VirtualMapping,
    VirtualSelection, UNLIMITED,
};

use crate::dataset::{Dataset, SliceInfo, SliceInfoElem};
use crate::datatype_api::H5Type;
use crate::error::{Error, Result};
use crate::{open_external_file_within_base, FileStorage, Hdf5File, OpenOptions};
use ndarray::{ArrayD, IxDyn};
use std::sync::Arc;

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
        let mut raw = vec![0u8; total_bytes];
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
        let elem_size = self.raw_element_size()?;
        let fv_msg = self.fill_value();
        let fill = fv_msg.and_then(|fv| fv.value.as_deref());
        fill_raw_buffer(dst, fill, elem_size);

        let vshape = &self.dataspace.dims;
        if vshape.contains(&0) || dst.is_empty() {
            return Ok(());
        }
        let mappings = self.load_virtual_mappings(heap_address, heap_index)?;
        let v_strides = row_major_strides_usize(vshape)?;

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
                    loop {
                        let v_start = start[unlim_axis]
                            .saturating_add(block_idx.saturating_mul(stride[unlim_axis]));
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
                        block_idx = block_idx.saturating_add(1);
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
        let Ok(src_ds) = src_h5.dataset(&ds_path) else {
            return Ok(());
        };
        if src_ds.raw_element_size()? != elem_size {
            return Err(Error::InvalidData(format!(
                "VDS source '{source_file}:{ds_path}' element size does not match virtual dataset"
            )));
        }
        let sshape = src_ds.shape();
        let src_bytes = src_ds.read_raw_bytes()?;
        let s_strides = row_major_strides_usize(sshape)?;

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
            let mut copy_shape = Vec::with_capacity(rank);
            for d in 0..rank {
                let v_rem = vshape[d].saturating_sub(v_start[d]);
                let s_rem = sshape[d].saturating_sub(s_start[d]);
                copy_shape.push(v_block[d].min(v_rem).min(s_rem));
            }
            if !copy_shape.contains(&0) {
                copy_strided_block(
                    &src_bytes,
                    &s_start,
                    &s_strides,
                    dst,
                    &v_start,
                    v_strides,
                    &copy_shape,
                    elem_size,
                )?;
            }
            return Ok(());
        }

        // General regular-hyperslab element-wise copy fallback.
        let v_coords = collect_hyperslab_coords(&v_start, &v_stride, &v_count, &v_block, vshape)?;
        let s_coords = collect_hyperslab_coords(&s_start, &s_stride, &s_count, &s_block, sshape)?;
        let n = v_coords.len().min(s_coords.len());
        for i in 0..n {
            let s_idx = linear_index(&s_coords[i], &s_strides)?;
            let v_idx = linear_index(&v_coords[i], v_strides)?;
            let sb = s_idx
                .checked_mul(elem_size)
                .ok_or_else(|| Error::InvalidData("VDS source offset overflow".into()))?;
            let vb = v_idx
                .checked_mul(elem_size)
                .ok_or_else(|| Error::InvalidData("VDS target offset overflow".into()))?;
            if let (Some(src), Some(target)) = (
                src_bytes.get(sb..sb + elem_size),
                dst.get_mut(vb..vb + elem_size),
            ) {
                target.copy_from_slice(src);
            }
        }
        Ok(())
    }

    fn open_vds_source(&self, source_file: &str) -> Result<Option<Hdf5File>> {
        if let Some(resolver) = self.context.external_link_resolver.as_ref() {
            return resolver.resolve_external_link(source_file);
        }
        let path = Path::new(source_file);
        if path.is_absolute() {
            if !self.context.allow_vds_absolute_paths {
                return Ok(None);
            }
            if !path.exists() {
                return Ok(None);
            }
            let opts = OpenOptions::default().with_allow_vds_absolute_paths(true);
            return Hdf5File::open_with_options(path, opts).map(Some);
        }
        let Some(base_dir) = self.context.base_dir.as_deref() else {
            return Ok(None);
        };
        let rel = match crate::normalize_resolver_path(source_file, "virtual dataset source") {
            Ok(p) => p,
            Err(_) => return Ok(None),
        };
        let Some(file) =
            open_external_file_within_base(base_dir, &rel, "virtual dataset source", source_file)?
        else {
            return Ok(None);
        };
        let storage = Arc::new(FileStorage::from_file(file)?);
        let target_parent = base_dir
            .join(&rel)
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| base_dir.to_path_buf());
        let opts = OpenOptions::default()
            .with_allow_vds_absolute_paths(self.context.allow_vds_absolute_paths);
        let mut h5 = Hdf5File::from_storage_with_options(storage, opts)?;
        h5.set_base_dir(target_parent);
        Ok(Some(h5))
    }
}

fn fill_raw_buffer(dst: &mut [u8], fill_value: Option<&[u8]>, elem_size: usize) {
    let Some(fv) = fill_value else {
        dst.fill(0);
        return;
    };
    if fv.len() != elem_size || elem_size == 0 {
        dst.fill(0);
        return;
    }
    for chunk in dst.chunks_exact_mut(elem_size) {
        chunk.copy_from_slice(fv);
    }
}

fn row_major_strides_usize(shape: &[u64]) -> Result<Vec<usize>> {
    let mut strides = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        let next_dim = usize::try_from(shape[d + 1])
            .map_err(|_| Error::InvalidData("VDS stride dim overflows usize".into()))?;
        strides[d] = strides[d + 1]
            .checked_mul(next_dim)
            .ok_or_else(|| Error::InvalidData("VDS stride overflow".into()))?;
    }
    Ok(strides)
}

fn expand_selection(
    sel: &VirtualSelection,
    shape: &[u64],
) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>)> {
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
        let s0 = linear_index(src_start, src_strides)? * elem_size;
        let d0 = linear_index(dst_start, dst_strides)? * elem_size;
        if let (Some(sb), Some(db)) = (src.get(s0..s0 + row_bytes), dst.get_mut(d0..d0 + row_bytes))
        {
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
        let s_off = linear_index(&s_pos, src_strides)? * elem_size;
        let d_off = linear_index(&d_pos, dst_strides)? * elem_size;
        if let (Some(sb), Some(db)) = (
            src.get(s_off..s_off + row_bytes),
            dst.get_mut(d_off..d_off + row_bytes),
        ) {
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
) -> Result<Vec<Vec<u64>>> {
    let rank = shape.len();
    let mut per_axis = Vec::with_capacity(rank);
    for d in 0..rank {
        let mut axis_coords = Vec::new();
        for c in 0..count[d] {
            let base = start[d].saturating_add(c.saturating_mul(stride[d]));
            for b in 0..block[d] {
                let idx = base.saturating_add(b);
                if idx < shape[d] {
                    axis_coords.push(idx);
                }
            }
        }
        per_axis.push(axis_coords);
    }
    let total = per_axis.iter().try_fold(1usize, |acc, v| {
        acc.checked_mul(v.len())
            .ok_or_else(|| Error::InvalidData("VDS coordinate expansion overflow".into()))
    })?;
    let mut out = Vec::with_capacity(total);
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
