//! Pure-Rust read-only HDF4-SD (`0x0e031301`) backend.
//!
//! All DDH/DD parsing, Vgroup/Vdata/SDD/NDG schema building, special-element
//! traversal, codec decompression, and chunked hyperslab extraction are strictly
//! non-generic over `&mut [u8]` + `(NcType, NcByteOrder)` over `DynStorage`.
//! Only the thin leaf conversion `convert_bytes_to_typed` is generic over `T`.

pub mod codecs;
pub mod dd;
pub mod schema;
pub mod storage;
pub mod tags;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use hdf5_reader::storage::{BytesStorage, DynStorage, FileStorage};
use hdf5_reader::SecurityLimits;
use io_guard::{FileLockingMode, FilesystemKind, StorageMedium};
use ndarray::{ArrayD, IxDyn};

use crate::classic::data::NcReadType;
use crate::classic::variable::{
    decode_char_bytes_by_shape, decode_char_variable_strings, split_char_bytes_by_shape,
};
use crate::error::{Error, Result};
use crate::manifest::{NcChunkManifest, NcManifestChunk, NcManifestLayout, NcRawChunkBatch};
use crate::types::{
    NcAttrMeta, NcAttrValue, NcAttribute, NcByteOrder, NcDimension, NcGroup, NcSliceInfo,
    NcStorageLayout, NcType, NcVariable, NcVariableStorageInfo, NcVariableStorageMeta,
};
use crate::NcOpenOptions;

use dd::DdIndex;
use schema::{build_hdf4_schema, Hdf4VarMeta};
use storage::{
    load_chunk_table, normalize_to_be_if_needed, promote_bytes_to_f32, promote_bytes_to_f64,
    read_tag_ref_bytes, read_var_raw_bytes, read_var_raw_bytes_slice, Hdf4VarLayout,
};

pub use dd::{scan_hdf4_dd_chain, Hdf4ChainScan, HDF4_MAGIC};

/// An opened HDF4-SD dataset handle.
pub struct Hdf4File {
    storage: DynStorage,
    dd_index: DdIndex,
    root_group: NcGroup,
    vars_by_path: HashMap<String, Arc<Hdf4VarMeta>>,
    limits: SecurityLimits,
    max_read_bytes: usize,
}

impl Hdf4File {
    /// Open an HDF4-SD file from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, NcOpenOptions::default())
    }

    /// Open an HDF4-SD file from disk with custom options.
    pub fn open_with_options(path: impl AsRef<Path>, options: NcOpenOptions) -> Result<Self> {
        let storage: DynStorage = Arc::new(FileStorage::open(path)?);
        Self::from_storage_with_options(storage, options)
    }

    /// Open an HDF4-SD file from in-memory bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_options(bytes, NcOpenOptions::default())
    }

    /// Open an HDF4-SD file from in-memory bytes with custom options.
    pub fn from_bytes_with_options(bytes: &[u8], options: NcOpenOptions) -> Result<Self> {
        let storage: DynStorage = Arc::new(BytesStorage::new(bytes.to_vec()));
        Self::from_storage_with_options(storage, options)
    }

    /// Open an HDF4-SD file from any random-access storage backend.
    pub fn from_storage_with_options(storage: DynStorage, options: NcOpenOptions) -> Result<Self> {
        let limits = options.security_limits;
        let dd_index = DdIndex::parse(storage.as_ref(), &limits)?;
        let built = build_hdf4_schema(storage.as_ref(), &dd_index, &limits)?;
        Ok(Self {
            storage,
            dd_index,
            root_group: built.root_group,
            vars_by_path: built.vars_by_path,
            limits,
            max_read_bytes: options.max_read_bytes,
        })
    }

    pub fn root_group(&self) -> &NcGroup {
        &self.root_group
    }

    pub fn dimensions(&self) -> &[NcDimension] {
        &self.root_group.dimensions
    }

    pub fn variables(&self) -> &[NcVariable] {
        &self.root_group.variables
    }

    pub fn global_attributes(&self) -> &[NcAttribute] {
        &self.root_group.attributes
    }

    pub fn group(&self, path: &str) -> Result<&NcGroup> {
        self.root_group
            .group(path)
            .ok_or_else(|| Error::GroupNotFound(path.to_string()))
    }

    pub fn variable(&self, name: &str) -> Result<&NcVariable> {
        self.root_group
            .variable(name)
            .ok_or_else(|| Error::VariableNotFound(name.to_string()))
    }

    pub fn dimension(&self, name: &str) -> Result<&NcDimension> {
        self.root_group
            .dimension(name)
            .ok_or_else(|| Error::DimensionNotFound(name.to_string()))
    }

    pub fn global_attribute(&self, name: &str) -> Result<&NcAttribute> {
        self.root_group
            .attribute(name)
            .ok_or_else(|| Error::AttributeNotFound(name.to_string()))
    }

    pub fn filesystem_kind(&self) -> FilesystemKind {
        self.storage.filesystem_kind()
    }

    pub fn storage_medium(&self) -> StorageMedium {
        self.storage.storage_medium()
    }

    pub fn is_rotational_device(&self) -> Option<bool> {
        self.storage_medium().is_rotational()
    }

    pub fn storage_kind(&self) -> &'static str {
        self.storage.storage_kind()
    }

    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.storage.file_locking_mode()
    }

    fn var_and_meta(&self, name: &str) -> Result<(&NcVariable, &Hdf4VarMeta)> {
        let trimmed = name.trim_matches('/');
        let var = self.variable(trimmed)?;
        let meta = self
            .vars_by_path
            .get(trimmed)
            .ok_or_else(|| Error::VariableNotFound(name.to_string()))?;
        Ok((var, meta.as_ref()))
    }

    pub(crate) fn attr_meta(&self, var_name: Option<&str>, attr_name: &str) -> Option<NcAttrMeta> {
        let attr = match var_name {
            None | Some("") => self.root_group.attribute(attr_name)?,
            Some(vn) => self.variable(vn).ok()?.attribute(attr_name)?,
        };
        if !matches!(attr.value, NcAttrValue::Chars(_)) {
            return None;
        }
        Some(NcAttrMeta {
            raw_type: Some(NcType::Char),
            is_scalar: Some(true),
            charset: None,
            padding: None,
            raw_bytes: None,
        })
    }

    pub fn variable_storage_info(&self, name: &str) -> Result<NcVariableStorageInfo> {
        let (_var, meta) = self.var_and_meta(name)?;
        let layout = match &meta.layout {
            Hdf4VarLayout::Chunked { .. } => NcStorageLayout::Chunked,
            _ => NcStorageLayout::Contiguous,
        };
        Ok(NcVariableStorageInfo {
            layout,
            chunk_shape: meta.layout.chunk_shape(),
            deflate_level: meta.layout.deflate_level(),
            shuffle: false,
            fletcher32: false,
            endianness: Some(meta.byte_order),
            no_fill: false,
        })
    }

    pub fn variable_storage_meta(&self, name: &str) -> Result<NcVariableStorageMeta> {
        let (_var, meta) = self.var_and_meta(name)?;
        let layout = match &meta.layout {
            Hdf4VarLayout::Chunked { .. } => "chunked",
            _ => "contiguous",
        };
        Ok(NcVariableStorageMeta {
            layout,
            chunks: meta.layout.chunk_shape(),
            filters: Vec::new(),
            byte_order: Some(meta.byte_order),
            no_fill: false,
        })
    }

    pub fn read_variable<T: NcReadType>(&self, name: &str) -> Result<ArrayD<T>> {
        let (var, meta) = self.var_and_meta(name)?;
        if var.dtype != T::nc_type() {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", T::nc_type()),
                actual: format!("{:?}", var.dtype),
            });
        }
        let (raw, shape) = read_var_raw_bytes(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        convert_bytes_to_typed::<T>(raw, &shape, &var.dtype, meta.byte_order)
    }

    pub fn read_variable_into<T: NcReadType>(&self, name: &str, dst: &mut [T]) -> Result<()> {
        let (var, meta) = self.var_and_meta(name)?;
        if var.dtype != T::nc_type() {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", T::nc_type()),
                actual: format!("{:?}", var.dtype),
            });
        }
        let (raw, _shape) = read_var_raw_bytes(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        convert_bytes_into::<T>(raw, dst, &var.dtype, meta.byte_order)
    }

    pub fn read_variable_slice<T: NcReadType>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        let (var, meta) = self.var_and_meta(name)?;
        if var.dtype != T::nc_type() {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", T::nc_type()),
                actual: format!("{:?}", var.dtype),
            });
        }
        let (raw, shape) = read_var_raw_bytes_slice(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            selection,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        convert_bytes_to_typed::<T>(raw, &shape, &var.dtype, meta.byte_order)
    }

    pub fn read_variable_slice_into<T: NcReadType>(
        &self,
        name: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        let (var, meta) = self.var_and_meta(name)?;
        if var.dtype != T::nc_type() {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", T::nc_type()),
                actual: format!("{:?}", var.dtype),
            });
        }
        let (raw, _shape) = read_var_raw_bytes_slice(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            selection,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        convert_bytes_into::<T>(raw, dst, &var.dtype, meta.byte_order)
    }

    pub fn read_variable_as_f64(&self, name: &str) -> Result<ArrayD<f64>> {
        let (var, meta) = self.var_and_meta(name)?;
        let (raw, shape) = read_var_raw_bytes(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        let vals = promote_bytes_to_f64(&raw, &var.dtype, meta.byte_order)?;
        ArrayD::from_shape_vec(IxDyn(&shape), vals)
            .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
    }

    pub fn read_variable_as_f32(&self, name: &str) -> Result<ArrayD<f32>> {
        let (var, meta) = self.var_and_meta(name)?;
        let (raw, shape) = read_var_raw_bytes(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        let vals = promote_bytes_to_f32(&raw, &var.dtype, meta.byte_order)?;
        ArrayD::from_shape_vec(IxDyn(&shape), vals)
            .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
    }

    pub fn read_variable_slice_as_f64(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        let (var, meta) = self.var_and_meta(name)?;
        let (raw, shape) = read_var_raw_bytes_slice(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            selection,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        let vals = promote_bytes_to_f64(&raw, &var.dtype, meta.byte_order)?;
        ArrayD::from_shape_vec(IxDyn(&shape), vals)
            .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
    }

    pub fn read_variable_slice_as_f32(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<ArrayD<f32>> {
        let (var, meta) = self.var_and_meta(name)?;
        let (raw, shape) = read_var_raw_bytes_slice(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            selection,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        let vals = promote_bytes_to_f32(&raw, &var.dtype, meta.byte_order)?;
        ArrayD::from_shape_vec(IxDyn(&shape), vals)
            .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
    }

    pub fn read_char_bytes(&self, name: &str) -> Result<ArrayD<u8>> {
        let (var, meta) = self.var_and_meta(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        let (raw, shape) = read_var_raw_bytes(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        ArrayD::from_shape_vec(IxDyn(&shape), raw)
            .map_err(|e| Error::InvalidData(format!("char array shape mismatch for {name}: {e}")))
    }

    pub fn read_char_slice(&self, name: &str, selection: &NcSliceInfo) -> Result<ArrayD<u8>> {
        let (var, meta) = self.var_and_meta(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        let (raw, shape) = read_var_raw_bytes_slice(
            self.storage.as_ref(),
            &self.dd_index,
            var,
            &meta.layout,
            selection,
            meta.byte_order,
            &self.limits,
            self.max_read_bytes,
        )?;
        ArrayD::from_shape_vec(IxDyn(&shape), raw)
            .map_err(|e| Error::InvalidData(format!("char slice shape mismatch for {name}: {e}")))
    }

    pub fn read_variable_string_bytes(&self, name: &str) -> Result<Vec<Vec<u8>>> {
        let arr = self.read_char_bytes(name)?;
        let var = self.variable(name)?;
        split_char_bytes_by_shape(name, &var.shape(), arr.as_slice().unwrap_or(&[]))
    }

    pub fn read_variable_as_strings(&self, name: &str) -> Result<Vec<String>> {
        let arr = self.read_char_bytes(name)?;
        let var = self.variable(name)?;
        decode_char_variable_strings(var, arr.as_slice().unwrap_or(&[]))
    }

    pub fn read_variable_as_string(&self, name: &str) -> Result<String> {
        let mut strings = self.read_variable_as_strings(name)?;
        match strings.len() {
            1 => Ok(strings.swap_remove(0)),
            0 => Err(Error::InvalidData(format!(
                "variable '{name}' contains no string elements"
            ))),
            count => Err(Error::InvalidData(format!(
                "variable '{name}' contains {count} string elements; use read_variable_as_strings()"
            ))),
        }
    }

    pub fn read_variable_string_bytes_slice(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<Vec<Vec<u8>>> {
        let arr = self.read_char_slice(name, selection)?;
        let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
        split_char_bytes_by_shape(name, &shape, arr.as_slice().unwrap_or(&[]))
    }

    pub fn read_variable_strings_slice(
        &self,
        name: &str,
        selection: &NcSliceInfo,
    ) -> Result<Vec<String>> {
        let var = self.variable(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        let arr = self.read_char_slice(name, selection)?;
        let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
        decode_char_bytes_by_shape(var, &shape, arr.as_slice().unwrap_or(&[]))
    }

    pub fn variable_manifest(&self, name: &str) -> Result<NcChunkManifest> {
        let (var, meta) = self.var_and_meta(name)?;
        let dims: Vec<String> = var.dimensions.iter().map(|d| d.name.clone()).collect();
        let shape = var.shape();
        let element_size = var.dtype.size().unwrap_or(1);

        match &meta.layout {
            Hdf4VarLayout::Chunked { spec, table } => {
                let entries = load_chunk_table(
                    self.storage.as_ref(),
                    &self.dd_index,
                    spec,
                    table,
                    &self.limits,
                )?;
                let chunk_shape: Vec<u64> = spec.dims.iter().map(|d| d.chunk_length).collect();
                let chunk_grid_shape: Vec<u64> = shape
                    .iter()
                    .zip(&chunk_shape)
                    .map(|(&s, &c)| if s == 0 { 0 } else { s.div_ceil(c) })
                    .collect();
                let chunks = entries
                    .iter()
                    .filter_map(|e| {
                        let dd = self.dd_index.get(e.chk_tag, e.chk_ref)?;
                        if dd.is_unwritten() {
                            return None;
                        }
                        let offsets = e
                            .origin
                            .iter()
                            .zip(&chunk_shape)
                            .map(|(&o, &c)| o.saturating_mul(c))
                            .collect();
                        Some(NcManifestChunk {
                            chunk_coords: e.origin.clone(),
                            offsets,
                            offset: u64::from(dd.offset),
                            length: u64::from(dd.length),
                            filter_mask: 0,
                        })
                    })
                    .collect();
                Ok(NcChunkManifest {
                    variable_name: var.name.clone(),
                    dimensions: dims,
                    dataset_shape: shape,
                    chunk_grid_shape,
                    chunk_shape,
                    dtype: var.dtype.clone(),
                    byte_order: Some(meta.byte_order),
                    element_size,
                    fill_value: None,
                    layout: NcManifestLayout::Chunked,
                    filters: Vec::new(),
                    chunks,
                    inline_data: None,
                    record_stride: None,
                })
            }
            Hdf4VarLayout::Contiguous { offset, length } => {
                let chunk_grid_shape = vec![1u64; shape.len()];
                let chunks = if *length > 0 {
                    vec![NcManifestChunk {
                        chunk_coords: vec![0u64; shape.len()],
                        offsets: vec![0u64; shape.len()],
                        offset: *offset,
                        length: *length,
                        filter_mask: 0,
                    }]
                } else {
                    Vec::new()
                };
                Ok(NcChunkManifest {
                    variable_name: var.name.clone(),
                    dimensions: dims,
                    dataset_shape: shape.clone(),
                    chunk_grid_shape,
                    chunk_shape: shape,
                    dtype: var.dtype.clone(),
                    byte_order: Some(meta.byte_order),
                    element_size,
                    fill_value: None,
                    layout: NcManifestLayout::Contiguous,
                    filters: Vec::new(),
                    chunks,
                    inline_data: None,
                    record_stride: None,
                })
            }
            _ => Ok(NcChunkManifest {
                variable_name: var.name.clone(),
                dimensions: dims,
                dataset_shape: shape.clone(),
                chunk_grid_shape: vec![1u64; shape.len()],
                chunk_shape: shape,
                dtype: var.dtype.clone(),
                byte_order: Some(meta.byte_order),
                element_size,
                fill_value: None,
                layout: NcManifestLayout::Contiguous,
                filters: Vec::new(),
                chunks: Vec::new(),
                inline_data: None,
                record_stride: None,
            }),
        }
    }

    pub fn all_variable_manifests(&self) -> Result<Vec<(String, NcChunkManifest)>> {
        let mut keys: Vec<String> = self.vars_by_path.keys().cloned().collect();
        keys.sort();
        let mut out = Vec::with_capacity(keys.len());
        for k in keys {
            out.push((k.clone(), self.variable_manifest(&k)?));
        }
        Ok(out)
    }

    pub fn read_raw_chunks(
        &self,
        name: &str,
        chunk_coords: Option<&[Vec<u64>]>,
        include_bytes: bool,
    ) -> Result<NcRawChunkBatch> {
        let mut manifest = self.variable_manifest(name)?;
        if let Some(req) = chunk_coords {
            manifest.chunks = req
                .iter()
                .filter_map(|coord| {
                    manifest
                        .chunks
                        .iter()
                        .find(|c| c.chunk_coords.as_slice() == coord.as_slice())
                        .cloned()
                })
                .collect();
        }
        let payloads = if include_bytes {
            if manifest.chunks.is_empty() {
                Some(Vec::new())
            } else {
                let avail = self.storage.len();
                let mut total = 0usize;
                let mut lengths = Vec::with_capacity(manifest.chunks.len());
                for ch in &manifest.chunks {
                    let len = usize::try_from(ch.length).map_err(|_| {
                        Error::InvalidData("HDF4 raw chunk length exceeds usize".into())
                    })?;
                    if ch.offset.saturating_add(ch.length) > avail {
                        return Err(Error::UnexpectedEof {
                            offset: ch.offset,
                            needed: ch.length,
                            available: avail.saturating_sub(ch.offset),
                        });
                    }
                    total = total.checked_add(len).ok_or_else(|| {
                        Error::InvalidData("HDF4 raw chunk batch size overflow".into())
                    })?;
                    if total > self.max_read_bytes {
                        return Err(Error::InvalidData(format!(
                            "HDF4 raw chunk read ({total} bytes) exceeds max_read_bytes ({})",
                            self.max_read_bytes
                        )));
                    }
                    lengths.push(len);
                }

                if manifest.chunks.len() == 1 {
                    let ch = &manifest.chunks[0];
                    Some(vec![self
                        .storage
                        .read_range(ch.offset, lengths[0])?
                        .to_vec()])
                } else {
                    let mut buffers: Vec<Vec<u8>> = lengths
                        .iter()
                        .map(|&len| {
                            let mut v = Vec::new();
                            v.try_reserve_exact(len).map_err(|_| {
                                Error::InvalidData(format!(
                                    "cannot allocate {len} bytes for HDF4 raw chunk"
                                ))
                            })?;
                            v.resize(len, 0);
                            Ok(v)
                        })
                        .collect::<Result<Vec<_>>>()?;

                    let mut read_order: Vec<usize> = (0..manifest.chunks.len()).collect();
                    read_order.sort_by_key(|&i| manifest.chunks[i].offset);
                    let mut sorted_bufs: Vec<(u64, Vec<u8>)> =
                        Vec::with_capacity(manifest.chunks.len());
                    for &idx in &read_order {
                        let buf = std::mem::take(&mut buffers[idx]);
                        sorted_bufs.push((manifest.chunks[idx].offset, buf));
                    }
                    {
                        let mut ops: Vec<(u64, &mut [u8])> = sorted_bufs
                            .iter_mut()
                            .map(|(off, buf)| (*off, buf.as_mut_slice()))
                            .collect();
                        self.storage.read_ranges_into(&mut ops)?;
                    }
                    for (&idx, (_, buf)) in read_order.iter().zip(sorted_bufs.into_iter()) {
                        buffers[idx] = buf;
                    }
                    Some(buffers)
                }
            }
        } else {
            None
        };
        Ok(NcRawChunkBatch { manifest, payloads })
    }

    /// Expose low-level DD read helper for diagnostics or external validation.
    pub fn read_dd_tag_ref(&self, base_tag: u16, ref_id: u16, max_bytes: usize) -> Result<Vec<u8>> {
        read_tag_ref_bytes(
            self.storage.as_ref(),
            &self.dd_index,
            base_tag,
            ref_id,
            &self.limits,
            max_bytes,
        )
    }
}

/// Thin generic leaf conversion from raw bytes to `ArrayD<T>`.
fn convert_bytes_to_typed<T: NcReadType>(
    mut raw: Vec<u8>,
    shape: &[usize],
    dtype: &NcType,
    order: NcByteOrder,
) -> Result<ArrayD<T>> {
    let elem_size = dtype.size()?;
    normalize_to_be_if_needed(&mut raw, elem_size, order);
    let count = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| {
            Error::InvalidData("HDF4 output shape element count overflow".to_string())
        })?;
    let values = T::decode_bulk_be(&raw, count)?;
    ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
}

/// Thin generic leaf conversion from raw bytes into caller slice `dst`.
fn convert_bytes_into<T: NcReadType>(
    mut raw: Vec<u8>,
    dst: &mut [T],
    dtype: &NcType,
    order: NcByteOrder,
) -> Result<()> {
    let elem_size = dtype.size()?;
    normalize_to_be_if_needed(&mut raw, elem_size, order);
    T::decode_bulk_be_into(&raw, dst)
}
