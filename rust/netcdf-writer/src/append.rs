//! Incremental NetCDF-4 (HDF5 v2/v3) appender supporting `append_dim`,
//! chunk-scoped `region` updates, and adding new variables without rewriting
//! untouched chunks on disk.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Cursor, Read, Seek, Write};
use std::path::{Path, PathBuf};

use hdf5_writer::{
    AttributeBuilder as H5AttributeBuilder, ByteOrder as H5ByteOrder, Datatype as H5Datatype,
    DeflateProfile, ExistingDatasetInfo, FileLockingMode, FillTime as H5FillTime,
    FilterDescription as H5FilterDesc, Hdf5Appender, StreamingDatasetDef,
    StringSize as H5StringSize, VarLenKind as H5VarLenKind, UNLIMITED as H5_UNLIMITED,
};
use netcdf_core::{
    NcAttrValue, NcAttribute, NcCompoundField, NcEnumMember, NcIntegerValue, NcType,
};

use crate::{
    checked_add, checked_mul_u64, checked_shape_elements, chunking, fill_value_from_attr,
    hdf5_error_to_unsupported, nc4_default_fill_bytes, nc4_hdf5_element_size, nc_attr_to_hdf5,
    nc_endianness_to_hdf5, nc_fill_time_to_hdf5, nc_type_to_hdf5_with_order, parent_group_path,
    path_leaf_name, require_usize, validate_path_name, ChunkingConfig, Error, NcEndianness,
    NcFillMode, NcFillTime, NcFillValueType, NcWriteType, Result, FILL_VALUE_ATTR_NAME,
    NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT, NC_FILL_INT64,
    NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT, NON_COORD_PREPEND,
};

#[derive(Debug, Clone)]
struct DiscoveredDimension {
    name: String,
    dim_id: u32,
    size: u64,
    is_unlimited: bool,
    scale_path: String,
    scale_address: u64,
    is_coordinate_var: bool,
}

/// Specification for adding a new variable to an existing NetCDF-4 file via
/// [`Nc4Appender::add_variable`].
#[derive(Debug, Clone)]
pub struct AppendVariableSpec {
    pub name: String,
    pub dim_names: Vec<String>,
    pub dtype: NcType,
    pub chunk_shape: Option<Vec<u64>>,
    pub shuffle: bool,
    pub deflate_level: Option<u8>,
    pub fletcher32: bool,
    pub fill_mode: NcFillMode,
    pub fill_time: Option<NcFillTime>,
    pub fill_value_le: Option<Vec<u8>>,
    pub committed_datatype: Option<String>,
    pub attributes: Vec<NcAttribute>,
}

impl AppendVariableSpec {
    pub fn new<T: NcWriteType>(name: impl Into<String>, dim_names: Vec<String>) -> Self {
        Self {
            name: name.into(),
            dim_names,
            dtype: T::nc_type(),
            chunk_shape: None,
            shuffle: false,
            deflate_level: None,
            fletcher32: false,
            fill_mode: NcFillMode::Fill,
            fill_time: None,
            fill_value_le: None,
            committed_datatype: None,
            attributes: Vec::new(),
        }
    }

    pub fn committed_datatype(mut self, path: impl Into<String>) -> Self {
        self.committed_datatype = Some(path.into());
        self
    }

    pub fn chunked(mut self, chunk_shape: Vec<u64>) -> Self {
        self.chunk_shape = Some(chunk_shape);
        self
    }

    pub fn deflate(mut self, level: u8, shuffle: bool) -> Self {
        self.deflate_level = Some(level);
        self.shuffle = shuffle;
        self
    }

    pub fn fletcher32(mut self, enabled: bool) -> Self {
        self.fletcher32 = enabled;
        self
    }

    pub fn no_fill(mut self) -> Self {
        self.fill_mode = NcFillMode::NoFill;
        self.fill_time = Some(NcFillTime::Never);
        self
    }

    pub fn fill_value<T: NcFillValueType>(mut self, value: T) -> Result<Self> {
        if T::nc_type() != self.dtype {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", self.dtype),
                actual: format!("{:?}", T::nc_type()),
            });
        }
        let mut le = Vec::with_capacity(T::nc_type().size()?);
        value.write_one_le(&mut le);
        self.fill_value_le = Some(le);
        self.attributes.push(NcAttribute {
            name: FILL_VALUE_ATTR_NAME.to_string(),
            value: value.fill_attr_value(),
        });
        Ok(self)
    }

    pub fn attribute(mut self, name: impl Into<String>, value: NcAttrValue) -> Self {
        self.attributes.push(NcAttribute {
            name: name.into(),
            value,
        });
        self
    }
}

/// One variable payload passed to [`Nc4Appender::append_along_dim`].
pub struct AppendVarSlice<'a> {
    pub var_name: &'a str,
    pub dtype: NcType,
    pub native_le_bytes: &'a [u8],
}

impl<'a> AppendVarSlice<'a> {
    pub fn from_le_bytes(var_name: &'a str, dtype: NcType, native_le_bytes: &'a [u8]) -> Self {
        Self {
            var_name,
            dtype,
            native_le_bytes,
        }
    }
}

/// Incremental updater for existing NetCDF-4 files.
pub struct Nc4Appender<F: Read + Write + Seek> {
    h5: Hdf5Appender<F>,
    dims: BTreeMap<String, DiscoveredDimension>,
    var_dims: BTreeMap<String, Vec<String>>,
    var_h5_paths: BTreeMap<String, String>,
}

impl Nc4Appender<File> {
    /// Open an existing NetCDF-4 file for read-write incremental updates with
    /// exclusive in-process reader/writer isolation. Respects
    /// `HDF5_USE_FILE_LOCKING` (defaults to lockless `None`).
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        let h5 = Hdf5Appender::open_path(path).map_err(hdf5_error_to_unsupported)?;
        Self::from_hdf5_appender(h5)
    }

    /// Open an existing NetCDF-4 file path with an explicit advisory lock mode.
    pub fn open_path_with_locking(
        path: impl AsRef<Path>,
        locking: FileLockingMode,
    ) -> Result<Self> {
        let h5 = Hdf5Appender::open_path_with_locking(path, locking)
            .map_err(hdf5_error_to_unsupported)?;
        Self::from_hdf5_appender(h5)
    }

    /// Adopt an already-opened read-write [`File`] with exclusive in-process isolation.
    pub fn open_file(file: File) -> Result<Self> {
        let h5 = Hdf5Appender::open_file(file).map_err(hdf5_error_to_unsupported)?;
        Self::from_hdf5_appender(h5)
    }

    /// Open an existing NetCDF-4 file path with an explicit [`crate::NcArchivalProfile`]
    /// enforcing Superblock v2, v1 B-tree chunking, and standard archival filters,
    /// with exclusive in-process reader/writer isolation. Respects
    /// `HDF5_USE_FILE_LOCKING` (defaults to lockless `None`).
    pub fn open_path_with_profile(
        path: impl AsRef<Path>,
        profile: crate::NcArchivalProfile,
    ) -> Result<Self> {
        let opts = hdf5_writer::AppenderOptions {
            archival_profile: Some(profile.hdf5),
            verify_on_close: profile.verify_on_close,
            ..hdf5_writer::AppenderOptions::default()
        };
        let h5 =
            Hdf5Appender::open_path_with_options(path, opts).map_err(hdf5_error_to_unsupported)?;
        Self::from_hdf5_appender(h5)
    }

    /// Adopt an already-opened read-write [`File`] for SWMR writing without
    /// acquiring an exclusive in-process `io-guard` lease.
    pub fn open_file_swmr(file: File, options: hdf5_writer::AppenderOptions) -> Result<Self> {
        let h5 = Hdf5Appender::open_file_swmr(file, options).map_err(hdf5_error_to_unsupported)?;
        Self::from_hdf5_appender(h5)
    }

    /// Sync buffered updates and return an unleased range-backed reader
    /// storage handle over the same file without self-conflicting with this
    /// appender's exclusive writer lease.
    pub fn open_reader_storage(&mut self) -> Result<hdf5_writer::DynStorage> {
        self.h5
            .open_reader_storage()
            .map_err(hdf5_error_to_unsupported)
    }
}

impl Nc4Appender<Cursor<Vec<u8>>> {
    /// Build a pure in-memory (`NC_DISKLESS`) NetCDF-4 dataset with zero disk I/O.
    pub fn create_diskless(
        builder: &crate::NcFileBuilder,
        format: crate::NcFormat,
    ) -> Result<Self> {
        let opts = match format {
            crate::NcFormat::Nc4 => crate::NcWriteOptions {
                format: crate::NcWriteFormat::Nc4,
            },
            crate::NcFormat::Nc4Classic => crate::NcWriteOptions {
                format: crate::NcWriteFormat::Nc4Classic,
            },
            other => {
                return Err(Error::InvalidDefinition(format!(
                    "Nc4Appender diskless mode requires Nc4 or Nc4Classic, got {other:?}"
                )))
            }
        };
        let (_fmt, bytes) = builder.to_vec(opts)?;
        Self::open(Cursor::new(bytes))
    }

    /// Open existing NetCDF-4 bytes in memory (`NC_DISKLESS`).
    pub fn open_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::open(Cursor::new(bytes))
    }

    /// Atomically persist the current in-memory NetCDF-4 buffer to `path`.
    pub fn persist_to(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let target: PathBuf = path.as_ref().to_path_buf();
        let bytes = self.snapshot_bytes()?;
        crate::classic_lifecycle::atomic_write_bytes(&target, &bytes)
    }

    /// Snapshot the current in-memory NetCDF-4 file bytes without consuming self.
    pub fn snapshot_bytes(&mut self) -> Result<Vec<u8>> {
        self.read_file_bytes()
    }

    /// Flush all changes, optionally persist to `persist_path`, and return bytes.
    pub fn finish_diskless(self, persist_path: Option<&Path>) -> Result<Vec<u8>> {
        let cursor = self.finish()?;
        let bytes = cursor.into_inner();
        if let Some(target) = persist_path {
            crate::classic_lifecycle::atomic_write_bytes(target, &bytes)?;
        }
        Ok(bytes)
    }
}

impl<F: Read + Write + Seek> Nc4Appender<F> {
    /// Set or replace an attribute on a variable or group (`path = None` targets root `'/'`).
    pub fn set_attribute(&mut self, path: Option<&str>, attr: &NcAttribute) -> Result<()> {
        let target = self.resolve_attr_target(path);
        let h5_attr = nc_attr_to_hdf5(attr)?;
        self.h5
            .set_attribute(&target, &h5_attr)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Delete an attribute from a variable or group (`path = None` targets root `'/'`).
    /// Frees the HDF5 header message slot (`MSG_NIL`) for reuse by subsequent attributes.
    pub fn delete_attribute(&mut self, path: Option<&str>, name: &str) -> Result<bool> {
        let target = self.resolve_attr_target(path);
        self.h5
            .delete_attribute(&target, name)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Rename an attribute on a variable or group (`path = None` targets root `'/'`)
    /// without moving data chunks.
    pub fn rename_attribute(
        &mut self,
        path: Option<&str>,
        old_name: &str,
        new_name: &str,
    ) -> Result<()> {
        let target = self.resolve_attr_target(path);
        self.h5
            .rename_attribute(&target, old_name, new_name)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Rename a NetCDF-4 group (or move it under another existing group) in place.
    pub fn rename_group(&mut self, old_path: &str, new_path: &str) -> Result<()> {
        let old_key = validate_path_name(old_path.to_string(), "group")?;
        let new_key = validate_path_name(new_path.to_string(), "group")?;
        self.h5
            .rename_link(&old_key, &new_key)
            .map_err(hdf5_error_to_unsupported)?;
        let prefix = format!("{old_key}/");
        self.rekey_group_maps(&old_key, &new_key, &prefix);
        Ok(())
    }

    /// Rename a NetCDF-4 variable (in place when link length fits; zero chunk rewrites).
    pub fn rename_variable(&mut self, old_path: &str, new_path: &str) -> Result<()> {
        let old_key = validate_path_name(old_path.to_string(), "variable")?;
        let new_key = validate_path_name(new_path.to_string(), "variable")?;
        if old_key == new_key {
            return Ok(());
        }
        if self.var_dims.contains_key(&new_key) {
            return Err(Error::InvalidDefinition(format!(
                "variable '{new_key}' already exists"
            )));
        }
        let old_h5 =
            self.var_h5_paths.get(&old_key).cloned().ok_or_else(|| {
                Error::InvalidDefinition(format!("variable '{old_key}' not found"))
            })?;
        let is_coord = self.is_var_coordinate_scale(&old_key);
        let new_h5 = self.resolve_non_coord_h5_path(&new_key);
        self.h5
            .rename_link(&old_h5, &new_h5)
            .map_err(hdf5_error_to_unsupported)?;
        let dnames_for_demote = self.var_dims.remove(&old_key).unwrap_or_default();
        self.var_dims
            .insert(new_key.clone(), dnames_for_demote.clone());
        self.var_h5_paths.remove(&old_key);
        self.var_h5_paths.insert(new_key.clone(), new_h5.clone());
        if is_coord {
            let dim = self.dims.get(&old_key).cloned().ok_or_else(|| {
                Error::InvalidDefinition(format!("dimension '{old_key}' not found"))
            })?;
            let dim_id_i32 = i32::try_from(dim.dim_id).map_err(|_| {
                Error::InvalidDefinition("dimension id exceeds signed 32-bit range".into())
            })?;
            let mut scale_def = crate::streaming::hidden_dimension_scale_def(
                &old_key,
                dim.size,
                dim_id_i32,
                dim.is_unlimited,
            )?;
            let mut ref_entries: Vec<(String, u32)> = Vec::new();
            for (vkey, vdnames) in &self.var_dims {
                if self.is_var_coordinate_scale(vkey) {
                    continue;
                }
                if let Some(vh5) = self.var_h5_paths.get(vkey) {
                    for (pos, vd) in vdnames.iter().enumerate() {
                        if vd == &old_key {
                            let pos_u32 = u32::try_from(pos).map_err(|_| {
                                Error::InvalidDefinition(
                                    "dimension index exceeds u32 capacity".into(),
                                )
                            })?;
                            ref_entries.push((vh5.clone(), pos_u32));
                        }
                    }
                }
            }
            if !ref_entries.is_empty() {
                scale_def = scale_def.attribute(H5AttributeBuilder::object_reference_list(
                    "REFERENCE_LIST",
                    ref_entries,
                ));
            }
            let new_scale_addr = self
                .h5
                .add_dataset(&scale_def, None, &BTreeMap::new())
                .map_err(hdf5_error_to_unsupported)?;
            if let Some(d) = self.dims.get_mut(&old_key) {
                d.scale_path.clone_from(&old_key);
                d.scale_address = new_scale_addr;
                d.is_coordinate_var = false;
            }
            if let Some(var_addr) = self.h5.dataset_info(&new_h5).map(|i| i.address) {
                for (pos, d) in dnames_for_demote.iter().enumerate() {
                    if d == &old_key {
                        continue;
                    }
                    let scale_path = self.dims[d].scale_path.clone();
                    let pos_u32 = u32::try_from(pos).map_err(|_| {
                        Error::InvalidDefinition("dimension index exceeds u32 capacity".into())
                    })?;
                    self.h5
                        .append_reference_list_entry(&scale_path, var_addr, pos_u32)
                        .map_err(hdf5_error_to_unsupported)?;
                }
            }
            let vars_to_update: Vec<(String, String, Vec<String>)> = self
                .var_dims
                .iter()
                .filter_map(|(vkey, vdnames)| {
                    if self.is_var_coordinate_scale(vkey) {
                        return None;
                    }
                    if vkey == &new_key || vdnames.iter().any(|d| d == &old_key) {
                        self.var_h5_paths
                            .get(vkey)
                            .map(|vh5| (vkey.clone(), vh5.clone(), vdnames.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            for (vkey, vh5, vdnames) in vars_to_update {
                let dim_list_attr = self.dimension_list_attribute(&vdnames);
                self.h5
                    .set_attribute(&vh5, &dim_list_attr)
                    .map_err(hdf5_error_to_unsupported)?;
                self.sync_non_coord_coordinates_attr(&vkey, &vh5)?;
            }
            // Demote the renamed dataset after `set_attribute` so its existing
            // scale attributes remain eligible to host an OCHK continuation if needed.
            for attr_name in ["CLASS", "NAME", "_Netcdf4Dimid", "REFERENCE_LIST"] {
                self.h5
                    .delete_attribute(&new_h5, attr_name)
                    .map_err(hdf5_error_to_unsupported)?;
            }
            if new_h5 == new_key {
                self.h5
                    .delete_attribute(&new_h5, "_Netcdf4Coordinates")
                    .map_err(hdf5_error_to_unsupported)?;
            }
        } else if new_h5 != new_key {
            self.sync_non_coord_coordinates_attr(&new_key, &new_h5)?;
        } else if old_h5 != old_key {
            self.h5
                .delete_attribute(&new_h5, "_Netcdf4Coordinates")
                .map_err(hdf5_error_to_unsupported)?;
        }
        Ok(())
    }

    /// Rename a NetCDF-4 dimension (and its coordinate variable if bound to the
    /// same scale object) in place without rewriting variable chunks.
    pub fn rename_dimension(&mut self, old_name: &str, new_name: &str) -> Result<()> {
        let old_key = validate_path_name(old_name.to_string(), "dimension")?;
        let new_key = validate_path_name(new_name.to_string(), "dimension")?;
        if old_key == new_key {
            return Ok(());
        }
        if self.dims.contains_key(&new_key) {
            return Err(Error::InvalidDefinition(format!(
                "dimension '{new_key}' already exists"
            )));
        }
        let mut dim =
            self.dims.get(&old_key).cloned().ok_or_else(|| {
                Error::InvalidDefinition(format!("dimension '{old_key}' not found"))
            })?;
        if dim.is_coordinate_var && self.var_dims.contains_key(&new_key) {
            return Err(Error::InvalidDefinition(format!(
                "variable '{new_key}' already exists"
            )));
        }
        if !dim.is_coordinate_var && self.var_h5_paths.values().any(|p| p == &dim.scale_path) {
            return Err(Error::InvalidDefinition(format!(
                "cannot rename dimension '{old_key}' because its scale object '{}' is shared with a renamed variable",
                dim.scale_path
            )));
        }
        if !dim.is_coordinate_var {
            self.relocate_non_coord_var_at(&new_key)?;
        }
        let old_scale = dim.scale_path.clone();
        self.h5
            .rename_link(&old_scale, &new_key)
            .map_err(hdf5_error_to_unsupported)?;
        let is_coord = dim.is_coordinate_var;
        if is_coord {
            let name_attr = H5AttributeBuilder::fixed_string("NAME", path_leaf_name(&new_key));
            self.h5
                .set_attribute(&new_key, &name_attr)
                .map_err(hdf5_error_to_unsupported)?;
        }
        self.dims.remove(&old_key);
        dim.name.clone_from(&new_key);
        dim.scale_path.clone_from(&new_key);
        self.dims.insert(new_key.clone(), dim);
        for dnames in self.var_dims.values_mut() {
            for d in dnames.iter_mut() {
                if d == &old_key {
                    d.clone_from(&new_key);
                }
            }
        }
        if is_coord {
            if let Some(dnames) = self.var_dims.remove(&old_key) {
                self.var_dims.insert(new_key.clone(), dnames);
            }
            if self.var_h5_paths.remove(&old_key).is_some() {
                self.var_h5_paths.insert(new_key.clone(), new_key);
            }
        }
        Ok(())
    }

    /// Flush EOF and buffered metadata updates to storage (`nc_sync` equivalent).
    pub fn sync(&mut self) -> Result<()> {
        self.h5.sync().map_err(hdf5_error_to_unsupported)
    }

    /// Snapshot the current backing NetCDF-4 file bytes without consuming `self`.
    pub fn read_file_bytes(&mut self) -> Result<Vec<u8>> {
        self.h5.sync().map_err(hdf5_error_to_unsupported)?;
        let buf_len = self
            .h5
            .base_address()
            .checked_add(self.h5.current_eof())
            .ok_or_else(|| Error::InvalidDefinition("NetCDF-4 file length overflow".into()))?;
        let mut out = vec![
            0u8;
            usize::try_from(buf_len).map_err(|_| {
                Error::InvalidDefinition("NetCDF-4 file length exceeds usize".into())
            })?
        ];
        self.h5
            .read_physical_range(0, &mut out)
            .map_err(hdf5_error_to_unsupported)?;
        Ok(out)
    }

    /// Alias for [`sync`](Self::sync).
    pub fn flush(&mut self) -> Result<()> {
        self.sync()
    }

    pub fn superblock_version(&self) -> u8 {
        self.h5.superblock_version()
    }

    pub fn promote_superblock_v2_to_v3(&mut self) -> Result<()> {
        self.h5
            .promote_superblock_v2_to_v3()
            .map_err(hdf5_error_to_unsupported)
    }

    pub fn enter_swmr_write(&mut self) -> Result<()> {
        self.h5
            .enter_swmr_write()
            .map_err(hdf5_error_to_unsupported)
    }

    pub fn is_swmr_active(&self) -> bool {
        self.h5.is_swmr_active()
    }

    pub(crate) fn consistency_flags(&self) -> u8 {
        self.h5.consistency_flags()
    }

    pub fn swmr_flush(&mut self) -> Result<()> {
        self.h5.swmr_flush().map_err(hdf5_error_to_unsupported)
    }

    pub fn exit_swmr_write(&mut self) -> Result<()> {
        self.h5.exit_swmr_write().map_err(hdf5_error_to_unsupported)
    }

    fn resolve_attr_target(&self, path: Option<&str>) -> String {
        let Some(raw) = path else {
            return String::new();
        };
        let key = raw.trim_matches('/');
        if key.is_empty() {
            return String::new();
        }
        self.h5_path_for(key).to_string()
    }

    fn rekey_group_maps(&mut self, old_key: &str, new_key: &str, prefix: &str) {
        let remap = |k: &str| -> Option<String> {
            if k == old_key {
                Some(new_key.to_string())
            } else {
                k.strip_prefix(prefix)
                    .map(|rest| format!("{new_key}/{rest}"))
            }
        };
        let dim_keys: Vec<String> = self.dims.keys().cloned().collect();
        for k in dim_keys {
            if let Some(nk) = remap(&k) {
                if let Some(mut d) = self.dims.remove(&k) {
                    d.name.clone_from(&nk);
                    if let Some(ns) = remap(&d.scale_path) {
                        d.scale_path = ns;
                    }
                    self.dims.insert(nk, d);
                }
            }
        }
        let var_keys: Vec<String> = self.var_dims.keys().cloned().collect();
        for k in var_keys {
            if let Some(nk) = remap(&k) {
                if let Some(mut dnames) = self.var_dims.remove(&k) {
                    for d in &mut dnames {
                        if let Some(nd) = remap(d) {
                            *d = nd;
                        }
                    }
                    self.var_dims.insert(nk.clone(), dnames);
                }
                if let Some(old_h5) = self.var_h5_paths.remove(&k) {
                    let new_h5 = remap(&old_h5).unwrap_or(old_h5);
                    self.var_h5_paths.insert(nk, new_h5);
                }
            }
        }
        for dnames in self.var_dims.values_mut() {
            for d in dnames.iter_mut() {
                if let Some(nd) = remap(d) {
                    *d = nd;
                }
            }
        }
    }
    /// Open an existing NetCDF-4 stream/file for incremental updates without
    /// reading existing chunk payloads.
    pub fn open(file: F) -> Result<Self> {
        let h5 = Hdf5Appender::open(file).map_err(hdf5_error_to_unsupported)?;
        Self::from_hdf5_appender(h5)
    }

    /// Active advisory write-locking mode, if opened via a guarded file constructor.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.h5.file_locking_mode()
    }

    pub(crate) fn from_hdf5_appender(mut h5: Hdf5Appender<F>) -> Result<Self> {
        let paths = h5.dataset_paths();
        let mut dims: BTreeMap<String, DiscoveredDimension> = BTreeMap::new();
        let mut addr_to_dim_name: BTreeMap<u64, String> = BTreeMap::new();

        for path in &paths {
            let Some(info) = h5.dataset_info(path) else {
                continue;
            };
            if !is_dimension_scale(info) {
                continue;
            }
            let dim_id = info
                .attribute("_Netcdf4Dimid")
                .and_then(|a| {
                    (a.raw_data.len() >= 4).then(|| {
                        u32::from_le_bytes([
                            a.raw_data[0],
                            a.raw_data[1],
                            a.raw_data[2],
                            a.raw_data[3],
                        ])
                    })
                })
                .unwrap_or(0);
            let is_unlimited = info.is_unlimited_dim(0);
            let size = info.shape.first().copied().unwrap_or(0);
            let is_coord = info
                .attribute("NAME")
                .is_some_and(|a| !a.raw_data.starts_with(b"This is a netCDF dimension"));
            let name = path.clone();
            addr_to_dim_name.insert(info.address, name.clone());
            dims.insert(
                name.clone(),
                DiscoveredDimension {
                    name,
                    dim_id,
                    size,
                    is_unlimited,
                    scale_path: path.clone(),
                    scale_address: info.address,
                    is_coordinate_var: is_coord,
                },
            );
        }

        let mut scoped_dim_by_id: BTreeMap<String, BTreeMap<u32, String>> = BTreeMap::new();
        for dim in dims.values() {
            let grp = parent_group_path(&dim.name).unwrap_or("").to_string();
            scoped_dim_by_id
                .entry(grp)
                .or_default()
                .insert(dim.dim_id, dim.name.clone());
        }

        let mut var_dims = BTreeMap::new();
        let mut var_h5_paths = BTreeMap::new();
        let mut max_extents: BTreeMap<String, u64> = BTreeMap::new();
        let mut record_extent = |dname: &str, extent: u64| {
            if let Some(cur) = max_extents.get_mut(dname) {
                *cur = (*cur).max(extent);
            } else {
                max_extents.insert(dname.to_string(), extent);
            }
        };
        for path in &paths {
            let Some(info) = h5.dataset_info(path).cloned() else {
                continue;
            };
            if is_dimension_scale(&info) && !dims.get(path).is_some_and(|d| d.is_coordinate_var) {
                continue;
            }
            let logical_name = strip_non_coord_prefix(path);
            if is_dimension_scale(&info) {
                let mut dnames = vec![path.clone()];
                if let Some(coords_attr) = info.attribute("_Netcdf4Coordinates") {
                    let group_path = parent_group_path(path);
                    let mut parsed = Vec::new();
                    for chunk in coords_attr.raw_data.chunks_exact(4) {
                        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if let Some(n) = resolve_coord_dim_id(group_path, id, &scoped_dim_by_id) {
                            parsed.push(n);
                        }
                    }
                    if parsed.len() == info.shape.len() {
                        dnames = parsed;
                    }
                }
                if dnames.len() == info.shape.len() {
                    for (dname, &extent) in dnames.iter().zip(&info.shape) {
                        record_extent(dname, extent);
                    }
                }
                var_dims.insert(logical_name.clone(), dnames);
                var_h5_paths.insert(logical_name, path.clone());
                continue;
            }
            if info.shape.is_empty() {
                var_dims.insert(logical_name.clone(), Vec::new());
                var_h5_paths.insert(logical_name, path.clone());
                continue;
            }
            if let Some(dim_list) = info.attribute("DIMENSION_LIST") {
                let mut resolved = Vec::new();
                for (axis, entry) in dim_list.raw_data.chunks_exact(16).enumerate() {
                    let seq_len = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
                    let gcol_addr = u64::from_le_bytes([
                        entry[4], entry[5], entry[6], entry[7], entry[8], entry[9], entry[10],
                        entry[11],
                    ]);
                    let obj_idx = u16::from_le_bytes([entry[12], entry[13]]);
                    if seq_len == 0 || obj_idx == 0 {
                        continue;
                    }
                    let ref_bytes = h5
                        .read_global_heap_object(gcol_addr, obj_idx)
                        .map_err(hdf5_error_to_unsupported)?;
                    if ref_bytes.len() >= 8 {
                        let target_addr = u64::from_le_bytes([
                            ref_bytes[0],
                            ref_bytes[1],
                            ref_bytes[2],
                            ref_bytes[3],
                            ref_bytes[4],
                            ref_bytes[5],
                            ref_bytes[6],
                            ref_bytes[7],
                        ]);
                        if let Some(dname) = addr_to_dim_name.get(&target_addr) {
                            if let Some(&extent) = info.shape.get(axis) {
                                record_extent(dname, extent);
                            }
                            resolved.push(dname.clone());
                        }
                    }
                }
                if resolved.len() == info.shape.len() {
                    var_dims.insert(logical_name.clone(), resolved);
                    var_h5_paths.insert(logical_name, path.clone());
                }
            }
        }

        for dim in dims.values_mut() {
            if dim.is_unlimited || (!dim.is_coordinate_var && dim.size == 0) {
                if let Some(&obs) = max_extents.get(&dim.name) {
                    dim.size = dim.size.max(obs);
                }
            }
        }

        Ok(Self {
            h5,
            dims,
            var_dims,
            var_h5_paths,
        })
    }

    pub fn dimension_names(&self) -> Vec<String> {
        self.dims.keys().cloned().collect()
    }

    pub fn dimension_size(&self, name: &str) -> Result<u64> {
        let key = name.trim_matches('/');
        self.dims
            .get(key)
            .map(|d| d.size)
            .ok_or_else(|| Error::InvalidDefinition(format!("dimension '{key}' not found")))
    }

    pub fn variable_names(&self) -> Vec<String> {
        self.var_dims.keys().cloned().collect()
    }

    fn h5_path_for<'a>(&'a self, var_key: &'a str) -> &'a str {
        self.var_h5_paths
            .get(var_key)
            .map_or(var_key, String::as_str)
    }

    pub fn variable_shape(&self, name: &str) -> Result<Vec<u64>> {
        let key = name.trim_matches('/');
        let h5_key = self.h5_path_for(key);
        self.h5
            .dataset_info(h5_key)
            .map(|i| i.shape.clone())
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{key}' not found")))
    }

    /// Return the resolved qualified dimension names of an existing variable.
    pub fn variable_dimensions(&self, name: &str) -> Result<Vec<String>> {
        let key = name.trim_matches('/');
        let h5_key = self.h5_path_for(key);
        if self.h5.dataset_info(h5_key).is_none() {
            return Err(Error::InvalidDefinition(format!(
                "variable '{key}' not found"
            )));
        }
        self.var_dims.get(key).cloned().ok_or_else(|| {
            Error::InvalidDefinition(format!("variable '{key}' has unresolved dimension mapping"))
        })
    }

    /// Commit (persist) a named NetCDF-4 datatype (`H5Tcommit`) at `path`.
    pub fn commit_datatype_path(&mut self, path: impl Into<String>, dtype: NcType) -> Result<()> {
        let p = validate_path_name(path.into(), "committed datatype")?;
        let h5_dt = crate::nc_type_to_hdf5(&dtype)?;
        let _ = self
            .h5
            .commit_datatype(&p, h5_dt)
            .map_err(hdf5_error_to_unsupported)?;
        Ok(())
    }

    /// Return the resolved NetCDF datatype of an existing variable.
    pub fn variable_nc_type(&self, name: &str) -> Result<NcType> {
        let key = name.trim_matches('/');
        let h5_key = self.h5_path_for(key);
        let info = self
            .h5
            .dataset_info(h5_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{key}' not found")))?;
        hdf5_datatype_to_nc_type(&info.datatype).ok_or_else(|| {
            Error::UnsupportedFeature(format!(
                "variable '{key}' has unsupported HDF5 datatype {:?}",
                info.datatype
            ))
        })
    }

    /// Return `(full_shape, origin, slab_shape)` for appending `count` slices
    /// along `dim_name` to `var_name`.
    pub fn variable_append_geometry(
        &self,
        var_name: &str,
        dim_name: &str,
        count: u64,
    ) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>)> {
        let dim_key = dim_name.trim_matches('/');
        let dim = self
            .dims
            .get(dim_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("dimension '{dim_key}' not found")))?;
        let var_key = var_name.trim_matches('/');
        let h5_key = self.h5_path_for(var_key);
        let info = self
            .h5
            .dataset_info(h5_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?;
        let dnames = self.var_dims.get(var_key).ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "variable '{var_key}' has unresolved dimension mapping"
            ))
        })?;
        let axis = dnames.iter().position(|n| n == dim_key).ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "variable '{var_key}' does not span dimension '{dim_key}'"
            ))
        })?;
        let mut origin = vec![0u64; info.shape.len()];
        origin[axis] = dim.size;
        let mut slab_shape = info.shape.clone();
        slab_shape[axis] = count;
        let mut full_shape = info.shape.clone();
        full_shape[axis] = checked_add(dim.size, count, "appended dimension size")?;
        Ok((full_shape, origin, slab_shape))
    }

    /// Append `count` new slices along unlimited dimension `dim_name` across
    /// one or more variables (and optionally its coordinate variable) without
    /// rewriting existing chunks on disk.
    pub fn append_along_dim(
        &mut self,
        dim_name: &str,
        count: u64,
        entries: &[AppendVarSlice<'_>],
    ) -> Result<()> {
        let dim_key = dim_name.trim_matches('/').to_string();
        let dim =
            self.dims.get(&dim_key).cloned().ok_or_else(|| {
                Error::InvalidDefinition(format!("dimension '{dim_key}' not found"))
            })?;
        if !dim.is_unlimited {
            return Err(Error::InvalidDefinition(format!(
                "dimension '{dim_key}' is fixed-size and cannot be appended to"
            )));
        }
        if count == 0 {
            return Ok(());
        }
        let new_size = checked_add(dim.size, count, "appended dimension size")?;

        // Validate every entry (existence, dimension mapping, exact datatype) before mutating.
        let mut validated = Vec::with_capacity(entries.len());
        let mut written_vars = BTreeSet::new();
        for entry in entries {
            let var_key = entry.var_name.trim_matches('/').to_string();
            let h5_key = self.h5_path_for(&var_key).to_string();
            let info = self
                .h5
                .dataset_info(&h5_key)
                .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
                .clone();
            let (_full_shape, origin, slab_shape) =
                self.variable_append_geometry(&var_key, &dim_key, count)?;
            let target_order = validate_appender_dtype_and_order(&entry.dtype, &info)?;
            let expected_elems = checked_shape_elements(&slab_shape, "append slab element count")?;
            let elem_bytes = u64::try_from(entry.dtype.size()?)
                .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
            let expected_bytes = require_usize(
                checked_mul_u64(expected_elems, elem_bytes, "append slab byte length")?,
                "append slab byte length",
            )?;
            if entry.native_le_bytes.len() != expected_bytes {
                return Err(Error::DataLengthMismatch {
                    expected: expected_bytes,
                    actual: entry.native_le_bytes.len(),
                });
            }
            let ordered_bytes =
                swap_le_to_order(&entry.dtype, target_order, entry.native_le_bytes)?;
            written_vars.insert(var_key);
            validated.push((h5_key, origin, slab_shape, ordered_bytes));
        }

        let mut coord_written = false;
        for (h5_key, origin, slab_shape, ordered_bytes) in validated {
            self.h5
                .write_slab(&h5_key, &origin, &slab_shape, ordered_bytes.as_ref())
                .map_err(hdf5_error_to_unsupported)?;
            if h5_key == dim.scale_path {
                coord_written = true;
            }
        }

        if !dim.is_coordinate_var || !coord_written {
            self.extend_coord_or_scale(&dim, new_size)?;
        }
        self.sync_sibling_unlimited_vars(&dim_key, new_size, &written_vars, &dim.scale_path)?;
        if let Some(d) = self.dims.get_mut(&dim_key) {
            d.size = new_size;
        }
        Ok(())
    }

    /// Convenience wrapper for appending a single typed variable along
    /// unlimited dimension `dim_name`.
    pub fn append_variable<T: NcWriteType>(
        &mut self,
        dim_name: &str,
        var_name: &str,
        count: u64,
        values: &[T],
    ) -> Result<()> {
        let mut le_bytes = Vec::with_capacity(std::mem::size_of_val(values));
        T::write_slice_le(values, &mut le_bytes);
        let slice = AppendVarSlice::from_le_bytes(var_name, T::nc_type(), &le_bytes);
        self.append_along_dim(dim_name, count, &[slice])
    }

    /// Apply a chunk-scoped `region` update inside an existing variable without
    /// rewriting untouched chunks.
    pub fn write_region<T: NcWriteType>(
        &mut self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
        values: &[T],
    ) -> Result<()> {
        let expected_elems = require_usize(
            checked_shape_elements(shape, "region element count")?,
            "region element count",
        )?;
        if values.len() != expected_elems {
            return Err(Error::DataLengthMismatch {
                expected: expected_elems,
                actual: values.len(),
            });
        }
        let mut le_bytes = Vec::with_capacity(std::mem::size_of_val(values));
        T::write_slice_le(values, &mut le_bytes);
        self.write_region_bytes(var_name, T::nc_type(), origin, shape, &le_bytes)
    }

    /// Apply a chunk-scoped `region` update using raw native little-endian bytes,
    /// transparently byte-swapping when the target dataset uses big-endian storage.
    pub fn write_region_bytes(
        &mut self,
        var_name: &str,
        dtype: NcType,
        origin: &[u64],
        shape: &[u64],
        native_le_bytes: &[u8],
    ) -> Result<()> {
        let var_key = var_name.trim_matches('/').to_string();
        let h5_key = self.h5_path_for(&var_key).to_string();
        let info = self
            .h5
            .dataset_info(&h5_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
            .clone();
        let target_order = validate_appender_dtype_and_order(&dtype, &info)?;
        let elem_size = nc4_hdf5_element_size(&dtype)?;
        let expected_bytes = require_usize(
            checked_mul_u64(
                checked_shape_elements(shape, "region element count")?,
                u64::try_from(elem_size).unwrap_or(0),
                "region byte count",
            )?,
            "region byte count",
        )?;
        if native_le_bytes.len() != expected_bytes {
            return Err(Error::DataLengthMismatch {
                expected: expected_bytes,
                actual: native_le_bytes.len(),
            });
        }
        let ordered_bytes = swap_le_to_order(&dtype, target_order, native_le_bytes)?;
        self.h5
            .write_slab(&h5_key, origin, shape, ordered_bytes.as_ref())
            .map_err(hdf5_error_to_unsupported)?;
        self.sync_grown_dims_after_write(&var_key, &h5_key)
    }

    /// Apply an in-place slice update to an `NC_STRING` variable without rewriting
    /// untouched elements or chunks.
    pub fn write_string_region(
        &mut self,
        var_name: &str,
        origin: &[u64],
        shape: &[u64],
        values: &[String],
    ) -> Result<()> {
        let var_key = var_name.trim_matches('/').to_string();
        let h5_key = self.h5_path_for(&var_key).to_string();
        let info = self
            .h5
            .dataset_info(&h5_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
            .clone();
        if !matches!(
            info.datatype,
            H5Datatype::String {
                size: H5StringSize::Variable,
                ..
            } | H5Datatype::VarLen {
                kind: H5VarLenKind::String,
                ..
            }
        ) {
            return Err(Error::TypeMismatch {
                expected: "String".into(),
                actual: format!("{:?}", info.datatype),
            });
        }
        let payloads: Vec<Vec<u8>> = values
            .iter()
            .map(|s| {
                let mut buf = Vec::with_capacity(s.len() + 1);
                buf.extend_from_slice(s.as_bytes());
                buf.push(0);
                buf
            })
            .collect();
        self.h5
            .write_vlen_slab(&h5_key, origin, shape, &payloads, 1)
            .map_err(hdf5_error_to_unsupported)?;
        self.sync_grown_dims_after_write(&var_key, &h5_key)
    }

    /// Apply an in-place slice update to an `NC_VLEN` variable using raw
    /// little-endian element payloads per sequence, byte-swapping when needed.
    pub fn write_vlen_region(
        &mut self,
        var_name: &str,
        dtype: NcType,
        origin: &[u64],
        shape: &[u64],
        payloads: &[Vec<u8>],
    ) -> Result<()> {
        let NcType::VLen { ref base } = dtype else {
            return Err(Error::TypeMismatch {
                expected: "VLen".into(),
                actual: format!("{dtype:?}"),
            });
        };
        let var_key = var_name.trim_matches('/').to_string();
        let h5_key = self.h5_path_for(&var_key).to_string();
        let info = self
            .h5
            .dataset_info(&h5_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
            .clone();
        let target_order = validate_appender_dtype_and_order(&dtype, &info)?;
        let base_size = nc4_hdf5_element_size(base)?;
        let ordered_payloads: Vec<Vec<u8>> = if target_order == H5ByteOrder::BigEndian {
            payloads
                .iter()
                .map(|p| swap_le_to_order(base, target_order, p).map(Cow::into_owned))
                .collect::<Result<_>>()?
        } else {
            payloads.to_vec()
        };
        self.h5
            .write_vlen_slab(&h5_key, origin, shape, &ordered_payloads, base_size)
            .map_err(hdf5_error_to_unsupported)?;
        self.sync_grown_dims_after_write(&var_key, &h5_key)
    }

    fn sync_grown_dims_after_write(&mut self, var_key: &str, h5_key: &str) -> Result<()> {
        // Sync any unlimited dimensions (plus their scale/coord and sibling vars)
        // that grew during this region write.
        let mut grown = Vec::new();
        if let (Some(updated_info), Some(dnames)) = (
            self.h5.dataset_info(h5_key).cloned(),
            self.var_dims.get(var_key).cloned(),
        ) {
            for (dname, &extent) in dnames.iter().zip(&updated_info.shape) {
                if let Some(dim) = self.dims.get_mut(dname) {
                    if dim.is_unlimited && extent > dim.size {
                        dim.size = extent;
                        grown.push(dim.clone());
                    }
                }
            }
        }
        let mut skip = BTreeSet::new();
        skip.insert(var_key.to_string());
        for dim in grown {
            if h5_key != dim.scale_path {
                self.extend_coord_or_scale(&dim, dim.size)?;
            }
            self.sync_sibling_unlimited_vars(&dim.name, dim.size, &skip, &dim.scale_path)?;
        }
        Ok(())
    }

    /// Add a brand-new variable to the existing NetCDF-4 file without moving or
    /// rewriting any existing variable's chunks.
    ///
    /// Existing dimension scales keep their stable object-header addresses so
    /// every existing `DIMENSION_LIST` pointer remains valid.
    pub fn add_variable<T: NcWriteType>(
        &mut self,
        spec: &AppendVariableSpec,
        values: &[T],
    ) -> Result<()> {
        if spec.dtype != T::nc_type() {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", spec.dtype),
                actual: format!("{:?}", T::nc_type()),
            });
        }
        let mut le_bytes = Vec::with_capacity(std::mem::size_of_val(values));
        T::write_slice_le(values, &mut le_bytes);
        self.add_variable_raw_le(spec, Some(&le_bytes))
    }

    /// Add a brand-new variable using raw native little-endian bytes (or `None`
    /// for lazy `no_fill` / fill-only allocation).
    pub fn add_variable_raw_le(
        &mut self,
        spec: &AppendVariableSpec,
        raw_le_bytes: Option<&[u8]>,
    ) -> Result<()> {
        self.add_variable_raw_le_with_options(spec, raw_le_bytes, &[], NcEndianness::Little)
    }

    /// Add a brand-new variable with arbitrary HDF5 filters and explicit
    /// on-disk byte order without rewriting existing variable chunks.
    pub fn add_variable_raw_le_with_options(
        &mut self,
        spec: &AppendVariableSpec,
        raw_le_bytes: Option<&[u8]>,
        extra_filters: &[H5FilterDesc],
        endianness: NcEndianness,
    ) -> Result<()> {
        self.add_variable_raw_le_with_deflate_profile(
            spec,
            raw_le_bytes,
            extra_filters,
            endianness,
            None,
        )
    }

    /// Return the default [`DeflateProfile`] configured on this appender.
    pub fn deflate_profile(&self) -> DeflateProfile {
        self.h5.deflate_profile()
    }

    /// Set the default [`DeflateProfile`] used for subsequent chunk writes.
    pub fn set_deflate_profile(&mut self, profile: DeflateProfile) {
        self.h5.set_deflate_profile(profile);
    }

    /// Override the [`DeflateProfile`] used for an existing variable.
    pub fn set_variable_deflate_profile(
        &mut self,
        name: &str,
        profile: DeflateProfile,
    ) -> Result<()> {
        let var_key = validate_path_name(name.to_string(), "variable")?;
        let h5_path = self.var_h5_paths.get(&var_key).ok_or_else(|| {
            Error::InvalidDefinition(format!("variable '{var_key}' does not exist"))
        })?;
        self.h5.set_dataset_deflate_profile(h5_path, profile);
        Ok(())
    }

    /// Add a brand-new variable with arbitrary HDF5 filters, explicit on-disk
    /// byte order, and optional per-variable [`DeflateProfile`] override.
    pub fn add_variable_raw_le_with_deflate_profile(
        &mut self,
        spec: &AppendVariableSpec,
        raw_le_bytes: Option<&[u8]>,
        extra_filters: &[H5FilterDesc],
        endianness: NcEndianness,
        deflate_profile: Option<DeflateProfile>,
    ) -> Result<()> {
        self.add_variable_raw_le_with_auto_chunk(
            spec,
            raw_le_bytes,
            extra_filters,
            endianness,
            deflate_profile,
            false,
        )
    }

    /// Add a brand-new variable with explicit control over deferred auto-chunking.
    ///
    /// When `auto_chunk` is `true` and `raw_le_bytes` is `None`, non-empty
    /// fixed-dimension unfiltered variables without explicit chunking select
    /// chunked layout via [`chunking::choose_chunk_shape`] instead of eagerly
    /// allocating a full contiguous backing buffer upfront.
    pub fn add_variable_raw_le_with_auto_chunk(
        &mut self,
        spec: &AppendVariableSpec,
        raw_le_bytes: Option<&[u8]>,
        extra_filters: &[H5FilterDesc],
        endianness: NcEndianness,
        deflate_profile: Option<DeflateProfile>,
        auto_chunk: bool,
    ) -> Result<()> {
        let var_key = validate_path_name(spec.name.clone(), "variable")?;
        if self.var_dims.contains_key(&var_key) {
            return Err(Error::InvalidDefinition(format!(
                "variable '{var_key}' already exists"
            )));
        }

        let mut shape = Vec::with_capacity(spec.dim_names.len());
        let mut has_unlimited = false;
        let mut scale_addrs = BTreeMap::new();
        let mut resolved_dims = Vec::with_capacity(spec.dim_names.len());
        for raw_dname in &spec.dim_names {
            let dkey = raw_dname.trim_matches('/');
            let dim = self
                .dims
                .get(dkey)
                .ok_or_else(|| Error::InvalidDefinition(format!("dimension '{dkey}' not found")))?;
            shape.push(dim.size);
            if dim.is_unlimited {
                has_unlimited = true;
            }
            scale_addrs.insert(dim.scale_path.clone(), dim.scale_address);
            resolved_dims.push(dkey.to_string());
        }

        let target_order = nc_endianness_to_hdf5(endianness);
        let elem_size = nc4_hdf5_element_size(&spec.dtype)?;
        let has_filters = spec.shuffle
            || spec.deflate_level.is_some()
            || spec.fletcher32
            || !extra_filters.is_empty();
        let expected_elems = checked_shape_elements(&shape, "new variable element count")?;
        let eff_fill_time = spec.fill_time.unwrap_or(match spec.fill_mode {
            NcFillMode::NoFill => NcFillTime::Never,
            NcFillMode::Fill => NcFillTime::IfSet,
        });
        let fill_time = nc_fill_time_to_hdf5(eff_fill_time);
        let mut resolved_fill_le = spec.fill_value_le.clone();
        let mut resolved_fill_string: Option<String> = None;
        if spec.dtype == NcType::String && resolved_fill_le.is_some() {
            return Err(Error::InvalidDefinition(
                "NC_STRING _FillValue must be supplied as a scalar string attribute".into(),
            ));
        }
        for attr in &spec.attributes {
            if attr.name == FILL_VALUE_ATTR_NAME {
                if spec.dtype == NcType::String {
                    match &attr.value {
                        NcAttrValue::Strings(v) if v.len() == 1 => {
                            if v[0].as_bytes().contains(&0) {
                                return Err(Error::InvalidDefinition(
                                    "NC_STRING _FillValue cannot contain NUL bytes".into(),
                                ));
                            }
                            resolved_fill_string = Some(v[0].clone());
                        }
                        other => {
                            return Err(Error::TypeMismatch {
                                expected: "scalar String _FillValue".into(),
                                actual: format!("{other:?}"),
                            });
                        }
                    }
                } else {
                    let manual_bytes = fill_value_from_attr(&spec.dtype, &attr.value)?.hdf5_bytes;
                    if let Some(existing) = &resolved_fill_le {
                        if existing != &manual_bytes {
                            return Err(Error::InvalidDefinition(format!(
                                "variable '{var_key}' has conflicting fill_value and _FillValue attribute"
                            )));
                        }
                    } else {
                        resolved_fill_le = Some(manual_bytes);
                    }
                }
            }
        }
        let effective_fill_bytes = if let Some(fv) = resolved_fill_le {
            Some(swap_le_to_order(&spec.dtype, target_order, &fv)?.into_owned())
        } else if let Some(default_fv) = nc4_default_fill_bytes(&spec.dtype, eff_fill_time, None)? {
            Some(swap_le_to_order(&spec.dtype, target_order, &default_fv)?.into_owned())
        } else {
            None
        };
        let defer_chunked = auto_chunk
            && raw_le_bytes.is_none()
            && !has_unlimited
            && !has_filters
            && spec.chunk_shape.is_none()
            && !shape.is_empty()
            && !shape.contains(&0);
        let is_contiguous =
            !has_unlimited && !has_filters && spec.chunk_shape.is_none() && !defer_chunked;
        let ordered_raw = if raw_le_bytes.is_some() || (is_contiguous && !shape.contains(&0)) {
            let expected = require_usize(
                checked_mul_u64(
                    expected_elems,
                    u64::try_from(elem_size).unwrap_or(0),
                    "new variable byte size",
                )?,
                "new variable byte size",
            )?;
            if let Some(bytes) = raw_le_bytes {
                if bytes.len() != expected {
                    return Err(Error::DataLengthMismatch {
                        expected,
                        actual: bytes.len(),
                    });
                }
                Some(swap_le_to_order(&spec.dtype, target_order, bytes)?)
            } else {
                // Contiguous variables flushed in define mode before data is written
                // need backing storage allocated so subsequent region writes do not hit
                // `UNDEFINED_ADDRESS` (pre-populated with fill bytes when active).
                let mut buf = vec![0u8; expected];
                if let Some(ref fv) = effective_fill_bytes {
                    if !fv.is_empty() && fv.len() == elem_size {
                        for chunk in buf.chunks_exact_mut(elem_size) {
                            chunk.copy_from_slice(fv);
                        }
                    }
                }
                Some(Cow::Owned(buf))
            }
        } else {
            None
        };
        let ordered_raw_ref = ordered_raw.as_deref();
        let promote_coord_dim_id = if resolved_dims.len() == 1 && resolved_dims[0] == var_key {
            self.dims.get(&var_key).and_then(|dim| {
                let is_referenced = self
                    .var_dims
                    .values()
                    .any(|ds| ds.iter().any(|d| d == &var_key));
                (!dim.is_coordinate_var && !is_referenced).then_some(dim.dim_id)
            })
        } else {
            None
        };
        let h5_path = if promote_coord_dim_id.is_some() {
            var_key.clone()
        } else {
            self.resolve_non_coord_h5_path(&var_key)
        };
        let h5_dtype = nc_type_to_hdf5_with_order(&spec.dtype, target_order)?;
        let mut def =
            StreamingDatasetDef::new(&h5_path, h5_dtype, shape.clone()).fill_time(fill_time);
        if let Some(ref dt_path) = spec.committed_datatype {
            def = def.committed_datatype(dt_path.clone());
        }
        if let Some(fv) = effective_fill_bytes {
            def = def.fill_value(fv);
        }
        if has_unlimited {
            let max_shape: Vec<u64> = resolved_dims
                .iter()
                .map(|d| {
                    let dim = &self.dims[d];
                    if dim.is_unlimited {
                        H5_UNLIMITED
                    } else {
                        dim.size
                    }
                })
                .collect();
            def = def.max_shape(max_shape);
        }
        let is_unlim_flags: Vec<bool> = resolved_dims
            .iter()
            .map(|d| self.dims[d].is_unlimited)
            .collect();
        let dim_name_refs: Vec<&str> = resolved_dims.iter().map(String::as_str).collect();
        let chunk_shape = match &spec.chunk_shape {
            Some(cs) => Some(cs.clone()),
            None if has_unlimited || has_filters || defer_chunked => {
                Some(chunking::choose_chunk_shape(
                    &shape,
                    &is_unlim_flags,
                    &dim_name_refs,
                    elem_size,
                    &ChunkingConfig::default(),
                )?)
            }
            None => None,
        };
        if let Some(cs) = chunk_shape {
            def = def.chunked(cs);
        }
        for flt in crate::build_canonical_nc4_filters(
            spec.shuffle,
            spec.deflate_level,
            spec.fletcher32,
            extra_filters,
        ) {
            def = def.filter(flt);
        }
        def = def.deflate_profile_opt(deflate_profile);

        if let Some(dim_id) = promote_coord_dim_id {
            let dim_id_i32 = i32::try_from(dim_id).map_err(|_| {
                Error::InvalidDefinition("dimension id exceeds signed 32-bit range".into())
            })?;
            def = def
                .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
                .attribute(H5AttributeBuilder::fixed_string(
                    "NAME",
                    path_leaf_name(&var_key),
                ))
                .attribute(
                    H5AttributeBuilder::scalar("_Netcdf4Dimid", dim_id_i32)
                        .map_err(hdf5_error_to_unsupported)?,
                );
            scale_addrs.clear();
        } else if resolved_dims.is_empty() {
            def = def.attribute(crate::empty_dimension_list_attribute());
        } else {
            def = def.attribute(self.dimension_list_attribute(&resolved_dims));
            if h5_path != var_key {
                def = def.attribute(self.coordinates_attribute(&resolved_dims)?);
            }
        }
        for attr in &spec.attributes {
            def = def.attribute(nc_attr_to_hdf5(attr)?);
        }

        if promote_coord_dim_id.is_some() {
            self.h5
                .remove_dataset_link(&var_key)
                .map_err(hdf5_error_to_unsupported)?;
        }
        let var_addr = self
            .h5
            .add_dataset(&def, ordered_raw_ref, &scale_addrs)
            .map_err(hdf5_error_to_unsupported)?;
        if promote_coord_dim_id.is_some() {
            if let Some(dim) = self.dims.get_mut(&var_key) {
                dim.scale_path = var_key.clone();
                dim.scale_address = var_addr;
                dim.is_coordinate_var = true;
            }
        } else {
            for (dim_idx, dkey) in resolved_dims.iter().enumerate() {
                let scale_path = self.dims[dkey].scale_path.clone();
                if h5_path == scale_path {
                    continue;
                }
                let dim_index_u32 = u32::try_from(dim_idx).map_err(|_| {
                    Error::InvalidDefinition("dimension index exceeds u32 capacity".into())
                })?;
                self.h5
                    .append_reference_list_entry(&scale_path, var_addr, dim_index_u32)
                    .map_err(hdf5_error_to_unsupported)?;
            }
        }
        self.var_h5_paths.insert(var_key.clone(), h5_path);
        self.var_dims.insert(var_key.clone(), resolved_dims);
        if spec.dtype == NcType::String
            && eff_fill_time != NcFillTime::Never
            && raw_le_bytes.is_none()
            && !shape.contains(&0)
            && expected_elems > 0
        {
            if let Some(fill_str) = resolved_fill_string {
                let count = require_usize(expected_elems, "new string variable fill count")?;
                let fill_vals = vec![fill_str; count];
                let zeros = vec![0u64; shape.len()];
                self.write_string_region(&var_key, &zeros, &shape, &fill_vals)?;
            }
        }
        Ok(())
    }

    fn extend_coord_or_scale(&mut self, dim: &DiscoveredDimension, new_size: u64) -> Result<()> {
        if !dim.is_coordinate_var {
            let Some(info) = self.h5.dataset_info(&dim.scale_path) else {
                return Err(Error::InvalidDefinition(format!(
                    "dimension scale '{}' not found",
                    dim.scale_path
                )));
            };
            let old_len = info.shape.first().copied().unwrap_or(0);
            if new_size <= old_len {
                return Ok(());
            }
            return self
                .h5
                .extend_dataset_shape(&dim.scale_path, &[new_size])
                .map_err(hdf5_error_to_unsupported);
        }
        let Some(info) = self.h5.dataset_info(&dim.scale_path).cloned() else {
            return Err(Error::InvalidDefinition(format!(
                "coordinate variable '{}' not found",
                dim.scale_path
            )));
        };
        let old_len = info.shape.first().copied().unwrap_or(0);
        if new_size <= old_len {
            return Ok(());
        }
        if info.fill_value.is_some() || info.fill_time == H5FillTime::Never {
            return self
                .h5
                .extend_unlimited_zeros(&dim.scale_path, new_size)
                .map_err(hdf5_error_to_unsupported);
        }
        if let Some(fill_pat) = default_native_fill_for_h5_dtype(&info.datatype) {
            let add_elems = require_usize(new_size - old_len, "coordinate extension")?;
            let fill_buf = repeat_fill_pattern(add_elems, &fill_pat);
            return self
                .h5
                .write_slab(
                    &dim.scale_path,
                    &[old_len],
                    &[new_size - old_len],
                    &fill_buf,
                )
                .map_err(hdf5_error_to_unsupported);
        }
        self.h5
            .extend_unlimited_zeros(&dim.scale_path, new_size)
            .map_err(hdf5_error_to_unsupported)
    }

    fn sync_sibling_unlimited_vars(
        &mut self,
        dim_key: &str,
        new_size: u64,
        written_vars: &BTreeSet<String>,
        scale_path: &str,
    ) -> Result<()> {
        let siblings: Vec<(String, Vec<usize>)> = self
            .var_dims
            .iter()
            .filter_map(|(vkey, dnames)| {
                if written_vars.contains(vkey) || vkey == scale_path {
                    return None;
                }
                let axes: Vec<usize> = dnames
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, d)| (d == dim_key).then_some(idx))
                    .collect();
                (!axes.is_empty()).then(|| (vkey.clone(), axes))
            })
            .collect();

        for (sib_key, axes) in siblings {
            let h5_key = self.h5_path_for(&sib_key).to_string();
            let Some(info) = self.h5.dataset_info(&h5_key).cloned() else {
                continue;
            };
            let mut target_shape = info.shape.clone();
            let mut grew = false;
            for &axis in &axes {
                if axis < target_shape.len() && target_shape[axis] < new_size {
                    target_shape[axis] = new_size;
                    grew = true;
                }
            }
            if !grew {
                continue;
            }
            let needs_explicit_fill = info.fill_value.is_none()
                && info.fill_time != H5FillTime::Never
                && !target_shape.contains(&0);
            if needs_explicit_fill {
                if let Some(fill_pat) = default_native_fill_for_h5_dtype(&info.datatype) {
                    let mut cur_shape = info.shape.clone();
                    for &axis in &axes {
                        let old_dim = cur_shape[axis];
                        if old_dim >= new_size {
                            continue;
                        }
                        let mut origin = vec![0u64; cur_shape.len()];
                        origin[axis] = old_dim;
                        let mut slab_shape = cur_shape.clone();
                        slab_shape[axis] = new_size - old_dim;
                        if slab_shape.contains(&0) {
                            cur_shape[axis] = new_size;
                            continue;
                        }
                        let elems = require_usize(
                            checked_shape_elements(&slab_shape, "sibling fill elements")?,
                            "sibling fill elements",
                        )?;
                        let fill_buf = repeat_fill_pattern(elems, &fill_pat);
                        self.h5
                            .write_slab(&h5_key, &origin, &slab_shape, &fill_buf)
                            .map_err(hdf5_error_to_unsupported)?;
                        cur_shape[axis] = new_size;
                    }
                    if cur_shape != info.shape {
                        self.h5
                            .extend_dataset_shape(&h5_key, &cur_shape)
                            .map_err(hdf5_error_to_unsupported)?;
                    }
                    continue;
                }
            }
            self.h5
                .extend_dataset_shape(&h5_key, &target_shape)
                .map_err(hdf5_error_to_unsupported)?;
        }
        Ok(())
    }

    /// Create a group (and any missing parent groups) in place without
    /// rewriting existing variable chunks.
    pub fn create_group(&mut self, path: &str) -> Result<()> {
        self.h5
            .create_group(path)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Add an explicit HDF5 hard, soft, or external link in place.
    pub fn add_link(&mut self, link: &hdf5_writer::LinkBuilder) -> Result<()> {
        let translated;
        let effective = match link {
            hdf5_writer::LinkBuilder::Hard {
                link_path,
                target_path,
            } => {
                let tkey = target_path.trim_matches('/');
                let mapped_target = self
                    .var_h5_paths
                    .get(tkey)
                    .map(String::as_str)
                    .unwrap_or(tkey);
                translated = hdf5_writer::LinkBuilder::hard(link_path, mapped_target);
                &translated
            }
            other => other,
        };
        self.h5
            .add_link(effective)
            .map_err(hdf5_error_to_unsupported)
    }

    /// Resize a chunked variable in place (grow or shrink within `max_shape`),
    /// recomputing affected dimension extents across referencing variables and
    /// syncing hidden dimension scales so reopened readers observe the new shape.
    pub fn resize_dataset_shape(&mut self, name: &str, new_shape: &[u64]) -> Result<()> {
        let var_key = validate_path_name(name.to_string(), "variable")?;
        let h5_key = self.h5_path_for(&var_key).to_string();
        let dnames =
            self.var_dims.get(&var_key).cloned().ok_or_else(|| {
                Error::InvalidDefinition(format!("variable '{var_key}' not found"))
            })?;
        self.h5
            .resize_dataset_shape(&h5_key, new_shape)
            .map_err(hdf5_error_to_unsupported)?;
        let mut seen_dims = BTreeSet::new();
        for dname in dnames {
            if !seen_dims.insert(dname.clone()) {
                continue;
            }
            let mut max_extent: Option<u64> = None;
            for (vkey, vdnames) in &self.var_dims {
                let vh5 = self.h5_path_for(vkey);
                let Some(info) = self.h5.dataset_info(vh5) else {
                    continue;
                };
                for (axis, vd) in vdnames.iter().enumerate() {
                    if vd == &dname {
                        if let Some(&ext) = info.shape.get(axis) {
                            max_extent = Some(max_extent.map_or(ext, |m| m.max(ext)));
                        }
                    }
                }
            }
            let Some(new_dim) = max_extent else {
                continue;
            };
            let scale_info = if let Some(dim) = self.dims.get_mut(&dname) {
                dim.size = new_dim;
                (!dim.is_coordinate_var).then(|| dim.scale_path.clone())
            } else {
                None
            };
            if let Some(scale_path) = scale_info {
                if scale_path != h5_key {
                    let cur_scale_size = self
                        .h5
                        .dataset_info(&scale_path)
                        .and_then(|i| i.shape.first().copied());
                    if cur_scale_size != Some(new_dim) {
                        self.h5
                            .resize_dataset_shape(&scale_path, &[new_dim])
                            .map_err(hdf5_error_to_unsupported)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Add a brand-new NetCDF-4 dimension-only scale dataset in place without
    /// rewriting existing variables or chunks.
    pub fn add_dimension(&mut self, name: &str, size: u64, is_unlimited: bool) -> Result<()> {
        let dim_key = validate_path_name(name.to_string(), "dimension")?;
        if self.dims.contains_key(&dim_key) {
            return Err(Error::InvalidDefinition(format!(
                "dimension '{dim_key}' already exists"
            )));
        }
        let next_id = self
            .dims
            .values()
            .map(|d| d.dim_id)
            .max()
            .map_or(0, |m| m.saturating_add(1));
        let dim_id_i32 = i32::try_from(next_id).map_err(|_| {
            Error::InvalidDefinition("dimension id exceeds signed 32-bit range".into())
        })?;
        let def =
            crate::streaming::hidden_dimension_scale_def(&dim_key, size, dim_id_i32, is_unlimited)?;
        self.relocate_non_coord_var_at(&dim_key)?;
        let addr = self
            .h5
            .add_dataset(&def, None, &BTreeMap::new())
            .map_err(hdf5_error_to_unsupported)?;
        self.dims.insert(
            dim_key.clone(),
            DiscoveredDimension {
                name: dim_key.clone(),
                dim_id: next_id,
                size,
                is_unlimited,
                scale_path: dim_key,
                scale_address: addr,
                is_coordinate_var: false,
            },
        );
        Ok(())
    }

    fn non_coord_h5_path(logical_path: &str) -> String {
        let parent = parent_group_path(logical_path);
        let leaf = path_leaf_name(logical_path);
        match parent {
            Some(p) => format!("{p}/{NON_COORD_PREPEND}{leaf}"),
            None => format!("{NON_COORD_PREPEND}{leaf}"),
        }
    }

    fn resolve_non_coord_h5_path(&self, logical_path: &str) -> String {
        let parent = parent_group_path(logical_path);
        let leaf = path_leaf_name(logical_path);
        let collides_with_hidden_scale = self.dims.values().any(|d| {
            !d.is_coordinate_var
                && parent_group_path(&d.scale_path) == parent
                && path_leaf_name(&d.scale_path) == leaf
        });
        if collides_with_hidden_scale {
            Self::non_coord_h5_path(logical_path)
        } else {
            logical_path.to_string()
        }
    }

    fn dimension_list_attribute(&self, dnames: &[String]) -> H5AttributeBuilder {
        let target_refs: Vec<Vec<String>> = dnames
            .iter()
            .map(|d| vec![self.dims[d].scale_path.clone()])
            .collect();
        H5AttributeBuilder::vlen_object_references("DIMENSION_LIST", target_refs)
    }

    fn coordinates_attribute(&self, dnames: &[String]) -> Result<H5AttributeBuilder> {
        let dim_ids: Vec<crate::DimensionId> = dnames
            .iter()
            .map(|d| crate::DimensionId(self.dims[d].dim_id as usize))
            .collect();
        crate::nc4_coordinates_attribute(&dim_ids)
    }

    fn is_var_coordinate_scale(&self, var_key: &str) -> bool {
        self.dims.get(var_key).is_some_and(|d| {
            d.is_coordinate_var
                && self
                    .var_h5_paths
                    .get(var_key)
                    .is_some_and(|p| p == &d.scale_path)
        })
    }

    fn sync_non_coord_coordinates_attr(&mut self, var_key: &str, h5_path: &str) -> Result<()> {
        if h5_path == var_key {
            return Ok(());
        }
        let Some(dnames) = self.var_dims.get(var_key) else {
            return Ok(());
        };
        if dnames.is_empty() {
            return Ok(());
        }
        let coords_attr = self.coordinates_attribute(dnames)?;
        self.h5
            .set_attribute(h5_path, &coords_attr)
            .map_err(hdf5_error_to_unsupported)
    }

    fn relocate_non_coord_var_at(&mut self, target_h5: &str) -> Result<()> {
        let Some(var_key) = self
            .var_h5_paths
            .iter()
            .find_map(|(vk, h5)| (h5 == target_h5).then(|| vk.clone()))
        else {
            return Ok(());
        };
        let relocated_h5 = Self::non_coord_h5_path(target_h5);
        self.h5
            .rename_link(target_h5, &relocated_h5)
            .map_err(hdf5_error_to_unsupported)?;
        self.var_h5_paths
            .insert(var_key.clone(), relocated_h5.clone());
        self.sync_non_coord_coordinates_attr(&var_key, &relocated_h5)
    }

    /// Flush all metadata/EOF updates and return the underlying file.
    pub fn finish(self) -> Result<F> {
        self.h5.finish().map_err(hdf5_error_to_unsupported)
    }

    /// Flush changes and verify superblock, object-header, and Fletcher-32
    /// checksums before returning `F`.
    pub fn finish_verified(self) -> Result<F>
    where
        F: Send + 'static,
    {
        self.h5.finish_verified().map_err(hdf5_error_to_unsupported)
    }
}

fn h5_datatype_byte_order(dt: &H5Datatype) -> H5ByteOrder {
    match dt {
        H5Datatype::FixedPoint { byte_order, .. }
        | H5Datatype::FloatingPoint { byte_order, .. }
        | H5Datatype::BFloat16 { byte_order }
        | H5Datatype::Complex { byte_order, .. } => *byte_order,
        H5Datatype::Enum { base, .. }
        | H5Datatype::VarLen { base, .. }
        | H5Datatype::Array { base, .. } => h5_datatype_byte_order(base),
        H5Datatype::Compound { fields, .. } => {
            fields.first().map_or(H5ByteOrder::LittleEndian, |f| {
                h5_datatype_byte_order(&f.datatype)
            })
        }
        _ => H5ByteOrder::LittleEndian,
    }
}

fn validate_appender_dtype_and_order(
    dtype: &NcType,
    info: &ExistingDatasetInfo,
) -> Result<H5ByteOrder> {
    let target_order = h5_datatype_byte_order(&info.datatype);
    let expected = nc_type_to_hdf5_with_order(dtype, target_order)?;
    if expected != info.datatype {
        return Err(Error::TypeMismatch {
            expected: format!("{:?}", info.datatype),
            actual: format!("{dtype:?}"),
        });
    }
    Ok(target_order)
}

fn swap_le_to_order<'a>(
    dtype: &NcType,
    order: H5ByteOrder,
    bytes: &'a [u8],
) -> Result<Cow<'a, [u8]>> {
    crate::swap_nc4_le_to_order(dtype, order, bytes)
}

fn decode_enum_member_value(
    base: &NcType,
    raw: &[u8],
    order: H5ByteOrder,
) -> Option<NcIntegerValue> {
    let mut buf = raw.to_vec();
    if order == H5ByteOrder::BigEndian {
        buf.reverse();
    }
    match (base, buf.as_slice()) {
        (NcType::Byte, [b]) => Some(NcIntegerValue::I8(i8::from_le_bytes([*b]))),
        (NcType::UByte, [b]) => Some(NcIntegerValue::U8(*b)),
        (NcType::Short, b) => Some(NcIntegerValue::I16(i16::from_le_bytes(b.try_into().ok()?))),
        (NcType::UShort, b) => Some(NcIntegerValue::U16(u16::from_le_bytes(b.try_into().ok()?))),
        (NcType::Int, b) => Some(NcIntegerValue::I32(i32::from_le_bytes(b.try_into().ok()?))),
        (NcType::UInt, b) => Some(NcIntegerValue::U32(u32::from_le_bytes(b.try_into().ok()?))),
        (NcType::Int64, b) => Some(NcIntegerValue::I64(i64::from_le_bytes(b.try_into().ok()?))),
        (NcType::UInt64, b) => Some(NcIntegerValue::U64(u64::from_le_bytes(b.try_into().ok()?))),
        _ => None,
    }
}

fn hdf5_datatype_to_nc_type(dt: &H5Datatype) -> Option<NcType> {
    match dt {
        H5Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => Some(NcType::Byte),
        H5Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => Some(NcType::UByte),
        H5Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => Some(NcType::Short),
        H5Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => Some(NcType::UShort),
        H5Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => Some(NcType::Int),
        H5Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => Some(NcType::UInt),
        H5Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => Some(NcType::Int64),
        H5Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => Some(NcType::UInt64),
        H5Datatype::FloatingPoint { size: 4, .. } => Some(NcType::Float),
        H5Datatype::FloatingPoint { size: 8, .. } => Some(NcType::Double),
        H5Datatype::String {
            size: H5StringSize::Fixed(1),
            ..
        } => Some(NcType::Char),
        H5Datatype::String {
            size: H5StringSize::Variable,
            ..
        } => Some(NcType::String),
        H5Datatype::Opaque { size, tag } => Some(NcType::Opaque {
            size: *size,
            tag: tag.clone(),
        }),
        H5Datatype::VarLen {
            kind: H5VarLenKind::String,
            ..
        } => Some(NcType::String),
        H5Datatype::VarLen {
            kind: H5VarLenKind::Sequence,
            base,
            ..
        } => Some(NcType::VLen {
            base: Box::new(hdf5_datatype_to_nc_type(base)?),
        }),
        H5Datatype::Enum { base, members } => {
            let nc_base = hdf5_datatype_to_nc_type(base)?;
            let order = h5_datatype_byte_order(base);
            let mut nc_members = Vec::with_capacity(members.len());
            for m in members {
                nc_members.push(NcEnumMember {
                    name: m.name.clone(),
                    value: decode_enum_member_value(&nc_base, &m.value, order)?,
                });
            }
            Some(NcType::Enum {
                base: Box::new(nc_base),
                members: nc_members,
            })
        }
        H5Datatype::Compound { size, fields } => {
            let mut nc_fields = Vec::with_capacity(fields.len());
            for f in fields {
                nc_fields.push(NcCompoundField {
                    name: f.name.clone(),
                    offset: u64::from(f.byte_offset),
                    dtype: hdf5_datatype_to_nc_type(&f.datatype)?,
                });
            }
            Some(NcType::Compound {
                size: *size,
                fields: nc_fields,
            })
        }
        H5Datatype::Array { base, dims } => Some(NcType::Array {
            base: Box::new(hdf5_datatype_to_nc_type(base)?),
            dims: dims.clone(),
        }),
        _ => None,
    }
}

fn default_native_fill_for_h5_dtype(dtype: &H5Datatype) -> Option<Vec<u8>> {
    let mut bytes = match dtype {
        H5Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => vec![NC_FILL_BYTE as u8],
        H5Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => vec![NC_FILL_UBYTE],
        H5Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => NC_FILL_SHORT.to_le_bytes().to_vec(),
        H5Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => NC_FILL_USHORT.to_le_bytes().to_vec(),
        H5Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => NC_FILL_INT.to_le_bytes().to_vec(),
        H5Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => NC_FILL_UINT.to_le_bytes().to_vec(),
        H5Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => NC_FILL_INT64.to_le_bytes().to_vec(),
        H5Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => NC_FILL_UINT64.to_le_bytes().to_vec(),
        H5Datatype::FloatingPoint { size: 4, .. } => NC_FILL_FLOAT.to_le_bytes().to_vec(),
        H5Datatype::FloatingPoint { size: 8, .. } => NC_FILL_DOUBLE.to_le_bytes().to_vec(),
        H5Datatype::String {
            size: H5StringSize::Fixed(1),
            ..
        } => vec![NC_FILL_CHAR],
        _ => return None,
    };
    if h5_datatype_byte_order(dtype) == H5ByteOrder::BigEndian && bytes.len() > 1 {
        bytes.reverse();
    }
    Some(bytes)
}

fn repeat_fill_pattern(elem_count: usize, pattern: &[u8]) -> Vec<u8> {
    let total = elem_count.saturating_mul(pattern.len());
    if total == 0 {
        return Vec::new();
    }
    if pattern.len() == 1 {
        return vec![pattern[0]; total];
    }
    let mut out = vec![0u8; total];
    crate::fill_slice_repeating(&mut out, pattern);
    out
}

fn strip_non_coord_prefix(path: &str) -> String {
    let leaf = path_leaf_name(path);
    if let Some(stripped) = leaf.strip_prefix(NON_COORD_PREPEND) {
        if !stripped.is_empty() {
            return match parent_group_path(path) {
                Some(parent) => format!("{parent}/{stripped}"),
                None => stripped.to_string(),
            };
        }
    }
    path.to_string()
}

fn resolve_coord_dim_id(
    group_path: Option<&str>,
    id: u32,
    scoped_dim_by_id: &BTreeMap<String, BTreeMap<u32, String>>,
) -> Option<String> {
    let mut cur = group_path;
    loop {
        let key = cur.unwrap_or("");
        if let Some(name) = scoped_dim_by_id.get(key).and_then(|m| m.get(&id)) {
            return Some(name.clone());
        }
        cur = parent_group_path(cur?);
    }
}

fn is_dimension_scale(info: &ExistingDatasetInfo) -> bool {
    info.attribute("CLASS")
        .is_some_and(|a| a.raw_data.starts_with(b"DIMENSION_SCALE"))
}
