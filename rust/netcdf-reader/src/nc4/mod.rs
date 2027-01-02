//! NetCDF-4 (HDF5-backed) format support.
//!
//! This module maps the HDF5 data model to the NetCDF data model:
//! - HDF5 groups become NetCDF groups
//! - HDF5 datasets become NetCDF variables
//! - HDF5 attributes become NetCDF attributes
//! - Dimensions are reconstructed from `DIMENSION_LIST` and `_Netcdf4Dimid` attributes
//!
//! Requires the `netcdf4` feature (enabled by default).

pub mod attributes;
pub mod dimensions;
pub mod groups;
pub mod slice_into;
pub mod types;
pub mod variables;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use hdf5_reader::datatype_api::H5Type;
use hdf5_reader::storage::DynStorage;
use hdf5_reader::Hdf5File;
use ndarray::ArrayD;
#[cfg(feature = "rayon")]
use netcdf_parallel::ThreadPool;

use crate::classic::variable::{
    decode_char_bytes_by_shape, decode_char_variable_strings, split_char_bytes_by_shape,
};
use crate::error::{Error, Result};
use crate::types::{NcGroup, NcType};

/// Dispatch on `NcType` to read data and promote to `f64`.
///
/// `$dtype` must be an expression of type `&NcType`.
/// `$read_expr` is a macro-like callback: for each numeric type `$T`,
/// the macro evaluates `$read_expr` with `$T` substituted in.
///
/// Usage:
/// ```ignore
/// dispatch_read_as_f64!(&var.dtype, |$T| dataset.read_array::<$T>())
/// ```
macro_rules! dispatch_read_as_float {
    ($dtype:expr, $out:ty, |$T:ident| $read_expr:expr) => {{
        use crate::types::NcType;
        match $dtype {
            NcType::Byte => {
                type $T = i8;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::Short => {
                type $T = i16;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::Int => {
                type $T = i32;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::Float => {
                type $T = f32;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::Double => {
                type $T = f64;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::UByte => {
                type $T = u8;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::UShort => {
                type $T = u16;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::UInt => {
                type $T = u32;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::Int64 => {
                type $T = i64;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            NcType::UInt64 => {
                type $T = u64;
                let arr = $read_expr?;
                Ok(arr.mapv(|v| v as $out))
            }
            other => Err(Error::TypeMismatch {
                expected: "numeric type".to_string(),
                actual: format!("{:?}", other),
            }),
        }
    }};
}

/// True when an HDF5 file carries none of NetCDF-4's markers: no `_NCProperties` root
/// attribute and no dimension-scale dataset anywhere in the group tree.
fn is_plain_hdf5(hdf5: &Hdf5File) -> bool {
    let Ok(root) = hdf5.root_group() else {
        return false;
    };
    if root.has_attribute("_NCProperties").unwrap_or(false) {
        return false;
    }
    let mut visited = std::collections::HashSet::new();
    match group_tree_has_dimension_scale(&root, &mut visited, 0) {
        Ok(found) => !found,
        Err(_) => false,
    }
}

fn group_tree_has_dimension_scale(
    group: &hdf5_reader::group::Group,
    visited: &mut std::collections::HashSet<(usize, u64)>,
    depth: usize,
) -> Result<bool> {
    if depth > groups::MAX_GROUP_DEPTH {
        return Err(Error::InvalidData("NetCDF group nesting exceeds 64".into()));
    }
    if !visited.insert((groups::storage_id(group), group.address())) {
        return Ok(false);
    }
    let (children, datasets) = group.members()?;
    if datasets.iter().any(dimensions::is_dimension_scale) {
        return Ok(true);
    }
    for child in &children {
        if group_tree_has_dimension_scale(child, visited, depth + 1)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Cached lookup index populated during the single-pass metadata scan.
struct Nc4DatasetIndex {
    non_coord_paths: HashMap<String, String>,
    dim_only_scale_paths: HashSet<String>,
    unlimited_shapes: HashMap<String, Vec<u64>>,
    storage_by_path: HashMap<String, crate::types::NcVariableStorageMeta>,
    committed_types_by_group: HashMap<String, Vec<(String, NcType)>>,
}

impl Nc4DatasetIndex {
    fn from_scan(
        non_coord_paths: HashMap<String, String>,
        dim_only_scale_paths: HashSet<String>,
        storage_by_path: HashMap<String, crate::types::NcVariableStorageMeta>,
        committed_types_by_group: HashMap<String, Vec<(String, NcType)>>,
        root: &NcGroup,
    ) -> Self {
        let mut unlimited_shapes = HashMap::new();
        collect_unlimited_shapes(root, "", &mut unlimited_shapes);
        Self {
            non_coord_paths,
            dim_only_scale_paths,
            unlimited_shapes,
            storage_by_path,
            committed_types_by_group,
        }
    }
}

fn collect_unlimited_shapes(group: &NcGroup, prefix: &str, out: &mut HashMap<String, Vec<u64>>) {
    for var in &group.variables {
        if var.is_record_var {
            let key = if prefix.is_empty() {
                var.name.clone()
            } else {
                format!("{prefix}/{}", var.name)
            };
            out.insert(key, var.shape());
        }
    }
    for child in &group.groups {
        let child_prefix = if prefix.is_empty() {
            child.name.clone()
        } else {
            format!("{prefix}/{}", child.name)
        };
        collect_unlimited_shapes(child, &child_prefix, out);
    }
}

/// An opened NetCDF-4 file (backed by HDF5).
pub struct Nc4File {
    pub(crate) hdf5: Hdf5File,
    metadata_mode: crate::NcMetadataMode,
    phony_dims: Option<crate::types::PhonyDimsMode>,
    is_plain_hdf5: bool,
    is_classic_model: bool,
    pending_scan: Mutex<Option<groups::FileMetadataScan>>,
    light_metadata_tree: OnceLock<NcGroup>,
    metadata_tree: OnceLock<NcGroup>,
    dataset_index: OnceLock<Nc4DatasetIndex>,
    resolved_datasets: Mutex<HashMap<String, Option<String>>>,
    committed_types_cache: Mutex<HashMap<String, Vec<(String, NcType)>>>,
}

impl Nc4File {
    pub(crate) fn from_hdf5(
        hdf5: Hdf5File,
        metadata_mode: crate::NcMetadataMode,
        phony_dims: Option<crate::types::PhonyDimsMode>,
    ) -> Result<Self> {
        // NetCDF-4 files carry `_NCProperties` at root so we avoid any full-tree
        // scan during open. Only files lacking `_NCProperties` perform one
        // single-pass scan here, which is retained for `root_group()` so no
        // second HDF5 tree traversal occurs. Both `_NCProperties` and
        // `_nc3_strict` are checked via `Group::has_attribute` without decoding
        // all root-group attributes.
        let (has_nc_props, is_classic_model) = match hdf5.root_group() {
            Ok(root) => {
                let nc_props = match root.has_attribute("_NCProperties") {
                    Ok(v) => v,
                    Err(err) if err.is_resource_limit() => return Err(err.into()),
                    Err(_) => false,
                };
                let nc3_strict = match root.has_attribute("_nc3_strict") {
                    Ok(v) => v,
                    Err(err) if err.is_resource_limit() => return Err(err.into()),
                    Err(_) => false,
                };
                (nc_props, nc3_strict)
            }
            Err(_) => (false, false),
        };
        let (plain_hdf5, pending_scan) = if has_nc_props {
            (false, None)
        } else {
            match groups::scan_file_metadata(&hdf5) {
                Ok(scan) => (!scan.has_dimension_scale, Some(scan)),
                Err(err) if err.is_resource_limit() => return Err(err),
                Err(_) => (false, None),
            }
        };
        let metadata_mode = if metadata_mode == crate::NcMetadataMode::Strict && plain_hdf5 {
            crate::NcMetadataMode::Lossy
        } else {
            metadata_mode
        };
        Ok(Nc4File {
            hdf5,
            metadata_mode,
            phony_dims,
            is_plain_hdf5: plain_hdf5,
            is_classic_model,
            pending_scan: Mutex::new(pending_scan),
            light_metadata_tree: OnceLock::new(),
            metadata_tree: OnceLock::new(),
            dataset_index: OnceLock::new(),
            resolved_datasets: Mutex::new(HashMap::new()),
            committed_types_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Open a NetCDF-4 file from disk.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_options(path, crate::NcOpenOptions::default())
    }

    /// Open a NetCDF-4 file from disk with custom options.
    pub fn open_with_options(path: &Path, options: crate::NcOpenOptions) -> Result<Self> {
        let metadata_mode = options.metadata_mode;
        let phony_dims = options.phony_dims;
        let storage_mode = crate::to_hdf5_storage_mode(options.storage_mode);
        let hdf5 = Hdf5File::open_with_storage_mode(path, storage_mode, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode, phony_dims)
    }

    /// Open a NetCDF-4 file by adopting an already-opened [`std::fs::File`] without reopening.
    pub fn open_from_file(
        file: std::fs::File,
        path: Option<&Path>,
        options: crate::NcOpenOptions,
    ) -> Result<Self> {
        let metadata_mode = options.metadata_mode;
        let phony_dims = options.phony_dims;
        let storage_mode = crate::to_hdf5_storage_mode(options.storage_mode);
        let hdf5 = Hdf5File::open_from_file(file, path, storage_mode, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode, phony_dims)
    }

    /// Classified filesystem kind backing this file, if opened from disk.
    pub fn filesystem_kind(&self) -> io_guard::FilesystemKind {
        self.hdf5.filesystem_kind()
    }

    /// Classified physical or archival storage medium backing this file.
    pub fn storage_medium(&self) -> io_guard::StorageMedium {
        self.hdf5.storage_medium()
    }

    /// Cached OS hint indicating whether the backing block device is rotational.
    pub fn is_rotational_device(&self) -> Option<bool> {
        self.hdf5.is_rotational_device()
    }

    /// Resolved storage backend label (`"file"`, `"mmap"`, `"block_cache"`, `"bytes"`, ...).
    pub fn storage_kind(&self) -> &'static str {
        self.hdf5.storage_kind()
    }

    /// Active advisory file-locking mode for this file handle.
    pub fn file_locking_mode(&self) -> io_guard::FileLockingMode {
        self.hdf5.file_locking_mode()
    }

    /// Return the HDF5 file-space page size when paged aggregation is active.
    pub fn file_space_page_size(&self) -> Option<u64> {
        self.hdf5.file_space_page_size()
    }

    /// Open a NetCDF-4 file from in-memory bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Self::from_bytes_with_options(data, crate::NcOpenOptions::default())
    }

    /// Open a NetCDF-4 file from in-memory bytes with custom options.
    pub fn from_bytes_with_options(data: &[u8], options: crate::NcOpenOptions) -> Result<Self> {
        let metadata_mode = options.metadata_mode;
        let phony_dims = options.phony_dims;
        let hdf5 = Hdf5File::from_bytes_with_options(data, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode, phony_dims)
    }

    /// Open a NetCDF-4 file from a custom random-access storage backend.
    pub fn from_storage(storage: DynStorage) -> Result<Self> {
        Self::from_storage_with_options(storage, crate::NcOpenOptions::default())
    }

    /// Open a NetCDF-4 file from a custom random-access storage backend with custom options.
    pub fn from_storage_with_options(
        storage: DynStorage,
        options: crate::NcOpenOptions,
    ) -> Result<Self> {
        let metadata_mode = options.metadata_mode;
        let phony_dims = options.phony_dims;
        let hdf5 = Hdf5File::from_storage_with_options(storage, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode, phony_dims)
    }

    fn init_tree_from_scan(&self, include_var_attrs: bool) -> Result<NcGroup> {
        let scan = match self
            .pending_scan
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            Some(existing) => existing,
            None => groups::scan_file_metadata(&self.hdf5)?,
        };
        let (tree, storage_by_path) = groups::build_root_group_from_scan_with_options(
            &scan.root,
            self.metadata_mode,
            !self.is_plain_hdf5,
            &scan.extents,
            self.phony_dims,
            include_var_attrs,
        )?;
        let index = Nc4DatasetIndex::from_scan(
            scan.non_coord_paths,
            scan.dim_only_scale_paths,
            storage_by_path,
            scan.committed_types_by_group,
            &tree,
        );
        let _ = self.dataset_index.set(index);
        Ok(tree)
    }

    /// Lightweight root group populated without decoding variable attributes.
    ///
    /// Group dimensions, group attributes, child groups, and variable schemas
    /// (`name`, `dimensions`, `shape`, `dtype`, `chunk_shape`) are complete,
    /// while `var.attributes` stays empty until [`Nc4File::variable_attributes`]
    /// or [`Nc4File::root_group`] is called.
    pub fn light_root_group(&self) -> Result<&NcGroup> {
        if let Some(group) = self.metadata_tree.get() {
            return Ok(group);
        }
        if let Some(group) = self.light_metadata_tree.get() {
            return Ok(group);
        }
        let tree = self.init_tree_from_scan(false)?;
        let _ = self.light_metadata_tree.set(tree);
        self.light_metadata_tree.get().ok_or_else(|| {
            Error::InvalidData("light metadata tree was not initialized".to_string())
        })
    }

    fn populate_var_attrs_recursive(&self, group: &mut NcGroup, prefix: &str) -> Result<()> {
        for var in &mut group.variables {
            let full_path = if prefix.is_empty() {
                var.name.clone()
            } else {
                format!("{prefix}/{}", var.name)
            };
            let ds = self.resolve_hdf5_dataset(&full_path)?;
            var.attributes = attributes::extract_variable_attributes(&ds, self.metadata_mode)?;
        }
        for child in &mut group.groups {
            let child_prefix = if prefix.is_empty() {
                child.name.clone()
            } else {
                format!("{prefix}/{}", child.name)
            };
            self.populate_var_attrs_recursive(child, &child_prefix)?;
        }
        Ok(())
    }

    /// The root group (populated from one single-pass HDF5 traversal).
    pub fn root_group(&self) -> Result<&NcGroup> {
        if let Some(group) = self.metadata_tree.get() {
            return Ok(group);
        }
        if let Some(light) = self.light_metadata_tree.get() {
            let mut full = light.clone();
            self.populate_var_attrs_recursive(&mut full, "")?;
            let _ = self.metadata_tree.set(full);
            return self.metadata_tree.get().ok_or_else(|| {
                Error::InvalidData("metadata tree was not initialized".to_string())
            });
        }
        let tree = self.init_tree_from_scan(true)?;
        let _ = self.metadata_tree.set(tree);
        self.metadata_tree
            .get()
            .ok_or_else(|| Error::InvalidData("metadata tree was not initialized".to_string()))
    }

    /// Look up a group in the lightweight metadata tree without decoding variable attributes.
    pub fn light_group(&self, path: &str) -> Result<&NcGroup> {
        let normalized = normalize_group_path(path);
        let root = self.light_root_group()?;
        if normalized.is_empty() {
            return Ok(root);
        }
        root.group(normalized)
            .ok_or_else(|| Error::GroupNotFound(path.to_string()))
    }

    /// Look up a variable schema in the lightweight metadata tree without decoding
    /// attributes for every variable in the file.
    pub fn light_variable(&self, path: &str) -> Result<&crate::types::NcVariable> {
        self.light_root_group()?
            .variable(path)
            .ok_or_else(|| Error::VariableNotFound(path.to_string()))
    }

    /// Decode user-visible attributes for a single variable on demand.
    pub fn variable_attributes(&self, path: &str) -> Result<Vec<crate::types::NcAttribute>> {
        if let Some(tree) = self.metadata_tree.get() {
            return tree
                .variable(path)
                .map(|v| v.attributes.clone())
                .ok_or_else(|| Error::VariableNotFound(path.to_string()));
        }
        let normalized = normalize_dataset_path(path)?;
        let _ = self.light_variable(normalized)?;
        let ds = self.resolve_hdf5_dataset(normalized)?;
        attributes::extract_variable_attributes(&ds, self.metadata_mode)
    }

    /// Return cached metadata-only storage and filter descriptors captured
    /// during the initial metadata scan with zero extra file I/O.
    pub fn variable_storage_meta(&self, path: &str) -> Result<crate::types::NcVariableStorageMeta> {
        let _ = self.light_root_group()?;
        let normalized = normalize_dataset_path(path)?;
        if let Some(meta) = self
            .dataset_index
            .get()
            .and_then(|idx| idx.storage_by_path.get(normalized))
        {
            return Ok(meta.clone());
        }
        Err(Error::VariableNotFound(path.to_string()))
    }

    /// Check if this file uses the classic data model (`_nc3_strict`).
    ///
    /// Cached once during open via `Group::has_attribute("_nc3_strict")`.
    pub fn is_classic_model(&self) -> bool {
        self.is_classic_model
    }

    pub fn dimensions(&self) -> Result<&[crate::types::NcDimension]> {
        Ok(&self.root_metadata()?.dimensions)
    }

    pub fn variables(&self) -> Result<&[crate::types::NcVariable]> {
        Ok(&self.root_metadata()?.variables)
    }

    pub fn global_attributes(&self) -> Result<&[crate::types::NcAttribute]> {
        Ok(&self.root_metadata()?.attributes)
    }

    pub fn group(&self, path: &str) -> Result<&NcGroup> {
        let normalized = normalize_group_path(path);
        let root = self.root_group()?;
        if normalized.is_empty() {
            return Ok(root);
        }
        root.group(normalized)
            .ok_or_else(|| Error::GroupNotFound(path.to_string()))
    }

    pub fn variable(&self, path: &str) -> Result<&crate::types::NcVariable> {
        self.root_group()?
            .variable(path)
            .ok_or_else(|| Error::VariableNotFound(path.to_string()))
    }

    pub fn dimension(&self, path: &str) -> Result<&crate::types::NcDimension> {
        self.root_group()?
            .dimension(path)
            .ok_or_else(|| Error::DimensionNotFound(path.to_string()))
    }

    pub fn global_attribute(&self, path: &str) -> Result<&crate::types::NcAttribute> {
        self.root_group()?
            .attribute(path)
            .ok_or_else(|| Error::AttributeNotFound(path.to_string()))
    }

    /// Read a variable's data as a typed array.
    ///
    /// Looks up the variable by path relative to the root group, then opens the
    /// matching HDF5 dataset and reads the data.
    pub fn read_variable<T: H5Type>(&self, path: &str) -> Result<ArrayD<T>> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_array::<T>()?)
    }

    /// Read a variable into a caller-provided typed buffer.
    pub fn read_variable_into<T: H5Type>(&self, path: &str, dst: &mut [T]) -> Result<()> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_into::<T>(dst)?)
    }

    /// Read a variable as logical raw bytes in HDF5 datatype byte order.
    pub fn read_variable_raw_bytes(&self, path: &str) -> Result<Vec<u8>> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_raw_bytes()?)
    }

    /// Read logical raw bytes into a caller-provided buffer.
    pub fn read_variable_raw_bytes_into(&self, path: &str, dst: &mut [u8]) -> Result<()> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_raw_bytes_into(dst)?)
    }

    /// Read a variable as logical raw bytes with numeric fields in native endian.
    pub fn read_variable_native_bytes(&self, path: &str) -> Result<Vec<u8>> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_native_bytes()?)
    }

    /// Read native-endian logical raw bytes into a caller-provided buffer.
    pub fn read_variable_native_bytes_into(&self, path: &str, dst: &mut [u8]) -> Result<()> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_native_bytes_into(dst)?)
    }

    /// Iterate decoded HDF5 chunks for a chunked variable.
    pub fn iter_variable_chunks(&self, path: &str) -> Result<hdf5_reader::DatasetChunkIterator> {
        let dataset = self.dataset(path)?;
        Ok(dataset.iter_chunks()?)
    }

    /// Return current chunk-cache statistics.
    pub fn chunk_cache_stats(&self) -> hdf5_reader::ChunkCacheStats {
        self.hdf5.chunk_cache_stats()
    }

    /// Return the active file-level chunk-cache configuration.
    pub fn chunk_cache_config(&self) -> hdf5_reader::ChunkCacheConfig {
        self.hdf5.chunk_cache_config()
    }

    /// Return `(max_bytes, max_slots, preemption)` for the file-level chunk cache.
    pub fn get_chunk_cache(&self) -> (usize, usize, f64) {
        self.hdf5.get_chunk_cache()
    }

    /// Reconfigure the file-level chunk cache (`nc_set_chunk_cache` equivalent).
    pub fn set_chunk_cache(
        &self,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        Ok(self
            .hdf5
            .set_chunk_cache(max_bytes, max_slots, preemption)?)
    }

    /// Install or reconfigure a persistent per-variable chunk cache.
    pub fn set_var_chunk_cache(
        &self,
        path: &str,
        max_bytes: usize,
        max_slots: usize,
        preemption: f64,
    ) -> Result<()> {
        let normalized = normalize_dataset_path(path)?;
        let (phys_path, _) = self.resolve_hdf5_dataset_with_path(normalized)?;
        let h5_path = format!("/{phys_path}");
        Ok(self
            .hdf5
            .set_var_chunk_cache(&h5_path, max_bytes, max_slots, preemption)?)
    }

    /// Return the active chunk-cache configuration for `path`.
    pub fn get_var_chunk_cache(&self, path: &str) -> Result<hdf5_reader::ChunkCacheConfig> {
        let normalized = normalize_dataset_path(path)?;
        let (phys_path, _) = self.resolve_hdf5_dataset_with_path(normalized)?;
        let h5_path = format!("/{phys_path}");
        Ok(self.hdf5.get_var_chunk_cache(&h5_path)?)
    }

    /// Return chunk-cache statistics for `path`.
    pub fn var_chunk_cache_stats(&self, path: &str) -> Result<hdf5_reader::ChunkCacheStats> {
        let normalized = normalize_dataset_path(path)?;
        let (phys_path, _) = self.resolve_hdf5_dataset_with_path(normalized)?;
        let h5_path = format!("/{phys_path}");
        Ok(self.hdf5.var_chunk_cache_stats(&h5_path)?)
    }

    /// Auto-size and install a per-variable chunk cache tuned for `fastest_axis`.
    pub fn auto_size_var_chunk_cache(
        &self,
        path: &str,
        fastest_axis: usize,
        budget_bytes: usize,
        policy: hdf5_reader::ChunkCacheAutoPolicy,
    ) -> Result<hdf5_reader::ChunkCacheConfig> {
        let normalized = normalize_dataset_path(path)?;
        let (phys_path, _) = self.resolve_hdf5_dataset_with_path(normalized)?;
        let h5_path = format!("/{phys_path}");
        Ok(self
            .hdf5
            .auto_size_var_chunk_cache(&h5_path, fastest_axis, budget_bytes, policy)?)
    }

    /// Return statistics for the parsed object-header LRU cache.
    pub fn header_cache_stats(&self) -> hdf5_reader::HeaderCacheStats {
        self.hdf5.header_cache_stats()
    }

    /// Return encoding provenance metadata for a group or global attribute.
    pub fn group_attribute_meta(
        &self,
        group_path: &str,
        attr_name: &str,
    ) -> Result<Option<crate::types::NcAttrMeta>> {
        let trimmed = group_path.trim_matches('/');
        let group = if trimmed.is_empty() {
            self.hdf5.root_group()?
        } else {
            self.hdf5.group(&format!("/{trimmed}"))?
        };
        let (_, metas) =
            attributes::extract_group_attributes_with_meta(&group, self.metadata_mode)?;
        Ok(metas
            .into_iter()
            .find(|(n, _)| n == attr_name)
            .map(|(_, m)| m))
    }

    /// Return encoding provenance metadata for a variable attribute.
    pub fn variable_attribute_meta(
        &self,
        var_path: &str,
        attr_name: &str,
    ) -> Result<Option<crate::types::NcAttrMeta>> {
        let normalized = normalize_dataset_path(var_path)?;
        let ds = self.resolve_hdf5_dataset(normalized)?;
        let (_, metas) =
            attributes::extract_variable_attributes_with_meta(&ds, self.metadata_mode)?;
        Ok(metas
            .into_iter()
            .find(|(n, _)| n == attr_name)
            .map(|(_, m)| m))
    }

    /// Extract a metadata-only [`hdf5_reader::ChunkManifest`] for `path` without reading payload bytes.
    pub fn chunk_manifest(&self, path: &str) -> Result<hdf5_reader::ChunkManifest> {
        let normalized = normalize_dataset_path(path)?;
        Ok(self.resolve_hdf5_dataset(normalized)?.chunk_manifest()?)
    }

    /// Read batched raw on-disk chunk metadata and optional compressed payloads for `path`.
    pub fn read_raw_chunks(
        &self,
        path: &str,
        chunk_coords: Option<&[Vec<u64>]>,
        include_bytes: bool,
    ) -> Result<hdf5_reader::RawChunkBatch> {
        let normalized = normalize_dataset_path(path)?;
        Ok(self
            .resolve_hdf5_dataset(normalized)?
            .read_raw_chunks(chunk_coords, include_bytes)?)
    }

    /// Extract metadata-only [`hdf5_reader::ChunkManifest`] entries for every logical variable in the file.
    pub fn chunk_manifests(&self) -> Result<Vec<(String, hdf5_reader::ChunkManifest)>> {
        if self.is_plain_hdf5 {
            return Ok(self.hdf5.chunk_manifests()?);
        }
        fn collect_group_manifests(
            file: &Nc4File,
            group: &NcGroup,
            prefix: &str,
            out: &mut Vec<(String, hdf5_reader::ChunkManifest)>,
        ) -> Result<()> {
            for var in &group.variables {
                let rel = if prefix.is_empty() {
                    var.name.clone()
                } else {
                    format!("{prefix}/{}", var.name)
                };
                let manifest = file.chunk_manifest(&rel)?;
                out.push((format!("/{rel}"), manifest));
            }
            for child in &group.groups {
                let child_prefix = if prefix.is_empty() {
                    child.name.clone()
                } else {
                    format!("{prefix}/{}", child.name)
                };
                collect_group_manifests(file, child, &child_prefix, out)?;
            }
            Ok(())
        }
        let root = self.light_root_group()?;
        let mut out = Vec::new();
        collect_group_manifests(self, root, "", &mut out)?;
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// Return the HDF5 filter pipeline descriptors configured on a variable,
    /// paired with canonical HDF Group registered filter names when known.
    #[expect(
        clippy::type_complexity,
        reason = "public tuple layout preserves existing return signature"
    )]
    pub fn variable_filters(
        &self,
        path: &str,
    ) -> Result<Vec<(u16, Option<&'static str>, Vec<u32>)>> {
        let normalized = normalize_dataset_path(path)?;
        let dataset = self.resolve_hdf5_dataset(normalized)?;
        Ok(dataset
            .filters()
            .iter()
            .map(|f| {
                let name = hdf5_reader::filters::registered_filter_name(f.id);
                (f.id, name, f.client_data.clone())
            })
            .collect())
    }

    /// Return whether this file contains any committed (named) HDF5 datatypes.
    /// Populates the lightweight metadata index once if needed (without decoding
    /// variable attributes); O(1) with zero I/O afterward.
    pub fn has_committed_types(&self) -> Result<bool> {
        let _ = self.light_root_group()?;
        Ok(self
            .dataset_index
            .get()
            .is_some_and(|idx| !idx.committed_types_by_group.is_empty()))
    }

    /// Return all named (committed) HDF5 datatypes registered directly in `group_path`
    /// (`""` or `"/"` for root), reusing results captured during the single-pass metadata
    /// scan (zero extra I/O) or caching per group path if queried before scanning.
    pub fn group_committed_types(&self, group_path: &str) -> Result<Vec<(String, NcType)>> {
        let trimmed = normalize_group_path(group_path);
        if let Some(index) = self.dataset_index.get() {
            if !trimmed.is_empty() {
                let _ = self.light_group(trimmed)?;
            }
            return Ok(index
                .committed_types_by_group
                .get(trimmed)
                .cloned()
                .unwrap_or_default());
        }
        if let Some(cached) = self
            .committed_types_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(trimmed)
            .cloned()
        {
            return Ok(cached);
        }
        let mut grp = self.hdf5.root_group()?;
        if !trimmed.is_empty() {
            for component in trimmed.split('/').filter(|p| !p.is_empty()) {
                grp = grp.group(component)?;
            }
        }
        let committed = grp.committed_datatypes()?;
        let mut out = Vec::with_capacity(committed.len());
        for (name, h5_dt) in committed {
            if let Ok(nc_dt) = types::hdf5_to_nc_type(&h5_dt) {
                out.push((name, nc_dt));
            }
        }
        self.committed_types_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(trimmed.to_string(), out.clone());
        Ok(out)
    }

    /// Return all named (committed) HDF5 datatypes registered directly in `group_path`
    /// (`""` or `"/"` for root).
    pub fn group_types(&self, group_path: &str) -> Result<Vec<(String, NcType)>> {
        self.group_committed_types(group_path)
    }

    /// Return metadata-only storage and filter properties for a NetCDF-4 variable
    /// without enumerating chunk B-tree entries.
    pub fn variable_storage_info(&self, path: &str) -> Result<crate::types::NcVariableStorageInfo> {
        use hdf5_reader::messages::fill_value::FillTime;
        use hdf5_reader::messages::filter_pipeline::{
            FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE,
        };
        use hdf5_reader::{ByteOrder, ManifestLayout};

        let normalized = normalize_dataset_path(path)?;
        let dataset = self.resolve_hdf5_dataset(normalized)?;
        let layout = match dataset.layout_kind() {
            ManifestLayout::Contiguous => crate::types::NcStorageLayout::Contiguous,
            ManifestLayout::Chunked => crate::types::NcStorageLayout::Chunked,
            ManifestLayout::Compact => crate::types::NcStorageLayout::Compact,
            ManifestLayout::External | ManifestLayout::Virtual => {
                crate::types::NcStorageLayout::External
            }
        };
        let chunk_shape = dataset.chunk_shape().map(|c| c.to_vec());
        let mut deflate_level = None;
        let mut shuffle = false;
        let mut fletcher32 = false;
        for filter in dataset.filters() {
            match filter.id {
                FILTER_DEFLATE => {
                    deflate_level = filter.client_data.first().copied().or(Some(0));
                }
                FILTER_SHUFFLE => shuffle = true,
                FILTER_FLETCHER32 => fletcher32 = true,
                _ => {}
            }
        }
        let endianness = dataset.byte_order().map(|bo| match bo {
            ByteOrder::LittleEndian => crate::types::NcByteOrder::Little,
            ByteOrder::BigEndian => crate::types::NcByteOrder::Big,
        });
        let no_fill = dataset.fill_time() == FillTime::Never;
        Ok(crate::types::NcVariableStorageInfo {
            layout,
            chunk_shape,
            deflate_level,
            shuffle,
            fletcher32,
            endianness,
            no_fill,
        })
    }

    /// Read a string variable as a single string.
    pub fn read_variable_as_string(&self, path: &str) -> Result<String> {
        let mut strings = self.read_variable_as_strings(path)?;
        match strings.len() {
            1 => Ok(strings.swap_remove(0)),
            0 => Err(Error::InvalidData(format!(
                "variable '{}' contains no string elements",
                path
            ))),
            count => Err(Error::InvalidData(format!(
                "variable '{}' contains {count} string elements; use read_variable_as_strings()",
                path
            ))),
        }
    }

    /// Read a string variable as a flat vector of strings, honoring `_Encoding`
    /// and falling back losslessly to Latin-1 for non-UTF-8 bytes.
    pub fn read_variable_as_strings(&self, path: &str) -> Result<Vec<String>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        match dtype {
            NcType::String => {
                let variable = self.variable(path)?;
                let encoding = crate::text::variable_encoding(variable);
                let (payloads, padding, h5_encoding) = read_dataset_string_payloads(&dataset)?;
                Ok(payloads
                    .into_iter()
                    .map(|raw| {
                        crate::text::decode_hdf5_string_bytes(
                            &raw,
                            padding,
                            h5_encoding,
                            encoding.as_deref(),
                        )
                    })
                    .collect())
            }
            NcType::Char => {
                let variable = self.variable(path)?;
                let raw = dataset.read_raw_bytes()?;
                decode_char_variable_strings(variable, &raw)
            }
            _ => Err(Error::TypeMismatch {
                expected: "String or Char".to_string(),
                actual: format!("{dtype:?}"),
            }),
        }
    }

    /// Read raw element byte payloads from a string or char variable so callers
    /// can apply a custom character codec.
    pub fn read_variable_string_bytes(&self, path: &str) -> Result<Vec<Vec<u8>>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        match dtype {
            NcType::String => {
                let (payloads, padding, _) = read_dataset_string_payloads(&dataset)?;
                Ok(payloads
                    .into_iter()
                    .map(|raw| crate::text::trim_hdf5_string_padding(&raw, padding).to_vec())
                    .collect())
            }
            NcType::Char => {
                let variable = self.variable(path)?;
                let raw = dataset.read_raw_bytes()?;
                crate::classic::variable::split_char_variable_bytes(variable, &raw)
            }
            _ => Err(Error::TypeMismatch {
                expected: "String or Char".to_string(),
                actual: format!("{dtype:?}"),
            }),
        }
    }

    /// Read a variable containing NetCDF-4 user-defined values.
    pub fn read_variable_user_defined(
        &self,
        path: &str,
    ) -> Result<ArrayD<crate::user_defined::NcValue>> {
        let dataset = self.dataset(path)?;
        crate::user_defined::read_dataset_values(&dataset)
    }

    /// Read a NetCDF-4 user-defined variable through a custom decoder.
    pub fn read_variable_user_defined_with<T, F>(&self, path: &str, decoder: F) -> Result<ArrayD<T>>
    where
        F: FnMut(crate::user_defined::NcValueView<'_>) -> Result<T>,
    {
        let dataset = self.dataset(path)?;
        crate::user_defined::read_dataset_with_decoder(&dataset, decoder)
    }

    /// Read a chunk-scoped hyperslab of raw `NC_CHAR` bytes preserving shape.
    pub fn read_char_slice(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<u8>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        if dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{dtype:?}"),
            });
        }
        let hdf5_sel = to_hdf5_slice_info(selection);
        let raw = dataset.read_slice::<crate::user_defined::RawCharByte>(&hdf5_sel)?;
        Ok(crate::user_defined::raw_char_array_to_u8(raw))
    }

    /// Read raw `NC_CHAR` bytes in parallel across chunks.
    #[cfg(feature = "rayon")]
    pub fn read_char_bytes_parallel(&self, path: &str) -> Result<ArrayD<u8>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        if dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{dtype:?}"),
            });
        }
        let raw = dataset.read_array_parallel::<crate::user_defined::RawCharByte>()?;
        Ok(crate::user_defined::raw_char_array_to_u8(raw))
    }

    /// Read a chunk-scoped hyperslab of raw `NC_CHAR` bytes in parallel.
    #[cfg(feature = "rayon")]
    pub fn read_char_slice_parallel(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<u8>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        if dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{dtype:?}"),
            });
        }
        let hdf5_sel = to_hdf5_slice_info(selection);
        let raw = dataset.read_slice_parallel::<crate::user_defined::RawCharByte>(&hdf5_sel)?;
        Ok(crate::user_defined::raw_char_array_to_u8(raw))
    }

    /// Read raw element byte payloads from a hyperslab of a string or char variable.
    pub fn read_variable_string_bytes_slice(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<Vec<Vec<u8>>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        match dtype {
            NcType::String => {
                let hdf5_sel = to_hdf5_slice_info(selection);
                let (payloads, padding, _) =
                    read_dataset_string_payloads_slice(&dataset, &hdf5_sel)?;
                Ok(payloads
                    .into_iter()
                    .map(|raw| crate::text::trim_hdf5_string_padding(&raw, padding).to_vec())
                    .collect())
            }
            NcType::Char => {
                let arr = self.read_char_slice(path, selection)?;
                let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
                let bytes = crate::array_as_cow_slice(&arr);
                split_char_bytes_by_shape(path, &shape, &bytes)
            }
            _ => Err(Error::TypeMismatch {
                expected: "String or Char".to_string(),
                actual: format!("{dtype:?}"),
            }),
        }
    }

    /// Read strings from a chunk-scoped hyperslab of a string or char variable.
    pub fn read_variable_strings_slice(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<Vec<String>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        let variable = self.variable(path)?;
        match dtype {
            NcType::String => {
                let encoding = crate::text::variable_encoding(variable);
                let hdf5_sel = to_hdf5_slice_info(selection);
                let (payloads, padding, h5_encoding) =
                    read_dataset_string_payloads_slice(&dataset, &hdf5_sel)?;
                Ok(payloads
                    .into_iter()
                    .map(|raw| {
                        crate::text::decode_hdf5_string_bytes(
                            &raw,
                            padding,
                            h5_encoding,
                            encoding.as_deref(),
                        )
                    })
                    .collect())
            }
            NcType::Char => {
                let arr = self.read_char_slice(path, selection)?;
                let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
                let bytes = crate::array_as_cow_slice(&arr);
                decode_char_bytes_by_shape(variable, &shape, &bytes)
            }
            _ => Err(Error::TypeMismatch {
                expected: "String or Char".to_string(),
                actual: format!("{dtype:?}"),
            }),
        }
    }

    /// Read a chunk-scoped hyperslab of a NetCDF-4 user-defined variable.
    pub fn read_variable_user_defined_slice(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<crate::user_defined::NcValue>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        crate::user_defined::read_dataset_slice_values(&dataset, &hdf5_sel)
    }

    /// Read a chunk-scoped hyperslab of a NetCDF-4 user-defined variable with a custom decoder.
    pub fn read_variable_user_defined_slice_with<T, F>(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
        decoder: F,
    ) -> Result<ArrayD<T>>
    where
        F: FnMut(crate::user_defined::NcValueView<'_>) -> Result<T>,
    {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        crate::user_defined::read_dataset_slice_with_decoder(&dataset, &hdf5_sel, decoder)
    }

    #[cfg(feature = "rayon")]
    pub fn read_variable_parallel<T: H5Type>(&self, path: &str) -> Result<ArrayD<T>> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_array_parallel::<T>()?)
    }

    #[cfg(feature = "rayon")]
    pub fn read_variable_in_pool<T: H5Type>(
        &self,
        path: &str,
        pool: &ThreadPool,
    ) -> Result<ArrayD<T>> {
        let dataset = self.dataset(path)?;
        Ok(dataset.read_array_in_pool::<T>(pool)?)
    }
}

impl Nc4File {
    pub(crate) fn dataset(&self, path: &str) -> Result<hdf5_reader::Dataset> {
        let normalized = normalize_dataset_path(path)?;
        let dataset = self.resolve_hdf5_dataset(normalized)?;
        if dataset
            .max_dims()
            .is_some_and(|dims| dims.contains(&u64::MAX))
        {
            let shape = if let Some(index) = self.dataset_index.get() {
                if let Some(cached_shape) = index.unlimited_shapes.get(normalized) {
                    cached_shape.clone()
                } else {
                    self.light_variable(normalized)?.shape()
                }
            } else {
                self.light_variable(normalized)?.shape()
            };
            Ok(dataset.with_padded_shape(&shape)?)
        } else {
            Ok(dataset)
        }
    }

    fn resolve_hdf5_dataset(&self, normalized: &str) -> Result<hdf5_reader::Dataset> {
        self.resolve_hdf5_dataset_with_path(normalized)
            .map(|(_, ds)| ds)
    }

    fn resolve_hdf5_dataset_with_path(
        &self,
        normalized: &str,
    ) -> Result<(String, hdf5_reader::Dataset)> {
        if self.is_plain_hdf5 {
            return Ok((normalized.to_string(), self.hdf5.dataset(normalized)?));
        }

        if let Some(cached) = self
            .resolved_datasets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(normalized)
            .cloned()
        {
            return match cached {
                Some(phys_path) => {
                    let ds = self.hdf5.dataset(&phys_path)?;
                    Ok((phys_path, ds))
                }
                None => Err(Error::VariableNotFound(normalized.to_string())),
            };
        }

        // Fast path when the single-pass metadata index is initialized: zero
        // `_nc4_non_coord_` miss walks and zero `is_dimension_only_scale` probes.
        if let Some(index) = self.dataset_index.get() {
            let resolved = if let Some(prefixed) = index.non_coord_paths.get(normalized) {
                Some(prefixed.clone())
            } else {
                let is_stripped_non_coord_backing = strip_non_coord_logical_path(normalized)
                    .is_some_and(|logical| {
                        index
                            .non_coord_paths
                            .get(&logical)
                            .is_some_and(|phys| phys == normalized)
                    });
                if is_stripped_non_coord_backing || index.dim_only_scale_paths.contains(normalized)
                {
                    None
                } else {
                    Some(normalized.to_string())
                }
            };
            let result = match &resolved {
                Some(phys_path) => Ok((phys_path.clone(), self.hdf5.dataset(phys_path)?)),
                None => Err(Error::VariableNotFound(normalized.to_string())),
            };
            if result.is_ok() || resolved.is_none() {
                self.resolved_datasets
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(normalized.to_string(), resolved);
            }
            return result;
        }

        let leaf = leaf_name(normalized);
        let prefixed = non_coord_h5_path(normalized);
        match self.hdf5.dataset(&prefixed) {
            Ok(dataset) if !dimensions::is_dimension_scale(&dataset) => {
                self.resolved_datasets
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(normalized.to_string(), Some(prefixed.clone()));
                return Ok((prefixed, dataset));
            }
            Ok(_) => {}
            Err(err) if is_hdf5_dataset_not_found(&err) => {}
            Err(err) => return Err(err.into()),
        }
        let dataset = self.hdf5.dataset(normalized)?;
        let is_scale = dimensions::is_dimension_scale(&dataset);
        if (!is_scale
            && leaf.starts_with(variables::NON_COORD_PREPEND)
            && leaf.len() > variables::NON_COORD_PREPEND.len())
            || (is_scale && variables::is_dimension_only_scale_known_scale(&dataset, false)?)
        {
            self.resolved_datasets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(normalized.to_string(), None);
            return Err(Error::VariableNotFound(normalized.to_string()));
        }
        self.resolved_datasets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(normalized.to_string(), Some(normalized.to_string()));
        Ok((normalized.to_string(), dataset))
    }

    fn root_metadata(&self) -> Result<&NcGroup> {
        self.root_group()
    }
}

impl Nc4File {
    /// Read a variable with automatic type promotion to f64.
    ///
    /// Reads in the native HDF5 type and promotes to f64 via `mapv`.
    pub fn read_variable_as_f64(&self, path: &str) -> Result<ArrayD<f64>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        if dtype == NcType::Double {
            return Ok(dataset.read_array::<f64>()?);
        }
        dispatch_read_as_float!(&dtype, f64, |T| dataset.read_array::<T>())
    }

    /// Read a variable with automatic type promotion to f32.
    pub fn read_variable_as_f32(&self, path: &str) -> Result<ArrayD<f32>> {
        let dataset = self.dataset(path)?;
        let dtype = dataset_nc_type(&dataset)?;
        if dtype == NcType::Float {
            return Ok(dataset.read_array::<f32>()?);
        }
        dispatch_read_as_float!(&dtype, f32, |T| dataset.read_array::<T>())
    }

    /// Read a slice of a variable with automatic type promotion to f64.
    pub fn read_variable_slice_as_f64(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        let dtype = dataset_nc_type(&dataset)?;
        if dtype == NcType::Double {
            return Ok(dataset.read_slice::<f64>(&hdf5_sel)?);
        }
        dispatch_read_as_float!(&dtype, f64, |T| dataset.read_slice::<T>(&hdf5_sel))
    }

    /// Read a slice of a variable with automatic type promotion to f32.
    pub fn read_variable_slice_as_f32(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<f32>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        let dtype = dataset_nc_type(&dataset)?;
        if dtype == NcType::Float {
            return Ok(dataset.read_slice::<f32>(&hdf5_sel)?);
        }
        dispatch_read_as_float!(&dtype, f32, |T| dataset.read_slice::<T>(&hdf5_sel))
    }

    /// Read a typed slice of a variable (NC4 delegation).
    pub fn read_variable_slice<T: H5Type>(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice::<T>(&hdf5_sel)?)
    }

    /// Read a typed slice of a variable using chunk-level parallelism.
    ///
    /// Chunked datasets decompress overlapping chunks in parallel via Rayon.
    /// Non-chunked layouts fall back to `read_variable_slice`.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_parallel<T: H5Type>(
        &self,
        path: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice_parallel::<T>(&hdf5_sel)?)
    }
}

pub(crate) fn to_hdf5_slice_info(selection: &crate::types::NcSliceInfo) -> hdf5_reader::SliceInfo {
    hdf5_reader::SliceInfo {
        selections: selection
            .selections
            .iter()
            .map(|s| match s {
                crate::types::NcSliceInfoElem::Index(idx) => {
                    hdf5_reader::SliceInfoElem::Index(*idx)
                }
                crate::types::NcSliceInfoElem::Slice { start, end, step } => {
                    hdf5_reader::SliceInfoElem::Slice {
                        start: *start,
                        end: *end,
                        step: *step,
                    }
                }
            })
            .collect(),
    }
}

fn is_hdf5_dataset_not_found(err: &hdf5_reader::error::Error) -> bool {
    match err {
        hdf5_reader::error::Error::DatasetNotFound(_) => true,
        hdf5_reader::error::Error::Context { source, .. } => is_hdf5_dataset_not_found(source),
        _ => false,
    }
}

fn normalize_dataset_path(path: &str) -> Result<&str> {
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        return Err(Error::VariableNotFound(path.to_string()));
    }
    Ok(trimmed)
}

pub(crate) fn normalize_group_path(path: &str) -> &str {
    path.trim_matches('/')
}

/// The last component of an HDF5 object path.
pub(crate) fn leaf_name(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

fn read_dataset_string_payloads(
    dataset: &hdf5_reader::Dataset,
) -> Result<(
    Vec<Vec<u8>>,
    hdf5_reader::StringPadding,
    hdf5_reader::StringEncoding,
)> {
    let count = crate::types::checked_usize_from_u64(
        crate::types::checked_shape_elements(dataset.shape(), "dataset string element count")?,
        "dataset string element count",
    )?;
    match dataset.dtype() {
        hdf5_reader::Datatype::String {
            size: hdf5_reader::StringSize::Fixed(len),
            padding,
            encoding,
        } => {
            let elem_len = usize::try_from(*len).map_err(|_| {
                Error::InvalidData("fixed string dataset length exceeds usize".into())
            })?;
            let expected = count.checked_mul(elem_len).ok_or_else(|| {
                Error::InvalidData("fixed string dataset byte size exceeds usize".into())
            })?;
            let raw = dataset.read_raw_bytes()?;
            if raw.len() < expected {
                return Err(Error::InvalidData(format!(
                    "dataset '{}' string data too short: need {expected} bytes, have {}",
                    dataset.name(),
                    raw.len()
                )));
            }
            if elem_len == 0 {
                return Ok((vec![Vec::new(); count], *padding, *encoding));
            }
            let payloads = raw[..expected]
                .chunks_exact(elem_len)
                .map(|chunk| chunk.to_vec())
                .collect();
            Ok((payloads, *padding, *encoding))
        }
        hdf5_reader::Datatype::String {
            size: hdf5_reader::StringSize::Variable,
            padding,
            encoding,
        } => {
            let payloads = read_vlen_dataset_string_payloads(dataset, count)?;
            Ok((payloads, *padding, *encoding))
        }
        hdf5_reader::Datatype::VarLen {
            base,
            kind: hdf5_reader::VarLenKind::String,
            padding,
            encoding,
        } if base.is_vlen_string_base() => {
            let payloads = read_vlen_dataset_string_payloads(dataset, count)?;
            Ok((payloads, *padding, *encoding))
        }
        other => Err(Error::TypeMismatch {
            expected: "String".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

fn read_vlen_dataset_string_payloads(
    dataset: &hdf5_reader::Dataset,
    count: usize,
) -> Result<Vec<Vec<u8>>> {
    let raw = dataset.read_raw_bytes()?;
    let ref_size = dataset.vlen_reference_size();
    let expected = count.checked_mul(ref_size).ok_or_else(|| {
        Error::InvalidData("vlen string dataset reference byte size exceeds usize".into())
    })?;
    if raw.len() < expected {
        return Err(Error::InvalidData(format!(
            "dataset '{}' vlen string data too short: need {expected} bytes, have {}",
            dataset.name(),
            raw.len()
        )));
    }
    dataset.prefetch_vlen_global_heaps(&raw[..expected]);
    let mut payloads = Vec::with_capacity(count);
    for entry in raw[..expected].chunks_exact(ref_size) {
        payloads.push(dataset.resolve_vlen_reference_bytes(entry, 1)?);
    }
    Ok(payloads)
}

fn read_dataset_string_payloads_slice(
    dataset: &hdf5_reader::Dataset,
    selection: &hdf5_reader::SliceInfo,
) -> Result<(
    Vec<Vec<u8>>,
    hdf5_reader::StringPadding,
    hdf5_reader::StringEncoding,
)> {
    let elements = dataset.read_slice::<crate::user_defined::RawElement>(selection)?;
    match dataset.dtype() {
        hdf5_reader::Datatype::String {
            size: hdf5_reader::StringSize::Fixed(len),
            padding,
            encoding,
        } => {
            let elem_len = usize::try_from(*len).map_err(|_| {
                Error::InvalidData("fixed string dataset length exceeds usize".into())
            })?;
            let payloads = elements
                .into_iter()
                .map(|elem| {
                    if elem.0.len() < elem_len {
                        return Err(Error::InvalidData(format!(
                            "dataset '{}' fixed string element too short: need {elem_len} bytes, have {}",
                            dataset.name(),
                            elem.0.len()
                        )));
                    }
                    Ok(elem.0[..elem_len].to_vec())
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((payloads, *padding, *encoding))
        }
        hdf5_reader::Datatype::String {
            size: hdf5_reader::StringSize::Variable,
            padding,
            encoding,
        } => {
            let payloads = resolve_vlen_string_elements(dataset, elements)?;
            Ok((payloads, *padding, *encoding))
        }
        hdf5_reader::Datatype::VarLen {
            base,
            kind: hdf5_reader::VarLenKind::String,
            padding,
            encoding,
        } if base.is_vlen_string_base() => {
            let payloads = resolve_vlen_string_elements(dataset, elements)?;
            Ok((payloads, *padding, *encoding))
        }
        other => Err(Error::TypeMismatch {
            expected: "String".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

fn resolve_vlen_string_elements(
    dataset: &hdf5_reader::Dataset,
    elements: ArrayD<crate::user_defined::RawElement>,
) -> Result<Vec<Vec<u8>>> {
    dataset.prefetch_vlen_global_heaps_for_elements(elements.iter().map(|elem| elem.0.as_slice()));
    let ref_size = dataset.vlen_reference_size();
    let mut payloads = Vec::with_capacity(elements.len());
    for elem in elements {
        if elem.0.len() < ref_size {
            return Err(Error::InvalidData(format!(
                "dataset '{}' vlen string reference too short: need {ref_size} bytes, have {}",
                dataset.name(),
                elem.0.len()
            )));
        }
        payloads.push(dataset.resolve_vlen_reference_bytes(&elem.0[..ref_size], 1)?);
    }
    Ok(payloads)
}

/// Return `true` when an HDF5 dimension-scale `NAME` attribute denotes a
/// hidden dimension without a coordinate variable.
pub fn is_dimension_without_variable_name(name: &str) -> bool {
    dimensions::is_dimension_without_variable_name(name)
}

/// Build the HDF5 non-coordinate dataset path (`_nc4_non_coord_<leaf>` or
/// `<parent>/_nc4_non_coord_<leaf>`) for a logical NetCDF variable path.
pub fn non_coord_h5_path(logical_path: &str) -> String {
    let trimmed = logical_path.trim_matches('/');
    match trimmed.rsplit_once('/') {
        Some((parent, leaf)) => format!("{parent}/{}{leaf}", variables::NON_COORD_PREPEND),
        None => format!("{}{trimmed}", variables::NON_COORD_PREPEND),
    }
}

/// Strip the NetCDF-4 `_nc4_non_coord_` prefix from a dataset leaf name when present.
pub fn strip_non_coord_prefix_leaf(leaf: &str) -> &str {
    leaf.strip_prefix(variables::NON_COORD_PREPEND)
        .filter(|s| !s.is_empty())
        .unwrap_or(leaf)
}

fn strip_non_coord_logical_path(normalized: &str) -> Option<String> {
    let (parent, leaf) = match normalized.rsplit_once('/') {
        Some((parent, leaf)) => (Some(parent), leaf),
        None => (None, normalized),
    };
    let stripped = leaf
        .strip_prefix(variables::NON_COORD_PREPEND)
        .filter(|s| !s.is_empty())?;
    Some(match parent {
        Some(parent) => format!("{parent}/{stripped}"),
        None => stripped.to_string(),
    })
}

/// Resolve a logical NetCDF-4 variable path (`"lat"` or `"g/lat"`) against an
/// [`Hdf5File`], falling back to `_nc4_non_coord_<leaf>` when the direct path is
/// absent or is a hidden dimension-only scale.
pub fn resolve_hdf5_dataset_in(
    hdf5: &Hdf5File,
    path: &str,
) -> Result<(String, hdf5_reader::Dataset)> {
    let normalized = normalize_dataset_path(path)?;
    match hdf5.dataset(normalized) {
        Ok(ds) => {
            if !variables::is_dimension_only_scale(&ds, false)? {
                return Ok((normalized.to_string(), ds));
            }
        }
        Err(err) if is_hdf5_dataset_not_found(&err) => {}
        Err(err) => return Err(err.into()),
    }
    let prefixed = non_coord_h5_path(normalized);
    match hdf5.dataset(&prefixed) {
        Ok(ds) if !dimensions::is_dimension_scale(&ds) => Ok((prefixed, ds)),
        Ok(_) => Err(Error::VariableNotFound(normalized.to_string())),
        Err(err) if is_hdf5_dataset_not_found(&err) => {
            Err(Error::VariableNotFound(normalized.to_string()))
        }
        Err(err) => Err(err.into()),
    }
}

fn dataset_nc_type(dataset: &hdf5_reader::Dataset) -> Result<NcType> {
    self::types::hdf5_to_nc_type(dataset.dtype()).map_err(|err| {
        Error::InvalidData(format!(
            "dataset '{}' cannot be mapped to a NetCDF-4 type: {err}",
            dataset.name()
        ))
    })
}
