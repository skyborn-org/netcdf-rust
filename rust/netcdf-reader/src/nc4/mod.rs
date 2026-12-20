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
pub mod types;
pub mod variables;

use std::path::Path;
use std::sync::OnceLock;

use hdf5_reader::datatype_api::H5Type;
use hdf5_reader::storage::DynStorage;
use hdf5_reader::Hdf5File;
use ndarray::ArrayD;
#[cfg(feature = "rayon")]
use rayon::ThreadPool;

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
    if root.attribute("_NCProperties").is_ok() {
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

/// An opened NetCDF-4 file (backed by HDF5).
pub struct Nc4File {
    hdf5: Hdf5File,
    metadata_mode: crate::NcMetadataMode,
    is_plain_hdf5: bool,
    root_metadata: OnceLock<NcGroup>,
    metadata_tree: OnceLock<NcGroup>,
    dimension_extents: OnceLock<groups::DimensionExtents>,
}

impl Nc4File {
    pub(crate) fn from_hdf5(hdf5: Hdf5File, metadata_mode: crate::NcMetadataMode) -> Result<Self> {
        // A plain HDF5 file (not written through NetCDF-4) has no `_NCProperties` attribute and
        // no dimension scales. netCDF-C reads such files with phony dimensions; strict NetCDF-4
        // validation would reject every dataset for lacking `DIMENSION_LIST`, so they are read
        // in lossy mode (dimensions named by size). NetCDF-4 files keep the requested mode.
        let plain_hdf5 = is_plain_hdf5(&hdf5);
        let metadata_mode = if metadata_mode == crate::NcMetadataMode::Strict && plain_hdf5 {
            crate::NcMetadataMode::Lossy
        } else {
            metadata_mode
        };
        Ok(Nc4File {
            hdf5,
            metadata_mode,
            is_plain_hdf5: plain_hdf5,
            root_metadata: OnceLock::new(),
            metadata_tree: OnceLock::new(),
            dimension_extents: OnceLock::new(),
        })
    }

    /// Open a NetCDF-4 file from disk.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_options(path, crate::NcOpenOptions::default())
    }

    /// Open a NetCDF-4 file from disk with custom options.
    pub fn open_with_options(path: &Path, options: crate::NcOpenOptions) -> Result<Self> {
        let metadata_mode = options.metadata_mode;
        let storage_mode = crate::to_hdf5_storage_mode(options.storage_mode);
        let hdf5 = Hdf5File::open_with_storage_mode(path, storage_mode, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode)
    }

    /// Open a NetCDF-4 file from in-memory bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Self::from_bytes_with_options(data, crate::NcOpenOptions::default())
    }

    /// Open a NetCDF-4 file from in-memory bytes with custom options.
    pub fn from_bytes_with_options(data: &[u8], options: crate::NcOpenOptions) -> Result<Self> {
        let metadata_mode = options.metadata_mode;
        let hdf5 = Hdf5File::from_bytes_with_options(data, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode)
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
        let hdf5 = Hdf5File::from_storage_with_options(storage, options.into())?;
        Nc4File::from_hdf5(hdf5, metadata_mode)
    }

    /// The root group.
    pub fn root_group(&self) -> Result<&NcGroup> {
        if let Some(group) = self.metadata_tree.get() {
            return Ok(group);
        }
        let metadata_tree = groups::build_group_at_path_with_extents(
            &self.hdf5,
            "/",
            self.metadata_mode,
            true,
            !self.is_plain_hdf5,
            self.dimension_extents()?,
        )?;
        let _ = self.metadata_tree.set(metadata_tree);
        self.metadata_tree
            .get()
            .ok_or_else(|| Error::InvalidData("metadata tree was not initialized".to_string()))
    }

    /// Check if this file uses the classic data model (`_nc3_strict`).
    ///
    /// This checks the raw HDF5 root group attributes (before the internal
    /// attribute filter removes `_nc3_strict`).
    pub fn is_classic_model(&self) -> bool {
        self.hdf5
            .root_group()
            .ok()
            .and_then(|g| g.attribute("_nc3_strict").ok())
            .is_some()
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

    /// Extract a metadata-only [`hdf5_reader::ChunkManifest`] for `path` without reading payload bytes.
    pub fn chunk_manifest(&self, path: &str) -> Result<hdf5_reader::ChunkManifest> {
        let normalized = format!("/{}", path.trim_matches('/'));
        Ok(self.hdf5.chunk_manifest(&normalized)?)
    }

    /// Extract metadata-only [`hdf5_reader::ChunkManifest`] entries for every dataset in the file.
    pub fn chunk_manifests(&self) -> Result<Vec<(String, hdf5_reader::ChunkManifest)>> {
        Ok(self.hdf5.chunk_manifests()?)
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
            ManifestLayout::External => crate::types::NcStorageLayout::External,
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
        Ok(raw.mapv(|b| b.0))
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
                let bytes: Vec<u8> = arr.iter().copied().collect();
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
                let bytes: Vec<u8> = arr.iter().copied().collect();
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
    fn dimension_extents(&self) -> Result<&groups::DimensionExtents> {
        if let Some(extents) = self.dimension_extents.get() {
            return Ok(extents);
        }
        let extents = groups::collect_dimension_extents(&self.hdf5)?;
        let _ = self.dimension_extents.set(extents);
        self.dimension_extents
            .get()
            .ok_or_else(|| Error::InvalidData("dimension extents were not initialized".to_string()))
    }

    fn dataset(&self, path: &str) -> Result<hdf5_reader::Dataset> {
        let normalized = normalize_dataset_path(path)?;
        let dataset = self.resolve_hdf5_dataset(normalized)?;
        if dataset
            .max_dims()
            .is_some_and(|dims| dims.contains(&u64::MAX))
        {
            let shape = self.variable(normalized)?.shape();
            Ok(dataset.with_padded_shape(&shape)?)
        } else {
            Ok(dataset)
        }
    }

    fn resolve_hdf5_dataset(&self, normalized: &str) -> Result<hdf5_reader::Dataset> {
        let (parent, leaf) = match normalized.rsplit_once('/') {
            Some((parent, leaf)) => (Some(parent), leaf),
            None => (None, normalized),
        };
        if !self.is_plain_hdf5 {
            let prefixed = match parent {
                Some(parent) => format!("{parent}/{}{leaf}", variables::NON_COORD_PREPEND),
                None => format!("{}{leaf}", variables::NON_COORD_PREPEND),
            };
            match self.hdf5.dataset(&prefixed) {
                Ok(dataset) if !dimensions::is_dimension_scale(&dataset) => return Ok(dataset),
                Ok(_) => {}
                Err(err) if is_hdf5_dataset_not_found(&err) => {}
                Err(err) => return Err(err.into()),
            }
            if leaf.starts_with(variables::NON_COORD_PREPEND)
                && leaf.len() > variables::NON_COORD_PREPEND.len()
            {
                return Err(Error::VariableNotFound(normalized.to_string()));
            }
        }
        let dataset = self.hdf5.dataset(normalized)?;
        if !self.is_plain_hdf5 && variables::is_dimension_only_scale(&dataset, false)? {
            return Err(Error::VariableNotFound(normalized.to_string()));
        }
        Ok(dataset)
    }

    fn root_metadata(&self) -> Result<&NcGroup> {
        if let Some(group) = self.root_metadata.get() {
            return Ok(group);
        }
        let root_metadata = groups::build_group_at_path_with_extents(
            &self.hdf5,
            "/",
            self.metadata_mode,
            false,
            !self.is_plain_hdf5,
            self.dimension_extents()?,
        )?;
        let _ = self.root_metadata.set(root_metadata);
        self.root_metadata
            .get()
            .ok_or_else(|| Error::InvalidData("root metadata was not initialized".to_string()))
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

fn to_hdf5_slice_info(selection: &crate::types::NcSliceInfo) -> hdf5_reader::SliceInfo {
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

fn dataset_nc_type(dataset: &hdf5_reader::Dataset) -> Result<NcType> {
    self::types::hdf5_to_nc_type(dataset.dtype()).map_err(|err| {
        Error::InvalidData(format!(
            "dataset '{}' cannot be mapped to a NetCDF-4 type: {err}",
            dataset.name()
        ))
    })
}
