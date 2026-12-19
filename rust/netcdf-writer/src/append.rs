//! Incremental NetCDF-4 (HDF5 v2/v3) appender supporting `append_dim`,
//! chunk-scoped `region` updates, and adding new variables without rewriting
//! untouched chunks on disk.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::Path;

use hdf5_writer::{
    AttributeBuilder as H5AttributeBuilder, ExistingDatasetInfo, FilterDescription as H5FilterDesc,
    Hdf5Appender, StreamingDatasetDef, FILTER_DEFLATE as H5_FILTER_DEFLATE,
    FILTER_FLETCHER32 as H5_FILTER_FLETCHER32, FILTER_SHUFFLE as H5_FILTER_SHUFFLE,
    UNLIMITED as H5_UNLIMITED,
};
use netcdf_core::{NcAttrValue, NcAttribute, NcType};

use crate::{
    checked_add, checked_mul_u64, checked_shape_elements, hdf5_error_to_unsupported,
    nc4_default_chunk_shape, nc4_hdf5_element_size, nc_attr_to_hdf5, nc_fill_time_to_hdf5,
    nc_type_to_hdf5, require_usize, validate_path_name, Error, NcFillMode, NcFillTime,
    NcFillValueType, NcWriteType, Result,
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
            attributes: Vec::new(),
        }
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
        let mut le = Vec::with_capacity(T::nc_type().size()?);
        value.write_one_le(&mut le);
        self.fill_value_le = Some(le);
        self.attributes.push(NcAttribute {
            name: "_FillValue".to_string(),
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
}

impl Nc4Appender<File> {
    /// Open an existing NetCDF-4 file for read-write incremental updates.
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        Self::open(file)
    }
}

impl<F: Read + Write + Seek> Nc4Appender<F> {
    /// Open an existing NetCDF-4 stream/file for incremental updates without
    /// reading existing chunk payloads.
    pub fn open(file: F) -> Result<Self> {
        let mut h5 = Hdf5Appender::open(file).map_err(hdf5_error_to_unsupported)?;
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

        let mut var_dims = BTreeMap::new();
        for path in &paths {
            let Some(info) = h5.dataset_info(path).cloned() else {
                continue;
            };
            if is_dimension_scale(&info) && !dims.get(path).is_some_and(|d| d.is_coordinate_var) {
                continue;
            }
            if is_dimension_scale(&info) {
                let mut dnames = vec![path.clone()];
                if let Some(coords_attr) = info.attribute("_Netcdf4Coordinates") {
                    let mut by_id: BTreeMap<u32, String> =
                        dims.values().map(|d| (d.dim_id, d.name.clone())).collect();
                    let mut parsed = Vec::new();
                    for chunk in coords_attr.raw_data.chunks_exact(4) {
                        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        if let Some(n) = by_id.remove(&id) {
                            parsed.push(n);
                        }
                    }
                    if parsed.len() == info.shape.len() {
                        dnames = parsed;
                    }
                }
                var_dims.insert(path.clone(), dnames);
                continue;
            }
            if let Some(dim_list) = info.attribute("DIMENSION_LIST") {
                let mut resolved = Vec::new();
                for entry in dim_list.raw_data.chunks_exact(16) {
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
                            resolved.push(dname.clone());
                        }
                    }
                }
                if resolved.len() == info.shape.len() {
                    var_dims.insert(path.clone(), resolved);
                }
            }
        }

        Ok(Self { h5, dims, var_dims })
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

    pub fn variable_shape(&self, name: &str) -> Result<Vec<u64>> {
        let key = name.trim_matches('/');
        self.h5
            .dataset_info(key)
            .map(|i| i.shape.clone())
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{key}' not found")))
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
        let start = dim.size;
        let new_size = checked_add(start, count, "appended dimension size")?;
        let mut coord_written = false;

        for entry in entries {
            let var_key = entry.var_name.trim_matches('/');
            let info = self
                .h5
                .dataset_info(var_key)
                .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
                .clone();
            let dnames = self
                .var_dims
                .get(var_key)
                .ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "variable '{var_key}' has unresolved dimension mapping"
                    ))
                })?
                .clone();
            let axis = dnames.iter().position(|n| n == &dim_key).ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "variable '{var_key}' does not span dimension '{dim_key}'"
                ))
            })?;
            let elem_size = entry.dtype.size()?;
            if elem_size != info.element_size {
                return Err(Error::TypeMismatch {
                    expected: format!("{}-byte element", info.element_size),
                    actual: format!("{elem_size}-byte element"),
                });
            }
            let mut origin = vec![0u64; info.shape.len()];
            origin[axis] = start;
            let mut slab_shape = info.shape.clone();
            slab_shape[axis] = count;
            self.h5
                .write_slab(var_key, &origin, &slab_shape, entry.native_le_bytes)
                .map_err(hdf5_error_to_unsupported)?;
            if var_key == dim.scale_path {
                coord_written = true;
            }
        }

        if !dim.is_coordinate_var || !coord_written {
            self.h5
                .extend_unlimited_zeros(&dim.scale_path, new_size)
                .map_err(hdf5_error_to_unsupported)?;
        }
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
        for &v in values {
            v.write_one_le(&mut le_bytes);
        }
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
        let var_key = var_name.trim_matches('/');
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
        for &v in values {
            v.write_one_le(&mut le_bytes);
        }
        self.h5
            .write_slab(var_key, origin, shape, &le_bytes)
            .map_err(hdf5_error_to_unsupported)?;
        // Sync any unlimited dimensions that grew during this region write.
        if let (Some(info), Some(dnames)) = (
            self.h5.dataset_info(var_key).cloned(),
            self.var_dims.get(var_key).cloned(),
        ) {
            for (dname, &extent) in dnames.iter().zip(&info.shape) {
                if let Some(dim) = self.dims.get_mut(dname) {
                    if dim.is_unlimited && extent > dim.size {
                        dim.size = extent;
                        let sp = dim.scale_path.clone();
                        let is_coord = dim.is_coordinate_var;
                        if !is_coord {
                            self.h5
                                .extend_unlimited_zeros(&sp, extent)
                                .map_err(hdf5_error_to_unsupported)?;
                        }
                    }
                }
            }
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
        for &v in values {
            v.write_one_le(&mut le_bytes);
        }
        self.add_variable_raw_le(spec, Some(&le_bytes))
    }

    /// Add a brand-new variable using raw native little-endian bytes (or `None`
    /// for lazy `no_fill` / fill-only allocation).
    pub fn add_variable_raw_le(
        &mut self,
        spec: &AppendVariableSpec,
        raw_le_bytes: Option<&[u8]>,
    ) -> Result<()> {
        let var_key = validate_path_name(spec.name.clone(), "variable")?;
        if self.var_dims.contains_key(&var_key) {
            return Err(Error::InvalidDefinition(format!(
                "variable '{var_key}' already exists"
            )));
        }

        let mut shape = Vec::with_capacity(spec.dim_names.len());
        let mut has_unlimited = false;
        let mut target_refs = Vec::with_capacity(spec.dim_names.len());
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
            target_refs.push(vec![dim.scale_path.clone()]);
            scale_addrs.insert(dim.scale_path.clone(), dim.scale_address);
            resolved_dims.push(dkey.to_string());
        }

        let elem_size = nc4_hdf5_element_size(&spec.dtype)?;
        if let Some(bytes) = raw_le_bytes {
            let expected = require_usize(
                checked_mul_u64(
                    checked_shape_elements(&shape, "new variable element count")?,
                    u64::try_from(elem_size).unwrap_or(0),
                    "new variable byte size",
                )?,
                "new variable byte size",
            )?;
            if bytes.len() != expected {
                return Err(Error::DataLengthMismatch {
                    expected,
                    actual: bytes.len(),
                });
            }
        }

        let fill_time = nc_fill_time_to_hdf5(spec.fill_time.unwrap_or(match spec.fill_mode {
            NcFillMode::NoFill => NcFillTime::Never,
            NcFillMode::Fill => NcFillTime::IfSet,
        }));
        let mut def =
            StreamingDatasetDef::new(&var_key, nc_type_to_hdf5(&spec.dtype)?, shape.clone())
                .fill_time(fill_time);
        if let Some(fv) = &spec.fill_value_le {
            def = def.fill_value(fv.clone());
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
        let has_filters = spec.shuffle || spec.deflate_level.is_some() || spec.fletcher32;
        let chunk_shape = match &spec.chunk_shape {
            Some(cs) => Some(cs.clone()),
            None if has_unlimited || has_filters => {
                Some(nc4_default_chunk_shape(&shape, elem_size)?)
            }
            None => None,
        };
        if let Some(cs) = chunk_shape {
            def = def.chunked(cs);
        }
        if spec.shuffle {
            def = def.filter(H5FilterDesc {
                id: H5_FILTER_SHUFFLE,
                name: None,
                client_data: Vec::new(),
            });
        }
        if let Some(level) = spec.deflate_level {
            def = def.filter(H5FilterDesc {
                id: H5_FILTER_DEFLATE,
                name: None,
                client_data: vec![u32::from(level)],
            });
        }
        if spec.fletcher32 {
            def = def.filter(H5FilterDesc {
                id: H5_FILTER_FLETCHER32,
                name: None,
                client_data: Vec::new(),
            });
        }

        if resolved_dims.is_empty() {
            def = def.attribute(crate::empty_dimension_list_attribute());
        } else {
            def = def.attribute(H5AttributeBuilder::vlen_object_references(
                "DIMENSION_LIST",
                target_refs,
            ));
        }
        for attr in &spec.attributes {
            def = def.attribute(nc_attr_to_hdf5(attr)?);
        }

        self.h5
            .add_dataset(&def, raw_le_bytes, &scale_addrs)
            .map_err(hdf5_error_to_unsupported)?;
        self.var_dims.insert(var_key, resolved_dims);
        Ok(())
    }

    /// Flush all metadata/EOF updates and return the underlying file.
    pub fn finish(self) -> Result<F> {
        self.h5.finish().map_err(hdf5_error_to_unsupported)
    }
}

fn is_dimension_scale(info: &ExistingDatasetInfo) -> bool {
    info.attribute("CLASS")
        .is_some_and(|a| a.raw_data.starts_with(b"DIMENSION_SCALE"))
}
