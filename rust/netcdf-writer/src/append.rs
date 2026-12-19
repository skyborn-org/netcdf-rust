//! Incremental NetCDF-4 (HDF5 v2/v3) appender supporting `append_dim`,
//! chunk-scoped `region` updates, and adding new variables without rewriting
//! untouched chunks on disk.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::Path;

use hdf5_writer::{
    AttributeBuilder as H5AttributeBuilder, Datatype as H5Datatype, ExistingDatasetInfo,
    FillTime as H5FillTime, FilterDescription as H5FilterDesc, Hdf5Appender, StreamingDatasetDef,
    FILTER_DEFLATE as H5_FILTER_DEFLATE, FILTER_FLETCHER32 as H5_FILTER_FLETCHER32,
    FILTER_SHUFFLE as H5_FILTER_SHUFFLE, UNLIMITED as H5_UNLIMITED,
};
use netcdf_core::{NcAttrValue, NcAttribute, NcType};

use crate::{
    checked_add, checked_mul_u64, checked_shape_elements, fill_value_from_attr,
    hdf5_error_to_unsupported, nc4_default_chunk_shape, nc4_default_fill_bytes,
    nc4_hdf5_element_size, nc_attr_to_hdf5, nc_fill_time_to_hdf5, nc_type_to_hdf5, require_usize,
    validate_path_name, Error, NcFillMode, NcFillTime, NcFillValueType, NcWriteType, Result,
    FILL_VALUE_ATTR_NAME, NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT,
    NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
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

        // Validate every entry (existence, dimension mapping, exact datatype) before mutating.
        let mut validated = Vec::with_capacity(entries.len());
        let mut written_vars = BTreeSet::new();
        for entry in entries {
            let var_key = entry.var_name.trim_matches('/').to_string();
            let info = self
                .h5
                .dataset_info(&var_key)
                .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
                .clone();
            let dnames = self
                .var_dims
                .get(&var_key)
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
            validate_appender_dtype(&entry.dtype, &info)?;
            let mut origin = vec![0u64; info.shape.len()];
            origin[axis] = start;
            let mut slab_shape = info.shape.clone();
            slab_shape[axis] = count;
            written_vars.insert(var_key.clone());
            validated.push((var_key, origin, slab_shape, entry.native_le_bytes));
        }

        let mut coord_written = false;
        for (var_key, origin, slab_shape, native_le_bytes) in validated {
            self.h5
                .write_slab(&var_key, &origin, &slab_shape, native_le_bytes)
                .map_err(hdf5_error_to_unsupported)?;
            if var_key == dim.scale_path {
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
        let var_key = var_name.trim_matches('/').to_string();
        let info = self
            .h5
            .dataset_info(&var_key)
            .ok_or_else(|| Error::InvalidDefinition(format!("variable '{var_key}' not found")))?
            .clone();
        validate_appender_dtype(&T::nc_type(), &info)?;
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
            .write_slab(&var_key, origin, shape, &le_bytes)
            .map_err(hdf5_error_to_unsupported)?;
        // Sync any unlimited dimensions (plus their scale/coord and sibling vars)
        // that grew during this region write.
        let mut grown = Vec::new();
        if let (Some(updated_info), Some(dnames)) = (
            self.h5.dataset_info(&var_key).cloned(),
            self.var_dims.get(&var_key).cloned(),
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
        skip.insert(var_key.clone());
        for dim in grown {
            if var_key != dim.scale_path {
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

        let eff_fill_time = spec.fill_time.unwrap_or(match spec.fill_mode {
            NcFillMode::NoFill => NcFillTime::Never,
            NcFillMode::Fill => NcFillTime::IfSet,
        });
        let fill_time = nc_fill_time_to_hdf5(eff_fill_time);
        let mut resolved_fill_le = spec.fill_value_le.clone();
        for attr in &spec.attributes {
            if attr.name == FILL_VALUE_ATTR_NAME {
                let manual = fill_value_from_attr(&spec.dtype, &attr.value)?;
                if let Some(existing) = &resolved_fill_le {
                    if existing != &manual.hdf5_bytes {
                        return Err(Error::InvalidDefinition(format!(
                            "variable '{var_key}' has conflicting fill_value and _FillValue attribute"
                        )));
                    }
                } else {
                    resolved_fill_le = Some(manual.hdf5_bytes);
                }
            }
        }
        let effective_fill_bytes = if let Some(fv) = resolved_fill_le {
            Some(fv)
        } else {
            nc4_default_fill_bytes(&spec.dtype, eff_fill_time, None)?
        };
        let mut def =
            StreamingDatasetDef::new(&var_key, nc_type_to_hdf5(&spec.dtype)?, shape.clone())
                .fill_time(fill_time);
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

        let var_addr = self
            .h5
            .add_dataset(&def, raw_le_bytes, &scale_addrs)
            .map_err(hdf5_error_to_unsupported)?;
        for (dim_idx, dkey) in resolved_dims.iter().enumerate() {
            let scale_path = self.dims[dkey].scale_path.clone();
            if var_key == scale_path {
                continue;
            }
            let dim_index_u32 = u32::try_from(dim_idx).map_err(|_| {
                Error::InvalidDefinition("dimension index exceeds u32 capacity".into())
            })?;
            self.h5
                .append_reference_list_entry(&scale_path, var_addr, dim_index_u32)
                .map_err(hdf5_error_to_unsupported)?;
        }
        self.var_dims.insert(var_key, resolved_dims);
        Ok(())
    }

    fn extend_coord_or_scale(&mut self, dim: &DiscoveredDimension, new_size: u64) -> Result<()> {
        if !dim.is_coordinate_var {
            return self
                .h5
                .extend_unlimited_zeros(&dim.scale_path, new_size)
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
            let Some(info) = self.h5.dataset_info(&sib_key).cloned() else {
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
                            .write_slab(&sib_key, &origin, &slab_shape, &fill_buf)
                            .map_err(hdf5_error_to_unsupported)?;
                        cur_shape[axis] = new_size;
                    }
                    if cur_shape != info.shape {
                        self.h5
                            .extend_dataset_shape(&sib_key, &cur_shape)
                            .map_err(hdf5_error_to_unsupported)?;
                    }
                    continue;
                }
            }
            self.h5
                .extend_dataset_shape(&sib_key, &target_shape)
                .map_err(hdf5_error_to_unsupported)?;
        }
        Ok(())
    }

    /// Flush all metadata/EOF updates and return the underlying file.
    pub fn finish(self) -> Result<F> {
        self.h5.finish().map_err(hdf5_error_to_unsupported)
    }
}

fn validate_appender_dtype(dtype: &NcType, info: &ExistingDatasetInfo) -> Result<()> {
    let expected = nc_type_to_hdf5(dtype)?;
    if expected != info.datatype {
        return Err(Error::TypeMismatch {
            expected: format!("{:?}", info.datatype),
            actual: format!("{dtype:?}"),
        });
    }
    Ok(())
}

fn default_native_fill_for_h5_dtype(dtype: &H5Datatype) -> Option<Vec<u8>> {
    match dtype {
        H5Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => Some(vec![NC_FILL_BYTE as u8]),
        H5Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => Some(vec![NC_FILL_UBYTE]),
        H5Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => Some(NC_FILL_SHORT.to_le_bytes().to_vec()),
        H5Datatype::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => Some(NC_FILL_USHORT.to_le_bytes().to_vec()),
        H5Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        } => Some(NC_FILL_INT.to_le_bytes().to_vec()),
        H5Datatype::FixedPoint {
            size: 4,
            signed: false,
            ..
        } => Some(NC_FILL_UINT.to_le_bytes().to_vec()),
        H5Datatype::FixedPoint {
            size: 8,
            signed: true,
            ..
        } => Some(NC_FILL_INT64.to_le_bytes().to_vec()),
        H5Datatype::FixedPoint {
            size: 8,
            signed: false,
            ..
        } => Some(NC_FILL_UINT64.to_le_bytes().to_vec()),
        H5Datatype::FloatingPoint { size: 4, .. } => Some(NC_FILL_FLOAT.to_le_bytes().to_vec()),
        H5Datatype::FloatingPoint { size: 8, .. } => Some(NC_FILL_DOUBLE.to_le_bytes().to_vec()),
        H5Datatype::String { .. } => Some(vec![NC_FILL_CHAR]),
        _ => None,
    }
}

fn repeat_fill_pattern(elem_count: usize, pattern: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(elem_count.saturating_mul(pattern.len()));
    for _ in 0..elem_count {
        out.extend_from_slice(pattern);
    }
    out
}

fn is_dimension_scale(info: &ExistingDatasetInfo) -> bool {
    info.attribute("CLASS")
        .is_some_and(|a| a.raw_data.starts_with(b"DIMENSION_SCALE"))
}
