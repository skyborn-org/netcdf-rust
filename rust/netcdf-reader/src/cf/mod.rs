//! CF Conventions support for NetCDF files.
//!
//! This module provides helpers for interpreting NetCDF data according to
//! the [CF (Climate and Forecast) Conventions](https://cfconventions.org/):
//!
//! - **Axis identification** (`axes`): Determines coordinate variable roles
//!   (T, X, Y, Z) from coordinate and auxiliary (`coordinates`) variables.
//! - **CRS extraction** (`crs`): Parses single and multi-mapping `grid_mapping`
//!   attributes across CF-1.11/1.12 Appendix F projections and `healpix`.
//! - **Time decoding** (`time`): Parses CF time units (incl. CF-1.9, CDO, and
//!   timedelta units), WRF character `Times`, and non-coordinate time variables.
//! - **Bounds and metadata** (`bounds`): Resolves `bounds`, `climatology`,
//!   `cell_methods`, `formula_terms`, and `ancillary_variables`.
//! - **Unstructured & staggered grids** (`grids`): Parses UGRID `mesh_topology`
//!   and SGRID `grid_topology` with exact integer connectivity decoding.
//! - **Discrete sampling geometries** (`dsg`): Discovers and partitions CF
//!   orthogonal, contiguous ragged, indexed ragged, and two-level DSG layouts.

pub mod axes;
pub mod bounds;
pub mod crs;
pub mod dsg;
pub mod grids;
pub mod lint;
pub mod time;

pub use axes::{
    discover_auxiliary_axes, discover_auxiliary_axes_in_tree, discover_coordinate_axes,
    discover_variable_axes, identify_axis, parse_coordinates_attribute, CfAuxiliaryCoordinate,
    CfAxisType, CfCoordinateAxis,
};
pub use bounds::{
    find_ancillary_variables, find_ancillary_variables_in_tree, find_bounds_variable,
    find_bounds_variable_in_tree, find_climatology_variable, find_climatology_variable_in_tree,
    parse_cell_methods, parse_formula_terms, resolve_formula_terms, resolve_formula_terms_in_tree,
    CellBounds, CfCellMethod,
};
pub use crs::{
    extract_all_crs, extract_all_crs_in_tree, extract_crs, extract_crs_in_tree,
    parse_geostationary_axis, parse_grid_mapping, parse_grid_mapping_attr,
    parse_grid_mapping_checked, scan_angle_to_geodetic, scan_angle_to_projection_meters,
    validate_grid_mapping, CfCrs, CfGridMapping, CfGridMappingEntry, GeostationaryParams,
    GridMappingRef, SweepAngleAxis,
};
pub use dsg::{
    compose_two_level_partitions, detect_dsg_layout, dsg_incomplete_valid_lengths,
    dsg_instance_indices, dsg_two_level_indices, partition_contiguous_counts,
    partition_indexed_rows, read_dsg_instance, DsgFeatureType, DsgInstanceIndex, DsgLayout,
    DsgRole, DsgStorageLayout, DsgTwoLevelPartition,
};
pub use grids::{
    discover_sgrid_topologies, discover_ugrid_topologies, discover_ugrid_variables,
    parse_sgrid_dimension_mappings, read_ugrid_connectivity, CsrConnectivity,
    SgridDimensionMapping, SgridPadding, SgridTopology, UgridConnectivity, UgridDataVarRef,
    UgridLocation, UgridTopology,
};
pub use time::{
    decode_char_times, decode_day_as_format, decode_string_times,
    decode_time_coordinate_values_exact, decode_time_exact, decode_timedelta, decode_timedeltas,
    decode_times_exact, discover_forecast_time_pair, discover_time_coordinates,
    discover_time_coordinates_with_errors, discover_time_variables,
    discover_variable_time_coordinate, is_char_time_variable, parse_datetime_string,
    parse_time_kind, parse_time_units, parse_time_units_legacy, time_kind_from_variable,
    time_ref_from_variable, CfCalendar, CfDate, CfDateTime, CfTimeCoordinate,
    CfTimeCoordinatesWithErrors, CfTimeKind, CfTimeOfDay, CfTimeRef, CfTimeUnit, CfTimeVariable,
    CfTimeVariablesWithErrors,
};

use crate::error::{Error, Result};
use crate::types::{NcAttrValue, NcGroup, NcType, NcVariable};
use crate::NcFile;

/// Exact integer array preserving on-disk integer dtype (never routed through `f64`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawIntegerArray {
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
}

impl RawIntegerArray {
    pub fn len(&self) -> usize {
        match self {
            Self::I8(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> NcType {
        match self {
            Self::I8(_) => NcType::Byte,
            Self::U8(_) => NcType::UByte,
            Self::I16(_) => NcType::Short,
            Self::U16(_) => NcType::UShort,
            Self::I32(_) => NcType::Int,
            Self::U32(_) => NcType::UInt,
            Self::I64(_) => NcType::Int64,
            Self::U64(_) => NcType::UInt64,
        }
    }

    pub fn get_i128(&self, index: usize) -> Option<i128> {
        match self {
            Self::I8(v) => v.get(index).map(|&x| i128::from(x)),
            Self::U8(v) => v.get(index).map(|&x| i128::from(x)),
            Self::I16(v) => v.get(index).map(|&x| i128::from(x)),
            Self::U16(v) => v.get(index).map(|&x| i128::from(x)),
            Self::I32(v) => v.get(index).map(|&x| i128::from(x)),
            Self::U32(v) => v.get(index).map(|&x| i128::from(x)),
            Self::I64(v) => v.get(index).map(|&x| i128::from(x)),
            Self::U64(v) => v.get(index).map(|&x| i128::from(x)),
        }
    }
}

/// Read an integer variable without converting values through floating-point.
pub fn read_raw_integer_array(file: &NcFile, name: &str) -> Result<RawIntegerArray> {
    let var = file.variable(name)?;
    match &var.dtype {
        NcType::Byte => Ok(RawIntegerArray::I8(
            file.read_variable::<i8>(name)?.into_iter().collect(),
        )),
        NcType::UByte => Ok(RawIntegerArray::U8(
            file.read_variable::<u8>(name)?.into_iter().collect(),
        )),
        NcType::Short => Ok(RawIntegerArray::I16(
            file.read_variable::<i16>(name)?.into_iter().collect(),
        )),
        NcType::UShort => Ok(RawIntegerArray::U16(
            file.read_variable::<u16>(name)?.into_iter().collect(),
        )),
        NcType::Int => Ok(RawIntegerArray::I32(
            file.read_variable::<i32>(name)?.into_iter().collect(),
        )),
        NcType::UInt => Ok(RawIntegerArray::U32(
            file.read_variable::<u32>(name)?.into_iter().collect(),
        )),
        NcType::Int64 => Ok(RawIntegerArray::I64(
            file.read_variable::<i64>(name)?.into_iter().collect(),
        )),
        NcType::UInt64 => Ok(RawIntegerArray::U64(
            file.read_variable::<u64>(name)?.into_iter().collect(),
        )),
        other => Err(Error::TypeMismatch {
            expected: "integer variable".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

/// Extract an exact integer scalar attribute without converting through `f64`.
pub(crate) fn integer_attr_i128(var: &NcVariable, name: &str) -> Result<Option<i128>> {
    let Some(attr) = var.attribute(name) else {
        return Ok(None);
    };
    let val = match &attr.value {
        NcAttrValue::Bytes(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UBytes(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::Shorts(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UShorts(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::Ints(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UInts(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::Int64s(v) => v.first().map(|&x| i128::from(x)),
        NcAttrValue::UInt64s(v) => v.first().map(|&x| i128::from(x)),
        other => {
            return Err(Error::InvalidData(format!(
                "attribute '{name}' on '{}' must be an integer, got {other:?}",
                var.name
            )));
        }
    };
    Ok(val)
}

/// Split a whitespace-separated list of NetCDF variable names.
pub(crate) fn split_whitespace_names(raw: &str) -> Vec<String> {
    raw.split_whitespace().map(str::to_string).collect()
}

/// Parse `"key1: val1 key2: val2 ..."` CF attribute syntax (e.g., `formula_terms`).
pub(crate) fn split_key_value_pairs(raw: &str, attr_name: &str) -> Result<Vec<(String, String)>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let mut pairs = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let key_tok = tokens[idx];
        let (key, next_idx) = if let Some(stripped) = key_tok.strip_suffix(':') {
            (stripped, idx + 1)
        } else if tokens.get(idx + 1).is_some_and(|next| *next == ":") {
            (key_tok, idx + 2)
        } else {
            return Err(Error::InvalidData(format!(
                "invalid {attr_name} '{raw}': expected '<key>: <value>'"
            )));
        };
        if key.is_empty() {
            return Err(Error::InvalidData(format!(
                "empty key in {attr_name} '{raw}'"
            )));
        }
        let Some(&val) = tokens.get(next_idx) else {
            return Err(Error::InvalidData(format!(
                "missing value for '{key}' in {attr_name} '{raw}'"
            )));
        };
        pairs.push((key.to_string(), val.to_string()));
        idx = next_idx + 1;
    }
    Ok(pairs)
}

/// Groups from the variable's own group up to the root group (nearest first).
pub(crate) fn ancestor_groups<'a>(root: &'a NcGroup, name: &str) -> Vec<&'a NcGroup> {
    let mut path = parent_group_path(name);
    let mut groups = Vec::new();
    loop {
        if let Some(group) = root.group(path) {
            groups.push(group);
        }
        if path.is_empty() {
            break;
        }
        path = path
            .rsplit_once('/')
            .map(|(parent, _)| parent)
            .unwrap_or("");
    }
    groups
}

fn parent_group_path(path: &str) -> &str {
    let trimmed = path.trim_matches('/');
    trimmed
        .rsplit_once('/')
        .map(|(group_path, _)| group_path)
        .unwrap_or("")
}

impl NcFile {
    /// Resolve auxiliary and curvilinear coordinates listed in `name`'s `coordinates` attribute.
    pub fn cf_variable_auxiliary_axes(&self, name: &str) -> Result<Vec<CfAuxiliaryCoordinate<'_>>> {
        let variable = self.variable(name)?;
        Ok(discover_auxiliary_axes_in_tree(
            self.root_group()?,
            variable,
            name,
        ))
    }

    /// Resolve all CF `grid_mapping` entries (including CF-1.7+ multi-mapping syntax).
    pub fn cf_variable_grid_mappings(&self, name: &str) -> Result<Vec<CfGridMappingEntry>> {
        let variable = self.variable(name)?;
        Ok(extract_all_crs_in_tree(self.root_group()?, variable, name))
    }

    /// Resolve the CF `climatology` variable for `name`, walking ancestor groups.
    pub fn cf_variable_climatology(&self, name: &str) -> Result<Option<&NcVariable>> {
        let variable = self.variable(name)?;
        Ok(find_climatology_variable_in_tree(
            self.root_group()?,
            variable,
            name,
        ))
    }

    /// Parse CF `cell_methods` entries declared on `name`.
    pub fn cf_variable_cell_methods(&self, name: &str) -> Result<Vec<CfCellMethod>> {
        let variable = self.variable(name)?;
        let Some(raw) = variable
            .attribute("cell_methods")
            .and_then(|a| a.value.as_string())
        else {
            return Ok(Vec::new());
        };
        parse_cell_methods(&raw)
    }

    /// Resolve CF `formula_terms` variable references for a parametric vertical coordinate.
    pub fn cf_variable_formula_terms(&self, name: &str) -> Result<Vec<(String, &NcVariable)>> {
        let variable = self.variable(name)?;
        resolve_formula_terms_in_tree(self.root_group()?, variable, name)
    }

    /// Resolve CF `ancillary_variables` referenced by `name`.
    pub fn cf_variable_ancillary_variables(&self, name: &str) -> Result<Vec<&NcVariable>> {
        let variable = self.variable(name)?;
        Ok(find_ancillary_variables_in_tree(
            self.root_group()?,
            variable,
            name,
        ))
    }

    /// Discover all CF time variables in a group (numeric `since`/CDO/timedelta, scalar, and char `Times`).
    pub fn cf_time_variables(&self, group_path: &str) -> Result<CfTimeVariablesWithErrors<'_>> {
        let group = self.group(group_path)?;
        Ok(discover_time_variables(group))
    }

    /// Read and decode a WRF-style rank-2 `NC_CHAR` time variable (e.g., `Times`).
    pub fn cf_read_char_times(&self, name: &str) -> Result<Vec<CfDateTime>> {
        let var = self.variable(name)?;
        let raw = self.read_char_bytes(name)?;
        let bytes: Vec<u8> = raw.iter().copied().collect();
        decode_char_times(var, &bytes)
    }

    /// Discover UGRID `mesh_topology` variables in a group.
    pub fn cf_ugrid_topologies(&self, group_path: &str) -> Result<Vec<UgridTopology>> {
        let group = self.group(group_path)?;
        discover_ugrid_topologies(group)
    }

    /// Discover UGRID data-variable associations (`mesh` + `location`) in a group.
    pub fn cf_ugrid_variables(&self, group_path: &str) -> Result<Vec<UgridDataVarRef>> {
        let group = self.group(group_path)?;
        discover_ugrid_variables(group)
    }

    /// Read a UGRID connectivity variable preserving its exact integer dtype,
    /// `start_index`, and integer `_FillValue`.
    pub fn read_ugrid_connectivity(
        &self,
        name: &str,
        entity_dimension: Option<&str>,
    ) -> Result<UgridConnectivity> {
        grids::read_ugrid_connectivity(self, name, entity_dimension)
    }

    /// Discover and validate SGRID `grid_topology` variables in a group.
    pub fn cf_sgrid_topologies(&self, group_path: &str) -> Result<Vec<SgridTopology>> {
        let group = self.group(group_path)?;
        discover_sgrid_topologies(group)
    }

    /// Detect CF Discrete Sampling Geometry metadata in a group.
    pub fn dsg_layout(&self, group_path: &str) -> Result<Option<DsgLayout>> {
        let group = self.group(group_path)?;
        detect_dsg_layout(group)
    }

    /// Resolve per-instance observation slices/indices for a DSG layout.
    pub fn dsg_instance_indices(
        &self,
        layout: &DsgLayout,
    ) -> Result<Vec<(usize, DsgInstanceIndex)>> {
        dsg::dsg_instance_indices(self, layout)
    }

    /// Resolve hierarchical outer -> inner -> observation indices for a two-level DSG layout.
    pub fn dsg_two_level_indices(&self, layout: &DsgLayout) -> Result<DsgTwoLevelPartition> {
        dsg::dsg_two_level_indices(self, layout)
    }

    /// Compute valid coordinate counts per instance for an incomplete 2-D DSG array.
    pub fn dsg_incomplete_valid_lengths(&self, coord_var_name: &str) -> Result<Vec<usize>> {
        dsg::dsg_incomplete_valid_lengths(self, coord_var_name)
    }

    /// Read all observations for one DSG instance as typed values.
    pub fn read_dsg_instance<T: crate::NcReadable>(
        &self,
        var_name: &str,
        layout: &DsgLayout,
        instance: usize,
    ) -> Result<Vec<T>> {
        dsg::read_dsg_instance(self, var_name, layout, instance)
    }
}
