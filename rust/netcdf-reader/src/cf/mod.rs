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
//!   `cell_methods`, `cell_measures`, `formula_terms`, and `ancillary_variables`.
//! - **Unstructured & staggered grids** (`grids`): Parses UGRID `mesh_topology`
//!   and SGRID `grid_topology` with exact integer connectivity decoding.
//! - **Discrete sampling geometries** (`dsg`): Discovers and partitions CF
//!   orthogonal, contiguous ragged, indexed ragged, and two-level DSG layouts.
//! - **Multi-file time rebasing** (`concat`): Exact `i128` nanosecond unit/epoch
//!   rebasing with lockstep `bounds` conversion and calendar/sequence checks.
//! - **Coordinate subsampling** (`subsampling`): CF-1.10+ Appendix J tie-point
//!   interpolation with slice-scoped bit-exact reconstruction.
//! - **Simple geometries** (`geometries`): CF-1.8+ §7.5 point/line/polygon
//!   storage with pure-Rust WKB and GeoJSON export.
//! - **Parametric vertical coordinates** (`vertical`): CF Appendix D
//!   `formula_terms` evaluation with dimension-order-independent broadcasting.
//! - **Flag decoding** (`flags`): CF §3.5 exact-integer `flag_values`,
//!   `flag_masks`, and `flag_meanings` decoding.
//! - **Opt-in model & vendor adapters** (`adapters`): HDF-EOS5 `StructMetadata`,
//!   WRF `MAP_PROJ`/stagger, satellite radiometric calibration vectors, and
//!   MPAS/ICON/FVCOM/FESOM mesh connectivity adapters.

pub mod adapters;
pub mod axes;
pub mod bounds;
pub mod cfa;
pub mod concat;
pub mod crs;
pub mod dsg;
pub mod flags;
pub mod geometries;
pub mod grids;
pub mod lint;
pub mod subsampling;
pub mod time;
pub mod vertical;

pub use axes::{
    discover_auxiliary_axes, discover_auxiliary_axes_in_tree, discover_coordinate_axes,
    discover_variable_axes, identify_axis, parse_coordinates_attribute, CfAuxiliaryCoordinate,
    CfAxisType, CfCoordinateAxis,
};
pub use bounds::{
    find_ancillary_variables, find_ancillary_variables_in_tree, find_bounds_variable,
    find_bounds_variable_in_tree, find_climatology_variable, find_climatology_variable_in_tree,
    parse_cell_measures, parse_cell_methods, parse_external_variables, parse_formula_terms,
    resolve_cell_measures, resolve_cell_measures_in_tree, resolve_formula_terms,
    resolve_formula_terms_in_tree, CellBounds, CellMeasureResolution, CfCellMeasure, CfCellMethod,
    ResolvedCellMeasure,
};
pub use cfa::{is_cfa_aggregation_variable, parse_aggregated_dimensions};
pub use concat::{
    plan_time_rebase, read_time_slice_from_file, rebase_time_values, CalendarMismatchPolicy,
    DtypePromotionPolicy, RebasedTimeSlice, TargetTimeDtype, TargetTimeUnit, TimeBoundsValues,
    TimeCoordinateValues, TimeRebaseOptions, TimeRebasePlan, TimeSequenceDiagnostic,
    TimeSliceInput,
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
pub use flags::{CfFlagEntry, CfFlagMetadata};
pub use geometries::{
    read_geometry, read_geometry_collection, CfGeometry, CfGeometryCollection, CfGeometrySchema,
    CfGeometryType, CoordDim,
};
pub use grids::{
    discover_sgrid_topologies, discover_ugrid_topologies, discover_ugrid_variables,
    parse_sgrid_dimension_mappings, read_ugrid_connectivity, CsrConnectivity,
    SgridDimensionMapping, SgridPadding, SgridTopology, UgridConnectivity, UgridDataVarRef,
    UgridLocation, UgridTopology,
};
pub use subsampling::{
    discover_subsampling_metadata, parse_tie_point_mapping, reconstruct_bilinear_2d_slice,
    reconstruct_bilinear_latlon_slice, reconstruct_biquadratic_latlon_slice,
    reconstruct_linear_1d_slice, reconstruct_quadratic_1d_slice,
    reconstruct_quadratic_latlon_slice, validate_tie_point_indices, validate_tie_point_indices_raw,
    BiQuadraticExpansion, InterpolationMethod, SubsamplingConfig, SubsamplingMetadata,
    SubsamplingPrecision, TiePointMappingEntry,
};
pub use time::{
    decode_char_times, decode_datetimes_to_epoch, decode_day_as_format,
    decode_day_as_format_i128_to_epoch, decode_day_as_format_to_epoch, decode_day_as_formats,
    decode_day_as_formats_i128, decode_string_times, decode_time_coordinate_values_exact,
    decode_time_exact, decode_timedelta, decode_timedeltas, decode_timedeltas_i128_to_epoch,
    decode_timedeltas_to_epoch, decode_times_exact, decode_times_i128_exact,
    decode_times_i128_to_epoch, decode_times_to_epoch, discover_forecast_time_pair,
    discover_time_coordinates, discover_time_coordinates_with_errors, discover_time_variables,
    discover_variable_time_coordinate, is_char_time_variable, parse_datetime_string,
    parse_time_kind, parse_time_units, parse_time_units_legacy, time_kind_from_variable,
    time_ref_from_variable, CfCalendar, CfDate, CfDateTime, CfTimeCoordinate,
    CfTimeCoordinatesWithErrors, CfTimeKind, CfTimeOfDay, CfTimeRef, CfTimeUnit, CfTimeVariable,
    CfTimeVariablesWithErrors, EpochDecodeOutcome, EpochFallback, EpochFallbackReason,
    EpochTimeUnit, EpochTimeUnitRequest,
};
pub use vertical::{
    compute_vertical_coordinate, evaluate_vertical_formula, NamedField, VerticalFormula,
};

use crate::error::{Error, Result};
use crate::types::{NcAttrValue, NcGroup, NcSliceInfo, NcType, NcVariable};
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
    read_raw_integer_inner(file, name, None)
}

/// Extract an exact integer scalar attribute without converting through `f64`.
pub(crate) fn integer_attr_i128(var: &NcVariable, name: &str) -> Result<Option<i128>> {
    Ok(integer_attr_vec_i128(var, name)?.and_then(|(_, vals)| vals.into_iter().next()))
}

/// Extract an exact integer attribute vector and its [`NcType`] without routing through `f64`.
pub(crate) fn integer_attr_vec_i128(
    var: &NcVariable,
    name: &str,
) -> Result<Option<(NcType, Vec<i128>)>> {
    let Some(attr) = var.attribute(name) else {
        return Ok(None);
    };
    let (dtype, vals) = match &attr.value {
        NcAttrValue::Bytes(v) => (NcType::Byte, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::UBytes(v) => (NcType::UByte, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::Shorts(v) => (NcType::Short, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::UShorts(v) => (NcType::UShort, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::Ints(v) => (NcType::Int, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::UInts(v) => (NcType::UInt, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::Int64s(v) => (NcType::Int64, v.iter().map(|&x| i128::from(x)).collect()),
        NcAttrValue::UInt64s(v) => (NcType::UInt64, v.iter().map(|&x| i128::from(x)).collect()),
        other => {
            return Err(Error::InvalidData(format!(
                "attribute '{name}' on '{}' must be an integer, got {other:?}",
                var.name
            )));
        }
    };
    Ok(Some((dtype, vals)))
}

/// Resolve a variable name searching `var_path`'s group and each ancestor up to `root`.
pub(crate) fn resolve_var_in_tree<'a>(
    root: &'a NcGroup,
    var_path: &str,
    target: &str,
) -> Option<&'a NcVariable> {
    resolve_var_path_in_tree(root, var_path, target).map(|(_, var)| var)
}

/// Resolve a variable name and return both its full group-qualified path and descriptor.
pub(crate) fn resolve_var_path_in_tree<'a>(
    root: &'a NcGroup,
    var_path: &str,
    target: &str,
) -> Option<(String, &'a NcVariable)> {
    ancestor_group_paths(root, var_path)
        .into_iter()
        .find_map(|(group_path, group)| {
            group.variables.iter().find(|v| v.name == target).map(|v| {
                let full_path = if group_path.is_empty() {
                    v.name.clone()
                } else {
                    format!("{group_path}/{}", v.name)
                };
                (full_path, v)
            })
        })
}

/// Read a hyperslab of an integer variable without converting through floating-point.
pub fn read_raw_integer_slice(
    file: &NcFile,
    name: &str,
    selection: &NcSliceInfo,
) -> Result<RawIntegerArray> {
    read_raw_integer_inner(file, name, Some(selection))
}

fn read_raw_integer_inner(
    file: &NcFile,
    name: &str,
    selection: Option<&NcSliceInfo>,
) -> Result<RawIntegerArray> {
    let var = file.variable(name)?;
    macro_rules! read_typed {
        ($ty:ty, $variant:ident) => {{
            let arr = match selection {
                Some(sel) => file.read_variable_slice::<$ty>(name, sel)?,
                None => file.read_variable::<$ty>(name)?,
            };
            Ok(RawIntegerArray::$variant(arr.into_iter().collect()))
        }};
    }
    match &var.dtype {
        NcType::Byte => read_typed!(i8, I8),
        NcType::UByte => read_typed!(u8, U8),
        NcType::Short => read_typed!(i16, I16),
        NcType::UShort => read_typed!(u16, U16),
        NcType::Int => read_typed!(i32, I32),
        NcType::UInt => read_typed!(u32, U32),
        NcType::Int64 => read_typed!(i64, I64),
        NcType::UInt64 => read_typed!(u64, U64),
        other => Err(Error::TypeMismatch {
            expected: "integer variable".to_string(),
            actual: format!("{other:?}"),
        }),
    }
}

/// Convert an exact integer array into non-negative `usize` counts or indices.
pub(crate) fn raw_ints_to_non_negative_usize(
    raw: &RawIntegerArray,
    label: &str,
) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let v = raw
            .get_i128(i)
            .ok_or_else(|| Error::InvalidData(format!("{label} entry {i} out of bounds")))?;
        if v < 0 {
            return Err(Error::InvalidData(format!(
                "{label} entry {i} must be non-negative, got {v}"
            )));
        }
        let n = usize::try_from(v).map_err(|_| {
            Error::InvalidData(format!("{label} entry {i} value {v} exceeds usize"))
        })?;
        out.push(n);
    }
    Ok(out)
}

/// Compute the checked element count of a `usize` array shape.
pub(crate) fn checked_shape_product(shape: &[usize], label: &str) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidData(format!("{label} overflows usize")))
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

/// Groups and their paths from the variable's own group up to the root group (nearest first).
pub(crate) fn ancestor_group_paths<'a, 'b>(
    root: &'a NcGroup,
    name: &'b str,
) -> Vec<(&'b str, &'a NcGroup)> {
    let mut path = parent_group_path(name);
    let mut groups = Vec::new();
    loop {
        if let Some(group) = root.group(path) {
            groups.push((path, group));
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

/// Groups from the variable's own group up to the root group (nearest first).
pub(crate) fn ancestor_groups<'a>(root: &'a NcGroup, name: &str) -> Vec<&'a NcGroup> {
    ancestor_group_paths(root, name)
        .into_iter()
        .map(|(_, group)| group)
        .collect()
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

    /// Resolve CF §7.2 `cell_measures` entries for `name`, walking ancestor groups.
    pub fn cf_variable_cell_measures(&self, name: &str) -> Result<Vec<ResolvedCellMeasure<'_>>> {
        let variable = self.variable(name)?;
        resolve_cell_measures_in_tree(self.root_group()?, variable, name)
    }

    /// Parse and validate CF §3.5 flag metadata on `name`.
    pub fn cf_variable_flags(&self, name: &str) -> Result<Option<CfFlagMetadata>> {
        CfFlagMetadata::from_variable(self.variable(name)?)
    }

    /// Evaluate a CF Appendix D parametric vertical coordinate over `target_dims`.
    pub fn cf_evaluate_vertical_coordinate(
        &self,
        name: &str,
        target_dims: &[String],
        dim_slices: Option<&std::collections::HashMap<String, std::ops::Range<usize>>>,
    ) -> Result<ndarray::ArrayD<f64>> {
        compute_vertical_coordinate(self, name, target_dims, dim_slices)
    }

    /// Discover a CF §7.5 simple geometry container attached to `name`.
    pub fn cf_variable_geometry_schema(&self, name: &str) -> Result<Option<CfGeometrySchema>> {
        let variable = self.variable(name)?;
        CfGeometrySchema::discover_for_variable(self.root_group()?, variable, name)
    }

    /// Discover CF §8.3 subsampling metadata on `name`.
    pub fn cf_variable_subsampling(&self, name: &str) -> Result<Option<SubsamplingMetadata>> {
        let variable = self.variable(name)?;
        discover_subsampling_metadata(self.root_group()?, variable, name)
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
        dsg::detect_dsg_layout_at(self.root_group()?, group_path)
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
