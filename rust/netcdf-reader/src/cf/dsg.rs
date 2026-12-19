//! CF Discrete Sampling Geometries (DSG) discovery and ragged-array partitioning.
//!
//! Supports CF Conventions 1.11 Chapter 9:
//! - Orthogonal / incomplete multidimensional arrays
//! - Contiguous ragged arrays (`sample_dimension`)
//! - Indexed ragged arrays (`instance_dimension`)
//! - Two-level `timeSeriesProfile` / `trajectoryProfile` layouts

use std::ops::Range;

use crate::error::{Error, Result};
use crate::types::{
    NcAttrValue, NcDimension, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable,
};
use crate::{NcFile, NcReadable};

use super::{integer_attr_i128, read_raw_integer_array, RawIntegerArray};

/// CF `featureType` global/group attribute values (matched case-insensitively).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsgFeatureType {
    Point,
    TimeSeries,
    Profile,
    Trajectory,
    TimeSeriesProfile,
    TrajectoryProfile,
}

impl DsgFeatureType {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "point" => Ok(Self::Point),
            "timeseries" => Ok(Self::TimeSeries),
            "profile" => Ok(Self::Profile),
            "trajectory" => Ok(Self::Trajectory),
            "timeseriesprofile" => Ok(Self::TimeSeriesProfile),
            "trajectoryprofile" => Ok(Self::TrajectoryProfile),
            other => Err(Error::InvalidData(format!(
                "unsupported CF featureType '{other}'"
            ))),
        }
    }
}

/// CF DSG `cf_role` identifier variable roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsgRole {
    TimeSeriesId,
    ProfileId,
    TrajectoryId,
}

impl DsgRole {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "timeseries_id" => Some(Self::TimeSeriesId),
            "profile_id" => Some(Self::ProfileId),
            "trajectory_id" => Some(Self::TrajectoryId),
            _ => None,
        }
    }
}

/// Observation selection for one DSG instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DsgInstanceIndex {
    Contiguous(Range<usize>),
    Indexed(Vec<usize>),
}

impl DsgInstanceIndex {
    pub fn len(&self) -> usize {
        match self {
            Self::Contiguous(r) => r.len(),
            Self::Indexed(idxs) => idxs.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Storage layout of a CF Discrete Sampling Geometry group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DsgStorageLayout {
    Orthogonal {
        instance_dim: String,
        instance_len: usize,
        element_dim: String,
        element_len: usize,
    },
    ContiguousRagged {
        instance_dim: String,
        instance_len: usize,
        sample_dim: String,
        sample_len: usize,
        count_var: String,
    },
    IndexedRagged {
        instance_dim: String,
        instance_len: usize,
        sample_dim: String,
        sample_len: usize,
        index_var: String,
    },
    /// Two-level hierarchy (e.g., stations -> profiles -> observations).
    TwoLevel {
        outer: Box<DsgStorageLayout>,
        inner: Box<DsgStorageLayout>,
    },
}

/// Detected DSG metadata for a NetCDF group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsgLayout {
    pub feature_type: DsgFeatureType,
    pub id_variables: Vec<(DsgRole, String)>,
    pub storage: DsgStorageLayout,
}

fn dim_len(group: &NcGroup, name: &str) -> Result<usize> {
    let dim: &NcDimension = group
        .dimensions
        .iter()
        .find(|d| d.name == name)
        .ok_or_else(|| Error::DimensionNotFound(name.to_string()))?;
    usize::try_from(dim.size)
        .map_err(|_| Error::InvalidData(format!("DSG dimension '{name}' exceeds usize")))
}

fn attr_text(var: &NcVariable, name: &str) -> Option<String> {
    var.attribute(name)
        .and_then(|a| a.value.as_string())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Partition observations from a contiguous-ragged `count` array (`sample_dimension`).
///
/// `_FillValue` counts are masked as zero rows, negative non-fill counts are
/// rejected, and the sum must equal `sample_len`.
pub fn partition_contiguous_counts(
    counts: &RawIntegerArray,
    fill_value: Option<i128>,
    sample_len: usize,
) -> Result<Vec<(usize, Range<usize>)>> {
    let mut cursor = 0usize;
    let mut slices = Vec::with_capacity(counts.len());
    for i in 0..counts.len() {
        let raw = counts
            .get_i128(i)
            .ok_or_else(|| Error::InvalidData(format!("DSG count index {i} out of bounds")))?;
        let count = if fill_value == Some(raw) {
            0usize
        } else if raw < 0 {
            return Err(Error::InvalidData(format!(
                "DSG contiguous count at instance {i} must be non-negative, got {raw}"
            )));
        } else {
            usize::try_from(raw)
                .map_err(|_| Error::InvalidData(format!("DSG count {raw} exceeds usize")))?
        };
        let end = cursor.checked_add(count).ok_or_else(|| {
            Error::InvalidData("DSG contiguous observation offset overflows usize".into())
        })?;
        slices.push((i, cursor..end));
        cursor = end;
    }
    if cursor != sample_len {
        return Err(Error::InvalidData(format!(
            "DSG contiguous count sum {cursor} does not match sample dimension length {sample_len}"
        )));
    }
    Ok(slices)
}

/// Partition observations from an indexed-ragged `index` array (`instance_dimension`).
///
/// `_FillValue` indices are skipped; non-fill indices must lie in `0..instance_len`.
/// Unsorted / interleaved observation ordering is preserved per instance.
pub fn partition_indexed_rows(
    indices: &RawIntegerArray,
    fill_value: Option<i128>,
    instance_len: usize,
    sample_len: usize,
) -> Result<Vec<(usize, Vec<usize>)>> {
    if indices.len() != sample_len {
        return Err(Error::InvalidData(format!(
            "DSG index variable length {} does not match sample dimension length {sample_len}",
            indices.len()
        )));
    }
    let mut buckets: Vec<Vec<usize>> = (0..instance_len).map(|_| Vec::new()).collect();
    for obs in 0..sample_len {
        let raw = indices.get_i128(obs).ok_or_else(|| {
            Error::InvalidData(format!("DSG index variable entry {obs} out of bounds"))
        })?;
        if fill_value == Some(raw) {
            continue;
        }
        if raw < 0 {
            return Err(Error::InvalidData(format!(
                "DSG indexed row {obs} has negative instance index {raw}"
            )));
        }
        let inst = usize::try_from(raw)
            .map_err(|_| Error::InvalidData(format!("DSG instance index {raw} exceeds usize")))?;
        if inst >= instance_len {
            return Err(Error::InvalidData(format!(
                "DSG indexed row {obs} references instance {inst} >= instance count {instance_len}"
            )));
        }
        buckets[inst].push(obs);
    }
    Ok(buckets.into_iter().enumerate().collect())
}

/// Hierarchical outer -> inner -> observation partition for two-level DSG layouts.
pub type DsgTwoLevelPartition = Vec<(usize, Vec<(usize, DsgInstanceIndex)>)>;

/// Compose outer (station/trajectory -> profile) and inner (profile -> observation)
/// partitions for two-level DSG layouts (`timeSeriesProfile`, `trajectoryProfile`).
pub fn compose_two_level_partitions(
    outer: &[(usize, DsgInstanceIndex)],
    inner: &[(usize, DsgInstanceIndex)],
) -> Result<DsgTwoLevelPartition> {
    let mut result = Vec::with_capacity(outer.len());
    for (outer_id, outer_idx) in outer {
        let mut children = Vec::new();
        let profile_ids: Vec<usize> = match outer_idx {
            DsgInstanceIndex::Contiguous(r) => r.clone().collect(),
            DsgInstanceIndex::Indexed(v) => v.clone(),
        };
        for prof_id in profile_ids {
            let (_, obs) = inner.get(prof_id).ok_or_else(|| {
                Error::InvalidData(format!(
                    "DSG outer instance {outer_id} references missing inner instance {prof_id}"
                ))
            })?;
            children.push((prof_id, obs.clone()));
        }
        result.push((*outer_id, children));
    }
    Ok(result)
}

/// Detect the CF DSG layout of a group from `featureType`, `cf_role`, `sample_dimension`,
/// and `instance_dimension` attributes.
pub fn detect_dsg_layout(group: &NcGroup) -> Result<Option<DsgLayout>> {
    let Some(ft_raw) = group
        .attributes
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("featuretype"))
        .and_then(|a| a.value.as_string())
    else {
        return Ok(None);
    };
    let feature_type = DsgFeatureType::parse(&ft_raw)?;

    let mut id_variables = Vec::new();
    let mut ragged_layouts: Vec<DsgStorageLayout> = Vec::new();

    for var in &group.variables {
        if let Some(role_raw) = attr_text(var, "cf_role") {
            if let Some(role) = DsgRole::parse(&role_raw) {
                id_variables.push((role, var.name.clone()));
            }
        }
        if let Some(sample_dim) = attr_text(var, "sample_dimension") {
            if var.ndim() != 1 {
                return Err(Error::InvalidData(format!(
                    "DSG count variable '{}' must be 1-D, got rank {}",
                    var.name,
                    var.ndim()
                )));
            }
            let instance_dim = var.dimensions[0].name.clone();
            let instance_len = dim_len(group, &instance_dim)?;
            let sample_len = dim_len(group, &sample_dim)?;
            ragged_layouts.push(DsgStorageLayout::ContiguousRagged {
                instance_dim,
                instance_len,
                sample_dim,
                sample_len,
                count_var: var.name.clone(),
            });
        } else if let Some(instance_dim) = attr_text(var, "instance_dimension") {
            if var.ndim() != 1 {
                return Err(Error::InvalidData(format!(
                    "DSG index variable '{}' must be 1-D, got rank {}",
                    var.name,
                    var.ndim()
                )));
            }
            let sample_dim = var.dimensions[0].name.clone();
            let instance_len = dim_len(group, &instance_dim)?;
            let sample_len = dim_len(group, &sample_dim)?;
            ragged_layouts.push(DsgStorageLayout::IndexedRagged {
                instance_dim,
                instance_len,
                sample_dim,
                sample_len,
                index_var: var.name.clone(),
            });
        }
    }

    let storage = if matches!(
        feature_type,
        DsgFeatureType::TimeSeriesProfile | DsgFeatureType::TrajectoryProfile
    ) && ragged_layouts.len() == 2
    {
        let first = ragged_layouts.remove(0);
        let second = ragged_layouts.remove(0);
        let (outer, inner) = if layout_sample_dim(&first) == layout_instance_dim(&second) {
            (first, second)
        } else if layout_sample_dim(&second) == layout_instance_dim(&first) {
            (second, first)
        } else {
            return Err(Error::InvalidData(
                "two-level DSG ragged variables do not chain sample_dimension to instance_dimension"
                    .to_string(),
            ));
        };
        DsgStorageLayout::TwoLevel {
            outer: Box::new(outer),
            inner: Box::new(inner),
        }
    } else if let Some(single) = ragged_layouts.into_iter().next() {
        single
    } else if let Some(ortho) = infer_orthogonal_layout(group, &id_variables)? {
        ortho
    } else {
        return Ok(None);
    };

    Ok(Some(DsgLayout {
        feature_type,
        id_variables,
        storage,
    }))
}

fn layout_sample_dim(layout: &DsgStorageLayout) -> &str {
    match layout {
        DsgStorageLayout::ContiguousRagged { sample_dim, .. }
        | DsgStorageLayout::IndexedRagged { sample_dim, .. } => sample_dim,
        DsgStorageLayout::Orthogonal { element_dim, .. } => element_dim,
        DsgStorageLayout::TwoLevel { inner, .. } => layout_sample_dim(inner),
    }
}

fn layout_instance_dim(layout: &DsgStorageLayout) -> &str {
    match layout {
        DsgStorageLayout::ContiguousRagged { instance_dim, .. }
        | DsgStorageLayout::IndexedRagged { instance_dim, .. }
        | DsgStorageLayout::Orthogonal { instance_dim, .. } => instance_dim,
        DsgStorageLayout::TwoLevel { outer, .. } => layout_instance_dim(outer),
    }
}

fn infer_orthogonal_layout(
    group: &NcGroup,
    id_variables: &[(DsgRole, String)],
) -> Result<Option<DsgStorageLayout>> {
    let instance_dim = id_variables
        .first()
        .and_then(|(_, name)| group.variables.iter().find(|v| v.name == *name))
        .and_then(|v| v.dimensions.first())
        .map(|d| d.name.clone());

    let Some(instance_dim) = instance_dim else {
        return Ok(None);
    };
    let candidate = group
        .variables
        .iter()
        .find(|v| v.ndim() == 2 && v.dimensions[0].name == instance_dim && v.dtype != NcType::Char);
    let Some(var) = candidate else {
        return Ok(None);
    };
    let element_dim = var.dimensions[1].name.clone();
    Ok(Some(DsgStorageLayout::Orthogonal {
        instance_len: dim_len(group, &instance_dim)?,
        element_len: dim_len(group, &element_dim)?,
        instance_dim,
        element_dim,
    }))
}

fn resolve_single_level_indices(
    file: &NcFile,
    storage: &DsgStorageLayout,
) -> Result<Vec<(usize, DsgInstanceIndex)>> {
    match storage {
        DsgStorageLayout::Orthogonal {
            instance_len,
            element_len,
            ..
        } => Ok((0..*instance_len)
            .map(|i| {
                let start = i * element_len;
                (i, DsgInstanceIndex::Contiguous(start..start + element_len))
            })
            .collect()),
        DsgStorageLayout::ContiguousRagged {
            sample_len,
            count_var,
            ..
        } => {
            let var = file.variable(count_var)?;
            let counts = read_raw_integer_array(file, count_var)?;
            let fill = integer_attr_i128(var, "_FillValue")?;
            let ranges = partition_contiguous_counts(&counts, fill, *sample_len)?;
            Ok(ranges
                .into_iter()
                .map(|(i, r)| (i, DsgInstanceIndex::Contiguous(r)))
                .collect())
        }
        DsgStorageLayout::IndexedRagged {
            instance_len,
            sample_len,
            index_var,
            ..
        } => {
            let var = file.variable(index_var)?;
            let indices = read_raw_integer_array(file, index_var)?;
            let fill = integer_attr_i128(var, "_FillValue")?;
            let rows = partition_indexed_rows(&indices, fill, *instance_len, *sample_len)?;
            Ok(rows
                .into_iter()
                .map(|(i, v)| (i, DsgInstanceIndex::Indexed(v)))
                .collect())
        }
        DsgStorageLayout::TwoLevel { inner, .. } => resolve_single_level_indices(file, inner),
    }
}

/// Resolve flat per-instance observation selections for a DSG layout.
pub fn dsg_instance_indices(
    file: &NcFile,
    layout: &DsgLayout,
) -> Result<Vec<(usize, DsgInstanceIndex)>> {
    resolve_single_level_indices(file, &layout.storage)
}

/// Resolve hierarchical outer -> inner -> observations indices for a two-level DSG layout.
pub fn dsg_two_level_indices(file: &NcFile, layout: &DsgLayout) -> Result<DsgTwoLevelPartition> {
    let DsgStorageLayout::TwoLevel { outer, inner } = &layout.storage else {
        return Err(Error::InvalidData(
            "DSG layout is not a two-level hierarchy".to_string(),
        ));
    };
    let outer_parts = resolve_single_level_indices(file, outer)?;
    let inner_parts = resolve_single_level_indices(file, inner)?;
    compose_two_level_partitions(&outer_parts, &inner_parts)
}

/// Compute per-instance valid (non-`_FillValue`, non-`missing_value`, non-`NaN`) lengths
/// for a 2-D incomplete multidimensional coordinate variable `[instance, element]`.
pub fn dsg_incomplete_valid_lengths(file: &NcFile, coord_var_name: &str) -> Result<Vec<usize>> {
    let var = file.variable(coord_var_name)?;
    if var.ndim() != 2 {
        return Err(Error::InvalidData(format!(
            "DSG incomplete coordinate '{}' must be 2-D, got rank {}",
            var.name,
            var.ndim()
        )));
    }
    let rows = usize::try_from(var.dimensions[0].size)
        .map_err(|_| Error::InvalidData("DSG instance dimension exceeds usize".into()))?;
    let cols = usize::try_from(var.dimensions[1].size)
        .map_err(|_| Error::InvalidData("DSG element dimension exceeds usize".into()))?;

    let mut sentinels: Vec<f64> = Vec::new();
    for attr_name in ["_FillValue", "missing_value"] {
        if let Some(attr) = var.attribute(attr_name) {
            match &attr.value {
                NcAttrValue::Chars(_)
                | NcAttrValue::Strings(_)
                | NcAttrValue::UserDefined { .. } => {}
                other => {
                    if let Some(vals) = other.as_f64_vec() {
                        sentinels.extend(vals);
                    }
                }
            }
        }
    }

    let data = file.read_variable_as_f64(coord_var_name)?;
    let mut lengths = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut valid = 0usize;
        for c in 0..cols {
            let v = data[[r, c]];
            let is_missing = v.is_nan()
                || sentinels
                    .iter()
                    .any(|&s| (s.is_nan() && v.is_nan()) || v == s);
            if !is_missing {
                valid += 1;
            }
        }
        lengths.push(valid);
    }
    Ok(lengths)
}

/// Read all typed observations belonging to a single DSG `instance`.
///
/// For contiguous ragged arrays, slices `start..end` directly without reading
/// the entire observation variable. For indexed ragged arrays, contiguous runs
/// are coalesced into minimal slice reads.
pub fn read_dsg_instance<T: NcReadable>(
    file: &NcFile,
    var_name: &str,
    layout: &DsgLayout,
    instance: usize,
) -> Result<Vec<T>> {
    match &layout.storage {
        DsgStorageLayout::Orthogonal { instance_len, .. } => {
            if instance >= *instance_len {
                return Err(Error::InvalidData(format!(
                    "DSG instance {instance} out of range (instance count {instance_len})"
                )));
            }
            let selection = NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(instance as u64),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: u64::MAX,
                        step: 1,
                    },
                ],
            };
            Ok(file
                .read_variable_slice::<T>(var_name, &selection)?
                .into_iter()
                .collect())
        }
        other => {
            let parts = resolve_single_level_indices(file, other)?;
            let (_, selection_idx) = parts.get(instance).ok_or_else(|| {
                Error::InvalidData(format!(
                    "DSG instance {instance} out of range (instance count {})",
                    parts.len()
                ))
            })?;
            match selection_idx {
                DsgInstanceIndex::Contiguous(range) => {
                    if range.is_empty() {
                        return Ok(Vec::new());
                    }
                    let slice = NcSliceInfo {
                        selections: vec![NcSliceInfoElem::Slice {
                            start: range.start as u64,
                            end: range.end as u64,
                            step: 1,
                        }],
                    };
                    Ok(file
                        .read_variable_slice::<T>(var_name, &slice)?
                        .into_iter()
                        .collect())
                }
                DsgInstanceIndex::Indexed(indices) => {
                    if indices.is_empty() {
                        return Ok(Vec::new());
                    }
                    let mut out = Vec::with_capacity(indices.len());
                    let mut pos = 0usize;
                    while pos < indices.len() {
                        let start = indices[pos];
                        let mut end = start + 1;
                        pos += 1;
                        while pos < indices.len() && indices[pos] == end {
                            end += 1;
                            pos += 1;
                        }
                        let slice = NcSliceInfo {
                            selections: vec![NcSliceInfoElem::Slice {
                                start: start as u64,
                                end: end as u64,
                                step: 1,
                            }],
                        };
                        out.extend(file.read_variable_slice::<T>(var_name, &slice)?);
                    }
                    Ok(out)
                }
            }
        }
    }
}
