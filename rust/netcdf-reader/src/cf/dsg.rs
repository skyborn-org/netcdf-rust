//! CF Discrete Sampling Geometries (DSG) discovery and ragged-array partitioning.
//!
//! Supports CF Conventions 1.11 Chapter 9:
//! - Orthogonal / incomplete multidimensional arrays
//! - Contiguous ragged arrays (`sample_dimension`)
//! - Indexed ragged arrays (`instance_dimension`)
//! - Two-level `timeSeriesProfile` / `trajectoryProfile` layouts

use std::cmp::Ordering;
use std::ops::Range;

use crate::error::{Error, Result};
use crate::masked::{
    cmp_mask_scalar, mask_scalars_from_attr_value, normalize_stored_scalar, MaskScalar,
};
use crate::types::{NcDimension, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable};
use crate::unpack::SignParams;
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
    pub group_path: String,
    pub feature_type: DsgFeatureType,
    pub id_variables: Vec<(DsgRole, String)>,
    pub storage: DsgStorageLayout,
}

fn normalize_dsg_group_path(raw: &str) -> String {
    let trimmed = raw.trim_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else {
        format!("/{trimmed}")
    }
}

fn qualify_dsg_path(group_path: &str, name: &str) -> String {
    let trimmed_group = group_path.trim_matches('/');
    if trimmed_group.is_empty() {
        name.to_string()
    } else {
        format!("{trimmed_group}/{name}")
    }
}

fn resolve_dsg_var_path(group_path: &str, var_name: &str) -> String {
    if var_name.contains('/') {
        var_name.to_string()
    } else {
        qualify_dsg_path(group_path, var_name)
    }
}

fn dim_len_in_scope(root: &NcGroup, group_path: &str, name: &str) -> Result<usize> {
    let scoped = qualify_dsg_path(group_path, name);
    let dim: &NcDimension = root
        .dimension_in_scope(&scoped)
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
    let group_path = normalize_dsg_group_path(&group.name);
    detect_dsg_layout_impl(group, group, &group_path, false)
}

/// Detect the CF DSG layout of `group_path` inside `root`, preserving the group path and
/// inheriting dimensions from ancestor groups.
pub(crate) fn detect_dsg_layout_at(root: &NcGroup, group_path: &str) -> Result<Option<DsgLayout>> {
    let normalized = normalize_dsg_group_path(group_path);
    let group = root
        .group(&normalized)
        .ok_or_else(|| Error::GroupNotFound(group_path.to_string()))?;
    detect_dsg_layout_impl(root, group, &normalized, true)
}

fn detect_dsg_layout_impl(
    scope_root: &NcGroup,
    group: &NcGroup,
    group_path: &str,
    use_group_scope: bool,
) -> Result<Option<DsgLayout>> {
    let Some(ft_raw) = group
        .attributes
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("featuretype"))
        .and_then(|a| a.value.as_string())
    else {
        return Ok(None);
    };
    let feature_type = DsgFeatureType::parse(&ft_raw)?;
    let dim_scope = if use_group_scope { group_path } else { "/" };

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
            let instance_len = dim_len_in_scope(scope_root, dim_scope, &instance_dim)?;
            let sample_len = dim_len_in_scope(scope_root, dim_scope, &sample_dim)?;
            ragged_layouts.push(DsgStorageLayout::ContiguousRagged {
                instance_dim,
                instance_len,
                sample_dim,
                sample_len,
                count_var: qualify_dsg_path(group_path, &var.name),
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
            let instance_len = dim_len_in_scope(scope_root, dim_scope, &instance_dim)?;
            let sample_len = dim_len_in_scope(scope_root, dim_scope, &sample_dim)?;
            ragged_layouts.push(DsgStorageLayout::IndexedRagged {
                instance_dim,
                instance_len,
                sample_dim,
                sample_len,
                index_var: qualify_dsg_path(group_path, &var.name),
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
    } else if let Some(ortho) =
        infer_orthogonal_layout(scope_root, group, dim_scope, &id_variables)?
    {
        ortho
    } else {
        return Ok(None);
    };

    Ok(Some(DsgLayout {
        group_path: group_path.to_string(),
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
    scope_root: &NcGroup,
    group: &NcGroup,
    dim_scope: &str,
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
        instance_len: dim_len_in_scope(scope_root, dim_scope, &instance_dim)?,
        element_len: dim_len_in_scope(scope_root, dim_scope, &element_dim)?,
        instance_dim,
        element_dim,
    }))
}

fn resolve_single_level_indices(
    file: &NcFile,
    storage: &DsgStorageLayout,
    group_path: &str,
) -> Result<Vec<(usize, DsgInstanceIndex)>> {
    match storage {
        DsgStorageLayout::Orthogonal {
            instance_len,
            element_len,
            ..
        } => (0..*instance_len)
            .map(|i| {
                let start = i.checked_mul(*element_len).ok_or_else(|| {
                    Error::InvalidData("DSG orthogonal observation start overflows usize".into())
                })?;
                let end = start.checked_add(*element_len).ok_or_else(|| {
                    Error::InvalidData("DSG orthogonal observation end overflows usize".into())
                })?;
                Ok((i, DsgInstanceIndex::Contiguous(start..end)))
            })
            .collect(),
        DsgStorageLayout::ContiguousRagged {
            sample_len,
            count_var,
            ..
        } => {
            let var_path = resolve_dsg_var_path(group_path, count_var);
            let var = file.variable(&var_path)?;
            let counts = read_raw_integer_array(file, &var_path)?;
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
            let var_path = resolve_dsg_var_path(group_path, index_var);
            let var = file.variable(&var_path)?;
            let indices = read_raw_integer_array(file, &var_path)?;
            let fill = integer_attr_i128(var, "_FillValue")?;
            let rows = partition_indexed_rows(&indices, fill, *instance_len, *sample_len)?;
            Ok(rows
                .into_iter()
                .map(|(i, v)| (i, DsgInstanceIndex::Indexed(v)))
                .collect())
        }
        DsgStorageLayout::TwoLevel { inner, .. } => {
            resolve_single_level_indices(file, inner, group_path)
        }
    }
}

/// Resolve flat per-instance observation selections for a DSG layout.
pub fn dsg_instance_indices(
    file: &NcFile,
    layout: &DsgLayout,
) -> Result<Vec<(usize, DsgInstanceIndex)>> {
    resolve_single_level_indices(file, &layout.storage, &layout.group_path)
}

/// Resolve hierarchical outer -> inner -> observations indices for a two-level DSG layout.
pub fn dsg_two_level_indices(file: &NcFile, layout: &DsgLayout) -> Result<DsgTwoLevelPartition> {
    let DsgStorageLayout::TwoLevel { outer, inner } = &layout.storage else {
        return Err(Error::InvalidData(
            "DSG layout is not a two-level hierarchy".to_string(),
        ));
    };
    let outer_parts = resolve_single_level_indices(file, outer, &layout.group_path)?;
    let inner_parts = resolve_single_level_indices(file, inner, &layout.group_path)?;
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

    let sign = SignParams::from_variable(var);
    let mut sentinels: Vec<MaskScalar> = Vec::new();
    for attr_name in ["_FillValue", "missing_value"] {
        if let Some(attr) = var.attribute(attr_name) {
            if let Some((_, vals)) = mask_scalars_from_attr_value(&attr.value) {
                sentinels.extend(
                    vals.into_iter()
                        .map(|raw| normalize_stored_scalar(raw, &var.dtype, sign)),
                );
            }
        }
    }

    let is_int_var = crate::masked::is_integer_dtype(&var.dtype);
    let mut lengths = Vec::with_capacity(rows);
    if is_int_var {
        let raw_ints = read_raw_integer_array(file, coord_var_name)?;
        for r in 0..rows {
            let mut valid = 0usize;
            for c in 0..cols {
                let raw = raw_ints.get_i128(r * cols + c).ok_or_else(|| {
                    Error::InvalidData("DSG coordinate index out of bounds".into())
                })?;
                let val = MaskScalar::Int(sign.map_or(raw, |s| s.reinterpret_i128(raw)));
                let is_missing = sentinels
                    .iter()
                    .any(|&s| cmp_mask_scalar(val, s) == Some(Ordering::Equal));
                if !is_missing {
                    valid += 1;
                }
            }
            lengths.push(valid);
        }
    } else {
        let data = file.read_variable_as_f64(coord_var_name)?;
        for r in 0..rows {
            let mut valid = 0usize;
            for c in 0..cols {
                let v = data[[r, c]];
                let val = MaskScalar::Float(v);
                let is_missing = v.is_nan()
                    || sentinels
                        .iter()
                        .any(|&s| cmp_mask_scalar(val, s) == Some(Ordering::Equal));
                if !is_missing {
                    valid += 1;
                }
            }
            lengths.push(valid);
        }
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
    let var_path = resolve_dsg_var_path(&layout.group_path, var_name);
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
                .read_variable_slice::<T>(&var_path, &selection)?
                .into_iter()
                .collect())
        }
        other => {
            let parts = resolve_single_level_indices(file, other, &layout.group_path)?;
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
                        .read_variable_slice::<T>(&var_path, &slice)?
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
                        out.extend(file.read_variable_slice::<T>(&var_path, &slice)?);
                    }
                    Ok(out)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classic::storage::ClassicStorage;
    use crate::classic::ClassicFile;
    use crate::types::{NcAttrValue, NcAttribute};
    use crate::{NcFileInner, NcFormat};

    fn make_classic_nc(root_group: NcGroup, bytes: Vec<u8>) -> NcFile {
        NcFile {
            inner: NcFileInner::Classic(ClassicFile {
                format: NcFormat::Cdf5,
                root_group,
                storage: ClassicStorage::from_bytes(bytes),
                numrecs: 0,
                record_stride: 0,
                max_read_bytes: usize::MAX,
                attr_raw_bytes: std::collections::HashMap::new(),
            }),
            format: NcFormat::Cdf5,
        }
    }

    fn var_with_offset(
        name: &str,
        dims: Vec<NcDimension>,
        dtype: NcType,
        attributes: Vec<NcAttribute>,
        offset: u64,
        byte_size: u64,
    ) -> NcVariable {
        NcVariable {
            name: name.into(),
            dimensions: dims,
            dtype,
            attributes,
            data_offset: offset,
            _data_size: byte_size,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    #[test]
    fn dsg_subgroup_lookup_inherited_dims_and_orthogonal_overflow() {
        let mut raw = Vec::new();
        // Decoy root rowSize: [1, 3]
        let root_rs_off = raw.len() as u64;
        for v in [1i32, 3] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        // Subgroup stations/rowSize: [2, 2]
        let sub_rs_off = raw.len() as u64;
        for v in [2i32, 2] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        // Subgroup stations/temp: [10, 11, 20, 21]
        let temp_off = raw.len() as u64;
        for v in [10i32, 11, 20, 21] {
            raw.extend_from_slice(&v.to_be_bytes());
        }

        let obs_dim = NcDimension {
            name: "obs".into(),
            size: 4,
            is_unlimited: false,
        };
        let station_dim = NcDimension {
            name: "station".into(),
            size: 2,
            is_unlimited: false,
        };
        let sub = NcGroup {
            name: "stations".into(),
            dimensions: vec![station_dim.clone()], // `obs` inherited from root
            variables: vec![
                var_with_offset(
                    "rowSize",
                    vec![station_dim],
                    NcType::Int,
                    vec![NcAttribute {
                        name: "sample_dimension".into(),
                        value: NcAttrValue::Chars("obs".into()),
                    }],
                    sub_rs_off,
                    8,
                ),
                var_with_offset(
                    "temp",
                    vec![obs_dim.clone()],
                    NcType::Int,
                    vec![],
                    temp_off,
                    16,
                ),
            ],
            attributes: vec![NcAttribute {
                name: "featureType".into(),
                value: NcAttrValue::Chars("timeSeries".into()),
            }],
            groups: vec![],
        };
        let root = NcGroup {
            name: "/".into(),
            dimensions: vec![
                obs_dim,
                NcDimension {
                    name: "station".into(),
                    size: 2,
                    is_unlimited: false,
                },
            ],
            variables: vec![var_with_offset(
                "rowSize",
                vec![NcDimension {
                    name: "station".into(),
                    size: 2,
                    is_unlimited: false,
                }],
                NcType::Int,
                vec![],
                root_rs_off,
                8,
            )],
            attributes: vec![],
            groups: vec![sub],
        };
        let file = make_classic_nc(root, raw);
        let layout = file.dsg_layout("/stations").unwrap().unwrap();
        let parts = file.dsg_instance_indices(&layout).unwrap();
        assert_eq!(
            parts,
            vec![
                (0, DsgInstanceIndex::Contiguous(0..2)),
                (1, DsgInstanceIndex::Contiguous(2..4)),
            ]
        );
        assert_eq!(
            file.read_dsg_instance::<i32>("temp", &layout, 1).unwrap(),
            vec![20, 21]
        );

        // Orthogonal overflow must return Err instead of panicking.
        let bad = DsgStorageLayout::Orthogonal {
            instance_dim: "s".into(),
            instance_len: 2,
            element_dim: "t".into(),
            element_len: usize::MAX,
        };
        assert!(resolve_single_level_indices(&file, &bad, "/").is_err());
    }

    #[test]
    fn dsg_incomplete_exact_int64_uint64_and_unsigned_fills() {
        let fill_i64 = 1i64 << 54;
        let fill_u64 = 1u64 << 54;
        let mut raw = Vec::new();
        let off_i64 = raw.len() as u64;
        for v in [fill_i64 + 1, fill_i64] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        let off_u64 = raw.len() as u64;
        for v in [fill_u64 + 1, fill_u64] {
            raw.extend_from_slice(&v.to_be_bytes());
        }
        let off_i8 = raw.len() as u64;
        raw.extend_from_slice(&[(-1i8) as u8, 10u8]);

        let dims = vec![
            NcDimension {
                name: "s".into(),
                size: 1,
                is_unlimited: false,
            },
            NcDimension {
                name: "t".into(),
                size: 2,
                is_unlimited: false,
            },
        ];
        let root = NcGroup {
            name: "/".into(),
            dimensions: dims.clone(),
            variables: vec![
                var_with_offset(
                    "v_i64",
                    dims.clone(),
                    NcType::Int64,
                    vec![NcAttribute {
                        name: "_FillValue".into(),
                        value: NcAttrValue::Int64s(vec![fill_i64]),
                    }],
                    off_i64,
                    16,
                ),
                var_with_offset(
                    "v_u64",
                    dims.clone(),
                    NcType::UInt64,
                    vec![NcAttribute {
                        name: "_FillValue".into(),
                        value: NcAttrValue::UInt64s(vec![fill_u64]),
                    }],
                    off_u64,
                    16,
                ),
                var_with_offset(
                    "v_u8_attr",
                    dims,
                    NcType::Byte,
                    vec![
                        NcAttribute {
                            name: "_Unsigned".into(),
                            value: NcAttrValue::Chars("true".into()),
                        },
                        NcAttribute {
                            name: "missing_value".into(),
                            value: NcAttrValue::UBytes(vec![255]),
                        },
                    ],
                    off_i8,
                    2,
                ),
            ],
            attributes: vec![],
            groups: vec![],
        };
        let file = make_classic_nc(root, raw);
        assert_eq!(file.dsg_incomplete_valid_lengths("v_i64").unwrap(), vec![1]);
        assert_eq!(file.dsg_incomplete_valid_lengths("v_u64").unwrap(), vec![1]);
        assert_eq!(
            file.dsg_incomplete_valid_lengths("v_u8_attr").unwrap(),
            vec![1]
        );
    }
}
