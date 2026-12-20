//! Unified NetCDF write API supporting:
//! - planner-governed streaming writes (`StreamingNetcdfWriter` + `PlannedSession`),
//! - cloud-optimized paged aggregation (`FileSpaceStrategy::Page`),
//! - incremental `append_dim` and `region` updates (`Nc4Appender`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use netcdf_core::{NcAttribute, NcType};
use netcdf_planner::{PlannedSession, ResourceBudget};
use netcdf_writer::{
    AppendVarSlice, AppendVariableSpec, FileSpaceStrategy, Nc4Appender, NcWriteFormat,
    NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter,
};

use crate::common::{
    classic_write_scalar_bytes, classic_write_slab_bytes, is_nc4_write_format, schema_add_variable,
    set_fill_value_from_le, unique_temp_path,
};
use crate::{OpsError, Result};

fn validate_var_payload(var: &WriteVarInput) -> Result<usize> {
    if var.dim_names.len() != var.shape.len() {
        return Err(OpsError::SchemaMismatch(format!(
            "variable '{}' has {} dim name(s) but shape rank {}",
            var.name,
            var.dim_names.len(),
            var.shape.len()
        )));
    }
    let elem_bytes = var.dtype.size()?;
    let elem_count = var.shape.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| OpsError::InvalidOption("variable element count overflow".into()))
    })?;
    let expected_u64 = elem_count
        .checked_mul(u64::try_from(elem_bytes).unwrap_or(0))
        .ok_or_else(|| OpsError::InvalidOption("variable byte count overflow".into()))?;
    let expected = usize::try_from(expected_u64)
        .map_err(|_| OpsError::InvalidOption("variable byte count overflows usize".into()))?;
    if var.data_le.len() != expected {
        return Err(OpsError::SchemaMismatch(format!(
            "variable '{}' data length {} does not match shape {:?} * {} bytes ({expected})",
            var.name,
            var.data_le.len(),
            var.shape,
            elem_bytes
        )));
    }
    Ok(expected)
}

/// Write open mode matching xarray `to_netcdf` semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WriteDatasetMode {
    #[default]
    Overwrite,
    Append,
}

/// Half-open slice specification `[start, stop)` along one named dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionSliceSpec {
    pub start: u64,
    pub stop: u64,
}

/// Single variable payload supplied to [`write_dataset`].
#[derive(Debug, Clone)]
pub struct WriteVarInput {
    pub name: String,
    pub dim_names: Vec<String>,
    pub dtype: NcType,
    pub shape: Vec<u64>,
    pub data_le: Vec<u8>,
    pub chunk_shape: Option<Vec<u64>>,
    pub deflate_level: Option<u8>,
    pub shuffle: bool,
    pub fletcher32: bool,
    pub fill_value_le: Option<Vec<u8>>,
    pub attributes: Vec<NcAttribute>,
}

/// Options governing [`write_dataset`].
#[derive(Debug, Clone)]
pub struct WriteDatasetOptions {
    pub mode: WriteDatasetMode,
    pub format: NcWriteFormat,
    pub unlimited_dims: BTreeSet<String>,
    pub append_dim: Option<String>,
    pub region: Option<BTreeMap<String, RegionSliceSpec>>,
    pub file_space: FileSpaceStrategy,
    pub max_mem_bytes: Option<u128>,
    pub global_attrs: Vec<NcAttribute>,
}

impl Default for WriteDatasetOptions {
    fn default() -> Self {
        Self {
            mode: WriteDatasetMode::Overwrite,
            format: NcWriteFormat::Nc4,
            unlimited_dims: BTreeSet::new(),
            append_dim: None,
            region: None,
            file_space: FileSpaceStrategy::Default,
            max_mem_bytes: None,
            global_attrs: Vec::new(),
        }
    }
}

/// Report returned by [`write_dataset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteDatasetReport {
    pub output_path: PathBuf,
    pub format: String,
    pub windows_written: usize,
    pub file_space_page_size: Option<u64>,
    pub appended_dim: Option<String>,
    pub appended_count: u64,
}

/// Write, stream, append along `append_dim`, or update a chunk-scoped `region`
/// in a NetCDF file.
pub fn write_dataset(
    path: impl AsRef<Path>,
    dims: &[(String, u64)],
    vars: &[WriteVarInput],
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    let output_path = path.as_ref();
    options.file_space.validate()?;

    if options.append_dim.is_some() && options.region.is_some() {
        return Err(OpsError::InvalidOption(
            "append_dim and region are mutually exclusive".into(),
        ));
    }
    if options.mode == WriteDatasetMode::Overwrite
        && (options.append_dim.is_some() || options.region.is_some())
    {
        return Err(OpsError::InvalidOption(
            "append_dim and region require mode='a'".into(),
        ));
    }

    if options.mode == WriteDatasetMode::Append {
        if !matches!(options.format, NcWriteFormat::AutoClassic)
            && !is_nc4_write_format(options.format)
        {
            return Err(OpsError::InvalidOption(format!(
                "incremental mode='a' requires NetCDF-4 format, got {:?}",
                options.format
            )));
        }
        if let Some(region) = &options.region {
            if !output_path.exists() {
                return Err(OpsError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "cannot update region in missing file '{}'",
                        output_path.display()
                    ),
                )));
            }
            return write_region_update(output_path, vars, region);
        }
        if let Some(append_dim) = &options.append_dim {
            if output_path.exists() {
                return write_append_dim_update(output_path, vars, append_dim);
            }
        } else if output_path.exists() {
            return write_add_new_vars(output_path, vars);
        }
    }

    write_new_streaming_file(output_path, dims, vars, options)
}

fn write_region_update(
    path: &Path,
    vars: &[WriteVarInput],
    region: &BTreeMap<String, RegionSliceSpec>,
) -> Result<WriteDatasetReport> {
    if region.is_empty() {
        return Err(OpsError::InvalidOption(
            "region mapping must specify at least one dimension".into(),
        ));
    }
    let mut appender = Nc4Appender::open_path(path)?;
    for var in vars {
        validate_var_payload(var)?;
        let rank = var.dim_names.len();
        let mut origin = vec![0u64; rank];
        let mut matched_region_dim = false;
        for (axis, dname) in var.dim_names.iter().enumerate() {
            if let Some(slice) = region.get(dname.trim_matches('/')) {
                if slice.stop < slice.start {
                    return Err(OpsError::InvalidOption(format!(
                        "region slice stop ({}) < start ({}) for dim '{dname}'",
                        slice.stop, slice.start
                    )));
                }
                let expected = slice.stop - slice.start;
                if var.shape[axis] != expected {
                    return Err(OpsError::SchemaMismatch(format!(
                        "variable '{}' dim '{dname}' length {} does not match region length {expected}",
                        var.name, var.shape[axis]
                    )));
                }
                origin[axis] = slice.start;
                matched_region_dim = true;
            }
        }
        if !matched_region_dim {
            return Err(OpsError::InvalidOption(format!(
                "variable '{}' does not span any dimension in region",
                var.name
            )));
        }
        appender.write_region_bytes(
            &var.name,
            var.dtype.clone(),
            &origin,
            &var.shape,
            &var.data_le,
        )?;
    }
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: vars.len(),
        file_space_page_size: None,
        appended_dim: None,
        appended_count: 0,
    })
}

fn write_append_dim_update(
    path: &Path,
    vars: &[WriteVarInput],
    append_dim: &str,
) -> Result<WriteDatasetReport> {
    let dim_key = append_dim.trim_matches('/');
    let mut appender = Nc4Appender::open_path(path)?;
    let mut append_count: Option<u64> = None;
    let mut slices = Vec::new();
    for var in vars {
        validate_var_payload(var)?;
        let Some(axis) = var
            .dim_names
            .iter()
            .position(|d| d.trim_matches('/') == dim_key)
        else {
            continue;
        };
        let count = var.shape[axis];
        if let Some(prev) = append_count {
            if prev != count {
                return Err(OpsError::SchemaMismatch(format!(
                    "variable '{}' append length {count} does not match earlier variable length {prev}",
                    var.name
                )));
            }
        } else {
            append_count = Some(count);
        }
        slices.push(AppendVarSlice::from_le_bytes(
            &var.name,
            var.dtype.clone(),
            &var.data_le,
        ));
    }
    let count = append_count.ok_or_else(|| {
        OpsError::SchemaMismatch(format!("no input variable spans append_dim '{dim_key}'"))
    })?;
    appender.append_along_dim(dim_key, count, &slices)?;
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: slices.len(),
        file_space_page_size: None,
        appended_dim: Some(dim_key.to_string()),
        appended_count: count,
    })
}

fn write_add_new_vars(path: &Path, vars: &[WriteVarInput]) -> Result<WriteDatasetReport> {
    let mut appender = Nc4Appender::open_path(path)?;
    for var in vars {
        validate_var_payload(var)?;
        let mut spec = AppendVariableSpec {
            name: var.name.clone(),
            dim_names: var.dim_names.clone(),
            dtype: var.dtype.clone(),
            chunk_shape: var.chunk_shape.clone(),
            shuffle: var.shuffle,
            deflate_level: var.deflate_level,
            fletcher32: var.fletcher32,
            fill_mode: netcdf_writer::NcFillMode::Fill,
            fill_time: None,
            fill_value_le: var.fill_value_le.clone(),
            attributes: var.attributes.clone(),
        };
        if var.fill_value_le.is_some() {
            spec.fill_time = Some(netcdf_writer::NcFillTime::IfSet);
        }
        appender.add_variable_raw_le(&spec, Some(&var.data_le))?;
    }
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: vars.len(),
        file_space_page_size: None,
        appended_dim: None,
        appended_count: 0,
    })
}

fn write_new_streaming_file(
    path: &Path,
    dims: &[(String, u64)],
    vars: &[WriteVarInput],
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let format = match options.format {
        NcWriteFormat::AutoClassic => NcWriteFormat::Nc4,
        other => other,
    };
    let mut schema = StreamingNcSchema::new();
    if let Some(ps) = options.file_space.page_size() {
        schema.set_file_space_page_size(ps)?;
    }
    for attr in &options.global_attrs {
        schema.add_attribute(attr.name.clone(), attr.value.clone())?;
    }

    let mut dim_ids = BTreeMap::new();
    for (dname, dsize) in dims {
        let is_unlim = options.unlimited_dims.contains(dname)
            || options
                .append_dim
                .as_deref()
                .is_some_and(|a| a.trim_matches('/') == dname.trim_matches('/'));
        let id = if is_unlim {
            schema.add_unlimited_dimension(dname.clone())?
        } else {
            schema.add_dimension(dname.clone(), *dsize)?
        };
        dim_ids.insert(dname.clone(), id);
    }

    let mut var_ids = Vec::with_capacity(vars.len());
    for var in vars {
        validate_var_payload(var)?;
        let vdims: Vec<_> = var
            .dim_names
            .iter()
            .map(|d| {
                dim_ids.get(d).copied().ok_or_else(|| {
                    OpsError::SchemaMismatch(format!(
                        "variable '{}' references unknown dimension '{d}'",
                        var.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let vid = schema_add_variable(&mut schema, &var.name, &var.dtype, &vdims)?;
        if let Some(cs) = &var.chunk_shape {
            schema.set_variable_chunking(vid, cs.clone())?;
        }
        if var.deflate_level.is_some() || var.shuffle {
            schema.set_variable_deflate(vid, var.deflate_level, var.shuffle)?;
        }
        if var.fletcher32 {
            schema.set_variable_fletcher32(vid, true)?;
        }
        if let Some(fv) = &var.fill_value_le {
            set_fill_value_from_le!(&mut schema, vid, &var.dtype, fv);
        }
        for attr in &var.attributes {
            if attr.name != "_FillValue" {
                schema.add_variable_attribute(vid, attr.name.clone(), attr.value.clone())?;
            }
        }
        var_ids.push(vid);
    }

    let budget = ResourceBudget {
        max_mem_bytes: options.max_mem_bytes,
        ..Default::default()
    };
    let session = PlannedSession::new(budget)?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let tmp_path = unique_temp_path(parent, stem, ".tmp");

    struct CleanupGuard<'a> {
        path: &'a Path,
        committed: bool,
    }
    impl Drop for CleanupGuard<'_> {
        fn drop(&mut self) {
            if !self.committed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut guard = CleanupGuard {
        path: &tmp_path,
        committed: false,
    };

    let mut writer =
        StreamingNetcdfWriter::create_path(&tmp_path, schema, NcWriteOptions { format })?;
    let mut windows_written = 0usize;
    for (var, &vid) in vars.iter().zip(&var_ids) {
        if var.data_le.is_empty() {
            continue;
        }
        if var.shape.is_empty() {
            classic_write_scalar_bytes(&mut writer, vid, &var.dtype, &var.data_le)?;
            windows_written += 1;
            continue;
        }
        if var.shape[0] == 0 {
            continue;
        }
        if matches!(format, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic)
            && var.chunk_shape.is_some()
        {
            let elem_bytes = u64::try_from(var.dtype.size()?.max(1)).unwrap_or(1);
            let row_elems = var.shape[1..]
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| OpsError::InvalidOption("row element count overflow".into()))?;
            let row_bytes = usize::try_from(
                row_elems
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| OpsError::InvalidOption("row byte count overflow".into()))?,
            )
            .map_err(|_| OpsError::InvalidOption("row bytes overflow usize".into()))?;
            let plan = session.plan_wavefront(
                &var.shape,
                elem_bytes,
                var.chunk_shape.as_deref(),
                var.chunk_shape.as_deref(),
                1,
                Some(0),
                None,
                None,
            )?;
            let mut cur_step = plan
                .window_shape
                .first()
                .copied()
                .unwrap_or(var.shape[0])
                .clamp(1, var.shape[0]);
            let align0 = var
                .chunk_shape
                .as_deref()
                .and_then(|c| c.first().copied())
                .unwrap_or(1)
                .clamp(1, var.shape[0]);
            let governor = session.governor_for(&plan, vec![align0], vec![var.shape[0]], true)?;
            let mut pos = 0u64;
            while pos < var.shape[0] {
                let step = cur_step.min(var.shape[0] - pos).max(1);
                let mut sub_origin = vec![0u64; var.shape.len()];
                sub_origin[0] = pos;
                let mut sub_shape = var.shape.clone();
                sub_shape[0] = step;
                let start_b = usize::try_from(pos)
                    .map_err(|_| OpsError::InvalidOption("window start overflow".into()))?
                    .checked_mul(row_bytes)
                    .ok_or_else(|| OpsError::InvalidOption("window byte start overflow".into()))?;
                let len_b = usize::try_from(step)
                    .map_err(|_| OpsError::InvalidOption("window len overflow".into()))?
                    .checked_mul(row_bytes)
                    .ok_or_else(|| OpsError::InvalidOption("window byte len overflow".into()))?;
                let end_b = start_b
                    .checked_add(len_b)
                    .ok_or_else(|| OpsError::InvalidOption("window byte end overflow".into()))?;
                let slice_bytes = var.data_le.get(start_b..end_b).ok_or_else(|| {
                    OpsError::SchemaMismatch(format!(
                        "variable '{}' window [{start_b}..{end_b}) exceeds data length {}",
                        var.name,
                        var.data_le.len()
                    ))
                })?;
                classic_write_slab_bytes(
                    &mut writer,
                    vid,
                    &var.dtype,
                    &sub_origin,
                    &sub_shape,
                    slice_bytes,
                )?;
                pos = pos.saturating_add(step);
                windows_written += 1;
                if pos < var.shape[0] {
                    let est_ws = u128::try_from(len_b).unwrap_or(u128::MAX);
                    if let Ok(adj) = session.step_governor_live(&governor, &[step], est_ws) {
                        if let Some(&next) = adj.next_batch.first() {
                            cur_step = next.clamp(1, var.shape[0]);
                        }
                    }
                }
            }
        } else {
            let origin0 = vec![0u64; var.shape.len()];
            classic_write_slab_bytes(
                &mut writer,
                vid,
                &var.dtype,
                &origin0,
                &var.shape,
                &var.data_le,
            )?;
            windows_written += 1;
        }
    }
    writer.finish()?;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&tmp_path)?
        .sync_all()?;
    netcdf_writer::replace_file_with_retry(
        &tmp_path,
        path,
        netcdf_writer::AtomicReplacePolicy::default(),
    )?;
    guard.committed = true;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: format!("{format:?}"),
        windows_written,
        file_space_page_size: options.file_space.page_size(),
        appended_dim: None,
        appended_count: 0,
    })
}
