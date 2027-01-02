//! NCO/`nccopy`-parity lossless NetCDF file operations:
//! - [`concat_netcdf`] (`ncrcat` / `ncecat` concatenation)
//! - [`subset_netcdf`] (`ncks` variable/group/hyperslab subsetting & `--fix_rec_dmn`/`--mk_rec_dmn`)
//! - [`convert_netcdf_kind`] (`nccopy -k/-u/-c/-d/-s` format & unlimited conversion)
//!
//! Uses zero-decompression raw chunk passthrough (`read_raw_chunk` -> `write_raw_chunk`)
//! whenever source and target chunk shape, dtype, byte order, and filter pipelines match.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use hdf5_core::{FilterDescription, FILTER_SHUFFLE};
use hdf5_reader::Hdf5File;
use netcdf_core::json::JsonWriter;
use netcdf_core::{NcAttribute, NcFormat, NcGroup, NcType, NcVariable};
use netcdf_planner::run_with_threads;
use netcdf_reader::NcFile;
use netcdf_writer::{NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter};

use crate::common::{
    apply_classic_fill_attr, atomic_write_file, build_canonical_filters, check_chunk_nonzero,
    checked_product_u64, choose_default_nc4_chunk_shape, clamp_chunk_shape_to_fixed,
    classic_write_slab_bytes, collect_groups, default_fill_bytes_le, extract_fill_bytes_le,
    filters_embed_chunk_dims, for_each_box_row, for_each_manifest_chunk_batch, format_label,
    increment_coords, is_classic_format, is_coord_var, is_little_endian_datatype,
    is_nc4_write_format, join_path, maybe_append_history_attr, nc_format_to_write, nc_type_to_h5,
    normalize_rel_path, path_basename, raw_chunk_batch_budget, read_var_all_bytes_le,
    read_var_slab_bytes_le, refresh_filters_for_chunk_shape, resolve_dim_path_in_ancestors,
    resolve_h5_dataset, resolve_target_nc_format, schema_add_variable, slice_for_box,
    split_parent_leaf, validate_attr_for_format, validate_dtype_for_format, ClassicFormatVar,
};
use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
use crate::telemetry::{log_message, LogLevel};
use crate::OpenLimits;
use crate::{OpsError, Result};

/// Execution mode chosen per variable by an operation plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyMode {
    RawPassthrough,
    Recode,
    ClassicRecordCopy,
    ClassicSlabCopy,
}

impl CopyMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawPassthrough => "raw_passthrough",
            Self::Recode => "recode",
            Self::ClassicRecordCopy => "classic_record_copy",
            Self::ClassicSlabCopy => "classic_slab_copy",
        }
    }
}

/// Per-variable execution plan entry emitted for dry-runs and reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanEntry {
    pub variable: String,
    pub mode: CopyMode,
    pub estimated_raw_bytes: u64,
    pub estimated_logical_bytes: u64,
    pub reason: String,
}

/// Complete dry-run / execution plan for a file operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OperationPlan {
    pub target_format: String,
    pub entries: Vec<PlanEntry>,
    pub raw_bytes_total: u64,
    pub logical_bytes_total: u64,
}

impl OperationPlan {
    /// Compression ratio (`logical / raw`), or `0.0` when raw bytes are zero.
    pub fn compression_ratio(&self) -> f64 {
        if self.raw_bytes_total == 0 {
            0.0
        } else {
            (self.logical_bytes_total as f64) / (self.raw_bytes_total as f64)
        }
    }
}

/// Summary returned by [`concat_netcdf`], [`subset_netcdf`], and [`convert_netcdf_kind`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperationReport {
    pub dry_run: bool,
    pub output_path: Option<PathBuf>,
    pub plan: OperationPlan,
    pub raw_chunks_copied: u64,
    pub chunks_recoded: u64,
}

impl OperationReport {
    /// Serialize the report to RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(256);
        jw.ch('{');
        let mut first = true;
        jw.kv_bool(&mut first, "dry_run", self.dry_run);
        jw.kv_str(&mut first, "target_format", &self.plan.target_format);
        jw.kv_u64(&mut first, "raw_chunks_copied", self.raw_chunks_copied);
        jw.kv_u64(&mut first, "chunks_recoded", self.chunks_recoded);
        jw.kv_u64(&mut first, "raw_bytes_total", self.plan.raw_bytes_total);
        jw.kv_u64(
            &mut first,
            "logical_bytes_total",
            self.plan.logical_bytes_total,
        );
        jw.key(&mut first, "entries");
        jw.ch('[');
        for (i, e) in self.plan.entries.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut ef = true;
            jw.kv_str(&mut ef, "variable", &e.variable);
            jw.kv_str(&mut ef, "mode", e.mode.as_str());
            jw.kv_u64(&mut ef, "estimated_raw_bytes", e.estimated_raw_bytes);
            jw.kv_u64(
                &mut ef,
                "estimated_logical_bytes",
                e.estimated_logical_bytes,
            );
            jw.kv_str(&mut ef, "reason", &e.reason);
            jw.ch('}');
        }
        jw.ch(']');
        jw.kv_usize(&mut first, "variable_count", self.plan.entries.len());
        jw.ch('}');
        jw.into_string()
    }
}

/// Concatenation mode matching NCO `ncrcat` vs `ncecat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConcatMode {
    /// Append along an existing dimension (`ncrcat`).
    #[default]
    Record,
    /// Prepend a new leading dimension indexed by input file (`ncecat`).
    NewDim,
}

/// Per-variable chunking and filter overrides (`nccopy -c/-d/-s`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VarOverride {
    pub chunk_shape: Option<Vec<u64>>,
    pub deflate_level: Option<u8>,
    pub shuffle: Option<bool>,
    pub fletcher32: Option<bool>,
}

/// Options for [`concat_netcdf`].
#[derive(Debug, Clone)]
pub struct ConcatOptions {
    pub dim: String,
    pub mode: ConcatMode,
    pub append_history: bool,
    pub history_entry: Option<String>,
    pub record_threads: bool,
    pub jobs: Option<usize>,
    pub max_mem_bytes: Option<u128>,
    pub dry_run: bool,
    pub open_limits: OpenLimits,
}

impl Default for ConcatOptions {
    fn default() -> Self {
        Self {
            dim: "time".to_string(),
            mode: ConcatMode::Record,
            append_history: false,
            history_entry: None,
            record_threads: false,
            jobs: None,
            max_mem_bytes: None,
            dry_run: false,
            open_limits: OpenLimits::default(),
        }
    }
}

/// Python/NCO-style hyperslab along one dimension (supports negative indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabSpec {
    pub start: Option<i64>,
    pub stop: Option<i64>,
    pub stride: usize,
}

impl SlabSpec {
    /// Resolve this specification against `dim_len` into `(start, stop, stride)`.
    pub fn resolve(self, dim_name: &str, dim_len: u64) -> Result<(u64, u64, u64)> {
        if self.stride == 0 {
            return Err(OpsError::InvalidOption(format!(
                "hyperslab stride for dimension '{dim_name}' must be >= 1"
            )));
        }
        let len_i = i64::try_from(dim_len)
            .map_err(|_| OpsError::InvalidOption(format!("dimension '{dim_name}' exceeds i64")))?;
        let norm = |idx: i64| -> i64 {
            let v = if idx < 0 {
                len_i.saturating_add(idx)
            } else {
                idx
            };
            v.clamp(0, len_i)
        };
        let start = self.start.map_or(0, norm);
        let stop = self.stop.map_or(len_i, norm);
        if stop < start {
            return Err(OpsError::InvalidOption(format!(
                "hyperslab stop ({stop}) precedes start ({start}) on dimension '{dim_name}'"
            )));
        }
        Ok((
            u64::try_from(start).unwrap_or(0),
            u64::try_from(stop).unwrap_or(dim_len),
            u64::try_from(self.stride).unwrap_or(1),
        ))
    }
}

/// Options for [`subset_netcdf`].
#[derive(Debug, Clone)]
pub struct SubsetOptions {
    pub variables: Option<Vec<String>>,
    pub groups: Option<Vec<String>>,
    pub include_coords: bool,
    pub hyperslab: BTreeMap<String, SlabSpec>,
    pub fix_unlimited: Vec<String>,
    pub make_unlimited: Vec<String>,
    pub fix_all_unlimited: bool,
    pub append_history: bool,
    pub history_entry: Option<String>,
    pub jobs: Option<usize>,
    pub max_mem_bytes: Option<u128>,
    pub dry_run: bool,
    pub open_limits: OpenLimits,
}

impl Default for SubsetOptions {
    fn default() -> Self {
        Self {
            variables: None,
            groups: None,
            include_coords: true,
            hyperslab: BTreeMap::new(),
            fix_unlimited: Vec::new(),
            make_unlimited: Vec::new(),
            fix_all_unlimited: false,
            append_history: false,
            history_entry: None,
            jobs: None,
            max_mem_bytes: None,
            dry_run: false,
            open_limits: OpenLimits::default(),
        }
    }
}

/// Options for [`convert_netcdf_kind`].
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    pub kind: NcWriteFormat,
    pub fix_all_unlimited: bool,
    pub fix_unlimited: Vec<String>,
    pub make_unlimited: Vec<String>,
    pub default_override: Option<VarOverride>,
    pub var_overrides: BTreeMap<String, VarOverride>,
    pub append_history: bool,
    pub history_entry: Option<String>,
    pub jobs: Option<usize>,
    pub max_mem_bytes: Option<u128>,
    pub dry_run: bool,
    pub open_limits: OpenLimits,
}

impl ConvertOptions {
    pub fn new(kind: NcWriteFormat) -> Self {
        Self {
            kind,
            fix_all_unlimited: false,
            fix_unlimited: Vec::new(),
            make_unlimited: Vec::new(),
            default_override: None,
            var_overrides: BTreeMap::new(),
            append_history: false,
            history_entry: None,
            jobs: None,
            max_mem_bytes: None,
            dry_run: false,
            open_limits: OpenLimits::default(),
        }
    }
}

/// Discovered logical variable metadata across root and nested groups.
#[derive(Debug, Clone)]
pub(crate) struct LogicalVar {
    pub(crate) rel_path: String,
    pub(crate) group_path: String,
    pub(crate) var: NcVariable,
}

pub(crate) fn discover_variables(
    root: &NcGroup,
    group_filter: Option<&BTreeSet<String>>,
) -> Vec<LogicalVar> {
    let mut groups = Vec::new();
    collect_groups(root, "", &mut groups);
    let mut vars = Vec::new();
    for (gp, grp) in groups {
        let norm_gp = normalize_rel_path(&gp);
        if let Some(filter) = group_filter {
            if !filter.is_empty() && !filter.contains(&norm_gp) && !filter.contains(&gp) {
                continue;
            }
        }
        for v in &grp.variables {
            let rel_path = join_path(&norm_gp, &v.name);
            vars.push(LogicalVar {
                rel_path,
                group_path: norm_gp.clone(),
                var: v.clone(),
            });
        }
    }
    vars
}

fn discover_dims(root: &NcGroup) -> Vec<(String, u64, bool)> {
    let mut groups = Vec::new();
    collect_groups(root, "", &mut groups);
    let mut dims = Vec::new();
    for (gp, grp) in groups {
        let norm_gp = normalize_rel_path(&gp);
        for d in &grp.dimensions {
            dims.push((join_path(&norm_gp, &d.name), d.size, d.is_unlimited));
        }
    }
    dims
}

pub(crate) fn discover_dims_with_synthetic(
    root: &NcGroup,
    vars: &[LogicalVar],
) -> (Vec<(String, u64, bool)>, BTreeSet<String>) {
    let mut dims = discover_dims(root);
    let mut known_dims: BTreeSet<String> = dims.iter().map(|d| d.0.clone()).collect();
    // Register synthetic dimensions (e.g. `phony_dim_*` or `dim_*` from plain HDF5 files)
    // that appear on variables without explicit NetCDF-4 dimension scales.
    for lv in vars {
        let vdims = resolve_var_dim_paths(lv, &known_dims);
        for (dim_obj, dpath) in lv.var.dimensions().iter().zip(vdims) {
            if known_dims.insert(dpath.clone()) {
                dims.push((dpath, dim_obj.size, dim_obj.is_unlimited));
            }
        }
    }
    (dims, known_dims)
}

fn var_shape_in_file(nc: &NcFile, rel_path: &str) -> Result<Vec<u64>> {
    Ok(nc.variable(rel_path)?.shape())
}

pub(crate) fn insert_group_and_ancestors(set: &mut BTreeSet<String>, path: &str) {
    let mut cur = path.trim_matches('/');
    while !cur.is_empty() {
        if !set.insert(cur.to_string()) {
            break;
        }
        cur = match cur.rsplit_once('/') {
            Some((parent, _)) => parent,
            None => "",
        };
    }
}

pub(crate) fn resolve_var_dim_paths(lv: &LogicalVar, known_dims: &BTreeSet<String>) -> Vec<String> {
    lv.var
        .dimensions()
        .iter()
        .map(|d| {
            resolve_dim_path_in_ancestors(&lv.group_path, &d.name, known_dims)
                .unwrap_or_else(|| join_path(&lv.group_path, &d.name))
        })
        .collect()
}

fn raw_concat_attrs_match(a: &[NcAttribute], b: &[NcAttribute]) -> bool {
    for key in ["_FillValue", "scale_factor", "add_offset"] {
        let va = a.iter().find(|x| x.name == key).map(|x| &x.value);
        let vb = b.iter().find(|x| x.name == key).map(|x| &x.value);
        if va != vb {
            return false;
        }
    }
    true
}

fn batch_len_axis0(shape: &[u64], elem_size: usize, max_mem_bytes: Option<u128>) -> u64 {
    let Some(&dim0) = shape.first() else {
        return 0;
    };
    if dim0 == 0 {
        return 0;
    }
    let Some(budget) = max_mem_bytes else {
        return dim0;
    };
    let row_elems = shape[1..]
        .iter()
        .fold(1u128, |acc, &d| acc.saturating_mul(u128::from(d)));
    let row_bytes = row_elems
        .saturating_mul(u128::try_from(elem_size.max(1)).unwrap_or(1))
        .max(1);
    let rows = (budget / row_bytes).max(1);
    u64::try_from(rows).unwrap_or(dim0).min(dim0)
}

pub(crate) fn stream_copy_var_slabs<F>(
    nc: &NcFile,
    path: &str,
    dtype: &NcType,
    shape: &[u64],
    max_mem_bytes: Option<u128>,
    mut write_fn: F,
) -> Result<()>
where
    F: FnMut(&[u64], &[u64], &[u8]) -> Result<()>,
{
    if shape.contains(&0) {
        return Ok(());
    }
    if shape.is_empty() {
        let bytes = read_var_all_bytes_le(nc, path, dtype)?;
        return write_fn(&[], &[], &bytes);
    }
    let elem_sz = dtype.size().unwrap_or(1);
    let step = batch_len_axis0(shape, elem_sz, max_mem_bytes);
    let total0 = shape[0];
    let mut off0 = 0u64;
    while off0 < total0 {
        let take = step.min(total0.saturating_sub(off0));
        let mut origin = vec![0u64; shape.len()];
        origin[0] = off0;
        let mut box_shape = shape.to_vec();
        box_shape[0] = take;
        let sel = slice_for_box(&origin, &box_shape)?;
        let bytes = read_var_slab_bytes_le(nc, path, dtype, &sel)?;
        write_fn(&origin, &box_shape, &bytes)?;
        off0 = off0.saturating_add(take);
    }
    Ok(())
}

fn apply_filter_override(
    base: &[FilterDescription],
    ov: &VarOverride,
    elem_size: usize,
) -> Result<Vec<FilterDescription>> {
    build_canonical_filters(base, ov.deflate_level, ov.shuffle, ov.fletcher32, elem_size)
}

fn filters_match(a: &[FilterDescription], b: &[FilterDescription]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b)
        .all(|(x, y)| x.id == y.id && (x.id == FILTER_SHUFFLE || x.client_data == y.client_data))
}

const CONCAT_HANDLE_CACHE_LIMIT: usize = 32;

enum ConcatNcHandle<'a> {
    Cached(&'a NcFile),
    Owned(Box<NcFile>),
}

impl std::ops::Deref for ConcatNcHandle<'_> {
    type Target = NcFile;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Cached(nc) => nc,
            Self::Owned(nc) => nc,
        }
    }
}

fn resolve_concat_file<'a>(
    file_idx: usize,
    path: &Path,
    first_nc: &'a NcFile,
    cached_rest: &'a [NcFile],
    limits: OpenLimits,
) -> Result<ConcatNcHandle<'a>> {
    if file_idx == 0 {
        Ok(ConcatNcHandle::Cached(first_nc))
    } else if let Some(nc) = cached_rest.get(file_idx - 1) {
        Ok(ConcatNcHandle::Cached(nc))
    } else {
        Ok(ConcatNcHandle::Owned(Box::new(NcFile::open_with_options(
            path,
            limits.to_nc_open_options(),
        )?)))
    }
}

pub(crate) struct SchemaVar<'a> {
    pub(crate) dtype: &'a NcType,
    pub(crate) attributes: &'a [NcAttribute],
}

pub(crate) fn validate_schema_for_format(
    root: &NcGroup,
    vars: &[SchemaVar<'_>],
    dims: &[(String, u64, bool)],
    target: NcWriteFormat,
) -> Result<()> {
    if !matches!(target, NcWriteFormat::Nc4) && !root.groups.is_empty() {
        return Err(OpsError::IncompatibleFormat {
            target,
            reason: "nested groups require NetCDF-4".into(),
        });
    }
    if matches!(
        target,
        NcWriteFormat::Classic
            | NcWriteFormat::Offset64
            | NcWriteFormat::Cdf5
            | NcWriteFormat::AutoClassic
    ) {
        let unlim_count = dims.iter().filter(|d| d.2).count();
        if unlim_count > 1 {
            return Err(OpsError::IncompatibleFormat {
                target,
                reason: format!(
                    "classic format allows at most 1 unlimited dimension, found {unlim_count}"
                ),
            });
        }
    }
    for attr in &root.attributes {
        validate_attr_for_format(&attr.name, &attr.value, target)?;
    }
    for lv in vars {
        validate_dtype_for_format(lv.dtype, target)?;
        for attr in lv.attributes {
            validate_attr_for_format(&attr.name, &attr.value, target)?;
        }
    }
    Ok(())
}

pub(crate) fn collect_group_attrs(root: &NcGroup) -> Vec<(String, Vec<NcAttribute>)> {
    let mut groups = Vec::new();
    collect_groups(root, "", &mut groups);
    groups
        .into_iter()
        .filter(|(gp, _)| gp != "/")
        .map(|(gp, g)| (normalize_rel_path(&gp), g.attributes.clone()))
        .collect()
}

fn apply_unlimited_flags(
    dims: &mut [(String, u64, bool)],
    fix_all: bool,
    fix_list: &[String],
    make_list: &[String],
) {
    let fix_set: BTreeSet<&str> = fix_list.iter().map(String::as_str).collect();
    let make_set: BTreeSet<&str> = make_list.iter().map(String::as_str).collect();
    for (name, _, unlim) in dims.iter_mut() {
        let leaf = split_parent_leaf(name).1;
        if fix_all || fix_set.contains(name.as_str()) || fix_set.contains(leaf) {
            *unlim = false;
        }
        if make_set.contains(name.as_str()) || make_set.contains(leaf) {
            *unlim = true;
        }
    }
}

fn estimate_var_raw_bytes(h5: Option<&Hdf5File>, rel_path: &str, logical: u64) -> u64 {
    let Some(file) = h5 else {
        return logical;
    };
    resolve_h5_dataset(file, rel_path)
        .ok()
        .and_then(|ds| ds.chunk_manifest().ok())
        .map_or(logical, |m| {
            m.chunks
                .iter()
                .fold(0u64, |acc, c| acc.saturating_add(c.length))
        })
}

fn build_concat_root_attrs(
    first_attrs: &[NcAttribute],
    inputs: &[PathBuf],
    opts: &ConcatOptions,
) -> Vec<NcAttribute> {
    let mut attrs = first_attrs.to_vec();
    maybe_append_history_attr(
        &mut attrs,
        opts.append_history,
        opts.history_entry.as_deref(),
        || {
            let names: Vec<&str> = inputs.iter().map(|p| path_basename(p.as_path())).collect();
            format!("netcdfrust cat --dim {} {}", opts.dim, names.join(" "))
        },
    );
    if opts.record_threads {
        if let Some(jobs) = opts.jobs {
            attrs.push(NcAttribute {
                name: "nco_openmp_thread_number".to_string(),
                value: netcdf_core::NcAttrValue::Ints(vec![i32::try_from(jobs).unwrap_or(1)]),
            });
        }
    }
    attrs
}

/// Concatenate multiple NetCDF files along `opts.dim` (`ncrcat`) or prepend a new dimension (`ncecat`).
pub fn concat_netcdf<P: AsRef<Path>>(
    inputs: &[P],
    output: impl AsRef<Path>,
    opts: &ConcatOptions,
) -> Result<OperationReport> {
    let input_paths: Vec<PathBuf> = inputs.iter().map(|p| p.as_ref().to_path_buf()).collect();
    if input_paths.is_empty() {
        return Err(OpsError::InvalidOption(
            "concat_netcdf requires at least one input file".into(),
        ));
    }
    let out_path = output.as_ref().to_path_buf();
    let jobs = opts.jobs;
    run_with_threads(jobs, || concat_netcdf_inner(&input_paths, &out_path, opts))
}

fn concat_netcdf_inner(
    inputs: &[PathBuf],
    output: &Path,
    opts: &ConcatOptions,
) -> Result<OperationReport> {
    let first_nc = NcFile::open_with_options(&inputs[0], opts.open_limits.to_nc_open_options())?;
    let target_fmt = first_nc.format();
    let first_h5 = first_nc.hdf5_file();
    let first_root = first_nc.root_group()?;
    let first_vars = discover_variables(first_root, None);
    let (first_dims, first_dim_names) = discover_dims_with_synthetic(first_root, &first_vars);
    let first_var_map: BTreeMap<String, &LogicalVar> =
        first_vars.iter().map(|v| (v.rel_path.clone(), v)).collect();

    // Validate compatibility across all inputs and accumulate dim lengths.
    let mut agg_lengths: Vec<u64> = Vec::with_capacity(inputs.len());
    let mut agg_total = 0u64;
    if opts.mode == ConcatMode::Record {
        let Some(first_dim) = first_dims
            .iter()
            .find(|d| d.0 == opts.dim || split_parent_leaf(&d.0).1 == opts.dim)
        else {
            return Err(OpsError::SchemaMismatch(format!(
                "aggregation dimension '{}' not found in first input",
                opts.dim
            )));
        };
        agg_lengths.push(first_dim.1);
        agg_total = agg_total.saturating_add(first_dim.1);
    }

    let mut per_var_raw_ok: BTreeMap<String, bool> = BTreeMap::new();
    let mut per_var_chunk: BTreeMap<String, Option<Vec<u64>>> = BTreeMap::new();
    let mut per_var_filters: BTreeMap<String, Vec<FilterDescription>> = BTreeMap::new();
    let mut per_var_est_raw: BTreeMap<String, u64> = BTreeMap::new();
    let mut per_var_est_log: BTreeMap<String, u64> = BTreeMap::new();

    for lv in &first_vars {
        let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
        let log_b = checked_product_u64(&lv.var.shape())
            .unwrap_or(0)
            .saturating_mul(elem_sz);
        per_var_est_log.insert(lv.rel_path.clone(), log_b);
        per_var_est_raw.insert(
            lv.rel_path.clone(),
            estimate_var_raw_bytes(first_h5, &lv.rel_path, log_b),
        );
        if let Some(h5) = first_h5 {
            let ds = resolve_h5_dataset(h5, &lv.rel_path)?;
            let cs = ds.chunk_shape().map(|c| c.to_vec());
            if let Some(ref c) = cs {
                check_chunk_nonzero(c, &lv.rel_path)?;
            }
            let filters = ds.filters().to_vec();
            let le_ok = is_little_endian_datatype(ds.dtype());
            let vdims = resolve_var_dim_paths(lv, &first_dim_names);
            let agg_axis = vdims
                .iter()
                .position(|dn| dn == &opts.dim || split_parent_leaf(dn).1 == opts.dim);
            let raw_ok = le_ok
                && match (&cs, opts.mode, agg_axis) {
                    (Some(_), ConcatMode::NewDim, _) => {
                        is_coord_var(&lv.var) || !filters_embed_chunk_dims(&filters)
                    }
                    (Some(c), ConcatMode::Record, Some(0)) => {
                        inputs.len() == 1 || first_dim_len_for(&lv.var, 0) % c[0] == 0
                    }
                    (Some(_), ConcatMode::Record, None) => true,
                    _ => false,
                };
            per_var_raw_ok.insert(lv.rel_path.clone(), raw_ok);
            per_var_chunk.insert(lv.rel_path.clone(), cs);
            per_var_filters.insert(lv.rel_path.clone(), filters);
        } else {
            per_var_raw_ok.insert(lv.rel_path.clone(), false);
            per_var_chunk.insert(lv.rel_path.clone(), None);
            per_var_filters.insert(lv.rel_path.clone(), Vec::new());
        }
    }

    let mut cached_rest: Vec<NcFile> = if inputs.len() <= CONCAT_HANDLE_CACHE_LIMIT {
        Vec::with_capacity(inputs.len().saturating_sub(1))
    } else {
        Vec::new()
    };

    for (file_pos, path) in inputs.iter().enumerate().skip(1) {
        let nc = NcFile::open_with_options(path, opts.open_limits.to_nc_open_options())?;
        let h5 = nc.hdf5_file();
        let root = nc.root_group()?;
        let vars = discover_variables(root, None);
        let (dims, dim_names) = discover_dims_with_synthetic(root, &vars);
        if vars.len() != first_vars.len() {
            return Err(OpsError::SchemaMismatch(format!(
                "variable count mismatch in {}: expected {}, got {}",
                path.display(),
                first_vars.len(),
                vars.len()
            )));
        }
        if opts.mode == ConcatMode::Record {
            let Some(d) = dims
                .iter()
                .find(|d| d.0 == opts.dim || split_parent_leaf(&d.0).1 == opts.dim)
            else {
                return Err(OpsError::SchemaMismatch(format!(
                    "dimension '{}' missing in {}",
                    opts.dim,
                    path.display()
                )));
            };
            agg_lengths.push(d.1);
            agg_total = agg_total.saturating_add(d.1);
        }
        for lv in &vars {
            let Some(first_lv) = first_var_map.get(&lv.rel_path) else {
                return Err(OpsError::SchemaMismatch(format!(
                    "unexpected variable '{}' in {}",
                    lv.rel_path,
                    path.display()
                )));
            };
            if lv.var.dtype != first_lv.var.dtype {
                return Err(OpsError::SchemaMismatch(format!(
                    "dtype mismatch for '{}': {:?} vs {:?} in {}",
                    lv.rel_path,
                    first_lv.var.dtype,
                    lv.var.dtype,
                    path.display()
                )));
            }
            let first_vdims = resolve_var_dim_paths(first_lv, &first_dim_names);
            let cur_vdims = resolve_var_dim_paths(lv, &dim_names);
            if first_vdims != cur_vdims {
                return Err(OpsError::SchemaMismatch(format!(
                    "dimension mismatch for '{}': {:?} vs {:?}",
                    lv.rel_path, first_vdims, cur_vdims
                )));
            }
            for (axis, (a, b)) in first_lv.var.shape().iter().zip(lv.var.shape()).enumerate() {
                let is_agg = opts.mode == ConcatMode::Record
                    && (first_vdims[axis] == opts.dim
                        || split_parent_leaf(&first_vdims[axis]).1 == opts.dim);
                if !is_agg && *a != b {
                    return Err(OpsError::SchemaMismatch(format!(
                        "extent mismatch on '{}' axis {axis}: {a} vs {b} in {}",
                        lv.rel_path,
                        path.display()
                    )));
                }
            }
            let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
            let log_b = checked_product_u64(&lv.var.shape())
                .unwrap_or(0)
                .saturating_mul(elem_sz);
            if let Some(acc) = per_var_est_log.get_mut(&lv.rel_path) {
                *acc = acc.saturating_add(log_b);
            }
            if let Some(acc) = per_var_est_raw.get_mut(&lv.rel_path) {
                *acc = acc.saturating_add(estimate_var_raw_bytes(h5, &lv.rel_path, log_b));
            }
            if let (Some(f_h5), Some(c_h5)) = (first_h5, h5) {
                let ds = resolve_h5_dataset(c_h5, &lv.rel_path)?;
                let first_ds = resolve_h5_dataset(f_h5, &lv.rel_path)?;
                let cs = ds.chunk_shape().map(|c| c.to_vec());
                if let Some(ref c) = cs {
                    check_chunk_nonzero(c, &lv.rel_path)?;
                }
                let filters = ds.filters().to_vec();
                let exp_cs = per_var_chunk.get(&lv.rel_path).and_then(|v| v.as_deref());
                let exp_fl = per_var_filters
                    .get(&lv.rel_path)
                    .map_or(&[][..], Vec::as_slice);
                let agg_axis = first_vdims
                    .iter()
                    .position(|dn| dn == &opts.dim || split_parent_leaf(dn).1 == opts.dim);
                let aligned = match (&cs, opts.mode, agg_axis) {
                    (Some(c), ConcatMode::Record, Some(0)) => {
                        let last_file = file_pos + 1 == inputs.len();
                        last_file || first_dim_len_for(&lv.var, 0) % c[0] == 0
                    }
                    (Some(_), ConcatMode::NewDim, _) => {
                        is_coord_var(&lv.var) || !filters_embed_chunk_dims(&filters)
                    }
                    (Some(_), ConcatMode::Record, None) => true,
                    _ => false,
                };
                if !is_little_endian_datatype(ds.dtype())
                    || cs.as_deref() != exp_cs
                    || !filters_match(&filters, exp_fl)
                    || ds.byte_order() != first_ds.byte_order()
                    || ds.fill_time() != first_ds.fill_time()
                    || !raw_concat_attrs_match(&first_lv.var.attributes, &lv.var.attributes)
                    || !aligned
                {
                    per_var_raw_ok.insert(lv.rel_path.clone(), false);
                }
            } else {
                per_var_raw_ok.insert(lv.rel_path.clone(), false);
            }
        }
        if inputs.len() <= CONCAT_HANDLE_CACHE_LIMIT {
            cached_rest.push(nc);
        }
    }

    let mut plan = OperationPlan {
        target_format: format_label(target_fmt).to_string(),
        ..OperationPlan::default()
    };
    for lv in &first_vars {
        let raw_ok = per_var_raw_ok.get(&lv.rel_path).copied().unwrap_or(false);
        let mode = if !is_classic_format(target_fmt) && raw_ok {
            CopyMode::RawPassthrough
        } else if is_classic_format(target_fmt) {
            let vdims = resolve_var_dim_paths(lv, &first_dim_names);
            let is_rec = opts.mode == ConcatMode::Record
                && vdims
                    .first()
                    .is_some_and(|dn| dn == &opts.dim || split_parent_leaf(dn).1 == opts.dim);
            if is_rec {
                CopyMode::ClassicRecordCopy
            } else {
                CopyMode::ClassicSlabCopy
            }
        } else {
            CopyMode::Recode
        };
        let raw_b = per_var_est_raw.get(&lv.rel_path).copied().unwrap_or(0);
        let log_b = per_var_est_log.get(&lv.rel_path).copied().unwrap_or(0);
        plan.raw_bytes_total = plan.raw_bytes_total.saturating_add(raw_b);
        plan.logical_bytes_total = plan.logical_bytes_total.saturating_add(log_b);
        plan.entries.push(PlanEntry {
            variable: lv.rel_path.clone(),
            mode,
            estimated_raw_bytes: raw_b,
            estimated_logical_bytes: log_b,
            reason: if mode == CopyMode::RawPassthrough {
                "chunk shape, dtype, byte order, and filters match".into()
            } else {
                "layout/format requires decode and re-encode".into()
            },
        });
    }

    if opts.dry_run {
        return Ok(OperationReport {
            dry_run: true,
            output_path: None,
            plan,
            raw_chunks_copied: 0,
            chunks_recoded: 0,
        });
    }

    let root_attrs = build_concat_root_attrs(&first_root.attributes, inputs, opts);
    let (raw_chunks_copied, chunks_recoded) = if is_classic_format(target_fmt) {
        concat_classic(
            inputs,
            output,
            opts,
            target_fmt,
            &first_dims,
            &first_vars,
            &first_dim_names,
            &root_attrs,
            &agg_lengths,
            &first_nc,
            &cached_rest,
        )?
    } else {
        concat_nc4(
            inputs,
            output,
            opts,
            target_fmt,
            first_root,
            &first_dims,
            &first_vars,
            &first_dim_names,
            &root_attrs,
            &agg_lengths,
            agg_total,
            &per_var_raw_ok,
            &per_var_chunk,
            &per_var_filters,
            &first_nc,
            &cached_rest,
        )?
    };

    log_message(
        LogLevel::Info,
        "ops",
        &format!(
            "concat wrote {} ({raw_chunks_copied} raw chunks, {chunks_recoded} recoded)",
            output.display()
        ),
    );
    Ok(OperationReport {
        dry_run: false,
        output_path: Some(output.to_path_buf()),
        plan,
        raw_chunks_copied,
        chunks_recoded,
    })
}

fn first_dim_len_for(var: &NcVariable, axis: usize) -> u64 {
    var.shape().get(axis).copied().unwrap_or(0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal classic concatenation execution sharing pre-validated schema state"
)]
fn concat_classic(
    inputs: &[PathBuf],
    output: &Path,
    opts: &ConcatOptions,
    target_fmt: NcFormat,
    first_dims: &[(String, u64, bool)],
    first_vars: &[LogicalVar],
    first_dim_names: &BTreeSet<String>,
    root_attrs: &[NcAttribute],
    agg_lengths: &[u64],
    first_nc: &NcFile,
    cached_rest: &[NcFile],
) -> Result<(u64, u64)> {
    atomic_write_file(output, |writer| {
        let mut schema = StreamingNcSchema::new();
        let mut dim_ids: BTreeMap<String, netcdf_writer::DimensionId> = BTreeMap::new();
        if opts.mode == ConcatMode::NewDim {
            let id = schema.add_unlimited_dimension(&opts.dim)?;
            dim_ids.insert(opts.dim.clone(), id);
        }
        for (name, size, unlim) in first_dims {
            let is_agg = opts.mode == ConcatMode::Record
                && (name == &opts.dim || split_parent_leaf(name).1 == opts.dim);
            let id = if *unlim || is_agg {
                schema.add_unlimited_dimension(name)?
            } else {
                schema.add_dimension(name, *size)?
            };
            dim_ids.insert(name.clone(), id);
        }
        for attr in root_attrs {
            let _ = schema.add_attribute(&attr.name, attr.value.clone());
        }
        let mut var_ids = Vec::with_capacity(first_vars.len());
        let mut var_is_agg = Vec::with_capacity(first_vars.len());
        for lv in first_vars {
            let vdims = resolve_var_dim_paths(lv, first_dim_names);
            let mut ids = Vec::new();
            let agg_axis = if opts.mode == ConcatMode::NewDim {
                if is_coord_var(&lv.var) {
                    None
                } else {
                    ids.push(dim_ids[&opts.dim]);
                    Some(0usize)
                }
            } else {
                vdims
                    .iter()
                    .position(|dn| dn == &opts.dim || split_parent_leaf(dn).1 == opts.dim)
            };
            for dn in &vdims {
                ids.push(dim_ids[dn]);
            }
            let vid = schema_add_variable(&mut schema, &lv.rel_path, &lv.var.dtype, &ids)?;
            apply_classic_fill_attr(&mut schema, vid, &lv.var.attributes, &lv.var.dtype)?;
            for attr in &lv.var.attributes {
                if attr.name != "_FillValue" {
                    let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
                }
            }
            var_ids.push(vid);
            var_is_agg.push(agg_axis);
        }
        let mut sw = StreamingNetcdfWriter::create(
            writer,
            schema,
            NcWriteOptions {
                format: nc_format_to_write(target_fmt),
            },
        )?;
        let mut agg_cursor = 0u64;
        let mut recoded = 0u64;
        for (file_idx, path) in inputs.iter().enumerate() {
            let nc_guard =
                resolve_concat_file(file_idx, path, first_nc, cached_rest, opts.open_limits)?;
            let nc = &*nc_guard;
            let step_len = if opts.mode == ConcatMode::NewDim {
                1
            } else {
                agg_lengths.get(file_idx).copied().unwrap_or(0)
            };
            for (vidx, lv) in first_vars.iter().enumerate() {
                let agg_axis = var_is_agg[vidx];
                if file_idx > 0 && agg_axis.is_none() {
                    continue;
                }
                let shape = var_shape_in_file(nc, &lv.rel_path)?;
                if shape.contains(&0) {
                    continue;
                }
                stream_copy_var_slabs(
                    nc,
                    &lv.rel_path,
                    &lv.var.dtype,
                    &shape,
                    opts.max_mem_bytes,
                    |sub_orig, sub_box, bytes| {
                        let mut out_shape = sub_box.to_vec();
                        let mut origin = sub_orig.to_vec();
                        if opts.mode == ConcatMode::NewDim && agg_axis == Some(0) {
                            out_shape.insert(0, 1);
                            origin.insert(0, agg_cursor);
                        } else if let Some(axis) = agg_axis {
                            origin[axis] = origin[axis].saturating_add(agg_cursor);
                        }
                        classic_write_slab_bytes(
                            &mut sw,
                            var_ids[vidx],
                            &lv.var.dtype,
                            &origin,
                            &out_shape,
                            bytes,
                        )
                    },
                )?;
                recoded = recoded.saturating_add(1);
            }
            agg_cursor = agg_cursor.saturating_add(step_len);
        }
        let _ = sw.finish()?;
        Ok((0, recoded))
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal NC4 concatenation execution sharing pre-validated chunk pipeline state"
)]
fn concat_nc4(
    inputs: &[PathBuf],
    output: &Path,
    opts: &ConcatOptions,
    target_fmt: NcFormat,
    first_root: &NcGroup,
    first_dims: &[(String, u64, bool)],
    first_vars: &[LogicalVar],
    first_dim_names: &BTreeSet<String>,
    root_attrs: &[NcAttribute],
    agg_lengths: &[u64],
    agg_total: u64,
    per_var_raw_ok: &BTreeMap<String, bool>,
    per_var_chunk: &BTreeMap<String, Option<Vec<u64>>>,
    per_var_filters: &BTreeMap<String, Vec<FilterDescription>>,
    first_nc: &NcFile,
    cached_rest: &[NcFile],
) -> Result<(u64, u64)> {
    let first_h5 = first_nc.hdf5_file();
    atomic_write_file(output, |writer| {
        let mut sink_builder = Nc4SinkBuilder::new(target_fmt);
        sink_builder.root_attrs = root_attrs.to_vec();
        sink_builder.group_attrs = collect_group_attrs(first_root);

        let mut dim_ids: BTreeMap<String, usize> = BTreeMap::new();
        if opts.mode == ConcatMode::NewDim {
            let id =
                sink_builder.add_dim(&opts.dim, u64::try_from(inputs.len()).unwrap_or(0), true);
            dim_ids.insert(opts.dim.clone(), id);
        }
        for (name, size, unlim) in first_dims {
            let is_agg = opts.mode == ConcatMode::Record
                && (name == &opts.dim || split_parent_leaf(name).1 == opts.dim);
            let final_size = if is_agg { agg_total } else { *size };
            let id = sink_builder.add_dim(name, final_size, *unlim || is_agg);
            dim_ids.insert(name.clone(), id);
        }

        let mut var_agg_axis: Vec<Option<usize>> = Vec::with_capacity(first_vars.len());
        let mut var_raw_flags: Vec<bool> = Vec::with_capacity(first_vars.len());
        for lv in first_vars {
            let vdims = resolve_var_dim_paths(lv, first_dim_names);
            let mut ids = Vec::new();
            let mut shape = lv.var.shape();
            let mut chunk_shape = per_var_chunk.get(&lv.rel_path).cloned().flatten();
            let agg_axis = if opts.mode == ConcatMode::NewDim {
                if is_coord_var(&lv.var) {
                    None
                } else {
                    ids.push(dim_ids[&opts.dim]);
                    shape.insert(0, u64::try_from(inputs.len()).unwrap_or(0));
                    if let Some(cs) = &mut chunk_shape {
                        cs.insert(0, 1);
                    }
                    Some(0)
                }
            } else {
                vdims
                    .iter()
                    .position(|dn| dn == &opts.dim || split_parent_leaf(dn).1 == opts.dim)
            };
            for (ax, dn) in vdims.iter().enumerate() {
                ids.push(dim_ids[dn]);
                if opts.mode == ConcatMode::Record && agg_axis == Some(ax) {
                    shape[ax] = agg_total;
                }
            }
            let elem_sz = lv.var.dtype.size().unwrap_or(1);
            let fill_value = extract_fill_bytes_le(&lv.var.attributes, &lv.var.dtype, elem_sz)
                .or_else(|| default_fill_bytes_le(&lv.var.dtype));
            let base_filters = per_var_filters
                .get(&lv.rel_path)
                .cloned()
                .unwrap_or_default();
            let filters = if opts.mode == ConcatMode::NewDim && agg_axis.is_some() {
                refresh_filters_for_chunk_shape(&base_filters, chunk_shape.as_deref(), elem_sz)?
            } else {
                base_filters
            };
            let raw_ok = per_var_raw_ok.get(&lv.rel_path).copied().unwrap_or(false);
            let datatype = nc_type_to_h5(&lv.var.dtype)?;
            sink_builder.add_var(SinkVar {
                path: lv.rel_path.clone(),
                datatype,
                dims: ids,
                shape,
                chunk_shape,
                filters,
                fill_value,
                fill_time: first_h5
                    .and_then(|h| resolve_h5_dataset(h, &lv.rel_path).ok())
                    .map(|ds| ds.fill_time()),
                attributes: lv.var.attributes.clone(),
            });
            var_agg_axis.push(agg_axis);
            var_raw_flags.push(raw_ok);
        }

        let mut sink = sink_builder.create(writer)?;
        let mut raw_copied = 0u64;
        let mut recoded = 0u64;
        let mut agg_cursor = 0u64;

        for (file_idx, path) in inputs.iter().enumerate() {
            let nc_guard =
                resolve_concat_file(file_idx, path, first_nc, cached_rest, opts.open_limits)?;
            let nc = &*nc_guard;
            let h5 = nc.hdf5_file();
            let step_len = if opts.mode == ConcatMode::NewDim {
                1
            } else {
                agg_lengths.get(file_idx).copied().unwrap_or(0)
            };

            for (vidx, lv) in first_vars.iter().enumerate() {
                let agg_axis = var_agg_axis[vidx];
                if file_idx > 0 && agg_axis.is_none() {
                    continue;
                }
                let raw_ok = var_raw_flags[vidx];
                if raw_ok {
                    if let Some(h5_file) = h5 {
                        let ds = resolve_h5_dataset(h5_file, &lv.rel_path)?;
                        let manifest = ds.chunk_manifest()?;
                        let out_cs = sink.chunk_shape(vidx).unwrap_or(&manifest.chunk_shape);
                        let chunk_dim0 = out_cs.first().copied().unwrap_or(1).max(1);
                        let chunk_off0 = if opts.mode == ConcatMode::NewDim {
                            file_idx as u64
                        } else if agg_axis == Some(0) {
                            agg_cursor / chunk_dim0
                        } else {
                            0
                        };
                        for_each_manifest_chunk_batch(
                            &manifest.chunks,
                            opts.max_mem_bytes,
                            h5_file.max_read_bytes(),
                            |batch| {
                                let raw_chunks = ds.read_raw_chunks_from_manifest(batch)?;
                                for (chunk, raw_chunk) in batch.iter().zip(raw_chunks) {
                                    let mut dst_coords = chunk.chunk_coords.clone();
                                    if opts.mode == ConcatMode::NewDim && agg_axis == Some(0) {
                                        dst_coords.insert(0, chunk_off0);
                                    } else if agg_axis == Some(0) {
                                        dst_coords[0] = chunk_off0.saturating_add(dst_coords[0]);
                                    }
                                    sink.write_raw_chunk(
                                        vidx,
                                        &dst_coords,
                                        raw_chunk.filter_mask,
                                        &raw_chunk.data,
                                    )?;
                                    raw_copied = raw_copied.saturating_add(1);
                                }
                                Ok(())
                            },
                        )?;
                        continue;
                    }
                }

                // Fallback: stream decode slab bounded by max_mem_bytes and re-encode.
                let shape = var_shape_in_file(nc, &lv.rel_path)?;
                if shape.contains(&0) {
                    continue;
                }
                let is_chunked = sink.chunk_shape(vidx).is_some();
                let sink_shape = if is_chunked {
                    Vec::new()
                } else {
                    sink.shape(vidx).to_vec()
                };
                let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
                stream_copy_var_slabs(
                    nc,
                    &lv.rel_path,
                    &lv.var.dtype,
                    &shape,
                    opts.max_mem_bytes,
                    |sub_orig, sub_box, bytes| {
                        let mut slab_shape = sub_box.to_vec();
                        let mut origin = sub_orig.to_vec();
                        if opts.mode == ConcatMode::NewDim && agg_axis == Some(0) {
                            slab_shape.insert(0, 1);
                            origin.insert(0, agg_cursor);
                        } else if let Some(axis) = agg_axis {
                            origin[axis] = origin[axis].saturating_add(agg_cursor);
                        }
                        if is_chunked {
                            sink.write_slab(vidx, &origin, &slab_shape, bytes)?;
                        } else if sink_shape.is_empty()
                            || (origin[1..].iter().all(|&o| o == 0)
                                && slab_shape[1..] == sink_shape[1..])
                        {
                            let elem_off = if sink_shape.is_empty() {
                                0
                            } else {
                                let row_elems = sink_shape[1..]
                                    .iter()
                                    .fold(1u64, |acc, &d| acc.saturating_mul(d));
                                origin[0].saturating_mul(row_elems)
                            };
                            sink.write_contiguous_at(
                                vidx,
                                elem_off.saturating_mul(elem_sz),
                                bytes,
                            )?;
                        } else {
                            let src_origin = vec![0u64; slab_shape.len()];
                            for_each_box_row(
                                &slab_shape,
                                &src_origin,
                                &sink_shape,
                                &origin,
                                &slab_shape,
                                lv.var.dtype.size().unwrap_or(1),
                                |s_off, d_off, row_bytes| {
                                    let s_start = usize::try_from(s_off).map_err(|_| {
                                        OpsError::InvalidOption(
                                            "source row offset exceeds usize".into(),
                                        )
                                    })?;
                                    let s_end =
                                        s_start.checked_add(row_bytes).ok_or_else(|| {
                                            OpsError::InvalidOption(
                                                "source row end overflows usize".into(),
                                            )
                                        })?;
                                    let row = bytes.get(s_start..s_end).ok_or_else(|| {
                                        OpsError::InvalidOption(
                                            "source row slice out of bounds".into(),
                                        )
                                    })?;
                                    sink.write_contiguous_at(vidx, d_off, row)
                                },
                            )?;
                        }
                        Ok(())
                    },
                )?;
                if is_chunked {
                    recoded = recoded.saturating_add(1);
                }
            }
            agg_cursor = agg_cursor.saturating_add(step_len);
        }

        let _ = sink.finish()?;
        Ok((raw_copied, recoded))
    })
}

/// Subset variables, groups, and/or hyperslabs (`ncks`-style) and convert unlimited flags (`--fix_rec_dmn`/`--mk_rec_dmn`/`nccopy -u`).
pub fn subset_netcdf(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    opts: &SubsetOptions,
) -> Result<OperationReport> {
    let in_path = input.as_ref().to_path_buf();
    let out_path = output.as_ref().to_path_buf();
    run_with_threads(opts.jobs, || subset_netcdf_inner(&in_path, &out_path, opts))
}

fn subset_netcdf_inner(
    input: &Path,
    output: &Path,
    opts: &SubsetOptions,
) -> Result<OperationReport> {
    let nc = NcFile::open_with_options(input, opts.open_limits.to_nc_open_options())?;
    let fmt = nc.format();
    let h5 = nc.hdf5_file();
    let root = nc.root_group()?;

    let group_filter: Option<BTreeSet<String>> = opts
        .groups
        .as_ref()
        .map(|list| list.iter().map(|g| normalize_rel_path(g)).collect());
    let all_vars = discover_variables(root, group_filter.as_ref());
    let (all_dims, known_dims) = discover_dims_with_synthetic(root, &all_vars);

    let requested_vars: Option<BTreeSet<String>> = opts
        .variables
        .as_ref()
        .map(|list| list.iter().map(|v| normalize_rel_path(v)).collect());

    let mut selected_vars: Vec<LogicalVar> = Vec::new();
    let mut used_dims: BTreeSet<String> = BTreeSet::new();
    for lv in &all_vars {
        let leaf = split_parent_leaf(&lv.rel_path).1;
        let keep = match &requested_vars {
            None => true,
            Some(set) => set.contains(&lv.rel_path) || set.contains(leaf),
        };
        if keep {
            for d in resolve_var_dim_paths(lv, &known_dims) {
                used_dims.insert(d);
            }
            selected_vars.push(lv.clone());
        }
    }
    if opts.include_coords && requested_vars.is_some() {
        for lv in &all_vars {
            if is_coord_var(&lv.var) && !selected_vars.iter().any(|s| s.rel_path == lv.rel_path) {
                let vdims = resolve_var_dim_paths(lv, &known_dims);
                if vdims.iter().any(|d| used_dims.contains(d)) {
                    for d in vdims {
                        used_dims.insert(d);
                    }
                    selected_vars.push(lv.clone());
                }
            }
        }
    }

    // Reject hyperslab keys that do not match any selected dimension.
    for key in opts.hyperslab.keys() {
        let matched = all_dims
            .iter()
            .any(|(dname, _, _)| dname == key || split_parent_leaf(dname).1 == key);
        if !matched {
            return Err(OpsError::InvalidOption(format!(
                "hyperslab dimension '{key}' does not exist in input"
            )));
        }
    }

    // Resolve hyperslab ranges per dimension.
    let mut dim_slabs: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut out_dims: Vec<(String, u64, bool)> = Vec::new();
    for (dname, dsize, dunlim) in &all_dims {
        if !used_dims.contains(dname) {
            continue;
        }
        let leaf = split_parent_leaf(dname).1;
        let spec = opts
            .hyperslab
            .get(dname)
            .or_else(|| opts.hyperslab.get(leaf))
            .copied();
        let (start, stop, stride) = match spec {
            Some(s) => s.resolve(dname, *dsize)?,
            None => (0, *dsize, 1),
        };
        let out_len = if stop == start {
            0
        } else {
            (stop - start - 1) / stride + 1
        };
        dim_slabs.insert(dname.clone(), (start, stop, stride));
        out_dims.push((dname.clone(), out_len, *dunlim));
    }
    apply_unlimited_flags(
        &mut out_dims,
        opts.fix_all_unlimited,
        &opts.fix_unlimited,
        &opts.make_unlimited,
    );
    let out_dim_map: BTreeMap<String, (u64, bool)> = out_dims
        .iter()
        .map(|(n, s, u)| (n.clone(), (*s, *u)))
        .collect();

    let mut plan = OperationPlan {
        target_format: format_label(fmt).to_string(),
        ..OperationPlan::default()
    };
    let mut var_raw_flags: Vec<bool> = Vec::with_capacity(selected_vars.len());
    for lv in &selected_vars {
        let vdims = resolve_var_dim_paths(lv, &known_dims);
        let out_shape: Vec<u64> = vdims.iter().map(|d| out_dim_map[d].0).collect();
        let out_is_unlim: Vec<bool> = vdims.iter().map(|d| out_dim_map[d].1).collect();
        let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
        let log_b = checked_product_u64(&out_shape)
            .unwrap_or(0)
            .saturating_mul(elem_sz);
        let raw_b = estimate_var_raw_bytes(h5, &lv.rel_path, log_b);
        let can_raw = if let Some(h5_file) = h5 {
            let ds = resolve_h5_dataset(h5_file, &lv.rel_path)?;
            if let Some(cs) = ds.chunk_shape() {
                check_chunk_nonzero(cs, &lv.rel_path)?;
                let clamped = clamp_chunk_shape_to_fixed(
                    cs,
                    &out_shape,
                    &out_is_unlim,
                    !ds.filters().is_empty(),
                );
                clamped.as_deref() == Some(cs)
                    && is_little_endian_datatype(ds.dtype())
                    && vdims.iter().zip(cs).all(|(dn, &c)| {
                        let (start, _, stride) = dim_slabs[dn];
                        stride == 1 && start % c == 0
                    })
            } else {
                false
            }
        } else {
            false
        };
        var_raw_flags.push(can_raw);
        let mode = if can_raw {
            CopyMode::RawPassthrough
        } else if is_classic_format(fmt) {
            CopyMode::ClassicSlabCopy
        } else {
            CopyMode::Recode
        };
        plan.raw_bytes_total = plan.raw_bytes_total.saturating_add(raw_b);
        plan.logical_bytes_total = plan.logical_bytes_total.saturating_add(log_b);
        plan.entries.push(PlanEntry {
            variable: lv.rel_path.clone(),
            mode,
            estimated_raw_bytes: raw_b,
            estimated_logical_bytes: log_b,
            reason: if can_raw {
                "aligned chunks qualify for zero-decompression copy".into()
            } else {
                "boundary, stride, or contiguous layout requires slice decode".into()
            },
        });
    }

    if opts.dry_run {
        return Ok(OperationReport {
            dry_run: true,
            output_path: None,
            plan,
            raw_chunks_copied: 0,
            chunks_recoded: 0,
        });
    }

    let mut root_attrs = root.attributes.clone();
    maybe_append_history_attr(
        &mut root_attrs,
        opts.append_history,
        opts.history_entry.as_deref(),
        || format!("netcdfrust subset {}", path_basename(input)),
    );

    let (raw_copied, recoded) = if is_classic_format(fmt) {
        subset_write_classic(
            &nc,
            output,
            fmt,
            &out_dims,
            &selected_vars,
            &known_dims,
            &dim_slabs,
            &root_attrs,
            opts.max_mem_bytes,
        )?
    } else {
        subset_write_nc4(
            &nc,
            h5,
            output,
            fmt,
            root,
            group_filter.as_ref(),
            &out_dims,
            &selected_vars,
            &known_dims,
            &dim_slabs,
            &root_attrs,
            &var_raw_flags,
            opts.max_mem_bytes,
        )?
    };

    Ok(OperationReport {
        dry_run: false,
        output_path: Some(output.to_path_buf()),
        plan,
        raw_chunks_copied: raw_copied,
        chunks_recoded: recoded,
    })
}

fn stream_strided_slab_bytes_le<F>(
    nc: &NcFile,
    path: &str,
    dtype: &NcType,
    vdims: &[String],
    dim_slabs: &BTreeMap<String, (u64, u64, u64)>,
    max_mem_bytes: Option<u128>,
    mut write_fn: F,
) -> Result<()>
where
    F: FnMut(&[u64], &[u64], &[u8]) -> Result<()>,
{
    let mut selections = Vec::with_capacity(vdims.len());
    let mut out_shape = Vec::with_capacity(vdims.len());
    for dn in vdims {
        let (start, stop, stride) = dim_slabs[dn];
        let len = if stop == start {
            0
        } else {
            (stop - start - 1) / stride + 1
        };
        out_shape.push(len);
        selections.push(netcdf_core::NcSliceInfoElem::Slice {
            start,
            end: stop,
            step: stride,
        });
    }
    if out_shape.contains(&0) {
        return Ok(());
    }
    if out_shape.is_empty() {
        let sel = netcdf_core::NcSliceInfo { selections };
        let bytes = read_var_slab_bytes_le(nc, path, dtype, &sel)?;
        return write_fn(&[], &[], &bytes);
    }
    let elem_sz = dtype.size().unwrap_or(1);
    let step_out0 = batch_len_axis0(&out_shape, elem_sz, max_mem_bytes);
    let (start0, stop0, stride0) = dim_slabs[&vdims[0]];
    let mut out_off0 = 0u64;
    while out_off0 < out_shape[0] {
        let take = step_out0.min(out_shape[0].saturating_sub(out_off0));
        let src_start0 = start0.saturating_add(out_off0.saturating_mul(stride0));
        let src_stop0 = src_start0
            .saturating_add(take.saturating_sub(1).saturating_mul(stride0))
            .saturating_add(1)
            .min(stop0);
        let mut sub_sel = selections.clone();
        sub_sel[0] = netcdf_core::NcSliceInfoElem::Slice {
            start: src_start0,
            end: src_stop0,
            step: stride0,
        };
        let bytes = read_var_slab_bytes_le(
            nc,
            path,
            dtype,
            &netcdf_core::NcSliceInfo {
                selections: sub_sel,
            },
        )?;
        let mut origin = vec![0u64; out_shape.len()];
        origin[0] = out_off0;
        let mut box_shape = out_shape.clone();
        box_shape[0] = take;
        write_fn(&origin, &box_shape, &bytes)?;
        out_off0 = out_off0.saturating_add(take);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal classic subset writer sharing resolved dimension slabs"
)]
fn subset_write_classic(
    nc: &NcFile,
    output: &Path,
    fmt: NcFormat,
    out_dims: &[(String, u64, bool)],
    selected_vars: &[LogicalVar],
    known_dims: &BTreeSet<String>,
    dim_slabs: &BTreeMap<String, (u64, u64, u64)>,
    root_attrs: &[NcAttribute],
    max_mem_bytes: Option<u128>,
) -> Result<(u64, u64)> {
    atomic_write_file(output, |writer| {
        let mut schema = StreamingNcSchema::new();
        let mut dim_ids = BTreeMap::new();
        for (name, size, unlim) in out_dims {
            let id = if *unlim {
                schema.add_unlimited_dimension(name)?
            } else {
                schema.add_dimension(name, *size)?
            };
            dim_ids.insert(name.clone(), id);
        }
        for attr in root_attrs {
            let _ = schema.add_attribute(&attr.name, attr.value.clone());
        }
        let mut var_ids = Vec::with_capacity(selected_vars.len());
        for lv in selected_vars {
            let vdims = resolve_var_dim_paths(lv, known_dims);
            let ids: Vec<_> = vdims.iter().map(|d| dim_ids[d]).collect();
            let vid = schema_add_variable(&mut schema, &lv.rel_path, &lv.var.dtype, &ids)?;
            apply_classic_fill_attr(&mut schema, vid, &lv.var.attributes, &lv.var.dtype)?;
            for attr in &lv.var.attributes {
                if attr.name != "_FillValue" {
                    let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
                }
            }
            var_ids.push(vid);
        }
        let mut sw = StreamingNetcdfWriter::create(
            writer,
            schema,
            NcWriteOptions {
                format: nc_format_to_write(fmt),
            },
        )?;
        let mut recoded = 0u64;
        for (vidx, lv) in selected_vars.iter().enumerate() {
            let vdims = resolve_var_dim_paths(lv, known_dims);
            stream_strided_slab_bytes_le(
                nc,
                &lv.rel_path,
                &lv.var.dtype,
                &vdims,
                dim_slabs,
                max_mem_bytes,
                |origin, box_shape, bytes| {
                    classic_write_slab_bytes(
                        &mut sw,
                        var_ids[vidx],
                        &lv.var.dtype,
                        origin,
                        box_shape,
                        bytes,
                    )
                },
            )?;
            recoded = recoded.saturating_add(1);
        }
        let _ = sw.finish()?;
        Ok((0, recoded))
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal NC4 subset writer sharing resolved dimension slabs and raw-copy eligibility"
)]
fn subset_write_nc4(
    nc: &NcFile,
    h5: Option<&Hdf5File>,
    output: &Path,
    fmt: NcFormat,
    root: &NcGroup,
    group_filter: Option<&BTreeSet<String>>,
    out_dims: &[(String, u64, bool)],
    selected_vars: &[LogicalVar],
    known_dims: &BTreeSet<String>,
    dim_slabs: &BTreeMap<String, (u64, u64, u64)>,
    root_attrs: &[NcAttribute],
    var_raw_flags: &[bool],
    max_mem_bytes: Option<u128>,
) -> Result<(u64, u64)> {
    let out_dim_map: BTreeMap<&str, (u64, bool)> = out_dims
        .iter()
        .map(|(n, s, u)| (n.as_str(), (*s, *u)))
        .collect();
    atomic_write_file(output, |writer| {
        let mut sink_builder = Nc4SinkBuilder::new(fmt);
        sink_builder.root_attrs = root_attrs.to_vec();
        let group_attrs = collect_group_attrs(root);
        sink_builder.group_attrs = match group_filter.filter(|f| !f.is_empty()) {
            Some(filter) => {
                let mut kept_groups = BTreeSet::new();
                for gp in filter {
                    insert_group_and_ancestors(&mut kept_groups, gp);
                }
                for lv in selected_vars {
                    insert_group_and_ancestors(&mut kept_groups, &lv.group_path);
                }
                group_attrs
                    .into_iter()
                    .filter(|(gp, _)| kept_groups.contains(gp))
                    .collect()
            }
            None => group_attrs,
        };

        let mut dim_ids = BTreeMap::new();
        for (name, size, unlim) in out_dims {
            dim_ids.insert(name.clone(), sink_builder.add_dim(name, *size, *unlim));
        }

        for lv in selected_vars {
            let vdims = resolve_var_dim_paths(lv, known_dims);
            let ids: Vec<usize> = vdims.iter().map(|d| dim_ids[d]).collect();
            let shape: Vec<u64> = vdims.iter().map(|d| out_dim_map[d.as_str()].0).collect();
            let is_unlim: Vec<bool> = vdims.iter().map(|d| out_dim_map[d.as_str()].1).collect();
            let ds_opt = h5.and_then(|f| resolve_h5_dataset(f, &lv.rel_path).ok());
            let elem_sz = lv.var.dtype.size().unwrap_or(1);
            let src_filters = ds_opt
                .as_ref()
                .map(|ds| ds.filters().to_vec())
                .unwrap_or_default();
            let (chunk_shape, filters) = match ds_opt.as_ref().and_then(|ds| ds.chunk_shape()) {
                Some(cs) => {
                    let clamped =
                        clamp_chunk_shape_to_fixed(cs, &shape, &is_unlim, !src_filters.is_empty());
                    let refreshed = if clamped.as_deref() != Some(cs) {
                        refresh_filters_for_chunk_shape(&src_filters, clamped.as_deref(), elem_sz)?
                    } else {
                        src_filters
                    };
                    (clamped, refreshed)
                }
                None => (None, src_filters),
            };
            let fill_value = extract_fill_bytes_le(&lv.var.attributes, &lv.var.dtype, elem_sz)
                .or_else(|| default_fill_bytes_le(&lv.var.dtype));
            sink_builder.add_var(SinkVar {
                path: lv.rel_path.clone(),
                datatype: nc_type_to_h5(&lv.var.dtype)?,
                dims: ids,
                shape,
                chunk_shape,
                filters,
                fill_value,
                fill_time: ds_opt.as_ref().map(|ds| ds.fill_time()),
                attributes: lv.var.attributes.clone(),
            });
        }

        let mut sink = sink_builder.create(writer)?;
        let mut raw_copied = 0u64;
        let mut recoded = 0u64;

        for (vidx, lv) in selected_vars.iter().enumerate() {
            let vdims = resolve_var_dim_paths(lv, known_dims);
            if var_raw_flags.get(vidx).copied().unwrap_or(false) {
                if let Some(h5_file) = h5 {
                    let ds = resolve_h5_dataset(h5_file, &lv.rel_path)?;
                    if let Some(chunk_shape) = ds.chunk_shape() {
                        let grid_extents: Vec<u64> = vdims
                            .iter()
                            .zip(chunk_shape)
                            .map(|(dn, &c)| {
                                let (start, stop, _) = dim_slabs[dn];
                                let len = stop.saturating_sub(start);
                                len.div_ceil(c)
                            })
                            .collect();
                        if !grid_extents.contains(&0) {
                            let budget =
                                raw_chunk_batch_budget(max_mem_bytes, h5_file.max_read_bytes());
                            let manifest = ds.chunk_manifest()?;
                            let manifest_by_coords: HashMap<&[u64], &hdf5_reader::ManifestChunk> =
                                manifest
                                    .chunks
                                    .iter()
                                    .map(|c| (c.chunk_coords.as_slice(), c))
                                    .collect();
                            let mut pending_chunks: Vec<hdf5_reader::ManifestChunk> = Vec::new();
                            let mut pending_dst_coords: Vec<Vec<u64>> = Vec::new();
                            let mut pending_bytes = 0usize;
                            let flush_pending = |pending_chunks: &mut Vec<
                                hdf5_reader::ManifestChunk,
                            >,
                                                 pending_dst_coords: &mut Vec<Vec<u64>>,
                                                 pending_bytes: &mut usize,
                                                 sink: &mut crate::nc4_sink::Nc4Sink<'_>,
                                                 raw_copied: &mut u64|
                             -> Result<()> {
                                if pending_chunks.is_empty() {
                                    return Ok(());
                                }
                                let raw_chunks =
                                    ds.read_raw_chunks_from_manifest(pending_chunks)?;
                                for (dst, raw_chunk) in pending_dst_coords.iter().zip(raw_chunks) {
                                    sink.write_raw_chunk(
                                        vidx,
                                        dst,
                                        raw_chunk.filter_mask,
                                        &raw_chunk.data,
                                    )?;
                                    *raw_copied = raw_copied.saturating_add(1);
                                }
                                pending_chunks.clear();
                                pending_dst_coords.clear();
                                *pending_bytes = 0;
                                Ok(())
                            };
                            let mut dst_coords = vec![0u64; grid_extents.len()];
                            loop {
                                let src_coords: Vec<u64> = dst_coords
                                    .iter()
                                    .zip(vdims.iter().zip(chunk_shape))
                                    .map(|(&dc, (dn, &c))| dc.saturating_add(dim_slabs[dn].0 / c))
                                    .collect();
                                let fully_covered = dst_coords
                                    .iter()
                                    .zip(vdims.iter().zip(chunk_shape))
                                    .all(|(&dc, (dn, &c))| {
                                        let (_, stop, _) = dim_slabs[dn];
                                        let start = dim_slabs[dn].0;
                                        let chunk_end = start
                                            .saturating_add(dc.saturating_add(1).saturating_mul(c));
                                        chunk_end <= stop
                                    });
                                if fully_covered {
                                    if let Some(&mc) = manifest_by_coords.get(src_coords.as_slice())
                                    {
                                        let chunk_len =
                                            usize::try_from(mc.length).unwrap_or(usize::MAX);
                                        if !pending_chunks.is_empty()
                                            && pending_bytes.saturating_add(chunk_len) > budget
                                        {
                                            flush_pending(
                                                &mut pending_chunks,
                                                &mut pending_dst_coords,
                                                &mut pending_bytes,
                                                &mut sink,
                                                &mut raw_copied,
                                            )?;
                                        }
                                        pending_chunks.push(mc.clone());
                                        pending_dst_coords.push(dst_coords.clone());
                                        pending_bytes = pending_bytes.saturating_add(chunk_len);
                                        if pending_bytes >= budget {
                                            flush_pending(
                                                &mut pending_chunks,
                                                &mut pending_dst_coords,
                                                &mut pending_bytes,
                                                &mut sink,
                                                &mut raw_copied,
                                            )?;
                                        }
                                    }
                                } else {
                                    flush_pending(
                                        &mut pending_chunks,
                                        &mut pending_dst_coords,
                                        &mut pending_bytes,
                                        &mut sink,
                                        &mut raw_copied,
                                    )?;
                                    // Decode only this boundary chunk slice.
                                    let origin_out: Vec<u64> = dst_coords
                                        .iter()
                                        .zip(chunk_shape)
                                        .map(|(&dc, &c)| dc.saturating_mul(c))
                                        .collect();
                                    let box_shape: Vec<u64> = origin_out
                                        .iter()
                                        .zip(chunk_shape.iter().zip(sink.shape(vidx)))
                                        .map(|(&o, (&c, &tot))| c.min(tot.saturating_sub(o)))
                                        .collect();
                                    let src_origin: Vec<u64> = origin_out
                                        .iter()
                                        .zip(&vdims)
                                        .map(|(&o, dn)| dim_slabs[dn].0.saturating_add(o))
                                        .collect();
                                    let sel = slice_for_box(&src_origin, &box_shape)?;
                                    let bytes = read_var_slab_bytes_le(
                                        nc,
                                        &lv.rel_path,
                                        &lv.var.dtype,
                                        &sel,
                                    )?;
                                    sink.write_slab(vidx, &origin_out, &box_shape, &bytes)?;
                                    recoded = recoded.saturating_add(1);
                                }
                                if !increment_coords(&mut dst_coords, &grid_extents) {
                                    break;
                                }
                            }
                            flush_pending(
                                &mut pending_chunks,
                                &mut pending_dst_coords,
                                &mut pending_bytes,
                                &mut sink,
                                &mut raw_copied,
                            )?;
                        }
                        continue;
                    }
                }
            }

            let is_chunked = sink.chunk_shape(vidx).is_some();
            let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
            let row_elems = sink.shape(vidx).get(1..).map_or(1u64, |rest| {
                rest.iter().fold(1u64, |acc, &d| acc.saturating_mul(d))
            });
            stream_strided_slab_bytes_le(
                nc,
                &lv.rel_path,
                &lv.var.dtype,
                &vdims,
                dim_slabs,
                max_mem_bytes,
                |origin, box_shape, bytes| {
                    if is_chunked {
                        sink.write_slab(vidx, origin, box_shape, bytes)
                    } else {
                        let elem_off = origin
                            .first()
                            .copied()
                            .unwrap_or(0)
                            .saturating_mul(row_elems);
                        sink.write_contiguous_at(vidx, elem_off.saturating_mul(elem_sz), bytes)
                    }
                },
            )?;
            recoded = recoded.saturating_add(1);
        }

        let _ = sink.finish()?;
        Ok((raw_copied, recoded))
    })
}

/// Convert NetCDF file format (`nccopy -k`) and/or unlimited dimensions (`nccopy -u`) with optional `-c/-d/-s` overrides.
pub fn convert_netcdf_kind(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    opts: &ConvertOptions,
) -> Result<OperationReport> {
    let in_path = input.as_ref().to_path_buf();
    let out_path = output.as_ref().to_path_buf();
    run_with_threads(opts.jobs, || {
        convert_netcdf_inner(&in_path, &out_path, opts)
    })
}

fn convert_netcdf_inner(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<OperationReport> {
    let nc = NcFile::open_with_options(input, opts.open_limits.to_nc_open_options())?;
    let h5 = nc.hdf5_file();
    let root = nc.root_group()?;
    let vars = discover_variables(root, None);
    let (mut dims, known_dims) = discover_dims_with_synthetic(root, &vars);
    apply_unlimited_flags(
        &mut dims,
        opts.fix_all_unlimited,
        &opts.fix_unlimited,
        &opts.make_unlimited,
    );
    let schema_vars: Vec<SchemaVar<'_>> = vars
        .iter()
        .map(|lv| SchemaVar {
            dtype: &lv.var.dtype,
            attributes: &lv.var.attributes,
        })
        .collect();
    validate_schema_for_format(root, &schema_vars, &dims, opts.kind)?;

    let var_dim_paths: Vec<Vec<String>> = vars
        .iter()
        .map(|lv| resolve_var_dim_paths(lv, &known_dims))
        .collect();
    let probe_root_attrs = if opts.kind == NcWriteFormat::AutoClassic && opts.append_history {
        let mut attrs = root.attributes.clone();
        maybe_append_history_attr(&mut attrs, true, opts.history_entry.as_deref(), || {
            format!(
                "netcdfrust convert -k {} {}",
                format_label(NcFormat::Offset64),
                path_basename(input)
            )
        });
        Some(attrs)
    } else {
        None
    };
    let classic_vars: Vec<ClassicFormatVar<'_>> = vars
        .iter()
        .zip(&var_dim_paths)
        .map(|(lv, vdims)| ClassicFormatVar {
            path: &lv.rel_path,
            dtype: &lv.var.dtype,
            dim_names: vdims,
            attributes: &lv.var.attributes,
        })
        .collect();
    let effective_fmt = resolve_target_nc_format(
        opts.kind,
        &dims,
        probe_root_attrs.as_deref().unwrap_or(&root.attributes),
        &classic_vars,
    )?;

    let mut plan = OperationPlan {
        target_format: format_label(effective_fmt).to_string(),
        ..OperationPlan::default()
    };
    let mut target_chunks: Vec<Option<Vec<u64>>> = Vec::with_capacity(vars.len());
    let mut target_filters: Vec<Vec<FilterDescription>> = Vec::with_capacity(vars.len());
    let mut raw_flags: Vec<bool> = Vec::with_capacity(vars.len());

    let dim_unlim_map: HashMap<&str, bool> = dims
        .iter()
        .map(|(name, _, is_unlim)| (name.as_str(), *is_unlim))
        .collect();
    for (vidx, lv) in vars.iter().enumerate() {
        let leaf = split_parent_leaf(&lv.rel_path).1;
        let specific_ov = opts
            .var_overrides
            .get(&lv.rel_path)
            .or_else(|| opts.var_overrides.get(leaf));
        let ov = specific_ov.or(opts.default_override.as_ref());
        let elem_sz = lv.var.dtype.size().unwrap_or(1);
        let log_b = checked_product_u64(&lv.var.shape())
            .unwrap_or(0)
            .saturating_mul(elem_sz as u64);
        let raw_b = estimate_var_raw_bytes(h5, &lv.rel_path, log_b);

        let (src_cs, src_filters) = if let Some(h5_file) = h5 {
            let ds = resolve_h5_dataset(h5_file, &lv.rel_path)?;
            (ds.chunk_shape().map(|c| c.to_vec()), ds.filters().to_vec())
        } else {
            (None, Vec::new())
        };

        let var_shape = lv.var.shape();
        let is_scalar = var_shape.is_empty();
        if let Some(ov_cs) = ov.and_then(|o| o.chunk_shape.as_ref()) {
            check_chunk_nonzero(ov_cs, &lv.rel_path)?;
        }
        let override_cs = match (specific_ov, ov.and_then(|o| o.chunk_shape.as_ref())) {
            (Some(_), Some(_)) if is_scalar => {
                return Err(OpsError::InvalidOption(format!(
                    "scalar (0-D) variable '{}' cannot specify chunk_shape",
                    lv.rel_path
                )));
            }
            (Some(_), Some(cs)) if cs.len() != lv.var.ndim() => {
                return Err(OpsError::InvalidOption(format!(
                    "chunk override rank {} for '{}' does not match variable rank {}",
                    cs.len(),
                    lv.rel_path,
                    lv.var.ndim()
                )));
            }
            (_, Some(cs)) if !is_scalar && cs.len() == lv.var.ndim() => Some(cs.clone()),
            _ => None,
        };
        let candidate_fl = match ov {
            Some(o) => apply_filter_override(&src_filters, o, elem_sz)?,
            None => src_filters.clone(),
        };
        if is_scalar && specific_ov.is_some() && !candidate_fl.is_empty() {
            return Err(OpsError::InvalidOption(format!(
                "scalar (0-D) variable '{}' cannot use compression filters",
                lv.rel_path
            )));
        }
        let mut out_cs = if is_scalar {
            None
        } else {
            override_cs.or_else(|| src_cs.clone())
        };
        let mut out_fl = if is_scalar { Vec::new() } else { candidate_fl };
        if is_nc4_write_format(opts.kind) && !is_scalar && out_cs.is_none() && !out_fl.is_empty() {
            let is_unlim: Vec<bool> = var_dim_paths[vidx]
                .iter()
                .map(|dp| dim_unlim_map.get(dp.as_str()).copied().unwrap_or(false))
                .collect();
            out_cs = Some(choose_default_nc4_chunk_shape(
                &var_shape, &is_unlim, elem_sz,
            )?);
        }
        if !is_scalar && out_cs != src_cs {
            out_fl = refresh_filters_for_chunk_shape(&out_fl, out_cs.as_deref(), elem_sz)?;
        }
        let le_ok = h5
            .and_then(|f| resolve_h5_dataset(f, &lv.rel_path).ok())
            .is_some_and(|ds| is_little_endian_datatype(ds.dtype()));
        let can_raw = is_nc4_write_format(opts.kind)
            && le_ok
            && src_cs.is_some()
            && out_cs == src_cs
            && filters_match(&src_filters, &out_fl);

        target_chunks.push(out_cs);
        target_filters.push(out_fl);
        raw_flags.push(can_raw);
        let mode = if can_raw {
            CopyMode::RawPassthrough
        } else if is_nc4_write_format(opts.kind) {
            CopyMode::Recode
        } else {
            CopyMode::ClassicSlabCopy
        };
        plan.raw_bytes_total = plan.raw_bytes_total.saturating_add(raw_b);
        plan.logical_bytes_total = plan.logical_bytes_total.saturating_add(log_b);
        plan.entries.push(PlanEntry {
            variable: lv.rel_path.clone(),
            mode,
            estimated_raw_bytes: raw_b,
            estimated_logical_bytes: log_b,
            reason: if can_raw {
                "chunking and filters preserved via raw chunk copy".into()
            } else {
                "format or filter/chunk override requires recoding".into()
            },
        });
    }

    if opts.dry_run {
        return Ok(OperationReport {
            dry_run: true,
            output_path: None,
            plan,
            raw_chunks_copied: 0,
            chunks_recoded: 0,
        });
    }

    let mut root_attrs = root.attributes.clone();
    maybe_append_history_attr(
        &mut root_attrs,
        opts.append_history,
        opts.history_entry.as_deref(),
        || {
            format!(
                "netcdfrust convert -k {} {}",
                format_label(effective_fmt),
                path_basename(input)
            )
        },
    );

    let (raw_copied, recoded) = if is_nc4_write_format(opts.kind) {
        atomic_write_file(output, |writer| {
            let mut sink_builder = Nc4SinkBuilder::new(effective_fmt);
            sink_builder.root_attrs = root_attrs.clone();
            sink_builder.group_attrs = collect_group_attrs(root);

            let mut dim_ids = BTreeMap::new();
            for (name, size, unlim) in &dims {
                dim_ids.insert(name.clone(), sink_builder.add_dim(name, *size, *unlim));
            }
            for (vidx, lv) in vars.iter().enumerate() {
                let vdims = resolve_var_dim_paths(lv, &known_dims);
                let ids: Vec<usize> = vdims
                    .iter()
                    .map(|d| {
                        dim_ids.get(d).copied().ok_or_else(|| {
                            OpsError::SchemaMismatch(format!(
                                "dimension '{d}' referenced by '{}' missing from output schema",
                                lv.rel_path
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let elem_sz = lv.var.dtype.size().unwrap_or(1);
                let fill_value = extract_fill_bytes_le(&lv.var.attributes, &lv.var.dtype, elem_sz)
                    .or_else(|| default_fill_bytes_le(&lv.var.dtype));
                sink_builder.add_var(SinkVar {
                    path: lv.rel_path.clone(),
                    datatype: nc_type_to_h5(&lv.var.dtype)?,
                    dims: ids,
                    shape: lv.var.shape(),
                    chunk_shape: target_chunks[vidx].clone(),
                    filters: target_filters[vidx].clone(),
                    fill_value,
                    fill_time: h5
                        .and_then(|f| resolve_h5_dataset(f, &lv.rel_path).ok())
                        .map(|ds| ds.fill_time()),
                    attributes: lv.var.attributes.clone(),
                });
            }
            let mut sink = sink_builder.create(writer)?;
            let mut rc = 0u64;
            let mut rec = 0u64;
            for (vidx, lv) in vars.iter().enumerate() {
                if raw_flags[vidx] {
                    if let Some(h5_file) = h5 {
                        let ds = resolve_h5_dataset(h5_file, &lv.rel_path)?;
                        let manifest = ds.chunk_manifest()?;
                        for_each_manifest_chunk_batch(
                            &manifest.chunks,
                            opts.max_mem_bytes,
                            h5_file.max_read_bytes(),
                            |batch| {
                                let raw_chunks = ds.read_raw_chunks_from_manifest(batch)?;
                                for (chunk, raw_chunk) in batch.iter().zip(raw_chunks) {
                                    sink.write_raw_chunk(
                                        vidx,
                                        &chunk.chunk_coords,
                                        raw_chunk.filter_mask,
                                        &raw_chunk.data,
                                    )?;
                                    rc = rc.saturating_add(1);
                                }
                                Ok(())
                            },
                        )?;
                        continue;
                    }
                }
                let shape = lv.var.shape();
                let is_chunked = sink.chunk_shape(vidx).is_some();
                let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
                let row_elems = shape.get(1..).map_or(1u64, |rest| {
                    rest.iter().fold(1u64, |acc, &d| acc.saturating_mul(d))
                });
                stream_copy_var_slabs(
                    &nc,
                    &lv.rel_path,
                    &lv.var.dtype,
                    &shape,
                    opts.max_mem_bytes,
                    |origin, box_shape, bytes| {
                        if is_chunked {
                            sink.write_slab(vidx, origin, box_shape, bytes)
                        } else {
                            let elem_off = origin
                                .first()
                                .copied()
                                .unwrap_or(0)
                                .saturating_mul(row_elems);
                            sink.write_contiguous_at(vidx, elem_off.saturating_mul(elem_sz), bytes)
                        }
                    },
                )?;
                if !shape.contains(&0) && is_chunked {
                    rec = rec.saturating_add(1);
                }
            }
            let _ = sink.finish()?;
            Ok((rc, rec))
        })?
    } else {
        atomic_write_file(output, |writer| {
            let mut schema = StreamingNcSchema::new();
            let mut dim_ids = BTreeMap::new();
            for (name, size, unlim) in &dims {
                let id = if *unlim {
                    schema.add_unlimited_dimension(name)?
                } else {
                    schema.add_dimension(name, *size)?
                };
                dim_ids.insert(name.clone(), id);
            }
            for attr in &root_attrs {
                let _ = schema.add_attribute(&attr.name, attr.value.clone());
            }
            let mut var_ids = Vec::with_capacity(vars.len());
            for lv in &vars {
                let vdims = resolve_var_dim_paths(lv, &known_dims);
                let ids: Vec<_> = vdims.iter().map(|d| dim_ids[d]).collect();
                let vid = schema_add_variable(&mut schema, &lv.rel_path, &lv.var.dtype, &ids)?;
                apply_classic_fill_attr(&mut schema, vid, &lv.var.attributes, &lv.var.dtype)?;
                for attr in &lv.var.attributes {
                    if attr.name != "_FillValue" {
                        let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
                    }
                }
                var_ids.push(vid);
            }
            let mut sw = StreamingNetcdfWriter::create(
                writer,
                schema,
                NcWriteOptions {
                    format: nc_format_to_write(effective_fmt),
                },
            )?;
            let mut rec = 0u64;
            for (vidx, lv) in vars.iter().enumerate() {
                let shape = lv.var.shape();
                stream_copy_var_slabs(
                    &nc,
                    &lv.rel_path,
                    &lv.var.dtype,
                    &shape,
                    opts.max_mem_bytes,
                    |origin, box_shape, bytes| {
                        classic_write_slab_bytes(
                            &mut sw,
                            var_ids[vidx],
                            &lv.var.dtype,
                            origin,
                            box_shape,
                            bytes,
                        )
                    },
                )?;
                rec = rec.saturating_add(1);
            }
            let _ = sw.finish()?;
            Ok((0, rec))
        })?
    };

    Ok(OperationReport {
        dry_run: false,
        output_path: Some(output.to_path_buf()),
        plan,
        raw_chunks_copied: raw_copied,
        chunks_recoded: recoded,
    })
}
