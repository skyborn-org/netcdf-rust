//! Pure-Rust streaming multi-file ensemble arithmetic operators (`ncra` / `ncbo` parity).
//!
//! - [`ensemble_mean`]: Single-pass online Welford ensemble mean across arbitrary file counts
//!   with strictly `O(1)` peak working memory bounded by `netcdf-planner` wavefronts and
//!   `StorageMedium` policies.
//! - [`ensemble_diff`]: Streaming element-wise binary difference/anomaly (`ncbo` parity)
//!   between two files with exact CF `_FillValue`/`missing_value` masking and
//!   `scale_factor`/`add_offset` unpacking parity.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hdf5_core::FilterDescription;
use netcdf_core::json::JsonWriter;
use netcdf_core::{NcAttrValue, NcAttribute, NcFormat, NcSliceInfo, NcType};
use netcdf_planner::{
    run_with_threads, AutoStreamMode, MultiFilePlan, MultiFileRequest, OfflineStoragePolicy,
    PlannedSession, ResourceBudget, StorageMedium, WavefrontPlan,
};
use netcdf_reader::{NcFile, NcOpenOptions};
use netcdf_writer::{
    DimensionId, NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter,
    VariableId,
};

use crate::common::{
    apply_classic_fill_attr, atomic_write_file, build_canonical_filters, checked_product_u64,
    classic_write_slab_bytes, default_fill_bytes_le, extract_fill_bytes_le, for_each_box_row,
    format_label, is_coord_var, is_nc4_write_format, maybe_append_history_attr, nc_format_to_write,
    nc_type_to_h5, path_basename, resolve_h5_dataset, resolve_target_nc_format,
    schema_add_variable, slice_for_box, ClassicFormatVar,
};
use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
use crate::ops::{
    collect_group_attrs, discover_dims_with_synthetic, discover_variables,
    insert_group_and_ancestors, resolve_var_dim_paths, stream_copy_var_slabs,
    validate_schema_for_format, LogicalVar, SchemaVar,
};
use crate::telemetry::{log_message, LogLevel};
use crate::{OpenLimits, OpsError, Result};

/// Element-wise binary operator for [`ensemble_diff`] (`ncbo` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnsembleBinaryOp {
    /// `left - right` (anomaly / difference).
    #[default]
    Subtract,
    /// `left + right`.
    Add,
    /// `left * right`.
    Multiply,
    /// `left / right`.
    Divide,
}

impl EnsembleBinaryOp {
    /// Parse an operator name (`"sub"`, `"add"`, `"mul"`, `"div"` and aliases).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sub" | "subtract" | "diff" | "anomaly" | "-" => Ok(Self::Subtract),
            "add" | "plus" | "+" => Ok(Self::Add),
            "mul" | "multiply" | "prod" | "*" => Ok(Self::Multiply),
            "div" | "divide" | "/" => Ok(Self::Divide),
            other => Err(OpsError::InvalidOption(format!(
                "unsupported ensemble binary op '{other}'; expected 'sub', 'add', 'mul', or 'div'"
            ))),
        }
    }

    /// Return the canonical lowercase operator name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Subtract => "sub",
            Self::Add => "add",
            Self::Multiply => "mul",
            Self::Divide => "div",
        }
    }

    #[inline]
    fn apply(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Subtract => left - right,
            Self::Add => left + right,
            Self::Multiply => left * right,
            Self::Divide => left / right,
        }
    }
}

/// Configuration options for [`ensemble_mean`] and [`ensemble_diff`].
#[derive(Debug, Clone)]
pub struct EnsembleOptions {
    /// Optional subset of variable paths/names to reduce (defaults to all numeric data variables).
    pub variables: Option<Vec<String>>,
    /// Preserve supporting 1-D coordinate variables verbatim from the first input.
    pub include_coords: bool,
    /// Optional explicit working-memory ceiling in bytes enforced via `netcdf-planner`.
    pub max_mem_bytes: Option<u128>,
    /// Streaming auto-selection policy (`auto`, `always`, `never`).
    pub auto_stream: AutoStreamMode,
    /// Storage-medium policy for `TapeOrOffline` sources.
    pub offline_storage_policy: OfflineStoragePolicy,
    /// Optional explicit storage-medium classification override.
    pub storage_medium: Option<StorageMedium>,
    /// Optional target output container format (defaults to the first input's format).
    pub format: Option<NcWriteFormat>,
    /// Optional deflate level (`0..=9`) for NetCDF-4 outputs.
    pub deflate_level: Option<u8>,
    /// Optional shuffle filter toggle for NetCDF-4 outputs.
    pub shuffle: Option<bool>,
    /// Optional Fletcher-32 checksum filter toggle for NetCDF-4 outputs.
    pub fletcher32: Option<bool>,
    /// Append a CF `history` attribute entry on the output file.
    pub append_history: bool,
    /// Custom `history` entry text (used when `append_history` is `true`).
    pub history_entry: Option<String>,
    /// Optional Rayon thread budget.
    pub jobs: Option<usize>,
    /// Plan without writing output files.
    pub dry_run: bool,
    /// Optional cap on simultaneously cached open input handles.
    pub max_open_files: Option<usize>,
    /// Total chunk-cache budget across open inputs (amortized by `MultiFilePlan`).
    pub chunk_cache_bytes: usize,
    /// Per-file chunk-cache hash slot hint.
    pub chunk_cache_slots: usize,
    /// Security and resource limits forwarded to `netcdf-reader`.
    pub open_limits: OpenLimits,
}

impl Default for EnsembleOptions {
    fn default() -> Self {
        let reader_defaults = NcOpenOptions::default();
        Self {
            variables: None,
            include_coords: true,
            max_mem_bytes: None,
            auto_stream: AutoStreamMode::Auto,
            offline_storage_policy: OfflineStoragePolicy::Sequential,
            storage_medium: None,
            format: None,
            deflate_level: None,
            shuffle: None,
            fletcher32: None,
            append_history: false,
            history_entry: None,
            jobs: None,
            dry_run: false,
            max_open_files: None,
            chunk_cache_bytes: reader_defaults.chunk_cache_bytes,
            chunk_cache_slots: reader_defaults.chunk_cache_slots,
            open_limits: OpenLimits::default(),
        }
    }
}

/// Per-variable streaming execution plan emitted by [`ensemble_mean`] and [`ensemble_diff`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsembleVarPlan {
    pub variable: String,
    pub shape: Vec<u64>,
    pub window_shape: Vec<u64>,
    pub should_stream: bool,
    pub slab_count: u64,
    pub estimated_working_set_bytes: u128,
}

/// Structured execution / dry-run report for [`ensemble_mean`] and [`ensemble_diff`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsembleReport {
    pub dry_run: bool,
    pub operation: String,
    pub input_count: usize,
    pub output_path: Option<PathBuf>,
    pub target_format: String,
    pub storage_medium: String,
    pub max_open_files: usize,
    pub peak_working_set_bytes: u128,
    pub variables: Vec<EnsembleVarPlan>,
    pub warnings: Vec<String>,
}

impl EnsembleReport {
    /// Serialize this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(256);
        jw.ch('{');
        let mut first = true;
        jw.kv_bool(&mut first, "dry_run", self.dry_run);
        jw.kv_str(&mut first, "operation", &self.operation);
        jw.kv_usize(&mut first, "input_count", self.input_count);
        let out_str = self.output_path.as_ref().map(|p| p.display().to_string());
        jw.kv_opt_str(&mut first, "output_path", out_str.as_deref());
        jw.kv_str(&mut first, "target_format", &self.target_format);
        jw.kv_str(&mut first, "storage_medium", &self.storage_medium);
        jw.kv_usize(&mut first, "max_open_files", self.max_open_files);
        jw.kv_u128(
            &mut first,
            "peak_working_set_bytes",
            self.peak_working_set_bytes,
        );
        jw.key(&mut first, "variables");
        jw.ch('[');
        for (i, vp) in self.variables.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut vf = true;
            jw.kv_str(&mut vf, "variable", &vp.variable);
            jw.key(&mut vf, "shape");
            jw.u64_slice(&vp.shape);
            jw.key(&mut vf, "window_shape");
            jw.u64_slice(&vp.window_shape);
            jw.kv_bool(&mut vf, "should_stream", vp.should_stream);
            jw.kv_u64(&mut vf, "slab_count", vp.slab_count);
            jw.kv_u128(
                &mut vf,
                "estimated_working_set_bytes",
                vp.estimated_working_set_bytes,
            );
            jw.ch('}');
        }
        jw.ch(']');
        jw.key(&mut first, "warnings");
        jw.ch('[');
        for (i, w) in self.warnings.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.string(w);
        }
        jw.ch(']');
        jw.ch('}');
        jw.into_string()
    }
}

fn is_numeric_nc_type(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
            | NcType::Float
            | NcType::Double
    )
}

fn resolve_target_write_format(
    explicit: Option<NcWriteFormat>,
    first_fmt: NcFormat,
) -> NcWriteFormat {
    explicit.unwrap_or_else(|| nc_format_to_write(first_fmt))
}

fn build_open_options_for_plan(
    open_limits: OpenLimits,
    per_file_cache_bytes: usize,
    per_file_cache_slots: usize,
) -> NcOpenOptions {
    let mut nc_opts = open_limits.to_nc_open_options();
    nc_opts.chunk_cache_bytes = per_file_cache_bytes;
    nc_opts.chunk_cache_slots = per_file_cache_slots.max(1);
    nc_opts
}

fn reduced_output_attrs(src_attrs: &[NcAttribute]) -> Vec<NcAttribute> {
    let mut out: Vec<NcAttribute> = src_attrs
        .iter()
        .filter(|a| {
            !matches!(
                a.name.as_str(),
                "_FillValue"
                    | "missing_value"
                    | "scale_factor"
                    | "add_offset"
                    | "_Unsigned"
                    | "valid_min"
                    | "valid_max"
                    | "valid_range"
            )
        })
        .cloned()
        .collect();
    out.push(NcAttribute {
        name: "_FillValue".to_string(),
        value: NcAttrValue::Doubles(vec![f64::NAN]),
    });
    out
}

fn count_tiles(shape: &[u64], window: &[u64]) -> u64 {
    if shape.contains(&0) {
        return 0;
    }
    if shape.is_empty() {
        return 1;
    }
    shape.iter().zip(window).fold(1u64, |acc, (&s, &w)| {
        acc.saturating_mul(s.div_ceil(w.max(1)))
    })
}

fn next_tile_origin(origin: &mut [u64], window: &[u64], shape: &[u64]) -> bool {
    for d in (0..origin.len()).rev() {
        let step = window[d].max(1);
        let next = origin[d].saturating_add(step);
        if next < shape[d] {
            origin[d] = next;
            for tail in origin.iter_mut().skip(d.saturating_add(1)) {
                *tail = 0;
            }
            return true;
        }
    }
    false
}

fn read_decoded_tile_f64(
    nc: &NcFile,
    var_path: &str,
    origin: &[u64],
    box_shape: &[u64],
    dst: &mut [f64],
) -> Result<()> {
    if box_shape.is_empty() {
        let arr = nc.read_variable_unpacked_masked(var_path)?;
        if let Some(slot) = dst.first_mut() {
            *slot = arr.iter().next().copied().unwrap_or(f64::NAN);
        }
        return Ok(());
    }
    let sel: NcSliceInfo = slice_for_box(origin, box_shape)?;
    nc.read_variable_slice_decoded_into_f64(var_path, &sel, true, true, true, dst)?;
    Ok(())
}

/// File-open and simultaneous-handle telemetry recorded by [`InputPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct InputPoolStats {
    open_count: usize,
    peak_open_files: usize,
}

/// Bounded handle pool keeping at most `max_open_files` open input files (strict `O(1)` FDs).
struct InputPool<'a> {
    paths: &'a [PathBuf],
    open_limits: OpenLimits,
    per_file_cache_bytes: usize,
    per_file_cache_slots: usize,
    offline_policy: OfflineStoragePolicy,
    cache_all: bool,
    cached: Vec<Option<NcFile>>,
    open_count: usize,
    active_cached_handles: usize,
    peak_open_files: usize,
}

impl<'a> InputPool<'a> {
    fn new(
        paths: &'a [PathBuf],
        first_nc: NcFile,
        open_limits: OpenLimits,
        per_file_cache_bytes: usize,
        per_file_cache_slots: usize,
        offline_policy: OfflineStoragePolicy,
        max_open_files: usize,
    ) -> Self {
        let cache_all = paths.len() <= max_open_files;
        let mut cached = Vec::new();
        let mut active_cached_handles = 0usize;
        if cache_all {
            cached.resize_with(paths.len(), || None);
            if !cached.is_empty() {
                cached[0] = Some(first_nc);
                active_cached_handles = 1;
            }
        } else if max_open_files >= 2 && !paths.is_empty() {
            // Pin `first_nc` only when at least 2 simultaneous handles are permitted
            // (1 pinned handle + 1 transient handle for non-zero indices).
            cached.push(Some(first_nc));
            active_cached_handles = 1;
        }
        Self {
            paths,
            open_limits,
            per_file_cache_bytes,
            per_file_cache_slots,
            offline_policy,
            cache_all,
            cached,
            open_count: 0,
            active_cached_handles,
            peak_open_files: active_cached_handles,
        }
    }

    fn make_opts(&self) -> NcOpenOptions {
        build_open_options_for_plan(
            self.open_limits,
            self.per_file_cache_bytes,
            self.per_file_cache_slots,
        )
    }

    fn stats(&self) -> InputPoolStats {
        InputPoolStats {
            open_count: self.open_count,
            peak_open_files: self.peak_open_files,
        }
    }

    fn with_file<T>(&mut self, idx: usize, f: impl FnOnce(&NcFile) -> Result<T>) -> Result<T> {
        if self.cache_all {
            if self.cached[idx].is_none() {
                let nc = NcFile::open_with_offline_policy(
                    &self.paths[idx],
                    self.make_opts(),
                    self.offline_policy,
                )?;
                self.open_count = self.open_count.saturating_add(1);
                self.cached[idx] = Some(nc);
                self.active_cached_handles = self.active_cached_handles.saturating_add(1);
                self.peak_open_files = self.peak_open_files.max(self.active_cached_handles);
            }
            let Some(ref nc) = self.cached[idx] else {
                return Err(OpsError::InvalidOption(
                    "missing cached input handle".into(),
                ));
            };
            f(nc)
        } else if let Some(Some(ref nc)) = self.cached.get(idx) {
            f(nc)
        } else {
            let nc = NcFile::open_with_offline_policy(
                &self.paths[idx],
                self.make_opts(),
                self.offline_policy,
            )?;
            self.open_count = self.open_count.saturating_add(1);
            self.peak_open_files = self
                .peak_open_files
                .max(self.active_cached_handles.saturating_add(1));
            f(&nc)
        }
    }
}

struct PreparedVar {
    lv: LogicalVar,
    shape: Vec<u64>,
    dim_paths: Vec<String>,
    chunk_shape: Option<Vec<u64>>,
    filters: Vec<FilterDescription>,
    plan: WavefrontPlan,
    slab_count: u64,
}

struct EnsemblePlanData {
    mf_plan: MultiFilePlan,
    write_fmt: NcWriteFormat,
    eff_fmt: NcFormat,
    out_dims: Vec<(String, u64, bool)>,
    known_dims: BTreeSet<String>,
    root_attrs: Vec<NcAttribute>,
    group_attrs: Vec<(String, Vec<NcAttribute>)>,
    reduced: Vec<PreparedVar>,
    passthrough: Vec<LogicalVar>,
    var_plans: Vec<EnsembleVarPlan>,
    peak_ws: u128,
    session_budget_bytes: u128,
    max_tile_elems: usize,
}

struct PreparedEnsemble {
    first_nc: NcFile,
    plan: EnsemblePlanData,
}

fn max_reduced_tile_elems(reduced: &[PreparedVar]) -> usize {
    reduced
        .iter()
        .map(|pv| {
            if pv.shape.contains(&0) {
                0usize
            } else if pv.shape.is_empty() {
                1usize
            } else {
                usize::try_from(checked_product_u64(&pv.plan.window_shape).unwrap_or(1))
                    .unwrap_or(usize::MAX)
            }
        })
        .max()
        .unwrap_or(0)
}

fn select_variables(
    first_vars: &[LogicalVar],
    opts: &EnsembleOptions,
) -> Result<(Vec<LogicalVar>, Vec<LogicalVar>)> {
    let mut reduced = Vec::new();
    let mut selected_paths = BTreeSet::new();
    if let Some(req) = &opts.variables {
        if req.is_empty() {
            return Err(OpsError::InvalidOption(
                "variables filter cannot be empty when provided".into(),
            ));
        }
        let by_path: BTreeMap<&str, &LogicalVar> = first_vars
            .iter()
            .map(|lv| (lv.rel_path.as_str(), lv))
            .collect();
        for name in req {
            let norm = name.trim_matches('/');
            let found = by_path
                .get(norm)
                .copied()
                .or_else(|| first_vars.iter().find(|lv| lv.var.name == norm));
            let Some(lv) = found else {
                return Err(OpsError::SchemaMismatch(format!(
                    "requested variable '{name}' not found in first input"
                )));
            };
            if !is_numeric_nc_type(&lv.var.dtype) {
                return Err(OpsError::Unsupported(format!(
                    "ensemble arithmetic requires numeric dtype for '{}', got {:?}",
                    lv.rel_path, lv.var.dtype
                )));
            }
            if selected_paths.insert(lv.rel_path.clone()) {
                reduced.push(lv.clone());
            }
        }
    } else {
        for lv in first_vars {
            if !is_coord_var(&lv.var) && is_numeric_nc_type(&lv.var.dtype) {
                selected_paths.insert(lv.rel_path.clone());
                reduced.push(lv.clone());
            }
        }
        if reduced.is_empty() {
            for lv in first_vars {
                if is_numeric_nc_type(&lv.var.dtype) {
                    selected_paths.insert(lv.rel_path.clone());
                    reduced.push(lv.clone());
                }
            }
        }
    }

    let mut passthrough = Vec::new();
    if opts.include_coords {
        let mut needed_dims = BTreeSet::new();
        if opts.variables.is_some() {
            for lv in &reduced {
                for d in lv.var.dimensions() {
                    needed_dims.insert(d.name.clone());
                }
            }
        }
        for lv in first_vars {
            if selected_paths.contains(&lv.rel_path) {
                continue;
            }
            if is_coord_var(&lv.var)
                && (opts.variables.is_none() || needed_dims.contains(&lv.var.name))
            {
                passthrough.push(lv.clone());
            }
        }
    }
    Ok((reduced, passthrough))
}

fn validate_inputs_against_first(
    inputs: &[PathBuf],
    opts: &EnsembleOptions,
    mf_plan: &MultiFilePlan,
    reduced: &[PreparedVar],
    passthrough: &[LogicalVar],
    first_known_dims: &BTreeSet<String>,
) -> Result<()> {
    for path in inputs.iter().skip(1) {
        let nc_opts = build_open_options_for_plan(
            opts.open_limits,
            mf_plan.per_file_chunk_cache_bytes,
            mf_plan.per_file_chunk_cache_slots,
        );
        let nc = NcFile::open_with_offline_policy(path, nc_opts, opts.offline_storage_policy)?;
        let root = nc.root_group()?;
        let vars = discover_variables(root, None);
        let (_, known_dims) = discover_dims_with_synthetic(root, &vars);
        let by_path: BTreeMap<&str, &LogicalVar> =
            vars.iter().map(|lv| (lv.rel_path.as_str(), lv)).collect();

        for pv in reduced {
            let Some(other) = by_path.get(pv.lv.rel_path.as_str()).copied() else {
                return Err(OpsError::SchemaMismatch(format!(
                    "variable '{}' missing in {}",
                    pv.lv.rel_path,
                    path.display()
                )));
            };
            if !is_numeric_nc_type(&other.var.dtype) {
                return Err(OpsError::Unsupported(format!(
                    "variable '{}' in {} has non-numeric dtype {:?}",
                    pv.lv.rel_path,
                    path.display(),
                    other.var.dtype
                )));
            }
            let other_shape = other.var.shape();
            if other_shape != pv.shape {
                return Err(OpsError::SchemaMismatch(format!(
                    "shape mismatch for '{}': expected {:?}, got {:?} in {}",
                    pv.lv.rel_path,
                    pv.shape,
                    other_shape,
                    path.display()
                )));
            }
            let other_dims = resolve_var_dim_paths(other, &known_dims);
            if other_dims != pv.dim_paths {
                return Err(OpsError::SchemaMismatch(format!(
                    "dimension mismatch for '{}': expected {:?}, got {:?} in {}",
                    pv.lv.rel_path,
                    pv.dim_paths,
                    other_dims,
                    path.display()
                )));
            }
        }

        for coord in passthrough {
            if let Some(other) = by_path.get(coord.rel_path.as_str()).copied() {
                if other.var.shape() != coord.var.shape() {
                    return Err(OpsError::SchemaMismatch(format!(
                        "coordinate shape mismatch for '{}': expected {:?}, got {:?} in {}",
                        coord.rel_path,
                        coord.var.shape(),
                        other.var.shape(),
                        path.display()
                    )));
                }
                let first_dims = resolve_var_dim_paths(coord, first_known_dims);
                let other_dims = resolve_var_dim_paths(other, &known_dims);
                if other_dims != first_dims {
                    return Err(OpsError::SchemaMismatch(format!(
                        "coordinate dimension mismatch for '{}': expected {:?}, got {:?}",
                        coord.rel_path, first_dims, other_dims
                    )));
                }
            }
        }
    }
    Ok(())
}

fn prepare_ensemble(
    inputs: &[PathBuf],
    opts: &EnsembleOptions,
    concurrent_vars: u64,
    default_history: impl FnOnce() -> String,
) -> Result<PreparedEnsemble> {
    if let Some(lvl) = opts.deflate_level {
        if lvl > 9 {
            return Err(OpsError::InvalidOption(format!(
                "deflate level {lvl} exceeds valid range 0..=9"
            )));
        }
    }
    let first_nc = NcFile::open_with_offline_policy(
        &inputs[0],
        opts.open_limits.to_nc_open_options(),
        opts.offline_storage_policy,
    )?;
    let eff_medium = opts
        .storage_medium
        .unwrap_or_else(|| first_nc.storage_medium());
    let fs_kind = first_nc.filesystem_kind();

    let mut budget = ResourceBudget {
        max_mem_bytes: opts.max_mem_bytes,
        num_threads: opts.jobs,
        auto_stream: opts.auto_stream,
        ..ResourceBudget::default()
    };
    budget.policy.offline_storage_policy = opts.offline_storage_policy;
    let session = PlannedSession::new(budget)?;
    let session_budget_bytes = session.budget_bytes();

    let mut mf_req = MultiFileRequest::new(
        inputs.len(),
        opts.chunk_cache_bytes,
        opts.chunk_cache_slots.max(1),
    );
    mf_req.max_open_files = opts.max_open_files;
    mf_req.storage_fs_kind = Some(fs_kind);
    mf_req.storage_medium = Some(eff_medium);
    let mf_plan = session.plan_multifile(&mf_req)?;
    for w in &mf_plan.warnings {
        log_message(LogLevel::Warn, "ensemble", w);
    }

    let first_fmt = first_nc.format();
    let write_fmt = resolve_target_write_format(opts.format, first_fmt);
    let first_root = first_nc.root_group()?;
    let first_vars = discover_variables(first_root, None);
    let (all_dims, known_dims) = discover_dims_with_synthetic(first_root, &first_vars);
    let (reduced_lvs, passthrough) = select_variables(&first_vars, opts)?;
    if reduced_lvs.is_empty() {
        return Err(OpsError::InvalidOption(
            "no numeric variables available for ensemble arithmetic".into(),
        ));
    }

    let mut used_dims = BTreeSet::new();
    for lv in reduced_lvs.iter().chain(&passthrough) {
        for dp in resolve_var_dim_paths(lv, &known_dims) {
            used_dims.insert(dp);
        }
    }
    let out_dims: Vec<(String, u64, bool)> = all_dims
        .into_iter()
        .filter(|(name, _, _)| opts.variables.is_none() || used_dims.contains(name))
        .collect();

    let mut schema_vars = Vec::with_capacity(reduced_lvs.len().saturating_add(passthrough.len()));
    let mut reduced_attrs_store = Vec::with_capacity(reduced_lvs.len());
    for lv in &reduced_lvs {
        reduced_attrs_store.push(reduced_output_attrs(&lv.var.attributes));
    }
    for attrs in &reduced_attrs_store {
        schema_vars.push(SchemaVar {
            dtype: &NcType::Double,
            attributes: attrs,
        });
    }
    for lv in &passthrough {
        schema_vars.push(SchemaVar {
            dtype: &lv.var.dtype,
            attributes: &lv.var.attributes,
        });
    }
    validate_schema_for_format(first_root, &schema_vars, &out_dims, write_fmt)?;

    let (reduced, var_plans, peak_ws) = prepare_reduced_vars(
        &first_nc,
        reduced_lvs,
        &known_dims,
        opts,
        write_fmt,
        &session,
        concurrent_vars,
    )?;

    validate_inputs_against_first(inputs, opts, &mf_plan, &reduced, &passthrough, &known_dims)?;

    let mut root_attrs = first_root.attributes.clone();
    maybe_append_history_attr(
        &mut root_attrs,
        opts.append_history,
        opts.history_entry.as_deref(),
        default_history,
    );

    let pass_dim_paths: Vec<Vec<String>> = passthrough
        .iter()
        .map(|lv| resolve_var_dim_paths(lv, &known_dims))
        .collect();
    let mut classic_vars = Vec::with_capacity(reduced.len().saturating_add(passthrough.len()));
    for (pv, attrs) in reduced.iter().zip(&reduced_attrs_store) {
        classic_vars.push(ClassicFormatVar {
            path: &pv.lv.rel_path,
            dtype: &NcType::Double,
            dim_names: &pv.dim_paths,
            attributes: attrs,
        });
    }
    for (lv, vdims) in passthrough.iter().zip(&pass_dim_paths) {
        classic_vars.push(ClassicFormatVar {
            path: &lv.rel_path,
            dtype: &lv.var.dtype,
            dim_names: vdims,
            attributes: &lv.var.attributes,
        });
    }
    let eff_fmt = resolve_target_nc_format(write_fmt, &out_dims, &root_attrs, &classic_vars)?;

    let all_group_attrs = collect_group_attrs(first_root);
    let group_attrs = if opts.variables.is_some() {
        let mut kept = BTreeSet::new();
        for pv in &reduced {
            insert_group_and_ancestors(&mut kept, &pv.lv.group_path);
        }
        for lv in &passthrough {
            insert_group_and_ancestors(&mut kept, &lv.group_path);
        }
        all_group_attrs
            .into_iter()
            .filter(|(gp, _)| kept.contains(gp))
            .collect()
    } else {
        all_group_attrs
    };
    let max_tile_elems = max_reduced_tile_elems(&reduced);

    Ok(PreparedEnsemble {
        first_nc,
        plan: EnsemblePlanData {
            mf_plan,
            write_fmt,
            eff_fmt,
            out_dims,
            known_dims,
            root_attrs,
            group_attrs,
            reduced,
            passthrough,
            var_plans,
            peak_ws,
            session_budget_bytes,
            max_tile_elems,
        },
    })
}

fn prepare_reduced_vars(
    first_nc: &NcFile,
    reduced_lvs: Vec<LogicalVar>,
    known_dims: &BTreeSet<String>,
    opts: &EnsembleOptions,
    write_fmt: NcWriteFormat,
    session: &PlannedSession,
    concurrent_vars: u64,
) -> Result<(Vec<PreparedVar>, Vec<EnsembleVarPlan>, u128)> {
    let first_h5 = first_nc.hdf5_file();
    let mut reduced = Vec::with_capacity(reduced_lvs.len());
    let mut var_plans = Vec::with_capacity(reduced_lvs.len());
    let mut peak_ws = 0u128;

    for lv in reduced_lvs {
        let shape = lv.var.shape();
        let dim_paths = resolve_var_dim_paths(&lv, known_dims);
        let unlim_axis = lv.var.dimensions().iter().position(|d| d.is_unlimited);
        let (src_cs, src_filters) = if let Some(h5) = first_h5 {
            if let Ok(ds) = resolve_h5_dataset(h5, &lv.rel_path) {
                (ds.chunk_shape().map(|c| c.to_vec()), ds.filters().to_vec())
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };
        let mut out_filters = if shape.is_empty() {
            Vec::new()
        } else {
            build_canonical_filters(
                &src_filters,
                opts.deflate_level,
                opts.shuffle,
                opts.fletcher32,
                std::mem::size_of::<f64>(),
            )?
        };
        for f in &mut out_filters {
            if f.id == hdf5_core::FILTER_SHUFFLE {
                f.client_data = vec![u32::try_from(std::mem::size_of::<f64>()).unwrap_or(8)];
            }
        }
        let out_cs = if shape.is_empty() || !is_nc4_write_format(write_fmt) {
            None
        } else {
            match src_cs.as_ref() {
                Some(cs) => Some(
                    cs.iter()
                        .zip(&shape)
                        .map(|(&c, &s)| if s == 0 { c.max(1) } else { c.clamp(1, s) })
                        .collect(),
                ),
                None if !out_filters.is_empty() => {
                    Some(shape.iter().map(|&s| s.clamp(1, 64)).collect())
                }
                None => None,
            }
        };
        let plan = session.plan_wavefront(
            &shape,
            u64::try_from(std::mem::size_of::<f64>()).unwrap_or(8),
            src_cs.as_deref(),
            out_cs.as_deref(),
            concurrent_vars,
            unlim_axis,
            None,
            None,
        )?;
        let slab_count = count_tiles(&shape, &plan.window_shape);
        peak_ws = peak_ws.max(plan.estimated_working_set_bytes);
        var_plans.push(EnsembleVarPlan {
            variable: lv.rel_path.clone(),
            shape: shape.clone(),
            window_shape: plan.window_shape.clone(),
            should_stream: plan.should_stream,
            slab_count,
            estimated_working_set_bytes: plan.estimated_working_set_bytes,
        });
        reduced.push(PreparedVar {
            lv,
            shape,
            dim_paths,
            chunk_shape: out_cs,
            filters: out_filters,
            plan,
            slab_count,
        });
    }
    Ok((reduced, var_plans, peak_ws))
}

type TileEmitFn<'a> = dyn FnMut(usize, &PreparedVar, &[u64], &[u64], &[u8]) -> Result<()> + 'a;

#[inline]
fn welford_accumulate_slice(src: &[f64], means: &mut [f64], counts: &mut [u64]) {
    for ((&x, mean), count) in src.iter().zip(means.iter_mut()).zip(counts.iter_mut()) {
        if x.is_nan() {
            continue;
        }
        let c = count.saturating_add(1);
        *count = c;
        if c == 1 {
            *mean = x;
        } else if x.is_finite() && mean.is_finite() {
            *mean += (x - *mean) / (c as f64);
        } else {
            *mean += x;
        }
    }
}

fn encode_f64_tile_le(vals: &[f64], dst_bytes: &mut [u8]) -> usize {
    let byte_len = vals.len().saturating_mul(std::mem::size_of::<f64>());
    for (slot, &val) in dst_bytes[..byte_len]
        .chunks_exact_mut(std::mem::size_of::<f64>())
        .zip(vals)
    {
        slot.copy_from_slice(&val.to_le_bytes());
    }
    byte_len
}

fn tile_box_shape_and_elems(
    origin: &[u64],
    window: &[u64],
    shape: &[u64],
) -> Result<(Vec<u64>, usize)> {
    let box_shape: Vec<u64> = origin
        .iter()
        .zip(window)
        .zip(shape)
        .map(|((&o, &w), &s)| w.max(1).min(s.saturating_sub(o)))
        .collect();
    let elems = usize::try_from(checked_product_u64(&box_shape)?)
        .map_err(|_| OpsError::InvalidOption("tile elements overflow usize".into()))?;
    Ok((box_shape, elems))
}

fn tile_group_element_budget(session_budget_bytes: u128, max_tile_elems: usize) -> usize {
    let f64_bytes = u128::try_from(std::mem::size_of::<f64>()).unwrap_or(8);
    let accum_bytes_per_elem =
        u128::try_from(std::mem::size_of::<f64>().saturating_add(std::mem::size_of::<u64>()))
            .unwrap_or(16);
    // Reserve both live single-tile buffers: `scratch` (f64 decode) and `tile_bytes` (LE encode).
    let single_tile_bytes = u128::try_from(max_tile_elems)
        .unwrap_or(u128::MAX)
        .saturating_mul(f64_bytes);
    let fixed_bytes = single_tile_bytes.saturating_mul(2);
    let avail_bytes = session_budget_bytes.saturating_sub(fixed_bytes);
    usize::try_from(avail_bytes / accum_bytes_per_elem).unwrap_or(usize::MAX)
}

fn can_group_var_tiles(pv: &PreparedVar, group_elem_budget: usize) -> Result<bool> {
    if pv.slab_count < 2 || pv.shape.is_empty() {
        return Ok(false);
    }
    let mut origin = vec![0u64; pv.shape.len()];
    let (_, first_elems) = tile_box_shape_and_elems(&origin, &pv.plan.window_shape, &pv.shape)?;
    if !next_tile_origin(&mut origin, &pv.plan.window_shape, &pv.shape) {
        return Ok(false);
    }
    let (_, second_elems) = tile_box_shape_and_elems(&origin, &pv.plan.window_shape, &pv.shape)?;
    Ok(first_elems
        .checked_add(second_elems)
        .is_some_and(|sum| sum <= group_elem_budget))
}

fn can_group_any_var(reduced: &[PreparedVar], group_elem_budget: usize) -> Result<bool> {
    for pv in reduced {
        if can_group_var_tiles(pv, group_elem_budget)? {
            return Ok(true);
        }
    }
    Ok(false)
}

struct TileSpan {
    origin: Vec<u64>,
    box_shape: Vec<u64>,
    offset: usize,
    elems: usize,
}

fn write_ensemble_mean_file_outer(
    plan: &EnsemblePlanData,
    input_count: usize,
    group_elem_budget: usize,
    pool: &mut InputPool<'_>,
    tile_bytes: &mut [u8],
    emit_tile: &mut TileEmitFn<'_>,
) -> Result<()> {
    let mut scratch = vec![0.0_f64; plan.max_tile_elems];
    let mut group_means: Vec<f64> = Vec::new();
    let mut group_counts: Vec<u64> = Vec::new();
    let mut tile_group: Vec<TileSpan> = Vec::new();

    for (vidx, pv) in plan.reduced.iter().enumerate() {
        if pv.slab_count == 0 {
            continue;
        }
        let rank = pv.shape.len();
        let mut origin = vec![0u64; rank];
        let mut has_more = true;

        while has_more {
            tile_group.clear();
            let mut group_elems = 0usize;

            while has_more {
                let (box_shape, elems) =
                    tile_box_shape_and_elems(&origin, &pv.plan.window_shape, &pv.shape)?;

                if !tile_group.is_empty()
                    && group_elems
                        .checked_add(elems)
                        .map_or(true, |sum| sum > group_elem_budget)
                {
                    break;
                }

                let offset = group_elems;
                group_elems = group_elems.checked_add(elems).ok_or_else(|| {
                    OpsError::InvalidOption("grouped tile elements overflow usize".into())
                })?;
                tile_group.push(TileSpan {
                    origin: origin.clone(),
                    box_shape,
                    offset,
                    elems,
                });

                if rank == 0 || !next_tile_origin(&mut origin, &pv.plan.window_shape, &pv.shape) {
                    has_more = false;
                }
            }

            if group_means.len() < group_elems {
                group_means.resize(group_elems, f64::NAN);
            }
            if group_counts.len() < group_elems {
                group_counts.resize(group_elems, 0);
            }
            group_means[..group_elems].fill(f64::NAN);
            group_counts[..group_elems].fill(0);

            for file_idx in 0..input_count {
                pool.with_file(file_idx, |nc| {
                    for tile in &tile_group {
                        read_decoded_tile_f64(
                            nc,
                            &pv.lv.rel_path,
                            &tile.origin,
                            &tile.box_shape,
                            &mut scratch[..tile.elems],
                        )?;
                        let end = tile.offset.saturating_add(tile.elems);
                        welford_accumulate_slice(
                            &scratch[..tile.elems],
                            &mut group_means[tile.offset..end],
                            &mut group_counts[tile.offset..end],
                        );
                    }
                    Ok(())
                })?;
            }

            for tile in &tile_group {
                let end = tile.offset.saturating_add(tile.elems);
                let byte_len = encode_f64_tile_le(&group_means[tile.offset..end], tile_bytes);
                emit_tile(
                    vidx,
                    pv,
                    &tile.origin,
                    &tile.box_shape,
                    &tile_bytes[..byte_len],
                )?;
            }
        }
    }
    Ok(())
}

fn write_reduced_tiles<F>(
    reduced: &[PreparedVar],
    pool: &mut InputPool<'_>,
    tile_vals: &mut [f64],
    tile_bytes: &mut [u8],
    compute_tile: &mut F,
    emit_tile: &mut TileEmitFn<'_>,
) -> Result<()>
where
    F: FnMut(&mut InputPool<'_>, &PreparedVar, &[u64], &[u64], &mut [f64]) -> Result<()>,
{
    for (vidx, pv) in reduced.iter().enumerate() {
        if pv.slab_count == 0 {
            continue;
        }
        let rank = pv.shape.len();
        let mut origin = vec![0u64; rank];
        loop {
            let (box_shape, elems) =
                tile_box_shape_and_elems(&origin, &pv.plan.window_shape, &pv.shape)?;
            compute_tile(pool, pv, &origin, &box_shape, &mut tile_vals[..elems])?;
            let byte_len = encode_f64_tile_le(&tile_vals[..elems], tile_bytes);
            emit_tile(vidx, pv, &origin, &box_shape, &tile_bytes[..byte_len])?;
            if rank == 0 || !next_tile_origin(&mut origin, &pv.plan.window_shape, &pv.shape) {
                break;
            }
        }
    }
    Ok(())
}

fn register_classic_var(
    schema: &mut StreamingNcSchema,
    path: &str,
    dtype: &NcType,
    dim_ids: &[DimensionId],
    attrs: &[NcAttribute],
) -> Result<VariableId> {
    let vid = schema_add_variable(schema, path, dtype, dim_ids)?;
    apply_classic_fill_attr(schema, vid, attrs, dtype)?;
    for attr in attrs {
        if attr.name != "_FillValue" {
            let _ = schema.add_variable_attribute(vid, &attr.name, attr.value.clone());
        }
    }
    Ok(vid)
}

fn write_ensemble_nc4<R>(
    output: &Path,
    opts: &EnsembleOptions,
    plan: &EnsemblePlanData,
    pool: &mut InputPool<'_>,
    tile_bytes: &mut [u8],
    drive_tiles: &mut R,
) -> Result<()>
where
    R: FnMut(&EnsemblePlanData, &mut InputPool<'_>, &mut [u8], &mut TileEmitFn<'_>) -> Result<()>,
{
    atomic_write_file(output, |writer| {
        let mut sb = Nc4SinkBuilder::new(plan.eff_fmt);
        sb.root_attrs = plan.root_attrs.clone();
        sb.group_attrs = plan.group_attrs.clone();

        let mut dim_ids = BTreeMap::new();
        for (name, size, unlim) in &plan.out_dims {
            dim_ids.insert(name.clone(), sb.add_dim(name, *size, *unlim));
        }
        for pv in &plan.reduced {
            let ids: Vec<usize> = pv.dim_paths.iter().map(|d| dim_ids[d]).collect();
            sb.add_var(SinkVar {
                path: pv.lv.rel_path.clone(),
                datatype: nc_type_to_h5(&NcType::Double)?,
                dims: ids,
                shape: pv.shape.clone(),
                chunk_shape: pv.chunk_shape.clone(),
                filters: pv.filters.clone(),
                fill_value: Some(f64::NAN.to_le_bytes().to_vec()),
                fill_time: None,
                attributes: reduced_output_attrs(&pv.lv.var.attributes),
            });
        }
        for lv in &plan.passthrough {
            let vdims = resolve_var_dim_paths(lv, &plan.known_dims);
            let ids: Vec<usize> = vdims.iter().map(|d| dim_ids[d]).collect();
            let elem_sz = lv.var.dtype.size().unwrap_or(1);
            let fill_value = extract_fill_bytes_le(&lv.var.attributes, &lv.var.dtype, elem_sz)
                .or_else(|| default_fill_bytes_le(&lv.var.dtype));
            let shape = lv.var.shape();
            let chunk_shape = if !shape.is_empty() && shape.iter().any(|&s| s > 0) {
                pool.with_file(0, |nc| {
                    Ok(nc
                        .hdf5_file()
                        .and_then(|h5| resolve_h5_dataset(h5, &lv.rel_path).ok())
                        .and_then(|ds| ds.chunk_shape().map(|c| c.to_vec())))
                })?
            } else {
                None
            };
            sb.add_var(SinkVar {
                path: lv.rel_path.clone(),
                datatype: nc_type_to_h5(&lv.var.dtype)?,
                dims: ids,
                shape,
                chunk_shape,
                filters: Vec::new(),
                fill_value,
                fill_time: None,
                attributes: lv.var.attributes.clone(),
            });
        }

        let mut sink = sb.create(writer)?;
        let mut emit =
            |vidx: usize, pv: &PreparedVar, origin: &[u64], box_shape: &[u64], bytes: &[u8]| {
                if sink.chunk_shape(vidx).is_some() {
                    sink.write_slab(vidx, origin, box_shape, bytes)
                } else if pv.shape.is_empty() {
                    sink.write_contiguous_at(vidx, 0, bytes)
                } else {
                    let zero_orig = vec![0u64; pv.shape.len()];
                    for_each_box_row(
                        box_shape,
                        &zero_orig,
                        &pv.shape,
                        origin,
                        box_shape,
                        std::mem::size_of::<f64>(),
                        |src_off, dst_off, row_bytes| {
                            let start = usize::try_from(src_off).map_err(|_| {
                                OpsError::InvalidOption("tile source offset overflow".into())
                            })?;
                            let end = start.saturating_add(row_bytes);
                            sink.write_contiguous_at(vidx, dst_off, &bytes[start..end])
                        },
                    )
                }
            };
        drive_tiles(plan, pool, tile_bytes, &mut emit)?;

        let base_idx = plan.reduced.len();
        for (offset, lv) in plan.passthrough.iter().enumerate() {
            let vidx = base_idx + offset;
            let shape = lv.var.shape();
            let is_chunked = sink.chunk_shape(vidx).is_some();
            let elem_sz = lv.var.dtype.size().unwrap_or(1) as u64;
            let row_elems = shape.get(1..).map_or(1u64, |rest| {
                rest.iter().fold(1u64, |acc, &d| acc.saturating_mul(d))
            });
            pool.with_file(0, |nc| {
                stream_copy_var_slabs(
                    nc,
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
                )
            })?;
        }
        let _ = sink.finish()?;
        Ok(())
    })
}

fn write_ensemble_classic<R>(
    output: &Path,
    opts: &EnsembleOptions,
    plan: &EnsemblePlanData,
    pool: &mut InputPool<'_>,
    tile_bytes: &mut [u8],
    drive_tiles: &mut R,
) -> Result<()>
where
    R: FnMut(&EnsemblePlanData, &mut InputPool<'_>, &mut [u8], &mut TileEmitFn<'_>) -> Result<()>,
{
    atomic_write_file(output, |writer| {
        let mut schema = StreamingNcSchema::new();
        let mut dim_ids = BTreeMap::new();
        for (name, size, unlim) in &plan.out_dims {
            let id = if *unlim {
                schema.add_unlimited_dimension(name)?
            } else {
                schema.add_dimension(name, *size)?
            };
            dim_ids.insert(name.clone(), id);
        }
        for attr in &plan.root_attrs {
            let _ = schema.add_attribute(&attr.name, attr.value.clone());
        }
        let mut reduced_ids = Vec::with_capacity(plan.reduced.len());
        for pv in &plan.reduced {
            let ids: Vec<_> = pv.dim_paths.iter().map(|d| dim_ids[d]).collect();
            let attrs = reduced_output_attrs(&pv.lv.var.attributes);
            reduced_ids.push(register_classic_var(
                &mut schema,
                &pv.lv.rel_path,
                &NcType::Double,
                &ids,
                &attrs,
            )?);
        }
        let mut pass_ids = Vec::with_capacity(plan.passthrough.len());
        for lv in &plan.passthrough {
            let vdims = resolve_var_dim_paths(lv, &plan.known_dims);
            let ids: Vec<_> = vdims.iter().map(|d| dim_ids[d]).collect();
            pass_ids.push(register_classic_var(
                &mut schema,
                &lv.rel_path,
                &lv.var.dtype,
                &ids,
                &lv.var.attributes,
            )?);
        }

        let mut sw = StreamingNetcdfWriter::create(
            writer,
            schema,
            NcWriteOptions {
                format: nc_format_to_write(plan.eff_fmt),
            },
        )?;
        let mut emit =
            |vidx: usize, _pv: &PreparedVar, origin: &[u64], box_shape: &[u64], bytes: &[u8]| {
                classic_write_slab_bytes(
                    &mut sw,
                    reduced_ids[vidx],
                    &NcType::Double,
                    origin,
                    box_shape,
                    bytes,
                )
            };
        drive_tiles(plan, pool, tile_bytes, &mut emit)?;
        for (idx, lv) in plan.passthrough.iter().enumerate() {
            let shape = lv.var.shape();
            pool.with_file(0, |nc| {
                stream_copy_var_slabs(
                    nc,
                    &lv.rel_path,
                    &lv.var.dtype,
                    &shape,
                    opts.max_mem_bytes,
                    |origin, box_shape, bytes| {
                        classic_write_slab_bytes(
                            &mut sw,
                            pass_ids[idx],
                            &lv.var.dtype,
                            origin,
                            box_shape,
                            bytes,
                        )
                    },
                )
            })?;
        }
        let _ = sw.finish()?;
        Ok(())
    })
}

fn write_ensemble_output<R>(
    inputs: &[PathBuf],
    output: &Path,
    opts: &EnsembleOptions,
    operation: &str,
    prep: PreparedEnsemble,
    mut drive_tiles: R,
) -> Result<(EnsembleReport, InputPoolStats)>
where
    R: FnMut(&EnsemblePlanData, &mut InputPool<'_>, &mut [u8], &mut TileEmitFn<'_>) -> Result<()>,
{
    let plan = prep.plan;
    let target_label = format_label(plan.eff_fmt).to_string();
    let medium_label = plan.mf_plan.storage_medium.as_str().to_string();
    let max_open = plan.mf_plan.max_open_files;
    if opts.dry_run {
        return Ok((
            EnsembleReport {
                dry_run: true,
                operation: operation.to_string(),
                input_count: inputs.len(),
                output_path: None,
                target_format: target_label,
                storage_medium: medium_label,
                max_open_files: max_open,
                peak_working_set_bytes: plan.peak_ws,
                variables: plan.var_plans,
                warnings: plan.mf_plan.warnings,
            },
            InputPoolStats::default(),
        ));
    }

    let mut tile_bytes = vec![
        0_u8;
        plan.max_tile_elems
            .saturating_mul(std::mem::size_of::<f64>())
    ];

    let mut pool = InputPool::new(
        inputs,
        prep.first_nc,
        opts.open_limits,
        plan.mf_plan.per_file_chunk_cache_bytes,
        plan.mf_plan.per_file_chunk_cache_slots,
        opts.offline_storage_policy,
        plan.mf_plan.max_open_files,
    );

    if is_nc4_write_format(plan.write_fmt) {
        write_ensemble_nc4(
            output,
            opts,
            &plan,
            &mut pool,
            &mut tile_bytes,
            &mut drive_tiles,
        )?;
    } else {
        write_ensemble_classic(
            output,
            opts,
            &plan,
            &mut pool,
            &mut tile_bytes,
            &mut drive_tiles,
        )?;
    }
    let pool_stats = pool.stats();

    Ok((
        EnsembleReport {
            dry_run: false,
            operation: operation.to_string(),
            input_count: inputs.len(),
            output_path: Some(output.to_path_buf()),
            target_format: target_label,
            storage_medium: medium_label,
            max_open_files: max_open,
            peak_working_set_bytes: plan.peak_ws,
            variables: plan.var_plans,
            warnings: plan.mf_plan.warnings,
        },
        pool_stats,
    ))
}

/// Compute a single-pass streaming ensemble mean across `inputs` (`ncra` parity).
///
/// Uses online Welford accumulators over `netcdf-planner` wavefront slabs so peak working
/// memory and open file descriptors remain `O(1)` across arbitrary input file counts.
pub fn ensemble_mean<P: AsRef<Path>>(
    inputs: &[P],
    output: impl AsRef<Path>,
    opts: &EnsembleOptions,
) -> Result<EnsembleReport> {
    let input_paths: Vec<PathBuf> = inputs.iter().map(|p| p.as_ref().to_path_buf()).collect();
    if input_paths.is_empty() {
        return Err(OpsError::InvalidOption(
            "ensemble_mean requires at least one input file".into(),
        ));
    }
    let out_path = output.as_ref().to_path_buf();
    run_with_threads(opts.jobs, || {
        ensemble_mean_inner(&input_paths, &out_path, opts)
    })
}

fn ensemble_mean_inner(
    inputs: &[PathBuf],
    output: &Path,
    opts: &EnsembleOptions,
) -> Result<EnsembleReport> {
    ensemble_mean_inner_with_stats(inputs, output, opts, None).map(|(rep, _)| rep)
}

fn ensemble_mean_inner_with_stats(
    inputs: &[PathBuf],
    output: &Path,
    opts: &EnsembleOptions,
    group_elem_budget_override: Option<usize>,
) -> Result<(EnsembleReport, InputPoolStats)> {
    let prep = prepare_ensemble(inputs, opts, 3, || {
        let names: Vec<&str> = inputs.iter().map(|p| path_basename(p.as_path())).collect();
        format!("netcdfrust ensemble-mean {}", names.join(" "))
    })?;
    let group_elem_budget = group_elem_budget_override.unwrap_or_else(|| {
        tile_group_element_budget(prep.plan.session_budget_bytes, prep.plan.max_tile_elems)
    });
    let use_file_outer_grouping = inputs.len() > prep.plan.mf_plan.max_open_files
        && can_group_any_var(&prep.plan.reduced, group_elem_budget)?;

    if use_file_outer_grouping {
        let input_count = inputs.len();
        write_ensemble_output(
            inputs,
            output,
            opts,
            "ensemble_mean",
            prep,
            |plan, pool, tile_bytes, emit_tile| {
                write_ensemble_mean_file_outer(
                    plan,
                    input_count,
                    group_elem_budget,
                    pool,
                    tile_bytes,
                    emit_tile,
                )
            },
        )
    } else {
        let mut tile_vals = vec![0.0_f64; prep.plan.max_tile_elems];
        let mut counts = vec![0u64; prep.plan.max_tile_elems];
        let mut scratch = vec![0.0_f64; prep.plan.max_tile_elems];

        write_ensemble_output(
            inputs,
            output,
            opts,
            "ensemble_mean",
            prep,
            |plan, pool, tile_bytes, emit_tile| {
                let mut compute_tile =
                    |pool: &mut InputPool<'_>,
                     pv: &PreparedVar,
                     origin: &[u64],
                     box_shape: &[u64],
                     mean_out: &mut [f64]| {
                        let elems = mean_out.len();
                        mean_out.fill(f64::NAN);
                        counts[..elems].fill(0);
                        for file_idx in 0..inputs.len() {
                            pool.with_file(file_idx, |nc| {
                                read_decoded_tile_f64(
                                    nc,
                                    &pv.lv.rel_path,
                                    origin,
                                    box_shape,
                                    &mut scratch[..elems],
                                )
                            })?;
                            welford_accumulate_slice(
                                &scratch[..elems],
                                mean_out,
                                &mut counts[..elems],
                            );
                        }
                        Ok(())
                    };
                write_reduced_tiles(
                    &plan.reduced,
                    pool,
                    &mut tile_vals,
                    tile_bytes,
                    &mut compute_tile,
                    emit_tile,
                )
            },
        )
    }
}

/// Compute a streaming element-wise binary difference/anomaly between `left` and `right` (`ncbo` parity).
pub fn ensemble_diff(
    left: impl AsRef<Path>,
    right: impl AsRef<Path>,
    output: impl AsRef<Path>,
    op: EnsembleBinaryOp,
    opts: &EnsembleOptions,
) -> Result<EnsembleReport> {
    let inputs = [left.as_ref().to_path_buf(), right.as_ref().to_path_buf()];
    let out_path = output.as_ref().to_path_buf();
    run_with_threads(opts.jobs, || {
        ensemble_diff_inner(&inputs, &out_path, op, opts)
    })
}

fn ensemble_diff_inner(
    inputs: &[PathBuf; 2],
    output: &Path,
    op: EnsembleBinaryOp,
    opts: &EnsembleOptions,
) -> Result<EnsembleReport> {
    let prep = prepare_ensemble(inputs, opts, 2, || {
        format!(
            "netcdfrust ensemble-diff --op {} {} {}",
            op.as_str(),
            path_basename(&inputs[0]),
            path_basename(&inputs[1])
        )
    })?;
    let mut tile_vals = vec![0.0_f64; prep.plan.max_tile_elems];
    let mut right_buf = vec![0.0_f64; prep.plan.max_tile_elems];
    let op_name = format!("ensemble_diff_{}", op.as_str());

    write_ensemble_output(
        inputs,
        output,
        opts,
        &op_name,
        prep,
        |plan, pool, tile_bytes, emit_tile| {
            let mut compute_tile = |pool: &mut InputPool<'_>,
                                    pv: &PreparedVar,
                                    origin: &[u64],
                                    box_shape: &[u64],
                                    left_out: &mut [f64]| {
                let elems = left_out.len();
                pool.with_file(0, |nc| {
                    read_decoded_tile_f64(nc, &pv.lv.rel_path, origin, box_shape, left_out)
                })?;
                pool.with_file(1, |nc| {
                    read_decoded_tile_f64(
                        nc,
                        &pv.lv.rel_path,
                        origin,
                        box_shape,
                        &mut right_buf[..elems],
                    )
                })?;
                for i in 0..elems {
                    left_out[i] = op.apply(left_out[i], right_buf[i]);
                }
                Ok(())
            };
            write_reduced_tiles(
                &plan.reduced,
                pool,
                &mut tile_vals,
                tile_bytes,
                &mut compute_tile,
                emit_tile,
            )
        },
    )
    .map(|(rep, _)| rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write_api::{write_dataset, WriteDatasetMode, WriteDatasetOptions, WriteVarInput};
    use netcdf_core::NcAttrValue;
    use tempfile::tempdir;

    fn make_packed_member(path: &Path, values: Vec<i16>, fill: i16, scale: f64, offset: f64) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let dims = vec![("x".to_string(), 2), ("y".to_string(), 3)];
        let vars = vec![WriteVarInput {
            name: "tas".to_string(),
            dim_names: vec!["x".to_string(), "y".to_string()],
            dtype: NcType::Short,
            shape: vec![2, 3],
            data_le: bytes,
            chunk_shape: Some(vec![1, 3]),
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: Some(fill.to_le_bytes().to_vec()),
            attributes: vec![
                NcAttribute {
                    name: "_FillValue".to_string(),
                    value: NcAttrValue::Shorts(vec![fill]),
                },
                NcAttribute {
                    name: "scale_factor".to_string(),
                    value: NcAttrValue::Doubles(vec![scale]),
                },
                NcAttribute {
                    name: "add_offset".to_string(),
                    value: NcAttrValue::Doubles(vec![offset]),
                },
            ],
            packing: None,
        }];
        let opts = WriteDatasetOptions {
            mode: WriteDatasetMode::Overwrite,
            format: NcWriteFormat::Nc4,
            ..WriteDatasetOptions::default()
        };
        write_dataset(path, &dims, &vars, &opts).unwrap();
    }

    #[test]
    fn streaming_ensemble_mean_and_diff_respect_cf_masking_and_streaming() {
        let dir = tempdir().unwrap();
        let f0 = dir.path().join("m0.nc");
        let f1 = dir.path().join("m1.nc");
        let f2 = dir.path().join("m2.nc");
        let fill = -9999i16;
        // Unpacked values: v * 0.1 + 270.0
        make_packed_member(&f0, vec![10, 20, fill, 40, 50, fill], fill, 0.1, 270.0);
        make_packed_member(&f1, vec![30, fill, fill, 60, 70, 80], fill, 0.1, 270.0);
        make_packed_member(&f2, vec![50, 40, fill, fill, 90, 100], fill, 0.1, 270.0);

        let mean_out = dir.path().join("mean.nc");
        let opts = EnsembleOptions {
            max_mem_bytes: Some(24),
            auto_stream: AutoStreamMode::Always,
            ..EnsembleOptions::default()
        };
        let rep = ensemble_mean(&[&f0, &f1, &f2], &mean_out, &opts).unwrap();
        assert_eq!(rep.input_count, 3);
        assert!(rep.variables[0].should_stream);
        assert!(rep.variables[0].slab_count >= 1);

        let nc_mean = NcFile::open(&mean_out).unwrap();
        let got = nc_mean.read_variable_unpacked_masked("tas").unwrap();
        let vals: Vec<f64> = got.iter().copied().collect();
        // Cell 0: (271, 273, 275) -> 273.0
        assert!((vals[0] - 273.0).abs() < 1e-12);
        // Cell 1: (272, NaN, 274) -> 273.0
        assert!((vals[1] - 273.0).abs() < 1e-12);
        // Cell 2: all missing -> NaN
        assert!(vals[2].is_nan());
        // Cell 3: (274, 276, NaN) -> 275.0
        assert!((vals[3] - 275.0).abs() < 1e-12);
        // Cell 4: (275, 277, 279) -> 277.0
        assert!((vals[4] - 277.0).abs() < 1e-12);
        // Cell 5: (NaN, 278, 280) -> 279.0
        assert!((vals[5] - 279.0).abs() < 1e-12);

        let diff_out = dir.path().join("diff.nc");
        let diff_rep =
            ensemble_diff(&f0, &mean_out, &diff_out, EnsembleBinaryOp::Subtract, &opts).unwrap();
        assert_eq!(diff_rep.operation, "ensemble_diff_sub");
        let nc_diff = NcFile::open(&diff_out).unwrap();
        let dvals: Vec<f64> = nc_diff
            .read_variable_unpacked_masked("tas")
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert!((dvals[0] - (-2.0)).abs() < 1e-12);
        assert!((dvals[1] - (-1.0)).abs() < 1e-12);
        assert!(dvals[2].is_nan());
        assert!((dvals[3] - (-1.0)).abs() < 1e-12);
        assert!((dvals[4] - (-2.0)).abs() < 1e-12);
        assert!(dvals[5].is_nan());
    }

    #[test]
    fn ensemble_rejects_mismatched_shapes_and_offline_fail_fast() {
        let dir = tempdir().unwrap();
        let f0 = dir.path().join("a.nc");
        let f1 = dir.path().join("b.nc");
        make_packed_member(&f0, vec![1, 2, 3, 4, 5, 6], -9999, 1.0, 0.0);

        // Create b.nc with shape (2, 2) instead of (2, 3).
        let bytes = [1i16, 2, 3, 4]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let vars = vec![WriteVarInput {
            name: "tas".to_string(),
            dim_names: vec!["x".to_string(), "y".to_string()],
            dtype: NcType::Short,
            shape: vec![2, 2],
            data_le: bytes,
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        }];
        write_dataset(
            &f1,
            &[("x".to_string(), 2), ("y".to_string(), 2)],
            &vars,
            &WriteDatasetOptions::default(),
        )
        .unwrap();

        let out = dir.path().join("bad.nc");
        let err = ensemble_mean(&[&f0, &f1], &out, &EnsembleOptions::default()).unwrap_err();
        assert!(matches!(err, OpsError::SchemaMismatch(_)));
        assert!(!out.exists());

        let offline_opts = EnsembleOptions {
            storage_medium: Some(StorageMedium::TapeOrOffline),
            offline_storage_policy: OfflineStoragePolicy::FailFast,
            ..EnsembleOptions::default()
        };
        let err_off = ensemble_mean(&[&f0], &out, &offline_opts).unwrap_err();
        assert!(matches!(err_off, OpsError::Planner(_)));
    }

    fn make_chunked_member_with_coord(
        path: &Path,
        rows: u64,
        cols: u64,
        chunk_rows: u64,
        values: Vec<i16>,
        fill: i16,
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut coord_bytes = Vec::with_capacity((rows as usize) * 8);
        for r in 0..rows {
            coord_bytes.extend_from_slice(&((r as f64) * 2.5).to_le_bytes());
        }
        let dims = vec![("x".to_string(), rows), ("y".to_string(), cols)];
        let vars = vec![
            WriteVarInput {
                name: "x".to_string(),
                dim_names: vec!["x".to_string()],
                dtype: NcType::Double,
                shape: vec![rows],
                data_le: coord_bytes,
                chunk_shape: None,
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: None,
                attributes: Vec::new(),
                packing: None,
            },
            WriteVarInput {
                name: "tas".to_string(),
                dim_names: vec!["x".to_string(), "y".to_string()],
                dtype: NcType::Short,
                shape: vec![rows, cols],
                data_le: bytes,
                chunk_shape: Some(vec![chunk_rows, cols]),
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: Some(fill.to_le_bytes().to_vec()),
                attributes: vec![
                    NcAttribute {
                        name: "_FillValue".to_string(),
                        value: NcAttrValue::Shorts(vec![fill]),
                    },
                    NcAttribute {
                        name: "scale_factor".to_string(),
                        value: NcAttrValue::Doubles(vec![0.25]),
                    },
                    NcAttribute {
                        name: "add_offset".to_string(),
                        value: NcAttrValue::Doubles(vec![200.0]),
                    },
                ],
                packing: None,
            },
        ];
        let opts = WriteDatasetOptions {
            mode: WriteDatasetMode::Overwrite,
            format: NcWriteFormat::Nc4,
            ..WriteDatasetOptions::default()
        };
        write_dataset(path, &dims, &vars, &opts).unwrap();
    }

    fn assert_f64_bit_parity(expected: &[f64], actual: &[f64]) {
        assert_eq!(expected.len(), actual.len());
        for (idx, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "index {idx}: expected NaN, got {a}");
            } else {
                assert_eq!(
                    e.to_bits(),
                    a.to_bits(),
                    "index {idx}: expected {e} ({:#x}), got {a} ({:#x})",
                    e.to_bits(),
                    a.to_bits()
                );
            }
        }
    }

    #[test]
    fn ensemble_mean_bounded_open_files_matches_cached_parity_and_limits_opens() {
        let dir = tempdir().unwrap();
        let fill = -9999i16;
        let rows = 18u64;
        let cols = 4u64;
        let num_files = 5usize;
        let mut inputs = Vec::with_capacity(num_files);

        for f in 0..num_files {
            let p = dir.path().join(format!("m{f}.nc"));
            let mut vals = Vec::with_capacity((rows * cols) as usize);
            for i in 0..((rows * cols) as usize) {
                if i == 5 {
                    vals.push(fill);
                } else if (i + f) % 7 == 0 {
                    vals.push(fill);
                } else {
                    vals.push(((i as i16) * 3) + ((f as i16) * 11));
                }
            }
            make_chunked_member_with_coord(&p, rows, cols, 3, vals, fill);
            inputs.push(p);
        }

        // Reference run with all handles cached.
        let cached_out = dir.path().join("mean_cached.nc");
        let cached_opts = EnsembleOptions {
            max_open_files: Some(16),
            max_mem_bytes: Some(256),
            auto_stream: AutoStreamMode::Always,
            ..EnsembleOptions::default()
        };
        let (cached_rep, cached_stats) =
            ensemble_mean_inner_with_stats(&inputs, &cached_out, &cached_opts, None).unwrap();
        let slab_count = cached_rep.variables[0].slab_count as usize;
        assert!(
            slab_count >= 4,
            "expected multiple tiles for test, got {slab_count}"
        );
        assert_eq!(cached_stats.open_count, num_files - 1);
        assert_eq!(cached_stats.peak_open_files, num_files);

        let nc_cached = NcFile::open(&cached_out).unwrap();
        let expected_tas: Vec<f64> = nc_cached
            .read_variable_unpacked_masked("tas")
            .unwrap()
            .iter()
            .copied()
            .collect();
        let expected_x: Vec<f64> = nc_cached
            .read_variable_unpacked_masked("x")
            .unwrap()
            .iter()
            .copied()
            .collect();

        // Bounded-open-files run (max_open_files == 2) grouping 3 tiles (36 elems) per pass.
        let grouped_out = dir.path().join("mean_grouped.nc");
        let grouped_opts = EnsembleOptions {
            max_open_files: Some(2),
            max_mem_bytes: Some(256),
            auto_stream: AutoStreamMode::Always,
            ..EnsembleOptions::default()
        };
        let (grouped_rep, grouped_stats) =
            ensemble_mean_inner_with_stats(&inputs, &grouped_out, &grouped_opts, Some(36)).unwrap();
        let grouped_slabs = grouped_rep.variables[0].slab_count as usize;
        assert!(grouped_slabs >= 4);
        assert!(grouped_stats.peak_open_files <= 2);
        // Opens must scale with pass count (< tile count) and never reopen inputs[0].
        assert_eq!(grouped_stats.open_count % (num_files - 1), 0);
        assert!(
            grouped_stats.open_count < grouped_slabs * (num_files - 1),
            "expected grouped opens ({}) < per-tile opens ({})",
            grouped_stats.open_count,
            grouped_slabs * (num_files - 1)
        );
        let nc_grouped = NcFile::open(&grouped_out).unwrap();
        let got_tas: Vec<f64> = nc_grouped
            .read_variable_unpacked_masked("tas")
            .unwrap()
            .iter()
            .copied()
            .collect();
        let got_x: Vec<f64> = nc_grouped
            .read_variable_unpacked_masked("x")
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_f64_bit_parity(&expected_tas, &got_tas);
        assert_f64_bit_parity(&expected_x, &got_x);

        // Strict max_open_files == 1 must NEVER pin first_nc (peak open files <= 1)
        // in both grouped and single-tile modes while preserving bit-for-bit parity.
        let one_fd_grouped_out = dir.path().join("mean_one_fd_grouped.nc");
        let one_fd_opts = EnsembleOptions {
            max_open_files: Some(1),
            max_mem_bytes: Some(256),
            auto_stream: AutoStreamMode::Always,
            ..EnsembleOptions::default()
        };
        let (_, one_fd_grouped_stats) =
            ensemble_mean_inner_with_stats(&inputs, &one_fd_grouped_out, &one_fd_opts, Some(36))
                .unwrap();
        assert_eq!(one_fd_grouped_stats.peak_open_files, 1);
        let nc_one_fd = NcFile::open(&one_fd_grouped_out).unwrap();
        let one_fd_tas: Vec<f64> = nc_one_fd
            .read_variable_unpacked_masked("tas")
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_f64_bit_parity(&expected_tas, &one_fd_tas);

        // Tight-memory run where budget fits only 1 tile falls back cleanly to single-tile
        // execution without exceeding max_open_files.
        let tight_out = dir.path().join("mean_tight.nc");
        let tight_opts = EnsembleOptions {
            max_open_files: Some(2),
            max_mem_bytes: Some(24),
            auto_stream: AutoStreamMode::Always,
            ..EnsembleOptions::default()
        };
        let (tight_rep, tight_stats) =
            ensemble_mean_inner_with_stats(&inputs, &tight_out, &tight_opts, None).unwrap();
        let tight_slabs = tight_rep.variables[0].slab_count as usize;
        assert_eq!(tight_stats.open_count, tight_slabs * (num_files - 1));
        assert!(tight_stats.peak_open_files <= 2);
        let nc_tight = NcFile::open(&tight_out).unwrap();
        let tight_tas: Vec<f64> = nc_tight
            .read_variable_unpacked_masked("tas")
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_f64_bit_parity(&expected_tas, &tight_tas);

        // Default max_mem_bytes: None uses PlannedSession::budget_bytes() (not single-tile peak_ws)
        // and tile_group_element_budget deducts both scratch and tile_bytes (16 bytes/tile-elem).
        let default_prep = prepare_ensemble(
            &inputs,
            &EnsembleOptions {
                max_mem_bytes: None,
                auto_stream: AutoStreamMode::Always,
                ..EnsembleOptions::default()
            },
            3,
            || "test".to_string(),
        )
        .unwrap();
        assert!(
            default_prep.plan.session_budget_bytes > default_prep.plan.peak_ws,
            "default session budget ({}) should exceed tiny single-tile peak_ws ({})",
            default_prep.plan.session_budget_bytes,
            default_prep.plan.peak_ws
        );
        // 12 elems/tile -> scratch (96 B) + tile_bytes (96 B) = 192 B fixed.
        // Budget 512 B -> (512 - 192) / 16 = 20 elems (< 24 elems for 2 tiles).
        assert_eq!(tile_group_element_budget(512, 12), 20);
        // Budget 576 B -> (576 - 192) / 16 = 24 elems (fits 2 tiles of 12 elems).
        assert_eq!(tile_group_element_budget(576, 12), 24);
        // Budget smaller than fixed scratch + tile_bytes clamps to 0.
        assert_eq!(tile_group_element_budget(128, 12), 0);
    }

    #[test]
    fn ensemble_mean_bounded_open_files_handles_scalars_empty_and_classic_format() {
        let dir = tempdir().unwrap();
        let num_files = 4usize;

        // 1. Classic format with 2D variable, 0-D scalar, and 1D coordinate.
        let mut classic_inputs = Vec::with_capacity(num_files);
        for f in 0..num_files {
            let p = dir.path().join(format!("classic_{f}.nc"));
            let grid_bytes: Vec<u8> = (0..32)
                .flat_map(|i| {
                    let v = if i == 3 {
                        f64::NAN
                    } else if i == 4 && f == 0 {
                        f64::INFINITY
                    } else {
                        (i as f64) + (f as f64) * 10.0
                    };
                    v.to_le_bytes()
                })
                .collect();
            let scalar_val: f64 = if f == 1 {
                f64::NAN
            } else {
                10.0 + (f as f64) * 5.0
            };
            let coord_bytes: Vec<u8> = (0..8).flat_map(|r| (r as f64).to_le_bytes()).collect();
            let dims = vec![("x".to_string(), 8), ("y".to_string(), 4)];
            let vars = vec![
                WriteVarInput {
                    name: "x".to_string(),
                    dim_names: vec!["x".to_string()],
                    dtype: NcType::Double,
                    shape: vec![8],
                    data_le: coord_bytes,
                    chunk_shape: None,
                    deflate_level: None,
                    shuffle: false,
                    fletcher32: false,
                    fill_value_le: None,
                    attributes: Vec::new(),
                    packing: None,
                },
                WriteVarInput {
                    name: "temp".to_string(),
                    dim_names: vec!["x".to_string(), "y".to_string()],
                    dtype: NcType::Double,
                    shape: vec![8, 4],
                    data_le: grid_bytes,
                    chunk_shape: None,
                    deflate_level: None,
                    shuffle: false,
                    fletcher32: false,
                    fill_value_le: None,
                    attributes: Vec::new(),
                    packing: None,
                },
                WriteVarInput {
                    name: "scalar_bias".to_string(),
                    dim_names: Vec::new(),
                    dtype: NcType::Double,
                    shape: Vec::new(),
                    data_le: scalar_val.to_le_bytes().to_vec(),
                    chunk_shape: None,
                    deflate_level: None,
                    shuffle: false,
                    fletcher32: false,
                    fill_value_le: None,
                    attributes: Vec::new(),
                    packing: None,
                },
            ];
            write_dataset(
                &p,
                &dims,
                &vars,
                &WriteDatasetOptions {
                    mode: WriteDatasetMode::Overwrite,
                    format: NcWriteFormat::Classic,
                    ..WriteDatasetOptions::default()
                },
            )
            .unwrap();
            classic_inputs.push(p);
        }

        let classic_cached_out = dir.path().join("classic_cached.nc");
        let classic_bounded_out = dir.path().join("classic_bounded.nc");
        let cached_opts = EnsembleOptions {
            max_open_files: Some(8),
            max_mem_bytes: Some(256),
            auto_stream: AutoStreamMode::Always,
            format: Some(NcWriteFormat::Classic),
            ..EnsembleOptions::default()
        };
        let bounded_opts = EnsembleOptions {
            max_open_files: Some(2),
            max_mem_bytes: Some(256),
            auto_stream: AutoStreamMode::Always,
            format: Some(NcWriteFormat::Classic),
            ..EnsembleOptions::default()
        };
        ensemble_mean(&classic_inputs, &classic_cached_out, &cached_opts).unwrap();
        let (_, bounded_stats) = ensemble_mean_inner_with_stats(
            &classic_inputs,
            &classic_bounded_out,
            &bounded_opts,
            Some(32),
        )
        .unwrap();
        assert_eq!(bounded_stats.open_count % (num_files - 1), 0);
        assert!(bounded_stats.peak_open_files <= 2);

        let nc_ref = NcFile::open(&classic_cached_out).unwrap();
        let nc_got = NcFile::open(&classic_bounded_out).unwrap();
        for var in ["temp", "scalar_bias", "x"] {
            let e: Vec<f64> = nc_ref
                .read_variable_unpacked_masked(var)
                .unwrap()
                .iter()
                .copied()
                .collect();
            let a: Vec<f64> = nc_got
                .read_variable_unpacked_masked(var)
                .unwrap()
                .iter()
                .copied()
                .collect();
            assert_f64_bit_parity(&e, &a);
        }

        // 2. NetCDF-4 with an empty dimension (slab_count == 0) alongside a scalar.
        let mut empty_inputs = Vec::with_capacity(num_files);
        for f in 0..num_files {
            let p = dir.path().join(format!("empty_{f}.nc"));
            let dims = vec![("empty_dim".to_string(), 0), ("y".to_string(), 3)];
            let vars = vec![
                WriteVarInput {
                    name: "empty_var".to_string(),
                    dim_names: vec!["empty_dim".to_string(), "y".to_string()],
                    dtype: NcType::Double,
                    shape: vec![0, 3],
                    data_le: Vec::new(),
                    chunk_shape: None,
                    deflate_level: None,
                    shuffle: false,
                    fletcher32: false,
                    fill_value_le: None,
                    attributes: Vec::new(),
                    packing: None,
                },
                WriteVarInput {
                    name: "scalar_only".to_string(),
                    dim_names: Vec::new(),
                    dtype: NcType::Double,
                    shape: Vec::new(),
                    data_le: ((f as f64) * 2.0).to_le_bytes().to_vec(),
                    chunk_shape: None,
                    deflate_level: None,
                    shuffle: false,
                    fletcher32: false,
                    fill_value_le: None,
                    attributes: Vec::new(),
                    packing: None,
                },
            ];
            write_dataset(
                &p,
                &dims,
                &vars,
                &WriteDatasetOptions {
                    mode: WriteDatasetMode::Overwrite,
                    format: NcWriteFormat::Nc4,
                    unlimited_dims: BTreeSet::from(["empty_dim".to_string()]),
                    ..WriteDatasetOptions::default()
                },
            )
            .unwrap();
            empty_inputs.push(p);
        }
        let empty_out = dir.path().join("empty_mean.nc");
        let empty_opts = EnsembleOptions {
            max_open_files: Some(2),
            auto_stream: AutoStreamMode::Always,
            ..EnsembleOptions::default()
        };
        let (empty_rep, empty_stats) =
            ensemble_mean_inner_with_stats(&empty_inputs, &empty_out, &empty_opts, None).unwrap();
        assert_eq!(empty_rep.variables[0].slab_count, 0);
        assert_eq!(empty_rep.variables[1].slab_count, 1);
        assert_eq!(empty_stats.open_count, num_files - 1);
        assert!(empty_stats.peak_open_files <= 2);
        let nc_empty = NcFile::open(&empty_out).unwrap();
        let scalar_got: Vec<f64> = nc_empty
            .read_variable_unpacked_masked("scalar_only")
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(scalar_got, vec![3.0]);
    }
}
