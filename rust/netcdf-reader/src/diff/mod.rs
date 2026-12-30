//! Fast chunk-parallel numerical and schema diff engine (`nccmp` / `ncdiff` parity).
//!
//! Compares two NetCDF files (Classic CDF-1/2/5 or NetCDF-4/HDF5) across
//! format, groups, dimensions, attributes, and variable payloads without
//! loading full arrays into RAM. Mismatched chunk layouts are streamed in
//! memory-bounded hyperslabs (in parallel via Rayon when the `rayon` feature
//! is enabled) with early exit support.

mod engine;
mod numeric;
mod report;
pub(crate) mod schema;

use std::path::Path;

use crate::error::Result;
use crate::types::NcFormat;
use crate::NcFile;

/// Default per-worker memory budget covering both left and right slab buffers.
pub const DEFAULT_SLAB_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum sample mismatch records retained per variable.
pub const DEFAULT_RECORD_SAMPLES: usize = 5;

/// Options controlling schema filtering, numeric tolerances, and streaming execution.
#[derive(Debug, Clone)]
pub struct DiffOptions {
    /// Compare groups, dimensions, variable metadata, and attributes (`nccmp -m`).
    pub compare_metadata: bool,
    /// Compare variable data payloads (`nccmp -d`).
    pub compare_data: bool,
    /// Compare container format kind (set `false` for `--ignore-format`).
    pub compare_format: bool,
    /// Compare global and group attributes (`nccmp -g`; set `false` to skip).
    pub compare_global_attrs: bool,
    /// Compare all attributes (set `false` for `nccmp -A`).
    pub compare_attrs: bool,
    /// Recursively descend into NetCDF-4 subgroups (`nccmp -G`).
    pub compare_groups: bool,
    /// Compare variable chunk shapes (opt-in metadata check).
    pub compare_chunking: bool,
    /// Glob patterns (`*`, `?`) of attribute names to ignore (e.g., `history`).
    pub ignore_attrs: Vec<String>,
    /// If non-empty, only compare variables matching at least one glob (`nccmp -v`).
    pub include_vars: Vec<String>,
    /// Exclude variables matching any glob (`nccmp -V`).
    pub exclude_vars: Vec<String>,
    /// Promote mismatched numeric dtypes to `f64` for data comparison (`nccmp -f`).
    pub force_dtype_compare: bool,
    /// Absolute tolerance for NumPy-style `|a - b| <= atol + rtol * |b|` (`nccmp -t`).
    pub atol: f64,
    /// Relative tolerance for NumPy-style `|a - b| <= atol + rtol * |b|` (`nccmp -T`).
    pub rtol: f64,
    /// Maximum allowed IEEE-754 ULP distance for `f32`/`f64` values.
    pub max_ulp: Option<u64>,
    /// Treat `NaN` in both files at the same position as equal (`nccmp -N`).
    pub equal_nan: bool,
    /// Distinguish differing `NaN` bit payloads when comparing floats bit-exactly.
    pub check_nan_payload: bool,
    /// Distinguish `-0.0` from `+0.0` in floating-point comparisons.
    pub check_signed_zero: bool,
    /// Track `_FillValue` / `missing_value` mask parity separately from finite deltas.
    pub check_fill_mask: bool,
    /// Stop comparing a variable after this many mismatches (`--max-diff N`).
    pub max_diffs_per_var: Option<usize>,
    /// Stop comparing the entire file pair after this many total mismatches.
    pub max_total_diffs: Option<usize>,
    /// Stop at the very first difference anywhere (`nccmp -q`).
    pub quiet: bool,
    /// Target memory budget (bytes) for one worker's left+right slab buffers.
    pub slab_budget_bytes: usize,
    /// Optional worker thread count for chunk-parallel comparison (`rayon` feature).
    pub num_threads: Option<usize>,
    /// Maximum sample mismatch entries retained per variable.
    pub record_samples: usize,
    /// Optional display label for the left input.
    pub left_label: Option<String>,
    /// Optional display label for the right input.
    pub right_label: Option<String>,
}

impl Default for DiffOptions {
    fn default() -> Self {
        Self {
            compare_metadata: true,
            compare_data: true,
            compare_format: true,
            compare_global_attrs: true,
            compare_attrs: true,
            compare_groups: true,
            compare_chunking: false,
            ignore_attrs: Vec::new(),
            include_vars: Vec::new(),
            exclude_vars: Vec::new(),
            force_dtype_compare: false,
            atol: 0.0,
            rtol: 0.0,
            max_ulp: None,
            equal_nan: true,
            check_nan_payload: false,
            check_signed_zero: false,
            check_fill_mask: true,
            max_diffs_per_var: None,
            max_total_diffs: None,
            quiet: false,
            slab_budget_bytes: DEFAULT_SLAB_BUDGET_BYTES,
            num_threads: None,
            record_samples: DEFAULT_RECORD_SAMPLES,
            left_label: None,
            right_label: None,
        }
    }
}

impl DiffOptions {
    /// Validate option ranges before running a comparison.
    pub fn validate(&self) -> Result<()> {
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(crate::Error::InvalidData(format!(
                "diff atol must be finite and >= 0, got {}",
                self.atol
            )));
        }
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(crate::Error::InvalidData(format!(
                "diff rtol must be finite and >= 0, got {}",
                self.rtol
            )));
        }
        if self.slab_budget_bytes == 0 {
            return Err(crate::Error::InvalidData(
                "diff slab_budget_bytes must be > 0".to_string(),
            ));
        }
        if self.num_threads == Some(0) {
            return Err(crate::Error::InvalidData(
                "diff num_threads must be >= 1 when specified".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn effective_max_diffs_per_var(&self) -> Option<usize> {
        if self.quiet {
            Some(1)
        } else {
            self.max_diffs_per_var
        }
    }

    pub(crate) fn effective_max_total_diffs(&self) -> Option<usize> {
        if self.quiet {
            Some(1)
        } else {
            self.max_total_diffs
        }
    }
}

/// Classification of a schema or structural difference between two NetCDF files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffKind {
    FormatMismatch,
    GroupMissingLeft,
    GroupMissingRight,
    DimensionMissingLeft,
    DimensionMissingRight,
    DimensionSizeMismatch,
    DimensionUnlimitedMismatch,
    VariableMissingLeft,
    VariableMissingRight,
    VariableRankMismatch,
    VariableShapeMismatch,
    VariableDimsMismatch,
    VariableDtypeMismatch,
    VariableChunkShapeMismatch,
    AttrMissingLeft,
    AttrMissingRight,
    AttrValueMismatch,
    UnsupportedComparison,
}

impl DiffKind {
    /// Stable snake_case identifier used in JSON and text reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FormatMismatch => "format_mismatch",
            Self::GroupMissingLeft => "group_missing_left",
            Self::GroupMissingRight => "group_missing_right",
            Self::DimensionMissingLeft => "dimension_missing_left",
            Self::DimensionMissingRight => "dimension_missing_right",
            Self::DimensionSizeMismatch => "dimension_size_mismatch",
            Self::DimensionUnlimitedMismatch => "dimension_unlimited_mismatch",
            Self::VariableMissingLeft => "variable_missing_left",
            Self::VariableMissingRight => "variable_missing_right",
            Self::VariableRankMismatch => "variable_rank_mismatch",
            Self::VariableShapeMismatch => "variable_shape_mismatch",
            Self::VariableDimsMismatch => "variable_dims_mismatch",
            Self::VariableDtypeMismatch => "variable_dtype_mismatch",
            Self::VariableChunkShapeMismatch => "variable_chunk_shape_mismatch",
            Self::AttrMissingLeft => "attr_missing_left",
            Self::AttrMissingRight => "attr_missing_right",
            Self::AttrValueMismatch => "attr_value_mismatch",
            Self::UnsupportedComparison => "unsupported_comparison",
        }
    }
}

/// One schema/metadata difference record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaDiffRecord {
    pub kind: DiffKind,
    pub path: String,
    pub detail: String,
    pub left: Option<String>,
    pub right: Option<String>,
}

/// Classification of an element-level value or mask mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MismatchReason {
    Value,
    NaNVsFinite,
    NaNVsNaN,
    NaNPayload,
    InfVsFinite,
    InfSign,
    SignedZero,
    FillMask,
    LengthMismatch,
}

impl MismatchReason {
    /// Stable snake_case identifier used in JSON and text reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Value => "value",
            Self::NaNVsFinite => "nan_vs_finite",
            Self::NaNVsNaN => "nan_vs_nan",
            Self::NaNPayload => "nan_payload",
            Self::InfVsFinite => "inf_vs_finite",
            Self::InfSign => "inf_sign",
            Self::SignedZero => "signed_zero",
            Self::FillMask => "fill_mask",
            Self::LengthMismatch => "length_mismatch",
        }
    }
}

/// Sample element-level mismatch recorded during slab comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffSample {
    pub index: Vec<u64>,
    pub left: String,
    pub right: String,
    pub abs_diff: Option<f64>,
    pub rel_diff: Option<f64>,
    pub ulp: Option<u64>,
    pub reason: MismatchReason,
}

/// Per-variable numerical and mask comparison statistics (`ncdiff` + `nccmp` parity).
#[derive(Debug, Clone, PartialEq)]
pub struct VariableDiffStats {
    pub name: String,
    pub left_dtype: String,
    pub right_dtype: String,
    pub shape: Vec<u64>,
    pub n_elements: u64,
    pub n_compared: u64,
    pub n_differing: u64,
    pub n_mask_mismatch: u64,
    pub n_fill_mismatch: u64,
    pub n_nan_mismatch: u64,
    pub n_inf_mismatch: u64,
    pub min_diff: Option<f64>,
    pub max_diff: Option<f64>,
    pub max_abs_diff: Option<f64>,
    pub max_rel_diff: Option<f64>,
    pub max_ulp: Option<u64>,
    pub mean_abs_diff: Option<f64>,
    pub rmse: Option<f64>,
    pub exact_int_max_abs: Option<u128>,
    pub worst_index: Option<Vec<u64>>,
    pub samples: Vec<DiffSample>,
    pub truncated: bool,
}

/// Complete structured report produced by [`compare_files`] or [`compare_paths`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiffReport {
    pub left_path: String,
    pub right_path: String,
    pub left_format: String,
    pub right_format: String,
    pub schema_diffs: Vec<SchemaDiffRecord>,
    pub variable_diffs: Vec<VariableDiffStats>,
    pub identical: bool,
    pub truncated: bool,
}

impl DiffReport {
    /// CI exit code: `0` when identical within tolerances, `1` when differences exist.
    pub fn exit_code(&self) -> i32 {
        if self.identical {
            0
        } else {
            1
        }
    }
}

pub(crate) fn format_label(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "CLASSIC",
        NcFormat::Offset64 => "OFFSET64",
        NcFormat::Cdf5 => "CDF5",
        NcFormat::Nc4 => "NETCDF4",
        NcFormat::Nc4Classic => "NETCDF4_CLASSIC",
        NcFormat::Hdf4 => "HDF4",
    }
}

/// Compare two already-opened NetCDF files according to `opts`.
pub fn compare_files(left: &NcFile, right: &NcFile, opts: &DiffOptions) -> Result<DiffReport> {
    opts.validate()?;
    let (schema_diffs, matched_vars) = schema::diff_schema(left, right, opts)?;
    let mut variable_diffs = Vec::new();
    let mut truncated = false;
    let mut total_diffs_seen: u64 = 0;

    if opts.compare_data {
        #[cfg(feature = "rayon")]
        let pool = match opts.num_threads {
            Some(n) if n > 1 => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .map_err(|e| {
                        crate::Error::InvalidData(format!("failed to build rayon pool: {e}"))
                    })?,
            ),
            _ => None,
        };
        let global_limit = opts.effective_max_total_diffs();
        let schema_already_differs = !schema_diffs.is_empty();
        if opts.quiet && schema_already_differs {
            truncated = true;
        } else {
            for matched in &matched_vars {
                if let Some(limit) = global_limit {
                    if usize::try_from(total_diffs_seen).unwrap_or(usize::MAX) >= limit {
                        truncated = true;
                        break;
                    }
                }
                if !matched.data_comparable {
                    continue;
                }
                let remaining_global = global_limit.map(|limit| {
                    limit.saturating_sub(usize::try_from(total_diffs_seen).unwrap_or(usize::MAX))
                });
                let stats = engine::compare_variable(
                    left,
                    right,
                    matched,
                    opts,
                    remaining_global,
                    #[cfg(feature = "rayon")]
                    pool.as_ref(),
                )?;
                total_diffs_seen = total_diffs_seen.saturating_add(stats.n_differing);
                if stats.truncated {
                    truncated = true;
                }
                variable_diffs.push(stats);
                if opts.quiet && total_diffs_seen > 0 {
                    truncated = true;
                    break;
                }
            }
        }
    }

    let identical = schema_diffs.is_empty() && variable_diffs.iter().all(|v| v.n_differing == 0);
    Ok(DiffReport {
        left_path: opts
            .left_label
            .clone()
            .unwrap_or_else(|| "<left>".to_string()),
        right_path: opts
            .right_label
            .clone()
            .unwrap_or_else(|| "<right>".to_string()),
        left_format: format_label(left.format()).to_string(),
        right_format: format_label(right.format()).to_string(),
        schema_diffs,
        variable_diffs,
        identical,
        truncated,
    })
}

/// Open two NetCDF files from disk using `make_open_opts` and compare them according to `opts`.
pub fn compare_paths_with_options(
    left_path: impl AsRef<Path>,
    right_path: impl AsRef<Path>,
    opts: &DiffOptions,
    make_open_opts: impl Fn() -> crate::NcOpenOptions,
) -> Result<DiffReport> {
    let left_p = left_path.as_ref();
    let right_p = right_path.as_ref();
    let left = NcFile::open_with_options(left_p, make_open_opts())?;
    let right = NcFile::open_with_options(right_p, make_open_opts())?;
    let mut resolved = opts.clone();
    if resolved.left_label.is_none() {
        resolved.left_label = Some(left_p.display().to_string());
    }
    if resolved.right_label.is_none() {
        resolved.right_label = Some(right_p.display().to_string());
    }
    compare_files(&left, &right, &resolved)
}

/// Open two NetCDF files from disk and compare them according to `opts`.
pub fn compare_paths(
    left_path: impl AsRef<Path>,
    right_path: impl AsRef<Path>,
    opts: &DiffOptions,
) -> Result<DiffReport> {
    compare_paths_with_options(left_path, right_path, opts, crate::NcOpenOptions::default)
}
