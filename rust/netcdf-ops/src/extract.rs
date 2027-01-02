//! Chunk-pruning sparse extraction: station time series (`extract_points`),
//! storm/ship trajectories (`extract_trajectory`) and regional mask reductions
//! (`extract_mask`).
//!
//! Every extraction is lowered to *taps* (weighted single-cell reads) that are
//! grouped by the physical HDF5 chunk they fall into. Only the bounding box of
//! each chunk group is read, tiled by a `netcdf-planner` wavefront plan that
//! stays inside the memory budget, so chunks that contain no requested cell are
//! never read or decompressed. Groups are visited in ascending on-disk chunk
//! offset, and all reads are strictly sequential, which is the required access
//! pattern for rotational disks and tape/offline media (the configured
//! [`OfflineStoragePolicy`] is applied when the file is opened).
//!
//! Interpolation weights are computed in `f64` and accumulated tap by tap, so
//! `Nearest` is bit-exact and `Bilinear` matches `scipy`/`xarray` multilinear
//! interpolation to double-precision rounding.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use hdf5_core::{ByteOrder, FilterDescription};
use hdf5_reader::{FilterRegistry, ManifestLayout};
use netcdf_core::json::JsonWriter;
use netcdf_core::{NcType, NcVariable};
use netcdf_planner::{
    AutoStreamMode, OfflineStoragePolicy, PlannedSession, ResourceBudget, StorageMedium,
};
use netcdf_reader::masked::MaskParams;
use netcdf_reader::unpack::{SignParams, UnpackDtype, UnpackParams};
use netcdf_reader::{NcFile, NcOpenOptions};

use crate::common::{resolve_h5_dataset, slice_for_box};
use crate::telemetry::{
    decode_and_time_filters, enter_phase, enter_variable, open_profiled_nc, IoPhase, IoTelemetry,
};
use crate::{OpenLimits, OpsError, Result};

/// Interpolation applied to the spatial (and, for trajectories, temporal) axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExtractMethod {
    /// Take the closest grid cell (ties resolve to the lower index).
    #[default]
    Nearest,
    /// Multilinear interpolation over the bracketing cells.
    Bilinear,
}

impl ExtractMethod {
    /// Parse `"nearest"` or `"bilinear"` (case-insensitive, `"linear"` accepted).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nearest" => Ok(Self::Nearest),
            "bilinear" | "linear" => Ok(Self::Bilinear),
            other => Err(OpsError::InvalidOption(format!(
                "unsupported extract method '{other}'; expected 'nearest' or 'bilinear'"
            ))),
        }
    }

    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Bilinear => "bilinear",
        }
    }
}

/// Reduction applied across the selected cells of [`extract_mask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaskReduce {
    /// Arithmetic mean of finite cells.
    #[default]
    Mean,
    /// Sum of finite cells.
    Sum,
    /// Minimum of finite cells.
    Min,
    /// Maximum of finite cells.
    Max,
}

impl MaskReduce {
    /// Parse `"mean"`, `"sum"`, `"min"` or `"max"`.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mean" | "avg" => Ok(Self::Mean),
            "sum" => Ok(Self::Sum),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            other => Err(OpsError::InvalidOption(format!(
                "unsupported mask reduction '{other}'; expected 'mean', 'sum', 'min', or 'max'"
            ))),
        }
    }

    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
        }
    }
}

/// Behaviour for query locations outside the coordinate range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutOfBounds {
    /// Return `NaN` for the query.
    #[default]
    Nan,
    /// Fail the extraction with an error.
    Error,
}

impl OutOfBounds {
    /// Parse `"nan"` or `"error"`.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "nan" => Ok(Self::Nan),
            "error" | "raise" => Ok(Self::Error),
            other => Err(OpsError::InvalidOption(format!(
                "unsupported out_of_bounds policy '{other}'; expected 'nan' or 'error'"
            ))),
        }
    }

    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nan => "nan",
            Self::Error => "error",
        }
    }
}

/// Typed configuration for [`extract_points`], [`extract_trajectory`] and
/// [`extract_mask`]. Every tunable lives here; nothing is hardcoded in the
/// extraction kernels.
#[derive(Debug, Clone)]
pub struct ExtractConfig {
    /// Variable path to read (for example `t2m` or `group/t2m`).
    pub variable: String,
    /// Spatial (and trajectory temporal) interpolation method.
    pub method: ExtractMethod,
    /// Longitude-like (`X`) dimension; auto-detected from CF metadata when `None`.
    pub x_dim: Option<String>,
    /// Latitude-like (`Y`) dimension; auto-detected from CF metadata when `None`.
    pub y_dim: Option<String>,
    /// Time dimension; auto-detected from CF metadata when `None`.
    pub time_dim: Option<String>,
    /// Fixed index for every dimension that is not `X`, `Y` or time.
    pub fixed_indices: BTreeMap<String, u64>,
    /// Longitude wrap period (degrees); applies only to degree-valued `X` axes
    /// with global coverage. `None` disables wrapping.
    pub lon_wrap_period: Option<f64>,
    /// Maximum `seam_gap / max_grid_step` ratio allowed to classify a longitude
    /// axis as globally periodic (prevents regional grids from wrapping across
    /// empty space).
    pub lon_wrap_max_gap_ratio: f64,
    /// Maximum accepted `|query - cell|` for `Nearest` spatial lookups (axis units).
    pub nearest_tolerance: Option<f64>,
    /// Maximum accepted `|query - step|` for `Nearest` trajectory time lookups (axis units).
    pub time_tolerance: Option<f64>,
    /// Policy for query locations outside the grid.
    pub out_of_bounds: OutOfBounds,
    /// Reduction used by [`extract_mask`].
    pub mask_reduce: MaskReduce,
    /// Mask netCDF default fill values in addition to `_FillValue`/`missing_value`.
    pub mask_default_fill: bool,
    /// Explicit working-memory ceiling in bytes enforced via `netcdf-planner`.
    pub max_mem_bytes: Option<u128>,
    /// Streaming auto-selection policy for the tile wavefront.
    pub auto_stream: AutoStreamMode,
    /// Storage-medium policy for `TapeOrOffline` sources.
    pub offline_storage_policy: OfflineStoragePolicy,
    /// Optional explicit storage-medium classification override.
    pub storage_medium: Option<StorageMedium>,
    /// Chunk-cache byte budget for the open input.
    pub chunk_cache_bytes: usize,
    /// Chunk-cache hash slot hint for the open input.
    pub chunk_cache_slots: usize,
    /// Walk the HDF5 chunk index to report planned/pruned chunk accounting.
    pub collect_chunk_plan: bool,
    /// Attribute storage reads through [`IoTelemetry`] and report byte counters.
    pub profile_io: bool,
    /// Security and resource limits forwarded to `netcdf-reader`.
    pub open_limits: OpenLimits,
}

impl ExtractConfig {
    /// Build a configuration for `variable` with reader/planner defaults.
    pub fn new(variable: impl Into<String>) -> Self {
        let reader_defaults = NcOpenOptions::default();
        Self {
            variable: variable.into(),
            method: ExtractMethod::default(),
            x_dim: None,
            y_dim: None,
            time_dim: None,
            fixed_indices: BTreeMap::new(),
            lon_wrap_period: Some(360.0),
            lon_wrap_max_gap_ratio: 1.5,
            nearest_tolerance: None,
            time_tolerance: None,
            out_of_bounds: OutOfBounds::default(),
            mask_reduce: MaskReduce::default(),
            mask_default_fill: false,
            max_mem_bytes: None,
            auto_stream: AutoStreamMode::Auto,
            offline_storage_policy: OfflineStoragePolicy::Sequential,
            storage_medium: None,
            chunk_cache_bytes: reader_defaults.chunk_cache_bytes,
            chunk_cache_slots: reader_defaults.chunk_cache_slots,
            collect_chunk_plan: true,
            profile_io: false,
            open_limits: OpenLimits::default(),
        }
    }

    fn validate(&self) -> Result<()> {
        if self.variable.trim_matches('/').is_empty() {
            return Err(OpsError::InvalidOption(
                "extract variable name cannot be empty".into(),
            ));
        }
        for (name, val) in [
            ("nearest_tolerance", self.nearest_tolerance),
            ("time_tolerance", self.time_tolerance),
        ] {
            if let Some(v) = val {
                if !v.is_finite() || v < 0.0 {
                    return Err(OpsError::InvalidOption(format!(
                        "{name} must be finite and >= 0, got {v}"
                    )));
                }
            }
        }
        if let Some(p) = self.lon_wrap_period {
            if !p.is_finite() || p <= 0.0 {
                return Err(OpsError::InvalidOption(format!(
                    "lon_wrap_period must be finite and > 0, got {p}"
                )));
            }
        }
        if !self.lon_wrap_max_gap_ratio.is_finite() || self.lon_wrap_max_gap_ratio <= 0.0 {
            return Err(OpsError::InvalidOption(format!(
                "lon_wrap_max_gap_ratio must be finite and > 0, got {}",
                self.lon_wrap_max_gap_ratio
            )));
        }
        if self.max_mem_bytes == Some(0) {
            return Err(OpsError::InvalidOption(
                "max_mem_bytes must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Aggregated storage-layer byte and decompression counters (only when `profile_io` is enabled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExtractIoSummary {
    pub read_ops: u64,
    pub metadata_bytes: u64,
    pub index_bytes: u64,
    pub payload_bytes: u64,
    pub fetched_bytes: u64,
    pub chunks_decoded: u64,
    pub decoded_bytes: u64,
}

/// Per-file execution report with chunk-pruning accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractReport {
    pub kind: String,
    pub variable: String,
    pub method: String,
    pub storage_medium: String,
    pub n_queries: usize,
    pub n_time: usize,
    pub chunked: bool,
    pub chunk_shape: Option<Vec<u64>>,
    pub total_chunks: Option<u64>,
    pub planned_chunks: u64,
    pub pruned_chunks: Option<u64>,
    pub planned_stored_bytes: Option<u64>,
    pub total_stored_bytes: Option<u64>,
    pub boxes_read: u64,
    pub elements_read: u64,
    pub peak_buffer_bytes: u128,
    pub budget_bytes: u128,
    pub io: Option<ExtractIoSummary>,
    pub warnings: Vec<String>,
}

impl ExtractReport {
    /// Serialize this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(512);
        jw.ch('{');
        let mut first = true;
        jw.kv_str(&mut first, "kind", &self.kind);
        jw.kv_str(&mut first, "variable", &self.variable);
        jw.kv_str(&mut first, "method", &self.method);
        jw.kv_str(&mut first, "storage_medium", &self.storage_medium);
        jw.kv_usize(&mut first, "n_queries", self.n_queries);
        jw.kv_usize(&mut first, "n_time", self.n_time);
        jw.kv_bool(&mut first, "chunked", self.chunked);
        jw.kv_opt_u64_slice(&mut first, "chunk_shape", self.chunk_shape.as_deref());
        jw.kv_opt_u64(&mut first, "total_chunks", self.total_chunks);
        jw.kv_u64(&mut first, "planned_chunks", self.planned_chunks);
        jw.kv_opt_u64(&mut first, "pruned_chunks", self.pruned_chunks);
        jw.kv_opt_u64(
            &mut first,
            "planned_stored_bytes",
            self.planned_stored_bytes,
        );
        jw.kv_opt_u64(&mut first, "total_stored_bytes", self.total_stored_bytes);
        jw.kv_u64(&mut first, "boxes_read", self.boxes_read);
        jw.kv_u64(&mut first, "elements_read", self.elements_read);
        jw.kv_u128(&mut first, "peak_buffer_bytes", self.peak_buffer_bytes);
        jw.kv_u128(&mut first, "budget_bytes", self.budget_bytes);
        jw.key(&mut first, "io");
        match &self.io {
            Some(io) => {
                jw.ch('{');
                let mut f = true;
                jw.kv_u64(&mut f, "read_ops", io.read_ops);
                jw.kv_u64(&mut f, "metadata_bytes", io.metadata_bytes);
                jw.kv_u64(&mut f, "index_bytes", io.index_bytes);
                jw.kv_u64(&mut f, "payload_bytes", io.payload_bytes);
                jw.kv_u64(&mut f, "fetched_bytes", io.fetched_bytes);
                jw.kv_u64(&mut f, "chunks_decoded", io.chunks_decoded);
                jw.kv_u64(&mut f, "decoded_bytes", io.decoded_bytes);
                jw.ch('}');
            }
            None => jw.raw("null"),
        }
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

/// Result of one per-file extraction.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractOutput {
    /// Number of time rows in `values` (`1` for trajectories and files without a time axis).
    pub n_time: usize,
    /// Number of query columns (`1` for [`extract_mask`]).
    pub n_query: usize,
    /// Time coordinate values of this file (`None` for trajectories or timeless variables).
    pub times: Option<Vec<f64>>,
    /// `units` attribute of the time coordinate, when present.
    pub time_units: Option<String>,
    /// `calendar` attribute of the time coordinate, when present.
    pub time_calendar: Option<String>,
    /// Row-major `[n_time][n_query]` values (`NaN` for missing or out-of-bounds queries).
    pub values: Vec<f64>,
    /// Trajectory vertices answered by this file (`None` for points and masks).
    pub handled: Option<Vec<bool>>,
    /// Number of mask cells reduced (`0` for points and trajectories).
    pub mask_cells: u64,
    pub report: ExtractReport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AxisKind {
    X,
    Y,
    T,
}

fn attr_string(var: &NcVariable, name: &str) -> Option<String> {
    var.attribute(name).and_then(|a| a.value.as_string())
}

fn classify_axis(coord: Option<&NcVariable>) -> Option<AxisKind> {
    let v = coord?;
    if let Some(axis) = attr_string(v, "axis") {
        match axis.trim().to_ascii_uppercase().as_str() {
            "X" => return Some(AxisKind::X),
            "Y" => return Some(AxisKind::Y),
            "T" => return Some(AxisKind::T),
            _ => {}
        }
    }
    if let Some(sn) = attr_string(v, "standard_name") {
        match sn.trim().to_ascii_lowercase().as_str() {
            "longitude" => return Some(AxisKind::X),
            "latitude" => return Some(AxisKind::Y),
            "time" => return Some(AxisKind::T),
            _ => {}
        }
    }
    if let Some(units) = attr_string(v, "units") {
        let u = units.trim().to_ascii_lowercase();
        if matches!(
            u.as_str(),
            "degrees_east" | "degree_east" | "degree_e" | "degrees_e" | "degreee" | "degreese"
        ) {
            return Some(AxisKind::X);
        }
        if matches!(
            u.as_str(),
            "degrees_north" | "degree_north" | "degree_n" | "degrees_n" | "degreen" | "degreesn"
        ) {
            return Some(AxisKind::Y);
        }
        if u.contains(" since ") {
            return Some(AxisKind::T);
        }
    }
    None
}

fn coord_lookup<'a>(nc: &'a NcFile, var_path: &str, dim: &str) -> Option<(String, &'a NcVariable)> {
    let mut candidates = Vec::with_capacity(2);
    if let Some((group, _)) = var_path.rsplit_once('/') {
        if !group.is_empty() {
            candidates.push(format!("{group}/{dim}"));
        }
    }
    candidates.push(dim.to_string());
    for cand in candidates {
        if let Ok(v) = nc.variable(&cand) {
            return Some((cand, v));
        }
    }
    None
}

/// One monotonic 1-D coordinate axis with nearest/bracket lookup.
#[derive(Debug, Clone)]
struct AxisCoord {
    pos: usize,
    values: Vec<f64>,
    ascending: bool,
    wrap_period: Option<f64>,
}

impl AxisCoord {
    fn new(
        pos: usize,
        name: &str,
        values: Vec<f64>,
        wrap_period: Option<f64>,
        wrap_max_gap_ratio: f64,
    ) -> Result<Self> {
        if values.is_empty() {
            return Err(OpsError::InvalidOption(format!(
                "coordinate '{name}' is empty"
            )));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(OpsError::InvalidOption(format!(
                "coordinate '{name}' contains non-finite values"
            )));
        }
        let ascending = values.len() < 2 || values[1] > values[0];
        let mono = values
            .windows(2)
            .all(|w| if ascending { w[1] > w[0] } else { w[1] < w[0] });
        if !mono {
            return Err(OpsError::InvalidOption(format!(
                "coordinate '{name}' must be strictly monotonic"
            )));
        }
        let mut axis = Self {
            pos,
            values,
            ascending,
            wrap_period: None,
        };
        if let Some(p) = wrap_period {
            let n = axis.n();
            if n >= 2 {
                let span = axis.asc(n - 1) - axis.asc(0);
                if span > 0.0 && span < p {
                    let seam_gap = p - span;
                    let max_step = (0..n - 1)
                        .map(|i| axis.asc(i + 1) - axis.asc(i))
                        .fold(0.0_f64, f64::max);
                    if seam_gap <= max_step * wrap_max_gap_ratio {
                        axis.wrap_period = Some(p);
                    }
                }
            }
        }
        Ok(axis)
    }

    fn n(&self) -> usize {
        self.values.len()
    }

    fn len(&self) -> u64 {
        self.values.len() as u64
    }

    fn asc(&self, j: usize) -> f64 {
        if self.ascending {
            self.values[j]
        } else {
            self.values[self.values.len() - 1 - j]
        }
    }

    fn raw(&self, j: usize) -> u64 {
        if self.ascending {
            j as u64
        } else {
            (self.values.len() - 1 - j) as u64
        }
    }

    fn count_where(&self, pred: impl Fn(f64) -> bool) -> usize {
        let (mut lo, mut hi) = (0usize, self.n());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.asc(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn normalize(&self, q: f64) -> f64 {
        match self.wrap_period {
            Some(p) => {
                let lo = self.asc(0);
                lo + (q - lo).rem_euclid(p)
            }
            None => q,
        }
    }

    fn nearest(&self, q: f64, tol: Option<f64>) -> Option<u64> {
        if !q.is_finite() {
            return None;
        }
        let q = self.normalize(q);
        let n = self.n();
        let j = self.count_where(|v| v < q);
        let mut best: Option<(f64, u64)> = None;
        let mut consider = |dist: f64, raw: u64| {
            let replace = match best {
                None => true,
                Some((bd, br)) => dist < bd || (dist == bd && raw < br),
            };
            if replace {
                best = Some((dist, raw));
            }
        };
        if j > 0 {
            consider(q - self.asc(j - 1), self.raw(j - 1));
        }
        if j < n {
            consider(self.asc(j) - q, self.raw(j));
        }
        if let Some(p) = self.wrap_period {
            if j == n {
                consider(self.asc(0) + p - q, self.raw(0));
            }
        }
        let (dist, raw) = best?;
        if tol.is_some_and(|t| dist > t) {
            return None;
        }
        Some(raw)
    }

    /// Return `(raw_lo, raw_hi, frac)` where `frac` is the weight on `raw_hi`.
    fn bracket(&self, q: f64) -> Option<(u64, u64, f64)> {
        if !q.is_finite() {
            return None;
        }
        let q = self.normalize(q);
        let n = self.n();
        let j = self.count_where(|v| v <= q);
        if j == 0 {
            return None;
        }
        if j == n {
            let last = self.asc(n - 1);
            if q == last {
                return Some((self.raw(n - 1), self.raw(n - 1), 0.0));
            }
            if let Some(p) = self.wrap_period {
                let first = self.asc(0) + p;
                return Some((self.raw(n - 1), self.raw(0), (q - last) / (first - last)));
            }
            return None;
        }
        let a = self.asc(j - 1);
        let b = self.asc(j);
        Some((self.raw(j - 1), self.raw(j), (q - a) / (b - a)))
    }
}

#[derive(Debug, Clone)]
struct VarAxes {
    ndim: usize,
    t: Option<AxisCoord>,
    y: AxisCoord,
    x: AxisCoord,
    fixed: Vec<(usize, u64)>,
    time_units: Option<String>,
    time_calendar: Option<String>,
}

impl VarAxes {
    fn t_len(&self) -> u64 {
        self.t.as_ref().map_or(1, AxisCoord::len)
    }
}

fn read_axis_values(nc: &NcFile, path: &str, dim: &str) -> Result<Vec<f64>> {
    let arr = nc.read_variable_unpacked_masked(path)?;
    let vals: Vec<f64> = arr.iter().copied().collect();
    if vals.len() as u64 != nc.variable(path)?.shape().first().copied().unwrap_or(0) {
        return Err(OpsError::InvalidOption(format!(
            "coordinate '{dim}' must be one-dimensional"
        )));
    }
    Ok(vals)
}

fn resolve_axes(
    nc: &NcFile,
    var_path: &str,
    var: &NcVariable,
    cfg: &ExtractConfig,
) -> Result<VarAxes> {
    let dims = var.dimensions();
    let ndim = dims.len();
    let mut kinds: Vec<Option<AxisKind>> = Vec::with_capacity(ndim);
    for d in dims {
        let coord = coord_lookup(nc, var_path, &d.name);
        kinds.push(classify_axis(coord.as_ref().map(|(_, v)| *v)));
    }
    for (kind, explicit) in [
        (AxisKind::X, cfg.x_dim.as_deref()),
        (AxisKind::Y, cfg.y_dim.as_deref()),
        (AxisKind::T, cfg.time_dim.as_deref()),
    ] {
        let Some(name) = explicit else { continue };
        if !dims.iter().any(|d| d.name == name) {
            return Err(OpsError::InvalidOption(format!(
                "dimension '{name}' not found on variable '{var_path}'"
            )));
        }
        for (pos, d) in dims.iter().enumerate() {
            if d.name == name {
                kinds[pos] = Some(kind);
            } else if kinds[pos] == Some(kind) {
                kinds[pos] = None;
            }
        }
    }
    let positions = |kind: AxisKind| -> Vec<usize> {
        kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == Some(kind))
            .map(|(i, _)| i)
            .collect()
    };
    let dim_names: Vec<&str> = dims.iter().map(|d| d.name.as_str()).collect();
    let single = |kind: AxisKind, label: &str| -> Result<usize> {
        let pos = positions(kind);
        match pos.as_slice() {
            [p] => Ok(*p),
            [] => Err(OpsError::InvalidOption(format!(
                "could not identify the {label} dimension of '{var_path}' (dims {dim_names:?}); \
                 set it explicitly or add CF axis/standard_name/units to its coordinate"
            ))),
            _ => Err(OpsError::InvalidOption(format!(
                "ambiguous {label} dimension of '{var_path}' (dims {dim_names:?}); set it explicitly"
            ))),
        }
    };
    let x_pos = single(AxisKind::X, "longitude (X)")?;
    let y_pos = single(AxisKind::Y, "latitude (Y)")?;
    let t_positions = positions(AxisKind::T);
    if t_positions.len() > 1 {
        return Err(OpsError::InvalidOption(format!(
            "ambiguous time dimension of '{var_path}' (dims {dim_names:?}); set it explicitly"
        )));
    }

    let load =
        |pos: usize, wrap: Option<f64>| -> Result<(AxisCoord, Option<String>, Option<String>)> {
            let name = &dims[pos].name;
            let (cpath, cvar) = coord_lookup(nc, var_path, name).ok_or_else(|| {
                OpsError::InvalidOption(format!(
                    "dimension '{name}' of '{var_path}' has no 1-D coordinate variable"
                ))
            })?;
            if cvar.dimensions().len() != 1 {
                return Err(OpsError::InvalidOption(format!(
                "coordinate '{name}' must be one-dimensional (curvilinear grids are unsupported)"
            )));
            }
            let vals = read_axis_values(nc, &cpath, name)?;
            let units = attr_string(cvar, "units");
            let calendar = attr_string(cvar, "calendar");
            let eff_wrap = wrap.filter(|_| {
                units
                    .as_deref()
                    .is_some_and(|u| u.trim().to_ascii_lowercase().starts_with("degree"))
            });
            Ok((
                AxisCoord::new(pos, name, vals, eff_wrap, cfg.lon_wrap_max_gap_ratio)?,
                units,
                calendar,
            ))
        };
    let (x, _, _) = load(x_pos, cfg.lon_wrap_period)?;
    let (y, _, _) = load(y_pos, None)?;
    let (t, time_units, time_calendar) = match t_positions.first() {
        Some(&p) => {
            let (axis, u, c) = load(p, None)?;
            (Some(axis), u, c)
        }
        None => (None, None, None),
    };

    let mut fixed = Vec::new();
    for (pos, d) in dims.iter().enumerate() {
        if pos == x_pos || pos == y_pos || t_positions.first() == Some(&pos) {
            continue;
        }
        let idx = match cfg.fixed_indices.get(&d.name) {
            Some(&i) => i,
            None if d.size == 1 => 0,
            None => {
                return Err(OpsError::InvalidOption(format!(
                    "dimension '{}' of '{var_path}' has size {}; fix it with fixed_indices",
                    d.name, d.size
                )))
            }
        };
        if idx >= d.size {
            return Err(OpsError::InvalidOption(format!(
                "fixed index {idx} is out of range for dimension '{}' of size {}",
                d.name, d.size
            )));
        }
        fixed.push((pos, idx));
    }
    for name in cfg.fixed_indices.keys() {
        if !dims.iter().any(|d| &d.name == name) {
            return Err(OpsError::InvalidOption(format!(
                "fixed_indices names unknown dimension '{name}'"
            )));
        }
    }
    Ok(VarAxes {
        ndim,
        t,
        y,
        x,
        fixed,
        time_units,
        time_calendar,
    })
}

/// Direct HDF5 chunk metadata enabling zero-index-reread chunk decoding.
#[derive(Debug, Clone)]
struct DirectChunkInfo {
    dtype: NcType,
    byte_order: ByteOrder,
    element_size: usize,
    filters: Vec<FilterDescription>,
    fill_value: Option<Vec<u8>>,
    sign: Option<SignParams>,
    mask: Option<MaskParams>,
    unpack: Option<UnpackParams>,
}

/// HDF5 chunk geometry and optional chunk-index accounting for one variable.
#[derive(Debug, Default)]
struct ChunkGeom {
    chunk_shape: Option<Vec<u64>>,
    index: Option<HashMap<Vec<u64>, (u64, u64, u32)>>,
    direct: Option<DirectChunkInfo>,
    total_chunks: u64,
    total_bytes: u64,
}

fn is_direct_numeric_type(dtype: &NcType) -> bool {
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

fn decode_scalar_f64(raw: &[u8], dtype: &NcType, bo: ByteOrder) -> Option<f64> {
    let le = matches!(bo, ByteOrder::LittleEndian);
    match dtype {
        NcType::Byte => raw.first().map(|&b| f64::from(b as i8)),
        NcType::UByte => raw.first().map(|&b| f64::from(b)),
        NcType::Short => {
            let b: [u8; 2] = raw.try_into().ok()?;
            Some(f64::from(if le {
                i16::from_le_bytes(b)
            } else {
                i16::from_be_bytes(b)
            }))
        }
        NcType::UShort => {
            let b: [u8; 2] = raw.try_into().ok()?;
            Some(f64::from(if le {
                u16::from_le_bytes(b)
            } else {
                u16::from_be_bytes(b)
            }))
        }
        NcType::Int => {
            let b: [u8; 4] = raw.try_into().ok()?;
            Some(f64::from(if le {
                i32::from_le_bytes(b)
            } else {
                i32::from_be_bytes(b)
            }))
        }
        NcType::UInt => {
            let b: [u8; 4] = raw.try_into().ok()?;
            Some(f64::from(if le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }))
        }
        NcType::Int64 => {
            let b: [u8; 8] = raw.try_into().ok()?;
            Some(if le {
                i64::from_le_bytes(b) as f64
            } else {
                i64::from_be_bytes(b) as f64
            })
        }
        NcType::UInt64 => {
            let b: [u8; 8] = raw.try_into().ok()?;
            Some(if le {
                u64::from_le_bytes(b) as f64
            } else {
                u64::from_be_bytes(b) as f64
            })
        }
        NcType::Float => {
            let b: [u8; 4] = raw.try_into().ok()?;
            Some(f64::from(if le {
                f32::from_le_bytes(b)
            } else {
                f32::from_be_bytes(b)
            }))
        }
        NcType::Double => {
            let b: [u8; 8] = raw.try_into().ok()?;
            Some(if le {
                f64::from_le_bytes(b)
            } else {
                f64::from_be_bytes(b)
            })
        }
        _ => None,
    }
}

fn apply_cf_decode(val: f64, info: &DirectChunkInfo) -> f64 {
    let v = match &info.sign {
        Some(s) => s.reinterpret(val),
        None => val,
    };
    if let Some(m) = &info.mask {
        if m.fill_value == Some(v)
            || m.missing_values.contains(&v)
            || m.valid_min.is_some_and(|vmin| v < vmin)
            || m.valid_max.is_some_and(|vmax| v > vmax)
        {
            return f64::NAN;
        }
    }
    match &info.unpack {
        Some(u) if u.scale_factor != 1.0 || u.add_offset != 0.0 => match u.preferred_dtype {
            UnpackDtype::Float32 => {
                f64::from((v as f32) * (u.scale_factor as f32) + (u.add_offset as f32))
            }
            UnpackDtype::Float64 => v * u.scale_factor + u.add_offset,
        },
        _ => v,
    }
}

impl ChunkGeom {
    fn load(
        nc: &NcFile,
        var_path: &str,
        var: &NcVariable,
        ndim: usize,
        collect_index: bool,
        mask_default_fill: bool,
    ) -> Self {
        let mut geom = Self::default();
        let Some(h5) = nc.hdf5_file() else {
            return geom;
        };
        let Ok(ds) = resolve_h5_dataset(h5, var_path) else {
            return geom;
        };
        geom.chunk_shape = ds
            .chunk_shape()
            .filter(|cs| cs.len() == ndim && cs.iter().all(|&c| c > 0))
            .map(<[u64]>::to_vec);
        if collect_index && geom.chunk_shape.is_some() {
            if let Ok(manifest) = ds.chunk_manifest() {
                if matches!(manifest.layout, ManifestLayout::Chunked) {
                    let mut map = HashMap::with_capacity(manifest.chunks.len());
                    for ch in &manifest.chunks {
                        geom.total_bytes = geom.total_bytes.saturating_add(ch.length);
                        map.insert(
                            ch.chunk_coords.clone(),
                            (ch.offset, ch.length, ch.filter_mask),
                        );
                    }
                    geom.total_chunks = map.len() as u64;
                    geom.index = Some(map);

                    let bo = manifest.byte_order.or(if manifest.element_size == 1 {
                        Some(ByteOrder::LittleEndian)
                    } else {
                        None
                    });
                    let dtype_size = var.dtype.size().ok();
                    let mask = MaskParams::from_variable_with_options(var, mask_default_fill);
                    let unpack = UnpackParams::from_variable(var);
                    let has_valid_bounds_with_unpack = unpack.is_some()
                        && mask
                            .as_ref()
                            .is_some_and(|m| m.valid_min.is_some() || m.valid_max.is_some());
                    if is_direct_numeric_type(&var.dtype)
                        && dtype_size == Some(manifest.element_size)
                        && !has_valid_bounds_with_unpack
                    {
                        if let Some(byte_order) = bo {
                            geom.direct = Some(DirectChunkInfo {
                                dtype: var.dtype.clone(),
                                byte_order,
                                element_size: manifest.element_size,
                                filters: manifest.filters,
                                fill_value: manifest.fill_value,
                                sign: SignParams::from_variable(var),
                                mask,
                                unpack,
                            });
                        }
                    }
                }
            }
        }
        geom
    }

    fn for_each_chunk_in_box(&self, origin: &[u64], count: &[u64], f: &mut dyn FnMut(&[u64])) {
        let Some(cs) = &self.chunk_shape else { return };
        if count.contains(&0) {
            return;
        }
        let ranges: Vec<(u64, u64)> = origin
            .iter()
            .zip(count)
            .zip(cs)
            .map(|((&o, &c), &s)| (o / s, (o + c - 1) / s))
            .collect();
        let mut cur: Vec<u64> = ranges.iter().map(|r| r.0).collect();
        loop {
            f(&cur);
            let mut d = cur.len();
            loop {
                if d == 0 {
                    return;
                }
                d -= 1;
                if cur[d] < ranges[d].1 {
                    cur[d] += 1;
                    for (k, r) in ranges.iter().enumerate().skip(d + 1) {
                        cur[k] = r.0;
                    }
                    break;
                }
            }
        }
    }

    fn min_offset(&self, origin: &[u64], count: &[u64]) -> u64 {
        let Some(index) = &self.index else { return 0 };
        let mut best = u64::MAX;
        self.for_each_chunk_in_box(origin, count, &mut |c| {
            if let Some(&(off, _, _)) = index.get(c) {
                best = best.min(off);
            }
        });
        if best == u64::MAX {
            0
        } else {
            best
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Tap {
    q: usize,
    t: u64,
    y: u64,
    x: u64,
    w: f64,
}

#[derive(Debug, Clone, Copy)]
struct Stencil {
    n: usize,
    cells: [(u64, u64, f64); 4],
}

fn spatial_stencil(axes: &VarAxes, cfg: &ExtractConfig, yq: f64, xq: f64) -> Option<Stencil> {
    let mut st = Stencil {
        n: 0,
        cells: [(0, 0, 0.0); 4],
    };
    match cfg.method {
        ExtractMethod::Nearest => {
            let y = axes.y.nearest(yq, cfg.nearest_tolerance)?;
            let x = axes.x.nearest(xq, cfg.nearest_tolerance)?;
            st.cells[0] = (y, x, 1.0);
            st.n = 1;
        }
        ExtractMethod::Bilinear => {
            let (y0, y1, fy) = axes.y.bracket(yq)?;
            let (x0, x1, fx) = axes.x.bracket(xq)?;
            for (yi, wy) in [(y0, 1.0 - fy), (y1, fy)] {
                if wy <= 0.0 {
                    continue;
                }
                for (xi, wx) in [(x0, 1.0 - fx), (x1, fx)] {
                    if wx <= 0.0 {
                        continue;
                    }
                    st.cells[st.n] = (yi, xi, wy * wx);
                    st.n += 1;
                }
            }
        }
    }
    Some(st)
}

#[derive(Debug, Clone, Copy)]
struct TileView {
    nt: usize,
    st: usize,
    sy: usize,
    sx: usize,
}

impl TileView {
    #[inline]
    fn idx(&self, t: usize, y: usize, x: usize) -> usize {
        t * self.st + y * self.sy + x * self.sx
    }
}

type Box3 = [u64; 3];

fn for_each_tile(
    lo: Box3,
    hi: Box3,
    window: Box3,
    f: &mut dyn FnMut(Box3, Box3) -> Result<()>,
) -> Result<()> {
    let span = |d: usize| -> Vec<(u64, u64)> {
        let w = window[d].max(1);
        let mut out = Vec::new();
        let mut start = lo[d] - lo[d] % w;
        while start < hi[d] {
            out.push((start.max(lo[d]), (start + w).min(hi[d])));
            start += w;
        }
        out
    };
    let (ts, ys, xs) = (span(0), span(1), span(2));
    for &(t0, t1) in &ts {
        for &(y0, y1) in &ys {
            for &(x0, x1) in &xs {
                f([t0, y0, x0], [t1, y1, x1])?;
            }
        }
    }
    Ok(())
}

#[derive(Debug, Default)]
struct Stats {
    boxes_read: u64,
    elements_read: u64,
    peak_buffer_bytes: u128,
    planned: BTreeSet<Vec<u64>>,
}

struct Extractor {
    nc: NcFile,
    var_path: String,
    cfg: ExtractConfig,
    axes: VarAxes,
    geom: ChunkGeom,
    session: PlannedSession,
    medium: StorageMedium,
    telemetry: Option<Arc<IoTelemetry>>,
    registry: FilterRegistry,
    last_chunk: Option<(Vec<u64>, Vec<u8>)>,
    buf: Vec<f64>,
    stats: Stats,
    warnings: Vec<String>,
}

const F64_BYTES: u64 = std::mem::size_of::<f64>() as u64;

impl Extractor {
    fn open(path: &Path, cfg: &ExtractConfig) -> Result<Self> {
        cfg.validate()?;
        if cfg.storage_medium == Some(StorageMedium::TapeOrOffline)
            && cfg.offline_storage_policy == OfflineStoragePolicy::FailFast
        {
            return Err(OpsError::Planner(
                netcdf_planner::PlannerError::OfflineStorage(format!(
                    "refusing to read tape/offline source '{}' under fail_fast policy",
                    path.display()
                )),
            ));
        }
        let mut nc_opts = cfg.open_limits.to_nc_open_options();
        nc_opts.chunk_cache_bytes = cfg.chunk_cache_bytes;
        nc_opts.chunk_cache_slots = cfg.chunk_cache_slots.max(1);
        let (nc, telemetry) = if cfg.profile_io {
            let tel = Arc::new(IoTelemetry::summary());
            let nc = open_profiled_nc(path, nc_opts, Arc::clone(&tel))?;
            (nc, Some(tel))
        } else {
            (
                NcFile::open_with_offline_policy(path, nc_opts, cfg.offline_storage_policy)?,
                None,
            )
        };
        let medium = cfg.storage_medium.unwrap_or_else(|| nc.storage_medium());
        let var_path = cfg.variable.trim_matches('/').to_string();
        let (axes, geom) = {
            let var = nc.variable(&var_path)?;
            let axes = resolve_axes(&nc, &var_path, var, cfg)?;
            let ndim = var.dimensions().len();
            let geom = {
                let _pg = enter_phase(IoPhase::Index);
                let _vg = enter_variable(var_path.clone());
                ChunkGeom::load(
                    &nc,
                    &var_path,
                    var,
                    ndim,
                    cfg.collect_chunk_plan,
                    cfg.mask_default_fill,
                )
            };
            (axes, geom)
        };
        let mut budget = ResourceBudget {
            max_mem_bytes: cfg.max_mem_bytes,
            auto_stream: cfg.auto_stream,
            ..ResourceBudget::default()
        };
        budget.policy.offline_storage_policy = cfg.offline_storage_policy;
        let session = PlannedSession::new(budget)?;
        let mut warnings = Vec::new();
        if matches!(
            medium,
            StorageMedium::Rotational | StorageMedium::TapeOrOffline
        ) {
            warnings.push(format!(
                "storage medium {medium:?}: chunk groups are read strictly sequentially in ascending file offset"
            ));
        }
        Ok(Self {
            nc,
            var_path,
            cfg: cfg.clone(),
            axes,
            geom,
            session,
            medium,
            telemetry,
            registry: FilterRegistry::new(),
            last_chunk: None,
            buf: Vec::new(),
            stats: Stats::default(),
            warnings,
        })
    }

    fn full_box(&self, t: (u64, u64), y: (u64, u64), x: (u64, u64)) -> (Vec<u64>, Vec<u64>) {
        let mut origin = vec![0u64; self.axes.ndim];
        let mut count = vec![1u64; self.axes.ndim];
        for &(pos, idx) in &self.axes.fixed {
            origin[pos] = idx;
        }
        if let Some(ta) = &self.axes.t {
            origin[ta.pos] = t.0;
            count[ta.pos] = t.1 - t.0;
        }
        origin[self.axes.y.pos] = y.0;
        count[self.axes.y.pos] = y.1 - y.0;
        origin[self.axes.x.pos] = x.0;
        count[self.axes.x.pos] = x.1 - x.0;
        (origin, count)
    }

    fn try_read_single_chunk_direct(
        &mut self,
        origin: &[u64],
        count: &[u64],
        elems: usize,
    ) -> Result<bool> {
        let Self {
            nc,
            var_path,
            geom,
            session,
            telemetry,
            registry,
            last_chunk,
            buf,
            ..
        } = self;
        let (Some(cs), Some(index), Some(direct), Some(h5)) = (
            geom.chunk_shape.as_deref(),
            geom.index.as_ref(),
            geom.direct.as_ref(),
            nc.hdf5_file(),
        ) else {
            return Ok(false);
        };
        if count.contains(&0) {
            return Ok(true);
        }
        let mut chunk_coords = Vec::with_capacity(origin.len());
        let mut local_origin = Vec::with_capacity(origin.len());
        for ((&o, &c), &s) in origin.iter().zip(count).zip(cs) {
            let c0 = o / s;
            let c1 = (o + c - 1) / s;
            if c0 != c1 {
                return Ok(false);
            }
            chunk_coords.push(c0);
            local_origin.push(o - c0 * s);
        }

        let elem_sz = direct.element_size;
        let Some((offset, length, filter_mask)) = index.get(&chunk_coords).copied() else {
            let raw_fill = direct
                .fill_value
                .as_deref()
                .and_then(|raw| decode_scalar_f64(raw, &direct.dtype, direct.byte_order))
                .unwrap_or(0.0);
            let fill = apply_cf_decode(raw_fill, direct);
            buf[..elems].fill(fill);
            return Ok(true);
        };

        let cached_hit = last_chunk
            .as_ref()
            .is_some_and(|(coords, _)| *coords == chunk_coords);
        let owned_decoded: Option<Vec<u8>> = if cached_hit {
            None
        } else {
            let len_usize = usize::try_from(length)
                .map_err(|_| OpsError::InvalidOption("chunk length overflows usize".into()))?;
            let mut raw_buf = vec![0u8; len_usize];
            {
                let _pg = enter_phase(IoPhase::Payload);
                let _vg = enter_variable(var_path.clone());
                h5.storage().read_range_into(offset, &mut raw_buf)?;
            }
            let dec = if let Some(tel) = telemetry.as_ref() {
                decode_and_time_filters(
                    registry,
                    &direct.filters,
                    filter_mask,
                    raw_buf,
                    elem_sz,
                    var_path,
                    &chunk_coords,
                    tel,
                )?
            } else {
                let mut cur = raw_buf;
                for (idx, filter) in direct.filters.iter().enumerate().rev() {
                    let skipped = idx < 32 && (filter_mask & (1u32 << idx)) != 0;
                    if skipped {
                        continue;
                    }
                    cur = registry.apply(filter, &cur, elem_sz)?;
                }
                cur
            };
            Some(dec)
        };
        let decoded: &[u8] = match (&owned_decoded, last_chunk.as_ref()) {
            (Some(v), _) => v.as_slice(),
            (None, Some((_, v))) => v.as_slice(),
            (None, None) => return Ok(false),
        };

        let ndim = cs.len();
        let mut c_strides = vec![1usize; ndim];
        for d in (0..ndim.saturating_sub(1)).rev() {
            let ext = usize::try_from(cs[d + 1])
                .map_err(|_| OpsError::InvalidOption("chunk stride overflows usize".into()))?;
            c_strides[d] = c_strides[d + 1]
                .checked_mul(ext)
                .ok_or_else(|| OpsError::InvalidOption("chunk stride overflow".into()))?;
        }
        let mut cur = vec![0u64; ndim];
        for dst in &mut buf[..elems] {
            let mut flat = 0usize;
            for d in 0..ndim {
                let pos = usize::try_from(local_origin[d] + cur[d])
                    .map_err(|_| OpsError::InvalidOption("chunk offset overflows usize".into()))?;
                flat += pos * c_strides[d];
            }
            let byte_off = flat * elem_sz;
            let raw_slice = decoded.get(byte_off..byte_off + elem_sz).ok_or_else(|| {
                OpsError::InvalidOption("decoded chunk smaller than expected extent".into())
            })?;
            let raw_val = decode_scalar_f64(raw_slice, &direct.dtype, direct.byte_order)
                .ok_or_else(|| OpsError::Unsupported("unsupported direct chunk scalar".into()))?;
            *dst = apply_cf_decode(raw_val, direct);
            let mut d = ndim;
            while d > 0 {
                d -= 1;
                cur[d] += 1;
                if cur[d] < count[d] {
                    break;
                }
                cur[d] = 0;
            }
        }

        if let Some(dec) = owned_decoded {
            if (dec.len() as u128) <= session.budget_bytes() {
                *last_chunk = Some((chunk_coords, dec));
            }
        }
        Ok(true)
    }

    fn read_tile(&mut self, lo: Box3, hi: Box3) -> Result<TileView> {
        let (origin, count) = self.full_box((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]));
        let ndim = self.axes.ndim;
        let mut strides = vec![0usize; ndim];
        let mut acc = 1usize;
        for p in (0..ndim).rev() {
            strides[p] = acc;
            acc = acc
                .checked_mul(
                    usize::try_from(count[p]).map_err(|_| {
                        OpsError::InvalidOption("tile extent overflows usize".into())
                    })?,
                )
                .ok_or_else(|| OpsError::InvalidOption("tile element count overflow".into()))?;
        }
        let elems = acc;
        self.buf.resize(elems, 0.0);
        if !self.try_read_single_chunk_direct(&origin, &count, elems)? {
            let sel = slice_for_box(&origin, &count)?;
            let _pg = enter_phase(IoPhase::Payload);
            let _vg = enter_variable(self.var_path.clone());
            self.nc.read_variable_slice_decoded_into_f64(
                &self.var_path,
                &sel,
                true,
                true,
                self.cfg.mask_default_fill,
                &mut self.buf[..elems],
            )?;
        }
        self.stats.boxes_read += 1;
        self.stats.elements_read += elems as u64;
        let bytes = (elems as u128) * u128::from(F64_BYTES);
        self.stats.peak_buffer_bytes = self.stats.peak_buffer_bytes.max(bytes);
        if self.geom.chunk_shape.is_some() {
            let planned = &mut self.stats.planned;
            self.geom.for_each_chunk_in_box(&origin, &count, &mut |c| {
                if !planned.contains(c) {
                    planned.insert(c.to_vec());
                }
            });
        }
        Ok(TileView {
            nt: (hi[0] - lo[0]) as usize,
            st: self.axes.t.as_ref().map_or(0, |t| strides[t.pos]),
            sy: strides[self.axes.y.pos],
            sx: strides[self.axes.x.pos],
        })
    }

    fn chunk_dims_txy(&self, per_cell_when_unchunked: bool) -> Option<Box3> {
        match &self.geom.chunk_shape {
            Some(cs) => Some([
                self.axes.t.as_ref().map_or(1, |t| cs[t.pos]),
                cs[self.axes.y.pos],
                cs[self.axes.x.pos],
            ]),
            None if per_cell_when_unchunked => Some([1, 1, 1]),
            None => None,
        }
    }

    fn plan_window(&self, shape: Box3, source: Option<Box3>) -> Result<Box3> {
        let src: Option<Vec<u64>> = source.map(|c| {
            c.iter()
                .zip(&shape)
                .map(|(&c, &s)| c.clamp(1, s.max(1)))
                .collect()
        });
        let plan = self.session.plan_wavefront(
            &shape,
            F64_BYTES,
            src.as_deref(),
            None,
            1,
            None,
            None,
            None,
        )?;
        let mut win = shape.map(|s| s.max(1));
        if plan.window_shape.len() == 3 {
            for (w, (&p, &s)) in win.iter_mut().zip(plan.window_shape.iter().zip(&shape)) {
                *w = p.clamp(1, s.max(1));
            }
        }
        let budget = self.session.budget_bytes();
        let bytes = |w: &Box3| {
            u128::from(w[0]) * u128::from(w[1]) * u128::from(w[2]) * u128::from(F64_BYTES)
        };
        while bytes(&win) > budget {
            let (idx, &largest) = win
                .iter()
                .enumerate()
                .max_by_key(|(i, v)| (**v, std::cmp::Reverse(*i)))
                .ok_or_else(|| OpsError::InvalidOption("empty tile window".into()))?;
            if largest <= 1 {
                return Err(OpsError::InsufficientMemoryBudget {
                    context: "extraction tile".into(),
                    budget_bytes: budget,
                    required_bytes: u128::from(F64_BYTES),
                });
            }
            win[idx] = largest.div_ceil(2);
        }
        Ok(win)
    }

    fn check_output_budget(&self, rows: usize, cols: usize) -> Result<()> {
        let need = (rows as u128) * (cols as u128) * u128::from(F64_BYTES);
        let budget = self.session.budget_bytes();
        if need > budget {
            return Err(OpsError::InsufficientMemoryBudget {
                context: "extraction output (use fewer queries or process files separately)".into(),
                budget_bytes: budget,
                required_bytes: need,
            });
        }
        Ok(())
    }

    fn gather(
        &mut self,
        taps: &[Tap],
        all_time: bool,
        n_query: usize,
        out: &mut [f64],
    ) -> Result<()> {
        struct Group {
            key: (u64, u64, u64),
            taps: Vec<usize>,
            t: (u64, u64),
            y: (u64, u64),
            x: (u64, u64),
            order: u64,
        }
        let t_len = self.axes.t_len();
        let cs = self.chunk_dims_txy(true).unwrap_or([1, 1, 1]);
        let mut groups: BTreeMap<(u64, u64, u64), Group> = BTreeMap::new();
        for (i, tap) in taps.iter().enumerate() {
            let kt = if all_time { 0 } else { tap.t / cs[0] };
            let key = (kt, tap.y / cs[1], tap.x / cs[2]);
            let g = groups.entry(key).or_insert_with(|| Group {
                key,
                taps: Vec::new(),
                t: (u64::MAX, 0),
                y: (u64::MAX, 0),
                x: (u64::MAX, 0),
                order: 0,
            });
            g.taps.push(i);
            g.t = (g.t.0.min(tap.t), g.t.1.max(tap.t + 1));
            g.y = (g.y.0.min(tap.y), g.y.1.max(tap.y + 1));
            g.x = (g.x.0.min(tap.x), g.x.1.max(tap.x + 1));
        }
        let mut list: Vec<Group> = Vec::new();
        for g in groups.into_values() {
            if all_time {
                if let Some(cs_t) = self
                    .geom
                    .chunk_shape
                    .as_ref()
                    .and_then(|c| self.axes.t.as_ref().map(|ta| c[ta.pos]))
                {
                    let step = cs_t.max(1);
                    let mut kt = 0u64;
                    let mut t0 = 0u64;
                    while t0 < t_len {
                        let t1 = (t0 + step).min(t_len);
                        let (origin, count) = self.full_box((t0, t1), g.y, g.x);
                        let order = self.geom.min_offset(&origin, &count);
                        list.push(Group {
                            key: (kt, g.key.1, g.key.2),
                            taps: g.taps.clone(),
                            t: (t0, t1),
                            y: g.y,
                            x: g.x,
                            order,
                        });
                        t0 = t1;
                        kt += 1;
                    }
                    continue;
                }
                let mut full = g;
                full.t = (0, t_len);
                let (origin, count) = self.full_box(full.t, full.y, full.x);
                full.order = self.geom.min_offset(&origin, &count);
                list.push(full);
            } else {
                let mut one = g;
                let (origin, count) = self.full_box(one.t, one.y, one.x);
                one.order = self.geom.min_offset(&origin, &count);
                list.push(one);
            }
        }
        list.sort_by_key(|g| (g.order, g.key));

        for g in &list {
            let lo = [g.t.0, g.y.0, g.x.0];
            let hi = [g.t.1, g.y.1, g.x.1];
            let shape = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let window = self.plan_window(shape, self.chunk_dims_txy(false))?;
            for_each_tile(lo, hi, window, &mut |tlo, thi| {
                let view = self.read_tile(tlo, thi)?;
                for &ti in &g.taps {
                    let tap = &taps[ti];
                    if tap.y < tlo[1] || tap.y >= thi[1] || tap.x < tlo[2] || tap.x >= thi[2] {
                        continue;
                    }
                    let (yy, xx) = ((tap.y - tlo[1]) as usize, (tap.x - tlo[2]) as usize);
                    if all_time {
                        for tt in 0..view.nt {
                            let v = self.buf[view.idx(tt, yy, xx)];
                            out[(tlo[0] as usize + tt) * n_query + tap.q] += tap.w * v;
                        }
                    } else if tap.t >= tlo[0] && tap.t < thi[0] {
                        let v = self.buf[view.idx((tap.t - tlo[0]) as usize, yy, xx)];
                        out[tap.q] += tap.w * v;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn read_time_values(&self) -> Option<Vec<f64>> {
        self.axes.t.as_ref().map(|t| t.values.clone())
    }

    fn finish(self, kind: &str, n_queries: usize, n_time: usize) -> (ExtractReport, ExtractMeta) {
        let planned_chunks = self.stats.planned.len() as u64;
        let (planned_bytes, pruned) = match &self.geom.index {
            Some(index) => {
                let bytes: u64 = self
                    .stats
                    .planned
                    .iter()
                    .filter_map(|c| index.get(c))
                    .map(|&(_, len, _)| len)
                    .sum();
                let touched = self
                    .stats
                    .planned
                    .iter()
                    .filter(|c| index.contains_key(*c))
                    .count() as u64;
                (
                    Some(bytes),
                    Some(self.geom.total_chunks.saturating_sub(touched)),
                )
            }
            None => (None, None),
        };
        let io = self.telemetry.as_ref().map(|t| {
            let r = t.report();
            ExtractIoSummary {
                read_ops: r.read_ops,
                metadata_bytes: r.metadata_bytes,
                index_bytes: r.index_bytes,
                payload_bytes: r.payload_bytes,
                fetched_bytes: r.fetched_bytes,
                chunks_decoded: r.chunks_decoded,
                decoded_bytes: r.decoded_bytes,
            }
        });
        let report = ExtractReport {
            kind: kind.to_string(),
            variable: self.var_path.clone(),
            method: self.cfg.method.as_str().to_string(),
            storage_medium: match self.medium {
                StorageMedium::SolidState => "solid_state",
                StorageMedium::Rotational => "rotational",
                StorageMedium::TapeOrOffline => "tape_or_offline",
                StorageMedium::Unknown => "unknown",
            }
            .to_string(),
            n_queries,
            n_time,
            chunked: self.geom.chunk_shape.is_some(),
            chunk_shape: self.geom.chunk_shape.clone(),
            total_chunks: self.geom.index.as_ref().map(|_| self.geom.total_chunks),
            planned_chunks,
            pruned_chunks: pruned,
            planned_stored_bytes: planned_bytes,
            total_stored_bytes: self.geom.index.as_ref().map(|_| self.geom.total_bytes),
            boxes_read: self.stats.boxes_read,
            elements_read: self.stats.elements_read,
            peak_buffer_bytes: self.stats.peak_buffer_bytes,
            budget_bytes: self.session.budget_bytes(),
            io,
            warnings: self.warnings.clone(),
        };
        let meta = ExtractMeta {
            times: self.read_time_values(),
            time_units: self.axes.time_units.clone(),
            time_calendar: self.axes.time_calendar.clone(),
        };
        (report, meta)
    }
}

struct ExtractMeta {
    times: Option<Vec<f64>>,
    time_units: Option<String>,
    time_calendar: Option<String>,
}

fn check_query_lens(label: &str, lens: &[usize]) -> Result<()> {
    if lens.windows(2).any(|w| w[0] != w[1]) {
        return Err(OpsError::InvalidOption(format!(
            "{label} coordinate arrays must have equal lengths, got {lens:?}"
        )));
    }
    Ok(())
}

/// Extract the full time series at each `(y, x)` location from one file.
pub fn extract_points(
    path: impl AsRef<Path>,
    cfg: &ExtractConfig,
    y: &[f64],
    x: &[f64],
) -> Result<ExtractOutput> {
    extract_points_inner(path.as_ref(), cfg, y, x)
}

fn extract_points_inner(
    path: &Path,
    cfg: &ExtractConfig,
    y: &[f64],
    x: &[f64],
) -> Result<ExtractOutput> {
    check_query_lens("points", &[y.len(), x.len()])?;
    let mut ex = Extractor::open(path, cfg)?;
    let n_query = y.len();
    let n_time = usize::try_from(ex.axes.t_len())
        .map_err(|_| OpsError::InvalidOption("time length overflows usize".into()))?;
    ex.check_output_budget(n_time, n_query)?;
    let mut values = vec![0.0f64; n_time * n_query];
    let mut has_taps = vec![false; n_query];
    let mut taps = Vec::with_capacity(n_query.saturating_mul(
        if cfg.method == ExtractMethod::Bilinear {
            4
        } else {
            1
        },
    ));
    for (q, (&yq, &xq)) in y.iter().zip(x).enumerate() {
        match spatial_stencil(&ex.axes, cfg, yq, xq) {
            Some(st) => {
                has_taps[q] = st.n > 0;
                for &(yi, xi, w) in &st.cells[..st.n] {
                    taps.push(Tap {
                        q,
                        t: 0,
                        y: yi,
                        x: xi,
                        w,
                    });
                }
            }
            None => {
                if cfg.out_of_bounds == OutOfBounds::Error {
                    return Err(OpsError::InvalidOption(format!(
                        "point {q} (y={yq}, x={xq}) is outside the grid of '{}'",
                        ex.var_path
                    )));
                }
            }
        }
    }
    if n_time > 0 {
        ex.gather(&taps, true, n_query, &mut values)?;
    }
    for (q, _) in has_taps.iter().enumerate().filter(|(_, h)| !**h) {
        for t in 0..n_time {
            values[t * n_query + q] = f64::NAN;
        }
    }
    let (report, meta) = ex.finish("points", n_query, n_time);
    Ok(ExtractOutput {
        n_time,
        n_query,
        times: meta.times,
        time_units: meta.time_units,
        time_calendar: meta.time_calendar,
        values,
        handled: None,
        mask_cells: 0,
        report,
    })
}

/// Extract one value per `(t, y, x)` vertex from one file. Vertices whose time
/// lies outside this file's time range are reported unhandled (`NaN`).
pub fn extract_trajectory(
    path: impl AsRef<Path>,
    cfg: &ExtractConfig,
    t: &[f64],
    y: &[f64],
    x: &[f64],
) -> Result<ExtractOutput> {
    extract_trajectory_inner(path.as_ref(), cfg, t, y, x)
}

fn extract_trajectory_inner(
    path: &Path,
    cfg: &ExtractConfig,
    t: &[f64],
    y: &[f64],
    x: &[f64],
) -> Result<ExtractOutput> {
    check_query_lens("trajectory", &[t.len(), y.len(), x.len()])?;
    let mut ex = Extractor::open(path, cfg)?;
    let n_query = t.len();
    let Some(ta) = ex.axes.t.clone() else {
        return Err(OpsError::InvalidOption(format!(
            "variable '{}' has no time axis; trajectory extraction requires one",
            ex.var_path
        )));
    };
    ex.check_output_budget(1, n_query)?;
    let (tmin, tmax) = (ta.asc(0), ta.asc(ta.n() - 1));
    let mut values = vec![0.0f64; n_query];
    let mut handled = vec![false; n_query];
    let mut has_taps = vec![false; n_query];
    let mut taps = Vec::with_capacity(n_query);
    for (q, ((&tq, &yq), &xq)) in t.iter().zip(y).zip(x).enumerate() {
        if !tq.is_finite() || tq < tmin || tq > tmax {
            continue;
        }
        let time_taps: Vec<(u64, f64)> = match cfg.method {
            ExtractMethod::Nearest => match ta.nearest(tq, cfg.time_tolerance) {
                Some(i) => vec![(i, 1.0)],
                None => continue,
            },
            ExtractMethod::Bilinear => match ta.bracket(tq) {
                Some((i0, i1, f)) => {
                    let mut v = vec![(i0, 1.0 - f)];
                    if f > 0.0 {
                        v.push((i1, f));
                    }
                    v
                }
                None => continue,
            },
        };
        handled[q] = true;
        let Some(st) = spatial_stencil(&ex.axes, cfg, yq, xq) else {
            if cfg.out_of_bounds == OutOfBounds::Error {
                return Err(OpsError::InvalidOption(format!(
                    "vertex {q} (y={yq}, x={xq}) is outside the grid of '{}'",
                    ex.var_path
                )));
            }
            continue;
        };
        has_taps[q] = st.n > 0;
        for &(ti, wt) in &time_taps {
            for &(yi, xi, ws) in &st.cells[..st.n] {
                taps.push(Tap {
                    q,
                    t: ti,
                    y: yi,
                    x: xi,
                    w: wt * ws,
                });
            }
        }
    }
    ex.gather(&taps, false, n_query, &mut values)?;
    for (v, _) in values.iter_mut().zip(&has_taps).filter(|(_, h)| !**h) {
        *v = f64::NAN;
    }
    let (report, meta) = ex.finish("trajectory", n_query, 1);
    Ok(ExtractOutput {
        n_time: 1,
        n_query,
        times: None,
        time_units: meta.time_units,
        time_calendar: meta.time_calendar,
        values,
        handled: Some(handled),
        mask_cells: 0,
        report,
    })
}

/// Reduce the cells selected by a `(y, x)` boolean `mask` at every time step of one file.
///
/// `mask` is row-major with the Y dimension first and the X dimension second
/// (independent of the on-disk axis order) and holds non-zero for selected cells.
pub fn extract_mask(
    path: impl AsRef<Path>,
    cfg: &ExtractConfig,
    mask: &[u8],
) -> Result<ExtractOutput> {
    extract_mask_inner(path.as_ref(), cfg, mask)
}

fn extract_mask_inner(path: &Path, cfg: &ExtractConfig, mask: &[u8]) -> Result<ExtractOutput> {
    let mut ex = Extractor::open(path, cfg)?;
    let (ny, nx) = (ex.axes.y.len(), ex.axes.x.len());
    if mask.len() as u64 != ny * nx {
        return Err(OpsError::InvalidOption(format!(
            "mask has {} cells but the (y, x) grid of '{}' is {ny} x {nx}",
            mask.len(),
            ex.var_path
        )));
    }
    let n_time = usize::try_from(ex.axes.t_len())
        .map_err(|_| OpsError::InvalidOption("time length overflows usize".into()))?;
    ex.check_output_budget(n_time, 4)?;
    let (mut y_lo, mut y_hi, mut x_lo, mut x_hi) = (u64::MAX, 0u64, u64::MAX, 0u64);
    let mut mask_cells = 0u64;
    for yy in 0..ny {
        for xx in 0..nx {
            if mask[(yy * nx + xx) as usize] != 0 {
                mask_cells += 1;
                y_lo = y_lo.min(yy);
                y_hi = y_hi.max(yy + 1);
                x_lo = x_lo.min(xx);
                x_hi = x_hi.max(xx + 1);
            }
        }
    }
    let mut sum = vec![0.0f64; n_time];
    let mut cnt = vec![0u64; n_time];
    let mut vmin = vec![f64::INFINITY; n_time];
    let mut vmax = vec![f64::NEG_INFINITY; n_time];
    if mask_cells > 0 && n_time > 0 {
        let (bh, bw) = ((y_hi - y_lo) as usize, (x_hi - x_lo) as usize);
        let stride = bw + 1;
        let mut sat = vec![0u64; (bh + 1) * stride];
        for r in 0..bh {
            let mut row = 0u64;
            for c in 0..bw {
                let m = mask[((y_lo + r as u64) * nx + x_lo + c as u64) as usize];
                row += u64::from(m != 0);
                sat[(r + 1) * stride + c + 1] = sat[r * stride + c + 1] + row;
            }
        }
        let any_in = |y0: u64, y1: u64, x0: u64, x1: u64| -> bool {
            let (r0, r1) = ((y0 - y_lo) as usize, (y1 - y_lo) as usize);
            let (c0, c1) = ((x0 - x_lo) as usize, (x1 - x_lo) as usize);
            sat[r1 * stride + c1] + sat[r0 * stride + c0]
                > sat[r0 * stride + c1] + sat[r1 * stride + c0]
        };
        // Prune non-intersecting physical chunks first, then tile within budget
        // and visit tiles in ascending chunk offset so media stay sequential.
        let mut tiles: Vec<(u64, Box3, Box3)> = Vec::new();
        if let Some([cs_t, cs_y, cs_x]) = ex.chunk_dims_txy(false) {
            let cy_lo = y_lo / cs_y;
            let cy_hi = (y_hi - 1) / cs_y;
            let cx_lo = x_lo / cs_x;
            let cx_hi = (x_hi - 1) / cs_x;
            let t_step = if ex.axes.t.is_some() {
                cs_t.max(1)
            } else {
                n_time as u64
            };
            for cy in cy_lo..=cy_hi {
                let py0 = (cy * cs_y).max(y_lo);
                let py1 = ((cy + 1) * cs_y).min(y_hi);
                for cx in cx_lo..=cx_hi {
                    let px0 = (cx * cs_x).max(x_lo);
                    let px1 = ((cx + 1) * cs_x).min(x_hi);
                    if !any_in(py0, py1, px0, px1) {
                        continue;
                    }
                    let (mut sy0, mut sy1, mut sx0, mut sx1) = (u64::MAX, 0u64, u64::MAX, 0u64);
                    for yy in py0..py1 {
                        for xx in px0..px1 {
                            if mask[(yy * nx + xx) as usize] != 0 {
                                sy0 = sy0.min(yy);
                                sy1 = sy1.max(yy + 1);
                                sx0 = sx0.min(xx);
                                sx1 = sx1.max(xx + 1);
                            }
                        }
                    }
                    let mut t0 = 0u64;
                    while t0 < n_time as u64 {
                        let t1 = (t0 + t_step).min(n_time as u64);
                        let sub_lo = [t0, sy0, sx0];
                        let sub_hi = [t1, sy1, sx1];
                        let sub_shape = [t1 - t0, sy1 - sy0, sx1 - sx0];
                        let win = ex.plan_window(sub_shape, Some([cs_t, cs_y, cs_x]))?;
                        for_each_tile(sub_lo, sub_hi, win, &mut |tlo, thi| {
                            if any_in(tlo[1], thi[1], tlo[2], thi[2]) {
                                let (origin, count) = ex.full_box(
                                    (tlo[0], thi[0]),
                                    (tlo[1], thi[1]),
                                    (tlo[2], thi[2]),
                                );
                                tiles.push((ex.geom.min_offset(&origin, &count), tlo, thi));
                            }
                            Ok(())
                        })?;
                        t0 = t1;
                    }
                }
            }
        } else {
            let lo = [0, y_lo, x_lo];
            let hi = [n_time as u64, y_hi, x_hi];
            let shape = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            let window = ex.plan_window(shape, None)?;
            for_each_tile(lo, hi, window, &mut |tlo, thi| {
                if any_in(tlo[1], thi[1], tlo[2], thi[2]) {
                    let (origin, count) =
                        ex.full_box((tlo[0], thi[0]), (tlo[1], thi[1]), (tlo[2], thi[2]));
                    tiles.push((ex.geom.min_offset(&origin, &count), tlo, thi));
                }
                Ok(())
            })?;
        }
        tiles.sort_by_key(|(off, tlo, _)| (*off, *tlo));
        for (_, tlo, thi) in tiles {
            let view = ex.read_tile(tlo, thi)?;
            for tt in 0..view.nt {
                let ti = tlo[0] as usize + tt;
                for yy in tlo[1]..thi[1] {
                    for xx in tlo[2]..thi[2] {
                        if mask[(yy * nx + xx) as usize] == 0 {
                            continue;
                        }
                        let v =
                            ex.buf[view.idx(tt, (yy - tlo[1]) as usize, (xx - tlo[2]) as usize)];
                        if v.is_nan() {
                            continue;
                        }
                        sum[ti] += v;
                        cnt[ti] += 1;
                        vmin[ti] = vmin[ti].min(v);
                        vmax[ti] = vmax[ti].max(v);
                    }
                }
            }
        }
    }
    let values: Vec<f64> = (0..n_time)
        .map(|t| {
            if cnt[t] == 0 {
                return f64::NAN;
            }
            match cfg.mask_reduce {
                MaskReduce::Mean => sum[t] / cnt[t] as f64,
                MaskReduce::Sum => sum[t],
                MaskReduce::Min => vmin[t],
                MaskReduce::Max => vmax[t],
            }
        })
        .collect();
    let (report, meta) = ex.finish("mask", 1, n_time);
    Ok(ExtractOutput {
        n_time,
        n_query: 1,
        times: meta.times,
        time_units: meta.time_units,
        time_calendar: meta.time_calendar,
        values,
        handled: None,
        mask_cells,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(values: &[f64], wrap: Option<f64>) -> AxisCoord {
        AxisCoord::new(0, "ax", values.to_vec(), wrap, 1.5).expect("valid axis")
    }

    #[test]
    fn nearest_ascending_and_ties_pick_lower_index() {
        let a = axis(&[0.0, 1.0, 2.0, 3.0], None);
        assert_eq!(a.nearest(1.4, None), Some(1));
        assert_eq!(a.nearest(1.6, None), Some(2));
        assert_eq!(a.nearest(1.5, None), Some(1));
        assert_eq!(a.nearest(-5.0, None), Some(0));
        assert_eq!(a.nearest(9.0, None), Some(3));
        assert_eq!(a.nearest(9.0, Some(1.0)), None);
        assert_eq!(a.nearest(f64::NAN, None), None);
    }

    #[test]
    fn descending_axis_maps_back_to_raw_indices() {
        let a = axis(&[3.0, 2.0, 1.0, 0.0], None);
        assert_eq!(a.nearest(2.9, None), Some(0));
        let (i0, i1, f) = a.bracket(1.25).expect("inside");
        assert_eq!((i0, i1), (2, 1));
        assert!((f - 0.25).abs() < 1e-15);
        assert!(a.bracket(3.5).is_none());
    }

    #[test]
    fn bracket_exact_hits_and_edges() {
        let a = axis(&[0.0, 10.0, 20.0], None);
        assert_eq!(a.bracket(10.0), Some((1, 2, 0.0)));
        assert_eq!(a.bracket(20.0), Some((2, 2, 0.0)));
        assert_eq!(a.bracket(0.0), Some((0, 1, 0.0)));
        assert!(a.bracket(-0.1).is_none());
        assert!(a.bracket(20.1).is_none());
    }

    #[test]
    fn longitude_wrap_bridges_the_seam() {
        let a = axis(&[0.0, 90.0, 180.0, 270.0], Some(360.0));
        assert_eq!(a.nearest(-10.0, None), Some(0));
        assert_eq!(a.nearest(350.0, None), Some(0));
        let (i0, i1, f) = a.bracket(315.0).expect("wrapped");
        assert_eq!((i0, i1), (3, 0));
        assert!((f - 0.5).abs() < 1e-15);
        let (j0, j1, g) = a.bracket(-45.0).expect("wrapped negative");
        assert_eq!((j0, j1), (3, 0));
        assert!((g - 0.5).abs() < 1e-15);
    }

    #[test]
    fn wrap_disabled_for_full_circle_and_regional_axes() {
        let full = axis(&[0.0, 120.0, 240.0, 360.0], Some(360.0));
        assert!(full.wrap_period.is_none());

        let regional = axis(&[-125.0, -105.0, -85.0, -65.0], Some(360.0));
        assert!(regional.wrap_period.is_none());
        assert!(regional.bracket(0.0).is_none());
        assert!(regional.bracket(-130.0).is_none());

        let single = axis(&[10.0], Some(360.0));
        assert!(single.wrap_period.is_none());
        assert!(single.bracket(20.0).is_none());
    }

    #[test]
    fn non_monotonic_axis_is_rejected() {
        assert!(AxisCoord::new(0, "ax", vec![0.0, 2.0, 1.0], None, 1.5).is_err());
        assert!(AxisCoord::new(0, "ax", vec![0.0, f64::NAN], None, 1.5).is_err());
    }

    #[test]
    fn tiles_align_to_absolute_chunk_grid() {
        let mut seen = Vec::new();
        for_each_tile([0, 3, 0], [1, 11, 4], [1, 4, 4], &mut |lo, hi| {
            seen.push((lo, hi));
            Ok(())
        })
        .expect("tiling");
        let ys: Vec<(u64, u64)> = seen.iter().map(|(lo, hi)| (lo[1], hi[1])).collect();
        assert_eq!(ys, vec![(3, 4), (4, 8), (8, 11)]);
    }

    #[test]
    fn chunk_box_enumeration_covers_exact_range() {
        let geom = ChunkGeom {
            chunk_shape: Some(vec![1, 10, 10]),
            ..ChunkGeom::default()
        };
        let mut seen = BTreeSet::new();
        geom.for_each_chunk_in_box(&[2, 8, 8], &[2, 4, 4], &mut |c| {
            seen.insert(c.to_vec());
        });
        assert_eq!(seen.len(), 2 * 2 * 2);
        assert!(seen.contains(&vec![2, 0, 0]));
        assert!(seen.contains(&vec![3, 1, 1]));
    }

    #[test]
    fn method_and_policy_parsers_round_trip() {
        for m in [ExtractMethod::Nearest, ExtractMethod::Bilinear] {
            assert_eq!(ExtractMethod::parse(m.as_str()).expect("parse"), m);
        }
        for r in [
            MaskReduce::Mean,
            MaskReduce::Sum,
            MaskReduce::Min,
            MaskReduce::Max,
        ] {
            assert_eq!(MaskReduce::parse(r.as_str()).expect("parse"), r);
        }
        assert_eq!(
            OutOfBounds::parse("error").expect("parse"),
            OutOfBounds::Error
        );
        assert!(ExtractMethod::parse("cubic").is_err());
    }

    #[test]
    fn config_validation_rejects_bad_values() {
        let mut cfg = ExtractConfig::new("v");
        assert!(cfg.validate().is_ok());
        cfg.nearest_tolerance = Some(-1.0);
        assert!(cfg.validate().is_err());
        cfg.nearest_tolerance = None;
        cfg.lon_wrap_period = Some(0.0);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn sparse_unwritten_chunk_direct_and_fallback_decode_identical_default_fill() {
        use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
        use hdf5_core::{ByteOrder, Datatype, FillTime};
        use netcdf_core::{NcAttrValue, NcAttribute, NcFormat};
        use std::io::BufWriter;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let path = dir.path().join("sparse_unwritten.nc");

        let mut sb = Nc4SinkBuilder::new(NcFormat::Nc4);
        let t = sb.add_dim("time", 4, false);
        let y = sb.add_dim("lat", 8, false);
        let x = sb.add_dim("lon", 8, false);
        let f64_le = Datatype::FloatingPoint {
            size: 8,
            byte_order: ByteOrder::LittleEndian,
        };
        let f32_le = Datatype::FloatingPoint {
            size: 4,
            byte_order: ByteOrder::LittleEndian,
        };
        sb.add_var(SinkVar {
            path: "time".into(),
            datatype: f64_le.clone(),
            dims: vec![t],
            shape: vec![4],
            chunk_shape: None,
            filters: vec![],
            fill_value: None,
            fill_time: None,
            attributes: vec![],
        });
        sb.add_var(SinkVar {
            path: "lat".into(),
            datatype: f64_le.clone(),
            dims: vec![y],
            shape: vec![8],
            chunk_shape: None,
            filters: vec![],
            fill_value: None,
            fill_time: None,
            attributes: vec![NcAttribute {
                name: "units".into(),
                value: NcAttrValue::Chars("degrees_north".into()),
            }],
        });
        sb.add_var(SinkVar {
            path: "lon".into(),
            datatype: f64_le,
            dims: vec![x],
            shape: vec![8],
            chunk_shape: None,
            filters: vec![],
            fill_value: None,
            fill_time: None,
            attributes: vec![NcAttribute {
                name: "units".into(),
                value: NcAttrValue::Chars("degrees_east".into()),
            }],
        });
        // No fill_value + FillTime::Never -> manifest.fill_value == None and chunk (0,0,1) unwritten.
        sb.add_var(SinkVar {
            path: "temp".into(),
            datatype: f32_le.clone(),
            dims: vec![t, y, x],
            shape: vec![4, 8, 8],
            chunk_shape: Some(vec![1, 4, 4]),
            filters: vec![],
            fill_value: None,
            fill_time: Some(FillTime::Never),
            attributes: vec![],
        });
        sb.add_var(SinkVar {
            path: "temp_offset".into(),
            datatype: f32_le,
            dims: vec![t, y, x],
            shape: vec![4, 8, 8],
            chunk_shape: Some(vec![1, 4, 4]),
            filters: vec![],
            fill_value: None,
            fill_time: Some(FillTime::Never),
            attributes: vec![NcAttribute {
                name: "add_offset".into(),
                value: NcAttrValue::Doubles(vec![273.15]),
            }],
        });

        {
            let f = std::fs::File::create(&path).unwrap();
            let mut bw = BufWriter::new(f);
            let mut sink = sb.create(&mut bw).unwrap();
            let t_bytes: Vec<u8> = [0.0f64, 1.0, 2.0, 3.0]
                .into_iter()
                .flat_map(f64::to_le_bytes)
                .collect();
            let ax_bytes: Vec<u8> = (0..8).flat_map(|i| (i as f64).to_le_bytes()).collect();
            sink.write_contiguous_at(0, 0, &t_bytes).unwrap();
            sink.write_contiguous_at(1, 0, &ax_bytes).unwrap();
            sink.write_contiguous_at(2, 0, &ax_bytes).unwrap();
            let chunk0: Vec<u8> = (0..16)
                .flat_map(|i| ((i + 1) as f32).to_le_bytes())
                .collect();
            sink.write_chunk(3, &[0, 0, 0], &chunk0).unwrap();
            sink.write_chunk(4, &[0, 0, 0], &chunk0).unwrap();
            sink.finish().unwrap();
        }

        for (var_name, expected_unwritten) in [("temp", 0.0_f64), ("temp_offset", 273.15_f64)] {
            let mut cfg = ExtractConfig::new(var_name);
            cfg.method = ExtractMethod::Nearest;
            cfg.fixed_indices.insert("time".to_string(), 0);

            // Single-chunk hit on unwritten chunk (0, 0, 1) (try_read_single_chunk_direct).
            let single = extract_points(&path, &cfg, &[0.0], &[5.0]).unwrap();
            // Multi-chunk box spanning (0, 0, 0)..(0, 0, 2) (fallback read_variable_slice_decoded_into_f64).
            let multi = extract_points(&path, &cfg, &[0.0, 0.0], &[0.0, 5.0]).unwrap();

            assert_eq!(single.values[0], expected_unwritten);
            assert_eq!(multi.values[1], expected_unwritten);
        }
    }
}
