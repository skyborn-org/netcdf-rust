//! Deterministic chunk-layout and codec advisor with an optional verified repacker
//! (`netcdfx optimize`).
//!
//! The advisor samples each eligible numeric variable (bounded by
//! [`OptimizeConfig::sample_budget_bytes`]), benchmarks candidate chunk layouts crossed
//! with candidate codec presets in memory (through the same NetCDF-4 writer pipeline that
//! produces real output), and reports compression ratio, read latency, and analytic chunk
//! amplification per candidate. Ranking uses only analytic amplification and the
//! deterministic compressed size; wall-clock latency is informational.
//!
//! Lossy quantization is never implied: [`OptimizeConfig::quantize`] defaults to `None` and
//! only the explicit `BitRound` / `GranularBitRound` modes are accepted.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::time::Instant;

use hdf5_writer::{QuantizeConfig, QuantizeMode};
use netcdf_core::json::JsonWriter;
use netcdf_core::{NcFormat, NcType, NcVariable};
use netcdf_reader::NcFile;

use crate::common::{
    extract_fill_bytes_le, is_coord_var, is_nc4_write_format, nc_format_to_write, nc_type_to_h5,
    read_var_slab_bytes_le, slice_for_box,
};
use crate::filters::{filter_name, parse_compression_spec, resolve_var_filters, VarFilterOptions};
use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
use crate::ops::discover_variables;
use crate::rechunk::{rechunk_netcdf_ext, RechunkOptions, RepackCodec, RepackVarCodec};
use crate::write_api::{quantize_bytes_slab, QuantizeSliceCtx};
use crate::{OpenLimits, OpsError, Result};

/// Default target uncompressed chunk size (`--target-chunk-mb 4`).
pub const DEFAULT_TARGET_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Default per-variable sampling budget in bytes.
pub const DEFAULT_SAMPLE_BUDGET_BYTES: u64 = 8 * 1024 * 1024;
/// Default number of cold-open read probes whose median latency is reported.
pub const DEFAULT_PROBE_REPEATS: usize = 3;
/// Default floor below which variables are skipped as not worth tuning.
pub const DEFAULT_MIN_VARIABLE_BYTES: u64 = 64 * 1024;
/// Default slab size used by the bit-exact round-trip verification.
pub const DEFAULT_VERIFY_SLAB_BYTES: u64 = 16 * 1024 * 1024;

/// Dominant read pattern the recommended chunk layout optimises for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessPattern {
    /// Full time series at a single grid cell.
    TimeSeries,
    /// Full spatial field at a single time step.
    Spatial,
    /// Mean of the two probes above.
    #[default]
    Balanced,
}

impl AccessPattern {
    /// Parse `timeseries`, `spatial`, or `balanced` (and common aliases).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "timeseries" | "ts" | "time" => Ok(Self::TimeSeries),
            "spatial" | "map" | "field" => Ok(Self::Spatial),
            "balanced" | "mixed" | "both" => Ok(Self::Balanced),
            other => Err(OpsError::InvalidOption(format!(
                "unsupported access pattern '{other}'; expected 'timeseries', 'spatial', or 'balanced'"
            ))),
        }
    }

    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TimeSeries => "timeseries",
            Self::Spatial => "spatial",
            Self::Balanced => "balanced",
        }
    }
}

/// One candidate compression pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecPreset {
    /// Canonical spec string, e.g. `shuffle+deflate:4`.
    pub name: String,
    /// Codec name accepted by [`parse_compression_spec`] (`None` = uncompressed).
    pub compression: Option<String>,
    pub complevel: Option<u32>,
    pub shuffle: bool,
    pub fletcher32: bool,
}

impl CodecPreset {
    fn build(
        compression: Option<String>,
        complevel: Option<u32>,
        shuffle: bool,
        fletcher32: bool,
    ) -> Self {
        let mut parts: Vec<String> = Vec::new();
        if shuffle {
            parts.push("shuffle".to_string());
        }
        if let Some(c) = &compression {
            parts.push(match complevel {
                Some(l) => format!("{c}:{l}"),
                None => c.clone(),
            });
        }
        if fletcher32 {
            parts.push("fletcher32".to_string());
        }
        let name = if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join("+")
        };
        Self {
            name,
            compression,
            complevel,
            shuffle,
            fletcher32,
        }
    }

    /// Parse `none`, `deflate:4`, `shuffle+zstd:3`, `shuffle+deflate:9+fletcher32`, ...
    pub fn parse(spec: &str) -> Result<Self> {
        let mut compression: Option<String> = None;
        let mut complevel: Option<u32> = None;
        let mut shuffle = false;
        let mut fletcher32 = false;
        for tok in spec.split('+') {
            let t = tok.trim().to_ascii_lowercase();
            match t.as_str() {
                "" => {
                    return Err(OpsError::InvalidOption(format!(
                        "empty token in codec preset '{spec}'"
                    )));
                }
                "none" => {}
                "shuffle" => shuffle = true,
                "fletcher32" => fletcher32 = true,
                other => {
                    if compression.is_some() {
                        return Err(OpsError::InvalidOption(format!(
                            "codec preset '{spec}' names more than one compression codec"
                        )));
                    }
                    let (name, level) = match other.split_once(':') {
                        Some((n, l)) => {
                            let lvl = l.parse::<u32>().map_err(|_| {
                                OpsError::InvalidOption(format!(
                                    "invalid compression level '{l}' in codec preset '{spec}'"
                                ))
                            })?;
                            (n.to_string(), Some(lvl))
                        }
                        None => (other.to_string(), None),
                    };
                    parse_compression_spec(&name, level, None, None, 1)?;
                    compression = Some(name);
                    complevel = level;
                }
            }
        }
        Ok(Self::build(compression, complevel, shuffle, fletcher32))
    }

    fn var_codec(&self) -> RepackVarCodec {
        RepackVarCodec {
            compression: self.compression.clone(),
            complevel: self.complevel,
            shuffle: self.shuffle,
            fletcher32: self.fletcher32,
        }
    }
}

/// Parse an explicit lossy quantization spec (`bitround:N` or `granular:N`).
pub fn parse_quantize_spec(raw: &str) -> Result<QuantizeConfig> {
    let (mode_raw, prec_raw) = raw.trim().split_once(':').ok_or_else(|| {
        OpsError::InvalidOption(format!(
            "quantize spec '{raw}' must look like 'bitround:N' or 'granular:N'"
        ))
    })?;
    let mode = match mode_raw.trim().to_ascii_lowercase().as_str() {
        "bitround" => QuantizeMode::BitRound,
        "granular" | "granularbitround" | "granular_bitround" | "gbr" => {
            QuantizeMode::GranularBitRound
        }
        other => {
            return Err(OpsError::InvalidOption(format!(
                "unsupported quantize mode '{other}'; expected 'bitround' or 'granular'"
            )));
        }
    };
    let precision = prec_raw.trim().parse::<u8>().map_err(|_| {
        OpsError::InvalidOption(format!(
            "invalid quantize precision '{prec_raw}' in '{raw}'"
        ))
    })?;
    Ok(QuantizeConfig::new(mode, precision))
}

fn quantize_label(cfg: &QuantizeConfig) -> String {
    let mode = match cfg.mode {
        QuantizeMode::BitRound => "bitround",
        QuantizeMode::GranularBitRound => "granular",
        QuantizeMode::BitGroom => "bitgroom",
    };
    format!("{mode}:{}", cfg.precision)
}

/// Typed advisor/repacker configuration (no hidden tunables).
#[derive(Debug, Clone)]
pub struct OptimizeConfig {
    /// Read pattern the recommendation is ranked for.
    pub access: AccessPattern,
    /// Target uncompressed chunk size in bytes used to generate candidate layouts.
    pub target_chunk_bytes: u64,
    /// Maximum bytes sampled per variable for in-memory benchmarking.
    pub sample_budget_bytes: u64,
    /// Candidate codec presets crossed with every candidate layout.
    pub codecs: Vec<CodecPreset>,
    /// Explicit opt-in lossy quantization (`None` keeps every value bit-exact).
    pub quantize: Option<QuantizeConfig>,
    /// Restrict analysis to these variable names or paths.
    pub variables: Option<Vec<String>>,
    /// Name of the time dimension (default: unlimited dim, CF time coordinate, then axis 0).
    pub time_dim: Option<String>,
    /// Cold-open probe repetitions whose median latency is reported.
    pub probe_repeats: usize,
    /// Measure wall-clock read latency (informational; never used for ranking).
    pub measure_latency: bool,
    /// Skip variables smaller than this many bytes.
    pub min_variable_bytes: u64,
    /// Include the file's current chunk layout as a candidate.
    pub include_current_layout: bool,
    /// Convert classic inputs to NetCDF-4 when repacking.
    pub convert_classic_to_nc4: bool,
    /// Verify a bit-exact round trip after a lossless repack.
    pub verify_roundtrip: bool,
    /// Slab size for round-trip verification.
    pub verify_slab_bytes: u64,
    /// Working-memory ceiling for the repack.
    pub max_mem_bytes: Option<u128>,
    /// Staging directory for two-stage spill during repack.
    pub temp_dir: Option<PathBuf>,
    /// Append a CF `history` entry to the repacked output.
    pub append_history: bool,
    /// Custom history text.
    pub history_entry: Option<String>,
    /// Worker thread budget for the repack.
    pub jobs: Option<usize>,
    /// Security and resource limits forwarded to the readers.
    pub open_limits: OpenLimits,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            access: AccessPattern::Balanced,
            target_chunk_bytes: DEFAULT_TARGET_CHUNK_BYTES,
            sample_budget_bytes: DEFAULT_SAMPLE_BUDGET_BYTES,
            codecs: vec![
                CodecPreset::build(None, None, false, false),
                CodecPreset::build(Some("deflate".into()), Some(4), false, false),
                CodecPreset::build(Some("deflate".into()), Some(4), true, false),
                CodecPreset::build(Some("deflate".into()), Some(9), true, false),
            ],
            quantize: None,
            variables: None,
            time_dim: None,
            probe_repeats: DEFAULT_PROBE_REPEATS,
            measure_latency: true,
            min_variable_bytes: DEFAULT_MIN_VARIABLE_BYTES,
            include_current_layout: true,
            convert_classic_to_nc4: true,
            verify_roundtrip: true,
            verify_slab_bytes: DEFAULT_VERIFY_SLAB_BYTES,
            max_mem_bytes: None,
            temp_dir: None,
            append_history: true,
            history_entry: None,
            jobs: None,
            open_limits: OpenLimits::default(),
        }
    }
}

impl OptimizeConfig {
    fn validate(&self) -> Result<()> {
        if self.target_chunk_bytes == 0 {
            return Err(OpsError::InvalidOption(
                "target_chunk_bytes must be >= 1".into(),
            ));
        }
        if self.sample_budget_bytes == 0 {
            return Err(OpsError::InvalidOption(
                "sample_budget_bytes must be >= 1".into(),
            ));
        }
        if self.codecs.is_empty() {
            return Err(OpsError::InvalidOption(
                "at least one codec preset is required".into(),
            ));
        }
        if self.measure_latency && self.probe_repeats == 0 {
            return Err(OpsError::InvalidOption(
                "probe_repeats must be >= 1 when measure_latency is enabled".into(),
            ));
        }
        if self.verify_slab_bytes == 0 {
            return Err(OpsError::InvalidOption(
                "verify_slab_bytes must be >= 1".into(),
            ));
        }
        Ok(())
    }
}

/// Benchmarked chunk layout x codec combination for one variable.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateMetrics {
    /// `current`, `timeseries`, `spatial`, or `balanced`.
    pub layout: String,
    pub chunk_shape: Vec<u64>,
    pub codec: String,
    /// Uncompressed bytes in one full chunk.
    pub chunk_bytes: u64,
    /// Analytic read amplification of a full-time-series probe at one cell.
    pub timeseries_amplification: f64,
    /// Analytic read amplification of a full-field probe at one time step.
    pub spatial_amplification: f64,
    /// Amplification for the configured [`AccessPattern`].
    pub access_amplification: f64,
    /// Chunk-stored bytes of the sample.
    pub sample_stored_bytes: u64,
    /// `sample_bytes / sample_stored_bytes`.
    pub compression_ratio: f64,
    /// Sample ratio extrapolated to the full variable.
    pub estimated_stored_bytes: u64,
    /// Median cold-read latency of the time-series probe on the sample (ms).
    pub timeseries_latency_ms: Option<f64>,
    /// Median cold-read latency of the spatial probe on the sample (ms).
    pub spatial_latency_ms: Option<f64>,
    /// Zero-based deterministic rank within the variable.
    pub rank: usize,
}

/// Quantization error measured on the sample (only with an explicit opt-in).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizationError {
    pub max_abs_error: f64,
    pub max_rel_error: f64,
}

/// Advice for a single variable.
#[derive(Debug, Clone, PartialEq)]
pub struct VariableAdvice {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub time_axis: Option<usize>,
    pub logical_bytes: u64,
    pub current_chunks: Option<Vec<u64>>,
    pub current_filters: Vec<String>,
    pub current_stored_bytes: Option<u64>,
    pub sample_shape: Vec<u64>,
    pub sample_bytes: u64,
    pub skipped: Option<String>,
    pub notes: Vec<String>,
    pub quantization: Option<QuantizationError>,
    /// Index into `candidates` of the top-ranked candidate.
    pub recommended: Option<usize>,
    pub candidates: Vec<CandidateMetrics>,
}

impl VariableAdvice {
    fn skipped(
        name: String,
        dtype: &NcType,
        shape: Vec<u64>,
        logical_bytes: u64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            name,
            dtype: format!("{dtype:?}"),
            shape,
            time_axis: None,
            logical_bytes,
            current_chunks: None,
            current_filters: Vec::new(),
            current_stored_bytes: None,
            sample_shape: Vec::new(),
            sample_bytes: 0,
            skipped: Some(reason.into()),
            notes: Vec::new(),
            quantization: None,
            recommended: None,
            candidates: Vec::new(),
        }
    }

    /// Return the recommended candidate, if any.
    pub fn best(&self) -> Option<&CandidateMetrics> {
        self.recommended.and_then(|i| self.candidates.get(i))
    }
}

/// Result of applying the recommendations with [`optimize_netcdf`].
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedRepack {
    pub output_path: PathBuf,
    pub input_bytes: u64,
    pub output_bytes: u64,
    /// `true` when every verifiable variable matched bit for bit (lossless runs only).
    pub roundtrip_verified: Option<bool>,
    pub verified_variables: usize,
    pub unverifiable_variables: Vec<String>,
    /// Variables whose values were quantized (explicit opt-in only).
    pub lossy_variables: Vec<String>,
    pub repacked_variables: Vec<String>,
}

/// Full advisor report.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizeReport {
    pub input_path: PathBuf,
    pub format: String,
    pub access: String,
    pub target_chunk_bytes: u64,
    pub sample_budget_bytes: u64,
    pub codecs: Vec<String>,
    pub quantize: Option<String>,
    pub lossless: bool,
    pub probe_repeats: usize,
    pub measure_latency: bool,
    pub min_variable_bytes: u64,
    pub variables: Vec<VariableAdvice>,
    pub applied: Option<AppliedRepack>,
}

fn json_u64_vec(jw: &mut JsonWriter, vals: &[u64]) {
    jw.u64_slice(vals);
}

fn json_str_vec(jw: &mut JsonWriter, vals: &[String]) {
    jw.ch('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            jw.ch(',');
        }
        jw.string(v);
    }
    jw.ch(']');
}

impl CandidateMetrics {
    fn write_json(&self, jw: &mut JsonWriter) {
        jw.ch('{');
        let mut f = true;
        jw.kv_usize(&mut f, "rank", self.rank);
        jw.kv_str(&mut f, "layout", &self.layout);
        jw.key(&mut f, "chunk_shape");
        json_u64_vec(jw, &self.chunk_shape);
        jw.kv_str(&mut f, "codec", &self.codec);
        jw.kv_u64(&mut f, "chunk_bytes", self.chunk_bytes);
        jw.kv_f64_or_null(
            &mut f,
            "timeseries_amplification",
            self.timeseries_amplification,
        );
        jw.kv_f64_or_null(&mut f, "spatial_amplification", self.spatial_amplification);
        jw.kv_f64_or_null(&mut f, "access_amplification", self.access_amplification);
        jw.kv_u64(&mut f, "sample_stored_bytes", self.sample_stored_bytes);
        jw.kv_f64_or_null(&mut f, "compression_ratio", self.compression_ratio);
        jw.kv_u64(
            &mut f,
            "estimated_stored_bytes",
            self.estimated_stored_bytes,
        );
        jw.key(&mut f, "timeseries_latency_ms");
        jw.opt_f64_or_string(self.timeseries_latency_ms);
        jw.key(&mut f, "spatial_latency_ms");
        jw.opt_f64_or_string(self.spatial_latency_ms);
        jw.ch('}');
    }
}

impl VariableAdvice {
    fn write_json(&self, jw: &mut JsonWriter) {
        jw.ch('{');
        let mut f = true;
        jw.kv_str(&mut f, "name", &self.name);
        jw.kv_str(&mut f, "dtype", &self.dtype);
        jw.key(&mut f, "shape");
        json_u64_vec(jw, &self.shape);
        jw.key(&mut f, "time_axis");
        jw.opt_u64(self.time_axis.map(|a| a as u64));
        jw.kv_u64(&mut f, "logical_bytes", self.logical_bytes);
        jw.kv_opt_u64_slice(&mut f, "current_chunks", self.current_chunks.as_deref());
        jw.key(&mut f, "current_filters");
        json_str_vec(jw, &self.current_filters);
        jw.kv_opt_u64(&mut f, "current_stored_bytes", self.current_stored_bytes);
        jw.key(&mut f, "sample_shape");
        json_u64_vec(jw, &self.sample_shape);
        jw.kv_u64(&mut f, "sample_bytes", self.sample_bytes);
        jw.kv_opt_str(&mut f, "skipped", self.skipped.as_deref());
        jw.key(&mut f, "notes");
        json_str_vec(jw, &self.notes);
        jw.key(&mut f, "quantization");
        match self.quantization {
            Some(q) => {
                jw.ch('{');
                let mut qf = true;
                jw.kv_f64_or_null(&mut qf, "max_abs_error", q.max_abs_error);
                jw.kv_f64_or_null(&mut qf, "max_rel_error", q.max_rel_error);
                jw.ch('}');
            }
            None => jw.raw("null"),
        }
        jw.key(&mut f, "recommended");
        jw.opt_u64(self.recommended.map(|i| i as u64));
        jw.key(&mut f, "candidates");
        jw.ch('[');
        for (i, c) in self.candidates.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            c.write_json(jw);
        }
        jw.ch(']');
        jw.ch('}');
    }
}

impl OptimizeReport {
    /// Serialize the report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(1024);
        jw.ch('{');
        let mut f = true;
        jw.kv_str(&mut f, "input_path", &self.input_path.display().to_string());
        jw.kv_str(&mut f, "format", &self.format);
        jw.kv_str(&mut f, "access", &self.access);
        jw.kv_u64(&mut f, "target_chunk_bytes", self.target_chunk_bytes);
        jw.kv_u64(&mut f, "sample_budget_bytes", self.sample_budget_bytes);
        jw.key(&mut f, "codecs");
        json_str_vec(&mut jw, &self.codecs);
        jw.kv_opt_str(&mut f, "quantize", self.quantize.as_deref());
        jw.kv_bool(&mut f, "lossless", self.lossless);
        jw.kv_usize(&mut f, "probe_repeats", self.probe_repeats);
        jw.kv_bool(&mut f, "measure_latency", self.measure_latency);
        jw.kv_u64(&mut f, "min_variable_bytes", self.min_variable_bytes);
        jw.key(&mut f, "variables");
        jw.ch('[');
        for (i, v) in self.variables.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            v.write_json(&mut jw);
        }
        jw.ch(']');
        jw.key(&mut f, "applied");
        match &self.applied {
            Some(a) => {
                jw.ch('{');
                let mut af = true;
                jw.kv_str(&mut af, "output_path", &a.output_path.display().to_string());
                jw.kv_u64(&mut af, "input_bytes", a.input_bytes);
                jw.kv_u64(&mut af, "output_bytes", a.output_bytes);
                jw.key(&mut af, "roundtrip_verified");
                match a.roundtrip_verified {
                    Some(b) => jw.bool(b),
                    None => jw.raw("null"),
                }
                jw.kv_usize(&mut af, "verified_variables", a.verified_variables);
                jw.key(&mut af, "unverifiable_variables");
                json_str_vec(&mut jw, &a.unverifiable_variables);
                jw.key(&mut af, "lossy_variables");
                json_str_vec(&mut jw, &a.lossy_variables);
                jw.key(&mut af, "repacked_variables");
                json_str_vec(&mut jw, &a.repacked_variables);
                jw.ch('}');
            }
            None => jw.raw("null"),
        }
        jw.ch('}');
        jw.into_string()
    }
}

fn product_u128(dims: &[u64]) -> u128 {
    dims.iter()
        .fold(1u128, |acc, &d| acc.saturating_mul(u128::from(d)))
}

fn bytes_u64(elems: u128, elem_size: u64) -> u64 {
    u64::try_from(elems.saturating_mul(u128::from(elem_size))).unwrap_or(u64::MAX)
}

/// Analytic `(timeseries, spatial)` chunk read amplification (`touched chunk bytes / logical bytes`).
///
/// The time-series probe reads every time step at one grid cell; the spatial probe reads every
/// non-time cell at one time step. `chunk` is clipped to `shape` before evaluation.
pub fn chunk_amplification(shape: &[u64], chunk: &[u64], time_axis: usize) -> (f64, f64) {
    let rank = shape.len();
    if rank == 0 || chunk.len() != rank || time_axis >= rank || shape.contains(&0) {
        return (0.0, 0.0);
    }
    let clipped: Vec<u64> = chunk
        .iter()
        .zip(shape)
        .map(|(&c, &s)| c.clamp(1, s))
        .collect();
    let chunk_elems = product_u128(&clipped);
    let ts_touched = u128::from(shape[time_axis].div_ceil(clipped[time_axis]));
    let ts_amp = (ts_touched * chunk_elems) as f64 / (shape[time_axis] as f64);
    let mut sp_touched = 1u128;
    let mut sp_logical = 1u128;
    for d in 0..rank {
        if d == time_axis {
            continue;
        }
        sp_touched = sp_touched.saturating_mul(u128::from(shape[d].div_ceil(clipped[d])));
        sp_logical = sp_logical.saturating_mul(u128::from(shape[d]));
    }
    let sp_amp = (sp_touched.saturating_mul(chunk_elems)) as f64 / (sp_logical.max(1) as f64);
    (ts_amp, sp_amp)
}

fn grow_axes(chunk: &mut [u64], shape: &[u64], target_elems: u128, order: &[usize]) {
    loop {
        let mut progressed = false;
        for &axis in order {
            if chunk[axis] >= shape[axis] {
                continue;
            }
            let next = chunk[axis].saturating_mul(2).min(shape[axis]);
            let prev = chunk[axis];
            chunk[axis] = next;
            if product_u128(chunk) <= target_elems {
                progressed = true;
            } else {
                chunk[axis] = prev;
            }
        }
        if !progressed {
            break;
        }
    }
}

fn axes_by_extent_desc(shape: &[u64], skip: Option<usize>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..shape.len()).filter(|&d| Some(d) != skip).collect();
    order.sort_by_key(|&d| (Reverse(shape[d]), d));
    order
}

/// Candidate chunk shape favouring long time runs (`timeseries` access).
pub fn timeseries_chunks(shape: &[u64], elem_size: u64, target_bytes: u64, t: usize) -> Vec<u64> {
    let target_elems = u128::from((target_bytes / elem_size.max(1)).max(1));
    let mut chunk = vec![1u64; shape.len()];
    let t_len = u128::from(shape[t]).min(target_elems);
    chunk[t] = u64::try_from(t_len).unwrap_or(1).max(1);
    let order = axes_by_extent_desc(shape, Some(t));
    grow_axes(&mut chunk, shape, target_elems, &order);
    chunk
}

/// Candidate chunk shape favouring whole spatial fields per time step (`spatial` access).
pub fn spatial_chunks(shape: &[u64], elem_size: u64, target_bytes: u64, t: usize) -> Vec<u64> {
    let target_elems = u128::from((target_bytes / elem_size.max(1)).max(1));
    let mut chunk: Vec<u64> = shape.iter().map(|&s| s.max(1)).collect();
    chunk[t] = 1;
    while product_u128(&chunk) > target_elems {
        let pick = (0..chunk.len())
            .filter(|&d| d != t && chunk[d] > 1)
            .max_by_key(|&d| (chunk[d], Reverse(d)));
        match pick {
            Some(d) => chunk[d] = chunk[d].div_ceil(2),
            None => break,
        }
    }
    chunk
}

/// Candidate chunk shape with near-equal edges (`balanced` access).
pub fn balanced_chunks(shape: &[u64], elem_size: u64, target_bytes: u64) -> Vec<u64> {
    let target_elems = u128::from((target_bytes / elem_size.max(1)).max(1));
    let rank = u32::try_from(shape.len()).unwrap_or(1).max(1);
    let mut edge = 1u128;
    while (edge + 1)
        .checked_pow(rank)
        .is_some_and(|p| p <= target_elems)
    {
        edge += 1;
    }
    let mut chunk: Vec<u64> = shape
        .iter()
        .map(|&s| u64::try_from(edge).unwrap_or(u64::MAX).min(s).max(1))
        .collect();
    let order = axes_by_extent_desc(shape, None);
    grow_axes(&mut chunk, shape, target_elems, &order);
    chunk
}

fn sample_shape_for(shape: &[u64], elem_size: u64, budget: u64) -> Vec<u64> {
    let mut s = shape.to_vec();
    while bytes_u64(product_u128(&s), elem_size) > budget {
        let pick = (0..s.len()).max_by_key(|&d| (s[d], Reverse(d)));
        match pick {
            Some(d) if s[d] > 1 => s[d] = s[d].div_ceil(2),
            _ => break,
        }
    }
    s
}

fn is_numeric_type(dtype: &NcType) -> bool {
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

fn resolve_time_axis(nc: &NcFile, var: &NcVariable, cfg: &OptimizeConfig) -> usize {
    let dims = var.dimensions();
    if let Some(name) = &cfg.time_dim {
        if let Some(p) = dims.iter().position(|d| &d.name == name) {
            return p;
        }
    }
    if let Some(p) = dims.iter().position(|d| d.is_unlimited) {
        return p;
    }
    for (p, d) in dims.iter().enumerate() {
        let is_time = nc
            .variable(&d.name)
            .ok()
            .and_then(|cv| cv.attribute("units"))
            .and_then(|a| a.value.as_string())
            .is_some_and(|u| u.contains(" since "));
        if is_time {
            return p;
        }
    }
    0
}

fn current_layout(nc: &NcFile, rel_path: &str) -> (Option<Vec<u64>>, Vec<String>, Option<u64>) {
    let Some(h5) = nc.hdf5_file() else {
        return (None, Vec::new(), None);
    };
    let Ok(ds) = crate::common::resolve_h5_dataset(h5, rel_path) else {
        return (None, Vec::new(), None);
    };
    let chunks = ds.chunk_shape().map(<[u64]>::to_vec);
    let filters: Vec<String> = ds
        .filters()
        .iter()
        .map(|f| filter_name(f.id).map_or_else(|| format!("id={}", f.id), str::to_string))
        .collect();
    let stored = chunks.as_ref().and_then(|_| {
        ds.chunk_manifest()
            .ok()
            .map(|m| m.chunks.iter().map(|c| c.length).sum::<u64>())
    });
    (chunks, filters, stored)
}

fn quantization_error(dtype: &NcType, original: &[u8], quantized: &[u8]) -> QuantizationError {
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    let mut visit = |a: f64, b: f64| {
        if a.is_finite() && b.is_finite() {
            let abs = (a - b).abs();
            if abs > max_abs {
                max_abs = abs;
            }
            if a != 0.0 {
                let rel = abs / a.abs();
                if rel > max_rel {
                    max_rel = rel;
                }
            }
        }
    };
    match dtype {
        NcType::Float => {
            for (x, y) in original.chunks_exact(4).zip(quantized.chunks_exact(4)) {
                visit(
                    f64::from(f32::from_le_bytes([x[0], x[1], x[2], x[3]])),
                    f64::from(f32::from_le_bytes([y[0], y[1], y[2], y[3]])),
                );
            }
        }
        NcType::Double => {
            for (x, y) in original.chunks_exact(8).zip(quantized.chunks_exact(8)) {
                visit(
                    f64::from_le_bytes([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]]),
                    f64::from_le_bytes([y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7]]),
                );
            }
        }
        _ => {}
    }
    QuantizationError {
        max_abs_error: max_abs,
        max_rel_error: max_rel,
    }
}

fn median_ms(mut samples: Vec<f64>) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    Some(samples[samples.len() / 2])
}

struct BenchOutcome {
    stored_bytes: u64,
    ts_latency_ms: Option<f64>,
    sp_latency_ms: Option<f64>,
}

struct BenchInput<'a> {
    dtype: &'a NcType,
    sample_shape: &'a [u64],
    sample: &'a [u8],
    time_axis: usize,
}

fn probe_selection(
    sample_shape: &[u64],
    time_axis: usize,
    full_time: bool,
) -> Result<netcdf_core::NcSliceInfo> {
    let count: Vec<u64> = sample_shape
        .iter()
        .enumerate()
        .map(|(d, &s)| if (d == time_axis) == full_time { s } else { 1 })
        .collect();
    slice_for_box(&vec![0u64; sample_shape.len()], &count)
}

fn bench_candidate(
    input: &BenchInput<'_>,
    chunk: &[u64],
    codec: &CodecPreset,
    cfg: &OptimizeConfig,
) -> Result<BenchOutcome> {
    let clipped: Vec<u64> = chunk
        .iter()
        .zip(input.sample_shape)
        .map(|(&c, &s)| c.clamp(1, s))
        .collect();
    let filters = resolve_var_filters(
        input.dtype,
        Some(&clipped),
        None,
        VarFilterOptions {
            compression: codec.compression.as_deref(),
            complevel: codec.complevel,
            shuffle: codec.shuffle,
            blosc_shuffle: None,
            blocksize: None,
            fletcher32: codec.fletcher32,
        },
    )?;
    let mut sb = Nc4SinkBuilder::new(NcFormat::Nc4);
    let dim_ids: Vec<usize> = input
        .sample_shape
        .iter()
        .enumerate()
        .map(|(i, &s)| sb.add_dim(format!("d{i}"), s, false))
        .collect();
    sb.add_var(SinkVar {
        path: "v".to_string(),
        datatype: nc_type_to_h5(input.dtype)?,
        dims: dim_ids,
        shape: input.sample_shape.to_vec(),
        chunk_shape: Some(clipped),
        filters,
        fill_value: None,
        fill_time: None,
        attributes: Vec::new(),
    });
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut sink = sb.create(&mut cursor)?;
        let origin = vec![0u64; input.sample_shape.len()];
        sink.write_slab(0, &origin, input.sample_shape, input.sample)?;
        let _ = sink.finish()?;
    }
    let file_bytes = cursor.into_inner();
    let shared_storage: hdf5_reader::storage::DynStorage =
        std::sync::Arc::new(hdf5_reader::BytesStorage::new(file_bytes));
    let h5 = hdf5_reader::Hdf5File::from_storage(std::sync::Arc::clone(&shared_storage))?;
    let manifest = h5.dataset("/v")?.chunk_manifest()?;
    let stored_bytes: u64 = manifest.chunks.iter().map(|c| c.length).sum();

    let (mut ts_ms, mut sp_ms) = (Vec::new(), Vec::new());
    if cfg.measure_latency {
        let ts_sel = probe_selection(input.sample_shape, input.time_axis, true)?;
        let sp_sel = probe_selection(input.sample_shape, input.time_axis, false)?;
        for _ in 0..cfg.probe_repeats {
            let nc = NcFile::from_storage_with_options(
                std::sync::Arc::clone(&shared_storage),
                cfg.open_limits.to_nc_open_options(),
            )?;
            let t0 = Instant::now();
            let _ = read_var_slab_bytes_le(&nc, "v", input.dtype, &ts_sel)?;
            ts_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let nc = NcFile::from_storage_with_options(
                std::sync::Arc::clone(&shared_storage),
                cfg.open_limits.to_nc_open_options(),
            )?;
            let t1 = Instant::now();
            let _ = read_var_slab_bytes_le(&nc, "v", input.dtype, &sp_sel)?;
            sp_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(BenchOutcome {
        stored_bytes,
        ts_latency_ms: median_ms(ts_ms),
        sp_latency_ms: median_ms(sp_ms),
    })
}

fn variable_selected(cfg: &OptimizeConfig, rel_path: &str, leaf: &str) -> bool {
    match &cfg.variables {
        None => true,
        Some(list) => list
            .iter()
            .any(|n| n.trim_matches('/') == rel_path || n == leaf),
    }
}

fn advise_variable(
    nc: &NcFile,
    rel_path: &str,
    var: &NcVariable,
    cfg: &OptimizeConfig,
) -> Result<VariableAdvice> {
    let shape = var.shape();
    let elem_size = u64::try_from(var.dtype.size().unwrap_or(1)).unwrap_or(1);
    let logical_bytes = bytes_u64(product_u128(&shape), elem_size);
    let name = rel_path.to_string();
    if !is_numeric_type(&var.dtype) {
        return Ok(VariableAdvice::skipped(
            name,
            &var.dtype,
            shape,
            logical_bytes,
            "non-numeric dtype",
        ));
    }
    if shape.len() < 2 {
        return Ok(VariableAdvice::skipped(
            name,
            &var.dtype,
            shape,
            logical_bytes,
            "rank < 2 has no layout choice",
        ));
    }
    if shape.contains(&0) {
        return Ok(VariableAdvice::skipped(
            name,
            &var.dtype,
            shape,
            logical_bytes,
            "empty variable",
        ));
    }
    if logical_bytes < cfg.min_variable_bytes {
        return Ok(VariableAdvice::skipped(
            name,
            &var.dtype,
            shape,
            logical_bytes,
            "below min_variable_bytes",
        ));
    }

    let time_axis = resolve_time_axis(nc, var, cfg);
    let (current_chunks, current_filters, current_stored) = current_layout(nc, rel_path);
    let mut notes = Vec::new();

    let mut layouts: Vec<(&str, Vec<u64>)> = Vec::new();
    if cfg.include_current_layout {
        if let Some(cc) = &current_chunks {
            layouts.push(("current", cc.clone()));
        }
    }
    layouts.push((
        "timeseries",
        timeseries_chunks(&shape, elem_size, cfg.target_chunk_bytes, time_axis),
    ));
    layouts.push((
        "spatial",
        spatial_chunks(&shape, elem_size, cfg.target_chunk_bytes, time_axis),
    ));
    layouts.push((
        "balanced",
        balanced_chunks(&shape, elem_size, cfg.target_chunk_bytes),
    ));
    let mut seen: Vec<Vec<u64>> = Vec::new();
    layouts.retain(|(_, c)| {
        if seen.contains(c) {
            false
        } else {
            seen.push(c.clone());
            true
        }
    });

    let sample_shape = sample_shape_for(&shape, elem_size, cfg.sample_budget_bytes);
    let sample_elems = product_u128(&sample_shape);
    let sample_bytes = bytes_u64(sample_elems, elem_size);
    if sample_shape != shape {
        notes.push(format!(
            "benchmarked on a deterministic leading sample {sample_shape:?} of {shape:?}; chunk shapes are clipped to the sample"
        ));
    }
    let sel = slice_for_box(&vec![0u64; shape.len()], &sample_shape)?;
    let mut sample = read_var_slab_bytes_le(nc, rel_path, &var.dtype, &sel)?;
    let mut quantization = None;
    if let Some(q) = &cfg.quantize {
        if matches!(var.dtype, NcType::Float | NcType::Double) {
            let original = sample.clone();
            let fill_le = extract_fill_bytes_le(
                &var.attributes,
                &var.dtype,
                usize::try_from(elem_size).unwrap_or(1),
            );
            quantize_bytes_slab(
                &var.dtype,
                &mut sample,
                q,
                QuantizeSliceCtx {
                    full_shape: &sample_shape,
                    origin: None,
                    slab_shape: &sample_shape,
                    fill_le: fill_le.as_deref(),
                    attrs: &var.attributes,
                },
            )?;
            quantization = Some(quantization_error(&var.dtype, &original, &sample));
        } else {
            notes.push("quantize ignored for non-floating-point dtype".to_string());
        }
    }

    let input = BenchInput {
        dtype: &var.dtype,
        sample_shape: &sample_shape,
        sample: &sample,
        time_axis,
    };
    let full_elems = product_u128(&shape);
    let mut candidates: Vec<CandidateMetrics> = Vec::new();
    for (label, chunk) in &layouts {
        let clipped: Vec<u64> = chunk
            .iter()
            .zip(&shape)
            .map(|(&c, &s)| c.clamp(1, s))
            .collect();
        let (ts_amp, sp_amp) = chunk_amplification(&shape, &clipped, time_axis);
        let access_amp = match cfg.access {
            AccessPattern::TimeSeries => ts_amp,
            AccessPattern::Spatial => sp_amp,
            AccessPattern::Balanced => (ts_amp + sp_amp) / 2.0,
        };
        for codec in &cfg.codecs {
            let outcome = match bench_candidate(&input, &clipped, codec, cfg) {
                Ok(o) => o,
                Err(e) => {
                    notes.push(format!(
                        "codec '{}' on layout '{label}' unavailable: {e}",
                        codec.name
                    ));
                    continue;
                }
            };
            let ratio = if outcome.stored_bytes == 0 {
                0.0
            } else {
                sample_bytes as f64 / outcome.stored_bytes as f64
            };
            let estimated = u64::try_from(
                u128::from(outcome.stored_bytes).saturating_mul(full_elems) / sample_elems.max(1),
            )
            .unwrap_or(u64::MAX);
            candidates.push(CandidateMetrics {
                layout: (*label).to_string(),
                chunk_shape: clipped.clone(),
                codec: codec.name.clone(),
                chunk_bytes: bytes_u64(product_u128(&clipped), elem_size),
                timeseries_amplification: ts_amp,
                spatial_amplification: sp_amp,
                access_amplification: access_amp,
                sample_stored_bytes: outcome.stored_bytes,
                compression_ratio: ratio,
                estimated_stored_bytes: estimated,
                timeseries_latency_ms: outcome.ts_latency_ms,
                spatial_latency_ms: outcome.sp_latency_ms,
                rank: 0,
            });
        }
    }
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (&candidates[a], &candidates[b]);
        x.access_amplification
            .total_cmp(&y.access_amplification)
            .then_with(|| y.compression_ratio.total_cmp(&x.compression_ratio))
            .then_with(|| x.chunk_bytes.cmp(&y.chunk_bytes))
            .then_with(|| x.codec.cmp(&y.codec))
            .then_with(|| x.layout.cmp(&y.layout))
    });
    for (rank, &idx) in order.iter().enumerate() {
        candidates[idx].rank = rank;
    }
    let recommended = order.first().copied();

    Ok(VariableAdvice {
        name,
        dtype: format!("{:?}", var.dtype),
        shape,
        time_axis: Some(time_axis),
        logical_bytes,
        current_chunks,
        current_filters,
        current_stored_bytes: current_stored,
        sample_shape,
        sample_bytes,
        skipped: None,
        notes,
        quantization,
        recommended,
        candidates,
    })
}

fn build_report(
    input: &Path,
    nc: &NcFile,
    cfg: &OptimizeConfig,
    variables: Vec<VariableAdvice>,
) -> OptimizeReport {
    OptimizeReport {
        input_path: input.to_path_buf(),
        format: format!("{:?}", nc.format()),
        access: cfg.access.as_str().to_string(),
        target_chunk_bytes: cfg.target_chunk_bytes,
        sample_budget_bytes: cfg.sample_budget_bytes,
        codecs: cfg.codecs.iter().map(|c| c.name.clone()).collect(),
        quantize: cfg.quantize.as_ref().map(quantize_label),
        lossless: cfg.quantize.is_none(),
        probe_repeats: cfg.probe_repeats,
        measure_latency: cfg.measure_latency,
        min_variable_bytes: cfg.min_variable_bytes,
        variables,
        applied: None,
    }
}

/// Analyse `input` and return the advisor report (no output file is written).
pub fn analyze_netcdf(input: impl AsRef<Path>, cfg: &OptimizeConfig) -> Result<OptimizeReport> {
    analyze_netcdf_inner(input.as_ref(), cfg)
}

fn analyze_netcdf_inner(input: &Path, cfg: &OptimizeConfig) -> Result<OptimizeReport> {
    cfg.validate()?;
    let nc = NcFile::open_with_options(input, cfg.open_limits.to_nc_open_options())?;
    let root = nc.root_group()?;
    let mut advice = Vec::new();
    for lv in discover_variables(root, None) {
        if is_coord_var(&lv.var) {
            continue;
        }
        if !variable_selected(cfg, &lv.rel_path, &lv.var.name) {
            continue;
        }
        advice.push(advise_variable(&nc, &lv.rel_path, &lv.var, cfg)?);
    }
    if let Some(requested) = &cfg.variables {
        for name in requested {
            let norm = name.trim_matches('/');
            if !advice
                .iter()
                .any(|a| a.name == norm || a.name.ends_with(&format!("/{norm}")))
            {
                return Err(OpsError::SchemaMismatch(format!(
                    "requested variable '{name}' not found as a non-coordinate variable"
                )));
            }
        }
    }
    Ok(build_report(input, &nc, cfg, advice))
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

struct VerifyOutcome {
    verified: usize,
    unverifiable: Vec<String>,
}

/// Compare every variable of `input` and `output` byte for byte, slab by slab along axis 0.
pub fn verify_bit_exact(
    input: &Path,
    output: &Path,
    open_limits: OpenLimits,
    slab_bytes: u64,
) -> Result<(usize, Vec<String>)> {
    let a = NcFile::open_with_options(input, open_limits.to_nc_open_options())?;
    let b = NcFile::open_with_options(output, open_limits.to_nc_open_options())?;
    let out = verify_files(&a, &b, slab_bytes)?;
    Ok((out.verified, out.unverifiable))
}

fn verify_files(a: &NcFile, b: &NcFile, slab_bytes: u64) -> Result<VerifyOutcome> {
    let mut verified = 0usize;
    let mut unverifiable = Vec::new();
    for lv in discover_variables(a.root_group()?, None) {
        let path = lv.rel_path.as_str();
        let var_b = b.variable(path).map_err(|_| {
            OpsError::SchemaMismatch(format!("variable '{path}' missing from repacked output"))
        })?;
        let shape = lv.var.shape();
        if shape != var_b.shape() || lv.var.dtype != var_b.dtype {
            return Err(OpsError::SchemaMismatch(format!(
                "variable '{path}' changed shape or dtype during repack"
            )));
        }
        if shape.contains(&0) {
            verified += 1;
            continue;
        }
        if !is_numeric_type(&lv.var.dtype) && lv.var.dtype != NcType::Char {
            unverifiable.push(path.to_string());
            continue;
        }
        let elem = u64::try_from(lv.var.dtype.size().unwrap_or(1))
            .unwrap_or(1)
            .max(1);
        let rows = shape.first().copied().unwrap_or(1).max(1);
        let row_elems = product_u128(shape.get(1..).unwrap_or(&[]));
        let row_bytes = bytes_u64(row_elems, elem).max(1);
        let rows_per_slab = (slab_bytes / row_bytes).clamp(1, rows);
        let mut start = 0u64;
        while start < rows {
            let count = rows_per_slab.min(rows - start);
            let mut origin = vec![0u64; shape.len()];
            let mut cnt = shape.clone();
            if !shape.is_empty() {
                origin[0] = start;
                cnt[0] = count;
            }
            let sel = slice_for_box(&origin, &cnt)?;
            let x = read_var_slab_bytes_le(a, path, &lv.var.dtype, &sel)?;
            let y = read_var_slab_bytes_le(b, path, &lv.var.dtype, &sel)?;
            if x != y {
                return Err(OpsError::SchemaMismatch(format!(
                    "bit-exact round trip failed for '{path}' (rows {start}..{})",
                    start + count
                )));
            }
            start += count;
            if shape.is_empty() {
                break;
            }
        }
        verified += 1;
    }
    Ok(VerifyOutcome {
        verified,
        unverifiable,
    })
}

/// Analyse `input`; when `output` is given, repack it with the top-ranked layout and codec per
/// variable. Lossless repacks are verified bit for bit when `verify_roundtrip` is set.
pub fn optimize_netcdf(
    input: impl AsRef<Path>,
    output: Option<&Path>,
    cfg: &OptimizeConfig,
) -> Result<OptimizeReport> {
    optimize_netcdf_inner(input.as_ref(), output, cfg)
}

fn optimize_netcdf_inner(
    input: &Path,
    output: Option<&Path>,
    cfg: &OptimizeConfig,
) -> Result<OptimizeReport> {
    let mut report = analyze_netcdf_inner(input, cfg)?;
    let Some(output) = output else {
        return Ok(report);
    };
    if output.exists() && same_file(input, output) {
        return Err(OpsError::InvalidOption(
            "output path must differ from the input file".into(),
        ));
    }
    let nc = NcFile::open_with_options(input, cfg.open_limits.to_nc_open_options())?;
    let src_fmt = nc.format();
    let is_nc4_input = is_nc4_write_format(nc_format_to_write(src_fmt));
    if !is_nc4_input && !cfg.convert_classic_to_nc4 {
        return Err(OpsError::Unsupported(
            "optimized chunk layouts require NetCDF-4 output; enable convert_classic_to_nc4".into(),
        ));
    }
    drop(nc);

    let mut ropts = RechunkOptions {
        max_mem_bytes: cfg.max_mem_bytes,
        temp_dir: cfg.temp_dir.clone(),
        jobs: cfg.jobs,
        append_history: cfg.append_history,
        history_entry: cfg.history_entry.clone(),
        open_limits: cfg.open_limits,
        ..RechunkOptions::default()
    };
    if !is_nc4_input {
        ropts.format = Some(netcdf_writer::NcWriteFormat::Nc4);
    }
    let mut codec = RepackCodec {
        per_variable: BTreeMap::new(),
        quantize: cfg.quantize.clone(),
    };
    let mut repacked = Vec::new();
    let mut lossy = Vec::new();
    for adv in &report.variables {
        let Some(best) = adv.best() else { continue };
        let Some(preset) = cfg.codecs.iter().find(|c| c.name == best.codec) else {
            continue;
        };
        ropts
            .variable_chunks
            .insert(adv.name.clone(), best.chunk_shape.clone());
        codec
            .per_variable
            .insert(adv.name.clone(), preset.var_codec());
        repacked.push(adv.name.clone());
        if cfg.quantize.is_some() && matches!(adv.dtype.as_str(), "Float" | "Double") {
            lossy.push(adv.name.clone());
        }
    }
    let input_bytes = std::fs::metadata(input)?.len();
    rechunk_netcdf_ext(input, output, &ropts, &codec)?;
    let output_bytes = std::fs::metadata(output)?.len();

    let lossless = cfg.quantize.is_none();
    let mut roundtrip_verified = None;
    let mut verified_variables = 0usize;
    let mut unverifiable_variables = Vec::new();
    if lossless && cfg.verify_roundtrip {
        match verify_bit_exact(input, output, cfg.open_limits, cfg.verify_slab_bytes) {
            Ok((n, skipped)) => {
                roundtrip_verified = Some(true);
                verified_variables = n;
                unverifiable_variables = skipped;
            }
            Err(e) => {
                let _ = std::fs::remove_file(output);
                return Err(e);
            }
        }
    }
    report.applied = Some(AppliedRepack {
        output_path: output.to_path_buf(),
        input_bytes,
        output_bytes,
        roundtrip_verified,
        verified_variables,
        unverifiable_variables,
        lossy_variables: lossy,
        repacked_variables: repacked,
    });
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hdf5_core::{ByteOrder, Datatype};

    fn f32_type() -> Datatype {
        Datatype::FloatingPoint {
            size: 4,
            byte_order: ByteOrder::LittleEndian,
        }
    }

    /// Write a `(time, lat, lon)` f32 NetCDF-4 file with smooth, compressible data.
    fn write_fixture(path: &Path, shape: [u64; 3], chunks: Option<[u64; 3]>) {
        let mut sb = Nc4SinkBuilder::new(NcFormat::Nc4);
        let t = sb.add_dim("time", shape[0], false);
        let y = sb.add_dim("lat", shape[1], false);
        let x = sb.add_dim("lon", shape[2], false);
        sb.add_var(SinkVar {
            path: "tas".into(),
            datatype: f32_type(),
            dims: vec![t, y, x],
            shape: shape.to_vec(),
            chunk_shape: chunks.map(|c| c.to_vec()),
            filters: Vec::new(),
            fill_value: None,
            fill_time: None,
            attributes: Vec::new(),
        });
        let mut cur = Cursor::new(Vec::new());
        {
            let mut sink = sb.create(&mut cur).unwrap();
            let n = (shape[0] * shape[1] * shape[2]) as usize;
            let mut bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let v = 280.0f32 + ((i % 97) as f32) * 0.03125 + ((i / 4096) as f32) * 0.25;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            if chunks.is_some() {
                sink.write_slab(0, &[0, 0, 0], &shape, &bytes).unwrap();
            } else {
                sink.write_contiguous_at(0, 0, &bytes).unwrap();
            }
            let _ = sink.finish().unwrap();
        }
        std::fs::write(path, cur.into_inner()).unwrap();
    }

    fn quiet_cfg() -> OptimizeConfig {
        OptimizeConfig {
            measure_latency: false,
            sample_budget_bytes: 1 << 20,
            min_variable_bytes: 1,
            ..OptimizeConfig::default()
        }
    }

    #[test]
    fn amplification_matches_hand_computation() {
        // shape (time=100, lat=40, lon=80), chunk (10, 40, 80): one cell touches 10 chunks.
        let (ts, sp) = chunk_amplification(&[100, 40, 80], &[10, 40, 80], 0);
        assert!((ts - 3200.0).abs() < 1e-9, "ts={ts}");
        assert!((sp - 10.0).abs() < 1e-9, "sp={sp}");
        // chunk (1, 40, 80): spatial probe reads exactly one chunk with no waste.
        let (ts1, sp1) = chunk_amplification(&[100, 40, 80], &[1, 40, 80], 0);
        assert!((sp1 - 1.0).abs() < 1e-12);
        assert!((ts1 - 3200.0).abs() < 1e-9);
        // chunk (100, 1, 1): time-series probe reads exactly one chunk with no waste.
        let (ts2, _) = chunk_amplification(&[100, 40, 80], &[100, 1, 1], 0);
        assert!((ts2 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn candidate_layouts_respect_target_and_pattern() {
        let shape = [365u64, 180, 360];
        let target = 4 * 1024 * 1024;
        let ts = timeseries_chunks(&shape, 4, target, 0);
        let sp = spatial_chunks(&shape, 4, target, 0);
        let bal = balanced_chunks(&shape, 4, target);
        for c in [&ts, &sp, &bal] {
            assert!(product_u128(c) * 4 <= u128::from(target));
            assert!(c.iter().zip(&shape).all(|(&c, &s)| (1..=s).contains(&c)));
        }
        assert_eq!(ts[0], 365);
        assert_eq!(sp[0], 1);
        let (ts_a, _) = chunk_amplification(&shape, &ts, 0);
        let (ts_b, _) = chunk_amplification(&shape, &sp, 0);
        assert!(ts_a < ts_b);
        let (_, sp_a) = chunk_amplification(&shape, &sp, 0);
        let (_, sp_b) = chunk_amplification(&shape, &ts, 0);
        assert!(sp_a < sp_b);
    }

    #[test]
    fn spec_parsers_validate_input() {
        assert_eq!(CodecPreset::parse("none").unwrap().name, "none");
        let p = CodecPreset::parse("deflate:4+shuffle").unwrap();
        assert_eq!(p.name, "shuffle+deflate:4");
        assert!(p.shuffle && p.complevel == Some(4));
        assert!(CodecPreset::parse("deflate:x").is_err());
        assert!(CodecPreset::parse("deflate+zlib").is_err());
        let q = parse_quantize_spec("bitround:3").unwrap();
        assert_eq!(q.mode, QuantizeMode::BitRound);
        assert_eq!(q.precision, 3);
        assert!(parse_quantize_spec("bitround").is_err());
        assert!(parse_quantize_spec("zfp:3").is_err());
        assert!(AccessPattern::parse("time-series").is_ok());
        assert!(AccessPattern::parse("diagonal").is_err());
        assert!(OptimizeConfig::default().quantize.is_none());
    }

    #[test]
    fn analysis_is_deterministic_and_ranks_by_access_pattern() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.nc");
        write_fixture(&src, [64, 32, 64], Some([8, 32, 64]));
        let mut cfg = quiet_cfg();
        cfg.access = AccessPattern::TimeSeries;
        cfg.target_chunk_bytes = 64 * 1024;
        let a = analyze_netcdf(&src, &cfg).unwrap().to_json();
        let b = analyze_netcdf(&src, &cfg).unwrap().to_json();
        assert_eq!(a, b);
        let rep = analyze_netcdf(&src, &cfg).unwrap();
        let best = rep.variables[0].best().unwrap();
        assert_eq!(best.rank, 0);
        assert!(best.compression_ratio > 1.0 || best.codec == "none");
        let worst_ts = rep.variables[0]
            .candidates
            .iter()
            .map(|c| c.timeseries_amplification)
            .fold(0.0, f64::max);
        assert!(best.timeseries_amplification <= worst_ts);
    }

    #[test]
    fn lossless_repack_is_bit_exact_and_quantize_is_opt_in() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.nc");
        let dst = dir.path().join("out.nc");
        write_fixture(&src, [32, 32, 32], Some([4, 32, 32]));
        let mut cfg = quiet_cfg();
        cfg.target_chunk_bytes = 32 * 1024;
        let rep = optimize_netcdf(&src, Some(&dst), &cfg).unwrap();
        let applied = rep.applied.unwrap();
        assert_eq!(applied.roundtrip_verified, Some(true));
        assert!(applied.lossy_variables.is_empty());
        assert!(applied.verified_variables >= 1);
        assert!(optimize_netcdf(&src, Some(&src), &cfg).is_err());

        let lossy_dst = dir.path().join("lossy.nc");
        let mut qcfg = cfg.clone();
        qcfg.quantize = Some(parse_quantize_spec("bitround:3").unwrap());
        let qrep = optimize_netcdf(&src, Some(&lossy_dst), &qcfg).unwrap();
        let qa = qrep.applied.unwrap();
        assert_eq!(qa.roundtrip_verified, None);
        assert_eq!(qa.lossy_variables, vec!["tas".to_string()]);
        assert!(!qrep.lossless);
        assert!(qrep.variables[0].quantization.unwrap().max_rel_error > 0.0);
        let verdict = verify_bit_exact(&src, &lossy_dst, OpenLimits::default(), 1 << 20);
        assert!(verdict.is_err(), "bitround must alter values");
    }
}
