//! Structured I/O and chunk-read amplification profiler plus `nc_set_log_level`-style diagnostics.
//!
//! Zero-overhead when disabled: callers attach an [`IoTelemetry`] / [`IoObserver`]
//! explicitly via [`TelemetryStorage`] or profiled read helpers. Hot-path counters
//! use lock-free atomics; detailed trace events are buffered only when requested.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write as _;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use hdf5_reader::storage::DynStorage;
use hdf5_reader::{
    ChunkCache, ChunkCacheConfig, ChunkCacheStats, FileStorage, FilterRegistry, Hdf5File,
    OpenOptions, Storage, StorageBuffer,
};
use netcdf_core::json::JsonWriter;
use netcdf_reader::{NcFile, NcOpenOptions};

use crate::{OpsError, Result};

/// Diagnostic verbosity matching `Unidata/netcdf-c` `nc_set_log_level` (0..=5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
#[repr(u8)]
pub enum LogLevel {
    #[default]
    Off = 0,
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
    Trace = 5,
}

impl LogLevel {
    /// Parse an integer level (`0..=5`) or level name (`off`, `error`, `warn`, `info`, `debug`, `trace`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" => Ok(Self::Off),
            "1" | "error" | "err" => Ok(Self::Error),
            "2" | "warn" | "warning" => Ok(Self::Warn),
            "3" | "info" | "summary" => Ok(Self::Info),
            "4" | "debug" => Ok(Self::Debug),
            "5" | "trace" | "detailed" => Ok(Self::Trace),
            other => Err(OpsError::InvalidOption(format!(
                "invalid log level '{other}'; expected 0..=5 or off/error/warn/info/debug/trace"
            ))),
        }
    }

    /// Parse `NETCDFRUST_LOG_LEVEL` from the environment, defaulting to [`LogLevel::Off`].
    pub fn from_env() -> Self {
        std::env::var("NETCDFRUST_LOG_LEVEL")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
            .unwrap_or(Self::Off)
    }

    /// Construct from a raw numeric level (`>= 5` clamps to [`LogLevel::Trace`]).
    pub const fn from_u8(level: u8) -> Self {
        match level {
            0 => Self::Off,
            1 => Self::Error,
            2 => Self::Warn,
            3 => Self::Info,
            4 => Self::Debug,
            _ => Self::Trace,
        }
    }

    /// Return the lowercase string name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }
}

static GLOBAL_LOG_LEVEL: AtomicU8 = AtomicU8::new(0);

/// Set the global `netcdf-ops` diagnostic log level (mirroring `nc_set_log_level`).
pub fn set_log_level(level: LogLevel) {
    GLOBAL_LOG_LEVEL.store(level as u8, Ordering::Relaxed);
}

/// Read the active global diagnostic log level.
pub fn get_log_level() -> LogLevel {
    LogLevel::from_u8(GLOBAL_LOG_LEVEL.load(Ordering::Relaxed))
}

/// Emit a structured diagnostic line to stderr when `level` is enabled.
pub(crate) fn log_message(level: LogLevel, target: &str, message: &str) {
    let active = get_log_level();
    if active == LogLevel::Off || level > active {
        return;
    }
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(
        stderr,
        "[netcdfrust:{}:{}] {message}",
        level.as_str(),
        target
    );
}

/// Logical I/O phase used to separate metadata, index, and payload byte traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoPhase {
    Metadata,
    Index,
    Payload,
}

impl IoPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Index => "index",
            Self::Payload => "payload",
        }
    }
}

/// HDF5 on-disk index structure category tracked during metadata/chunk walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexKind {
    BTreeV1,
    BTreeV2,
    FixedArray,
    ExtensibleArray,
    FractalHeap,
}

impl IndexKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BTreeV1 => "btree_v1",
            Self::BTreeV2 => "btree_v2",
            Self::FixedArray => "fixed_array",
            Self::ExtensibleArray => "extensible_array",
            Self::FractalHeap => "fractal_heap",
        }
    }
}

/// Configurable thresholds controlling advisory generation and event capture.
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetryConfig {
    /// Capture fine-grained per-read and per-chunk trace events for Chrome Trace JSONL.
    pub record_events: bool,
    /// Upper bound on buffered trace events to prevent unbounded memory growth.
    pub max_events: usize,
    /// Read amplification threshold triggering advisory hints.
    pub read_amp_advisory_threshold: f64,
    /// Maximum byte gap treated as a coalesced sequential read.
    pub coalescing_gap_bytes: u64,
    /// Multiplier applied to unique decoded bytes when recommending `rdcc_nbytes`.
    pub recommended_cache_headroom: f64,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            record_events: false,
            max_events: 100_000,
            read_amp_advisory_threshold: 2.0,
            coalescing_gap_bytes: 0,
            recommended_cache_headroom: 1.25,
        }
    }
}

/// Single captured I/O or decompression event for detailed trace export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoEvent {
    pub ts_ns: u64,
    pub duration_ns: u64,
    pub thread_id: u64,
    pub phase: IoPhase,
    pub name: String,
    pub variable: Option<String>,
    pub offset: u64,
    pub bytes: u64,
    pub filter_id: Option<u16>,
    pub cache_hit: Option<bool>,
}

/// Per-filter decompression counters and wall time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FilterTiming {
    pub filter_id: u16,
    pub calls: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub duration_ns: u64,
}

/// Per-variable I/O, amplification, and chunk-cache metrics.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VariableTelemetry {
    pub name: String,
    pub read_ops: u64,
    pub fetched_bytes: u64,
    pub logical_bytes: u64,
    pub decoded_bytes: u64,
    pub chunks_decoded: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_evictions: u64,
    pub re_decode_count: u64,
    pub read_amplification: f64,
    pub decode_amplification: f64,
    pub advisory_hints: Vec<String>,
}

/// Serializable summary report produced by [`IoTelemetry::report`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IoReport {
    pub read_ops: u64,
    pub metadata_bytes: u64,
    pub index_bytes: u64,
    pub payload_bytes: u64,
    pub fetched_bytes: u64,
    pub logical_bytes: u64,
    pub decoded_bytes: u64,
    pub coalesced_reads: u64,
    pub prefetch_calls: u64,
    pub chunks_decoded: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_evictions: u64,
    pub re_decode_count: u64,
    pub read_amplification: f64,
    pub decode_amplification: f64,
    pub index_node_reads: BTreeMap<String, u64>,
    pub index_max_depth: BTreeMap<String, u64>,
    pub filter_timings: Vec<FilterTiming>,
    pub variables: Vec<VariableTelemetry>,
    pub advisory_hints: Vec<String>,
    pub events: Vec<IoEvent>,
}

impl IoReport {
    /// Serialize this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut jw = JsonWriter::with_capacity(512);
        jw.ch('{');
        let mut first = true;
        jw.kv_u64(&mut first, "read_ops", self.read_ops);
        jw.kv_u64(&mut first, "metadata_bytes", self.metadata_bytes);
        jw.kv_u64(&mut first, "index_bytes", self.index_bytes);
        jw.kv_u64(&mut first, "payload_bytes", self.payload_bytes);
        jw.kv_u64(&mut first, "fetched_bytes", self.fetched_bytes);
        jw.kv_u64(&mut first, "logical_bytes", self.logical_bytes);
        jw.kv_u64(&mut first, "decoded_bytes", self.decoded_bytes);
        jw.kv_u64(&mut first, "coalesced_reads", self.coalesced_reads);
        jw.kv_u64(&mut first, "prefetch_calls", self.prefetch_calls);
        jw.kv_u64(&mut first, "chunks_decoded", self.chunks_decoded);
        jw.kv_u64(&mut first, "cache_hits", self.cache_hits);
        jw.kv_u64(&mut first, "cache_misses", self.cache_misses);
        jw.kv_u64(&mut first, "cache_evictions", self.cache_evictions);
        jw.kv_u64(&mut first, "re_decode_count", self.re_decode_count);
        jw.kv_f64_or_null(&mut first, "read_amplification", self.read_amplification);
        jw.kv_f64_or_null(
            &mut first,
            "decode_amplification",
            self.decode_amplification,
        );

        jw.key(&mut first, "index_node_reads");
        jw.ch('{');
        let mut kf = true;
        for (k, &v) in &self.index_node_reads {
            jw.kv_u64(&mut kf, k, v);
        }
        jw.ch('}');

        jw.key(&mut first, "index_max_depth");
        jw.ch('{');
        let mut df = true;
        for (k, &v) in &self.index_max_depth {
            jw.kv_u64(&mut df, k, v);
        }
        jw.ch('}');

        jw.key(&mut first, "filter_timings");
        jw.ch('[');
        for (i, ft) in self.filter_timings.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut ff = true;
            jw.kv_i32(&mut ff, "filter_id", i32::from(ft.filter_id));
            jw.kv_u64(&mut ff, "calls", ft.calls);
            jw.kv_u64(&mut ff, "input_bytes", ft.input_bytes);
            jw.kv_u64(&mut ff, "output_bytes", ft.output_bytes);
            jw.kv_u64(&mut ff, "duration_ns", ft.duration_ns);
            jw.ch('}');
        }
        jw.ch(']');

        jw.key(&mut first, "variables");
        jw.ch('[');
        for (i, v) in self.variables.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.ch('{');
            let mut vf = true;
            jw.kv_str(&mut vf, "name", &v.name);
            jw.kv_u64(&mut vf, "read_ops", v.read_ops);
            jw.kv_u64(&mut vf, "fetched_bytes", v.fetched_bytes);
            jw.kv_u64(&mut vf, "logical_bytes", v.logical_bytes);
            jw.kv_u64(&mut vf, "decoded_bytes", v.decoded_bytes);
            jw.kv_u64(&mut vf, "chunks_decoded", v.chunks_decoded);
            jw.kv_u64(&mut vf, "cache_hits", v.cache_hits);
            jw.kv_u64(&mut vf, "cache_misses", v.cache_misses);
            jw.kv_u64(&mut vf, "cache_evictions", v.cache_evictions);
            jw.kv_u64(&mut vf, "re_decode_count", v.re_decode_count);
            jw.kv_f64_or_null(&mut vf, "read_amplification", v.read_amplification);
            jw.kv_f64_or_null(&mut vf, "decode_amplification", v.decode_amplification);
            jw.key(&mut vf, "advisory_hints");
            jw.ch('[');
            for (hi, h) in v.advisory_hints.iter().enumerate() {
                if hi > 0 {
                    jw.ch(',');
                }
                jw.string(h);
            }
            jw.raw("]}");
        }
        jw.ch(']');

        jw.key(&mut first, "advisory_hints");
        jw.ch('[');
        for (i, h) in self.advisory_hints.iter().enumerate() {
            if i > 0 {
                jw.ch(',');
            }
            jw.string(h);
        }
        jw.ch(']');
        jw.kv_usize(&mut first, "event_count", self.events.len());
        jw.ch('}');
        jw.into_string()
    }

    /// Export captured trace events as Chrome Trace Event JSONL (one JSON object per line).
    pub fn to_chrome_trace_jsonl(&self) -> String {
        let pid = std::process::id();
        let mut out = String::new();
        for ev in &self.events {
            let mut jw = JsonWriter::with_capacity(128);
            jw.ch('{');
            let mut first = true;
            jw.kv_str(&mut first, "ph", "X");
            jw.kv_str(&mut first, "name", &ev.name);
            jw.kv_str(&mut first, "cat", ev.phase.as_str());
            jw.kv_u64(&mut first, "ts", ev.ts_ns / 1000);
            jw.kv_u64(&mut first, "dur", ev.duration_ns / 1000);
            jw.kv_u64(&mut first, "pid", u64::from(pid));
            jw.kv_u64(&mut first, "tid", ev.thread_id);
            jw.key(&mut first, "args");
            jw.ch('{');
            let mut af = true;
            jw.kv_opt_str(&mut af, "variable", ev.variable.as_deref());
            jw.kv_u64(&mut af, "offset", ev.offset);
            jw.kv_u64(&mut af, "bytes", ev.bytes);
            jw.kv_opt_u64(&mut af, "filter_id", ev.filter_id.map(u64::from));
            if let Some(hit) = ev.cache_hit {
                jw.kv_bool(&mut af, "cache_hit", hit);
            }
            jw.raw("}}\n");
            out.push_str(&jw.into_string());
        }
        out
    }
}

/// Opt-in observer trait receiving I/O, index traversal, and chunk-decode callbacks.
pub trait IoObserver: Send + Sync {
    fn on_storage_read(
        &self,
        phase: IoPhase,
        var: Option<&str>,
        offset: u64,
        len: u64,
        duration_ns: u64,
    );
    fn on_prefetch(&self, var: Option<&str>, offset: u64, len: u64);
    fn on_index_read(&self, kind: IndexKind, depth: u64);
    fn on_chunk_decode(
        &self,
        var: &str,
        chunk_coords: &[u64],
        raw_bytes: u64,
        decoded_bytes: u64,
        filter_id: Option<u16>,
        duration_ns: u64,
    );
    fn on_cache_event(&self, var: &str, hit: bool, evicted: bool);
}

/// High-level profiler handle attached optionally to storage and profiled reads.
pub trait IoProfiler: IoObserver {
    fn snapshot(&self) -> IoReport;
}

thread_local! {
    static ACTIVE_PHASE: RefCell<IoPhase> = const { RefCell::new(IoPhase::Metadata) };
    static ACTIVE_VAR: RefCell<Option<String>> = const { RefCell::new(None) };
    static LAST_READ_END: RefCell<Option<u64>> = const { RefCell::new(None) };
    static THREAD_ID_SLOT: u64 = next_thread_id();
}

static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);

fn next_thread_id() -> u64 {
    NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed)
}

fn current_thread_id() -> u64 {
    THREAD_ID_SLOT.with(|&id| id)
}

/// RAII guard tagging reads on the current thread with an [`IoPhase`].
pub struct PhaseGuard {
    previous: IoPhase,
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        ACTIVE_PHASE.with(|cell| {
            *cell.borrow_mut() = self.previous;
        });
    }
}

/// RAII guard tagging reads on the current thread with a variable name.
pub struct VarGuard {
    previous: Option<String>,
}

impl Drop for VarGuard {
    fn drop(&mut self) {
        ACTIVE_VAR.with(|cell| {
            *cell.borrow_mut() = self.previous.take();
        });
    }
}

/// Set the active thread-local [`IoPhase`] until the returned guard drops.
pub fn enter_phase(phase: IoPhase) -> PhaseGuard {
    let previous = ACTIVE_PHASE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let prev = *guard;
        *guard = phase;
        prev
    });
    PhaseGuard { previous }
}

/// Set the active thread-local variable name until the returned guard drops.
pub fn enter_variable(name: impl Into<String>) -> VarGuard {
    let previous = ACTIVE_VAR.with(|cell| cell.borrow_mut().replace(name.into()));
    VarGuard { previous }
}

#[derive(Default)]
struct VarState {
    read_ops: u64,
    fetched_bytes: u64,
    logical_bytes: u64,
    decoded_bytes: u64,
    chunks_decoded: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_evictions: u64,
    re_decode_count: u64,
    seen_chunks: HashSet<Vec<u64>>,
    peak_chunk_bytes: u64,
}

/// Thread-safe I/O telemetry collector implementing [`IoObserver`] and [`IoProfiler`].
pub struct IoTelemetry {
    config: TelemetryConfig,
    epoch: Instant,
    read_ops: AtomicU64,
    metadata_bytes: AtomicU64,
    index_bytes: AtomicU64,
    payload_bytes: AtomicU64,
    coalesced_reads: AtomicU64,
    prefetch_calls: AtomicU64,
    chunks_decoded: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    cache_evictions: AtomicU64,
    re_decode_count: AtomicU64,
    logical_bytes: AtomicU64,
    decoded_bytes: AtomicU64,
    index_state: Mutex<(BTreeMap<IndexKind, u64>, BTreeMap<IndexKind, u64>)>,
    filter_timings: Mutex<HashMap<u16, FilterTiming>>,
    vars: Mutex<BTreeMap<String, VarState>>,
    events: Mutex<Vec<IoEvent>>,
}

impl IoTelemetry {
    /// Construct a new telemetry collector with the supplied configuration.
    pub fn new(config: TelemetryConfig) -> Self {
        Self {
            config,
            epoch: Instant::now(),
            read_ops: AtomicU64::new(0),
            metadata_bytes: AtomicU64::new(0),
            index_bytes: AtomicU64::new(0),
            payload_bytes: AtomicU64::new(0),
            coalesced_reads: AtomicU64::new(0),
            prefetch_calls: AtomicU64::new(0),
            chunks_decoded: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            cache_evictions: AtomicU64::new(0),
            re_decode_count: AtomicU64::new(0),
            logical_bytes: AtomicU64::new(0),
            decoded_bytes: AtomicU64::new(0),
            index_state: Mutex::new((BTreeMap::new(), BTreeMap::new())),
            filter_timings: Mutex::new(HashMap::new()),
            vars: Mutex::new(BTreeMap::new()),
            events: Mutex::new(Vec::new()),
        }
    }

    /// Construct a summary collector (no per-event trace buffer).
    pub fn summary() -> Self {
        Self::new(TelemetryConfig::default())
    }

    /// Construct a detailed collector recording trace events for Chrome Trace JSONL export.
    pub fn detailed() -> Self {
        Self::new(TelemetryConfig {
            record_events: true,
            ..TelemetryConfig::default()
        })
    }

    /// Record logical payload bytes requested by the caller for `var`.
    pub fn record_logical_request(&self, var: &str, bytes: u64) {
        self.logical_bytes.fetch_add(bytes, Ordering::Relaxed);
        if let Ok(mut guard) = self.vars.lock() {
            let entry = guard.entry(var.to_string()).or_default();
            entry.logical_bytes = entry.logical_bytes.saturating_add(bytes);
        }
    }

    /// Record a [`ChunkCacheStats`] delta attributed to `var`.
    pub fn record_cache_stats_delta(
        &self,
        var: &str,
        before: ChunkCacheStats,
        after: ChunkCacheStats,
    ) {
        let dh = after.hits.saturating_sub(before.hits);
        let dm = after.misses.saturating_sub(before.misses);
        let de = after.evictions.saturating_sub(before.evictions);
        self.cache_hits.fetch_add(dh, Ordering::Relaxed);
        self.cache_misses.fetch_add(dm, Ordering::Relaxed);
        self.cache_evictions.fetch_add(de, Ordering::Relaxed);
        if let Ok(mut guard) = self.vars.lock() {
            let entry = guard.entry(var.to_string()).or_default();
            entry.cache_hits = entry.cache_hits.saturating_add(dh);
            entry.cache_misses = entry.cache_misses.saturating_add(dm);
            entry.cache_evictions = entry.cache_evictions.saturating_add(de);
        }
    }

    /// Record one filter invocation timing sample.
    pub fn record_filter_timing(
        &self,
        filter_id: u16,
        input_bytes: u64,
        output_bytes: u64,
        duration_ns: u64,
    ) {
        if let Ok(mut guard) = self.filter_timings.lock() {
            let entry = guard.entry(filter_id).or_insert(FilterTiming {
                filter_id,
                ..FilterTiming::default()
            });
            entry.calls = entry.calls.saturating_add(1);
            entry.input_bytes = entry.input_bytes.saturating_add(input_bytes);
            entry.output_bytes = entry.output_bytes.saturating_add(output_bytes);
            entry.duration_ns = entry.duration_ns.saturating_add(duration_ns);
        }
    }

    fn push_event(&self, event: IoEvent) {
        if !self.config.record_events {
            return;
        }
        if let Ok(mut events) = self.events.lock() {
            if events.len() < self.config.max_events {
                events.push(event);
            }
        }
    }

    fn elapsed_ns(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Build a point-in-time [`IoReport`] with amplification ratios and advisory hints.
    pub fn report(&self) -> IoReport {
        let meta = self.metadata_bytes.load(Ordering::Relaxed);
        let idx = self.index_bytes.load(Ordering::Relaxed);
        let payload = self.payload_bytes.load(Ordering::Relaxed);
        let fetched = meta.saturating_add(idx).saturating_add(payload);
        let logical = self.logical_bytes.load(Ordering::Relaxed);
        let decoded = self.decoded_bytes.load(Ordering::Relaxed);

        let read_amp = ratio(fetched, logical);
        let decode_amp = ratio(decoded, logical);

        let (index_node_reads, index_max_depth) = self
            .index_state
            .lock()
            .map(|guard| {
                let (nodes, depths) = &*guard;
                (
                    nodes
                        .iter()
                        .map(|(k, &v)| (k.as_str().to_string(), v))
                        .collect(),
                    depths
                        .iter()
                        .map(|(k, &v)| (k.as_str().to_string(), v))
                        .collect(),
                )
            })
            .unwrap_or_default();

        let mut filter_timings: Vec<FilterTiming> = self
            .filter_timings
            .lock()
            .map(|m| m.values().copied().collect())
            .unwrap_or_default();
        filter_timings.sort_by_key(|f| f.filter_id);

        let mut advisory_hints = Vec::new();
        let variables: Vec<VariableTelemetry> = self
            .vars
            .lock()
            .map(|map| {
                map.iter()
                    .map(|(name, st)| {
                        let v_read_amp = ratio(st.fetched_bytes, st.logical_bytes);
                        let v_decode_amp = ratio(st.decoded_bytes, st.logical_bytes);
                        let mut hints = Vec::new();
                        if st.re_decode_count > 0 {
                            let unique_bytes = (st.seen_chunks.len() as u64)
                                .saturating_mul(st.peak_chunk_bytes.max(1));
                            let rec_bytes = ((unique_bytes as f64)
                                * self.config.recommended_cache_headroom)
                                .ceil();
                            let rec_mib = (rec_bytes / (1024.0 * 1024.0)).max(1.0);
                            let hint = format!(
                                "cache thrashing detected on '{name}': {} re-decode(s); consider raising rdcc_nbytes to >= {rec_mib:.1} MiB",
                                st.re_decode_count
                            );
                            hints.push(hint.clone());
                            advisory_hints.push(hint);
                        } else if v_read_amp >= self.config.read_amp_advisory_threshold
                            && st.logical_bytes > 0
                        {
                            let hint = format!(
                                "high read amplification ({v_read_amp:.2}x) on '{name}': consider rechunking or enlarging chunk cache"
                            );
                            hints.push(hint.clone());
                            advisory_hints.push(hint);
                        }
                        VariableTelemetry {
                            name: name.clone(),
                            read_ops: st.read_ops,
                            fetched_bytes: st.fetched_bytes,
                            logical_bytes: st.logical_bytes,
                            decoded_bytes: st.decoded_bytes,
                            chunks_decoded: st.chunks_decoded,
                            cache_hits: st.cache_hits,
                            cache_misses: st.cache_misses,
                            cache_evictions: st.cache_evictions,
                            re_decode_count: st.re_decode_count,
                            read_amplification: v_read_amp,
                            decode_amplification: v_decode_amp,
                            advisory_hints: hints,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let events = self.events.lock().map(|e| e.clone()).unwrap_or_default();

        IoReport {
            read_ops: self.read_ops.load(Ordering::Relaxed),
            metadata_bytes: meta,
            index_bytes: idx,
            payload_bytes: payload,
            fetched_bytes: fetched,
            logical_bytes: logical,
            decoded_bytes: decoded,
            coalesced_reads: self.coalesced_reads.load(Ordering::Relaxed),
            prefetch_calls: self.prefetch_calls.load(Ordering::Relaxed),
            chunks_decoded: self.chunks_decoded.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            cache_evictions: self.cache_evictions.load(Ordering::Relaxed),
            re_decode_count: self.re_decode_count.load(Ordering::Relaxed),
            read_amplification: read_amp,
            decode_amplification: decode_amp,
            index_node_reads,
            index_max_depth,
            filter_timings,
            variables,
            advisory_hints,
            events,
        }
    }
}

fn ratio(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) / (den as f64)
    }
}

impl IoObserver for IoTelemetry {
    fn on_storage_read(
        &self,
        phase: IoPhase,
        var: Option<&str>,
        offset: u64,
        len: u64,
        duration_ns: u64,
    ) {
        self.read_ops.fetch_add(1, Ordering::Relaxed);
        match phase {
            IoPhase::Metadata => {
                self.metadata_bytes.fetch_add(len, Ordering::Relaxed);
            }
            IoPhase::Index => {
                self.index_bytes.fetch_add(len, Ordering::Relaxed);
            }
            IoPhase::Payload => {
                self.payload_bytes.fetch_add(len, Ordering::Relaxed);
            }
        }
        let coalesced = LAST_READ_END.with(|cell| {
            let mut prev = cell.borrow_mut();
            let hit = prev.is_some_and(|end| {
                offset >= end && offset.saturating_sub(end) <= self.config.coalescing_gap_bytes
            });
            *prev = Some(offset.saturating_add(len));
            hit
        });
        if coalesced {
            self.coalesced_reads.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(name) = var {
            if let Ok(mut guard) = self.vars.lock() {
                let st = guard.entry(name.to_string()).or_default();
                st.read_ops = st.read_ops.saturating_add(1);
                st.fetched_bytes = st.fetched_bytes.saturating_add(len);
            }
        }
        self.push_event(IoEvent {
            ts_ns: self.elapsed_ns().saturating_sub(duration_ns),
            duration_ns,
            thread_id: current_thread_id(),
            phase,
            name: "storage_read".to_string(),
            variable: var.map(str::to_string),
            offset,
            bytes: len,
            filter_id: None,
            cache_hit: None,
        });
    }

    fn on_prefetch(&self, var: Option<&str>, offset: u64, len: u64) {
        self.prefetch_calls.fetch_add(1, Ordering::Relaxed);
        self.push_event(IoEvent {
            ts_ns: self.elapsed_ns(),
            duration_ns: 0,
            thread_id: current_thread_id(),
            phase: IoPhase::Payload,
            name: "prefetch".to_string(),
            variable: var.map(str::to_string),
            offset,
            bytes: len,
            filter_id: None,
            cache_hit: None,
        });
    }

    fn on_index_read(&self, kind: IndexKind, depth: u64) {
        if let Ok(mut guard) = self.index_state.lock() {
            let count = guard.0.entry(kind).or_insert(0);
            *count = count.saturating_add(1);
            let max_d = guard.1.entry(kind).or_insert(0);
            if depth > *max_d {
                *max_d = depth;
            }
        }
    }

    fn on_chunk_decode(
        &self,
        var: &str,
        chunk_coords: &[u64],
        raw_bytes: u64,
        decoded_bytes: u64,
        filter_id: Option<u16>,
        duration_ns: u64,
    ) {
        self.chunks_decoded.fetch_add(1, Ordering::Relaxed);
        self.decoded_bytes
            .fetch_add(decoded_bytes, Ordering::Relaxed);
        if let Ok(mut guard) = self.vars.lock() {
            let st = guard.entry(var.to_string()).or_default();
            st.chunks_decoded = st.chunks_decoded.saturating_add(1);
            st.decoded_bytes = st.decoded_bytes.saturating_add(decoded_bytes);
            if decoded_bytes > st.peak_chunk_bytes {
                st.peak_chunk_bytes = decoded_bytes;
            }
            if !st.seen_chunks.insert(chunk_coords.to_vec()) {
                st.re_decode_count = st.re_decode_count.saturating_add(1);
                self.re_decode_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Some(fid) = filter_id {
            self.record_filter_timing(fid, raw_bytes, decoded_bytes, duration_ns);
        }
        self.push_event(IoEvent {
            ts_ns: self.elapsed_ns().saturating_sub(duration_ns),
            duration_ns,
            thread_id: current_thread_id(),
            phase: IoPhase::Payload,
            name: "chunk_decode".to_string(),
            variable: Some(var.to_string()),
            offset: 0,
            bytes: decoded_bytes,
            filter_id,
            cache_hit: Some(false),
        });
    }

    fn on_cache_event(&self, var: &str, hit: bool, evicted: bool) {
        if hit {
            self.cache_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.cache_misses.fetch_add(1, Ordering::Relaxed);
        }
        if evicted {
            self.cache_evictions.fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut guard) = self.vars.lock() {
            let st = guard.entry(var.to_string()).or_default();
            if hit {
                st.cache_hits = st.cache_hits.saturating_add(1);
            } else {
                st.cache_misses = st.cache_misses.saturating_add(1);
            }
            if evicted {
                st.cache_evictions = st.cache_evictions.saturating_add(1);
            }
        }
    }
}

impl IoProfiler for IoTelemetry {
    fn snapshot(&self) -> IoReport {
        self.report()
    }
}

/// [`Storage`] wrapper forwarding every byte-range read and prefetch to an [`IoObserver`].
pub struct TelemetryStorage {
    inner: DynStorage,
    observer: Arc<dyn IoObserver>,
}

impl TelemetryStorage {
    pub fn new(inner: DynStorage, observer: Arc<dyn IoObserver>) -> Self {
        Self { inner, observer }
    }

    fn record_read(&self, offset: u64, len: usize, start: Instant) {
        let dur_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let phase = ACTIVE_PHASE.with(|c| *c.borrow());
        let len_u64 = u64::try_from(len).unwrap_or(u64::MAX);
        ACTIVE_VAR.with(|c| {
            let var = c.borrow();
            self.observer
                .on_storage_read(phase, var.as_deref(), offset, len_u64, dur_ns);
        });
    }
}

impl Storage for TelemetryStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        let start = Instant::now();
        let buf = self.inner.read_range(offset, len)?;
        self.record_read(offset, buf.len(), start);
        Ok(buf)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        let start = Instant::now();
        self.inner.read_range_into(offset, dst)?;
        self.record_read(offset, dst.len(), start);
        Ok(())
    }

    fn read_range_into_uninit(
        &self,
        offset: u64,
        dst: &mut [MaybeUninit<u8>],
    ) -> hdf5_reader::error::Result<()> {
        let start = Instant::now();
        self.inner.read_range_into_uninit(offset, dst)?;
        self.record_read(offset, dst.len(), start);
        Ok(())
    }

    fn is_zero_copy(&self) -> bool {
        self.inner.is_zero_copy()
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        ACTIVE_VAR.with(|c| {
            let var = c.borrow();
            self.observer.on_prefetch(
                var.as_deref(),
                offset,
                u64::try_from(len).unwrap_or(u64::MAX),
            );
        });
        self.inner.prefetch_range(offset, len);
    }

    fn release_range(&self, offset: u64, len: usize) {
        self.inner.release_range(offset, len);
    }
}

/// Options controlling profiled file reads (`trace_io` / `profile_netcdf_read`).
#[derive(Debug, Clone, Default)]
pub struct ProfiledReadOptions {
    pub record_events: bool,
    pub chunk_cache_bytes: Option<usize>,
    pub chunk_cache_slots: Option<usize>,
    pub config: TelemetryConfig,
    pub open_limits: crate::OpenLimits,
}

/// Open an HDF5 file wrapped in [`TelemetryStorage`], attributing header reads to [`IoPhase::Metadata`].
pub fn open_profiled_hdf5(
    path: impl AsRef<Path>,
    options: OpenOptions,
    telemetry: Arc<IoTelemetry>,
) -> Result<Hdf5File> {
    let raw: DynStorage = Arc::new(FileStorage::open(path)?);
    let wrapped: DynStorage = Arc::new(TelemetryStorage::new(raw, telemetry));
    let _phase = enter_phase(IoPhase::Metadata);
    Ok(Hdf5File::from_storage_with_options(wrapped, options)?)
}

/// Open a NetCDF file wrapped in [`TelemetryStorage`], attributing header reads to [`IoPhase::Metadata`].
pub fn open_profiled_nc(
    path: impl AsRef<Path>,
    options: NcOpenOptions,
    telemetry: Arc<IoTelemetry>,
) -> Result<NcFile> {
    let raw: DynStorage = Arc::new(FileStorage::open(path)?);
    let wrapped: DynStorage = Arc::new(TelemetryStorage::new(raw, telemetry));
    let _phase = enter_phase(IoPhase::Metadata);
    Ok(NcFile::from_storage_with_options(wrapped, options)?)
}

/// Read selected variables under full storage + chunk-cache + filter-timing telemetry.
pub fn profile_netcdf_read(
    path: impl AsRef<Path>,
    variables: Option<&[String]>,
    opts: ProfiledReadOptions,
) -> Result<IoReport> {
    let mut cfg = opts.config;
    cfg.record_events = opts.record_events;
    let telemetry = Arc::new(IoTelemetry::new(cfg));
    let file_path = path.as_ref();

    // Probe container magic on a non-profiled handle so NetCDF-4 files are
    // opened exactly once through `open_profiled_hdf5` (zero double-counting).
    let is_classic = {
        let probe = FileStorage::open(file_path)?;
        probe.len() >= 4
            && probe
                .read_range(0, 4)
                .is_ok_and(|b| matches!(b.as_ref(), [b'C', b'D', b'F', 1 | 2 | 5]))
    };

    if is_classic {
        let mut nc_opts = opts.open_limits.to_nc_open_options();
        if let Some(bytes) = opts.chunk_cache_bytes {
            nc_opts.chunk_cache_bytes = bytes;
        }
        if let Some(slots) = opts.chunk_cache_slots {
            nc_opts.chunk_cache_slots = slots;
        }
        let raw_nc = open_profiled_nc(file_path, nc_opts, Arc::clone(&telemetry))?;
        let var_paths: Vec<String> = match variables {
            Some(list) => list.to_vec(),
            None => {
                let mut groups = Vec::new();
                crate::common::collect_groups(raw_nc.root_group()?, "", &mut groups);
                let mut out = Vec::new();
                for (gp, grp) in groups {
                    for v in &grp.variables {
                        out.push(crate::common::join_path(&gp, &v.name));
                    }
                }
                out
            }
        };
        for vp in &var_paths {
            let var = raw_nc.variable(vp)?;
            let elem_sz = var.dtype.size().unwrap_or(1) as u64;
            let logical = crate::common::checked_product_u64(&var.shape())
                .unwrap_or(0)
                .saturating_mul(elem_sz);
            telemetry.record_logical_request(vp, logical);
            let _pg = enter_phase(IoPhase::Payload);
            let _vg = enter_variable(vp.clone());
            let _ = crate::common::read_var_all_bytes_le(&raw_nc, vp, &var.dtype)?;
        }
        return Ok(telemetry.report());
    }

    let mut h5_opts = opts.open_limits.to_h5_open_options();
    if let Some(bytes) = opts.chunk_cache_bytes {
        h5_opts.chunk_cache_bytes = bytes;
    }
    if let Some(slots) = opts.chunk_cache_slots {
        h5_opts.chunk_cache_slots = slots;
    }
    let h5 = open_profiled_hdf5(file_path, h5_opts, Arc::clone(&telemetry))?;
    let var_paths: Vec<String> = match variables {
        Some(list) => list.to_vec(),
        None => {
            let root = h5.root_group()?;
            let has_nc_props = root.has_attribute("_NCProperties").unwrap_or(false);
            let mut has_dim_scale = false;
            let mut discovered: Vec<(String, String, bool)> = Vec::new();
            let mut stack = vec![("/".to_string(), root)];
            while let Some((gp, grp)) = stack.pop() {
                for ds in grp.datasets()? {
                    let class_attr = ds
                        .attributes()
                        .into_iter()
                        .find(|a| a.name == "CLASS")
                        .and_then(|a| a.read_string().ok());
                    let is_scale = class_attr.as_deref() == Some("DIMENSION_SCALE");
                    if is_scale {
                        has_dim_scale = true;
                    }
                    let name_attr = ds
                        .attributes()
                        .into_iter()
                        .find(|a| a.name == "NAME")
                        .and_then(|a| a.read_string().ok());
                    if crate::common::is_hidden_dim_scale_attr(
                        class_attr.as_deref(),
                        name_attr.as_deref(),
                    ) {
                        continue;
                    }
                    discovered.push((gp.clone(), ds.name().to_string(), is_scale));
                }
                for child in grp.groups()? {
                    let cp = crate::common::join_path(&gp, child.name());
                    stack.push((cp, child));
                }
            }
            let is_netcdf4 = has_nc_props || has_dim_scale;
            discovered
                .into_iter()
                .map(|(gp, name, is_scale)| {
                    let logical_leaf = if is_netcdf4 && !is_scale {
                        netcdf_reader::nc4::strip_non_coord_prefix_leaf(&name)
                    } else {
                        name.as_str()
                    };
                    crate::common::join_path(&gp, logical_leaf)
                })
                .collect()
        }
    };
    let cache_cfg = ChunkCacheConfig {
        max_bytes: opts
            .chunk_cache_bytes
            .unwrap_or(hdf5_reader::DEFAULT_CHUNK_CACHE_BYTES),
        max_slots: opts
            .chunk_cache_slots
            .unwrap_or(hdf5_reader::DEFAULT_CHUNK_CACHE_SLOTS),
        preemption: hdf5_reader::DEFAULT_CHUNK_CACHE_PREEMPTION,
        ..ChunkCacheConfig::default()
    };
    let cache = ChunkCache::with_config(cache_cfg)?;
    let registry = FilterRegistry::new();

    for vp in &var_paths {
        let ds = {
            let _pg = enter_phase(IoPhase::Metadata);
            let _vg = enter_variable(vp.clone());
            crate::common::resolve_h5_dataset(&h5, vp)?
        };
        let manifest = {
            let _pg = enter_phase(IoPhase::Index);
            let _vg = enter_variable(vp.clone());
            ds.chunk_manifest()?
        };
        let logical = crate::common::checked_product_u64(&manifest.dataset_shape)
            .unwrap_or(0)
            .saturating_mul(u64::try_from(manifest.element_size).unwrap_or(1));
        telemetry.record_logical_request(vp, logical);
        log_message(
            LogLevel::Debug,
            "telemetry",
            &format!(
                "profiling '{vp}' ({} chunk(s), logical={logical}B)",
                manifest.chunks.len()
            ),
        );

        let before = cache.stats();
        let _pg = enter_phase(IoPhase::Payload);
        let _vg = enter_variable(vp.clone());
        match manifest.layout {
            hdf5_reader::ManifestLayout::Chunked => {
                // First pass reads every chunk through the cache; a thrashing
                // small cache triggers evictions when re-visited.
                crate::common::for_each_manifest_chunk_batch(
                    &manifest.chunks,
                    None,
                    h5.max_read_bytes(),
                    |batch| {
                        let mut miss_keys = Vec::with_capacity(batch.len());
                        let mut miss_chunks = Vec::with_capacity(batch.len());
                        for chunk in batch {
                            let key = hdf5_reader::cache::ChunkKey {
                                dataset_addr: ds.address(),
                                chunk_offsets: chunk.chunk_coords.iter().copied().collect(),
                            };
                            if cache.get(&key).is_some() {
                                continue;
                            }
                            miss_keys.push(key);
                            miss_chunks.push(chunk.clone());
                        }
                        if miss_chunks.is_empty() {
                            return Ok(());
                        }
                        let raw_chunks = ds.read_raw_chunks_from_manifest(&miss_chunks)?;
                        for ((key, chunk), raw_chunk) in
                            miss_keys.into_iter().zip(&miss_chunks).zip(raw_chunks)
                        {
                            let decoded = decode_and_time_filters(
                                &registry,
                                &manifest.filters,
                                raw_chunk.filter_mask,
                                raw_chunk.data,
                                manifest.element_size,
                                vp,
                                &chunk.chunk_coords,
                                &telemetry,
                            )?;
                            let _ = cache.insert(key, decoded);
                        }
                        Ok(())
                    },
                )?;
            }
            _ => {
                let _ = ds.read_raw_bytes()?;
            }
        }
        let after = cache.stats();
        telemetry.record_cache_stats_delta(vp, before, after);
    }

    Ok(telemetry.report())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper recording exact per-filter timings without extra wrapper struct"
)]
pub(crate) fn decode_and_time_filters(
    registry: &FilterRegistry,
    filters: &[hdf5_core::FilterDescription],
    filter_mask: u32,
    mut buf: Vec<u8>,
    element_size: usize,
    var_name: &str,
    chunk_coords: &[u64],
    telemetry: &IoTelemetry,
) -> Result<Vec<u8>> {
    let raw_len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
    let t_total = Instant::now();
    let mut last_filter_id = None;
    for (idx, filter) in filters.iter().enumerate().rev() {
        let skipped = idx < 32 && (filter_mask & (1u32 << idx)) != 0;
        if skipped {
            continue;
        }
        let in_len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        let t_filter = Instant::now();
        buf = registry.apply(filter, &buf, element_size)?;
        let f_ns = u64::try_from(t_filter.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let out_len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        telemetry.record_filter_timing(filter.id, in_len, out_len, f_ns);
        last_filter_id = Some(filter.id);
    }
    let total_ns = u64::try_from(t_total.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let decoded_len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
    telemetry.on_chunk_decode(
        var_name,
        chunk_coords,
        raw_len,
        decoded_len,
        last_filter_id,
        total_ns,
    );
    Ok(buf)
}

/// Replay a sequence of chunk accesses through an [`IoTelemetry`]-instrumented
/// cache to measure thrashing and re-decode amplification.
pub fn profile_chunk_access_sequence(
    path: impl AsRef<Path>,
    var_name: &str,
    coords_sequence: &[Vec<u64>],
    cache_bytes: usize,
    cache_slots: usize,
) -> Result<IoReport> {
    let telemetry = Arc::new(IoTelemetry::detailed());
    let h5 = open_profiled_hdf5(path, OpenOptions::default(), Arc::clone(&telemetry))?;
    let ds = {
        let _pg = enter_phase(IoPhase::Metadata);
        let _vg = enter_variable(var_name.to_string());
        crate::common::resolve_h5_dataset(&h5, var_name)?
    };
    let manifest = {
        let _pg = enter_phase(IoPhase::Index);
        let _vg = enter_variable(var_name.to_string());
        ds.chunk_manifest()?
    };
    let cache = ChunkCache::new(cache_bytes, cache_slots);
    let registry = FilterRegistry::new();
    let before = cache.stats();

    let manifest_by_coords: HashMap<&[u64], &hdf5_reader::ManifestChunk> = manifest
        .chunks
        .iter()
        .map(|c| (c.chunk_coords.as_slice(), c))
        .collect();
    let chunk_elems = crate::common::checked_product_u64(&manifest.chunk_shape).unwrap_or(0);
    let chunk_logical =
        chunk_elems.saturating_mul(u64::try_from(manifest.element_size).unwrap_or(1));
    let _pg = enter_phase(IoPhase::Payload);
    let _vg = enter_variable(var_name.to_string());
    for coords in coords_sequence {
        telemetry.record_logical_request(var_name, chunk_logical);
        let key = hdf5_reader::cache::ChunkKey {
            dataset_addr: ds.address(),
            chunk_offsets: coords.iter().copied().collect(),
        };
        if cache.get(&key).is_some() {
            continue;
        }
        let Some(&chunk) = manifest_by_coords.get(coords.as_slice()) else {
            continue;
        };
        let Some(raw_chunk) = ds
            .read_raw_chunks_from_manifest(std::slice::from_ref(chunk))?
            .into_iter()
            .next()
        else {
            continue;
        };
        let decoded = decode_and_time_filters(
            &registry,
            &manifest.filters,
            raw_chunk.filter_mask,
            raw_chunk.data,
            manifest.element_size,
            var_name,
            coords,
            &telemetry,
        )?;
        let _ = cache.insert(key, decoded);
    }
    telemetry.record_cache_stats_delta(var_name, before, cache.stats());
    Ok(telemetry.report())
}
