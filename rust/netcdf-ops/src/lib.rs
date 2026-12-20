//! Pure-Rust NetCDF file-operation layer built on `hdf5-reader`, `hdf5-writer`,
//! `netcdf-reader`, `netcdf-writer`, and `netcdf-planner`.
//!
//! Provides four composable capabilities with zero external codecs:
//! - [`ops`]: NCO/`nccopy`-parity concatenation (`ncrcat`/`ncecat`), subsetting
//!   (`ncks`), and format/unlimited conversion (`nccopy -k/-u`) with
//!   zero-decompression raw chunk passthrough.
//! - [`rechunk`]: `rechunker`-parity memory-bounded two-stage streaming
//!   rechunking and axis transposition.
//! - [`recovery`]: Non-destructive corruption/truncation scanner, checksum
//!   audit, and best-effort partial data recovery (`scan` / `recover`).
//! - [`telemetry`]: Thread-safe I/O and chunk-read amplification profiler,
//!   [`telemetry::TelemetryStorage`] wrapper, and `nc_set_log_level`-style
//!   diagnostics.

mod common;
pub mod filters;
mod nc4_sink;
pub mod ops;
pub mod rechunk;
pub mod recovery;
pub mod telemetry;
pub mod virtual_agg;
pub mod write_api;

pub use common::{parse_write_format as common_parse_format, unique_temp_path};
pub use filters::{
    filter_name, parse_compression_spec, resolve_var_filters, supported_filters,
    write_netcdf_with_encoding, write_netcdf_with_encoding_mode, VarFilterOptions,
    VariableWriteSpec,
};
pub use netcdf_writer as writer;
pub use netcdf_writer::{
    FileSpaceStrategy, MissingSourcePolicy, NcWriteFormat, DEFAULT_CLOUD_OPTIMIZED_PAGE_SIZE,
};
pub use ops::{
    concat_netcdf, convert_netcdf_kind, subset_netcdf, ConcatMode, ConcatOptions, ConvertOptions,
    CopyMode, OperationPlan, OperationReport, PlanEntry, SlabSpec, SubsetOptions, VarOverride,
};
pub use rechunk::{
    plan_two_stage_rechunk, rechunk_netcdf, transpose_netcdf, RechunkOptions, RechunkReport,
    TwoStageRechunkConfig, TwoStageRechunkPlan,
};
pub use recovery::{
    recover_file, scan_file, scan_storage, CorruptionPolicy, DamageEvent, DamageKind, FilledSlice,
    HealthReport, RecoveryOptions, RecoveryReport, ScanOptions, VariableHealth,
};
pub use telemetry::{
    get_log_level, set_log_level, FilterTiming, IndexKind, IoEvent, IoObserver, IoPhase,
    IoProfiler, IoReport, IoTelemetry, LogLevel, ProfiledReadOptions, TelemetryConfig,
    TelemetryStorage, VariableTelemetry,
};
pub use virtual_agg::{
    aggregate_netcdf_virtual, create_virtual_variable_file, VirtualAggOptions, VirtualAggReport,
    VirtualSourceInput,
};
pub use write_api::{
    write_dataset, RegionSliceSpec, VarEncodingOptions, WriteDatasetMode, WriteDatasetOptions,
    WriteDatasetReport, WriteVarInput,
};

/// Errors produced by `netcdf-ops`.
#[derive(Debug, thiserror::Error)]
pub enum OpsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("NetCDF core error: {0}")]
    Core(#[from] netcdf_core::Error),

    #[error("HDF5 core error: {0}")]
    Hdf5Core(#[from] hdf5_core::Error),

    #[error("NetCDF reader error: {0}")]
    Reader(#[from] netcdf_reader::Error),

    #[error("HDF5 reader error: {0}")]
    Hdf5Reader(#[from] hdf5_reader::error::Error),

    #[error("NetCDF writer error: {0}")]
    Writer(#[from] netcdf_writer::Error),

    #[error("HDF5 writer error: {0}")]
    Hdf5Writer(#[from] hdf5_writer::Error),

    #[error("planner error: {0}")]
    Planner(#[from] netcdf_planner::PlannerError),

    #[error("invalid option: {0}")]
    InvalidOption(String),

    #[error("schema mismatch: {0}")]
    SchemaMismatch(String),

    #[error("incompatible target format {target:?}: {reason}")]
    IncompatibleFormat {
        target: netcdf_writer::NcWriteFormat,
        reason: String,
    },

    #[error("insufficient memory budget ({budget_bytes} bytes) for {context}: need at least {required_bytes} bytes")]
    InsufficientMemoryBudget {
        context: String,
        budget_bytes: u128,
        required_bytes: u128,
    },

    #[error("unrecoverable header: {0}")]
    UnrecoverableHeader(String),

    #[error("missing required staging temp_dir for two-stage spill")]
    MissingTempDir,

    #[error("unsupported operation: {0}")]
    Unsupported(String),
}

/// Convenience result alias for `netcdf-ops`.
pub type Result<T> = std::result::Result<T, OpsError>;
