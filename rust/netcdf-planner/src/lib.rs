//! Cross-platform resource probing, scoped Rayon thread-pool control,
//! cross-process cooperative host leases, overflow-safe `u128` chunk planning,
//! closed-loop RSS governance, and atomic stderr progress reporting.

pub mod chunk_plan;
pub mod lease;
pub mod policy;
pub mod progress;
pub mod session;
pub mod sys_probe;
pub mod thread_pool;

pub use chunk_plan::{
    adjust_batch_window, adjust_single_axis_window, clamp_open_limits, consolidate_chunks,
    multistage_rechunking_plan, plan_streaming_wavefront, plan_worker_pool, AdjustedBatchWindow,
    AdjustedSingleAxisWindow, AutoStreamMode, BatchAction, BatchWindowContext, LiveRssGovernor,
    MultiStageRechunkPlan, OpenBudgetLimits, RechunkStage, WavefrontPlan, WavefrontRequest,
    WavefrontStrategy, WorkerPoolPlan, WorkerPoolRequest,
};
pub use io_guard::{OfflineStoragePolicy, StorageMedium};
pub use lease::{
    default_cooperative_ledger_dir, read_cooperative_ledger, CooperativeHostLease,
    CooperativeLedgerSnapshot,
};
pub use policy::{
    parse_max_mem_env, parse_memory_size_string, resolve_num_threads_from_env,
    resolve_num_workers_from_env, PlannerPolicy,
};
pub use progress::{
    compact_target_name, detect_unicode_locale, format_duration, format_iec_bytes,
    parse_env_progress_mode, EffectiveMode, NoopProgressReporter, ProgressMode, ProgressReporter,
    ProgressSnapshot, StderrProgressReporter,
};
pub use session::{
    resolve_storage_medium, MultiFilePlan, MultiFileRequest, PlannedSession, ResourceBudget,
    SessionTelemetry,
};
pub use sys_probe::{
    allocation_parallelism_full, apply_windows_job_limit, effective_parallelism,
    macos_effective_available_bytes, parse_cgroup_v1_limit, parse_cgroup_v2_value,
    parse_hpc_memory_limit_full, parse_linux_cpuinfo_physical_cores, parse_lsf_mcpu_hosts,
    parse_lsf_memory_limit, parse_proc_meminfo, parse_proc_self_cgroup,
    parse_proc_self_limits_nofile, parse_proc_self_status_rss, parse_sge_h_vmem,
    parse_slurm_cpu_count, parse_sysfs_id_list, probe_allocation_parallelism,
    probe_process_rss_bytes, probe_rlimit_nofile, probe_system_memory,
    resolve_nested_cgroup_limits, CgroupLevelSample, SystemMemoryInfo,
};
pub use thread_pool::{
    active_rayon_threads, cached_pool_count, clear_pool_cache, current_scoped_threads,
    run_with_resolved, run_with_threads, set_scoped_threads, should_parallelize,
    DEFAULT_POOL_CACHE_CAPACITY,
};

/// Errors produced by resource planning, policy validation, and host leases.
#[derive(Debug, thiserror::Error)]
pub enum PlannerError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: String, actual: String },
    #[error("lease I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("lease lock unavailable: {0}")]
    LeaseContended(String),
    #[error("{0}")]
    OfflineStorage(String),
}

impl PlannerError {
    pub(crate) fn dim_mismatch(expected: impl Into<String>, actual: impl Into<String>) -> Self {
        Self::DimensionMismatch {
            expected: expected.into(),
            actual: actual.into(),
        }
    }
}

/// Convenience result alias for `netcdf-planner`.
pub type Result<T> = std::result::Result<T, PlannerError>;
