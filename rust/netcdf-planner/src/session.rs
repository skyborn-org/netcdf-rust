//! Unified three-layer execution runtime (`PlannedSession`) coordinating
//! resource budgets, scoped Rayon execution, cooperative host leases,
//! multi-file `MfNcStore` planning, bounded streaming write batches, and
//! closed-loop RSS telemetry.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::chunk_plan::{
    clamp_open_limits, compute_safe_host_pool, consolidate_chunks, pareto_knee_cap,
    plan_streaming_wavefront, plan_worker_pool as rs_plan_worker_pool, AdjustedBatchWindow,
    AutoStreamMode, BatchAction, LiveRssGovernor, OpenBudgetLimits, WavefrontPlan,
    WavefrontRequest, WavefrontStrategy, WorkerPoolPlan, WorkerPoolRequest,
};
use crate::lease::{read_cooperative_ledger, CooperativeHostLease, CooperativeLedgerSnapshot};
use crate::policy::{read_max_mem_env, scale_u128_by_ratio, OfflineStoragePolicy, PlannerPolicy};
use crate::progress::{ProgressMode, StderrProgressReporter};
use crate::sys_probe::{
    probe_allocation_parallelism, probe_rlimit_nofile, probe_system_memory, SystemMemoryInfo,
};
use crate::thread_pool::{current_scoped_threads, run_with_resolved};
use crate::{PlannerError, Result};

/// Resolved resource budget governing a [`PlannedSession`] scope.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceBudget {
    pub max_mem_bytes: Option<u128>,
    pub num_threads: Option<usize>,
    pub num_workers: Option<usize>,
    pub auto_stream: AutoStreamMode,
    pub shared_mmap_bytes: u64,
    pub extra_private_bytes: u64,
    pub clamp_low_ram: bool,
    pub prefer_physical_cores: bool,
    pub prefetch_buffers: usize,
    pub io_concurrency: Option<usize>,
    pub io_prefetch_bytes: Option<usize>,
    pub ledger_dir: Option<PathBuf>,
    pub policy: PlannerPolicy,
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self {
            max_mem_bytes: None,
            num_threads: None,
            num_workers: None,
            auto_stream: AutoStreamMode::Auto,
            shared_mmap_bytes: 0,
            extra_private_bytes: 0,
            clamp_low_ram: false,
            prefer_physical_cores: false,
            prefetch_buffers: 1,
            io_concurrency: None,
            io_prefetch_bytes: None,
            ledger_dir: None,
            policy: PlannerPolicy::default(),
        }
    }
}

impl ResourceBudget {
    /// Validate that explicit concurrency limits and policy thresholds are usable.
    pub fn validate(&self) -> Result<()> {
        self.policy.validate()?;
        if self.max_mem_bytes == Some(0) {
            return Err(PlannerError::InvalidArgument(
                "max_mem_bytes must be positive".to_string(),
            ));
        }
        if self.num_threads == Some(0) {
            return Err(PlannerError::InvalidArgument(
                "num_threads must be positive".to_string(),
            ));
        }
        if self.num_workers == Some(0) {
            return Err(PlannerError::InvalidArgument(
                "num_workers must be positive".to_string(),
            ));
        }
        if self.prefetch_buffers == 0 {
            return Err(PlannerError::InvalidArgument(
                "prefetch_buffers must be positive".to_string(),
            ));
        }
        if self.io_concurrency == Some(0) {
            return Err(PlannerError::InvalidArgument(
                "io_concurrency must be positive when set".to_string(),
            ));
        }
        if self.io_prefetch_bytes == Some(0) {
            return Err(PlannerError::InvalidArgument(
                "io_prefetch_bytes must be positive when set".to_string(),
            ));
        }
        Ok(())
    }
}

/// Default ceiling for auto-selected prefetch queue size on tape/offline stubs.
pub const TAPE_AUTO_PREFETCH_CAP_BYTES: usize = 1024 * 1024;

/// Resolve an effective [`io_guard::StorageMedium`] from explicit medium and
/// legacy rotational hints.
#[inline]
pub fn resolve_storage_medium(
    medium: Option<io_guard::StorageMedium>,
    is_rotational: Option<bool>,
) -> io_guard::StorageMedium {
    match medium {
        Some(m) => m,
        None => match is_rotational {
            Some(true) => io_guard::StorageMedium::Rotational,
            Some(false) => io_guard::StorageMedium::SolidState,
            None => io_guard::StorageMedium::Unknown,
        },
    }
}

/// Request parameters for planning multi-file scanning and cross-file reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiFileRequest {
    pub file_count: usize,
    pub chunk_cache_bytes: usize,
    pub chunk_cache_slots: usize,
    pub max_open_files: Option<usize>,
    pub rlimit_nofile: Option<usize>,
    pub outer_workers: Option<usize>,
    pub scan_io_cap: Option<usize>,
    pub io_concurrency: Option<usize>,
    pub io_prefetch_bytes: Option<usize>,
    pub storage_fs_kind: Option<io_guard::FilesystemKind>,
    pub storage_is_rotational: Option<bool>,
    pub storage_medium: Option<io_guard::StorageMedium>,
}

impl MultiFileRequest {
    /// Build a multi-file planning request with policy defaults for descriptor
    /// and metadata-scan concurrency caps.
    pub fn new(file_count: usize, chunk_cache_bytes: usize, chunk_cache_slots: usize) -> Self {
        Self {
            file_count,
            chunk_cache_bytes,
            chunk_cache_slots,
            max_open_files: None,
            rlimit_nofile: None,
            outer_workers: None,
            scan_io_cap: None,
            io_concurrency: None,
            io_prefetch_bytes: None,
            storage_fs_kind: None,
            storage_is_rotational: None,
            storage_medium: None,
        }
    }
}

/// Multi-file execution plan enforcing nested-thread bounds, descriptor caps,
/// amortized chunk caches, and metadata-scan I/O isolation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiFilePlan {
    pub budget_cpus: usize,
    pub outer_workers: usize,
    pub scan_workers: usize,
    pub file_workers: usize,
    pub inner_rayon_threads: usize,
    pub max_open_files: usize,
    pub total_chunk_cache_bytes: usize,
    pub per_file_chunk_cache_bytes: usize,
    pub per_file_chunk_cache_slots: usize,
    pub initial_batch_files: usize,
    pub io_concurrency: Option<usize>,
    pub io_prefetch_bytes: usize,
    pub storage_medium: io_guard::StorageMedium,
    pub oversubscribed: bool,
    pub warnings: Vec<String>,
}

/// Snapshot of planning decisions and closed-loop RSS telemetry accumulated by
/// a [`PlannedSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTelemetry {
    pub probe_source: String,
    pub available_bytes: u64,
    pub process_rss_bytes: u64,
    pub peak_observed_rss_bytes: u64,
    pub budget_bytes: u128,
    pub budget_cpus: usize,
    pub ledger_reserved_bytes: u64,
    pub ledger_reserved_cpus: usize,
    pub open_calls: u64,
    pub planned_wavefronts: u64,
    pub planned_multifile_calls: u64,
    pub rss_shrink_events: u64,
    pub rss_coalesce_events: u64,
    pub last_batch_window: Vec<u64>,
    pub last_batch_action: Option<String>,
    pub max_read_bytes_cap: u64,
    pub max_chunk_bytes_cap: u64,
    pub max_open_files_cap: usize,
}

impl SessionTelemetry {
    fn new(
        mem: &SystemMemoryInfo,
        budget_bytes: u128,
        budget_cpus: usize,
        ledger_reserved_bytes: u64,
        ledger_reserved_cpus: usize,
    ) -> Self {
        Self {
            probe_source: mem.probe_source.clone(),
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            peak_observed_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            budget_cpus,
            ledger_reserved_bytes,
            ledger_reserved_cpus,
            open_calls: 0,
            planned_wavefronts: 0,
            planned_multifile_calls: 0,
            rss_shrink_events: 0,
            rss_coalesce_events: 0,
            last_batch_window: Vec::new(),
            last_batch_action: None,
            max_read_bytes_cap: 0,
            max_chunk_bytes_cap: 0,
            max_open_files_cap: 0,
        }
    }
}

struct SessionState {
    mem: SystemMemoryInfo,
    ledger: Option<CooperativeLedgerSnapshot>,
    lease: Option<CooperativeHostLease>,
    budget_bytes: u128,
    budget_cpus: usize,
    telemetry: SessionTelemetry,
}

/// Unified resource governor coordinating readers, streaming writers,
/// multi-file scans, scoped Rayon execution, cooperative host leases, and
/// live RSS telemetry from one [`ResourceBudget`].
pub struct PlannedSession {
    budget: ResourceBudget,
    mem_override: Option<SystemMemoryInfo>,
    alloc_cpus_override: Option<usize>,
    state: Mutex<SessionState>,
}

fn lock_state(mutex: &Mutex<SessionState>) -> std::sync::MutexGuard<'_, SessionState> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn compute_budget_cpus(
    budget: &ResourceBudget,
    mem: &SystemMemoryInfo,
    alloc_cpus_override: Option<usize>,
    mem_is_override: bool,
    ledger_reserved_cpus: usize,
) -> usize {
    let alloc_cpus = alloc_cpus_override
        .unwrap_or_else(|| {
            if mem_is_override {
                mem.allocation_cpus
            } else {
                probe_allocation_parallelism()
            }
        })
        .max(1);
    let free_cpus = alloc_cpus.saturating_sub(ledger_reserved_cpus).max(1);
    let physical = mem.physical_cpus.clamp(1, alloc_cpus);
    let base_cpus = if budget.prefer_physical_cores {
        physical.min(free_cpus).max(1)
    } else {
        free_cpus
    };
    match budget.num_threads {
        Some(requested) => requested.clamp(1, base_cpus),
        None => base_cpus,
    }
}

fn compute_budget_bytes(
    budget: &ResourceBudget,
    mem: &SystemMemoryInfo,
    ledger_reserved_bytes: u64,
) -> u128 {
    let mut warnings = Vec::new();
    let eff_max_mem = budget.max_mem_bytes.or_else(read_max_mem_env);
    compute_safe_host_pool(
        mem.available_bytes,
        eff_max_mem,
        budget.shared_mmap_bytes,
        ledger_reserved_bytes,
        &budget.policy,
        &mut warnings,
    )
}

fn load_ledger_snapshot(
    ledger_dir: Option<&Path>,
    exclude_path: Option<&Path>,
) -> Option<CooperativeLedgerSnapshot> {
    let dir = ledger_dir?;
    read_cooperative_ledger(Some(dir), exclude_path).ok()
}

fn usize_from_u128_clamped(val: u128) -> usize {
    usize::try_from(val).unwrap_or(usize::MAX)
}

impl PlannedSession {
    /// Create a session backed by live OS/cgroup/scheduler memory and topology probes.
    pub fn new(budget: ResourceBudget) -> Result<Self> {
        budget.validate()?;
        let mem = probe_system_memory();
        let ledger = load_ledger_snapshot(budget.ledger_dir.as_deref(), None);
        let ledger_bytes = ledger.as_ref().map_or(0, |l| l.reserved_bytes);
        let ledger_cpus = ledger.as_ref().map_or(0, |l| l.reserved_cpus);
        let budget_bytes = compute_budget_bytes(&budget, &mem, ledger_bytes);
        let budget_cpus = compute_budget_cpus(&budget, &mem, None, false, ledger_cpus);
        let telemetry =
            SessionTelemetry::new(&mem, budget_bytes, budget_cpus, ledger_bytes, ledger_cpus);
        Ok(Self {
            budget,
            mem_override: None,
            alloc_cpus_override: None,
            state: Mutex::new(SessionState {
                mem,
                ledger,
                lease: None,
                budget_bytes,
                budget_cpus,
                telemetry,
            }),
        })
    }

    /// Create a deterministic session using caller-supplied memory, CPU, and
    /// ledger snapshots without probing host procfs/sysfs.
    pub fn with_overrides(
        budget: ResourceBudget,
        mem: SystemMemoryInfo,
        alloc_cpus_override: Option<usize>,
        ledger: Option<CooperativeLedgerSnapshot>,
    ) -> Result<Self> {
        budget.validate()?;
        let ledger_bytes = ledger.as_ref().map_or(0, |l| l.reserved_bytes);
        let ledger_cpus = ledger.as_ref().map_or(0, |l| l.reserved_cpus);
        let budget_bytes = compute_budget_bytes(&budget, &mem, ledger_bytes);
        let budget_cpus =
            compute_budget_cpus(&budget, &mem, alloc_cpus_override, true, ledger_cpus);
        let telemetry =
            SessionTelemetry::new(&mem, budget_bytes, budget_cpus, ledger_bytes, ledger_cpus);
        Ok(Self {
            budget,
            mem_override: Some(mem.clone()),
            alloc_cpus_override,
            state: Mutex::new(SessionState {
                mem,
                ledger,
                lease: None,
                budget_bytes,
                budget_cpus,
                telemetry,
            }),
        })
    }

    /// Return the resolved [`ResourceBudget`] owned by this session.
    pub fn budget(&self) -> &ResourceBudget {
        &self.budget
    }

    /// Return the active CPU concurrency budget after ledger reservations.
    pub fn budget_cpus(&self) -> usize {
        lock_state(&self.state).budget_cpus
    }

    /// Return the active memory budget in bytes after ledger and shared-mmap deductions.
    pub fn budget_bytes(&self) -> u128 {
        lock_state(&self.state).budget_bytes
    }

    /// Return a copy of the latest [`SystemMemoryInfo`] snapshot.
    pub fn memory_snapshot(&self) -> SystemMemoryInfo {
        lock_state(&self.state).mem.clone()
    }

    fn refresh_locked_state(&self, st: &mut SessionState, ledger_dir_override: Option<&Path>) {
        if self.mem_override.is_none() {
            st.mem = probe_system_memory();
        }
        if let Some(dir) = ledger_dir_override.or(self.budget.ledger_dir.as_deref()) {
            let exclude = st.lease.as_ref().map(CooperativeHostLease::path);
            st.ledger = load_ledger_snapshot(Some(dir), exclude);
        }
        let ledger_bytes = st.ledger.as_ref().map_or(0, |l| l.reserved_bytes);
        let ledger_cpus = st.ledger.as_ref().map_or(0, |l| l.reserved_cpus);
        st.budget_bytes = compute_budget_bytes(&self.budget, &st.mem, ledger_bytes);
        st.budget_cpus = compute_budget_cpus(
            &self.budget,
            &st.mem,
            self.alloc_cpus_override,
            self.mem_override.is_some(),
            ledger_cpus,
        );
        st.telemetry.probe_source = st.mem.probe_source.clone();
        st.telemetry.available_bytes = st.mem.available_bytes;
        st.telemetry.process_rss_bytes = st.mem.process_rss_bytes;
        st.telemetry.peak_observed_rss_bytes = st
            .telemetry
            .peak_observed_rss_bytes
            .max(st.mem.process_rss_bytes);
        st.telemetry.budget_bytes = st.budget_bytes;
        st.telemetry.budget_cpus = st.budget_cpus;
        st.telemetry.ledger_reserved_bytes = ledger_bytes;
        st.telemetry.ledger_reserved_cpus = ledger_cpus;
    }

    /// Refresh live OS memory and cooperative ledger state (no-op when overrides are pinned).
    pub fn refresh_state(&self) {
        let mut st = lock_state(&self.state);
        self.refresh_locked_state(&mut st, None);
    }

    /// Acquire and retain a cross-process cooperative host lease on this session.
    ///
    /// Own-lease reservations are excluded when refreshing the ledger so the
    /// session does not double-count itself.
    pub fn acquire_lease(
        &self,
        reserved_bytes: u64,
        reserved_cpus: usize,
        ledger_dir: Option<&Path>,
    ) -> Result<PathBuf> {
        let dir = ledger_dir.or(self.budget.ledger_dir.as_deref());
        let lease = CooperativeHostLease::acquire(reserved_bytes, reserved_cpus, dir)?;
        let path = lease.path().to_path_buf();
        let mut st = lock_state(&self.state);
        st.lease = Some(lease);
        self.refresh_locked_state(&mut st, dir);
        Ok(path)
    }

    /// Release any cooperative host lease held by this session.
    pub fn release_lease(&self) {
        let mut st = lock_state(&self.state);
        if let Some(mut lease) = st.lease.take() {
            lease.release();
        }
    }

    /// Derive clamped reader open guard ceilings from the active budget and policy.
    pub fn open_limits(
        &self,
        default_read_cap: u64,
        default_chunk_cap: u64,
        default_header_cap: u64,
    ) -> OpenBudgetLimits {
        let mut st = lock_state(&self.state);
        let eff_max_mem = self.budget.max_mem_bytes.or_else(read_max_mem_env);
        let limits = clamp_open_limits(
            st.mem.available_bytes,
            eff_max_mem,
            default_read_cap,
            default_chunk_cap,
            default_header_cap,
            &self.budget.policy,
        );
        st.telemetry.open_calls = st.telemetry.open_calls.saturating_add(1);
        st.telemetry.max_read_bytes_cap = limits.max_read_bytes;
        st.telemetry.max_chunk_bytes_cap = limits.max_chunk_bytes;
        limits
    }

    /// Plan an N-D streaming wavefront using this session's budget and overrides.
    pub fn plan_wavefront(
        &self,
        shape: &[u64],
        itemsize: u64,
        source_chunks: Option<&[u64]>,
        target_chunks: Option<&[u64]>,
        concurrent_vars: u64,
        unlimited_axis: Option<usize>,
        explicit_window: Option<&[u64]>,
        auto_stream_override: Option<AutoStreamMode>,
    ) -> Result<WavefrontPlan> {
        let mut st = lock_state(&self.state);
        // `st.budget_cpus` already excludes `ledger.reserved_cpus`, so pass a
        // zero-CPU ledger clone to preserve byte deductions without subtracting CPUs twice.
        let net_ledger = st.ledger.as_ref().map(|l| CooperativeLedgerSnapshot {
            reserved_cpus: 0,
            ..l.clone()
        });
        let req = WavefrontRequest {
            shape,
            source_chunks,
            target_chunks,
            itemsize,
            concurrent_vars,
            unlimited_axis,
            explicit_window,
            max_mem_bytes: self.budget.max_mem_bytes,
            shared_mmap_bytes: self.budget.shared_mmap_bytes,
            extra_private_bytes: self.budget.extra_private_bytes,
            prefetch_buffers: self.budget.prefetch_buffers,
            num_workers: self.budget.num_workers,
            threads_per_worker: self.budget.num_threads.map(|t| t.min(st.budget_cpus)),
            auto_stream: auto_stream_override.unwrap_or(self.budget.auto_stream),
            ledger: net_ledger.as_ref(),
            policy: self.budget.policy,
            mem_override: self.mem_override.as_ref(),
            alloc_cpus_override: Some(st.budget_cpus),
        };
        let plan = plan_streaming_wavefront(&req)?;
        st.telemetry.planned_wavefronts = st.telemetry.planned_wavefronts.saturating_add(1);
        st.telemetry.last_batch_window = plan.window_shape.clone();
        Ok(plan)
    }

    /// Plan multi-worker process and Rayon thread sizing using this session's budget.
    pub fn plan_worker_pool(
        &self,
        task_count: Option<usize>,
        per_worker_base_bytes: u64,
        per_task_bytes: u64,
        min_worker_budget_bytes: Option<u64>,
        max_workers: Option<usize>,
        threads_per_worker: Option<usize>,
    ) -> Result<WorkerPoolPlan> {
        let st = lock_state(&self.state);
        let req = WorkerPoolRequest {
            task_count,
            per_worker_base_bytes,
            extra_private_bytes: self.budget.extra_private_bytes,
            shared_mmap_bytes: self.budget.shared_mmap_bytes,
            per_task_bytes,
            min_worker_budget_bytes,
            max_workers: max_workers.or(self.budget.num_workers),
            threads_per_worker: threads_per_worker.or(self.budget.num_threads),
            prefetch_buffers: self.budget.prefetch_buffers,
            prefer_physical_cores: self.budget.prefer_physical_cores,
            clamp_low_ram: self.budget.clamp_low_ram,
            explicit_max_mem_bytes: self.budget.max_mem_bytes,
            ledger: st.ledger.as_ref(),
            policy: self.budget.policy,
            mem_override: self.mem_override.as_ref(),
            alloc_cpus_override: self.alloc_cpus_override,
            netcdfrust_workers_env: None,
            skyborn_workers_env: None,
            rayon_threads_env: None,
        };
        rs_plan_worker_pool(&req)
    }

    /// Compute a unified multi-file execution plan enforcing nested-thread
    /// caps, `RLIMIT_NOFILE`-bounded descriptors, amortized chunk caches, and
    /// isolated metadata-scan I/O concurrency.
    pub fn plan_multifile(&self, req: &MultiFileRequest) -> Result<MultiFilePlan> {
        if req.max_open_files == Some(0)
            || req.outer_workers == Some(0)
            || req.scan_io_cap == Some(0)
            || req.io_concurrency == Some(0)
            || req.io_prefetch_bytes == Some(0)
        {
            return Err(PlannerError::InvalidArgument(
                "max_open_files, outer_workers, scan_io_cap, io_concurrency, and io_prefetch_bytes must be positive".to_string(),
            ));
        }

        let mut st = lock_state(&self.state);
        let n_files = req.file_count.max(1);
        let budget_cpus = st.budget_cpus.max(1);
        let mut warnings = Vec::new();

        // Contract 1: prevent nested oversubscription across outer callers (e.g. Dask),
        // internal file workers, and per-file Rayon thread pools.
        let outer_workers = req
            .outer_workers
            .or(self.budget.num_workers)
            .unwrap_or(1)
            .max(1);
        let available_for_inner = (budget_cpus / outer_workers).max(1);
        let oversubscribed = outer_workers > budget_cpus;
        if oversubscribed {
            warnings.push(format!(
                "outer_workers ({outer_workers}) exceeds CPU budget ({budget_cpus}); clamping internal file and Rayon parallelism to 1."
            ));
        }

        let requested_threads = self
            .budget
            .num_threads
            .unwrap_or(available_for_inner)
            .clamp(1, available_for_inner);
        let file_workers = requested_threads.min(n_files).max(1);
        let inner_rayon_threads = (requested_threads / file_workers).max(1);

        let storage_medium = resolve_storage_medium(req.storage_medium, req.storage_is_rotational);
        let is_tape_or_offline = storage_medium == io_guard::StorageMedium::TapeOrOffline;
        if is_tape_or_offline
            && self.budget.policy.offline_storage_policy == OfflineStoragePolicy::FailFast
        {
            return Err(PlannerError::OfflineStorage(
                "refusing multi-file access on offline/archival storage (storage_medium=tape_or_offline) under offline_storage_policy='fail_fast' to avoid blocking tape recalls"
                    .to_string(),
            ));
        }

        let explicit_or_policy_io = req
            .io_concurrency
            .or(self.budget.io_concurrency)
            .or(self.budget.policy.default_io_concurrency);
        let io_concurrency = if is_tape_or_offline {
            let cap = self.budget.policy.tape_io_concurrency.max(1);
            if self.budget.policy.offline_storage_policy == OfflineStoragePolicy::WarnSequential {
                warnings.push(format!(
                    "Detected tape/offline storage medium; serializing metadata scans (scan_workers=1) and forcing sequential I/O (io_concurrency={cap})."
                ));
            }
            Some(cap)
        } else {
            explicit_or_policy_io.or_else(|| {
                if !self.budget.policy.auto_detect_storage_io {
                    return None;
                }
                let fs_kind = req
                    .storage_fs_kind
                    .unwrap_or(io_guard::FilesystemKind::Unknown);
                io_guard::recommend_io_concurrency_for_medium(
                    fs_kind,
                    storage_medium,
                    requested_threads,
                    self.budget.policy.rotational_io_concurrency,
                    self.budget.policy.tape_io_concurrency,
                    self.budget.policy.network_io_concurrency,
                )
            })
        };
        let budget_cap_usize = usize_from_u128_clamped(st.budget_bytes.max(1));
        let io_prefetch_bytes = match req.io_prefetch_bytes.or(self.budget.io_prefetch_bytes) {
            Some(explicit) => explicit.min(budget_cap_usize).max(1),
            None => {
                let mut auto = self
                    .budget
                    .policy
                    .default_io_prefetch_bytes
                    .min((budget_cap_usize / 4).max(1))
                    .max(1);
                if is_tape_or_offline {
                    auto = auto.min(TAPE_AUTO_PREFETCH_CAP_BYTES).max(1);
                }
                auto
            }
        };

        // Contract 4: isolate metadata-scan I/O concurrency from CPU count,
        // and cap metadata-scan concurrency when disk I/O concurrency is limited.
        let scan_workers = if is_tape_or_offline {
            1
        } else {
            let scan_cap = req
                .scan_io_cap
                .unwrap_or(self.budget.policy.default_scan_io_workers)
                .max(1);
            let scan_cap = match io_concurrency {
                Some(io_cap) => scan_cap.min(io_cap.max(1)),
                None => scan_cap,
            };
            scan_cap.min(available_for_inner).min(n_files).max(1)
        };

        // Contract 2: clamp open-file LRU capacity below RLIMIT_NOFILE.
        let base_cap = req
            .max_open_files
            .unwrap_or(self.budget.policy.default_max_open_files)
            .max(1);
        let mut max_open_files = base_cap.min(n_files).max(1);
        if let Some(soft_nofile) = req.rlimit_nofile.or_else(probe_rlimit_nofile) {
            let safe_nofile =
                (soft_nofile / self.budget.policy.nofile_headroom_divisor.max(1)).max(1);
            if max_open_files > safe_nofile {
                warnings.push(format!(
                    "Clamping max_open_files from {max_open_files} to {safe_nofile} for RLIMIT_NOFILE ({soft_nofile})."
                ));
                max_open_files = safe_nofile;
            }
        }

        // Contract 2: amortize total chunk cache across max_open_files under budget.
        let eff_max_mem = self.budget.max_mem_bytes.or_else(read_max_mem_env);
        let limits = clamp_open_limits(
            st.mem.available_bytes,
            eff_max_mem,
            u64::MAX,
            u64::try_from(req.chunk_cache_bytes.max(1)).unwrap_or(u64::MAX),
            u64::MAX,
            &self.budget.policy,
        );
        let total_cache_u128 = u128::from(limits.max_chunk_bytes)
            .min(u128::try_from(req.chunk_cache_bytes).unwrap_or(u128::MAX));
        let total_chunk_cache_bytes = usize_from_u128_clamped(total_cache_u128);
        let per_file_chunk_cache_bytes = total_chunk_cache_bytes / max_open_files.max(1);
        let per_file_chunk_cache_slots = if per_file_chunk_cache_bytes == 0 {
            0
        } else {
            req.chunk_cache_slots.max(1)
        };

        // Contract 3: initial cross-file wave window bounded by open-file cap and workers.
        let initial_batch_files = n_files
            .min(max_open_files)
            .min(file_workers.saturating_mul(self.budget.prefetch_buffers.max(1)))
            .max(1);

        st.telemetry.planned_multifile_calls =
            st.telemetry.planned_multifile_calls.saturating_add(1);
        st.telemetry.max_chunk_bytes_cap = limits.max_chunk_bytes;
        st.telemetry.max_read_bytes_cap = limits.max_read_bytes;
        st.telemetry.max_open_files_cap = max_open_files;
        st.telemetry.last_batch_window = vec![u64::try_from(initial_batch_files).unwrap_or(1)];

        Ok(MultiFilePlan {
            budget_cpus,
            outer_workers,
            scan_workers,
            file_workers,
            inner_rayon_threads,
            max_open_files,
            total_chunk_cache_bytes,
            per_file_chunk_cache_bytes,
            per_file_chunk_cache_slots,
            initial_batch_files,
            io_concurrency,
            io_prefetch_bytes,
            storage_medium,
            oversubscribed,
            warnings,
        })
    }

    /// Resolve automatic `io_concurrency` from opened-file OS storage hints
    /// when neither explicit request arguments nor policy defaults pinned it.
    pub fn resolve_auto_io_concurrency(
        &self,
        fs_kind: io_guard::FilesystemKind,
        is_rotational: Option<bool>,
        compute_threads: usize,
    ) -> Option<usize> {
        let medium = resolve_storage_medium(None, is_rotational);
        self.resolve_auto_io_concurrency_for_medium(fs_kind, medium, compute_threads)
    }

    /// Resolve automatic `io_concurrency` using a classified [`io_guard::StorageMedium`].
    pub fn resolve_auto_io_concurrency_for_medium(
        &self,
        fs_kind: io_guard::FilesystemKind,
        medium: io_guard::StorageMedium,
        compute_threads: usize,
    ) -> Option<usize> {
        if !self.budget.policy.auto_detect_storage_io {
            return None;
        }
        io_guard::recommend_io_concurrency_for_medium(
            fs_kind,
            medium,
            compute_threads,
            self.budget.policy.rotational_io_concurrency,
            self.budget.policy.tape_io_concurrency,
            self.budget.policy.network_io_concurrency,
        )
    }

    /// Contract 5: compute consolidated cross-file `preferred_chunks` by
    /// growing integer multiples along `concat_axis` while locking every
    /// non-concatenation axis 1:1 to its on-disk chunk extent.
    pub fn plan_mf_chunks(
        &self,
        virtual_shape: &[u64],
        base_chunks: &[u64],
        itemsize: u64,
        concat_axis: usize,
        max_chunk_bytes_override: Option<u128>,
    ) -> Result<Vec<u64>> {
        if concat_axis >= virtual_shape.len() {
            return Err(PlannerError::InvalidArgument(format!(
                "concat_axis {concat_axis} out of range for rank {}",
                virtual_shape.len()
            )));
        }
        let st = lock_state(&self.state);
        let default_target = u128::from(self.budget.policy.mf_target_chunk_bytes);
        let budget_cap = pareto_knee_cap(st.budget_cpus, st.budget_bytes, &self.budget.policy);
        let target_bytes = max_chunk_bytes_override
            .unwrap_or_else(|| default_target.min(budget_cap))
            .max(1);
        let mut fixed_axes = vec![true; virtual_shape.len()];
        fixed_axes[concat_axis] = false;
        let mut priority = Vec::with_capacity(virtual_shape.len());
        priority.push(concat_axis);
        for ax in 0..virtual_shape.len() {
            if ax != concat_axis {
                priority.push(ax);
            }
        }
        consolidate_chunks(
            virtual_shape,
            base_chunks,
            itemsize,
            target_bytes,
            Some(&priority),
            Some(&fixed_axes),
        )
    }

    /// Build a closed-loop [`LiveRssGovernor`] for single-axis batch windows
    /// (files in multi-file scans or chunks/slabs in streaming writers).
    pub fn batch_governor(
        &self,
        total_items: usize,
        per_item_working_set_bytes: u128,
        allow_coalesce: bool,
    ) -> Result<LiveRssGovernor> {
        let st = lock_state(&self.state);
        let total = u64::try_from(total_items.max(1)).unwrap_or(u64::MAX);
        let pareto_cap = pareto_knee_cap(st.budget_cpus, st.budget_bytes, &self.budget.policy);
        let plan = WavefrontPlan {
            probe_source: st.mem.probe_source.clone(),
            total_bytes: st.mem.total_bytes,
            available_bytes: st.mem.available_bytes,
            process_rss_bytes: st.mem.process_rss_bytes,
            budget_bytes: st.budget_bytes,
            pareto_cap_bytes: pareto_cap.max(per_item_working_set_bytes.max(1)),
            element_group_bytes: per_item_working_set_bytes.max(1),
            should_stream: true,
            strategy: WavefrontStrategy::SinglePassWavefront,
            window_shape: vec![1],
            read_chunks: vec![1],
            write_chunks: vec![1],
            temp_stages: Vec::new(),
            estimated_working_set_bytes: per_item_working_set_bytes,
            total_io_ops: u128::from(total),
            prefetch_buffers: self.budget.prefetch_buffers,
            num_workers: 1,
            threads_per_worker: st.budget_cpus,
            extra_private_bytes: self.budget.extra_private_bytes,
            shared_mmap_bytes: self.budget.shared_mmap_bytes,
            oversubscribed: false,
            warnings: Vec::new(),
        };
        LiveRssGovernor::from_plan(
            &plan,
            vec![1],
            vec![total],
            allow_coalesce,
            self.budget.policy,
        )
    }

    /// Build a closed-loop [`LiveRssGovernor`] for cross-file decode wavefronts,
    /// keeping batch sizes aligned to single-file increments.
    pub fn multifile_governor(
        &self,
        file_count: usize,
        per_file_working_set_bytes: u128,
        allow_coalesce: bool,
    ) -> Result<LiveRssGovernor> {
        self.batch_governor(file_count, per_file_working_set_bytes, allow_coalesce)
    }

    /// Build a [`LiveRssGovernor`] tied to an existing [`WavefrontPlan`].
    pub fn governor_for(
        &self,
        plan: &WavefrontPlan,
        align_chunks: Vec<u64>,
        domain_shape: Vec<u64>,
        allow_coalesce: bool,
    ) -> Result<LiveRssGovernor> {
        LiveRssGovernor::from_plan(
            plan,
            align_chunks,
            domain_shape,
            allow_coalesce,
            self.budget.policy,
        )
    }

    /// Step a [`LiveRssGovernor`] with an explicit RSS/availability sample and
    /// record the resulting action and peak RSS in session telemetry.
    pub fn observe_batch(
        &self,
        governor: &LiveRssGovernor,
        current_batch: &[u64],
        current_rss_bytes: u64,
        available_bytes: u64,
        estimated_working_set_bytes: u128,
    ) -> Result<AdjustedBatchWindow> {
        let adj = governor.observe_and_adjust(
            current_batch,
            current_rss_bytes,
            available_bytes,
            estimated_working_set_bytes,
        )?;
        self.record_adjustment(&adj, current_rss_bytes);
        Ok(adj)
    }

    /// Step a [`LiveRssGovernor`] using live OS/cgroup memory probes (or pinned
    /// overrides) and record telemetry.
    pub fn step_governor_live(
        &self,
        governor: &LiveRssGovernor,
        current_batch: &[u64],
        estimated_working_set_bytes: u128,
    ) -> Result<AdjustedBatchWindow> {
        let (rss, avail) = if let Some(ref ov) = self.mem_override {
            (ov.process_rss_bytes, ov.available_bytes)
        } else {
            let mem = probe_system_memory();
            (mem.process_rss_bytes, mem.available_bytes)
        };
        self.observe_batch(
            governor,
            current_batch,
            rss,
            avail,
            estimated_working_set_bytes,
        )
    }

    fn record_adjustment(&self, adj: &AdjustedBatchWindow, observed_rss_bytes: u64) {
        let mut st = lock_state(&self.state);
        st.telemetry.peak_observed_rss_bytes =
            st.telemetry.peak_observed_rss_bytes.max(observed_rss_bytes);
        st.telemetry.last_batch_window = adj.next_batch.clone();
        st.telemetry.last_batch_action = Some(adj.action.as_str().to_string());
        match adj.action {
            BatchAction::Shrink => {
                st.telemetry.rss_shrink_events = st.telemetry.rss_shrink_events.saturating_add(1);
            }
            BatchAction::Coalesce => {
                st.telemetry.rss_coalesce_events =
                    st.telemetry.rss_coalesce_events.saturating_add(1);
            }
            BatchAction::Hold => {}
        }
    }

    /// Maximum uncompressed bytes allowed in one bounded streaming-write compression batch.
    pub fn bounded_write_batch_bytes(&self) -> u128 {
        let st = lock_state(&self.state);
        let default_cap = u128::from(self.budget.policy.default_write_batch_bytes);
        let budget_share =
            scale_u128_by_ratio(st.budget_bytes, self.budget.policy.open_chunk_fraction);
        budget_share.max(1).min(default_cap.max(1))
    }

    /// Maximum chunk count allowed in one bounded streaming-write compression batch.
    pub fn bounded_write_batch_chunks(&self, chunk_bytes: usize) -> usize {
        if chunk_bytes == 0 {
            return 1;
        }
        let batch_bytes = self.bounded_write_batch_bytes();
        let cb = u128::try_from(chunk_bytes).unwrap_or(u128::MAX);
        usize_from_u128_clamped((batch_bytes / cb).max(1))
    }

    /// Execute `f` inside this session's scoped Rayon pool, clamped to `budget_cpus`.
    pub fn execute<R: Send>(&self, threads: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
        assert_ne!(threads, Some(0), "threads must be positive");
        let cap = self.budget_cpus().max(1);
        let requested = threads
            .or(self.budget.num_threads)
            .or_else(current_scoped_threads)
            .map(|n| n.clamp(1, cap));
        let eff = requested.or(Some(cap));
        run_with_resolved(eff, f)
    }

    /// Create a [`StderrProgressReporter`] inheriting child-worker suppression when
    /// running inside a multi-worker budget.
    pub fn progress_reporter(
        &self,
        label: &'static str,
        codec_name: &'static str,
        total_items: Option<usize>,
        target_name: Option<&str>,
        mode: ProgressMode,
        is_child_worker: bool,
    ) -> StderrProgressReporter {
        StderrProgressReporter::for_stderr(
            label,
            codec_name,
            total_items,
            target_name,
            mode,
            is_child_worker,
        )
    }

    /// Return a point-in-time [`SessionTelemetry`] snapshot.
    pub fn telemetry(&self) -> SessionTelemetry {
        lock_state(&self.state).telemetry.clone()
    }
}
