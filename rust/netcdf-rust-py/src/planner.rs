//! PyO3 bindings for `netcdf-planner` resource probing, scoped Rayon control,
//! chunk consolidation, wavefront planning, live RSS governance, cooperative
//! host leases, and pure-Rust progress reporting.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::ffi_detach::detach_serial;

use netcdf_planner::{
    adjust_batch_window as rs_adjust_batch_window, adjust_single_axis_window,
    clamp_open_limits as rs_clamp_open_limits, consolidate_chunks as rs_consolidate_chunks,
    plan_streaming_wavefront, plan_worker_pool as rs_plan_worker_pool,
    probe_system_memory as rs_probe_system_memory,
    read_cooperative_ledger as rs_read_cooperative_ledger, AdjustedBatchWindow,
    AdjustedSingleAxisWindow, AutoStreamMode, BatchWindowContext,
    CooperativeHostLease as RsCooperativeHostLease, LiveRssGovernor as RsLiveRssGovernor,
    MultiFilePlan, MultiFileRequest, PlannedSession as RsPlannedSession, PlannerError,
    PlannerPolicy, ProgressMode, ProgressReporter as _, ProgressSnapshot, RechunkStage,
    ResourceBudget as RsResourceBudget, SessionTelemetry, StderrProgressReporter, SystemMemoryInfo,
    WavefrontPlan, WavefrontRequest, WavefrontStrategy, WorkerPoolPlan, WorkerPoolRequest,
};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

const DEFAULT_READ_CAP: u64 = u64::MAX;
const DEFAULT_CHUNK_CAP: u64 = 256 * 1024 * 1024;
const DEFAULT_HEADER_CAP: u64 = 64 * 1024 * 1024;

fn planner_err_to_py(err: PlannerError) -> PyErr {
    match err {
        PlannerError::InvalidArgument(_) | PlannerError::DimensionMismatch { .. } => {
            PyValueError::new_err(err.to_string())
        }
        PlannerError::Io(io_err) => PyOSError::new_err(io_err.to_string()),
        PlannerError::LeaseContended(msg) => PyRuntimeError::new_err(msg),
        PlannerError::OfflineStorage(msg) => PyOSError::new_err(msg),
    }
}

pub(crate) fn parse_storage_medium(raw: &str) -> PyResult<netcdf_planner::StorageMedium> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "solid_state" | "ssd" | "nvme" => Ok(netcdf_planner::StorageMedium::SolidState),
        "rotational" | "hdd" => Ok(netcdf_planner::StorageMedium::Rotational),
        "tape_or_offline" | "tape" | "offline" => Ok(netcdf_planner::StorageMedium::TapeOrOffline),
        "unknown" => Ok(netcdf_planner::StorageMedium::Unknown),
        other => Err(PyValueError::new_err(format!(
            "unsupported storage_medium {other:?}; expected 'solid_state', 'rotational', 'tape_or_offline', or 'unknown'"
        ))),
    }
}

fn map_label(label: &str) -> PyResult<&'static str> {
    match label.trim().to_ascii_lowercase().as_str() {
        "read" => Ok("read"),
        "write" => Ok("write"),
        "copy" => Ok("copy"),
        "pack" => Ok("pack"),
        "sync" => Ok("sync"),
        "scan" => Ok("scan"),
        _ => Err(PyValueError::new_err(format!(
            "unsupported progress label {label:?}; expected one of 'read', 'write', 'copy', 'pack', 'sync', 'scan'"
        ))),
    }
}

fn map_codec_name(codec_name: &str) -> PyResult<&'static str> {
    match codec_name.trim().to_ascii_lowercase().as_str() {
        "none" => Ok("none"),
        "deflate" => Ok("deflate"),
        "gzip" => Ok("gzip"),
        "zlib" => Ok("zlib"),
        "zstd" => Ok("zstd"),
        "lz4" => Ok("lz4"),
        "szip" => Ok("szip"),
        "bzip2" => Ok("bzip2"),
        "blosc" => Ok("blosc"),
        _ => Err(PyValueError::new_err(format!(
            "unsupported progress codec_name {codec_name:?}; expected one of 'none', 'deflate', 'gzip', 'zlib', 'zstd', 'lz4', 'szip', 'bzip2', 'blosc'"
        ))),
    }
}

fn extract_policy_field<T>(dict: &Bound<'_, PyDict>, key: &str, dst: &mut T) -> PyResult<()>
where
    for<'a, 'py> T: FromPyObject<'a, 'py>,
    for<'a, 'py> <T as FromPyObject<'a, 'py>>::Error: std::fmt::Debug,
{
    if let Some(val) = dict.get_item(key)? {
        if !val.is_none() {
            *dst = val.extract::<T>().map_err(|e| {
                PyTypeError::new_err(format!("PlannerPolicy.{key} has invalid type: {e:?}"))
            })?;
        }
    }
    Ok(())
}

fn policy_from_py(obj: Option<&Bound<'_, PyAny>>) -> PyResult<PlannerPolicy> {
    let Some(raw) = obj else {
        return Ok(PlannerPolicy::default());
    };
    if raw.is_none() {
        return Ok(PlannerPolicy::default());
    }
    let dict: Bound<'_, PyDict> = if let Ok(d) = raw.cast::<PyDict>() {
        d.clone()
    } else if raw.hasattr("to_dict")? {
        let converted = raw.call_method0("to_dict")?;
        converted.cast::<PyDict>()?.clone()
    } else {
        return Err(PyTypeError::new_err(
            "policy must be a dict, PlannerPolicy (with to_dict()), or None",
        ));
    };

    let mut policy = PlannerPolicy::default();
    extract_policy_field(
        &dict,
        "node_headroom_ratio",
        &mut policy.node_headroom_ratio,
    )?;
    extract_policy_field(&dict, "auto_budget_ratio", &mut policy.auto_budget_ratio)?;
    extract_policy_field(
        &dict,
        "high_watermark_ratio",
        &mut policy.high_watermark_ratio,
    )?;
    extract_policy_field(&dict, "spike_multiplier", &mut policy.spike_multiplier)?;
    extract_policy_field(&dict, "spike_budget_ratio", &mut policy.spike_budget_ratio)?;
    extract_policy_field(&dict, "coalesce_ratio", &mut policy.coalesce_ratio)?;
    extract_policy_field(&dict, "grow_ratio", &mut policy.grow_ratio)?;
    extract_policy_field(
        &dict,
        "low_ram_ceiling_bytes",
        &mut policy.low_ram_ceiling_bytes,
    )?;
    extract_policy_field(
        &dict,
        "ultra_low_ram_ceiling_bytes",
        &mut policy.ultra_low_ram_ceiling_bytes,
    )?;
    extract_policy_field(
        &dict,
        "worker_min_budget_bytes",
        &mut policy.worker_min_budget_bytes,
    )?;
    extract_policy_field(&dict, "auto_floor_bytes", &mut policy.auto_floor_bytes)?;
    if let Some(val) = dict.get_item("knee_cap_bytes")? {
        policy.knee_cap_bytes = if val.is_none() {
            None
        } else {
            Some(val.extract::<u64>()?)
        };
    }
    extract_policy_field(
        &dict,
        "knee_cap_per_cpu_bytes",
        &mut policy.knee_cap_per_cpu_bytes,
    )?;
    extract_policy_field(&dict, "knee_cap_min_bytes", &mut policy.knee_cap_min_bytes)?;
    extract_policy_field(&dict, "knee_cap_max_bytes", &mut policy.knee_cap_max_bytes)?;
    extract_policy_field(&dict, "open_read_fraction", &mut policy.open_read_fraction)?;
    extract_policy_field(
        &dict,
        "open_chunk_fraction",
        &mut policy.open_chunk_fraction,
    )?;
    extract_policy_field(
        &dict,
        "open_header_fraction",
        &mut policy.open_header_fraction,
    )?;
    extract_policy_field(
        &dict,
        "default_scan_io_workers",
        &mut policy.default_scan_io_workers,
    )?;
    extract_policy_field(
        &dict,
        "default_max_open_files",
        &mut policy.default_max_open_files,
    )?;
    extract_policy_field(
        &dict,
        "nofile_headroom_divisor",
        &mut policy.nofile_headroom_divisor,
    )?;
    extract_policy_field(
        &dict,
        "mf_target_chunk_bytes",
        &mut policy.mf_target_chunk_bytes,
    )?;
    extract_policy_field(
        &dict,
        "default_write_batch_bytes",
        &mut policy.default_write_batch_bytes,
    )?;
    for (key, dst) in [
        ("default_io_concurrency", &mut policy.default_io_concurrency),
        ("network_io_concurrency", &mut policy.network_io_concurrency),
    ] {
        if let Some(val) = dict.get_item(key)? {
            *dst = if val.is_none() {
                None
            } else {
                Some(val.extract::<usize>()?)
            };
        }
    }
    extract_policy_field(
        &dict,
        "rotational_io_concurrency",
        &mut policy.rotational_io_concurrency,
    )?;
    extract_policy_field(
        &dict,
        "tape_io_concurrency",
        &mut policy.tape_io_concurrency,
    )?;
    extract_policy_field(
        &dict,
        "default_io_prefetch_bytes",
        &mut policy.default_io_prefetch_bytes,
    )?;
    extract_policy_field(
        &dict,
        "auto_detect_storage_io",
        &mut policy.auto_detect_storage_io,
    )?;
    if let Some(val) = dict.get_item("offline_storage_policy")? {
        if !val.is_none() {
            let raw: String = val.extract()?;
            policy.offline_storage_policy = netcdf_planner::OfflineStoragePolicy::parse(&raw)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
    }
    policy.validate().map_err(planner_err_to_py)?;
    Ok(policy)
}

pub(crate) fn policy_from_py_opt(obj: Option<&Bound<'_, PyAny>>) -> PyResult<PlannerPolicy> {
    policy_from_py(obj)
}

pub(crate) fn multifile_plan_to_dict<'py>(
    py: Python<'py>,
    plan: &MultiFilePlan,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("budget_cpus", plan.budget_cpus)?;
    d.set_item("outer_workers", plan.outer_workers)?;
    d.set_item("scan_workers", plan.scan_workers)?;
    d.set_item("file_workers", plan.file_workers)?;
    d.set_item("inner_rayon_threads", plan.inner_rayon_threads)?;
    d.set_item("max_open_files", plan.max_open_files)?;
    d.set_item("total_chunk_cache_bytes", plan.total_chunk_cache_bytes)?;
    d.set_item(
        "per_file_chunk_cache_bytes",
        plan.per_file_chunk_cache_bytes,
    )?;
    d.set_item(
        "per_file_chunk_cache_slots",
        plan.per_file_chunk_cache_slots,
    )?;
    d.set_item("initial_batch_files", plan.initial_batch_files)?;
    d.set_item("io_concurrency", plan.io_concurrency)?;
    d.set_item("io_prefetch_bytes", plan.io_prefetch_bytes)?;
    d.set_item("storage_medium", plan.storage_medium.as_str())?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("warnings", &plan.warnings)?;
    Ok(d.unbind())
}

fn worker_pool_plan_to_dict<'py>(py: Python<'py>, plan: &WorkerPoolPlan) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("probe_source", &plan.probe_source)?;
    d.set_item("total_bytes", plan.total_bytes)?;
    d.set_item("available_bytes", plan.available_bytes)?;
    d.set_item("logical_cpus", plan.logical_cpus)?;
    d.set_item("allocation_cpus", plan.allocation_cpus)?;
    d.set_item("physical_cpus", plan.physical_cpus)?;
    d.set_item("numa_nodes", plan.numa_nodes)?;
    d.set_item("numa_aligned", plan.numa_aligned)?;
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("rayon_threads_per_worker", plan.rayon_threads_per_worker)?;
    d.set_item("per_worker_budget_bytes", plan.per_worker_budget_bytes)?;
    d.set_item("estimated_total_rss_bytes", plan.estimated_total_rss_bytes)?;
    d.set_item("shared_mmap_bytes", plan.shared_mmap_bytes)?;
    d.set_item("ledger_reserved_bytes", plan.ledger_reserved_bytes)?;
    d.set_item("ledger_reserved_cpus", plan.ledger_reserved_cpus)?;
    d.set_item("prefetch_buffers", plan.prefetch_buffers)?;
    d.set_item("task_count", plan.task_count)?;
    d.set_item("waves", plan.waves)?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("low_ram_clamped", plan.low_ram_clamped)?;
    let env_dict = PyDict::new(py);
    for (k, v) in &plan.env_recommendations {
        env_dict.set_item(k, v)?;
    }
    d.set_item("env_recommendations", env_dict)?;
    d.set_item("warnings", &plan.warnings)?;
    Ok(d.unbind())
}

fn telemetry_to_dict<'py>(py: Python<'py>, tel: &SessionTelemetry) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("probe_source", &tel.probe_source)?;
    d.set_item("available_bytes", tel.available_bytes)?;
    d.set_item("process_rss_bytes", tel.process_rss_bytes)?;
    d.set_item("peak_observed_rss_bytes", tel.peak_observed_rss_bytes)?;
    d.set_item("budget_bytes", tel.budget_bytes)?;
    d.set_item("budget_cpus", tel.budget_cpus)?;
    d.set_item("ledger_reserved_bytes", tel.ledger_reserved_bytes)?;
    d.set_item("ledger_reserved_cpus", tel.ledger_reserved_cpus)?;
    d.set_item("open_calls", tel.open_calls)?;
    d.set_item("planned_wavefronts", tel.planned_wavefronts)?;
    d.set_item("planned_multifile_calls", tel.planned_multifile_calls)?;
    d.set_item("rss_shrink_events", tel.rss_shrink_events)?;
    d.set_item("rss_coalesce_events", tel.rss_coalesce_events)?;
    d.set_item("last_batch_window", &tel.last_batch_window)?;
    d.set_item("last_batch_action", &tel.last_batch_action)?;
    d.set_item("max_read_bytes_cap", tel.max_read_bytes_cap)?;
    d.set_item("max_chunk_bytes_cap", tel.max_chunk_bytes_cap)?;
    d.set_item("max_open_files_cap", tel.max_open_files_cap)?;
    Ok(d.unbind())
}

fn mem_info_to_dict<'py>(py: Python<'py>, info: &SystemMemoryInfo) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("total_bytes", info.total_bytes)?;
    d.set_item("available_bytes", info.available_bytes)?;
    d.set_item("process_rss_bytes", info.process_rss_bytes)?;
    d.set_item("cgroup_limit_bytes", info.cgroup_limit_bytes)?;
    d.set_item("cgroup_usage_bytes", info.cgroup_usage_bytes)?;
    d.set_item("scheduler_limit_bytes", info.scheduler_limit_bytes)?;
    d.set_item("logical_cpus", info.logical_cpus)?;
    d.set_item("allocation_cpus", info.allocation_cpus)?;
    d.set_item("physical_cpus", info.physical_cpus)?;
    d.set_item("numa_nodes", info.numa_nodes)?;
    d.set_item("compressed_bytes", info.compressed_bytes)?;
    d.set_item("probe_source", &info.probe_source)?;
    Ok(d.unbind())
}

fn rechunk_stage_to_dict<'py>(py: Python<'py>, st: &RechunkStage) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("read_chunks", &st.read_chunks)?;
    d.set_item("write_chunks", &st.write_chunks)?;
    d.set_item("working_set_bytes", st.working_set_bytes)?;
    d.set_item("io_ops", st.io_ops)?;
    Ok(d)
}

fn wavefront_plan_to_dict<'py>(py: Python<'py>, plan: &WavefrontPlan) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("probe_source", &plan.probe_source)?;
    d.set_item("total_bytes", plan.total_bytes)?;
    d.set_item("available_bytes", plan.available_bytes)?;
    d.set_item("process_rss_bytes", plan.process_rss_bytes)?;
    d.set_item("budget_bytes", plan.budget_bytes)?;
    d.set_item("pareto_cap_bytes", plan.pareto_cap_bytes)?;
    d.set_item("element_group_bytes", plan.element_group_bytes)?;
    d.set_item("should_stream", plan.should_stream)?;
    d.set_item("strategy", plan.strategy.as_str())?;
    d.set_item("window_shape", &plan.window_shape)?;
    d.set_item("read_chunks", &plan.read_chunks)?;
    d.set_item("write_chunks", &plan.write_chunks)?;
    let stages: Vec<Bound<'py, PyDict>> = plan
        .temp_stages
        .iter()
        .map(|st| rechunk_stage_to_dict(py, st))
        .collect::<PyResult<_>>()?;
    d.set_item("temp_stages", PyList::new(py, stages)?)?;
    d.set_item(
        "estimated_working_set_bytes",
        plan.estimated_working_set_bytes,
    )?;
    d.set_item("total_io_ops", plan.total_io_ops)?;
    d.set_item("prefetch_buffers", plan.prefetch_buffers)?;
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("threads_per_worker", plan.threads_per_worker)?;
    d.set_item("extra_private_bytes", plan.extra_private_bytes)?;
    d.set_item("shared_mmap_bytes", plan.shared_mmap_bytes)?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("warnings", &plan.warnings)?;
    Ok(d.unbind())
}

fn adjusted_batch_to_dict<'py>(py: Python<'py>, adj: &AdjustedBatchWindow) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("next_batch", &adj.next_batch)?;
    d.set_item("action", adj.action.as_str())?;
    d.set_item("rss_delta_bytes", adj.rss_delta_bytes)?;
    d.set_item("effective_budget_bytes", adj.effective_budget_bytes)?;
    Ok(d.unbind())
}

fn adjusted_axis_to_dict<'py>(
    py: Python<'py>,
    adj: &AdjustedSingleAxisWindow,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("next_window", adj.next_window)?;
    d.set_item("action", adj.action.as_str())?;
    d.set_item("rss_delta_bytes", adj.rss_delta_bytes)?;
    d.set_item("effective_budget_bytes", adj.effective_budget_bytes)?;
    Ok(d.unbind())
}

fn plan_from_dict(plan: &Bound<'_, PyDict>, domain_shape: &[u64]) -> PyResult<WavefrontPlan> {
    fn req<T>(d: &Bound<'_, PyDict>, key: &str) -> PyResult<T>
    where
        for<'a, 'py> T: FromPyObject<'a, 'py>,
        for<'a, 'py> <T as FromPyObject<'a, 'py>>::Error: std::fmt::Debug,
    {
        let val = d.get_item(key)?.ok_or_else(|| {
            PyValueError::new_err(format!("plan dict missing required key {key:?}"))
        })?;
        val.extract::<T>()
            .map_err(|e| PyTypeError::new_err(format!("plan[{key:?}] has invalid type: {e:?}")))
    }

    let process_rss_bytes: u64 = req(plan, "process_rss_bytes")?;
    let budget_bytes: u128 = req(plan, "budget_bytes")?;
    let pareto_cap_bytes: u128 = match plan.get_item("pareto_cap_bytes")? {
        Some(v) if !v.is_none() => v.extract::<u128>()?,
        _ => budget_bytes,
    };
    let num_workers: usize = match plan.get_item("num_workers")? {
        Some(v) if !v.is_none() => v.extract::<usize>()?,
        _ => 1,
    };
    let extra_private_bytes: u64 = match plan.get_item("extra_private_bytes")? {
        Some(v) if !v.is_none() => v.extract::<u64>()?,
        _ => 0,
    };
    let shared_mmap_bytes: u64 = match plan.get_item("shared_mmap_bytes")? {
        Some(v) if !v.is_none() => v.extract::<u64>()?,
        _ => 0,
    };

    Ok(WavefrontPlan {
        probe_source: String::new(),
        total_bytes: 0,
        available_bytes: 0,
        process_rss_bytes,
        budget_bytes,
        pareto_cap_bytes,
        element_group_bytes: 1,
        should_stream: true,
        strategy: WavefrontStrategy::SinglePassWavefront,
        window_shape: domain_shape.to_vec(),
        read_chunks: domain_shape.to_vec(),
        write_chunks: domain_shape.to_vec(),
        temp_stages: Vec::new(),
        estimated_working_set_bytes: 0,
        total_io_ops: 0,
        prefetch_buffers: 1,
        num_workers,
        threads_per_worker: 1,
        extra_private_bytes,
        shared_mmap_bytes,
        oversubscribed: false,
        warnings: Vec::new(),
    })
}

/// Probe OS, cgroup v1/v2, HPC scheduler memory limits, CPU/NUMA topology, and live RSS.
#[pyfunction]
fn probe_system_memory(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = detach_serial(py, rs_probe_system_memory);
    mem_info_to_dict(py, &info)
}

/// Probe CPU core and NUMA topology without exposing memory ceiling fields.
#[pyfunction]
fn probe_system_topology(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = detach_serial(py, rs_probe_system_memory);
    let d = PyDict::new(py);
    d.set_item("logical_cpus", info.logical_cpus)?;
    d.set_item("allocation_cpus", info.allocation_cpus)?;
    d.set_item("physical_cpus", info.physical_cpus)?;
    d.set_item("numa_nodes", info.numa_nodes)?;
    d.set_item("probe_source", &info.probe_source)?;
    Ok(d.unbind())
}

/// Plan safe worker process and Rayon thread-pool sizing under host/cgroup/ledger limits.
#[pyfunction]
#[pyo3(signature = (
    task_count=None,
    per_worker_base_bytes=0,
    extra_private_bytes=0,
    shared_mmap_bytes=0,
    per_task_bytes=0,
    min_worker_budget_bytes=None,
    max_workers=None,
    threads_per_worker=None,
    prefetch_buffers=1,
    prefer_physical_cores=false,
    clamp_low_ram=false,
    max_mem_bytes=None,
    ledger_dir=None,
    policy=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors netcdf_planner::WorkerPoolRequest keyword surface directly"
)]
fn plan_worker_pool(
    py: Python<'_>,
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    prefetch_buffers: usize,
    prefer_physical_cores: bool,
    clamp_low_ram: bool,
    max_mem_bytes: Option<u128>,
    ledger_dir: Option<PathBuf>,
    policy: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_policy = policy_from_py(policy)?;
    let ledger = match ledger_dir {
        Some(ref dir) => {
            Some(rs_read_cooperative_ledger(Some(dir.as_path()), None).map_err(planner_err_to_py)?)
        }
        None => None,
    };
    let req = WorkerPoolRequest {
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        shared_mmap_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        prefetch_buffers,
        prefer_physical_cores,
        clamp_low_ram,
        explicit_max_mem_bytes: max_mem_bytes,
        ledger: ledger.as_ref(),
        policy: parsed_policy,
        mem_override: None,
        alloc_cpus_override: None,
        netcdfrust_workers_env: None,
        skyborn_workers_env: None,
        rayon_threads_env: None,
    };
    let plan = rs_plan_worker_pool(&req).map_err(planner_err_to_py)?;
    worker_pool_plan_to_dict(py, &plan)
}

/// Set or clear the calling OS thread's scoped Rayon thread count override.
#[pyfunction]
#[pyo3(signature = (n=None))]
fn set_scoped_threads(n: Option<usize>) -> Option<usize> {
    netcdf_planner::set_scoped_threads(n)
}

/// Return the calling OS thread's active scoped Rayon thread override, if any.
#[pyfunction]
fn current_scoped_threads() -> Option<usize> {
    netcdf_planner::current_scoped_threads()
}

/// Return the effective Rayon thread count on the calling thread.
#[pyfunction]
fn active_rayon_threads() -> usize {
    netcdf_planner::active_rayon_threads()
}

/// Consolidate integer multiples of `base_chunks` without exceeding `max_bytes`.
#[pyfunction]
#[pyo3(signature = (shape, base_chunks, itemsize, max_bytes, axis_priority=None, fixed_axes=None))]
fn consolidate_chunks(
    shape: Vec<u64>,
    base_chunks: Vec<u64>,
    itemsize: u64,
    max_bytes: u128,
    axis_priority: Option<Vec<usize>>,
    fixed_axes: Option<Vec<bool>>,
) -> PyResult<Vec<u64>> {
    rs_consolidate_chunks(
        &shape,
        &base_chunks,
        itemsize,
        max_bytes,
        axis_priority.as_deref(),
        fixed_axes.as_deref(),
    )
    .map_err(planner_err_to_py)
}

/// Plan a single-pass or multi-stage N-D streaming rechunk/wavefront execution strategy.
#[pyfunction]
#[pyo3(signature = (
    shape,
    itemsize,
    source_chunks=None,
    target_chunks=None,
    concurrent_vars=1,
    unlimited_axis=None,
    explicit_window=None,
    max_mem_bytes=None,
    shared_mmap_bytes=0,
    extra_private_bytes=0,
    prefetch_buffers=1,
    num_workers=None,
    threads_per_worker=None,
    auto_stream="auto",
    ledger_dir=None,
    policy=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors netcdf_planner::WavefrontRequest keyword surface directly"
)]
fn plan_streaming_rechunk(
    py: Python<'_>,
    shape: Vec<u64>,
    itemsize: u64,
    source_chunks: Option<Vec<u64>>,
    target_chunks: Option<Vec<u64>>,
    concurrent_vars: u64,
    unlimited_axis: Option<usize>,
    explicit_window: Option<Vec<u64>>,
    max_mem_bytes: Option<u128>,
    shared_mmap_bytes: u64,
    extra_private_bytes: u64,
    prefetch_buffers: usize,
    num_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    auto_stream: &str,
    ledger_dir: Option<PathBuf>,
    policy: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let mode = AutoStreamMode::parse(auto_stream).map_err(planner_err_to_py)?;
    let parsed_policy = policy_from_py(policy)?;
    let ledger = match ledger_dir {
        Some(ref dir) => {
            Some(rs_read_cooperative_ledger(Some(dir.as_path()), None).map_err(planner_err_to_py)?)
        }
        None => None,
    };
    let req = WavefrontRequest {
        shape: &shape,
        source_chunks: source_chunks.as_deref(),
        target_chunks: target_chunks.as_deref(),
        itemsize,
        concurrent_vars,
        unlimited_axis,
        explicit_window: explicit_window.as_deref(),
        max_mem_bytes,
        shared_mmap_bytes,
        extra_private_bytes,
        prefetch_buffers,
        num_workers,
        threads_per_worker,
        auto_stream: mode,
        ledger: ledger.as_ref(),
        policy: parsed_policy,
        mem_override: None,
        alloc_cpus_override: None,
    };
    let plan = plan_streaming_wavefront(&req).map_err(planner_err_to_py)?;
    wavefront_plan_to_dict(py, &plan)
}

/// Derive live-RAM-clamped `max_read_bytes`, `max_chunk_bytes`, and `max_object_header_bytes`.
#[pyfunction]
#[pyo3(signature = (
    available_bytes,
    explicit_max_mem=None,
    default_read_cap=DEFAULT_READ_CAP,
    default_chunk_cap=DEFAULT_CHUNK_CAP,
    default_header_cap=DEFAULT_HEADER_CAP,
    policy=None,
))]
fn clamp_open_limits(
    py: Python<'_>,
    available_bytes: u64,
    explicit_max_mem: Option<u128>,
    default_read_cap: u64,
    default_chunk_cap: u64,
    default_header_cap: u64,
    policy: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_policy = policy_from_py(policy)?;
    let lim = rs_clamp_open_limits(
        available_bytes,
        explicit_max_mem,
        default_read_cap,
        default_chunk_cap,
        default_header_cap,
        &parsed_policy,
    );
    let d = PyDict::new(py);
    d.set_item("max_read_bytes", lim.max_read_bytes)?;
    d.set_item("max_chunk_bytes", lim.max_chunk_bytes)?;
    d.set_item("max_object_header_bytes", lim.max_object_header_bytes)?;
    Ok(d.unbind())
}

/// Adjust an N-D batch window based on observed RSS and available memory.
#[pyfunction]
#[pyo3(signature = (
    current_batch,
    align_chunks,
    domain_shape,
    baseline_rss_bytes,
    current_rss_bytes,
    available_bytes,
    budget_bytes,
    estimated_working_set_bytes,
    pareto_cap_bytes=None,
    allow_coalesce=true,
    num_workers=1,
    extra_private_bytes=0,
    shared_mmap_bytes=0,
    policy=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors netcdf_planner::BatchWindowContext keyword surface directly"
)]
fn adjust_batch_window(
    py: Python<'_>,
    current_batch: Vec<u64>,
    align_chunks: Vec<u64>,
    domain_shape: Vec<u64>,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    estimated_working_set_bytes: u128,
    pareto_cap_bytes: Option<u128>,
    allow_coalesce: bool,
    num_workers: usize,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    policy: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_policy = policy_from_py(policy)?;
    let ctx = BatchWindowContext {
        align_chunks: &align_chunks,
        domain_shape: &domain_shape,
        baseline_rss_bytes,
        budget_bytes,
        pareto_cap_bytes,
        allow_coalesce,
        num_workers,
        extra_private_bytes,
        shared_mmap_bytes,
        policy: parsed_policy,
    };
    let adj = rs_adjust_batch_window(
        &current_batch,
        current_rss_bytes,
        available_bytes,
        estimated_working_set_bytes,
        &ctx,
    )
    .map_err(planner_err_to_py)?;
    adjusted_batch_to_dict(py, &adj)
}

/// Adjust a single vertical/record/slab chunk window under observed RSS pressure.
#[pyfunction]
#[pyo3(signature = (
    current_window,
    total_extent,
    baseline_rss_bytes,
    current_rss_bytes,
    available_bytes,
    budget_bytes,
    per_slice_bytes,
    storage_chunk=None,
    prefetch_buffers=1,
    allow_grow=true,
    policy=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors netcdf_planner::adjust_single_axis_window keyword surface directly"
)]
fn adjust_vertical_chunk_levels(
    py: Python<'_>,
    current_window: u64,
    total_extent: u64,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    per_slice_bytes: u64,
    storage_chunk: Option<u64>,
    prefetch_buffers: usize,
    allow_grow: bool,
    policy: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let parsed_policy = policy_from_py(policy)?;
    let adj = adjust_single_axis_window(
        current_window,
        total_extent,
        storage_chunk,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        per_slice_bytes,
        prefetch_buffers,
        allow_grow,
        &parsed_policy,
    )
    .map_err(planner_err_to_py)?;
    adjusted_axis_to_dict(py, &adj)
}

/// Inspect active cooperative leases in `ledger_dir` and prune stale entries.
#[pyfunction]
#[pyo3(signature = (ledger_dir=None, exclude_path=None))]
fn read_cooperative_ledger(
    py: Python<'_>,
    ledger_dir: Option<PathBuf>,
    exclude_path: Option<PathBuf>,
) -> PyResult<Py<PyDict>> {
    let snap = rs_read_cooperative_ledger(ledger_dir.as_deref(), exclude_path.as_deref())
        .map_err(planner_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("ledger_dir", snap.ledger_dir.to_string_lossy().as_ref())?;
    d.set_item("active_leases", snap.active_leases)?;
    d.set_item("reserved_bytes", snap.reserved_bytes)?;
    d.set_item("reserved_cpus", snap.reserved_cpus)?;
    d.set_item("cleaned_stale", snap.cleaned_stale)?;
    Ok(d.unbind())
}

/// Stateful closed-loop RSS governor adjusting N-D wavefront windows dynamically.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct LiveRssGovernor {
    inner: RsLiveRssGovernor,
}

#[pymethods]
impl LiveRssGovernor {
    #[new]
    #[pyo3(signature = (
        shape,
        itemsize,
        align_chunks,
        source_chunks=None,
        target_chunks=None,
        max_mem_bytes=None,
        allow_coalesce=true,
        num_workers=None,
        threads_per_worker=None,
        auto_stream="auto",
        policy=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors WavefrontRequest and LiveRssGovernor initialization parameters"
    )]
    fn new(
        shape: Vec<u64>,
        itemsize: u64,
        align_chunks: Vec<u64>,
        source_chunks: Option<Vec<u64>>,
        target_chunks: Option<Vec<u64>>,
        max_mem_bytes: Option<u128>,
        allow_coalesce: bool,
        num_workers: Option<usize>,
        threads_per_worker: Option<usize>,
        auto_stream: &str,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mode = AutoStreamMode::parse(auto_stream).map_err(planner_err_to_py)?;
        let parsed_policy = policy_from_py(policy)?;
        let req = WavefrontRequest {
            shape: &shape,
            source_chunks: source_chunks.as_deref(),
            target_chunks: target_chunks.as_deref(),
            itemsize,
            concurrent_vars: 1,
            unlimited_axis: None,
            explicit_window: None,
            max_mem_bytes,
            shared_mmap_bytes: 0,
            extra_private_bytes: 0,
            prefetch_buffers: 1,
            num_workers,
            threads_per_worker,
            auto_stream: mode,
            ledger: None,
            policy: parsed_policy,
            mem_override: None,
            alloc_cpus_override: None,
        };
        let plan = plan_streaming_wavefront(&req).map_err(planner_err_to_py)?;
        let inner =
            RsLiveRssGovernor::from_plan(&plan, align_chunks, shape, allow_coalesce, parsed_policy)
                .map_err(planner_err_to_py)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (plan, align_chunks, domain_shape, allow_coalesce=true, policy=None))]
    fn from_plan(
        plan: &Bound<'_, PyDict>,
        align_chunks: Vec<u64>,
        domain_shape: Vec<u64>,
        allow_coalesce: bool,
        policy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let parsed_policy = policy_from_py(policy)?;
        let rs_plan = plan_from_dict(plan, &domain_shape)?;
        let inner = RsLiveRssGovernor::from_plan(
            &rs_plan,
            align_chunks,
            domain_shape,
            allow_coalesce,
            parsed_policy,
        )
        .map_err(planner_err_to_py)?;
        Ok(Self { inner })
    }

    fn observe_and_adjust(
        &self,
        py: Python<'_>,
        current_batch: Vec<u64>,
        current_rss_bytes: u64,
        available_bytes: u64,
        estimated_working_set_bytes: u128,
    ) -> PyResult<Py<PyDict>> {
        let adj = self
            .inner
            .observe_and_adjust(
                &current_batch,
                current_rss_bytes,
                available_bytes,
                estimated_working_set_bytes,
            )
            .map_err(planner_err_to_py)?;
        adjusted_batch_to_dict(py, &adj)
    }

    fn step_live(
        &self,
        py: Python<'_>,
        current_batch: Vec<u64>,
        estimated_working_set_bytes: u128,
    ) -> PyResult<Py<PyDict>> {
        let adj = self
            .inner
            .step_live(&current_batch, estimated_working_set_bytes)
            .map_err(planner_err_to_py)?;
        adjusted_batch_to_dict(py, &adj)
    }
}

/// Cross-process cooperative RAM/CPU host lease backed by OS advisory file locks.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct CooperativeHostLease {
    path_str: String,
    reserved_bytes: u64,
    reserved_cpus: usize,
    pid: u32,
    inner: Mutex<Option<RsCooperativeHostLease>>,
}

impl CooperativeHostLease {
    fn lock_inner(&self) -> PyResult<std::sync::MutexGuard<'_, Option<RsCooperativeHostLease>>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("CooperativeHostLease mutex poisoned"))
    }
}

#[pymethods]
impl CooperativeHostLease {
    #[new]
    #[pyo3(signature = (reserved_bytes, reserved_cpus=1, ledger_dir=None))]
    fn new(
        reserved_bytes: u64,
        reserved_cpus: usize,
        ledger_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let lease =
            RsCooperativeHostLease::acquire(reserved_bytes, reserved_cpus, ledger_dir.as_deref())
                .map_err(planner_err_to_py)?;
        Ok(Self {
            path_str: lease.path().to_string_lossy().into_owned(),
            reserved_bytes: lease.reserved_bytes(),
            reserved_cpus: lease.reserved_cpus(),
            pid: lease.pid(),
            inner: Mutex::new(Some(lease)),
        })
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path_str
    }

    #[getter]
    fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    #[getter]
    fn reserved_cpus(&self) -> usize {
        self.reserved_cpus
    }

    #[getter]
    fn pid(&self) -> u32 {
        self.pid
    }

    #[getter]
    fn is_active(&self) -> PyResult<bool> {
        let guard = self.lock_inner()?;
        Ok(guard
            .as_ref()
            .is_some_and(RsCooperativeHostLease::is_active))
    }

    fn release(&self) -> PyResult<()> {
        let mut guard = self.lock_inner()?;
        if let Some(mut lease) = guard.take() {
            lease.release();
        }
        Ok(())
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc=None, _tb=None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.release()?;
        Ok(false)
    }
}

/// Pure-Rust, zero-GIL stderr progress reporter with atomic `< PIPE_BUF` writes.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
struct ProgressReporter {
    inner: Mutex<StderrProgressReporter>,
}

impl ProgressReporter {
    fn lock_inner(&self) -> PyResult<std::sync::MutexGuard<'_, StderrProgressReporter>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("ProgressReporter mutex poisoned"))
    }
}

#[pymethods]
impl ProgressReporter {
    #[new]
    #[pyo3(signature = (
        label="read",
        codec_name="none",
        total_items=None,
        target_name=None,
        mode="auto",
        is_child_worker=false,
    ))]
    fn new(
        label: &str,
        codec_name: &str,
        total_items: Option<usize>,
        target_name: Option<&str>,
        mode: &str,
        is_child_worker: bool,
    ) -> PyResult<Self> {
        let static_label = map_label(label)?;
        let static_codec = map_codec_name(codec_name)?;
        let parsed_mode = ProgressMode::parse(mode).map_err(planner_err_to_py)?;
        let reporter = StderrProgressReporter::for_stderr(
            static_label,
            static_codec,
            total_items,
            target_name,
            parsed_mode,
            is_child_worker,
        );
        Ok(Self {
            inner: Mutex::new(reporter),
        })
    }

    #[getter]
    fn effective_mode(&self) -> PyResult<&'static str> {
        let guard = self.lock_inner()?;
        Ok(match guard.effective_mode() {
            netcdf_planner::EffectiveMode::Off => "off",
            netcdf_planner::EffectiveMode::Tty => "tty",
            netcdf_planner::EffectiveMode::Line => "line",
        })
    }

    #[getter]
    fn is_enabled(&self) -> PyResult<bool> {
        Ok(self.lock_inner()?.is_enabled())
    }

    #[getter]
    fn elapsed_s(&self) -> PyResult<f64> {
        Ok(self.lock_inner()?.elapsed_s())
    }

    #[pyo3(signature = (items_done, items_total=None, raw_bytes=0, encoded_bytes=0, elapsed_s=None, done=false))]
    fn report(
        &self,
        items_done: usize,
        items_total: Option<usize>,
        raw_bytes: u64,
        encoded_bytes: u64,
        elapsed_s: Option<f64>,
        done: bool,
    ) -> PyResult<()> {
        let mut guard = self.lock_inner()?;
        let snap = ProgressSnapshot {
            items_done,
            items_total,
            raw_bytes,
            encoded_bytes,
            elapsed_s: elapsed_s.unwrap_or_else(|| guard.elapsed_s()),
            done,
        };
        guard.report(&snap);
        Ok(())
    }

    #[pyo3(signature = (items_done, items_total=None, raw_bytes=0, encoded_bytes=0, elapsed_s=None))]
    fn finish(
        &self,
        items_done: usize,
        items_total: Option<usize>,
        raw_bytes: u64,
        encoded_bytes: u64,
        elapsed_s: Option<f64>,
    ) -> PyResult<()> {
        let mut guard = self.lock_inner()?;
        let snap = ProgressSnapshot {
            items_done,
            items_total,
            raw_bytes,
            encoded_bytes,
            elapsed_s: elapsed_s.unwrap_or_else(|| guard.elapsed_s()),
            done: true,
        };
        guard.finish(&snap);
        Ok(())
    }

    #[pyo3(signature = (items_done, items_total=None, raw_bytes=0, encoded_bytes=0, elapsed_s=None, done=false))]
    fn format_line(
        &self,
        items_done: usize,
        items_total: Option<usize>,
        raw_bytes: u64,
        encoded_bytes: u64,
        elapsed_s: Option<f64>,
        done: bool,
    ) -> PyResult<String> {
        let guard = self.lock_inner()?;
        let snap = ProgressSnapshot {
            items_done,
            items_total,
            raw_bytes,
            encoded_bytes,
            elapsed_s: elapsed_s.unwrap_or_else(|| guard.elapsed_s()),
            done,
        };
        Ok(guard.format_line(&snap))
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc=None, _tb=None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        false
    }
}

/// Unified resource governor coordinating readers, streaming writers, multi-file
/// scans, scoped Rayon threads, cooperative host leases, and telemetry.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct PlannedSession {
    inner: Arc<RsPlannedSession>,
}

impl PlannedSession {
    pub(crate) fn inner_arc(&self) -> Arc<RsPlannedSession> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl PlannedSession {
    #[new]
    #[pyo3(signature = (
        max_mem_bytes=None,
        num_threads=None,
        num_workers=None,
        auto_stream="auto",
        shared_mmap_bytes=0,
        extra_private_bytes=0,
        clamp_low_ram=false,
        prefer_physical_cores=false,
        prefetch_buffers=1,
        io_concurrency=None,
        io_prefetch_bytes=None,
        ledger_dir=None,
        policy=None,
        available_bytes_override=None,
        total_bytes_override=None,
        process_rss_bytes_override=None,
        alloc_cpus_override=None,
        physical_cpus_override=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ResourceBudget plus optional deterministic test overrides"
    )]
    fn new(
        max_mem_bytes: Option<u128>,
        num_threads: Option<usize>,
        num_workers: Option<usize>,
        auto_stream: &str,
        shared_mmap_bytes: u64,
        extra_private_bytes: u64,
        clamp_low_ram: bool,
        prefer_physical_cores: bool,
        prefetch_buffers: usize,
        io_concurrency: Option<usize>,
        io_prefetch_bytes: Option<usize>,
        ledger_dir: Option<PathBuf>,
        policy: Option<&Bound<'_, PyAny>>,
        available_bytes_override: Option<u64>,
        total_bytes_override: Option<u64>,
        process_rss_bytes_override: Option<u64>,
        alloc_cpus_override: Option<usize>,
        physical_cpus_override: Option<usize>,
    ) -> PyResult<Self> {
        let mode = AutoStreamMode::parse(auto_stream).map_err(planner_err_to_py)?;
        let parsed_policy = policy_from_py(policy)?;
        let budget = RsResourceBudget {
            max_mem_bytes,
            num_threads,
            num_workers,
            auto_stream: mode,
            shared_mmap_bytes,
            extra_private_bytes,
            clamp_low_ram,
            prefer_physical_cores,
            prefetch_buffers,
            io_concurrency,
            io_prefetch_bytes,
            ledger_dir: ledger_dir.clone(),
            policy: parsed_policy,
        };
        let has_override = available_bytes_override.is_some()
            || total_bytes_override.is_some()
            || process_rss_bytes_override.is_some()
            || alloc_cpus_override.is_some()
            || physical_cpus_override.is_some();
        let inner = if has_override {
            let mut mem = rs_probe_system_memory();
            if let Some(av) = available_bytes_override {
                mem.available_bytes = av;
                if total_bytes_override.is_none() {
                    mem.total_bytes = mem.total_bytes.max(av);
                }
            }
            if let Some(tot) = total_bytes_override {
                mem.total_bytes = tot;
            }
            if let Some(rss) = process_rss_bytes_override {
                mem.process_rss_bytes = rss;
            }
            if let Some(cpus) = alloc_cpus_override {
                let c = cpus.max(1);
                mem.allocation_cpus = c;
                mem.logical_cpus = c;
                if physical_cpus_override.is_none() {
                    mem.physical_cpus = mem.physical_cpus.min(c).max(1);
                }
            }
            if let Some(phys) = physical_cpus_override {
                mem.physical_cpus = phys.max(1);
            }
            mem.probe_source = "override".to_string();
            let ledger = match ledger_dir.as_deref() {
                Some(dir) => {
                    Some(rs_read_cooperative_ledger(Some(dir), None).map_err(planner_err_to_py)?)
                }
                None => None,
            };
            RsPlannedSession::with_overrides(budget, mem, alloc_cpus_override, ledger)
                .map_err(planner_err_to_py)?
        } else {
            RsPlannedSession::new(budget).map_err(planner_err_to_py)?
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    #[getter]
    fn budget_cpus(&self) -> usize {
        self.inner.budget_cpus()
    }

    #[getter]
    fn budget_bytes(&self) -> u128 {
        self.inner.budget_bytes()
    }

    #[getter]
    fn max_mem_bytes(&self) -> Option<u128> {
        self.inner.budget().max_mem_bytes
    }

    #[getter]
    fn num_threads(&self) -> Option<usize> {
        self.inner.budget().num_threads
    }

    #[getter]
    fn num_workers(&self) -> Option<usize> {
        self.inner.budget().num_workers
    }

    #[getter]
    fn auto_stream(&self) -> &'static str {
        self.inner.budget().auto_stream.as_str()
    }

    #[getter]
    fn io_concurrency(&self) -> Option<usize> {
        self.inner.budget().io_concurrency
    }

    #[getter]
    fn io_prefetch_bytes(&self) -> Option<usize> {
        self.inner.budget().io_prefetch_bytes
    }

    #[pyo3(signature = (
        default_read_cap=DEFAULT_READ_CAP,
        default_chunk_cap=DEFAULT_CHUNK_CAP,
        default_header_cap=DEFAULT_HEADER_CAP,
    ))]
    fn open_limits<'py>(
        &self,
        py: Python<'py>,
        default_read_cap: u64,
        default_chunk_cap: u64,
        default_header_cap: u64,
    ) -> PyResult<Py<PyDict>> {
        let lim = self
            .inner
            .open_limits(default_read_cap, default_chunk_cap, default_header_cap);
        let d = PyDict::new(py);
        d.set_item("max_read_bytes", lim.max_read_bytes)?;
        d.set_item("max_chunk_bytes", lim.max_chunk_bytes)?;
        d.set_item("max_object_header_bytes", lim.max_object_header_bytes)?;
        Ok(d.unbind())
    }

    #[pyo3(signature = (
        task_count=None,
        per_worker_base_bytes=0,
        per_task_bytes=0,
        min_worker_budget_bytes=None,
        max_workers=None,
        threads_per_worker=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ResourceBudget::plan_worker_pool keyword signature in Python"
    )]
    fn plan_worker_pool<'py>(
        &self,
        py: Python<'py>,
        task_count: Option<usize>,
        per_worker_base_bytes: u64,
        per_task_bytes: u64,
        min_worker_budget_bytes: Option<u64>,
        max_workers: Option<usize>,
        threads_per_worker: Option<usize>,
    ) -> PyResult<Py<PyDict>> {
        let plan = self
            .inner
            .plan_worker_pool(
                task_count,
                per_worker_base_bytes,
                per_task_bytes,
                min_worker_budget_bytes,
                max_workers,
                threads_per_worker,
            )
            .map_err(planner_err_to_py)?;
        worker_pool_plan_to_dict(py, &plan)
    }

    #[pyo3(signature = (
        shape,
        itemsize,
        source_chunks=None,
        target_chunks=None,
        concurrent_vars=1,
        unlimited_axis=None,
        explicit_window=None,
        auto_stream=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PlannedSession::plan_wavefront keyword surface directly"
    )]
    fn plan_streaming_rechunk<'py>(
        &self,
        py: Python<'py>,
        shape: Vec<u64>,
        itemsize: u64,
        source_chunks: Option<Vec<u64>>,
        target_chunks: Option<Vec<u64>>,
        concurrent_vars: u64,
        unlimited_axis: Option<usize>,
        explicit_window: Option<Vec<u64>>,
        auto_stream: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let mode_override = auto_stream
            .map(AutoStreamMode::parse)
            .transpose()
            .map_err(planner_err_to_py)?;
        let plan = self
            .inner
            .plan_wavefront(
                &shape,
                itemsize,
                source_chunks.as_deref(),
                target_chunks.as_deref(),
                concurrent_vars,
                unlimited_axis,
                explicit_window.as_deref(),
                mode_override,
            )
            .map_err(planner_err_to_py)?;
        wavefront_plan_to_dict(py, &plan)
    }

    #[pyo3(signature = (
        file_count,
        chunk_cache_bytes=67108864,
        chunk_cache_slots=521,
        max_open_files=None,
        rlimit_nofile=None,
        outer_workers=None,
        scan_io_cap=None,
        io_concurrency=None,
        io_prefetch_bytes=None,
        storage_medium=None,
    ))]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors MultiFileRequest keyword surface directly"
    )]
    fn plan_multifile<'py>(
        &self,
        py: Python<'py>,
        file_count: usize,
        chunk_cache_bytes: usize,
        chunk_cache_slots: usize,
        max_open_files: Option<usize>,
        rlimit_nofile: Option<usize>,
        outer_workers: Option<usize>,
        scan_io_cap: Option<usize>,
        io_concurrency: Option<usize>,
        io_prefetch_bytes: Option<usize>,
        storage_medium: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let parsed_medium = storage_medium.map(parse_storage_medium).transpose()?;
        let req = MultiFileRequest {
            file_count,
            chunk_cache_bytes,
            chunk_cache_slots,
            max_open_files,
            rlimit_nofile,
            outer_workers,
            scan_io_cap,
            io_concurrency,
            io_prefetch_bytes,
            storage_fs_kind: None,
            storage_is_rotational: None,
            storage_medium: parsed_medium,
        };
        let plan = self.inner.plan_multifile(&req).map_err(planner_err_to_py)?;
        multifile_plan_to_dict(py, &plan)
    }

    #[pyo3(signature = (virtual_shape, base_chunks, itemsize, concat_axis, max_chunk_bytes=None))]
    fn plan_mf_chunks(
        &self,
        virtual_shape: Vec<u64>,
        base_chunks: Vec<u64>,
        itemsize: u64,
        concat_axis: usize,
        max_chunk_bytes: Option<u128>,
    ) -> PyResult<Vec<u64>> {
        self.inner
            .plan_mf_chunks(
                &virtual_shape,
                &base_chunks,
                itemsize,
                concat_axis,
                max_chunk_bytes,
            )
            .map_err(planner_err_to_py)
    }

    fn bounded_write_batch_bytes(&self) -> u128 {
        self.inner.bounded_write_batch_bytes()
    }

    fn bounded_write_batch_chunks(&self, chunk_bytes: usize) -> usize {
        self.inner.bounded_write_batch_chunks(chunk_bytes)
    }

    #[pyo3(signature = (reserved_bytes, reserved_cpus=1, ledger_dir=None))]
    fn acquire_lease(
        &self,
        reserved_bytes: u64,
        reserved_cpus: usize,
        ledger_dir: Option<PathBuf>,
    ) -> PyResult<String> {
        let path = self
            .inner
            .acquire_lease(reserved_bytes, reserved_cpus, ledger_dir.as_deref())
            .map_err(planner_err_to_py)?;
        Ok(path.to_string_lossy().into_owned())
    }

    fn release_lease(&self) {
        self.inner.release_lease();
    }

    fn refresh_state(&self) {
        self.inner.refresh_state();
    }

    fn telemetry<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let tel = self.inner.telemetry();
        telemetry_to_dict(py, &tel)
    }
}

/// Dynamically probe the backing storage medium for `path` (returns `"unknown"` if unopenable).
#[pyfunction]
fn probe_storage_medium(py: Python<'_>, path: &str) -> &'static str {
    let owned = path.to_string();
    detach_serial(py, move || {
        let p = std::path::Path::new(&owned);
        #[cfg(target_os = "windows")]
        let file_res = {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
                .open(p)
        };
        #[cfg(not(target_os = "windows"))]
        let file_res = std::fs::File::open(p);
        file_res
            .map(|f| netcdf_reader::detect_storage_medium(&f, Some(p)).as_str())
            .unwrap_or("unknown")
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe_system_memory, m)?)?;
    m.add_function(wrap_pyfunction!(probe_system_topology, m)?)?;
    m.add_function(wrap_pyfunction!(probe_storage_medium, m)?)?;
    m.add_function(wrap_pyfunction!(plan_worker_pool, m)?)?;
    m.add_function(wrap_pyfunction!(set_scoped_threads, m)?)?;
    m.add_function(wrap_pyfunction!(current_scoped_threads, m)?)?;
    m.add_function(wrap_pyfunction!(active_rayon_threads, m)?)?;
    m.add_function(wrap_pyfunction!(consolidate_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(plan_streaming_rechunk, m)?)?;
    m.add_function(wrap_pyfunction!(clamp_open_limits, m)?)?;
    m.add_function(wrap_pyfunction!(adjust_batch_window, m)?)?;
    m.add_function(wrap_pyfunction!(adjust_vertical_chunk_levels, m)?)?;
    m.add_function(wrap_pyfunction!(read_cooperative_ledger, m)?)?;
    m.add_class::<LiveRssGovernor>()?;
    m.add_class::<CooperativeHostLease>()?;
    m.add_class::<ProgressReporter>()?;
    m.add_class::<PlannedSession>()?;
    Ok(())
}
