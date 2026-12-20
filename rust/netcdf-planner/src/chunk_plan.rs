//! Overflow-safe `u128` N-D chunk consolidation, multi-stage rechunking,
//! generic streaming wavefront planning, worker-pool sizing, and closed-loop
//! live RSS governance.

use std::collections::BTreeMap;

use crate::lease::CooperativeLedgerSnapshot;
use crate::policy::{
    read_max_mem_env, read_workers_env_pair, resolve_num_workers_from_env,
    scale_u128_by_multiplier, scale_u128_by_ratio, PlannerPolicy, MIB_128,
};
use crate::sys_probe::{probe_allocation_parallelism, probe_system_memory, SystemMemoryInfo};
use crate::{PlannerError, Result};

const MAX_SUBDIVISION_FACTOR: u64 = 64;

/// Streaming dispatch policy controlling whether N-D reads/writes process whole
/// arrays in memory or stream chunk/record wavefronts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutoStreamMode {
    /// Stream automatically when estimated working set exceeds the budget or Pareto knee cap.
    #[default]
    Auto,
    /// Always emit a bounded chunk/record wavefront plan even when the array fits in RAM.
    Always,
    /// Keep the full array in memory when possible (still reporting warnings if over budget).
    Never,
}

impl AutoStreamMode {
    /// Parse `"auto"`, `"always"`, or `"never"` (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "always" | "on" | "true" => Ok(Self::Always),
            "never" | "off" | "false" => Ok(Self::Never),
            _ => Err(PlannerError::InvalidArgument(format!(
                "auto_stream must be 'auto', 'always', or 'never', got {raw:?}"
            ))),
        }
    }

    /// Return the canonical lowercase representation.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Never => "never",
        }
    }
}

/// Strategy selected by [`plan_streaming_wavefront`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavefrontStrategy {
    /// Entire array fits comfortably within budget (or `AutoStreamMode::Never`).
    InMemory,
    /// Single-pass aligned N-D wavefront streaming.
    SinglePassWavefront,
    /// Two-stage out-of-core rechunking via intermediate chunk geometry.
    MultiStageRechunk,
}

impl WavefrontStrategy {
    /// Return the canonical strategy identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InMemory => "in_memory",
            Self::SinglePassWavefront => "single_pass_wavefront",
            Self::MultiStageRechunk => "multistage_rechunk",
        }
    }
}

/// Action chosen by [`adjust_batch_window`] or [`adjust_single_axis_window`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchAction {
    Hold,
    Shrink,
    Coalesce,
}

impl BatchAction {
    /// Return the canonical lowercase action name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hold => "hold",
            Self::Shrink => "shrink",
            Self::Coalesce => "coalesce",
        }
    }
}

/// One stage of a single- or multi-stage out-of-core rechunking plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RechunkStage {
    pub read_chunks: Vec<u64>,
    pub write_chunks: Vec<u64>,
    pub working_set_bytes: u128,
    pub io_ops: u128,
}

/// Complete rechunking plan minimizing total read+write chunk operations within budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiStageRechunkPlan {
    pub stages: Vec<RechunkStage>,
    pub total_io_ops: u128,
    pub peak_working_set_bytes: u128,
}

/// Live-RAM-clamped open guard ceilings for NetCDF/HDF5 readers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenBudgetLimits {
    pub max_read_bytes: u64,
    pub max_chunk_bytes: u64,
    pub max_object_header_bytes: u64,
}

/// Input specification for [`plan_streaming_wavefront`].
#[derive(Debug, Clone)]
pub struct WavefrontRequest<'a> {
    pub shape: &'a [u64],
    pub source_chunks: Option<&'a [u64]>,
    pub target_chunks: Option<&'a [u64]>,
    pub itemsize: u64,
    pub concurrent_vars: u64,
    pub unlimited_axis: Option<usize>,
    pub explicit_window: Option<&'a [u64]>,
    pub max_mem_bytes: Option<u128>,
    pub shared_mmap_bytes: u64,
    pub extra_private_bytes: u64,
    pub prefetch_buffers: usize,
    pub num_workers: Option<usize>,
    pub threads_per_worker: Option<usize>,
    pub auto_stream: AutoStreamMode,
    pub ledger: Option<&'a CooperativeLedgerSnapshot>,
    pub policy: PlannerPolicy,
    pub mem_override: Option<&'a SystemMemoryInfo>,
    pub alloc_cpus_override: Option<usize>,
}

impl<'a> WavefrontRequest<'a> {
    /// Construct a default request for an N-D variable of `shape` and element byte size `itemsize`.
    pub fn new(shape: &'a [u64], itemsize: u64) -> Self {
        Self {
            shape,
            source_chunks: None,
            target_chunks: None,
            itemsize,
            concurrent_vars: 1,
            unlimited_axis: None,
            explicit_window: None,
            max_mem_bytes: None,
            shared_mmap_bytes: 0,
            extra_private_bytes: 0,
            prefetch_buffers: 1,
            num_workers: None,
            threads_per_worker: None,
            auto_stream: AutoStreamMode::Auto,
            ledger: None,
            policy: PlannerPolicy::default(),
            mem_override: None,
            alloc_cpus_override: None,
        }
    }
}

/// Generic N-D chunk/record wavefront execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavefrontPlan {
    pub probe_source: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub process_rss_bytes: u64,
    pub budget_bytes: u128,
    pub pareto_cap_bytes: u128,
    pub element_group_bytes: u128,
    pub should_stream: bool,
    pub strategy: WavefrontStrategy,
    pub window_shape: Vec<u64>,
    pub read_chunks: Vec<u64>,
    pub write_chunks: Vec<u64>,
    pub temp_stages: Vec<RechunkStage>,
    pub estimated_working_set_bytes: u128,
    pub total_io_ops: u128,
    pub prefetch_buffers: usize,
    pub num_workers: usize,
    pub threads_per_worker: usize,
    pub extra_private_bytes: u64,
    pub shared_mmap_bytes: u64,
    pub oversubscribed: bool,
    pub warnings: Vec<String>,
}

/// Input specification for [`plan_worker_pool`].
#[derive(Debug, Clone, Default)]
pub struct WorkerPoolRequest<'a> {
    pub task_count: Option<usize>,
    pub per_worker_base_bytes: u64,
    pub extra_private_bytes: u64,
    pub shared_mmap_bytes: u64,
    pub per_task_bytes: u64,
    pub min_worker_budget_bytes: Option<u64>,
    pub max_workers: Option<usize>,
    pub threads_per_worker: Option<usize>,
    pub prefetch_buffers: usize,
    pub prefer_physical_cores: bool,
    pub clamp_low_ram: bool,
    pub explicit_max_mem_bytes: Option<u128>,
    pub ledger: Option<&'a CooperativeLedgerSnapshot>,
    pub policy: PlannerPolicy,
    pub mem_override: Option<&'a SystemMemoryInfo>,
    pub alloc_cpus_override: Option<usize>,
    pub netcdfrust_workers_env: Option<&'a str>,
    pub skyborn_workers_env: Option<&'a str>,
    pub rayon_threads_env: Option<&'a str>,
}

/// Multi-worker process and Rayon thread-pool sizing plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerPoolPlan {
    pub probe_source: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub logical_cpus: usize,
    pub allocation_cpus: usize,
    pub physical_cpus: usize,
    pub numa_nodes: usize,
    pub numa_aligned: bool,
    pub num_workers: usize,
    pub rayon_threads_per_worker: usize,
    pub per_worker_budget_bytes: u128,
    pub estimated_total_rss_bytes: u128,
    pub shared_mmap_bytes: u64,
    pub ledger_reserved_bytes: u64,
    pub ledger_reserved_cpus: usize,
    pub prefetch_buffers: usize,
    pub task_count: Option<usize>,
    pub waves: Option<usize>,
    pub oversubscribed: bool,
    pub low_ram_clamped: bool,
    pub env_recommendations: BTreeMap<String, String>,
    pub warnings: Vec<String>,
}

/// Result of closed-loop N-D batch window adjustment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedBatchWindow {
    pub next_batch: Vec<u64>,
    pub action: BatchAction,
    pub rss_delta_bytes: u64,
    pub effective_budget_bytes: u128,
}

/// Result of closed-loop single-axis window adjustment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedSingleAxisWindow {
    pub next_window: u64,
    pub action: BatchAction,
    pub rss_delta_bytes: u64,
    pub effective_budget_bytes: u128,
}

/// Configuration for [`adjust_batch_window`] and [`LiveRssGovernor`].
#[derive(Debug, Clone)]
pub struct BatchWindowContext<'a> {
    pub align_chunks: &'a [u64],
    pub domain_shape: &'a [u64],
    pub baseline_rss_bytes: u64,
    pub budget_bytes: u128,
    pub pareto_cap_bytes: Option<u128>,
    pub allow_coalesce: bool,
    pub num_workers: usize,
    pub extra_private_bytes: u64,
    pub shared_mmap_bytes: u64,
    pub policy: PlannerPolicy,
}

#[inline]
fn ceil_div_u128(a: u128, b: u128) -> u128 {
    if b == 0 || a == 0 {
        return 0;
    }
    (a - 1) / b + 1
}

#[inline]
pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

#[inline]
pub fn lcm_u128_capped(a: u128, b: u128, cap: u128) -> u128 {
    if a == 0 || b == 0 {
        return cap;
    }
    let g = gcd_u128(a, b);
    (a / g).checked_mul(b).map_or(cap, |v| v.min(cap))
}

#[inline]
fn checked_prod_u128(dims: &[u64]) -> u128 {
    dims.iter()
        .fold(1u128, |acc, &d| acc.saturating_mul(u128::from(d)))
}

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

fn count_chunks_u128(shape: &[u64], chunks: &[u64]) -> u128 {
    if shape.contains(&0) {
        return 0;
    }
    shape
        .iter()
        .zip(chunks.iter())
        .fold(1u128, |acc, (&s, &c)| {
            acc.saturating_mul(ceil_div_u128(u128::from(s), u128::from(c.max(1))))
        })
}

fn stage_io_ops_u128(
    shape: &[u64],
    src_chunks: &[u64],
    read_block: &[u64],
    write_chunks: &[u64],
) -> u128 {
    if shape.contains(&0) {
        return 0;
    }
    let read_blocks = count_chunks_u128(shape, read_block);
    let src_per_block = read_block
        .iter()
        .zip(src_chunks.iter())
        .fold(1u128, |acc, (&rb, &sc)| {
            acc.saturating_mul(ceil_div_u128(u128::from(rb), u128::from(sc.max(1))))
        });
    let write_ops = count_chunks_u128(shape, write_chunks);
    read_blocks
        .saturating_mul(src_per_block)
        .saturating_add(write_ops)
}

fn clamp_chunks(shape: &[u64], chunks: &[u64]) -> Vec<u64> {
    shape
        .iter()
        .zip(chunks.iter())
        .map(|(&s, &c)| if s == 0 { 0 } else { c.clamp(1, s) })
        .collect()
}

fn shrink_chunks_to_budget(shape: &[u64], chunks: &mut [u64], itemsize: u64, max_bytes: u128) {
    let item = u128::from(itemsize);
    let mut cur_bytes = checked_prod_u128(chunks).saturating_mul(item);
    while cur_bytes > max_bytes {
        let Some((ax, _)) = chunks
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 1)
            .max_by_key(|(_, &c)| c)
        else {
            break;
        };
        let excess = ceil_div_u128(cur_bytes, max_bytes.max(1));
        let candidate = (u128::from(chunks[ax]) / excess.max(2))
            .max(1)
            .min(u128::from(shape[ax].max(1))) as u64;
        chunks[ax] = if candidate >= chunks[ax] {
            (chunks[ax] / 2).max(1)
        } else {
            candidate
        };
        cur_bytes = checked_prod_u128(chunks).saturating_mul(item);
    }
}

fn best_consolidated_stage(
    shape: &[u64],
    src_chunks: &[u64],
    write_chunks: &[u64],
    read_base: &[u64],
    itemsize: u64,
    max_mem_bytes: u128,
    rev_order: &[usize],
) -> Result<RechunkStage> {
    let read_fwd = consolidate_chunks(shape, read_base, itemsize, max_mem_bytes, None, None)?;
    let read_rev = consolidate_chunks(
        shape,
        read_base,
        itemsize,
        max_mem_bytes,
        Some(rev_order),
        None,
    )?;
    let io_fwd = stage_io_ops_u128(shape, src_chunks, &read_fwd, write_chunks);
    let io_rev = stage_io_ops_u128(shape, src_chunks, &read_rev, write_chunks);
    let (read_chunks, io_ops) = if io_rev < io_fwd {
        (read_rev, io_rev)
    } else {
        (read_fwd, io_fwd)
    };
    let working_set_bytes = checked_prod_u128(&read_chunks).saturating_mul(u128::from(itemsize));
    Ok(RechunkStage {
        read_chunks,
        write_chunks: write_chunks.to_vec(),
        working_set_bytes,
        io_ops,
    })
}

/// Consolidate integer multiples of `base_chunks` without exceeding `max_bytes`.
pub fn consolidate_chunks(
    shape: &[u64],
    base_chunks: &[u64],
    itemsize: u64,
    max_bytes: u128,
    axis_priority: Option<&[usize]>,
    fixed_axes: Option<&[bool]>,
) -> Result<Vec<u64>> {
    let ndim = shape.len();
    if base_chunks.len() != ndim {
        return Err(PlannerError::dim_mismatch(
            format!("{ndim} dimensions"),
            format!("{} base chunks", base_chunks.len()),
        ));
    }
    if itemsize == 0 {
        return Err(PlannerError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if let Some(fixed) = fixed_axes {
        if fixed.len() != ndim {
            return Err(PlannerError::dim_mismatch(
                format!("{ndim} fixed flags"),
                format!("{} flags", fixed.len()),
            ));
        }
    }
    if ndim == 0 {
        return Ok(Vec::new());
    }
    if shape.contains(&0) {
        return Ok(clamp_chunks(shape, base_chunks));
    }

    let order: Vec<usize> = match axis_priority {
        Some(p) => {
            if p.len() != ndim {
                return Err(PlannerError::dim_mismatch(
                    format!("{ndim} priority axes"),
                    format!("{} priority axes", p.len()),
                ));
            }
            p.to_vec()
        }
        None => (0..ndim).collect(),
    };

    let clamped_base = clamp_chunks(shape, base_chunks);
    let mut current = clamped_base.clone();
    let item = u128::from(itemsize);
    if checked_prod_u128(&current).saturating_mul(item) >= max_bytes {
        return Ok(current);
    }

    for &ax in &order {
        if ax >= ndim {
            return Err(PlannerError::InvalidArgument(format!(
                "axis index {ax} out of range for {ndim}D shape"
            )));
        }
        if fixed_axes.is_some_and(|f| f[ax]) {
            continue;
        }
        let other_bytes = current
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != ax)
            .fold(item, |acc, (_, &c)| acc.saturating_mul(u128::from(c)));
        if other_bytes == 0 {
            continue;
        }
        let max_axis = (max_bytes / other_bytes).min(u128::from(shape[ax])) as u64;
        if max_axis <= current[ax] {
            continue;
        }
        current[ax] = if max_axis >= shape[ax] {
            shape[ax]
        } else {
            let mult = (max_axis / clamped_base[ax]).max(1);
            mult.saturating_mul(clamped_base[ax]).min(shape[ax])
        };
    }

    Ok(current)
}

/// Solve for a minimal-I/O single- or two-stage rechunking plan within `max_mem_bytes`.
pub fn multistage_rechunking_plan(
    shape: &[u64],
    source_chunks: &[u64],
    target_chunks: &[u64],
    itemsize: u64,
    max_mem_bytes: u128,
) -> Result<MultiStageRechunkPlan> {
    let ndim = shape.len();
    if source_chunks.len() != ndim || target_chunks.len() != ndim {
        return Err(PlannerError::dim_mismatch(
            format!("{ndim} dimensions"),
            format!(
                "source_chunks={}, target_chunks={}",
                source_chunks.len(),
                target_chunks.len()
            ),
        ));
    }
    if itemsize == 0 {
        return Err(PlannerError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if max_mem_bytes == 0 {
        return Err(PlannerError::InvalidArgument(
            "max_mem_bytes must be positive".to_string(),
        ));
    }
    if ndim == 0 || shape.contains(&0) {
        return Ok(MultiStageRechunkPlan {
            stages: vec![RechunkStage {
                read_chunks: shape.to_vec(),
                write_chunks: target_chunks.to_vec(),
                working_set_bytes: 0,
                io_ops: 0,
            }],
            total_io_ops: 0,
            peak_working_set_bytes: 0,
        });
    }

    let src_c = clamp_chunks(shape, source_chunks);
    let tgt_c = clamp_chunks(shape, target_chunks);
    let tgt_bytes = checked_prod_u128(&tgt_c).saturating_mul(u128::from(itemsize));
    let rev_order: Vec<usize> = (0..ndim).rev().collect();

    let single_plan = if tgt_bytes <= max_mem_bytes {
        let stage = best_consolidated_stage(
            shape,
            &src_c,
            &tgt_c,
            &tgt_c,
            itemsize,
            max_mem_bytes,
            &rev_order,
        )?;
        Some(MultiStageRechunkPlan {
            total_io_ops: stage.io_ops,
            peak_working_set_bytes: stage.working_set_bytes,
            stages: vec![stage],
        })
    } else {
        None
    };

    let mut mid_c = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let s = u128::from(src_c[i]);
        let t = u128::from(tgt_c[i]);
        let g = isqrt_u128(s.saturating_mul(t))
            .clamp(s.min(t), s.max(t))
            .min(u128::from(shape[i])) as u64;
        let snapped = if g < tgt_c[i] && tgt_c[i] > 1 {
            let divs = (tgt_c[i] / g.max(1)).max(1);
            (tgt_c[i] / divs).max(1)
        } else {
            g.max(1)
        };
        mid_c.push(snapped.clamp(1, shape[i]));
    }
    shrink_chunks_to_budget(shape, &mut mid_c, itemsize, max_mem_bytes);

    let stage1 = best_consolidated_stage(
        shape,
        &src_c,
        &mid_c,
        &mid_c,
        itemsize,
        max_mem_bytes,
        &rev_order,
    )?;
    let mut s2_base = tgt_c.clone();
    if tgt_bytes > max_mem_bytes {
        shrink_chunks_to_budget(shape, &mut s2_base, itemsize, max_mem_bytes);
    }
    let stage2 = best_consolidated_stage(
        shape,
        &mid_c,
        &tgt_c,
        &s2_base,
        itemsize,
        max_mem_bytes,
        &rev_order,
    )?;
    let two_stage = MultiStageRechunkPlan {
        total_io_ops: stage1.io_ops.saturating_add(stage2.io_ops),
        peak_working_set_bytes: stage1.working_set_bytes.max(stage2.working_set_bytes),
        stages: vec![stage1, stage2],
    };

    Ok(match single_plan {
        Some(one)
            if one.total_io_ops <= two_stage.total_io_ops
                || two_stage.stages[0].write_chunks == one.stages[0].write_chunks =>
        {
            one
        }
        Some(_) | None => two_stage,
    })
}

pub(crate) fn pareto_knee_cap(
    logical_cpus: usize,
    budget_bytes: u128,
    policy: &PlannerPolicy,
) -> u128 {
    let raw_cap = if let Some(explicit) = policy.knee_cap_bytes {
        u128::from(explicit.max(1))
    } else {
        (logical_cpus.max(1) as u128)
            .saturating_mul(u128::from(policy.knee_cap_per_cpu_bytes))
            .clamp(
                u128::from(policy.knee_cap_min_bytes),
                u128::from(policy.knee_cap_max_bytes),
            )
    };
    raw_cap.min(budget_bytes.max(1))
}

pub(crate) fn compute_safe_host_pool(
    available_bytes: u64,
    explicit_max_mem: Option<u128>,
    shared_mmap_bytes: u64,
    ledger_reserved_bytes: u64,
    policy: &PlannerPolicy,
    warnings: &mut Vec<String>,
) -> u128 {
    let raw_avail = u128::from(available_bytes);
    let avail_after_ledger = raw_avail.saturating_sub(u128::from(ledger_reserved_bytes));
    let pool = match explicit_max_mem {
        Some(requested) => {
            let req = requested.max(1);
            if req > avail_after_ledger {
                warnings.push(format!(
                    "Requested max_mem ({:.1} MiB) exceeds ledger-adjusted available memory ({:.1} MiB).",
                    (req as f64) / (MIB_128 as f64),
                    (avail_after_ledger as f64) / (MIB_128 as f64),
                ));
            }
            req
        }
        None => {
            let auto = scale_u128_by_ratio(avail_after_ledger, policy.auto_budget_ratio);
            let floor = avail_after_ledger.min(u128::from(policy.auto_floor_bytes));
            auto.max(floor).max(1)
        }
    };
    let shared_128 = u128::from(shared_mmap_bytes);
    if shared_mmap_bytes > 0 && shared_128 >= pool {
        warnings.push(format!(
            "shared_mmap_bytes ({:.1} MiB) meets or exceeds host pool ({:.1} MiB); clamping worker budget.",
            (shared_128 as f64) / (MIB_128 as f64),
            (pool as f64) / (MIB_128 as f64),
        ));
    }
    pool.saturating_sub(shared_128).max(1)
}

fn compute_effective_budget(
    available_bytes: u64,
    budget_bytes: u128,
    num_workers: usize,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    policy: &PlannerPolicy,
) -> (u128, u128) {
    let raw_headroom = scale_u128_by_ratio(u128::from(available_bytes), policy.node_headroom_ratio)
        .saturating_sub(u128::from(shared_mmap_bytes));
    let headroom = (raw_headroom / (num_workers.max(1) as u128))
        .saturating_sub(u128::from(extra_private_bytes));
    (headroom, budget_bytes.min(headroom.max(1)))
}

/// Derive live-RAM-clamped `max_read_bytes`, `max_chunk_bytes`, and
/// `max_object_header_bytes` ceilings for NetCDF/HDF5 open options.
pub fn clamp_open_limits(
    available_bytes: u64,
    explicit_max_mem: Option<u128>,
    default_read_cap: u64,
    default_chunk_cap: u64,
    default_header_cap: u64,
    policy: &PlannerPolicy,
) -> OpenBudgetLimits {
    let base_mem = match explicit_max_mem {
        Some(m) if m > 0 => m.min(u128::from(available_bytes.max(1))),
        _ => u128::from(available_bytes.max(1)),
    };
    let read_lim = scale_u128_by_ratio(base_mem, policy.open_read_fraction)
        .max(1)
        .min(u128::from(default_read_cap.max(1))) as u64;
    let chunk_lim = scale_u128_by_ratio(base_mem, policy.open_chunk_fraction)
        .max(1)
        .min(u128::from(default_chunk_cap.max(1)))
        .min(u128::from(read_lim)) as u64;
    let header_lim = scale_u128_by_ratio(base_mem, policy.open_header_fraction)
        .max(1)
        .min(u128::from(default_header_cap.max(1)))
        .min(u128::from(read_lim)) as u64;
    OpenBudgetLimits {
        max_read_bytes: read_lim,
        max_chunk_bytes: chunk_lim,
        max_object_header_bytes: header_lim,
    }
}

fn validate_optional_shape(name: &str, opt: Option<&[u64]>, expected_ndim: usize) -> Result<()> {
    if let Some(dims) = opt {
        if dims.len() != expected_ndim {
            return Err(PlannerError::dim_mismatch(
                format!("{expected_ndim} dimensions for {name}"),
                format!("{} dimensions", dims.len()),
            ));
        }
    }
    Ok(())
}

fn build_axis_priority(ndim: usize, unlimited_axis: Option<usize>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ndim).rev().collect();
    if let Some(unlim) = unlimited_axis {
        if let Some(pos) = order.iter().position(|&ax| ax == unlim) {
            let ax = order.remove(pos);
            order.push(ax);
        }
    }
    order
}

/// Plan a generic N-D NetCDF chunk/record wavefront execution strategy within
/// live OS/cgroup/scheduler memory and cooperative ledger limits.
pub fn plan_streaming_wavefront(req: &WavefrontRequest<'_>) -> Result<WavefrontPlan> {
    req.policy.validate()?;
    let ndim = req.shape.len();
    if req.itemsize == 0 {
        return Err(PlannerError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if req.concurrent_vars == 0 {
        return Err(PlannerError::InvalidArgument(
            "concurrent_vars must be positive".to_string(),
        ));
    }
    if req.num_workers == Some(0) || req.threads_per_worker == Some(0) {
        return Err(PlannerError::InvalidArgument(
            "num_workers and threads_per_worker must be positive".to_string(),
        ));
    }
    if let Some(unlim) = req.unlimited_axis {
        if ndim > 0 && unlim >= ndim {
            return Err(PlannerError::InvalidArgument(format!(
                "unlimited_axis {unlim} out of range for {ndim}D shape"
            )));
        }
    }
    validate_optional_shape("source_chunks", req.source_chunks, ndim)?;
    validate_optional_shape("target_chunks", req.target_chunks, ndim)?;
    validate_optional_shape("explicit_window", req.explicit_window, ndim)?;

    let owned_probe;
    let mem = match req.mem_override {
        Some(m) => m,
        None => {
            owned_probe = probe_system_memory();
            &owned_probe
        }
    };
    let alloc_cpus = req
        .alloc_cpus_override
        .unwrap_or(mem.allocation_cpus)
        .max(1);
    let ledger_bytes = req.ledger.map_or(0, |l| l.reserved_bytes);
    let ledger_cpus = req.ledger.map_or(0, |l| l.reserved_cpus);
    let avail_cpus = alloc_cpus.saturating_sub(ledger_cpus).max(1);

    let (w_env, s_env) = read_workers_env_pair();
    let eff_workers = match req.num_workers {
        Some(w) => w,
        None if w_env.is_some() || s_env.is_some() => {
            resolve_num_workers_from_env(None, w_env.as_deref(), s_env.as_deref())?
        }
        None => 1,
    };
    let threads_per_worker = req
        .threads_per_worker
        .unwrap_or_else(|| (avail_cpus / eff_workers.max(1)).max(1))
        .max(1);
    let oversubscribed = eff_workers.saturating_mul(threads_per_worker) > avail_cpus;

    let mut warnings = Vec::new();
    let eff_max_mem = req.max_mem_bytes.or_else(read_max_mem_env);
    let host_pool = compute_safe_host_pool(
        mem.available_bytes,
        eff_max_mem,
        req.shared_mmap_bytes,
        ledger_bytes,
        &req.policy,
        &mut warnings,
    );
    let budget_bytes = (host_pool / (eff_workers.max(1) as u128))
        .saturating_sub(u128::from(req.extra_private_bytes))
        .max(1);
    let pareto_cap_bytes = pareto_knee_cap(mem.logical_cpus.max(1), budget_bytes, &req.policy);
    let prefetch = req.prefetch_buffers.max(1);
    let element_group_bytes = u128::from(req.itemsize)
        .saturating_mul(u128::from(req.concurrent_vars))
        .saturating_mul(prefetch as u128)
        .max(1);

    if ndim == 0 || req.shape.contains(&0) {
        return Ok(WavefrontPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes,
            element_group_bytes,
            should_stream: false,
            strategy: WavefrontStrategy::InMemory,
            window_shape: req.shape.to_vec(),
            read_chunks: req.shape.to_vec(),
            write_chunks: req.target_chunks.unwrap_or(req.shape).to_vec(),
            temp_stages: Vec::new(),
            estimated_working_set_bytes: if req.shape.contains(&0) {
                0
            } else {
                element_group_bytes
            },
            total_io_ops: 0,
            prefetch_buffers: prefetch,
            num_workers: eff_workers,
            threads_per_worker,
            extra_private_bytes: req.extra_private_bytes,
            shared_mmap_bytes: req.shared_mmap_bytes,
            oversubscribed,
            warnings,
        });
    }

    let full_bytes = checked_prod_u128(req.shape).saturating_mul(element_group_bytes);
    let src_c = req
        .source_chunks
        .map_or_else(|| vec![1u64; ndim], |c| clamp_chunks(req.shape, c));
    let tgt_c = req
        .target_chunks
        .map_or_else(|| src_c.clone(), |c| clamp_chunks(req.shape, c));

    if let Some(exp) = req.explicit_window {
        let win = clamp_chunks(req.shape, exp);
        let ws = checked_prod_u128(&win).saturating_mul(element_group_bytes);
        if ws > budget_bytes {
            warnings.push(format!(
                "Explicit window working set ({:.1} MiB) exceeds budget ({:.1} MiB).",
                (ws as f64) / (MIB_128 as f64),
                (budget_bytes as f64) / (MIB_128 as f64),
            ));
        }
        let io_ops = stage_io_ops_u128(req.shape, &src_c, &win, &tgt_c);
        return Ok(WavefrontPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes,
            element_group_bytes,
            should_stream: win != req.shape,
            strategy: if win == req.shape {
                WavefrontStrategy::InMemory
            } else {
                WavefrontStrategy::SinglePassWavefront
            },
            window_shape: win.clone(),
            read_chunks: win,
            write_chunks: tgt_c,
            temp_stages: Vec::new(),
            estimated_working_set_bytes: ws,
            total_io_ops: io_ops,
            prefetch_buffers: prefetch,
            num_workers: eff_workers,
            threads_per_worker,
            extra_private_bytes: req.extra_private_bytes,
            shared_mmap_bytes: req.shared_mmap_bytes,
            oversubscribed,
            warnings,
        });
    }

    if req.auto_stream == AutoStreamMode::Never
        || (req.auto_stream == AutoStreamMode::Auto && full_bytes <= pareto_cap_bytes)
    {
        if req.auto_stream == AutoStreamMode::Never && full_bytes > budget_bytes {
            warnings.push(format!(
                "auto_stream='never' keeps full array ({:.1} MiB) exceeding budget ({:.1} MiB).",
                (full_bytes as f64) / (MIB_128 as f64),
                (budget_bytes as f64) / (MIB_128 as f64),
            ));
        }
        let io_ops = stage_io_ops_u128(req.shape, &src_c, req.shape, &tgt_c);
        return Ok(WavefrontPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes,
            element_group_bytes,
            should_stream: false,
            strategy: WavefrontStrategy::InMemory,
            window_shape: req.shape.to_vec(),
            read_chunks: req.shape.to_vec(),
            write_chunks: tgt_c,
            temp_stages: Vec::new(),
            estimated_working_set_bytes: full_bytes,
            total_io_ops: io_ops,
            prefetch_buffers: prefetch,
            num_workers: eff_workers,
            threads_per_worker,
            extra_private_bytes: req.extra_private_bytes,
            shared_mmap_bytes: req.shared_mmap_bytes,
            oversubscribed,
            warnings,
        });
    }

    // Build chunk-aligned quanta for streaming wavefronts.
    let align_quanta: Vec<u64> = (0..ndim)
        .map(|ax| {
            let sz = req.shape[ax];
            match (req.source_chunks, req.target_chunks) {
                (Some(_), Some(_)) => {
                    lcm_u128_capped(u128::from(src_c[ax]), u128::from(tgt_c[ax]), u128::from(sz))
                        as u64
                }
                (Some(_), None) => src_c[ax],
                (None, Some(_)) => tgt_c[ax],
                (None, None) => 1,
            }
        })
        .collect();

    let align_bytes = checked_prod_u128(&align_quanta).saturating_mul(element_group_bytes);
    let max_elems_budget = (budget_bytes / element_group_bytes).max(1);
    let priority = build_axis_priority(ndim, req.unlimited_axis);

    if align_bytes > budget_bytes && req.source_chunks.is_some() && req.target_chunks.is_some() {
        let group_item = u64::try_from(element_group_bytes).unwrap_or(u64::MAX);
        let plan = multistage_rechunking_plan(req.shape, &src_c, &tgt_c, group_item, budget_bytes)?;
        let first_win = plan
            .stages
            .first()
            .map_or_else(|| tgt_c.clone(), |st| st.read_chunks.clone());
        return Ok(WavefrontPlan {
            probe_source: mem.probe_source.clone(),
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            process_rss_bytes: mem.process_rss_bytes,
            budget_bytes,
            pareto_cap_bytes,
            element_group_bytes,
            should_stream: true,
            strategy: WavefrontStrategy::MultiStageRechunk,
            window_shape: first_win.clone(),
            read_chunks: first_win,
            write_chunks: tgt_c,
            estimated_working_set_bytes: plan.peak_working_set_bytes,
            total_io_ops: plan.total_io_ops,
            temp_stages: plan.stages,
            prefetch_buffers: prefetch,
            num_workers: eff_workers,
            threads_per_worker,
            extra_private_bytes: req.extra_private_bytes,
            shared_mmap_bytes: req.shared_mmap_bytes,
            oversubscribed,
            warnings,
        });
    }

    let base_for_grow = if align_bytes <= budget_bytes {
        align_quanta
    } else {
        let mut shrunk = align_quanta;
        shrink_chunks_to_budget(req.shape, &mut shrunk, 1, max_elems_budget);
        shrunk
    };
    let target_elem_cap = if checked_prod_u128(&base_for_grow).saturating_mul(element_group_bytes)
        <= pareto_cap_bytes
    {
        (pareto_cap_bytes / element_group_bytes).max(1)
    } else {
        max_elems_budget
    };
    let window = consolidate_chunks(
        req.shape,
        &base_for_grow,
        1,
        target_elem_cap.min(max_elems_budget),
        Some(&priority),
        None,
    )?;
    let ws = checked_prod_u128(&window).saturating_mul(element_group_bytes);
    let io_ops = stage_io_ops_u128(req.shape, &src_c, &window, &tgt_c);

    Ok(WavefrontPlan {
        probe_source: mem.probe_source.clone(),
        total_bytes: mem.total_bytes,
        available_bytes: mem.available_bytes,
        process_rss_bytes: mem.process_rss_bytes,
        budget_bytes,
        pareto_cap_bytes,
        element_group_bytes,
        should_stream: true,
        strategy: WavefrontStrategy::SinglePassWavefront,
        window_shape: window.clone(),
        read_chunks: window,
        write_chunks: tgt_c,
        temp_stages: Vec::new(),
        estimated_working_set_bytes: ws,
        total_io_ops: io_ops,
        prefetch_buffers: prefetch,
        num_workers: eff_workers,
        threads_per_worker,
        extra_private_bytes: req.extra_private_bytes,
        shared_mmap_bytes: req.shared_mmap_bytes,
        oversubscribed,
        warnings,
    })
}

/// Plan a safe multi-worker process and Rayon thread-pool configuration using
/// OS/cgroup/scheduler limits, CPU/NUMA topology, and cooperative ledger state.
pub fn plan_worker_pool(req: &WorkerPoolRequest<'_>) -> Result<WorkerPoolPlan> {
    req.policy.validate()?;
    if req.task_count == Some(0)
        || req.max_workers == Some(0)
        || req.threads_per_worker == Some(0)
        || req.min_worker_budget_bytes == Some(0)
    {
        return Err(PlannerError::InvalidArgument(
            "task_count, max_workers, threads_per_worker, and min_worker_budget_bytes must be positive"
                .to_string(),
        ));
    }

    let owned_probe;
    let mem = match req.mem_override {
        Some(m) => m,
        None => {
            owned_probe = probe_system_memory();
            &owned_probe
        }
    };
    let (env_primary, env_fallback) = read_workers_env_pair();
    let eff_primary = req.netcdfrust_workers_env.or(env_primary.as_deref());
    let eff_fallback = req.skyborn_workers_env.or(env_fallback.as_deref());
    let env_workers = if eff_primary.is_some_and(|s| !s.trim().is_empty())
        || eff_fallback.is_some_and(|s| !s.trim().is_empty())
    {
        Some(resolve_num_workers_from_env(
            None,
            eff_primary,
            eff_fallback,
        )?)
    } else {
        None
    };

    let ledger_reserved_bytes = req.ledger.map_or(0, |l| l.reserved_bytes);
    let ledger_reserved_cpus = req.ledger.map_or(0, |l| l.reserved_cpus);
    let alloc_cpus = req
        .alloc_cpus_override
        .unwrap_or_else(|| {
            if req.mem_override.is_none() {
                probe_allocation_parallelism()
            } else {
                mem.allocation_cpus
            }
        })
        .max(1);
    let free_cpus = alloc_cpus.saturating_sub(ledger_reserved_cpus).max(1);
    let physical_cpus = mem.physical_cpus.clamp(1, alloc_cpus);
    let numa_nodes = mem.numa_nodes.max(1);
    let eff_cpus = if req.prefer_physical_cores {
        physical_cpus.min(free_cpus).max(1)
    } else {
        free_cpus
    };

    let mut warnings = Vec::new();
    let eff_max_mem = req.explicit_max_mem_bytes.or_else(read_max_mem_env);
    let eff_safe_pool = compute_safe_host_pool(
        mem.available_bytes,
        eff_max_mem,
        req.shared_mmap_bytes,
        ledger_reserved_bytes,
        &req.policy,
        &mut warnings,
    );

    let eff_base = u128::from(if req.per_worker_base_bytes > 0 {
        req.per_worker_base_bytes
    } else {
        mem.process_rss_bytes
    });
    let extra_128 = u128::from(req.extra_private_bytes);
    let min_budget_128 = req
        .min_worker_budget_bytes
        .map(|v| u128::from(v.max(1)))
        .unwrap_or_else(|| {
            let derived = u128::from(req.per_task_bytes);
            if derived > 0 {
                derived
            } else {
                u128::from(req.policy.worker_min_budget_bytes)
                    .max(1)
                    .min(eff_safe_pool)
            }
        });
    let footprint = eff_base
        .saturating_add(extra_128)
        .saturating_add(min_budget_128)
        .max(1);
    let mem_max_workers = if req.per_worker_base_bytes > 0 || eff_max_mem.is_some() {
        usize::try_from((eff_safe_pool / footprint).max(1)).unwrap_or(usize::MAX)
    } else {
        usize::try_from((eff_safe_pool.saturating_add(eff_base) / footprint).max(1))
            .unwrap_or(usize::MAX)
    };

    let is_low_ram = req.clamp_low_ram && mem.total_bytes <= req.policy.low_ram_ceiling_bytes;
    let is_ultra_low_ram =
        req.clamp_low_ram && mem.available_bytes <= req.policy.ultra_low_ram_ceiling_bytes;
    let mut low_ram_clamped = false;

    let cpu_cap = match req.threads_per_worker {
        Some(t) => (eff_cpus / t.max(1)).max(1),
        None => eff_cpus,
    };
    let mut cap = cpu_cap.min(mem_max_workers).max(1);
    if let Some(mw) = req.max_workers {
        cap = cap.min(mw);
    } else if let Some(ew) = env_workers {
        cap = cap.min(ew);
    }
    if let Some(tc) = req.task_count {
        cap = cap.min(tc.max(1));
    }
    cap = cap.max(1);

    let num_workers = if is_low_ram {
        low_ram_clamped = true;
        if req.max_workers.is_some_and(|mw| mw > 1) || env_workers.is_some_and(|ew| ew > 1) {
            warnings.push(
                "Low-RAM safety guard clamped num_workers to 1 to avoid host swap.".to_string(),
            );
        }
        1
    } else {
        cap
    };

    let env_rayon = req
        .rayon_threads_env
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    let rayon_threads_per_worker = req
        .threads_per_worker
        .or(env_rayon)
        .unwrap_or_else(|| (eff_cpus / num_workers.max(1)).max(1))
        .max(1);
    let oversubscribed = num_workers.saturating_mul(rayon_threads_per_worker) > free_cpus;
    if oversubscribed {
        warnings.push(format!(
            "Requested {num_workers}x{rayon_threads_per_worker} threads exceeds available CPU budget ({free_cpus})."
        ));
    }

    let numa_aligned =
        numa_nodes <= 1 || num_workers % numa_nodes == 0 || numa_nodes % num_workers == 0;
    let prefetch_buffers = if is_ultra_low_ram {
        low_ram_clamped = true;
        1
    } else {
        req.prefetch_buffers.max(1)
    };
    let per_worker_budget_bytes = (eff_safe_pool / (num_workers as u128))
        .saturating_sub(extra_128)
        .max(1);
    let estimated_total_rss_bytes = (num_workers as u128)
        .saturating_mul(
            eff_base
                .saturating_add(extra_128)
                .saturating_add(per_worker_budget_bytes),
        )
        .saturating_add(u128::from(req.shared_mmap_bytes));
    let waves = req.task_count.map(|tc| tc.div_ceil(num_workers.max(1)));

    let mut env_recommendations = BTreeMap::new();
    env_recommendations.insert(
        "NETCDFRUST_NUM_THREADS".to_string(),
        rayon_threads_per_worker.to_string(),
    );
    env_recommendations.insert(
        "RAYON_NUM_THREADS".to_string(),
        rayon_threads_per_worker.to_string(),
    );
    env_recommendations.insert("OMP_NUM_THREADS".to_string(), "1".to_string());
    env_recommendations.insert("OPENBLAS_NUM_THREADS".to_string(), "1".to_string());

    Ok(WorkerPoolPlan {
        probe_source: mem.probe_source.clone(),
        total_bytes: mem.total_bytes,
        available_bytes: mem.available_bytes,
        logical_cpus: mem.logical_cpus,
        allocation_cpus: alloc_cpus,
        physical_cpus,
        numa_nodes,
        numa_aligned,
        num_workers,
        rayon_threads_per_worker,
        per_worker_budget_bytes,
        estimated_total_rss_bytes,
        shared_mmap_bytes: req.shared_mmap_bytes,
        ledger_reserved_bytes,
        ledger_reserved_cpus,
        prefetch_buffers,
        task_count: req.task_count,
        waves,
        oversubscribed,
        low_ram_clamped,
        env_recommendations,
        warnings,
    })
}

/// Closed-loop runtime RSS governor adjusting an N-D batch window while
/// preserving alignment multiples of `ctx.align_chunks` unless hard budget
/// or node headroom is breached.
pub fn adjust_batch_window(
    current_batch: &[u64],
    current_rss_bytes: u64,
    available_bytes: u64,
    estimated_working_set_bytes: u128,
    ctx: &BatchWindowContext<'_>,
) -> Result<AdjustedBatchWindow> {
    ctx.policy.validate()?;
    let n = current_batch.len();
    if ctx.align_chunks.len() != n || ctx.domain_shape.len() != n {
        return Err(PlannerError::dim_mismatch(
            format!("{n} batch dims"),
            format!(
                "align={}, shape={}",
                ctx.align_chunks.len(),
                ctx.domain_shape.len()
            ),
        ));
    }
    let rss_delta = current_rss_bytes.saturating_sub(ctx.baseline_rss_bytes);
    if n == 0 {
        return Ok(AdjustedBatchWindow {
            next_batch: Vec::new(),
            action: BatchAction::Hold,
            rss_delta_bytes: rss_delta,
            effective_budget_bytes: ctx.budget_bytes,
        });
    }

    let rss_delta_128 = u128::from(rss_delta);
    let (headroom, effective_budget) = compute_effective_budget(
        available_bytes,
        ctx.budget_bytes,
        ctx.num_workers,
        ctx.extra_private_bytes,
        ctx.shared_mmap_bytes,
        &ctx.policy,
    );
    let cur_elems = checked_prod_u128(current_batch).max(1);
    let per_elem_ws = (estimated_working_set_bytes / cur_elems).max(1);
    let pareto_cap = ctx.pareto_cap_bytes.unwrap_or(ctx.budget_bytes).max(1);
    let coalesce_ceiling = effective_budget.min(pareto_cap);

    let high_watermark = scale_u128_by_ratio(ctx.budget_bytes, ctx.policy.high_watermark_ratio);
    let spike = rss_delta_128
        > scale_u128_by_multiplier(estimated_working_set_bytes, ctx.policy.spike_multiplier)
        && rss_delta_128 > scale_u128_by_ratio(ctx.budget_bytes, ctx.policy.spike_budget_ratio);
    let node_pressure = headroom < estimated_working_set_bytes
        && available_bytes > 0
        && estimated_working_set_bytes > 0;

    let mut next_batch = current_batch.to_vec();
    if rss_delta_128 > high_watermark || spike || node_pressure {
        let mut shrunk = false;
        for ax in 0..n {
            let align = ctx.align_chunks[ax].clamp(1, ctx.domain_shape[ax].max(1));
            let cur = next_batch[ax];
            if cur > align {
                let candidate = ((cur / align).max(1) / 2).max(1).saturating_mul(align);
                if candidate < cur {
                    next_batch[ax] = candidate;
                    shrunk = true;
                    break;
                }
            }
        }
        if !shrunk && (rss_delta_128 > ctx.budget_bytes || node_pressure) {
            for ax in 0..n {
                if next_batch[ax] > 1 {
                    let align = ctx.align_chunks[ax].max(1);
                    let half = (next_batch[ax] / 2).max(1);
                    let candidate = (2..=MAX_SUBDIVISION_FACTOR)
                        .filter_map(|d| (align % d == 0).then_some(align / d))
                        .find(|&q| q <= half)
                        .unwrap_or(half);
                    next_batch[ax] = candidate;
                    shrunk = true;
                    break;
                }
            }
        }
        return Ok(AdjustedBatchWindow {
            next_batch,
            action: if shrunk {
                BatchAction::Shrink
            } else {
                BatchAction::Hold
            },
            rss_delta_bytes: rss_delta,
            effective_budget_bytes: effective_budget,
        });
    }

    if ctx.allow_coalesce
        && rss_delta_128 <= scale_u128_by_ratio(effective_budget, ctx.policy.coalesce_ratio)
        && estimated_working_set_bytes < coalesce_ceiling
    {
        for ax in 0..n {
            let align = ctx.align_chunks[ax].clamp(1, ctx.domain_shape[ax].max(1));
            let cur = next_batch[ax];
            if cur < ctx.domain_shape[ax] {
                let candidate = (cur / align)
                    .max(1)
                    .saturating_add(1)
                    .saturating_mul(align)
                    .min(ctx.domain_shape[ax]);
                if candidate > cur {
                    let mut cand = next_batch.clone();
                    cand[ax] = candidate;
                    let cand_ws = checked_prod_u128(&cand).saturating_mul(per_elem_ws);
                    let added_ws = cand_ws.saturating_sub(estimated_working_set_bytes);
                    if cand_ws <= coalesce_ceiling
                        && rss_delta_128.saturating_add(added_ws) <= effective_budget
                    {
                        return Ok(AdjustedBatchWindow {
                            next_batch: cand,
                            action: BatchAction::Coalesce,
                            rss_delta_bytes: rss_delta,
                            effective_budget_bytes: effective_budget,
                        });
                    }
                }
            }
        }
    }

    Ok(AdjustedBatchWindow {
        next_batch,
        action: BatchAction::Hold,
        rss_delta_bytes: rss_delta,
        effective_budget_bytes: effective_budget,
    })
}

/// Generic closed-loop single-axis window governor (e.g. record, slab, or level axis).
pub fn adjust_single_axis_window(
    current_window: u64,
    total_extent: u64,
    storage_chunk: Option<u64>,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    per_slice_bytes: u64,
    prefetch_buffers: usize,
    allow_grow: bool,
    policy: &PlannerPolicy,
) -> Result<AdjustedSingleAxisWindow> {
    if total_extent == 0 {
        return Err(PlannerError::InvalidArgument(
            "total_extent must be positive".to_string(),
        ));
    }
    let slice_group = u128::from(per_slice_bytes.max(1))
        .saturating_mul(prefetch_buffers.max(1) as u128)
        .max(1);
    let cur = current_window.clamp(1, total_extent);
    let align = storage_chunk.unwrap_or(1).clamp(1, total_extent);
    let est_ws = u128::from(cur).saturating_mul(slice_group);
    let mut grow_policy = *policy;
    grow_policy.coalesce_ratio = policy.grow_ratio;
    let ctx = BatchWindowContext {
        align_chunks: &[align],
        domain_shape: &[total_extent],
        baseline_rss_bytes,
        budget_bytes,
        pareto_cap_bytes: None,
        allow_coalesce: allow_grow,
        num_workers: 1,
        extra_private_bytes: 0,
        shared_mmap_bytes: 0,
        policy: grow_policy,
    };
    let res = adjust_batch_window(&[cur], current_rss_bytes, available_bytes, est_ws, &ctx)?;
    Ok(AdjustedSingleAxisWindow {
        next_window: res.next_batch.first().copied().unwrap_or(cur),
        action: res.action,
        rss_delta_bytes: res.rss_delta_bytes,
        effective_budget_bytes: res.effective_budget_bytes,
    })
}

/// Stateful closed-loop governor tracking baseline RSS and adjusting N-D
/// wavefront windows dynamically during streaming reads or writes.
#[derive(Debug, Clone)]
pub struct LiveRssGovernor {
    baseline_rss_bytes: u64,
    budget_bytes: u128,
    pareto_cap_bytes: Option<u128>,
    align_chunks: Vec<u64>,
    domain_shape: Vec<u64>,
    allow_coalesce: bool,
    num_workers: usize,
    extra_private_bytes: u64,
    shared_mmap_bytes: u64,
    policy: PlannerPolicy,
}

impl LiveRssGovernor {
    /// Construct a governor initialized from a [`WavefrontPlan`] and domain geometry.
    pub fn from_plan(
        plan: &WavefrontPlan,
        align_chunks: Vec<u64>,
        domain_shape: Vec<u64>,
        allow_coalesce: bool,
        policy: PlannerPolicy,
    ) -> Result<Self> {
        policy.validate()?;
        if align_chunks.len() != domain_shape.len() {
            return Err(PlannerError::dim_mismatch(
                format!("{} domain dims", domain_shape.len()),
                format!("{} align dims", align_chunks.len()),
            ));
        }
        Ok(Self {
            baseline_rss_bytes: plan.process_rss_bytes,
            budget_bytes: plan.budget_bytes,
            pareto_cap_bytes: Some(plan.pareto_cap_bytes),
            align_chunks,
            domain_shape,
            allow_coalesce,
            num_workers: plan.num_workers.max(1),
            extra_private_bytes: plan.extra_private_bytes,
            shared_mmap_bytes: plan.shared_mmap_bytes,
            policy,
        })
    }

    /// Evaluate a deterministic RSS/availability observation against the active policy.
    pub fn observe_and_adjust(
        &self,
        current_batch: &[u64],
        current_rss_bytes: u64,
        available_bytes: u64,
        estimated_working_set_bytes: u128,
    ) -> Result<AdjustedBatchWindow> {
        let ctx = BatchWindowContext {
            align_chunks: &self.align_chunks,
            domain_shape: &self.domain_shape,
            baseline_rss_bytes: self.baseline_rss_bytes,
            budget_bytes: self.budget_bytes,
            pareto_cap_bytes: self.pareto_cap_bytes,
            allow_coalesce: self.allow_coalesce,
            num_workers: self.num_workers,
            extra_private_bytes: self.extra_private_bytes,
            shared_mmap_bytes: self.shared_mmap_bytes,
            policy: self.policy,
        };
        adjust_batch_window(
            current_batch,
            current_rss_bytes,
            available_bytes,
            estimated_working_set_bytes,
            &ctx,
        )
    }

    /// Probe live OS/cgroup memory and compute the next adjusted window.
    pub fn step_live(
        &self,
        current_batch: &[u64],
        estimated_working_set_bytes: u128,
    ) -> Result<AdjustedBatchWindow> {
        let mem = probe_system_memory();
        self.observe_and_adjust(
            current_batch,
            mem.process_rss_bytes,
            mem.available_bytes,
            estimated_working_set_bytes,
        )
    }
}
