//! Configurable planner thresholds, size-string parsing, and environment resolution.

use crate::{PlannerError, Result};
pub use io_guard::OfflineStoragePolicy;

pub(crate) const KIB: u64 = 1024;
pub(crate) const MIB: u64 = 1024 * 1024;
pub(crate) const GIB: u64 = 1024 * 1024 * 1024;
pub(crate) const MIB_128: u128 = 1024 * 1024;

const DEFAULT_NODE_HEADROOM_RATIO: f64 = 0.70;
const DEFAULT_AUTO_BUDGET_RATIO: f64 = 0.50;
const DEFAULT_HIGH_WATERMARK_RATIO: f64 = 0.80;
const DEFAULT_SPIKE_MULTIPLIER: f64 = 2.0;
const DEFAULT_SPIKE_BUDGET_RATIO: f64 = 0.45;
const DEFAULT_COALESCE_RATIO: f64 = 0.25;
const DEFAULT_GROW_RATIO: f64 = 0.35;
const DEFAULT_LOW_RAM_CEILING_BYTES: u64 = 32 * GIB;
const DEFAULT_ULTRA_LOW_RAM_CEILING_BYTES: u64 = 4 * GIB;
const DEFAULT_WORKER_MIN_BUDGET_BYTES: u64 = 64 * MIB;
const DEFAULT_KNEE_CAP_PER_CPU_BYTES: u64 = 8 * MIB;
const DEFAULT_KNEE_CAP_MIN_BYTES: u64 = 64 * MIB;
const DEFAULT_KNEE_CAP_MAX_BYTES: u64 = 256 * MIB;
const DEFAULT_AUTO_FLOOR_BYTES: u64 = 16 * MIB;
const DEFAULT_OPEN_READ_FRACTION: f64 = 0.50;
const DEFAULT_OPEN_CHUNK_FRACTION: f64 = 0.25;
const DEFAULT_OPEN_HEADER_FRACTION: f64 = 0.125;
const DEFAULT_SCAN_IO_WORKERS: usize = 8;
const DEFAULT_MAX_OPEN_FILES: usize = 256;
const DEFAULT_NOFILE_HEADROOM_DIVISOR: usize = 2;
const DEFAULT_MF_TARGET_CHUNK_BYTES: u64 = 16 * MIB;
const DEFAULT_WRITE_BATCH_BYTES: u64 = 32 * MIB;
const DEFAULT_ROTATIONAL_IO_CONCURRENCY: usize = 1;
const DEFAULT_TAPE_IO_CONCURRENCY: usize = 1;
const DEFAULT_IO_PREFETCH_BYTES: usize = 64 * 1024 * 1024;

/// Tunable policy thresholds and byte ceilings for chunk planning, worker-pool
/// sizing, and closed-loop RSS governance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlannerPolicy {
    pub node_headroom_ratio: f64,
    pub auto_budget_ratio: f64,
    pub high_watermark_ratio: f64,
    pub spike_multiplier: f64,
    pub spike_budget_ratio: f64,
    pub coalesce_ratio: f64,
    pub grow_ratio: f64,
    pub low_ram_ceiling_bytes: u64,
    pub ultra_low_ram_ceiling_bytes: u64,
    pub worker_min_budget_bytes: u64,
    pub auto_floor_bytes: u64,
    pub knee_cap_bytes: Option<u64>,
    pub knee_cap_per_cpu_bytes: u64,
    pub knee_cap_min_bytes: u64,
    pub knee_cap_max_bytes: u64,
    pub open_read_fraction: f64,
    pub open_chunk_fraction: f64,
    pub open_header_fraction: f64,
    pub default_scan_io_workers: usize,
    pub default_max_open_files: usize,
    pub nofile_headroom_divisor: usize,
    pub mf_target_chunk_bytes: u64,
    pub default_write_batch_bytes: u64,
    pub default_io_concurrency: Option<usize>,
    pub rotational_io_concurrency: usize,
    pub tape_io_concurrency: usize,
    pub network_io_concurrency: Option<usize>,
    pub default_io_prefetch_bytes: usize,
    pub auto_detect_storage_io: bool,
    pub offline_storage_policy: OfflineStoragePolicy,
}

impl Default for PlannerPolicy {
    fn default() -> Self {
        Self {
            node_headroom_ratio: DEFAULT_NODE_HEADROOM_RATIO,
            auto_budget_ratio: DEFAULT_AUTO_BUDGET_RATIO,
            high_watermark_ratio: DEFAULT_HIGH_WATERMARK_RATIO,
            spike_multiplier: DEFAULT_SPIKE_MULTIPLIER,
            spike_budget_ratio: DEFAULT_SPIKE_BUDGET_RATIO,
            coalesce_ratio: DEFAULT_COALESCE_RATIO,
            grow_ratio: DEFAULT_GROW_RATIO,
            low_ram_ceiling_bytes: DEFAULT_LOW_RAM_CEILING_BYTES,
            ultra_low_ram_ceiling_bytes: DEFAULT_ULTRA_LOW_RAM_CEILING_BYTES,
            worker_min_budget_bytes: DEFAULT_WORKER_MIN_BUDGET_BYTES,
            auto_floor_bytes: DEFAULT_AUTO_FLOOR_BYTES,
            knee_cap_bytes: None,
            knee_cap_per_cpu_bytes: DEFAULT_KNEE_CAP_PER_CPU_BYTES,
            knee_cap_min_bytes: DEFAULT_KNEE_CAP_MIN_BYTES,
            knee_cap_max_bytes: DEFAULT_KNEE_CAP_MAX_BYTES,
            open_read_fraction: DEFAULT_OPEN_READ_FRACTION,
            open_chunk_fraction: DEFAULT_OPEN_CHUNK_FRACTION,
            open_header_fraction: DEFAULT_OPEN_HEADER_FRACTION,
            default_scan_io_workers: DEFAULT_SCAN_IO_WORKERS,
            default_max_open_files: DEFAULT_MAX_OPEN_FILES,
            nofile_headroom_divisor: DEFAULT_NOFILE_HEADROOM_DIVISOR,
            mf_target_chunk_bytes: DEFAULT_MF_TARGET_CHUNK_BYTES,
            default_write_batch_bytes: DEFAULT_WRITE_BATCH_BYTES,
            default_io_concurrency: None,
            rotational_io_concurrency: DEFAULT_ROTATIONAL_IO_CONCURRENCY,
            tape_io_concurrency: DEFAULT_TAPE_IO_CONCURRENCY,
            network_io_concurrency: None,
            default_io_prefetch_bytes: DEFAULT_IO_PREFETCH_BYTES,
            auto_detect_storage_io: true,
            offline_storage_policy: OfflineStoragePolicy::Sequential,
        }
    }
}

impl PlannerPolicy {
    /// Validate that all ratios, multipliers, and byte ceilings are safe and finite.
    pub fn validate(&self) -> Result<()> {
        for (name, r) in [
            ("node_headroom_ratio", self.node_headroom_ratio),
            ("auto_budget_ratio", self.auto_budget_ratio),
            ("high_watermark_ratio", self.high_watermark_ratio),
            ("spike_budget_ratio", self.spike_budget_ratio),
            ("coalesce_ratio", self.coalesce_ratio),
            ("grow_ratio", self.grow_ratio),
            ("open_read_fraction", self.open_read_fraction),
            ("open_chunk_fraction", self.open_chunk_fraction),
            ("open_header_fraction", self.open_header_fraction),
        ] {
            if !r.is_finite() || r <= 0.0 || r > 1.0 {
                return Err(PlannerError::InvalidArgument(format!(
                    "PlannerPolicy.{name} must lie in (0.0, 1.0], got {r}"
                )));
            }
        }
        if !self.spike_multiplier.is_finite() || self.spike_multiplier <= 0.0 {
            return Err(PlannerError::InvalidArgument(format!(
                "PlannerPolicy.spike_multiplier must be finite and > 0.0, got {}",
                self.spike_multiplier
            )));
        }
        for (name, val) in [
            ("worker_min_budget_bytes", self.worker_min_budget_bytes),
            ("knee_cap_per_cpu_bytes", self.knee_cap_per_cpu_bytes),
            ("knee_cap_min_bytes", self.knee_cap_min_bytes),
            ("mf_target_chunk_bytes", self.mf_target_chunk_bytes),
            ("default_write_batch_bytes", self.default_write_batch_bytes),
        ] {
            if val == 0 {
                return Err(PlannerError::InvalidArgument(format!(
                    "PlannerPolicy.{name} must be >= 1"
                )));
            }
        }
        for (name, val) in [
            ("default_scan_io_workers", self.default_scan_io_workers),
            ("default_max_open_files", self.default_max_open_files),
            ("nofile_headroom_divisor", self.nofile_headroom_divisor),
            ("rotational_io_concurrency", self.rotational_io_concurrency),
            ("tape_io_concurrency", self.tape_io_concurrency),
            ("default_io_prefetch_bytes", self.default_io_prefetch_bytes),
        ] {
            if val == 0 {
                return Err(PlannerError::InvalidArgument(format!(
                    "PlannerPolicy.{name} must be >= 1"
                )));
            }
        }
        if self.knee_cap_bytes == Some(0) {
            return Err(PlannerError::InvalidArgument(
                "PlannerPolicy.knee_cap_bytes must be >= 1 when set".to_string(),
            ));
        }
        for (name, opt) in [
            ("default_io_concurrency", self.default_io_concurrency),
            ("network_io_concurrency", self.network_io_concurrency),
        ] {
            if opt == Some(0) {
                return Err(PlannerError::InvalidArgument(format!(
                    "PlannerPolicy.{name} must be >= 1 when set"
                )));
            }
        }
        if self.knee_cap_max_bytes < self.knee_cap_min_bytes {
            return Err(PlannerError::InvalidArgument(format!(
                "PlannerPolicy.knee_cap_max_bytes ({}) must be >= knee_cap_min_bytes ({})",
                self.knee_cap_max_bytes, self.knee_cap_min_bytes
            )));
        }
        Ok(())
    }
}

/// Overflow-safe `u128` ratio scaling using exact basis-point integer arithmetic
/// for `1/10000` steps with a bounded floating-point fallback otherwise.
#[inline]
pub(crate) fn scale_u128_by_ratio(val: u128, ratio: f64) -> u128 {
    if val == 0 || !ratio.is_finite() || ratio <= 0.0 {
        return 0;
    }
    if (ratio - 1.0).abs() <= 1.0e-15 {
        return val;
    }
    let bps_f = ratio * 10_000.0;
    let bps_round = bps_f.round();
    if (bps_f - bps_round).abs() <= 1.0e-9 && (0.0..=10_000.0).contains(&bps_round) {
        let bps = bps_round as u128;
        return (val / 10_000)
            .saturating_mul(bps)
            .saturating_add(((val % 10_000).saturating_mul(bps)) / 10_000);
    }
    let prod = (val as f64) * ratio;
    if !prod.is_finite() || prod <= 0.0 {
        0
    } else if prod >= (u128::MAX as f64) {
        u128::MAX
    } else {
        prod.floor() as u128
    }
}

/// Overflow-safe `u128` multiplier scaling (`>= 0`).
#[inline]
pub(crate) fn scale_u128_by_multiplier(val: u128, mult: f64) -> u128 {
    if val == 0 || !mult.is_finite() || mult <= 0.0 {
        return 0;
    }
    let rounded = mult.round();
    if (mult - rounded).abs() <= 1.0e-12 && (1.0..=1_000_000.0).contains(&rounded) {
        return val.saturating_mul(rounded as u128);
    }
    let prod = (val as f64) * mult;
    if !prod.is_finite() || prod <= 0.0 {
        0
    } else if prod >= (u128::MAX as f64) {
        u128::MAX
    } else {
        prod.floor() as u128
    }
}

/// Parse a positive `usize` from an optional environment value.
#[inline]
pub(crate) fn parse_positive_usize_opt(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

fn resolve_positive_env_pair(
    explicit: Option<usize>,
    primary_name: &str,
    primary_val: Option<&str>,
    fallback_name: &str,
    fallback_val: Option<&str>,
    arg_name: &str,
) -> Result<Option<usize>> {
    if let Some(val) = explicit {
        if val == 0 {
            return Err(PlannerError::InvalidArgument(format!(
                "{arg_name} must be positive"
            )));
        }
        return Ok(Some(val));
    }
    for (name, raw_opt) in [(primary_name, primary_val), (fallback_name, fallback_val)] {
        if let Some(raw) = raw_opt {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(parsed) = trimmed.parse::<usize>() {
                if parsed > 0 {
                    return Ok(Some(parsed));
                }
            }
            return Err(PlannerError::InvalidArgument(format!(
                "{name} must be a positive integer, got {trimmed:?}"
            )));
        }
    }
    Ok(None)
}

/// Resolve effective worker count from explicit `num_workers`,
/// `NETCDFRUST_NUM_WORKERS`, or `SKYBORN_NUM_WORKERS` (default `1`).
pub fn resolve_num_workers_from_env(
    explicit: Option<usize>,
    netcdfrust_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> Result<usize> {
    Ok(resolve_positive_env_pair(
        explicit,
        "NETCDFRUST_NUM_WORKERS",
        netcdfrust_env,
        "SKYBORN_NUM_WORKERS",
        skyborn_env,
        "num_workers",
    )?
    .unwrap_or(1))
}

/// Resolve optional scoped thread count from explicit `num_threads`,
/// `NETCDFRUST_NUM_THREADS`, or `SKYBORN_NUM_THREADS`.
pub fn resolve_num_threads_from_env(
    explicit: Option<usize>,
    netcdfrust_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> Result<Option<usize>> {
    resolve_positive_env_pair(
        explicit,
        "NETCDFRUST_NUM_THREADS",
        netcdfrust_env,
        "SKYBORN_NUM_THREADS",
        skyborn_env,
        "num_threads",
    )
}

/// Parse a memory limit string such as `"4096"`, `"16GB"`, `"512MiB"`, or `"1048576K"`.
///
/// When no unit suffix is present, bare integers are interpreted as MiB if
/// `default_mib` is `true` and as bytes otherwise.
pub fn parse_memory_size_string(raw: &str, default_mib: bool) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let split_idx = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_raw) = s.split_at(split_idx);
    if num_str.is_empty() {
        return None;
    }
    let unit = unit_raw.trim().to_ascii_lowercase();
    let mult: u128 = match unit.as_str() {
        "" if default_mib => MIB as u128,
        "" | "b" => 1,
        "k" | "kb" | "kib" => KIB as u128,
        "m" | "mb" | "mib" => MIB as u128,
        "g" | "gb" | "gib" => GIB as u128,
        "t" | "tb" | "tib" => (GIB as u128) * 1024,
        _ => return None,
    };

    if let Ok(int_val) = num_str.parse::<u128>() {
        if int_val == 0 {
            return None;
        }
        return Some(int_val.saturating_mul(mult).min(u64::MAX as u128) as u64);
    }

    let float_val = num_str.parse::<f64>().ok()?;
    if !float_val.is_finite() || float_val <= 0.0 {
        return None;
    }
    let bytes_f = (float_val * (mult as f64)).floor();
    if !bytes_f.is_finite() || bytes_f < 1.0 {
        return None;
    }
    Some(bytes_f.min(u64::MAX as f64) as u64)
}

/// Parse `NETCDFRUST_MAX_MEM_BYTES` into bytes (accepting raw integer bytes or size suffixes).
pub fn parse_max_mem_env(raw: Option<&str>) -> Option<u128> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = s.parse::<u128>() {
        return (v > 0).then_some(v);
    }
    parse_memory_size_string(s, false).map(u128::from)
}

pub(crate) fn read_workers_env_pair() -> (Option<String>, Option<String>) {
    (
        std::env::var("NETCDFRUST_NUM_WORKERS").ok(),
        std::env::var("SKYBORN_NUM_WORKERS").ok(),
    )
}

pub(crate) fn read_max_mem_env() -> Option<u128> {
    parse_max_mem_env(std::env::var("NETCDFRUST_MAX_MEM_BYTES").ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_knee_cap_bytes_checks_full_u64() {
        assert!(PlannerPolicy {
            knee_cap_bytes: Some(0),
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(PlannerPolicy {
            knee_cap_bytes: Some(1u64 << 32),
            ..Default::default()
        }
        .validate()
        .is_ok());
        assert!(PlannerPolicy {
            knee_cap_bytes: Some(u64::MAX),
            ..Default::default()
        }
        .validate()
        .is_ok());
    }
}
