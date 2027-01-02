//! Cross-platform OS, nested cgroup v1/v2, HPC scheduler, and CPU/NUMA topology probes.

use std::collections::{BTreeMap, BTreeSet};

use crate::policy::{parse_memory_size_string, parse_positive_usize_opt, GIB, MIB};

/// Conservative fallback memory values used when OS introspection is unavailable.
const FALLBACK_TOTAL_BYTES: u64 = 2 * GIB;
const FALLBACK_AVAILABLE_BYTES: u64 = 512 * MIB;
const FALLBACK_RSS_BYTES: u64 = 64 * MIB;
const MAX_SYSFS_RANGE_SPAN: usize = 65_536;
const MAX_SLURM_NODE_REPEAT: usize = 1_024;
const CGROUP_V1_UNLIMITED_SHIFT: u32 = 58;
const MIN_PAGE_SIZE_BYTES: u64 = 4_096;

/// Snapshot of host, container, or scheduler memory availability and CPU/NUMA topology.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemMemoryInfo {
    /// Total physical (or cgroup/scheduler-capped) memory in bytes.
    pub total_bytes: u64,
    /// Swap-safe available memory in bytes.
    pub available_bytes: u64,
    /// Current process resident set size in bytes.
    pub process_rss_bytes: u64,
    /// Effective cgroup memory limit in bytes when constrained by cgroup v1/v2.
    pub cgroup_limit_bytes: Option<u64>,
    /// Current cgroup memory usage in bytes, when available.
    pub cgroup_usage_bytes: Option<u64>,
    /// Effective HPC scheduler memory ceiling in bytes, when present.
    pub scheduler_limit_bytes: Option<u64>,
    /// Effective logical CPU concurrency (honoring `NETCDFRUST_NUM_THREADS`, `SKYBORN_NUM_THREADS`, `RAYON_NUM_THREADS`, and allocation).
    pub logical_cpus: usize,
    /// Scheduler-allocated CPU count clamped to OS affinity/cgroup `available_parallelism`.
    pub allocation_cpus: usize,
    /// Physical CPU core count (excluding SMT siblings), bounded by `allocation_cpus`.
    pub physical_cpus: usize,
    /// Online NUMA node count (`>= 1`).
    pub numa_nodes: usize,
    /// Compressed VM memory footprint in bytes when exposed by the OS (macOS compressor).
    pub compressed_bytes: Option<u64>,
    /// Identifier of the primary binding memory probe source.
    pub probe_source: String,
}

/// Single cgroup hierarchy level sample for nested limit aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupLevelSample {
    pub limit_bytes: Option<u64>,
    pub high_bytes: Option<u64>,
    pub usage_bytes: Option<u64>,
}

/// Parse Slurm CPU allocation syntax (e.g. `"16"`, `"16(x2)"`, `"16(x2),8"`, `"4,4"`)
/// for the given `node_id` (`SLURM_NODEID`, defaulting to `0`).
pub fn parse_slurm_cpu_count(raw: &str, node_id: usize) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut expanded: Vec<usize> = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(open_idx) = t.find("(x") {
            let count_str = t[..open_idx].trim();
            let repeat_str = t[open_idx + 2..].trim().strip_suffix(')')?;
            let count = count_str.parse::<usize>().ok()?;
            let repeat = repeat_str.trim().parse::<usize>().ok()?;
            if count == 0 || repeat == 0 {
                return None;
            }
            for _ in 0..repeat.min(MAX_SLURM_NODE_REPEAT) {
                expanded.push(count);
            }
        } else {
            let count = t.parse::<usize>().ok()?;
            if count == 0 {
                return None;
            }
            expanded.push(count);
        }
    }
    expanded
        .get(node_id)
        .copied()
        .or_else(|| expanded.first().copied())
}

/// Parse LSF `LSB_MCPU_HOSTS` (`"hostA 8 hostB 16"`) returning local-host CPU slots.
pub fn parse_lsf_mcpu_hosts(raw: &str, local_hostname: Option<&str>) -> Option<usize> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.len() < 2 || tokens.len() % 2 != 0 {
        return None;
    }
    let short_local = local_hostname.map(|h| h.split('.').next().unwrap_or(h));
    let mut first_val: Option<usize> = None;
    for pair in tokens.chunks_exact(2) {
        let host = pair[0];
        let slots = pair[1].parse::<usize>().ok().filter(|&n| n > 0)?;
        if first_val.is_none() {
            first_val = Some(slots);
        }
        if let Some(local) = local_hostname {
            let host_short = host.split('.').next().unwrap_or(host);
            if host == local || short_local == Some(host_short) {
                return Some(slots);
            }
        }
    }
    first_val
}

/// Determine host/scheduler CPU allocation across Slurm, PBS, LSF, and SGE/UGE,
/// clamped to OS affinity / cgroup CPU quota (`hw_cpus`).
pub fn allocation_parallelism_full(
    slurm_cpus_per_task: Option<&str>,
    slurm_cpus_on_node: Option<&str>,
    slurm_node_id: Option<&str>,
    pbs_ncpus: Option<&str>,
    lsf_djob_numproc: Option<&str>,
    lsf_mcpu_hosts: Option<&str>,
    local_hostname: Option<&str>,
    sge_nslots: Option<&str>,
    hw_cpus: usize,
) -> usize {
    let bound = hw_cpus.max(1);
    let node_id = slurm_node_id
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    for raw in [slurm_cpus_per_task, slurm_cpus_on_node]
        .into_iter()
        .flatten()
    {
        if let Some(n) = parse_slurm_cpu_count(raw, node_id) {
            return n.clamp(1, bound);
        }
    }
    if let Some(n) = parse_positive_usize_opt(pbs_ncpus) {
        return n.clamp(1, bound);
    }
    if let Some(raw) = lsf_mcpu_hosts {
        if let Some(n) = parse_lsf_mcpu_hosts(raw, local_hostname) {
            return n.clamp(1, bound);
        }
    }
    if let Some(n) = parse_positive_usize_opt(lsf_djob_numproc) {
        return n.clamp(1, bound);
    }
    if let Some(n) = parse_positive_usize_opt(sge_nslots) {
        return n.clamp(1, bound);
    }
    bound
}

/// Probe live scheduler CPU allocation clamped to `std::thread::available_parallelism`.
pub fn probe_allocation_parallelism() -> usize {
    let hw = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let slurm_task = std::env::var("SLURM_CPUS_PER_TASK").ok();
    let slurm_node = std::env::var("SLURM_CPUS_ON_NODE").ok();
    let slurm_nodeid = std::env::var("SLURM_NODEID").ok();
    let pbs_env = std::env::var("PBS_NCPUS").ok();
    let lsf_djob = std::env::var("LSB_DJOB_NUMPROC").ok();
    let lsf_hosts = std::env::var("LSB_MCPU_HOSTS").ok();
    let hostname = if lsf_hosts.is_some() {
        std::env::var("HOSTNAME").ok()
    } else {
        None
    };
    let nslots = std::env::var("NSLOTS").ok();
    allocation_parallelism_full(
        slurm_task.as_deref(),
        slurm_node.as_deref(),
        slurm_nodeid.as_deref(),
        pbs_env.as_deref(),
        lsf_djob.as_deref(),
        lsf_hosts.as_deref(),
        hostname.as_deref(),
        nslots.as_deref(),
        hw,
    )
}

fn effective_parallelism_with_alloc(allocation_cpus: usize) -> usize {
    for var in [
        "NETCDFRUST_NUM_THREADS",
        "SKYBORN_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ] {
        let raw = std::env::var(var).ok();
        if let Some(n) = parse_positive_usize_opt(raw.as_deref()) {
            return n.max(1);
        }
    }
    allocation_cpus.max(1)
}

/// Determine effective CPU concurrency from thread env overrides, scheduler
/// allocation, and OS affinity.
pub fn effective_parallelism() -> usize {
    effective_parallelism_with_alloc(probe_allocation_parallelism())
}

/// Parse `/proc/meminfo` text into `(total_bytes, available_bytes)`.
pub fn parse_proc_meminfo(content: &str) -> Option<(u64, u64)> {
    let mut mem_total: Option<u64> = None;
    let mut mem_available: Option<u64> = None;
    let mut mem_free: Option<u64> = None;
    let mut buffers: Option<u64> = None;
    let mut cached: Option<u64> = None;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let (Some(key), Some(val_str)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(kb) = val_str.parse::<u64>() else {
            continue;
        };
        let bytes = kb.saturating_mul(1024);
        match key {
            "MemTotal:" => mem_total = Some(bytes),
            "MemAvailable:" => mem_available = Some(bytes),
            "MemFree:" => mem_free = Some(bytes),
            "Buffers:" => buffers = Some(bytes),
            "Cached:" => cached = Some(bytes),
            _ => {}
        }
    }

    let total = mem_total.filter(|&v| v > 0)?;
    let avail = match mem_available {
        Some(ma) => ma,
        None => {
            if mem_free.is_none() && buffers.is_none() && cached.is_none() {
                return None;
            }
            mem_free
                .unwrap_or(0)
                .saturating_add(buffers.unwrap_or(0))
                .saturating_add(cached.unwrap_or(0))
        }
    };
    Some((total, avail.min(total)))
}

/// Parse `/proc/self/status` for `VmRSS` in bytes.
pub fn parse_proc_self_status_rss(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Parse `/proc/self/cgroup` into `(cgroup_v2_rel_path, cgroup_v1_memory_rel_path)`.
pub fn parse_proc_self_cgroup(content: &str) -> (Option<String>, Option<String>) {
    let mut v2_path: Option<String> = None;
    let mut v1_mem_path: Option<String> = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() && v2_path.is_none() {
            v2_path = Some(path.trim().to_string());
        } else if controllers.split(',').any(|c| c == "memory") && v1_mem_path.is_none() {
            v1_mem_path = Some(path.trim().to_string());
        }
    }
    (v2_path, v1_mem_path)
}

/// Parse a cgroup v2 memory control file (`memory.max`, `memory.high`, or `memory.current`).
pub fn parse_cgroup_v2_value(content: &str) -> Option<u64> {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parse a cgroup v1 `memory.limit_in_bytes` value, filtering kernel unlimited sentinels.
pub fn parse_cgroup_v1_limit(content: &str, host_total: u64) -> Option<u64> {
    let val = content.trim().parse::<u64>().ok()?;
    if val == 0 || val >= (1u64 << CGROUP_V1_UNLIMITED_SHIFT) {
        return None;
    }
    if host_total > 0 && val > host_total.saturating_mul(2) {
        return None;
    }
    Some(val)
}

/// Aggregate nested cgroup ancestor samples into `(limit_bytes, usage_bytes, avail_bytes)`.
pub fn resolve_nested_cgroup_limits(
    levels: &[CgroupLevelSample],
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mut tightest_limit: Option<u64> = None;
    let mut tightest_avail: Option<u64> = None;
    let mut corresponding_usage: Option<u64> = None;
    let mut fallback_leaf_usage: Option<u64> = None;

    for sample in levels {
        if sample.usage_bytes.is_some() {
            fallback_leaf_usage = sample.usage_bytes;
        }
        let eff_limit = match (sample.limit_bytes, sample.high_bytes) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some(lim) = eff_limit.filter(|&v| v > 0) else {
            continue;
        };
        tightest_limit = Some(tightest_limit.map_or(lim, |prev| prev.min(lim)));
        if let Some(usage) = sample.usage_bytes {
            let headroom = lim.saturating_sub(usage);
            if tightest_avail.is_none_or(|prev| headroom < prev) {
                tightest_avail = Some(headroom);
                corresponding_usage = Some(usage);
            }
        }
    }

    (
        tightest_limit,
        corresponding_usage.or(fallback_leaf_usage),
        tightest_avail,
    )
}

/// Parse LSF memory limit (`LSB_MAX_MEM_RUSAGE`) honoring `LSF_UNIT_FOR_LIMITS`
/// (defaulting bare integers to KiB).
pub fn parse_lsf_memory_limit(raw: &str, unit_for_limits: Option<&str>) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.chars().any(|c| c.is_ascii_alphabetic()) {
        return parse_memory_size_string(s, false);
    }
    let unit = match unit_for_limits
        .map(|u| u.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("b") => "b",
        Some("m" | "mb" | "mib") => "m",
        Some("g" | "gb" | "gib") => "g",
        Some("t" | "tb" | "tib") => "t",
        _ => "k",
    };
    parse_memory_size_string(&format!("{s}{unit}"), false)
}

/// Parse SGE/UGE `SGE_HGR_h_vmem` (or `h_vmem`) list split by `[,; ]`,
/// defaulting bare integers to MiB and returning the tightest limit.
pub fn parse_sge_h_vmem(raw: &str) -> Option<u64> {
    let mut best: Option<u64> = None;
    for tok in raw.split([',', ';', ' ']) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(bytes) = parse_memory_size_string(t, true) {
            best = Some(best.map_or(bytes, |prev| prev.min(bytes)));
        }
    }
    best
}

/// Resolve HPC scheduler memory limits across Slurm, PBS, LSF, and SGE/UGE.
pub fn parse_hpc_memory_limit_full(
    slurm_mem_per_node: Option<&str>,
    slurm_mem_per_cpu: Option<&str>,
    slurm_cpus: Option<&str>,
    slurm_node_id: Option<&str>,
    pbs_vmem: Option<&str>,
    lsf_max_mem_rusage: Option<&str>,
    lsf_unit_for_limits: Option<&str>,
    sge_h_vmem: Option<&str>,
    logical_cpus: usize,
) -> Option<(u64, &'static str)> {
    let mut best: Option<(u64, &'static str)> = None;
    let mut consider = |bytes: u64, src: &'static str| {
        if best.is_none_or(|(prev, _)| bytes < prev) {
            best = Some((bytes, src));
        }
    };
    let node_id = slurm_node_id
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

    if let Some(bytes) = slurm_mem_per_node.and_then(|r| parse_memory_size_string(r, true)) {
        consider(bytes, "linux_slurm");
    }
    if let Some(per_cpu) = slurm_mem_per_cpu.and_then(|r| parse_memory_size_string(r, true)) {
        let cpus = slurm_cpus
            .and_then(|s| parse_slurm_cpu_count(s, node_id))
            .filter(|&c| c > 0)
            .unwrap_or(logical_cpus.max(1)) as u64;
        consider(per_cpu.saturating_mul(cpus), "linux_slurm");
    }
    if let Some(bytes) = pbs_vmem.and_then(|r| parse_memory_size_string(r, false)) {
        consider(bytes, "linux_pbs");
    }
    if let Some(bytes) =
        lsf_max_mem_rusage.and_then(|r| parse_lsf_memory_limit(r, lsf_unit_for_limits))
    {
        consider(bytes, "linux_lsf");
    }
    if let Some(bytes) = sge_h_vmem.and_then(parse_sge_h_vmem) {
        consider(bytes, "linux_sge");
    }
    best
}

/// Parse Linux sysfs CPU/NUMA range lists such as `"0"`, `"0-1"`, or `"0,2-3"`.
pub fn parse_sysfs_id_list(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut ids = BTreeSet::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = p.split_once('-') {
            let lo: usize = lo_s.trim().parse().ok()?;
            let hi: usize = hi_s.trim().parse().ok()?;
            if hi < lo || (hi - lo) > MAX_SYSFS_RANGE_SPAN {
                return None;
            }
            for id in lo..=hi {
                ids.insert(id);
            }
        } else {
            ids.insert(p.parse::<usize>().ok()?);
        }
    }
    (!ids.is_empty()).then_some(ids.len())
}

/// Parse Linux `/proc/cpuinfo` text to estimate physical core count (excluding SMT siblings).
pub fn parse_linux_cpuinfo_physical_cores(content: &str) -> Option<usize> {
    let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut by_socket: BTreeMap<usize, usize> = BTreeMap::new();
    let (mut cur_phys, mut cur_core, mut cur_cpu_cores) = (None, None, None);

    let mut flush = |p: &mut Option<usize>, c: &mut Option<usize>, cc: &mut Option<usize>| {
        if let (Some(phys), Some(core)) = (*p, *c) {
            pairs.insert((phys, core));
        }
        if let (Some(phys), Some(count)) = (*p, *cc) {
            if count > 0 {
                by_socket
                    .entry(phys)
                    .and_modify(|v| *v = (*v).max(count))
                    .or_insert(count);
            }
        }
        *p = None;
        *c = None;
        *cc = None;
    };

    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() {
            flush(&mut cur_phys, &mut cur_core, &mut cur_cpu_cores);
            continue;
        }
        if let Some((k, v)) = t.split_once(':') {
            let val = v.trim();
            match k.trim() {
                "physical id" => cur_phys = val.parse::<usize>().ok(),
                "core id" => cur_core = val.parse::<usize>().ok(),
                "cpu cores" => cur_cpu_cores = val.parse::<usize>().ok(),
                _ => {}
            }
        }
    }
    flush(&mut cur_phys, &mut cur_core, &mut cur_cpu_cores);

    if !pairs.is_empty() {
        return Some(pairs.len());
    }
    let sum: usize = by_socket.values().copied().sum();
    (sum > 0).then_some(sum)
}

/// Compute effective macOS available bytes after discounting compressor pressure.
pub fn macos_effective_available_bytes(
    total_bytes: u64,
    page_size: u64,
    free_count: u64,
    inactive_count: u64,
    purgeable_count: u64,
    wire_count: u64,
    compressor_page_count: u64,
) -> (u64, u64) {
    let ps = page_size.max(MIN_PAGE_SIZE_BYTES);
    let reclaimable_pages = free_count
        .saturating_add(inactive_count)
        .saturating_add(purgeable_count);
    let compressed_bytes = compressor_page_count.saturating_mul(ps);
    let pinned = wire_count
        .saturating_mul(ps)
        .saturating_add(compressed_bytes);
    let swap_safe_ceiling = total_bytes.saturating_sub(pinned);
    let raw_avail = reclaimable_pages
        .saturating_mul(ps)
        .min(swap_safe_ceiling)
        .min(total_bytes);
    let effective = if compressed_bytes == 0 || raw_avail == 0 {
        raw_avail
    } else {
        let discount = if compressed_bytes >= total_bytes / 4 {
            compressed_bytes
        } else {
            compressed_bytes / 2
        };
        raw_avail.saturating_sub(discount)
    };
    (effective.min(total_bytes), compressed_bytes)
}

/// Apply optional Windows Job Object memory limits onto a `GlobalMemoryStatusEx` snapshot.
pub fn apply_windows_job_limit(
    total_bytes: u64,
    available_bytes: u64,
    process_rss_bytes: u64,
    job_memory_limit: Option<u64>,
    process_memory_limit: Option<u64>,
) -> (u64, u64, Option<u64>, &'static str) {
    let bound = match (
        job_memory_limit.filter(|&v| v > 0),
        process_memory_limit.filter(|&v| v > 0),
    ) {
        (Some(j), Some(p)) => Some(j.min(p)),
        (Some(j), None) => Some(j),
        (None, Some(p)) => Some(p),
        (None, None) => None,
    };
    if let Some(lim) = bound {
        let new_total = total_bytes.min(lim);
        let job_avail = lim.saturating_sub(process_rss_bytes);
        let src = if job_avail < available_bytes || lim < total_bytes {
            "windows_job_object"
        } else {
            "windows_global_memory_status"
        };
        return (
            new_total,
            available_bytes.min(job_avail).min(new_total),
            Some(lim),
            src,
        );
    }
    (
        total_bytes,
        available_bytes.min(total_bytes),
        None,
        "windows_global_memory_status",
    )
}

#[cfg(target_os = "linux")]
mod linux_probe {
    use super::*;
    use std::fs;
    use std::path::Path;
    use std::sync::OnceLock;

    fn probe_cgroup_fs(
        root: &Path,
        rel_path: &str,
        is_v2: bool,
        host_total: u64,
    ) -> (Option<u64>, Option<u64>, Option<u64>) {
        let mut dirs = vec![root.to_path_buf()];
        let mut cur = root.to_path_buf();
        for seg in rel_path.trim_start_matches('/').split('/') {
            if seg.is_empty() || seg == "." || seg == ".." {
                continue;
            }
            cur.push(seg);
            dirs.push(cur.clone());
        }
        let mut samples = Vec::with_capacity(dirs.len());
        for dir in dirs {
            if is_v2 {
                samples.push(CgroupLevelSample {
                    limit_bytes: fs::read_to_string(dir.join("memory.max"))
                        .ok()
                        .and_then(|s| parse_cgroup_v2_value(&s))
                        .filter(|&v| v > 0),
                    high_bytes: fs::read_to_string(dir.join("memory.high"))
                        .ok()
                        .and_then(|s| parse_cgroup_v2_value(&s))
                        .filter(|&v| v > 0),
                    usage_bytes: fs::read_to_string(dir.join("memory.current"))
                        .ok()
                        .and_then(|s| parse_cgroup_v2_value(&s)),
                });
            } else {
                samples.push(CgroupLevelSample {
                    limit_bytes: fs::read_to_string(dir.join("memory.limit_in_bytes"))
                        .ok()
                        .and_then(|s| parse_cgroup_v1_limit(&s, host_total)),
                    high_bytes: None,
                    usage_bytes: fs::read_to_string(dir.join("memory.usage_in_bytes"))
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok()),
                });
            }
        }
        resolve_nested_cgroup_limits(&samples)
    }

    fn probe_sysfs_physical_cores() -> Option<usize> {
        let entries = fs::read_dir("/sys/devices/system/cpu").ok()?;
        let mut cores = BTreeSet::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            let Some(suffix) = s.strip_prefix("cpu") else {
                continue;
            };
            if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let cpu_dir = entry.path();
            if let Ok(online) = fs::read_to_string(cpu_dir.join("online")) {
                if online.trim() == "0" {
                    continue;
                }
            }
            let topo = cpu_dir.join("topology");
            let Ok(core_raw) = fs::read_to_string(topo.join("core_id")) else {
                continue;
            };
            let Ok(core_id) = core_raw.trim().parse::<usize>() else {
                continue;
            };
            let pkg_id = fs::read_to_string(topo.join("physical_package_id"))
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            cores.insert((pkg_id, core_id));
        }
        (!cores.is_empty()).then_some(cores.len())
    }

    fn probe_topology() -> (usize, usize) {
        static TOPO: OnceLock<(usize, usize)> = OnceLock::new();
        *TOPO.get_or_init(|| {
            let phys = probe_sysfs_physical_cores()
                .or_else(|| {
                    fs::read_to_string("/proc/cpuinfo")
                        .ok()
                        .and_then(|s| parse_linux_cpuinfo_physical_cores(&s))
                })
                .unwrap_or(0);
            let numa = fs::read_to_string("/sys/devices/system/node/online")
                .ok()
                .and_then(|s| parse_sysfs_id_list(&s))
                .or_else(|| {
                    fs::read_dir("/sys/devices/system/node")
                        .ok()
                        .map(|rd| {
                            rd.flatten()
                                .filter(|e| {
                                    let n = e.file_name();
                                    let s = n.to_string_lossy();
                                    s.strip_prefix("node").is_some_and(|rest| {
                                        !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
                                    })
                                })
                                .count()
                        })
                        .filter(|&c| c > 0)
                })
                .unwrap_or(1);
            (phys, numa)
        })
    }

    pub fn probe_rss() -> u64 {
        fs::read_to_string("/proc/self/status")
            .ok()
            .as_deref()
            .and_then(parse_proc_self_status_rss)
            .unwrap_or(0)
    }

    pub fn probe() -> SystemMemoryInfo {
        let allocation_cpus = probe_allocation_parallelism();
        let logical_cpus = effective_parallelism_with_alloc(allocation_cpus);
        let meminfo = fs::read_to_string("/proc/meminfo").ok();
        let Some((host_total, host_avail)) = meminfo.as_deref().and_then(parse_proc_meminfo) else {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        };
        let process_rss_bytes = probe_rss();
        let cgroup_text = fs::read_to_string("/proc/self/cgroup").ok();
        let (v2_rel, v1_rel) = cgroup_text
            .as_deref()
            .map(parse_proc_self_cgroup)
            .unwrap_or((None, None));

        let mut cgroup_limit_bytes = None;
        let mut cgroup_usage_bytes = None;
        let mut cgroup_avail = None;
        let mut cgroup_source = "linux_proc_meminfo";

        if let Some(rel) = v2_rel {
            let v2_root = Path::new("/sys/fs/cgroup");
            if v2_root.join("cgroup.controllers").exists()
                || v2_root.join("memory.current").exists()
            {
                let (lim, usage, avail) = probe_cgroup_fs(v2_root, &rel, true, host_total);
                if lim.is_some() {
                    cgroup_limit_bytes = lim;
                    cgroup_usage_bytes = usage;
                    cgroup_avail = avail;
                    cgroup_source = "linux_cgroup_v2";
                }
            }
        }
        if cgroup_limit_bytes.is_none() {
            if let Some(rel) = v1_rel {
                let v1_root = Path::new("/sys/fs/cgroup/memory");
                if v1_root.exists() {
                    let (lim, usage, avail) = probe_cgroup_fs(v1_root, &rel, false, host_total);
                    if lim.is_some() {
                        cgroup_limit_bytes = lim;
                        cgroup_usage_bytes = usage;
                        cgroup_avail = avail;
                        cgroup_source = "linux_cgroup_v1";
                    }
                }
            }
        }

        let slurm_node = std::env::var("SLURM_MEM_PER_NODE").ok();
        let slurm_cpu = std::env::var("SLURM_MEM_PER_CPU").ok();
        let slurm_cpus = std::env::var("SLURM_CPUS_PER_TASK")
            .ok()
            .or_else(|| std::env::var("SLURM_CPUS_ON_NODE").ok());
        let slurm_nodeid = std::env::var("SLURM_NODEID").ok();
        let pbs_vmem = std::env::var("PBS_VMEM")
            .ok()
            .or_else(|| std::env::var("PBS_RESC_MEM").ok());
        let lsf_mem = std::env::var("LSB_MAX_MEM_RUSAGE").ok();
        let lsf_unit = std::env::var("LSF_UNIT_FOR_LIMITS").ok();
        let sge_vmem = std::env::var("SGE_HGR_h_vmem").ok();
        let sched = parse_hpc_memory_limit_full(
            slurm_node.as_deref(),
            slurm_cpu.as_deref(),
            slurm_cpus.as_deref(),
            slurm_nodeid.as_deref(),
            pbs_vmem.as_deref(),
            lsf_mem.as_deref(),
            lsf_unit.as_deref(),
            sge_vmem.as_deref(),
            allocation_cpus,
        );

        let mut total_bytes = host_total;
        let mut available_bytes = host_avail;
        let mut probe_source = "linux_proc_meminfo".to_string();
        if let Some(cg_lim) = cgroup_limit_bytes {
            total_bytes = total_bytes.min(cg_lim);
            let cg_av = cgroup_avail.unwrap_or_else(|| cg_lim.saturating_sub(process_rss_bytes));
            if cg_av < available_bytes {
                available_bytes = cg_av;
                probe_source = cgroup_source.to_string();
            }
        }
        let scheduler_limit_bytes = sched.map(|(lim, _)| lim);
        if let Some((sched_lim, sched_src)) = sched {
            total_bytes = total_bytes.min(sched_lim);
            let sched_avail = sched_lim.saturating_sub(process_rss_bytes);
            if sched_avail < available_bytes {
                available_bytes = sched_avail;
                probe_source = sched_src.to_string();
            }
        }
        available_bytes = available_bytes.min(total_bytes);
        let (raw_phys, numa_nodes) = probe_topology();
        let physical_cpus = if raw_phys > 0 {
            raw_phys.clamp(1, allocation_cpus.max(1))
        } else {
            allocation_cpus.max(1)
        };

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes,
            cgroup_usage_bytes,
            scheduler_limit_bytes,
            logical_cpus,
            allocation_cpus,
            physical_cpus,
            numa_nodes,
            compressed_bytes: None,
            probe_source,
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_probe {
    use super::*;
    use core::ffi::{c_char, c_void};
    use std::sync::OnceLock;

    const HOST_VM_INFO64: i32 = 4;
    const MACH_TASK_BASIC_INFO: i32 = 20;

    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTimeValue {
        seconds: i32,
        microseconds: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: MachTimeValue,
        system_time: MachTimeValue,
        policy: i32,
        suspend_count: i32,
    }

    const _: () = assert!(core::mem::size_of::<VmStatistics64Rev1>() == 152);
    const _: () = assert!(core::mem::size_of::<MachTaskBasicInfo>() == 48);

    extern "C" {
        static mach_task_self_: u32;
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
        fn mach_host_self() -> u32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host: u32,
            flavor: i32,
            host_info64_out: *mut i32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
        fn task_info(
            target_task: u32,
            flavor: i32,
            task_info_out: *mut i32,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    struct MachPortGuard(u32);

    impl Drop for MachPortGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                // SAFETY: `mach_task_self_` is initialized by libsystem_kernel and `self.0`
                // is an owned Mach host port send right acquired via `mach_host_self()`.
                unsafe {
                    let _ = mach_port_deallocate(mach_task_self_, self.0);
                }
            }
        }
    }

    pub fn probe_rss() -> u64 {
        let mut tinfo = MachTaskBasicInfo::default();
        let mut tcount =
            (core::mem::size_of::<MachTaskBasicInfo>() / core::mem::size_of::<i32>()) as u32;
        // SAFETY: `mach_task_self_` is initialized by libsystem_kernel and `tinfo` is a valid
        // repr(C) buffer whose size in `i32` words is `tcount`.
        let ok = unsafe {
            task_info(
                mach_task_self_,
                MACH_TASK_BASIC_INFO,
                (&mut tinfo as *mut MachTaskBasicInfo).cast::<i32>(),
                &mut tcount,
            ) == 0
        };
        if ok {
            tinfo.resident_size
        } else {
            0
        }
    }

    pub fn probe() -> SystemMemoryInfo {
        let allocation_cpus = probe_allocation_parallelism();
        let logical_cpus = effective_parallelism_with_alloc(allocation_cpus);
        let mut total_bytes: u64 = 0;
        let mut size = core::mem::size_of::<u64>();
        // SAFETY: static NUL-terminated key and writable stack pointers matching `size`.
        let sysctl_ok = unsafe {
            sysctlbyname(
                b"hw.memsize\0".as_ptr().cast::<c_char>(),
                (&mut total_bytes as *mut u64).cast::<c_void>(),
                &mut size,
                core::ptr::null(),
                0,
            ) == 0
        };
        if !sysctl_ok || total_bytes == 0 {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        }

        // SAFETY: `mach_host_self()` returns a host name port send right whose lifetime is
        // tied to `host` so `mach_port_deallocate` runs on every return path.
        let host = MachPortGuard(unsafe { mach_host_self() });
        let mut page_size: usize = 0;
        // SAFETY: `page_size` is a valid writable stack `usize`.
        let page_ok = unsafe { host_page_size(host.0, &mut page_size) == 0 };
        if !page_ok || page_size == 0 {
            page_size = MIN_PAGE_SIZE_BYTES as usize;
        }

        let mut vm_stat = VmStatistics64Rev1::default();
        let mut vm_count =
            (core::mem::size_of::<VmStatistics64Rev1>() / core::mem::size_of::<i32>()) as u32;
        // SAFETY: `vm_stat` is a valid repr(C) buffer whose size in `i32` words is `vm_count`.
        let vm_ok = unsafe {
            host_statistics64(
                host.0,
                HOST_VM_INFO64,
                (&mut vm_stat as *mut VmStatistics64Rev1).cast::<i32>(),
                &mut vm_count,
            ) == 0
        };
        if !vm_ok {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        }
        let (available_bytes, compressed_bytes) = macos_effective_available_bytes(
            total_bytes,
            page_size as u64,
            u64::from(vm_stat.free_count),
            u64::from(vm_stat.inactive_count),
            u64::from(vm_stat.purgeable_count),
            u64::from(vm_stat.wire_count),
            u64::from(vm_stat.compressor_page_count),
        );

        static PHYS_CPUS: OnceLock<usize> = OnceLock::new();
        let raw_phys = *PHYS_CPUS.get_or_init(|| {
            let mut phys_u32: u32 = 0;
            let mut phys_size = core::mem::size_of::<u32>();
            // SAFETY: static NUL-terminated key and writable stack pointers matching `phys_size`.
            let ok = unsafe {
                sysctlbyname(
                    b"hw.physicalcpu\0".as_ptr().cast::<c_char>(),
                    (&mut phys_u32 as *mut u32).cast::<c_void>(),
                    &mut phys_size,
                    core::ptr::null(),
                    0,
                ) == 0
            };
            if ok {
                phys_u32 as usize
            } else {
                0
            }
        });
        let physical_cpus = if raw_phys > 0 {
            raw_phys.clamp(1, allocation_cpus.max(1))
        } else {
            allocation_cpus.max(1)
        };

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes: probe_rss(),
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus,
            allocation_cpus,
            physical_cpus,
            numa_nodes: 1,
            compressed_bytes: Some(compressed_bytes),
            probe_source: "macos_mach_vm".to_string(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn mach_host_port_guard_releases_repeated_probes_cleanly() {
            let null_guard = MachPortGuard(0);
            drop(null_guard);

            // SAFETY: `mach_host_self()` returns a Mach send right owned by `guard`.
            let guard = MachPortGuard(unsafe { mach_host_self() });
            assert_ne!(guard.0, 0);
            drop(guard);

            for _ in 0..32 {
                let info = probe();
                assert!(info.total_bytes > 0);
                assert!(probe_rss() > 0);
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod windows_probe {
    use super::*;
    use core::ffi::c_void;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: u32 = 9;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
    const RELATION_PROCESSOR_CORE: u32 = 0;

    const _: () = assert!(core::mem::size_of::<MemoryStatusEx>() == 64);
    const _: () = assert!(
        core::mem::size_of::<ProcessMemoryCounters>() == 8 + 8 * core::mem::size_of::<usize>()
    );
    const _: () = assert!(
        core::mem::size_of::<JobObjectExtendedLimitInformation>()
            == if core::mem::size_of::<usize>() == 8 {
                144
            } else {
                112
            }
    );

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn QueryInformationJobObject(
            job: *mut c_void,
            info_class: u32,
            info: *mut c_void,
            info_len: u32,
            ret_len: *mut u32,
        ) -> i32;
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut c_void,
            returned_length: *mut u32,
        ) -> i32;
        fn GetNumaHighestNodeNumber(highest_node_number: *mut u32) -> i32;
    }

    fn probe_physical_cores() -> Option<usize> {
        const _: () = assert!(
            core::mem::align_of::<u64>() >= core::mem::align_of::<usize>(),
            "u64 alignment must satisfy SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX pointer alignment"
        );
        let mut len: u32 = 0;
        // SAFETY: passing null buffer with `len = 0` queries the required buffer size.
        unsafe {
            let _ = GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                core::ptr::null_mut(),
                &mut len,
            );
        }
        if len < 8 {
            return None;
        }
        let words = (len as usize).div_ceil(core::mem::size_of::<u64>());
        let mut buf = vec![0u64; words];
        // SAFETY: `buf` is `u64`-aligned (satisfying pointer/usize alignment) and holds
        // at least `len` writable bytes.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                buf.as_mut_ptr().cast::<c_void>(),
                &mut len,
            ) != 0
        };
        if !ok {
            return None;
        }
        // SAFETY: `buf` is initialized for `words * size_of::<u64>()` bytes, which covers `len`.
        let bytes = unsafe {
            core::slice::from_raw_parts(
                buf.as_ptr().cast::<u8>(),
                words * core::mem::size_of::<u64>(),
            )
        };
        let mut count = 0usize;
        let mut off = 0usize;
        let limit = (len as usize).min(bytes.len());
        while off + 8 <= limit {
            let rel =
                u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            let size = u32::from_ne_bytes([
                bytes[off + 4],
                bytes[off + 5],
                bytes[off + 6],
                bytes[off + 7],
            ]) as usize;
            if size < 8 || off + size > limit {
                break;
            }
            if rel == RELATION_PROCESSOR_CORE {
                count = count.saturating_add(1);
            }
            off += size;
        }
        (count > 0).then_some(count)
    }

    pub fn probe_rss() -> u64 {
        let mut pmc = ProcessMemoryCounters {
            cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..ProcessMemoryCounters::default()
        };
        // SAFETY: `GetCurrentProcess` returns a pseudo-handle; `pmc` matches `cb`.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 };
        if ok {
            pmc.working_set_size as u64
        } else {
            0
        }
    }

    pub fn probe() -> SystemMemoryInfo {
        let allocation_cpus = probe_allocation_parallelism();
        let logical_cpus = effective_parallelism_with_alloc(allocation_cpus);
        let mut status = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `status` is initialized with its exact byte length in `dw_length`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) != 0 };
        if !ok || status.ull_total_phys == 0 {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        }
        let process_rss_bytes = probe_rss();
        let mut job_info = JobObjectExtendedLimitInformation::default();
        let mut ret_len: u32 = 0;
        // SAFETY: null job handle queries the current process's job object into `job_info`.
        let job_ok = unsafe {
            QueryInformationJobObject(
                core::ptr::null_mut(),
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                (&mut job_info as *mut JobObjectExtendedLimitInformation).cast::<c_void>(),
                core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                &mut ret_len,
            ) != 0
        };
        let (job_lim, proc_lim) = if job_ok {
            let flags = job_info.basic_limit_information.limit_flags;
            let jl = (flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0)
                .then_some(job_info.job_memory_limit as u64);
            let pl = (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0)
                .then_some(job_info.process_memory_limit as u64);
            (jl, pl)
        } else {
            (None, None)
        };
        let (total_bytes, available_bytes, scheduler_limit_bytes, src) = apply_windows_job_limit(
            status.ull_total_phys,
            status.ull_avail_phys,
            process_rss_bytes,
            job_lim,
            proc_lim,
        );
        let physical_cpus = probe_physical_cores()
            .unwrap_or(allocation_cpus)
            .clamp(1, allocation_cpus.max(1));
        let mut highest_node: u32 = 0;
        // SAFETY: `highest_node` is a writable stack `u32`.
        let numa_nodes = if unsafe { GetNumaHighestNodeNumber(&mut highest_node) != 0 } {
            (highest_node as usize).saturating_add(1).max(1)
        } else {
            1
        };

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes,
            logical_cpus,
            allocation_cpus,
            physical_cpus,
            numa_nodes,
            compressed_bytes: None,
            probe_source: src.to_string(),
        }
    }
}

fn fallback_memory_info(logical_cpus: usize, allocation_cpus: usize) -> SystemMemoryInfo {
    let logical = logical_cpus.max(1);
    let alloc = allocation_cpus.max(1);
    SystemMemoryInfo {
        total_bytes: FALLBACK_TOTAL_BYTES,
        available_bytes: FALLBACK_AVAILABLE_BYTES,
        process_rss_bytes: FALLBACK_RSS_BYTES,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: logical,
        allocation_cpus: alloc,
        physical_cpus: alloc,
        numa_nodes: 1,
        compressed_bytes: None,
        probe_source: "fallback_conservative".to_string(),
    }
}

/// Lightweight current-process RSS probe without re-reading host memory tables.
#[inline]
pub fn probe_process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        linux_probe::probe_rss()
    }
    #[cfg(target_os = "macos")]
    {
        macos_probe::probe_rss()
    }
    #[cfg(target_os = "windows")]
    {
        windows_probe::probe_rss()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        0
    }
}

/// Parse Linux `/proc/self/limits` to extract the soft `Max open files` limit.
///
/// Returns `None` when the entry is absent, unparseable, or `"unlimited"`.
pub fn parse_proc_self_limits_nofile(content: &str) -> Option<usize> {
    for line in content.lines() {
        let Some(rest) = line.strip_prefix("Max open files") else {
            continue;
        };
        let soft = rest.split_whitespace().next()?;
        if soft.eq_ignore_ascii_case("unlimited") {
            return None;
        }
        let parsed = soft.parse::<usize>().ok()?;
        return (parsed > 0).then_some(parsed);
    }
    None
}

/// Probe the calling process's soft open-file-descriptor limit (`RLIMIT_NOFILE`).
///
/// Uses `/proc/self/limits` on Linux without extra OS bindings; returns `None`
/// on platforms without procfs or when the limit is unlimited.
pub fn probe_rlimit_nofile() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/self/limits")
            .ok()
            .as_deref()
            .and_then(parse_proc_self_limits_nofile)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Probe OS, cgroup v1/v2, HPC scheduler memory limits, CPU/NUMA topology, and live RSS.
pub fn probe_system_memory() -> SystemMemoryInfo {
    #[cfg(target_os = "linux")]
    {
        linux_probe::probe()
    }
    #[cfg(target_os = "macos")]
    {
        macos_probe::probe()
    }
    #[cfg(target_os = "windows")]
    {
        windows_probe::probe()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let alloc = probe_allocation_parallelism();
        fallback_memory_info(effective_parallelism_with_alloc(alloc), alloc)
    }
}
