//! Unit tests for OS/cgroup/scheduler probes, scoped Rayon pools,
//! cooperative host leases, generic N-D chunk wavefront planning,
//! live RSS governance, and stderr progress formatting.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use netcdf_planner::{
    active_rayon_threads, adjust_batch_window, adjust_single_axis_window,
    allocation_parallelism_full, apply_windows_job_limit, cached_pool_count, clamp_open_limits,
    clear_pool_cache, compact_target_name, consolidate_chunks, current_scoped_threads,
    format_duration, format_iec_bytes, macos_effective_available_bytes, multistage_rechunking_plan,
    parse_cgroup_v1_limit, parse_cgroup_v2_value, parse_hpc_memory_limit_full,
    parse_linux_cpuinfo_physical_cores, parse_lsf_mcpu_hosts, parse_lsf_memory_limit,
    parse_max_mem_env, parse_memory_size_string, parse_proc_meminfo, parse_proc_self_cgroup,
    parse_proc_self_status_rss, parse_sge_h_vmem, parse_slurm_cpu_count, parse_sysfs_id_list,
    plan_streaming_wavefront, plan_worker_pool, probe_process_rss_bytes, probe_system_memory,
    read_cooperative_ledger, resolve_nested_cgroup_limits, resolve_num_threads_from_env,
    resolve_num_workers_from_env, run_with_threads, set_scoped_threads, should_parallelize,
    AutoStreamMode, BatchAction, CgroupLevelSample, CooperativeHostLease, EffectiveMode,
    LiveRssGovernor, NoopProgressReporter, PlannerPolicy, ProgressMode, ProgressReporter,
    ProgressSnapshot, StderrProgressReporter, SystemMemoryInfo, WavefrontRequest,
    WavefrontStrategy, WorkerPoolRequest, DEFAULT_POOL_CACHE_CAPACITY,
};
use rayon::prelude::*;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

struct ScopedGuard(Option<usize>);

impl ScopedGuard {
    fn enter(n: Option<usize>) -> Self {
        Self(set_scoped_threads(n))
    }
}

impl Drop for ScopedGuard {
    fn drop(&mut self) {
        set_scoped_threads(self.0);
    }
}

fn synthetic_mem(
    total_gib: u64,
    avail_gib: u64,
    alloc_cpus: usize,
    phys_cpus: usize,
) -> SystemMemoryInfo {
    SystemMemoryInfo {
        total_bytes: total_gib * GIB,
        available_bytes: avail_gib * GIB,
        process_rss_bytes: 256 * MIB,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: alloc_cpus,
        allocation_cpus: alloc_cpus,
        physical_cpus: phys_cpus,
        numa_nodes: 2,
        compressed_bytes: None,
        probe_source: "synthetic".to_string(),
    }
}

#[test]
fn meminfo_and_status_parsers_extract_expected_bytes() {
    let meminfo = "MemTotal:       16384 kB\nMemFree:        2048 kB\nMemAvailable:   8192 kB\n";
    assert_eq!(parse_proc_meminfo(meminfo), Some((16 * MIB, 8 * MIB)));

    let legacy = "MemTotal: 16384 kB\nMemFree: 1024 kB\nBuffers: 512 kB\nCached: 2048 kB\n";
    assert_eq!(parse_proc_meminfo(legacy), Some((16 * MIB, 3584 * 1024)));
    assert_eq!(parse_proc_meminfo("Garbage: 1 kB\n"), None);

    let status = "Name:\tworker\nVmRSS:\t   4096 kB\n";
    assert_eq!(parse_proc_self_status_rss(status), Some(4 * MIB));
    assert_eq!(parse_proc_self_status_rss("Name:\tworker\n"), None);
}

#[test]
fn nested_cgroup_limits_pick_tightest_ancestor_headroom() {
    let cg = "12:cpuset:/job\n4:memory:/slice/pod\n0::/user.slice/job.scope\n";
    assert_eq!(
        parse_proc_self_cgroup(cg),
        (
            Some("/user.slice/job.scope".to_string()),
            Some("/slice/pod".to_string())
        )
    );
    assert_eq!(parse_cgroup_v2_value("max\n"), None);
    assert_eq!(parse_cgroup_v2_value("1048576\n"), Some(MIB));
    assert_eq!(parse_cgroup_v1_limit("9223372036854771712", 16 * GIB), None);
    assert_eq!(
        parse_cgroup_v1_limit(&format!("{}", 8 * GIB), 16 * GIB),
        Some(8 * GIB)
    );

    let samples = [
        CgroupLevelSample {
            limit_bytes: Some(16 * GIB),
            high_bytes: None,
            usage_bytes: Some(15 * GIB),
        },
        CgroupLevelSample {
            limit_bytes: Some(8 * GIB),
            high_bytes: Some(6 * GIB),
            usage_bytes: Some(2 * GIB),
        },
    ];
    let (lim, usage, avail) = resolve_nested_cgroup_limits(&samples);
    assert_eq!(lim, Some(6 * GIB));
    assert_eq!(avail, Some(GIB));
    assert_eq!(usage, Some(15 * GIB));
}

#[test]
fn scheduler_cpu_and_memory_parsers_reconcile_edge_cases() {
    assert_eq!(parse_slurm_cpu_count("16(x2),8", 0), Some(16));
    assert_eq!(parse_slurm_cpu_count("16(x2),8", 2), Some(8));
    assert_eq!(parse_slurm_cpu_count("0", 0), None);
    assert_eq!(
        parse_lsf_mcpu_hosts("nodeA 8 nodeB.cluster 16", Some("nodeB")),
        Some(16)
    );

    // Scheduler counts are strictly clamped to OS affinity / cgroup quota.
    assert_eq!(
        allocation_parallelism_full(Some("32"), None, None, None, None, None, None, None, 8),
        8
    );
    assert_eq!(
        allocation_parallelism_full(None, None, None, Some("4"), None, None, None, None, 16),
        4
    );
    assert_eq!(
        allocation_parallelism_full(None, None, None, None, None, None, None, Some("24"), 6),
        6
    );

    // SGE h_vmem splits lists and defaults bare integers to MiB.
    assert_eq!(parse_sge_h_vmem("8192, 4096; 2G"), Some(2 * GIB));
    assert_eq!(parse_sge_h_vmem("1024"), Some(1024 * MIB));
    assert_eq!(parse_lsf_memory_limit("2048", None), Some(2048 * 1024));
    assert_eq!(parse_lsf_memory_limit("4", Some("GB")), Some(4 * GIB));

    let best = parse_hpc_memory_limit_full(
        Some("16384"),
        Some("1024"),
        Some("4"),
        Some("0"),
        Some("12G"),
        Some("10"),
        Some("GB"),
        Some("8192, 6G"),
        8,
    );
    assert_eq!(best, Some((4 * GIB, "linux_slurm")));
}

#[test]
fn topology_and_os_memory_helpers_handle_smt_and_limits() {
    assert_eq!(parse_sysfs_id_list("0"), Some(1));
    assert_eq!(parse_sysfs_id_list("0-1,4,6-7"), Some(5));
    assert_eq!(parse_sysfs_id_list("4-2"), None);

    let cpuinfo = "\
processor\t: 0
physical id\t: 0
core id\t\t: 0
cpu cores\t: 2

processor\t: 1
physical id\t: 0
core id\t\t: 0
cpu cores\t: 2

processor\t: 2
physical id\t: 0
core id\t\t: 1
cpu cores\t: 2
";
    assert_eq!(parse_linux_cpuinfo_physical_cores(cpuinfo), Some(2));

    let (eff, comp) = macos_effective_available_bytes(
        16 * GIB,
        16_384,
        200_000,
        200_000,
        50_000,
        100_000,
        100_000,
    );
    assert!(eff > 0 && eff < 16 * GIB);
    assert_eq!(comp, 100_000 * 16_384);

    let (tot, avail, lim, src) =
        apply_windows_job_limit(32 * GIB, 24 * GIB, GIB, Some(8 * GIB), Some(4 * GIB));
    assert_eq!(
        (tot, avail, lim, src),
        (4 * GIB, 3 * GIB, Some(4 * GIB), "windows_job_object")
    );

    let live = probe_system_memory();
    assert!(live.total_bytes > 0);
    assert!(live.available_bytes <= live.total_bytes);
    assert!(live.logical_cpus >= 1);
    assert!(live.physical_cpus >= 1);
    assert!(live.numa_nodes >= 1);
    let _ = probe_process_rss_bytes();
}

#[test]
fn policy_parsing_and_open_limits_clamp_safely() {
    assert!(PlannerPolicy::default().validate().is_ok());
    let mut bad = PlannerPolicy::default();
    bad.auto_budget_ratio = 0.0;
    assert!(bad.validate().is_err());

    assert_eq!(parse_memory_size_string("512MiB", false), Some(512 * MIB));
    assert_eq!(parse_memory_size_string("1.5GB", false), Some(1536 * MIB));
    assert_eq!(parse_memory_size_string("4096", true), Some(4096 * MIB));
    assert_eq!(parse_memory_size_string("4096", false), Some(4096));
    assert_eq!(parse_memory_size_string("0MB", false), None);
    assert_eq!(parse_max_mem_env(Some("2GiB")), Some(u128::from(2 * GIB)));

    assert_eq!(
        resolve_num_workers_from_env(Some(3), Some("9"), None).unwrap(),
        3
    );
    assert_eq!(
        resolve_num_workers_from_env(None, None, Some("4")).unwrap(),
        4
    );
    assert!(resolve_num_workers_from_env(Some(0), None, None).is_err());
    assert_eq!(
        resolve_num_threads_from_env(None, Some("6"), Some("2")).unwrap(),
        Some(6)
    );
    assert!(resolve_num_threads_from_env(None, Some("nope"), None).is_err());

    let limits = clamp_open_limits(
        200 * MIB,
        Some(u128::from(100 * MIB)),
        GIB,
        512 * MIB,
        64 * MIB,
        &PlannerPolicy::default(),
    );
    assert_eq!(limits.max_read_bytes, 50 * MIB);
    assert_eq!(limits.max_chunk_bytes, 25 * MIB);
    assert_eq!(limits.max_object_header_bytes, 100 * MIB / 8);
}

#[test]
fn scoped_thread_pool_controls_parallelism_and_bounds_cache() {
    let _outer = ScopedGuard::enter(None);
    assert_eq!(current_scoped_threads(), None);
    {
        let _zero = ScopedGuard::enter(Some(0));
        assert_eq!(current_scoped_threads(), Some(1));
        assert_eq!(active_rayon_threads(), 1);
        assert!(!should_parallelize(usize::MAX, 1));
    }
    assert_eq!(current_scoped_threads(), None);

    let caller = std::thread::current().id();
    let (inner_tid, inner_active, total) = run_with_threads(Some(1), || {
        (
            std::thread::current().id(),
            active_rayon_threads(),
            (1..=64).sum::<usize>(),
        )
    });
    assert_eq!(inner_tid, caller);
    assert_eq!(inner_active, 1);
    assert_eq!(total, 64 * 65 / 2);

    let par_sum = run_with_threads(Some(2), || {
        assert_eq!(active_rayon_threads(), 2);
        (1..=128usize).into_par_iter().sum::<usize>()
    });
    assert_eq!(par_sum, 128 * 129 / 2);
    assert_eq!(current_scoped_threads(), None);

    // Panic inside scoped execution restores outer thread-local state.
    let panic_res = std::panic::catch_unwind(|| {
        run_with_threads(Some(3), || {
            panic!("intentional unwind check");
        });
    });
    assert!(panic_res.is_err());
    assert_eq!(current_scoped_threads(), None);

    clear_pool_cache();
    for n in 2..=(DEFAULT_POOL_CACHE_CAPACITY + 4) {
        let seen = run_with_threads(Some(n), active_rayon_threads);
        assert_eq!(seen, n);
    }
    assert!(cached_pool_count() <= DEFAULT_POOL_CACHE_CAPACITY);
    clear_pool_cache();
    assert_eq!(cached_pool_count(), 0);
}

#[test]
fn cooperative_host_lease_tracks_active_and_prunes_stale_entries() {
    let dir = tempfile::tempdir().expect("tempdir creation must succeed");
    let mut lease_a = CooperativeHostLease::acquire(2 * GIB, 4, Some(dir.path()))
        .expect("lease acquire must succeed");
    assert!(lease_a.is_active());
    assert_eq!(lease_a.reserved_bytes(), 2 * GIB);
    assert_eq!(lease_a.reserved_cpus(), 4);

    // Create an unlocked stale lockfile simulating a crashed process, plus an
    // in-flight hidden staging file that ledger scans must ignore.
    let stale_path = dir
        .path()
        .join("lease.999999.1048576.2.deadbeef01234567.lock");
    std::fs::write(&stale_path, "pid=999999\n").expect("stale write must succeed");
    #[cfg(not(unix))]
    {
        // On non-Unix targets stale pruning enforces a 5s modification-age grace period;
        // verify a fresh unlocked file is preserved, then backdate mtime to exercise pruning.
        let fresh_snap =
            read_cooperative_ledger(Some(dir.path()), None).expect("fresh ledger read");
        assert_eq!(fresh_snap.cleaned_stale, 0);
        assert!(stale_path.exists());
        let stale_file = std::fs::OpenOptions::new()
            .write(true)
            .open(&stale_path)
            .expect("open stale file");
        let past = std::time::SystemTime::now() - std::time::Duration::from_secs(10);
        stale_file
            .set_modified(past)
            .expect("set_modified must succeed");
    }
    let staging_path = dir.path().join(".tmp.999999.deadbeef01234567.lock");
    std::fs::write(&staging_path, "").expect("staging write must succeed");

    let snap = read_cooperative_ledger(Some(dir.path()), None).expect("ledger read must succeed");
    assert_eq!(snap.active_leases, 1);
    assert_eq!(snap.reserved_bytes, 2 * GIB);
    assert_eq!(snap.reserved_cpus, 4);
    assert_eq!(snap.cleaned_stale, 1);
    assert!(!stale_path.exists());
    assert!(staging_path.exists());

    // Default Unix ledger directory is scoped per effective UID.
    #[cfg(unix)]
    {
        let default_dir = netcdf_planner::default_cooperative_ledger_dir(None);
        let name = default_dir
            .file_name()
            .and_then(|s| s.to_str())
            .expect("default ledger dir name must be UTF-8");
        assert!(name.starts_with("netcdfrust_resource_leases_v1_"));
        assert!(name["netcdfrust_resource_leases_v1_".len()..]
            .bytes()
            .all(|b| b.is_ascii_digit()));
    }

    let excluded = read_cooperative_ledger(Some(dir.path()), Some(lease_a.path()))
        .expect("excluded ledger read must succeed");
    assert_eq!(excluded.active_leases, 0);

    // Worker pool subtracts active lease RAM and CPUs.
    let mem = synthetic_mem(128, 64, 16, 8);
    let mut req = WorkerPoolRequest::default();
    req.mem_override = Some(&mem);
    req.max_workers = Some(8);
    req.threads_per_worker = Some(2);
    req.ledger = Some(&snap);
    req.clamp_low_ram = false;
    let plan = plan_worker_pool(&req).expect("worker plan must succeed");
    assert_eq!(plan.ledger_reserved_bytes, 2 * GIB);
    assert_eq!(plan.ledger_reserved_cpus, 4);
    assert!(plan.num_workers * plan.rayon_threads_per_worker <= 12);

    lease_a.release();
    assert!(!lease_a.is_active());
    let after = read_cooperative_ledger(Some(dir.path()), None).expect("post-release read");
    assert_eq!(after.active_leases, 0);
}

#[test]
fn chunk_consolidation_and_wavefront_planning_cover_nd_shapes() {
    let consolidated = consolidate_chunks(
        &[100, 32, 64],
        &[5, 8, 16],
        4,
        u128::from(2 * MIB),
        Some(&[2, 1, 0]),
        Some(&[false, true, false]),
    )
    .expect("consolidation must succeed");
    assert_eq!(consolidated[1], 8);
    assert_eq!(consolidated[2], 64);
    assert_eq!(consolidated[0] % 5, 0);

    let rechunk = multistage_rechunking_plan(
        &[64, 128, 128],
        &[1, 128, 128],
        &[64, 16, 16],
        8,
        u128::from(2 * MIB),
    )
    .expect("rechunk plan must succeed");
    assert!(!rechunk.stages.is_empty());
    assert!(rechunk.peak_working_set_bytes <= u128::from(2 * MIB));

    // Small array stays in memory under Auto and streams under Always.
    let mem = synthetic_mem(128, 64, 16, 8);
    let mut small = WavefrontRequest::new(&[10, 20, 30], 4);
    small.mem_override = Some(&mem);
    small.auto_stream = AutoStreamMode::Auto;
    let in_mem = plan_streaming_wavefront(&small).expect("auto plan");
    assert!(!in_mem.should_stream);
    assert_eq!(in_mem.strategy, WavefrontStrategy::InMemory);

    small.auto_stream = AutoStreamMode::Always;
    small.source_chunks = Some(&[2, 10, 15]);
    small.unlimited_axis = Some(0);
    let forced = plan_streaming_wavefront(&small).expect("always plan");
    assert!(forced.should_stream);
    assert_eq!(forced.strategy, WavefrontStrategy::SinglePassWavefront);

    // Oversized aligned quantum falls back to multi-stage rechunking.
    let mut tight = WavefrontRequest::new(&[64, 256, 256], 8);
    tight.mem_override = Some(&mem);
    tight.max_mem_bytes = Some(u128::from(2 * MIB));
    tight.source_chunks = Some(&[1, 256, 256]);
    tight.target_chunks = Some(&[64, 32, 32]);
    let multi = plan_streaming_wavefront(&tight).expect("multistage plan");
    assert_eq!(multi.strategy, WavefrontStrategy::MultiStageRechunk);
    assert!(!multi.temp_stages.is_empty());

    // Low-RAM worker pool clamp guards.
    let low_mem = synthetic_mem(16, 3, 8, 4);
    let mut pool_req = WorkerPoolRequest::default();
    pool_req.mem_override = Some(&low_mem);
    pool_req.max_workers = Some(4);
    pool_req.prefetch_buffers = 4;
    pool_req.clamp_low_ram = true;
    let low_plan = plan_worker_pool(&pool_req).expect("low ram worker plan");
    assert_eq!(low_plan.num_workers, 1);
    assert_eq!(low_plan.prefetch_buffers, 1);
    assert!(low_plan.low_ram_clamped);
    assert_eq!(
        low_plan
            .env_recommendations
            .get("OMP_NUM_THREADS")
            .map(String::as_str),
        Some("1")
    );
}

#[test]
fn rss_governor_shrinks_under_pressure_and_coalesces_with_headroom() {
    let mem = synthetic_mem(128, 64, 16, 8);
    let mut req = WavefrontRequest::new(&[64, 128, 128], 8);
    req.mem_override = Some(&mem);
    req.max_mem_bytes = Some(u128::from(64 * MIB));
    req.source_chunks = Some(&[4, 128, 128]);
    let plan = plan_streaming_wavefront(&req).expect("wavefront plan");

    let gov = LiveRssGovernor::from_plan(
        &plan,
        vec![4, 128, 128],
        vec![64, 128, 128],
        true,
        PlannerPolicy::default(),
    )
    .expect("governor init");

    // High RSS delta shrinks outermost aligned axis.
    let shrunk = gov
        .observe_and_adjust(
            &[16, 128, 128],
            256 * MIB + 58 * MIB,
            64 * GIB,
            u128::from(16 * MIB),
        )
        .expect("shrink step");
    assert_eq!(shrunk.action, BatchAction::Shrink);
    assert_eq!(shrunk.next_batch, vec![8, 128, 128]);

    // Low RSS delta coalesces upward within budget and Pareto cap.
    let grown = gov
        .observe_and_adjust(
            &[4, 128, 128],
            256 * MIB + MIB,
            64 * GIB,
            u128::from(4 * MIB),
        )
        .expect("grow step");
    assert_eq!(grown.action, BatchAction::Coalesce);
    assert_eq!(grown.next_batch, vec![8, 128, 128]);

    // Generic single-axis adjustment shrinks and respects chunk alignment.
    let axis_adj = adjust_single_axis_window(
        8,
        64,
        Some(4),
        100 * MIB,
        190 * MIB,
        GIB,
        u128::from(100 * MIB),
        2 * MIB,
        1,
        true,
        &PlannerPolicy::default(),
    )
    .expect("axis adjust");
    assert_eq!(axis_adj.action, BatchAction::Shrink);
    assert_eq!(axis_adj.next_window, 4);

    // Direct call with empty dims returns Hold.
    let empty_ctx = netcdf_planner::BatchWindowContext {
        align_chunks: &[],
        domain_shape: &[],
        baseline_rss_bytes: 0,
        budget_bytes: u128::from(MIB),
        pareto_cap_bytes: None,
        allow_coalesce: true,
        num_workers: 1,
        extra_private_bytes: 0,
        shared_mmap_bytes: 0,
        policy: PlannerPolicy::default(),
    };
    let hold = adjust_batch_window(&[], 0, GIB, 0, &empty_ctx).expect("empty hold");
    assert_eq!(hold.action, BatchAction::Hold);
}

#[test]
fn progress_helpers_and_atomic_line_formatting() {
    assert_eq!(ProgressMode::parse("LINE").unwrap(), ProgressMode::Line);
    assert!(ProgressMode::parse("bogus").is_err());

    let mut noop = NoopProgressReporter;
    assert!(!noop.is_enabled());
    let snap = ProgressSnapshot {
        items_done: 5,
        items_total: Some(10),
        raw_bytes: 10 * MIB,
        encoded_bytes: 5 * MIB,
        elapsed_s: 2.0,
        done: false,
    };
    noop.report(&snap);
    noop.finish(&snap);

    assert_eq!(
        compact_target_name("/a/b/short.nc").as_deref(),
        Some("short.nc")
    );
    let compacted = compact_target_name("/a/b/extremely_long_reanalysis_archive_name.nc")
        .expect("compacted name");
    assert!(compacted.len() <= 24);
    assert!(compacted.starts_with("..."));
    assert_eq!(format_iec_bytes(512), "512 B");
    assert_eq!(format_iec_bytes(2 * MIB), "2.0 MiB");
    assert_eq!(format_duration(125.0), "02:05");
    assert_eq!(format_duration(3_661.0), "01:01:01");

    let reporter = StderrProgressReporter::with_mode_options(
        "read",
        "zlib",
        Some(10),
        EffectiveMode::Off,
        Some("3".to_string()),
        Some("/tmp/sample_dataset_file_with_long_name.nc"),
        false,
        false,
    );
    assert_eq!(reporter.effective_mode(), EffectiveMode::Off);
    let line = reporter.format_line(&snap);
    assert!(line.contains("[rank 3]"));
    assert!(line.contains("5/10 (50.0%)"));
    assert!(line.contains("2.00x"));
    assert!(line.len() < 512);

    let counter = AtomicUsize::new(0);
    struct CountingReporter<'a>(&'a AtomicUsize);
    impl ProgressReporter for CountingReporter<'_> {
        fn report(&mut self, _snapshot: &ProgressSnapshot) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        fn finish(&mut self, _snapshot: &ProgressSnapshot) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let started = Instant::now();
    let mut counting = CountingReporter(&counter);
    counting.report(&snap);
    counting.finish(&ProgressSnapshot {
        done: true,
        elapsed_s: started.elapsed().as_secs_f64(),
        ..snap
    });
    assert_eq!(counter.load(Ordering::Relaxed), 2);
}
