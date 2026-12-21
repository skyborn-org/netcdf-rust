//! Unit tests for `PlannedSession`, `ResourceBudget`, `MultiFilePlan`,
//! cooperative lease exclusion, descriptor/cache amortization, and telemetry.

use std::sync::atomic::{AtomicUsize, Ordering};

use netcdf_planner::{
    parse_proc_self_limits_nofile, read_cooperative_ledger, AutoStreamMode, CooperativeHostLease,
    MultiFileRequest, PlannedSession, PlannerPolicy, ResourceBudget, SystemMemoryInfo,
};
use rayon::prelude::*;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

fn synthetic_mem(total_gib: u64, avail_gib: u64, cpus: usize, rss_mib: u64) -> SystemMemoryInfo {
    SystemMemoryInfo {
        total_bytes: total_gib * GIB,
        available_bytes: avail_gib * GIB,
        process_rss_bytes: rss_mib * MIB,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: cpus,
        allocation_cpus: cpus,
        physical_cpus: cpus,
        numa_nodes: 2,
        compressed_bytes: None,
        probe_source: "synthetic".to_string(),
    }
}

#[test]
fn parses_proc_self_limits_nofile_values() {
    let finite = "\
Limit                     Soft Limit           Hard Limit           Units
Max cpu time              unlimited            unlimited            seconds
Max open files            1024                 4096                 files
";
    assert_eq!(parse_proc_self_limits_nofile(finite), Some(1024));

    let unlimited = "Max open files            unlimited            unlimited            files\n";
    assert_eq!(parse_proc_self_limits_nofile(unlimited), None);
    assert_eq!(parse_proc_self_limits_nofile("unrelated text\n"), None);
}

#[test]
fn rejects_invalid_budget_and_policy_settings() {
    let bad_budget = ResourceBudget {
        num_threads: Some(0),
        ..Default::default()
    };
    assert!(
        PlannedSession::with_overrides(bad_budget, synthetic_mem(8, 6, 8, 64), Some(8), None)
            .is_err()
    );

    let mut bad_policy = PlannerPolicy::default();
    bad_policy.default_scan_io_workers = 0;
    assert!(bad_policy.validate().is_err());

    bad_policy.default_scan_io_workers = 4;
    bad_policy.mf_target_chunk_bytes = 0;
    assert!(bad_policy.validate().is_err());
}

#[test]
fn prevents_nested_thread_oversubscription_with_outer_workers_and_leases() {
    let dir = tempfile::tempdir().unwrap();
    let peer_lease = CooperativeHostLease::acquire(512 * MIB, 4, Some(dir.path())).unwrap();
    let snap = read_cooperative_ledger(Some(dir.path()), None).unwrap();
    assert_eq!(snap.reserved_cpus, 4);

    let budget = ResourceBudget {
        max_mem_bytes: Some(u128::from(2 * GIB)),
        ledger_dir: Some(dir.path().to_path_buf()),
        ..Default::default()
    };
    let session = PlannedSession::with_overrides(
        budget,
        synthetic_mem(16, 12, 12, 128),
        Some(12),
        Some(snap),
    )
    .unwrap();
    // 12 allocation CPUs minus 4 reserved by peer lease => 8 budget CPUs.
    assert_eq!(session.budget_cpus(), 8);

    // Self-lease must not be double-counted on refresh_state.
    session
        .acquire_lease(256 * MIB, 2, Some(dir.path()))
        .unwrap();
    session.refresh_state();
    assert_eq!(session.budget_cpus(), 8);
    drop(peer_lease);

    let mut req = MultiFileRequest::new(16, 64 * MIB as usize, 521);
    req.outer_workers = Some(2);
    let plan = session.plan_multifile(&req).unwrap();
    assert_eq!(plan.budget_cpus, 8);
    assert_eq!(plan.outer_workers, 2);
    assert!(plan.outer_workers * plan.file_workers * plan.inner_rayon_threads <= plan.budget_cpus);
    assert!(!plan.oversubscribed);

    // When outer_workers alone exceeds budget_cpus, clamp inner pools to (1, 1) and warn.
    req.outer_workers = Some(16);
    let clamped = session.plan_multifile(&req).unwrap();
    assert_eq!(clamped.file_workers, 1);
    assert_eq!(clamped.inner_rayon_threads, 1);
    assert!(clamped.oversubscribed);
    assert!(!clamped.warnings.is_empty());
}

#[test]
fn bounds_descriptors_amortizes_chunk_cache_and_isolates_scan_io() {
    let budget = ResourceBudget {
        max_mem_bytes: Some(u128::from(64 * MIB)),
        ..Default::default()
    };
    let session =
        PlannedSession::with_overrides(budget, synthetic_mem(32, 24, 64, 128), Some(64), None)
            .unwrap();
    let mut req = MultiFileRequest::new(500, 64 * MIB as usize, 521);
    req.rlimit_nofile = Some(64);
    let plan = session.plan_multifile(&req).unwrap();

    // Soft RLIMIT_NOFILE=64 => safe cap is 32 handles.
    assert_eq!(plan.max_open_files, 32);
    assert!(plan.per_file_chunk_cache_bytes * plan.max_open_files <= plan.total_chunk_cache_bytes);
    assert!(plan.total_chunk_cache_bytes <= 16 * MIB as usize);
    // Shared-storage metadata-storm cap isolates scan workers from 64 CPUs.
    assert_eq!(
        plan.scan_workers,
        PlannerPolicy::default().default_scan_io_workers
    );

    req.scan_io_cap = Some(3);
    req.max_open_files = Some(10);
    let narrow = session.plan_multifile(&req).unwrap();
    assert_eq!(narrow.scan_workers, 3);
    assert_eq!(narrow.max_open_files, 10);
    assert_eq!(
        narrow.per_file_chunk_cache_bytes,
        narrow.total_chunk_cache_bytes / 10
    );
}

#[test]
fn consolidates_concat_chunks_while_locking_spatial_axes() {
    let budget = ResourceBudget {
        max_mem_bytes: Some(u128::from(256 * MIB)),
        ..Default::default()
    };
    let session =
        PlannedSession::with_overrides(budget, synthetic_mem(32, 24, 8, 128), Some(8), None)
            .unwrap();
    // 100 single-timestep files with on-disk spatial chunks (4, 6) of f32 (4 bytes).
    let consolidated = session
        .plan_mf_chunks(&[100, 8, 12], &[1, 4, 6], 4, 0, Some(960))
        .unwrap();
    assert_eq!(consolidated[1], 4);
    assert_eq!(consolidated[2], 6);
    assert_eq!(consolidated[0], 10);
    assert!(consolidated[0] * consolidated[1] * consolidated[2] * 4 <= 960);
}

#[test]
fn tracks_governor_adjustments_open_limits_and_scoped_rayon_threads() {
    let budget = ResourceBudget {
        max_mem_bytes: Some(u128::from(16 * MIB)),
        num_threads: Some(2),
        auto_stream: AutoStreamMode::Always,
        ..Default::default()
    };
    let session =
        PlannedSession::with_overrides(budget, synthetic_mem(8, 4, 8, 64), Some(8), None).unwrap();
    assert_eq!(session.budget_cpus(), 2);

    let limits = session.open_limits(u64::MAX, 256 * MIB, 64 * MIB);
    assert_eq!(limits.max_read_bytes, 8 * MIB);
    assert_eq!(limits.max_chunk_bytes, 4 * MIB);

    let gov = session.multifile_governor(32, MIB as u128, true).unwrap();
    let shrunk = session
        .observe_batch(&gov, &[8], 64 * MIB + 15 * MIB, 4 * GIB, 8 * MIB as u128)
        .unwrap();
    assert_eq!(shrunk.action.as_str(), "shrink");
    assert!(shrunk.next_batch[0] < 8);

    let grown = session
        .observe_batch(&gov, &[1], 64 * MIB, 4 * GIB, MIB as u128)
        .unwrap();
    assert_eq!(grown.action.as_str(), "coalesce");
    assert!(grown.next_batch[0] > 1);

    let tel = session.telemetry();
    assert_eq!(tel.open_calls, 1);
    assert_eq!(tel.rss_shrink_events, 1);
    assert_eq!(tel.rss_coalesce_events, 1);
    assert_eq!(tel.peak_observed_rss_bytes, 79 * MIB);

    assert!(session.write_size_check());

    let seen_threads = AtomicUsize::new(0);
    session.execute(Some(8), || {
        let local = rayon::current_num_threads();
        seen_threads.store(local, Ordering::SeqCst);
        let sum: usize = (0..32).into_par_iter().sum();
        assert_eq!(sum, 496);
    });
    assert!(seen_threads.load(Ordering::SeqCst) <= 2);
}

#[test]
fn wavefront_and_multifile_respect_net_ledger_ram_cap_and_nofile_policy() {
    let dir = tempfile::tempdir().unwrap();
    let peer = CooperativeHostLease::acquire(64 * MIB, 6, Some(dir.path())).unwrap();
    let snap = read_cooperative_ledger(Some(dir.path()), None).unwrap();
    assert_eq!(snap.reserved_cpus, 6);

    let mut policy = PlannerPolicy {
        nofile_headroom_divisor: 0,
        ..PlannerPolicy::default()
    };
    assert!(policy.validate().is_err());
    policy.nofile_headroom_divisor = 4;

    let session = PlannedSession::with_overrides(
        ResourceBudget {
            ledger_dir: Some(dir.path().to_path_buf()),
            policy,
            ..Default::default()
        },
        synthetic_mem(16, 1, 16, 64),
        Some(16),
        Some(snap),
    )
    .unwrap();
    assert_eq!(session.budget_cpus(), 10);

    // 16 allocation CPUs minus 6 peer-lease CPUs must yield 10 threads (not 4).
    let wf = session
        .plan_wavefront(&[100, 100], 8, None, None, 1, None, None, None)
        .unwrap();
    assert_eq!(wf.threads_per_worker, 10);

    // With max_mem unset and available_bytes = 1 GiB, open_chunk_fraction (0.25)
    // clamps total_chunk_cache_bytes to 256 MiB even when requesting 512 MiB.
    let mut mf_req = MultiFileRequest::new(100, 512 * MIB as usize, 521);
    mf_req.rlimit_nofile = Some(80);
    let mf = session.plan_multifile(&mf_req).unwrap();
    assert_eq!(mf.max_open_files, 20);
    assert_eq!(mf.total_chunk_cache_bytes, 256 * MIB as usize);
    assert_eq!(session.telemetry().max_chunk_bytes_cap, 256 * MIB);

    // acquire_lease refreshes telemetry excluding own lease; dropping ledger dir clears stale snapshot.
    session
        .acquire_lease(128 * MIB, 2, Some(dir.path()))
        .unwrap();
    assert_eq!(session.telemetry().ledger_reserved_cpus, 6);
    drop(peer);
    session.release_lease();
    drop(dir);
    session.refresh_state();
    assert_eq!(session.telemetry().ledger_reserved_cpus, 0);
    assert_eq!(session.budget_cpus(), 16);

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.execute(Some(0), || ());
    }));
    assert!(panicked.is_err());
}

trait WriteCapHelper {
    fn write_size_check(&self) -> bool;
}

impl WriteCapHelper for PlannedSession {
    fn write_size_check(&self) -> bool {
        let cap = self.bounded_write_batch_bytes();
        cap > 0 && cap <= self.budget_bytes() && self.bounded_write_batch_chunks(MIB as usize) >= 1
    }
}

#[test]
fn io_concurrency_and_prefetch_bytes_validation_precedence_and_auto_detect() {
    let bad_policy = PlannerPolicy {
        default_io_concurrency: Some(0),
        ..PlannerPolicy::default()
    };
    assert!(bad_policy.validate().is_err());

    let bad_rot = PlannerPolicy {
        rotational_io_concurrency: 0,
        ..PlannerPolicy::default()
    };
    assert!(bad_rot.validate().is_err());

    let bad_prefetch = PlannerPolicy {
        default_io_prefetch_bytes: 0,
        ..PlannerPolicy::default()
    };
    assert!(bad_prefetch.validate().is_err());

    let bad_budget = ResourceBudget {
        io_concurrency: Some(0),
        ..Default::default()
    };
    assert!(bad_budget.validate().is_err());

    let bad_budget_pf = ResourceBudget {
        io_prefetch_bytes: Some(0),
        ..Default::default()
    };
    assert!(bad_budget_pf.validate().is_err());

    let session = PlannedSession::with_overrides(
        ResourceBudget {
            max_mem_bytes: Some(u128::from(32 * MIB)),
            num_threads: Some(8),
            io_concurrency: Some(2),
            io_prefetch_bytes: Some(4 * MIB as usize),
            ..Default::default()
        },
        synthetic_mem(16, 12, 8, 64),
        Some(8),
        None,
    )
    .unwrap();
    let mut req = MultiFileRequest::new(16, 8 * MIB as usize, 128);
    let from_budget = session.plan_multifile(&req).unwrap();
    assert_eq!(from_budget.io_concurrency, Some(2));
    assert_eq!(from_budget.scan_workers, 2);
    assert_eq!(from_budget.io_prefetch_bytes, 4 * MIB as usize);

    // Explicit request always overrides budget, and tight prefetch cap is honored.
    req.io_concurrency = Some(1);
    req.io_prefetch_bytes = Some(64 * 1024);
    let explicit = session.plan_multifile(&req).unwrap();
    assert_eq!(explicit.io_concurrency, Some(1));
    assert_eq!(explicit.scan_workers, 1);
    assert_eq!(explicit.io_prefetch_bytes, 64 * 1024);

    // Auto mode detects rotational HDD -> caps to rotational_io_concurrency (1),
    // while non-rotational SSD/NVMe stays on the fast coupled path (None).
    let auto_session = PlannedSession::with_overrides(
        ResourceBudget {
            max_mem_bytes: Some(u128::from(16 * MIB)),
            num_threads: Some(8),
            ..Default::default()
        },
        synthetic_mem(16, 12, 8, 64),
        Some(8),
        None,
    )
    .unwrap();
    let mut hdd_req = MultiFileRequest::new(12, 4 * MIB as usize, 64);
    hdd_req.storage_is_rotational = Some(true);
    let hdd_plan = auto_session.plan_multifile(&hdd_req).unwrap();
    assert_eq!(hdd_plan.io_concurrency, Some(1));
    assert_eq!(hdd_plan.scan_workers, 1);
    // Default 64 MiB prefetch is clamped to 25% of session budget (16 MiB / 4 = 4 MiB).
    assert_eq!(hdd_plan.io_prefetch_bytes, 4 * MIB as usize);

    let mut nvme_req = MultiFileRequest::new(12, 4 * MIB as usize, 64);
    nvme_req.storage_is_rotational = Some(false);
    let nvme_plan = auto_session.plan_multifile(&nvme_req).unwrap();
    assert_eq!(nvme_plan.io_concurrency, None);
    assert_eq!(
        nvme_plan.storage_medium,
        io_guard::StorageMedium::SolidState
    );
    assert_eq!(
        nvme_plan.scan_workers,
        PlannerPolicy::default().default_scan_io_workers
    );
}

#[test]
fn offline_storage_policy_modes_serialize_warn_or_fail_fast() {
    use netcdf_planner::OfflineStoragePolicy;

    let make_session = |offline_policy: OfflineStoragePolicy, tape_conc: usize| {
        PlannedSession::with_overrides(
            ResourceBudget {
                max_mem_bytes: Some(u128::from(512 * MIB)),
                num_threads: Some(8),
                policy: PlannerPolicy {
                    offline_storage_policy: offline_policy,
                    tape_io_concurrency: tape_conc,
                    ..PlannerPolicy::default()
                },
                ..Default::default()
            },
            synthetic_mem(512, 512, 8, 64),
            Some(8),
            None,
        )
        .unwrap()
    };

    let mut tape_req = MultiFileRequest::new(16, 4 * MIB as usize, 64);
    tape_req.storage_medium = Some(io_guard::StorageMedium::TapeOrOffline);
    tape_req.io_concurrency = Some(4);

    let seq_plan = make_session(OfflineStoragePolicy::Sequential, 1)
        .plan_multifile(&tape_req)
        .unwrap();
    assert_eq!(
        seq_plan.storage_medium,
        io_guard::StorageMedium::TapeOrOffline
    );
    assert_eq!(seq_plan.scan_workers, 1);
    assert_eq!(seq_plan.io_concurrency, Some(1));
    assert!(seq_plan.io_prefetch_bytes <= 1024 * 1024);
    assert!(seq_plan.warnings.is_empty());

    let warn_plan = make_session(OfflineStoragePolicy::WarnSequential, 2)
        .plan_multifile(&tape_req)
        .unwrap();
    assert_eq!(warn_plan.scan_workers, 1);
    assert_eq!(warn_plan.io_concurrency, Some(2));
    assert!(warn_plan
        .warnings
        .iter()
        .any(|w| w.contains("tape/offline")));

    let err = make_session(OfflineStoragePolicy::FailFast, 1)
        .plan_multifile(&tape_req)
        .unwrap_err();
    assert!(err.to_string().contains("fail_fast"));

    // Invalid tape_io_concurrency == 0 is rejected.
    assert!(PlannerPolicy {
        tape_io_concurrency: 0,
        ..PlannerPolicy::default()
    }
    .validate()
    .is_err());
}
