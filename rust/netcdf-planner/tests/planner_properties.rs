//! Property-based invariant checks for chunk consolidation, N-D wavefront
//! planning, open-limit clamping, RSS window adjustment, and sysfs parsing.

use netcdf_planner::{
    adjust_batch_window, allocation_parallelism_full, clamp_open_limits, consolidate_chunks,
    multistage_rechunking_plan, parse_sysfs_id_list, plan_streaming_wavefront, AutoStreamMode,
    BatchWindowContext, PlannerPolicy, SystemMemoryInfo, WavefrontRequest,
};
use proptest::prelude::*;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

fn synth_mem(avail_bytes: u64, cpus: usize) -> SystemMemoryInfo {
    SystemMemoryInfo {
        total_bytes: avail_bytes.saturating_mul(2).max(1),
        available_bytes: avail_bytes.max(1),
        process_rss_bytes: 0,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: cpus.max(1),
        allocation_cpus: cpus.max(1),
        physical_cpus: cpus.max(1),
        numa_nodes: 1,
        compressed_bytes: None,
        probe_source: "synthetic".to_string(),
    }
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn consolidation_stays_within_shape_and_preserves_multiples(
        shape in prop::collection::vec(1u64..=128, 1..=5),
        raw_base in prop::collection::vec(1u64..=32, 1..=5),
        itemsize in 1u64..=16,
        budget in 1u128..=(64 * 1024 * 1024u128),
    ) {
        let ndim = shape.len().min(raw_base.len());
        let s = &shape[..ndim];
        let b: Vec<u64> = s.iter().zip(&raw_base[..ndim]).map(|(&d, &c)| c.min(d)).collect();
        let out = consolidate_chunks(s, &b, itemsize, budget, None, None).expect("valid inputs");
        prop_assert_eq!(out.len(), ndim);
        let base_bytes = b.iter().fold(u128::from(itemsize), |acc, &d| acc.saturating_mul(u128::from(d)));
        let out_bytes = out.iter().fold(u128::from(itemsize), |acc, &d| acc.saturating_mul(u128::from(d)));
        for i in 0..ndim {
            prop_assert!(out[i] >= b[i] && out[i] <= s[i]);
            prop_assert!(out[i] == s[i] || out[i] % b[i] == 0);
        }
        if base_bytes <= budget {
            prop_assert!(out_bytes <= budget);
        }
    }

    #[test]
    fn multistage_rechunk_returns_bounded_stages(
        shape in prop::collection::vec(1u64..=64, 1..=4),
        src in prop::collection::vec(1u64..=32, 1..=4),
        tgt in prop::collection::vec(1u64..=32, 1..=4),
        itemsize in 1u64..=8,
        max_mem in 1u128..=(16 * 1024 * 1024u128),
    ) {
        let ndim = shape.len().min(src.len()).min(tgt.len());
        let s = &shape[..ndim];
        let plan = multistage_rechunking_plan(s, &src[..ndim], &tgt[..ndim], itemsize, max_mem)
            .expect("valid rechunk request");
        prop_assert!(!plan.stages.is_empty());
        for st in &plan.stages {
            prop_assert_eq!(st.read_chunks.len(), ndim);
            prop_assert_eq!(st.write_chunks.len(), ndim);
            for i in 0..ndim {
                prop_assert!(st.read_chunks[i] >= 1 && st.read_chunks[i] <= s[i]);
                prop_assert!(st.write_chunks[i] >= 1 && st.write_chunks[i] <= s[i]);
            }
        }
    }

    #[test]
    fn wavefront_plan_respects_mode_and_domain_bounds(
        shape in prop::collection::vec(1u64..=64, 1..=4),
        itemsize in 1u64..=16,
        avail in 1024u64..=(256 * 1024 * 1024u64),
        mode_idx in 0u8..3,
    ) {
        let mem = synth_mem(avail, 4);
        let mode = match mode_idx {
            0 => AutoStreamMode::Auto,
            1 => AutoStreamMode::Always,
            _ => AutoStreamMode::Never,
        };
        let mut req = WavefrontRequest::new(&shape, itemsize);
        req.mem_override = Some(&mem);
        req.auto_stream = mode;
        let plan = plan_streaming_wavefront(&req).expect("valid wavefront request");
        prop_assert_eq!(plan.window_shape.len(), shape.len());
        for i in 0..shape.len() {
            prop_assert!(plan.window_shape[i] >= 1 && plan.window_shape[i] <= shape[i]);
        }
        match mode {
            AutoStreamMode::Always => prop_assert!(plan.should_stream),
            AutoStreamMode::Never => prop_assert!(!plan.should_stream),
            AutoStreamMode::Auto => {}
        }
    }

    #[test]
    fn adjusted_window_remains_within_domain(
        domain in prop::collection::vec(1u64..=64, 1..=4),
        align_raw in prop::collection::vec(1u64..=16, 1..=4),
        cur_raw in prop::collection::vec(1u64..=64, 1..=4),
        baseline in 0u64..=(64 * 1024 * 1024u64),
        current in 0u64..=(128 * 1024 * 1024u64),
        avail in 1u64..=(256 * 1024 * 1024u64),
        budget in 1u128..=(64 * 1024 * 1024u128),
        est_ws in 0u128..=(64 * 1024 * 1024u128),
        allow_coalesce in any::<bool>(),
    ) {
        let ndim = domain.len().min(align_raw.len()).min(cur_raw.len());
        let d = &domain[..ndim];
        let a: Vec<u64> = d.iter().zip(&align_raw[..ndim]).map(|(&s, &x)| x.min(s)).collect();
        let c: Vec<u64> = d.iter().zip(&cur_raw[..ndim]).map(|(&s, &x)| x.min(s)).collect();
        let ctx = BatchWindowContext {
            align_chunks: &a,
            domain_shape: d,
            baseline_rss_bytes: baseline,
            budget_bytes: budget,
            pareto_cap_bytes: None,
            allow_coalesce,
            num_workers: 1,
            extra_private_bytes: 0,
            shared_mmap_bytes: 0,
            policy: PlannerPolicy::default(),
        };
        let res = adjust_batch_window(&c, current, avail, est_ws, &ctx).expect("valid adjustment");
        prop_assert_eq!(res.next_batch.len(), ndim);
        for i in 0..ndim {
            prop_assert!(res.next_batch[i] >= 1 && res.next_batch[i] <= d[i]);
        }
    }

    #[test]
    fn open_limits_maintain_monotonic_caps(
        avail in 1u64..=(128 * 1024 * 1024 * 1024u64),
        explicit in prop::option::of(1u128..=(128 * 1024 * 1024 * 1024u128)),
        default_read in 1u64..=(16 * 1024 * 1024 * 1024u64),
        default_chunk in 1u64..=(16 * 1024 * 1024 * 1024u64),
        default_header in 1u64..=(1024 * 1024 * 1024u64),
    ) {
        let lim = clamp_open_limits(
            avail,
            explicit,
            default_read,
            default_chunk,
            default_header,
            &PlannerPolicy::default(),
        );
        prop_assert!(lim.max_read_bytes >= 1 && lim.max_read_bytes <= default_read);
        prop_assert!(lim.max_chunk_bytes >= 1 && lim.max_chunk_bytes <= lim.max_read_bytes);
        prop_assert!(lim.max_object_header_bytes >= 1 && lim.max_object_header_bytes <= lim.max_read_bytes);
    }

    #[test]
    fn scheduler_parallelism_never_exceeds_affinity(
        sched in 1usize..=256,
        hw in 1usize..=128,
    ) {
        let raw = sched.to_string();
        let eff = allocation_parallelism_full(
            Some(&raw),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            hw,
        );
        prop_assert!(eff >= 1 && eff <= hw);
    }

    #[test]
    fn sysfs_id_list_matches_disjoint_range_cardinality(
        a_start in 0usize..=16,
        a_len in 1usize..=8,
        gap in 1usize..=8,
        b_len in 1usize..=8,
    ) {
        let a_end = a_start + a_len - 1;
        let b_start = a_end + gap + 1;
        let b_end = b_start + b_len - 1;
        let spec = format!("{a_start}-{a_end},{b_start}-{b_end}");
        prop_assert_eq!(parse_sysfs_id_list(&spec), Some(a_len + b_len));
    }
}
