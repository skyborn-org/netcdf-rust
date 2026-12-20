//! Tests for NetCDF reader cache config, chunk manifest forwarding, and session guards.

#[cfg(feature = "planner")]
#[test]
fn session_open_clamps_read_limits_and_reads_values() {
    use netcdf_planner::{PlannedSession, ResourceBudget, SystemMemoryInfo};
    use netcdf_reader::{NcFile, NcOpenOptions};

    let mut path = std::env::temp_dir();
    path.push(format!("nc_session_reader_{}.nc", std::process::id()));
    let raw = build_classic_fixture(32);
    std::fs::write(&path, &raw).unwrap();

    let mem = SystemMemoryInfo {
        total_bytes: 1024 * 1024,
        available_bytes: 1024 * 1024,
        process_rss_bytes: 64 * 1024,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: 4,
        allocation_cpus: 4,
        physical_cpus: 4,
        numa_nodes: 1,
        compressed_bytes: None,
        probe_source: "synthetic".to_string(),
    };
    let tight = PlannedSession::with_overrides(
        ResourceBudget {
            max_mem_bytes: Some(64),
            num_threads: Some(2),
            ..Default::default()
        },
        mem.clone(),
        Some(4),
        None,
    )
    .unwrap();
    let tight_file = NcFile::open_with_session(&path, NcOpenOptions::default(), &tight).unwrap();
    assert!(tight_file
        .read_variable_with_session::<f32>("v", &tight)
        .is_err());

    let roomy = PlannedSession::with_overrides(
        ResourceBudget {
            max_mem_bytes: Some(256 * 1024),
            num_threads: Some(2),
            ..Default::default()
        },
        mem,
        Some(4),
        None,
    )
    .unwrap();
    let ok_file = NcFile::open_with_session(&path, NcOpenOptions::default(), &roomy).unwrap();
    let arr = ok_file
        .read_variable_with_session::<f32>("v", &roomy)
        .unwrap();
    assert_eq!(arr.len(), 32);
    assert_eq!(roomy.telemetry().open_calls, 1);

    let _ = std::fs::remove_file(&path);
}

#[cfg(feature = "netcdf4")]
#[test]
fn classic_file_reports_no_chunk_cache_or_manifest() {
    use netcdf_reader::NcFile;

    let raw = build_classic_fixture(8);
    let file = NcFile::from_bytes(&raw).unwrap();
    assert!(file.chunk_cache_config().is_none());
    assert!(file.set_chunk_cache(1024, 17, 0.5).is_err());
    assert!(file.chunk_manifest("v").unwrap().is_none());
    assert!(file.chunk_manifests().unwrap().is_empty());
}

fn build_classic_fixture(len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"CDF\x01");
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&10u32.to_be_bytes()); // NC_DIMENSION
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(b"x\0\0\0");
    out.extend_from_slice(&(len as u32).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // ABSENT attrs
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&11u32.to_be_bytes()); // NC_VARIABLE
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(b"v\0\0\0");
    out.extend_from_slice(&1u32.to_be_bytes()); // rank 1
    out.extend_from_slice(&0u32.to_be_bytes()); // dim 0
    out.extend_from_slice(&0u32.to_be_bytes()); // ABSENT var attrs
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
    let vsize = (len * 4) as u32;
    out.extend_from_slice(&vsize.to_be_bytes());
    let begin = (out.len() + 4) as u32;
    out.extend_from_slice(&begin.to_be_bytes());
    for i in 0..len {
        out.extend_from_slice(&(i as f32).to_be_bytes());
    }
    out
}
