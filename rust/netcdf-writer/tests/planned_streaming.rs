//! Tests for bounded-group NetCDF-4 chunk writes and session-governed slab streaming.

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_bounded_chunk_streaming_roundtrips_values() {
    use std::io::Cursor;

    use netcdf_reader::NcFile;
    use netcdf_writer::{NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter};

    let mut schema = StreamingNcSchema::new();
    let t = schema.add_dimension("time", 6).unwrap();
    let x = schema.add_dimension("x", 4).unwrap();
    let v = schema.add_variable::<f32>("precip", &[t, x]).unwrap();
    schema.set_variable_chunking(v, vec![1, 4]).unwrap();
    schema.set_variable_deflate(v, Some(2), true).unwrap();

    let mut writer = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        schema,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    let mut chunks = Vec::new();
    let mut expected = Vec::new();
    for ti in 0..6u64 {
        let mut raw = Vec::new();
        for xi in 0..4u64 {
            let val = (ti * 4 + xi) as f32;
            expected.push(val);
            raw.extend_from_slice(&val.to_le_bytes());
        }
        chunks.push((vec![ti, 0], raw));
    }
    let flushed = writer.write_chunks_bytes_bounded(v, &chunks, 32).unwrap();
    assert_eq!(flushed, 3);
    let bytes = writer.finish().unwrap().into_inner();

    let reader = NcFile::from_bytes(&bytes).unwrap();
    let got = reader.read_variable::<f32>("precip").unwrap();
    assert_eq!(got.as_slice().unwrap(), expected.as_slice());
}

#[cfg(feature = "planner")]
#[test]
fn session_governed_slab_streaming_roundtrips_classic_and_nc4() {
    use std::io::Cursor;

    use netcdf_planner::{AutoStreamMode, PlannedSession, ResourceBudget, SystemMemoryInfo};
    use netcdf_reader::NcFile;
    use netcdf_writer::{NcWriteFormat, NcWriteOptions, StreamingNcSchema, StreamingNetcdfWriter};

    let mem = SystemMemoryInfo {
        total_bytes: 1024 * 1024 * 1024,
        available_bytes: 512 * 1024 * 1024,
        process_rss_bytes: 16 * 1024 * 1024,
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
    let budget = ResourceBudget {
        max_mem_bytes: Some(256),
        num_threads: Some(2),
        auto_stream: AutoStreamMode::Always,
        ..Default::default()
    };
    let session = PlannedSession::with_overrides(budget, mem, Some(4), None).unwrap();

    let values: Vec<f32> = (0..(12 * 4)).map(|i| i as f32 * 0.25).collect();
    let mut formats = vec![NcWriteFormat::Classic];
    #[cfg(feature = "netcdf4")]
    formats.push(NcWriteFormat::Nc4);

    for format in formats {
        let mut schema = StreamingNcSchema::new();
        let t = schema.add_dimension("time", 12).unwrap();
        let x = schema.add_dimension("x", 4).unwrap();
        let v = schema.add_variable::<f32>("temp", &[t, x]).unwrap();
        if format == NcWriteFormat::Nc4 {
            schema.set_variable_chunking(v, vec![4, 4]).unwrap();
        }
        let mut writer = StreamingNetcdfWriter::create(
            Cursor::new(Vec::new()),
            schema,
            NcWriteOptions { format },
        )
        .unwrap();
        let windows = writer
            .write_slab_with_session(v, &[0, 0], &[12, 4], &values, &session)
            .unwrap();
        assert!(windows >= 1);
        let bytes = writer.finish().unwrap().into_inner();

        let reader = NcFile::from_bytes(&bytes).unwrap();
        let got = reader.read_variable::<f32>("temp").unwrap();
        assert_eq!(got.as_slice().unwrap(), values.as_slice());
    }
}

#[cfg(all(feature = "netcdf4", feature = "planner"))]
#[test]
fn write_slab_bytes_with_session_contiguous_subslab_big_endian_and_quantize() {
    use std::io::Cursor;

    use netcdf_planner::{AutoStreamMode, PlannedSession, ResourceBudget, SystemMemoryInfo};
    use netcdf_reader::NcFile;
    use netcdf_writer::{
        NcEndianness, NcWriteFormat, NcWriteOptions, QuantizeConfig, QuantizeMode,
        StreamingNcSchema, StreamingNetcdfWriter,
    };

    let mem = SystemMemoryInfo {
        total_bytes: 1024 * 1024 * 1024,
        available_bytes: 512 * 1024 * 1024,
        process_rss_bytes: 16 * 1024 * 1024,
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
    let budget = ResourceBudget {
        max_mem_bytes: Some(256),
        num_threads: Some(2),
        auto_stream: AutoStreamMode::Always,
        ..Default::default()
    };
    let session = PlannedSession::with_overrides(budget, mem, Some(4), None).unwrap();

    let init: Vec<f32> = (0..16).map(|i| 100.0 + (i as f32) * 0.123_456).collect();
    let patch: Vec<f32> = vec![1.234_567, 2.345_678, 3.456_789, 4.567_89];
    let qcfg = QuantizeConfig::new(QuantizeMode::BitRound, 9);

    let make_schema = || {
        let mut s = StreamingNcSchema::new();
        let y = s.add_dimension("y", 4).unwrap();
        let x = s.add_dimension("x", 4).unwrap();
        let v = s.add_variable::<f32>("temp", &[y, x]).unwrap();
        s.set_variable_endianness(v, NcEndianness::Big).unwrap();
        s.set_variable_quantize(v, qcfg.clone()).unwrap();
        (s, v)
    };

    let init_le: Vec<u8> = init.iter().flat_map(|v| v.to_le_bytes()).collect();
    let patch_le: Vec<u8> = patch.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Reference via non-session write_slab.
    let (s_ref, v_ref) = make_schema();
    let mut w_ref = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        s_ref,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    w_ref.write_slab(v_ref, &[0, 0], &[4, 4], &init).unwrap();
    w_ref.write_slab(v_ref, &[1, 1], &[2, 2], &patch).unwrap();
    let b_ref = w_ref.finish().unwrap().into_inner();

    // Subject via write_slab_bytes_with_session.
    let (s_ses, v_ses) = make_schema();
    let mut w_ses = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        s_ses,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    let w0 = w_ses
        .write_slab_bytes_with_session(v_ses, &[0, 0], &[4, 4], &init_le, &session)
        .unwrap();
    assert_eq!(w0, 1);
    let w1 = w_ses
        .write_slab_bytes_with_session(v_ses, &[1, 1], &[2, 2], &patch_le, &session)
        .unwrap();
    assert_eq!(w1, 1);
    // Rank mismatch and inner-axis OOB must return Err without overwriting.
    assert!(w_ses
        .write_slab_bytes_with_session(v_ses, &[0], &[2, 2], &patch_le, &session)
        .is_err());
    assert!(w_ses
        .write_slab_bytes_with_session(v_ses, &[0, 2], &[2, 3], &vec![0u8; 24], &session)
        .is_err());
    let b_ses = w_ses.finish().unwrap().into_inner();

    let r_ref = NcFile::from_bytes(&b_ref).unwrap();
    let r_ses = NcFile::from_bytes(&b_ses).unwrap();
    let g_ref = r_ref.read_variable::<f32>("temp").unwrap();
    let g_ses = r_ses.read_variable::<f32>("temp").unwrap();
    assert_eq!(
        g_ses
            .as_slice()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        g_ref
            .as_slice()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
    // Verify non-updated neighbor (1, 3) and (2, 0) were not overwritten by patch.
    assert_ne!(g_ses[[1, 3]].to_bits(), patch[2].to_bits());
    assert_ne!(g_ses[[2, 0]].to_bits(), patch[2].to_bits());
}
