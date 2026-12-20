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
