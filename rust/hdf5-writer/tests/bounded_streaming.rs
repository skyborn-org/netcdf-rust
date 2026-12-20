//! Tests for bounded-group streaming HDF5 chunk compression and session-driven writes.

use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    FilterDescription, StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE,
    FILTER_SHUFFLE,
};

type ChunkFixture = (Vec<(Vec<u64>, Vec<u8>)>, Vec<f32>);

fn build_f32_chunks(n_chunks: usize, chunk_elems: usize) -> ChunkFixture {
    let mut chunks = Vec::with_capacity(n_chunks);
    let mut expected = Vec::with_capacity(n_chunks * chunk_elems);
    for c in 0..n_chunks {
        let mut raw = Vec::with_capacity(chunk_elems * 4);
        for i in 0..chunk_elems {
            let v = (c * chunk_elems + i) as f32 * 0.5;
            expected.push(v);
            raw.extend_from_slice(&v.to_le_bytes());
        }
        chunks.push((vec![c as u64], raw));
    }
    (chunks, expected)
}

#[test]
fn bounded_chunk_groups_preserve_exact_values_and_count_flushes() {
    let n_chunks = 10usize;
    let chunk_elems = 16usize;
    let chunk_bytes = chunk_elems * 4;
    let (chunks, expected) = build_f32_chunks(n_chunks, chunk_elems);

    let def = StreamingDatasetDef::typed::<f32>("temp", vec![(n_chunks * chunk_elems) as u64])
        .chunked(vec![chunk_elems as u64])
        .filter(FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![4],
        })
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![2],
        });

    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![def],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("temp").unwrap();
    // Cap at 3 chunks per group => 10 chunks flush in ceil(10 / 3) = 4 groups.
    let flushed = writer
        .write_chunks_bounded(id, &chunks, chunk_bytes * 3)
        .unwrap();
    assert_eq!(flushed, 4);
    let bytes = writer.finish().unwrap().into_inner();

    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let got = file.dataset("/temp").unwrap().read_array::<f32>().unwrap();
    assert_eq!(got.as_slice().unwrap(), expected.as_slice());
}

#[cfg(feature = "planner")]
#[test]
fn session_governed_chunk_and_slab_streaming_roundtrip() {
    use netcdf_planner::{AutoStreamMode, PlannedSession, ResourceBudget, SystemMemoryInfo};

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
        max_mem_bytes: Some(512),
        num_threads: Some(2),
        auto_stream: AutoStreamMode::Always,
        ..Default::default()
    };
    let session = PlannedSession::with_overrides(budget, mem, Some(4), None).unwrap();

    let n_chunks = 8usize;
    let chunk_elems = 16usize;
    let (chunks, expected) = build_f32_chunks(n_chunks, chunk_elems);
    let def_chunks =
        StreamingDatasetDef::typed::<f32>("by_chunk", vec![(n_chunks * chunk_elems) as u64])
            .chunked(vec![chunk_elems as u64])
            .filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            });
    let def_slab = StreamingDatasetDef::typed::<f32>("by_slab", vec![16, 8]).chunked(vec![4, 8]);

    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![def_chunks, def_slab],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let c_id = writer.dataset_id("by_chunk").unwrap();
    let s_id = writer.dataset_id("by_slab").unwrap();

    let groups = writer
        .write_chunks_with_session(c_id, &chunks, &session)
        .unwrap();
    assert!(groups >= 2);

    let slab_vals: Vec<f32> = (0..(16 * 8)).map(|i| i as f32).collect();
    let slab_raw: Vec<u8> = slab_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let windows = writer
        .write_slab_with_session(s_id, &[0, 0], &[16, 8], &slab_raw, &session)
        .unwrap();
    assert!(windows >= 1);

    let bytes = writer.finish().unwrap().into_inner();
    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let got_c = file
        .dataset("/by_chunk")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(got_c.as_slice().unwrap(), expected.as_slice());

    let got_s = file
        .dataset("/by_slab")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(got_s.as_slice().unwrap(), slab_vals.as_slice());
}
