use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use hdf5_reader::storage::DynStorage;
use hdf5_reader::{BytesStorage, Storage, StorageBuffer};
use netcdf_ops::telemetry::{
    enter_phase, enter_variable, get_log_level, profile_chunk_access_sequence, profile_netcdf_read,
    set_log_level, IoObserver, IoPhase, IoTelemetry, LogLevel, ProfiledReadOptions,
    TelemetryStorage,
};
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};
use tempfile::TempDir;

struct CountingSpy {
    inner: DynStorage,
    ops: AtomicU64,
    bytes: AtomicU64,
}

impl Storage for CountingSpy {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        let buf = self.inner.read_range(offset, len)?;
        self.ops.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
        Ok(buf)
    }
}

fn write_chunked_nc4(path: &Path) {
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", 8).unwrap();
    let y = b.add_dimension("lat", 16).unwrap();
    let x = b.add_dimension("lon", 16).unwrap();
    let v = b.add_variable::<f32>("tas", &[t, y, x]).unwrap();
    b.set_variable_chunking(v, vec![1, 16, 16]).unwrap();
    b.set_variable_deflate(v, Some(4), true).unwrap();
    let data: Vec<f32> = (0..(8 * 16 * 16)).map(|i| (i as f32) * 0.1).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(path).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
}

#[test]
fn telemetry_storage_matches_spy_bytes_exactly() {
    let raw: DynStorage = Arc::new(BytesStorage::new(vec![42u8; 4096]));
    let spy = Arc::new(CountingSpy {
        inner: raw,
        ops: AtomicU64::new(0),
        bytes: AtomicU64::new(0),
    });
    let tel = Arc::new(IoTelemetry::detailed());
    let wrapped = TelemetryStorage::new(
        Arc::clone(&spy) as DynStorage,
        Arc::clone(&tel) as Arc<dyn IoObserver>,
    );

    {
        let _p = enter_phase(IoPhase::Metadata);
        let _ = wrapped.read_range(0, 128).unwrap();
    }
    {
        let _p = enter_phase(IoPhase::Payload);
        let _v = enter_variable("tas");
        let _ = wrapped.read_range(128, 512).unwrap();
        let _ = wrapped.read_range(640, 256).unwrap();
    }
    let rep = tel.report();
    assert_eq!(rep.read_ops, spy.ops.load(Ordering::Relaxed));
    assert_eq!(rep.fetched_bytes, spy.bytes.load(Ordering::Relaxed));
    assert_eq!(rep.metadata_bytes, 128);
    assert_eq!(rep.payload_bytes, 768);
    assert_eq!(rep.coalesced_reads, 2);
}

#[test]
fn undersized_cache_triggers_thrashing_and_filter_timings() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("chunked.nc");
    write_chunked_nc4(&path);

    // Each chunk is 16 * 16 * 4 = 1024 bytes; cap cache to 1024 bytes (1 chunk)
    // and revisit chunk [0, 0, 0] after evicting it with [1, 0, 0].
    let seq = vec![vec![0, 0, 0], vec![1, 0, 0], vec![2, 0, 0], vec![0, 0, 0]];
    let rep = profile_chunk_access_sequence(&path, "tas", &seq, 1024, 1).unwrap();
    assert!(rep.re_decode_count > 0, "expected thrashing signal");
    assert!(rep.cache_evictions > 0);
    assert!(rep.read_amplification > 0.0);
    assert!(!rep.filter_timings.is_empty());
    assert!(!rep.advisory_hints.is_empty());

    let json = rep.to_json();
    assert!(json.contains("\"re_decode_count\""));
    assert!(json.contains("\"filter_timings\""));
    let trace = rep.to_chrome_trace_jsonl();
    assert!(trace.lines().count() > 0);
    for line in trace.lines() {
        assert!(line.starts_with('{') && line.ends_with('}'));
        assert!(line.contains("\"ph\":\"X\""));
    }
}

#[test]
fn concurrent_profiled_reads_and_log_level_roundtrip() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("concurrent.nc");
    write_chunked_nc4(&path);

    let prev = get_log_level();
    set_log_level(LogLevel::parse("3").unwrap());
    assert_eq!(get_log_level(), LogLevel::Info);
    set_log_level(prev);

    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p = path.clone();
                s.spawn(move || {
                    profile_netcdf_read(
                        &p,
                        Some(&["tas".to_string()]),
                        ProfiledReadOptions {
                            record_events: true,
                            ..ProfiledReadOptions::default()
                        },
                    )
                    .unwrap()
                })
            })
            .collect();
        for h in handles {
            let r = h.join().unwrap();
            assert_eq!(r.logical_bytes, 8 * 16 * 16 * 4);
            assert!(r.fetched_bytes > 0);
            assert!(!r.events.is_empty());
        }
    });
}

#[test]
fn profile_netcdf_read_opens_nc4_once() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("single_open.nc");
    write_chunked_nc4(&path);

    let baseline_tel = Arc::new(IoTelemetry::new(Default::default()));
    let h5 = netcdf_ops::telemetry::open_profiled_hdf5(
        &path,
        hdf5_reader::OpenOptions::default(),
        Arc::clone(&baseline_tel),
    )
    .unwrap();
    let ds = {
        let _pg = enter_phase(IoPhase::Metadata);
        h5.dataset("/tas").unwrap()
    };
    let manifest = {
        let _pg = enter_phase(IoPhase::Index);
        ds.chunk_manifest().unwrap()
    };
    let single_open_meta_bytes = baseline_tel.report().metadata_bytes;
    let single_open_ops = baseline_tel.report().read_ops;
    let single_open_index_bytes = baseline_tel.report().index_bytes;
    {
        let _pg = enter_phase(IoPhase::Payload);
        let _ = ds.read_raw_chunks_from_manifest(&manifest.chunks).unwrap();
    }
    let baseline_full = baseline_tel.report();

    let full = profile_netcdf_read(
        &path,
        Some(&["tas".to_string()]),
        ProfiledReadOptions::default(),
    )
    .unwrap();
    // Single open + dataset + manifest + manifest-backed chunk reads must match
    // baseline exactly without paying for a second open or per-chunk index walks.
    assert_eq!(
        full.metadata_bytes, single_open_meta_bytes,
        "double-open detected: full metadata_bytes={} vs single={single_open_meta_bytes}",
        full.metadata_bytes
    );
    assert_eq!(
        full.index_bytes, single_open_index_bytes,
        "expected single index pass ({single_open_index_bytes} bytes), got {}",
        full.index_bytes
    );
    assert_eq!(
        full.read_ops,
        single_open_ops + manifest.chunks.len() as u64,
        "expected 1 payload read per chunk without index re-traversal"
    );
    assert_eq!(
        full.read_ops, baseline_full.read_ops,
        "expected single-open baseline read_ops={} (open_ops={single_open_ops}), got {}",
        baseline_full.read_ops, full.read_ops
    );
}

#[test]
fn profile_netcdf_read_traverses_chunk_index_once_across_many_chunks() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("many_chunks.nc");
    let n_chunks = 64usize;
    let chunk_len = 16usize;
    let total = n_chunks * chunk_len;

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", total as u64).unwrap();
    let v = b.add_variable::<f32>("v", &[x]).unwrap();
    b.set_variable_chunking(v, &[chunk_len as u64]).unwrap();
    b.set_variable_deflate(v, Some(1), false).unwrap();
    let data: Vec<f32> = (0..total).map(|i| i as f32 * 0.25).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        std::fs::File::create(&path).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    let report = profile_netcdf_read(
        &path,
        Some(&["v".to_string()]),
        ProfiledReadOptions {
            record_events: true,
            ..ProfiledReadOptions::default()
        },
    )
    .unwrap();
    let payload_ops = report
        .events
        .iter()
        .filter(|e| e.phase == IoPhase::Payload && e.name == "storage_read")
        .count();
    let index_ops = report
        .events
        .iter()
        .filter(|e| e.phase == IoPhase::Index && e.name == "storage_read")
        .count();
    assert_eq!(
        payload_ops, n_chunks,
        "expected exactly one payload read per chunk (no index re-traversal during payload phase), got {payload_ops}"
    );
    assert!(
        index_ops > 0 && index_ops < n_chunks,
        "expected O(1) index pass far below chunk count {n_chunks}, got index_ops={index_ops}"
    );
}
