//! Tests for parallel NCZarr/Zarr chunk and shard encoding, thread-cap enforcement,
//! and bit-for-bit parity between single-threaded and multi-threaded writes.

use netcdf_nczarr::{
    ByteRange, CodecRegistry, CodecSpec, Endian, IndexLocation, MemoryStore, NczarrDataset,
    NczarrWriter, OpenOptions, Result, ShardingConfig, VariableSpec, WriteOptions, ZarrDType,
    ZarrFormat, ZarrStore,
};
use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

struct ThreadRecordingStore {
    inner: MemoryStore,
    put_threads: Mutex<HashSet<ThreadId>>,
}

impl ThreadRecordingStore {
    fn new() -> Self {
        Self {
            inner: MemoryStore::new(),
            put_threads: Mutex::new(HashSet::new()),
        }
    }

    fn distinct_put_threads(&self) -> usize {
        self.put_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn clear_recorded_threads(&self) {
        self.put_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    fn snapshot(&self) -> BTreeMap<String, Vec<u8>> {
        snapshot_store(&self.inner)
    }
}

impl ZarrStore for ThreadRecordingStore {
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        self.inner.get(key)
    }

    fn get_range(&self, key: &str, range: ByteRange) -> Result<Option<Vec<u8>>> {
        self.inner.get_range(key, range)
    }

    fn put(&self, key: &str, value: &[u8]) -> Result<()> {
        self.put_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(std::thread::current().id());
        self.inner.put(key, value)
    }

    fn delete(&self, key: &str) -> Result<()> {
        self.inner.delete(key)
    }

    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.inner.list_prefix(prefix)
    }
}

fn snapshot_store(store: &dyn ZarrStore) -> BTreeMap<String, Vec<u8>> {
    let keys = store.list_prefix("").unwrap();
    let mut out = BTreeMap::new();
    for key in keys {
        let bytes = store.get(&key).unwrap().unwrap();
        out.insert(key, bytes);
    }
    out
}

fn sample_f64_bytes(count: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(count * 8);
    for i in 0..count {
        let val = ((i as f64) * 0.125).sin() + ((i % 97) as f64);
        data.extend_from_slice(&val.to_le_bytes());
    }
    data
}

fn sample_strings(count: usize) -> Vec<String> {
    (0..count)
        .map(|i| {
            format!(
                "station-{:04}-obs-{:06}-val-{:x}",
                i % 250,
                i,
                i * 2654435761
            )
        })
        .collect()
}

#[cfg(feature = "rayon")]
fn host_has_multiple_cpus() -> bool {
    std::thread::available_parallelism()
        .map(|n| n.get() > 1)
        .unwrap_or(false)
}

#[test]
fn parallel_chunk_and_shard_writes_respect_thread_cap_and_fan_out() {
    // 1. Multi-chunk compressed numeric variable
    let n_chunks = 24usize;
    let chunk_len = 2048usize;
    let total = n_chunks * chunk_len;
    let numeric_data = sample_f64_bytes(total);

    let write_numeric = |num_threads: Option<usize>| -> (usize, BTreeMap<String, Vec<u8>>) {
        let store = Arc::new(ThreadRecordingStore::new());
        let opts = WriteOptions {
            num_threads,
            ..WriteOptions::default()
        };
        let mut w = NczarrWriter::new(store.clone(), ZarrFormat::ZarrV3, opts).unwrap();
        w.define_dimension("", "x", total as u64, false).unwrap();
        let mut spec = VariableSpec::new(
            "num",
            ZarrDType::Float64,
            vec!["x".into()],
            vec![chunk_len as u64],
        );
        spec.codecs = vec![CodecSpec::Gzip { level: 6 }];
        w.define_variable("", spec).unwrap();
        store.clear_recorded_threads();
        w.write_variable_bytes("num", &numeric_data).unwrap();
        let threads = store.distinct_put_threads();
        w.finish().unwrap();
        (threads, store.snapshot())
    };

    let (serial_threads, serial_snap) = write_numeric(Some(1));
    assert_eq!(
        serial_threads, 1,
        "num_threads=Some(1) must stay on one thread"
    );

    let (parallel_threads, parallel_snap) = write_numeric(Some(4));
    assert_eq!(
        serial_snap, parallel_snap,
        "numeric store contents must match bit-for-bit"
    );
    #[cfg(feature = "rayon")]
    if host_has_multiple_cpus() {
        assert!(
            parallel_threads > 1,
            "expected multi-threaded numeric puts, saw {parallel_threads} thread(s)"
        );
    }
    #[cfg(not(feature = "rayon"))]
    assert_eq!(parallel_threads, 1);

    // 2. Multi-chunk compressed VLenString variable
    let str_chunks = 24usize;
    let str_chunk_len = 512usize;
    let str_total = str_chunks * str_chunk_len;
    let string_data = sample_strings(str_total);

    let write_strings = |num_threads: Option<usize>| -> (usize, BTreeMap<String, Vec<u8>>) {
        let store = Arc::new(ThreadRecordingStore::new());
        let opts = WriteOptions {
            num_threads,
            ..WriteOptions::default()
        };
        let mut w = NczarrWriter::new(store.clone(), ZarrFormat::NczarrV2, opts).unwrap();
        w.define_dimension("", "s", str_total as u64, false)
            .unwrap();
        let mut spec = VariableSpec::new(
            "labels",
            ZarrDType::VLenString,
            vec!["s".into()],
            vec![str_chunk_len as u64],
        );
        spec.codecs = vec![CodecSpec::Gzip { level: 6 }];
        w.define_variable("", spec).unwrap();
        store.clear_recorded_threads();
        w.write_variable_strings("labels", &string_data).unwrap();
        let threads = store.distinct_put_threads();
        w.finish().unwrap();
        (threads, store.snapshot())
    };

    let (str_serial_threads, str_serial_snap) = write_strings(Some(1));
    assert_eq!(
        str_serial_threads, 1,
        "VLenString num_threads=Some(1) must stay on one thread"
    );

    let (str_parallel_threads, str_parallel_snap) = write_strings(Some(4));
    assert_eq!(
        str_serial_snap, str_parallel_snap,
        "VLenString store contents must match bit-for-bit"
    );
    #[cfg(feature = "rayon")]
    if host_has_multiple_cpus() {
        assert!(
            str_parallel_threads > 1,
            "expected multi-threaded string puts, saw {str_parallel_threads} thread(s)"
        );
    }
    #[cfg(not(feature = "rayon"))]
    assert_eq!(str_parallel_threads, 1);

    // 3. Multi-shard Zarr v3 variable
    let n_shards = 12usize;
    let inners_per_shard = 4usize;
    let inner_len = 1024usize;
    let shard_len = inners_per_shard * inner_len;
    let shard_total = n_shards * shard_len;
    let shard_data = sample_f64_bytes(shard_total);

    let write_sharded = |num_threads: Option<usize>| -> (usize, BTreeMap<String, Vec<u8>>) {
        let store = Arc::new(ThreadRecordingStore::new());
        let opts = WriteOptions {
            num_threads,
            ..WriteOptions::default()
        };
        let mut w = NczarrWriter::new(store.clone(), ZarrFormat::ZarrV3, opts).unwrap();
        w.define_dimension("", "x", shard_total as u64, false)
            .unwrap();
        let mut spec = VariableSpec::new(
            "sharded",
            ZarrDType::Float64,
            vec!["x".into()],
            vec![shard_len as u64],
        );
        spec.sharding = Some(ShardingConfig {
            chunk_shape: vec![inner_len as u64],
            codecs: vec![
                CodecSpec::Bytes {
                    endian: Endian::Little,
                },
                CodecSpec::Gzip { level: 6 },
            ],
            index_codecs: vec![
                CodecSpec::Bytes {
                    endian: Endian::Little,
                },
                CodecSpec::Crc32c,
            ],
            index_location: IndexLocation::End,
        });
        w.define_variable("", spec).unwrap();
        store.clear_recorded_threads();
        w.write_variable_bytes("sharded", &shard_data).unwrap();
        let threads = store.distinct_put_threads();
        w.finish().unwrap();
        (threads, store.snapshot())
    };

    let (sh_serial_threads, sh_serial_snap) = write_sharded(Some(1));
    assert_eq!(
        sh_serial_threads, 1,
        "sharded num_threads=Some(1) must stay on one thread"
    );

    let (sh_parallel_threads, sh_parallel_snap) = write_sharded(Some(4));
    assert_eq!(
        sh_serial_snap, sh_parallel_snap,
        "sharded store contents must match bit-for-bit"
    );
    #[cfg(feature = "rayon")]
    if host_has_multiple_cpus() {
        assert!(
            sh_parallel_threads > 1,
            "expected multi-threaded shard puts, saw {sh_parallel_threads} thread(s)"
        );
    }
    #[cfg(not(feature = "rayon"))]
    assert_eq!(sh_parallel_threads, 1);
}

#[test]
fn parallel_writes_match_single_threaded_output_bit_for_bit() {
    let data_2d = sample_f64_bytes(30 * 28);
    let strings_2d = sample_strings(18 * 14);

    // Zarr v2, NCZarr v2, and Zarr v3 unsharded parity
    for format in [ZarrFormat::ZarrV2, ZarrFormat::NczarrV2, ZarrFormat::ZarrV3] {
        let run = |num_threads: Option<usize>| -> (Arc<MemoryStore>, BTreeMap<String, Vec<u8>>) {
            let store = Arc::new(MemoryStore::new());
            let opts = WriteOptions {
                consolidate: format != ZarrFormat::ZarrV3,
                separator: if format == ZarrFormat::ZarrV3 {
                    '/'
                } else {
                    '.'
                },
                registry: CodecRegistry::new(),
                num_threads,
            };
            let mut w = NczarrWriter::new(store.clone(), format, opts).unwrap();
            w.define_dimension("", "y", 30, false).unwrap();
            w.define_dimension("", "x", 28, false).unwrap();
            w.define_dimension("", "sy", 18, false).unwrap();
            w.define_dimension("", "sx", 14, false).unwrap();

            let mut num_spec = VariableSpec::new(
                "grid",
                ZarrDType::Float64,
                vec!["y".into(), "x".into()],
                vec![8, 7],
            );
            num_spec.codecs = vec![CodecSpec::Gzip { level: 4 }];
            w.define_variable("", num_spec).unwrap();
            w.write_variable_bytes("grid", &data_2d).unwrap();

            let mut str_spec = VariableSpec::new(
                "names",
                ZarrDType::VLenString,
                vec!["sy".into(), "sx".into()],
                vec![5, 4],
            );
            str_spec.codecs = vec![CodecSpec::Gzip { level: 4 }];
            w.define_variable("", str_spec).unwrap();
            w.write_variable_strings("names", &strings_2d).unwrap();

            w.finish().unwrap();
            let snap = snapshot_store(store.as_ref());
            (store, snap)
        };

        let (_, serial_snap) = run(Some(1));
        let (parallel_store, parallel_snap) = run(Some(4));
        assert_eq!(
            serial_snap, parallel_snap,
            "format {format:?} output differed between single-threaded and multi-threaded writes"
        );

        let ds = NczarrDataset::open(parallel_store, OpenOptions::default()).unwrap();
        let read_grid = ds.read_variable_bytes("grid").unwrap();
        assert_eq!(read_grid, data_2d);
        let read_names = ds.read_variable_strings("names").unwrap();
        assert_eq!(read_names, strings_2d);
    }

    // Zarr v3 sharded: single-shard (inner parallelism) and multi-shard (outer parallelism),
    // both IndexLocation::Start and IndexLocation::End, with partial edge tiles and outer codecs.
    for index_location in [IndexLocation::Start, IndexLocation::End] {
        for (shape, shard_shape, inner_shape, with_outer_transpose) in [
            // Single shard with 16 inner chunks (exercises parallel inner extraction & compression)
            (vec![16u64, 16], vec![16u64, 16], vec![4u64, 4], false),
            // Single shard with partial edge tiles + outer transpose
            (vec![14u64, 14], vec![16u64, 16], vec![4u64, 4], true),
            // Multi-shard with partial edge tiles
            (vec![30u64, 28], vec![16u64, 16], vec![4u64, 4], false),
        ] {
            let n_elems = (shape[0] * shape[1]) as usize;
            let raw = sample_f64_bytes(n_elems);

            let run_shard =
                |num_threads: Option<usize>| -> (Arc<MemoryStore>, BTreeMap<String, Vec<u8>>) {
                    let store = Arc::new(MemoryStore::new());
                    let opts = WriteOptions {
                        consolidate: false,
                        separator: '/',
                        registry: CodecRegistry::new(),
                        num_threads,
                    };
                    let mut w = NczarrWriter::new(store.clone(), ZarrFormat::ZarrV3, opts).unwrap();
                    w.define_dimension("", "y", shape[0], false).unwrap();
                    w.define_dimension("", "x", shape[1], false).unwrap();
                    let mut spec = VariableSpec::new(
                        "sharded",
                        ZarrDType::Float64,
                        vec!["y".into(), "x".into()],
                        shard_shape.clone(),
                    );
                    if with_outer_transpose {
                        spec.codecs.push(CodecSpec::Transpose { order: vec![1, 0] });
                    }
                    spec.sharding = Some(ShardingConfig {
                        chunk_shape: inner_shape.clone(),
                        codecs: vec![
                            CodecSpec::Bytes {
                                endian: Endian::Little,
                            },
                            CodecSpec::Gzip { level: 5 },
                        ],
                        index_codecs: vec![
                            CodecSpec::Bytes {
                                endian: Endian::Little,
                            },
                            CodecSpec::Crc32c,
                        ],
                        index_location,
                    });
                    w.define_variable("", spec).unwrap();
                    w.write_variable_bytes("sharded", &raw).unwrap();
                    w.finish().unwrap();
                    let snap = snapshot_store(store.as_ref());
                    (store, snap)
                };

            let (_, serial_snap) = run_shard(Some(1));
            let (parallel_store, parallel_snap) = run_shard(Some(4));
            assert_eq!(
                serial_snap, parallel_snap,
                "sharded parity mismatch for index_location={index_location:?}, shape={shape:?}"
            );

            let ds = NczarrDataset::open(parallel_store, OpenOptions::default()).unwrap();
            let roundtrip = ds.read_variable_bytes("sharded").unwrap();
            assert_eq!(roundtrip, raw);
        }
    }
}

#[test]
fn encode_shard_owned_matches_encode_shard_bit_for_bit() {
    let registry = CodecRegistry::new();
    let shard_shape = [16u64, 16];
    let inner_shape = [4u64, 4];
    let inner_elems = 16usize;

    let mut slots: Vec<Option<Vec<u8>>> = Vec::with_capacity(16);
    for idx in 0..16usize {
        if idx % 5 == 0 {
            slots.push(None);
        } else {
            let mut buf = Vec::with_capacity(inner_elems * 4);
            for j in 0..inner_elems {
                let v = (idx * 100 + j) as i32;
                buf.extend_from_slice(&v.to_le_bytes());
            }
            slots.push(Some(buf));
        }
    }

    for index_location in [IndexLocation::Start, IndexLocation::End] {
        let cfg = ShardingConfig {
            chunk_shape: inner_shape.to_vec(),
            codecs: vec![
                CodecSpec::Bytes {
                    endian: Endian::Little,
                },
                CodecSpec::Gzip { level: 6 },
            ],
            index_codecs: vec![
                CodecSpec::Bytes {
                    endian: Endian::Little,
                },
                CodecSpec::Crc32c,
            ],
            index_location,
        };

        let borrowed_encoded = cfg
            .encode_shard(&shard_shape, &slots, 4, &registry)
            .unwrap();
        let owned_encoded = cfg
            .encode_shard_owned(&shard_shape, slots.clone(), 4, &registry)
            .unwrap();
        assert_eq!(
            borrowed_encoded, owned_encoded,
            "encode_shard_owned must match encode_shard bit-for-bit ({index_location:?})"
        );
    }
}
