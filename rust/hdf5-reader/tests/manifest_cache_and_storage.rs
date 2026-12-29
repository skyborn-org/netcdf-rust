use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::error::Error;
use hdf5_reader::filters::{apply_pipeline, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE};
use hdf5_reader::manifest::{map_filters_to_zarr, ManifestLayout, ZarrCodec};
use hdf5_reader::messages::filter_pipeline::FilterDescription;
use hdf5_reader::storage::{
    BlockCacheStorage, BytesStorage, FileStorage, MmapStorage, Storage, StorageBuffer,
};
use hdf5_reader::{
    ChunkCache, ChunkCacheAutoPolicy, ChunkCacheConfig, Hdf5File, OpenOptions, SliceInfo,
    SliceInfoElem,
};
use parking_lot::Mutex;
use smallvec::SmallVec;

struct RecordingStorage {
    inner: Arc<dyn Storage>,
    reads: Mutex<Vec<(u64, usize)>>,
    read_into_calls: AtomicUsize,
}

impl RecordingStorage {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(BytesStorage::new(bytes)),
            reads: Mutex::new(Vec::new()),
            read_into_calls: AtomicUsize::new(0),
        })
    }

    fn reset(&self) {
        self.reads.lock().clear();
        self.read_into_calls.store(0, Ordering::SeqCst);
    }

    fn reads_overlapping(&self, start: u64, end: u64) -> usize {
        self.reads
            .lock()
            .iter()
            .filter(|&&(off, len)| {
                let r_end = off.saturating_add(len as u64);
                off < end && r_end > start
            })
            .count()
    }

    fn reads_snapshot(&self) -> Vec<(u64, usize)> {
        self.reads.lock().clone()
    }
}

impl Storage for RecordingStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.reads.lock().push((offset, len));
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        self.read_into_calls.fetch_add(1, Ordering::SeqCst);
        self.reads.lock().push((offset, dst.len()));
        self.inner.read_range_into(offset, dst)
    }
}

#[test]
fn storage_read_range_into_matches_read_range_across_backends() {
    let payload: Vec<u8> = (0..4096usize).map(|i| (i * 17 + 3) as u8).collect();
    let bytes_store = BytesStorage::new(payload.clone());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.bin");
    std::fs::write(&path, &payload).unwrap();
    let file_store = FileStorage::open(&path).unwrap();
    let raw_file = std::fs::File::open(&path).unwrap();
    // SAFETY: file is owned by this test's tempdir and is not mutated after write.
    let mmap = unsafe { memmap2::Mmap::map(&raw_file).unwrap() };
    let mmap_store = MmapStorage::new(mmap);
    let block_store = BlockCacheStorage::new(Arc::new(BytesStorage::new(payload.clone())), 256, 32);

    for (offset, len) in [(0u64, 0usize), (0, 17), (250, 600), (3900, 196)] {
        let expected = &payload[offset as usize..offset as usize + len];
        let mut dst = vec![0xAAu8; len];
        bytes_store.read_range_into(offset, &mut dst).unwrap();
        assert_eq!(dst, expected);
        dst.fill(0xBB);
        file_store.read_range_into(offset, &mut dst).unwrap();
        assert_eq!(dst, expected);
        dst.fill(0xCC);
        mmap_store.read_range_into(offset, &mut dst).unwrap();
        assert_eq!(dst, expected);
        dst.fill(0xDD);
        block_store.read_range_into(offset, &mut dst).unwrap();
        assert_eq!(dst, expected);
    }

    let mut too_long = vec![0u8; 32];
    assert!(bytes_store.read_range_into(4090, &mut too_long).is_err());
    assert!(file_store.read_range_into(4090, &mut too_long).is_err());
    assert!(mmap_store.read_range_into(4090, &mut too_long).is_err());
    assert!(block_store.read_range_into(4090, &mut too_long).is_err());
}

#[test]
fn chunk_cache_preemption_and_auto_sizing_policy() {
    // Invalid preemption weights must be rejected.
    for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(ChunkCache::with_config(ChunkCacheConfig {
            max_bytes: 1024,
            max_slots: 16,
            preemption: bad,
            ..ChunkCacheConfig::default()
        })
        .is_err());
    }

    let key = |n: u64| hdf5_reader::cache::ChunkKey {
        dataset_addr: 1,
        chunk_offsets: SmallVec::from_slice(&[n]),
    };

    // w0 = 0.0: pure LRU evicts older partial entry first.
    let lru_cache = ChunkCache::with_config(ChunkCacheConfig {
        max_bytes: 8,
        max_slots: 16,
        preemption: 0.0,
        ..ChunkCacheConfig::default()
    })
    .unwrap();
    lru_cache.insert_with_completion(key(0), vec![0u8; 4], false);
    lru_cache.insert_with_completion(key(1), vec![1u8; 4], true);
    lru_cache.insert_with_completion(key(2), vec![2u8; 4], false);
    assert!(lru_cache.get(&key(0)).is_none());
    assert!(lru_cache.get(&key(1)).is_some());

    // w0 = 1.0: always evict fully-read chunk before older partial chunk.
    let full_first = ChunkCache::with_config(ChunkCacheConfig {
        max_bytes: 8,
        max_slots: 16,
        preemption: 1.0,
        ..ChunkCacheConfig::default()
    })
    .unwrap();
    full_first.insert_with_completion(key(0), vec![0u8; 4], false);
    full_first.insert_with_completion(key(1), vec![1u8; 4], true);
    full_first.insert_with_completion(key(2), vec![2u8; 4], false);
    assert!(full_first.get(&key(0)).is_some());
    assert!(full_first.get(&key(1)).is_none());

    // w0 = 0.75: with 3 entries resident, key(1) (full, age 2) is evicted ahead
    // of older key(0) (partial, age 3) because 2 >= (1.0 - 0.75) * 3 = 0.75.
    let weighted = ChunkCache::with_config(ChunkCacheConfig {
        max_bytes: 12,
        max_slots: 16,
        preemption: 0.75,
        ..ChunkCacheConfig::default()
    })
    .unwrap();
    weighted.insert_with_completion(key(0), vec![0u8; 4], false); // seq = 1 (partial)
    weighted.insert_with_completion(key(1), vec![1u8; 4], false); // seq = 2 (partial)
    weighted.mark_fully_read(&key(1)); // seq = 2 (full)
    weighted.insert_with_completion(key(2), vec![2u8; 4], false); // seq = 3 (partial)
    let _ = weighted.get(&key(2)); // seq = 4 (partial) -> age(k0)=3, age(k1)=2
    weighted.insert_with_completion(key(3), vec![3u8; 4], false);
    assert!(weighted.get(&key(0)).is_some());
    assert!(weighted.get(&key(1)).is_none());

    // Reconfigure shrinks immediately.
    weighted.reconfigure(4, 16, 0.5).unwrap();
    assert_eq!(weighted.stats().current_bytes, 4);
    assert_eq!(weighted.config().preemption, 0.5);

    // Auto-size computes one chunk row along fastest axis clamped to budget, prime slots.
    let cfg = ChunkCache::auto_size_for_access(
        &[100, 200],
        &[10, 50],
        4,
        1,
        1024 * 1024,
        ChunkCacheAutoPolicy::default(),
    )
    .unwrap();
    assert_eq!(cfg.max_bytes, 4 * 10 * 50 * 4);
    assert!(cfg.max_slots >= 521 && cfg.max_slots % 2 == 1);
    assert_eq!(cfg.preemption, 0.75);

    let clamped = ChunkCache::auto_size_for_access(
        &[100, 200],
        &[10, 50],
        4,
        0,
        10_000,
        ChunkCacheAutoPolicy::default(),
    )
    .unwrap();
    assert_eq!(clamped.max_bytes, 10_000);
}

#[test]
fn zarr_filter_mapping_preserves_shuffle_width_and_rejects_unknown() {
    let filters = [
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        },
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: vec![2],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![5],
        },
    ];
    let mapped = map_filters_to_zarr(&filters, 4).unwrap();
    assert_eq!(
        mapped.filters,
        vec![ZarrCodec::Fletcher32, ZarrCodec::Shuffle { elementsize: 2 }]
    );
    assert_eq!(mapped.compressor, Some(ZarrCodec::Zlib { level: 5 }));
    assert_eq!(mapped.compressor.unwrap().id(), "zlib");

    let unknown = [FilterDescription {
        id: 32099,
        name: Some("custom".into()),
        client_data: vec![1],
    }];
    assert!(matches!(
        map_filters_to_zarr(&unknown, 4),
        Err(Error::UnsupportedFilter(_))
    ));
}

#[test]
fn chunk_manifest_performs_zero_payload_reads_and_matches_decoded_data() {
    // Build a minimal chunked HDF5 v2 file with 5 contiguous 1D chunks of 16 i32s each.
    let bytes = build_chunked_1d_hdf5(5, 16, &[0, 1, 2, 3, 4]);
    let payload_start = 2048u64;
    let payload_end = payload_start + 5 * 64;

    let spy = RecordingStorage::new(bytes.clone());
    let file = Hdf5File::from_storage(spy.clone()).unwrap();
    spy.reset();

    let manifest = file.chunk_manifest("/data").unwrap();
    assert_eq!(manifest.layout, ManifestLayout::Chunked);
    assert_eq!(manifest.dataset_shape, vec![80]);
    assert_eq!(manifest.chunk_shape, vec![16]);
    assert_eq!(manifest.chunk_grid_shape, vec![5]);
    assert_eq!(manifest.chunks.len(), 5);
    assert_eq!(
        spy.reads_overlapping(payload_start, payload_end),
        0,
        "chunk_manifest must not read payload bytes"
    );

    let dense = manifest.dense_locations(16).unwrap();
    assert_eq!(dense.len(), 5);
    assert!(dense.iter().all(Option::is_some));

    // Reconstructing from manifest byte ranges matches `read_raw_bytes()`.
    let ds = file.dataset("/data").unwrap();
    let expected = ds.read_raw_bytes().unwrap();
    let mut reconstructed = Vec::new();
    for entry in &manifest.chunks {
        let raw = &bytes[entry.offset as usize..(entry.offset + entry.length) as usize];
        let decoded = apply_pipeline(
            raw,
            &manifest.filters,
            entry.filter_mask,
            manifest.element_size,
            None,
        )
        .unwrap();
        reconstructed.extend_from_slice(&decoded);
    }
    assert_eq!(reconstructed, expected);

    let all = file.chunk_manifests().unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].0, "/data");
}

#[test]
fn partial_cache_residency_coalesces_adjacent_uncached_spans() {
    let bytes = build_chunked_1d_hdf5(5, 16, &[0, 1, 2, 3, 4]);
    let spy = RecordingStorage::new(bytes);
    let file = Hdf5File::from_storage_with_options(
        spy.clone(),
        OpenOptions::default()
            .with_chunk_cache_bytes(1024 * 1024)
            .with_chunk_cache_slots(64),
    )
    .unwrap();
    let ds = file.dataset("/data").unwrap();

    // Warm only the middle chunk [2].
    let mid = ds
        .read_slice::<i32>(&SliceInfo {
            selections: vec![SliceInfoElem::Slice {
                start: 32,
                end: 48,
                step: 1,
            }],
        })
        .unwrap();
    assert_eq!(mid.len(), 16);

    spy.reset();
    let full = ds.read_raw_bytes().unwrap();
    assert_eq!(full.len(), 5 * 64);

    // Chunks [0, 1] and [3, 4] should be fetched as 2 coalesced reads of 128 bytes
    // each (chunk 2 is served from cache).
    let payload_reads: Vec<(u64, usize)> = spy
        .reads_snapshot()
        .into_iter()
        .filter(|&(off, _)| off >= 2048)
        .collect();
    assert_eq!(
        payload_reads,
        vec![(2048, 128), (2048 + 3 * 64, 128)],
        "expected two coalesced uncached sub-spans, got {payload_reads:?}"
    );
}

#[test]
fn per_variable_chunk_cache_is_isolated_from_file_cache() {
    let bytes = build_chunked_1d_hdf5(4, 16, &[0, 1, 2, 3]);
    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let mut ds = file.dataset("/data").unwrap();
    let file_before = file.chunk_cache_stats();

    ds.set_chunk_cache(4096, 17, 1.0).unwrap();
    assert_eq!(ds.chunk_cache_config().max_bytes, 4096);
    assert_eq!(ds.chunk_cache_config().max_slots, 17);
    assert_eq!(ds.chunk_cache_config().preemption, 1.0);

    let _ = ds.read_raw_chunk(&[0]).unwrap().unwrap();
    assert_eq!(ds.chunk_cache_stats().inserts, 0);
    assert_eq!(ds.chunk_cache_stats().misses, 0);

    let _ = ds.read_array::<i32>().unwrap();
    assert_eq!(ds.chunk_cache_stats().inserts, 4);
    assert_eq!(file.chunk_cache_stats().inserts, file_before.inserts);
}

#[test]
fn contiguous_read_raw_bytes_into_uses_storage_read_range_into() {
    let mut file_bytes = vec![0u8; 4096];
    let ds_data_addr = 1024u64;
    let values: Vec<i32> = (0..16).collect();
    for (i, v) in values.iter().enumerate() {
        let start = ds_data_addr as usize + i * 4;
        file_bytes[start..start + 4].copy_from_slice(&v.to_le_bytes());
    }
    write_superblock_v2_and_contiguous_root(&mut file_bytes, ds_data_addr, 16);

    let spy = RecordingStorage::new(file_bytes);
    let file = Hdf5File::from_storage(spy.clone()).unwrap();
    let ds = file.dataset("/data").unwrap();
    spy.reset();

    let mut dst = vec![0u8; 64];
    ds.read_raw_bytes_into(&mut dst).unwrap();
    assert!(
        spy.read_into_calls.load(Ordering::SeqCst) >= 1,
        "expected read_contiguous_bytes_into to delegate to Storage::read_range_into"
    );
    let decoded: Vec<i32> = dst
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(decoded, values);
}

#[test]
fn manifest_span_raw_reader_skips_index_retraversal_and_enforces_limits() {
    let bytes = build_chunked_1d_hdf5(8, 16, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let spy = RecordingStorage::new(bytes.clone());
    let file = Hdf5File::from_storage(spy.clone()).unwrap();
    let ds = file.dataset("/data").unwrap();
    let manifest = ds.chunk_manifest().unwrap();
    assert_eq!(manifest.chunks.len(), 8);

    // Reset spy after the single manifest pass; reading all 8 chunks via
    // `read_raw_chunks_from_manifest` must touch only payload offsets (>= 2048)
    // and never re-read the B-tree chunk index (< 2048).
    spy.reset();
    let raw_chunks = ds.read_raw_chunks_from_manifest(&manifest.chunks).unwrap();
    assert_eq!(raw_chunks.len(), 8);

    let index_reads: Vec<(u64, usize)> = spy
        .reads_snapshot()
        .into_iter()
        .filter(|&(off, _)| off < 2048)
        .collect();
    assert!(
        index_reads.is_empty(),
        "manifest-backed raw read unexpectedly re-read index bytes: {index_reads:?}"
    );
    for (mc, rc) in manifest.chunks.iter().zip(&raw_chunks) {
        let single = ds.read_raw_chunk(&mc.chunk_coords).unwrap().unwrap();
        assert_eq!(rc.filter_mask, single.filter_mask);
        assert_eq!(rc.data, single.data);
    }

    // Empty slice is a no-op.
    spy.reset();
    assert!(ds.read_raw_chunks_from_manifest(&[]).unwrap().is_empty());
    assert!(spy.reads_snapshot().is_empty());

    // Enforce max_read_bytes before any storage read.
    let limited_read_spy = RecordingStorage::new(bytes.clone());
    let limited_read_file = Hdf5File::from_storage_with_options(
        limited_read_spy.clone(),
        hdf5_reader::OpenOptions::default().with_max_read_bytes(128),
    )
    .unwrap();
    let limited_read_ds = limited_read_file.dataset("/data").unwrap();
    limited_read_spy.reset();
    let err = limited_read_ds
        .read_raw_chunks_from_manifest(&manifest.chunks)
        .unwrap_err();
    assert!(
        err.is_resource_limit(),
        "expected ResourceLimit, got {err:?}"
    );
    assert!(limited_read_spy.reads_snapshot().is_empty());

    // Enforce max_chunk_bytes before any storage read.
    let limited_chunk_spy = RecordingStorage::new(bytes);
    let limited_chunk_file = Hdf5File::from_storage_with_options(
        limited_chunk_spy.clone(),
        hdf5_reader::OpenOptions::default().with_max_chunk_bytes(32),
    )
    .unwrap();
    let limited_chunk_ds = limited_chunk_file.dataset("/data").unwrap();
    limited_chunk_spy.reset();
    let err = limited_chunk_ds
        .read_raw_chunks_from_manifest(&manifest.chunks[..1])
        .unwrap_err();
    assert!(
        err.is_resource_limit(),
        "expected ResourceLimit, got {err:?}"
    );
    assert!(limited_chunk_spy.reads_snapshot().is_empty());
}

fn write_ohdr_v2(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (ty, payload) in msgs {
        body.push(*ty);
        body.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        body.push(0); // flags
        body.extend_from_slice(payload);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"OHDR");
    out.push(2); // version
    out.push(1); // flags: 2-byte chunk0 size
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(&body);
    let ck = jenkins_lookup3(&out);
    out.extend_from_slice(&ck.to_le_bytes());
    out
}

fn write_superblock_v2(buf: &mut [u8], root_addr: u64, eof: u64) {
    let mut sb = Vec::with_capacity(48);
    sb.extend_from_slice(&[0x89, b'H', b'D', b'F', 0x0d, 0x0a, 0x1a, 0x0a]);
    sb.push(2); // version
    sb.push(8); // offset size
    sb.push(8); // length size
    sb.push(0); // consistency flags
    sb.extend_from_slice(&0u64.to_le_bytes()); // base
    sb.extend_from_slice(&u64::MAX.to_le_bytes()); // ext
    sb.extend_from_slice(&eof.to_le_bytes());
    sb.extend_from_slice(&root_addr.to_le_bytes());
    let ck = jenkins_lookup3(&sb);
    sb.extend_from_slice(&ck.to_le_bytes());
    buf[..48].copy_from_slice(&sb);
}

fn i32_le_datatype_msg() -> Vec<u8> {
    let mut dt = Vec::new();
    dt.extend_from_slice(&[0x10, 0x08, 0x00, 0x00]); // class 0 (fixed), v1, LE, signed
    dt.extend_from_slice(&4u32.to_le_bytes()); // size
    dt.extend_from_slice(&0u16.to_le_bytes()); // bit offset
    dt.extend_from_slice(&32u16.to_le_bytes()); // bit precision
    dt
}

fn simple_1d_dataspace_msg(len: u64) -> Vec<u8> {
    let mut ds = vec![2, 1, 0, 0]; // version=2, rank=1, flags=0, simple
    ds.extend_from_slice(&len.to_le_bytes());
    ds
}

fn root_group_link_msg(name: &str, target_addr: u64) -> Vec<u8> {
    let mut link = vec![1, 0, name.len() as u8]; // version=1, hard link, 1-byte name len
    link.extend_from_slice(name.as_bytes());
    link.extend_from_slice(&target_addr.to_le_bytes());
    link
}

fn write_superblock_v2_and_contiguous_root(buf: &mut [u8], data_addr: u64, count: u64) {
    let ds_addr = 256u64;
    let root_addr = 64u64;
    let mut layout = vec![3, 1]; // version=3, contiguous
    layout.extend_from_slice(&data_addr.to_le_bytes());
    layout.extend_from_slice(&(count * 4).to_le_bytes());

    let ds_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(count)),
        (0x03, i32_le_datatype_msg()),
        (0x08, layout),
    ]);
    let root_hdr = write_ohdr_v2(&[(0x06, root_group_link_msg("data", ds_addr))]);
    buf[root_addr as usize..root_addr as usize + root_hdr.len()].copy_from_slice(&root_hdr);
    buf[ds_addr as usize..ds_addr as usize + ds_hdr.len()].copy_from_slice(&ds_hdr);
    write_superblock_v2(buf, root_addr, buf.len() as u64);
}

fn build_chunked_1d_hdf5(num_chunks: usize, chunk_elems: u32, chunk_ids: &[usize]) -> Vec<u8> {
    let root_addr = 64u64;
    let ds_addr = 256u64;
    let btree_addr = 512u64;
    let payload_start = 2048u64;
    let chunk_bytes = chunk_elems as usize * 4;
    let total_elems = num_chunks as u64 * u64::from(chunk_elems);
    let eof = payload_start + (chunk_ids.len() * chunk_bytes) as u64;
    let mut buf = vec![0u8; eof as usize];

    // Write B-tree v1 raw-data leaf node (type 1, level 0).
    let mut tree = Vec::new();
    tree.extend_from_slice(b"TREE");
    tree.push(1); // raw data
    tree.push(0); // level 0 (leaf)
    tree.extend_from_slice(&(chunk_ids.len() as u16).to_le_bytes());
    tree.extend_from_slice(&u64::MAX.to_le_bytes()); // left sibling
    tree.extend_from_slice(&u64::MAX.to_le_bytes()); // right sibling
    for (pos, &cid) in chunk_ids.iter().enumerate() {
        let off = cid as u64 * u64::from(chunk_elems);
        tree.extend_from_slice(&(chunk_bytes as u32).to_le_bytes());
        tree.extend_from_slice(&0u32.to_le_bytes()); // filter_mask
        tree.extend_from_slice(&off.to_le_bytes());
        tree.extend_from_slice(&0u64.to_le_bytes());
        let addr = payload_start + (pos * chunk_bytes) as u64;
        tree.extend_from_slice(&addr.to_le_bytes());
        for i in 0..chunk_elems as usize {
            let val = (cid as i32) * 1000 + i as i32;
            let dst = addr as usize + i * 4;
            buf[dst..dst + 4].copy_from_slice(&val.to_le_bytes());
        }
    }
    // Sentinel key.
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&total_elems.to_le_bytes());
    tree.extend_from_slice(&0u64.to_le_bytes());
    buf[btree_addr as usize..btree_addr as usize + tree.len()].copy_from_slice(&tree);

    let mut layout = vec![3, 2, 2]; // version=3, chunked, dimensionality=ndims+1
    layout.extend_from_slice(&btree_addr.to_le_bytes());
    layout.extend_from_slice(&chunk_elems.to_le_bytes());
    layout.extend_from_slice(&4u32.to_le_bytes()); // element size

    let ds_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(total_elems)),
        (0x03, i32_le_datatype_msg()),
        (0x08, layout),
    ]);
    let root_hdr = write_ohdr_v2(&[(0x06, root_group_link_msg("data", ds_addr))]);
    buf[root_addr as usize..root_addr as usize + root_hdr.len()].copy_from_slice(&root_hdr);
    buf[ds_addr as usize..ds_addr as usize + ds_hdr.len()].copy_from_slice(&ds_hdr);
    write_superblock_v2(&mut buf, root_addr, eof);
    buf
}
