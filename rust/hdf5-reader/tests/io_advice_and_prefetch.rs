use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use hdf5_reader::error::Error;
use hdf5_reader::storage::{
    normalize_logical_block_size, BytesStorage, DirectFileStorage, FileStorage, MmapStorage,
    Storage, StorageBuffer,
};
use hdf5_reader::{
    run_bounded_prefetch_pipeline, CacheAdvice, FileOpenPolicy, Hdf5File, OpenOptions, SliceInfo,
    SliceInfoElem, DEFAULT_COALESCE_MAX_GAP_BYTES, DEFAULT_COALESCE_MAX_SPAN_BYTES,
};
use parking_lot::Mutex;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("testdata")
        .join("hdf5")
        .join(name)
}

struct SpyStorage {
    inner: Arc<dyn Storage>,
    file_idx: usize,
    read_delay: Duration,
    active_reads: Arc<AtomicUsize>,
    peak_reads: Arc<AtomicUsize>,
    read_log: Arc<Mutex<Vec<(usize, u64, usize)>>>,
    release_log: Arc<Mutex<Vec<(u64, usize)>>>,
    prefetch_log: Arc<Mutex<Vec<(u64, usize)>>>,
}

impl SpyStorage {
    fn new(
        bytes: Vec<u8>,
        file_idx: usize,
        read_delay: Duration,
        active_reads: Arc<AtomicUsize>,
        peak_reads: Arc<AtomicUsize>,
        read_log: Arc<Mutex<Vec<(usize, u64, usize)>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(BytesStorage::new(bytes)),
            file_idx,
            read_delay,
            active_reads,
            peak_reads,
            read_log,
            release_log: Arc::new(Mutex::new(Vec::new())),
            prefetch_log: Arc::new(Mutex::new(Vec::new())),
        })
    }

    fn single(bytes: Vec<u8>) -> Arc<Self> {
        Self::new(
            bytes,
            0,
            Duration::ZERO,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(Mutex::new(Vec::new())),
        )
    }

    fn update_peak(&self, current: usize) {
        let mut prev = self.peak_reads.load(Ordering::Relaxed);
        while current > prev {
            match self.peak_reads.compare_exchange_weak(
                prev,
                current,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }
}

impl Storage for SpyStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        let now = self.active_reads.fetch_add(1, Ordering::SeqCst) + 1;
        self.update_peak(now);
        self.read_log.lock().push((self.file_idx, offset, len));
        if !self.read_delay.is_zero() {
            std::thread::sleep(self.read_delay);
        }
        let res = self.inner.read_range(offset, len);
        self.active_reads.fetch_sub(1, Ordering::SeqCst);
        res
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        self.prefetch_log.lock().push((offset, len));
    }

    fn release_range(&self, offset: u64, len: usize) {
        self.release_log.lock().push((offset, len));
    }
}

fn find_chunked_dataset_name(file: &Hdf5File) -> (String, Vec<u64>) {
    let root = file.root_group().unwrap();
    for ds in root.datasets().unwrap() {
        if let Ok(manifest) = ds.chunk_manifest() {
            if manifest.layout == hdf5_reader::ManifestLayout::Chunked && manifest.chunks.len() >= 2
            {
                let name = ds.name().to_string();
                let shape = ds.shape().to_vec();
                return (name, shape);
            }
        }
    }
    panic!("fixture must contain a multi-chunk dataset");
}

#[test]
fn stream_evict_invokes_release_range_only_when_enabled() {
    let path = fixture_path("large_chunked.h5");
    if !path.exists() {
        return;
    }
    let bytes = std::fs::read(&path).unwrap();

    for advice in [
        CacheAdvice::Default,
        CacheAdvice::Sequential,
        CacheAdvice::Random,
    ] {
        let spy = SpyStorage::single(bytes.clone());
        let opts = OpenOptions::default()
            .with_chunk_cache_bytes(0)
            .with_cache_advice(advice);
        let file = Hdf5File::from_storage_with_options(spy.clone(), opts).unwrap();
        let (name, _) = find_chunked_dataset_name(&file);
        let ds = file.dataset(&name).unwrap();
        let _ = ds.read_array_uncached::<i32>().unwrap();
        assert!(
            spy.release_log.lock().is_empty(),
            "advice={advice:?} must not emit release_range"
        );
    }

    let spy_seq = SpyStorage::single(bytes.clone());
    let file_seq = Hdf5File::from_storage_with_options(
        spy_seq.clone(),
        OpenOptions::default()
            .with_chunk_cache_bytes(0)
            .with_cache_advice(CacheAdvice::StreamEvict),
    )
    .unwrap();
    let (name, shape) = find_chunked_dataset_name(&file_seq);
    let ds_seq = file_seq.dataset(&name).unwrap();
    let expected = ds_seq.read_array_uncached::<i32>().unwrap();
    let seq_releases = spy_seq.release_log.lock().clone();
    assert!(
        !seq_releases.is_empty(),
        "StreamEvict must call release_range during chunked scans"
    );
    assert!(seq_releases.iter().all(|&(_, len)| len > 0));

    let spy_plan = SpyStorage::single(bytes.clone());
    let file_plan = Hdf5File::from_storage_with_options(
        spy_plan.clone(),
        OpenOptions::default()
            .with_chunk_cache_bytes(0)
            .with_cache_advice(CacheAdvice::StreamEvict),
    )
    .unwrap();
    let ds_plan = file_plan.dataset(&name).unwrap();
    let full_sel = SliceInfo {
        selections: shape
            .iter()
            .map(|&d| SliceInfoElem::Slice {
                start: 0,
                end: d,
                step: 1,
            })
            .collect(),
    };
    let mut dst = vec![0i32; expected.len()];
    ds_plan.read_slice_into(&full_sel, &mut dst).unwrap();
    assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
    assert!(
        !spy_plan.release_log.lock().is_empty(),
        "StreamEvict must call release_range inside ChunkSlicePlan::execute_span_into_raw"
    );

    #[cfg(feature = "rayon")]
    {
        let spy_par = SpyStorage::single(bytes);
        let file_par = Hdf5File::from_storage_with_options(
            spy_par.clone(),
            OpenOptions::default()
                .with_chunk_cache_bytes(0)
                .with_cache_advice(CacheAdvice::StreamEvict),
        )
        .unwrap();
        let ds_par = file_par.dataset(&name).unwrap();
        let par_arr = ds_par.read_array_uncached_parallel::<i32>().unwrap();
        assert_eq!(par_arr, expected);
        assert!(
            !spy_par.release_log.lock().is_empty(),
            "StreamEvict must call release_range during parallel chunked scans"
        );
    }
}

#[test]
fn direct_file_storage_matches_file_storage_across_unaligned_and_tail_reads() {
    assert_eq!(normalize_logical_block_size(0, 4096), 4096);
    assert_eq!(normalize_logical_block_size(512, 4096), 512);
    assert_eq!(normalize_logical_block_size(4096, 4096), 4096);
    assert_eq!(normalize_logical_block_size(3000, 4096), 4096);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("direct_parity.bin");
    // Non-multiple of 4096 and 512 so the tail block is strictly truncated at EOF.
    let total_len = 3 * 4096 + 777;
    let payload: Vec<u8> = (0..total_len)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    std::fs::write(&path, &payload).unwrap();

    let policy = FileOpenPolicy {
        cache_advice: CacheAdvice::Sequential,
        ..FileOpenPolicy::default()
    };
    let buffered = FileStorage::open_with_policy(&path, policy).unwrap();
    let direct = DirectFileStorage::open_with_policy_and_bounce(&path, policy, 4096).unwrap();

    let cases = [
        (0u64, 0usize),
        (0, 1),
        (1, 3),
        (511, 2),
        (4095, 2),
        (4096, 4096),
        (3999, 5000),
        (total_len as u64 - 1, 1),
        (total_len as u64 - 777, 777),
        (total_len as u64 - 10, 10),
        (total_len as u64, 0),
    ];

    for (off, len) in cases {
        let mut expected = vec![0xAAu8; len];
        let mut actual = vec![0x55u8; len];
        buffered.read_range_into(off, &mut expected).unwrap();
        direct.read_range_into(off, &mut actual).unwrap();
        assert_eq!(actual, expected, "mismatch at offset={off}, len={len}");
        assert_eq!(direct.read_range(off, len).unwrap().as_ref(), expected);
    }

    assert!(matches!(
        direct.read_range(total_len as u64 - 4, 8),
        Err(Error::UnexpectedEof { .. })
    ));
    assert!(direct.read_range(total_len as u64 + 1, 0).is_err());

    // Verify buffered fallback transition keeps bit-exact parity.
    #[cfg(target_os = "linux")]
    {
        direct.force_buffered_fallback();
        assert!(!direct.is_direct());
        assert_eq!(direct.storage_kind(), "file");
        let mut actual = vec![0u8; 2500];
        direct.read_range_into(1234, &mut actual).unwrap();
        assert_eq!(actual, payload[1234..3734]);

        // Exercise EINVAL fallback on tmpfs (/dev/shm) when present.
        if std::path::Path::new("/dev/shm").is_dir() {
            let shm_dir = tempfile::tempdir_in("/dev/shm").unwrap();
            let shm_path = shm_dir.path().join("tmpfs_direct.bin");
            std::fs::write(&shm_path, &payload).unwrap();
            let shm_direct = DirectFileStorage::open(&shm_path).unwrap();
            let mut buf = vec![0u8; payload.len()];
            shm_direct.read_range_into(0, &mut buf).unwrap();
            assert_eq!(buf, payload);
        }
    }
}

#[test]
fn read_ranges_into_covers_edge_cases_across_backends_and_default_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vectored.bin");
    let payload: Vec<u8> = (0..2048usize)
        .map(|i| ((i * 29 + 5) & 0xFF) as u8)
        .collect();
    std::fs::write(&path, &payload).unwrap();

    let file_store = FileStorage::open(&path).unwrap();
    let direct_store = DirectFileStorage::open(&path).unwrap();
    let bytes_store = BytesStorage::new(payload.clone());
    let raw = std::fs::File::open(&path).unwrap();
    // SAFETY: tempdir file is immutable for the lifetime of the test.
    let mmap = unsafe { memmap2::Mmap::map(&raw).unwrap() };
    let mmap_store = MmapStorage::new(mmap);

    struct ShortFallbackStorage(Vec<u8>);
    impl Storage for ShortFallbackStorage {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
            let start = offset as usize;
            let short = len.saturating_sub(1);
            Ok(StorageBuffer::from_vec(
                self.0[start..start + short].to_vec(),
            ))
        }
    }

    for store in [
        &file_store as &dyn Storage,
        &direct_store as &dyn Storage,
        &bytes_store as &dyn Storage,
        &mmap_store as &dyn Storage,
    ] {
        let mut empty: Vec<(u64, &mut [u8])> = Vec::new();
        store.read_ranges_into(&mut empty).unwrap();

        let mut a = vec![0u8; 32];
        let mut b = vec![0u8; 48];
        let mut c = vec![0u8; 20];
        let mut z = Vec::<u8>::new();
        let mut ops: Vec<(u64, &mut [u8])> = vec![
            (32, &mut b),
            (0, &mut z),
            (0, &mut a),
            (16, &mut c), // overlaps both `a` and `b`
        ];
        store.read_ranges_into(&mut ops).unwrap();
        assert_eq!(a, payload[0..32]);
        assert_eq!(b, payload[32..80]);
        assert_eq!(c, payload[16..36]);
        assert!(z.is_empty());

        let mut oob = Vec::<u8>::new();
        let mut bad_ops: Vec<(u64, &mut [u8])> = vec![(payload.len() as u64 + 1, &mut oob)];
        assert!(store.read_ranges_into(&mut bad_ops).is_err());
    }

    let short = ShortFallbackStorage(payload);
    let mut dst = vec![0u8; 16];
    let mut ops: Vec<(u64, &mut [u8])> = vec![(0, &mut dst)];
    assert!(matches!(
        short.read_ranges_into(&mut ops),
        Err(Error::UnexpectedEof { .. })
    ));
}

#[test]
fn chunk_prefetch_pipeline_serializes_ordered_reads_with_bit_exact_parity() {
    let path = fixture_path("large_chunked.h5");
    if !path.exists() {
        return;
    }
    let bytes = std::fs::read(&path).unwrap();
    let active_reads = Arc::new(AtomicUsize::new(0));
    let peak_reads = Arc::new(AtomicUsize::new(0));
    let read_log = Arc::new(Mutex::new(Vec::new()));

    let mut datasets = Vec::new();
    let mut plans = Vec::new();
    let mut expected_all = Vec::new();

    for file_idx in 0..3usize {
        let spy = SpyStorage::new(
            bytes.clone(),
            file_idx,
            Duration::from_millis(1),
            Arc::clone(&active_reads),
            Arc::clone(&peak_reads),
            Arc::clone(&read_log),
        );
        let file = Hdf5File::from_storage_with_options(
            spy,
            OpenOptions::default()
                .with_chunk_cache_bytes(0)
                .with_cache_advice(CacheAdvice::StreamEvict),
        )
        .unwrap();
        let (name, shape) = find_chunked_dataset_name(&file);
        let ds = file.dataset(&name).unwrap();
        let full_sel = SliceInfo {
            selections: shape
                .iter()
                .map(|&d| SliceInfoElem::Slice {
                    start: 0,
                    end: d,
                    step: 1,
                })
                .collect(),
        };
        if file_idx == 0 {
            expected_all = ds
                .read_array_uncached::<i32>()
                .unwrap()
                .into_raw_vec_and_offset()
                .0;
        }
        let plan = ds
            .prepare_chunk_slice_plan::<i32>(
                &full_sel,
                DEFAULT_COALESCE_MAX_GAP_BYTES,
                DEFAULT_COALESCE_MAX_SPAN_BYTES,
            )
            .unwrap()
            .unwrap();
        datasets.push(ds);
        plans.push(plan);
    }

    // Clear metadata-scan reads so we measure strictly chunk-fetch concurrency and order.
    read_log.lock().clear();
    peak_reads.store(0, Ordering::SeqCst);

    let per_file_elems = expected_all.len();
    let mut out = vec![0i32; per_file_elems * datasets.len()];
    let out_base_addr = out.as_mut_ptr() as usize;
    let out_byte_len = std::mem::size_of_val(out.as_slice());

    let mut tasks = Vec::new();
    for (file_idx, plan) in plans.iter().enumerate() {
        for span_idx in 0..plan.span_count() {
            let start = plan.span_bounds(span_idx).unwrap().0;
            tasks.push((file_idx, start, span_idx));
        }
    }
    tasks.sort_unstable_by_key(|&(file_idx, start, _)| (file_idx, start));
    assert!(tasks.len() >= 3);

    let max_prefetch_bytes = 64 * 1024;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    pool.install(|| {
        run_bounded_prefetch_pipeline(
            tasks.len(),
            1,
            8,
            max_prefetch_bytes,
            |pos| {
                let (file_idx, _, span_idx) = tasks[pos];
                let prefetched = plans[file_idx].fetch_span(&datasets[file_idx], span_idx)?;
                let bytes = prefetched.total_bytes();
                Ok(Some(((file_idx, prefetched), bytes)))
            },
            |(file_idx, prefetched)| {
                let file_byte_len = per_file_elems * std::mem::size_of::<i32>();
                let dst_ptr = (out_base_addr + file_idx * file_byte_len) as *mut u8;
                debug_assert!(file_idx * file_byte_len + file_byte_len <= out_byte_len);
                // SAFETY: `out` outlives `pool.install` and each `(file_idx, span_idx)`
                // scatters into strictly disjoint coordinates.
                unsafe {
                    plans[file_idx].decode_prefetched_span_into_raw(
                        &datasets[file_idx],
                        prefetched,
                        dst_ptr,
                        file_byte_len,
                        None,
                        None,
                    )
                }
            },
        )
        .unwrap();
    });

    assert_eq!(peak_reads.load(Ordering::SeqCst), 1);
    let recorded = read_log.lock().clone();
    assert!(!recorded.is_empty());
    for pair in recorded.windows(2) {
        assert!(
            (pair[0].0, pair[0].1) <= (pair[1].0, pair[1].1),
            "reads out of monotonic (file_idx, offset) order: {:?} -> {:?}",
            pair[0],
            pair[1]
        );
    }
    for file_idx in 0..datasets.len() {
        let slice = &out[file_idx * per_file_elems..(file_idx + 1) * per_file_elems];
        assert_eq!(slice, expected_all.as_slice());
    }
}

struct MediumOverrideStorage {
    inner: Arc<SpyStorage>,
    medium: hdf5_reader::StorageMedium,
}

impl Storage for MediumOverrideStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        self.inner.read_range_into(offset, dst)
    }

    fn prefetch_range(&self, offset: u64, len: usize) {
        self.inner.prefetch_range(offset, len);
    }

    fn storage_medium(&self) -> hdf5_reader::StorageMedium {
        self.medium
    }
}

#[test]
fn single_file_decoupled_read_orders_spans_and_suppresses_tape_prefetch() {
    let path = fixture_path("large_chunked.h5");
    if !path.exists() {
        return;
    }
    let bytes = std::fs::read(&path).unwrap();
    let active_reads = Arc::new(AtomicUsize::new(0));
    let peak_reads = Arc::new(AtomicUsize::new(0));
    let read_log = Arc::new(Mutex::new(Vec::new()));
    let spy = SpyStorage::new(
        bytes.clone(),
        0,
        Duration::from_millis(1),
        Arc::clone(&active_reads),
        Arc::clone(&peak_reads),
        Arc::clone(&read_log),
    );
    let tape_storage = Arc::new(MediumOverrideStorage {
        inner: Arc::clone(&spy),
        medium: hdf5_reader::StorageMedium::TapeOrOffline,
    });
    let file = Hdf5File::from_storage_with_options(
        tape_storage,
        OpenOptions::default().with_chunk_cache_bytes(0),
    )
    .unwrap();
    assert_eq!(
        file.storage_medium(),
        hdf5_reader::StorageMedium::TapeOrOffline
    );
    let (name, shape) = find_chunked_dataset_name(&file);
    let ds = file.dataset(&name).unwrap();
    let full_sel = SliceInfo {
        selections: shape
            .iter()
            .map(|&d| SliceInfoElem::Slice {
                start: 0,
                end: d,
                step: 1,
            })
            .collect(),
    };
    let expected = ds.read_array_uncached::<i32>().unwrap();

    // Clear metadata reads before verifying single-file decoupled execution order.
    read_log.lock().clear();
    spy.prefetch_log.lock().clear();
    peak_reads.store(0, Ordering::SeqCst);

    let (decoupled, used_pipeline) = ds
        .read_slice_decoupled::<i32>(&full_sel, 1, 4, 4096)
        .unwrap();
    assert!(used_pipeline);
    assert_eq!(decoupled, expected);
    assert_eq!(peak_reads.load(Ordering::SeqCst), 1);
    let recorded = read_log.lock().clone();
    assert!(recorded.len() >= 2);
    for pair in recorded.windows(2) {
        assert!(
            pair[0].1 <= pair[1].1,
            "single-file reads out of ascending offset order: {:?} -> {:?}",
            pair[0],
            pair[1]
        );
    }

    // TapeOrOffline must suppress wide speculative prefetch_range hints.
    let mut dst = vec![0i32; expected.len()];
    ds.read_slice_into(&full_sel, &mut dst).unwrap();
    assert!(spy.prefetch_log.lock().is_empty());

    // Coupled fast path (io_concurrency >= compute_threads) reports false and matches bit-exact.
    let (coupled, used_coupled_pipeline) = ds
        .read_slice_decoupled::<i32>(&full_sel, 4, 4, 4096)
        .unwrap();
    assert!(!used_coupled_pipeline);
    assert_eq!(coupled, expected);
}

#[test]
fn coalesced_chunk_span_enforces_security_limits_before_storage_read() {
    use hdf5_reader::SecurityLimits;

    let path = fixture_path("large_chunked.h5");
    if !path.exists() {
        return;
    }
    let bytes = std::fs::read(&path).unwrap();
    let probe_file = Hdf5File::from_bytes(&bytes).unwrap();
    let (name, shape) = find_chunked_dataset_name(&probe_file);
    let probe_ds = probe_file.dataset(&name).unwrap();
    let expected = probe_ds.read_array::<i32>().unwrap();
    let sel = SliceInfo {
        selections: shape
            .iter()
            .map(|&d| SliceInfoElem::Slice {
                start: 0,
                end: d,
                step: 1,
            })
            .collect(),
    };

    // Prepare a valid plan, then verify prepare/execute_span_into_raw/fetch_span
    // all enforce tight max_chunk_bytes with ResourceLimit BEFORE storage.read_range.
    let file_plan = Hdf5File::from_storage_with_options(
        SpyStorage::single(bytes.clone()),
        OpenOptions::default()
            .with_chunk_cache_bytes(0)
            .with_security_limits(SecurityLimits::untrusted()),
    )
    .unwrap();
    let ds_plan = file_plan.dataset(&name).unwrap();
    let slice_plan = ds_plan
        .prepare_chunk_slice_plan::<i32>(
            &sel,
            DEFAULT_COALESCE_MAX_GAP_BYTES,
            DEFAULT_COALESCE_MAX_SPAN_BYTES,
        )
        .unwrap()
        .unwrap();

    let spy = SpyStorage::single(bytes.clone());
    let file = Hdf5File::from_storage_with_options(
        spy.clone(),
        OpenOptions::default()
            .with_chunk_cache_bytes(0)
            .with_security_limits(SecurityLimits::untrusted().with_max_chunk_bytes(16)),
    )
    .unwrap();
    let ds = file.dataset(&name).unwrap();
    spy.read_log.lock().clear();

    let Err(err_plan) = ds.prepare_chunk_slice_plan::<i32>(
        &sel,
        DEFAULT_COALESCE_MAX_GAP_BYTES,
        DEFAULT_COALESCE_MAX_SPAN_BYTES,
    ) else {
        panic!("expected ResourceLimit");
    };
    assert!(
        err_plan.is_resource_limit(),
        "expected ResourceLimit, got {err_plan}"
    );
    spy.read_log.lock().clear();

    let mut dst = vec![0i32; expected.len()];
    let byte_len = dst.len() * std::mem::size_of::<i32>();
    // SAFETY: `dst` is exclusively owned and has `byte_len` writable bytes.
    let err = unsafe {
        slice_plan.execute_span_into_raw(
            &ds,
            0,
            dst.as_mut_ptr().cast::<u8>(),
            byte_len,
            None,
            None,
        )
    }
    .unwrap_err();
    assert!(err.is_resource_limit(), "expected ResourceLimit, got {err}");
    assert!(
        spy.read_log.lock().is_empty(),
        "storage.read_range must not be called for oversized chunks: {:?}",
        spy.read_log.lock()
    );

    let Err(err_fetch) = slice_plan.fetch_span(&ds, 0) else {
        panic!("expected ResourceLimit");
    };
    assert!(
        err_fetch.is_resource_limit(),
        "expected ResourceLimit, got {err_fetch}"
    );
    assert!(spy.read_log.lock().is_empty());

    // Valid spans under generous limits remain bit-exact and coalesced.
    let spy_ok = SpyStorage::single(bytes);
    let file_ok = Hdf5File::from_storage_with_options(
        spy_ok.clone(),
        OpenOptions::default()
            .with_chunk_cache_bytes(0)
            .with_security_limits(SecurityLimits::untrusted()),
    )
    .unwrap();
    let ds_ok = file_ok.dataset(&name).unwrap();
    let plan_ok = ds_ok
        .prepare_chunk_slice_plan::<i32>(
            &sel,
            DEFAULT_COALESCE_MAX_GAP_BYTES,
            DEFAULT_COALESCE_MAX_SPAN_BYTES,
        )
        .unwrap()
        .unwrap();
    spy_ok.read_log.lock().clear();
    let mut out_ok = vec![0i32; expected.len()];
    for span_idx in 0..plan_ok.span_count() {
        // SAFETY: `out_ok` is exclusively owned and spans write disjoint regions.
        unsafe {
            plan_ok
                .execute_span_into_raw(
                    &ds_ok,
                    span_idx,
                    out_ok.as_mut_ptr().cast::<u8>(),
                    out_ok.len() * std::mem::size_of::<i32>(),
                    None,
                    None,
                )
                .unwrap();
        }
    }
    assert_eq!(out_ok.as_slice(), expected.as_slice().unwrap());
    assert!(!spy_ok.read_log.lock().is_empty());
}

#[test]
fn chunk_slice_plan_rejects_wrong_rank_and_matches_strided_col_major() {
    let path = fixture_path("large_chunked.h5");
    if !path.exists() {
        return;
    }
    let file = Hdf5File::open(&path).unwrap();
    let (name, shape) = find_chunked_dataset_name(&file);
    assert!(shape.len() >= 2);
    let ds = file.dataset(&name).unwrap();
    let rows = shape[0].min(4) as usize;
    let cols = shape[1].min(5) as usize;
    let mut selections: Vec<SliceInfoElem> = vec![
        SliceInfoElem::Slice {
            start: 0,
            end: rows as u64,
            step: 1,
        },
        SliceInfoElem::Slice {
            start: 0,
            end: cols as u64,
            step: 1,
        },
    ];
    for _ in 2..shape.len() {
        selections.push(SliceInfoElem::Slice {
            start: 0,
            end: 1,
            step: 1,
        });
    }
    let sel = SliceInfo { selections };
    let ref_arr = ds.read_slice::<i32>(&sel).unwrap();
    let slice_plan = ds
        .prepare_chunk_slice_plan::<i32>(
            &sel,
            DEFAULT_COALESCE_MAX_GAP_BYTES,
            DEFAULT_COALESCE_MAX_SPAN_BYTES,
        )
        .unwrap()
        .unwrap();

    // Wrong rank dst_strides must return Err(InvalidData).
    let total = rows * cols;
    let mut col_dst = vec![0i32; total];
    let byte_len = col_dst.len() * std::mem::size_of::<i32>();
    // SAFETY: `col_dst` is exclusively owned and sized to `byte_len`.
    let rank_err = unsafe {
        slice_plan.execute_span_into_raw(
            &ds,
            0,
            col_dst.as_mut_ptr().cast::<u8>(),
            byte_len,
            Some(&[1]),
            None,
        )
    }
    .unwrap_err();
    assert!(matches!(rank_err, Error::InvalidData(_)));

    // Column-major dst_strides across leading 2 axes (trailing dims size 1).
    let mut col_strides = vec![1usize; shape.len()];
    col_strides[0] = 1;
    col_strides[1] = rows;
    for span_idx in 0..slice_plan.span_count() {
        // SAFETY: `col_dst` is exclusively owned and sized to `byte_len`.
        unsafe {
            slice_plan
                .execute_span_into_raw(
                    &ds,
                    span_idx,
                    col_dst.as_mut_ptr().cast::<u8>(),
                    byte_len,
                    Some(&col_strides),
                    None,
                )
                .unwrap();
        }
    }
    let ref_slice = ref_arr.as_slice().unwrap();
    for r in 0..rows {
        for c in 0..cols {
            assert_eq!(col_dst[r + c * rows], ref_slice[r * cols + c]);
        }
    }

    // Column-major via fetch_span + decode_prefetched_span_into_raw.
    let mut col_pref = vec![0i32; total];
    for span_idx in 0..slice_plan.span_count() {
        let prefetched = slice_plan.fetch_span(&ds, span_idx).unwrap();
        // SAFETY: `col_pref` is exclusively owned and sized to `byte_len`.
        unsafe {
            slice_plan
                .decode_prefetched_span_into_raw(
                    &ds,
                    prefetched,
                    col_pref.as_mut_ptr().cast::<u8>(),
                    byte_len,
                    Some(&col_strides),
                    None,
                )
                .unwrap();
        }
    }
    assert_eq!(col_pref, col_dst);
}

#[test]
fn mmap_storage_new_is_not_file_backed_ro_and_preserves_anon_pages() {
    let mut anon = memmap2::MmapMut::map_anon(4096).unwrap();
    anon.fill(0x5A);
    let ro = anon.make_read_only().unwrap();
    let store = MmapStorage::new(ro);
    assert!(!store.is_file_backed_ro());
    store.release_range(0, 4096);
    let buf = store.read_range(0, 64).unwrap();
    assert!(buf.as_ref().iter().all(|&b| b == 0x5A));
}
