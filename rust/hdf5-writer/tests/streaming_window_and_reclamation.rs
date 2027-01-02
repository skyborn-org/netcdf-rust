//! Tests for bounded-window parallel chunk compression, coalescing free-space
//! reclamation, superblock v3 consistency flags, and pre-write validation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Cursor, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AppenderOptions, AttributeBuilder, CompressionBatchConfig, DatasetBuilder, FilterDescription,
    FreeSpaceConfig, Hdf5Appender, Hdf5Builder, Hdf5Writer, StreamingDatasetDef,
    StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE, FILTER_SHUFFLE,
    SB_CONSISTENCY_SWMR_WRITE_ACCESS, SB_CONSISTENCY_WRITE_ACCESS, UNLIMITED,
};

struct TrackingAllocator;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates allocation and deallocation directly to `System` while
// updating atomic live/peak byte counters without allocating.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded verbatim to the system allocator.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: forwarded verbatim to the system allocator.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded verbatim to the system allocator.
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            if new_size >= layout.size() {
                let diff = new_size - layout.size();
                let live = LIVE_BYTES.fetch_add(diff, Ordering::Relaxed) + diff;
                PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        out
    }
}

#[global_allocator]
static ALLOC: TrackingAllocator = TrackingAllocator;

fn reset_peak_tracker() -> usize {
    let cur = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(cur, Ordering::SeqCst);
    cur
}

/// Virtual seekable sink that records cursor/EOF without buffering payload
/// bytes in RAM, enabling multi-hundred-MiB streaming memory tests without
/// gigabyte memory or disk usage.
struct CountingSink {
    pos: u64,
    len: u64,
}

impl CountingSink {
    fn new() -> Self {
        Self { pos: 0, len: 0 }
    }
}

impl Write for CountingSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = u64::try_from(buf.len()).unwrap_or(0);
        self.pos = self.pos.saturating_add(n);
        self.len = self.len.max(self.pos);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Seek for CountingSink {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(p) => p,
            SeekFrom::End(off) => {
                if off >= 0 {
                    self.len.saturating_add(off as u64)
                } else {
                    self.len.saturating_sub(off.unsigned_abs())
                }
            }
            SeekFrom::Current(off) => {
                if off >= 0 {
                    self.pos.saturating_add(off as u64)
                } else {
                    self.pos.saturating_sub(off.unsigned_abs())
                }
            }
        };
        self.pos = next;
        Ok(next)
    }
}

fn deflate(level: u32) -> FilterDescription {
    FilterDescription {
        id: FILTER_DEFLATE,
        name: None,
        client_data: vec![level],
    }
}

fn shuffle(width: u32) -> FilterDescription {
    FilterDescription {
        id: FILTER_SHUFFLE,
        name: None,
        client_data: vec![width],
    }
}

#[test]
fn streaming_large_filtered_chunks_bound_peak_memory() {
    let chunk_bytes: usize = 1024 * 1024;
    let total_chunks: usize = 64;
    let chunk_elems = (chunk_bytes / 4) as u64;
    let def = StreamingDatasetDef::typed::<f32>("big", vec![chunk_elems * total_chunks as u64])
        .chunked(vec![chunk_elems])
        .filter(deflate(1));

    let batch_cfg = CompressionBatchConfig {
        max_batch_chunks: Some(2),
        max_batch_bytes: Some(2 * chunk_bytes),
        ..CompressionBatchConfig::default()
    };

    let mut writer = StreamingHdf5Writer::create(
        CountingSink::new(),
        vec![def],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap()
    .with_batch_config(batch_cfg)
    .unwrap();
    let id = writer.dataset_id("big").unwrap();

    // Reuse one 1 MiB chunk buffer repeatedly to isolate writer-side allocation.
    let raw = vec![0u8; chunk_bytes];
    let coords_store: Vec<Vec<u64>> = (0..total_chunks).map(|i| vec![i as u64]).collect();
    let refs: Vec<(&[u64], &[u8])> = coords_store
        .iter()
        .map(|c| (c.as_slice(), raw.as_slice()))
        .collect();

    let baseline = reset_peak_tracker();
    writer.write_chunk_refs(id, &refs).unwrap();
    let peak_delta = PEAK_BYTES.load(Ordering::SeqCst).saturating_sub(baseline);
    let _sink = writer.finish().unwrap();

    // Peak writer heap growth must remain strictly bounded by a small multiple
    // of the 2-chunk window rather than scaling to the 64 MiB logical stream.
    let bound = 24 * chunk_bytes;
    assert!(
        peak_delta < bound,
        "peak writer allocation {peak_delta} bytes exceeded bounded limit {bound} bytes"
    );
}

#[test]
fn flush_pending_is_deterministic_across_multiple_partial_chunks() {
    let run_once = || {
        let def = StreamingDatasetDef::typed::<f32>("field", vec![8, 64])
            .chunked(vec![4, 16])
            .filter(shuffle(4))
            .filter(deflate(2));
        let mut writer = StreamingHdf5Writer::create(
            Cursor::new(Vec::new()),
            vec![def],
            vec![],
            vec![],
            WriteOptions::default(),
        )
        .unwrap()
        .with_batch_config(CompressionBatchConfig {
            max_batch_chunks: Some(3),
            ..CompressionBatchConfig::default()
        })
        .unwrap();
        let id = writer.dataset_id("field").unwrap();
        // Write only partial rows across every chunk so all 8 chunks stay pending.
        let mut slab = Vec::with_capacity(2 * 64 * 4);
        for r in 0..2 {
            for c in 0..64 {
                slab.extend_from_slice(&((r * 100 + c) as f32).to_le_bytes());
            }
        }
        writer.write_slab(id, &[0, 0], &[2, 64], &slab).unwrap();
        writer.write_slab(id, &[4, 0], &[2, 64], &slab).unwrap();
        writer.flush_pending().unwrap();
        writer.finish().unwrap().into_inner()
    };

    let bytes_a = run_once();
    let bytes_b = run_once();
    assert_eq!(bytes_a, bytes_b, "flush_pending must be deterministic");

    let file = Hdf5File::from_bytes(&bytes_a).unwrap();
    let arr = file.dataset("/field").unwrap().read_array::<f32>().unwrap();
    assert_eq!(arr.shape(), &[8, 64]);
    assert_eq!(arr[[0, 5]], 5.0);
    assert_eq!(arr[[1, 17]], 117.0);
    assert_eq!(arr[[4, 63]], 63.0);
}

#[test]
fn repeated_single_row_filtered_updates_stabilize_file_size() {
    let n_rows = 40u64;
    let n_cols = 256u64;
    let initial: Vec<f32> = (0..(n_rows * n_cols)).map(|i| (i % 97) as f32).collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("series", vec![n_rows, n_cols], &initial)
                .unwrap()
                .max_shape(vec![UNLIMITED, n_cols])
                .chunked(vec![10, 64])
                .filter(shuffle(4))
                .filter(deflate(3)),
        )
        .into_plan()
        .unwrap();
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();

    let run_updates = |reuse_free_space: bool| {
        let opts = AppenderOptions {
            free_space: FreeSpaceConfig {
                enabled: reuse_free_space,
                ..FreeSpaceConfig::default()
            },
            ..AppenderOptions::default()
        };
        let mut app = Hdf5Appender::open_with_options(Cursor::new(bytes.clone()), opts).unwrap();
        let mut sizes = Vec::new();
        for iter in 0..100u32 {
            let mut row = Vec::with_capacity(n_cols as usize * 4);
            for col in 0..n_cols {
                let val = (iter * 7 + col as u32) as f32 * 0.25;
                row.extend_from_slice(&val.to_le_bytes());
            }
            let target_row = (iter as u64) % n_rows;
            app.write_slab("series", &[target_row, 0], &[1, n_cols], &row)
                .unwrap();
            sizes.push(app.current_eof());
        }
        let free_bytes = app.free_space_bytes();
        let out = app.finish().unwrap().into_inner();
        (out, sizes, free_bytes)
    };

    let (reclaimed_bytes, reclaimed_sizes, free_bytes) = run_updates(true);
    let (_unreclaimed_bytes, unreclaimed_sizes, _) = run_updates(false);

    let early_eof = reclaimed_sizes[19];
    let late_eof = reclaimed_sizes[99];
    assert!(
        free_bytes > 0,
        "free-space allocator should track freed blocks"
    );
    assert!(
        late_eof < unreclaimed_sizes[99],
        "free-space reclamation ({late_eof}) must keep file much smaller than append-only ({})",
        unreclaimed_sizes[99]
    );
    // After warm-up, 80 more single-row updates should add minimal or zero EOF growth.
    let late_growth = late_eof.saturating_sub(early_eof);
    let unreclaimed_late_growth = unreclaimed_sizes[99].saturating_sub(unreclaimed_sizes[19]);
    assert!(
        late_growth * 4 < unreclaimed_late_growth,
        "reclaimed late growth ({late_growth}) should stabilize vs unreclaimed ({unreclaimed_late_growth})"
    );

    // Final file must decode cleanly via hdf5-reader with the latest written values.
    let file = Hdf5File::from_bytes(&reclaimed_bytes).unwrap();
    let arr = file
        .dataset("/series")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(arr.shape(), &[n_rows as usize, n_cols as usize]);
    let last_iter = 99u32;
    let last_row = (last_iter as usize) % (n_rows as usize);
    assert_eq!(arr[[last_row, 3]], (last_iter * 7 + 3) as f32 * 0.25);
}

#[test]
fn superblock_v3_consistency_flags_and_pre_validation() {
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("x", vec![8], &[1_i32, 2, 3, 4, 5, 6, 7, 8])
                .unwrap()
                .max_shape(vec![UNLIMITED])
                .chunked(vec![4])
                .filter(deflate(1)),
        )
        .into_plan()
        .unwrap();
    let mut base = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();

    // Rewrite superblock as v3 with clean flags (0x00).
    let root_addr = u64::from_le_bytes(base[36..44].try_into().unwrap());
    let eof_addr = u64::from_le_bytes(base[28..36].try_into().unwrap());
    let v3_clean = encode_superblock_v3_for_test(0, root_addr, eof_addr);
    base[..48].copy_from_slice(&v3_clean);

    // Opening with bit 0x01 or 0x04 set must fail by default, and succeed with override.
    assert_eq!(SB_CONSISTENCY_SWMR_WRITE_ACCESS, 0x04);
    for flag in [
        SB_CONSISTENCY_WRITE_ACCESS,
        SB_CONSISTENCY_SWMR_WRITE_ACCESS,
        SB_CONSISTENCY_WRITE_ACCESS | SB_CONSISTENCY_SWMR_WRITE_ACCESS,
    ] {
        let mut dirty = base.clone();
        let sb = encode_superblock_v3_for_test(flag, root_addr, eof_addr);
        dirty[..48].copy_from_slice(&sb);
        assert!(
            Hdf5Appender::open(Cursor::new(dirty.clone())).is_err(),
            "flag {flag:#x} must be rejected on open"
        );
        let app = Hdf5Appender::open_with_options(
            Cursor::new(dirty),
            AppenderOptions {
                allow_dirty_consistency_flags: true,
                ..AppenderOptions::default()
            },
        )
        .unwrap();
        assert_eq!(app.consistency_flags(), flag);
    }

    // Pre-validation failure must leave file bytes and EOF completely untouched.
    let mut app = Hdf5Appender::open(Cursor::new(base.clone())).unwrap();
    let before_eof = app.current_eof();
    assert!(app.write_slab("x", &[0], &[3], &[0u8; 4]).is_err());
    assert_eq!(app.current_eof(), before_eof);
    let untouched = app.finish().unwrap().into_inner();
    assert_eq!(untouched, base);

    // Real file open with sync_on_mutation toggles and clears v3 bit 0x01 cleanly.
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), &base).unwrap();
    let rw = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(tmp.path())
        .unwrap();
    let mut fapp = Hdf5Appender::open_file_with_options(
        rw,
        AppenderOptions {
            sync_on_mutation: true,
            ..AppenderOptions::default()
        },
    )
    .unwrap();
    assert_eq!(fapp.superblock_version(), 3);
    fapp.write_slab(
        "x",
        &[8],
        &[2],
        &[9_i32.to_le_bytes(), 10_i32.to_le_bytes()].concat(),
    )
    .unwrap();
    assert_eq!(fapp.consistency_flags(), 0);
    drop(fapp.finish().unwrap());

    let updated = std::fs::read(tmp.path()).unwrap();
    assert_eq!(
        updated[11], 0,
        "clean finish must clear consistency flag bit 0x01"
    );
    let reader = Hdf5File::from_bytes(&updated).unwrap();
    assert_eq!(
        reader
            .dataset("/x")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    );
}

#[test]
fn superblock_v3_rejected_mutation_keeps_clean_and_failed_write_stays_dirty() {
    // 1. Minimal v3 file whose root OHDR has no message with room for an OCHK
    //    continuation (single 22-byte message leaves 2 < 4 remainder bytes).
    let root_addr = 48u64;
    let mut ohdr = Vec::new();
    ohdr.extend_from_slice(b"OHDR");
    ohdr.push(2); // version
    ohdr.push(0); // flags: 1-byte chunk0 len, no creation order tracking
    ohdr.push(22); // chunk0 size = 1 message (4B header + 18B payload)
    ohdr.extend_from_slice(&[0x02, 18, 0, 0]); // MSG_LINK_INFO, size 18
    ohdr.extend_from_slice(&[0, 0]); // version 0, flags 0
    ohdr.extend_from_slice(&u64::MAX.to_le_bytes()); // fractal heap addr = undef
    ohdr.extend_from_slice(&u64::MAX.to_le_bytes()); // v2 btree addr = undef
    let ohdr_sum = hdf5_core::jenkins_lookup3(&ohdr);
    ohdr.extend_from_slice(&ohdr_sum.to_le_bytes());
    let eof = root_addr + ohdr.len() as u64;
    let mut tight = encode_superblock_v3_for_test(0, root_addr, eof);
    tight.extend_from_slice(&ohdr);

    let mut app = Hdf5Appender::open(Cursor::new(tight)).unwrap();
    let err = app
        .set_attribute("/", &AttributeBuilder::scalar("k", 7_i32).unwrap())
        .unwrap_err();
    assert!(
        err.to_string().contains("no message large enough"),
        "unexpected error: {err}"
    );
    assert_eq!(app.consistency_flags(), 0);
    let after_reject = app.finish().unwrap().into_inner();
    assert_eq!(
        after_reject[11], 0,
        "validation rejection must not leave SB_CONSISTENCY_WRITE_ACCESS set"
    );

    // 2. Forced mid-write I/O failure after the dirty flag is persisted must
    //    keep bit 0x01 set across finish() so reopening rejects the file.
    struct FailingAfterDirtyWrite {
        inner: Cursor<Vec<u8>>,
        arm: bool,
        failed: bool,
    }
    impl std::io::Read for FailingAfterDirtyWrite {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }
    impl std::io::Seek for FailingAfterDirtyWrite {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }
    impl std::io::Write for FailingAfterDirtyWrite {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.arm && self.inner.position() >= 48 {
                self.failed = true;
                self.arm = false;
                return Err(std::io::Error::other("injected mid-mutation failure"));
            }
            self.inner.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("x", vec![8], &[1_i32, 2, 3, 4, 5, 6, 7, 8])
                .unwrap()
                .max_shape(vec![UNLIMITED])
                .chunked(vec![4]),
        )
        .into_plan()
        .unwrap();
    let mut base = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();
    let root_addr = u64::from_le_bytes(base[36..44].try_into().unwrap());
    let eof_addr = u64::from_le_bytes(base[28..36].try_into().unwrap());
    base[..48].copy_from_slice(&encode_superblock_v3_for_test(0, root_addr, eof_addr));
    let mut app = Hdf5Appender::open(FailingAfterDirtyWrite {
        inner: Cursor::new(base),
        arm: true,
        failed: false,
    })
    .unwrap();
    assert_eq!(app.superblock_version(), 3);
    assert!(app
        .write_slab(
            "x",
            &[8],
            &[2],
            &[9_i32.to_le_bytes(), 10_i32.to_le_bytes()].concat(),
        )
        .is_err());
    assert_ne!(
        app.consistency_flags() & SB_CONSISTENCY_WRITE_ACCESS,
        0,
        "failed mutation must keep dirty bit set"
    );
    let sink = app.finish().unwrap();
    assert!(sink.failed);
    let dirty_bytes = sink.inner.into_inner();
    assert_ne!(
        dirty_bytes[11] & SB_CONSISTENCY_WRITE_ACCESS,
        0,
        "finish() must preserve SB_CONSISTENCY_WRITE_ACCESS after a failed mutation"
    );
    assert!(
        Hdf5Appender::open(Cursor::new(dirty_bytes.clone())).is_err(),
        "reopening dirty file without override must fail"
    );
    let recovered = Hdf5Appender::open_with_options(
        Cursor::new(dirty_bytes),
        AppenderOptions {
            allow_dirty_consistency_flags: true,
            ..AppenderOptions::default()
        },
    )
    .unwrap();
    assert_ne!(
        recovered.consistency_flags() & SB_CONSISTENCY_WRITE_ACCESS,
        0
    );
}

fn encode_superblock_v3_for_test(flags: u8, root_addr: u64, eof_addr: u64) -> Vec<u8> {
    let mut sb = vec![0u8; 48];
    sb[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    sb[8] = 3;
    sb[9] = 8;
    sb[10] = 8;
    sb[11] = flags;
    sb[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
    sb[28..36].copy_from_slice(&eof_addr.to_le_bytes());
    sb[36..44].copy_from_slice(&root_addr.to_le_bytes());
    let sum = hdf5_core::jenkins_lookup3(&sb[..44]);
    sb[44..48].copy_from_slice(&sum.to_le_bytes());
    sb
}

#[test]
fn streaming_supports_dense_storage_and_modern_chunk_indexes() {
    use hdf5_writer::{ChunkIndexFormat, DenseStorageConfig, FileSpaceStrategy};

    let dense_cfg = DenseStorageConfig {
        max_compact_links: 1,
        min_dense_links: 1,
        max_compact_attrs: 1,
        min_dense_attrs: 1,
        ..DenseStorageConfig::default()
    };
    for idx_fmt in [
        ChunkIndexFormat::V4FixedArray,
        ChunkIndexFormat::V5FixedArray,
        ChunkIndexFormat::V4BTreeV2,
        ChunkIndexFormat::V5BTreeV2,
        ChunkIndexFormat::V4ExtensibleArray,
        ChunkIndexFormat::V5ExtensibleArray,
        ChunkIndexFormat::V4SingleChunk,
        ChunkIndexFormat::V5SingleChunk,
    ] {
        let shape = if matches!(
            idx_fmt,
            ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk
        ) {
            vec![4u64, 4]
        } else {
            vec![8u64, 8]
        };
        let vals: Vec<f32> = (0..(shape[0] * shape[1])).map(|i| i as f32).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut def = StreamingDatasetDef::typed::<f32>("grid", shape.clone())
            .chunked(vec![4, 4])
            .attribute(AttributeBuilder::scalar("a0", 1_i32).unwrap())
            .attribute(AttributeBuilder::scalar("a1", 2_i32).unwrap())
            .attribute(AttributeBuilder::scalar("a2", 3_i32).unwrap());
        def = def.filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![3],
        });
        let extra = StreamingDatasetDef::typed::<f32>("extra", vec![2]);
        let opts = WriteOptions::default()
            .with_dense_storage(Some(dense_cfg))
            .with_chunk_index_format(idx_fmt);
        let mut writer = StreamingHdf5Writer::create(
            Cursor::new(Vec::new()),
            vec![def, extra],
            vec![
                AttributeBuilder::scalar("g0", 10_i32).unwrap(),
                AttributeBuilder::scalar("g1", 20_i32).unwrap(),
            ],
            vec![],
            opts,
        )
        .unwrap();
        let gid = writer.dataset_id("grid").unwrap();
        let eid = writer.dataset_id("extra").unwrap();
        writer.write_slab(gid, &[0, 0], &shape, &bytes).unwrap();
        writer.write_contiguous_at(eid, 0, &[0u8; 8]).unwrap();
        let out = writer.finish().unwrap().into_inner();
        let h5 = Hdf5File::from_bytes(&out).unwrap();
        assert_eq!(h5.root_group().unwrap().attributes().unwrap().len(), 2);
        let ds = h5.dataset("/grid").unwrap();
        assert_eq!(ds.attributes().len(), 3);
        let got: Vec<f32> = ds.read_array::<f32>().unwrap().iter().copied().collect();
        assert_eq!(got, vals, "{idx_fmt:?}");
    }

    // Unsupported implicit streaming index must fail cleanly.
    let imp_def = StreamingDatasetDef::typed::<f32>("grid", vec![4, 4]).chunked(vec![2, 2]);
    let err = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![imp_def],
        vec![],
        vec![],
        WriteOptions::default().with_chunk_index_format(ChunkIndexFormat::V4Implicit),
    );
    assert!(matches!(
        err,
        Err(hdf5_writer::Error::UnsupportedFeature(_))
    ));

    // AlignmentHint + paged file space must satisfy both constraints simultaneously:
    // small chunks (< page_size) are aligned without straddling a page boundary,
    // and large chunks (>= page_size) align to lcm(alignment, page_size).
    let align_hint = hdf5_writer::AlignmentHint::new(0, 6144).unwrap();
    let page = FileSpaceStrategy::page(4096).unwrap();
    let mut b = Hdf5Builder::new();
    let small_data: Vec<f32> = (0..128).map(|i| i as f32).collect();
    let large_data: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    b = b.dataset(
        DatasetBuilder::typed_data("small_chunk", vec![128], &small_data)
            .unwrap()
            .chunked(vec![128]),
    );
    b = b.dataset(
        DatasetBuilder::typed_data("large_chunk", vec![1024], &large_data)
            .unwrap()
            .chunked(vec![1024]),
    );
    let aligned_bytes = Hdf5Writer::new(
        Cursor::new(Vec::new()),
        WriteOptions::default()
            .with_alignment(Some(align_hint))
            .with_file_space(page),
    )
    .finish(b.into_plan().unwrap())
    .unwrap()
    .into_inner();
    let h5 = Hdf5File::from_bytes(&aligned_bytes).unwrap();
    let small_ch = &h5.chunk_manifest("/small_chunk").unwrap().chunks[0];
    assert_eq!(small_ch.offset % 6144, 0);
    assert_eq!(
        small_ch.offset / 4096,
        (small_ch.offset + small_ch.length - 1) / 4096,
        "small chunk must not straddle a 4096-byte page boundary"
    );
    let large_ch = &h5.chunk_manifest("/large_chunk").unwrap().chunks[0];
    assert_eq!(large_ch.offset % 6144, 0);
    assert_eq!(large_ch.offset % 4096, 0);
}

#[test]
fn fixed_array_layout_message_page_bits_matches_fahd() {
    use hdf5_writer::ChunkIndexFormat;

    let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let mut b = Hdf5Builder::new();
    b = b.dataset(
        DatasetBuilder::typed_data("arr", vec![8, 8], &vals)
            .unwrap()
            .chunked(vec![4, 4])
            .chunk_index_format(ChunkIndexFormat::V4FixedArray),
    );
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(b.into_plan().unwrap())
        .unwrap()
        .into_inner();
    let fahd_pos = bytes.windows(4).position(|w| w == b"FAHD").unwrap();
    let fahd_page_bits = bytes[fahd_pos + 7];
    assert_eq!(fahd_page_bits, 0);
    // Layout v4 chunked message (ver=4, class=2, flags=0, ndims=2, dim_bytes=1, dims=4,4, idx_type=3, page_bits)
    let layout_pos = bytes
        .windows(9)
        .position(|w| {
            w[0] == 4
                && w[1] == 2
                && w[2] == 0
                && w[3] == 2
                && w[4] == 1
                && w[5] == 4
                && w[6] == 4
                && w[7] == 3
        })
        .unwrap();
    assert_eq!(bytes[layout_pos + 8], fahd_page_bits);
}

#[test]
fn group_relocation_refuses_multi_hard_link_group() {
    let mut b = Hdf5Builder::new();
    b = b.dataset(DatasetBuilder::typed_data("grp/v", vec![2], &[1_i32, 2]).unwrap());
    b = b.link(hdf5_writer::LinkBuilder::hard("grp_alias", "grp"));
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(b.into_plan().unwrap())
        .unwrap()
        .into_inner();
    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    let new_ds = StreamingDatasetDef::typed::<i32>("grp/extra", vec![2]);
    let raw: Vec<u8> = [3_i32, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let err = app.add_dataset(&new_ds, Some(&raw), &std::collections::BTreeMap::new());
    assert!(
        matches!(err, Err(hdf5_writer::Error::UnsupportedFeature(_))),
        "expected UnsupportedFeature when relocating multi-linked group, got {err:?}"
    );
}

#[test]
fn ochk_compaction_tracks_shifted_attribute_info_creation_index() {
    let mut b = Hdf5Builder::new();
    let mut ds = DatasetBuilder::typed_data("v", vec![4], &[1_i32, 2, 3, 4]).unwrap();
    ds = ds.attribute(AttributeBuilder::fixed_string("lead_attr", "x".repeat(40)));
    b = b.dataset(ds);
    let bytes = Hdf5Writer::new(
        Cursor::new(Vec::new()),
        WriteOptions::default().with_creation_order(true),
    )
    .finish(b.into_plan().unwrap())
    .unwrap()
    .into_inner();
    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    for i in 0..4usize {
        app.set_attribute(
            "/v",
            &AttributeBuilder::fixed_string(format!("extra_{i}"), "y".repeat(32)),
        )
        .unwrap();
    }
    let out = app.finish().unwrap().into_inner();
    let h5 = Hdf5File::from_bytes(&out).unwrap();
    let attrs = h5.dataset("/v").unwrap().attributes();
    assert_eq!(attrs.len(), 5);
}

#[test]
fn v4_in_place_indexed_refuses_stale_nonzero_filter_mask() {
    use hdf5_writer::ChunkIndexFormat;

    let vals: Vec<i32> = vec![7; 64];
    let mut b = Hdf5Builder::new();
    b = b.dataset(
        DatasetBuilder::typed_data("arr", vec![8, 8], &vals)
            .unwrap()
            .chunked(vec![4, 4])
            .chunk_index_format(ChunkIndexFormat::V4BTreeV2)
            .filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            }),
    );
    let mut bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(b.into_plan().unwrap())
        .unwrap()
        .into_inner();
    // Flip chunk (0, 0)'s filter_mask in the B-tree v2 leaf (BTLF type 11: addr(8)+size(8)+mask(4)+coords(16)).
    let btlf_pos = bytes.windows(4).position(|w| w == b"BTLF").unwrap();
    let bthd_pos = bytes.windows(4).position(|w| w == b"BTHD").unwrap();
    let rec_size =
        u16::from_le_bytes(bytes[bthd_pos + 10..bthd_pos + 12].try_into().unwrap()) as usize;
    let num_recs =
        u16::from_le_bytes(bytes[bthd_pos + 24..bthd_pos + 26].try_into().unwrap()) as usize;
    let fm_off = btlf_pos + 6 + 8 + 8;
    bytes[fm_off..fm_off + 4].copy_from_slice(&1u32.to_le_bytes());
    let csum_pos = btlf_pos + 6 + num_recs * rec_size;
    let new_sum = hdf5_core::jenkins_lookup3(&bytes[btlf_pos..csum_pos]);
    bytes[csum_pos..csum_pos + 4].copy_from_slice(&new_sum.to_le_bytes());

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    let slab_bytes: Vec<u8> = [7_i32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    let err = app.write_slab("/arr", &[0, 0], &[4, 4], &slab_bytes);
    assert!(
        matches!(err, Err(hdf5_writer::Error::UnsupportedFeature(_))),
        "expected UnsupportedFeature for non-zero filter_mask, got {err:?}"
    );
}

#[test]
fn v4_extensible_array_and_fixed_array_roundtrip_with_max_shape() {
    use hdf5_reader::{SliceInfo, SliceInfoElem};
    use hdf5_writer::ChunkIndexFormat;

    // 1. Extensible Array with non-axis-0 unlimited dimension: shape=[4, 6], max_shape=[4, UNLIMITED], chunk=[2, 2].
    let vals_non_axis0: Vec<f64> = (0..24).map(|i| i as f64 + 0.5).collect();
    let mut b1 = Hdf5Builder::new();
    b1 = b1.dataset(
        DatasetBuilder::typed_data("non_axis0", vec![4, 6], &vals_non_axis0)
            .unwrap()
            .chunked(vec![2, 2])
            .max_shape(vec![4, UNLIMITED])
            .chunk_index_format(ChunkIndexFormat::V4ExtensibleArray),
    );
    let bytes1 = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(b1.into_plan().unwrap())
        .unwrap()
        .into_inner();
    let h5_1 = Hdf5File::from_bytes(&bytes1).unwrap();
    let ds_1 = h5_1.dataset("/non_axis0").unwrap();
    let got_1: Vec<f64> = ds_1.read_array::<f64>().unwrap().iter().copied().collect();
    assert_eq!(got_1, vals_non_axis0);
    let slice_1 = ds_1
        .read_slice::<f64>(&SliceInfo {
            selections: vec![
                SliceInfoElem::Slice {
                    start: 2,
                    end: 4,
                    step: 1,
                },
                SliceInfoElem::Slice {
                    start: 2,
                    end: 6,
                    step: 1,
                },
            ],
        })
        .unwrap();
    let vals_ref = &vals_non_axis0;
    let expected_slice_1: Vec<f64> = (2..4)
        .flat_map(|r| (2..6).map(move |c| vals_ref[r * 6 + c]))
        .collect();
    assert_eq!(
        slice_1.iter().copied().collect::<Vec<_>>(),
        expected_slice_1
    );

    // 2. Streaming Extensible Array with max_shape[1] > shape[1]: shape=[4, 4], max_shape=[UNLIMITED, 8], chunk=[2, 2].
    let vals_ea_max: Vec<f64> = (0..16).map(|i| (i as f64) * 2.0).collect();
    let raw_ea_max: Vec<u8> = vals_ea_max.iter().flat_map(|v| v.to_le_bytes()).collect();
    let def_ea = StreamingDatasetDef::typed::<f64>("ea_max", vec![4, 4])
        .chunked(vec![2, 2])
        .max_shape(vec![UNLIMITED, 8]);
    let mut sw = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![def_ea],
        vec![],
        vec![],
        WriteOptions::default().with_chunk_index_format(ChunkIndexFormat::V4ExtensibleArray),
    )
    .unwrap();
    let sid = sw.dataset_id("ea_max").unwrap();
    sw.write_slab(sid, &[0, 0], &[4, 4], &raw_ea_max).unwrap();
    let bytes2 = sw.finish().unwrap().into_inner();
    let h5_2 = Hdf5File::from_bytes(&bytes2).unwrap();
    let ds_2 = h5_2.dataset("/ea_max").unwrap();
    let got_2: Vec<f64> = ds_2.read_array::<f64>().unwrap().iter().copied().collect();
    assert_eq!(got_2, vals_ea_max);

    // 3. Fixed Array with max_shape > shape: shape=[4, 4], max_shape=[8, 8], chunk=[2, 2],
    //    plus Hdf5Appender::write_slab on chunk (1, 0) (`origin=[2, 0], shape=[2, 2]`).
    let mut vals_fa: Vec<f64> = (0..16).map(|i| i as f64 + 10.0).collect();
    let mut b3 = Hdf5Builder::new();
    b3 = b3.dataset(
        DatasetBuilder::typed_data("fa_max", vec![4, 4], &vals_fa)
            .unwrap()
            .chunked(vec![2, 2])
            .max_shape(vec![8, 8])
            .chunk_index_format(ChunkIndexFormat::V4FixedArray),
    );
    let bytes3 = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(b3.into_plan().unwrap())
        .unwrap()
        .into_inner();

    let h5_3 = Hdf5File::from_bytes(&bytes3).unwrap();
    let ds_3 = h5_3.dataset("/fa_max").unwrap();
    assert_eq!(
        ds_3.read_array::<f64>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vals_fa
    );
    let slice_3 = ds_3
        .read_slice::<f64>(&SliceInfo {
            selections: vec![
                SliceInfoElem::Slice {
                    start: 2,
                    end: 4,
                    step: 1,
                },
                SliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
            ],
        })
        .unwrap();
    assert_eq!(
        slice_3.iter().copied().collect::<Vec<_>>(),
        vec![vals_fa[8], vals_fa[9], vals_fa[12], vals_fa[13]]
    );

    let mut app = Hdf5Appender::open(Cursor::new(bytes3)).unwrap();
    let patch_vals = [100.0_f64, 101.0, 102.0, 103.0];
    let patch_bytes: Vec<u8> = patch_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    app.write_slab("/fa_max", &[2, 0], &[2, 2], &patch_bytes)
        .unwrap();
    let updated_bytes = app.finish().unwrap().into_inner();
    vals_fa[8] = 100.0;
    vals_fa[9] = 101.0;
    vals_fa[12] = 102.0;
    vals_fa[13] = 103.0;
    let h5_updated = Hdf5File::from_bytes(&updated_bytes).unwrap();
    let got_updated: Vec<f64> = h5_updated
        .dataset("/fa_max")
        .unwrap()
        .read_array::<f64>()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(got_updated, vals_fa);
}
