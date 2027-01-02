#![cfg(any(feature = "netcdf4", feature = "hdf4"))]

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use io_guard::FileOpenPolicy;
use netcdf_reader::{
    classic::ClassicFile, Error, NcFile, NcFormat, NcOpenOptions, NcSliceInfo, NcSliceInfoElem,
    NcStorageMode, Storage, StorageBuffer,
};

fn pad4(len: usize) -> usize {
    (4 - (len % 4)) % 4
}

fn push_name(buf: &mut Vec<u8>, name: &str, cdf5: bool) {
    let b = name.as_bytes();
    if cdf5 {
        buf.extend_from_slice(&(b.len() as u64).to_be_bytes());
    } else {
        buf.extend_from_slice(&(b.len() as u32).to_be_bytes());
    }
    buf.extend_from_slice(b);
    buf.resize(buf.len() + pad4(b.len()), 0);
}

fn push_count(buf: &mut Vec<u8>, val: u64, cdf5: bool) {
    if cdf5 {
        buf.extend_from_slice(&val.to_be_bytes());
    } else {
        buf.extend_from_slice(&(val as u32).to_be_bytes());
    }
}

/// Build a valid classic file (CDF-1, CDF-2, or CDF-5) with:
/// - non-record 2D `f32` variable `grid[rows, cols]`
/// - record variable `target[t, n]` (`f32`)
/// - record variable `spacer[t, s]` (`i8`) to control inter-record byte gap
fn build_gapped_record_classic(
    format: NcFormat,
    n_t: usize,
    target_elems: usize,
    spacer_bytes: usize,
    grid_rows: usize,
    grid_cols: usize,
) -> Vec<u8> {
    let cdf5 = format == NcFormat::Cdf5;
    let offset64 = matches!(format, NcFormat::Offset64 | NcFormat::Cdf5);
    let magic = match format {
        NcFormat::Classic => b"CDF\x01",
        NcFormat::Offset64 => b"CDF\x02",
        NcFormat::Cdf5 => b"CDF\x05",
        _ => unreachable!(),
    };

    let mut hdr = Vec::new();
    hdr.extend_from_slice(magic);
    push_count(&mut hdr, n_t as u64, cdf5);

    let dims = [
        ("t", 0u64),
        ("n", target_elems as u64),
        ("s", spacer_bytes as u64),
        ("r", grid_rows as u64),
        ("c", grid_cols as u64),
    ];
    hdr.extend_from_slice(&0x0000_000Au32.to_be_bytes());
    push_count(&mut hdr, dims.len() as u64, cdf5);
    for (name, len) in dims {
        push_name(&mut hdr, name, cdf5);
        push_count(&mut hdr, len, cdf5);
    }

    // No global attributes.
    hdr.extend_from_slice(&0u32.to_be_bytes());
    push_count(&mut hdr, 0, cdf5);

    let grid_bytes = grid_rows * grid_cols * 4;
    let grid_padded = grid_bytes + pad4(grid_bytes);
    let target_bytes = target_elems * 4;
    let target_padded = target_bytes + pad4(target_bytes);
    let spacer_padded = spacer_bytes + pad4(spacer_bytes);

    let var_defs: &[(&str, &[u64], u32, u64)] = &[
        ("grid", &[3, 4], 5, grid_padded as u64),
        ("target", &[0, 1], 5, target_padded as u64),
        ("spacer", &[0, 2], 1, spacer_padded as u64),
    ];

    let mut offset_positions = Vec::new();
    hdr.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
    push_count(&mut hdr, var_defs.len() as u64, cdf5);
    for (name, dimids, code, vsize) in var_defs {
        push_name(&mut hdr, name, cdf5);
        push_count(&mut hdr, dimids.len() as u64, cdf5);
        for &d in *dimids {
            push_count(&mut hdr, d, cdf5);
        }
        hdr.extend_from_slice(&0u32.to_be_bytes());
        push_count(&mut hdr, 0, cdf5);
        hdr.extend_from_slice(&code.to_be_bytes());
        push_count(&mut hdr, *vsize, cdf5);
        offset_positions.push(hdr.len());
        if offset64 {
            hdr.extend_from_slice(&0u64.to_be_bytes());
        } else {
            hdr.extend_from_slice(&0u32.to_be_bytes());
        }
    }

    let grid_off = hdr.len() as u64;
    let target_off = grid_off + grid_padded as u64;
    let spacer_off = target_off + target_padded as u64;
    let offsets = [grid_off, target_off, spacer_off];
    for (pos, off) in offset_positions.into_iter().zip(offsets) {
        if offset64 {
            hdr[pos..pos + 8].copy_from_slice(&off.to_be_bytes());
        } else {
            hdr[pos..pos + 4].copy_from_slice(&(off as u32).to_be_bytes());
        }
    }

    for r in 0..grid_rows {
        for c in 0..grid_cols {
            let v = (r * grid_cols + c) as f32 * 0.25 + 1.0;
            hdr.extend_from_slice(&v.to_be_bytes());
        }
    }
    hdr.resize(hdr.len() + pad4(grid_bytes), 0);

    let mut spacer_fill = vec![0u8; spacer_padded];
    for (i, b) in spacer_fill.iter_mut().enumerate().take(spacer_bytes) {
        *b = ((i * 7 + 3) % 127) as u8;
    }
    for t in 0..n_t {
        for n in 0..target_elems {
            let v = (t * 10_000 + n) as f32 * 0.5 - 3.0;
            hdr.extend_from_slice(&v.to_be_bytes());
        }
        hdr.resize(hdr.len() + pad4(target_bytes), 0);
        hdr.extend_from_slice(&spacer_fill);
    }

    hdr
}

enum InjectedFailure {
    None,
    Io,
    UnexpectedEof,
}

struct CountingStorage {
    data: Arc<Vec<u8>>,
    rtt: Duration,
    max_concurrency: usize,
    failure: InjectedFailure,
    read_range_calls: AtomicUsize,
    read_range_into_calls: AtomicUsize,
    read_ranges_into_calls: AtomicUsize,
    round_trips: AtomicUsize,
    multi_call_sizes: Mutex<Vec<(usize, usize)>>,
}

impl CountingStorage {
    fn new(data: Vec<u8>) -> Arc<Self> {
        Self::with_latency(data, Duration::ZERO, 8)
    }

    fn with_latency(data: Vec<u8>, rtt: Duration, max_concurrency: usize) -> Arc<Self> {
        Arc::new(Self {
            data: Arc::new(data),
            rtt,
            max_concurrency: max_concurrency.max(1),
            failure: InjectedFailure::None,
            read_range_calls: AtomicUsize::new(0),
            read_range_into_calls: AtomicUsize::new(0),
            read_ranges_into_calls: AtomicUsize::new(0),
            round_trips: AtomicUsize::new(0),
            multi_call_sizes: Mutex::new(Vec::new()),
        })
    }

    fn failing(data: Vec<u8>, failure: InjectedFailure) -> Arc<Self> {
        Arc::new(Self {
            data: Arc::new(data),
            rtt: Duration::ZERO,
            max_concurrency: 4,
            failure,
            read_range_calls: AtomicUsize::new(0),
            read_range_into_calls: AtomicUsize::new(0),
            read_ranges_into_calls: AtomicUsize::new(0),
            round_trips: AtomicUsize::new(0),
            multi_call_sizes: Mutex::new(Vec::new()),
        })
    }

    fn reset_counts(&self) {
        self.read_range_calls.store(0, Ordering::SeqCst);
        self.read_range_into_calls.store(0, Ordering::SeqCst);
        self.read_ranges_into_calls.store(0, Ordering::SeqCst);
        self.round_trips.store(0, Ordering::SeqCst);
        self.multi_call_sizes.lock().unwrap().clear();
    }
}

impl Storage for CountingStorage {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.read_range_calls.fetch_add(1, Ordering::SeqCst);
        self.round_trips.fetch_add(1, Ordering::SeqCst);
        if !self.rtt.is_zero() {
            thread::sleep(self.rtt);
        }
        let start = offset as usize;
        let end = start.saturating_add(len);
        if end > self.data.len() {
            return Err(hdf5_reader::error::Error::UnexpectedEof {
                offset,
                needed: len as u64,
                available: self.data.len().saturating_sub(start) as u64,
            });
        }
        Ok(StorageBuffer::from_vec(self.data[start..end].to_vec()))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        self.read_range_into_calls.fetch_add(1, Ordering::SeqCst);
        self.round_trips.fetch_add(1, Ordering::SeqCst);
        if !self.rtt.is_zero() {
            thread::sleep(self.rtt);
        }
        let start = offset as usize;
        let end = start.saturating_add(dst.len());
        if end > self.data.len() {
            return Err(hdf5_reader::error::Error::UnexpectedEof {
                offset,
                needed: dst.len() as u64,
                available: self.data.len().saturating_sub(start) as u64,
            });
        }
        dst.copy_from_slice(&self.data[start..end]);
        Ok(())
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> hdf5_reader::error::Result<()> {
        self.read_ranges_into_calls.fetch_add(1, Ordering::SeqCst);
        let total_bytes: usize = ops.iter().map(|(_, b)| b.len()).sum();
        self.multi_call_sizes
            .lock()
            .unwrap()
            .push((ops.len(), total_bytes));
        match self.failure {
            InjectedFailure::Io => {
                return Err(hdf5_reader::error::Error::Io(std::io::Error::new(
                    std::io::ErrorKind::ConnectionReset,
                    "injected multi-range io failure",
                )));
            }
            InjectedFailure::UnexpectedEof => {
                let (offset, len) = ops.first().map_or((0, 0), |(o, b)| (*o, b.len()));
                return Err(hdf5_reader::error::Error::UnexpectedEof {
                    offset,
                    needed: len as u64,
                    available: 0,
                });
            }
            InjectedFailure::None => {}
        }
        let dispatches = ops.len().div_ceil(self.max_concurrency);
        self.round_trips.fetch_add(dispatches, Ordering::SeqCst);
        if !self.rtt.is_zero() {
            thread::sleep(self.rtt * (dispatches as u32));
        }
        for (offset, dst) in ops.iter_mut() {
            let start = *offset as usize;
            let end = start.saturating_add(dst.len());
            if end > self.data.len() {
                return Err(hdf5_reader::error::Error::UnexpectedEof {
                    offset: *offset,
                    needed: dst.len() as u64,
                    available: self.data.len().saturating_sub(start) as u64,
                });
            }
            dst.copy_from_slice(&self.data[start..end]);
        }
        Ok(())
    }

    fn storage_kind(&self) -> &'static str {
        "counting_range"
    }
}

#[test]
fn non_coalesceable_records_and_spans_dispatch_via_read_ranges_into() {
    // Inter-record gap = 80 KiB (> 64 KiB COALESCE_MAX_GAP_BYTES) -> non-coalesceable.
    // Non-record grid: 8 rows x 20_000 cols (80 KiB per row) -> strided row slices are non-coalesceable.
    let raw = build_gapped_record_classic(NcFormat::Offset64, 12, 256, 80 * 1024, 8, 20_000);
    let storage = CountingStorage::new(raw.clone());
    let cf = ClassicFile::from_storage(storage.clone(), NcFormat::Offset64).unwrap();
    let ref_cf = ClassicFile::from_bytes(&raw, NcFormat::Offset64).unwrap();

    // 1. Full record variable (uninitialized allocation path) -> 1 read_ranges_into call.
    storage.reset_counts();
    let got = cf.read_variable::<f32>("target").unwrap();
    let expected = ref_cf.read_variable::<f32>("target").unwrap();
    assert_eq!(got, expected);
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 1);
    assert_eq!(storage.read_range_calls.load(Ordering::SeqCst), 0);
    assert_eq!(storage.read_range_into_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        *storage.multi_call_sizes.lock().unwrap(),
        vec![(12, 12 * 256 * 4)]
    );

    // 2. Full record variable (initialized direct zero-copy path) -> 1 read_ranges_into call.
    storage.reset_counts();
    let mut dst = vec![0.0f32; 12 * 256];
    cf.read_variable_into::<f32>("target", &mut dst).unwrap();
    assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 1);
    assert_eq!(storage.read_range_calls.load(Ordering::SeqCst), 0);
    assert_eq!(storage.read_range_into_calls.load(Ordering::SeqCst), 0);

    // 3. Strided record hyperslab slice (non-contiguous inner slab) -> 1 read_ranges_into call.
    let rec_slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 1,
                end: 12,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 10,
                end: 138,
                step: 1,
            },
        ],
    };
    let expected_rec_slice = ref_cf
        .read_variable_slice::<f32>("target", &rec_slice)
        .unwrap();
    storage.reset_counts();
    let got_rec_slice = cf.read_variable_slice::<f32>("target", &rec_slice).unwrap();
    assert_eq!(got_rec_slice, expected_rec_slice);
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 1);
    assert_eq!(storage.read_range_calls.load(Ordering::SeqCst), 0);

    storage.reset_counts();
    let mut slice_dst = vec![0.0f32; expected_rec_slice.len()];
    cf.read_variable_slice_into::<f32>("target", &rec_slice, &mut slice_dst)
        .unwrap();
    assert_eq!(slice_dst.as_slice(), expected_rec_slice.as_slice().unwrap());
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 1);
    assert_eq!(storage.read_range_into_calls.load(Ordering::SeqCst), 0);

    // 4. Non-record variable strided hyperslab slice (non-coalesceable row spans).
    let grid_slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 8,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 100,
                end: 200,
                step: 1,
            },
        ],
    };
    let expected_grid_slice = ref_cf
        .read_variable_slice::<f32>("grid", &grid_slice)
        .unwrap();
    storage.reset_counts();
    let got_grid_slice = cf.read_variable_slice::<f32>("grid", &grid_slice).unwrap();
    assert_eq!(got_grid_slice, expected_grid_slice);
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 1);
    assert_eq!(storage.read_range_calls.load(Ordering::SeqCst), 0);

    // 5. Single-range contiguous read stays on the single-range fast path (0 read_ranges_into calls).
    storage.reset_counts();
    let single_rec = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Index(3),
            NcSliceInfoElem::Slice {
                start: 0,
                end: 256,
                step: 1,
            },
        ],
    };
    let got_single = cf
        .read_variable_slice::<f32>("target", &single_rec)
        .unwrap();
    assert_eq!(
        got_single,
        ref_cf
            .read_variable_slice::<f32>("target", &single_rec)
            .unwrap()
    );
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn large_multi_record_reads_split_into_bounded_memory_groups_without_rayon_fanout() {
    // 24 records x 1 MiB target + 80 KiB spacer -> 24 MiB total target data (> 16 MiB budget
    // and > 1 MiB Rayon threshold). Should split into 2 bounded read_ranges_into calls
    // (16 MiB + 8 MiB), NOT 24 individual calls and NOT 24 Rayon chunks.
    let target_elems = 256 * 1024; // 1 MiB of f32 per record
    let raw = build_gapped_record_classic(NcFormat::Offset64, 24, target_elems, 80 * 1024, 2, 2);
    let storage = CountingStorage::new(raw.clone());
    let cf = ClassicFile::from_storage(storage.clone(), NcFormat::Offset64).unwrap();
    let ref_cf = ClassicFile::from_bytes(&raw, NcFormat::Offset64).unwrap();

    storage.reset_counts();
    let got = cf.read_variable::<f32>("target").unwrap();
    assert_eq!(got, ref_cf.read_variable::<f32>("target").unwrap());

    let sizes = storage.multi_call_sizes.lock().unwrap().clone();
    assert_eq!(
        storage.read_ranges_into_calls.load(Ordering::SeqCst),
        2,
        "expected 2 bounded multi-range calls for 24 MiB total, got {sizes:?}"
    );
    assert_eq!(storage.read_range_calls.load(Ordering::SeqCst), 0);
    assert_eq!(storage.read_range_into_calls.load(Ordering::SeqCst), 0);
    for &(_count, bytes) in &sizes {
        assert!(
            bytes <= 16 * 1024 * 1024,
            "single multi-range call exceeded 16 MiB budget: {bytes}"
        );
    }
}

#[test]
fn coalesced_windows_spanning_multiple_4mib_windows_dispatch_together() {
    // Coalesceable gap (16 KiB <= 64 KiB), record size = 512 KiB -> ~7 records per 4 MiB window.
    // 16 records -> 3 coalesced windows (~11 MiB total <= 16 MiB budget) -> 1 read_ranges_into call.
    let target_elems = 128 * 1024; // 512 KiB of f32 per record
    let raw = build_gapped_record_classic(NcFormat::Offset64, 16, target_elems, 16 * 1024, 2, 2);
    let storage = CountingStorage::new(raw.clone());
    let cf = ClassicFile::from_storage(storage.clone(), NcFormat::Offset64).unwrap();
    let ref_cf = ClassicFile::from_bytes(&raw, NcFormat::Offset64).unwrap();

    storage.reset_counts();
    let got = cf.read_variable::<f32>("target").unwrap();
    assert_eq!(got, ref_cf.read_variable::<f32>("target").unwrap());
    assert_eq!(storage.read_ranges_into_calls.load(Ordering::SeqCst), 1);
    let sizes = storage.multi_call_sizes.lock().unwrap().clone();
    assert_eq!(sizes.len(), 1);
    assert!(
        sizes[0].0 >= 2 && sizes[0].0 <= 4,
        "expected multiple coalesced windows in one call, got {sizes:?}"
    );
}

#[test]
fn initialized_and_uninitialized_reads_match_across_all_backings_and_formats() {
    for format in [NcFormat::Classic, NcFormat::Offset64, NcFormat::Cdf5] {
        // Test both coalesced (16 KiB spacer) and non-coalesced (80 KiB spacer) layouts.
        for spacer_bytes in [16 * 1024usize, 80 * 1024usize] {
            let raw = build_gapped_record_classic(format, 6, 128, spacer_bytes, 6, 64);

            let mut tmp = tempfile::NamedTempFile::new().unwrap();
            tmp.write_all(&raw).unwrap();
            tmp.flush().unwrap();

            let cf_bytes = ClassicFile::from_bytes(&raw, format).unwrap();
            let cf_mmap = ClassicFile::open(tmp.path(), format).unwrap();
            let cf_file = ClassicFile::from_file_with_policy(
                tmp.reopen().unwrap(),
                Some(tmp.path()),
                format,
                FileOpenPolicy::default(),
            )
            .unwrap();
            let cf_range =
                ClassicFile::from_storage(CountingStorage::new(raw.clone()), format).unwrap();

            let ref_target = cf_bytes.read_variable::<f32>("target").unwrap();
            let ref_spacer = cf_bytes.read_variable::<i8>("spacer").unwrap();

            let rec_slice = NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 6,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 5,
                        end: 105,
                        step: 3,
                    },
                ],
            };
            let ref_rec_slice = cf_bytes
                .read_variable_slice::<f32>("target", &rec_slice)
                .unwrap();

            let grid_slice = NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 6,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 4,
                        end: 60,
                        step: 2,
                    },
                ],
            };
            let ref_grid_slice = cf_bytes
                .read_variable_slice::<f32>("grid", &grid_slice)
                .unwrap();

            for (label, cf) in [
                ("bytes", &cf_bytes),
                ("mmap", &cf_mmap),
                ("file", &cf_file),
                ("range", &cf_range),
            ] {
                // Full multi-byte variable (uninit + init)
                let got_target = cf.read_variable::<f32>("target").unwrap();
                assert_eq!(
                    got_target.as_slice().unwrap(),
                    ref_target.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} target uninit"
                );
                let mut target_into = vec![-1.0f32; ref_target.len()];
                cf.read_variable_into::<f32>("target", &mut target_into)
                    .unwrap();
                assert_eq!(
                    target_into.as_slice(),
                    ref_target.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} target into"
                );

                // Full 1-byte variable (uninit + init)
                let got_spacer = cf.read_variable::<i8>("spacer").unwrap();
                assert_eq!(
                    got_spacer.as_slice().unwrap(),
                    ref_spacer.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} spacer uninit"
                );
                let mut spacer_into = vec![0i8; ref_spacer.len()];
                cf.read_variable_into::<i8>("spacer", &mut spacer_into)
                    .unwrap();
                assert_eq!(
                    spacer_into.as_slice(),
                    ref_spacer.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} spacer into"
                );

                // Record variable strided slice (uninit + init)
                let got_rec_slice = cf.read_variable_slice::<f32>("target", &rec_slice).unwrap();
                assert_eq!(
                    got_rec_slice.as_slice().unwrap(),
                    ref_rec_slice.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} rec_slice uninit"
                );
                let mut rec_slice_into = vec![-1.0f32; ref_rec_slice.len()];
                cf.read_variable_slice_into::<f32>("target", &rec_slice, &mut rec_slice_into)
                    .unwrap();
                assert_eq!(
                    rec_slice_into.as_slice(),
                    ref_rec_slice.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} rec_slice into"
                );

                // Non-record variable strided slice (uninit + init)
                let got_grid_slice = cf.read_variable_slice::<f32>("grid", &grid_slice).unwrap();
                assert_eq!(
                    got_grid_slice.as_slice().unwrap(),
                    ref_grid_slice.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} grid_slice uninit"
                );
                let mut grid_slice_into = vec![-1.0f32; ref_grid_slice.len()];
                cf.read_variable_slice_into::<f32>("grid", &grid_slice, &mut grid_slice_into)
                    .unwrap();
                assert_eq!(
                    grid_slice_into.as_slice(),
                    ref_grid_slice.as_slice().unwrap(),
                    "format={format:?} spacer={spacer_bytes} backing={label} grid_slice into"
                );
            }
        }
    }
}

#[test]
fn multi_range_errors_preserve_io_eof_and_budget_variants() {
    let raw = build_gapped_record_classic(NcFormat::Offset64, 6, 128, 80 * 1024, 4, 4);

    // 1. Underlying I/O error from read_ranges_into propagates as Error::Io (or Hdf5::Io).
    let failing_io = CountingStorage::failing(raw.clone(), InjectedFailure::Io);
    let cf_fail = ClassicFile::from_storage(failing_io, NcFormat::Offset64).unwrap();
    let err = cf_fail.read_variable::<f32>("target").unwrap_err();
    assert!(
        matches!(
            err,
            Error::Io(_) | Error::Hdf5(hdf5_reader::error::Error::Io(_))
        ),
        "expected Io error variant, got {err:?}"
    );

    // 2. Runtime UnexpectedEof from read_ranges_into propagates cleanly.
    let failing_eof = CountingStorage::failing(raw.clone(), InjectedFailure::UnexpectedEof);
    let cf_eof = ClassicFile::from_storage(failing_eof, NcFormat::Offset64).unwrap();
    let eof_err = cf_eof.read_variable::<f32>("target").unwrap_err();
    assert!(
        matches!(
            eof_err,
            Error::UnexpectedEof { .. }
                | Error::Hdf5(hdf5_reader::error::Error::UnexpectedEof { .. })
        ),
        "expected UnexpectedEof error variant, got {eof_err:?}"
    );

    // 3. Truncated file is rejected with InvalidData.
    let truncated = raw[..raw.len() - 64].to_vec();
    let trunc_err = ClassicFile::from_storage(CountingStorage::new(truncated), NcFormat::Offset64)
        .err()
        .expect("truncated classic file should fail");
    assert!(
        matches!(
            trunc_err,
            Error::InvalidData(_) | Error::UnexpectedEof { .. }
        ),
        "expected InvalidData or UnexpectedEof on truncated classic file, got {trunc_err:?}"
    );

    // 3. max_read_bytes budget is enforced via NcOpenOptions on File storage.
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&raw).unwrap();
    tmp.flush().unwrap();
    let opts = NcOpenOptions::default()
        .with_storage_mode(NcStorageMode::File)
        .with_max_read_bytes(1024);
    let limited = NcFile::open_with_options(tmp.path(), opts).unwrap();
    let budget_err = limited.read_variable::<f32>("target").unwrap_err();
    assert!(
        matches!(budget_err, Error::InvalidData(_)),
        "expected InvalidData for max_read_bytes breach, got {budget_err:?}"
    );
}

#[test]
#[ignore = "benchmark harness for before/after classic multi-range measurements"]
fn bench_classic_multi_record_range_and_file() {
    // 1. Simulated-latency Range storage: 32 records, 4 KiB target + 96 KiB spacer (> 64 KiB gap).
    let raw = build_gapped_record_classic(NcFormat::Offset64, 32, 1024, 96 * 1024, 4, 4);
    let sim = CountingStorage::with_latency(raw.clone(), Duration::from_millis(2), 8);
    let cf = ClassicFile::from_storage(sim.clone(), NcFormat::Offset64).unwrap();
    sim.reset_counts();

    let t0 = Instant::now();
    let arr = cf.read_variable::<f32>("target").unwrap();
    let range_uninit_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let uninit_rr = sim.read_range_calls.load(Ordering::SeqCst);
    let uninit_rri = sim.read_range_into_calls.load(Ordering::SeqCst);
    let uninit_multi = sim.read_ranges_into_calls.load(Ordering::SeqCst);
    let uninit_rtts = sim.round_trips.load(Ordering::SeqCst);
    assert_eq!(arr.len(), 32 * 1024);

    sim.reset_counts();
    let mut dst = vec![0.0f32; 32 * 1024];
    let t1 = Instant::now();
    cf.read_variable_into::<f32>("target", &mut dst).unwrap();
    let range_into_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let into_rr = sim.read_range_calls.load(Ordering::SeqCst);
    let into_rri = sim.read_range_into_calls.load(Ordering::SeqCst);
    let into_multi = sim.read_ranges_into_calls.load(Ordering::SeqCst);
    let into_rtts = sim.round_trips.load(Ordering::SeqCst);

    // Strided hyperslab slice (non-coalesceable spans): every 2nd record, columns 0..512.
    sim.reset_counts();
    let slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 32,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 512,
                step: 1,
            },
        ],
    };
    let t2 = Instant::now();
    let sliced = cf.read_variable_slice::<f32>("target", &slice).unwrap();
    let slice_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let slice_rtts = sim.round_trips.load(Ordering::SeqCst);
    let slice_multi = sim.read_ranges_into_calls.load(Ordering::SeqCst);
    assert_eq!(sliced.len(), 16 * 512);

    // 2. Local positional File: 512 records, 4 KiB target + 96 KiB spacer (~51 MiB file).
    let file_raw = build_gapped_record_classic(NcFormat::Offset64, 512, 1024, 96 * 1024, 4, 4);
    let mut tmp = tempfile::NamedTempFile::new().unwrap();
    tmp.write_all(&file_raw).unwrap();
    tmp.flush().unwrap();
    let file_cf = ClassicFile::from_file(
        tmp.reopen().unwrap(),
        file_raw.len() as u64,
        NcFormat::Offset64,
    )
    .unwrap();
    // Warmup
    let _ = file_cf.read_variable::<f32>("target").unwrap();
    let iters = 20;
    let mut file_dst = vec![0.0f32; 512 * 1024];
    let t3 = Instant::now();
    for _ in 0..iters {
        file_cf
            .read_variable_into::<f32>("target", &mut file_dst)
            .unwrap();
    }
    let file_into_ms = t3.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let t4 = Instant::now();
    for _ in 0..iters {
        let _ = file_cf.read_variable::<f32>("target").unwrap();
    }
    let file_uninit_ms = t4.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    eprintln!(
        "BENCH_RESULT range_uninit_ms={range_uninit_ms:.2} rr={uninit_rr} rri={uninit_rri} multi={uninit_multi} rtts={uninit_rtts}"
    );
    eprintln!(
        "BENCH_RESULT range_into_ms={range_into_ms:.2} rr={into_rr} rri={into_rri} multi={into_multi} rtts={into_rtts}"
    );
    eprintln!("BENCH_RESULT range_slice_ms={slice_ms:.2} multi={slice_multi} rtts={slice_rtts}");
    eprintln!("BENCH_RESULT file_into_ms={file_into_ms:.3} file_uninit_ms={file_uninit_ms:.3}");
}
