use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::error::{Error, Result};
use hdf5_reader::storage::{BytesStorage, Storage, StorageBuffer};
use hdf5_reader::{Hdf5File, OpenOptions};

struct CountingStorage {
    inner: BytesStorage,
    rtt: Duration,
    read_range_calls: Mutex<usize>,
    read_range_into_calls: Mutex<usize>,
    read_ranges_into_sizes: Mutex<Vec<usize>>,
}

impl CountingStorage {
    fn new(data: Vec<u8>) -> Arc<Self> {
        Self::with_rtt(data, Duration::ZERO)
    }

    fn with_rtt(data: Vec<u8>, rtt: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner: BytesStorage::new(data),
            rtt,
            read_range_calls: Mutex::new(0),
            read_range_into_calls: Mutex::new(0),
            read_ranges_into_sizes: Mutex::new(Vec::new()),
        })
    }

    fn reset_counts(&self) {
        *self.read_range_calls.lock().unwrap() = 0;
        *self.read_range_into_calls.lock().unwrap() = 0;
        self.read_ranges_into_sizes.lock().unwrap().clear();
    }

    fn read_range_count(&self) -> usize {
        *self.read_range_calls.lock().unwrap()
    }

    fn read_ranges_into_sizes(&self) -> Vec<usize> {
        self.read_ranges_into_sizes.lock().unwrap().clone()
    }
}

impl Storage for CountingStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> Result<StorageBuffer> {
        if !self.rtt.is_zero() {
            std::thread::sleep(self.rtt);
        }
        *self.read_range_calls.lock().unwrap() += 1;
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if !self.rtt.is_zero() {
            std::thread::sleep(self.rtt);
        }
        *self.read_range_into_calls.lock().unwrap() += 1;
        self.inner.read_range_into(offset, dst)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        if !self.rtt.is_zero() {
            std::thread::sleep(self.rtt);
        }
        self.read_ranges_into_sizes.lock().unwrap().push(ops.len());
        self.inner.read_ranges_into(ops)
    }
}

fn encode_gcol(payload: &[u8], min_size: usize) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1u16.to_le_bytes()); // index = 1
    body.extend_from_slice(&1u16.to_le_bytes()); // ref_count = 1
    body.extend_from_slice(&[0u8; 4]); // reserved
    body.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    body.extend_from_slice(payload);
    let padded = (payload.len() + 7) & !7;
    body.resize(body.len() + (padded - payload.len()), 0);
    body.extend_from_slice(&0u16.to_le_bytes()); // free-space sentinel

    let total_len = (16 + body.len()).max(min_size);
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"GCOL");
    out.push(1);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&(total_len as u64).to_le_bytes());
    out.extend_from_slice(&body);
    out.resize(total_len, 0);
    out
}

fn encode_ohdr(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (msg_type, payload) in msgs {
        body.push(*msg_type);
        body.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        body.push(0);
        body.extend_from_slice(payload);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"OHDR");
    out.push(2);
    out.push(1); // 2-byte chunk0 size
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(&body);
    let ck = jenkins_lookup3(&out);
    out.extend_from_slice(&ck.to_le_bytes());
    out
}

fn vlen_utf8_string_datatype() -> Vec<u8> {
    // Class 9 (VarLen), version 1, type=1 (string), padding=0 (nullterm), charset=1 (UTF-8)
    let mut dt = vec![0x19, 0x01, 0x01, 0x00];
    dt.extend_from_slice(&16u32.to_le_bytes());
    // Base type: 1-byte fixed-point u8 (standard HDF5 vlen string base)
    dt.extend_from_slice(&[0x10, 0x00, 0x00, 0x00]);
    dt.extend_from_slice(&1u32.to_le_bytes());
    dt.extend_from_slice(&0u16.to_le_bytes());
    dt.extend_from_slice(&8u16.to_le_bytes());
    dt
}

fn build_vlen_string_h5(gcols: &[Vec<u8>], seq_lens: &[u32]) -> Vec<u8> {
    assert_eq!(gcols.len(), seq_lens.len());
    let mut file = vec![0u8; 48]; // v2 superblock placeholder

    let mut raw_refs = Vec::with_capacity(gcols.len() * 16);
    let mut gcol_addrs = Vec::with_capacity(gcols.len());

    // Place contiguous raw reference array first, then dataset & root OHDRs, then GCOLs at EOF.
    let data_addr = file.len() as u64;
    let data_size = (gcols.len() * 16) as u64;
    file.resize(file.len() + gcols.len() * 16, 0);

    let mut layout = vec![3, 1]; // v3 contiguous
    layout.extend_from_slice(&data_addr.to_le_bytes());
    layout.extend_from_slice(&data_size.to_le_bytes());

    let mut dspace = vec![2, 1, 0, 0];
    dspace.extend_from_slice(&(gcols.len() as u64).to_le_bytes());

    let ds_addr = file.len() as u64;
    let ds_ohdr = encode_ohdr(&[
        (0x01, dspace),
        (0x03, vlen_utf8_string_datatype()),
        (0x08, layout),
    ]);
    file.extend_from_slice(&ds_ohdr);

    let mut link = vec![1, 0, 4];
    link.extend_from_slice(b"strs");
    link.extend_from_slice(&ds_addr.to_le_bytes());

    let root_addr = file.len() as u64;
    let root_ohdr = encode_ohdr(&[(0x06, link)]);
    file.extend_from_slice(&root_ohdr);

    for gcol in gcols {
        gcol_addrs.push(file.len() as u64);
        file.extend_from_slice(gcol);
    }

    for (&addr, &seq_len) in gcol_addrs.iter().zip(seq_lens.iter()) {
        raw_refs.extend_from_slice(&seq_len.to_le_bytes());
        raw_refs.extend_from_slice(&addr.to_le_bytes());
        raw_refs.extend_from_slice(&1u32.to_le_bytes());
    }
    file[data_addr as usize..data_addr as usize + raw_refs.len()].copy_from_slice(&raw_refs);

    let eof = file.len() as u64;
    let mut sb = Vec::with_capacity(48);
    sb.extend_from_slice(&[0x89, b'H', b'D', b'F', 0x0d, 0x0a, 0x1a, 0x0a]);
    sb.push(2);
    sb.push(8);
    sb.push(8);
    sb.push(0);
    sb.extend_from_slice(&0u64.to_le_bytes());
    sb.extend_from_slice(&u64::MAX.to_le_bytes());
    sb.extend_from_slice(&eof.to_le_bytes());
    sb.extend_from_slice(&root_addr.to_le_bytes());
    let ck = jenkins_lookup3(&sb);
    sb.extend_from_slice(&ck.to_le_bytes());
    file[..48].copy_from_slice(&sb);
    file
}

#[test]
fn dataset_read_strings_over_twenty_standard_heaps_uses_single_multi_range_call() {
    let expected: Vec<String> = (0..20).map(|i| format!("string-entry-{i:02}")).collect();
    let gcols: Vec<Vec<u8>> = expected
        .iter()
        .map(|s| encode_gcol(s.as_bytes(), 4096))
        .collect();
    let seq_lens: Vec<u32> = expected.iter().map(|s| s.len() as u32).collect();
    let bytes = build_vlen_string_h5(&gcols, &seq_lens);

    let storage = CountingStorage::new(bytes.clone());
    let file = Hdf5File::from_storage(storage.clone()).unwrap();
    let ds = file.dataset("strs").unwrap();
    storage.reset_counts();

    let actual = ds.read_strings().unwrap();
    assert_eq!(actual, expected);
    // 1 read_range_into for the contiguous raw reference table, 0 read_range for GCOLs,
    // and 1 read_ranges_into call of size 20 for all 20 global heap collections.
    assert_eq!(storage.read_range_count(), 0);
    assert_eq!(storage.read_ranges_into_sizes(), vec![20]);

    // Byte-identical to zero-copy BytesStorage.
    let mem_file = Hdf5File::from_bytes(&bytes).unwrap();
    assert_eq!(
        mem_file.dataset("strs").unwrap().read_strings().unwrap(),
        expected
    );
}

#[test]
fn dataset_read_strings_over_mixed_standard_and_oversized_heaps_uses_two_multi_range_calls() {
    let expected: Vec<String> = (0..12)
        .map(|i| {
            if i % 4 == 0 {
                "X".repeat(10 * 1024)
            } else {
                format!("short-{i:02}")
            }
        })
        .collect();
    let gcols: Vec<Vec<u8>> = expected
        .iter()
        .enumerate()
        .map(|(i, s)| encode_gcol(s.as_bytes(), if i % 4 == 0 { 16 * 1024 } else { 4096 }))
        .collect();
    let seq_lens: Vec<u32> = expected.iter().map(|s| s.len() as u32).collect();
    let bytes = build_vlen_string_h5(&gcols, &seq_lens);

    let storage = CountingStorage::new(bytes);
    let file = Hdf5File::from_storage(storage.clone()).unwrap();
    let ds = file.dataset("strs").unwrap();
    storage.reset_counts();

    let actual = ds.read_strings().unwrap();
    assert_eq!(actual, expected);
    // 0 read_range calls + 2 read_ranges_into calls (12 initial, 3 oversized tails).
    assert_eq!(storage.read_range_count(), 0);
    assert_eq!(storage.read_ranges_into_sizes(), vec![12, 3]);
}

#[test]
fn dataset_read_strings_clamps_near_eof_collection() {
    let expected = vec!["first-entry".to_string(), "eof-tiny".to_string()];
    let gcols = vec![
        encode_gcol(expected[0].as_bytes(), 4096),
        encode_gcol(expected[1].as_bytes(), 0),
    ];
    assert!(gcols[1].len() < 4096);
    let seq_lens: Vec<u32> = expected.iter().map(|s| s.len() as u32).collect();
    let bytes = build_vlen_string_h5(&gcols, &seq_lens);

    let storage = CountingStorage::new(bytes);
    let file = Hdf5File::from_storage(storage.clone()).unwrap();
    let ds = file.dataset("strs").unwrap();
    storage.reset_counts();

    let actual = ds.read_strings().unwrap();
    assert_eq!(actual, expected);
    assert_eq!(storage.read_ranges_into_sizes(), vec![2]);
}

#[test]
fn dataset_read_strings_defers_bad_signature_and_limit_errors_to_element_order() {
    let expected = vec![
        "ok-0".to_string(),
        "bad-sig".to_string(),
        "ok-2".to_string(),
    ];
    let mut gcols: Vec<Vec<u8>> = expected
        .iter()
        .map(|s| encode_gcol(s.as_bytes(), 4096))
        .collect();
    gcols[1][0] = b'Z'; // corrupt GCOL signature at element 1
    let seq_lens: Vec<u32> = expected.iter().map(|s| s.len() as u32).collect();
    let bytes = build_vlen_string_h5(&gcols, &seq_lens);

    let storage = CountingStorage::new(bytes.clone());
    let file = Hdf5File::from_storage(storage).unwrap();
    let err = file.dataset("strs").unwrap().read_strings().unwrap_err();
    assert!(matches!(err, Error::InvalidGlobalHeapSignature));

    let mem_err = Hdf5File::from_bytes(&bytes)
        .unwrap()
        .dataset("strs")
        .unwrap()
        .read_strings()
        .unwrap_err();
    assert!(matches!(mem_err, Error::InvalidGlobalHeapSignature));

    // Oversized collection exceeding max_read_bytes returns ResourceLimit.
    let big_expected = vec!["ok-0".to_string(), "A".repeat(6000), "ok-2".to_string()];
    let big_gcols = vec![
        encode_gcol(big_expected[0].as_bytes(), 4096),
        encode_gcol(big_expected[1].as_bytes(), 8192),
        encode_gcol(big_expected[2].as_bytes(), 4096),
    ];
    let big_lens: Vec<u32> = big_expected.iter().map(|s| s.len() as u32).collect();
    let big_bytes = build_vlen_string_h5(&big_gcols, &big_lens);

    let storage = CountingStorage::new(big_bytes.clone());
    let file = Hdf5File::from_storage_with_options(
        storage,
        OpenOptions::default().with_max_read_bytes(5000),
    )
    .unwrap();
    let err = file.dataset("strs").unwrap().read_strings().unwrap_err();
    assert!(matches!(err, Error::ResourceLimit(_)));

    let mem_err = Hdf5File::from_bytes_with_options(
        &big_bytes,
        OpenOptions::default().with_max_read_bytes(5000),
    )
    .unwrap()
    .dataset("strs")
    .unwrap()
    .read_strings()
    .unwrap_err();
    assert!(matches!(mem_err, Error::ResourceLimit(_)));
}

#[test]
fn hundred_collections_prefetch_reduces_round_trips_from_200_to_1() {
    let expected: Vec<String> = (0..100).map(|i| format!("row-{i:03}")).collect();
    let gcols: Vec<Vec<u8>> = expected
        .iter()
        .map(|s| encode_gcol(s.as_bytes(), 4096))
        .collect();
    let seq_lens: Vec<u32> = expected.iter().map(|s| s.len() as u32).collect();
    let bytes = build_vlen_string_h5(&gcols, &seq_lens);

    let storage = CountingStorage::new(bytes);
    let file = Hdf5File::from_storage(storage.clone()).unwrap();
    let ds = file.dataset("strs").unwrap();
    storage.reset_counts();

    let actual = ds.read_strings().unwrap();
    assert_eq!(actual, expected);
    assert_eq!(storage.read_range_count(), 0);
    assert_eq!(storage.read_ranges_into_sizes(), vec![100]);
}

#[test]
#[ignore = "simulated 20 ms RTT latency benchmark over 100 global heap collections"]
fn simulated_rtt_latency_comparison_for_hundred_collections() {
    let rtt = Duration::from_millis(20);
    let expected: Vec<String> = (0..100).map(|i| format!("remote-row-{i:03}")).collect();
    let gcols: Vec<Vec<u8>> = expected
        .iter()
        .map(|s| encode_gcol(s.as_bytes(), 4096))
        .collect();
    let seq_lens: Vec<u32> = expected.iter().map(|s| s.len() as u32).collect();
    let bytes = build_vlen_string_h5(&gcols, &seq_lens);

    // Serial baseline: resolve_vlen_reference_bytes one by one without prefetching.
    let serial_storage = CountingStorage::with_rtt(bytes.clone(), rtt);
    let serial_file = Hdf5File::from_storage(serial_storage.clone()).unwrap();
    let serial_ds = serial_file.dataset("strs").unwrap();
    let raw_refs = serial_ds.read_raw_bytes().unwrap();
    serial_storage.reset_counts();
    let t_serial = Instant::now();
    for entry in raw_refs.chunks_exact(serial_ds.vlen_reference_size()) {
        let _ = serial_ds.resolve_vlen_reference_bytes(entry, 1).unwrap();
    }
    let serial_elapsed = t_serial.elapsed();
    let serial_calls = serial_storage.read_range_count();

    // Prefetched path: Dataset::read_strings (1 speculative read_ranges_into call).
    let prefetch_storage = CountingStorage::with_rtt(bytes, rtt);
    let prefetch_file = Hdf5File::from_storage(prefetch_storage.clone()).unwrap();
    let prefetch_ds = prefetch_file.dataset("strs").unwrap();
    prefetch_storage.reset_counts();
    let t_prefetch = Instant::now();
    let actual = prefetch_ds.read_strings().unwrap();
    let prefetch_elapsed = t_prefetch.elapsed();
    assert_eq!(actual, expected);

    eprintln!(
        "100 GCOLs @ 20ms RTT: serial={serial_elapsed:?} ({serial_calls} read_range), \
         prefetched={prefetch_elapsed:?} (read_range={}, read_ranges_into={:?})",
        prefetch_storage.read_range_count(),
        prefetch_storage.read_ranges_into_sizes(),
    );
    assert_eq!(serial_calls, 200);
    assert_eq!(prefetch_storage.read_ranges_into_sizes(), vec![100]);
    assert!(
        prefetch_elapsed * 20 < serial_elapsed,
        "expected >20x latency speedup: serial={serial_elapsed:?}, prefetched={prefetch_elapsed:?}"
    );
}
