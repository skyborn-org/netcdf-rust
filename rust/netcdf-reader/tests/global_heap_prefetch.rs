#![cfg(feature = "netcdf4")]

use std::sync::{Arc, Mutex};

use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::error::Result as H5Result;
use hdf5_reader::storage::{BytesStorage, Storage, StorageBuffer};
use netcdf_reader::{NcFile, NcSliceInfo, NcSliceInfoElem, NcValue};

struct TrackedStorage {
    inner: BytesStorage,
    read_range_calls: Mutex<usize>,
    read_ranges_into_sizes: Mutex<Vec<usize>>,
}

impl TrackedStorage {
    fn new(data: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            inner: BytesStorage::new(data),
            read_range_calls: Mutex::new(0),
            read_ranges_into_sizes: Mutex::new(Vec::new()),
        })
    }

    fn reset(&self) {
        *self.read_range_calls.lock().unwrap() = 0;
        self.read_ranges_into_sizes.lock().unwrap().clear();
    }

    fn read_ranges_into_sizes(&self) -> Vec<usize> {
        self.read_ranges_into_sizes.lock().unwrap().clone()
    }
}

impl Storage for TrackedStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> H5Result<StorageBuffer> {
        *self.read_range_calls.lock().unwrap() += 1;
        self.inner.read_range(offset, len)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> H5Result<()> {
        self.read_ranges_into_sizes.lock().unwrap().push(ops.len());
        self.inner.read_ranges_into(ops)
    }
}

fn pad_gcol(payload: &[u8], min_size: usize) -> Vec<u8> {
    let mut obj = Vec::new();
    obj.extend_from_slice(&1u16.to_le_bytes());
    obj.extend_from_slice(&1u16.to_le_bytes());
    obj.extend_from_slice(&[0u8; 4]);
    obj.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    obj.extend_from_slice(payload);
    let pad = (8 - (payload.len() % 8)) % 8;
    obj.resize(obj.len() + pad, 0);
    obj.extend_from_slice(&0u16.to_le_bytes());

    let size = (16 + obj.len()).max(min_size);
    let mut gcol = Vec::with_capacity(size);
    gcol.extend_from_slice(b"GCOL");
    gcol.push(1);
    gcol.extend_from_slice(&[0u8; 3]);
    gcol.extend_from_slice(&(size as u64).to_le_bytes());
    gcol.extend_from_slice(&obj);
    gcol.resize(size, 0);
    gcol
}

fn ohdr_v2(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (kind, data) in msgs {
        body.push(*kind);
        body.extend_from_slice(&(data.len() as u16).to_le_bytes());
        body.push(0);
        body.extend_from_slice(data);
    }
    let mut out = vec![b'O', b'H', b'D', b'R', 2, 1];
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(&jenkins_lookup3(&out).to_le_bytes());
    out
}

fn dt_u32_le() -> Vec<u8> {
    let mut dt = vec![0x10, 0x00, 0x00, 0x00]; // fixed-point, v1, LE, unsigned
    dt.extend_from_slice(&4u32.to_le_bytes());
    dt.extend_from_slice(&0u16.to_le_bytes());
    dt.extend_from_slice(&32u16.to_le_bytes());
    dt
}

fn dt_vlen_str() -> Vec<u8> {
    let mut dt = vec![0x19, 0x01, 0x01, 0x00]; // vlen string, UTF-8
    dt.extend_from_slice(&16u32.to_le_bytes());
    dt.extend_from_slice(&[0x10, 0x00, 0x00, 0x00]);
    dt.extend_from_slice(&1u32.to_le_bytes());
    dt.extend_from_slice(&0u16.to_le_bytes());
    dt.extend_from_slice(&8u16.to_le_bytes());
    dt
}

fn dt_vlen_u32() -> Vec<u8> {
    let mut dt = vec![0x19, 0x00, 0x00, 0x00]; // vlen sequence
    dt.extend_from_slice(&16u32.to_le_bytes());
    dt.extend_from_slice(&dt_u32_le());
    dt
}

fn dt_compound_with_vlen() -> Vec<u8> {
    // Compound v3, 2 members: `id` (u32 @ 0) and `label` (vlen string @ 4), total size 20 bytes
    let mut dt = vec![0x36, 0x02, 0x00, 0x00]; // class 6 (compound), v3, 2 members
    dt.extend_from_slice(&20u32.to_le_bytes());
    // Member 0: "id\0", offset 0 (1 byte for size <= 255), u32 dtype
    dt.extend_from_slice(b"id\0");
    dt.push(0u8);
    dt.extend_from_slice(&dt_u32_le());
    // Member 1: "label\0", offset 4 (1 byte), vlen string dtype
    dt.extend_from_slice(b"label\0");
    dt.push(4u8);
    dt.extend_from_slice(&dt_vlen_str());
    dt
}

fn build_nc4_vlen_fixture(n: usize) -> Vec<u8> {
    let mut file = vec![0u8; 48];

    // Reserve raw data blocks for 3 datasets:
    // 1) `labels`: VLEN UTF-8 strings (n * 16 bytes)
    // 2) `seqs`: VLEN u32 sequences (n * 16 bytes)
    // 3) `records`: Compound { id: u32, label: vlen string } (n * 20 bytes)
    let labels_data_addr = file.len() as u64;
    file.resize(file.len() + n * 16, 0);
    let seqs_data_addr = file.len() as u64;
    file.resize(file.len() + n * 16, 0);
    let records_data_addr = file.len() as u64;
    file.resize(file.len() + n * 20, 0);

    let make_ds = |data_addr: u64, data_len: usize, dtype: Vec<u8>| -> Vec<u8> {
        let mut dspace = vec![2, 1, 0, 0];
        dspace.extend_from_slice(&(n as u64).to_le_bytes());
        let mut layout = vec![3, 1];
        layout.extend_from_slice(&data_addr.to_le_bytes());
        layout.extend_from_slice(&(data_len as u64).to_le_bytes());
        ohdr_v2(&[(0x01, dspace), (0x03, dtype), (0x08, layout)])
    };

    let labels_ohdr_addr = file.len() as u64;
    file.extend_from_slice(&make_ds(labels_data_addr, n * 16, dt_vlen_str()));
    let seqs_ohdr_addr = file.len() as u64;
    file.extend_from_slice(&make_ds(seqs_data_addr, n * 16, dt_vlen_u32()));
    let records_ohdr_addr = file.len() as u64;
    file.extend_from_slice(&make_ds(records_data_addr, n * 20, dt_compound_with_vlen()));

    let make_link = |name: &str, target: u64| -> Vec<u8> {
        let mut link = vec![1, 0, name.len() as u8];
        link.extend_from_slice(name.as_bytes());
        link.extend_from_slice(&target.to_le_bytes());
        link
    };

    let root_addr = file.len() as u64;
    let root = ohdr_v2(&[
        (0x06, make_link("labels", labels_ohdr_addr)),
        (0x06, make_link("seqs", seqs_ohdr_addr)),
        (0x06, make_link("records", records_ohdr_addr)),
    ]);
    file.extend_from_slice(&root);

    // Emit distinct 4 KiB GCOLs for each dataset element.
    let mut labels_raw = Vec::with_capacity(n * 16);
    for i in 0..n {
        let s = format!("nc4-str-{i:02}");
        let addr = file.len() as u64;
        file.extend_from_slice(&pad_gcol(s.as_bytes(), 4096));
        labels_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        labels_raw.extend_from_slice(&addr.to_le_bytes());
        labels_raw.extend_from_slice(&1u32.to_le_bytes());
    }
    file[labels_data_addr as usize..labels_data_addr as usize + labels_raw.len()]
        .copy_from_slice(&labels_raw);

    let mut seqs_raw = Vec::with_capacity(n * 16);
    for i in 0..n {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(i as u32).to_le_bytes());
        payload.extend_from_slice(&((i as u32) + 100).to_le_bytes());
        let addr = file.len() as u64;
        file.extend_from_slice(&pad_gcol(&payload, 4096));
        seqs_raw.extend_from_slice(&2u32.to_le_bytes());
        seqs_raw.extend_from_slice(&addr.to_le_bytes());
        seqs_raw.extend_from_slice(&1u32.to_le_bytes());
    }
    file[seqs_data_addr as usize..seqs_data_addr as usize + seqs_raw.len()]
        .copy_from_slice(&seqs_raw);

    let mut records_raw = Vec::with_capacity(n * 20);
    for i in 0..n {
        let s = format!("rec-{i:02}");
        let addr = file.len() as u64;
        file.extend_from_slice(&pad_gcol(s.as_bytes(), 4096));
        records_raw.extend_from_slice(&(i as u32).to_le_bytes());
        records_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        records_raw.extend_from_slice(&addr.to_le_bytes());
        records_raw.extend_from_slice(&1u32.to_le_bytes());
    }
    file[records_data_addr as usize..records_data_addr as usize + records_raw.len()]
        .copy_from_slice(&records_raw);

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
    sb.extend_from_slice(&jenkins_lookup3(&sb).to_le_bytes());
    file[..48].copy_from_slice(&sb);
    file
}

#[test]
fn nc4_string_vlen_and_compound_readers_prefetch_global_heaps_in_one_call() {
    let n = 20;
    let bytes = build_nc4_vlen_fixture(n);
    let mem = NcFile::from_bytes(&bytes).unwrap();

    // 1. Full VLEN string read (`read_variable_as_strings` and `read_variable_string_bytes`).
    let storage = TrackedStorage::new(bytes.clone());
    let nc = NcFile::from_storage(storage.clone()).unwrap();
    storage.reset();
    let strings = nc.read_variable_as_strings("labels").unwrap();
    assert_eq!(strings, mem.read_variable_as_strings("labels").unwrap());
    assert_eq!(storage.read_ranges_into_sizes(), vec![n]);

    let storage = TrackedStorage::new(bytes.clone());
    let nc = NcFile::from_storage(storage.clone()).unwrap();
    storage.reset();
    let string_bytes = nc.read_variable_string_bytes("labels").unwrap();
    assert_eq!(
        string_bytes,
        mem.read_variable_string_bytes("labels").unwrap()
    );
    assert_eq!(storage.read_ranges_into_sizes(), vec![n]);

    // 2. Slice VLEN string read (`read_variable_strings_slice`).
    let storage = TrackedStorage::new(bytes.clone());
    let nc = NcFile::from_storage(storage.clone()).unwrap();
    let sel = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Slice {
            start: 5,
            end: 15,
            step: 1,
        }],
    };
    storage.reset();
    let sliced_strings = nc.read_variable_strings_slice("labels", &sel).unwrap();
    assert_eq!(
        sliced_strings,
        mem.read_variable_strings_slice("labels", &sel).unwrap()
    );
    assert_eq!(storage.read_ranges_into_sizes(), vec![10]);

    // 3. VLEN u32 sequence read (`read_variable_user_defined`).
    let storage = TrackedStorage::new(bytes.clone());
    let nc = NcFile::from_storage(storage.clone()).unwrap();
    storage.reset();
    let seqs = nc.read_variable_user_defined("seqs").unwrap();
    assert_eq!(seqs, mem.read_variable_user_defined("seqs").unwrap());
    assert_eq!(storage.read_ranges_into_sizes(), vec![n]);

    // 4. Compound with nested VLEN string field (full + slice).
    let storage = TrackedStorage::new(bytes.clone());
    let nc = NcFile::from_storage(storage.clone()).unwrap();
    storage.reset();
    let records = nc.read_variable_user_defined("records").unwrap();
    assert_eq!(records, mem.read_variable_user_defined("records").unwrap());
    assert_eq!(storage.read_ranges_into_sizes(), vec![n]);

    let storage = TrackedStorage::new(bytes);
    let nc = NcFile::from_storage(storage.clone()).unwrap();
    storage.reset();
    let sliced_records = nc
        .read_variable_user_defined_slice("records", &sel)
        .unwrap();
    assert_eq!(
        sliced_records,
        mem.read_variable_user_defined_slice("records", &sel)
            .unwrap()
    );
    assert_eq!(storage.read_ranges_into_sizes(), vec![10]);

    // Spot-check decoded compound content.
    if let NcValue::Compound(fields) = &records[0] {
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].name, "id");
        assert_eq!(fields[1].name, "label");
        assert_eq!(fields[1].value, NcValue::String("rec-00".to_string()));
    } else {
        panic!("expected compound NcValue");
    }
}
