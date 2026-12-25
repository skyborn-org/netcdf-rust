use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AllocTime, DatasetBuilder, DeflateProfile, FillTime, FilterDescription, Hdf5Builder,
    Hdf5Writer, WriteOptions, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE,
};
use proptest::prelude::*;

fn find_fill_value_message_flags(bytes: &[u8], dataset_name: &str) -> u8 {
    let file = Hdf5File::from_bytes(bytes).unwrap();
    let ds = file.dataset(dataset_name).unwrap();
    let header_addr = usize::try_from(ds.address()).unwrap();
    assert_eq!(&bytes[header_addr..header_addr + 4], b"OHDR");
    assert_eq!(bytes[header_addr + 4], 2);
    let flags = bytes[header_addr + 5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let mut pos = header_addr + 6;
    if (flags & 0x20) != 0 {
        pos += 16;
    }
    if (flags & 0x10) != 0 {
        pos += 4;
    }
    let mut padded = [0u8; 8];
    padded[..size_width].copy_from_slice(&bytes[pos..pos + size_width]);
    let chunk0_len = usize::try_from(u64::from_le_bytes(padded)).unwrap();
    pos += size_width;
    let end = pos + chunk0_len;
    while pos + 4 <= end {
        let type_id = bytes[pos];
        let size = usize::from(u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]));
        pos += 4;
        if type_id == 0x05 {
            assert_eq!(bytes[pos], 3, "expected v3 fill value message");
            return bytes[pos + 1];
        }
        pos += size;
    }
    panic!("fill value message not found for dataset {dataset_name}");
}

#[test]
fn fill_value_message_encodes_spec_compliant_fill_time_and_alloc_time() {
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("always", vec![4], &[1_i32, 2, 3, 4])
                .unwrap()
                .fill_time(FillTime::Always)
                .alloc_time(AllocTime::Early)
                .fill_value((-999_i32).to_le_bytes().to_vec()),
        )
        .dataset(
            DatasetBuilder::typed_data("never", vec![4], &[1_i32, 2, 3, 4])
                .unwrap()
                .no_fill()
                .alloc_time(AllocTime::Late)
                .fill_value((-777_i32).to_le_bytes().to_vec()),
        )
        .dataset(
            DatasetBuilder::typed_data("ifset", vec![4], &[1_i32, 2, 3, 4])
                .unwrap()
                .chunked(vec![2])
                .fill_time(FillTime::IfSet),
        )
        .into_plan()
        .unwrap();

    let bytes = plan.encode(WriteOptions::default()).unwrap();

    // Spec: bits 0..2 = alloc_time (1=early, 2=late, 3=incremental),
    // bits 2..4 = fill_time (0=alloc/always, 1=never, 2=ifset), bit 5 = defined.
    let always_flags = find_fill_value_message_flags(&bytes, "/always");
    assert_eq!(always_flags & 0x03, 1);
    assert_eq!((always_flags >> 2) & 0x03, 0);
    assert_ne!(always_flags & 0x20, 0);

    let never_flags = find_fill_value_message_flags(&bytes, "/never");
    assert_eq!(never_flags & 0x03, 2);
    assert_eq!((never_flags >> 2) & 0x03, 1);
    assert_ne!(never_flags & 0x20, 0);

    let ifset_flags = find_fill_value_message_flags(&bytes, "/ifset");
    assert_eq!(ifset_flags & 0x03, 3);
    assert_eq!((ifset_flags >> 2) & 0x03, 2);
    assert_eq!(ifset_flags & 0x20, 0);
}

/// Note: under `libhdf5`, reading unallocated `H5D_FILL_TIME_NEVER` chunks
/// returns undefined heap bytes even when an explicit fill value is defined in
/// the message header. This crate's `hdf5-reader` currently synthesizes the
/// stored fill value when defined.
#[test]
fn no_fill_chunked_dataset_skips_prefill_and_records_fill_value() {
    let fill = -9999.0_f32;
    let plan = Hdf5Builder::new()
        .fill_time(FillTime::Never)
        .dataset(
            DatasetBuilder::typed::<f32>("sparse", vec![256, 256])
                .chunked(vec![32, 32])
                .fill_value(fill.to_le_bytes().to_vec()),
        )
        .into_plan()
        .unwrap();

    let bytes = plan.encode(WriteOptions::default()).unwrap();
    // No chunks allocated or written: file contains metadata only.
    assert!(
        bytes.len() < 4096,
        "expected metadata-only file, got {} bytes",
        bytes.len()
    );

    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let ds = file.dataset("/sparse").unwrap();
    let arr = ds.read_array::<f32>().unwrap();
    assert_eq!(arr.shape(), &[256, 256]);
    assert!(arr.iter().all(|&v| v == fill));
}

#[test]
fn writer_finish_matches_plan_encode_bytes() {
    let data: Vec<f64> = (0..120).map(|i| f64::from(i) * 0.25).collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("grid", vec![6, 20], &data)
                .unwrap()
                .chunked(vec![2, 8])
                .filter(FilterDescription {
                    id: FILTER_SHUFFLE,
                    name: None,
                    client_data: Vec::new(),
                })
                .filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![5],
                })
                .filter(FilterDescription {
                    id: FILTER_FLETCHER32,
                    name: None,
                    client_data: Vec::new(),
                }),
        )
        .into_plan()
        .unwrap();

    let encoded = plan.encode(WriteOptions::default()).unwrap();
    let streamed = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();
    assert_eq!(encoded, streamed);
}

#[test]
fn parallel_filtered_chunks_are_deterministic_and_roundtrip_all_widths() {
    // Exceeds the parallel workload threshold across multiple chunks for every width.
    let n = 4096usize;
    let v_i16: Vec<i16> = (0..n).map(|i| (i % 1000) as i16 - 500).collect();
    let v_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 10.0).collect();
    let v_f64: Vec<f64> = (0..n).map(|i| (i as f64) * 0.0625 + 1.5).collect();
    let v_u8: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
    // 3-byte opaque elements exercise the generic tiled shuffle path.
    let v_opaque: Vec<u8> = (0..n * 3).map(|i| (i % 199) as u8).collect();

    let filters = |id_deflate: u32| {
        vec![
            FilterDescription {
                id: FILTER_SHUFFLE,
                name: None,
                client_data: Vec::new(),
            },
            FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![id_deflate],
            },
            FilterDescription {
                id: FILTER_FLETCHER32,
                name: None,
                client_data: Vec::new(),
            },
        ]
    };

    let build = || {
        let mut d_i16 = DatasetBuilder::typed_data("i16_grid", vec![16, 256], &v_i16)
            .unwrap()
            .chunked(vec![4, 128]);
        let mut d_f32 = DatasetBuilder::typed_data("f32_grid", vec![16, 256], &v_f32)
            .unwrap()
            .chunked(vec![4, 128]);
        let mut d_f64 = DatasetBuilder::typed_data("f64_grid", vec![16, 256], &v_f64)
            .unwrap()
            .chunked(vec![4, 128]);
        let mut d_u8 = DatasetBuilder::typed_data("u8_grid", vec![16, 256], &v_u8)
            .unwrap()
            .chunked(vec![4, 128]);
        let mut d_op = DatasetBuilder::new(
            "op_grid",
            hdf5_writer::Datatype::Opaque {
                size: 3,
                tag: "rgb".into(),
            },
            vec![16, 256],
        )
        .raw_data(v_opaque.clone())
        .chunked(vec![4, 128]);
        for f in filters(4) {
            d_i16 = d_i16.filter(f.clone());
            d_f32 = d_f32.filter(f.clone());
            d_f64 = d_f64.filter(f.clone());
            d_u8 = d_u8.filter(f.clone());
            d_op = d_op.filter(f);
        }
        Hdf5Builder::new()
            .dataset(d_i16)
            .dataset(d_f32)
            .dataset(d_f64)
            .dataset(d_u8)
            .dataset(d_op)
            .into_plan()
            .unwrap()
    };

    let bytes_a = build().encode(WriteOptions::default()).unwrap();
    let bytes_b = build().encode(WriteOptions::default()).unwrap();
    assert_eq!(
        bytes_a, bytes_b,
        "parallel chunk encoding must be deterministic"
    );

    let file = Hdf5File::from_bytes(&bytes_a).unwrap();
    assert_eq!(
        file.dataset("/i16_grid")
            .unwrap()
            .read_array::<i16>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        v_i16
    );
    assert_eq!(
        file.dataset("/f32_grid")
            .unwrap()
            .read_array::<f32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        v_f32
    );
    assert_eq!(
        file.dataset("/f64_grid")
            .unwrap()
            .read_array::<f64>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        v_f64
    );
    assert_eq!(
        file.dataset("/u8_grid")
            .unwrap()
            .read_array::<u8>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        v_u8
    );
    assert_eq!(
        file.dataset("/op_grid").unwrap().read_raw_bytes().unwrap(),
        v_opaque
    );
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn filtered_datasets_and_fill_modes_roundtrip(
        rows in 1u64..=12,
        cols in 1u64..=12,
        cr in 1u64..=6,
        cc in 1u64..=6,
        use_shuffle in any::<bool>(),
        use_deflate in any::<bool>(),
        use_fletcher in any::<bool>(),
        fill_mode in 0u8..3,
    ) {
        let count = (rows * cols) as usize;
        let values: Vec<f64> = (0..count).map(|i| (i as f64) * 1.5 - 3.0).collect();
        let mut ds = DatasetBuilder::typed_data("arr", vec![rows, cols], &values)
            .unwrap()
            .chunked(vec![cr.min(rows), cc.min(cols)]);
        if use_shuffle {
            ds = ds.filter(FilterDescription {
                id: FILTER_SHUFFLE,
                name: None,
                client_data: Vec::new(),
            });
        }
        if use_deflate {
            ds = ds.filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![3],
            });
        }
        if use_fletcher {
            ds = ds.filter(FilterDescription {
                id: FILTER_FLETCHER32,
                name: None,
                client_data: Vec::new(),
            });
        }
        ds = match fill_mode {
            0 => ds.fill_time(FillTime::IfSet),
            1 => ds.fill_time(FillTime::Always),
            _ => ds.no_fill(),
        };
        let bytes = Hdf5Builder::new()
            .dataset(ds)
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap();
        let file = Hdf5File::from_bytes(&bytes).unwrap();
        let actual = file.dataset("/arr").unwrap().read_array::<f64>().unwrap();
        prop_assert_eq!(actual.shape(), &[rows as usize, cols as usize]);
        prop_assert_eq!(actual.as_slice_memory_order().unwrap(), values.as_slice());
    }
}

#[test]
fn deflate_profile_preserves_filter_metadata_and_orders_sizes() {
    let shape = vec![16u64, 48u64, 48u64];
    let n = 16usize * 48 * 48;
    let mut values = Vec::with_capacity(n);
    for t in 0..16usize {
        for y in 0..48usize {
            for x in 0..48usize {
                let lat_band = 285.0_f32 - 20.0_f32 * ((y as f32 - 24.0) / 24.0).powi(2);
                let wave = 1.5_f32 * ((x as f32 * 0.2) + (t as f32 * 0.15)).sin();
                values.push(lat_band + wave);
            }
        }
    }

    let mut file_sizes = Vec::new();
    for profile in [
        DeflateProfile::Fast,
        DeflateProfile::Balanced,
        DeflateProfile::Compact,
    ] {
        let ds = DatasetBuilder::typed_data("temp", shape.clone(), &values)
            .unwrap()
            .chunked(vec![8, 48, 48])
            .deflate_profile(profile)
            .filter(FilterDescription {
                id: FILTER_SHUFFLE,
                name: None,
                client_data: Vec::new(),
            })
            .filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            });
        let bytes = Hdf5Builder::new()
            .dataset(ds)
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap();
        let file = Hdf5File::from_bytes(&bytes).unwrap();
        let h5ds = file.dataset("/temp").unwrap();
        let deflate_flt = h5ds
            .filters()
            .iter()
            .find(|f| f.id == FILTER_DEFLATE)
            .expect("expected FILTER_DEFLATE metadata");
        assert_eq!(deflate_flt.client_data, vec![1]);
        let actual = h5ds.read_array::<f32>().unwrap();
        assert_eq!(actual.as_slice_memory_order().unwrap(), values.as_slice());
        file_sizes.push(bytes.len());
    }
    assert!(
        file_sizes[2] <= file_sizes[1] && file_sizes[1] <= file_sizes[0],
        "expected compact ({}) <= balanced ({}) <= fast ({})",
        file_sizes[2],
        file_sizes[1],
        file_sizes[0]
    );
    assert!(
        file_sizes[1] < file_sizes[0],
        "expected balanced ({}) < fast ({})",
        file_sizes[1],
        file_sizes[0]
    );
}
