use std::collections::BTreeMap;
use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AllocTime, AttributeBuilder, DatasetBuilder, FillTime, FilterDescription, Hdf5Appender,
    Hdf5Builder, StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_BLOSC,
    FILTER_BZIP2, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE, FILTER_ZSTD, UNLIMITED,
};

fn align8(v: usize) -> usize {
    (v + 7) & !7
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn equal_f32_nan(lhs: &[f32], rhs: &[f32]) -> bool {
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs)
            .all(|(a, b)| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits())
}

fn combo_filters(level: u32) -> Vec<FilterDescription> {
    vec![
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![level],
        },
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        },
    ]
}

#[test]
fn streaming_writer_matches_monolithic_with_nans_and_partial_chunks() {
    let rows = 5u64;
    let cols = 7u64;
    let data: Vec<f32> = (0..(rows * cols))
        .map(|i| {
            if i == 3 || i == 19 || i == 34 {
                f32::NAN
            } else {
                (i as f32) * 0.5 - 4.0
            }
        })
        .collect();

    let mut mono_ds = DatasetBuilder::typed_data("temp", vec![rows, cols], &data)
        .unwrap()
        .chunked(vec![2, 3])
        .fill_value((-999.0_f32).to_le_bytes().to_vec());
    let mut stream_ds = StreamingDatasetDef::typed::<f32>("temp", vec![rows, cols])
        .chunked(vec![2, 3])
        .fill_value((-999.0_f32).to_le_bytes().to_vec());
    for f in combo_filters(4) {
        mono_ds = mono_ds.filter(f.clone());
        stream_ds = stream_ds.filter(f);
    }

    let mono_bytes = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("title", "parity"))
        .dataset(mono_ds)
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![stream_ds],
        vec![AttributeBuilder::fixed_string("title", "parity")],
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("temp").unwrap();
    // Write two non-chunk-aligned slabs covering all rows and columns.
    let split = 3u64;
    let data_ref = &data;
    let first: Vec<f32> = (0..rows)
        .flat_map(|r| (0..split).map(move |c| data_ref[(r * cols + c) as usize]))
        .collect();
    let second: Vec<f32> = (0..rows)
        .flat_map(|r| (split..cols).map(move |c| data_ref[(r * cols + c) as usize]))
        .collect();
    writer
        .write_slab(id, &[0, 0], &[rows, split], &f32_bytes(&first))
        .unwrap();
    writer
        .write_slab(id, &[0, split], &[rows, cols - split], &f32_bytes(&second))
        .unwrap();
    let stream_bytes = writer.finish().unwrap().into_inner();

    let mono_file = Hdf5File::from_bytes(&mono_bytes).unwrap();
    let stream_file = Hdf5File::from_bytes(&stream_bytes).unwrap();
    let mono_arr = mono_file
        .dataset("/temp")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    let stream_arr = stream_file
        .dataset("/temp")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(mono_arr.shape(), stream_arr.shape());
    assert!(equal_f32_nan(
        mono_arr.as_slice_memory_order().unwrap(),
        stream_arr.as_slice_memory_order().unwrap()
    ));
}

/// Note: under `libhdf5`, reading unallocated `H5D_FILL_TIME_NEVER` chunks
/// returns undefined heap bytes even when an explicit fill value is defined in
/// the message header. This crate's `hdf5-reader` currently synthesizes the
/// stored fill value when defined.
#[test]
fn streaming_no_fill_omits_unwritten_chunks_and_records_fill() {
    let fill = -888.0_f32;
    let ds = StreamingDatasetDef::typed::<f32>("field", vec![16, 16])
        .chunked(vec![4, 4])
        .fill_value(fill.to_le_bytes().to_vec())
        .no_fill();
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("field").unwrap();
    let one_chunk = vec![42.0_f32; 16];
    writer
        .write_chunk(id, &[2, 1], &f32_bytes(&one_chunk))
        .unwrap();
    let bytes = writer.finish().unwrap().into_inner();

    // Verify on-disk v1 B-tree holds exactly 1 chunk (15 unwritten chunks omitted).
    let tree_pos = bytes
        .windows(4)
        .position(|w| w == b"TREE")
        .expect("v1 B-tree root");
    let entries_used = usize::from(u16::from_le_bytes([
        bytes[tree_pos + 6],
        bytes[tree_pos + 7],
    ]));
    assert_eq!(
        entries_used, 1,
        "expected exactly 1 allocated chunk on disk"
    );
    let single_chunk_bytes = 16 * 4;
    let btree_node_bytes = 24 + 64 * 8 + 65 * 32;
    assert_eq!(bytes.len(), align8(tree_pos + btree_node_bytes));
    assert!(bytes.len() < btree_node_bytes + single_chunk_bytes + 512);

    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let arr = file.dataset("/field").unwrap().read_array::<f32>().unwrap();
    for r in 0..16 {
        for c in 0..16 {
            let expected = if (8..12).contains(&r) && (4..8).contains(&c) {
                42.0_f32
            } else {
                fill
            };
            assert_eq!(arr[[r, c]], expected, "mismatch at ({r}, {c})");
        }
    }
}

#[test]
fn streaming_early_always_materializes_missing_chunks() {
    let fill = -123_i32;
    let ds = StreamingDatasetDef::typed::<i32>("dense", vec![8, 8])
        .chunked(vec![4, 4])
        .fill_value(fill.to_le_bytes().to_vec())
        .fill_time(FillTime::Always)
        .alloc_time(AllocTime::Early);
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("dense").unwrap();
    let chunk_bytes: Vec<u8> = vec![7_i32; 16]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    writer.write_chunk(id, &[0, 0], &chunk_bytes).unwrap();
    let bytes = writer.finish().unwrap().into_inner();

    // All 4 chunks must be materialized in the v1 B-tree.
    let tree_pos = bytes
        .windows(4)
        .position(|w| w == b"TREE")
        .expect("v1 B-tree root");
    let entries_used = usize::from(u16::from_le_bytes([
        bytes[tree_pos + 6],
        bytes[tree_pos + 7],
    ]));
    assert_eq!(entries_used, 4, "expected all 4 chunks materialized");
    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let arr = file.dataset("/dense").unwrap().read_array::<i32>().unwrap();
    for r in 0..8 {
        for c in 0..8 {
            let expected = if r < 4 && c < 4 { 7 } else { fill };
            assert_eq!(arr[[r, c]], expected);
        }
    }
}

#[test]
fn appender_extends_unlimited_dataset_without_modifying_existing_chunks() {
    let mut ds = StreamingDatasetDef::typed::<f32>("series", vec![0, 4])
        .max_shape(vec![UNLIMITED, 4])
        .chunked(vec![2, 4])
        .fill_value((-1.0_f32).to_le_bytes().to_vec());
    for f in combo_filters(4) {
        ds = ds.filter(f);
    }
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("series").unwrap();
    let first_six: Vec<f32> = (0..24).map(|i| i as f32 + 1.0).collect();
    writer
        .write_slab(id, &[0, 0], &[6, 4], &f32_bytes(&first_six))
        .unwrap();
    let initial_bytes = writer.finish().unwrap().into_inner();

    // Snapshot original v1 B-tree leaf chunk locations directly from file bytes.
    let tree_pos = initial_bytes
        .windows(4)
        .position(|w| w == b"TREE")
        .expect("v1 B-tree root");
    assert_eq!(initial_bytes[tree_pos + 4], 1);
    assert_eq!(initial_bytes[tree_pos + 5], 0);
    let entries_used = usize::from(u16::from_le_bytes([
        initial_bytes[tree_pos + 6],
        initial_bytes[tree_pos + 7],
    ]));
    assert_eq!(entries_used, 3);
    // Rank 2 key size = 4 + 4 + (2 + 1) * 8 = 32 bytes.
    let key_size = 32usize;
    let mut chunk_snapshots: Vec<(u64, Vec<u8>)> = Vec::with_capacity(entries_used);
    let mut pos = tree_pos + 24;
    for _ in 0..entries_used {
        let size = u32::from_le_bytes(initial_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let addr = u64::from_le_bytes(
            initial_bytes[pos + key_size..pos + key_size + 8]
                .try_into()
                .unwrap(),
        );
        chunk_snapshots.push((
            addr,
            initial_bytes[addr as usize..addr as usize + size].to_vec(),
        ));
        pos += key_size + 8;
    }

    // Append months 6..12 and update one element inside chunk [1, 0] via partial region.
    let mut appender = Hdf5Appender::open(Cursor::new(initial_bytes.clone())).unwrap();
    let next_six: Vec<f32> = (24..48).map(|i| i as f32 + 1.0).collect();
    appender
        .write_slab("series", &[6, 0], &[6, 4], &f32_bytes(&next_six))
        .unwrap();
    appender
        .write_slab("series", &[2, 1], &[1, 2], &f32_bytes(&[999.0, 1000.0]))
        .unwrap();
    let updated_bytes = appender.finish().unwrap().into_inner();

    // Untouched chunks (indices [0, 0] and [2, 0]) must remain byte-for-byte identical at original addresses.
    for (addr, old_chunk) in &chunk_snapshots {
        let s = *addr as usize;
        let e = s + old_chunk.len();
        assert_eq!(&updated_bytes[s..e], old_chunk.as_slice());
    }

    let updated_file = Hdf5File::from_bytes(&updated_bytes).unwrap();
    let arr = updated_file
        .dataset("/series")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(arr.shape(), &[12, 4]);
    let mut expected: Vec<f32> = (0..48).map(|i| i as f32 + 1.0).collect();
    expected[2 * 4 + 1] = 999.0;
    expected[2 * 4 + 2] = 1000.0;
    assert_eq!(arr.as_slice_memory_order().unwrap(), expected.as_slice());
}

#[test]
fn appender_adds_root_and_nested_datasets_preserving_existing() {
    let base_data: Vec<i32> = (0..12).collect();
    let initial = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("base", vec![3, 4], &base_data).unwrap())
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    let mut appender = Hdf5Appender::open(Cursor::new(initial)).unwrap();
    let extra_data: Vec<f64> = vec![1.0, 2.5, 3.5, 4.0];
    let extra_bytes: Vec<u8> = extra_data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let extra_def = StreamingDatasetDef::typed::<f64>("nested/extra", vec![2, 2])
        .chunked(vec![1, 2])
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![3],
        });
    appender
        .add_dataset(&extra_def, Some(&extra_bytes), &BTreeMap::new())
        .unwrap();
    let updated = appender.finish().unwrap().into_inner();

    let file = Hdf5File::from_bytes(&updated).unwrap();
    assert_eq!(
        file.dataset("/base")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        base_data.as_slice()
    );
    assert_eq!(
        file.dataset("/nested/extra")
            .unwrap()
            .read_array::<f64>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        extra_data.as_slice()
    );
}

#[test]
fn appender_rejects_corrupted_superblock_cleanly() {
    let mut bytes = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("x", vec![2], &[1_i32, 2]).unwrap())
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    bytes[45] ^= 0xFF;
    assert!(Hdf5Appender::open(Cursor::new(bytes)).is_err());
}

#[test]
fn raw_chunk_passthrough_preserves_compressed_bytes_and_filter_mask() {
    let values: Vec<f32> = (0..48).map(|i| (i as f32) * 0.75 - 3.0).collect();
    let mut src_def = StreamingDatasetDef::typed::<f32>("field", vec![6, 8]).chunked(vec![2, 4]);
    for f in combo_filters(5) {
        src_def = src_def.filter(f);
    }
    let mut src_writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![src_def],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let src_id = src_writer.dataset_id("field").unwrap();
    src_writer
        .write_slab(src_id, &[0, 0], &[6, 8], &f32_bytes(&values))
        .unwrap();
    let src_bytes = src_writer.finish().unwrap().into_inner();
    let src_file = Hdf5File::from_bytes(&src_bytes).unwrap();
    let src_ds = src_file.dataset("/field").unwrap();

    // Copy every chunk verbatim via read_raw_chunk -> write_raw_chunk, plus
    // inject one chunk with all filters masked out (filter_mask = 0b111).
    let mut dst_def = StreamingDatasetDef::typed::<f32>("field", vec![6, 8]).chunked(vec![2, 4]);
    for f in combo_filters(5) {
        dst_def = dst_def.filter(f);
    }
    let mut dst_writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![dst_def],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let dst_id = dst_writer.dataset_id("field").unwrap();

    let mut expected_raw = Vec::new();
    for r in 0..3u64 {
        for c in 0..2u64 {
            let chunk = src_ds.read_raw_chunk(&[r, c]).unwrap().unwrap();
            if r == 2 && c == 1 {
                let mut raw_unfiltered = Vec::with_capacity(8 * 4);
                for dr in 0..2u64 {
                    for dc in 0..4u64 {
                        let idx = ((r * 2 + dr) * 8 + (c * 4 + dc)) as usize;
                        raw_unfiltered.extend_from_slice(&values[idx].to_le_bytes());
                    }
                }
                dst_writer
                    .write_raw_chunk(dst_id, &[r, c], 0b111, &raw_unfiltered)
                    .unwrap();
                expected_raw.push((r, c, 0b111u32, raw_unfiltered));
            } else {
                dst_writer
                    .write_raw_chunk(dst_id, &[r, c], chunk.filter_mask, &chunk.data)
                    .unwrap();
                expected_raw.push((r, c, chunk.filter_mask, chunk.data));
            }
        }
    }
    // Invalid filter_mask bit beyond declared pipeline must be rejected.
    assert!(dst_writer
        .write_raw_chunk(dst_id, &[0, 0], 0b1000, &[0u8; 32])
        .is_err());

    let dst_bytes = dst_writer.finish().unwrap().into_inner();
    let dst_file = Hdf5File::from_bytes(&dst_bytes).unwrap();
    let dst_ds = dst_file.dataset("/field").unwrap();

    for (r, c, mask, payload) in expected_raw {
        let got = dst_ds.read_raw_chunk(&[r, c]).unwrap().unwrap();
        assert_eq!(got.filter_mask, mask);
        assert_eq!(got.data, payload);
    }

    let decoded = dst_ds.read_array::<f32>().unwrap();
    assert!(equal_f32_nan(
        decoded.as_slice_memory_order().unwrap(),
        &values
    ));
}

#[test]
fn targeted_btree_v1_lookup_reads_subset_of_multi_level_tree() {
    // 200 chunks of 1x4 f32 exceeds BTREE_V1_MAX_CHILDREN (64), forcing a
    // multi-level v1 B-tree.
    let num_steps = 200u64;
    let values: Vec<f32> = (0..(num_steps * 4)).map(|i| i as f32).collect();
    let def = StreamingDatasetDef::typed::<f32>("series", vec![num_steps, 4]).chunked(vec![1, 4]);
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![def],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("series").unwrap();
    writer
        .write_slab(id, &[0, 0], &[num_steps, 4], &f32_bytes(&values))
        .unwrap();
    let bytes = writer.finish().unwrap().into_inner();

    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let ds = file.dataset("/series").unwrap();
    let chunk = ds.read_raw_chunk(&[0, 0]).unwrap().unwrap();
    assert_eq!(chunk.data, f32_bytes(&values[..4]));
    let last = ds.read_raw_chunk(&[num_steps - 1, 0]).unwrap().unwrap();
    assert_eq!(
        last.data,
        f32_bytes(&values[(num_steps as usize - 1) * 4..])
    );
    let slice = ds
        .read_slice::<f32>(&hdf5_reader::SliceInfo {
            selections: vec![
                hdf5_reader::SliceInfoElem::Slice {
                    start: 5,
                    end: 6,
                    step: 1,
                },
                hdf5_reader::SliceInfoElem::Slice {
                    start: 0,
                    end: 4,
                    step: 1,
                },
            ],
        })
        .unwrap();
    assert_eq!(slice.as_slice_memory_order().unwrap(), &values[20..24]);
}

#[test]
fn appender_partial_chunk_updates_with_fletcher32_pipelines_and_mask() {
    fn fletcher_desc() -> FilterDescription {
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        }
    }
    fn shuffle_desc() -> FilterDescription {
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        }
    }
    fn deflate_desc(level: u32) -> FilterDescription {
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![level],
        }
    }
    fn zstd_desc(level: u32) -> FilterDescription {
        FilterDescription {
            id: FILTER_ZSTD,
            name: Some("zstd".into()),
            client_data: vec![level],
        }
    }
    fn bzip2_desc(level: u32) -> FilterDescription {
        FilterDescription {
            id: FILTER_BZIP2,
            name: Some("bzip2".into()),
            client_data: vec![level],
        }
    }
    fn blosc_desc() -> FilterDescription {
        // [ver, ver_lz, typesize=4, nbytes=0, clevel=5, shuffle=1, compcode=4 (zlib)]
        FilterDescription {
            id: FILTER_BLOSC,
            name: Some("blosc".into()),
            client_data: vec![2, 1, 4, 0, 5, 1, 4],
        }
    }

    let rows = 4usize;
    let cols = 6usize;
    let initial: Vec<f32> = (0..(rows * cols))
        .map(|i| {
            if i == 5 {
                f32::NAN
            } else {
                (i as f32) * 1.25 - 3.5
            }
        })
        .collect();
    let patch_origin = [1u64, 1u64];
    let patch_shape = [2u64, 3u64];
    let patch_vals: Vec<f32> = vec![101.5, f32::NAN, 103.25, -204.5, 205.75, 206.0];
    let mut expected = initial.clone();
    for r in 0..2usize {
        for c in 0..3usize {
            expected[(1 + r) * cols + (1 + c)] = patch_vals[r * 3 + c];
        }
    }

    let pipelines: Vec<(&str, Vec<FilterDescription>)> = vec![
        (
            "fletcher32_shuffle_deflate",
            vec![fletcher_desc(), shuffle_desc(), deflate_desc(4)],
        ),
        ("fletcher32_zstd", vec![fletcher_desc(), zstd_desc(3)]),
        ("fletcher32_bzip2", vec![fletcher_desc(), bzip2_desc(5)]),
        ("fletcher32_blosc", vec![fletcher_desc(), blosc_desc()]),
        (
            "shuffle_deflate_fletcher32_last",
            vec![shuffle_desc(), deflate_desc(4), fletcher_desc()],
        ),
    ];

    for (label, filters) in pipelines {
        let mut ds = StreamingDatasetDef::typed::<f32>("field", vec![rows as u64, cols as u64])
            .chunked(vec![2, 3]);
        for f in filters {
            ds = ds.filter(f);
        }
        let mut writer = StreamingHdf5Writer::create(
            Cursor::new(Vec::new()),
            vec![ds],
            Vec::new(),
            Vec::new(),
            WriteOptions::default(),
        )
        .unwrap();
        let id = writer.dataset_id("field").unwrap();
        writer
            .write_slab(
                id,
                &[0, 0],
                &[rows as u64, cols as u64],
                &f32_bytes(&initial),
            )
            .unwrap();
        let initial_bytes = writer.finish().unwrap().into_inner();

        let mut appender = Hdf5Appender::open(Cursor::new(initial_bytes)).unwrap();
        appender
            .write_slab(
                "field",
                &patch_origin,
                &patch_shape,
                &f32_bytes(&patch_vals),
            )
            .unwrap();
        let updated_bytes = appender.finish().unwrap().into_inner();

        let file = Hdf5File::from_bytes(&updated_bytes).unwrap();
        let ds_r = file.dataset("/field").unwrap();
        let arr = ds_r.read_array::<f32>().unwrap();
        assert!(
            equal_f32_nan(arr.as_slice_memory_order().unwrap(), &expected),
            "{label}: bit-exact readback mismatch"
        );
        // Verify checksum integrity on stored updated chunks when Fletcher-32 is last.
        if label == "shuffle_deflate_fletcher32_last" {
            let raw = ds_r.read_raw_chunk(&[0, 0]).unwrap().unwrap();
            assert_eq!(raw.filter_mask, 0);
            let mut corrupted = raw.data.clone();
            let last = corrupted.len() - 1;
            corrupted[last] ^= 0x01;
            let reg = hdf5_reader::filters::FilterRegistry::new();
            let f_list = vec![shuffle_desc(), deflate_desc(4), fletcher_desc()];
            assert!(
                hdf5_reader::filters::apply_pipeline_into_with_security(
                    &corrupted,
                    &f_list,
                    0,
                    4,
                    Some(&reg),
                    Some(2 * 3 * 4),
                    None,
                    &mut Vec::new(),
                )
                .is_err(),
                "corrupted Fletcher-32 checksum must fail verification"
            );
        }
    }

    // Masked Fletcher-32: `[FLETCHER32, SHUFFLE, DEFLATE]` where chunk [0, 0]
    // was written with filter_mask=1 (skipping Fletcher-32), then partially updated.
    let mut unmasked_src = StreamingDatasetDef::typed::<f32>("src", vec![2, 3]).chunked(vec![2, 3]);
    unmasked_src = unmasked_src.filter(shuffle_desc()).filter(deflate_desc(4));
    let mut src_writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![unmasked_src],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let src_id = src_writer.dataset_id("src").unwrap();
    let c00_vals: Vec<f32> = vec![
        initial[0],
        initial[1],
        initial[2],
        initial[cols],
        initial[cols + 1],
        initial[cols + 2],
    ];
    src_writer
        .write_slab(src_id, &[0, 0], &[2, 3], &f32_bytes(&c00_vals))
        .unwrap();
    let src_bytes = src_writer.finish().unwrap().into_inner();
    let src_file = Hdf5File::from_bytes(&src_bytes).unwrap();
    let c00_encoded = src_file
        .dataset("/src")
        .unwrap()
        .read_raw_chunk(&[0, 0])
        .unwrap()
        .unwrap();

    let mut masked_ds = StreamingDatasetDef::typed::<f32>("field", vec![rows as u64, cols as u64])
        .chunked(vec![2, 3]);
    for f in [fletcher_desc(), shuffle_desc(), deflate_desc(4)] {
        masked_ds = masked_ds.filter(f);
    }
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![masked_ds],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("field").unwrap();
    // Write full dataset first, then overwrite chunk [0, 0] with filter_mask=1 (Fletcher-32 masked).
    writer
        .write_slab(
            id,
            &[0, 0],
            &[rows as u64, cols as u64],
            &f32_bytes(&initial),
        )
        .unwrap();
    writer
        .write_raw_chunk(id, &[0, 0], 1, &c00_encoded.data)
        .unwrap();
    let masked_bytes = writer.finish().unwrap().into_inner();

    let mut appender = Hdf5Appender::open(Cursor::new(masked_bytes)).unwrap();
    appender
        .write_slab(
            "field",
            &patch_origin,
            &patch_shape,
            &f32_bytes(&patch_vals),
        )
        .unwrap();
    let updated_bytes = appender.finish().unwrap().into_inner();
    let file = Hdf5File::from_bytes(&updated_bytes).unwrap();
    let arr = file.dataset("/field").unwrap().read_array::<f32>().unwrap();
    assert!(equal_f32_nan(
        arr.as_slice_memory_order().unwrap(),
        &expected
    ));
}

#[test]
fn appender_commits_shared_enum_datatype_and_rejects_conflicts() {
    use hdf5_writer::{ByteOrder, Datatype, EnumMember};

    let base_bytes = Hdf5Builder::new()
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let enum_dt = Datatype::Enum {
        base: Box::new(Datatype::FixedPoint {
            size: 1,
            signed: true,
            byte_order: ByteOrder::LittleEndian,
        }),
        members: vec![
            EnumMember {
                name: "bad".to_string(),
                value: vec![0_u8],
            },
            EnumMember {
                name: "good".to_string(),
                value: vec![1_u8],
            },
        ],
    };

    let mut appender = Hdf5Appender::open(Cursor::new(base_bytes)).unwrap();
    let addr1 = appender
        .commit_datatype("quality", enum_dt.clone())
        .unwrap();
    // Idempotent re-commit returns the same address.
    let addr2 = appender
        .commit_datatype("quality", enum_dt.clone())
        .unwrap();
    assert_eq!(addr1, addr2);
    assert_eq!(appender.committed_datatype_address("quality"), Some(addr1));

    // Conflicting definition under the same path is rejected.
    let conflicting = Datatype::Enum {
        base: Box::new(Datatype::FixedPoint {
            size: 1,
            signed: true,
            byte_order: ByteOrder::LittleEndian,
        }),
        members: vec![EnumMember {
            name: "bad".to_string(),
            value: vec![2_u8],
        }],
    };
    assert!(appender.commit_datatype("quality", conflicting).is_err());

    let empty_refs = std::collections::BTreeMap::new();
    let ds1 =
        StreamingDatasetDef::new("flag1", enum_dt.clone(), vec![4]).committed_datatype("quality");
    let ds2 = StreamingDatasetDef::new("flag2", enum_dt.clone(), vec![4])
        .chunked(vec![4])
        .committed_datatype("quality");
    appender
        .add_dataset(&ds1, Some(&[0_u8, 1, 1, 0]), &empty_refs)
        .unwrap();
    appender.add_dataset(&ds2, None, &empty_refs).unwrap();
    appender
        .write_slab("flag2", &[0], &[4], &[1_u8, 0, 0, 1])
        .unwrap();
    let bytes = appender.finish().unwrap().into_inner();

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let committed = h5.root_group().unwrap().committed_datatypes().unwrap();
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].0, "quality");
    assert_eq!(
        h5.dataset("/flag1").unwrap().read_raw_bytes().unwrap(),
        vec![0_u8, 1, 1, 0]
    );
    assert_eq!(
        h5.dataset("/flag2").unwrap().read_raw_bytes().unwrap(),
        vec![1_u8, 0, 0, 1]
    );
}

#[test]
fn streaming_hdf5_create_path_exclusive_rejects_existing_without_truncating() {
    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("existing.h5");
    std::fs::write(&existing, b"keep-existing-h5").unwrap();

    let ds = StreamingDatasetDef::typed::<i32>("v", vec![2]).chunked(vec![2]);
    let err = match StreamingHdf5Writer::create_path_exclusive(
        &existing,
        vec![ds.clone()],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    ) {
        Ok(_) => panic!("expected AlreadyExists error"),
        Err(e) => e,
    };
    assert!(matches!(
        err,
        hdf5_writer::Error::Guard(hdf5_writer::GuardError::Io(ref io_err))
            if io_err.kind() == std::io::ErrorKind::AlreadyExists
    ));
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-existing-h5");

    let fresh = dir.path().join("fresh.h5");
    let mut writer = StreamingHdf5Writer::create_path_exclusive(
        &fresh,
        vec![ds],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("v").unwrap();
    writer
        .write_slab(
            id,
            &[0],
            &[2],
            &[1_i32.to_le_bytes(), 2_i32.to_le_bytes()].concat(),
        )
        .unwrap();
    writer.finish().unwrap();

    let h5 = Hdf5File::open(&fresh).unwrap();
    assert_eq!(
        h5.dataset("/v").unwrap().read_raw_bytes().unwrap(),
        [1_i32.to_le_bytes(), 2_i32.to_le_bytes()].concat()
    );
}
