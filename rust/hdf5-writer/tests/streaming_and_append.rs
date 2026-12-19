use std::collections::BTreeMap;
use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AllocTime, AttributeBuilder, DatasetBuilder, FillTime, FilterDescription, Hdf5Appender,
    Hdf5Builder, StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE,
    FILTER_FLETCHER32, FILTER_SHUFFLE, UNLIMITED,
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
