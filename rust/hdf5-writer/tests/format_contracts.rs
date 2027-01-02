use std::collections::BTreeMap;
use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    jenkins_lookup3, AllocTime, AppenderOptions, ArchivalProfile, AttributeBuilder, ByteOrder,
    CompoundField, DatasetBuilder, Datatype, EnumMember, FillTime, FilterDescription, Hdf5Appender,
    Hdf5Builder, Hdf5SwmrWriter, Hdf5Writer, OnionWriter, OnionWriterOptions, StreamingDatasetDef,
    StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE,
    FILTER_ZSTD, UNLIMITED,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn superblock_eof(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[28..36].try_into().unwrap())
}

fn assert_eof_matches_file_len(bytes: &[u8], context: &str) {
    assert_eq!(
        superblock_eof(bytes),
        bytes.len() as u64,
        "{context}: superblock eof_address must equal physical length"
    );
    assert_eq!(
        bytes.len() % 8,
        0,
        "{context}: file length must be 8-byte aligned"
    );
}

fn find_ohdr_message(bytes: &[u8], header_addr: usize, target_type: u8) -> Option<(u8, &[u8])> {
    assert_eq!(&bytes[header_addr..header_addr + 4], b"OHDR");
    assert_eq!(bytes[header_addr + 4], 2);
    let flags = bytes[header_addr + 5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let hdr_len = if (flags & 0x04) != 0 { 6usize } else { 4usize };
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
    while pos + hdr_len <= end {
        let type_id = bytes[pos];
        let size = usize::from(u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]));
        let msg_flags = bytes[pos + 3];
        let payload = &bytes[pos + hdr_len..pos + hdr_len + size];
        if type_id == target_type {
            return Some((msg_flags, payload));
        }
        pos += hdr_len + size;
    }
    None
}

fn read_dimension_list_target(bytes: &[u8], dataset_path: &str) -> u64 {
    let file = Hdf5File::from_bytes(bytes).unwrap();
    let ds = file.dataset(dataset_path).unwrap();
    let attrs = ds.raw_attributes().unwrap();
    let dim_list = attrs
        .iter()
        .find(|a| a.name() == "DIMENSION_LIST")
        .unwrap()
        .message();
    let raw = &dim_list.raw_data;
    assert!(raw.len() >= 16);
    let gcol_addr = usize::try_from(u64::from_le_bytes(raw[4..12].try_into().unwrap())).unwrap();
    let obj_idx = u16::from_le_bytes(raw[12..14].try_into().unwrap());
    assert_eq!(&bytes[gcol_addr..gcol_addr + 4], b"GCOL");
    let col_size = usize::try_from(u64::from_le_bytes(
        bytes[gcol_addr + 8..gcol_addr + 16].try_into().unwrap(),
    ))
    .unwrap();
    let mut pos = gcol_addr + 16;
    while pos + 16 <= gcol_addr + col_size {
        let idx = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        let len = usize::try_from(u64::from_le_bytes(
            bytes[pos + 8..pos + 16].try_into().unwrap(),
        ))
        .unwrap();
        pos += 16;
        if idx == 0 {
            break;
        }
        if idx == obj_idx {
            assert!(len >= 8);
            return u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        }
        pos += (len + 7) & !7;
    }
    panic!("global heap object {obj_idx} not found");
}

#[test]
fn streaming_and_appender_keep_superblock_eof_equal_to_file_size() {
    // Zero-chunk unlimited dataset.
    let ds = StreamingDatasetDef::typed::<f32>("empty_unlim", vec![0, 4])
        .max_shape(vec![UNLIMITED, 4])
        .chunked(vec![2, 4]);
    let w = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let bytes = w.finish().unwrap().into_inner();
    assert_eof_matches_file_len(&bytes, "zero-chunk unlimited");
    let _ = Hdf5File::from_bytes(&bytes).unwrap();

    // Zero-chunk no_fill dataset.
    let ds_nf = StreamingDatasetDef::typed::<f32>("sparse_nf", vec![8, 8])
        .chunked(vec![4, 4])
        .fill_value((-1.0_f32).to_le_bytes().to_vec())
        .no_fill();
    let w_nf = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds_nf],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let nf_bytes = w_nf.finish().unwrap().into_inner();
    assert_eof_matches_file_len(&nf_bytes, "zero-chunk no_fill");

    // Unaligned compressed chunk payload + Hdf5Appender add_dataset into nested group.
    let ds_c = StreamingDatasetDef::typed::<f32>("comp", vec![0, 3])
        .max_shape(vec![UNLIMITED, 3])
        .chunked(vec![2, 3])
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![6],
        });
    let mut wc = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds_c],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id = wc.dataset_id("comp").unwrap();
    wc.write_slab(
        id,
        &[0, 0],
        &[2, 3],
        &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
    .unwrap();
    let comp_bytes = wc.finish().unwrap().into_inner();
    assert_eof_matches_file_len(&comp_bytes, "compressed stream");

    let mut app = Hdf5Appender::open(Cursor::new(comp_bytes)).unwrap();
    let extra = StreamingDatasetDef::typed::<i16>("grp/sub/short_var", vec![3]);
    let raw: Vec<u8> = [10_i16, 20, 30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let _ = app
        .add_dataset(&extra, Some(&raw), &BTreeMap::new())
        .unwrap();
    let app_bytes = app.finish().unwrap().into_inner();
    assert_eof_matches_file_len(&app_bytes, "appender add_dataset in nested group");
    let f = Hdf5File::from_bytes(&app_bytes).unwrap();
    assert_eq!(
        f.dataset("/grp/sub/short_var")
            .unwrap()
            .read_array::<i16>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[10, 20, 30]
    );
}

#[test]
fn opaque_datatype_encodes_eight_byte_padded_tag_length_and_enforces_limit() {
    for (tag, expected_flag) in [
        ("", 0u8),
        ("a", 8),
        ("rgb", 8),
        ("1234567", 8),
        ("12345678", 16),
    ] {
        let bytes = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::new(
                    "op",
                    Datatype::Opaque {
                        size: 3,
                        tag: tag.into(),
                    },
                    vec![1],
                )
                .raw_data(vec![1, 2, 3]),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap();
        let file = Hdf5File::from_bytes(&bytes).unwrap();
        let addr = usize::try_from(file.dataset("/op").unwrap().address()).unwrap();
        let (_, payload) = find_ohdr_message(&bytes, addr, 0x03).unwrap();
        assert_eq!(payload[0] & 0x0f, 5, "opaque class");
        assert_eq!(
            payload[1], expected_flag,
            "opaque tag '{tag}' must record 8-byte-padded length"
        );
    }

    // Tag length 247 -> padded 248 (0xf8) succeeds.
    let ok247 = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::new(
                "op247",
                Datatype::Opaque {
                    size: 1,
                    tag: "x".repeat(247),
                },
                vec![1],
            )
            .raw_data(vec![5]),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default());
    assert!(ok247.is_ok());

    // Tag lengths 248 and 249 -> padded 256 (> 0xff) rejected.
    for len in [248usize, 249] {
        let err = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::new(
                    "op_too_long",
                    Datatype::Opaque {
                        size: 1,
                        tag: "x".repeat(len),
                    },
                    vec![1],
                )
                .raw_data(vec![5]),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default());
        assert!(err.is_err(), "tag len {len} must be rejected");
    }

    // Nested Opaque inside Compound.
    let cmp = Datatype::Compound {
        size: 7,
        fields: vec![
            CompoundField {
                name: "raw".into(),
                byte_offset: 0,
                datatype: Datatype::Opaque {
                    size: 3,
                    tag: "rgb".into(),
                },
            },
            CompoundField {
                name: "code".into(),
                byte_offset: 3,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
        ],
    };
    let mut raw = vec![1u8, 2, 3];
    raw.extend_from_slice(&42_i32.to_le_bytes());
    let cmp_bytes = Hdf5Builder::new()
        .dataset(DatasetBuilder::new("cmp", cmp, vec![1]).raw_data(raw))
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let f = Hdf5File::from_bytes(&cmp_bytes).unwrap();
    let addr = usize::try_from(f.dataset("/cmp").unwrap().address()).unwrap();
    let (_, dt) = find_ohdr_message(&cmp_bytes, addr, 0x03).unwrap();
    let pos = dt.windows(4).position(|w| w == b"rgb\0").unwrap();
    assert_eq!(dt[pos - 7], 8, "nested opaque tag flag must be padded to 8");
}

#[test]
fn streaming_writer_protects_flushed_chunks_clears_stale_partials_and_keeps_shape_atomic() {
    // 1. Unfiltered partial overwrite of an already-flushed chunk is rejected (never wipes data).
    let ds = StreamingDatasetDef::typed::<f32>("a", vec![4, 4])
        .chunked(vec![4, 4])
        .fill_value((-999.0_f32).to_le_bytes().to_vec());
    let mut w = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id = w.dataset_id("a").unwrap();
    let initial: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    w.write_slab(id, &[0, 0], &[4, 4], &f32_bytes(&initial))
        .unwrap();
    assert!(w
        .write_slab(id, &[0, 0], &[1, 1], &f32_bytes(&[999.0]))
        .is_err());
    let bytes = w.finish().unwrap().into_inner();
    let f = Hdf5File::from_bytes(&bytes).unwrap();
    assert_eq!(
        f.dataset("/a")
            .unwrap()
            .read_array::<f32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        initial.as_slice()
    );

    // 2. write_chunk removes stale partial buffer so finish() cannot clobber newer chunk.
    let ds_b = StreamingDatasetDef::typed::<f32>("b", vec![4, 4])
        .chunked(vec![4, 4])
        .fill_value((-1.0_f32).to_le_bytes().to_vec());
    let mut wb = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds_b],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id_b = wb.dataset_id("b").unwrap();
    wb.write_slab(id_b, &[0, 0], &[1, 4], &f32_bytes(&[100.0; 4]))
        .unwrap();
    wb.write_chunk(id_b, &[0, 0], &f32_bytes(&[200.0; 16]))
        .unwrap();
    let bytes_b = wb.finish().unwrap().into_inner();
    let fb = Hdf5File::from_bytes(&bytes_b).unwrap();
    assert_eq!(
        fb.dataset("/b")
            .unwrap()
            .read_array::<f32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[200.0_f32; 16]
    );

    // 3. Rejected write_slab leaves current_shape unchanged.
    let ds_l = StreamingDatasetDef::typed::<f32>("l", vec![0, 4])
        .max_shape(vec![UNLIMITED, 4])
        .chunked(vec![2, 4])
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![1],
        });
    let mut wl = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![ds_l],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id_l = wl.dataset_id("l").unwrap();
    wl.write_slab(id_l, &[0, 0], &[2, 4], &f32_bytes(&[1.0; 8]))
        .unwrap();
    assert_eq!(wl.current_shape(id_l).unwrap(), &[2, 4]);
    assert!(wl
        .write_slab(id_l, &[1, 0], &[3, 4], &f32_bytes(&[2.0; 12]))
        .is_err());
    assert_eq!(wl.current_shape(id_l).unwrap(), &[2, 4]);
}

#[test]
fn appender_honors_filter_mask_shuffle_width_and_rejects_short_decoded_chunks() {
    let vals: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let ds = DatasetBuilder::typed_data("d", vec![4, 4], &vals)
        .unwrap()
        .chunked(vec![4, 4])
        .filter(FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        })
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![3],
        })
        .filter(FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        });
    let mut bytes = Hdf5Builder::new()
        .dataset(ds)
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    // Locate the v1 B-tree entry and rewrite chunk payload skipping shuffle (mask=1),
    // deflate (mask=2), or fletcher32 (mask=4).
    let tree_pos = bytes.windows(4).position(|w| w == b"TREE").unwrap();
    let chunk_size = u32::from_le_bytes(bytes[tree_pos + 24..tree_pos + 28].try_into().unwrap());
    let chunk_addr = usize::try_from(u64::from_le_bytes(
        bytes[tree_pos + 24 + 32..tree_pos + 24 + 40]
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    let _ = (chunk_size, chunk_addr);

    // Build a file with shuffle bypassed (filter_mask = 1) by replacing the single
    // chunk with deflate+fletcher32 over unshuffled bytes.
    let unshuffled_ds = DatasetBuilder::typed_data("u", vec![4, 4], &vals)
        .unwrap()
        .chunked(vec![4, 4])
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![3],
        })
        .filter(FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        });
    let unshuffled_bytes = Hdf5Builder::new()
        .dataset(unshuffled_ds)
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let u_tree = unshuffled_bytes
        .windows(4)
        .position(|w| w == b"TREE")
        .unwrap();
    let u_size = u32::from_le_bytes(
        unshuffled_bytes[u_tree + 24..u_tree + 28]
            .try_into()
            .unwrap(),
    );
    let u_addr = usize::try_from(u64::from_le_bytes(
        unshuffled_bytes[u_tree + 24 + 32..u_tree + 24 + 40]
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    let u_payload = &unshuffled_bytes[u_addr..u_addr + u_size as usize];

    let new_chunk_addr = bytes.len() as u64;
    bytes.extend_from_slice(u_payload);
    while bytes.len() % 8 != 0 {
        bytes.push(0);
    }
    let eof = bytes.len() as u64;
    bytes[tree_pos + 24..tree_pos + 28].copy_from_slice(&u_size.to_le_bytes());
    bytes[tree_pos + 28..tree_pos + 32].copy_from_slice(&1u32.to_le_bytes()); // filter_mask = 1 (skip shuffle)
    bytes[tree_pos + 24 + 32..tree_pos + 24 + 40].copy_from_slice(&new_chunk_addr.to_le_bytes());
    bytes[28..36].copy_from_slice(&eof.to_le_bytes());
    let sb_sum = jenkins_lookup3(&bytes[..44]);
    bytes[44..48].copy_from_slice(&sb_sum.to_le_bytes());

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    app.write_slab("d", &[0, 0], &[1, 1], &999.0_f32.to_le_bytes())
        .unwrap();
    let updated = app.finish().unwrap().into_inner();
    let f = Hdf5File::from_bytes(&updated).unwrap();
    let got = f
        .dataset("/d")
        .unwrap()
        .read_array::<f32>()
        .unwrap()
        .as_slice_memory_order()
        .unwrap()
        .to_vec();
    let mut expected = vals.clone();
    expected[0] = 999.0;
    assert_eq!(got, expected);

    // Shuffle width client_data = [2] on f32 dataset must round-trip cleanly.
    let mut w2_bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("e", vec![4, 4], &vals)
                .unwrap()
                .chunked(vec![4, 4])
                .filter(FilterDescription {
                    id: FILTER_SHUFFLE,
                    name: None,
                    client_data: Vec::new(),
                }),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    // Re-encode chunk with shuffle width 2 and patch pipeline client_data[0] = 2 + OHDR checksum.
    let f0 = Hdf5File::from_bytes(&w2_bytes).unwrap();
    let e_addr = usize::try_from(f0.dataset("/e").unwrap().address()).unwrap();
    let e_tree = w2_bytes.windows(4).position(|w| w == b"TREE").unwrap();
    let e_chunk_addr = usize::try_from(u64::from_le_bytes(
        w2_bytes[e_tree + 24 + 32..e_tree + 24 + 40]
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    let raw_bytes = f32_bytes(&vals);
    let mut shuffled2 = vec![0u8; raw_bytes.len()];
    let n2 = raw_bytes.len() / 2;
    for i in 0..n2 {
        shuffled2[i] = raw_bytes[i * 2];
        shuffled2[n2 + i] = raw_bytes[i * 2 + 1];
    }
    w2_bytes[e_chunk_addr..e_chunk_addr + raw_bytes.len()].copy_from_slice(&shuffled2);
    // Patch filter pipeline client_data[0] from 4 -> 2 inside OHDR.
    let fp_pat = [2u8, 1, 2, 0, 0, 0, 1, 0, 4, 0, 0, 0];
    let fp_pos = w2_bytes[e_addr..]
        .windows(fp_pat.len())
        .position(|w| w == fp_pat)
        .unwrap()
        + e_addr;
    w2_bytes[fp_pos + 8..fp_pos + 12].copy_from_slice(&2u32.to_le_bytes());
    let flags = w2_bytes[e_addr + 5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let mut padded = [0u8; 8];
    padded[..size_width].copy_from_slice(&w2_bytes[e_addr + 6..e_addr + 6 + size_width]);
    let body_len = 6 + size_width + usize::try_from(u64::from_le_bytes(padded)).unwrap();
    let ohdr_sum = jenkins_lookup3(&w2_bytes[e_addr..e_addr + body_len]);
    w2_bytes[e_addr + body_len..e_addr + body_len + 4].copy_from_slice(&ohdr_sum.to_le_bytes());

    let mut app2 = Hdf5Appender::open(Cursor::new(w2_bytes)).unwrap();
    app2.write_slab("e", &[0, 0], &[1, 1], &999.0_f32.to_le_bytes())
        .unwrap();
    let updated2 = app2.finish().unwrap().into_inner();
    // Verify the rewritten chunk referenced by the live B-tree is byte-shuffled
    // at width 2 (matching `client_data[0] = 2`), not the dataset element width of 4.
    let (_, layout2) = find_ohdr_message(&updated2, e_addr, 0x08).unwrap();
    let e_tree2 = usize::try_from(u64::from_le_bytes(layout2[3..11].try_into().unwrap())).unwrap();
    assert_eq!(&updated2[e_tree2..e_tree2 + 4], b"TREE");
    let e_chunk_addr2 = usize::try_from(u64::from_le_bytes(
        updated2[e_tree2 + 24 + 32..e_tree2 + 24 + 40]
            .try_into()
            .unwrap(),
    ))
    .unwrap();
    let stored2 = &updated2[e_chunk_addr2..e_chunk_addr2 + raw_bytes.len()];
    let mut unshuffled2 = vec![0u8; stored2.len()];
    for i in 0..n2 {
        unshuffled2[i * 2] = stored2[i];
        unshuffled2[i * 2 + 1] = stored2[n2 + i];
    }
    let got2: Vec<f32> = unshuffled2
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(got2, expected);

    // Truncated unfiltered chunk must error rather than zero-padding silently.
    let mut short_bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("s", vec![4, 4], &vals)
                .unwrap()
                .chunked(vec![4, 4]),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let s_tree = short_bytes.windows(4).position(|w| w == b"TREE").unwrap();
    short_bytes[s_tree + 24..s_tree + 28].copy_from_slice(&12u32.to_le_bytes());
    let mut app3 = Hdf5Appender::open(Cursor::new(short_bytes)).unwrap();
    assert!(app3
        .write_slab("s", &[0, 0], &[1, 1], &999.0_f32.to_le_bytes())
        .is_err());
}

#[test]
fn reference_list_update_preserves_scale_address_and_dimension_list_pointers() {
    let scale = DatasetBuilder::typed_data("t", vec![2], &[1.0_f32, 2.0])
        .unwrap()
        .chunked(vec![2])
        .max_shape(vec![UNLIMITED])
        .attribute(AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![("v1".into(), 0)],
        ));
    let v1 = DatasetBuilder::typed_data("v1", vec![2], &[10.0_f32, 20.0])
        .unwrap()
        .chunked(vec![2])
        .max_shape(vec![UNLIMITED])
        .attribute(AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            vec![vec!["t".into()]],
        ));
    let bytes = Hdf5Builder::new()
        .dataset(scale)
        .dataset(v1)
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    let old_t_addr = app.dataset_address("t").unwrap();
    let v2_def = StreamingDatasetDef::typed::<f32>("v2", vec![2])
        .chunked(vec![2])
        .max_shape(vec![UNLIMITED]);
    let v2_addr = app
        .add_dataset(&v2_def, Some(&f32_bytes(&[30.0, 40.0])), &BTreeMap::new())
        .unwrap();
    app.append_reference_list_entry("t", v2_addr, 0).unwrap();
    let v3_def = StreamingDatasetDef::typed::<f32>("v3", vec![2])
        .chunked(vec![2])
        .max_shape(vec![UNLIMITED]);
    let v3_addr = app
        .add_dataset(&v3_def, Some(&f32_bytes(&[50.0, 60.0])), &BTreeMap::new())
        .unwrap();
    // Second call exercises OCHK continuation chaining / redirection.
    app.append_reference_list_entry("t", v3_addr, 0).unwrap();
    assert_eq!(app.dataset_address("t").unwrap(), old_t_addr);
    // Extending t after continuation rewrite must succeed.
    app.write_slab("t", &[2], &[2], &f32_bytes(&[3.0, 4.0]))
        .unwrap();
    let final_bytes = app.finish().unwrap().into_inner();
    assert_eof_matches_file_len(&final_bytes, "after reference list updates");
    let target = read_dimension_list_target(&final_bytes, "/v1");
    assert_eq!(target, old_t_addr);
    let f = Hdf5File::from_bytes(&final_bytes).unwrap();
    assert_eq!(
        f.dataset("/t")
            .unwrap()
            .read_array::<f32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    let ref_attr = f
        .dataset("/t")
        .unwrap()
        .raw_attributes()
        .unwrap()
        .into_iter()
        .find(|a| a.name() == "REFERENCE_LIST")
        .unwrap();
    assert_eq!(ref_attr.message().raw_data.len(), 3 * 16);
}

#[test]
fn appender_handles_scalar_compact_enum_array_compound_and_committed_types() {
    // 0-D scalar write_slab must succeed without underflow panic.
    let s_bytes = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("s", Vec::<u64>::new(), &[42_i32]).unwrap())
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let mut s_app = Hdf5Appender::open(Cursor::new(s_bytes)).unwrap();
    s_app
        .write_slab("s", &[], &[], &99_i32.to_le_bytes())
        .unwrap();
    let s_out = s_app.finish().unwrap().into_inner();
    assert_eq!(
        Hdf5File::from_bytes(&s_out)
            .unwrap()
            .dataset("/s")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[99]
    );

    // Compact, Enum, Array, Compound, and committed datatype in the same file.
    let enum_dt = Datatype::Enum {
        base: Box::new(Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order: ByteOrder::LittleEndian,
        }),
        members: vec![
            EnumMember {
                name: "off".into(),
                value: vec![0],
            },
            EnumMember {
                name: "on".into(),
                value: vec![1],
            },
        ],
    };
    let array_dt = Datatype::Array {
        base: Box::new(Datatype::FixedPoint {
            size: 2,
            signed: true,
            byte_order: ByteOrder::LittleEndian,
        }),
        dims: vec![2],
    };
    let cmp_dt = Datatype::Compound {
        size: 8,
        fields: vec![
            CompoundField {
                name: "a".into(),
                byte_offset: 0,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
            CompoundField {
                name: "b".into(),
                byte_offset: 4,
                datatype: Datatype::FloatingPoint {
                    size: 4,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
        ],
    };
    let mut cmp_raw = Vec::new();
    cmp_raw.extend_from_slice(&7_i32.to_le_bytes());
    cmp_raw.extend_from_slice(&1.5_f32.to_le_bytes());
    let mixed = Hdf5Builder::new()
        .committed_datatype(hdf5_writer::CommittedDatatypeBuilder::new(
            "cmp_t",
            cmp_dt.clone(),
        ))
        .dataset(
            DatasetBuilder::typed_data("tiny", vec![2], &[1_i32, 2])
                .unwrap()
                .compact(),
        )
        .dataset(DatasetBuilder::new("flag", enum_dt.clone(), vec![2]).raw_data(vec![0, 1]))
        .dataset(
            DatasetBuilder::new("pair", array_dt.clone(), vec![1]).raw_data(
                [10_i16, 20]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        )
        .dataset(
            DatasetBuilder::new("rec", cmp_dt.clone(), vec![1])
                .committed_datatype("cmp_t")
                .raw_data(cmp_raw),
        )
        .dataset(DatasetBuilder::typed_data("target", vec![2], &[5.0_f32, 6.0]).unwrap())
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    let mut m_app = Hdf5Appender::open(Cursor::new(mixed)).unwrap();
    assert_eq!(m_app.dataset_info("flag").unwrap().datatype, enum_dt);
    assert_eq!(m_app.dataset_info("pair").unwrap().datatype, array_dt);
    assert_eq!(m_app.dataset_info("rec").unwrap().datatype, cmp_dt);
    assert!(m_app
        .write_slab("tiny", &[0], &[1], &9_i32.to_le_bytes())
        .is_err());
    m_app
        .write_slab("target", &[0], &[2], &f32_bytes(&[7.0, 8.0]))
        .unwrap();
    let m_out = m_app.finish().unwrap().into_inner();
    assert_eq!(
        Hdf5File::from_bytes(&m_out)
            .unwrap()
            .dataset("/target")
            .unwrap()
            .read_array::<f32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[7.0, 8.0]
    );

    // Corrupted chunk_shape == 0 must return Err rather than panicking.
    let mut bad_chunk = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("c", vec![4], &[1_i32, 2, 3, 4])
                .unwrap()
                .chunked(vec![2]),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let c_addr = usize::try_from(
        Hdf5File::from_bytes(&bad_chunk)
            .unwrap()
            .dataset("/c")
            .unwrap()
            .address(),
    )
    .unwrap();
    let layout_pat = [3u8, 2, 2];
    let lpos = bad_chunk[c_addr..]
        .windows(layout_pat.len())
        .position(|w| w == layout_pat)
        .unwrap()
        + c_addr;
    bad_chunk[lpos + 11..lpos + 15].copy_from_slice(&0u32.to_le_bytes());
    let flags = bad_chunk[c_addr + 5];
    let sw = 1usize << usize::from(flags & 0x03);
    let mut padded = [0u8; 8];
    padded[..sw].copy_from_slice(&bad_chunk[c_addr + 6..c_addr + 6 + sw]);
    let bl = 6 + sw + usize::try_from(u64::from_le_bytes(padded)).unwrap();
    let sum = jenkins_lookup3(&bad_chunk[c_addr..c_addr + bl]);
    bad_chunk[c_addr + bl..c_addr + bl + 4].copy_from_slice(&sum.to_le_bytes());
    assert!(Hdf5Appender::open(Cursor::new(bad_chunk)).is_err());

    // Two hard links pointing to the same dataset (DAG, not a cycle) must open cleanly.
    let mut dag_bytes = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("orig", vec![2], &[11_i32, 22]).unwrap())
        .dataset(DatasetBuilder::typed_data("alias", vec![2], &[33_i32, 44]).unwrap())
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let dag_f = Hdf5File::from_bytes(&dag_bytes).unwrap();
    let orig_addr = dag_f.dataset("/orig").unwrap().address();
    let alias_addr = dag_f.dataset("/alias").unwrap().address();
    let root_addr = usize::try_from(dag_f.root_group().unwrap().address()).unwrap();
    let r_flags = dag_bytes[root_addr + 5];
    let r_sw = 1usize << usize::from(r_flags & 0x03);
    let mut r_pad = [0u8; 8];
    r_pad[..r_sw].copy_from_slice(&dag_bytes[root_addr + 6..root_addr + 6 + r_sw]);
    let r_bl = 6 + r_sw + usize::try_from(u64::from_le_bytes(r_pad)).unwrap();
    let alias_bytes = alias_addr.to_le_bytes();
    let alias_pos = dag_bytes[root_addr..root_addr + r_bl]
        .windows(8)
        .position(|w| w == alias_bytes)
        .unwrap()
        + root_addr;
    dag_bytes[alias_pos..alias_pos + 8].copy_from_slice(&orig_addr.to_le_bytes());
    let r_sum = jenkins_lookup3(&dag_bytes[root_addr..root_addr + r_bl]);
    dag_bytes[root_addr + r_bl..root_addr + r_bl + 4].copy_from_slice(&r_sum.to_le_bytes());
    let dag_app = Hdf5Appender::open(Cursor::new(dag_bytes)).unwrap();
    assert_eq!(dag_app.dataset_address("orig"), Some(orig_addr));
    assert_eq!(dag_app.dataset_address("alias"), Some(orig_addr));
}

#[test]
fn monolithic_edge_chunk_slack_and_early_always_fill_are_materialized() {
    for filtered in [false, true] {
        let vals: Vec<f32> = (1..=6).map(|i| i as f32).collect();
        let mut ds = DatasetBuilder::typed_data("h", vec![3, 2], &vals)
            .unwrap()
            .max_shape(vec![UNLIMITED, 2])
            .chunked(vec![2, 2])
            .fill_value((-999.0_f32).to_le_bytes().to_vec());
        if filtered {
            ds = ds.filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![3],
            });
        }
        let bytes = Hdf5Builder::new()
            .dataset(ds)
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap();
        let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
        app.write_slab("h", &[5, 0], &[1, 2], &f32_bytes(&[11.0, 12.0]))
            .unwrap();
        let out = app.finish().unwrap().into_inner();
        let arr = Hdf5File::from_bytes(&out)
            .unwrap()
            .dataset("/h")
            .unwrap()
            .read_array::<f32>()
            .unwrap();
        assert_eq!(arr[[3, 0]], -999.0);
        assert_eq!(arr[[3, 1]], -999.0);
        assert_eq!(arr[[4, 0]], -999.0);
        assert_eq!(arr[[4, 1]], -999.0);
        assert_eq!(arr[[5, 0]], 11.0);
        assert_eq!(arr[[5, 1]], 12.0);
    }

    // AllocTime::Early + FillTime::Always with raw_data=None must allocate filled storage.
    let early_bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed::<i32>("ec", vec![4])
                .fill_time(FillTime::Always)
                .alloc_time(AllocTime::Early)
                .fill_value((-77_i32).to_le_bytes().to_vec()),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let f = Hdf5File::from_bytes(&early_bytes).unwrap();
    let addr = usize::try_from(f.dataset("/ec").unwrap().address()).unwrap();
    let (_, layout) = find_ohdr_message(&early_bytes, addr, 0x08).unwrap();
    let data_addr = u64::from_le_bytes(layout[2..10].try_into().unwrap());
    assert_ne!(
        data_addr,
        u64::MAX,
        "AllocTime::Early must not emit HADDR_UNDEF"
    );
    assert_eq!(
        f.dataset("/ec")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[-77, -77, -77, -77]
    );
}

#[test]
fn spec_validation_rejects_embedded_nuls_rank_over_32_and_overlapping_compound_fields() {
    // Embedded NUL in dataset name and attribute name.
    assert!(Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("bad\0name", vec![1], &[1_i32]).unwrap())
        .into_plan()
        .is_err());
    assert!(Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("ok", vec![1], &[1_i32])
                .unwrap()
                .attribute(AttributeBuilder::fixed_string("k\0ey", "val")),
        )
        .into_plan()
        .is_err());
    assert!(Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("ok", vec![1], &[1_i32])
                .unwrap()
                .attribute(AttributeBuilder::fixed_string("key", "v\0al")),
        )
        .into_plan()
        .is_err());

    // Rank 32 accepted, rank 33 rejected for dataset and Array datatype.
    assert!(Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("r32", vec![1; 32], &[1_i32]).unwrap())
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .is_ok());
    assert!(Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("r33", vec![1; 33], &[1_i32]).unwrap())
        .into_plan()
        .is_err());
    assert!(StreamingDatasetDef::typed::<i32>("sr33", vec![1; 33])
        .validate()
        .is_err());
    let arr33 = Datatype::Array {
        base: Box::new(Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order: ByteOrder::LittleEndian,
        }),
        dims: vec![1; 33],
    };
    assert!(Hdf5Builder::new()
        .dataset(DatasetBuilder::new("a33", arr33, vec![1]).raw_data(vec![1]))
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .is_err());

    // Overlapping Compound fields rejected, adjacent fields accepted.
    let overlap = Datatype::Compound {
        size: 8,
        fields: vec![
            CompoundField {
                name: "a".into(),
                byte_offset: 0,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
            CompoundField {
                name: "b".into(),
                byte_offset: 2,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
        ],
    };
    assert!(Hdf5Builder::new()
        .dataset(DatasetBuilder::new("ov", overlap, vec![1]).raw_data(vec![0; 8]))
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .is_err());

    let adjacent = Datatype::Compound {
        size: 8,
        fields: vec![
            CompoundField {
                name: "a".into(),
                byte_offset: 0,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
            CompoundField {
                name: "b".into(),
                byte_offset: 4,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
        ],
    };
    assert!(Hdf5Builder::new()
        .dataset(DatasetBuilder::new("adj", adjacent, vec![1]).raw_data(vec![0; 8]))
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .is_ok());
}

#[test]
fn unallocated_contiguous_datasets_encode_logical_byte_size_across_all_writers() {
    fn assert_unallocated_contiguous_layout(bytes: &[u8], ds_name: &str, expected_size: u64) {
        let file = Hdf5File::from_bytes(bytes).unwrap();
        let ds = file.dataset(ds_name).unwrap();
        assert!(
            ds.contiguous_extent().is_none(),
            "{ds_name} must report unallocated contiguous extent"
        );
        let addr = usize::try_from(ds.address()).unwrap();
        let (_flags, layout_payload) =
            find_ohdr_message(bytes, addr, 0x08).expect("missing layout message");
        assert_eq!(layout_payload[0], 3, "expected layout message version 3");
        assert_eq!(layout_payload[1], 1, "expected contiguous layout class 1");
        let data_addr = u64::from_le_bytes(layout_payload[2..10].try_into().unwrap());
        let data_size = u64::from_le_bytes(layout_payload[10..18].try_into().unwrap());
        assert_eq!(
            data_addr,
            u64::MAX,
            "{ds_name} unallocated contiguous address must be HADDR_UNDEF"
        );
        assert_eq!(
            data_size, expected_size,
            "{ds_name} unallocated contiguous size must match logical byte size"
        );
    }

    // 1. One-shot writer (`Hdf5WritePlan::encode`).
    let one_shot = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<i32>("dim_y", vec![3]).no_fill())
        .dataset(
            DatasetBuilder::typed_with_order::<i32>("filled", vec![2, 3], ByteOrder::LittleEndian)
                .fill_value((-7_i32).to_le_bytes()),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    assert_unallocated_contiguous_layout(&one_shot, "/dim_y", 12);
    assert_unallocated_contiguous_layout(&one_shot, "/filled", 24);
    assert_eq!(
        Hdf5File::from_bytes(&one_shot)
            .unwrap()
            .dataset("/filled")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[-7; 6]
    );

    // 2. Streaming writer (`StreamingHdf5Writer`).
    let mut sw = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![
            StreamingDatasetDef::typed::<i32>("dim_y", vec![3]).unallocated(),
            StreamingDatasetDef::typed::<f32>("filled", vec![2, 4])
                .unallocated()
                .fill_value(1.5_f32.to_le_bytes().to_vec()),
        ],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let dy_id = sw.dataset_id("dim_y").unwrap();
    assert!(sw.write_contiguous_at(dy_id, 0, &[1, 2, 3, 4]).is_err());
    let streamed = sw.finish().unwrap().into_inner();
    assert_unallocated_contiguous_layout(&streamed, "/dim_y", 12);
    assert_unallocated_contiguous_layout(&streamed, "/filled", 32);

    // 3. Appender (`Hdf5Appender::add_dataset`).
    let mut app = Hdf5Appender::open(Cursor::new(one_shot)).unwrap();
    let target_addrs = BTreeMap::new();
    app.add_dataset(
        &StreamingDatasetDef::typed::<i32>("added_unalloc", vec![5]).no_fill(),
        None,
        &target_addrs,
    )
    .unwrap();
    let appended = app.finish().unwrap().into_inner();
    assert_unallocated_contiguous_layout(&appended, "/added_unalloc", 20);
}

#[test]
fn archival_profile_locks_hdf5_writer_streaming_appender_swmr_and_onion() {
    let profile = ArchivalProfile::strict();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed::<f32>("signal", vec![64])
                .data(&(0..64).map(|i| i as f32).collect::<Vec<_>>())
                .unwrap()
                .chunked(vec![32])
                .filter(FilterDescription {
                    id: FILTER_SHUFFLE,
                    name: None,
                    client_data: vec![4],
                })
                .filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![4],
                })
                .filter(FilterDescription {
                    id: FILTER_FLETCHER32,
                    name: None,
                    client_data: vec![],
                }),
        )
        .into_plan()
        .unwrap();

    let opts = WriteOptions::archival(profile);
    let cursor = Hdf5Writer::new(Cursor::new(Vec::new()), opts)
        .finish_verified(plan.clone())
        .unwrap();
    let bytes = cursor.into_inner();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("h5_archival.h5");
    std::fs::write(&path, &bytes).unwrap();

    // Hdf5SwmrWriter and OnionWriter reject archival profile.
    assert!(Hdf5SwmrWriter::create_from_plan(&dir.path().join("swmr.h5"), plan, opts).is_err());
    let mut onion = OnionWriter::create(&path, OnionWriterOptions::default()).unwrap();
    assert!(onion
        .with_appender_options(
            AppenderOptions {
                archival_profile: Some(profile),
                ..AppenderOptions::default()
            },
            |_app| Ok(()),
        )
        .is_err());

    // Appender opened with archival profile forbids v2->v3 promotion, SWMR, and Zstd.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let mut app = Hdf5Appender::open_file_with_options(
        file,
        AppenderOptions {
            archival_profile: Some(profile),
            ..AppenderOptions::default()
        },
    )
    .unwrap();
    assert!(app.promote_superblock_v2_to_v3().is_err());
    assert!(app.enter_swmr_write().is_err());
    assert!(app
        .add_dataset(
            &StreamingDatasetDef::typed::<f32>("bad", vec![8])
                .chunked(vec![4])
                .filter(FilterDescription {
                    id: FILTER_ZSTD,
                    name: None,
                    client_data: vec![3],
                }),
            Some(&vec![0u8; 32]),
            &BTreeMap::new(),
        )
        .is_err());
    let _ = app.finish_verified().unwrap();
}

#[test]
fn streaming_dataset_def_enforces_chunk_within_fixed_max_dim() {
    assert!(StreamingDatasetDef::typed::<f32>("bad", vec![10])
        .chunked(vec![40])
        .validate()
        .is_err());
    assert!(StreamingDatasetDef::typed::<f32>("bad_explicit", vec![10])
        .max_shape(vec![20])
        .chunked(vec![40])
        .validate()
        .is_err());
    assert!(StreamingDatasetDef::typed::<f32>("ok_unlim", vec![10])
        .max_shape(vec![UNLIMITED])
        .chunked(vec![40])
        .validate()
        .is_ok());
}
