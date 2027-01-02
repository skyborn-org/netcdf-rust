#![cfg(feature = "netcdf4")]

use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AttributeBuilder as H5AttributeBuilder, ByteOrder as H5ByteOrder,
    DatasetBuilder as H5DatasetBuilder, Datatype, DenseStorageConfig, Hdf5Builder, Hdf5Writer,
    WriteOptions,
};
use netcdf_core::{
    NcAttrValue, NcAttribute, NcEnumMember, NcEnumValue, NcIntegerValue, NcType, NcValue,
};
use netcdf_reader::NcFile;
use netcdf_writer::{
    compute_packing_params, pack_f64_to_le_bytes, CfPackingConfig, ChunkIndexFormat, Nc4Appender,
    NcEndianness, NcFileBuilder, NcWriteFormat, NcWriteOptions,
};

fn nc4_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }
}

#[test]
fn nc4_lifecycle_renames_nil_reuse_and_diskless() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("life.nc");

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 4).unwrap();
    let v = b.add_variable::<f32>("temp", &[x]).unwrap();
    let g_v = b.add_variable_path::<i32>("/grp/count", &[x]).unwrap();
    b.add_attribute("a1", NcAttrValue::Chars("first".into()))
        .unwrap();
    b.add_attribute("a2", NcAttrValue::Chars("second".into()))
        .unwrap();
    b.add_variable_attribute(v, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    b.write_variable_native(v, &[270.0f32, 271.0, 272.0, 273.0])
        .unwrap();
    b.write_variable_native(g_v, &[1, 2, 3, 4]).unwrap();
    let (_fmt, bytes) = b.to_vec(nc4_opts()).unwrap();
    std::fs::write(&path, &bytes).unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    app.rename_attribute(None, "a1", "b1").unwrap();
    app.rename_variable("temp", "t2m").unwrap();
    app.rename_group("/grp", "/sub").unwrap();
    app.rename_dimension("x", "lon").unwrap();

    // Delete + re-add same-or-smaller attribute reuses MSG_NIL slot without growing EOF.
    let eof_before = std::fs::metadata(&path).unwrap().len();
    assert!(app.delete_attribute(None, "a2").unwrap());
    app.set_attribute(
        None,
        &NcAttribute {
            name: "a3".into(),
            value: NcAttrValue::Chars("tiny".into()),
        },
    )
    .unwrap();
    app.flush().unwrap();
    app.sync().unwrap();
    let eof_after = std::fs::metadata(&path).unwrap().len();
    assert_eq!(
        eof_after, eof_before,
        "delete+add within MSG_NIL slot must not grow EOF ({eof_before} -> {eof_after})"
    );
    drop(app.finish().unwrap());

    let reader = NcFile::open(&path).unwrap();
    assert!(reader.global_attribute("b1").is_ok());
    assert!(reader.global_attribute("a2").is_err());
    assert_eq!(
        reader
            .global_attribute("a3")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("tiny")
    );
    let t2m = reader.read_variable::<f32>("t2m").unwrap();
    assert_eq!(t2m.as_slice().unwrap(), &[270.0, 271.0, 272.0, 273.0]);
    let sub_count = reader.read_variable::<i32>("/sub/count").unwrap();
    assert_eq!(sub_count.as_slice().unwrap(), &[1, 2, 3, 4]);
    let dims = reader.variable("t2m").unwrap().dimensions();
    assert_eq!(dims[0].name, "lon");

    // Diskless + persist mode.
    let persist_path = dir.path().join("mem_nc4.nc");
    let mut mem = Nc4Appender::open_bytes(bytes).unwrap();
    mem.set_attribute(
        None,
        &NcAttribute {
            name: "origin".into(),
            value: NcAttrValue::Chars("memory".into()),
        },
    )
    .unwrap();
    let snap = mem.snapshot_bytes().unwrap();
    assert!(!persist_path.exists());
    mem.finish_diskless(Some(&persist_path)).unwrap();
    assert_eq!(std::fs::read(&persist_path).unwrap(), snap);
    let r_mem = NcFile::open(&persist_path).unwrap();
    assert_eq!(
        r_mem
            .global_attribute("origin")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("memory")
    );
}

#[test]
fn cf_packing_parallel_roundtrip_and_overflow_checks() {
    let n = 20_000usize;
    let mut vals: Vec<f64> = (0..n)
        .map(|i| 250.0 + (i as f64 / n as f64) * 50.0)
        .collect();
    vals[17] = f64::NAN;

    for target in [
        NcType::Byte,
        NcType::UByte,
        NcType::Short,
        NcType::UShort,
        NcType::Int,
    ] {
        let cfg = compute_packing_params(&vals, target.clone(), None).unwrap();
        let packed = pack_f64_to_le_bytes(&vals, &cfg).unwrap();
        let attrs = cfg.cf_attributes().unwrap();
        assert_eq!(attrs.len(), 3);
        let elem = target.size().unwrap();
        assert_eq!(packed.len(), n * elem);
    }

    let strict = CfPackingConfig::new(NcType::Byte, 1.0, 0.0);
    assert!(pack_f64_to_le_bytes(&[0.0, 200.0], &strict).is_err());

    let mut sat = CfPackingConfig::new(NcType::Byte, 1.0, 0.0);
    sat.allow_saturate = true;
    let sat_bytes = pack_f64_to_le_bytes(&[0.0, 200.0, f64::NAN], &sat).unwrap();
    assert_eq!(sat_bytes, vec![0, 127, (-127i8) as u8]);
}

#[test]
fn nc4_endianness_committed_types_and_user_defined_attrs() {
    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 4).unwrap();
    let v_be = b.add_variable::<f32>("be_temp", &[x]).unwrap();
    let v_le = b.add_variable::<f32>("le_temp", &[x]).unwrap();
    b.set_variable_endianness(v_be, NcEndianness::Big).unwrap();
    b.set_variable_endianness(v_le, NcEndianness::Little)
        .unwrap();
    b.write_variable_native(v_be, &[1.5f32, -2.25, 3.75, 4.0])
        .unwrap();
    b.write_variable_native(v_le, &[10.0f32, 20.0, 30.0, 40.0])
        .unwrap();

    let opaque_ty = NcType::Opaque {
        tag: "blob4".into(),
        size: 4,
    };
    let enum_ty = NcType::Enum {
        base: Box::new(NcType::Byte),
        members: vec![
            NcEnumMember {
                name: "solid".into(),
                value: NcIntegerValue::I8(0),
            },
            NcEnumMember {
                name: "liquid".into(),
                value: NcIntegerValue::I8(1),
            },
        ],
    };
    b.commit_datatype_path("/types/blob4", opaque_ty.clone())
        .unwrap();
    b.commit_datatype_path("/types/phase", enum_ty.clone())
        .unwrap();
    b.add_attribute(
        "raw_blob",
        NcAttrValue::UserDefined {
            dtype: opaque_ty.clone(),
            values: vec![NcValue::Opaque(vec![0xde, 0xad, 0xbe, 0xef])],
        },
    )
    .unwrap();
    b.add_attribute(
        "state_enum",
        NcAttrValue::UserDefined {
            dtype: enum_ty.clone(),
            values: vec![NcValue::Enum(NcEnumValue {
                value: NcIntegerValue::I8(1),
                member: Some("liquid".into()),
            })],
        },
    )
    .unwrap();

    let (_fmt, bytes) = b.to_vec(nc4_opts()).unwrap();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let be_ds = h5.dataset("be_temp").unwrap();
    assert_eq!(
        be_ds.chunk_manifest().unwrap().byte_order,
        Some(hdf5_reader::ByteOrder::BigEndian)
    );

    let reader = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        reader
            .read_variable::<f32>("be_temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.5, -2.25, 3.75, 4.0]
    );
    assert_eq!(
        reader
            .read_variable::<f32>("le_temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10.0, 20.0, 30.0, 40.0]
    );
    let types = reader.group_types("/types").unwrap();
    let names: Vec<&str> = types.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"blob4"), "missing blob4 in {names:?}");
    assert!(names.contains(&"phase"), "missing phase in {names:?}");
    assert!(matches!(
        reader.global_attribute("raw_blob").unwrap().value,
        NcAttrValue::UserDefined { .. }
    ));
    assert_eq!(
        reader.global_attribute("state_enum").unwrap().value,
        NcAttrValue::Bytes(vec![1])
    );
}

#[test]
fn nc4_string_fill_nested_vlen_and_compact_vlen() {
    let mut b = NcFileBuilder::new();
    let n = b.add_dimension("n", 3).unwrap();

    let s = b.add_string_variable("labels", &[n]).unwrap();
    b.set_variable_fill_value_string(s, "MISSING").unwrap();
    b.write_string_variable(s, &["alpha", "beta", "gamma"])
        .unwrap();

    let vlen_str_ty = NcType::VLen {
        base: Box::new(NcType::String),
    };
    let vs = b
        .add_user_defined_variable("tags", &[n], vlen_str_ty)
        .unwrap();
    b.write_vlen_string_sequences(vs, &[vec!["a", "bb"], vec![], vec!["ccc"]])
        .unwrap();

    let vlen_nested_ty = NcType::VLen {
        base: Box::new(NcType::VLen {
            base: Box::new(NcType::Int),
        }),
    };
    let vn = b
        .add_user_defined_variable("nested_ints", &[n], vlen_nested_ty)
        .unwrap();
    b.write_vlen_nested_sequences(
        vn,
        vec![
            vec![
                1i32.to_le_bytes().to_vec(),
                [2i32, 3].into_iter().flat_map(i32::to_le_bytes).collect(),
            ],
            vec![],
            vec![[9i32, 10, 11]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect()],
        ],
    )
    .unwrap();

    let (_fmt, bytes) = b.to_vec(nc4_opts()).unwrap();
    let reader = NcFile::from_bytes(&bytes).unwrap();
    let labels = reader.variable("labels").unwrap();
    assert_eq!(
        labels
            .attribute("_FillValue")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("MISSING")
    );
    assert!(reader.variable("tags").is_ok());
    assert!(reader.variable("nested_ints").is_ok());

    // Compact VLen string + compact fill-only dataset directly via hdf5-writer.
    let mut h5b = Hdf5Builder::new();
    let h5_f32 = Datatype::FloatingPoint {
        size: 4,
        byte_order: H5ByteOrder::LittleEndian,
    };
    let compact_s = H5DatasetBuilder::vlen_string_data("compact_str", vec![2], &["hi", "bye"])
        .unwrap()
        .compact();
    let compact_fill = H5DatasetBuilder::new("compact_fill", h5_f32, vec![4])
        .fill_value(vec![0, 0, 0x80, 0xbf]) // -1.0f32
        .compact();
    h5b = h5b.dataset(compact_s).dataset(compact_fill);
    let h5_bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(h5b.into_plan().unwrap())
        .unwrap()
        .into_inner();
    let h5 = Hdf5File::from_bytes(&h5_bytes).unwrap();
    let cs = h5.dataset("compact_str").unwrap();
    assert_eq!(cs.read_strings().unwrap(), vec!["hi", "bye"]);
    let cf = h5.dataset("compact_fill").unwrap();
    assert_eq!(
        cf.read_array::<f32>().unwrap().as_slice().unwrap(),
        &[-1.0; 4]
    );
}

#[test]
fn nc4_dense_groups_dense_attrs_and_v4_v5_chunk_indexes() {
    let dense_cfg = DenseStorageConfig {
        max_compact_links: 2,
        min_dense_links: 1,
        max_compact_attrs: 2,
        min_dense_attrs: 1,
        ..DenseStorageConfig::default()
    };

    for idx_fmt in [
        ChunkIndexFormat::V4SingleChunk,
        ChunkIndexFormat::V4Implicit,
        ChunkIndexFormat::V4FixedArray,
        ChunkIndexFormat::V4ExtensibleArray,
        ChunkIndexFormat::V4BTreeV2,
        ChunkIndexFormat::V5FixedArray,
        ChunkIndexFormat::V5ExtensibleArray,
        ChunkIndexFormat::V5BTreeV2,
    ] {
        let opts = WriteOptions::default()
            .with_dense_storage(Some(dense_cfg))
            .with_chunk_index_format(idx_fmt);
        let mut h5b = Hdf5Builder::new();
        let h5_f32 = Datatype::FloatingPoint {
            size: 4,
            byte_order: H5ByteOrder::LittleEndian,
        };
        // Trigger dense attrs (>2) and dense links (>2).
        for i in 0..4usize {
            h5b = h5b.attribute(H5AttributeBuilder::scalar(format!("ga_{i}"), i as i32).unwrap());
        }
        let shape = if matches!(idx_fmt, ChunkIndexFormat::V4SingleChunk) {
            vec![4u64, 4]
        } else {
            vec![8u64, 8]
        };
        let total = (shape[0] * shape[1]) as usize;
        let payload: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let mut ds = H5DatasetBuilder::new("field", h5_f32.clone(), shape.clone())
            .data(&payload)
            .unwrap()
            .chunked(vec![4, 4])
            .chunk_index_format(idx_fmt);
        for a in 0..4usize {
            ds = ds.attribute(H5AttributeBuilder::scalar(format!("da_{a}"), a as i32).unwrap());
        }
        h5b = h5b.dataset(ds);
        // Extra datasets to exceed max_compact_links = 2.
        for k in 0..3usize {
            h5b = h5b.dataset(
                H5DatasetBuilder::new(format!("extra_{k}"), h5_f32.clone(), vec![2])
                    .data(&[k as f32, 0.0])
                    .unwrap(),
            );
        }
        let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), opts)
            .finish(h5b.into_plan().unwrap())
            .unwrap()
            .into_inner();
        let h5 = Hdf5File::from_bytes(&bytes).unwrap();
        assert_eq!(
            h5.root_group().unwrap().attributes().unwrap().len(),
            4,
            "{idx_fmt:?}: root dense attrs mismatch"
        );
        let field = h5.dataset("field").unwrap();
        assert_eq!(
            field.attributes().len(),
            4,
            "{idx_fmt:?}: dataset dense attrs mismatch"
        );
        assert_eq!(
            field.read_array::<f32>().unwrap().as_slice().unwrap(),
            payload.as_slice(),
            "{idx_fmt:?}: chunked read mismatch"
        );
    }
}

fn parse_ohdr_v2_link_creation_orders(bytes: &[u8], addr: u64) -> (bool, Vec<(u8, u16)>) {
    let off = addr as usize;
    assert_eq!(&bytes[off..off + 4], b"OHDR");
    assert_eq!(bytes[off + 4], 2);
    let flags = bytes[off + 5];
    let track_order = (flags & 0x04) != 0;
    let size_width = 1usize << (flags & 0x03);
    let mut pos = off + 6;
    if (flags & 0x20) != 0 {
        pos += 16;
    }
    if (flags & 0x10) != 0 {
        pos += 4;
    }
    let mut chunk0_len = 0usize;
    for i in 0..size_width {
        chunk0_len |= usize::from(bytes[pos + i]) << (i * 8);
    }
    pos += size_width;
    let end = pos + chunk0_len;
    let mut out = Vec::new();
    while pos + 4 <= end {
        let type_id = bytes[pos];
        let msg_size = u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]) as usize;
        let msg_flags = bytes[pos + 3];
        pos += 4;
        let co = if track_order {
            let v = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            pos += 2;
            v
        } else {
            0
        };
        if type_id == 0x06 {
            out.push((msg_flags, co));
        }
        pos += msg_size;
    }
    (track_order, out)
}

#[test]
fn nc4_tracked_order_nil_reuse_replace_and_dense_group_guard() {
    use hdf5_writer::Hdf5Appender;
    use std::collections::BTreeSet;

    // 1. Tracked-order group: NIL reuse assigns next creation order, and
    //    replace_group_link_message preserves original message flags & order.
    let mut h5b = Hdf5Builder::new();
    h5b = h5b
        .dataset(H5DatasetBuilder::typed_data("move_me", vec![2], &[1_i32, 2]).unwrap())
        .dataset(H5DatasetBuilder::typed_data("dst/keep", vec![2], &[3_i32, 4]).unwrap())
        .dataset(
            H5DatasetBuilder::typed_data("dst/placeholder_long", vec![2], &[5_i32, 6]).unwrap(),
        );
    let opts = WriteOptions::default().with_creation_order(true);
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), opts)
        .finish(h5b.into_plan().unwrap())
        .unwrap()
        .into_inner();

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    app.rename_link("/dst/placeholder_long", "/parked").unwrap();
    app.rename_link("/move_me", "/dst/in_nil").unwrap();
    let after_nil = app.finish().unwrap().into_inner();

    let h5 = Hdf5File::from_bytes(&after_nil).unwrap();
    let dst_addr = h5.group("dst").unwrap().address();
    let (track_order, links) = parse_ohdr_v2_link_creation_orders(&after_nil, dst_addr);
    assert!(track_order, "expected OHDR track_order flag");
    assert_eq!(links.len(), 2, "expected keep + in_nil links in /dst");
    let unique_co: BTreeSet<u16> = links.iter().map(|&(_, co)| co).collect();
    assert_eq!(
        unique_co.len(),
        links.len(),
        "duplicate link creation_order after MSG_NIL reuse: {links:?}"
    );
    let max_co = *unique_co.iter().max().unwrap();

    // Force replace_group_link_message by renaming to a longer link name.
    let mut app2 = Hdf5Appender::open(Cursor::new(after_nil)).unwrap();
    app2.rename_link("/dst/in_nil", "/dst/in_nil_renamed_much_longer_link_name")
        .unwrap();
    let after_replace = app2.finish().unwrap().into_inner();
    let h5_2 = Hdf5File::from_bytes(&after_replace).unwrap();
    let dst_addr_2 = h5_2.group("dst").unwrap().address();
    let (track_order_2, links_2) = parse_ohdr_v2_link_creation_orders(&after_replace, dst_addr_2);
    assert!(track_order_2);
    assert_eq!(links_2.len(), 2);
    let unique_co_2: BTreeSet<u16> = links_2.iter().map(|&(_, co)| co).collect();
    assert_eq!(
        unique_co_2, unique_co,
        "replace_group_link_message altered creation orders: {links:?} -> {links_2:?}"
    );
    assert!(links_2.iter().any(|&(_, co)| co == max_co));
    assert_eq!(
        h5_2.dataset("dst/in_nil_renamed_much_longer_link_name")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1, 2]
    );

    // 2. Dense-linked group insertion must be rejected instead of writing ignored compact link.
    let dense_cfg = DenseStorageConfig {
        max_compact_links: 2,
        min_dense_links: 1,
        ..DenseStorageConfig::default()
    };
    let mut db = Hdf5Builder::new();
    for k in 0..3usize {
        db = db.dataset(
            H5DatasetBuilder::typed_data(format!("d{k}"), vec![2], &[k as i32, 0]).unwrap(),
        );
    }
    db = db.dataset(H5DatasetBuilder::typed_data("src/s0", vec![2], &[7_i32, 8]).unwrap());
    let dense_bytes = Hdf5Writer::new(
        Cursor::new(Vec::new()),
        WriteOptions::default().with_dense_storage(Some(dense_cfg)),
    )
    .finish(db.into_plan().unwrap())
    .unwrap()
    .into_inner();
    let err = Hdf5Appender::open(Cursor::new(dense_bytes.clone()))
        .err()
        .expect("expected UnsupportedFeature for dense-linked group");
    assert!(
        matches!(err, hdf5_writer::Error::UnsupportedFeature(_)),
        "expected UnsupportedFeature for dense-linked group, got {err:?}"
    );
    let h5_dense = Hdf5File::from_bytes(&dense_bytes).unwrap();
    assert!(h5_dense.dataset("src/s0").is_ok());
}

#[test]
fn big_endian_quantize_roundtrip_matches_little_endian() {
    use netcdf_writer::{QuantizeConfig, QuantizeMode, StreamingNcSchema, StreamingNetcdfWriter};

    let f32_vals = vec![
        1.234_567_9_f32,
        -98.765_43,
        0.001_234_56,
        f32::NAN,
        42.5,
        std::f32::consts::PI,
    ];
    let f64_vals = vec![
        1.234_567_890_123_f64,
        -98.765_432_109_8,
        0.001_234_567_89,
        f64::NAN,
        42.5,
        std::f64::consts::PI,
    ];
    let q = QuantizeConfig::new(QuantizeMode::BitGroom, 3);

    let build = |endian: NcEndianness| {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", f32_vals.len() as u64).unwrap();
        let vf = b.add_variable::<f32>("vf", &[x]).unwrap();
        let vd = b.add_variable::<f64>("vd", &[x]).unwrap();
        b.set_variable_endianness(vf, endian).unwrap();
        b.set_variable_endianness(vd, endian).unwrap();
        b.set_variable_quantize(vf, q.clone()).unwrap();
        b.set_variable_quantize(vd, q.clone()).unwrap();
        b.write_variable_native(vf, &f32_vals).unwrap();
        b.write_variable_native(vd, &f64_vals).unwrap();
        b.to_vec(nc4_opts()).unwrap().1
    };
    let le_bytes = build(NcEndianness::Little);
    let be_bytes = build(NcEndianness::Big);
    let le_nc = NcFile::from_bytes(&le_bytes).unwrap();
    let be_nc = NcFile::from_bytes(&be_bytes).unwrap();
    let le_f = le_nc
        .read_variable::<f32>("vf")
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();
    let be_f = be_nc
        .read_variable::<f32>("vf")
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();
    let le_d = le_nc
        .read_variable::<f64>("vd")
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();
    let be_d = be_nc
        .read_variable::<f64>("vd")
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();
    for (a, b) in le_f.iter().zip(&be_f) {
        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    }
    for (a, b) in le_d.iter().zip(&be_d) {
        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    }
    let be_h5 = Hdf5File::from_bytes(&be_bytes).unwrap();
    assert!(matches!(
        be_h5.dataset("/vf").unwrap().dtype(),
        Datatype::FloatingPoint {
            byte_order: H5ByteOrder::BigEndian,
            ..
        }
    ));

    // Streaming writer path with big-endian + quantization.
    let mut schema = StreamingNcSchema::new();
    let sx = schema.add_dimension("x", f32_vals.len() as u64).unwrap();
    let svf = schema.add_variable::<f32>("vf", &[sx]).unwrap();
    schema
        .set_variable_endianness(svf, NcEndianness::Big)
        .unwrap();
    schema.set_variable_quantize(svf, q).unwrap();
    let mut sw =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, nc4_opts()).unwrap();
    sw.write_variable(svf, &f32_vals).unwrap();
    let sbytes = sw.finish().unwrap().into_inner();
    let s_nc = NcFile::from_bytes(&sbytes).unwrap();
    let s_f = s_nc
        .read_variable::<f32>("vf")
        .unwrap()
        .as_slice()
        .unwrap()
        .to_vec();
    for (a, b) in le_f.iter().zip(&s_f) {
        assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    }
}

#[test]
fn vlen_preserves_big_endian_base_byte_order() {
    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 2).unwrap();
    let vlen_ty = NcType::VLen {
        base: Box::new(NcType::Int),
    };
    let v = b.add_user_defined_variable("vl", &[x], vlen_ty).unwrap();
    b.set_variable_endianness(v, NcEndianness::Big).unwrap();
    b.write_vlen_variable(v, &[vec![1_i32, 2], vec![3]])
        .unwrap();
    let bytes = b.to_vec(nc4_opts()).unwrap().1;
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    match h5.dataset("/vl").unwrap().dtype() {
        Datatype::VarLen { base, .. } => {
            assert!(matches!(
                base.as_ref(),
                Datatype::FixedPoint {
                    byte_order: H5ByteOrder::BigEndian,
                    ..
                }
            ));
        }
        other => panic!("expected VarLen datatype, got {other:?}"),
    }
}

#[test]
fn rename_coordinate_variable_preserves_dimension_scale_and_reopens() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("coord_rename.nc");
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let tv = b.add_variable::<f64>("time", &[t]).unwrap();
    let dv = b.add_variable::<f32>("temp", &[t]).unwrap();
    b.write_variable_native(tv, &[0.0_f64, 1.0, 2.0]).unwrap();
    b.write_variable_native(dv, &[10.0_f32, 20.0, 30.0])
        .unwrap();
    std::fs::write(&path, b.to_vec(nc4_opts()).unwrap().1).unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    app.rename_variable("time", "time_orig").unwrap();
    app.finish().unwrap();

    let h5 = Hdf5File::open(&path).unwrap();
    let scale_attrs = h5.dataset("/time").unwrap().attributes();
    let scale_name = scale_attrs
        .iter()
        .find(|a| a.name == "NAME")
        .expect("missing hidden scale NAME attribute");
    let text = String::from_utf8_lossy(&scale_name.raw_data);
    assert!(
        text.starts_with("This is a netCDF dimension but not a netCDF variable."),
        "unexpected NAME sentinel on /time: {text:?}"
    );
    let renamed_attrs = h5.dataset("/time_orig").unwrap().attributes();
    assert!(
        !renamed_attrs.iter().any(|a| a.name == "CLASS"),
        "demoted /time_orig must not retain CLASS=DIMENSION_SCALE"
    );
    drop(h5);

    let nc = NcFile::open(&path).unwrap();
    let dims = nc.dimensions().unwrap();
    assert_eq!(dims.len(), 1);
    assert_eq!(dims[0].name, "time");
    assert_eq!(dims[0].size, 3);
    assert!(dims[0].is_unlimited);
    assert_eq!(
        nc.read_variable::<f64>("time_orig")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[0.0, 1.0, 2.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("temp").unwrap().as_slice().unwrap(),
        &[10.0, 20.0, 30.0]
    );
    assert_eq!(
        nc.variable("time_orig").unwrap().dimensions()[0].name,
        "time"
    );
    assert_eq!(nc.variable("temp").unwrap().dimensions()[0].name, "time");
    assert!(nc.variable("time").is_err());
    drop(nc);

    // Subsequent dimension rename + append along renamed dimension must succeed.
    let mut app2 = Nc4Appender::open_path(&path).unwrap();
    app2.rename_dimension("time", "t").unwrap();
    app2.append_variable("t", "time_orig", 1, &[3.0_f64])
        .unwrap();
    app2.finish().unwrap();

    let nc2 = NcFile::open(&path).unwrap();
    assert_eq!(nc2.dimension("t").unwrap().size, 4);
    assert_eq!(
        nc2.read_variable::<f64>("time_orig")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[0.0, 1.0, 2.0, 3.0]
    );
    assert_eq!(nc2.variable("temp").unwrap().dimensions()[0].name, "t");
}

#[test]
fn add_and_rename_dimension_relocate_colliding_non_coord_variables() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dim_collide.nc");
    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 3).unwrap();
    let lat = b.add_variable::<f32>("lat", &[x]).unwrap();
    let y_var = b.add_variable::<i32>("y_var", &[x]).unwrap();
    b.write_variable_native(lat, &[10.0_f32, 20.0, 30.0])
        .unwrap();
    b.write_variable_native(y_var, &[1_i32, 2, 3]).unwrap();
    std::fs::write(&path, b.to_vec(nc4_opts()).unwrap().1).unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    app.rename_dimension("x", "lat").unwrap();
    app.add_dimension("y_var", 5, false).unwrap();
    app.finish().unwrap();

    let h5 = Hdf5File::open(&path).unwrap();
    assert!(h5.dataset("/_nc4_non_coord_lat").is_ok());
    assert!(h5.dataset("/_nc4_non_coord_y_var").is_ok());
    assert!(h5.dataset("/lat").is_ok());
    assert!(h5.dataset("/y_var").is_ok());

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(nc.dimension("lat").unwrap().size, 3);
    assert_eq!(nc.dimension("y_var").unwrap().size, 5);
    assert_eq!(
        nc.read_variable::<f32>("lat").unwrap().as_slice().unwrap(),
        &[10.0, 20.0, 30.0]
    );
    assert_eq!(
        nc.read_variable::<i32>("y_var")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1, 2, 3]
    );
    assert_eq!(nc.variable("lat").unwrap().dimensions()[0].name, "lat");
    assert_eq!(nc.variable("y_var").unwrap().dimensions()[0].name, "lat");
}

#[test]
fn append_along_dim_prevalidates_all_entry_lengths() {
    use netcdf_writer::AppendVarSlice;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_validate.nc");
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let v1 = b.add_variable::<i32>("v1", &[t]).unwrap();
    let v2 = b.add_variable::<i32>("v2", &[t]).unwrap();
    b.write_variable_native(v1, &[1_i32, 2]).unwrap();
    b.write_variable_native(v2, &[10_i32, 20]).unwrap();
    std::fs::write(&path, b.to_vec(nc4_opts()).unwrap().1).unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    let good_bytes = 3_i32.to_le_bytes();
    let bad_bytes = [0u8; 3]; // wrong length for i32
    let err = app.append_along_dim(
        "time",
        1,
        &[
            AppendVarSlice::from_le_bytes("v1", NcType::Int, &good_bytes),
            AppendVarSlice::from_le_bytes("v2", NcType::Int, &bad_bytes),
        ],
    );
    assert!(matches!(
        err,
        Err(netcdf_writer::Error::DataLengthMismatch { .. })
    ));
    app.finish().unwrap();

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(
        nc.read_variable::<i32>("v1").unwrap().as_slice().unwrap(),
        &[1, 2],
        "entry 1 must not be mutated when entry 2 fails validation"
    );
}

#[test]
fn resize_dataset_shape_syncs_coordinate_and_shared_dimensions() {
    use netcdf_writer::AppendVarSlice;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("resize_shared_dims.nc");
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let s = b.add_unlimited_dimension("step").unwrap();
    let coord = b.add_variable::<f64>("time", &[t]).unwrap();
    let var = b.add_variable::<f32>("temp", &[t]).unwrap();
    let sh1 = b.add_variable::<i32>("s1", &[s]).unwrap();
    let sh2 = b.add_variable::<i32>("s2", &[s]).unwrap();
    b.write_variable_native(coord, &[0.0_f64, 1.0, 2.0, 3.0])
        .unwrap();
    b.write_variable_native(var, &[10.0_f32, 11.0, 12.0, 13.0])
        .unwrap();
    b.write_variable_native(sh1, &[1_i32, 2, 3, 4]).unwrap();
    b.write_variable_native(sh2, &[5_i32, 6, 7, 8]).unwrap();
    std::fs::write(&path, b.to_vec(nc4_opts()).unwrap().1).unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    app.resize_dataset_shape("time", &[2]).unwrap();
    app.resize_dataset_shape("temp", &[2]).unwrap();
    assert_eq!(app.dimension_size("time").unwrap(), 2);

    app.resize_dataset_shape("s1", &[2]).unwrap();
    assert_eq!(app.dimension_size("step").unwrap(), 4);
    app.resize_dataset_shape("s2", &[2]).unwrap();
    assert_eq!(app.dimension_size("step").unwrap(), 2);

    let extra_t = 9.0_f64.to_le_bytes();
    let extra_v = 99.0_f32.to_le_bytes();
    app.append_along_dim(
        "time",
        1,
        &[
            AppendVarSlice::from_le_bytes("time", NcType::Double, &extra_t),
            AppendVarSlice::from_le_bytes("temp", NcType::Float, &extra_v),
        ],
    )
    .unwrap();
    app.finish().unwrap();

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(nc.dimension("time").unwrap().size, 3);
    assert_eq!(nc.dimension("step").unwrap().size, 2);
    assert_eq!(
        nc.read_variable::<f64>("time").unwrap().as_slice().unwrap(),
        &[0.0, 1.0, 9.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("temp").unwrap().as_slice().unwrap(),
        &[10.0, 11.0, 99.0]
    );
    assert_eq!(
        nc.read_variable::<i32>("s1").unwrap().as_slice().unwrap(),
        &[1, 2]
    );
    assert_eq!(
        nc.read_variable::<i32>("s2").unwrap().as_slice().unwrap(),
        &[5, 6]
    );
}

#[test]
fn nc4_appender_preserves_userblock_in_snapshot_and_persist() {
    let dir = tempfile::tempdir().unwrap();
    let out_path = dir.path().join("persisted_userblock.nc");

    let mut b = NcFileBuilder::new();
    b.set_userblock_size(512).unwrap();
    let x = b.add_dimension("x", 3).unwrap();
    let v = b.add_variable::<i32>("v", &[x]).unwrap();
    b.write_variable_native(v, &[7_i32, 8, 9]).unwrap();
    let mut raw = b.to_vec(nc4_opts()).unwrap().1;
    let banner = b"USERBLOCK_PROLOGUE_512";
    raw[..banner.len()].copy_from_slice(banner);

    let mut app = Nc4Appender::open_bytes(raw).unwrap();
    app.create_group("meta").unwrap();
    let snap = app.snapshot_bytes().unwrap();
    assert_eq!(&snap[..banner.len()], banner);
    assert_eq!(&snap[512..520], b"\x89HDF\r\n\x1a\n");

    app.persist_to(&out_path).unwrap();
    let persisted = std::fs::read(&out_path).unwrap();
    assert_eq!(&persisted[..banner.len()], banner);
    assert_eq!(&persisted[512..520], b"\x89HDF\r\n\x1a\n");

    let nc = NcFile::open(&out_path).unwrap();
    assert!(nc.group("meta").is_ok());
    assert_eq!(
        nc.read_variable::<i32>("v").unwrap().as_slice().unwrap(),
        &[7, 8, 9]
    );
}

#[test]
fn nc4_appender_reconciles_hidden_unlimited_scale_extent_and_appends() {
    use hdf5_writer::{FillTime, UNLIMITED};
    use netcdf_writer::{AppendVarSlice, NC_FILL_FLOAT};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hidden_unlimited_extent.nc");

    let f32_be = Datatype::FloatingPoint {
        size: 4,
        byte_order: H5ByteOrder::BigEndian,
    };
    let hidden_name = "This is a netCDF dimension but not a netCDF variable.         0";

    // Mirror libnetcdf4 layout: hidden unlimited scales keep dataspace shape=[0]
    // with unallocated chunked(1) storage while referencing variables hold the
    // real extent; also include a zero-shaped hidden fixed scale and a lagging
    // unlimited coordinate scale to exercise every reconciliation branch.
    let t_scale = H5DatasetBuilder::new("t", f32_be.clone(), vec![0])
        .max_shape(vec![UNLIMITED])
        .chunked(vec![1])
        .fill_time(FillTime::IfSet)
        .raw_data(Vec::new())
        .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(H5AttributeBuilder::fixed_string("NAME", hidden_name))
        .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 0_i32).unwrap())
        .attribute(H5AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![("x".into(), 0), ("grid".into(), 0), ("lag".into(), 0)],
        ));
    let k_scale = H5DatasetBuilder::new("k", f32_be.clone(), vec![3])
        .fill_time(FillTime::Never)
        .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(H5AttributeBuilder::fixed_string(
            "NAME",
            "This is a netCDF dimension but not a netCDF variable.         3",
        ))
        .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 1_i32).unwrap())
        .attribute(H5AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![("grid".into(), 1)],
        ));
    let k0_scale = H5DatasetBuilder::new("k0", f32_be.clone(), vec![0])
        .fill_time(FillTime::Never)
        .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(H5AttributeBuilder::fixed_string("NAME", hidden_name))
        .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 4_i32).unwrap())
        .attribute(H5AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![("vk0".into(), 0)],
        ));
    let c_coord = H5DatasetBuilder::typed_data("c", vec![2], &[0.0_f64, 1.0])
        .unwrap()
        .max_shape(vec![UNLIMITED])
        .chunked(vec![4])
        .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(H5AttributeBuilder::fixed_string("NAME", "c"))
        .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 2_i32).unwrap())
        .attribute(H5AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![("vc".into(), 0)],
        ));
    let u_scale = H5DatasetBuilder::new("grp/u", f32_be, vec![0])
        .max_shape(vec![UNLIMITED])
        .chunked(vec![1])
        .fill_time(FillTime::IfSet)
        .raw_data(Vec::new())
        .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(H5AttributeBuilder::fixed_string("NAME", hidden_name))
        .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 3_i32).unwrap())
        .attribute(H5AttributeBuilder::object_reference_list(
            "REFERENCE_LIST",
            vec![("grp/y".into(), 0)],
        ));

    let x_var = H5DatasetBuilder::typed_data("x", vec![2], &[1.0_f32, 2.0])
        .unwrap()
        .max_shape(vec![UNLIMITED])
        .chunked(vec![4])
        .fill_value(NC_FILL_FLOAT.to_le_bytes().to_vec())
        .attribute(H5AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            vec![vec!["t".into()]],
        ));
    let grid_var = H5DatasetBuilder::typed_data(
        "grid",
        vec![2, 3],
        &[10.0_f32, 11.0, 12.0, 20.0, 21.0, 22.0],
    )
    .unwrap()
    .max_shape(vec![UNLIMITED, 3])
    .chunked(vec![4, 3])
    .fill_value(NC_FILL_FLOAT.to_le_bytes().to_vec())
    .attribute(H5AttributeBuilder::vlen_object_references(
        "DIMENSION_LIST",
        vec![vec!["t".into()], vec!["k".into()]],
    ));
    let lag_var = H5DatasetBuilder::typed_data("lag", vec![1], &[100.0_f32])
        .unwrap()
        .max_shape(vec![UNLIMITED])
        .chunked(vec![4])
        .fill_value(NC_FILL_FLOAT.to_le_bytes().to_vec())
        .attribute(H5AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            vec![vec!["t".into()]],
        ));
    let vc_var = H5DatasetBuilder::typed_data("vc", vec![3], &[5.0_f32, 6.0, 7.0])
        .unwrap()
        .max_shape(vec![UNLIMITED])
        .chunked(vec![4])
        .attribute(H5AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            vec![vec!["c".into()]],
        ));
    let vk0_var = H5DatasetBuilder::typed_data("vk0", vec![3], &[1_i32, 2, 3])
        .unwrap()
        .attribute(H5AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            vec![vec!["k0".into()]],
        ));
    let grp_y = H5DatasetBuilder::typed_data("grp/y", vec![2], &[10.0_f32, 20.0])
        .unwrap()
        .max_shape(vec![UNLIMITED])
        .chunked(vec![4])
        .attribute(H5AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            vec![vec!["grp/u".into()]],
        ));

    let h5b = Hdf5Builder::new()
        .attribute(H5AttributeBuilder::fixed_string(
            "_NCProperties",
            "version=2,netcdf=4.9.0,hdf5=1.14.0",
        ))
        .dataset(t_scale)
        .dataset(k_scale)
        .dataset(k0_scale)
        .dataset(c_coord)
        .dataset(u_scale)
        .dataset(x_var)
        .dataset(grid_var)
        .dataset(lag_var)
        .dataset(vc_var)
        .dataset(vk0_var)
        .dataset(grp_y);
    let init_bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(h5b.into_plan().unwrap())
        .unwrap()
        .into_inner();
    std::fs::write(&path, &init_bytes).unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    assert_eq!(app.dimension_size("t").unwrap(), 2);
    assert_eq!(app.dimension_size("k").unwrap(), 3);
    assert_eq!(app.dimension_size("k0").unwrap(), 3);
    assert_eq!(app.dimension_size("c").unwrap(), 3);
    assert_eq!(app.dimension_size("grp/u").unwrap(), 2);
    assert_eq!(app.variable_dimensions("x").unwrap(), vec!["t"]);
    assert_eq!(app.variable_dimensions("grid").unwrap(), vec!["t", "k"]);
    assert_eq!(app.variable_dimensions("grp/y").unwrap(), vec!["grp/u"]);
    assert!(app.variable_dimensions("missing_var").is_err());

    let x_step1 = 3.0_f32.to_le_bytes();
    let grid_step1: Vec<u8> = [30.0_f32, 31.0, 32.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    app.append_along_dim(
        "t",
        1,
        &[
            AppendVarSlice::from_le_bytes("x", NcType::Float, &x_step1),
            AppendVarSlice::from_le_bytes("grid", NcType::Float, &grid_step1),
        ],
    )
    .unwrap();
    assert_eq!(app.dimension_size("t").unwrap(), 3);

    let x_step2 = 4.0_f32.to_le_bytes();
    let grid_step2: Vec<u8> = [40.0_f32, 41.0, 42.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    app.append_along_dim(
        "t",
        1,
        &[
            AppendVarSlice::from_le_bytes("x", NcType::Float, &x_step2),
            AppendVarSlice::from_le_bytes("grid", NcType::Float, &grid_step2),
        ],
    )
    .unwrap();
    assert_eq!(app.dimension_size("t").unwrap(), 4);

    app.append_variable("grp/u", "grp/y", 1, &[30.0_f32])
        .unwrap();
    assert_eq!(app.dimension_size("grp/u").unwrap(), 3);
    app.finish().unwrap();

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(nc.dimension("t").unwrap().size, 4);
    assert_eq!(
        nc.read_variable::<f32>("x").unwrap().as_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("grid").unwrap().as_slice().unwrap(),
        &[10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 30.0, 31.0, 32.0, 40.0, 41.0, 42.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("lag").unwrap().as_slice().unwrap(),
        &[100.0, NC_FILL_FLOAT, NC_FILL_FLOAT, NC_FILL_FLOAT]
    );
    assert_eq!(nc.group("grp").unwrap().dimension("u").unwrap().size, 3);
    assert_eq!(
        nc.read_variable::<f32>("/grp/y")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10.0, 20.0, 30.0]
    );
    drop(nc);

    let h5 = Hdf5File::open(&path).unwrap();
    assert_eq!(h5.dataset("/t").unwrap().shape(), &[4]);
    assert_eq!(h5.dataset("/grp/u").unwrap().shape(), &[3]);
}

#[test]
fn nc4_appender_preserves_scalar_without_dimlist_and_resolves_scoped_coords() {
    // Build an HDF5/NetCDF-4 file containing:
    // - scalar dataset `s` with no `DIMENSION_LIST`
    // - 2-D coordinate scale `c(x, x)` with repeated `_Netcdf4Coordinates = [0, 0]`
    // - two groups `/g1` and `/g2` sharing `_Netcdf4Dimid = 0`, plus `/g1/sub/sc` referencing `/g1/x`
    let mut h5b = Hdf5Builder::new();
    h5b = h5b.dataset(H5DatasetBuilder::typed_data("s", vec![], &[42.5_f64]).unwrap());
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("x", vec![3], &[0.0_f64, 1.0, 2.0])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string(
                "NAME",
                "This is a netCDF dimension: x",
            ))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 0_i32).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("c", vec![3, 3], &[0.0_f64; 9])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string("NAME", "c"))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 1_i32).unwrap())
            .attribute(H5AttributeBuilder::vector("_Netcdf4Coordinates", &[0_i32, 0]).unwrap()),
    );

    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g1/x", vec![2], &[1.0_f64, 2.0])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string(
                "NAME",
                "This is a netCDF dimension: g1/x",
            ))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 0_i32).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g1/c", vec![2, 2], &[0.0_f64; 4])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string("NAME", "c"))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 1_i32).unwrap())
            .attribute(H5AttributeBuilder::vector("_Netcdf4Coordinates", &[0_i32, 0]).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g1/sub/sc", vec![2, 2], &[0.0_f64; 4])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string("NAME", "sc"))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 2_i32).unwrap())
            .attribute(H5AttributeBuilder::vector("_Netcdf4Coordinates", &[0_i32, 0]).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g1/local/x", vec![5], &[0.0_f64; 5])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string(
                "NAME",
                "This is a netCDF dimension: g1/local/x",
            ))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 0_i32).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g1/local/c", vec![5, 5], &[0.0_f64; 25])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string("NAME", "lc"))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 1_i32).unwrap())
            .attribute(H5AttributeBuilder::vector("_Netcdf4Coordinates", &[0_i32, 0]).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g2/y", vec![4], &[1.0_f64, 2.0, 3.0, 4.0])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string(
                "NAME",
                "This is a netCDF dimension: g2/y",
            ))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 0_i32).unwrap()),
    );
    h5b = h5b.dataset(
        H5DatasetBuilder::typed_data("g2/d", vec![4, 4], &[0.0_f64; 16])
            .unwrap()
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string("NAME", "d"))
            .attribute(H5AttributeBuilder::scalar("_Netcdf4Dimid", 1_i32).unwrap())
            .attribute(H5AttributeBuilder::vector("_Netcdf4Coordinates", &[0_i32, 0]).unwrap()),
    );

    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(h5b.into_plan().unwrap())
        .unwrap()
        .into_inner();
    let app = Nc4Appender::open_bytes(bytes).unwrap();
    let vnames = app.variable_names();
    assert!(
        vnames.iter().any(|n| n == "s"),
        "missing scalar s in {vnames:?}"
    );
    assert_eq!(app.variable_shape("s").unwrap(), Vec::<u64>::new());
    assert_eq!(app.variable_dimensions("s").unwrap(), Vec::<String>::new());
    assert_eq!(app.variable_dimensions("c").unwrap(), vec!["x", "x"]);
    assert_eq!(
        app.variable_dimensions("g1/c").unwrap(),
        vec!["g1/x", "g1/x"]
    );
    assert_eq!(
        app.variable_dimensions("g1/sub/sc").unwrap(),
        vec!["g1/x", "g1/x"]
    );
    assert_eq!(
        app.variable_dimensions("g1/local/c").unwrap(),
        vec!["g1/local/x", "g1/local/x"]
    );
    assert_eq!(
        app.variable_dimensions("g2/d").unwrap(),
        vec!["g2/y", "g2/y"]
    );
}

#[test]
fn nc4_nested_vlen_strings_and_sequences_support_unlimited_dims_and_overwrite() {
    let mut b = NcFileBuilder::new();
    let n = b.add_unlimited_dimension("n").unwrap();

    let vlen_str_ty = NcType::VLen {
        base: Box::new(NcType::String),
    };
    let vs = b
        .add_user_defined_variable("tags", &[n], vlen_str_ty)
        .unwrap();
    b.write_vlen_string_sequences(vs, &[vec!["initial"], vec!["stale"]])
        .unwrap();
    b.write_vlen_string_sequences(vs, &[vec!["a", "bb"], vec![], vec!["ccc"]])
        .unwrap();

    let vlen_nested_ty = NcType::VLen {
        base: Box::new(NcType::VLen {
            base: Box::new(NcType::Int),
        }),
    };
    let vn = b
        .add_user_defined_variable("nested_ints", &[n], vlen_nested_ty)
        .unwrap();
    b.write_vlen_nested_sequences(vn, vec![vec![1i32.to_le_bytes().to_vec()]])
        .unwrap();
    b.write_vlen_nested_sequences(
        vn,
        vec![
            vec![
                1i32.to_le_bytes().to_vec(),
                [2i32, 3].into_iter().flat_map(i32::to_le_bytes).collect(),
            ],
            vec![],
            vec![[9i32, 10, 11]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect()],
        ],
    )
    .unwrap();

    let (_fmt, bytes) = b.to_vec(nc4_opts()).unwrap();
    let reader = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(reader.dimension("n").unwrap().size, 3);
    assert_eq!(reader.variable("tags").unwrap().shape(), &[3]);
    assert_eq!(reader.variable("nested_ints").unwrap().shape(), &[3]);
}
