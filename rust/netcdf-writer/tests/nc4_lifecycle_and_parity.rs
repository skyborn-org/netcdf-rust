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
