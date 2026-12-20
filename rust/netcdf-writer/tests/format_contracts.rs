use std::io::Cursor;

use netcdf_reader::{NcFile, NcFormat};
use netcdf_writer::{
    NcAttrValue, NcFileBuilder, NcSliceInfo, NcSliceInfoElem, NcWriteFormat, NcWriteOptions,
    StreamingNcSchema, StreamingNetcdfWriter, NC_FILL_BYTE, NC_FILL_FLOAT,
};

#[cfg(feature = "netcdf4")]
use netcdf_writer::{
    AppendVarSlice, AppendVariableSpec, Error, Nc4Appender, NcCompoundField, NcEnumMember,
    NcIntegerValue, NcType, NC_FILL_DOUBLE,
};

#[cfg(feature = "netcdf4")]
fn superblock_eof(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[28..36].try_into().unwrap())
}

#[test]
fn classic_streaming_fill_mode_prefills_siblings_skipped_records_and_partial_slabs() {
    for format in [
        NcWriteFormat::Classic,
        NcWriteFormat::Offset64,
        NcWriteFormat::Cdf5,
    ] {
        // Cases 1 & 2: writing only a[3] prefills a[0..3] and b[0..4] with NC_FILL_* and extends EOF.
        let mut s = StreamingNcSchema::new();
        let t = s.add_unlimited_dimension("time").unwrap();
        let a = s.add_variable::<f32>("a", &[t]).unwrap();
        let _b = s.add_variable::<i8>("b", &[t]).unwrap();
        let mut w =
            StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s, NcWriteOptions { format })
                .unwrap();
        w.write_record(a, 3, &[9.0_f32]).unwrap();
        let bytes = w.finish().unwrap().into_inner();
        let nc = NcFile::from_bytes(&bytes).unwrap();
        assert_eq!(
            nc.read_variable::<f32>("a")
                .unwrap()
                .as_slice_memory_order()
                .unwrap(),
            &[NC_FILL_FLOAT, NC_FILL_FLOAT, NC_FILL_FLOAT, 9.0]
        );
        assert_eq!(
            nc.read_variable::<i8>("b")
                .unwrap()
                .as_slice_memory_order()
                .unwrap(),
            &[NC_FILL_BYTE, NC_FILL_BYTE, NC_FILL_BYTE, NC_FILL_BYTE]
        );

        // Case 3: partial slab into a record variable prefills untouched slots with NC_FILL_FLOAT.
        let mut sp = StreamingNcSchema::new();
        let tp = sp.add_unlimited_dimension("time").unwrap();
        let xp = sp.add_dimension("x", 4).unwrap();
        let vp = sp.add_variable::<f32>("v", &[tp, xp]).unwrap();
        let mut wp =
            StreamingNetcdfWriter::create(Cursor::new(Vec::new()), sp, NcWriteOptions { format })
                .unwrap();
        wp.write_slab(vp, &[0, 0], &[1, 1], &[7.0_f32]).unwrap();
        let pbytes = wp.finish().unwrap().into_inner();
        let pnc = NcFile::from_bytes(&pbytes).unwrap();
        assert_eq!(
            pnc.read_variable::<f32>("v")
                .unwrap()
                .as_slice_memory_order()
                .unwrap(),
            &[7.0, NC_FILL_FLOAT, NC_FILL_FLOAT, NC_FILL_FLOAT]
        );
    }
}

#[test]
fn streaming_auto_classic_upgrades_past_two_gib_offset_limit() {
    // Classic rejects a variable whose begin offset exceeds i32::MAX (2 GiB).
    let mut s = StreamingNcSchema::new();
    s.set_fill_off();
    let d_big = s.add_dimension("big", 600_000_000).unwrap(); // 2.4 GB f32
    let d_small = s.add_dimension("small", 16).unwrap();
    let _v1 = s.add_variable::<f32>("v1", &[d_big]).unwrap();
    let _v2 = s.add_variable::<f32>("v2", &[d_small]).unwrap();

    assert!(StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        s.clone(),
        NcWriteOptions::classic(),
    )
    .is_err());

    let w = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        s,
        NcWriteOptions::default(), // AutoClassic
    )
    .unwrap();
    assert_eq!(w.format(), NcFormat::Offset64);
    let bytes = w.finish().unwrap().into_inner();
    assert_eq!(&bytes[..4], b"CDF\x02");
}

#[test]
fn name_validation_rejects_trailing_space_and_control_chars_while_allowing_utf8() {
    let mut b = NcFileBuilder::new();
    assert!(b.add_dimension("lat ", 2).is_err());
    assert!(b.add_dimension("bad\nname", 2).is_err());
    assert!(b.add_dimension("tab\tname", 2).is_err());
    assert!(b.add_dimension("del\x7fname", 2).is_err());
    assert!(b.add_dimension("nul\0name", 2).is_err());
    let d = b.add_dimension("纬度", 2).unwrap();
    assert!(b.add_variable::<i32>("bad\nvar", &[d]).is_err());
    assert!(b.add_variable::<i32>("var ", &[d]).is_err());
    let v = b.add_variable::<i32>("温度", &[d]).unwrap();
    assert!(b
        .add_attribute("ctrl\tatt", NcAttrValue::Chars("ok".into()))
        .is_err());
    assert!(b
        .add_attribute("trail ", NcAttrValue::Chars("ok".into()))
        .is_err());
    b.add_attribute("label", NcAttrValue::Chars("a b".into()))
        .unwrap();
    b.write_variable(v, &[1, 2]).unwrap();
    let (_, bytes) = b.to_vec(NcWriteOptions::classic()).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.dimension("纬度").unwrap().size, 2);
}

#[test]
fn manual_fill_value_attribute_governs_classic_gap_filling() {
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let x = b.add_dimension("x", 2).unwrap();
    let v = b.add_variable::<f32>("v", &[t, x]).unwrap();
    b.add_variable_attribute(v, "_FillValue", NcAttrValue::Floats(vec![-999.0]))
        .unwrap();
    b.write_variable_slice(
        v,
        &NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Index(2),
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
            ],
        },
        &[1.0_f32, 2.0],
    )
    .unwrap();
    let (_, bytes) = b.to_vec(NcWriteOptions::classic()).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("v")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[-999.0, -999.0, -999.0, -999.0, 1.0, 2.0]
    );
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_appender_eof_dtype_coord_siblings_and_reference_lists() {
    let mut s = StreamingNcSchema::new();
    let t = s.add_unlimited_dimension("time").unwrap();
    let x = s.add_dimension("x", 2).unwrap();
    let tv = s.add_variable::<f64>("time", &[t]).unwrap();
    let v = s.add_variable::<f32>("v", &[t, x]).unwrap();
    let p = s.add_variable::<f32>("p", &[t, x]).unwrap();
    s.set_variable_chunking(tv, [2]).unwrap();
    s.set_variable_chunking(v, [2, 2]).unwrap();
    s.set_variable_chunking(p, [2, 2]).unwrap();

    let mut w = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        s,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    w.write_records(tv, 0, 2, &[10.0_f64, 20.0]).unwrap();
    w.write_records(v, 0, 2, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    w.write_records(p, 0, 2, &[5.0_f32, 6.0, 7.0, 8.0]).unwrap();
    let init = w.finish().unwrap().into_inner();
    assert_eq!(superblock_eof(&init), init.len() as u64);

    let mut app = Nc4Appender::open(Cursor::new(init)).unwrap();
    // Strict dtype checks across same-width and different-width types.
    assert!(matches!(
        app.write_region("v", &[0, 0], &[1, 1], &[999_i32]),
        Err(Error::TypeMismatch { .. })
    ));
    let i32_bytes: Vec<u8> = [11_i32, 12, 13, 14]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert!(matches!(
        app.append_along_dim(
            "time",
            2,
            &[AppendVarSlice::from_le_bytes("v", NcType::Int, &i32_bytes)],
        ),
        Err(Error::TypeMismatch { .. })
    ));
    assert!(matches!(
        app.append_variable("time", "v", 1, &[10_i32, 20_i32]),
        Err(Error::TypeMismatch { .. })
    ));
    assert!(matches!(
        AppendVariableSpec::new::<f32>("bad", vec!["x".into()]).fill_value(1_i32),
        Err(Error::TypeMismatch { .. })
    ));

    // Appending only to v fills unwritten coord time with NC_FILL_DOUBLE and syncs sibling p.
    let vb: Vec<u8> = [5.0_f32, 6.0, 7.0, 8.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    app.append_along_dim(
        "time",
        2,
        &[AppendVarSlice::from_le_bytes("v", NcType::Float, &vb)],
    )
    .unwrap();
    assert_eq!(app.variable_shape("p").unwrap(), vec![4, 2]);

    // Adding root and subgroup variables keeps EOF exact and updates REFERENCE_LIST.
    let q_spec =
        AppendVariableSpec::new::<f32>("q", vec!["time".into(), "x".into()]).chunked(vec![2, 2]);
    app.add_variable(&q_spec, &[1.0_f32; 8]).unwrap();
    let g_spec =
        AppendVariableSpec::new::<f32>("g1/w", vec!["time".into(), "x".into()]).chunked(vec![2, 2]);
    app.add_variable(&g_spec, &[2.0_f32; 8]).unwrap();
    let updated = app.finish().unwrap().into_inner();
    assert_eq!(superblock_eof(&updated), updated.len() as u64);

    let nc = NcFile::from_bytes(&updated).unwrap();
    assert_eq!(
        nc.read_variable::<f64>("time")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[10.0, 20.0, NC_FILL_DOUBLE, NC_FILL_DOUBLE]
    );
    assert_eq!(nc.read_variable::<f32>("p").unwrap().shape(), &[4, 2]);
    assert_eq!(
        nc.read_variable::<f32>("p")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[
            5.0,
            6.0,
            7.0,
            8.0,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT
        ]
    );
    let h5 = hdf5_reader::Hdf5File::from_bytes(&updated).unwrap();
    let rl = h5
        .dataset("/time")
        .unwrap()
        .raw_attributes()
        .unwrap()
        .into_iter()
        .find(|a| a.name() == "REFERENCE_LIST")
        .unwrap();
    assert_eq!(rl.message().raw_data.len(), 4 * 16);
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_default_fill_manual_fill_and_nul_char_attr_rejection() {
    let mut s = StreamingNcSchema::new();
    let t = s.add_unlimited_dimension("time").unwrap();
    let x = s.add_dimension("x", 3).unwrap();
    let v = s.add_variable::<f32>("v", &[t, x]).unwrap();
    let f = s.add_variable::<f32>("f", &[x]).unwrap();
    s.set_variable_chunking(v, [2, 3]).unwrap();
    let mut w = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        s,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    w.write_slab(v, &[2, 0], &[1, 3], &[1.0_f32, 2.0, 3.0])
        .unwrap();
    w.write_slab(f, &[0], &[1], &[5.0_f32]).unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("f")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[5.0, NC_FILL_FLOAT, NC_FILL_FLOAT]
    );
    assert_eq!(
        nc.read_variable::<f32>("v")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            NC_FILL_FLOAT,
            1.0,
            2.0,
            3.0
        ]
    );

    // Manual _FillValue attribute governs NC4 gap filling.
    let mut b = NcFileBuilder::new();
    let bt = b.add_unlimited_dimension("time").unwrap();
    let bx = b.add_dimension("x", 2).unwrap();
    let bv = b.add_variable::<f32>("v", &[bt, bx]).unwrap();
    b.add_variable_attribute(bv, "_FillValue", NcAttrValue::Floats(vec![-999.0]))
        .unwrap();
    b.write_variable_slice(
        bv,
        &NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Index(2),
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
            ],
        },
        &[1.0_f32, 2.0],
    )
    .unwrap();
    let (_, bbytes) = b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    let bnc = NcFile::from_bytes(&bbytes).unwrap();
    assert_eq!(
        bnc.read_variable::<f32>("v")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[-999.0, -999.0, -999.0, -999.0, 1.0, 2.0]
    );

    // Interior NUL in NC_CHAR attribute is rejected in NC4 conversion.
    let mut bn = NcFileBuilder::new();
    let nx = bn.add_dimension("x", 1).unwrap();
    let nv = bn.add_variable::<i32>("v", &[nx]).unwrap();
    bn.write_variable(nv, &[1]).unwrap();
    bn.add_attribute("nul_att", NcAttrValue::Chars("ab\0cd".into()))
        .unwrap();
    assert!(bn
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .is_err());
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_classic_rejects_cdf5_extended_and_string_attributes() {
    let disallowed = vec![
        NcAttrValue::UBytes(vec![1]),
        NcAttrValue::UShorts(vec![1]),
        NcAttrValue::UInts(vec![1]),
        NcAttrValue::Int64s(vec![-7]),
        NcAttrValue::UInt64s(vec![42]),
        NcAttrValue::Strings(vec!["x".into()]),
    ];
    for attr in disallowed {
        // Monolithic global + variable attribute.
        let mut bg = NcFileBuilder::new();
        let x = bg.add_dimension("x", 2).unwrap();
        let v = bg.add_variable::<f32>("v", &[x]).unwrap();
        bg.write_variable(v, &[1.0_f32, 2.0]).unwrap();
        bg.add_attribute("ext", attr.clone()).unwrap();
        assert!(bg
            .to_vec(NcWriteOptions {
                format: NcWriteFormat::Nc4Classic,
            })
            .is_err());

        let mut bv = NcFileBuilder::new();
        let xv = bv.add_dimension("x", 2).unwrap();
        let vv = bv.add_variable::<f32>("v", &[xv]).unwrap();
        bv.write_variable(vv, &[1.0_f32, 2.0]).unwrap();
        bv.add_variable_attribute(vv, "ext", attr.clone()).unwrap();
        assert!(bv
            .to_vec(NcWriteOptions {
                format: NcWriteFormat::Nc4Classic,
            })
            .is_err());

        // Streaming global + variable attribute.
        let mut s = StreamingNcSchema::new();
        let sx = s.add_dimension("x", 2).unwrap();
        let sv = s.add_variable::<f32>("v", &[sx]).unwrap();
        s.add_variable_attribute(sv, "ext", attr.clone()).unwrap();
        assert!(StreamingNetcdfWriter::create(
            Cursor::new(Vec::new()),
            s,
            NcWriteOptions {
                format: NcWriteFormat::Nc4Classic,
            },
        )
        .is_err());

        // Full NetCDF-4 continues to accept them.
        assert!(bv
            .to_vec(NcWriteOptions {
                format: NcWriteFormat::Nc4,
            })
            .is_ok());
    }

    // UserDefined attributes are also rejected under Nc4Classic.
    let mut bu = NcFileBuilder::new();
    let xu = bu.add_dimension("x", 2).unwrap();
    let vu = bu.add_variable::<f32>("v", &[xu]).unwrap();
    bu.write_variable(vu, &[1.0_f32, 2.0]).unwrap();
    bu.add_attribute(
        "udt",
        NcAttrValue::UserDefined {
            dtype: NcType::Opaque {
                size: 1,
                tag: "raw".into(),
            },
            values: Vec::new(),
        },
    )
    .unwrap();
    assert!(bu
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4Classic,
        })
        .is_err());
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_user_defined_variables_emit_committed_hdf5_datatypes() {
    let mut b = NcFileBuilder::new();
    let d = b.add_dimension("d", 2).unwrap();
    let enum_t = NcType::Enum {
        base: Box::new(NcType::Byte),
        members: vec![
            NcEnumMember {
                name: "bad".into(),
                value: NcIntegerValue::I8(0),
            },
            NcEnumMember {
                name: "good".into(),
                value: NcIntegerValue::I8(1),
            },
        ],
    };
    let cmp_t = NcType::Compound {
        size: 8,
        fields: vec![
            NcCompoundField {
                name: "id".into(),
                offset: 0,
                dtype: NcType::Int,
            },
            NcCompoundField {
                name: "val".into(),
                offset: 4,
                dtype: NcType::Float,
            },
        ],
    };
    let op_t = NcType::Opaque {
        size: 3,
        tag: "raw".into(),
    };
    let vl_t = NcType::VLen {
        base: Box::new(NcType::Int),
    };

    let ev = b.add_user_defined_variable("ev", &[d], enum_t).unwrap();
    let cp = b.add_user_defined_variable("cp", &[d], cmp_t).unwrap();
    let op = b.add_user_defined_variable("op", &[d], op_t).unwrap();
    let vl = b.add_user_defined_variable("vl", &[d], vl_t).unwrap();

    b.write_enum_variable(ev, &[NcIntegerValue::I8(0), NcIntegerValue::I8(1)])
        .unwrap();
    let mut cp_raw = Vec::new();
    for (id, val) in [(1_i32, 2.5_f32), (2_i32, 3.5_f32)] {
        cp_raw.extend_from_slice(&id.to_le_bytes());
        cp_raw.extend_from_slice(&val.to_le_bytes());
    }
    b.write_user_defined_variable_bytes(cp, &cp_raw).unwrap();
    b.write_opaque_variable(op, &[&[1_u8, 2, 3][..], &[4_u8, 5, 6][..]])
        .unwrap();
    b.write_vlen_variable_slice(
        vl,
        &NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            }],
        },
        &[vec![10_i32, 20], vec![30_i32]],
    )
    .unwrap();

    let (_, bytes) = b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    let h5 = hdf5_reader::Hdf5File::from_bytes(&bytes).unwrap();
    for (var_name, type_link) in [
        ("ev", "ev_type"),
        ("cp", "cp_type"),
        ("op", "op_type"),
        ("vl", "vl_type"),
    ] {
        let addr = usize::try_from(h5.dataset(var_name).unwrap().address()).unwrap();
        assert_eq!(&bytes[addr..addr + 4], b"OHDR");
        let flags = bytes[addr + 5];
        let sw = 1usize << usize::from(flags & 0x03);
        let mut padded = [0u8; 8];
        padded[..sw].copy_from_slice(&bytes[addr + 6..addr + 6 + sw]);
        let end = addr + 6 + sw + usize::try_from(u64::from_le_bytes(padded)).unwrap();
        let env_len = if (flags & 0x04) != 0 { 6 } else { 4 };
        let mut pos = addr + 6 + sw;
        let mut saw_shared_dt = false;
        while pos + env_len <= end {
            let tid = bytes[pos];
            let sz = usize::from(u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]));
            let mf = bytes[pos + 3];
            if tid == 0x03 {
                assert_ne!(mf & 0x02, 0, "{var_name} MSG_DATATYPE must be shared");
                saw_shared_dt = true;
            }
            pos += env_len + sz;
        }
        assert!(saw_shared_dt);
        assert!(
            h5.root_group()
                .unwrap()
                .child_names()
                .unwrap()
                .iter()
                .any(|n| n == type_link),
            "missing committed datatype link {type_link}"
        );
    }
}
