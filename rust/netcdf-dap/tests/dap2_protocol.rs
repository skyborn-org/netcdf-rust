use netcdf_core::{NcAttrValue, NcSliceInfo, NcSliceInfoElem, NcType};
use netcdf_dap::{
    attach_das, build_dap2_ce, dap2::parse_dap2_error, decode_dods, parse_das, parse_dds, DapData,
    DapLimits, DapVarKind, Error,
};

fn push_xdr_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    buf.extend_from_slice(bytes);
    let pad = (4 - (bytes.len() % 4)) % 4;
    buf.resize(buf.len() + pad, 0);
}

fn push_double_len(buf: &mut Vec<u8>, n: u32) {
    buf.extend_from_slice(&n.to_be_bytes());
    buf.extend_from_slice(&n.to_be_bytes());
}

fn make_dods(dds: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = dds.as_bytes().to_vec();
    out.extend_from_slice(b"\nData:\n");
    out.extend_from_slice(payload);
    out
}

#[test]
fn dds_and_das_parse_primitives_grid_aliases_and_bridge_nc_core() {
    let dds = r#"
# sample catalog entry
Dataset {
    Byte flags[3];
    Int16 s16;
    UInt16 u16;
    Int32 i32;
    UInt32 u32;
    Float32 f32;
    Float64 f64;
    String label;
    Url link;
    Grid {
        ARRAY:
            Float32 temp[lat = 2][lon = 3];
        MAPS:
            Float64 lat[lat = 2];
            Float64 lon[lon = 3];
    } temp;
    Structure {
        Int32 id;
        String name;
    } station[2];
    Sequence {
        Int32 step;
        Float32 val;
    } obs;
} climate.nc;
"#;

    let das = r#"
Attributes {
    NC_GLOBAL {
        String title "Surface \"Temp\"\nLine\x21\041";
        Byte mask 0, 255, 0x10;
        Int16 signed_short -12, 34;
        Float64 special 1.5, NaN, -Inf, Inf;
        Alias short_title .NC_GLOBAL.title;
    }
    DODS_EXTRA {
        String Unlimited_Dimension "time";
    }
    temp {
        String units "K";
        Byte signed_flag -127, 0, 5;
        lat {
            String standard_name "latitude";
        }
    }
    lon {
        String standard_name "longitude";
    }
}
"#;

    let limits = DapLimits::default();
    let mut meta = parse_dds(dds, &limits).unwrap();
    let containers = parse_das(das, &limits).unwrap();
    attach_das(&mut meta, containers);

    assert_eq!(meta.name, "climate.nc");
    assert_eq!(meta.root.attributes.len(), 5);
    assert_eq!(meta.extra_containers.len(), 1);
    assert_eq!(
        meta.root.attribute("title").unwrap().value.as_string(),
        Some("Surface \"Temp\"\nLine!!")
    );
    assert_eq!(
        meta.root
            .attribute("short_title")
            .unwrap()
            .value
            .as_string(),
        Some("Surface \"Temp\"\nLine!!")
    );

    let temp = meta.variable("temp").unwrap();
    assert_eq!(temp.shape(), vec![2, 3]);
    assert_eq!(
        temp.attribute("units").unwrap().value.as_string(),
        Some("K")
    );
    if let DapVarKind::Grid { maps, .. } = &temp.kind {
        assert_eq!(
            maps[0]
                .attribute("standard_name")
                .unwrap()
                .value
                .as_string(),
            Some("latitude")
        );
        assert_eq!(
            maps[1]
                .attribute("standard_name")
                .unwrap()
                .value
                .as_string(),
            Some("longitude")
        );
    } else {
        panic!("expected Grid variable");
    }

    let nc_group = meta.to_nc_group().unwrap();
    assert_eq!(nc_group.dimensions.len(), 2);
    assert!(nc_group.dimension("lat").is_some());
    assert_eq!(nc_group.variable("temp").unwrap().dtype, NcType::Float);
    assert_eq!(nc_group.variable("flags").unwrap().dtype, NcType::UByte);
    assert!(matches!(
        nc_group.attribute("title").unwrap().value,
        NcAttrValue::Strings(_)
    ));
}

#[test]
fn dods_decodes_all_primitives_grid_structure_and_sequence() {
    let dds = r#"
Dataset {
    Byte b_scalar;
    Byte b_arr[3];
    Int16 s16[2];
    UInt16 u16[2];
    Int32 i32;
    UInt32 u32[2];
    Float32 f32[2];
    Float64 f64;
    String tags[2];
    Url src;
    Grid {
        ARRAY:
            Float32 temp[lat = 2][lon = 2];
        MAPS:
            Float32 lat[lat = 2];
            Float32 lon[lon = 2];
    } temp;
    Structure {
        Int32 id;
        String code;
    } stations[2];
    Sequence {
        Int32 idx;
        Float64 val;
    } rows;
} full.nc;
"#;

    let mut payload = Vec::new();
    // Byte scalar (4-byte XDR int)
    payload.extend_from_slice(&42u32.to_be_bytes());
    // Byte array (repeated len + 3 bytes + 1 pad)
    push_double_len(&mut payload, 3);
    payload.extend_from_slice(&[7, 8, 255, 0]);
    // Int16[2]
    push_double_len(&mut payload, 2);
    payload.extend_from_slice(&(-5i32).to_be_bytes());
    payload.extend_from_slice(&1234i32.to_be_bytes());
    // UInt16[2]
    push_double_len(&mut payload, 2);
    payload.extend_from_slice(&0u32.to_be_bytes());
    payload.extend_from_slice(&65000u32.to_be_bytes());
    // Int32 scalar
    payload.extend_from_slice(&(-99i32).to_be_bytes());
    // UInt32[2]
    push_double_len(&mut payload, 2);
    payload.extend_from_slice(&100u32.to_be_bytes());
    payload.extend_from_slice(&3_000_000_000u32.to_be_bytes());
    // Float32[2]
    push_double_len(&mut payload, 2);
    payload.extend_from_slice(&1.25f32.to_be_bytes());
    payload.extend_from_slice(&(-2.5f32).to_be_bytes());
    // Float64 scalar
    payload.extend_from_slice(&3.5f64.to_be_bytes());
    // String[2] (single len prefix!)
    payload.extend_from_slice(&2u32.to_be_bytes());
    push_xdr_str(&mut payload, "alpha");
    push_xdr_str(&mut payload, "hi");
    // Url scalar
    push_xdr_str(&mut payload, "http://example.invalid/ds");
    // Grid temp[2][2]
    push_double_len(&mut payload, 4);
    for v in [10.0f32, 11.0, 12.0, 13.0] {
        payload.extend_from_slice(&v.to_be_bytes());
    }
    push_double_len(&mut payload, 2);
    for v in [20.0f32, 21.0] {
        payload.extend_from_slice(&v.to_be_bytes());
    }
    push_double_len(&mut payload, 2);
    for v in [100.0f32, 101.0] {
        payload.extend_from_slice(&v.to_be_bytes());
    }
    // Structure[2] (single len prefix)
    payload.extend_from_slice(&2u32.to_be_bytes());
    payload.extend_from_slice(&1i32.to_be_bytes());
    push_xdr_str(&mut payload, "A");
    payload.extend_from_slice(&2i32.to_be_bytes());
    push_xdr_str(&mut payload, "BC");
    // Sequence: 2 rows + end marker
    payload.extend_from_slice(&[0x5A, 0, 0, 0]);
    payload.extend_from_slice(&10i32.to_be_bytes());
    payload.extend_from_slice(&1.5f64.to_be_bytes());
    payload.extend_from_slice(&[0x5A, 0, 0, 0]);
    payload.extend_from_slice(&20i32.to_be_bytes());
    payload.extend_from_slice(&2.5f64.to_be_bytes());
    payload.extend_from_slice(&[0xA5, 0, 0, 0]);

    let decoded = decode_dods(&make_dods(dds, &payload), &DapLimits::default()).unwrap();
    assert_eq!(
        decoded.variable("b_scalar").unwrap().data,
        DapData::UInt8(vec![42])
    );
    assert_eq!(
        decoded.variable("b_arr").unwrap().data,
        DapData::UInt8(vec![7, 8, 255])
    );
    assert_eq!(
        decoded.variable("s16").unwrap().data,
        DapData::Int16(vec![-5, 1234])
    );
    assert_eq!(
        decoded.variable("u16").unwrap().data,
        DapData::UInt16(vec![0, 65000])
    );
    assert_eq!(
        decoded.variable("i32").unwrap().data,
        DapData::Int32(vec![-99])
    );
    assert_eq!(
        decoded.variable("u32").unwrap().data,
        DapData::UInt32(vec![100, 3_000_000_000])
    );
    assert_eq!(
        decoded.variable("f32").unwrap().data,
        DapData::Float32(vec![1.25, -2.5])
    );
    assert_eq!(
        decoded.variable("f64").unwrap().data,
        DapData::Float64(vec![3.5])
    );
    assert_eq!(
        decoded.variable("tags").unwrap().data,
        DapData::Strings(vec!["alpha".into(), "hi".into()])
    );
    assert_eq!(
        decoded.variable("src").unwrap().data,
        DapData::Strings(vec!["http://example.invalid/ds".into()])
    );

    if let DapData::Grid { array, maps } = &decoded.variable("temp").unwrap().data {
        assert_eq!(**array, DapData::Float32(vec![10.0, 11.0, 12.0, 13.0]));
        assert_eq!(maps[0].data, DapData::Float32(vec![20.0, 21.0]));
        assert_eq!(maps[1].data, DapData::Float32(vec![100.0, 101.0]));
    } else {
        panic!("expected Grid data");
    }

    if let DapData::Structure(recs) = &decoded.variable("stations").unwrap().data {
        assert_eq!(recs.len(), 2);
        assert_eq!(
            recs[1].field("code"),
            Some(&DapData::Strings(vec!["BC".into()]))
        );
    } else {
        panic!("expected Structure data");
    }

    if let DapData::Sequence(rows) = &decoded.variable("rows").unwrap().data {
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].field("idx"), Some(&DapData::Int32(vec![10])));
        assert_eq!(rows[1].field("val"), Some(&DapData::Float64(vec![2.5])));
    } else {
        panic!("expected Sequence data");
    }
}

#[test]
fn dap2_constraint_expression_and_corrupt_payload_rejection() {
    let dds = "Dataset { Float32 temp[y = 10][x = 8]; Int32 seq_id[n = 4]; } ds;";
    let meta = parse_dds(dds, &DapLimits::default()).unwrap();

    let slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 2,
                end: 6,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
        ],
    };
    let (ce, shapes) = build_dap2_ce(&meta, &[("temp", Some(&slice)), ("seq_id", None)]).unwrap();
    assert_eq!(ce, "temp[2:2:4][0:1:3],seq_id");
    assert_eq!(shapes, vec![vec![2, 4], vec![4]]);

    // Out-of-bounds slice fails cleanly.
    let bad_slice = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Index(10), NcSliceInfoElem::Index(0)],
    };
    assert!(matches!(
        build_dap2_ce(&meta, &[("temp", Some(&bad_slice))]),
        Err(Error::InvalidConstraint(_))
    ));

    // Missing Data marker.
    assert!(matches!(
        decode_dods(b"Dataset { Int32 a; } d;", &DapLimits::default()),
        Err(Error::InvalidPayload(_))
    ));

    // Mismatched repeated XDR array length.
    let mut bad_len = Vec::new();
    bad_len.extend_from_slice(&2u32.to_be_bytes());
    bad_len.extend_from_slice(&3u32.to_be_bytes());
    assert!(matches!(
        decode_dods(
            &make_dods("Dataset { Int32 a[2]; } d;", &bad_len),
            &DapLimits::default()
        ),
        Err(Error::InvalidPayload(_))
    ));

    // Truncated scalar payload.
    assert!(matches!(
        decode_dods(
            &make_dods("Dataset { Int32 a; } d;", &[0, 1]),
            &DapLimits::default()
        ),
        Err(Error::InvalidPayload(_))
    ));

    // Invalid Sequence marker.
    assert!(matches!(
        decode_dods(
            &make_dods("Dataset { Sequence { Int32 x; } s; } d;", &[0xFF, 0, 0, 0]),
            &DapLimits::default()
        ),
        Err(Error::InvalidPayload(_))
    ));

    // Sequence row cap enforcement.
    let mut seq_payload = Vec::new();
    for i in 0..3i32 {
        seq_payload.extend_from_slice(&[0x5A, 0, 0, 0]);
        seq_payload.extend_from_slice(&i.to_be_bytes());
    }
    seq_payload.extend_from_slice(&[0xA5, 0, 0, 0]);
    let limits = DapLimits {
        max_sequence_rows: 2,
        ..DapLimits::default()
    };
    assert!(matches!(
        decode_dods(
            &make_dods("Dataset { Sequence { Int32 x; } s; } d;", &seq_payload),
            &limits
        ),
        Err(Error::LimitExceeded { .. })
    ));

    // Element cap enforcement.
    let tiny = DapLimits {
        max_elements: 4,
        ..DapLimits::default()
    };
    assert!(matches!(
        decode_dods(&make_dods("Dataset { Int32 big[10]; } d;", &[]), &tiny),
        Err(Error::LimitExceeded { .. })
    ));

    // DAP2 error document parsing (multiline and single-line).
    let err_body = "Error {\n    code = 403;\n    message = \"Access denied\";\n};\n";
    assert!(matches!(
        parse_dap2_error(err_body),
        Some(Error::RemoteError {
            code: Some(403),
            ..
        })
    ));
    let single_line = r#"Error { code = 500; message = "Boom"; };"#;
    assert!(matches!(
        parse_dap2_error(single_line),
        Some(Error::RemoteError {
            code: Some(500),
            ..
        })
    ));
}

#[test]
fn das_handles_chained_root_dotted_aliases_exact_f32_and_trailing_tokens() {
    let das = r#"
Attributes {
    NC_GLOBAL {
        String title "RootTitle";
        Alias step1 .NC_GLOBAL.title;
        Alias step2 .NC_GLOBAL.step1;
        Float32 tricky 1.0000001788139343261718;
    }
    foo.bar {
        String note "dotted-ok";
    }
    Alias root_alias .foo.bar.note;
}
"#;
    let attrs = parse_das(das, &DapLimits::default()).unwrap();
    let global = attrs.iter().find(|a| a.name == "NC_GLOBAL").unwrap();
    if let netcdf_dap::DapAttrValue::Container(items) = &global.value {
        let step2 = items.iter().find(|a| a.name == "step2").unwrap();
        assert_eq!(step2.value.as_string(), Some("RootTitle"));
        let tricky = items.iter().find(|a| a.name == "tricky").unwrap();
        if let netcdf_dap::DapAttrValue::Float32(vals) = &tricky.value {
            assert_eq!(vals[0].to_bits(), 0x3f80_0001);
        } else {
            panic!("expected Float32");
        }
    } else {
        panic!("expected NC_GLOBAL container");
    }
    let root_alias = attrs.iter().find(|a| a.name == "root_alias").unwrap();
    assert_eq!(root_alias.value.as_string(), Some("dotted-ok"));

    // Unresolved alias fails cleanly.
    let bad_alias = "Attributes { NC_GLOBAL { Alias broken .NC_GLOBAL.missing; } }";
    assert!(matches!(
        parse_das(bad_alias, &DapLimits::default()),
        Err(Error::InvalidDas(_))
    ));

    // Trailing tokens after DDS/DAS root blocks fail cleanly.
    assert!(matches!(
        parse_dds("Dataset { Int32 a; } d; junk", &DapLimits::default()),
        Err(Error::InvalidDds(_))
    ));
    assert!(matches!(
        parse_das("Attributes { } junk", &DapLimits::default()),
        Err(Error::InvalidDas(_))
    ));

    // Oversized String[] and Structure[] counts on tiny payloads fail immediately.
    let mut tiny_str = Vec::new();
    tiny_str.extend_from_slice(&100_000u32.to_be_bytes());
    assert!(matches!(
        decode_dods(
            &make_dods("Dataset { String s[100000]; } d;", &tiny_str),
            &DapLimits::default()
        ),
        Err(Error::InvalidPayload(_))
    ));
    assert!(matches!(
        decode_dods(
            &make_dods(
                "Dataset { Structure { Int32 a; } st[100000]; } d;",
                &tiny_str
            ),
            &DapLimits::default()
        ),
        Err(Error::InvalidPayload(_))
    ));

    // Chained Alias expansion must honor limits.max_response_bytes.
    let das_bomb = "Attributes { \
        A { String p \"0123456789abcdef0123456789abcdef0123456789abcdef\"; } \
        Alias B .A; Alias C .B; Alias D .C; Alias E .D; Alias F .E; \
    }";
    let tight_limits = DapLimits {
        max_response_bytes: 200,
        ..DapLimits::default()
    };
    assert!(matches!(
        parse_das(das_bomb, &tight_limits),
        Err(Error::LimitExceeded {
            label: "max_response_bytes",
            ..
        })
    ));
}
