use netcdf_core::{NcSliceInfo, NcSliceInfoElem, NcType};
use netcdf_dap::{
    build_dap4_ce, crc32_dap4, decode_dap4_chunks, decode_dap4_response, parse_dmr, ByteOrder,
    ChecksumMode, DapData, DapLimits, Error, CHUNK_END, CHUNK_ERR, CHUNK_LITTLE_ENDIAN,
};

fn make_chunk(flags: u8, body: &[u8]) -> Vec<u8> {
    let len = body.len();
    let mut out = Vec::with_capacity(4 + len);
    out.push(flags);
    out.push(((len >> 16) & 0xff) as u8);
    out.push(((len >> 8) & 0xff) as u8);
    out.push((len & 0xff) as u8);
    out.extend_from_slice(body);
    out
}

fn push_var_with_crc(out: &mut Vec<u8>, var_bytes: &[u8], order: ByteOrder, with_crc: bool) {
    out.extend_from_slice(var_bytes);
    if with_crc {
        let crc = crc32_dap4(var_bytes);
        match order {
            ByteOrder::Little => out.extend_from_slice(&crc.to_le_bytes()),
            ByteOrder::Big => out.extend_from_slice(&crc.to_be_bytes()),
        }
    }
}

fn build_dap4_stream(dmr: &str, data: &[u8], order: ByteOrder, split_at: Option<usize>) -> Vec<u8> {
    let endian_flag = if order == ByteOrder::Little {
        CHUNK_LITTLE_ENDIAN
    } else {
        0
    };
    let mut dmr_block = dmr.as_bytes().to_vec();
    dmr_block.extend_from_slice(b"\r\n\r\n");

    let mut wire = Vec::new();
    wire.extend_from_slice(&make_chunk(endian_flag, &dmr_block));
    if let Some(mid) = split_at {
        wire.extend_from_slice(&make_chunk(0, &data[..mid]));
        wire.extend_from_slice(&make_chunk(CHUNK_END, &data[mid..]));
    } else {
        wire.extend_from_slice(&make_chunk(CHUNK_END, data));
    }
    wire
}

#[test]
fn crc32_matches_standard_ieee_vector() {
    assert_eq!(crc32_dap4(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_dap4(b""), 0x0000_0000);
    assert_eq!(crc32_dap4(b"12345678901234567890123456789012"), 0xD07C_9C1E);
}

#[test]
fn dmr_parses_groups_shared_dims_enums_structures_and_bridges_nc_core() {
    let dmr = r#"<?xml version="1.0" encoding="UTF-8"?>
<!-- sample DMR -->
<dap:Dataset xmlns:dap="http://xml.opendap.org/ns/DAP/4.0#" name="atmos" dapVersion="4.0" dmrVersion="1.0">
  <Dimension name="lat" size="2"/>
  <Enumeration name="Quality" basetype="Int8">
    <EnumConst name="BAD" value="-1"/>
    <EnumConst name="GOOD" value="1"/>
  </Enumeration>
  <Attribute name="title" type="String"><Value>Global &amp; Regional &#65;</Value></Attribute>
  <Int8 name="b8"><Dim name="/lat"/></Int8>
  <UInt64 name="u64_id"/>
  <Group name="obs">
    <Dimension name="station" size="2"/>
    <Enum name="qc" enum="/Quality"><Dim name="/lat"/></Enum>
    <Opaque name="blob"/>
    <Structure name="rec">
      <Float32 name="temp"/>
      <String name="label"/>
      <Dim name="station"/>
    </Structure>
    <Sequence name="events">
      <Int32 name="code"/>
      <Float64 name="val"/>
    </Sequence>
    <Float64 name="grid">
      <Dim name="/lat"/>
      <Dim name="station"/>
      <Map name="/lat"/>
      <Attribute name="units" type="String"><Value>m s-1</Value></Attribute>
    </Float64>
  </Group>
</dap:Dataset>
"#;

    let meta = parse_dmr(dmr, &DapLimits::default()).unwrap();
    assert_eq!(meta.name, "atmos");
    assert_eq!(
        meta.root.attribute("title").unwrap().value.as_string(),
        Some("Global & Regional A")
    );
    assert_eq!(meta.variable("/obs/grid").unwrap().shape(), vec![2, 2]);
    assert_eq!(meta.variable("/obs/qc").unwrap().shape(), vec![2]);

    let nc = meta.to_nc_group().unwrap();
    assert_eq!(nc.variable("b8").unwrap().dtype, NcType::Byte);
    assert_eq!(nc.variable("u64_id").unwrap().dtype, NcType::UInt64);
    assert!(matches!(
        nc.variable("obs/qc").unwrap().dtype,
        NcType::Enum { .. }
    ));
    assert!(matches!(
        nc.variable("obs/blob").unwrap().dtype,
        NcType::Opaque { .. }
    ));
    assert!(matches!(
        nc.variable("obs/rec").unwrap().dtype,
        NcType::Compound { .. }
    ));

    // CE builder emits semicolon-separated fully qualified paths.
    let slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 1,
                end: 2,
                step: 1,
            },
        ],
    };
    let (ce, shapes) =
        build_dap4_ce(&meta, &[("obs/grid", Some(&slice)), ("/u64_id", None)]).unwrap();
    assert_eq!(ce, "/obs/grid[0:1:1][1:1:1];/u64_id");
    assert_eq!(shapes, vec![vec![2, 1], vec![]]);
}

#[test]
fn dap4_wire_decodes_little_and_big_endian_multichunk_with_crc32() {
    for order in [ByteOrder::Little, ByteOrder::Big] {
        let mut payload = Vec::new();
        let b8 = [-5i8 as u8, 12i8 as u8];
        let u64_val = 0x0102_0304_0506_0708u64;
        let u64_bytes = match order {
            ByteOrder::Little => u64_val.to_le_bytes(),
            ByteOrder::Big => u64_val.to_be_bytes(),
        };
        let u64_crc = crc32_dap4(&u64_bytes);
        let dmr = format!(
            r#"<Dataset name="endian_test" dapVersion="4.0" dmrVersion="1.0">
  <Dimension name="n" size="2"/>
  <Enumeration name="Flag" basetype="Int8">
    <EnumConst name="OK" value="0"/>
  </Enumeration>
  <Int8 name="b8"><Dim name="/n"/></Int8>
  <UInt64 name="id"><Attribute name="_DAP4_Checksum_CRC32" type="UInt32"><Value>{u64_crc}</Value></Attribute></UInt64>
  <Group name="g">
    <Enum name="flag" enum="/Flag"/>
    <Opaque name="raw"/>
    <String name="note"/>
    <Sequence name="seq">
      <Int16 name="k"/>
    </Sequence>
  </Group>
</Dataset>"#
        );

        push_var_with_crc(&mut payload, &b8, order, true);
        push_var_with_crc(&mut payload, &u64_bytes, order, true);
        push_var_with_crc(&mut payload, &[0u8], order, true);

        let mut opaque_bytes = Vec::new();
        let raw_blob = b"XYZ";
        match order {
            ByteOrder::Little => {
                opaque_bytes.extend_from_slice(&(raw_blob.len() as u64).to_le_bytes())
            }
            ByteOrder::Big => {
                opaque_bytes.extend_from_slice(&(raw_blob.len() as u64).to_be_bytes())
            }
        }
        opaque_bytes.extend_from_slice(raw_blob);
        push_var_with_crc(&mut payload, &opaque_bytes, order, true);

        let mut str_bytes = Vec::new();
        let text = "dap4-ok";
        match order {
            ByteOrder::Little => str_bytes.extend_from_slice(&(text.len() as u64).to_le_bytes()),
            ByteOrder::Big => str_bytes.extend_from_slice(&(text.len() as u64).to_be_bytes()),
        }
        str_bytes.extend_from_slice(text.as_bytes());
        push_var_with_crc(&mut payload, &str_bytes, order, true);

        let mut seq_bytes = Vec::new();
        match order {
            ByteOrder::Little => {
                seq_bytes.extend_from_slice(&2u64.to_le_bytes());
                seq_bytes.extend_from_slice(&(-7i16).to_le_bytes());
                seq_bytes.extend_from_slice(&19i16.to_le_bytes());
            }
            ByteOrder::Big => {
                seq_bytes.extend_from_slice(&2u64.to_be_bytes());
                seq_bytes.extend_from_slice(&(-7i16).to_be_bytes());
                seq_bytes.extend_from_slice(&19i16.to_be_bytes());
            }
        }
        push_var_with_crc(&mut payload, &seq_bytes, order, true);

        // Split binary payload across two chunks right inside a variable.
        let wire = build_dap4_stream(&dmr, &payload, order, Some(5));
        let decoded =
            decode_dap4_response(&wire, ChecksumMode::Verify, &DapLimits::default()).unwrap();

        assert_eq!(
            decoded.variable("/b8").unwrap().data,
            DapData::Int8(vec![-5, 12])
        );
        assert_eq!(
            decoded.variable("/id").unwrap().data,
            DapData::UInt64(vec![u64_val])
        );
        assert_eq!(
            decoded.variable("/g/raw").unwrap().data,
            DapData::Opaque(vec![b"XYZ".to_vec()])
        );
        assert_eq!(
            decoded.variable("/g/note").unwrap().data,
            DapData::Strings(vec!["dap4-ok".into()])
        );
        if let DapData::Sequence(rows) = &decoded.variable("/g/seq").unwrap().data {
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].field("k"), Some(&DapData::Int16(vec![-7])));
            assert_eq!(rows[1].field("k"), Some(&DapData::Int16(vec![19])));
        } else {
            panic!("expected Sequence");
        }
    }
}

#[test]
fn dap4_rejects_bad_crc_reserved_flags_error_chunk_truncation_and_dtd_entities() {
    let dmr =
        r#"<Dataset name="bad" dapVersion="4.0" dmrVersion="1.0"><Int32 name="x"/></Dataset>"#;
    let mut data = Vec::new();
    data.extend_from_slice(&42i32.to_le_bytes());
    data.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let wire = build_dap4_stream(dmr, &data, ByteOrder::Little, None);

    assert!(matches!(
        decode_dap4_response(&wire, ChecksumMode::Verify, &DapLimits::default()),
        Err(Error::ChecksumMismatch { .. })
    ));
    // Skip mode tolerates the bad trailer without reading mismatched values.
    let skipped = decode_dap4_response(&wire, ChecksumMode::Skip, &DapLimits::default()).unwrap();
    assert_eq!(
        skipped.variable("/x").unwrap().data,
        DapData::Int32(vec![42])
    );

    // Reserved flag bit.
    let bad_flag = make_chunk(0x08 | CHUNK_END, b"x");
    assert!(matches!(
        decode_dap4_chunks(&bad_flag, &DapLimits::default()),
        Err(Error::InvalidPayload(_))
    ));

    // CHUNK_ERR with XML <Error>.
    let err_xml = br#"<Error httpcode="500"><Message>Server exploded</Message></Error>"#;
    let err_chunk = make_chunk(CHUNK_ERR | CHUNK_END, err_xml);
    assert!(matches!(
        decode_dap4_chunks(&err_chunk, &DapLimits::default()),
        Err(Error::RemoteError {
            code: Some(500),
            ..
        })
    ));

    // Missing LAST chunk flag.
    let no_end = make_chunk(0, dmr.as_bytes());
    assert!(matches!(
        decode_dap4_chunks(&no_end, &DapLimits::default()),
        Err(Error::InvalidPayload(_))
    ));

    // Trailing bytes after LAST chunk.
    let mut trailing = build_dap4_stream(dmr, &42i32.to_le_bytes(), ByteOrder::Little, None);
    trailing.push(0x99);
    assert!(matches!(
        decode_dap4_chunks(&trailing, &DapLimits::default()),
        Err(Error::InvalidPayload(_))
    ));

    // Oversized chunk cap.
    let tiny = DapLimits {
        max_chunk_bytes: 8,
        ..DapLimits::default()
    };
    assert!(matches!(
        decode_dap4_chunks(&wire, &tiny),
        Err(Error::LimitExceeded { .. })
    ));

    // DTD entity expansion rejected.
    let dtd = r#"<!DOCTYPE x [<!ENTITY lol "boom">]><Dataset name="d"/>"#;
    assert!(matches!(
        parse_dmr(dtd, &DapLimits::default()),
        Err(Error::InvalidDmr(_))
    ));
}

#[test]
fn dap4_namespaced_root_other_xml_exact_f32_and_allocation_bounds() {
    let dmr = r#"<?xml version="1.0"?>
<!-- misleading </Dataset> in comment -->
<dap:Dataset xmlns:dap="http://xml.opendap.org/ns/DAP/4.0#" name="ns">
  <Attribute name="note" type="String"><Value>literal &lt;/Dataset&gt;</Value></Attribute>
  <Attribute name="xmlmeta" type="OtherXML"><info a="1"><sub/>ok</info></Attribute>
  <Attribute name="tricky" type="Float32"><Value>1.0000001788139343261718</Value></Attribute>
  <Int32 name="v"/>
</dap:Dataset >"#;
    let mut payload = Vec::new();
    push_var_with_crc(&mut payload, &77i32.to_le_bytes(), ByteOrder::Little, true);
    let wire = build_dap4_stream(dmr, &payload, ByteOrder::Little, None);

    let decoded = decode_dap4_response(&wire, ChecksumMode::Verify, &DapLimits::default()).unwrap();
    assert_eq!(
        decoded.variable("/v").unwrap().data,
        DapData::Int32(vec![77])
    );
    let meta_attr = decoded.metadata.root.attribute("xmlmeta").unwrap();
    assert_eq!(
        meta_attr.value.as_string(),
        Some(r#"<info a="1"><sub/>ok</info>"#)
    );
    let tricky = decoded.metadata.root.attribute("tricky").unwrap();
    if let netcdf_dap::DapAttrValue::Float32(vals) = &tricky.value {
        assert_eq!(vals[0].to_bits(), 0x3f80_0001);
    } else {
        panic!("expected Float32");
    }

    // Crafted large counts on tiny buffers must reject before allocating.
    for var_xml in [
        r#"<String name="big"><Dim size="100000"/></String>"#,
        r#"<Opaque name="big"><Dim size="100000"/></Opaque>"#,
        r#"<Structure name="big"><Int32 name="a"/><Dim size="100000"/></Structure>"#,
    ] {
        let tiny_dmr = format!(r#"<Dataset name="t">{var_xml}</Dataset>"#);
        let tiny_wire = build_dap4_stream(&tiny_dmr, &[0u8; 4], ByteOrder::Little, None);
        assert!(matches!(
            decode_dap4_response(&tiny_wire, ChecksumMode::None, &DapLimits::default()),
            Err(Error::InvalidPayload(_))
        ));
    }

    // Cross-chunk bytes starting with "\r\n" belong to binary payload, never DMR delimiter stripping.
    let dmr_half = br#"<Dataset name="split"><Int16 name="x"/></Dataset>"#;
    let mut c0 = dmr_half.to_vec();
    c0.extend_from_slice(b"\r\n");
    let mut c1 = Vec::new();
    push_var_with_crc(&mut c1, b"\r\n", ByteOrder::Little, true);
    let mut split_wire = make_chunk(CHUNK_LITTLE_ENDIAN, &c0);
    split_wire.extend_from_slice(&make_chunk(CHUNK_END, &c1));
    let split_decoded =
        decode_dap4_response(&split_wire, ChecksumMode::Verify, &DapLimits::default()).unwrap();
    assert_eq!(
        split_decoded.variable("/x").unwrap().data,
        DapData::Int16(vec![i16::from_le_bytes(*b"\r\n")])
    );

    // Dimensioned Sequence rejected cleanly instead of dropping elements.
    let dim_seq_dmr = r#"<Dataset name="ds"><Sequence name="s"><Int32 name="x"/><Dim size="2"/></Sequence></Dataset>"#;
    let dim_seq_wire = build_dap4_stream(dim_seq_dmr, &[0u8; 16], ByteOrder::Little, None);
    assert!(matches!(
        decode_dap4_response(&dim_seq_wire, ChecksumMode::None, &DapLimits::default()),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn dap4_preserves_leading_lf_and_crlf_payload_bytes() {
    let dmr_i32 = br#"<Dataset name="lf"><Int32 name="x"/></Dataset>"#;
    let dmr_i8 = br#"<Dataset name="crlf"><Int8 name="a"/><Int8 name="b"/></Dataset>"#;

    for mode in [ChecksumMode::Verify, ChecksumMode::None] {
        let with_crc = mode == ChecksumMode::Verify;

        // 1) Chunk 0 ends with "\n", Chunk 1 starts with LE Int32 = 10 ([0x0A, 0, 0, 0]).
        let mut c0 = dmr_i32.to_vec();
        c0.push(b'\n');
        let mut c1 = Vec::new();
        push_var_with_crc(&mut c1, &10i32.to_le_bytes(), ByteOrder::Little, with_crc);
        let mut wire = make_chunk(CHUNK_LITTLE_ENDIAN, &c0);
        wire.extend_from_slice(&make_chunk(CHUNK_END, &c1));
        let dec = decode_dap4_response(&wire, mode, &DapLimits::default()).unwrap();
        assert_eq!(dec.variable("/x").unwrap().data, DapData::Int32(vec![10]));

        // 2) Chunk 0 ends with "</Dataset>" (no newline), Chunk 1 starts with [0x0D, 0x0A, 0, 0].
        let mut c1_crlf = Vec::new();
        push_var_with_crc(
            &mut c1_crlf,
            &0x0A0Di32.to_le_bytes(),
            ByteOrder::Little,
            with_crc,
        );
        let mut wire_none = make_chunk(CHUNK_LITTLE_ENDIAN, dmr_i32);
        wire_none.extend_from_slice(&make_chunk(CHUNK_END, &c1_crlf));
        let dec_none = decode_dap4_response(&wire_none, mode, &DapLimits::default()).unwrap();
        assert_eq!(
            dec_none.variable("/x").unwrap().data,
            DapData::Int32(vec![0x0A0D])
        );

        // 3) Chunk 0 ends with "\r\n", Chunk 1 starts with Int8 = 13, Int8 = 10.
        let mut c0_crlf = dmr_i8.to_vec();
        c0_crlf.extend_from_slice(b"\r\n");
        let mut c1_i8 = Vec::new();
        push_var_with_crc(&mut c1_i8, &[0x0Du8], ByteOrder::Little, with_crc);
        push_var_with_crc(&mut c1_i8, &[0x0Au8], ByteOrder::Little, with_crc);
        let mut wire_i8 = make_chunk(CHUNK_LITTLE_ENDIAN, &c0_crlf);
        wire_i8.extend_from_slice(&make_chunk(CHUNK_END, &c1_i8));
        let dec_i8 = decode_dap4_response(&wire_i8, mode, &DapLimits::default()).unwrap();
        assert_eq!(dec_i8.variable("/a").unwrap().data, DapData::Int8(vec![13]));
        assert_eq!(dec_i8.variable("/b").unwrap().data, DapData::Int8(vec![10]));

        // 4) Single-chunk body: "</Dataset>\n" + [0x0A, 0, 0, 0].
        let mut single = dmr_i32.to_vec();
        single.push(b'\n');
        push_var_with_crc(
            &mut single,
            &10i32.to_le_bytes(),
            ByteOrder::Little,
            with_crc,
        );
        let wire_single = make_chunk(CHUNK_LITTLE_ENDIAN | CHUNK_END, &single);
        let dec_single = decode_dap4_response(&wire_single, mode, &DapLimits::default()).unwrap();
        assert_eq!(
            dec_single.variable("/x").unwrap().data,
            DapData::Int32(vec![10])
        );

        // 5) Multi-chunk DMR fallback: DMR split across chunks 0 & 1 ending in "\n", data in chunk 2.
        let split_at = dmr_i32.len() / 2;
        let mut m1 = dmr_i32[split_at..].to_vec();
        m1.push(b'\n');
        let mut wire_multi = make_chunk(CHUNK_LITTLE_ENDIAN, &dmr_i32[..split_at]);
        wire_multi.extend_from_slice(&make_chunk(0, &m1));
        wire_multi.extend_from_slice(&make_chunk(CHUNK_END, &c1));
        let dec_multi = decode_dap4_response(&wire_multi, mode, &DapLimits::default()).unwrap();
        assert_eq!(
            dec_multi.variable("/x").unwrap().data,
            DapData::Int32(vec![10])
        );
    }
}
