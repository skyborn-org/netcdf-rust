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
