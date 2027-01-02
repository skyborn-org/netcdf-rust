#[cfg(feature = "netcdf4")]
use std::path::PathBuf;

#[cfg(feature = "netcdf4")]
use netcdf_cdl::dump_file_to_string;
use netcdf_cdl::{
    compile_cdl_to_bytes, dump_to_string, format_kind_name, parse_cdl, CdlError, DumpFormat,
    DumpOptions, IndexStyle,
};
use netcdf_core::{NcAttrValue, NcFormat, NC_FILL_INT};
#[cfg(feature = "netcdf4")]
use netcdf_core::{NcValue, NC_FILL_FLOAT};
use netcdf_reader::NcFile;
#[cfg(feature = "netcdf4")]
use netcdf_reader::{NcByteOrder, NcStorageLayout};
use netcdf_writer::NcWriteFormat;

#[cfg(feature = "netcdf4")]
fn fixture_path(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(rel)
}

#[test]
fn classic_offset64_and_cdf5_roundtrip() {
    let cdl = r#"
netcdf sample {
dimensions:
  time = UNLIMITED ; // (2 currently)
  x = 3 ;
  slen = 4 ;
variables:
  int time(time) ;
    time:units = "days since 2020-01-01 00:00:00" ;
    time:calendar = "proleptic_gregorian" ;
  float temp(time, x) ;
    temp:_FillValue = -999.f ;
    temp:long_name = "air \"temp\"\nline2" ;
  double ratio(x) ;
  int flags(x) ;
  char label(time, slen) ;
// global attributes:
    :title = "classic demo" ;
    :version = 2 ;
data:
  time = 0, 5 ;
  temp = 1.5f, _, 3.25f, NaNf, Infinityf, -Infinityf ;
  ratio = 0.1, 2.5, -3.75 ;
  flags = 10, _, -4 ;
  label = "ab", "xyz" ;
}
"#;

    let (fmt, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    assert_eq!(fmt, NcFormat::Classic);
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.format(), NcFormat::Classic);
    assert_eq!(
        nc.global_attribute("title").unwrap().value,
        NcAttrValue::Chars("classic demo".into())
    );
    let temp = nc.read_variable::<f32>("temp").unwrap();
    let flat_temp: Vec<f32> = temp.into_iter().collect();
    assert_eq!(flat_temp[0], 1.5);
    assert_eq!(flat_temp[1], -999.0);
    assert_eq!(flat_temp[2], 3.25);
    assert!(flat_temp[3].is_nan());
    assert!(flat_temp[4].is_infinite() && flat_temp[4].is_sign_positive());
    assert!(flat_temp[5].is_infinite() && flat_temp[5].is_sign_negative());
    let flags: Vec<i32> = nc
        .read_variable::<i32>("flags")
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(flags, vec![10, NC_FILL_INT, -4]);
    assert_eq!(
        nc.read_variable_as_strings("label").unwrap(),
        vec!["ab".to_string(), "xyz".to_string()]
    );

    // Dump back to CDL, recompile, and verify values survive round-trip.
    let dumped = dump_to_string(
        &nc,
        &DumpOptions {
            dataset_name: Some("sample".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(dumped.contains("time = UNLIMITED ; // (2 currently)"));
    assert!(dumped.contains("air \\\"temp\\\"\\nline2"));
    assert!(dumped.contains("NaNf"));
    assert!(dumped.contains("Infinityf"));
    assert!(dumped.contains("-Infinityf"));

    let (_, bytes2) = compile_cdl_to_bytes(&dumped, Some(NcWriteFormat::Classic)).unwrap();
    let nc2 = NcFile::from_bytes(&bytes2).unwrap();
    let ratio1: Vec<f64> = nc
        .read_variable::<f64>("ratio")
        .unwrap()
        .into_iter()
        .collect();
    let ratio2: Vec<f64> = nc2
        .read_variable::<f64>("ratio")
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(ratio1, ratio2);

    // Offset64
    let (fmt64, bytes64) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Offset64)).unwrap();
    assert_eq!(fmt64, NcFormat::Offset64);
    assert_eq!(format_kind_name(fmt64), "64-bit offset");
    assert_eq!(
        NcFile::from_bytes(&bytes64).unwrap().format(),
        NcFormat::Offset64
    );

    // CDF-5 with unsigned and 64-bit integers.
    let cdf5_cdl = r#"
netcdf wide {
dimensions:
  n = 3 ;
variables:
  ubyte ub(n) ;
  ushort us(n) ;
  uint ui(n) ;
  int64 i64v(n) ;
  uint64 u64v(n) ;
data:
  ub = 0UB, 200UB, 255UB ;
  us = 1US, 40000US, 65535US ;
  ui = 2U, 3000000000U, 4294967295U ;
  i64v = -9223372036854775808LL, 42LL, 9223372036854775807LL ;
  u64v = 0ULL, 99ULL, 18446744073709551615ULL ;
}
"#;
    let (fmt5, bytes5) = compile_cdl_to_bytes(cdf5_cdl, Some(NcWriteFormat::Cdf5)).unwrap();
    assert_eq!(fmt5, NcFormat::Cdf5);
    assert_eq!(format_kind_name(fmt5), "cdf5");
    let nc5 = NcFile::from_bytes(&bytes5).unwrap();
    assert_eq!(
        nc5.read_variable::<u64>("u64v")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![0, 99, u64::MAX]
    );
    assert_eq!(
        nc5.read_variable::<i64>("i64v")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![i64::MIN, 42, i64::MAX]
    );
    let dumped5 = dump_to_string(&nc5, &DumpOptions::default()).unwrap();
    let (_, bytes5_rt) = compile_cdl_to_bytes(&dumped5, Some(NcWriteFormat::Cdf5)).unwrap();
    let nc5_rt = NcFile::from_bytes(&bytes5_rt).unwrap();
    assert_eq!(
        nc5_rt
            .read_variable::<u64>("u64v")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![0, 99, u64::MAX]
    );
}

#[test]
#[cfg(feature = "netcdf4")]
fn netcdf4_groups_udts_and_storage_attrs_roundtrip() {
    let cdl = r#"
netcdf nc4_demo {
types:
  byte enum cloud_t {Clear = 0, Cumulus = 1, Stratus = 2} ;
  compound obs_t {
    int id ;
    float vec(2) ;
  } ;
  int(*) ragged_t ;
  opaque(4) tag_t ;
dimensions:
  n = 2 ;
  x = 4 ;
variables:
  cloud_t sky(n) ;
  obs_t obs(n) ;
  ragged_t row(n) ;
  tag_t blob(n) ;
  string labels(n) ;
  float compressed(x) ;
    compressed:_Storage = "chunked" ;
    compressed:_ChunkSizes = 2 ;
    compressed:_DeflateLevel = 4 ;
    compressed:_Shuffle = "true" ;
    compressed:_Fletcher32 = "true" ;
// global attributes:
    :note = "root" ;
data:
  sky = Clear, Stratus ;
  obs = {7, {1.5f, 2.5f}}, {9, {3.5f, 4.5f}} ;
  row = {1, 2, 3}, {4} ;
  blob = 0X01020304, 0XDEADBEEF ;
  labels = "alpha", "beta" ;
  compressed = 1.f, 2.f, 3.f, _ ;
group: sub {
  dimensions:
    k = 2 ;
  variables:
    double val(n, k) ;
      val:_NoFill = "true" ;
  // group attributes:
      :owner = "child" ;
  data:
    val = 1.0, 2.0, 3.0, 4.0 ;
  } // group sub
}
"#;
    let (fmt, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Nc4)).unwrap();
    assert_eq!(fmt, NcFormat::Nc4);
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.format(), NcFormat::Nc4);

    let info = nc.variable_storage_info("compressed").unwrap();
    assert_eq!(info.layout, NcStorageLayout::Chunked);
    assert_eq!(info.chunk_shape, Some(vec![2]));
    assert_eq!(info.deflate_level, Some(4));
    assert!(info.shuffle);
    assert!(info.fletcher32);
    assert_eq!(info.endianness, Some(NcByteOrder::Little));

    let sub_info = nc.variable_storage_info("sub/val").unwrap();
    assert!(sub_info.no_fill);

    let comp: Vec<f32> = nc
        .read_variable::<f32>("compressed")
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(comp, vec![1.0, 2.0, 3.0, NC_FILL_FLOAT]);

    let labels = nc.read_variable_as_strings("labels").unwrap();
    assert_eq!(labels, vec!["alpha", "beta"]);

    let sky = nc.read_variable_user_defined("sky").unwrap();
    match &sky[[1]] {
        NcValue::Enum(ev) => assert_eq!(ev.member.as_deref(), Some("Stratus")),
        other => panic!("unexpected enum value: {other:?}"),
    }

    let dumped = dump_to_string(
        &nc,
        &DumpOptions {
            special_attrs: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(dumped.contains(":_Format = \"netCDF-4\" ;"));
    assert!(dumped.contains("compressed:_Storage = \"chunked\" ;"));
    assert!(dumped.contains("compressed:_ChunkSizes = 2 ;"));
    assert!(dumped.contains("compressed:_DeflateLevel = 4 ;"));
    assert!(dumped.contains("compressed:_Shuffle = \"true\" ;"));
    assert!(dumped.contains("compressed:_Fletcher32 = \"true\" ;"));
    assert!(dumped.contains("val:_NoFill = \"true\" ;"));
    assert!(dumped.contains("group: sub {"));

    // Round-trip recompile from the dumped CDL.
    let (_, bytes_rt) = compile_cdl_to_bytes(&dumped, Some(NcWriteFormat::Nc4)).unwrap();
    let nc_rt = NcFile::from_bytes(&bytes_rt).unwrap();
    assert_eq!(
        nc_rt
            .read_variable::<f64>("sub/val")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        nc_rt.read_variable_as_strings("labels").unwrap(),
        vec!["alpha", "beta"]
    );
    let obs_rt = nc_rt.read_variable_user_defined("obs").unwrap();
    assert_eq!(obs_rt.len(), 2);
}

#[test]
fn dump_modes_flags_ncml_and_json() {
    let cdl = r#"
netcdf modes {
dimensions:
  time = 2 ;
  lat = 2 ;
variables:
  double time(time) ;
    time:units = "hours since 2024-06-01 00:00:00" ;
    time:calendar = "standard" ;
  float lat(lat) ;
  float temp(time, lat) ;
    temp:note = "a < b & c" ;
data:
  time = 0, 12 ;
  lat = -10.f, 10.f ;
  temp = 1.123456f, 2.5f, 3.5f, 4.5f ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();

    // -k
    let kind = dump_to_string(
        &nc,
        &DumpOptions {
            format: DumpFormat::FormatKind,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(kind.trim(), "classic");

    // -h
    let header = dump_to_string(
        &nc,
        &DumpOptions {
            header_only: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!header.contains("data:"));

    // -c
    let coords = dump_to_string(
        &nc,
        &DumpOptions {
            coord_data_only: true,
            ..Default::default()
        },
    )
    .unwrap();
    let coords_data = coords.split("data:").nth(1).unwrap();
    assert!(coords_data.contains("lat = "));
    assert!(!coords_data.contains("temp = "));

    #[cfg(feature = "cf")]
    {
        // -t
        let times = dump_to_string(
            &nc,
            &DumpOptions {
                iso_times: true,
                coord_data_only: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(times.contains("\"2024-06-01\""));
        assert!(times.contains("\"2024-06-01 12:00:00\""));
    }

    // -v, -p, -b/-f
    let subset = dump_to_string(
        &nc,
        &DumpOptions {
            variables: Some(vec!["temp".into()]),
            precision: Some((3, 5)),
            full_annotation: IndexStyle::C,
            ..Default::default()
        },
    )
    .unwrap();
    let subset_data = subset.split("data:").nth(1).unwrap();
    assert!(subset_data.contains("temp(0,0)"));
    assert!(subset_data.contains("1.12f"));
    assert!(!subset_data.contains("lat = "));

    let brief_fortran = dump_to_string(
        &nc,
        &DumpOptions {
            variables: Some(vec!["temp".into()]),
            line_length: 20,
            brief_annotation: IndexStyle::Fortran,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(brief_fortran.contains("temp(1,1)"));

    // -x (NcML 2.2)
    let ncml = dump_to_string(
        &nc,
        &DumpOptions {
            format: DumpFormat::Ncml,
            special_attrs: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(ncml.contains("xmlns=\"http://www.unidata.ucar.edu/namespaces/netcdf/ncml-2.2\""));
    assert!(ncml.contains("a &lt; b &amp; c"));
    assert!(ncml.contains("<values>"));

    // --json
    let json = dump_to_string(
        &nc,
        &DumpOptions {
            format: DumpFormat::Json,
            special_attrs: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(json.contains("\"format\": \"classic\""));
    assert!(json.contains("\"storage\":"));
    assert!(json.contains("\"data\": ["));
}

#[test]
#[cfg(feature = "netcdf4")]
fn dump_repository_fixtures_without_errors() {
    for rel in [
        "netcdf4/nc4_basic.nc",
        "netcdf4/nc4_compressed.nc",
        "netcdf4/nc4_groups.nc",
        "netcdf4/nc4_unlimited.nc",
        "netcdf4/nc4_classic_model.nc",
        "pnetcdf/pnetcdf_cdf1_fixed.nc",
        "pnetcdf/pnetcdf_cdf5_unsigned_int64.nc",
    ] {
        let path = fixture_path(rel);
        let cdl = dump_file_to_string(
            &path,
            &DumpOptions {
                special_attrs: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(cdl.starts_with("netcdf "), "{rel}: missing netcdf header");
        let ncml = dump_file_to_string(
            &path,
            &DumpOptions {
                format: DumpFormat::Ncml,
                header_only: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(ncml.contains("</netcdf>"), "{rel}: malformed NcML");
    }
}

#[test]
fn malformed_cdl_reports_line_and_column() {
    let cases = [
        ("netcdf bad {\ndimensions:\n  x = ;\n}", 3, true),
        ("netcdf bad {\n// comment\n  \"unterminated", 3, true),
        (
            "netcdf bad {\ndimensions:\n  x = 2;\nvariables:\n  int a(missing_dim);\n}",
            5,
            false,
        ),
        (
            "netcdf bad {\ndimensions:\n  x = 2;\n  x = 3;\n}",
            4,
            false,
        ),
        (
            "netcdf bad {\ndimensions:\n  x = 1;\nvariables:\n  byte b(x);\ndata:\n  b = 200b;\n}",
            7,
            false,
        ),
        (
            "netcdf bad {\ndimensions:\n  x = 1;\nvariables:\n  int a(x);\n  a:_DeflateLevel = 12;\n}",
            6,
            false,
        ),
    ];
    for (src, expected_line, is_syntax) in cases {
        let err = if is_syntax {
            parse_cdl(src).unwrap_err()
        } else {
            compile_cdl_to_bytes(src, None).unwrap_err()
        };
        match err {
            CdlError::Syntax { line, column, .. } | CdlError::Semantic { line, column, .. } => {
                assert_eq!(
                    line, expected_line,
                    "unexpected error line for {src}: {err}"
                );
                assert!(column >= 1, "column must be 1-based for {src}");
            }
            other => panic!("expected syntax/semantic error for {src}, got {other:?}"),
        }
    }
}

#[test]
fn streaming_large_variable_roundtrip() {
    let values: String = (0..5000)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let cdl = format!(
        "netcdf big {{\ndimensions:\n  t = 100;\n  x = 50;\nvariables:\n  int v(t, x);\ndata:\n  v = {values};\n}}\n"
    );
    let (_, bytes) = compile_cdl_to_bytes(&cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let dumped = dump_to_string(&nc, &DumpOptions::default()).unwrap();
    assert!(dumped.contains("4999"));
    let (_, bytes2) = compile_cdl_to_bytes(&dumped, Some(NcWriteFormat::Classic)).unwrap();
    let nc2 = NcFile::from_bytes(&bytes2).unwrap();
    assert_eq!(
        nc2.read_variable::<i32>("v").unwrap().into_iter().last(),
        Some(4999)
    );
}

#[test]
fn variable_named_data_supports_attributes_and_values() {
    let cdl = r#"
netcdf named_data {
dimensions:
  x = 3 ;
variables:
  float data(x) ;
    data:units = "K" ;
    data:_FillValue = -99.f ;
data:
  data = 1.f, _, 3.f ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.variable("data")
            .unwrap()
            .attribute("units")
            .unwrap()
            .value,
        NcAttrValue::Chars("K".into())
    );
    let vals: Vec<f32> = nc
        .read_variable::<f32>("data")
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(vals, vec![1.0, -99.0, 3.0]);
}

#[test]
fn identifier_escaping_roundtrips_digits_keywords_and_special_chars() {
    let mut builder = netcdf_writer::NcFileBuilder::new();
    let d1 = builder.add_dimension("123dim", 2).unwrap();
    let v_digit = builder.add_variable::<i32>("123var", &[d1]).unwrap();
    let v_data = builder.add_variable::<i32>("data", &[d1]).unwrap();
    let v_amp = builder.add_variable::<i32>("a&b", &[d1]).unwrap();
    let v_star = builder.add_variable::<i32>("a*b", &[d1]).unwrap();
    let v_bracket = builder.add_variable::<i32>("a[0]", &[d1]).unwrap();
    builder.write_variable(v_digit, &[1, 2]).unwrap();
    builder.write_variable(v_data, &[3, 4]).unwrap();
    builder.write_variable(v_amp, &[5, 6]).unwrap();
    builder.write_variable(v_star, &[7, 8]).unwrap();
    builder.write_variable(v_bracket, &[9, 10]).unwrap();

    let (_, raw_bytes) = builder
        .to_vec(netcdf_writer::NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .unwrap();
    let nc = NcFile::from_bytes(&raw_bytes).unwrap();
    let dumped = dump_to_string(
        &nc,
        &DumpOptions {
            dataset_name: Some("group".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(dumped.contains("netcdf \\group {"));
    assert!(dumped.contains("\\123dim = 2 ;"));
    assert!(dumped.contains("int \\123var(\\123dim) ;"));
    assert!(dumped.contains("int \\data(\\123dim) ;"));
    assert!(dumped.contains("a\\&b"));
    assert!(dumped.contains("a\\*b"));
    assert!(dumped.contains("a\\[0\\]"));

    let (_, rt_bytes) = compile_cdl_to_bytes(&dumped, Some(NcWriteFormat::Classic)).unwrap();
    let nc_rt = NcFile::from_bytes(&rt_bytes).unwrap();
    for (name, expected) in [
        ("123var", vec![1i32, 2]),
        ("data", vec![3, 4]),
        ("a&b", vec![5, 6]),
        ("a*b", vec![7, 8]),
        ("a[0]", vec![9, 10]),
    ] {
        let got: Vec<i32> = nc_rt
            .read_variable::<i32>(name)
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(got, expected, "round-trip mismatch for {name:?}");
    }
}

#[test]
fn single_precision_float_literals_avoid_double_rounding() {
    let mid_lit = "1.0000000596046447753906250000000000000000000001";
    let expected_mid = mid_lit.parse::<f32>().unwrap();
    let double_rounded = (mid_lit.parse::<f64>().unwrap()) as f32;
    assert_ne!(
        expected_mid.to_bits(),
        double_rounded.to_bits(),
        "test literal must exhibit f64->f32 double rounding"
    );
    let subnormal_lit = "1.401298464324817e-45";
    let expected_sub = subnormal_lit.parse::<f32>().unwrap();
    assert_eq!(expected_sub.to_bits(), 1);

    let cdl = format!(
        r#"
netcdf f32_exact {{
dimensions:
  n = 4 ;
variables:
  float v(n) ;
    v:attr_suffixed = {mid_lit}f ;
    float v:attr_typed = {mid_lit} ;
data:
  v = {mid_lit}f, {mid_lit}, -{mid_lit}f, {subnormal_lit}f ;
}}
"#
    );
    let (_, bytes) = compile_cdl_to_bytes(&cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let got: Vec<f32> = nc.read_variable::<f32>("v").unwrap().into_iter().collect();
    assert_eq!(got[0].to_bits(), expected_mid.to_bits());
    assert_eq!(got[1].to_bits(), expected_mid.to_bits());
    assert_eq!(got[2].to_bits(), (-expected_mid).to_bits());
    assert_eq!(got[3].to_bits(), expected_sub.to_bits());
    match &nc
        .variable("v")
        .unwrap()
        .attribute("attr_suffixed")
        .unwrap()
        .value
    {
        NcAttrValue::Floats(vals) => assert_eq!(vals[0].to_bits(), expected_mid.to_bits()),
        other => panic!("unexpected attr_suffixed: {other:?}"),
    }
    match &nc
        .variable("v")
        .unwrap()
        .attribute("attr_typed")
        .unwrap()
        .value
    {
        NcAttrValue::Floats(vals) => assert_eq!(vals[0].to_bits(), expected_mid.to_bits()),
        other => panic!("unexpected attr_typed: {other:?}"),
    }
}

#[test]
#[cfg(feature = "netcdf4")]
fn storage_and_endianness_virtual_attributes_enforced() {
    // `_Storage = "compact"` is rejected explicitly.
    let compact = r#"
netcdf c {
dimensions:
  n = 2 ;
variables:
  int x(n) ;
    x:_Storage = "compact" ;
}
"#;
    assert!(compile_cdl_to_bytes(compact, Some(NcWriteFormat::Nc4)).is_err());

    // `_Storage = "contiguous"` conflicting with `_ChunkSizes` is rejected.
    let conflict = r#"
netcdf c {
dimensions:
  n = 4 ;
variables:
  int x(n) ;
    x:_Storage = "contiguous" ;
    x:_ChunkSizes = 2 ;
}
"#;
    assert!(compile_cdl_to_bytes(conflict, Some(NcWriteFormat::Nc4)).is_err());

    // `_Storage = "chunked"` without `_ChunkSizes` actually creates chunked storage.
    let chunked_auto = r#"
netcdf c {
dimensions:
  n = 8 ;
variables:
  int x(n) ;
    x:_Storage = "chunked" ;
    x:_Endianness = "little" ;
data:
  x = 1, 2, 3, 4, 5, 6, 7, 8 ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(chunked_auto, None).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let info = nc.variable_storage_info("x").unwrap();
    assert_eq!(info.layout, NcStorageLayout::Chunked);
    assert_eq!(info.endianness, Some(NcByteOrder::Little));

    // `_Endianness = "big"` on NC4 (little-endian writer) is rejected.
    let big_nc4 = r#"
netcdf c {
dimensions:
  n = 4 ;
variables:
  int x(n) ;
    x:_Storage = "contiguous" ;
    x:_Endianness = "big" ;
}
"#;
    assert!(compile_cdl_to_bytes(big_nc4, None).is_err());

    // `_Endianness = "little"` on Classic (big-endian format) is rejected; "big" and "native" succeed.
    let little_classic = r#"
netcdf c {
dimensions:
  n = 2 ;
variables:
  int x(n) ;
    x:_Endianness = "little" ;
}
"#;
    assert!(compile_cdl_to_bytes(little_classic, Some(NcWriteFormat::Classic)).is_err());

    let big_classic = r#"
netcdf c {
dimensions:
  n = 2 ;
variables:
  int x(n) ;
    x:_Endianness = "big" ;
data:
  x = 1, 2 ;
}
"#;
    assert!(compile_cdl_to_bytes(big_classic, Some(NcWriteFormat::Classic)).is_ok());

    let chunked_classic = r#"
netcdf c {
dimensions:
  n = 2 ;
variables:
  int x(n) ;
    x:_Storage = "chunked" ;
}
"#;
    assert!(compile_cdl_to_bytes(chunked_classic, Some(NcWriteFormat::Classic)).is_err());
}

#[test]
#[cfg(feature = "netcdf4")]
fn omitted_fixed_variables_prefill_primitives_and_udts() {
    let cdl = r#"
netcdf prefill_all {
types:
  byte enum flag_t {Off = 0, On = 1} ;
  compound rec_t {
    int id ;
    float val ;
  } ;
  int(*) seq_t ;
  opaque(3) raw_t ;
dimensions:
  r = 100 ;
  c = 50 ;
  n = 4 ;
variables:
  int grid(r, c) ;
    grid:_FillValue = -77 ;
  flag_t flags(n) ;
  rec_t recs(n) ;
  seq_t seqs(n) ;
  raw_t raws(n) ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Nc4)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let grid: Vec<i32> = nc
        .read_variable::<i32>("grid")
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(grid.len(), 5000);
    assert!(grid.iter().all(|&v| v == -77));

    assert_eq!(nc.read_variable_user_defined("flags").unwrap().len(), 4);
    assert_eq!(nc.read_variable_user_defined("recs").unwrap().len(), 4);
    assert_eq!(nc.read_variable_user_defined("seqs").unwrap().len(), 4);
    assert_eq!(nc.read_variable_user_defined("raws").unwrap().len(), 4);
}

#[test]
#[cfg(feature = "cf")]
fn cf_iso_time_masks_fill_and_missing_and_pads_negative_years() {
    let cdl = r#"
netcdf iso_edge {
dimensions:
  t = 4 ;
variables:
  double time(t) ;
    time:units = "days since 0000-01-01 00:00:00" ;
    time:calendar = "proleptic_gregorian" ;
    time:_FillValue = -999.0 ;
    time:missing_value = -888.0, -777.0 ;
data:
  time = -366.0, -999.0, -888.0, 0.0 ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();

    let dumped_cdl = dump_to_string(
        &nc,
        &DumpOptions {
            iso_times: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        dumped_cdl.contains("\"-0002-12-31\""),
        "expected sign-padded negative year, got:\n{dumped_cdl}"
    );
    assert!(
        dumped_cdl.contains("time = \"-0002-12-31\", _, _, \"0000-01-01\" ;"),
        "expected masked fill/missing entries, got:\n{dumped_cdl}"
    );

    let dumped_json = dump_to_string(
        &nc,
        &DumpOptions {
            format: DumpFormat::Json,
            iso_times: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        dumped_json.contains("[\"-0002-12-31\", null, null, \"0000-01-01\"]"),
        "unexpected JSON iso_times:\n{dumped_json}"
    );

    let dumped_ncml = dump_to_string(
        &nc,
        &DumpOptions {
            format: DumpFormat::Ncml,
            iso_times: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        dumped_ncml.contains("-0002-12-31|_|_|0000-01-01"),
        "unexpected NcML iso_times:\n{dumped_ncml}"
    );
}

#[test]
fn multidimensional_braced_primitive_literals_and_scalar_rejection() {
    let cdl = r#"
netcdf braced {
dimensions:
  r = 2 ;
  c = 2 ;
  w = 3 ;
variables:
  int mat(r, c) ;
  int mat2(r, c) ;
  char labels(r, w) ;
data:
  mat = {1, 2}, {3, 4} ;
  mat2 = {{5, 6}, {7, 8}} ;
  labels = {"ab", "cd"} ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.read_variable::<i32>("mat")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(
        nc.read_variable::<i32>("mat2")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![5, 6, 7, 8]
    );
    assert_eq!(
        nc.read_variable_as_strings("labels").unwrap(),
        vec!["ab".to_string(), "cd".to_string()]
    );

    let bad_scalar = "netcdf s {\nvariables:\n  int a;\ndata:\n  a = {1};\n}\n";
    let err = compile_cdl_to_bytes(bad_scalar, Some(NcWriteFormat::Classic)).unwrap_err();
    assert!(err.to_string().contains("scalar"));

    let bad_depth =
        "netcdf d {\ndimensions:\n  r = 2;\nvariables:\n  int a(r);\ndata:\n  a = {{1, 2}};\n}\n";
    let err2 = compile_cdl_to_bytes(bad_depth, Some(NcWriteFormat::Classic)).unwrap_err();
    assert!(err2.to_string().contains("nesting depth"));
}

#[test]
#[cfg(feature = "netcdf4")]
fn ncml_multi_string_separator_avoids_pipe_collision_and_streams_large_string_vars() {
    let mut builder = netcdf_writer::NcFileBuilder::new();
    let n_attr = builder.add_dimension("n", 3).unwrap();
    let big_r = builder.add_dimension("big_r", 1200).unwrap();
    let big_w = builder.add_dimension("big_w", 4).unwrap();
    let v_str = builder.add_string_variable("tags", &[n_attr]).unwrap();
    let v_char = builder
        .add_char_variable("ctags", &[n_attr, big_w])
        .unwrap();
    let v_big_str = builder.add_string_variable("big_tags", &[big_r]).unwrap();
    let v_big_char = builder
        .add_char_variable("big_char", &[big_r, big_w])
        .unwrap();
    builder
        .add_attribute(
            "pipe_attr",
            NcAttrValue::Strings(vec!["a|b".into(), "c,d".into(), "e&f".into()]),
        )
        .unwrap();
    builder
        .write_string_variable(v_str, &["x|y", "z,w", "p;q"])
        .unwrap();
    builder
        .write_char_variable_strings(v_char, &["a|b", "c|d", "e,f"])
        .unwrap();
    let big_strs: Vec<String> = (0..1200).map(|i| format!("s{i}")).collect();
    let big_chars: Vec<String> = (0..1200).map(|i| format!("{:04}", i % 10000)).collect();
    builder.write_string_variable(v_big_str, &big_strs).unwrap();
    builder
        .write_char_variable_strings(v_big_char, &big_chars)
        .unwrap();

    let (_, bytes) = builder
        .to_vec(netcdf_writer::NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let ncml = dump_to_string(
        &nc,
        &DumpOptions {
            format: DumpFormat::Ncml,
            ..Default::default()
        },
    )
    .unwrap();
    // `pipe_attr` contains `|`, `,`, `&`, so separator must avoid all of them (and `;`).
    let attr_line = ncml
        .lines()
        .find(|l| l.contains("name=\"pipe_attr\""))
        .expect("missing pipe_attr line");
    let sep = attr_line
        .split("separator=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    assert!(
        !matches!(sep, "|" | "," | "&" | ";"),
        "bad separator {sep:?}"
    );
    assert!(ncml.contains("big_tags") && ncml.contains("s1199"));
    assert!(ncml.contains("big_char") && ncml.contains("1199"));
    // Verify `tags` separator avoids `|`, `,`, and `;`.
    let tags_block = ncml.split("name=\"tags\"").nth(1).unwrap();
    let tags_sep = tags_block
        .split("separator=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    assert!(
        !matches!(tags_sep, "|" | "," | "&" | ";"),
        "bad tags separator {tags_sep:?}"
    );
}

#[test]
fn parser_typed_global_attrs_and_spaced_keyword_var_attrs() {
    let cdl = r#"
netcdf attrs_kw {
dimensions:
  x = 2;
variables:
  int data(x);
    data: units = "K";
  int group(x);
    group: units = "m";
int :ver = 2;
string :title = "hi";
data:
  data = 1, 2;
  group = 3, 4;
}
"#;
    let ast = parse_cdl(cdl).unwrap();
    assert_eq!(ast.root.attributes.len(), 2);
    assert_eq!(ast.root.attributes[0].name, "ver");
    assert!(ast.root.attributes[0].var_name.is_none());
    assert!(ast.root.attributes[0].explicit_type.is_some());
    assert_eq!(ast.root.attributes[1].name, "title");
    assert!(ast.root.attributes[1].var_name.is_none());
    assert!(ast.root.attributes[1].explicit_type.is_some());
    assert_eq!(ast.root.variables[0].attributes[0].name, "units");
    assert_eq!(ast.root.variables[1].attributes[0].name, "units");

    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Nc4)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.root_group().unwrap().attribute("ver").unwrap().value,
        NcAttrValue::Ints(vec![2])
    );
    assert_eq!(
        nc.root_group().unwrap().attribute("title").unwrap().value,
        NcAttrValue::Strings(vec!["hi".into()])
    );
    assert_eq!(
        nc.root_group()
            .unwrap()
            .variable("data")
            .unwrap()
            .attribute("units")
            .unwrap()
            .value,
        NcAttrValue::Chars("K".into())
    );
    assert_eq!(
        nc.root_group()
            .unwrap()
            .variable("group")
            .unwrap()
            .attribute("units")
            .unwrap()
            .value,
        NcAttrValue::Chars("m".into())
    );

    // Inline `data: units = 1, 2;` when `units` IS a declared variable must still parse as data.
    let inline_data = r#"
netcdf inline_d {
dimensions:
  x = 2;
variables:
  int data(x);
  int units(x);
data: units = 5, 6;
  data = 1, 2;
}
"#;
    let (_, bytes_d) = compile_cdl_to_bytes(inline_data, Some(NcWriteFormat::Classic)).unwrap();
    let nc_d = NcFile::from_bytes(&bytes_d).unwrap();
    assert_eq!(
        nc_d.read_variable_as_f64("units")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![5.0, 6.0]
    );
}

#[test]
fn compiler_char_mix_empty_data_and_non_numeric_fill() {
    let cdl = r#"
netcdf fill_and_char {
dimensions:
  r = 2;
  w = 4;
variables:
  int empty_v(r);
    empty_v:_FillValue = -99;
  char names_def(r, w);
  char names_fill(r, w);
    names_fill:_FillValue = "?";
  char c_mix(r);
    c_mix:_FillValue = "Z";
  char c_omitted(r);
    c_omitted:_FillValue = "Z";
data:
  empty_v = ;
  names_def = "ab", _ ;
  names_fill = "ab", _ ;
  c_mix = 'a', _ ;
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.read_variable::<i32>("empty_v")
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        vec![-99, -99]
    );
    assert_eq!(
        nc.read_variable_string_bytes("names_def").unwrap(),
        vec![b"ab\0\0".to_vec(), b"\0\0\0\0".to_vec()]
    );
    assert_eq!(
        nc.read_variable_string_bytes("names_fill").unwrap(),
        vec![b"ab\0\0".to_vec(), b"????".to_vec()]
    );
    assert_eq!(
        nc.read_variable_string_bytes("c_mix").unwrap(),
        vec![b"aZ".to_vec()]
    );
    assert_eq!(
        nc.read_variable_string_bytes("c_omitted").unwrap(),
        vec![b"ZZ".to_vec()]
    );
}

#[test]
#[cfg(feature = "netcdf4")]
fn compiler_nested_non_numeric_and_string_fill() {
    let cdl = r#"
netcdf nested_non_num {
types:
  byte enum Flag { OK = 0, BAD = 1 };
  opaque(2) Oq2;
  compound Pt {
    int x;
    float y;
  };
  int(*) IVlen;
  compound ArrRec {
    int a(2);
  };
dimensions:
  r = 2;
  c = 2;
variables:
  string s(r, c);
  string sf(r);
    sf:_FillValue = "NA";
  string sf_empty(r);
    sf_empty:_FillValue = "NA";
  Flag e(r, c);
  Oq2 o(r, c);
  Pt p(r, c);
  ArrRec a(r, c);
  IVlen vl(r, c);
data:
  s = {"a", "b"}, {"c", "d"};
  sf = "ok", _ ;
  sf_empty = ;
  e = {OK, BAD}, {BAD, OK};
  o = {0x0102, 0x0304}, {0x0506, 0x0708};
  p = {{1, 2.0f}, {3, 4.0f}}, {{5, 6.0f}, {7, 8.0f}};
  a = {{{1, 2}}, {{3, 4}}}, {{{5, 6}}, {{7, 8}}};
  vl = {{1, 2}, {3}}, {{4}, {}};
}
"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Nc4)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        nc.read_variable_as_strings("s").unwrap(),
        vec!["a", "b", "c", "d"]
    );
    assert_eq!(nc.read_variable_as_strings("sf").unwrap(), vec!["ok", "NA"]);
    assert_eq!(
        nc.read_variable_as_strings("sf_empty").unwrap(),
        vec!["NA", "NA"]
    );

    let e_vals = nc.read_variable_user_defined("e").unwrap();
    let members: Vec<Option<&str>> = e_vals
        .iter()
        .map(|v| match v {
            NcValue::Enum(ev) => ev.member.as_deref(),
            other => panic!("expected enum, got {other:?}"),
        })
        .collect();
    assert_eq!(
        members,
        vec![Some("OK"), Some("BAD"), Some("BAD"), Some("OK")]
    );

    let o_vals = nc.read_variable_user_defined("o").unwrap();
    let blobs: Vec<Vec<u8>> = o_vals
        .iter()
        .map(|v| match v {
            NcValue::Opaque(b) => b.clone(),
            other => panic!("expected opaque, got {other:?}"),
        })
        .collect();
    assert_eq!(
        blobs,
        vec![
            vec![0x01, 0x02],
            vec![0x03, 0x04],
            vec![0x05, 0x06],
            vec![0x07, 0x08]
        ]
    );

    let p_vals = nc.read_variable_user_defined("p").unwrap();
    let pts: Vec<(i32, f32)> = p_vals
        .iter()
        .map(|v| match v {
            NcValue::Compound(fields) => {
                let x = match fields[0].value {
                    NcValue::Int(i) => i,
                    ref other => panic!("expected int field, got {other:?}"),
                };
                let y = match fields[1].value {
                    NcValue::Float(f) => f,
                    ref other => panic!("expected float field, got {other:?}"),
                };
                (x, y)
            }
            other => panic!("expected compound, got {other:?}"),
        })
        .collect();
    assert_eq!(pts, vec![(1, 2.0), (3, 4.0), (5, 6.0), (7, 8.0)]);

    let a_vals = nc.read_variable_user_defined("a").unwrap();
    let arrs: Vec<Vec<i32>> = a_vals
        .iter()
        .map(|v| match v {
            NcValue::Compound(fields) => match &fields[0].value {
                NcValue::Array(av) => av
                    .values
                    .iter()
                    .map(|x| match x {
                        NcValue::Int(i) => *i,
                        other => panic!("expected int elem, got {other:?}"),
                    })
                    .collect(),
                other => panic!("expected array field, got {other:?}"),
            },
            other => panic!("expected compound, got {other:?}"),
        })
        .collect();
    assert_eq!(arrs, vec![vec![1, 2], vec![3, 4], vec![5, 6], vec![7, 8]]);

    let vl_vals = nc.read_variable_user_defined("vl").unwrap();
    let vlens: Vec<Vec<i32>> = vl_vals
        .iter()
        .map(|v| match v {
            NcValue::VLen(items) => items
                .iter()
                .map(|x| match x {
                    NcValue::Int(i) => *i,
                    other => panic!("expected int elem, got {other:?}"),
                })
                .collect(),
            other => panic!("expected vlen, got {other:?}"),
        })
        .collect();
    assert_eq!(vlens, vec![vec![1, 2], vec![3], vec![4], vec![]]);
}

#[test]
fn non_utf8_char_arrays_and_octal_escapes_roundtrip_without_inflation() {
    // 1. Raw non-UTF-8 bytes in NC_CHAR dump to octal escapes and recompile bit-for-bit.
    let cdl_ok =
        "netcdf t { dimensions: n = 2; w = 4; variables: char c(n, w); data: c = \"ABCD\", \"EF\"; }";
    let (_, mut classic_bytes) =
        compile_cdl_to_bytes(cdl_ok, Some(NcWriteFormat::Classic)).unwrap();
    let pos1 = classic_bytes.windows(4).position(|w| w == b"ABCD").unwrap();
    classic_bytes[pos1..pos1 + 4].copy_from_slice(&[0x80, 0x81, 0xfe, 0xff]);
    let pos2 = classic_bytes.windows(2).position(|w| w == b"EF").unwrap();
    classic_bytes[pos2..pos2 + 2].copy_from_slice(&[b'x', 0xe9]);

    let nc = NcFile::from_bytes(&classic_bytes).unwrap();
    let dumped = dump_to_string(&nc, &DumpOptions::default()).unwrap();
    assert!(
        dumped.contains(r#""\200\201\376\377""#),
        "expected octal escapes, got:\n{dumped}"
    );
    assert!(
        dumped.contains(r#""x\351""#),
        "expected octal escape for 0xe9, got:\n{dumped}"
    );

    let (_, recompiled) = compile_cdl_to_bytes(&dumped, Some(NcWriteFormat::Classic)).unwrap();
    let nc_rt = NcFile::from_bytes(&recompiled).unwrap();
    assert_eq!(
        nc_rt.read_variable_string_bytes("c").unwrap(),
        vec![vec![0x80, 0x81, 0xfe, 0xff], vec![b'x', 0xe9, 0, 0]]
    );

    // 2. Direct octal/hex escapes in CDL compile directly to raw NC_CHAR bytes.
    let cdl_octal = r#"netcdf oct {
dimensions:
  n = 1;
  w = 2;
variables:
  char c(n, w);
data:
  c = "\200\201";
}"#;
    let (_, oct_bytes) = compile_cdl_to_bytes(cdl_octal, Some(NcWriteFormat::Classic)).unwrap();
    let nc_oct = NcFile::from_bytes(&oct_bytes).unwrap();
    assert_eq!(
        nc_oct.read_variable_string_bytes("c").unwrap(),
        vec![vec![0x80, 0x81]]
    );

    // 3. Valid UTF-8 NC_CHAR strings still round-trip cleanly without breaking.
    let cdl_utf8 =
        "netcdf u { dimensions: n = 1; w = 6; variables: char c(n, w); data: c = \"café\"; }";
    let (_, u_bytes) = compile_cdl_to_bytes(cdl_utf8, Some(NcWriteFormat::Classic)).unwrap();
    let u_nc = NcFile::from_bytes(&u_bytes).unwrap();
    let u_dumped = dump_to_string(&u_nc, &DumpOptions::default()).unwrap();
    assert!(u_dumped.contains("\"café\""), "got:\n{u_dumped}");
    let (_, u_rt) = compile_cdl_to_bytes(&u_dumped, Some(NcWriteFormat::Classic)).unwrap();
    let u_nc_rt = NcFile::from_bytes(&u_rt).unwrap();
    assert_eq!(
        u_nc_rt.read_variable_string_bytes("c").unwrap(),
        vec![b"caf\xc3\xa9\0".to_vec()]
    );

    // 4. NetCDF-4 NC_STRING continues to reject non-UTF-8 byte literals.
    #[cfg(feature = "netcdf4")]
    {
        let bad_str_cdl =
            "netcdf s { dimensions: n = 1; variables: string s(n); data: s = \"\\200\\201\"; }";
        assert!(compile_cdl_to_bytes(bad_str_cdl, Some(NcWriteFormat::Nc4)).is_err());
    }
}

#[test]
fn non_utf8_nc_char_attributes_roundtrip_without_byte_doubling() {
    let cdl = r#"netcdf raw_attrs {
dimensions:
  n = 1;
variables:
  int v(n);
    v:raw_v = "\200\201";
    v:latin_v = "\351";
    v:char_lit = '\351';
  :raw_g = "\200\201";
  char :latin_g = "\351";
data:
  v = 7;
}"#;
    let formats = [
        NcWriteFormat::Classic,
        #[cfg(feature = "netcdf4")]
        NcWriteFormat::Nc4,
    ];
    for fmt in formats {
        let (_, bytes) = compile_cdl_to_bytes(cdl, Some(fmt)).unwrap();
        let nc = NcFile::from_bytes(&bytes).unwrap();
        assert_eq!(
            nc.global_attribute_meta("raw_g")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0x80, 0x81][..]),
            "{fmt:?}: global raw_g must preserve exact 2 bytes"
        );
        assert_eq!(
            nc.global_attribute_meta("latin_g")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0xE9][..]),
            "{fmt:?}: global latin_g must preserve single 0xE9 byte"
        );
        assert_eq!(
            nc.variable_attribute_meta("v", "raw_v")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0x80, 0x81][..]),
            "{fmt:?}: var raw_v must preserve exact 2 bytes"
        );
        assert_eq!(
            nc.variable_attribute_meta("v", "latin_v")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0xE9][..]),
            "{fmt:?}: var latin_v must preserve single 0xE9 byte"
        );
        assert_eq!(
            nc.variable_attribute_meta("v", "char_lit")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0xE9][..]),
            "{fmt:?}: var char_lit must preserve single 0xE9 byte"
        );

        let dumped = dump_to_string(&nc, &DumpOptions::default()).unwrap();
        assert!(dumped.contains(r#":raw_g = "\200\201""#), "got:\n{dumped}");
        assert!(dumped.contains(r#":latin_g = "\351""#), "got:\n{dumped}");
        assert!(dumped.contains(r#"v:raw_v = "\200\201""#), "got:\n{dumped}");
        assert!(dumped.contains(r#"v:latin_v = "\351""#), "got:\n{dumped}");
        assert!(dumped.contains(r#"v:char_lit = "\351""#), "got:\n{dumped}");

        let (_, rt_bytes) = compile_cdl_to_bytes(&dumped, Some(fmt)).unwrap();
        let nc_rt = NcFile::from_bytes(&rt_bytes).unwrap();
        assert_eq!(
            nc_rt
                .global_attribute_meta("raw_g")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0x80, 0x81][..])
        );
        assert_eq!(
            nc_rt
                .global_attribute_meta("latin_g")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0xE9][..])
        );
        assert_eq!(
            nc_rt
                .variable_attribute_meta("v", "latin_v")
                .unwrap()
                .unwrap()
                .raw_bytes
                .as_deref(),
            Some(&[0xE9][..])
        );
    }
}

#[test]
fn cdl_omitted_and_short_unlimited_variables_pad_to_max_records() {
    let cdl = r#"netcdf unlim_pad {
dimensions:
  time = UNLIMITED ;
  slen = 6 ;
variables:
  double time(time) ;
  float temp(time) ;
  float short_v(time) ;
  char label(time, slen) ;
data:
  time = 1, 2, 3 ;
  short_v = 10 ;
  label = "row0" ;
}"#;
    let formats = [
        NcWriteFormat::Classic,
        #[cfg(feature = "netcdf4")]
        NcWriteFormat::Nc4,
    ];
    for fmt in formats {
        let (_, bytes) = compile_cdl_to_bytes(cdl, Some(fmt)).unwrap();
        let nc = NcFile::from_bytes(&bytes).unwrap();
        assert_eq!(nc.dimension("time").unwrap().size, 3);
        assert_eq!(
            nc.read_variable::<f64>("time")
                .unwrap()
                .as_slice_memory_order()
                .unwrap(),
            &[1.0, 2.0, 3.0]
        );
        let temp = nc
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice_memory_order()
            .unwrap()
            .to_vec();
        assert_eq!(temp.len(), 3);
        assert!(temp.iter().all(|&v| v == netcdf_core::NC_FILL_FLOAT));
        let short_v = nc
            .read_variable::<f32>("short_v")
            .unwrap()
            .as_slice_memory_order()
            .unwrap()
            .to_vec();
        assert_eq!(
            short_v,
            vec![10.0, netcdf_core::NC_FILL_FLOAT, netcdf_core::NC_FILL_FLOAT]
        );
        assert_eq!(
            nc.read_variable_string_bytes("label").unwrap(),
            vec![b"row0\0\0".to_vec(), vec![0; 6], vec![0; 6]]
        );
    }
}

#[test]
fn cdl_dump_nc_char_index_comments_advance_by_row() {
    let cdl = r#"netcdf char_idx {
dimensions:
  n = 3 ;
  m = 2 ;
  slen = 8 ;
variables:
  char label(n, slen) ;
  char text(slen) ;
  char grid(m, n, slen) ;
data:
  label = "alpha", "beta", "gamma" ;
  text = "hello" ;
  grid = "a", "b", "c", "d", "e", "f" ;
}"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();

    let full_c = dump_to_string(
        &nc,
        &DumpOptions {
            full_annotation: IndexStyle::C,
            ..Default::default()
        },
    )
    .unwrap();
    let full_c_data = full_c.split("data:").nth(1).unwrap();
    assert!(full_c_data.contains("// label(0,0)"), "got:\n{full_c_data}");
    assert!(full_c_data.contains("// label(1,0)"), "got:\n{full_c_data}");
    assert!(full_c_data.contains("// label(2,0)"), "got:\n{full_c_data}");
    assert!(full_c_data.contains("// text(0)"), "got:\n{full_c_data}");
    assert!(
        full_c_data.contains("// grid(0,0,0)") && full_c_data.contains("// grid(1,2,0)"),
        "got:\n{full_c_data}"
    );

    let full_f = dump_to_string(
        &nc,
        &DumpOptions {
            full_annotation: IndexStyle::Fortran,
            ..Default::default()
        },
    )
    .unwrap();
    let full_f_data = full_f.split("data:").nth(1).unwrap();
    assert!(full_f_data.contains("// label(1,1)"), "got:\n{full_f_data}");
    assert!(full_f_data.contains("// label(1,2)"), "got:\n{full_f_data}");
    assert!(full_f_data.contains("// label(1,3)"), "got:\n{full_f_data}");

    let brief_c = dump_to_string(
        &nc,
        &DumpOptions {
            variables: Some(vec!["label".into()]),
            line_length: 20,
            brief_annotation: IndexStyle::C,
            ..Default::default()
        },
    )
    .unwrap();
    let brief_c_data = brief_c.split("data:").nth(1).unwrap();
    assert!(
        brief_c_data.contains("// label(0,0)")
            && brief_c_data.contains("// label(1,0)")
            && !brief_c_data.contains("label(0,1)"),
        "got:\n{brief_c_data}"
    );
}

#[test]
#[cfg(feature = "netcdf4")]
fn cdl_compiles_braced_compound_with_2d_array_fields() {
    let cdl = r#"netcdf compound_2d {
types:
  compound cell_t {
    int m(2, 2) ;
  } ;
dimensions:
  n = 2 ;
  r = 2 ;
  c = 2 ;
variables:
  cell_t grid(n) ;
  cell_t grid2d(r, c) ;
  cell_t grid_nested(n) ;
data:
  grid = {{{1,2,3,4}}, {{5,6,7,8}}} ;
  grid2d = {{{{1,2,3,4}}, {{5,6,7,8}}}, {{{9,10,11,12}}, {{13,14,15,16}}}} ;
  grid_nested = {{{{1,2},{3,4}}}, {{{5,6},{7,8}}}} ;
}"#;
    let (_, bytes) = compile_cdl_to_bytes(cdl, Some(NcWriteFormat::Nc4)).unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();

    let extract_cells = |var_name: &str| -> Vec<Vec<i32>> {
        nc.read_variable_user_defined(var_name)
            .unwrap()
            .into_iter()
            .map(|v| match v {
                NcValue::Compound(fields) => match &fields[0].value {
                    NcValue::Array(av) => av
                        .values
                        .iter()
                        .map(|x| match x {
                            NcValue::Int(i) => *i,
                            other => panic!("expected int, got {other:?}"),
                        })
                        .collect(),
                    other => panic!("expected array, got {other:?}"),
                },
                other => panic!("expected compound, got {other:?}"),
            })
            .collect()
    };

    assert_eq!(
        extract_cells("grid"),
        vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]
    );
    assert_eq!(
        extract_cells("grid2d"),
        vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
            vec![9, 10, 11, 12],
            vec![13, 14, 15, 16]
        ]
    );
    assert_eq!(
        extract_cells("grid_nested"),
        vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]
    );
}

#[test]
fn cdl_1d_unlimited_char_variable_preserves_full_string_and_nofill_unlimited_skips_prefill() {
    // 1. 1-D unlimited char variable `label(time)` with 5-byte string must not be truncated/overwritten.
    let cdl_1d_char = r#"netcdf char_1d_unlim {
dimensions:
  time = UNLIMITED ;
variables:
  int time(time) ;
  char label(time) ;
data:
  time = 1, 2, 3, 4, 5 ;
  label = "hello" ;
}"#;
    let formats = [
        NcWriteFormat::Classic,
        #[cfg(feature = "netcdf4")]
        NcWriteFormat::Nc4,
    ];
    for fmt in formats {
        let (_, bytes) = compile_cdl_to_bytes(cdl_1d_char, Some(fmt)).unwrap();
        let nc = NcFile::from_bytes(&bytes).unwrap();
        assert_eq!(nc.dimension("time").unwrap().size, 5);
        assert_eq!(
            nc.read_variable_string_bytes("label").unwrap(),
            vec![b"hello".to_vec()]
        );
    }

    // 2. Omitted unlimited variable with `_NoFill = "true"` stays unallocated in NC4
    //    and remains valid (zero-padded without NC_FILL_FLOAT) in Classic.
    let cdl_nofill = r#"netcdf unlim_nofill {
dimensions:
  time = UNLIMITED ;
variables:
  int time(time) ;
  float skipped(time) ;
    skipped:_NoFill = "true" ;
data:
  time = 1, 2, 3 ;
}"#;
    let (_, classic_bytes) =
        compile_cdl_to_bytes(cdl_nofill, Some(NcWriteFormat::Classic)).unwrap();
    let nc_classic = NcFile::from_bytes(&classic_bytes).unwrap();
    assert_eq!(nc_classic.dimension("time").unwrap().size, 3);
    assert_eq!(
        nc_classic
            .read_variable::<f32>("skipped")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[0.0_f32, 0.0, 0.0]
    );

    #[cfg(feature = "netcdf4")]
    {
        let (_, nc4_bytes) = compile_cdl_to_bytes(cdl_nofill, Some(NcWriteFormat::Nc4)).unwrap();
        let nc4 = NcFile::from_bytes(&nc4_bytes).unwrap();
        assert_eq!(nc4.dimension("time").unwrap().size, 3);
        let info = nc4.variable_storage_info("skipped").unwrap();
        assert!(info.no_fill, "expected no_fill on NC4 skipped variable");
        assert_eq!(
            nc4.read_variable::<f32>("skipped")
                .unwrap()
                .as_slice_memory_order()
                .unwrap(),
            &[0.0_f32, 0.0, 0.0]
        );
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn cdl_dump_and_compile_preserves_string_and_user_defined_attributes() {
    use netcdf_core::{
        NcArrayValue, NcCompoundField, NcCompoundValueField, NcEnumMember, NcEnumValue,
        NcIntegerValue, NcType,
    };
    use netcdf_writer::{NcFileBuilder, NcWriteOptions};

    let enum_ty = NcType::Enum {
        base: Box::new(NcType::Byte),
        members: vec![
            NcEnumMember {
                name: "OFF".into(),
                value: NcIntegerValue::I8(0),
            },
            NcEnumMember {
                name: "ON".into(),
                value: NcIntegerValue::I8(1),
            },
        ],
    };
    let opaque_ty = NcType::Opaque {
        size: 3,
        tag: "tag_opaque".into(),
    };
    let inner_compound_ty = NcType::Compound {
        size: 5,
        fields: vec![
            NcCompoundField {
                name: "id".into(),
                offset: 0,
                dtype: NcType::Int,
            },
            NcCompoundField {
                name: "code".into(),
                offset: 4,
                dtype: enum_ty.clone(),
            },
        ],
    };
    let compound_ty = NcType::Compound {
        size: 10,
        fields: vec![NcCompoundField {
            name: "pts".into(),
            offset: 0,
            dtype: NcType::Array {
                base: Box::new(inner_compound_ty.clone()),
                dims: vec![2],
            },
        }],
    };

    let enum_val = NcValue::Enum(NcEnumValue {
        value: NcIntegerValue::I8(1),
        member: Some("ON".into()),
    });
    let enum_off_val = NcValue::Enum(NcEnumValue {
        value: NcIntegerValue::I8(0),
        member: Some("OFF".into()),
    });
    let opaque_val = NcValue::Opaque(vec![0xDE, 0xAD, 0xBE]);
    let compound_val = NcValue::Compound(vec![NcCompoundValueField {
        name: "pts".into(),
        value: NcValue::Array(NcArrayValue {
            dims: vec![2],
            values: vec![
                NcValue::Compound(vec![
                    NcCompoundValueField {
                        name: "id".into(),
                        value: NcValue::Int(42),
                    },
                    NcCompoundValueField {
                        name: "code".into(),
                        value: enum_val.clone(),
                    },
                ]),
                NcValue::Compound(vec![
                    NcCompoundValueField {
                        name: "id".into(),
                        value: NcValue::Int(7),
                    },
                    NcCompoundValueField {
                        name: "code".into(),
                        value: enum_off_val,
                    },
                ]),
            ],
        }),
    }]);

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 2).unwrap();
    let v = b.add_variable::<i32>("vals", &[x]).unwrap();
    b.write_variable_native(v, &[10_i32, 20]).unwrap();
    b.add_attribute("title", NcAttrValue::Strings(vec!["hello".into()]))
        .unwrap();
    b.add_attribute(
        "mode",
        NcAttrValue::UserDefined {
            dtype: enum_ty.clone(),
            values: vec![enum_val.clone()],
        },
    )
    .unwrap();
    b.add_attribute(
        "sig",
        NcAttrValue::UserDefined {
            dtype: opaque_ty.clone(),
            values: vec![opaque_val.clone()],
        },
    )
    .unwrap();
    b.add_attribute(
        "meta",
        NcAttrValue::UserDefined {
            dtype: compound_ty.clone(),
            values: vec![compound_val.clone()],
        },
    )
    .unwrap();
    b.add_variable_attribute(v, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    b.add_variable_attribute(v, "note", NcAttrValue::Strings(vec!["vnote".into()]))
        .unwrap();
    b.add_variable_attribute(
        v,
        "vmode",
        NcAttrValue::UserDefined {
            dtype: enum_ty.clone(),
            values: vec![enum_val.clone()],
        },
    )
    .unwrap();

    let (_, bytes) = b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    let nc = NcFile::from_bytes(&bytes).unwrap();
    let dumped = dump_to_string(&nc, &DumpOptions::default()).unwrap();

    assert!(dumped.contains("\tstring :title = \"hello\" ;"), "{dumped}");
    assert!(
        dumped.contains("\tstring vals:note = \"vnote\" ;"),
        "{dumped}"
    );
    assert!(dumped.contains("\tvals:units = \"K\" ;"), "{dumped}");
    assert!(dumped.contains("code_enum :mode = ON ;"), "{dumped}");
    assert!(dumped.contains("sig_opaque :sig = 0XDEADBE ;"), "{dumped}");
    assert!(
        dumped.contains("meta_t :meta = {{{42, ON}, {7, OFF}}} ;"),
        "{dumped}"
    );
    assert!(dumped.contains("code_enum vals:vmode = ON ;"), "{dumped}");

    let (_, recompiled_bytes) = compile_cdl_to_bytes(&dumped, Some(NcWriteFormat::Nc4)).unwrap();
    let rt = NcFile::from_bytes(&recompiled_bytes).unwrap();
    let root = rt.root_group().unwrap();
    assert_eq!(
        root.attribute("title").unwrap().value,
        NcAttrValue::Strings(vec!["hello".into()])
    );
    assert_eq!(
        root.variable("vals")
            .unwrap()
            .attribute("units")
            .unwrap()
            .value,
        NcAttrValue::Chars("K".into())
    );
    assert_eq!(
        root.variable("vals")
            .unwrap()
            .attribute("note")
            .unwrap()
            .value,
        NcAttrValue::Strings(vec!["vnote".into()])
    );
    assert_eq!(
        root.attribute("mode").unwrap().value,
        NcAttrValue::Bytes(vec![1])
    );
    assert_eq!(
        rt.global_attribute_meta("mode").unwrap().unwrap().raw_type,
        Some(enum_ty.clone())
    );
    assert!(matches!(
        &root.attribute("sig").unwrap().value,
        NcAttrValue::UserDefined { values, .. } if values == &[opaque_val]
    ));
    assert!(matches!(
        &root.attribute("meta").unwrap().value,
        NcAttrValue::UserDefined { values, .. } if values == &[compound_val]
    ));
    assert_eq!(
        root.variable("vals")
            .unwrap()
            .attribute("vmode")
            .unwrap()
            .value,
        NcAttrValue::Bytes(vec![1])
    );
    assert_eq!(
        rt.variable_attribute_meta("vals", "vmode")
            .unwrap()
            .unwrap()
            .raw_type,
        Some(enum_ty)
    );
    assert_eq!(
        dump_to_string(&rt, &DumpOptions::default()).unwrap(),
        dumped
    );
}

#[test]
fn compile_cdl_to_file_exclusive_rejects_existing_without_clobbering() {
    use netcdf_cdl::compile_cdl_to_file_exclusive;

    let dir = tempfile::tempdir().unwrap();
    let existing = dir.path().join("existing.nc");
    std::fs::write(&existing, b"keep-cdl-target").unwrap();

    let cdl = "netcdf excl { dimensions: x = 2; variables: int v(x); data: v = 1, 2; }";
    let err =
        compile_cdl_to_file_exclusive(cdl, &existing, Some(NcWriteFormat::Classic)).unwrap_err();
    assert!(matches!(
        err,
        CdlError::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::AlreadyExists
    ));
    assert_eq!(std::fs::read(&existing).unwrap(), b"keep-cdl-target");

    let fresh = dir.path().join("fresh.nc");
    compile_cdl_to_file_exclusive(cdl, &fresh, Some(NcWriteFormat::Classic)).unwrap();
    let nc = NcFile::open(&fresh).unwrap();
    assert_eq!(
        nc.read_variable::<i32>("v").unwrap().as_slice().unwrap(),
        &[1, 2]
    );
}
