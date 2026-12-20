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
