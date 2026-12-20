#![cfg(feature = "cf")]
//! Integration tests for CF-1.0..1.12 compliance linting, UDUNITS subset,
//! standard-name table XML parsing, SARIF/JSON formatting, and zero data reads.

use netcdf_reader::cf::lint::{
    lint_cf, parse_unit, units_compatible, CfVersion, LintOptions, Severity, StandardNameTable,
};
use netcdf_reader::NcFile;

fn pad4(buf: &mut Vec<u8>) {
    let rem = buf.len() % 4;
    if rem != 0 {
        buf.resize(buf.len() + (4 - rem), 0);
    }
}

fn push_name(buf: &mut Vec<u8>, name: &str) {
    buf.extend_from_slice(&(name.len() as u32).to_be_bytes());
    buf.extend_from_slice(name.as_bytes());
    pad4(buf);
}

enum CdfAttr {
    Chars(&'static str, &'static str),
    Double(&'static str, f64),
    Float(&'static str, f32),
    FloatVec(&'static str, Vec<f32>),
    Int(&'static str, Vec<i32>),
    Short(&'static str, i16),
    Bytes(&'static str, Vec<i8>),
}

struct CdfVar {
    name: &'static str,
    dim_ids: Vec<u32>,
    nc_type: u32,
    attrs: Vec<CdfAttr>,
    payload: Vec<u8>,
}

fn write_attrs(buf: &mut Vec<u8>, attrs: &[CdfAttr]) {
    if attrs.is_empty() {
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
        return;
    }
    buf.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
    buf.extend_from_slice(&(attrs.len() as u32).to_be_bytes());
    for attr in attrs {
        match attr {
            CdfAttr::Chars(name, val) => {
                push_name(buf, name);
                buf.extend_from_slice(&2u32.to_be_bytes());
                buf.extend_from_slice(&(val.len() as u32).to_be_bytes());
                buf.extend_from_slice(val.as_bytes());
                pad4(buf);
            }
            CdfAttr::Double(name, val) => {
                push_name(buf, name);
                buf.extend_from_slice(&6u32.to_be_bytes());
                buf.extend_from_slice(&1u32.to_be_bytes());
                buf.extend_from_slice(&val.to_be_bytes());
            }
            CdfAttr::Float(name, val) => {
                push_name(buf, name);
                buf.extend_from_slice(&5u32.to_be_bytes());
                buf.extend_from_slice(&1u32.to_be_bytes());
                buf.extend_from_slice(&val.to_be_bytes());
            }
            CdfAttr::FloatVec(name, vals) => {
                push_name(buf, name);
                buf.extend_from_slice(&5u32.to_be_bytes());
                buf.extend_from_slice(&(vals.len() as u32).to_be_bytes());
                for &v in vals {
                    buf.extend_from_slice(&v.to_be_bytes());
                }
            }
            CdfAttr::Int(name, vals) => {
                push_name(buf, name);
                buf.extend_from_slice(&4u32.to_be_bytes());
                buf.extend_from_slice(&(vals.len() as u32).to_be_bytes());
                for &v in vals {
                    buf.extend_from_slice(&v.to_be_bytes());
                }
            }
            CdfAttr::Short(name, val) => {
                push_name(buf, name);
                buf.extend_from_slice(&3u32.to_be_bytes());
                buf.extend_from_slice(&1u32.to_be_bytes());
                buf.extend_from_slice(&val.to_be_bytes());
                buf.extend_from_slice(&[0, 0]);
            }
            CdfAttr::Bytes(name, vals) => {
                push_name(buf, name);
                buf.extend_from_slice(&1u32.to_be_bytes());
                buf.extend_from_slice(&(vals.len() as u32).to_be_bytes());
                for &v in vals {
                    buf.push(v as u8);
                }
                pad4(buf);
            }
        }
    }
}

fn build_cdf1(dims: &[(&'static str, u32)], global_attrs: &[CdfAttr], vars: &[CdfVar]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CDF\x01");
    buf.extend_from_slice(&0u32.to_be_bytes());

    if dims.is_empty() {
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
    } else {
        buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_be_bytes());
        for &(name, size) in dims {
            push_name(&mut buf, name);
            buf.extend_from_slice(&size.to_be_bytes());
        }
    }

    write_attrs(&mut buf, global_attrs);

    let mut begin_positions = Vec::new();
    let mut vsize_list = Vec::new();
    buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
    buf.extend_from_slice(&(vars.len() as u32).to_be_bytes());
    for v in vars {
        push_name(&mut buf, v.name);
        buf.extend_from_slice(&(v.dim_ids.len() as u32).to_be_bytes());
        for &id in &v.dim_ids {
            buf.extend_from_slice(&id.to_be_bytes());
        }
        write_attrs(&mut buf, &v.attrs);
        buf.extend_from_slice(&v.nc_type.to_be_bytes());
        let padded_len = (v.payload.len() + 3) & !3;
        buf.extend_from_slice(&(padded_len as u32).to_be_bytes());
        vsize_list.push(padded_len);
        begin_positions.push(buf.len());
        buf.extend_from_slice(&0u32.to_be_bytes());
    }

    for (idx, v) in vars.iter().enumerate() {
        let offset = buf.len();
        buf.extend_from_slice(&v.payload);
        buf.resize(offset + vsize_list[idx], 0);
        let pos = begin_positions[idx];
        buf[pos..pos + 4].copy_from_slice(&(offset as u32).to_be_bytes());
    }
    buf
}

fn f64_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

#[test]
fn valid_cf112_dataset_has_zero_errors_and_warnings() {
    let raw = build_cdf1(
        &[("time", 2), ("lat", 2), ("nv", 2)],
        &[
            CdfAttr::Chars("Conventions", "CF-1.12"),
            CdfAttr::Chars("title", "Sample CF-1.12 dataset"),
            CdfAttr::Chars("institution", "Example Lab"),
            CdfAttr::Chars("source", "Synthetic"),
            CdfAttr::Chars("history", "created in test"),
            CdfAttr::Chars("references", "none"),
            CdfAttr::Chars("comment", "clean fixture"),
        ],
        &[
            CdfVar {
                name: "time",
                dim_ids: vec![0],
                nc_type: 6,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "time"),
                    CdfAttr::Chars("units", "days since 2000-01-01 00:00:00"),
                    CdfAttr::Chars("calendar", "proleptic_gregorian"),
                    CdfAttr::Chars("axis", "T"),
                ],
                payload: f64_bytes(&[0.0, 1.0]),
            },
            CdfVar {
                name: "lat",
                dim_ids: vec![1],
                nc_type: 6,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "latitude"),
                    CdfAttr::Chars("units", "degrees_north"),
                    CdfAttr::Chars("bounds", "lat_bnds"),
                    CdfAttr::Chars("axis", "Y"),
                ],
                payload: f64_bytes(&[-10.0, 10.0]),
            },
            CdfVar {
                name: "lat_bnds",
                dim_ids: vec![1, 2],
                nc_type: 6,
                attrs: vec![],
                payload: f64_bytes(&[-20.0, 0.0, 0.0, 20.0]),
            },
            CdfVar {
                name: "tas",
                dim_ids: vec![0, 1],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "air_temperature"),
                    CdfAttr::Chars("units", "degC"),
                    CdfAttr::Float("_FillValue", -999.0),
                    CdfAttr::Chars("cell_methods", "time: mean"),
                ],
                payload: f32_bytes(&[15.0, 20.0, 16.0, 21.0]),
            },
        ],
    );
    let file = NcFile::from_bytes(&raw).unwrap();
    let report = lint_cf(&file, &LintOptions::default()).unwrap();
    assert_eq!(report.cf_version, CfVersion::CF_1_12);
    assert_eq!(report.error_count(), 0, "{}", report.to_text());
    assert_eq!(report.warning_count(), 0, "{}", report.to_text());
    assert!(report.is_clean(true));
    assert_eq!(report.exit_code(true), 0);
}

#[test]
fn detects_targeted_cf_violations_and_sarif_output() {
    let raw = build_cdf1(
        &[("lat", 3)],
        &[],
        &[
            CdfVar {
                name: "lat",
                dim_ids: vec![0],
                nc_type: 6,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "latitude"),
                    CdfAttr::Chars("units", "degrees_north"),
                    CdfAttr::Chars("bounds", "missing_lat_bnds"),
                ],
                payload: f64_bytes(&[0.0, 2.0, 1.0]),
            },
            CdfVar {
                name: "tas",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "air_temperature"),
                    CdfAttr::Chars("units", "m"),
                    CdfAttr::Double("_FillValue", -999.0),
                    CdfAttr::Chars("cell_methods", "time mean_without_colon"),
                    CdfAttr::Short("quantization_nsb", 8),
                    CdfAttr::Short("quantization_nsd", 3),
                ],
                payload: f32_bytes(&[280.0, 281.0, 282.0]),
            },
            CdfVar {
                name: "bad_unit",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::Chars("units", "furlongs_per_fortnight"),
                    CdfAttr::Chars("standard_name", "nonexistent_variable_name"),
                ],
                payload: f32_bytes(&[1.0, 2.0, 3.0]),
            },
            CdfVar {
                name: "qc",
                dim_ids: vec![0],
                nc_type: 4,
                attrs: vec![
                    CdfAttr::Int("flag_values", vec![0, 1]),
                    CdfAttr::Chars("flag_meanings", "only_one"),
                ],
                payload: i32_bytes(&[0, 1, 0]),
            },
        ],
    );
    let file = NcFile::from_bytes(&raw).unwrap();
    let opts = LintOptions {
        check_coord_monotonic: true,
        file_label: Some("synthetic.nc".to_string()),
        ..LintOptions::default()
    };
    let report = lint_cf(&file, &opts).unwrap();
    let ids: Vec<&str> = report
        .diagnostics
        .iter()
        .map(|d| d.rule_id.as_str())
        .collect();
    assert!(ids.contains(&"CF-CONV-001"), "{ids:?}");
    assert!(ids.contains(&"CF-BNDS-001"), "{ids:?}");
    assert!(ids.contains(&"CF-COORD-003"), "{ids:?}");
    assert!(ids.contains(&"CF-STDNAME-003"), "{ids:?}");
    assert!(ids.contains(&"CF-FILL-001"), "{ids:?}");
    assert!(ids.contains(&"CF-CELL-001"), "{ids:?}");
    assert!(ids.contains(&"CF-QUANT-001"), "{ids:?}");
    assert!(ids.contains(&"CF-UNIT-001"), "{ids:?}");
    assert!(ids.contains(&"CF-STDNAME-002"), "{ids:?}");
    assert!(ids.contains(&"CF-FLAG-001"), "{ids:?}");
    assert_eq!(report.exit_code(false), 1);

    let json = report.to_json();
    assert!(json.contains("\"rule_id\":\"CF-BNDS-001\""));
    assert!(json.contains("\"path\":\"/tas@_FillValue\""));

    let sarif = report.to_sarif();
    assert!(sarif.contains("\"version\":\"2.1.0\""));
    assert!(sarif.contains("sarif-2.1.0.json\""));
    assert!(sarif.contains("\"ruleId\":\"CF-STDNAME-003\""));
    assert!(sarif.contains("\"uri\":\"synthetic.nc\""));
}

#[test]
fn authoritative_xml_standard_name_table_and_aliases() {
    let xml = r#"
    <standard_name_table>
      <entry id="air_temperature">
        <canonical_units>K</canonical_units>
      </entry>
      <alias id="surface_air_temp_old">
        <entry_id>air_temperature</entry_id>
      </alias>
    </standard_name_table>"#;
    let table = StandardNameTable::from_xml(xml).unwrap();
    assert!(table.is_authoritative());
    assert_eq!(table.lookup("surface_air_temp_old"), Some("K"));

    let raw = build_cdf1(
        &[("x", 2)],
        &[CdfAttr::Chars("Conventions", "CF-1.12")],
        &[
            CdfVar {
                name: "a",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "surface_air_temp_old"),
                    CdfAttr::Chars("units", "K"),
                ],
                payload: f32_bytes(&[280.0, 281.0]),
            },
            CdfVar {
                name: "b",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![CdfAttr::Chars("standard_name", "unknown_name")],
                payload: f32_bytes(&[1.0, 2.0]),
            },
        ],
    );
    let file = NcFile::from_bytes(&raw).unwrap();
    let report = lint_cf(
        &file,
        &LintOptions {
            check_recommended_metadata: false,
            standard_name_table: Some(table),
            ..LintOptions::default()
        },
    )
    .unwrap();
    let unknown = report
        .diagnostics
        .iter()
        .find(|d| d.rule_id == "CF-STDNAME-002")
        .unwrap();
    assert_eq!(unknown.severity, Severity::Error);
    assert_eq!(unknown.location.variable.as_deref(), Some("b"));
}

#[test]
fn udunits_subset_dimensional_checks() {
    assert!(units_compatible("kg m-2 s-1", "kg/m^2/s").unwrap());
    assert!(units_compatible("W m-2", "J s-1 m-2").unwrap());
    assert!(units_compatible("hPa", "Pa").unwrap());
    assert!(units_compatible("degC", "K").unwrap());
    assert!(units_compatible("percent", "1").unwrap());
    assert!(!units_compatible("m s-1", "m s-2").unwrap());
    assert!(
        parse_unit("days since 1970-01-01 00:00:00")
            .unwrap()
            .is_time_epoch
    );
    assert!(parse_unit("bogus_unit").is_err());
}

#[cfg(feature = "netcdf4")]
#[test]
fn metadata_only_lint_reads_zero_bytes_from_data_payload() {
    use std::sync::{Arc, Mutex};

    use netcdf_reader::{BytesStorage, Storage, StorageBuffer};

    struct RecordingStorage {
        inner: BytesStorage,
        ranges: Arc<Mutex<Vec<(u64, usize)>>>,
    }

    impl Storage for RecordingStorage {
        fn len(&self) -> u64 {
            self.inner.len()
        }

        fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
            self.ranges.lock().unwrap().push((offset, len));
            self.inner.read_range(offset, len)
        }
    }

    let payload_len = 8192usize;
    let raw = build_cdf1(
        &[("x", payload_len as u32)],
        &[CdfAttr::Chars("Conventions", "CF-1.12")],
        &[CdfVar {
            name: "data",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![
                CdfAttr::Chars("standard_name", "air_temperature"),
                CdfAttr::Chars("units", "K"),
            ],
            payload: f64_bytes(&vec![280.0; payload_len]),
        }],
    );
    let data_start = (raw.len() - payload_len * 8) as u64;
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let storage = Arc::new(RecordingStorage {
        inner: BytesStorage::new(raw),
        ranges: Arc::clone(&ranges),
    });
    let file = NcFile::from_storage(storage).unwrap();
    let open_end = ranges
        .lock()
        .unwrap()
        .iter()
        .map(|&(off, len)| off.saturating_add(len as u64))
        .max()
        .unwrap_or(0);
    ranges.lock().unwrap().clear();
    let report = lint_cf(&file, &LintOptions::default()).unwrap();
    assert_eq!(report.error_count(), 0);
    assert!(
        ranges.lock().unwrap().is_empty(),
        "metadata-only lint must perform zero storage reads after open: {:?}",
        ranges.lock().unwrap()
    );
    // For a 64 KiB payload, open only reads the header window (far below file end).
    assert!(
        open_end < (data_start + (payload_len * 8) as u64),
        "expected open to skip bulk data payload, read up to {open_end}"
    );
}

#[test]
fn validates_flags_nan_ranges_quantization_version_scalar_bounds_units_and_xml() {
    let raw = build_cdf1(
        &[("x", 2), ("nv3", 3)],
        &[CdfAttr::Chars("Conventions", "CF-1.11")],
        &[
            CdfVar {
                name: "flag_no_meanings",
                dim_ids: vec![0],
                nc_type: 4,
                attrs: vec![CdfAttr::Int("flag_values", vec![1, 2])],
                payload: i32_bytes(&[1, 2]),
            },
            CdfVar {
                name: "flag_zero_mask",
                dim_ids: vec![0],
                nc_type: 4,
                attrs: vec![
                    CdfAttr::Int("flag_masks", vec![0, 2]),
                    CdfAttr::Chars("flag_meanings", "a b"),
                ],
                payload: i32_bytes(&[0, 2]),
            },
            CdfVar {
                name: "flag_float_mask",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::FloatVec("flag_masks", vec![1.0, 2.0]),
                    CdfAttr::Chars("flag_meanings", "a b"),
                ],
                payload: f32_bytes(&[1.0, 2.0]),
            },
            CdfVar {
                name: "nan_range",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![CdfAttr::FloatVec("valid_range", vec![f32::NAN, 10.0])],
                payload: f32_bytes(&[1.0, 2.0]),
            },
            CdfVar {
                name: "nan_minmax",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::Float("valid_min", f32::NAN),
                    CdfAttr::Float("valid_max", f32::NAN),
                ],
                payload: f32_bytes(&[1.0, 2.0]),
            },
            CdfVar {
                name: "quant_old_cf",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![CdfAttr::Int("quantization_nsb", vec![8])],
                payload: f32_bytes(&[1.0, 2.0]),
            },
            CdfVar {
                name: "scalar_coord",
                dim_ids: vec![],
                nc_type: 6,
                attrs: vec![
                    CdfAttr::Chars("units", "m"),
                    CdfAttr::Chars("bounds", "scalar_bnds"),
                ],
                payload: f64_bytes(&[1.0]),
            },
            CdfVar {
                name: "scalar_bnds",
                dim_ids: vec![1],
                nc_type: 6,
                attrs: vec![],
                payload: f64_bytes(&[0.0, 1.0, 2.0]),
            },
            CdfVar {
                name: "pressure_mb",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![
                    CdfAttr::Chars("standard_name", "air_pressure"),
                    CdfAttr::Chars("units", "mb"),
                ],
                payload: f32_bytes(&[1000.0, 1013.25]),
            },
            CdfVar {
                name: "bad_prefix",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![CdfAttr::Chars("units", "exbimeter")],
                payload: f32_bytes(&[1.0, 2.0]),
            },
        ],
    );
    let file = NcFile::from_bytes(&raw).unwrap();
    let report = lint_cf(&file, &LintOptions::default()).unwrap();
    let has = |rule: &str, var: &str| {
        report
            .diagnostics
            .iter()
            .any(|d| d.rule_id == rule && d.location.variable.as_deref() == Some(var))
    };
    assert!(has("CF-FLAG-001", "flag_no_meanings"));
    assert!(has("CF-FLAG-001", "flag_zero_mask"));
    assert!(has("CF-FLAG-001", "flag_float_mask"));
    assert!(has("CF-RANGE-001", "nan_range"));
    assert!(has("CF-RANGE-001", "nan_minmax"));
    assert!(has("CF-QUANT-002", "quant_old_cf"));
    assert!(has("CF-BNDS-002", "scalar_coord"));
    assert!(!has("CF-UNIT-001", "pressure_mb"));
    assert!(has("CF-UNIT-001", "bad_prefix"));

    let xml = "<standard_name_table>\
      <entry\tid=\"esc_name\"><canonical_units>&amp;lt;test&amp;gt;</canonical_units></entry>\
      <entry id=\"bare_name\"/>\
    </standard_name_table>";
    let table = StandardNameTable::from_xml(xml).unwrap();
    assert_eq!(table.lookup("esc_name"), Some("&lt;test&gt;"));
    assert_eq!(table.lookup("bare_name"), Some("1"));
}

#[test]
fn lint_unsigned_and_vector_valid_minmax() {
    let raw = build_cdf1(
        &[("x", 2)],
        &[CdfAttr::Chars("Conventions", "CF-1.12")],
        &[
            CdfVar {
                name: "uns_ok_range",
                dim_ids: vec![0],
                nc_type: 1, // NC_BYTE
                attrs: vec![
                    CdfAttr::Chars("_Unsigned", "true"),
                    CdfAttr::Bytes("valid_range", vec![0, -2]), // [0, 254]
                ],
                payload: vec![0, 10, 0, 0],
            },
            CdfVar {
                name: "uns_bad_range",
                dim_ids: vec![0],
                nc_type: 1, // NC_BYTE
                attrs: vec![
                    CdfAttr::Chars("_Unsigned", "true"),
                    CdfAttr::Bytes("valid_range", vec![-2, 0]), // [254, 0]
                ],
                payload: vec![0, 10, 0, 0],
            },
            CdfVar {
                name: "uns_ok_minmax",
                dim_ids: vec![0],
                nc_type: 1, // NC_BYTE
                attrs: vec![
                    CdfAttr::Chars("_Unsigned", "true"),
                    CdfAttr::Bytes("valid_min", vec![0]),
                    CdfAttr::Bytes("valid_max", vec![-2]), // 254
                ],
                payload: vec![0, 10, 0, 0],
            },
            CdfVar {
                name: "vec_vmin",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![CdfAttr::FloatVec("valid_min", vec![0.0, 5.0])],
                payload: f32_bytes(&[1.0, 2.0]),
            },
            CdfVar {
                name: "str_vmax",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![CdfAttr::Chars("valid_max", "10")],
                payload: f32_bytes(&[1.0, 2.0]),
            },
        ],
    );
    let file = NcFile::from_bytes(&raw).unwrap();
    let report = lint_cf(&file, &LintOptions::default()).unwrap();
    let has_range = |var: &str| {
        report
            .diagnostics
            .iter()
            .any(|d| d.rule_id == "CF-RANGE-001" && d.location.variable.as_deref() == Some(var))
    };
    assert!(!has_range("uns_ok_range"), "{:?}", report.diagnostics);
    assert!(has_range("uns_bad_range"), "{:?}", report.diagnostics);
    assert!(!has_range("uns_ok_minmax"), "{:?}", report.diagnostics);
    assert!(has_range("vec_vmin"), "{:?}", report.diagnostics);
    assert!(has_range("str_vmax"), "{:?}", report.diagnostics);
}
