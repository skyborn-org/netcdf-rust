//! Integration tests for the chunk-parallel schema and numerical diff engine.

use netcdf_reader::diff::{compare_files, DiffKind, DiffOptions, MismatchReason};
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
        }
    }
}

fn build_cdf_file(
    version: u8,
    dims: &[(&'static str, u32)],
    global_attrs: &[CdfAttr],
    vars: &[CdfVar],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&[b'C', b'D', b'F', version]);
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
    if vars.is_empty() {
        buf.extend_from_slice(&0u32.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes());
    } else {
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
            if version == 2 {
                buf.extend_from_slice(&0u64.to_be_bytes());
            } else {
                buf.extend_from_slice(&0u32.to_be_bytes());
            }
        }
    }

    for (idx, v) in vars.iter().enumerate() {
        let offset = buf.len();
        buf.extend_from_slice(&v.payload);
        buf.resize(offset + vsize_list[idx], 0);
        let pos = begin_positions[idx];
        if version == 2 {
            buf[pos..pos + 8].copy_from_slice(&(offset as u64).to_be_bytes());
        } else {
            buf[pos..pos + 4].copy_from_slice(&(offset as u32).to_be_bytes());
        }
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
fn identical_files_and_ignored_history_attr() {
    let data_l = build_cdf_file(
        1,
        &[("x", 4)],
        &[CdfAttr::Chars("history", "run A")],
        &[CdfVar {
            name: "temp",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![CdfAttr::Chars("units", "K")],
            payload: f64_bytes(&[280.0, 281.0, 282.0, 283.0]),
        }],
    );
    let data_r = build_cdf_file(
        2,
        &[("x", 4)],
        &[CdfAttr::Chars("history", "run B")],
        &[CdfVar {
            name: "temp",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![CdfAttr::Chars("units", "K")],
            payload: f64_bytes(&[280.0, 281.0, 282.0, 283.0]),
        }],
    );
    let left = NcFile::from_bytes(&data_l).unwrap();
    let right = NcFile::from_bytes(&data_r).unwrap();

    let strict = compare_files(&left, &right, &DiffOptions::default()).unwrap();
    assert!(!strict.identical);
    assert_eq!(strict.exit_code(), 1);
    assert!(strict
        .schema_diffs
        .iter()
        .any(|d| d.kind == DiffKind::FormatMismatch));
    assert!(strict
        .schema_diffs
        .iter()
        .any(|d| d.kind == DiffKind::AttrValueMismatch && d.path == "/@history"));

    let opts = DiffOptions {
        compare_format: false,
        ignore_attrs: vec!["hist*".to_string()],
        ..DiffOptions::default()
    };
    let clean = compare_files(&left, &right, &opts).unwrap();
    assert!(clean.identical);
    assert_eq!(clean.exit_code(), 0);
    assert!(clean.to_json().contains("\"identical\":true"));
}

#[test]
fn numeric_tolerance_ulp_and_summary_statistics() {
    let base = vec![1.0_f64, 2.0, 3.0, 4.0];
    let shifted = vec![1.0_f64, 2.0 + 1.0, 3.0 - 3.0, 4.0];
    let left_buf = build_cdf_file(
        1,
        &[("x", 4)],
        &[],
        &[CdfVar {
            name: "v",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![],
            payload: f64_bytes(&base),
        }],
    );
    let right_buf = build_cdf_file(
        1,
        &[("x", 4)],
        &[],
        &[CdfVar {
            name: "v",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![],
            payload: f64_bytes(&shifted),
        }],
    );
    let left = NcFile::from_bytes(&left_buf).unwrap();
    let right = NcFile::from_bytes(&right_buf).unwrap();

    let report = compare_files(&left, &right, &DiffOptions::default()).unwrap();
    assert!(!report.identical);
    let stats = &report.variable_diffs[0];
    assert_eq!(stats.n_compared, 4);
    assert_eq!(stats.n_differing, 2);
    assert_eq!(stats.min_diff, Some(-1.0));
    assert_eq!(stats.max_diff, Some(3.0));
    assert_eq!(stats.max_abs_diff, Some(3.0));
    assert_eq!(stats.mean_abs_diff, Some(1.0));
    assert!((stats.rmse.unwrap() - (10.0_f64 / 4.0).sqrt()).abs() < 1e-12);
    assert_eq!(stats.worst_index, Some(vec![2]));

    // ULP distance check on f32.
    let a = 1.0_f32;
    let b = f32::from_bits(a.to_bits() + 2);
    let l32 = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 1)],
        &[],
        &[CdfVar {
            name: "u",
            dim_ids: vec![0],
            nc_type: 5,
            attrs: vec![],
            payload: f32_bytes(&[a]),
        }],
    ))
    .unwrap();
    let r32 = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 1)],
        &[],
        &[CdfVar {
            name: "u",
            dim_ids: vec![0],
            nc_type: 5,
            attrs: vec![],
            payload: f32_bytes(&[b]),
        }],
    ))
    .unwrap();
    let tight_ulp = compare_files(
        &l32,
        &r32,
        &DiffOptions {
            max_ulp: Some(1),
            ..DiffOptions::default()
        },
    )
    .unwrap();
    assert!(!tight_ulp.identical);
    assert_eq!(tight_ulp.variable_diffs[0].max_ulp, Some(2));

    let pass_ulp = compare_files(
        &l32,
        &r32,
        &DiffOptions {
            max_ulp: Some(2),
            ..DiffOptions::default()
        },
    )
    .unwrap();
    assert!(pass_ulp.identical);
}

#[test]
fn nan_signed_zero_inf_and_fill_mask_parity() {
    let qnan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let qnan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    let left = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 5)],
        &[],
        &[CdfVar {
            name: "v",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![CdfAttr::Double("_FillValue", -999.0)],
            payload: f64_bytes(&[0.0, qnan1, f64::INFINITY, -999.0, 5.0]),
        }],
    ))
    .unwrap();
    let right = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 5)],
        &[],
        &[CdfVar {
            name: "v",
            dim_ids: vec![0],
            nc_type: 6,
            attrs: vec![CdfAttr::Double("_FillValue", -999.0)],
            payload: f64_bytes(&[-0.0, qnan2, f64::NEG_INFINITY, 1.0, qnan1]),
        }],
    ))
    .unwrap();

    let opts = DiffOptions {
        check_signed_zero: true,
        check_nan_payload: true,
        equal_nan: true,
        ..DiffOptions::default()
    };
    let report = compare_files(&left, &right, &opts).unwrap();
    let stats = &report.variable_diffs[0];
    assert_eq!(stats.n_differing, 5);
    assert_eq!(stats.n_fill_mismatch, 1);
    assert_eq!(stats.n_nan_mismatch, 2);
    assert_eq!(stats.n_inf_mismatch, 1);
    assert_eq!(stats.samples[0].reason, MismatchReason::SignedZero);
    assert_eq!(stats.samples[1].reason, MismatchReason::NaNPayload);
    assert_eq!(stats.samples[2].reason, MismatchReason::InfSign);
    assert_eq!(stats.samples[3].reason, MismatchReason::FillMask);
    assert_eq!(stats.samples[4].reason, MismatchReason::NaNVsFinite);
}

#[test]
fn early_exit_and_tiny_slab_budget_and_schema_mismatch() {
    let vals_l: Vec<f64> = (0..64).map(|i| i as f64).collect();
    let mut vals_r = vals_l.clone();
    vals_r[10] = 999.0;
    vals_r[50] = 888.0;

    let left = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 8), ("y", 8)],
        &[],
        &[CdfVar {
            name: "grid",
            dim_ids: vec![0, 1],
            nc_type: 6,
            attrs: vec![],
            payload: f64_bytes(&vals_l),
        }],
    ))
    .unwrap();
    let right = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 8), ("y", 8)],
        &[],
        &[CdfVar {
            name: "grid",
            dim_ids: vec![0, 1],
            nc_type: 6,
            attrs: vec![],
            payload: f64_bytes(&vals_r),
        }],
    ))
    .unwrap();

    let early = compare_files(
        &left,
        &right,
        &DiffOptions {
            max_diffs_per_var: Some(1),
            slab_budget_bytes: 64,
            ..DiffOptions::default()
        },
    )
    .unwrap();
    assert!(!early.identical);
    assert!(early.truncated);
    assert_eq!(early.variable_diffs[0].n_differing, 1);
    assert_eq!(early.variable_diffs[0].worst_index, Some(vec![1, 2]));

    // Incompatible rank and dtype should report structured schema diffs without panicking.
    let other_rank = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 4)],
        &[],
        &[CdfVar {
            name: "grid",
            dim_ids: vec![0],
            nc_type: 4,
            attrs: vec![],
            payload: i32_bytes(&[1, 2, 3, 4]),
        }],
    ))
    .unwrap();
    let mismatch = compare_files(&left, &other_rank, &DiffOptions::default()).unwrap();
    assert!(!mismatch.identical);
    assert!(mismatch
        .schema_diffs
        .iter()
        .any(|d| d.kind == DiffKind::VariableRankMismatch));
    assert!(mismatch
        .schema_diffs
        .iter()
        .any(|d| d.kind == DiffKind::VariableDtypeMismatch));
    assert!(mismatch.variable_diffs.is_empty());
}

#[test]
fn force_dtype_compare_and_char_comparison() {
    let left = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 3)],
        &[],
        &[
            CdfVar {
                name: "num",
                dim_ids: vec![0],
                nc_type: 4,
                attrs: vec![],
                payload: i32_bytes(&[1, 2, 3]),
            },
            CdfVar {
                name: "label",
                dim_ids: vec![0],
                nc_type: 2,
                attrs: vec![],
                payload: b"abc\0".to_vec(),
            },
        ],
    ))
    .unwrap();
    let right = NcFile::from_bytes(&build_cdf_file(
        1,
        &[("x", 3)],
        &[],
        &[
            CdfVar {
                name: "num",
                dim_ids: vec![0],
                nc_type: 5,
                attrs: vec![],
                payload: f32_bytes(&[1.0, 2.0, 3.0]),
            },
            CdfVar {
                name: "label",
                dim_ids: vec![0],
                nc_type: 2,
                attrs: vec![],
                payload: b"axc\0".to_vec(),
            },
        ],
    ))
    .unwrap();

    let report = compare_files(
        &left,
        &right,
        &DiffOptions {
            compare_metadata: false,
            force_dtype_compare: true,
            ..DiffOptions::default()
        },
    )
    .unwrap();
    assert!(!report.identical);
    let num = report
        .variable_diffs
        .iter()
        .find(|v| v.name == "num")
        .unwrap();
    assert_eq!(num.n_differing, 0);
    let lbl = report
        .variable_diffs
        .iter()
        .find(|v| v.name == "label")
        .unwrap();
    assert_eq!(lbl.n_differing, 1);
    assert_eq!(lbl.worst_index, Some(vec![1]));
}
