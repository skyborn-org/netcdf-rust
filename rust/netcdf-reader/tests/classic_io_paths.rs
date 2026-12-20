use std::io::Write;

use netcdf_reader::{
    classic::ClassicFile, NcAttrValue, NcFile, NcFormat, NcOpenOptions, NcSliceInfo,
    NcSliceInfoElem, NcStorageMode,
};

fn pad4(len: usize) -> usize {
    (4 - (len % 4)) % 4
}

fn push_name(buf: &mut Vec<u8>, name: &str, cdf5: bool) {
    let b = name.as_bytes();
    if cdf5 {
        buf.extend_from_slice(&(b.len() as u64).to_be_bytes());
    } else {
        buf.extend_from_slice(&(b.len() as u32).to_be_bytes());
    }
    buf.extend_from_slice(b);
    buf.resize(buf.len() + pad4(b.len()), 0);
}

fn push_count(buf: &mut Vec<u8>, val: u64, cdf5: bool) {
    if cdf5 {
        buf.extend_from_slice(&val.to_be_bytes());
    } else {
        buf.extend_from_slice(&(val as u32).to_be_bytes());
    }
}

fn push_attr(buf: &mut Vec<u8>, name: &str, code: u32, nelems: u64, raw: &[u8], cdf5: bool) {
    push_name(buf, name, cdf5);
    buf.extend_from_slice(&code.to_be_bytes());
    push_count(buf, nelems, cdf5);
    buf.extend_from_slice(raw);
    buf.resize(buf.len() + pad4(raw.len()), 0);
}

/// Build a valid CDF-1, CDF-2, or CDF-5 byte vector containing:
/// - numeric global attributes (lengths crossing SIMD widths),
/// - a 3D non-record `f32` variable (`grid[z, y, x]`),
/// - a 2D non-record `char` variable (`labels[n, c]`),
/// - two interleaved record variables (`rec_f64[t, y, x]`, `rec_i16[t, k]`) with
///   non-4-byte-aligned trailing padding on `rec_i16`.
fn build_synthetic_classic(format: NcFormat, n_t: usize, n_y: usize, n_x: usize) -> Vec<u8> {
    let cdf5 = format == NcFormat::Cdf5;
    let offset64 = matches!(format, NcFormat::Offset64 | NcFormat::Cdf5);
    let magic = match format {
        NcFormat::Classic => b"CDF\x01",
        NcFormat::Offset64 => b"CDF\x02",
        NcFormat::Cdf5 => b"CDF\x05",
        _ => unreachable!(),
    };

    let n_z = 3usize;
    let n_k = 3usize; // 3 * 2 = 6 bytes -> padded to 8
    let label_n = 4usize;
    let label_c = 5usize;

    let mut hdr = Vec::new();
    hdr.extend_from_slice(magic);
    push_count(&mut hdr, n_t as u64, cdf5);

    // Dimensions: t (unlim), z, y, x, k, label_n, label_c
    let dims = [
        ("t", 0u64),
        ("z", n_z as u64),
        ("y", n_y as u64),
        ("x", n_x as u64),
        ("k", n_k as u64),
        ("ln", label_n as u64),
        ("lc", label_c as u64),
    ];
    hdr.extend_from_slice(&0x0000_000Au32.to_be_bytes());
    push_count(&mut hdr, dims.len() as u64, cdf5);
    for (name, len) in dims {
        push_name(&mut hdr, name, cdf5);
        push_count(&mut hdr, len, cdf5);
    }

    // Global numeric attributes exercising bulk BE decode.
    let attr_f64: Vec<f64> = (0..37).map(|i| i as f64 * 0.25 - 4.5).collect();
    let attr_i16: Vec<i16> = (0..33).map(|i| i as i16 * 3 - 20).collect();
    let attr_i32: Vec<i32> = (0..17).map(|i| i as i32 * 100 - 500).collect();
    let attr_f32: Vec<f32> = (0..19).map(|i| i as f32 * 1.5 - 3.0).collect();
    let attr_i8: Vec<i8> = (0..21).map(|i| (i as i8) - 10).collect();
    let attr_u8: Vec<u8> = (0..23).map(|i| i as u8).collect();

    let mut raw_f64 = Vec::new();
    for v in &attr_f64 {
        raw_f64.extend_from_slice(&v.to_be_bytes());
    }
    let mut raw_i16 = Vec::new();
    for v in &attr_i16 {
        raw_i16.extend_from_slice(&v.to_be_bytes());
    }
    let mut raw_i32 = Vec::new();
    for v in &attr_i32 {
        raw_i32.extend_from_slice(&v.to_be_bytes());
    }
    let mut raw_f32 = Vec::new();
    for v in &attr_f32 {
        raw_f32.extend_from_slice(&v.to_be_bytes());
    }
    let raw_i8: Vec<u8> = attr_i8.iter().map(|&v| v as u8).collect();

    let mut attr_count = 5u64;
    if cdf5 {
        attr_count += 4;
    }
    hdr.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
    push_count(&mut hdr, attr_count, cdf5);
    push_attr(&mut hdr, "a_i8", 1, attr_i8.len() as u64, &raw_i8, cdf5);
    push_attr(&mut hdr, "a_i16", 3, attr_i16.len() as u64, &raw_i16, cdf5);
    push_attr(&mut hdr, "a_i32", 4, attr_i32.len() as u64, &raw_i32, cdf5);
    push_attr(&mut hdr, "a_f32", 5, attr_f32.len() as u64, &raw_f32, cdf5);
    push_attr(&mut hdr, "a_f64", 6, attr_f64.len() as u64, &raw_f64, cdf5);
    if cdf5 {
        let attr_u16: Vec<u16> = (0..18).map(|i| 1000 + i).collect();
        let attr_u32: Vec<u32> = (0..17).map(|i| 50_000 + i).collect();
        let attr_i64: Vec<i64> = (0..15).map(|i| -1_000_000_000 + i * 17).collect();
        let mut r_u16 = Vec::new();
        for v in &attr_u16 {
            r_u16.extend_from_slice(&v.to_be_bytes());
        }
        let mut r_u32 = Vec::new();
        for v in &attr_u32 {
            r_u32.extend_from_slice(&v.to_be_bytes());
        }
        let mut r_i64 = Vec::new();
        for v in &attr_i64 {
            r_i64.extend_from_slice(&v.to_be_bytes());
        }
        push_attr(&mut hdr, "a_u8", 7, attr_u8.len() as u64, &attr_u8, cdf5);
        push_attr(&mut hdr, "a_u16", 8, attr_u16.len() as u64, &r_u16, cdf5);
        push_attr(&mut hdr, "a_u32", 9, attr_u32.len() as u64, &r_u32, cdf5);
        push_attr(&mut hdr, "a_i64", 10, attr_i64.len() as u64, &r_i64, cdf5);
    }

    // Reserve placeholder offsets to patch once header length is known.
    let grid_bytes = n_z * n_y * n_x * 4;
    let grid_padded = grid_bytes + pad4(grid_bytes);
    let labels_bytes = label_n * label_c;
    let labels_padded = labels_bytes + pad4(labels_bytes);
    let rec_f64_bytes = n_y * n_x * 8;
    let rec_f64_padded = rec_f64_bytes + pad4(rec_f64_bytes);
    let rec_i16_bytes = n_k * 2;
    let rec_i16_padded = rec_i16_bytes + pad4(rec_i16_bytes);

    let mut offset_positions = Vec::new();
    let var_defs: &[(&str, &[u64], u32, u64)] = &[
        ("grid", &[1, 2, 3], 5, grid_padded as u64),
        ("labels", &[5, 6], 2, labels_padded as u64),
        ("rec_f64", &[0, 2, 3], 6, rec_f64_padded as u64),
        ("rec_i16", &[0, 4], 3, rec_i16_padded as u64),
    ];

    hdr.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
    push_count(&mut hdr, var_defs.len() as u64, cdf5);
    for (name, dimids, code, vsize) in var_defs {
        push_name(&mut hdr, name, cdf5);
        push_count(&mut hdr, dimids.len() as u64, cdf5);
        for &d in *dimids {
            push_count(&mut hdr, d, cdf5);
        }
        hdr.extend_from_slice(&0u32.to_be_bytes());
        push_count(&mut hdr, 0, cdf5);
        hdr.extend_from_slice(&code.to_be_bytes());
        push_count(&mut hdr, *vsize, cdf5);
        offset_positions.push(hdr.len());
        if offset64 {
            hdr.extend_from_slice(&0u64.to_be_bytes());
        } else {
            hdr.extend_from_slice(&0u32.to_be_bytes());
        }
    }

    let grid_off = hdr.len() as u64;
    let labels_off = grid_off + grid_padded as u64;
    let rec_f64_off = labels_off + labels_padded as u64;
    let rec_i16_off = rec_f64_off + rec_f64_padded as u64;
    let offsets = [grid_off, labels_off, rec_f64_off, rec_i16_off];

    for (pos, off) in offset_positions.into_iter().zip(offsets) {
        if offset64 {
            hdr[pos..pos + 8].copy_from_slice(&off.to_be_bytes());
        } else {
            hdr[pos..pos + 4].copy_from_slice(&(off as u32).to_be_bytes());
        }
    }

    // Write grid (f32, with one NaN).
    for i in 0..(n_z * n_y * n_x) {
        let v = if i == 5 {
            f32::NAN
        } else {
            (i as f32) * 0.5 - 1.25
        };
        hdr.extend_from_slice(&v.to_be_bytes());
    }
    hdr.resize(hdr.len() + pad4(grid_bytes), 0);

    // Write labels (char).
    hdr.extend_from_slice(b"abcde12345vwxyz!@#$\0");
    hdr.resize(hdr.len() + pad4(labels_bytes), 0);

    // Write interleaved records.
    for t in 0..n_t {
        for i in 0..(n_y * n_x) {
            let v = (t as f64) * 100.0 + (i as f64) * 0.125;
            hdr.extend_from_slice(&v.to_be_bytes());
        }
        hdr.resize(hdr.len() + pad4(rec_f64_bytes), 0);
        for k in 0..n_k {
            let v = (t as i16) * 10 + (k as i16) - 5;
            hdr.extend_from_slice(&v.to_be_bytes());
        }
        hdr.resize(hdr.len() + pad4(rec_i16_bytes), 0);
    }

    hdr
}

fn assert_f64_equal_nan(a: &[f64], b: &[f64], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: bit mismatch at {i}: {x} vs {y}"
        );
    }
}

fn assert_f32_equal_nan(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: bit mismatch at {i}: {x} vs {y}"
        );
    }
}

#[test]
fn classic_backends_agree_across_formats_slices_attributes_and_promotions() {
    for format in [NcFormat::Classic, NcFormat::Offset64, NcFormat::Cdf5] {
        // Large enough y*x so File parallel read threshold (1 MiB) activates for rec_f64.
        let (n_t, n_y, n_x) = (4usize, 64usize, 512usize);
        let bytes = build_synthetic_classic(format, n_t, n_y, n_x);
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        tmp.flush().unwrap();

        let mem_file = ClassicFile::from_bytes(&bytes, format).unwrap();
        let disk_file = NcFile::open_with_storage_mode(
            tmp.path(),
            NcStorageMode::File,
            NcOpenOptions::default(),
        )
        .unwrap();
        let mmap_file = NcFile::open_with_storage_mode(
            tmp.path(),
            NcStorageMode::Mmap,
            NcOpenOptions::default(),
        )
        .unwrap();

        // Check bulk-decoded numeric global attributes.
        let attrs = disk_file.root_group().unwrap().attributes.as_slice();
        let a_f64 = attrs.iter().find(|a| a.name == "a_f64").unwrap();
        match &a_f64.value {
            NcAttrValue::Doubles(v) => {
                assert_eq!(v.len(), 37);
                assert_eq!(v[0], -4.5);
                assert_eq!(v[36], 4.5);
            }
            other => panic!("expected Doubles, got {other:?}"),
        }
        let a_i16 = attrs.iter().find(|a| a.name == "a_i16").unwrap();
        match &a_i16.value {
            NcAttrValue::Shorts(v) => {
                assert_eq!(v.len(), 33);
                assert_eq!(v[0], -20);
                assert_eq!(v[32], 76);
            }
            other => panic!("expected Shorts, got {other:?}"),
        }
        if format == NcFormat::Cdf5 {
            let a_i64 = attrs.iter().find(|a| a.name == "a_i64").unwrap();
            match &a_i64.value {
                NcAttrValue::Int64s(v) => {
                    assert_eq!(v.len(), 15);
                    assert_eq!(v[14], -1_000_000_000 + 14 * 17);
                }
                other => panic!("expected Int64s, got {other:?}"),
            }
        }

        // Full variable reads + promotions + char bytes + read_variable_into.
        let ref_grid = mem_file.read_variable::<f32>("grid").unwrap();
        let ref_grid_f64 = mem_file.read_variable_as_f64("grid").unwrap();
        let ref_rec = mem_file.read_variable::<f64>("rec_f64").unwrap();
        let ref_rec_f32 = mem_file.read_variable_as_f32("rec_f64").unwrap();
        let ref_i16 = mem_file.read_variable::<i16>("rec_i16").unwrap();
        let ref_i16_f64 = mem_file.read_variable_as_f64("rec_i16").unwrap();
        let ref_chars = mem_file.read_char_bytes("labels").unwrap();

        let mut into_buf = vec![0i16; n_t * 3];
        mem_file
            .read_variable_into("rec_i16", &mut into_buf)
            .unwrap();
        assert_eq!(into_buf.as_slice(), ref_i16.as_slice().unwrap());

        for (label, f) in [("file", &disk_file), ("mmap", &mmap_file)] {
            assert_f32_equal_nan(
                f.read_variable::<f32>("grid").unwrap().as_slice().unwrap(),
                ref_grid.as_slice().unwrap(),
                label,
            );
            assert_f64_equal_nan(
                f.read_variable_as_f64("grid").unwrap().as_slice().unwrap(),
                ref_grid_f64.as_slice().unwrap(),
                label,
            );
            assert_f64_equal_nan(
                f.read_variable::<f64>("rec_f64")
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                ref_rec.as_slice().unwrap(),
                label,
            );
            assert_f32_equal_nan(
                f.read_variable_as_f32("rec_f64")
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                ref_rec_f32.as_slice().unwrap(),
                label,
            );
            assert_eq!(f.read_variable::<i16>("rec_i16").unwrap(), ref_i16);
            assert_f64_equal_nan(
                f.read_variable_as_f64("rec_i16")
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                ref_i16_f64.as_slice().unwrap(),
                label,
            );
            assert_eq!(f.read_char_bytes("labels").unwrap(), ref_chars);

            // Cropped inner slices (tail_start != 0) exercising span coalescing
            // in both serial and parallel paths.
            let non_rec_sel = NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 3,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 2,
                        end: 50,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 5,
                        end: 400,
                        step: 1,
                    },
                ],
            };
            let ref_gs = mem_file
                .read_variable_slice::<f32>("grid", &non_rec_sel)
                .unwrap();
            assert_f32_equal_nan(
                f.read_variable_slice::<f32>("grid", &non_rec_sel)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                ref_gs.as_slice().unwrap(),
                label,
            );
            assert_f64_equal_nan(
                f.read_variable_slice_as_f64("grid", &non_rec_sel)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                mem_file
                    .read_variable_slice_as_f64("grid", &non_rec_sel)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                label,
            );

            let rec_sel = NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: n_t as u64,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 4,
                        end: 60,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 10,
                        end: 500,
                        step: 1,
                    },
                ],
            };
            let ref_rs = mem_file
                .read_variable_slice::<f64>("rec_f64", &rec_sel)
                .unwrap();
            assert_f64_equal_nan(
                f.read_variable_slice::<f64>("rec_f64", &rec_sel)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                ref_rs.as_slice().unwrap(),
                label,
            );
            assert_f32_equal_nan(
                f.read_variable_slice_as_f32("rec_f64", &rec_sel)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                mem_file
                    .read_variable_slice_as_f32("rec_f64", &rec_sel)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                label,
            );

            let char_sel = NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 4,
                        step: 2,
                    },
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 5,
                        step: 1,
                    },
                ],
            };
            assert_eq!(
                f.read_char_slice("labels", &char_sel).unwrap(),
                mem_file.read_char_slice("labels", &char_sel).unwrap()
            );

            #[cfg(feature = "rayon")]
            {
                assert_f64_equal_nan(
                    f.read_variable_parallel::<f64>("rec_f64")
                        .unwrap()
                        .as_slice()
                        .unwrap(),
                    ref_rec.as_slice().unwrap(),
                    label,
                );
                assert_f64_equal_nan(
                    f.read_variable_slice_parallel::<f64>("rec_f64", &rec_sel)
                        .unwrap()
                        .as_slice()
                        .unwrap(),
                    ref_rs.as_slice().unwrap(),
                    label,
                );
            }
        }
    }
}
