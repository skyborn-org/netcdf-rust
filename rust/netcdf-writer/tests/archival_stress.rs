#![cfg(feature = "netcdf4")]

//! Extreme-scale archival stress suite covering:
//! 1. >4 GiB file offsets and chunk addressing parity (sparse, bounded RAM/disk).
//! 2. >64k chunks forcing multi-level v1 B-tree splits.
//! 3. Dense attribute storage (>8 attributes / large payloads triggering OCHK
//!    object header continuations).
//! 4. Zero-length unlimited dimensions, heterogeneous record counts, non-axis-0
//!    contiguous writes, and large/Unicode string `_FillValue` growth.
//!
//! Fast structural tests run by default in `cargo test`; heavy `>4 GiB` and
//! `>64k`-chunk tests are gated behind `#[ignore]` so standard CI runners stay
//! bounded in time, memory, and disk usage.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;

use hdf5_reader::Hdf5File;
use netcdf_core::{NcAttrValue, NcAttribute, NcSliceInfo, NcSliceInfoElem, NcType, NC_FILL_FLOAT};
use netcdf_reader::NcFile;
use netcdf_writer::{
    verify_hdf5_path, AppendVarSlice, ClassicFileEditor, ClassicRecordSlice, DenseStorageConfig,
    Nc4Appender, NcArchivalProfile, NcFileBuilder, NcFillMode, NcWriteFormat, NcWriteOptions,
    StreamingNcSchema, StreamingNetcdfWriter,
};

fn archival_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4Classic,
    }
}

fn nc4_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }
}

fn assert_f64_parity(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch for {label}");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let ok = if a.is_nan() && e.is_nan() {
            true
        } else if a.is_nan() || e.is_nan() {
            false
        } else {
            (a - e).abs() <= 1e-12 + 1e-11 * e.abs()
        };
        assert!(ok, "mismatch for {label}[{i}]: actual={a} expected={e}");
    }
}

fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8]) {
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.read_exact(buf).unwrap();
}

/// Extract the v1 B-tree root address from a dataset's OHDR layout message (0x08)
/// and return the root `TREE` node `(node_type, level, entries_used)`.
fn inspect_v1_btree_root(path: &Path, dataset_path: &str) -> (u64, u8, u8, u16) {
    let h5 = Hdf5File::open(path).unwrap();
    let ds = h5.dataset(dataset_path).unwrap();
    let ohdr_addr = ds.address();
    let mut f = File::open(path).unwrap();

    let mut hdr = [0u8; 64];
    read_exact_at(&mut f, ohdr_addr, &mut hdr);
    assert_eq!(&hdr[0..4], b"OHDR");
    assert_eq!(hdr[4], 2);
    let flags = hdr[5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let msg_hdr_len = if (flags & 0x04) != 0 { 6usize } else { 4usize };
    let mut pos = 6usize;
    if (flags & 0x20) != 0 {
        pos += 16;
    }
    if (flags & 0x10) != 0 {
        pos += 4;
    }
    let mut padded = [0u8; 8];
    padded[..size_width].copy_from_slice(&hdr[pos..pos + size_width]);
    let chunk0_len = usize::try_from(u64::from_le_bytes(padded)).unwrap();
    let chunk0_start = ohdr_addr + (pos + size_width) as u64;

    let mut chunk_queue = vec![(chunk0_start, chunk0_len)];
    let mut btree_addr: Option<u64> = None;

    while let Some((start, len)) = chunk_queue.pop() {
        let mut buf = vec![0u8; len];
        read_exact_at(&mut f, start, &mut buf);
        let mut cur = 0usize;
        while cur + msg_hdr_len <= buf.len() {
            let type_id = buf[cur];
            let msg_size = usize::from(u16::from_le_bytes([buf[cur + 1], buf[cur + 2]]));
            if cur + msg_hdr_len + msg_size > buf.len() {
                break;
            }
            let payload = &buf[cur + msg_hdr_len..cur + msg_hdr_len + msg_size];
            if type_id == 0x10 && payload.len() >= 16 {
                let cont_addr = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                let cont_len =
                    usize::try_from(u64::from_le_bytes(payload[8..16].try_into().unwrap()))
                        .unwrap();
                let mut sig = [0u8; 4];
                read_exact_at(&mut f, cont_addr, &mut sig);
                assert_eq!(&sig, b"OCHK");
                chunk_queue.push((cont_addr + 4, cont_len - 8));
            } else if type_id == 0x08 && payload.len() >= 11 {
                assert_eq!(payload[0], 3, "expected layout v3 for v1 B-tree");
                assert_eq!(payload[1], 2, "expected chunked layout class 2");
                btree_addr = Some(u64::from_le_bytes(payload[3..11].try_into().unwrap()));
                break;
            }
            cur += msg_hdr_len + msg_size;
        }
        if btree_addr.is_some() {
            break;
        }
    }

    let addr = btree_addr.expect("v1 B-tree address not found in dataset OHDR");
    let mut tree_hdr = [0u8; 8];
    read_exact_at(&mut f, addr, &mut tree_hdr);
    assert_eq!(
        &tree_hdr[0..4],
        b"TREE",
        "expected v1 B-tree TREE signature"
    );
    let node_type = tree_hdr[4];
    let level = tree_hdr[5];
    let entries_used = u16::from_le_bytes([tree_hdr[6], tree_hdr[7]]);
    (addr, node_type, level, entries_used)
}

fn run_optional_hdf5_tools(
    path: &Path,
    scratch: &Path,
    inspect_datasets: &[&str],
    check_repack: bool,
) {
    if let Ok(probe) = Command::new("h5stat").arg("--version").output() {
        if probe.status.success() {
            let out = Command::new("h5stat").arg(path).output().unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && !stderr.contains("HDF5-DIAG"),
                "h5stat failed on {}: status={:?}, stderr={stderr}",
                path.display(),
                out.status
            );
        }
    }

    if let Ok(h5) = Hdf5File::open(path) {
        if let Ok(out) = Command::new("h5debug").arg(path).output() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && !stderr.contains("HDF5-DIAG"),
                "h5debug superblock failed on {}: stderr={stderr}",
                path.display()
            );
            if let Some(root_addr) = h5.superblock().root_object_header_address {
                let r_out = Command::new("h5debug")
                    .arg(path)
                    .arg(root_addr.to_string())
                    .output()
                    .unwrap();
                let r_err = String::from_utf8_lossy(&r_out.stderr);
                assert!(
                    r_out.status.success() && !r_err.contains("HDF5-DIAG"),
                    "h5debug root OHDR failed on {}: stderr={r_err}",
                    path.display()
                );
            }
            for &ds_path in inspect_datasets {
                if let Ok(ds) = h5.dataset(ds_path) {
                    let d_out = Command::new("h5debug")
                        .arg(path)
                        .arg(ds.address().to_string())
                        .output()
                        .unwrap();
                    let d_err = String::from_utf8_lossy(&d_out.stderr);
                    assert!(
                        d_out.status.success() && !d_err.contains("HDF5-DIAG"),
                        "h5debug dataset {ds_path} OHDR failed: stderr={d_err}"
                    );
                }
            }
        }
    }

    if check_repack {
        if let Ok(probe) = Command::new("h5repack").arg("--version").output() {
            if probe.status.success() {
                let repacked = scratch.join("repacked_stress.nc");
                let _ = std::fs::remove_file(&repacked);
                let out = Command::new("h5repack")
                    .arg(path)
                    .arg(&repacked)
                    .output()
                    .unwrap();
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    out.status.success() && !stderr.contains("HDF5-DIAG"),
                    "h5repack failed on {}: status={:?}, stderr={stderr}",
                    path.display(),
                    out.status
                );
            }
        }
    }
}

// ============================================================================
// Category (a): Large / >4 GiB file offsets & chunk addressing parity
// ============================================================================

#[test]
fn streaming_multi_mib_offset_chunk_addressing_and_append_parity() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi_mib_offset_archival.nc");
    let profile = NcArchivalProfile::archival_nc4_classic();

    // 8 MiB sparse NoFill spacer pushes chunked dataset and v1 B-tree above 8 MiB.
    let spacer_elems = 2_097_152u64; // 8 MiB of f32
    let mut schema = StreamingNcSchema::new();
    schema.set_archival_profile(Some(profile));
    schema.set_fill_mode(NcFillMode::NoFill);
    let d_spacer = schema.add_dimension("spacer_dim", spacer_elems).unwrap();
    let d_time = schema.add_unlimited_dimension("time").unwrap();
    let d_y = schema.add_dimension("y", 4).unwrap();
    let d_x = schema.add_dimension("x", 4).unwrap();
    let v_spacer = schema.add_variable::<f32>("spacer", &[d_spacer]).unwrap();
    let v_tas = schema
        .add_variable::<f64>("tas", &[d_time, d_y, d_x])
        .unwrap();
    schema.set_variable_chunking(v_tas, [2, 2, 2]).unwrap();
    schema.set_variable_deflate(v_tas, Some(4), true).unwrap();
    schema.set_variable_fletcher32(v_tas, true).unwrap();

    let mut writer = StreamingNetcdfWriter::create_path(&path, schema, archival_opts()).unwrap();
    writer
        .write_slab(v_spacer, &[0], &[4], &[1.25_f32, 2.5, 3.75, 5.0])
        .unwrap();
    writer
        .write_slab(
            v_spacer,
            &[spacer_elems - 4],
            &[4],
            &[-1.0_f32, -2.0, -3.0, -4.0],
        )
        .unwrap();
    let init_tas: Vec<f64> = (0..(4 * 4 * 4))
        .map(|i| {
            if i == 11 {
                f64::NAN
            } else {
                270.0 + i as f64 * 0.25
            }
        })
        .collect();
    writer.write_records(v_tas, 0, 4, &init_tas).unwrap();
    let _ = writer.finish_verified().unwrap();

    let min_expected_offset = spacer_elems * 4;
    {
        let h5 = Hdf5File::open(&path).unwrap();
        let manifest = h5.dataset("/tas").unwrap().chunk_manifest().unwrap();
        assert_eq!(manifest.chunks.len(), 8);
        assert!(manifest
            .chunks
            .iter()
            .all(|c| c.offset > min_expected_offset));
    }

    // Reopen with archival appender, append 2 records and overwrite partial chunk.
    let mut app = Nc4Appender::open_path_with_profile(&path, profile).unwrap();
    let add_tas: Vec<f64> = (64..(6 * 16)).map(|i| 270.0 + i as f64 * 0.25).collect();
    let add_bytes: Vec<u8> = add_tas.iter().flat_map(|v| v.to_le_bytes()).collect();
    app.append_along_dim(
        "time",
        2,
        &[AppendVarSlice::from_le_bytes(
            "tas",
            NcType::Double,
            &add_bytes,
        )],
    )
    .unwrap();
    app.write_region(
        "tas",
        &[1, 1, 1],
        &[1, 2, 2],
        &[501.0_f64, 502.0, 503.0, 504.0],
    )
    .unwrap();
    let _ = app.finish_verified().unwrap();

    let rep = verify_hdf5_path(&path, Some(&profile.hdf5)).unwrap();
    assert_eq!(rep.superblock_version, 2);
    assert!(rep.fletcher32_chunks_verified >= 12);

    let nc = NcFile::open(&path).unwrap();
    let head = nc
        .read_variable_slice::<f32>(
            "spacer",
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: 0,
                    end: 4,
                    step: 1,
                }],
            },
        )
        .unwrap();
    assert_eq!(head.as_slice().unwrap(), &[1.25_f32, 2.5, 3.75, 5.0]);
    let tail = nc
        .read_variable_slice::<f32>(
            "spacer",
            &NcSliceInfo {
                selections: vec![NcSliceInfoElem::Slice {
                    start: spacer_elems - 4,
                    end: spacer_elems,
                    step: 1,
                }],
            },
        )
        .unwrap();
    assert_eq!(tail.as_slice().unwrap(), &[-1.0_f32, -2.0, -3.0, -4.0]);

    let mut expected_tas = init_tas;
    expected_tas.extend_from_slice(&add_tas);
    expected_tas[16 + 4 + 1] = 501.0;
    expected_tas[16 + 4 + 2] = 502.0;
    expected_tas[16 + 8 + 1] = 503.0;
    expected_tas[16 + 8 + 2] = 504.0;
    let got_tas = nc.read_variable::<f64>("tas").unwrap();
    assert_f64_parity("tas", got_tas.as_slice().unwrap(), &expected_tas);

    run_optional_hdf5_tools(&path, dir.path(), &["/spacer", "/tas"], true);
}

#[test]
#[ignore = "heavy >4 GiB sparse archival stress test; run with --ignored --nocapture"]
fn heavy_gt_4gib_offsets_and_chunk_addressing_parity() {
    let dir = tempfile::tempdir().unwrap();
    let profile = NcArchivalProfile::archival_nc4_classic();
    let four_gib: u64 = 1u64 << 32;

    // 1. archival_nc4_classic >4 GiB sparse offset + chunked dataset + appender mutations.
    let nc4_path = dir.path().join("gt_4gib_archival.nc");
    let spacer_elems: u64 = 1_100_000_000; // 4.40 GB (~4.10 GiB) contiguous logical extent.
    {
        let mut schema = StreamingNcSchema::new();
        schema.set_archival_profile(Some(profile));
        schema.set_fill_mode(NcFillMode::NoFill);
        let d_spacer = schema.add_dimension("spacer_dim", spacer_elems).unwrap();
        let d_time = schema.add_unlimited_dimension("time").unwrap();
        let d_y = schema.add_dimension("y", 8).unwrap();
        let d_x = schema.add_dimension("x", 8).unwrap();

        let v_spacer = schema.add_variable::<f32>("spacer", &[d_spacer]).unwrap();
        let v_hi = schema
            .add_variable::<f64>("high_offset_tas", &[d_time, d_y, d_x])
            .unwrap();
        schema.set_variable_chunking(v_hi, [2, 4, 4]).unwrap();
        schema.set_variable_deflate(v_hi, Some(4), true).unwrap();
        schema.set_variable_fletcher32(v_hi, true).unwrap();

        let mut writer =
            StreamingNetcdfWriter::create_path(&nc4_path, schema, archival_opts()).unwrap();
        writer
            .write_slab(v_spacer, &[0], &[4], &[10.5_f32, 20.5, 30.5, 40.5])
            .unwrap();
        writer
            .write_slab(
                v_spacer,
                &[spacer_elems - 4],
                &[4],
                &[-10.5_f32, -20.5, -30.5, -40.5],
            )
            .unwrap();

        let init_hi: Vec<f64> = (0..(4 * 8 * 8))
            .map(|i| {
                if i == 77 {
                    f64::NAN
                } else {
                    250.0 + i as f64 * 0.5
                }
            })
            .collect();
        writer.write_records(v_hi, 0, 4, &init_hi).unwrap();
        let _ = writer.finish_verified().unwrap();

        let file_len = std::fs::metadata(&nc4_path).unwrap().len();
        assert!(
            file_len > four_gib,
            "expected >4 GiB file length, got {file_len}"
        );

        {
            let h5 = Hdf5File::open(&nc4_path).unwrap();
            let manifest = h5
                .dataset("/high_offset_tas")
                .unwrap()
                .chunk_manifest()
                .unwrap();
            assert_eq!(manifest.chunks.len(), 8);
            for chunk in &manifest.chunks {
                assert!(
                    chunk.offset > four_gib,
                    "chunk offset {:#x} must exceed 4 GiB",
                    chunk.offset
                );
            }
        }

        // Reopen with archival appender above 4 GiB: append 2 records + partial chunk overwrite.
        let mut app = Nc4Appender::open_path_with_profile(&nc4_path, profile).unwrap();
        let add_hi: Vec<f64> = (256..(6 * 64)).map(|i| 250.0 + i as f64 * 0.5).collect();
        let add_bytes: Vec<u8> = add_hi.iter().flat_map(|v| v.to_le_bytes()).collect();
        app.append_along_dim(
            "time",
            2,
            &[AppendVarSlice::from_le_bytes(
                "high_offset_tas",
                NcType::Double,
                &add_bytes,
            )],
        )
        .unwrap();
        app.write_region(
            "high_offset_tas",
            &[1, 3, 3],
            &[1, 2, 2],
            &[901.0_f64, 902.0, 903.0, 904.0],
        )
        .unwrap();
        let _ = app.finish_verified().unwrap();

        let rep = verify_hdf5_path(&nc4_path, Some(&profile.hdf5)).unwrap();
        assert_eq!(rep.superblock_version, 2);
        assert!(rep.fletcher32_chunks_verified >= 12);

        let h5_after = Hdf5File::open(&nc4_path).unwrap();
        let manifest_after = h5_after
            .dataset("/high_offset_tas")
            .unwrap()
            .chunk_manifest()
            .unwrap();
        assert_eq!(manifest_after.chunks.len(), 12);
        assert!(manifest_after.chunks.iter().all(|c| c.offset > four_gib));

        let nc = NcFile::open(&nc4_path).unwrap();
        let head = nc
            .read_variable_slice::<f32>(
                "spacer",
                &NcSliceInfo {
                    selections: vec![NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 1,
                    }],
                },
            )
            .unwrap();
        assert_eq!(head.as_slice().unwrap(), &[10.5_f32, 20.5, 30.5, 40.5]);
        let tail = nc
            .read_variable_slice::<f32>(
                "spacer",
                &NcSliceInfo {
                    selections: vec![NcSliceInfoElem::Slice {
                        start: spacer_elems - 4,
                        end: spacer_elems,
                        step: 1,
                    }],
                },
            )
            .unwrap();
        assert_eq!(tail.as_slice().unwrap(), &[-10.5_f32, -20.5, -30.5, -40.5]);

        let mut expected = init_hi;
        expected.extend_from_slice(&add_hi);
        expected[64 + 3 * 8 + 3] = 901.0;
        expected[64 + 3 * 8 + 4] = 902.0;
        expected[64 + 4 * 8 + 3] = 903.0;
        expected[64 + 4 * 8 + 4] = 904.0;
        let got = nc.read_variable::<f64>("high_offset_tas").unwrap();
        assert_f64_parity("high_offset_tas", got.as_slice().unwrap(), &expected);

        // Metadata-only HDF5 tools (h5stat + h5debug; skip h5repack to avoid reading 4.1 GiB sparse zeros).
        run_optional_hdf5_tools(
            &nc4_path,
            dir.path(),
            &["/spacer", "/high_offset_tas"],
            false,
        );
        println!(
            "GT_4GIB_ARCHIVAL_NC4_CLASSIC file_bytes={file_len} chunks={} min_chunk_offset={:#x}",
            manifest_after.chunks.len(),
            manifest_after
                .chunks
                .iter()
                .map(|c| c.offset)
                .min()
                .unwrap()
        );
    }

    // 2. Classic 64-bit formats (Offset64 & CDF-5) >4 GiB variable and record offset parity.
    // CDF-2 caps individual variable vsize at <4 GiB while allowing 64-bit offsets >4 GiB
    // across multiple variables; CDF-5 allows a single >4 GiB variable directly.
    for (tag, fmt, split_spacers) in [
        ("offset64", NcWriteFormat::Offset64, true),
        ("cdf5", NcWriteFormat::Cdf5, false),
    ] {
        let p = dir.path().join(format!("gt_4gib_{tag}.nc"));
        let mut schema = StreamingNcSchema::new();
        schema.set_fill_mode(NcFillMode::NoFill);
        let d_t = schema.add_unlimited_dimension("time").unwrap();
        let d_k = schema.add_dimension("k", 4).unwrap();
        let (v_sp, sp_len) = if split_spacers {
            let half = 600_000_000u64; // 2.40 GB each => 4.80 GB combined > 4 GiB
            let d_sp = schema.add_dimension("sp", half).unwrap();
            let _v_sp0 = schema.add_variable::<f32>("spacer0", &[d_sp]).unwrap();
            let v_sp1 = schema.add_variable::<f32>("spacer", &[d_sp]).unwrap();
            (v_sp1, half)
        } else {
            let d_sp = schema.add_dimension("sp", spacer_elems).unwrap();
            let v_sp = schema.add_variable::<f32>("spacer", &[d_sp]).unwrap();
            (v_sp, spacer_elems)
        };
        let v_tail = schema.add_variable::<f64>("tail_fixed", &[d_k]).unwrap();
        let v_rec = schema.add_variable::<f64>("rec_var", &[d_t, d_k]).unwrap();

        let mut w =
            StreamingNetcdfWriter::create_path(&p, schema, NcWriteOptions { format: fmt }).unwrap();
        w.write_slab(v_sp, &[sp_len - 2], &[2], &[42.5_f32, -42.5])
            .unwrap();
        w.write_variable(v_tail, &[1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        w.write_records(
            v_rec,
            0,
            2,
            &[10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        )
        .unwrap();
        let _ = w.finish_verified().unwrap();

        let flen = std::fs::metadata(&p).unwrap().len();
        assert!(flen > four_gib, "{tag}: expected >4 GiB file, got {flen}");

        let nc = NcFile::open(&p).unwrap();
        let sp_tail = nc
            .read_variable_slice::<f32>(
                "spacer",
                &NcSliceInfo {
                    selections: vec![NcSliceInfoElem::Slice {
                        start: sp_len - 2,
                        end: sp_len,
                        step: 1,
                    }],
                },
            )
            .unwrap();
        assert_eq!(sp_tail.as_slice().unwrap(), &[42.5_f32, -42.5]);
        assert_eq!(
            nc.read_variable::<f64>("tail_fixed")
                .unwrap()
                .as_slice()
                .unwrap(),
            &[1.0_f64, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            nc.read_variable::<f64>("rec_var")
                .unwrap()
                .as_slice()
                .unwrap(),
            &[10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
        );
        println!("GT_4GIB_{tag} file_bytes={flen}");
    }
}

// ============================================================================
// Category (b): Multi-level v1 B-tree splits (>4096 default, >64k heavy)
// ============================================================================

#[test]
fn multi_level_v1_btree_splits_exceeding_4096_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree_v1_3level_4200.nc");
    let profile = NcArchivalProfile::archival_nc4_classic();
    let n_chunks: usize = 4_200; // > 64^2 = 4096 => forces 3-level v1 B-tree (root level == 2)

    let mut schema = StreamingNcSchema::new();
    schema.set_archival_profile(Some(profile));
    let d_t = schema.add_unlimited_dimension("time").unwrap();
    let v = schema.add_variable::<f32>("series", &[d_t]).unwrap();
    schema.set_variable_chunking(v, [1]).unwrap();
    schema.set_variable_fletcher32(v, true).unwrap();

    let init_vals: Vec<f32> = (0..n_chunks).map(|i| (i as f32) * 0.25).collect();
    let mut writer = StreamingNetcdfWriter::create_path(&path, schema, archival_opts()).unwrap();
    let chunk_batch: Vec<(Vec<u64>, Vec<u8>)> = init_vals
        .iter()
        .enumerate()
        .map(|(i, &val)| (vec![i as u64], val.to_le_bytes().to_vec()))
        .collect();
    writer.write_chunks_bytes(v, &chunk_batch).unwrap();
    let _ = writer.finish_verified().unwrap();

    let (_btree_addr, node_type, level, _entries) = inspect_v1_btree_root(&path, "/series");
    assert_eq!(node_type, 1, "expected raw-data v1 B-tree node type 1");
    assert_eq!(level, 2, "expected 3-level v1 B-tree (root level 2)");

    {
        let h5 = Hdf5File::open(&path).unwrap();
        assert_eq!(
            h5.dataset("/series")
                .unwrap()
                .chunk_manifest()
                .unwrap()
                .chunks
                .len(),
            n_chunks
        );
    }

    // Reopen with archival appender: overwrite edge/mid chunks and append 100 more chunks.
    let mut app = Nc4Appender::open_path_with_profile(&path, profile).unwrap();
    app.write_region("series", &[0], &[1], &[-10.0_f32])
        .unwrap();
    app.write_region("series", &[4096], &[1], &[-20.0_f32])
        .unwrap();
    let extra: Vec<f32> = (n_chunks..n_chunks + 100)
        .map(|i| (i as f32) * 0.25)
        .collect();
    app.append_variable("time", "series", 100, &extra).unwrap();
    let _ = app.finish_verified().unwrap();

    let rep = verify_hdf5_path(&path, Some(&profile.hdf5)).unwrap();
    assert_eq!(rep.superblock_version, 2);
    assert_eq!(rep.fletcher32_chunks_verified, n_chunks + 100);

    let nc = NcFile::open(&path).unwrap();
    let got = nc.read_variable::<f32>("series").unwrap();
    let mut expected = init_vals;
    expected[0] = -10.0;
    expected[4096] = -20.0;
    expected.extend_from_slice(&extra);
    assert_eq!(got.as_slice().unwrap(), expected.as_slice());

    run_optional_hdf5_tools(&path, dir.path(), &["/series"], true);
}

#[test]
#[ignore = "heavy >64k chunks multi-level v1 B-tree stress test; run with --ignored --nocapture"]
fn heavy_gt_64k_chunks_multi_level_v1_btree_splits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree_v1_gt_64k.nc");
    let profile = NcArchivalProfile::archival_nc4_classic();
    let n_chunks: usize = 66_000; // > 65,536 chunks forcing deep multi-level v1 B-tree splits

    let mut schema = StreamingNcSchema::new();
    schema.set_archival_profile(Some(profile));
    let d_t = schema.add_unlimited_dimension("time").unwrap();
    let v = schema.add_variable::<f32>("series", &[d_t]).unwrap();
    schema.set_variable_chunking(v, [1]).unwrap();
    schema.set_variable_fletcher32(v, true).unwrap();

    let init_vals: Vec<f32> = (0..n_chunks).map(|i| (i as f32) * 0.125).collect();
    let mut writer = StreamingNetcdfWriter::create_path(&path, schema, archival_opts()).unwrap();
    for start in (0..n_chunks).step_by(4096) {
        let end = (start + 4096).min(n_chunks);
        let batch: Vec<(Vec<u64>, Vec<u8>)> = (start..end)
            .map(|i| (vec![i as u64], init_vals[i].to_le_bytes().to_vec()))
            .collect();
        writer.write_chunks_bytes(v, &batch).unwrap();
    }
    let _ = writer.finish_verified().unwrap();

    let (btree_addr, node_type, level, entries_used) = inspect_v1_btree_root(&path, "/series");
    assert_eq!(node_type, 1);
    assert_eq!(level, 2, "expected 3-level v1 B-tree for 66,000 chunks");
    assert!(
        entries_used >= 16,
        "expected >=16 level-1 internal children at root, got {entries_used}"
    );

    {
        let h5 = Hdf5File::open(&path).unwrap();
        assert_eq!(
            h5.dataset("/series")
                .unwrap()
                .chunk_manifest()
                .unwrap()
                .chunks
                .len(),
            n_chunks
        );
    }

    // Reopen with archival appender: overwrite chunks around 32k/64k boundaries and append 500 more.
    let mut app = Nc4Appender::open_path_with_profile(&path, profile).unwrap();
    for &(idx, val) in &[
        (0u64, -1.0_f32),
        (32_768, -2.0),
        (65_535, -3.0),
        (65_999, -4.0),
    ] {
        app.write_region("series", &[idx], &[1], &[val]).unwrap();
    }
    let extra: Vec<f32> = (n_chunks..n_chunks + 500)
        .map(|i| (i as f32) * 0.125)
        .collect();
    app.append_variable("time", "series", 500, &extra).unwrap();
    let _ = app.finish_verified().unwrap();

    let rep = verify_hdf5_path(&path, Some(&profile.hdf5)).unwrap();
    assert_eq!(rep.superblock_version, 2);
    assert_eq!(rep.fletcher32_chunks_verified, n_chunks + 500);

    let nc = NcFile::open(&path).unwrap();
    let got = nc.read_variable::<f32>("series").unwrap();
    let mut expected = init_vals;
    expected[0] = -1.0;
    expected[32_768] = -2.0;
    expected[65_535] = -3.0;
    expected[65_999] = -4.0;
    expected.extend_from_slice(&extra);
    assert_eq!(got.as_slice().unwrap(), expected.as_slice());

    run_optional_hdf5_tools(&path, dir.path(), &["/series"], false);
    println!(
        "GT_64K_CHUNKS_BTREE_V1 chunks={} root_addr={:#x} level={} root_entries={} file_bytes={}",
        n_chunks + 500,
        btree_addr,
        level,
        entries_used,
        std::fs::metadata(&path).unwrap().len()
    );
}

// ============================================================================
// Category (c): Dense attribute storage (>8 attrs & large OCHK continuations)
// ============================================================================

#[test]
fn dense_attribute_storage_and_ochk_continuations() {
    let dir = tempfile::tempdir().unwrap();

    // Part 1: Explicit HDF5 dense attribute storage (FRHP + BTHD) via NcFileBuilder.
    let dense_path = dir.path().join("dense_attrs.nc");
    {
        let mut b = NcFileBuilder::new();
        b.set_dense_storage(Some(DenseStorageConfig {
            max_compact_attrs: 8,
            min_dense_attrs: 6,
            ..DenseStorageConfig::default()
        }))
        .unwrap();
        let x = b.add_dimension("x", 4).unwrap();
        let v = b.add_variable::<f64>("field", &[x]).unwrap();
        b.write_variable(v, &[1.0_f64, 2.0, 3.0, 4.0]).unwrap();
        for i in 0..24usize {
            let val = if i % 6 == 0 {
                format!("dense_global_{i:02}_").repeat(256)
            } else {
                format!("gval_{i:02}")
            };
            b.add_attribute(format!("ga_{i:02}"), NcAttrValue::Chars(val))
                .unwrap();
        }
        for i in 0..20usize {
            b.add_variable_attribute(
                v,
                format!("va_{i:02}"),
                NcAttrValue::Doubles(vec![i as f64, (i as f64) * 0.5]),
            )
            .unwrap();
        }
        b.write_path(&dense_path, nc4_opts(), true).unwrap();

        let raw = std::fs::read(&dense_path).unwrap();
        assert!(
            raw.windows(4).any(|w| w == b"FRHP"),
            "expected FRHP fractal heap for dense attribute storage"
        );
        assert!(
            raw.windows(4).any(|w| w == b"BTHD"),
            "expected BTHD v2 B-tree for dense attribute storage"
        );

        let nc = NcFile::open(&dense_path).unwrap();
        assert_eq!(nc.global_attributes().unwrap().len(), 24);
        assert_eq!(
            nc.global_attribute("ga_06")
                .unwrap()
                .value
                .as_string()
                .unwrap(),
            "dense_global_06_".repeat(256)
        );
        let fv = nc.variable("field").unwrap();
        assert_eq!(fv.attributes().len(), 20);
        assert_eq!(
            fv.attribute("va_19").unwrap().value.as_f64_vec().unwrap(),
            vec![19.0, 9.5]
        );
        run_optional_hdf5_tools(&dense_path, dir.path(), &["/field"], true);
    }

    // Part 2: OCHK object header continuations via Nc4Appender on both archival_nc4_classic and Nc4.
    for (label, archival) in [("archival", true), ("nc4", false)] {
        let p = dir.path().join(format!("ochk_attrs_{label}.nc"));
        let profile = archival.then(NcArchivalProfile::archival_nc4_classic);
        let mut b = NcFileBuilder::new();
        if let Some(prof) = profile {
            b.set_archival_profile(Some(prof));
        }
        let x = b.add_dimension("x", 4).unwrap();
        let v = b.add_variable::<f32>("tas", &[x]).unwrap();
        b.write_variable(v, &[270.0_f32, 271.0, 272.0, 273.0])
            .unwrap();
        b.add_attribute("seed_a", NcAttrValue::Chars("init".into()))
            .unwrap();
        b.add_variable_attribute(v, "units", NcAttrValue::Chars("K".into()))
            .unwrap();
        b.write_path(
            &p,
            if archival {
                archival_opts()
            } else {
                nc4_opts()
            },
            true,
        )
        .unwrap();

        let mut app = if let Some(prof) = profile {
            Nc4Appender::open_path_with_profile(&p, prof).unwrap()
        } else {
            Nc4Appender::open_path(&p).unwrap()
        };
        for i in 0..24usize {
            let payload = match i {
                0 => "L".repeat(8 * 1024),
                12 => "M".repeat(16 * 1024),
                _ => format!("root_ochk_value_{i:02}"),
            };
            app.set_attribute(
                None,
                &NcAttribute {
                    name: format!("oa_{i:02}"),
                    value: NcAttrValue::Chars(payload),
                },
            )
            .unwrap();
            app.set_attribute(
                Some("tas"),
                &NcAttribute {
                    name: format!("voa_{i:02}"),
                    value: NcAttrValue::Chars(format!("var_ochk_{i:02}_").repeat(16)),
                },
            )
            .unwrap();
        }
        // Grow an existing attribute, delete a subset, and rename another across OCHK blocks.
        app.set_attribute(
            None,
            &NcAttribute {
                name: "seed_a".into(),
                value: NcAttrValue::Chars("G".repeat(4096)),
            },
        )
        .unwrap();
        for victim in ["oa_02", "oa_05", "oa_11", "oa_17"] {
            assert!(app.delete_attribute(None, victim).unwrap());
        }
        app.rename_attribute(None, "oa_03", "oa_03_renamed")
            .unwrap();
        if archival {
            let _ = app.finish_verified().unwrap();
        } else {
            let _ = app.finish().unwrap();
        }

        let raw = std::fs::read(&p).unwrap();
        assert!(
            raw.windows(4).any(|w| w == b"OCHK"),
            "{label}: expected OCHK continuation block"
        );
        if let Some(prof) = profile {
            let rep = verify_hdf5_path(&p, Some(&prof.hdf5)).unwrap();
            assert_eq!(rep.superblock_version, 2);
        }

        let nc = NcFile::open(&p).unwrap();
        assert_eq!(
            nc.global_attribute("seed_a")
                .unwrap()
                .value
                .as_string()
                .unwrap()
                .len(),
            4096
        );
        assert_eq!(
            nc.global_attribute("oa_12")
                .unwrap()
                .value
                .as_string()
                .unwrap()
                .len(),
            16 * 1024
        );
        assert!(nc.global_attribute("oa_05").is_err());
        assert!(nc.global_attribute("oa_03").is_err());
        assert_eq!(
            nc.global_attribute("oa_03_renamed")
                .unwrap()
                .value
                .as_string()
                .unwrap(),
            "root_ochk_value_03"
        );
        assert_eq!(nc.variable("tas").unwrap().attributes().len(), 25);

        run_optional_hdf5_tools(&p, dir.path(), &["/tas"], true);
    }
}

// ============================================================================
// Category (d): Zero-length unlimited dims, heterogeneous record counts,
// non-axis-0 contiguous writes, and large/Unicode string _FillValue growth
// ============================================================================

#[test]
fn zero_length_unlimited_dimensions_and_reopen_growth() {
    let dir = tempfile::tempdir().unwrap();
    let profile = NcArchivalProfile::archival_nc4_classic();

    // 1. Classic, Offset64, CDF-5 zero-length unlimited dimension -> append from 0 -> 4.
    for (tag, fmt) in [
        ("cdf1", NcWriteFormat::Classic),
        ("cdf2", NcWriteFormat::Offset64),
        ("cdf5", NcWriteFormat::Cdf5),
    ] {
        let p = dir.path().join(format!("zero_unlim_{tag}.nc"));
        let mut b = NcFileBuilder::new();
        let t = b.add_unlimited_dimension("time").unwrap();
        let x = b.add_dimension("x", 3).unwrap();
        let v = b.add_variable::<f64>("temp", &[t, x]).unwrap();
        b.write_variable::<f64>(v, &[]).unwrap();
        b.write_path(&p, NcWriteOptions { format: fmt }, true)
            .unwrap();

        let nc0 = NcFile::open(&p).unwrap();
        assert_eq!(nc0.dimension("time").unwrap().size, 0);
        assert_eq!(nc0.variable("temp").unwrap().shape(), vec![0, 3]);
        assert!(nc0.read_variable::<f64>("temp").unwrap().is_empty());
        drop(nc0);

        let mut ed = ClassicFileEditor::open_path(&p).unwrap();
        let add: Vec<f64> = (0..12).map(|i| i as f64 * 0.5).collect();
        let be: Vec<u8> = add.iter().flat_map(|v| v.to_be_bytes()).collect();
        let new_nrecs = ed
            .append_records(
                4,
                &[ClassicRecordSlice::from_be_bytes(
                    "temp",
                    NcType::Double,
                    &be,
                )],
            )
            .unwrap();
        assert_eq!(new_nrecs, 4);
        let _ = ed.finish().unwrap();

        let nc4 = NcFile::open(&p).unwrap();
        assert_eq!(nc4.dimension("time").unwrap().size, 4);
        assert_eq!(
            nc4.read_variable::<f64>("temp")
                .unwrap()
                .as_slice()
                .unwrap(),
            add.as_slice()
        );
    }

    // 2. Nc4 and archival_nc4_classic with multiple zero-length unlimited dims -> grow from 0 -> 4.
    for (tag, archival) in [("nc4", false), ("archival", true)] {
        let p = dir.path().join(format!("zero_unlim_{tag}.nc"));
        let mut schema = StreamingNcSchema::new();
        if archival {
            schema.set_archival_profile(Some(profile));
        }
        let t = schema.add_unlimited_dimension("time").unwrap();
        let obs = (!archival).then(|| schema.add_unlimited_dimension("obs").unwrap());
        let x = schema.add_dimension("x", 3).unwrap();
        let vt = schema.add_variable::<f64>("time", &[t]).unwrap();
        let vtemp = schema.add_variable::<f64>("temp", &[t, x]).unwrap();
        let vobs = obs.map(|d| schema.add_variable::<f32>("obs_val", &[d]).unwrap());
        schema.set_variable_chunking(vt, [2]).unwrap();
        schema.set_variable_chunking(vtemp, [2, 3]).unwrap();
        if let Some(vo) = vobs {
            schema.set_variable_chunking(vo, [4]).unwrap();
        }
        schema.set_variable_fletcher32(vtemp, true).unwrap();

        let w = StreamingNetcdfWriter::create_path(
            &p,
            schema,
            if archival {
                archival_opts()
            } else {
                nc4_opts()
            },
        )
        .unwrap();
        let _ = w.finish_verified().unwrap();

        {
            let nc0 = NcFile::open(&p).unwrap();
            assert_eq!(nc0.dimension("time").unwrap().size, 0);
            assert_eq!(nc0.variable("temp").unwrap().shape(), vec![0, 3]);
            if !archival {
                assert_eq!(nc0.dimension("obs").unwrap().size, 0);
                assert_eq!(nc0.variable("obs_val").unwrap().shape(), vec![0]);
            }
        }
        let inspect0: &[&str] = if archival {
            &["/time", "/temp"]
        } else {
            &["/time", "/temp", "/obs_val"]
        };
        run_optional_hdf5_tools(&p, dir.path(), inspect0, false);

        let mut app = if archival {
            Nc4Appender::open_path_with_profile(&p, profile).unwrap()
        } else {
            Nc4Appender::open_path(&p).unwrap()
        };
        let t_vals = vec![0.0_f64, 6.0, 12.0, 18.0];
        let temp_vals: Vec<f64> = (0..12).map(|i| 280.0 + i as f64).collect();
        let t_raw: Vec<u8> = t_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let temp_raw: Vec<u8> = temp_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        app.append_along_dim(
            "time",
            4,
            &[
                AppendVarSlice::from_le_bytes("time", NcType::Double, &t_raw),
                AppendVarSlice::from_le_bytes("temp", NcType::Double, &temp_raw),
            ],
        )
        .unwrap();
        if archival {
            let _ = app.finish_verified().unwrap();
        } else {
            let _ = app.finish().unwrap();
        }

        let nc1 = NcFile::open(&p).unwrap();
        assert_eq!(nc1.dimension("time").unwrap().size, 4);
        if !archival {
            assert_eq!(nc1.dimension("obs").unwrap().size, 0);
        }
        assert_eq!(
            nc1.read_variable::<f64>("time")
                .unwrap()
                .as_slice()
                .unwrap(),
            t_vals.as_slice()
        );
        assert_eq!(
            nc1.read_variable::<f64>("temp")
                .unwrap()
                .as_slice()
                .unwrap(),
            temp_vals.as_slice()
        );
        run_optional_hdf5_tools(&p, dir.path(), inspect0, true);
    }
}

#[test]
fn heterogeneous_record_counts_across_shared_and_independent_unlimited_dims() {
    let dir = tempfile::tempdir().unwrap();
    let profile = NcArchivalProfile::archival_nc4_classic();

    for (tag, fmt, archival) in [
        ("classic", NcWriteFormat::Classic, false),
        ("nc4", NcWriteFormat::Nc4, false),
        ("archival", NcWriteFormat::Nc4Classic, true),
    ] {
        let p = dir.path().join(format!("hetero_records_{tag}.nc"));
        let mut schema = StreamingNcSchema::new();
        if archival {
            schema.set_archival_profile(Some(profile));
        }
        let t = schema.add_unlimited_dimension("time").unwrap();
        let x = schema.add_dimension("x", 2).unwrap();
        let v_full = schema.add_variable::<f32>("v_full", &[t, x]).unwrap();
        let v_short = schema.add_variable::<f32>("v_short", &[t, x]).unwrap();
        let v_empty = schema.add_variable::<f32>("v_empty", &[t, x]).unwrap();
        schema.set_variable_fill_value(v_short, -999.0_f32).unwrap();
        if fmt != NcWriteFormat::Classic {
            schema.set_variable_chunking(v_full, [2, 2]).unwrap();
            schema.set_variable_chunking(v_short, [2, 2]).unwrap();
            schema.set_variable_chunking(v_empty, [2, 2]).unwrap();
            schema.set_variable_fletcher32(v_full, true).unwrap();
        }
        // Multiple independent unlimited dimensions are allowed in full NetCDF-4
        // (Classic and NETCDF4_CLASSIC permit at most one unlimited dimension).
        let extra_unlim = if fmt == NcWriteFormat::Nc4 {
            let ens = schema.add_unlimited_dimension("ens").unwrap();
            let v_ens = schema.add_variable::<f32>("v_ens", &[ens]).unwrap();
            schema.set_variable_chunking(v_ens, [2]).unwrap();
            Some(v_ens)
        } else {
            None
        };

        let mut w =
            StreamingNetcdfWriter::create_path(&p, schema, NcWriteOptions { format: fmt }).unwrap();
        let full_vals: Vec<f32> = (0..12).map(|i| 10.0 + i as f32).collect();
        let short_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0]; // only 2 of 6 records
        w.write_records(v_full, 0, 6, &full_vals).unwrap();
        w.write_records(v_short, 0, 2, &short_vals).unwrap();
        // v_empty receives 0 writes while sharing `time` (size 6).
        if let Some(v_ens) = extra_unlim {
            w.write_records(v_ens, 0, 3, &[100.0_f32, 200.0, 300.0])
                .unwrap();
        }
        let _ = w.finish_verified().unwrap();

        let nc = NcFile::open(&p).unwrap();
        assert_eq!(nc.dimension("time").unwrap().size, 6);
        assert_eq!(
            nc.read_variable::<f32>("v_full")
                .unwrap()
                .as_slice()
                .unwrap(),
            full_vals.as_slice()
        );
        let got_short = nc.read_variable::<f32>("v_short").unwrap();
        assert_eq!(got_short.shape(), &[6, 2]);
        assert_eq!(
            got_short.as_slice().unwrap(),
            &[1.0, 2.0, 3.0, 4.0, -999.0, -999.0, -999.0, -999.0, -999.0, -999.0, -999.0, -999.0]
        );
        let got_empty = nc.read_variable::<f32>("v_empty").unwrap();
        assert_eq!(got_empty.shape(), &[6, 2]);
        assert!(got_empty.iter().all(|&v| v == NC_FILL_FLOAT));

        if fmt == NcWriteFormat::Nc4 {
            assert_eq!(nc.dimension("ens").unwrap().size, 3);
            assert_eq!(
                nc.read_variable::<f32>("v_ens")
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[100.0_f32, 200.0, 300.0]
            );
        }
        if fmt != NcWriteFormat::Classic {
            run_optional_hdf5_tools(&p, dir.path(), &["/v_full", "/v_short", "/v_empty"], true);
        }
    }
}

#[test]
fn non_axis_0_contiguous_writes_and_non_leading_unlimited_dim() {
    let dir = tempfile::tempdir().unwrap();
    let profile = NcArchivalProfile::archival_nc4_classic();

    // Part 1: 3D contiguous variable [4, 6, 8] written via non-axis-0 interior/strided slabs.
    for (tag, fmt, archival) in [
        ("cdf1", NcWriteFormat::Classic, false),
        ("cdf2", NcWriteFormat::Offset64, false),
        ("cdf5", NcWriteFormat::Cdf5, false),
        ("nc4", NcWriteFormat::Nc4, false),
        ("archival", NcWriteFormat::Nc4Classic, true),
    ] {
        let p = dir.path().join(format!("non_axis0_contig_{tag}.nc"));
        let mut schema = StreamingNcSchema::new();
        if archival {
            schema.set_archival_profile(Some(profile));
        }
        let dz = schema.add_dimension("z", 4).unwrap();
        let dy = schema.add_dimension("y", 6).unwrap();
        let dx = schema.add_dimension("x", 8).unwrap();
        let v = schema.add_variable::<f32>("cube", &[dz, dy, dx]).unwrap();
        schema.set_variable_fill_value(v, -77.5_f32).unwrap();

        let mut expected = vec![-77.5_f32; 4 * 6 * 8];
        let mut w =
            StreamingNetcdfWriter::create_path(&p, schema, NcWriteOptions { format: fmt }).unwrap();

        // Slab A: non-axis-0 column strip across all z, y=2..5, x=3..7
        let slab_a: Vec<f32> = (0..(4 * 3 * 4)).map(|i| 10.0 + i as f32).collect();
        w.write_slab(v, &[0, 2, 3], &[4, 3, 4], &slab_a).unwrap();
        for z in 0..4usize {
            for y in 0..3usize {
                for x in 0..4usize {
                    expected[z * 48 + (y + 2) * 8 + (x + 3)] = slab_a[z * 12 + y * 4 + x];
                }
            }
        }

        // Slab B: overlapping interior block z=1..3, y=0..4, x=1..5
        let slab_b: Vec<f32> = (0..(2 * 4 * 4)).map(|i| 200.0 + i as f32 * 0.5).collect();
        w.write_slab(v, &[1, 0, 1], &[2, 4, 4], &slab_b).unwrap();
        for z in 0..2usize {
            for y in 0..4usize {
                for x in 0..4usize {
                    expected[(z + 1) * 48 + y * 8 + (x + 1)] = slab_b[z * 16 + y * 4 + x];
                }
            }
        }

        let _ = w.finish_verified().unwrap();

        let nc = NcFile::open(&p).unwrap();
        let got = nc.read_variable::<f32>("cube").unwrap();
        assert_eq!(got.shape(), &[4, 6, 8]);
        assert_eq!(
            got.as_slice().unwrap(),
            expected.as_slice(),
            "{tag}: non-axis-0 contiguous slab mismatch"
        );
        if matches!(fmt, NcWriteFormat::Nc4 | NcWriteFormat::Nc4Classic) {
            run_optional_hdf5_tools(&p, dir.path(), &["/cube"], true);
        }
    }

    // Part 2: Non-axis-0 unlimited dimension [lat=3, time=UNLIMITED, lon=4] in full Nc4
    // (NETCDF4_CLASSIC requires any unlimited dimension to remain on axis 0).
    {
        let p = dir.path().join("non_axis0_unlim_nc4.nc");
        let mut schema = StreamingNcSchema::new();
        let d_lat = schema.add_dimension("lat", 3).unwrap();
        let d_time = schema.add_unlimited_dimension("time").unwrap();
        let d_lon = schema.add_dimension("lon", 4).unwrap();
        let v = schema
            .add_variable::<f64>("grid", &[d_lat, d_time, d_lon])
            .unwrap();
        schema.set_variable_chunking(v, [3, 2, 4]).unwrap();
        schema.set_variable_deflate(v, Some(3), true).unwrap();
        schema.set_variable_fletcher32(v, true).unwrap();

        let mut w = StreamingNetcdfWriter::create_path(&p, schema, nc4_opts()).unwrap();
        let init: Vec<f64> = (0..(3 * 2 * 4)).map(|i| i as f64 * 0.5).collect();
        w.write_slab(v, &[0, 0, 0], &[3, 2, 4], &init).unwrap();
        let _ = w.finish_verified().unwrap();

        let mut app = Nc4Appender::open_path(&p).unwrap();
        let more: Vec<f64> = (24..(3 * 2 * 4 + 24)).map(|i| i as f64 * 0.5).collect();
        app.append_variable("time", "grid", 2, &more).unwrap();
        let _ = app.finish().unwrap();

        let nc = NcFile::open(&p).unwrap();
        assert_eq!(nc.dimension("time").unwrap().size, 4);
        let got = nc.read_variable::<f64>("grid").unwrap();
        assert_eq!(got.shape(), &[3, 4, 4]);
        let mut expected = vec![0.0_f64; 3 * 4 * 4];
        for lat in 0..3usize {
            for t in 0..2usize {
                for lon in 0..4usize {
                    expected[lat * 16 + t * 4 + lon] = init[lat * 8 + t * 4 + lon];
                    expected[lat * 16 + (t + 2) * 4 + lon] = more[lat * 8 + t * 4 + lon];
                }
            }
        }
        assert_f64_parity("grid", got.as_slice().unwrap(), &expected);
        run_optional_hdf5_tools(&p, dir.path(), &["/grid"], true);
    }
}

#[test]
fn large_unicode_string_fill_value_and_growth() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unicode_string_fill_growth.nc");

    let fill_unicode = "缺省值_Ελλάδα_🌍_".repeat(160); // > 4 KiB UTF-8 multi-byte fill value
    let mut b = NcFileBuilder::new();
    let d_n = b.add_dimension("n", 6).unwrap();
    let v_str = b.add_string_variable("labels", &[d_n]).unwrap();
    b.set_variable_chunking(v_str, [2]).unwrap();
    b.set_variable_fill_value_string(v_str, fill_unicode.clone())
        .unwrap();
    b.write_string_variable(
        v_str,
        &[
            "alpha",
            "βeta_世界",
            fill_unicode.as_str(),
            fill_unicode.as_str(),
            "gamma_🚀",
            fill_unicode.as_str(),
        ],
    )
    .unwrap();
    b.add_attribute("unicode_meta", NcAttrValue::Chars("初始_Ω".into()))
        .unwrap();
    b.write_path(&path, nc4_opts(), true).unwrap();

    // Grow string payloads across chunks and grow Unicode attribute across OCHK boundary.
    let mut app = Nc4Appender::open_path(&path).unwrap();
    let grown_mid = "中文字段_π_✨_".repeat(320); // ~6.4 KiB
    let grown_huge = "超长Unicode字符串_🌡️_ΔT_".repeat(512); // ~14 KiB
    app.write_string_region(
        "labels",
        &[1],
        &[2],
        &[grown_mid.clone(), grown_huge.clone()],
    )
    .unwrap();
    let grown_attr = "气候归档元数据_🌐_".repeat(400); // > 10 KiB
    app.set_attribute(
        None,
        &NcAttribute {
            name: "unicode_meta".into(),
            value: NcAttrValue::Chars(grown_attr.clone()),
        },
    )
    .unwrap();
    let _ = app.finish().unwrap();

    let nc = NcFile::open(&path).unwrap();
    let var = nc.variable("labels").unwrap();
    assert_eq!(
        var.attribute("_FillValue")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        fill_unicode
    );
    let strings = nc.read_variable_as_strings("labels").unwrap();
    assert_eq!(
        strings,
        vec![
            "alpha".to_string(),
            grown_mid,
            grown_huge,
            fill_unicode.clone(),
            "gamma_🚀".to_string(),
            fill_unicode,
        ]
    );
    assert_eq!(
        nc.global_attribute("unicode_meta")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        grown_attr
    );

    run_optional_hdf5_tools(&path, dir.path(), &["/labels"], true);
}
