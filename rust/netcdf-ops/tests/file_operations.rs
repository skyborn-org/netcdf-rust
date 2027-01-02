use std::collections::BTreeMap;
use std::path::Path;

use hdf5_reader::Hdf5File;
use netcdf_core::NcFormat;
use netcdf_ops::{
    concat_netcdf, convert_netcdf_kind, subset_netcdf, ConcatMode, ConcatOptions, ConvertOptions,
    CopyMode, SlabSpec, SubsetOptions, VarOverride,
};
use netcdf_reader::NcFile;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};
use tempfile::TempDir;

fn write_nc4_monthly_file(path: &Path, month_idx: i32, nt: u64, ny: u64, nx: u64, chunk_t: u64) {
    write_nc4_file_with_time_chunk(path, month_idx, nt, ny, nx, chunk_t, Some(nt));
}

fn write_nc4_file_with_time_chunk(
    path: &Path,
    month_idx: i32,
    nt: u64,
    ny: u64,
    nx: u64,
    chunk_t: u64,
    time_chunk: Option<u64>,
) {
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let y = b.add_dimension("y", ny).unwrap();
    let x = b.add_dimension("x", nx).unwrap();
    let tv = b.add_variable::<f64>("time", &[t]).unwrap();
    let yv = b.add_variable::<f64>("y", &[y]).unwrap();
    let xv = b.add_variable::<f64>("x", &[x]).unwrap();
    let var = b.add_variable::<f32>("tas", &[t, y, x]).unwrap();
    if let Some(tc) = time_chunk {
        b.set_variable_chunking(tv, vec![tc]).unwrap();
    }
    b.set_variable_chunking(var, vec![chunk_t, ny, nx]).unwrap();
    b.set_variable_deflate(var, Some(4), true).unwrap();
    b.set_variable_fletcher32(var, true).unwrap();
    b.set_variable_fill_value(var, -9999.0_f32).unwrap();

    let tvals: Vec<f64> = (0..nt)
        .map(|i| (month_idx as f64) * (nt as f64) + i as f64)
        .collect();
    let yvals: Vec<f64> = (0..ny).map(|i| i as f64 * 2.5).collect();
    let xvals: Vec<f64> = (0..nx).map(|i| i as f64 * 5.0).collect();
    let mut data = Vec::with_capacity((nt * ny * nx) as usize);
    for it in 0..nt {
        for iy in 0..ny {
            for ix in 0..nx {
                data.push((month_idx * 1000) as f32 + (it * 100 + iy * 10 + ix) as f32 * 0.25);
            }
        }
    }
    b.write_variable(tv, &tvals).unwrap();
    b.write_variable(yv, &yvals).unwrap();
    b.write_variable(xv, &xvals).unwrap();
    b.write_variable(var, &data).unwrap();
    let file = std::fs::File::create(path).unwrap();
    b.write(
        file,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
}

#[test]
fn concat_deflate_shuffle_raw_chunks_are_byte_identical() {
    let dir = TempDir::new().unwrap();
    let mut inputs = Vec::new();
    for m in 0..12 {
        let p = dir.path().join(format!("m_{m:03}.nc"));
        write_nc4_monthly_file(&p, m, 2, 8, 8, 1);
        inputs.push(p);
    }
    let out = dir.path().join("concat.nc");
    let opts = ConcatOptions {
        dim: "time".into(),
        mode: ConcatMode::Record,
        append_history: true,
        ..ConcatOptions::default()
    };
    let dry = concat_netcdf(
        &inputs,
        &out,
        &ConcatOptions {
            dry_run: true,
            ..opts.clone()
        },
    )
    .unwrap();
    assert!(dry.dry_run);
    assert!(!out.exists());
    let tas_entry = dry
        .plan
        .entries
        .iter()
        .find(|e| e.variable == "tas")
        .unwrap();
    assert_eq!(tas_entry.mode, CopyMode::RawPassthrough);

    let rep = concat_netcdf(&inputs, &out, &opts).unwrap();
    assert_eq!(rep.chunks_recoded, 0);
    // 12 files * (1 chunk for `time` + 2 chunks for `tas`) = 36 raw chunks copied.
    assert_eq!(rep.raw_chunks_copied, 12 * 3);

    // Raw compressed bytes of every chunk must match the source files identically.
    let dst_h5 = Hdf5File::open(&out).unwrap();
    let dst_ds = dst_h5.dataset("/tas").unwrap();
    for (m, src_path) in inputs.iter().enumerate() {
        let src_h5 = Hdf5File::open(src_path).unwrap();
        let src_ds = src_h5.dataset("/tas").unwrap();
        for t in 0..2u64 {
            let s_raw = src_ds.read_raw_chunk(&[t, 0, 0]).unwrap().unwrap();
            let d_raw = dst_ds
                .read_raw_chunk(&[(m as u64) * 2 + t, 0, 0])
                .unwrap()
                .unwrap();
            assert_eq!(s_raw.filter_mask, d_raw.filter_mask);
            assert_eq!(s_raw.data, d_raw.data);
        }
    }
    let dst_nc = NcFile::open(&out).unwrap();
    assert_eq!(dst_nc.dimension("time").unwrap().size, 24);
    assert!(dst_nc.global_attribute("history").is_ok());
}

#[test]
fn concat_new_dim_prepends_ensemble_axis_raw() {
    let dir = TempDir::new().unwrap();
    let mut inputs = Vec::new();
    for m in 0..3 {
        let p = dir.path().join(format!("ens_{m}.nc"));
        write_nc4_monthly_file(&p, m, 2, 4, 4, 2);
        inputs.push(p);
    }
    let out = dir.path().join("ens.nc");
    let opts = ConcatOptions {
        dim: "member".into(),
        mode: ConcatMode::NewDim,
        ..ConcatOptions::default()
    };
    let rep = concat_netcdf(&inputs, &out, &opts).unwrap();
    assert!(rep.raw_chunks_copied >= 3);
    let dst_nc = NcFile::open(&out).unwrap();
    let tas = dst_nc.variable("tas").unwrap();
    assert_eq!(tas.shape(), vec![3, 2, 4, 4]);
}

#[test]
fn concat_rejects_mismatched_dtype() {
    let dir = TempDir::new().unwrap();
    let p1 = dir.path().join("a.nc");
    let p2 = dir.path().join("b.nc");
    write_nc4_monthly_file(&p1, 0, 1, 4, 4, 1);

    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let y = b.add_dimension("y", 4).unwrap();
    let x = b.add_dimension("x", 4).unwrap();
    let tv = b.add_variable::<f64>("time", &[t]).unwrap();
    let yv = b.add_variable::<f64>("y", &[y]).unwrap();
    let xv = b.add_variable::<f64>("x", &[x]).unwrap();
    let var = b.add_variable::<f64>("tas", &[t, y, x]).unwrap();
    b.write_variable(tv, &[1.0]).unwrap();
    b.write_variable(yv, &[0.0, 1.0, 2.0, 3.0]).unwrap();
    b.write_variable(xv, &[0.0, 1.0, 2.0, 3.0]).unwrap();
    b.write_variable(var, &[0.0_f64; 16]).unwrap();
    b.write(
        std::fs::File::create(&p2).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    let err = concat_netcdf(
        &[p1, p2],
        dir.path().join("bad.nc"),
        &ConcatOptions::default(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("dtype mismatch"),
        "unexpected err: {err}"
    );
}

#[test]
fn subset_aligned_raw_copy_and_negative_stride_selection() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src.nc");
    write_nc4_monthly_file(&src, 0, 6, 8, 8, 2);

    // Aligned subset copies full chunks raw without decoding.
    let aligned_out = dir.path().join("aligned.nc");
    let mut slabs = BTreeMap::new();
    slabs.insert(
        "time".into(),
        SlabSpec {
            start: Some(2),
            stop: Some(6),
            stride: 1,
        },
    );
    let rep = subset_netcdf(
        &src,
        &aligned_out,
        &SubsetOptions {
            variables: Some(vec!["tas".into()]),
            hyperslab: slabs,
            fix_all_unlimited: true,
            ..SubsetOptions::default()
        },
    )
    .unwrap();
    assert!(rep.raw_chunks_copied >= 2);
    let nc = NcFile::open(&aligned_out).unwrap();
    assert!(!nc.dimension("time").unwrap().is_unlimited);
    assert_eq!(nc.variable("tas").unwrap().shape(), vec![4, 8, 8]);

    // Stride + negative index falls back cleanly to exact slice values.
    let strided_out = dir.path().join("strided.nc");
    let mut slabs2 = BTreeMap::new();
    slabs2.insert(
        "time".into(),
        SlabSpec {
            start: Some(-4),
            stop: None,
            stride: 2,
        },
    );
    slabs2.insert(
        "y".into(),
        SlabSpec {
            start: Some(1),
            stop: Some(7),
            stride: 2,
        },
    );
    subset_netcdf(
        &src,
        &strided_out,
        &SubsetOptions {
            variables: Some(vec!["tas".into()]),
            hyperslab: slabs2,
            ..SubsetOptions::default()
        },
    )
    .unwrap();
    let src_nc = NcFile::open(&src).unwrap();
    let src_arr = src_nc.read_variable::<f32>("tas").unwrap();
    let out_nc = NcFile::open(&strided_out).unwrap();
    let out_arr = out_nc.read_variable::<f32>("tas").unwrap();
    assert_eq!(out_arr.shape(), &[2, 3, 8]);
    for (ti, st) in [2usize, 4].iter().enumerate() {
        for (yi, sy) in [1usize, 3, 5].iter().enumerate() {
            for ix in 0..8usize {
                assert_eq!(out_arr[[ti, yi, ix]], src_arr[[*st, *sy, ix]]);
            }
        }
    }
}

#[test]
fn convert_format_and_reject_unsigned_in_classic() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src.nc");
    write_nc4_monthly_file(&src, 0, 4, 4, 4, 2);

    // Same layout NC4 -> NC4 with no overrides copies raw chunks verbatim.
    let raw_copy = dir.path().join("copy.nc");
    let rep =
        convert_netcdf_kind(&src, &raw_copy, &ConvertOptions::new(NcWriteFormat::Nc4)).unwrap();
    assert!(rep.raw_chunks_copied >= 2);
    assert_eq!(rep.chunks_recoded, 0);

    // NC4 -> Classic with -u converts unlimited to fixed losslessly.
    let classic_out = dir.path().join("out_classic.nc");
    let mut opts = ConvertOptions::new(NcWriteFormat::Classic);
    opts.fix_all_unlimited = true;
    convert_netcdf_kind(&src, &classic_out, &opts).unwrap();
    let c_nc = NcFile::open(&classic_out).unwrap();
    assert_eq!(c_nc.format(), NcFormat::Classic);
    assert!(!c_nc.dimension("time").unwrap().is_unlimited);
    let s_nc = NcFile::open(&src).unwrap();
    assert_eq!(
        s_nc.read_variable::<f32>("tas").unwrap(),
        c_nc.read_variable::<f32>("tas").unwrap()
    );

    // Override compression level triggers recode.
    let recoded = dir.path().join("recoded.nc");
    let mut o_rec = ConvertOptions::new(NcWriteFormat::Nc4);
    o_rec.default_override = Some(VarOverride {
        chunk_shape: Some(vec![4, 4, 4]),
        deflate_level: Some(6),
        shuffle: Some(true),
        fletcher32: Some(false),
    });
    let r2 = convert_netcdf_kind(&src, &recoded, &o_rec).unwrap();
    assert!(r2.chunks_recoded > 0);

    // Unsigned variable in Classic must fail with incompatible format error.
    let u_src = dir.path().join("unsigned.nc");
    let mut b = NcFileBuilder::new();
    let d = b.add_dimension("x", 4).unwrap();
    let v = b.add_variable::<u32>("u", &[d]).unwrap();
    b.write_variable(v, &[1_u32, 2, 3, 4]).unwrap();
    b.write(
        std::fs::File::create(&u_src).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    let err = convert_netcdf_kind(
        &u_src,
        dir.path().join("bad.nc"),
        &ConvertOptions::new(NcWriteFormat::Classic),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("incompatible target format"),
        "got: {err}"
    );
}

#[test]
fn big_endian_dataset_bypasses_raw_passthrough() {
    use hdf5_core::{ByteOrder, Datatype};
    use hdf5_writer::{StreamingDatasetDef, StreamingHdf5Writer, WriteOptions};

    let dir = TempDir::new().unwrap();
    let src = dir.path().join("be_src.h5");
    let dst = dir.path().join("le_dst.nc");
    let raw_vals: Vec<f32> = (0..16).map(|i| i as f32 * 3.25 - 10.0).collect();
    let mut be_bytes = Vec::with_capacity(raw_vals.len() * 4);
    for v in &raw_vals {
        be_bytes.extend_from_slice(&v.to_be_bytes());
    }
    let dt = Datatype::FloatingPoint {
        size: 4,
        byte_order: ByteOrder::BigEndian,
    };
    let def = StreamingDatasetDef::new("data", dt, vec![4, 4]).chunked(vec![2, 4]);
    let mut w = StreamingHdf5Writer::create(
        std::fs::File::create(&src).unwrap(),
        vec![def],
        vec![],
        vec![],
        WriteOptions {
            byte_order: ByteOrder::BigEndian,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    let id = w.dataset_id("data").unwrap();
    w.write_chunk(id, &[0, 0], &be_bytes[..32]).unwrap();
    w.write_chunk(id, &[1, 0], &be_bytes[32..]).unwrap();
    let _ = w.finish().unwrap();

    let rep = convert_netcdf_kind(&src, &dst, &ConvertOptions::new(NcWriteFormat::Nc4)).unwrap();
    assert_eq!(rep.raw_chunks_copied, 0);
    assert!(rep.chunks_recoded > 0);
    let out_h5 = Hdf5File::open(&dst).unwrap();
    let out_ds = out_h5.dataset("/data").unwrap();
    assert_eq!(out_ds.byte_order(), Some(ByteOrder::LittleEndian));
    let out_nc = NcFile::open(&dst).unwrap();
    let arr = out_nc.read_variable::<f32>("data").unwrap();
    assert_eq!(arr.as_slice().unwrap(), raw_vals.as_slice());

    // Unknown hyperslab dimension and deflate > 9 are rejected explicitly.
    let mut bad_sub = SubsetOptions::default();
    bad_sub.hyperslab.insert(
        "missing_dim".into(),
        SlabSpec {
            start: Some(0),
            stop: Some(1),
            stride: 1,
        },
    );
    assert!(subset_netcdf(&dst, dir.path().join("bad_sub.nc"), &bad_sub).is_err());

    let mut bad_conv = ConvertOptions::new(NcWriteFormat::Nc4);
    bad_conv.default_override = Some(VarOverride {
        chunk_shape: Some(vec![2, 4]),
        deflate_level: Some(12),
        shuffle: None,
        fletcher32: None,
    });
    assert!(convert_netcdf_kind(&dst, dir.path().join("bad_lvl.nc"), &bad_conv).is_err());
}

#[test]
fn unaligned_unlimited_coord_preserves_logical_extent() {
    let dir = TempDir::new().unwrap();
    let mut inputs = Vec::new();
    for m in 0..3 {
        let p = dir.path().join(format!("unaligned_{m}.nc"));
        // Leave `time` without explicit chunking so the writer picks its default 1-D unlimited chunk (512 f64 elements).
        write_nc4_file_with_time_chunk(&p, m, 2, 4, 4, 2, None);
        inputs.push(p);
    }

    let src_h5 = Hdf5File::open(&inputs[0]).unwrap();
    let time_ds = src_h5.dataset("/time").unwrap();
    assert_eq!(time_ds.chunk_shape(), Some(&[512][..]));

    // ConcatMode::NewDim raw-copies `time` chunk [512]; output must stay at logical length 2.
    let new_dim_out = dir.path().join("new_dim.nc");
    let nd_rep = concat_netcdf(
        &inputs,
        &new_dim_out,
        &ConcatOptions {
            dim: "member".into(),
            mode: ConcatMode::NewDim,
            ..ConcatOptions::default()
        },
    )
    .unwrap();
    assert!(nd_rep.raw_chunks_copied >= 3);
    assert_eq!(nd_rep.chunks_recoded, 0);
    let nd_nc = NcFile::open(&new_dim_out).unwrap();
    assert_eq!(nd_nc.dimension("time").unwrap().size, 2);
    assert_eq!(nd_nc.variable("time").unwrap().shape(), vec![2]);
    assert_eq!(nd_nc.variable("tas").unwrap().shape(), vec![3, 2, 4, 4]);
    let nd_time = nd_nc.read_variable::<f64>("time").unwrap();
    assert_eq!(nd_time.as_slice().unwrap(), &[0.0, 1.0]);
    let nd_tas = nd_nc.read_variable::<f32>("tas").unwrap();
    assert_eq!(nd_tas[[0, 0, 0, 0]], 0.0);
    assert_eq!(nd_tas[[1, 1, 2, 3]], 1000.0 + 123.0 * 0.25);
    assert_eq!(nd_tas[[2, 1, 0, 1]], 2000.0 + 101.0 * 0.25);

    // ConcatMode::Record must recode partial [512] `time` chunks once per file and preserve total length 6.
    let rec_out = dir.path().join("record.nc");
    let rec_rep = concat_netcdf(
        &inputs,
        &rec_out,
        &ConcatOptions {
            dim: "time".into(),
            mode: ConcatMode::Record,
            ..ConcatOptions::default()
        },
    )
    .unwrap();
    assert_eq!(rec_rep.chunks_recoded, 3);
    let rec_nc = NcFile::open(&rec_out).unwrap();
    assert_eq!(rec_nc.dimension("time").unwrap().size, 6);
    assert_eq!(rec_nc.variable("time").unwrap().shape(), vec![6]);
    assert_eq!(rec_nc.variable("tas").unwrap().shape(), vec![6, 4, 4]);
    let rec_time = rec_nc.read_variable::<f64>("time").unwrap();
    assert_eq!(
        rec_time.as_slice().unwrap(),
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );

    // Same-layout NC4 raw copy must also trim trailing chunk slack back to logical length 2.
    let copy_out = dir.path().join("copy.nc");
    let copy_rep = convert_netcdf_kind(
        &inputs[0],
        &copy_out,
        &ConvertOptions::new(NcWriteFormat::Nc4),
    )
    .unwrap();
    assert!(copy_rep.raw_chunks_copied >= 2);
    assert_eq!(copy_rep.chunks_recoded, 0);
    let copy_nc = NcFile::open(&copy_out).unwrap();
    assert_eq!(copy_nc.dimension("time").unwrap().size, 2);
    assert_eq!(copy_nc.variable("time").unwrap().shape(), vec![2]);
    assert_eq!(copy_nc.variable("tas").unwrap().shape(), vec![2, 4, 4]);
}

#[test]
fn convert_filter_overrides_autochunk_validate_and_preserve_scalars() {
    let dir = TempDir::new().unwrap();
    let src_cls = dir.path().join("src_classic.nc");
    let mut b = NcFileBuilder::new();
    let y = b.add_dimension("y", 4).unwrap();
    let x = b.add_dimension("x", 100).unwrap();
    let arr = b.add_variable::<f32>("arr", &[y, x]).unwrap();
    let scl = b.add_variable::<f64>("scalar", &[]).unwrap();
    let arr_vals: Vec<f32> = (0..400).map(|i| i as f32 * 0.5).collect();
    b.write_variable(arr, &arr_vals).unwrap();
    b.write_variable(scl, &[42.25_f64]).unwrap();
    b.write(
        std::fs::File::create(&src_cls).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Classic,
        },
    )
    .unwrap();

    // 1. default_override with deflate/shuffle/fletcher32 and no chunk_shape auto-chunks
    //    non-scalar variables via nc4_find_default_chunksizes2 and keeps 0-D scalar contiguous/unfiltered.
    let dst = dir.path().join("converted_nc4.nc");
    let mut opts = ConvertOptions::new(NcWriteFormat::Nc4);
    opts.default_override = Some(VarOverride {
        chunk_shape: None,
        deflate_level: Some(4),
        shuffle: Some(true),
        fletcher32: Some(true),
    });
    let rep = convert_netcdf_kind(&src_cls, &dst, &opts).unwrap();
    assert!(rep.chunks_recoded > 0);
    let h5 = Hdf5File::open(&dst).unwrap();
    let arr_ds = h5.dataset("/arr").unwrap();
    assert_eq!(arr_ds.chunk_shape(), Some(&[4, 100][..]));
    let filter_ids: Vec<u16> = arr_ds.filters().iter().map(|f| f.id).collect();
    assert_eq!(
        filter_ids,
        vec![
            hdf5_core::FILTER_SHUFFLE,
            hdf5_core::FILTER_DEFLATE,
            hdf5_core::FILTER_FLETCHER32
        ]
    );
    let scl_ds = h5.dataset("/scalar").unwrap();
    assert_eq!(scl_ds.chunk_shape(), None);
    assert!(scl_ds.filters().is_empty());

    let nc = NcFile::open(&dst).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("arr").unwrap().as_slice().unwrap(),
        arr_vals.as_slice()
    );
    assert_eq!(
        nc.read_variable::<f64>("scalar")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[42.25_f64]
    );

    // 2. Invalid deflate_level (> 9) must fail even when prior chunking is None.
    let mut bad_lvl = ConvertOptions::new(NcWriteFormat::Nc4);
    bad_lvl.default_override = Some(VarOverride {
        chunk_shape: None,
        deflate_level: Some(11),
        shuffle: None,
        fletcher32: None,
    });
    assert!(convert_netcdf_kind(&src_cls, dir.path().join("bad_lvl.nc"), &bad_lvl).is_err());

    // 3. Explicit var_overrides targeting 0-D scalar with filters or chunk_shape must fail.
    let mut bad_scalar_flt = ConvertOptions::new(NcWriteFormat::Nc4);
    bad_scalar_flt.var_overrides.insert(
        "scalar".into(),
        VarOverride {
            chunk_shape: None,
            deflate_level: Some(3),
            shuffle: None,
            fletcher32: None,
        },
    );
    assert!(
        convert_netcdf_kind(&src_cls, dir.path().join("bad_scl_flt.nc"), &bad_scalar_flt).is_err()
    );
    let mut bad_scalar_chk = ConvertOptions::new(NcWriteFormat::Nc4);
    bad_scalar_chk.var_overrides.insert(
        "scalar".into(),
        VarOverride {
            chunk_shape: Some(vec![]),
            deflate_level: None,
            shuffle: None,
            fletcher32: None,
        },
    );
    assert!(
        convert_netcdf_kind(&src_cls, dir.path().join("bad_scl_chk.nc"), &bad_scalar_chk).is_err()
    );
}

#[test]
fn ops_preserve_empty_nested_subgroups() {
    use netcdf_ops::{rechunk_netcdf, RechunkOptions};

    let dir = TempDir::new().unwrap();
    let src1 = dir.path().join("g1.nc");
    let src2 = dir.path().join("g2.nc");
    for (p, offset) in [(&src1, 0.0_f32), (&src2, 10.0_f32)] {
        let mut b = NcFileBuilder::new();
        let t = b.add_unlimited_dimension("time").unwrap();
        let x = b.add_dimension("x", 4).unwrap();
        let v = b.add_variable::<f32>("tas", &[t, x]).unwrap();
        b.set_variable_chunking(v, vec![1, 4]).unwrap();
        b.write_variable(v, &[offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0])
            .unwrap();
        b.add_group("empty_top").unwrap();
        b.add_group("meta/empty_nested").unwrap();
        b.write(
            std::fs::File::create(p).unwrap(),
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();
    }

    let cat_out = dir.path().join("cat.nc");
    concat_netcdf(&[&src1, &src2], &cat_out, &ConcatOptions::default()).unwrap();
    let sub_out = dir.path().join("sub.nc");
    subset_netcdf(&src1, &sub_out, &SubsetOptions::default()).unwrap();
    let conv_out = dir.path().join("conv.nc");
    convert_netcdf_kind(&src1, &conv_out, &ConvertOptions::new(NcWriteFormat::Nc4)).unwrap();
    let rech_out = dir.path().join("rech.nc");
    let mut ropts = RechunkOptions::default();
    ropts.variable_chunks.insert("tas".into(), vec![1, 2]);
    rechunk_netcdf(&src1, &rech_out, &ropts).unwrap();

    for out in [&cat_out, &sub_out, &conv_out, &rech_out] {
        let nc = NcFile::open(out).unwrap();
        assert!(
            nc.group("empty_top").is_ok(),
            "missing empty_top in {out:?}"
        );
        assert!(
            nc.group("meta/empty_nested").is_ok(),
            "missing meta/empty_nested in {out:?}"
        );
    }
}

#[test]
fn ops_history_entry_and_basename_sanitization() {
    use netcdf_ops::{rechunk_netcdf, RechunkOptions};

    let dir = TempDir::new().unwrap();
    let nested = dir.path().join("private_dir").join("sub_dir");
    std::fs::create_dir_all(&nested).unwrap();
    let src = nested.join("sample_src.nc");
    write_nc4_monthly_file(&src, 0, 4, 4, 4, 2);

    let sub_out = dir.path().join("sub_hist.nc");
    subset_netcdf(
        &src,
        &sub_out,
        &SubsetOptions {
            append_history: true,
            ..SubsetOptions::default()
        },
    )
    .unwrap();
    let sub_nc = NcFile::open(&sub_out).unwrap();
    assert_eq!(
        sub_nc
            .global_attribute("history")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("netcdfrust subset sample_src.nc")
    );

    let conv_out = dir.path().join("conv_hist.nc");
    let mut conv_opts = ConvertOptions::new(NcWriteFormat::Nc4);
    conv_opts.append_history = true;
    convert_netcdf_kind(&src, &conv_out, &conv_opts).unwrap();
    let conv_nc = NcFile::open(&conv_out).unwrap();
    let conv_h = conv_nc
        .global_attribute("history")
        .unwrap()
        .value
        .as_string()
        .unwrap();
    assert!(
        conv_h.ends_with("sample_src.nc"),
        "unexpected history: {conv_h}"
    );
    assert!(!conv_h.contains("private_dir"), "dir leaked: {conv_h}");

    let rch_out = dir.path().join("rch_hist.nc");
    let default_ropts = RechunkOptions::default();
    assert!(!default_ropts.append_history);
    assert!(default_ropts.history_entry.is_none());
    let ropts = RechunkOptions {
        default_chunks: Some(vec![2, 4, 4]),
        append_history: true,
        history_entry: Some(
            "2026-12-21T00:00:00Z: ncx rechunk sample_src.nc -o rch_hist.nc".into(),
        ),
        ..RechunkOptions::default()
    };
    rechunk_netcdf(&src, &rch_out, &ropts).unwrap();
    let rch_nc = NcFile::open(&rch_out).unwrap();
    assert_eq!(
        rch_nc
            .global_attribute("history")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("2026-12-21T00:00:00Z: ncx rechunk sample_src.nc -o rch_hist.nc")
    );
}

fn assert_f32_slice_equal_nan(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "index {i}: expected NaN, got {a}");
        } else {
            assert_eq!(a, b, "index {i}: expected {b}, got {a}");
        }
    }
}

fn write_heterogeneous_record_file(
    path: &Path,
    fmt: NcWriteFormat,
    nt: u64,
    nx: u64,
    chunk_t: Option<u64>,
    offset: f32,
) -> (Vec<f64>, Vec<f32>) {
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let x = b.add_dimension("x", nx).unwrap();
    let tv = b.add_variable::<f64>("time", &[t]).unwrap();
    let xv = b.add_variable::<f64>("x", &[x]).unwrap();
    let var = b.add_variable::<f32>("tas", &[t, x]).unwrap();
    if let (NcWriteFormat::Nc4, Some(ct)) = (fmt, chunk_t) {
        b.set_variable_chunking(tv, vec![ct]).unwrap();
        b.set_variable_chunking(var, vec![ct, nx]).unwrap();
    }
    let tvals: Vec<f64> = (0..nt).map(|i| offset as f64 + i as f64).collect();
    let xvals: Vec<f64> = (0..nx).map(|i| i as f64 * 10.0).collect();
    let mut data = Vec::with_capacity((nt * nx) as usize);
    for it in 0..nt {
        for ix in 0..nx {
            if it == 0 && ix == 0 {
                data.push(f32::NAN);
            } else {
                data.push(offset + (it * 10 + ix) as f32 + 0.5);
            }
        }
    }
    b.write_variable(tv, &tvals).unwrap();
    b.write_variable(xv, &xvals).unwrap();
    b.write_variable(var, &data).unwrap();
    b.write(
        std::fs::File::create(path).unwrap(),
        NcWriteOptions { format: fmt },
    )
    .unwrap();
    (tvals, data)
}

#[test]
fn concat_record_heterogeneous_lengths_classic_and_nc4_recode() {
    let dir = TempDir::new().unwrap();
    let cases = [
        ("two_four", [2u64, 4u64]),
        ("four_two", [4u64, 2u64]),
        ("zero_three", [0u64, 3u64]),
    ];
    for (label, lens) in cases {
        for (fmt_name, fmt, chunk_t0, chunk_t1) in [
            ("classic", NcWriteFormat::Classic, None, None),
            ("nc4_recode", NcWriteFormat::Nc4, Some(3u64), Some(2u64)),
        ] {
            let p0 = dir.path().join(format!("{label}_{fmt_name}_0.nc"));
            let p1 = dir.path().join(format!("{label}_{fmt_name}_1.nc"));
            let out = dir.path().join(format!("{label}_{fmt_name}_out.nc"));
            let (t0, d0) = write_heterogeneous_record_file(&p0, fmt, lens[0], 3, chunk_t0, 0.0);
            let (t1, d1) = write_heterogeneous_record_file(&p1, fmt, lens[1], 3, chunk_t1, 100.0);

            let rep = concat_netcdf(
                &[&p0, &p1],
                &out,
                &ConcatOptions {
                    dim: "time".into(),
                    mode: ConcatMode::Record,
                    ..ConcatOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                rep.raw_chunks_copied, 0,
                "{label}/{fmt_name}: expected recode path"
            );

            let nc = NcFile::open(&out).unwrap();
            let expected_t: Vec<f64> = t0.into_iter().chain(t1).collect();
            let expected_d: Vec<f32> = d0.into_iter().chain(d1).collect();
            assert_eq!(nc.dimension("time").unwrap().size, lens[0] + lens[1]);
            assert_eq!(
                nc.read_variable::<f64>("time").unwrap().as_slice().unwrap(),
                expected_t.as_slice()
            );
            assert_f32_slice_equal_nan(
                nc.read_variable::<f32>("tas").unwrap().as_slice().unwrap(),
                &expected_d,
            );
            assert_eq!(
                nc.read_variable::<f64>("x").unwrap().as_slice().unwrap(),
                &[0.0, 10.0, 20.0]
            );
        }
    }
}

#[test]
fn concat_record_contiguous_nc4_non_zero_agg_axis() {
    let dir = TempDir::new().unwrap();
    let p0 = dir.path().join("contig_axis1_0.nc");
    let p1 = dir.path().join("contig_axis1_1.nc");
    let out = dir.path().join("contig_axis1_out.nc");

    let write_contig = |path: &Path, nt: u64, base: f32| -> Vec<f32> {
        let mut b = NcFileBuilder::new();
        let y = b.add_dimension("y", 2).unwrap();
        let t = b.add_dimension("time", nt).unwrap();
        let tv = b.add_variable::<f64>("time", &[t]).unwrap();
        let v = b.add_variable::<f32>("grid", &[y, t]).unwrap();
        let tvals: Vec<f64> = (0..nt).map(|i| base as f64 + i as f64).collect();
        let mut vals = Vec::with_capacity((2 * nt) as usize);
        for iy in 0..2 {
            for it in 0..nt {
                vals.push(base + (iy as f32) * 10.0 + it as f32);
            }
        }
        b.write_variable(tv, &tvals).unwrap();
        b.write_variable(v, &vals).unwrap();
        b.write(
            std::fs::File::create(path).unwrap(),
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();
        vals
    };

    let d0 = write_contig(&p0, 3, 0.0);
    let d1 = write_contig(&p1, 4, 100.0);

    concat_netcdf(
        &[&p0, &p1],
        &out,
        &ConcatOptions {
            dim: "time".into(),
            mode: ConcatMode::Record,
            max_mem_bytes: Some(12),
            ..ConcatOptions::default()
        },
    )
    .unwrap();

    let nc = NcFile::open(&out).unwrap();
    let arr = nc.read_variable::<f32>("grid").unwrap();
    assert_eq!(arr.shape(), &[2, 7]);
    let mut expected = Vec::with_capacity(14);
    for iy in 0..2usize {
        expected.extend_from_slice(&d0[iy * 3..(iy + 1) * 3]);
        expected.extend_from_slice(&d1[iy * 4..(iy + 1) * 4]);
    }
    assert_eq!(arr.as_slice().unwrap(), expected.as_slice());
}

#[test]
fn concat_new_dim_classic_preserves_1d_coordinate_variable() {
    let dir = TempDir::new().unwrap();
    let p0 = dir.path().join("cls_0.nc");
    let p1 = dir.path().join("cls_1.nc");
    let out = dir.path().join("cls_newdim.nc");
    for (p, offset) in [(&p0, 0.0_f32), (&p1, 10.0_f32)] {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 3).unwrap();
        let xv = b.add_variable::<f64>("x", &[x]).unwrap();
        let v = b.add_variable::<f32>("tas", &[x]).unwrap();
        b.write_variable(xv, &[10.0, 20.0, 30.0]).unwrap();
        b.write_variable(v, &[offset + 1.0, offset + 2.0, offset + 3.0])
            .unwrap();
        b.write(
            std::fs::File::create(p).unwrap(),
            NcWriteOptions {
                format: NcWriteFormat::Classic,
            },
        )
        .unwrap();
    }

    concat_netcdf(
        &[&p0, &p1],
        &out,
        &ConcatOptions {
            dim: "member".into(),
            mode: ConcatMode::NewDim,
            ..ConcatOptions::default()
        },
    )
    .unwrap();

    let nc = NcFile::open(&out).unwrap();
    assert_eq!(nc.variable("x").unwrap().shape(), vec![3]);
    assert_eq!(
        nc.read_variable::<f64>("x").unwrap().as_slice().unwrap(),
        &[10.0, 20.0, 30.0]
    );
    assert_eq!(nc.variable("tas").unwrap().shape(), vec![2, 3]);
    assert_eq!(
        nc.read_variable::<f32>("tas").unwrap().as_slice().unwrap(),
        &[1.0, 2.0, 3.0, 11.0, 12.0, 13.0]
    );
}

fn write_plain_hdf5_2d(path: &Path, rows: u64, cols: u64, vals: &[f32]) {
    use hdf5_core::{ByteOrder, Datatype};
    use hdf5_writer::{StreamingDatasetDef, StreamingHdf5Writer, WriteOptions};

    let dt = Datatype::FloatingPoint {
        size: 4,
        byte_order: ByteOrder::LittleEndian,
    };
    let def = StreamingDatasetDef::new("data", dt, vec![rows, cols]).chunked(vec![2, 3]);
    let mut w = StreamingHdf5Writer::create(
        std::fs::File::create(path).unwrap(),
        vec![def],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id = w.dataset_id("data").unwrap();
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    w.write_slab(id, &[0, 0], &[rows, cols], &bytes).unwrap();
    let _ = w.finish().unwrap();
}

#[test]
fn plain_hdf5_without_dim_scales_works_in_subset_and_concat() {
    let dir = TempDir::new().unwrap();
    let h5_0 = dir.path().join("plain_0.h5");
    let h5_1 = dir.path().join("plain_1.h5");
    let vals0: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let vals1: Vec<f32> = (100..124).map(|i| i as f32).collect();
    write_plain_hdf5_2d(&h5_0, 4, 6, &vals0);
    write_plain_hdf5_2d(&h5_1, 4, 6, &vals1);

    let sub_out = dir.path().join("plain_sub.nc");
    let mut slabs = BTreeMap::new();
    slabs.insert(
        "dim_4".into(),
        SlabSpec {
            start: Some(1),
            stop: Some(3),
            stride: 1,
        },
    );
    subset_netcdf(
        &h5_0,
        &sub_out,
        &SubsetOptions {
            hyperslab: slabs,
            ..SubsetOptions::default()
        },
    )
    .unwrap();
    let sub_nc = NcFile::open(&sub_out).unwrap();
    assert_eq!(sub_nc.variable("data").unwrap().shape(), vec![2, 6]);
    assert_eq!(
        sub_nc
            .read_variable::<f32>("data")
            .unwrap()
            .as_slice()
            .unwrap(),
        &vals0[6..18]
    );

    let cat_new_out = dir.path().join("plain_cat_new.nc");
    concat_netcdf(
        &[&h5_0, &h5_1],
        &cat_new_out,
        &ConcatOptions {
            dim: "member".into(),
            mode: ConcatMode::NewDim,
            ..ConcatOptions::default()
        },
    )
    .unwrap();
    let cat_new_nc = NcFile::open(&cat_new_out).unwrap();
    assert_eq!(cat_new_nc.variable("data").unwrap().shape(), vec![2, 4, 6]);
    let expected_cat: Vec<f32> = vals0.iter().chain(vals1.iter()).copied().collect();
    let cat_rec_out = dir.path().join("plain_cat_rec.nc");
    concat_netcdf(
        &[&h5_0, &h5_1],
        &cat_rec_out,
        &ConcatOptions {
            dim: "dim_4".into(),
            mode: ConcatMode::Record,
            ..ConcatOptions::default()
        },
    )
    .unwrap();
    let cat_rec_nc = NcFile::open(&cat_rec_out).unwrap();
    assert_eq!(cat_rec_nc.variable("data").unwrap().shape(), vec![8, 6]);
    assert_eq!(
        cat_rec_nc
            .read_variable::<f32>("data")
            .unwrap()
            .as_slice()
            .unwrap(),
        expected_cat.as_slice()
    );
}

#[test]
fn subset_groups_filter_excludes_unselected_groups_and_attrs() {
    use netcdf_core::NcAttrValue;

    let dir = TempDir::new().unwrap();
    let src = dir.path().join("grouped.nc");
    let out = dir.path().join("subset_g1.nc");

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 3).unwrap();
    b.add_group("g1").unwrap();
    b.add_group("g2").unwrap();
    b.add_group("g3/sub").unwrap();
    b.add_group_attribute("g1", "keep_attr", NcAttrValue::Chars("from_g1".into()))
        .unwrap();
    b.add_group_attribute("g2", "drop_attr", NcAttrValue::Chars("from_g2".into()))
        .unwrap();
    b.add_group_attribute(
        "g3/sub",
        "nested_drop",
        NcAttrValue::Chars("from_g3_sub".into()),
    )
    .unwrap();
    let v1 = b.add_variable_path::<f32>("g1/v1", &[x]).unwrap();
    let v2 = b.add_variable_path::<f32>("g2/v2", &[x]).unwrap();
    b.write_variable(v1, &[1.0_f32, 2.0, 3.0]).unwrap();
    b.write_variable(v2, &[4.0_f32, 5.0, 6.0]).unwrap();
    b.write(
        std::fs::File::create(&src).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    subset_netcdf(
        &src,
        &out,
        &SubsetOptions {
            groups: Some(vec!["g1".into()]),
            ..SubsetOptions::default()
        },
    )
    .unwrap();

    let nc = NcFile::open(&out).unwrap();
    let out_g1 = nc.group("g1").unwrap();
    assert_eq!(
        out_g1
            .attributes
            .iter()
            .find(|a| a.name == "keep_attr")
            .and_then(|a| a.value.as_string()),
        Some("from_g1".to_string())
    );
    assert_eq!(
        nc.read_variable::<f32>("g1/v1")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0, 3.0]
    );
    assert!(nc.group("g2").is_err(), "/g2 must be excluded");
    assert!(nc.group("g3").is_err(), "/g3 must be excluded");

    // Ancestor group of a selected nested group preserves its attributes while siblings are dropped.
    let src_nested = dir.path().join("grouped_nested.nc");
    let out_nested = dir.path().join("subset_nested.nc");
    let mut bn = NcFileBuilder::new();
    let xn = bn.add_dimension("x", 2).unwrap();
    bn.add_group("parent").unwrap();
    bn.add_group("parent/child").unwrap();
    bn.add_group("sibling").unwrap();
    bn.add_group_attribute("parent", "p_attr", NcAttrValue::Chars("from_parent".into()))
        .unwrap();
    bn.add_group_attribute(
        "parent/child",
        "c_attr",
        NcAttrValue::Chars("from_child".into()),
    )
    .unwrap();
    bn.add_group_attribute(
        "sibling",
        "s_attr",
        NcAttrValue::Chars("from_sibling".into()),
    )
    .unwrap();
    let vc = bn
        .add_variable_path::<f32>("parent/child/vc", &[xn])
        .unwrap();
    let vs = bn.add_variable_path::<f32>("sibling/vs", &[xn]).unwrap();
    bn.write_variable(vc, &[7.0_f32, 8.0]).unwrap();
    bn.write_variable(vs, &[9.0_f32, 10.0]).unwrap();
    bn.write(
        std::fs::File::create(&src_nested).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    subset_netcdf(
        &src_nested,
        &out_nested,
        &SubsetOptions {
            groups: Some(vec!["parent/child".into()]),
            ..SubsetOptions::default()
        },
    )
    .unwrap();
    let nc_nested = NcFile::open(&out_nested).unwrap();
    assert_eq!(
        nc_nested
            .group("parent")
            .unwrap()
            .attributes
            .iter()
            .find(|a| a.name == "p_attr")
            .and_then(|a| a.value.as_string()),
        Some("from_parent".to_string())
    );
    assert_eq!(
        nc_nested
            .group("parent/child")
            .unwrap()
            .attributes
            .iter()
            .find(|a| a.name == "c_attr")
            .and_then(|a| a.value.as_string()),
        Some("from_child".to_string())
    );
    assert!(
        nc_nested.group("sibling").is_err(),
        "/sibling must be excluded"
    );
}

#[test]
fn subset_clamps_chunk_shape_to_fixed_out_shape_and_refreshes_filters() {
    use hdf5_core::zfp::{ZfpConfig, ZfpMode};
    use hdf5_core::{FilterDescription, FloatElemKind, FILTER_ZFP};
    use hdf5_writer::{DatasetBuilder, Hdf5Builder, WriteOptions};

    let dir = TempDir::new().unwrap();
    let src = dir.path().join("fixed_large_chunk.nc");
    let out = dir.path().join("fixed_clamped_subset.nc");

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 100).unwrap();
    let u = b.add_unlimited_dimension("t").unwrap();
    let vf = b.add_variable::<f32>("v_fixed", &[x]).unwrap();
    b.set_variable_chunking(vf, vec![40]).unwrap();
    b.set_variable_deflate(vf, Some(3), true).unwrap();
    let vu = b.add_variable::<f32>("v_unlim", &[u]).unwrap();
    b.set_variable_chunking(vu, vec![40]).unwrap();
    let vals: Vec<f32> = (0..100).map(|i| i as f32).collect();
    b.write_variable(vf, &vals).unwrap();
    b.write_variable(vu, &vals).unwrap();
    b.write(
        std::fs::File::create(&src).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    let sub_opts = SubsetOptions {
        hyperslab: BTreeMap::from([
            (
                "x".into(),
                SlabSpec {
                    start: Some(0),
                    stop: Some(10),
                    stride: 1,
                },
            ),
            (
                "t".into(),
                SlabSpec {
                    start: Some(0),
                    stop: Some(10),
                    stride: 1,
                },
            ),
        ]),
        ..SubsetOptions::default()
    };
    let rep = subset_netcdf(&src, &out, &sub_opts).unwrap();
    assert_eq!(
        rep.plan
            .entries
            .iter()
            .find(|e| e.variable == "v_fixed")
            .unwrap()
            .mode,
        CopyMode::Recode
    );

    let out_h5 = Hdf5File::open(&out).unwrap();
    let ds_fixed = out_h5.dataset("/v_fixed").unwrap();
    assert_eq!(ds_fixed.shape(), &[10]);
    assert_eq!(ds_fixed.chunk_shape(), Some(&[10][..]));
    let ds_unlim = out_h5.dataset("/v_unlim").unwrap();
    assert_eq!(ds_unlim.shape(), &[10]);
    assert_eq!(ds_unlim.chunk_shape(), Some(&[40][..]));

    let out_nc = NcFile::open(&out).unwrap();
    assert_eq!(
        out_nc
            .read_variable::<f32>("v_fixed")
            .unwrap()
            .as_slice()
            .unwrap(),
        &vals[..10]
    );

    // Also verify chunk-bound ZFP filter cd_values refresh cleanly when chunk_shape is clamped.
    let src_zfp = dir.path().join("fixed_zfp.nc");
    let out_zfp = dir.path().join("fixed_zfp_subset.nc");
    let zfp_cd = ZfpConfig {
        mode: ZfpMode::Reversible,
    }
    .to_cd_values(FloatElemKind::F32, &[40])
    .unwrap();
    let h5_bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("v_zfp", vec![100], &vals)
                .unwrap()
                .chunked(vec![40])
                .filter(FilterDescription {
                    id: FILTER_ZFP,
                    name: Some("zfp".into()),
                    client_data: zfp_cd,
                }),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    std::fs::write(&src_zfp, h5_bytes).unwrap();

    let zfp_dim_name = NcFile::open(&src_zfp)
        .unwrap()
        .variable("v_zfp")
        .unwrap()
        .dimensions()[0]
        .name
        .clone();
    let zfp_sub = SubsetOptions {
        hyperslab: BTreeMap::from([(
            zfp_dim_name,
            SlabSpec {
                start: Some(0),
                stop: Some(10),
                stride: 1,
            },
        )]),
        ..SubsetOptions::default()
    };
    let zfp_rep = subset_netcdf(&src_zfp, &out_zfp, &zfp_sub).unwrap();
    assert_eq!(zfp_rep.raw_chunks_copied, 0);
    let out_zfp_h5 = Hdf5File::open(&out_zfp).unwrap();
    let zfp_ds = out_zfp_h5.dataset("/v_zfp").unwrap();
    assert_eq!(zfp_ds.shape(), &[10]);
    assert_eq!(zfp_ds.chunk_shape(), Some(&[10][..]));
    assert_eq!(
        zfp_ds.read_array::<f32>().unwrap().as_slice().unwrap(),
        &vals[..10]
    );
}
