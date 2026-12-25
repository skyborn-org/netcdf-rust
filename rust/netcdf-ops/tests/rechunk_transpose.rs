use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use netcdf_ops::rechunk::{
    plan_two_stage_rechunk, rechunk_netcdf, transpose_netcdf, RechunkOptions, TwoStageRechunkConfig,
};
use netcdf_reader::NcFile;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};
use tempfile::TempDir;

fn make_3d_fixture(path: &Path, shape: [u64; 3], chunks: [u64; 3]) -> Vec<f32> {
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", shape[0]).unwrap();
    let y = b.add_dimension("lat", shape[1]).unwrap();
    let x = b.add_dimension("lon", shape[2]).unwrap();
    let v = b.add_variable::<f32>("field", &[t, y, x]).unwrap();
    b.set_variable_chunking(v, chunks.to_vec()).unwrap();
    b.set_variable_deflate(v, Some(1), true).unwrap();
    b.set_variable_fill_value(v, -999.0_f32).unwrap();

    let total = (shape[0] * shape[1] * shape[2]) as usize;
    let data: Vec<f32> = (0..total).map(|i| (i as f32) * 0.5 - 12.25).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(path).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    data
}

#[test]
fn orthogonal_rechunk_and_transpose_two_stage_bit_identical() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src.nc");
    let dst = dir.path().join("dst.nc");
    let spill = dir.path().join("spill");
    fs::create_dir_all(&spill).unwrap();

    let shape = [64u64, 32, 32];
    let src_data = make_3d_fixture(&src, shape, [1, 32, 32]);

    // Total array = 64 * 32 * 32 * 4 = 262_144 bytes.
    // Force two-stage spill with a tight budget of 65_536 bytes.
    let cfg =
        TwoStageRechunkConfig::new(shape.to_vec(), vec![1, 32, 32], vec![64, 8, 8], 4, 65_536);
    let plan = plan_two_stage_rechunk(&cfg).unwrap();
    assert_eq!(plan.stage_count, 2);
    assert!(plan.estimated_peak_bytes <= 65_536);
    assert!(plan.estimated_spill_bytes > 0);

    // Without explicit temp_dir, two-stage plan must refuse to silently spill to system temp.
    let mut no_tmp = RechunkOptions::default();
    no_tmp
        .variable_chunks
        .insert("field".into(), vec![64, 8, 8]);
    no_tmp.max_mem_bytes = Some(65_536);
    assert!(rechunk_netcdf(&src, &dst, &no_tmp).is_err());

    let mut opts = RechunkOptions::default();
    opts.variable_chunks.insert("field".into(), vec![64, 8, 8]);
    opts.max_mem_bytes = Some(65_536);
    opts.temp_dir = Some(spill.clone());
    opts.deflate_level = Some(3);
    opts.shuffle = true;
    let rep = rechunk_netcdf(&src, &dst, &opts).unwrap();
    assert_eq!(rep.max_stage_count, 2);
    assert!(rep.spill_files_created > 0);
    // All staging files must be cleaned up on completion.
    assert_eq!(fs::read_dir(&spill).unwrap().count(), 0);

    let out_nc = NcFile::open(&dst).unwrap();
    let out_arr = out_nc.read_variable::<f32>("field").unwrap();
    assert_eq!(out_arr.shape(), &[64, 32, 32]);
    assert_eq!(out_arr.as_slice().unwrap(), src_data.as_slice());

    // Now test transpose (time, lat, lon) -> (lat, lon, time) under tight memory.
    let dst_t = dir.path().join("transposed.nc");
    let mut orders = BTreeMap::new();
    orders.insert("field".into(), vec![1, 2, 0]);
    let mut t_opts = RechunkOptions::default();
    t_opts
        .variable_chunks
        .insert("field".into(), vec![8, 8, 64]);
    t_opts.max_mem_bytes = Some(65_536);
    t_opts.temp_dir = Some(spill.clone());
    let trep = transpose_netcdf(&src, &dst_t, orders, t_opts).unwrap();
    assert_eq!(trep.max_stage_count, 2);
    assert_eq!(fs::read_dir(&spill).unwrap().count(), 0);

    let t_nc = NcFile::open(&dst_t).unwrap();
    let t_arr = t_nc.read_variable::<f32>("field").unwrap();
    assert_eq!(t_arr.shape(), &[32, 32, 64]);
    for it in 0..64usize {
        for iy in 0..32usize {
            for ix in 0..32usize {
                let expected = src_data[it * 32 * 32 + iy * 32 + ix];
                assert_eq!(t_arr[[iy, ix, it]], expected);
            }
        }
    }
}

#[test]
fn single_pass_creates_zero_spill_files_and_non_aligned_edges_match() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src_edge.nc");
    let dst = dir.path().join("dst_edge.nc");
    let spill = dir.path().join("spill_empty");
    fs::create_dir_all(&spill).unwrap();

    let shape = [13u64, 11, 9];
    let src_data = make_3d_fixture(&src, shape, [5, 4, 4]);
    let mut opts = RechunkOptions::default();
    opts.variable_chunks.insert("field".into(), vec![7, 5, 3]);
    opts.max_mem_bytes = Some(16 * 1024 * 1024);
    opts.temp_dir = Some(spill.clone());

    let rep = rechunk_netcdf(&src, &dst, &opts).unwrap();
    assert_eq!(rep.max_stage_count, 1);
    assert_eq!(rep.spill_files_created, 0);
    assert_eq!(fs::read_dir(&spill).unwrap().count(), 0);

    let out_nc = NcFile::open(&dst).unwrap();
    let out_arr = out_nc.read_variable::<f32>("field").unwrap();
    assert_eq!(out_arr.as_slice().unwrap(), src_data.as_slice());
}

#[test]
fn plan_dry_run_reports_metrics() {
    let cfg = TwoStageRechunkConfig::new(
        vec![256, 64, 64],
        vec![1, 64, 64],
        vec![256, 8, 8],
        4,
        512 * 1024,
    );
    let plan = plan_two_stage_rechunk(&cfg).unwrap();
    assert_eq!(plan.stage_count, 2);
    assert!(plan.estimated_peak_bytes <= 512 * 1024);
    let json = plan.to_json();
    assert!(json.contains("\"stage_count\":2"));
    assert!(json.contains("\"intermediate_chunks\""));
}

#[test]
fn explicit_deflate_zero_clears_inherited_filters() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("src_comp.nc");
    let dst = dir.path().join("dst_uncomp.nc");
    let src_data = make_3d_fixture(&src, [8, 8, 8], [4, 4, 4]);
    assert!(!hdf5_reader::Hdf5File::open(&src)
        .unwrap()
        .dataset("/field")
        .unwrap()
        .filters()
        .is_empty());

    let mut opts = RechunkOptions::default();
    opts.variable_chunks.insert("field".into(), vec![2, 8, 8]);
    opts.deflate_level = Some(0);
    opts.shuffle = false;
    opts.fletcher32 = false;
    opts.max_mem_bytes = Some(4 * 1024 * 1024);
    rechunk_netcdf(&src, &dst, &opts).unwrap();

    let out_h5 = hdf5_reader::Hdf5File::open(&dst).unwrap();
    assert!(out_h5.dataset("/field").unwrap().filters().is_empty());
    let out_nc = NcFile::open(&dst).unwrap();
    assert_eq!(
        out_nc
            .read_variable::<f32>("field")
            .unwrap()
            .as_slice()
            .unwrap(),
        src_data.as_slice()
    );
}

#[test]
fn nested_group_ancestor_dim_rechunks_cleanly() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("nested_src.nc");
    let dst = dir.path().join("nested_dst.nc");
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", 4).unwrap();
    let x = b.add_dimension_path("sub/x", 6).unwrap();
    let v = b.add_variable_path::<f32>("sub/temp", &[t, x]).unwrap();
    b.set_variable_chunking(v, vec![2, 3]).unwrap();
    let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.5).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(&src).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    let mut opts = RechunkOptions::default();
    opts.variable_chunks.insert("sub/temp".into(), vec![4, 2]);
    opts.max_mem_bytes = Some(1024 * 1024);
    rechunk_netcdf(&src, &dst, &opts).unwrap();

    let out_nc = NcFile::open(&dst).unwrap();
    assert_eq!(
        out_nc
            .read_variable::<f32>("sub/temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        data.as_slice()
    );
}

#[test]
fn rechunk_preserves_inherited_deflate_when_toggling_shuffle_or_fletcher32() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("deflate_src.nc");
    let dst = dir.path().join("deflate_dst.nc");
    let mut b = NcFileBuilder::new();
    let y = b.add_dimension("y", 8).unwrap();
    let x = b.add_dimension("x", 8).unwrap();
    let v = b.add_variable::<f32>("field", &[y, x]).unwrap();
    b.set_variable_chunking(v, vec![4, 4]).unwrap();
    b.set_variable_deflate(v, Some(4), false).unwrap();
    let data: Vec<f32> = (0..64).map(|i| i as f32).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(&src).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    let mut opts = RechunkOptions::default();
    opts.variable_chunks.insert("field".into(), vec![8, 4]);
    opts.deflate_level = None;
    opts.shuffle = true;
    opts.fletcher32 = true;
    opts.max_mem_bytes = Some(4 * 1024 * 1024);
    rechunk_netcdf(&src, &dst, &opts).unwrap();

    let out_h5 = hdf5_reader::Hdf5File::open(&dst).unwrap();
    let ds = out_h5.dataset("/field").unwrap();
    let ids: Vec<u16> = ds.filters().iter().map(|f| f.id).collect();
    assert!(
        ids.contains(&hdf5_core::FILTER_SHUFFLE),
        "missing shuffle: {ids:?}"
    );
    assert!(
        ids.contains(&hdf5_core::FILTER_DEFLATE),
        "inherited deflate dropped: {ids:?}"
    );
    assert!(
        ids.contains(&hdf5_core::FILTER_FLETCHER32),
        "missing fletcher32: {ids:?}"
    );
}

#[test]
fn plain_hdf5_without_dim_scales_rechunks_cleanly() {
    use hdf5_core::{ByteOrder, Datatype};
    use hdf5_writer::{StreamingDatasetDef, StreamingHdf5Writer, WriteOptions};

    let dir = TempDir::new().unwrap();
    let src = dir.path().join("plain_rechunk.h5");
    let dst = dir.path().join("plain_rechunk_out.nc");

    let vals: Vec<f32> = (0..48).map(|i| i as f32 * 0.25).collect();
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in &vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let dt = Datatype::FloatingPoint {
        size: 4,
        byte_order: ByteOrder::LittleEndian,
    };
    let def = StreamingDatasetDef::new("field", dt, vec![8, 6]).chunked(vec![4, 3]);
    let mut w = StreamingHdf5Writer::create(
        fs::File::create(&src).unwrap(),
        vec![def],
        vec![],
        vec![],
        WriteOptions::default(),
    )
    .unwrap();
    let id = w.dataset_id("field").unwrap();
    w.write_slab(id, &[0, 0], &[8, 6], &bytes).unwrap();
    let _ = w.finish().unwrap();

    let mut opts = RechunkOptions::default();
    opts.variable_chunks.insert("field".into(), vec![2, 6]);
    opts.max_mem_bytes = Some(4 * 1024 * 1024);
    rechunk_netcdf(&src, &dst, &opts).unwrap();

    let out_h5 = hdf5_reader::Hdf5File::open(&dst).unwrap();
    assert_eq!(
        out_h5.dataset("/field").unwrap().chunk_shape(),
        Some(&[2u64, 6][..])
    );
    let out_nc = NcFile::open(&dst).unwrap();
    assert_eq!(
        out_nc
            .read_variable::<f32>("field")
            .unwrap()
            .as_slice()
            .unwrap(),
        vals.as_slice()
    );
}

#[test]
fn chunk_geometry_filters_refresh_across_rechunk_transpose_convert_and_concat_new_dim() {
    use netcdf_ops::filters::{resolve_var_filters, VarFilterOptions};
    use netcdf_ops::ops::{
        concat_netcdf, convert_netcdf_kind, ConcatMode, ConcatOptions, ConvertOptions, VarOverride,
    };
    use netcdf_writer::NcFileBuilder;

    let dir = TempDir::new().unwrap();
    let vals: Vec<f32> = (0..32).map(|i| (i as f32) * 0.5 + 1.0).collect();

    for codec in ["lzf", "nbit", "scaleoffset", "szip", "zfp", "sz3"] {
        let src = dir.path().join(format!("src_{codec}.nc"));
        let mut b = NcFileBuilder::new();
        let y = b.add_dimension("y", 4).unwrap();
        let x = b.add_dimension("x", 8).unwrap();
        let v = b.add_variable::<f32>("v", &[y, x]).unwrap();
        b.set_variable_chunking(v, vec![4, 8]).unwrap();
        let flts = resolve_var_filters(
            &netcdf_core::NcType::Float,
            Some(&[4, 8]),
            None,
            VarFilterOptions {
                compression: Some(codec),
                ..Default::default()
            },
        )
        .unwrap();
        for flt in flts {
            b.add_variable_filter(v, flt).unwrap();
        }
        b.write_variable(v, &vals).unwrap();
        b.write(
            fs::File::create(&src).unwrap(),
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();

        // 1. rechunk_netcdf
        let out_rechunk = dir.path().join(format!("rechunk_{codec}.nc"));
        let mut ropts = RechunkOptions::default();
        ropts.variable_chunks.insert("v".into(), vec![2, 4]);
        rechunk_netcdf(&src, &out_rechunk, &ropts).unwrap();
        let r_nc = NcFile::open(&out_rechunk).unwrap();
        let r_vals = r_nc.read_variable::<f32>("v").unwrap();
        assert_eq!(r_vals.shape(), &[4, 8]);
        assert_eq!(
            r_vals.as_slice().unwrap(),
            vals.as_slice(),
            "rechunk {codec}"
        );

        // 2. transpose_netcdf
        let out_trans = dir.path().join(format!("trans_{codec}.nc"));
        let mut orders = BTreeMap::new();
        orders.insert("v".into(), vec![1, 0]);
        transpose_netcdf(&src, &out_trans, orders, RechunkOptions::default()).unwrap();
        let t_nc = NcFile::open(&out_trans).unwrap();
        let t_vals = t_nc.read_variable::<f32>("v").unwrap();
        assert_eq!(t_vals.shape(), &[8, 4]);
        for iy in 0..4usize {
            for ix in 0..8usize {
                assert_eq!(t_vals.as_slice().unwrap()[ix * 4 + iy], vals[iy * 8 + ix]);
            }
        }

        // 3. convert_netcdf_kind with chunk_shape override
        let out_conv = dir.path().join(format!("conv_{codec}.nc"));
        let mut copts = ConvertOptions::new(NcWriteFormat::Nc4);
        copts.var_overrides.insert(
            "v".into(),
            VarOverride {
                chunk_shape: Some(vec![2, 8]),
                ..Default::default()
            },
        );
        convert_netcdf_kind(&src, &out_conv, &copts).unwrap();
        let c_nc = NcFile::open(&out_conv).unwrap();
        let c_vals = c_nc.read_variable::<f32>("v").unwrap();
        assert_eq!(
            c_vals.as_slice().unwrap(),
            vals.as_slice(),
            "convert {codec}"
        );

        // 4. concat_netcdf(ConcatMode::NewDim)
        let out_cat = dir.path().join(format!("cat_{codec}.nc"));
        let cat_opts = ConcatOptions {
            mode: ConcatMode::NewDim,
            dim: "member".into(),
            ..Default::default()
        };
        concat_netcdf(&[&src, &src], &out_cat, &cat_opts).unwrap();
        let k_nc = NcFile::open(&out_cat).unwrap();
        let k_vals = k_nc.read_variable::<f32>("v").unwrap();
        assert_eq!(k_vals.shape(), &[2, 4, 8]);
        assert_eq!(&k_vals.as_slice().unwrap()[..32], vals.as_slice());
        assert_eq!(&k_vals.as_slice().unwrap()[32..], vals.as_slice());
    }
}
