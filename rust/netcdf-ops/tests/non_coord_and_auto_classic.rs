use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

use hdf5_reader::Hdf5File;
use netcdf_core::{NcAttrValue, NcAttribute, NcFormat, NcType};
use netcdf_ops::telemetry::{
    profile_chunk_access_sequence, profile_netcdf_read, ProfiledReadOptions,
};
use netcdf_ops::write_api::write_dataset_bytes;
use netcdf_ops::{
    aggregate_netcdf_virtual, analyze_netcdf, concat_netcdf, convert_netcdf_kind,
    create_virtual_variable_file, ensemble_mean, extract_points, rechunk_netcdf, recover_file,
    subset_netcdf, write_dataset, ConcatMode, ConcatOptions, ConvertOptions, CopyMode,
    EnsembleOptions, ExtractConfig, ExtractMethod, OptimizeConfig, RechunkOptions, RecoveryOptions,
    SlabSpec, SubsetOptions, VirtualAggOptions, VirtualSourceInput, WriteDatasetMode,
    WriteDatasetOptions, WriteVarInput,
};
use netcdf_reader::NcFile;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};
use tempfile::TempDir;

fn read_magic4(path: &Path) -> [u8; 4] {
    let mut f = std::fs::File::open(path).unwrap();
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).unwrap();
    magic
}

fn write_non_coord_nc4_file(path: &Path, offset: f32) {
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let lat = b.add_dimension("lat", 2).unwrap();
    let y = b.add_dimension("y", 2).unwrap();
    let lon = b.add_dimension("lon", 3).unwrap();
    let z = b.add_dimension("z", 2).unwrap();
    let tv = b.add_variable::<f64>("time", &[t]).unwrap();
    let yv = b.add_variable::<f64>("y", &[y]).unwrap();
    let lonv = b.add_variable::<f64>("lon", &[lon]).unwrap();
    b.add_variable_attribute(yv, "axis", NcAttrValue::Chars("Y".into()))
        .unwrap();
    b.add_variable_attribute(lonv, "axis", NcAttrValue::Chars("X".into()))
        .unwrap();

    // Root non-coordinate variable `lat(lat, lon)` colliding with hidden dim `lat`.
    let root_lat = b.add_variable::<f32>("lat", &[lat, lon]).unwrap();
    b.set_variable_chunking(root_lat, vec![1, 3]).unwrap();
    b.set_variable_deflate(root_lat, Some(4), true).unwrap();

    // Root non-coordinate variable `z(y, lon)` with 1-D coordinate axes `y` and `lon`.
    let root_z = b.add_variable::<f32>("z", &[y, lon]).unwrap();
    b.set_variable_chunking(root_z, vec![1, 3]).unwrap();

    // Grouped non-coordinate variables `g/lat(g/lat, g/lon)` and `g/z(g/y, g/lon)`.
    let glat = b.add_dimension_path("g/lat", 2).unwrap();
    let gy = b.add_dimension_path("g/y", 2).unwrap();
    let glon = b.add_dimension_path("g/lon", 3).unwrap();
    let _gz_dim = b.add_dimension_path("g/z", 2).unwrap();
    let gyv = b.add_variable_path::<f64>("g/y", &[gy]).unwrap();
    let glonv = b.add_variable_path::<f64>("g/lon", &[glon]).unwrap();
    b.add_variable_attribute(gyv, "axis", NcAttrValue::Chars("Y".into()))
        .unwrap();
    b.add_variable_attribute(glonv, "axis", NcAttrValue::Chars("X".into()))
        .unwrap();
    let g_lat = b.add_variable_path::<f32>("g/lat", &[glat, glon]).unwrap();
    b.set_variable_chunking(g_lat, vec![1, 3]).unwrap();
    b.set_variable_deflate(g_lat, Some(5), false).unwrap();
    let g_z = b.add_variable_path::<f32>("g/z", &[gy, glon]).unwrap();
    b.set_variable_chunking(g_z, vec![1, 3]).unwrap();

    let tvals = vec![offset as f64, (offset + 1.0) as f64];
    let yvals = vec![0.0, 1.0];
    let lonvals = vec![10.0, 20.0, 30.0];
    let lat_data: Vec<f32> = (0..6).map(|i| offset + (i as f32) * 1.5 + 1.0).collect();
    let z_data: Vec<f32> = (0..6).map(|i| offset + (i as f32) * 10.0 + 5.0).collect();
    let glat_data: Vec<f32> = (0..6).map(|i| offset + (i as f32) * 2.0 + 100.0).collect();
    let gz_data: Vec<f32> = (0..6).map(|i| offset + (i as f32) * 10.0 + 500.0).collect();

    b.write_variable(tv, &tvals).unwrap();
    b.write_variable(yv, &yvals).unwrap();
    b.write_variable(lonv, &lonvals).unwrap();
    b.write_variable(root_lat, &lat_data).unwrap();
    b.write_variable(root_z, &z_data).unwrap();
    b.write_variable(gyv, &yvals).unwrap();
    b.write_variable(glonv, &lonvals).unwrap();
    b.write_variable(g_lat, &glat_data).unwrap();
    b.write_variable(g_z, &gz_data).unwrap();
    let _ = z;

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
fn ops_preserve_non_coord_filters_chunks_telemetry_and_values() {
    let dir = TempDir::new().unwrap();
    let in_a = dir.path().join("in_a.nc");
    let in_b = dir.path().join("in_b.nc");
    write_non_coord_nc4_file(&in_a, 0.0);
    write_non_coord_nc4_file(&in_b, 10.0);

    // 1. convert_netcdf_kind must raw-copy `_nc4_non_coord_` chunks and preserve deflate filters.
    let conv_out = dir.path().join("converted.nc");
    let conv_rep =
        convert_netcdf_kind(&in_a, &conv_out, &ConvertOptions::new(NcWriteFormat::Nc4)).unwrap();
    assert!(conv_rep.raw_chunks_copied > 0);
    assert!(conv_rep
        .plan
        .entries
        .iter()
        .any(|e| e.variable == "lat" && e.mode == CopyMode::RawPassthrough));
    assert!(conv_rep
        .plan
        .entries
        .iter()
        .any(|e| e.variable == "g/lat" && e.mode == CopyMode::RawPassthrough));
    let nc_conv = NcFile::open(&conv_out).unwrap();
    let lat_filter_ids: Vec<u16> = nc_conv
        .variable_filters("lat")
        .unwrap()
        .into_iter()
        .map(|f| f.0)
        .collect();
    assert_eq!(lat_filter_ids, vec![2, 1]);
    let glat_filter_ids: Vec<u16> = nc_conv
        .variable_filters("g/lat")
        .unwrap()
        .into_iter()
        .map(|f| f.0)
        .collect();
    assert_eq!(glat_filter_ids, vec![1]);
    assert_eq!(
        nc_conv
            .read_variable::<f32>("lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.5, 4.0, 5.5, 7.0, 8.5]
    );
    assert_eq!(
        nc_conv
            .read_variable::<f32>("g/lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[100.0, 102.0, 104.0, 106.0, 108.0, 110.0]
    );

    // 2. rechunk_netcdf must see source chunks/filters on `_nc4_non_coord_lat` & `g/_nc4_non_coord_lat`.
    let rechunk_out = dir.path().join("rechunked.nc");
    let r_opts = RechunkOptions {
        default_chunks: Some(vec![2, 3]),
        deflate_level: Some(3),
        ..Default::default()
    };
    let _ = rechunk_netcdf(&in_a, &rechunk_out, &r_opts).unwrap();
    let nc_rech = NcFile::open(&rechunk_out).unwrap();
    assert!(nc_rech
        .variable_filters("lat")
        .unwrap()
        .iter()
        .any(|f| f.0 == 1));
    assert_eq!(
        nc_rech
            .chunk_manifest("g/lat")
            .unwrap()
            .unwrap()
            .chunk_shape,
        vec![2, 3]
    );

    // 3. subset_netcdf must read and copy `_nc4_non_coord_lat` and `g/_nc4_non_coord_lat`.
    let sub_out = dir.path().join("subset.nc");
    let sub_opts = SubsetOptions {
        hyperslab: BTreeMap::from([(
            "lon".into(),
            SlabSpec {
                start: Some(1),
                stop: Some(3),
                stride: 1,
            },
        )]),
        ..Default::default()
    };
    let _ = subset_netcdf(&in_a, &sub_out, &sub_opts).unwrap();
    let nc_sub = NcFile::open(&sub_out).unwrap();
    assert_eq!(
        nc_sub
            .read_variable::<f32>("lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[2.5, 4.0, 7.0, 8.5]
    );

    // 4. concat_netcdf (NewDim) must read/copy `_nc4_non_coord_` variables without opening hidden i32 scales.
    let cat_out = dir.path().join("concat.nc");
    let cat_opts = ConcatOptions {
        dim: "ens".into(),
        mode: ConcatMode::NewDim,
        ..Default::default()
    };
    let _ = concat_netcdf(&[in_a.clone(), in_b.clone()], &cat_out, &cat_opts).unwrap();
    let nc_cat = NcFile::open(&cat_out).unwrap();
    assert_eq!(nc_cat.variable("lat").unwrap().shape(), [2, 2, 3]);
    assert_eq!(nc_cat.variable("g/lat").unwrap().shape(), [2, 2, 3]);

    // 5. extract_points direct chunk path must read `_nc4_non_coord_z` and `g/_nc4_non_coord_z`.
    let mut cfg_root = ExtractConfig::new("z");
    cfg_root.method = ExtractMethod::Nearest;
    let pts_root = extract_points(&in_a, &cfg_root, &[1.0], &[30.0]).unwrap();
    assert_eq!(pts_root.values, vec![55.0]);
    assert_eq!(pts_root.report.planned_chunks, 1);

    let mut cfg_grp = ExtractConfig::new("g/z");
    cfg_grp.method = ExtractMethod::Nearest;
    let pts_grp = extract_points(&in_a, &cfg_grp, &[1.0], &[30.0]).unwrap();
    assert_eq!(pts_grp.values, vec![550.0]);
    assert_eq!(pts_grp.report.planned_chunks, 1);

    // 6. ensemble_mean must work on `_nc4_non_coord_` variables.
    let ens_out = dir.path().join("ens.nc");
    let ens_opts = EnsembleOptions {
        variables: Some(vec!["lat".into(), "g/lat".into()]),
        ..Default::default()
    };
    let _ = ensemble_mean(&[in_a.clone(), in_b], &ens_out, &ens_opts).unwrap();
    let nc_ens = NcFile::open(&ens_out).unwrap();
    assert_eq!(
        nc_ens
            .read_variable::<f64>("lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[6.0, 7.5, 9.0, 10.5, 12.0, 13.5]
    );
    assert_eq!(
        nc_ens
            .read_variable::<f64>("g/lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[105.0, 107.0, 109.0, 111.0, 113.0, 115.0]
    );

    // 7. optimize::analyze_netcdf must inspect `_nc4_non_coord_lat` chunking & filters.
    let mut opt_cfg = OptimizeConfig::default();
    opt_cfg.variables = Some(vec!["lat".into()]);
    opt_cfg.min_variable_bytes = 0;
    let opt = analyze_netcdf(&in_a, &opt_cfg).unwrap();
    let lat_adv = opt.variables.iter().find(|v| v.name == "lat").unwrap();
    assert_eq!(lat_adv.current_chunks, Some(vec![1, 3]));
    assert!(!lat_adv.current_filters.is_empty());

    // 8. telemetry must resolve both explicit and auto-discovered `_nc4_non_coord_` variables.
    let tel_all = profile_netcdf_read(&in_a, None, ProfiledReadOptions::default()).unwrap();
    assert!(tel_all.variables.iter().any(|v| v.name == "lat"));
    assert!(tel_all.variables.iter().any(|v| v.name == "g/lat"));
    let tel_seq =
        profile_chunk_access_sequence(&in_a, "g/lat", &[vec![0, 0], vec![1, 0], vec![0, 0]], 12, 1)
            .unwrap();
    assert!(tel_seq.re_decode_count > 0);
}

#[test]
fn write_dataset_append_handles_root_and_grouped_non_coord_collisions() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("append_non_coord.nc");

    // Seed an NC4 file with unlimited hidden dim `lat`, root dim `time`, and subgroup `g/lat`.
    {
        let mut b = NcFileBuilder::new();
        let lat = b.add_unlimited_dimension("lat").unwrap();
        let time = b.add_dimension("time", 2).unwrap();
        let lon = b.add_dimension("lon", 3).unwrap();
        let glat = b.add_dimension_path("g/lat", 2).unwrap();
        let glon = b.add_dimension_path("g/lon", 3).unwrap();
        let v = b.add_variable::<f32>("base", &[lat, lon]).unwrap();
        let gv = b.add_variable_path::<f32>("g/base", &[glat, glon]).unwrap();
        let tv = b.add_variable::<f64>("time", &[time]).unwrap();
        b.write_variable(v, &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        b.write_variable(gv, &[10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0])
            .unwrap();
        b.write_variable(tv, &[0.0f64, 1.0]).unwrap();
        let f = std::fs::File::create(&path).unwrap();
        b.write(
            f,
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();
    }

    // Append `lat(time)` (dim `time` != var `lat`, colliding with hidden unlimited scale `lat`)
    // AND `g/lat(g/lat, g/lon)` (grouped collision -> `g/_nc4_non_coord_lat`) via filtered path.
    let mut var_encodings = BTreeMap::new();
    var_encodings.insert(
        "lat".to_string(),
        netcdf_ops::VarEncodingOptions {
            compression: Some("zstd".to_string()),
            complevel: Some(3),
            ..Default::default()
        },
    );
    let new_vars = vec![
        WriteVarInput {
            name: "lat".into(),
            dim_names: vec!["time".into()],
            dtype: NcType::Float,
            shape: vec![2],
            data_le: [45.0f32, -45.0]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            chunk_shape: Some(vec![2]),
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        },
        WriteVarInput {
            name: "g/lat".into(),
            dim_names: vec!["g/lat".into(), "g/lon".into()],
            dtype: NcType::Float,
            shape: vec![2, 3],
            data_le: [11.0f32, 12.0, 13.0, 14.0, 15.0, 16.0]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            chunk_shape: Some(vec![1, 3]),
            deflate_level: Some(4),
            shuffle: true,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        },
    ];
    let opts = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        var_encodings,
        ..Default::default()
    };
    write_dataset(&path, &[], &new_vars, &opts).unwrap();

    let h5 = Hdf5File::open(&path).unwrap();
    assert!(h5.dataset("/_nc4_non_coord_lat").is_ok());
    assert!(h5.dataset("/g/_nc4_non_coord_lat").is_ok());

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("lat").unwrap().as_slice().unwrap(),
        &[45.0, -45.0]
    );
    assert_eq!(
        nc.read_variable::<f32>("g/lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    );
}

#[test]
fn auto_classic_contract_is_unified_across_ops_rechunk_ensemble_and_write_api() {
    let dir = TempDir::new().unwrap();

    // Small classic f32 fixture.
    let classic_in = dir.path().join("classic_f32.nc");
    {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 4).unwrap();
        let v = b.add_variable::<f32>("v", &[x]).unwrap();
        b.write_variable(v, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let f = std::fs::File::create(&classic_in).unwrap();
        b.write(
            f,
            NcWriteOptions {
                format: NcWriteFormat::Classic,
            },
        )
        .unwrap();
    }

    // CDF-5 i64 + u16 attribute fixture.
    let cdf5_in = dir.path().join("cdf5_i64.nc");
    {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 3).unwrap();
        let v = b.add_variable::<i64>("v", &[x]).unwrap();
        b.add_attribute("uattr", NcAttrValue::UShorts(vec![7, 8]))
            .unwrap();
        b.add_variable_attribute(v, "v_u64", NcAttrValue::UInt64s(vec![99]))
            .unwrap();
        b.write_variable(v, &[10i64, -20, 30]).unwrap();
        let f = std::fs::File::create(&cdf5_in).unwrap();
        b.write(
            f,
            NcWriteOptions {
                format: NcWriteFormat::Cdf5,
            },
        )
        .unwrap();
    }

    // 1. convert_netcdf_kind with AutoClassic on small f32 -> Classic ("NETCDF3_CLASSIC", CDF\x01).
    let conv_classic = dir.path().join("conv_classic.nc");
    let rep_classic = convert_netcdf_kind(
        &classic_in,
        &conv_classic,
        &ConvertOptions::new(NcWriteFormat::AutoClassic),
    )
    .unwrap();
    assert_eq!(rep_classic.plan.target_format, "NETCDF3_CLASSIC");
    assert_eq!(read_magic4(&conv_classic), *b"CDF\x01");
    assert_eq!(
        NcFile::open(&conv_classic).unwrap().format(),
        NcFormat::Classic
    );

    // 2. convert_netcdf_kind with AutoClassic on CDF-5 i64 -> Cdf5 ("NETCDF3_64BIT_DATA", CDF\x05).
    let conv_cdf5 = dir.path().join("conv_cdf5.nc");
    let rep_cdf5 = convert_netcdf_kind(
        &cdf5_in,
        &conv_cdf5,
        &ConvertOptions::new(NcWriteFormat::AutoClassic),
    )
    .unwrap();
    assert_eq!(rep_cdf5.plan.target_format, "NETCDF3_64BIT_DATA");
    assert_eq!(read_magic4(&conv_cdf5), *b"CDF\x05");
    assert_eq!(
        NcFile::open(&conv_cdf5)
            .unwrap()
            .read_variable::<i64>("v")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10, -20, 30]
    );

    // 3. rechunk_netcdf with AutoClassic accepts i64 -> CDF\x05 and small f32 -> CDF\x01.
    let rech_classic = dir.path().join("rech_classic.nc");
    rechunk_netcdf(
        &classic_in,
        &rech_classic,
        &RechunkOptions {
            format: Some(NcWriteFormat::AutoClassic),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(read_magic4(&rech_classic), *b"CDF\x01");

    let rech_cdf5 = dir.path().join("rech_cdf5.nc");
    rechunk_netcdf(
        &cdf5_in,
        &rech_cdf5,
        &RechunkOptions {
            format: Some(NcWriteFormat::AutoClassic),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(read_magic4(&rech_cdf5), *b"CDF\x05");

    // 4. ensemble_mean with AutoClassic reports NETCDF3_CLASSIC + writes CDF\x01 on f32,
    //    and promotes to NETCDF3_64BIT_DATA + CDF\x05 when passthrough coord uses i64.
    let ens_classic = dir.path().join("ens_classic.nc");
    let ens_rep = ensemble_mean(
        &[classic_in.clone(), classic_in.clone()],
        &ens_classic,
        &EnsembleOptions {
            format: Some(NcWriteFormat::AutoClassic),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ens_rep.target_format, "NETCDF3_CLASSIC");
    assert_eq!(read_magic4(&ens_classic), *b"CDF\x01");

    let ens_i64_in = dir.path().join("ens_i64_coord.nc");
    {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 3).unwrap();
        let xv = b.add_variable::<i64>("x", &[x]).unwrap();
        let vv = b.add_variable::<f32>("v", &[x]).unwrap();
        b.write_variable(xv, &[1i64, 2, 3]).unwrap();
        b.write_variable(vv, &[2.0f32, 4.0, 6.0]).unwrap();
        let f = std::fs::File::create(&ens_i64_in).unwrap();
        b.write(
            f,
            NcWriteOptions {
                format: NcWriteFormat::Cdf5,
            },
        )
        .unwrap();
    }
    let ens_cdf5 = dir.path().join("ens_cdf5.nc");
    let ens_cdf5_rep = ensemble_mean(
        &[ens_i64_in.clone(), ens_i64_in],
        &ens_cdf5,
        &EnsembleOptions {
            format: Some(NcWriteFormat::AutoClassic),
            include_coords: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(ens_cdf5_rep.target_format, "NETCDF3_64BIT_DATA");
    assert_eq!(read_magic4(&ens_cdf5), *b"CDF\x05");

    // 5. write_dataset and write_dataset_bytes with AutoClassic write Classic / CDF-5 (never Nc4),
    //    and reject mode='a' cleanly.
    let w_classic = dir.path().join("write_auto_classic.nc");
    let f32_var = vec![WriteVarInput {
        name: "v".into(),
        dim_names: vec!["x".into()],
        dtype: NcType::Float,
        shape: vec![2],
        data_le: [1.0f32, 2.0]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        chunk_shape: None,
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    let w_opts = WriteDatasetOptions {
        format: NcWriteFormat::AutoClassic,
        ..Default::default()
    };
    let w_rep = write_dataset(&w_classic, &[("x".into(), 2)], &f32_var, &w_opts).unwrap();
    assert_eq!(w_rep.format, "Classic");
    assert_eq!(read_magic4(&w_classic), *b"CDF\x01");
    let (mem_fmt, mem_bytes) = write_dataset_bytes(&[("x".into(), 2)], &f32_var, &w_opts).unwrap();
    assert_eq!(mem_fmt, "Classic");
    assert_eq!(&mem_bytes[..4], b"CDF\x01");

    let w_cdf5 = dir.path().join("write_auto_cdf5.nc");
    let i64_var = vec![WriteVarInput {
        name: "v".into(),
        dim_names: vec!["x".into()],
        dtype: NcType::Int64,
        shape: vec![2],
        data_le: [10i64, 20]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        chunk_shape: None,
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: vec![NcAttribute {
            name: "u8".into(),
            value: NcAttrValue::UBytes(vec![5]),
        }],
        packing: None,
    }];
    let w_cdf5_rep = write_dataset(&w_cdf5, &[("x".into(), 2)], &i64_var, &w_opts).unwrap();
    assert_eq!(w_cdf5_rep.format, "Cdf5");
    assert_eq!(read_magic4(&w_cdf5), *b"CDF\x05");
    let (mem_cdf5_fmt, mem_cdf5_bytes) =
        write_dataset_bytes(&[("x".into(), 2)], &i64_var, &w_opts).unwrap();
    assert_eq!(mem_cdf5_fmt, "Cdf5");
    assert_eq!(&mem_cdf5_bytes[..4], b"CDF\x05");

    let bad_append = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        format: NcWriteFormat::AutoClassic,
        ..Default::default()
    };
    assert!(write_dataset(&w_classic, &[("x".into(), 2)], &f32_var, &bad_append).is_err());
}

#[test]
fn recovery_virtual_agg_and_plain_hdf5_telemetry_handle_non_coord_paths() {
    let dir = TempDir::new().unwrap();
    let src_a = dir.path().join("vds_a.nc");
    let src_b = dir.path().join("vds_b.nc");

    let write_time_lat_file = |path: &Path, offset: f32| {
        let mut b = NcFileBuilder::new();
        let time = b.add_dimension("time", 2).unwrap();
        let lat = b.add_dimension("lat", 2).unwrap();
        let lon = b.add_dimension("lon", 3).unwrap();
        let tv = b.add_variable::<f64>("time", &[time]).unwrap();
        let lonv = b.add_variable::<f64>("lon", &[lon]).unwrap();
        // Root non-coordinate variable `lat(time, lon)` stored at `/_nc4_non_coord_lat`.
        let latv = b.add_variable::<f32>("lat", &[time, lon]).unwrap();
        b.set_variable_chunking(latv, vec![1, 3]).unwrap();
        b.set_variable_deflate(latv, Some(4), true).unwrap();
        // Grouped non-coordinate variable `g/lat(g/lat, g/lon)` stored at `/g/_nc4_non_coord_lat`.
        let glat = b.add_dimension_path("g/lat", 2).unwrap();
        let glon = b.add_dimension_path("g/lon", 3).unwrap();
        let glatv = b.add_variable_path::<f32>("g/lat", &[glat, glon]).unwrap();
        b.set_variable_chunking(glatv, vec![1, 3]).unwrap();
        b.set_variable_deflate(glatv, Some(4), false).unwrap();

        b.write_variable(tv, &[offset as f64, (offset + 1.0) as f64])
            .unwrap();
        b.write_variable(lonv, &[10.0, 20.0, 30.0]).unwrap();
        let lat_vals: Vec<f32> = (0..6).map(|i| offset + i as f32 + 1.0).collect();
        let glat_vals: Vec<f32> = (0..6).map(|i| offset + i as f32 + 100.0).collect();
        b.write_variable(latv, &lat_vals).unwrap();
        b.write_variable(glatv, &glat_vals).unwrap();
        let _ = lat;
        let f = std::fs::File::create(path).unwrap();
        b.write(
            f,
            NcWriteOptions {
                format: NcWriteFormat::Nc4,
            },
        )
        .unwrap();
    };

    write_time_lat_file(&src_a, 0.0);
    write_time_lat_file(&src_b, 10.0);

    // 1. recover_file must resolve `_nc4_non_coord_lat` and `g/_nc4_non_coord_lat` cleanly.
    let rec_out = dir.path().join("recovered.nc");
    let _ = recover_file(&src_a, &rec_out, &RecoveryOptions::default()).unwrap();
    let nc_rec = NcFile::open(&rec_out).unwrap();
    assert_eq!(
        nc_rec
            .read_variable::<f32>("lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(
        nc_rec
            .read_variable::<f32>("g/lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    );

    // 2. virtual_agg must target `/_nc4_non_coord_lat` instead of hidden i32 `/lat`.
    let vds_single = dir.path().join("vds_single.nc");
    let _ = create_virtual_variable_file(
        &vds_single,
        "lat",
        &[
            VirtualSourceInput {
                path: src_a.to_string_lossy().into_owned(),
                var_name: "lat".into(),
                shape: vec![2, 3],
            },
            VirtualSourceInput {
                path: src_b.to_string_lossy().into_owned(),
                var_name: "lat".into(),
                shape: vec![2, 3],
            },
        ],
        &VirtualAggOptions::default(),
    )
    .unwrap();
    let nc_vds1 = NcFile::open(&vds_single).unwrap();
    assert_eq!(
        nc_vds1
            .read_variable::<f32>("lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    );

    let vds_agg = dir.path().join("vds_agg.nc");
    let _ = aggregate_netcdf_virtual(
        &[src_a.as_path(), src_b.as_path()],
        &vds_agg,
        &VirtualAggOptions::default(),
    )
    .unwrap();
    let nc_vds2 = NcFile::open(&vds_agg).unwrap();
    assert_eq!(
        nc_vds2
            .read_variable::<f32>("lat")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    );

    // 3. profile_netcdf_read(None) on a plain HDF5 file must NOT strip `_nc4_non_coord_` prefix.
    let plain_h5 = dir.path().join("plain_non_coord.h5");
    {
        use hdf5_writer::{DatasetBuilder, Hdf5Builder, WriteOptions};
        let plan = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("_nc4_non_coord_foo", vec![2], &[42.0_f32, 84.0])
                    .unwrap(),
            )
            .into_plan()
            .unwrap();
        let bytes = plan.encode(WriteOptions::default()).unwrap();
        std::fs::write(&plain_h5, bytes).unwrap();
    }
    let tel_plain = profile_netcdf_read(&plain_h5, None, ProfiledReadOptions::default()).unwrap();
    assert!(
        tel_plain
            .variables
            .iter()
            .any(|v| v.name == "_nc4_non_coord_foo"),
        "expected plain HDF5 dataset name preserved, got {:?}",
        tel_plain
            .variables
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
    );
}
