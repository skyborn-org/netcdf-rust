#![cfg(feature = "cf")]

use ndarray::ArrayD;
use netcdf_reader::cf::adapters::{
    extract_wrf_crs, extract_wrf_crs_with_config, fvcom_connectivity_from_file, fvcom_to_csr,
    gctp_dms_to_degrees, gctp_to_cf_crs, icon_cell_coords_to_degrees, icon_connectivity_from_file,
    icon_to_csr, mpas_connectivity_from_file, mpas_to_csr, parse_hdfeos5_from_file, parse_odl,
    parse_struct_metadata, parse_struct_metadata_chunks, resolve_wrf_stagger, unstagger_dim_name,
    CalibrationKind, CalibrationParams, GctpProjection, OdlLimits, WrfCrsConfig, WrfStagger,
};
use netcdf_reader::cf::{
    discover_sgrid_topologies, discover_ugrid_topologies, extract_crs, RawIntegerArray,
};
use netcdf_reader::unpack::UnpackParams;
use netcdf_reader::{NcAttrValue, NcAttribute, NcDimension, NcFile, NcGroup, NcType, NcVariable};

fn make_var(
    name: &str,
    dims: Vec<(&str, u64)>,
    dtype: NcType,
    attributes: Vec<NcAttribute>,
) -> NcVariable {
    NcVariable {
        name: name.to_string(),
        dimensions: dims
            .into_iter()
            .map(|(dname, size)| NcDimension {
                name: dname.to_string(),
                size,
                is_unlimited: false,
            })
            .collect(),
        dtype,
        attributes,
        data_offset: 0,
        _data_size: 0,
        is_record_var: false,
        record_size: 0,
        chunk_shape: None,
    }
}

fn i32_attr(name: &str, val: i32) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Ints(vec![val]),
    }
}

fn f64_attr(name: &str, val: f64) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Doubles(vec![val]),
    }
}

fn f64_vec_attr(name: &str, vals: Vec<f64>) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Doubles(vals),
    }
}

fn f32_vec_attr(name: &str, vals: Vec<f32>) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Floats(vals),
    }
}

fn text_attr(name: &str, val: &str) -> NcAttribute {
    NcAttribute {
        name: name.to_string(),
        value: NcAttrValue::Chars(val.to_string()),
    }
}

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

fn write_cdf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_be_bytes());
    buf.extend_from_slice(s.as_bytes());
    pad4(buf);
}

fn build_classic_cdf1(dims: &[(&str, u32)], vars: &[(&str, &[u32], u32, Vec<u8>)]) -> Vec<u8> {
    let mut buf = b"CDF\x01\0\0\0\0".to_vec();
    buf.extend_from_slice(&0x0Au32.to_be_bytes());
    buf.extend_from_slice(&(dims.len() as u32).to_be_bytes());
    for (name, size) in dims {
        write_cdf_str(&mut buf, name);
        buf.extend_from_slice(&size.to_be_bytes());
    }
    buf.extend_from_slice(&[0u8; 8]); // no global attrs
    buf.extend_from_slice(&0x0Bu32.to_be_bytes());
    buf.extend_from_slice(&(vars.len() as u32).to_be_bytes());
    let mut offsets = Vec::with_capacity(vars.len());
    for (name, dimids, nc_type, data) in vars {
        write_cdf_str(&mut buf, name);
        buf.extend_from_slice(&(dimids.len() as u32).to_be_bytes());
        for d in *dimids {
            buf.extend_from_slice(&d.to_be_bytes());
        }
        buf.extend_from_slice(&[0u8; 8]); // no var attrs
        buf.extend_from_slice(&nc_type.to_be_bytes());
        let vsize = data.len().div_ceil(4) * 4;
        buf.extend_from_slice(&(vsize as u32).to_be_bytes());
        offsets.push(buf.len());
        buf.extend_from_slice(&0u32.to_be_bytes());
    }
    for (idx, (_, _, _, data)) in vars.iter().enumerate() {
        let off = buf.len() as u32;
        buf[offsets[idx]..offsets[idx] + 4].copy_from_slice(&off.to_be_bytes());
        buf.extend_from_slice(data);
        pad4(&mut buf);
    }
    buf
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn assert_close(actual: f64, expected: f64, rtol: f64, atol: f64) {
    let diff = (actual - expected).abs();
    let tol = atol + rtol * expected.abs();
    assert!(
        diff <= tol,
        "expected {expected}, got {actual} (diff={diff}, tol={tol})"
    );
}

#[test]
fn hdfeos5_parses_sinusoidal_geo_ps_grids_and_swath() {
    let raw = r#"
/* Synthetic HDF-EOS5 StructMetadata */
GROUP=SwathStructure
    GROUP=SWATH_1
        SwathName="OMI_Column"
        GROUP=Dimension
            OBJECT=Dimension_1
                DimensionName="nTimes"
                Size=1644
            END_OBJECT=Dimension_1
            OBJECT=Dimension_2
                DimensionName="nXtrack"
                Size=60
            END_OBJECT=Dimension_2
        END_GROUP=Dimension
        GROUP=GeoField
            OBJECT=GeoField_1
                GeoFieldName="Latitude"
                DimList=("nTimes","nXtrack")
                DataType=H5T_NATIVE_FLOAT
            END_OBJECT=GeoField_1
        END_GROUP=GeoField
        GROUP=DataField
            OBJECT=DataField_1
                DataFieldName="ColumnAmountO3"
                DimList=("nTimes","nXtrack")
                DataType=H5T_NATIVE_FLOAT
            END_OBJECT=DataField_1
        END_GROUP=DataField
    END_GROUP=SWATH_1
END_GROUP=SwathStructure
GROUP=GridStructure
    GROUP=GRID_1
        GridName="MOD_Grid_Sinusoidal"
        XDim=1200
        YDim=1200
        UpperLeftPointMtrs=(-10007554.677,5559752.598)
        LowerRightMtrs=(-8895604.157,4447802.079)
        Projection=HE5_GCTP_SNSOID
        ProjParams=(6371007.181,0,0,0,0,0,0,0,0,0,0,0,0)
        SphereCode=-1
        GridOrigin=HE5_HDFE_GD_UL
        PixelRegistration=HE5_HDFE_CENTER
        GROUP=Dimension
            OBJECT=Dimension_1
                DimensionName="XDim"
                Size=1200
            END_OBJECT=Dimension_1
            OBJECT=Dimension_2
                DimensionName="YDim"
                Size=1200
            END_OBJECT=Dimension_2
        END_GROUP=Dimension
        GROUP=DataField
            OBJECT=DataField_1
                DataFieldName="NDVI"
                DimList=("YDim","XDim")
                DataType=H5T_NATIVE_SHORT
            END_OBJECT=DataField_1
        END_GROUP=DataField
    END_GROUP=GRID_1
    GROUP=GRID_2
        GridName="CMG_Geo"
        XDim=7200
        YDim=3600
        UpperLeftPointMtrs=(-180.0,90.0)
        LowerRightMtrs=(180.0,-90.0)
        Projection=HE5_GCTP_GEO
        ProjParams=(0,0,0,0,0,0,0,0,0,0,0,0,0)
        SphereCode=12
    END_GROUP=GRID_2
    GROUP=GRID_3
        GridName="Arctic_PS"
        XDim=304
        YDim=448
        UpperLeftPointMtrs=(-3850000.0,5850000.0)
        LowerRightMtrs=(3750000.0,-5350000.0)
        Projection=HE5_GCTP_PS
        ProjParams=(0,0,0,0,-45000000.0,70000000.0,0,0,0,0,0,0,0)
        SphereCode=12
    END_GROUP=GRID_3
END_GROUP=GridStructure
GROUP=PointStructure
    GROUP=POINT_1
        PointName="Stations"
        GROUP=Level_1
            LevelName="Surface"
            GROUP=DataField
                OBJECT=DataField_1
                    DataFieldName="Temp"
                    DimList=("nObs")
                END_OBJECT=DataField_1
            END_GROUP=DataField
        END_GROUP=Level_1
    END_GROUP=POINT_1
END_GROUP=PointStructure
END
"#;

    let limits = OdlLimits::default();
    let meta = parse_struct_metadata(raw, &limits).unwrap();
    assert_eq!(meta.swaths.len(), 1);
    assert_eq!(meta.swaths[0].name, "OMI_Column");
    assert_eq!(meta.swaths[0].dimensions.len(), 2);
    assert_eq!(meta.swaths[0].geo_fields[0].name, "Latitude");
    assert_eq!(meta.swaths[0].data_fields[0].name, "ColumnAmountO3");
    assert_eq!(meta.points.len(), 1);
    assert_eq!(meta.points[0].levels[0].name, "Surface");

    assert_eq!(meta.grids.len(), 3);
    let snsoid = &meta.grids[0];
    assert_eq!(snsoid.x_dim, Some(1200));
    assert_eq!(snsoid.y_dim, Some(1200));
    assert_eq!(
        snsoid.upper_left_point_mtrs,
        Some([-10_007_554.677, 5_559_752.598])
    );
    let snsoid_crs = snsoid.crs.as_ref().unwrap();
    assert_eq!(snsoid_crs.grid_mapping_name, "sinusoidal");
    assert_eq!(snsoid_crs.earth_radius, Some(6_371_007.181));
    assert!(snsoid_crs.is_spherical());
    assert_eq!(snsoid.data_fields[0].dims, vec!["YDim", "XDim"]);

    let geo_crs = meta.grids[1].crs.as_ref().unwrap();
    assert!(geo_crs.is_geographic());
    assert_eq!(geo_crs.epsg, Some(4326));

    let ps_crs = meta.grids[2].crs.as_ref().unwrap();
    assert_eq!(ps_crs.grid_mapping_name, "polar_stereographic");
    assert_eq!(ps_crs.straight_vertical_longitude_from_pole, Some(-45.0));
    assert_eq!(ps_crs.latitude_of_projection_origin, Some(90.0));
    assert_eq!(ps_crs.standard_parallel, vec![70.0]);
}

#[test]
fn hdfeos5_gctp_projections_and_chunk_concatenation() {
    let tm = gctp_to_cf_crs(
        GctpProjection::TransverseMercator,
        &[0.0, 0.0, 0.9996, 0.0, -99_000_000.0, 0.0, 500_000.0, 0.0],
        Some(12),
    )
    .unwrap()
    .unwrap();
    assert_eq!(tm.grid_mapping_name, "transverse_mercator");
    assert_eq!(tm.scale_factor_at_projection_origin, Some(0.9996));
    assert_eq!(tm.longitude_of_central_meridian, Some(-99.0));
    assert_eq!(tm.false_easting, Some(500_000.0));

    let lcc = gctp_to_cf_crs(
        GctpProjection::LambertConformalConic,
        &[
            0.0,
            0.0,
            33_000_000.0,
            45_000_000.0,
            -96_000_000.0,
            39_000_000.0,
            0.0,
            0.0,
        ],
        Some(8),
    )
    .unwrap()
    .unwrap();
    assert_eq!(lcc.grid_mapping_name, "lambert_conformal_conic");
    assert_eq!(lcc.standard_parallel, vec![33.0, 45.0]);

    let cea = gctp_to_cf_crs(
        GctpProjection::CylindricalEqualArea,
        &[0.0, 0.0, 0.0, 0.0, 0.0, 30_000_000.0, 0.0, 0.0],
        Some(20),
    )
    .unwrap()
    .unwrap();
    assert_eq!(cea.grid_mapping_name, "lambert_cylindrical_equal_area");
    assert_eq!(cea.earth_radius, Some(6_371_228.0));

    let isinus = gctp_to_cf_crs(GctpProjection::IntegerizedSinusoidal, &[], Some(21))
        .unwrap()
        .unwrap();
    assert_eq!(isinus.grid_mapping_name, "sinusoidal");
    assert_eq!(isinus.earth_radius, Some(6_371_007.181));

    assert!(gctp_to_cf_crs(GctpProjection::Other(22), &[], None)
        .unwrap()
        .is_none());
    assert!(gctp_to_cf_crs(GctpProjection::Geo, &[-1.0, 0.0], Some(12)).is_err());
    assert!(gctp_to_cf_crs(GctpProjection::Geo, &[f64::NAN, 0.0], Some(12)).is_err());
    assert!(gctp_to_cf_crs(GctpProjection::Geo, &[f64::INFINITY, 0.0], Some(12)).is_err());
    assert!(gctp_to_cf_crs(GctpProjection::Geo, &[6_378_137.0, f64::INFINITY], None).is_err());
    assert!(gctp_to_cf_crs(GctpProjection::Geo, &[6_378_137.0, 1.0], None).is_err());
    assert_close(
        gctp_dms_to_degrees(-105_030_018.0).unwrap(),
        -105.505,
        0.0,
        1e-12,
    );
    assert!(gctp_dms_to_degrees(1_060_000.0).is_err());

    let part0 = "GROUP=GridStructure\nGROUP=GRID_1\nGridNa\0\0\0";
    let part1 = "me=\"SplitGrid\"\nProjection=HE5_GCTP_GEO\nEND_GROUP=GRID_1\nEND_GROUP=GridStructure\nEND\0";
    let meta = parse_struct_metadata_chunks(&[part0, part1], &OdlLimits::default()).unwrap();
    assert_eq!(meta.grids[0].name, "SplitGrid");

    let mut bytes = part0.trim_end_matches('\0').as_bytes().to_vec();
    bytes.extend_from_slice(&[0u8; 4]);
    let mut bytes1 = part1.trim_end_matches('\0').as_bytes().to_vec();
    bytes1.extend_from_slice(&[0u8; 4]);
    let cdf = build_classic_cdf1(
        &[("n0", bytes.len() as u32), ("n1", bytes1.len() as u32)],
        &[
            ("StructMetadata.0", &[0], 2, bytes),
            ("StructMetadata.1", &[1], 2, bytes1),
        ],
    );
    let file = NcFile::from_bytes(&cdf).unwrap();
    let parsed = parse_hdfeos5_from_file(&file, &OdlLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(parsed.grids[0].name, "SplitGrid");

    let plain = build_classic_cdf1(&[("x", 1)], &[("x", &[0], 4, i32_bytes(&[1]))]);
    assert!(
        parse_hdfeos5_from_file(&NcFile::from_bytes(&plain).unwrap(), &OdlLimits::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn hdfeos5_rejects_malformed_odl_and_exceeded_limits() {
    let limits = OdlLimits::default();
    let malformed = [
        "GROUP=A\nEND_GROUP=B\nEND",
        "GROUP=A\nX=1\nEND",
        "GROUP=A\nX=\"unclosed\nEND_GROUP=A\nEND",
        "GROUP=A\nX=(1,2,)\nEND_GROUP=A\nEND",
        "GROUP=A\nEND_GROUP=A\nEND\nEXTRA=1",
        "GROUP=A\nX=1e9999\nEND_GROUP=A\nEND",
        "/* unclosed comment",
        "GROUP=A\nEND_OBJECT=A\nEND",
    ];
    for sample in malformed {
        assert!(
            parse_odl(sample, &limits).is_err(),
            "should reject: {sample}"
        );
    }

    let deep_groups = "GROUP=G1\nGROUP=G2\nGROUP=G3\nGROUP=G4\nEND_GROUP=G4\nEND_GROUP=G3\nEND_GROUP=G2\nEND_GROUP=G1\nEND";
    let tight_depth = OdlLimits {
        max_depth: 3,
        ..OdlLimits::default()
    };
    assert!(parse_odl(deep_groups, &tight_depth).is_err());

    let deep_list = "X=((((1))))\nEND";
    assert!(parse_odl(deep_list, &tight_depth).is_err());

    let tight_tokens = OdlLimits {
        max_tokens: 4,
        ..OdlLimits::default()
    };
    assert!(parse_odl("A=1\nB=2\nC=3\nEND", &tight_tokens).is_err());

    let tight_entries = OdlLimits {
        max_entries: 1,
        ..OdlLimits::default()
    };
    assert!(parse_odl("A=1\nB=2\nEND", &tight_entries).is_err());

    let tight_str = OdlLimits {
        max_string_len: 3,
        ..OdlLimits::default()
    };
    assert!(parse_odl("A=\"toolong\"\nEND", &tight_str).is_err());

    let tight_list = OdlLimits {
        max_list_len: 2,
        ..OdlLimits::default()
    };
    assert!(parse_odl("A=(1,2,3)\nEND", &tight_list).is_err());

    let tight_chunks = OdlLimits {
        max_chunks: 1,
        ..OdlLimits::default()
    };
    assert!(parse_struct_metadata_chunks(&["A=1\n", "END"], &tight_chunks).is_err());

    let zero_limit = OdlLimits {
        max_depth: 0,
        ..OdlLimits::default()
    };
    assert!(parse_odl("END", &zero_limit).is_err());
}

#[test]
fn wrf_map_proj_and_stagger_linkage() {
    assert!(extract_wrf_crs(&[f64_attr("DX", 3000.0)])
        .unwrap()
        .is_none());

    let lcc = extract_wrf_crs(&[
        i32_attr("MAP_PROJ", 1),
        f64_attr("TRUELAT1", 30.0),
        f64_attr("TRUELAT2", 60.0),
        f64_attr("MOAD_CEN_LAT", 45.0),
        f64_attr("STAND_LON", -97.0),
        f64_attr("CEN_LAT", 44.5),
        f64_attr("CEN_LON", -96.5),
        f64_attr("DX", 12_000.0),
        f64_attr("DY", 12_000.0),
    ])
    .unwrap()
    .unwrap();
    assert_eq!(lcc.grid_mapping_name, "lambert_conformal_conic");
    assert_eq!(lcc.standard_parallel, vec![30.0, 60.0]);
    assert_eq!(lcc.longitude_of_central_meridian, Some(-97.0));
    assert_eq!(lcc.latitude_of_projection_origin, Some(45.0));
    assert_eq!(lcc.earth_radius, Some(6_370_000.0));
    assert_eq!(lcc.numeric_params.get("DX"), Some(&vec![12_000.0]));

    let ps_sh = extract_wrf_crs_with_config(
        &[
            i32_attr("MAP_PROJ", 2),
            f64_attr("TRUELAT1", -70.0),
            f64_attr("STAND_LON", 10.0),
        ],
        &WrfCrsConfig {
            default_earth_radius: 6_371_229.0,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(ps_sh.grid_mapping_name, "polar_stereographic");
    assert_eq!(ps_sh.latitude_of_projection_origin, Some(-90.0));
    assert_eq!(ps_sh.standard_parallel, vec![-70.0]);
    assert_eq!(ps_sh.earth_radius, Some(6_371_229.0));

    let merc = extract_wrf_crs(&[
        i32_attr("MAP_PROJ", 3),
        f64_attr("TRUELAT1", 20.0),
        f64_attr("CEN_LON", 120.0),
    ])
    .unwrap()
    .unwrap();
    assert_eq!(merc.grid_mapping_name, "mercator");
    assert_eq!(merc.longitude_of_projection_origin, Some(120.0));
    assert_eq!(merc.standard_parallel, vec![20.0]);

    let ll = extract_wrf_crs(&[i32_attr("MAP_PROJ", 6)])
        .unwrap()
        .unwrap();
    assert!(ll.is_geographic());
    assert_eq!(ll.epsg, None);

    let rot = extract_wrf_crs(&[
        i32_attr("MAP_PROJ", 6),
        f64_attr("POLE_LAT", 39.25),
        f64_attr("POLE_LON", -162.0),
        f64_attr("STAND_LON", -18.0),
    ])
    .unwrap()
    .unwrap();
    assert_eq!(rot.grid_mapping_name, "rotated_latitude_longitude");
    assert_eq!(rot.grid_north_pole_latitude, Some(39.25));
    assert_eq!(rot.grid_north_pole_longitude, Some(-162.0));
    assert_eq!(rot.north_pole_grid_longitude, Some(-18.0));

    assert!(extract_wrf_crs(&[i32_attr("MAP_PROJ", 99)]).is_err());
    assert!(extract_wrf_crs(&[i32_attr("MAP_PROJ", 6), f64_attr("DX", -5.0)]).is_err());
    assert!(extract_wrf_crs_with_config(
        &[i32_attr("MAP_PROJ", 6)],
        &WrfCrsConfig {
            default_earth_radius: 0.0
        }
    )
    .is_err());

    let group = NcGroup {
        name: "/".into(),
        dimensions: vec![
            NcDimension {
                name: "west_east".into(),
                size: 10,
                is_unlimited: false,
            },
            NcDimension {
                name: "west_east_stag".into(),
                size: 11,
                is_unlimited: false,
            },
            NcDimension {
                name: "south_north".into(),
                size: 8,
                is_unlimited: false,
            },
            NcDimension {
                name: "south_north_stag".into(),
                size: 9,
                is_unlimited: false,
            },
            NcDimension {
                name: "bottom_top".into(),
                size: 5,
                is_unlimited: false,
            },
            NcDimension {
                name: "bottom_top_stag".into(),
                size: 6,
                is_unlimited: false,
            },
        ],
        variables: vec![
            make_var(
                "XLONG",
                vec![("south_north", 8), ("west_east", 10)],
                NcType::Float,
                vec![],
            ),
            make_var(
                "XLAT",
                vec![("south_north", 8), ("west_east", 10)],
                NcType::Float,
                vec![],
            ),
            make_var("ZNU", vec![("bottom_top", 5)], NcType::Float, vec![]),
        ],
        attributes: vec![],
        groups: vec![],
    };

    let u_var = make_var(
        "U",
        vec![("south_north", 8), ("west_east_stag", 11)],
        NcType::Float,
        vec![text_attr("stagger", "X")],
    );
    let v_var = make_var(
        "V",
        vec![("south_north_stag", 9), ("west_east", 10)],
        NcType::Float,
        vec![text_attr("stagger", "Y")],
    );
    let w_var = make_var(
        "W",
        vec![("bottom_top_stag", 6), ("south_north", 8)],
        NcType::Float,
        vec![text_attr("stagger", "Z")],
    );
    let t_var = make_var(
        "T",
        vec![("south_north", 8), ("west_east", 10)],
        NcType::Float,
        vec![],
    );

    let u_link = resolve_wrf_stagger(&u_var, &group).unwrap();
    assert_eq!(u_link.stagger, WrfStagger::X);
    assert_eq!(u_link.staggered_axis, Some(1));
    assert_eq!(u_link.mass_dim.as_deref(), Some("west_east"));
    assert_eq!(u_link.mass_coordinate.as_deref(), Some("XLONG"));

    let v_link = resolve_wrf_stagger(&v_var, &group).unwrap();
    assert_eq!(v_link.stagger, WrfStagger::Y);
    assert_eq!(v_link.mass_coordinate.as_deref(), Some("XLAT"));

    let w_link = resolve_wrf_stagger(&w_var, &group).unwrap();
    assert_eq!(w_link.stagger, WrfStagger::Z);
    assert_eq!(w_link.mass_coordinate.as_deref(), Some("ZNU"));

    assert_eq!(
        resolve_wrf_stagger(&t_var, &group).unwrap().stagger,
        WrfStagger::Mass
    );
    assert_eq!(unstagger_dim_name("west_east_stag"), Some("west_east"));
    assert_eq!(unstagger_dim_name("soil_layers_stag"), None);

    let bad_stag = make_var(
        "BAD",
        vec![("south_north", 8), ("west_east_stag", 10)],
        NcType::Float,
        vec![text_attr("stagger", "X")],
    );
    assert!(resolve_wrf_stagger(&bad_stag, &group).is_err());
    assert!(WrfStagger::parse("Q").is_err());
}

#[test]
fn calibration_per_band_parity_masking_and_validation() {
    let scales = vec![0.001_523_456_789, 0.002_345_678_901, 0.003_456_789_012];
    let offsets = vec![-0.125, 1.5, -2.75];
    let rad_var = make_var(
        "EV_1KM_Emissive",
        vec![("y", 2), ("band", 3), ("x", 4)],
        NcType::Int,
        vec![
            f64_vec_attr("radiance_scales", scales.clone()),
            f64_vec_attr("radiance_offsets", offsets.clone()),
            i32_attr("_FillValue", -999),
        ],
    );
    assert!(UnpackParams::try_from_variable(&rad_var).unwrap().is_none());

    let cal = CalibrationParams::resolve(&rad_var, CalibrationKind::Radiance)
        .unwrap()
        .unwrap();
    let band_axis = cal.resolve_band_axis(&rad_var, "band").unwrap();
    assert_eq!(band_axis, 1);

    let raw_vals: Vec<f64> = (0..24)
        .map(|i| {
            if i == 5 {
                -999.0
            } else if i == 17 {
                f64::NAN
            } else {
                100.0 + i as f64 * 17.0
            }
        })
        .collect();
    let expected = raw_vals.clone();
    let mut data = ArrayD::from_shape_vec(vec![2, 3, 4], raw_vals).unwrap();
    cal.apply_f64(&mut data, Some(band_axis)).unwrap();

    for y in 0..2 {
        for b in 0..3 {
            for x in 0..4 {
                let idx = (y * 3 + b) * 4 + x;
                let got = data[[y, b, x]];
                if idx == 5 || idx == 17 {
                    assert!(got.is_nan(), "expected NaN at idx {idx}");
                } else {
                    let want = expected[idx] * scales[b] + offsets[b];
                    assert_close(got, want, 1e-12, 1e-12);
                }
            }
        }
    }

    let refl_var = make_var(
        "REFL",
        vec![("n", 3)],
        NcType::Short,
        vec![
            f32_vec_attr("reflectance_scales", vec![0.01_f32]),
            f32_vec_attr("reflectance_offsets", vec![0.05_f32]),
            f32_vec_attr("valid_range", vec![0.0_f32, 1.5_f32]),
            text_attr("_Unsigned", "true"),
        ],
    );
    let refl_cal = CalibrationParams::resolve(&refl_var, CalibrationKind::Reflectance)
        .unwrap()
        .unwrap();
    let mut refl_data = ArrayD::from_shape_vec(vec![3], vec![100.0_f64, 200.0, 10.0]).unwrap();
    refl_cal.apply_f64(&mut refl_data, None).unwrap();
    assert_eq!(refl_data[[0]], f64::from(100.0_f32 * 0.01_f32 + 0.05_f32));
    assert!(refl_data[[1]].is_nan());
    assert_eq!(refl_data[[2]], f64::from(10.0_f32 * 0.01_f32 + 0.05_f32));

    assert!(cal.apply_f64(&mut data, None).is_err());
    assert!(cal.apply_f64(&mut data, Some(0)).is_err());
    assert!(cal.apply_f64(&mut data, Some(5)).is_err());

    let bad_len = make_var(
        "BAD",
        vec![("band", 2)],
        NcType::Int,
        vec![
            f64_vec_attr("radiance_scales", vec![1.0, 2.0]),
            f64_vec_attr("radiance_offsets", vec![0.0]),
        ],
    );
    assert!(CalibrationParams::resolve(&bad_len, CalibrationKind::Radiance).is_err());

    let non_finite = make_var(
        "BAD_NF",
        vec![("band", 1)],
        NcType::Int,
        vec![f64_vec_attr("radiance_scales", vec![f64::INFINITY])],
    );
    assert!(CalibrationParams::resolve(&non_finite, CalibrationKind::Radiance).is_err());

    let custom =
        CalibrationParams::resolve_custom(&rad_var, "radiance_scales", "radiance_offsets", true)
            .unwrap()
            .unwrap();
    assert_eq!(custom.scales.len(), 3);

    let mut data_f32 =
        ArrayD::from_shape_vec(vec![2, 3], vec![10.0_f32, 20.0, 30.0, 40.0, 50.0, -999.0]).unwrap();
    let f32_cal = CalibrationParams::resolve(
        &make_var(
            "RAD_F32",
            vec![("y", 2), ("band", 3)],
            NcType::Float,
            vec![
                f32_vec_attr("radiance_scales", vec![0.1, 0.2, 0.3]),
                f32_vec_attr("radiance_offsets", vec![1.0, 2.0, 3.0]),
                f32_vec_attr("missing_value", vec![-999.0]),
            ],
        ),
        CalibrationKind::Radiance,
    )
    .unwrap()
    .unwrap();
    f32_cal.apply_f32(&mut data_f32, Some(1)).unwrap();
    assert_eq!(data_f32[[0, 0]], 10.0_f32 * 0.1_f32 + 1.0_f32);
    assert_eq!(data_f32[[0, 1]], 20.0_f32 * 0.2_f32 + 2.0_f32);
    assert!(data_f32[[1, 2]].is_nan());

    // Contiguous band-major single-fill fast paths (f64, f32, identity, and non-f32-exact fill).
    let fast_f64_var = make_var(
        "FAST_F64",
        vec![("band", 2), ("px", 3)],
        NcType::Int,
        vec![
            f64_vec_attr("radiance_scales", vec![0.5, 1.0]),
            f64_vec_attr("radiance_offsets", vec![2.0, 0.0]),
            i32_attr("_FillValue", 65535),
        ],
    );
    let fast_f64_cal = CalibrationParams::resolve(&fast_f64_var, CalibrationKind::Radiance)
        .unwrap()
        .unwrap();
    let mut fast_f64 = ArrayD::from_shape_vec(
        vec![2, 3],
        vec![10.0_f64, 65535.0, f64::NAN, 4.0, 65535.0, -3.0],
    )
    .unwrap();
    fast_f64_cal.apply_f64(&mut fast_f64, Some(0)).unwrap();
    assert_eq!(fast_f64[[0, 0]], 7.0);
    assert!(fast_f64[[0, 1]].is_nan());
    assert!(fast_f64[[0, 2]].is_nan());
    assert_eq!(fast_f64[[1, 0]], 4.0);
    assert!(fast_f64[[1, 1]].is_nan());
    assert_eq!(fast_f64[[1, 2]], -3.0);

    let wide_fill_var = make_var(
        "WIDE_FILL",
        vec![("px", 2)],
        NcType::Float,
        vec![
            f32_vec_attr("radiance_scales", vec![2.0]),
            f32_vec_attr("radiance_offsets", vec![1.0]),
            f64_attr("_FillValue", 1e20),
        ],
    );
    let wide_fill_cal = CalibrationParams::resolve(&wide_fill_var, CalibrationKind::Radiance)
        .unwrap()
        .unwrap();
    let mut wide_fill_data = ArrayD::from_shape_vec(vec![2], vec![1e20_f32, 3.0]).unwrap();
    wide_fill_cal.apply_f32(&mut wide_fill_data, None).unwrap();
    assert!(wide_fill_data[[0]].is_nan());
    assert_eq!(wide_fill_data[[1]], 7.0);
}

#[test]
fn esm_mesh_adapters_convert_and_validate() {
    let mpas_var = make_var(
        "verticesOnCell",
        vec![("nCells", 2), ("maxEdges", 6)],
        NcType::Int,
        vec![],
    );
    let mpas_raw = RawIntegerArray::I32(vec![1, 2, 3, 4, 4, 4, 2, 5, 6, 7, 8, 0]);
    let n_edges = RawIntegerArray::I32(vec![3, 5]);
    let mpas_csr = mpas_to_csr(&mpas_var, mpas_raw, &n_edges, Some("nCells"), Some(8)).unwrap();
    assert_eq!(mpas_csr.row_offsets, vec![0, 3, 8]);
    assert_eq!(mpas_csr.indices, vec![0, 1, 2, 1, 4, 5, 6, 7]);

    let icon_var = make_var(
        "vertex_of_cell",
        vec![("nv", 3), ("cell", 2)],
        NcType::Int,
        vec![],
    );
    let icon_raw = RawIntegerArray::I32(vec![1, 2, 2, 3, 3, 4]);
    let icon_csr = icon_to_csr(&icon_var, icon_raw, Some("cell"), Some(4)).unwrap();
    assert_eq!(icon_csr.row_offsets, vec![0, 3, 6]);
    assert_eq!(icon_csr.indices, vec![0, 1, 2, 1, 2, 3]);

    let (lon_deg, lat_deg) = icon_cell_coords_to_degrees(
        &[0.0, std::f64::consts::PI],
        &[-std::f64::consts::FRAC_PI_2, 0.0],
    )
    .unwrap();
    assert_close(lon_deg[1], 180.0, 0.0, 1e-12);
    assert_close(lat_deg[0], -90.0, 0.0, 1e-12);
    assert!(icon_cell_coords_to_degrees(&[0.0], &[2.0]).is_err());
    assert!(icon_cell_coords_to_degrees(&[0.0, 1.0], &[0.0]).is_err());
    assert!(icon_cell_coords_to_degrees(&[f64::NAN], &[0.0]).is_err());

    let icon_row_major = make_var(
        "vertex_of_cell_rm",
        vec![("cell", 2), ("nv", 3)],
        NcType::Int,
        vec![],
    );
    let icon_rm_csr = icon_to_csr(
        &icon_row_major,
        RawIntegerArray::I32(vec![1, 2, 3, 2, 3, 4]),
        None,
        Some(4),
    )
    .unwrap();
    assert_eq!(icon_rm_csr.indices, vec![0, 1, 2, 1, 2, 3]);

    let fvcom_var = make_var("nv", vec![("three", 3), ("nele", 2)], NcType::Int, vec![]);
    let fvcom_raw = RawIntegerArray::I32(vec![1, 4, 2, 5, 3, 6]);
    let fvcom_csr = fvcom_to_csr(&fvcom_var, fvcom_raw, None, Some(6)).unwrap();
    assert_eq!(fvcom_csr.row_offsets, vec![0, 3, 6]);
    assert_eq!(fvcom_csr.indices, vec![0, 1, 2, 3, 4, 5]);

    assert!(mpas_to_csr(
        &mpas_var,
        RawIntegerArray::I32(vec![0, 2, 3, 4, 4, 4, 2, 5, 6, 7, 8, 0]),
        &n_edges,
        None,
        Some(8)
    )
    .is_err());
    assert!(mpas_to_csr(
        &mpas_var,
        RawIntegerArray::I32(vec![1, 2, 3, 4, 4, 4, 2, 5, 6, 7, 8, 0]),
        &RawIntegerArray::I32(vec![2, 5]),
        None,
        Some(8)
    )
    .is_err());
    assert!(mpas_to_csr(
        &mpas_var,
        RawIntegerArray::I32(vec![1, 2, 3, 4, 4, 4, 2, 5, 6, 7, 8, 0]),
        &RawIntegerArray::I32(vec![7, 5]),
        None,
        Some(8)
    )
    .is_err());
    assert!(mpas_to_csr(
        &mpas_var,
        RawIntegerArray::I32(vec![-1, 2, 3, 4, 4, 4, 2, 5, 6, 7, 8, 0]),
        &n_edges,
        None,
        Some(8)
    )
    .is_err());
    assert!(icon_to_csr(
        &icon_var,
        RawIntegerArray::I32(vec![1, 2, 2, 3, 3, 9]),
        Some("cell"),
        Some(4)
    )
    .is_err());
    assert!(fvcom_to_csr(
        &fvcom_var,
        RawIntegerArray::I32(vec![1, 0, 2, 5, 3, 6]),
        None,
        Some(6)
    )
    .is_err());

    let cdf = build_classic_cdf1(
        &[("three", 3), ("nele", 2), ("maxEdges", 4)],
        &[
            ("nv", &[0, 1], 4, i32_bytes(&[1, 2, 2, 3, 3, 4])),
            ("vertex_of_cell", &[0, 1], 4, i32_bytes(&[1, 2, 2, 3, 3, 4])),
            (
                "verticesOnCell",
                &[1, 2],
                4,
                i32_bytes(&[1, 2, 3, 4, 2, 3, 4, 1]),
            ),
            ("nEdgesOnCell", &[1], 4, i32_bytes(&[3, 4])),
        ],
    );
    let file = NcFile::from_bytes(&cdf).unwrap();
    assert_eq!(
        mpas_connectivity_from_file(
            &file,
            "verticesOnCell",
            "nEdgesOnCell",
            Some("nele"),
            Some(4)
        )
        .unwrap()
        .to_csr()
        .unwrap()
        .indices,
        vec![0, 1, 2, 1, 2, 3, 0]
    );
    assert_eq!(
        icon_connectivity_from_file(&file, "vertex_of_cell", Some("nele"), Some(4))
            .unwrap()
            .to_csr()
            .unwrap()
            .indices,
        vec![0, 1, 2, 1, 2, 3]
    );
    assert_eq!(
        fvcom_connectivity_from_file(&file, "nv", Some("nele"), Some(4))
            .unwrap()
            .to_csr()
            .unwrap()
            .indices,
        vec![0, 1, 2, 1, 2, 3]
    );

    let root = file.root_group().unwrap();
    assert!(discover_ugrid_topologies(root).unwrap().is_empty());
    assert!(discover_sgrid_topologies(root).unwrap().is_empty());
    assert!(extract_crs(file.variable("nv").unwrap(), root).is_none());
}
