#![cfg(feature = "cf")]

use netcdf_reader::cf::{
    compose_two_level_partitions, decode_char_times, decode_day_as_format, decode_string_times,
    decode_time_exact, decode_timedelta, decode_timedeltas, detect_dsg_layout,
    discover_auxiliary_axes, discover_auxiliary_axes_in_tree, discover_forecast_time_pair,
    discover_sgrid_topologies, discover_time_coordinates, discover_time_coordinates_with_errors,
    discover_time_variables, discover_ugrid_topologies, discover_ugrid_variables,
    discover_variable_time_coordinate, extract_all_crs, extract_all_crs_in_tree, extract_crs,
    find_ancillary_variables, find_climatology_variable, parse_cell_methods, parse_formula_terms,
    parse_geostationary_axis, parse_grid_mapping, parse_grid_mapping_attr,
    parse_grid_mapping_checked, parse_time_kind, parse_time_units, parse_time_units_legacy,
    partition_contiguous_counts, partition_indexed_rows, resolve_formula_terms,
    scan_angle_to_geodetic, scan_angle_to_projection_meters, time_ref_from_variable,
    validate_grid_mapping, CfAxisType, CfCalendar, CfDate, CfDateTime, CfGridMapping, CfTimeKind,
    CfTimeOfDay, CfTimeUnit, CfTimeVariable, DsgFeatureType, DsgInstanceIndex, DsgRole,
    DsgStorageLayout, GeostationaryParams, RawIntegerArray, SgridPadding, SweepAngleAxis,
    UgridConnectivity, UgridLocation,
};
use netcdf_reader::{NcAttrValue, NcAttribute, NcDimension, NcFile, NcGroup, NcType, NcVariable};

fn dim(name: &str, size: u64) -> NcDimension {
    NcDimension {
        name: name.into(),
        size,
        is_unlimited: false,
    }
}

fn str_attr(name: &str, value: &str) -> NcAttribute {
    NcAttribute {
        name: name.into(),
        value: NcAttrValue::Chars(value.into()),
    }
}

fn f64_attr(name: &str, values: Vec<f64>) -> NcAttribute {
    NcAttribute {
        name: name.into(),
        value: NcAttrValue::Doubles(values),
    }
}

fn i32_attr(name: &str, values: Vec<i32>) -> NcAttribute {
    NcAttribute {
        name: name.into(),
        value: NcAttrValue::Ints(values),
    }
}

fn make_var(
    name: &str,
    dimensions: Vec<NcDimension>,
    dtype: NcType,
    attributes: Vec<NcAttribute>,
) -> NcVariable {
    NcVariable {
        name: name.into(),
        dimensions,
        dtype,
        attributes,
        data_offset: 0,
        _data_size: 0,
        is_record_var: false,
        record_size: 0,
        chunk_shape: None,
    }
}

fn dt(cal: CfCalendar, y: i32, m: u8, d: u8, h: u8, min: u8, s: u8) -> CfDateTime {
    CfDateTime::new(
        cal,
        CfDate::new(y, m, d),
        CfTimeOfDay::new(h, min, s, 0).unwrap(),
    )
    .unwrap()
}

type CdfAttr = (String, u32, u32, Vec<u8>);

struct CdfVar {
    name: String,
    dimids: Vec<u32>,
    attrs: Vec<CdfAttr>,
    nc_type: u32,
    data: Vec<u8>,
    is_record: bool,
}

// Compact CDF-1 in-memory builder for end-to-end Classic file tests.
struct Cdf1Builder {
    numrecs: u32,
    dims: Vec<(String, u32)>,
    global_attrs: Vec<CdfAttr>,
    vars: Vec<CdfVar>,
}

impl Cdf1Builder {
    fn new(numrecs: u32) -> Self {
        Self {
            numrecs,
            dims: Vec::new(),
            global_attrs: Vec::new(),
            vars: Vec::new(),
        }
    }

    fn dim(&mut self, name: &str, size: u32) -> u32 {
        let id = self.dims.len() as u32;
        self.dims.push((name.to_string(), size));
        id
    }

    fn global_text(&mut self, name: &str, val: &str) {
        self.global_attrs.push(Self::enc_text(name, val));
    }

    fn enc_text(name: &str, val: &str) -> CdfAttr {
        let mut bytes = val.as_bytes().to_vec();
        let len = bytes.len() as u32;
        Self::pad4(&mut bytes);
        (name.to_string(), 2, len, bytes)
    }

    fn enc_i32(name: &str, vals: &[i32]) -> CdfAttr {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_be_bytes()).collect();
        (name.to_string(), 4, vals.len() as u32, bytes)
    }

    fn enc_f64(name: &str, vals: &[f64]) -> CdfAttr {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_be_bytes()).collect();
        (name.to_string(), 6, vals.len() as u32, bytes)
    }

    fn pad4(buf: &mut Vec<u8>) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn write_name(buf: &mut Vec<u8>, name: &str) {
        buf.extend_from_slice(&(name.len() as u32).to_be_bytes());
        buf.extend_from_slice(name.as_bytes());
        Self::pad4(buf);
    }

    fn write_attrs(buf: &mut Vec<u8>, attrs: &[CdfAttr]) {
        if attrs.is_empty() {
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
            return;
        }
        buf.extend_from_slice(&0x0000_000Cu32.to_be_bytes());
        buf.extend_from_slice(&(attrs.len() as u32).to_be_bytes());
        for (name, ty, nelems, data) in attrs {
            Self::write_name(buf, name);
            buf.extend_from_slice(&ty.to_be_bytes());
            buf.extend_from_slice(&nelems.to_be_bytes());
            buf.extend_from_slice(data);
        }
    }

    fn var(
        &mut self,
        name: &str,
        dimids: Vec<u32>,
        attrs: Vec<CdfAttr>,
        nc_type: u32,
        data: Vec<u8>,
        is_record: bool,
    ) {
        self.vars.push(CdfVar {
            name: name.to_string(),
            dimids,
            attrs,
            nc_type,
            data,
            is_record,
        });
    }

    fn build(self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"CDF\x01");
        buf.extend_from_slice(&self.numrecs.to_be_bytes());

        if self.dims.is_empty() {
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
        } else {
            buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
            buf.extend_from_slice(&(self.dims.len() as u32).to_be_bytes());
            for (name, size) in &self.dims {
                Self::write_name(&mut buf, name);
                buf.extend_from_slice(&size.to_be_bytes());
            }
        }

        Self::write_attrs(&mut buf, &self.global_attrs);

        let mut offset_positions = Vec::new();
        if self.vars.is_empty() {
            buf.extend_from_slice(&0u32.to_be_bytes());
            buf.extend_from_slice(&0u32.to_be_bytes());
        } else {
            buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
            buf.extend_from_slice(&(self.vars.len() as u32).to_be_bytes());
            for var in &self.vars {
                Self::write_name(&mut buf, &var.name);
                buf.extend_from_slice(&(var.dimids.len() as u32).to_be_bytes());
                for d in &var.dimids {
                    buf.extend_from_slice(&d.to_be_bytes());
                }
                Self::write_attrs(&mut buf, &var.attrs);
                buf.extend_from_slice(&var.nc_type.to_be_bytes());
                let raw_len = if var.is_record && self.numrecs > 0 {
                    var.data.len() / self.numrecs as usize
                } else {
                    var.data.len()
                };
                let vsize = raw_len.div_ceil(4) * 4;
                buf.extend_from_slice(&(vsize as u32).to_be_bytes());
                offset_positions.push(buf.len());
                buf.extend_from_slice(&0u32.to_be_bytes());
            }
        }

        // Write fixed variables first, then interleaved record variables.
        for (idx, var) in self.vars.iter().enumerate() {
            if var.is_record {
                continue;
            }
            let off = buf.len() as u32;
            buf[offset_positions[idx]..offset_positions[idx] + 4]
                .copy_from_slice(&off.to_be_bytes());
            buf.extend_from_slice(&var.data);
            Self::pad4(&mut buf);
        }

        let rec_indices: Vec<usize> = self
            .vars
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.is_record.then_some(i))
            .collect();
        if !rec_indices.is_empty() && self.numrecs > 0 {
            let rec_start = buf.len() as u32;
            let mut rel = 0u32;
            for &idx in &rec_indices {
                let off = rec_start + rel;
                buf[offset_positions[idx]..offset_positions[idx] + 4]
                    .copy_from_slice(&off.to_be_bytes());
                let per_rec = (self.vars[idx].data.len() / self.numrecs as usize).div_ceil(4) * 4;
                rel += per_rec as u32;
            }
            for r in 0..self.numrecs as usize {
                for &idx in &rec_indices {
                    let raw = &self.vars[idx].data;
                    let per_rec = raw.len() / self.numrecs as usize;
                    let mut chunk = raw[r * per_rec..(r + 1) * per_rec].to_vec();
                    Self::pad4(&mut chunk);
                    buf.extend_from_slice(&chunk);
                }
            }
        }

        buf
    }
}

#[test]
fn appendix_f_projections_geostationary_and_healpix_parse_and_validate() {
    // GOES-R ABI fixed grid (sweep_angle_axis = "x").
    let goes = make_var(
        "goes_imager_projection",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "geostationary"),
            f64_attr("perspective_point_height", vec![35_786_023.0]),
            f64_attr("semi_major_axis", vec![6_378_137.0]),
            f64_attr("semi_minor_axis", vec![6_356_752.314_14]),
            f64_attr("inverse_flattening", vec![298.257_222_1]),
            f64_attr("latitude_of_projection_origin", vec![0.0]),
            f64_attr("longitude_of_projection_origin", vec![-75.0]),
            str_attr("sweep_angle_axis", "x"),
            f64_attr("custom_vendor_param", vec![1.0, 2.0]),
        ],
    );
    let crs = parse_grid_mapping_checked(&goes).unwrap();
    assert!(matches!(
        crs.grid_mapping,
        CfGridMapping::Geostationary { .. }
    ));
    assert_eq!(
        crs.numeric_params.get("custom_vendor_param"),
        Some(&vec![1.0, 2.0])
    );
    assert_eq!(
        crs.string_params
            .get("sweep_angle_axis")
            .map(String::as_str),
        Some("x")
    );
    let params = crs.geostationary_params().unwrap();
    assert_eq!(params.sweep_angle_axis, SweepAngleAxis::X);
    let (mx, my) = scan_angle_to_projection_meters(0.01, -0.02, params.perspective_point_height);
    assert!((mx - 357_860.23).abs() < 1e-6);
    assert!((my + 715_720.46).abs() < 1e-6);
    let (lat, lon) = scan_angle_to_geodetic(0.0, 0.0, &params).unwrap().unwrap();
    assert!(lat.abs() < 1e-9);
    assert!((lon - (-75.0)).abs() < 1e-9);
    let (lat_n, lon_e) = scan_angle_to_geodetic(0.05, 0.05, &params)
        .unwrap()
        .unwrap();
    assert!(lat_n > 0.0 && lon_e > -75.0);
    assert!(scan_angle_to_geodetic(0.5, 0.5, &params).unwrap().is_none());

    // FY-4 / Himawari using fixed_angle_axis = "x" -> opposite sweep axis "y".
    assert_eq!(
        parse_geostationary_axis(None, Some("x")).unwrap(),
        Some(SweepAngleAxis::Y)
    );
    assert_eq!(
        parse_geostationary_axis(Some("y"), Some("x")).unwrap(),
        Some(SweepAngleAxis::Y)
    );
    assert!(parse_geostationary_axis(Some("x"), Some("x")).is_err());
    let fy4_params = GeostationaryParams {
        sweep_angle_axis: SweepAngleAxis::Y,
        ..params
    };
    let (lat_y, lon_y) = scan_angle_to_geodetic(0.05, 0.05, &fy4_params)
        .unwrap()
        .unwrap();
    assert!(lat_y > 0.0 && lon_y > -75.0);

    // MODIS sinusoidal, EASE-Grid 2.0 LAEA, NLCD Albers, Mercator, Oblique Mercator,
    // Stereographic, Polar Stereographic, Orthographic, Azimuthal Equidistant,
    // Vertical Perspective, Rotated Pole, Lambert Cylindrical Equal Area.
    let cases = [
        (
            vec![
                str_attr("grid_mapping_name", "sinusoidal"),
                f64_attr("longitude_of_central_meridian", vec![0.0]),
                f64_attr("earth_radius", vec![6_371_007.181]),
            ],
            "sinusoidal",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "lambert_azimuthal_equal_area"),
                f64_attr("latitude_of_projection_origin", vec![90.0]),
                f64_attr("longitude_of_projection_origin", vec![0.0]),
                f64_attr("semi_major_axis", vec![6_378_137.0]),
                f64_attr("inverse_flattening", vec![0.0]),
            ],
            "lambert_azimuthal_equal_area",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "albers_conical_equal_area"),
                f64_attr("standard_parallel", vec![29.5, 45.5]),
                f64_attr("longitude_of_central_meridian", vec![-96.0]),
                f64_attr("latitude_of_projection_origin", vec![23.0]),
            ],
            "albers_conical_equal_area",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "mercator"),
                f64_attr("standard_parallel", vec![0.0]),
                f64_attr("longitude_of_projection_origin", vec![0.0]),
            ],
            "mercator",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "oblique_mercator"),
                f64_attr("azimuth_of_central_line", vec![35.0]),
                f64_attr("latitude_of_projection_origin", vec![45.0]),
                f64_attr("longitude_of_projection_origin", vec![-120.0]),
                f64_attr("scale_factor_at_projection_origin", vec![0.9996]),
            ],
            "oblique_mercator",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "stereographic"),
                f64_attr("scale_factor_at_projection_origin", vec![0.933]),
            ],
            "stereographic",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "polar_stereographic"),
                f64_attr("straight_vertical_longitude_from_pole", vec![-45.0]),
                f64_attr("latitude_of_projection_origin", vec![90.0]),
                f64_attr("standard_parallel", vec![70.0]),
            ],
            "polar_stereographic",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "lambert_cylindrical_equal_area"),
                f64_attr("standard_parallel", vec![30.0]),
            ],
            "lambert_cylindrical_equal_area",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "orthographic"),
                f64_attr("latitude_of_projection_origin", vec![40.0]),
            ],
            "orthographic",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "azimuthal_equidistant"),
                f64_attr("latitude_of_projection_origin", vec![-90.0]),
            ],
            "azimuthal_equidistant",
        ),
        (
            vec![
                str_attr("grid_mapping_name", "vertical_perspective"),
                f64_attr("perspective_point_height", vec![400_000.0]),
            ],
            "vertical_perspective",
        ),
    ];
    for (attrs, expected_name) in cases {
        let parsed =
            parse_grid_mapping_checked(&make_var("m", vec![], NcType::Int, attrs)).unwrap();
        assert_eq!(parsed.grid_mapping_name, expected_name);
        assert!(!matches!(parsed.grid_mapping, CfGridMapping::Other { .. }));
    }

    // inverse_flattening = 0 yields exact sphere axes without dividing by zero.
    let sphere_laea = parse_grid_mapping(&make_var(
        "ease",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "lambert_azimuthal_equal_area"),
            f64_attr("semi_major_axis", vec![6_371_228.0]),
            f64_attr("inverse_flattening", vec![0.0]),
        ],
    ));
    assert!(sphere_laea.is_spherical());
    assert_eq!(
        sphere_laea.effective_earth_axes(),
        Some((6_371_228.0, 6_371_228.0))
    );

    // Non-zero longitude_of_prime_meridian prevents EPSG:4326 identification.
    let paris = parse_grid_mapping(&make_var(
        "crs",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "latitude_longitude"),
            f64_attr("longitude_of_prime_meridian", vec![2.337_229]),
        ],
    ));
    assert_eq!(paris.epsg, None);

    // XOR validation rejects specifying both standard_parallel and scale_factor.
    let bad_ps = parse_grid_mapping(&make_var(
        "ps",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "polar_stereographic"),
            f64_attr("standard_parallel", vec![70.0]),
            f64_attr("scale_factor_at_projection_origin", vec![0.99]),
        ],
    ));
    assert!(validate_grid_mapping(&bad_ps).is_err());

    // Rotated pole geographic-like check requires rotation parameters.
    let rotated = parse_grid_mapping(&make_var(
        "rot",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "rotated_latitude_longitude"),
            f64_attr("grid_north_pole_latitude", vec![39.25]),
            f64_attr("grid_north_pole_longitude", vec![-162.0]),
            f64_attr("north_pole_grid_longitude", vec![0.0]),
        ],
    ));
    assert!(rotated.is_geographic_like());

    // HEALPix (CF-1.12).
    let healpix = parse_grid_mapping_checked(&make_var(
        "hp",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "healpix"),
            i32_attr("healpix_nside", vec![64]),
            str_attr("healpix_order", "nested"),
        ],
    ))
    .unwrap();
    assert!(matches!(
        healpix.grid_mapping,
        CfGridMapping::Healpix {
            nside: Some(64),
            ..
        }
    ));
    let bad_hp = parse_grid_mapping(&make_var(
        "hp_bad",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "healpix"),
            i32_attr("healpix_nside", vec![12]),
        ],
    ));
    assert!(validate_grid_mapping(&bad_hp).is_err());

    // Unknown projection stays intact in Other catch-all.
    let custom = parse_grid_mapping(&make_var(
        "c",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "future_projection"),
            f64_attr("k0", vec![0.999]),
        ],
    ));
    assert!(matches!(custom.grid_mapping, CfGridMapping::Other { .. }));
}

#[test]
fn multi_mapping_grid_mapping_wkt_aux_coords_and_extended_metadata() {
    let lat2d = make_var(
        "lat",
        vec![dim("y", 2), dim("x", 3)],
        NcType::Double,
        vec![str_attr("standard_name", "latitude")],
    );
    let lon2d = make_var(
        "lon",
        vec![dim("y", 2), dim("x", 3)],
        NcType::Double,
        vec![str_attr("standard_name", "longitude")],
    );
    let crs_osgb = make_var(
        "crsOSGB",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "transverse_mercator"),
            str_attr("crs_wkt", "PROJCRS[\"OSGB36\"]"),
            f64_attr("towgs84", vec![446.448, -125.157, 542.06]),
        ],
    );
    let crs_wgs = make_var(
        "crsWGS84",
        vec![],
        NcType::Int,
        vec![
            str_attr("grid_mapping_name", "latitude_longitude"),
            str_attr("spatial_ref", "GEOGCRS[\"WGS 84\"]"),
        ],
    );
    let clim = make_var(
        "climatology_bounds",
        vec![dim("time", 12), dim("nv", 2)],
        NcType::Double,
        vec![],
    );
    let time = make_var(
        "time",
        vec![dim("time", 12)],
        NcType::Double,
        vec![str_attr("climatology", "climatology_bounds")],
    );
    let ap = make_var("ap", vec![dim("lev", 3)], NcType::Double, vec![]);
    let b = make_var("b", vec![dim("lev", 3)], NcType::Double, vec![]);
    let ps = make_var("ps", vec![dim("y", 2), dim("x", 3)], NcType::Float, vec![]);
    let lev = make_var(
        "lev",
        vec![dim("lev", 3)],
        NcType::Double,
        vec![
            str_attr(
                "standard_name",
                "atmosphere_hybrid_sigma_pressure_coordinate",
            ),
            str_attr("formula_terms", "ap: ap b: b ps: ps"),
        ],
    );
    let qc = make_var(
        "temp_qc",
        vec![dim("y", 2), dim("x", 3)],
        NcType::Byte,
        vec![],
    );
    let temp = make_var(
        "temp",
        vec![dim("y", 2), dim("x", 3)],
        NcType::Float,
        vec![
            str_attr("coordinates", "lat lon"),
            str_attr("grid_mapping", "crsOSGB: x y crsWGS84 : lat lon"),
            str_attr("ancillary_variables", "temp_qc"),
        ],
    );
    let sub = NcGroup {
        name: "sub".into(),
        dimensions: vec![],
        variables: vec![temp.clone()],
        attributes: vec![],
        groups: vec![],
    };
    let root = NcGroup {
        name: "/".into(),
        dimensions: vec![
            dim("y", 2),
            dim("x", 3),
            dim("time", 12),
            dim("nv", 2),
            dim("lev", 3),
        ],
        variables: vec![
            lat2d,
            lon2d,
            crs_osgb,
            crs_wgs,
            clim,
            time.clone(),
            ap,
            b,
            ps,
            lev.clone(),
            qc,
            temp.clone(),
        ],
        attributes: vec![],
        groups: vec![sub],
    };

    let refs = parse_grid_mapping_attr("crsOSGB: x y crsWGS84 : lat lon");
    assert_eq!(refs.len(), 2);
    assert_eq!(refs[0].coordinates, vec!["x", "y"]);
    assert_eq!(refs[1].coordinates, vec!["lat", "lon"]);

    let all_crs = extract_all_crs(&temp, &root);
    assert_eq!(all_crs.len(), 2);
    assert_eq!(all_crs[0].crs.wkt(), Some("PROJCRS[\"OSGB36\"]"));
    assert_eq!(all_crs[0].crs.towgs84.len(), 3);
    assert_eq!(all_crs[1].crs.wkt(), Some("GEOGCRS[\"WGS 84\"]"));
    assert_eq!(extract_all_crs_in_tree(&root, &temp, "sub/temp").len(), 2);
    assert_eq!(
        extract_crs(&temp, &root).unwrap().grid_mapping_name,
        "transverse_mercator"
    );

    let aux = discover_auxiliary_axes(&temp, &root);
    assert_eq!(aux.len(), 2);
    assert_eq!(aux[0].axis_type, CfAxisType::Y);
    assert_eq!(aux[1].axis_type, CfAxisType::X);
    assert_eq!(
        discover_auxiliary_axes_in_tree(&root, &temp, "sub/temp").len(),
        2
    );

    assert_eq!(
        find_climatology_variable(&time, &root).unwrap().name,
        "climatology_bounds"
    );
    assert_eq!(find_ancillary_variables(&temp, &root)[0].name, "temp_qc");

    let terms = resolve_formula_terms(&lev, &root).unwrap();
    let term_names: Vec<(&str, &str)> = terms
        .iter()
        .map(|(k, v)| (k.as_str(), v.name.as_str()))
        .collect();
    assert_eq!(term_names, vec![("ap", "ap"), ("b", "b"), ("ps", "ps")]);
    assert!(parse_formula_terms("ap: ap b").is_err());

    let methods = parse_cell_methods(
        "time: mean (interval: 1 hour) area: lat: lon: mean where land over sea",
    )
    .unwrap();
    assert_eq!(methods.len(), 2);
    assert_eq!(methods[0].names, vec!["time"]);
    assert_eq!(methods[0].method, "mean");
    assert_eq!(methods[0].comment.as_deref(), Some("interval: 1 hour"));
    assert_eq!(methods[1].names, vec!["area", "lat", "lon"]);
    assert_eq!(methods[1].where_type.as_deref(), Some("land"));
    assert_eq!(methods[1].over_type.as_deref(), Some("sea"));
}

#[test]
fn wrf_char_times_xtime_cdo_timedelta_and_cf_time_units() {
    // WRF Classic CDF-1 fixture with Times(Time, DateStrLen=19) and XTIME(Time).
    let mut b = Cdf1Builder::new(0);
    let t_dim = b.dim("Time", 2);
    let s_dim = b.dim("DateStrLen", 19);
    b.var(
        "Times",
        vec![t_dim, s_dim],
        vec![],
        2,
        b"2000-01-24_00:00:002000-01-24_01:30:00".to_vec(),
        false,
    );
    b.var(
        "XTIME",
        vec![t_dim],
        vec![Cdf1Builder::enc_text(
            "units",
            "minutes since 2000-01-24 00:00:00",
        )],
        5,
        [0.0f32, 90.0f32]
            .into_iter()
            .flat_map(f32::to_be_bytes)
            .collect(),
        false,
    );
    let file = NcFile::from_bytes(&b.build()).unwrap();
    let char_times = file.cf_read_char_times("Times").unwrap();
    let xtime_vals = file.read_variable_as_f64("XTIME").unwrap();
    let xtime_ref = time_ref_from_variable(file.variable("XTIME").unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        char_times[0],
        decode_time_exact(xtime_vals[[0]], &xtime_ref).unwrap()
    );
    assert_eq!(
        char_times[1],
        decode_time_exact(xtime_vals[[1]], &xtime_ref).unwrap()
    );

    let (all_time_vars, errs) = file.cf_time_variables("/").unwrap();
    assert!(errs.is_empty());
    assert_eq!(all_time_vars.len(), 2);
    assert!(matches!(all_time_vars[0], CfTimeVariable::Char { .. }));
    assert!(matches!(all_time_vars[1], CfTimeVariable::Numeric { .. }));
    assert!(discover_variable_time_coordinate(
        file.variable("Times").unwrap(),
        file.root_group().unwrap()
    )
    .unwrap()
    .is_some());

    // Alternate DateStrLen != 19 with trailing NUL/space padding, ISO `T`, and bare dates.
    let padded_var = make_var(
        "Times",
        vec![dim("Time", 3), dim("DateStrLen", 24)],
        NcType::Char,
        vec![],
    );
    let mut padded = Vec::new();
    for s in [
        "2023-05-01_12:00:00\0\0\0\0\0",
        "2023-05-02T06:30:00     ",
        "2023-05-03\0             ",
    ] {
        padded.extend_from_slice(s.as_bytes());
    }
    let decoded = decode_char_times(&padded_var, &padded).unwrap();
    assert_eq!(
        decoded,
        vec![
            dt(CfCalendar::Standard, 2023, 5, 1, 12, 0, 0),
            dt(CfCalendar::Standard, 2023, 5, 2, 6, 30, 0),
            dt(CfCalendar::Standard, 2023, 5, 3, 0, 0, 0),
        ]
    );
    assert_eq!(
        decode_string_times(&["2023-05-01_12:00:00".to_string()], CfCalendar::Standard).unwrap(),
        vec![dt(CfCalendar::Standard, 2023, 5, 1, 12, 0, 0)]
    );

    // CF-1.9 units, legacy opt-in, compact epoch, CDO day-as-format, timedelta, substring guard.
    assert!(parse_time_units("months since 2000-01-01", CfCalendar::Standard).is_err());
    assert!(parse_time_units("years since 2000-01-01", CfCalendar::Standard).is_err());
    assert!(parse_time_units_legacy("months since 2000-01-01", CfCalendar::Standard).is_ok());
    let compact = parse_time_units("days since 19700101", CfCalendar::Standard).unwrap();
    assert_eq!(compact.epoch, dt(CfCalendar::Standard, 1970, 1, 1, 0, 0, 0));

    assert_eq!(
        parse_time_kind("day as %Y%m%d.%f", CfCalendar::Standard).unwrap(),
        Some(CfTimeKind::DayAsFormat)
    );
    assert_eq!(
        decode_day_as_format(20_230_415.5, CfCalendar::Standard).unwrap(),
        dt(CfCalendar::Standard, 2023, 4, 15, 12, 0, 0)
    );
    assert_eq!(
        parse_time_kind("hours", CfCalendar::Standard).unwrap(),
        Some(CfTimeKind::Duration(CfTimeUnit::Hours))
    );
    assert_eq!(
        decode_timedelta(1.5, CfTimeUnit::Hours).unwrap(),
        5_400_000_000_000
    );
    assert_eq!(
        decode_timedeltas(&[1.0, 2.0], CfTimeUnit::Days).unwrap(),
        vec![86_400_000_000_000, 172_800_000_000_000]
    );
    assert_eq!(
        parse_time_kind("resince 2000-01-01", CfCalendar::Standard).unwrap(),
        None
    );

    // Axis precedence: axis="X" suppresses time discovery even with `since` units.
    let group = NcGroup {
        name: "/".into(),
        dimensions: vec![dim("d", 2)],
        variables: vec![
            make_var(
                "not_time",
                vec![dim("d", 2)],
                NcType::Double,
                vec![
                    str_attr("axis", "X"),
                    str_attr("units", "days since 2000-01-01"),
                ],
            ),
            make_var(
                "time",
                vec![dim("d", 2)],
                NcType::Double,
                vec![
                    str_attr("standard_name", "forecast_reference_time"),
                    str_attr("units", "hours since 2020-01-01"),
                ],
            ),
            make_var(
                "step",
                vec![dim("d", 2)],
                NcType::Double,
                vec![
                    str_attr("standard_name", "forecast_period"),
                    str_attr("units", "hours"),
                ],
            ),
            make_var(
                "none_time",
                vec![dim("d", 2)],
                NcType::Double,
                vec![
                    str_attr("units", "days since 2000-01-01"),
                    str_attr("calendar", "none"),
                ],
            ),
        ],
        attributes: vec![],
        groups: vec![],
    };
    let (coords, errors) = discover_time_coordinates_with_errors(&group);
    assert!(errors.is_empty());
    let coord_names: Vec<&str> = coords.iter().map(|c| c.variable.name()).collect();
    assert_eq!(coord_names, vec!["time", "none_time"]);
    let (ref_v, step_v) = discover_forecast_time_pair(&group).unwrap();
    assert_eq!(
        (ref_v.name.as_str(), step_v.name.as_str()),
        ("time", "step")
    );
}

#[test]
fn ugrid_and_sgrid_preserve_integer_connectivity_and_validate_padding() {
    // Mixed triangle/quad mesh, start_index = 1, fill = 0 (incl. middle-of-row fill!).
    let mut b = Cdf1Builder::new(0);
    let n_face = b.dim("nMesh2_face", 2);
    let n_max = b.dim("nMaxMesh2_face_nodes", 4);
    b.var(
        "mesh2d",
        vec![],
        vec![
            Cdf1Builder::enc_text("cf_role", "mesh_topology"),
            Cdf1Builder::enc_i32("topology_dimension", &[2]),
            Cdf1Builder::enc_text("node_coordinates", "node_x node_y"),
            Cdf1Builder::enc_text("face_node_connectivity", "face_nodes"),
            Cdf1Builder::enc_text("face_dimension", "nMesh2_face"),
        ],
        4,
        0i32.to_be_bytes().to_vec(),
        false,
    );
    b.var(
        "face_nodes",
        vec![n_face, n_max],
        vec![
            Cdf1Builder::enc_i32("start_index", &[1]),
            Cdf1Builder::enc_i32("_FillValue", &[0]),
        ],
        4,
        [1i32, 0, 2, 3, 1, 2, 4, 5]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect(),
        false,
    );
    b.var(
        "face_nodes_t",
        vec![n_max, n_face],
        vec![
            Cdf1Builder::enc_i32("start_index", &[1]),
            Cdf1Builder::enc_i32("_FillValue", &[-999]),
        ],
        4,
        [1i32, 1, 2, 2, 3, 4, -999, 5]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect(),
        false,
    );
    b.var(
        "temp",
        vec![n_face],
        vec![
            Cdf1Builder::enc_text("mesh", "mesh2d"),
            Cdf1Builder::enc_text("location", "face"),
        ],
        5,
        [1.0f32, 2.0f32]
            .into_iter()
            .flat_map(f32::to_be_bytes)
            .collect(),
        false,
    );

    let file = NcFile::from_bytes(&b.build()).unwrap();
    let topos = file.cf_ugrid_topologies("/").unwrap();
    assert_eq!(topos.len(), 1);
    assert_eq!(topos[0].topology_dimension, 2);
    assert_eq!(
        topos[0].face_node_connectivity.as_deref(),
        Some("face_nodes")
    );

    let refs = file.cf_ugrid_variables("/").unwrap();
    assert_eq!(refs.len(), 1);
    assert_eq!(refs[0].location, UgridLocation::Face);

    let conn = file
        .read_ugrid_connectivity("face_nodes", Some("nMesh2_face"))
        .unwrap();
    assert!(!conn.transposed);
    assert_eq!(conn.start_index, 1);
    assert_eq!(conn.fill_value, Some(0));
    assert_eq!(conn.raw.dtype(), NcType::Int);
    assert_eq!(
        conn.decode_zero_based().unwrap(),
        vec![
            vec![Some(0), None, Some(1), Some(2)],
            vec![Some(0), Some(1), Some(3), Some(4)],
        ]
    );
    let csr = conn.to_csr().unwrap();
    assert_eq!(csr.row_offsets, vec![0, 3, 7]);
    assert_eq!(csr.indices, vec![0, 1, 2, 0, 1, 3, 4]);

    let conn_t = file
        .read_ugrid_connectivity("face_nodes_t", Some("nMesh2_face"))
        .unwrap();
    assert!(conn_t.transposed);
    assert_eq!(
        conn_t.decode_zero_based().unwrap(),
        vec![
            vec![Some(0), Some(1), Some(2), None],
            vec![Some(0), Some(1), Some(3), Some(4)],
        ]
    );

    // Reject negative non-fill index cleanly.
    let bad_conn = UgridConnectivity::from_raw(
        &make_var(
            "bad",
            vec![dim("f", 1), dim("n", 2)],
            NcType::Int,
            vec![i32_attr("start_index", vec![1])],
        ),
        RawIntegerArray::I32(vec![0, 2]),
        Some("f"),
    )
    .unwrap();
    assert!(bad_conn.decode_zero_based().is_err());

    // SGRID padding variants: none (n-1), low (n), high (n), both (n+1).
    let sgrid_group = NcGroup {
        name: "/".into(),
        dimensions: vec![
            dim("ni", 5),
            dim("mi_none", 4),
            dim("mi_low", 5),
            dim("mi_high", 5),
            dim("mi_both", 6),
        ],
        variables: vec![make_var(
            "grid",
            vec![],
            NcType::Int,
            vec![
                str_attr("cf_role", "grid_topology"),
                i32_attr("topology_dimension", vec![2]),
                str_attr(
                    "face_dimensions",
                    "mi_none: ni (padding: none) mi_low: ni (padding: low) mi_high: ni (padding: high) mi_both: ni (padding: both)",
                ),
            ],
        )],
        attributes: vec![],
        groups: vec![],
    };
    let sgrids = discover_sgrid_topologies(&sgrid_group).unwrap();
    assert_eq!(sgrids.len(), 1);
    assert_eq!(sgrids[0].face_dimensions[0].padding, SgridPadding::None);
    assert_eq!(sgrids[0].face_dimensions[1].padding, SgridPadding::Low);
    assert_eq!(sgrids[0].face_dimensions[2].padding, SgridPadding::High);
    assert_eq!(sgrids[0].face_dimensions[3].padding, SgridPadding::Both);

    let bad_sgrid = NcGroup {
        dimensions: vec![dim("ni", 5), dim("mi_bad", 3)],
        variables: vec![make_var(
            "grid",
            vec![],
            NcType::Int,
            vec![
                str_attr("cf_role", "grid_topology"),
                str_attr("face_dimensions", "mi_bad: ni (padding: none)"),
            ],
        )],
        ..sgrid_group
    };
    assert!(discover_sgrid_topologies(&bad_sgrid).is_err());
    assert!(discover_ugrid_topologies(&bad_sgrid).unwrap().is_empty());
    assert!(discover_ugrid_variables(&bad_sgrid).unwrap().is_empty());
}

#[test]
fn dsg_contiguous_indexed_incomplete_and_two_level_layouts() {
    // Contiguous ragged with _FillValue count (0 rows), zero-length instance, and unlimited obs dim.
    let mut b = Cdf1Builder::new(5);
    let st = b.dim("station", 4);
    let obs = b.dim("obs", 0); // unlimited
    b.global_text("featureType", "TimeSeries");
    b.var(
        "station_id",
        vec![st],
        vec![Cdf1Builder::enc_text("cf_role", "timeseries_id")],
        4,
        [10i32, 20, 30, 40]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect(),
        false,
    );
    b.var(
        "row_size",
        vec![st],
        vec![
            Cdf1Builder::enc_text("sample_dimension", "obs"),
            Cdf1Builder::enc_i32("_FillValue", &[-9]),
        ],
        4,
        [2i32, -9, 0, 3]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect(),
        false,
    );
    b.var(
        "temp",
        vec![obs],
        vec![],
        6,
        [10.0f64, 11.0, 30.0, 31.0, 32.0]
            .into_iter()
            .flat_map(f64::to_be_bytes)
            .collect(),
        true,
    );
    let file = NcFile::from_bytes(&b.build()).unwrap();
    let layout = file.dsg_layout("/").unwrap().unwrap();
    assert_eq!(layout.feature_type, DsgFeatureType::TimeSeries);
    assert_eq!(
        layout.id_variables,
        vec![(DsgRole::TimeSeriesId, "station_id".into())]
    );
    assert!(matches!(
        layout.storage,
        DsgStorageLayout::ContiguousRagged { .. }
    ));
    let parts = file.dsg_instance_indices(&layout).unwrap();
    assert_eq!(
        parts,
        vec![
            (0, DsgInstanceIndex::Contiguous(0..2)),
            (1, DsgInstanceIndex::Contiguous(2..2)),
            (2, DsgInstanceIndex::Contiguous(2..2)),
            (3, DsgInstanceIndex::Contiguous(2..5)),
        ]
    );
    assert_eq!(
        file.read_dsg_instance::<f64>("temp", &layout, 0).unwrap(),
        vec![10.0, 11.0]
    );
    assert!(file
        .read_dsg_instance::<f64>("temp", &layout, 1)
        .unwrap()
        .is_empty());
    assert_eq!(
        file.read_dsg_instance::<f64>("temp", &layout, 3).unwrap(),
        vec![30.0, 31.0, 32.0]
    );
    assert!(file.read_dsg_instance::<f64>("temp", &layout, 4).is_err());

    // Indexed ragged (unsorted interleaved rows + _FillValue index).
    let mut ib = Cdf1Builder::new(0);
    let ist = ib.dim("station", 3);
    let iobs = ib.dim("obs", 6);
    ib.global_text("featureType", "timeSeries");
    ib.var(
        "stationIndex",
        vec![iobs],
        vec![
            Cdf1Builder::enc_text("instance_dimension", "station"),
            Cdf1Builder::enc_i32("_FillValue", &[-1]),
        ],
        4,
        [2i32, 0, -1, 2, 1, 0]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect(),
        false,
    );
    ib.var(
        "val",
        vec![iobs],
        vec![],
        4,
        [100i32, 1, 999, 101, 50, 2]
            .into_iter()
            .flat_map(i32::to_be_bytes)
            .collect(),
        false,
    );
    let _ = ist;
    let ifile = NcFile::from_bytes(&ib.build()).unwrap();
    let ilayout = ifile.dsg_layout("/").unwrap().unwrap();
    assert_eq!(
        ifile.read_dsg_instance::<i32>("val", &ilayout, 0).unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        ifile.read_dsg_instance::<i32>("val", &ilayout, 1).unwrap(),
        vec![50]
    );
    assert_eq!(
        ifile.read_dsg_instance::<i32>("val", &ilayout, 2).unwrap(),
        vec![100, 101]
    );

    // Incomplete multidimensional array valid lengths.
    let mut ob = Cdf1Builder::new(0);
    let os = ob.dim("station", 2);
    let ot = ob.dim("time", 3);
    ob.var(
        "t",
        vec![os, ot],
        vec![Cdf1Builder::enc_f64("_FillValue", &[-999.0])],
        6,
        [1.0f64, 2.0, -999.0, 3.0, -999.0, f64::NAN]
            .into_iter()
            .flat_map(f64::to_be_bytes)
            .collect(),
        false,
    );
    let ofile = NcFile::from_bytes(&ob.build()).unwrap();
    assert_eq!(ofile.dsg_incomplete_valid_lengths("t").unwrap(), vec![2, 1]);

    // Validation errors.
    assert!(partition_contiguous_counts(&RawIntegerArray::I32(vec![-1, 2]), None, 1).is_err());
    assert!(partition_contiguous_counts(&RawIntegerArray::I32(vec![1, 1]), None, 3).is_err());
    assert!(partition_indexed_rows(&RawIntegerArray::I32(vec![0, 3]), None, 3, 2).is_err());

    // Two-level timeSeriesProfile composition.
    let two_group = NcGroup {
        name: "/".into(),
        dimensions: vec![dim("station", 2), dim("profile", 3), dim("obs", 5)],
        variables: vec![
            make_var(
                "prof_count",
                vec![dim("station", 2)],
                NcType::Int,
                vec![str_attr("sample_dimension", "profile")],
            ),
            make_var(
                "obs_count",
                vec![dim("profile", 3)],
                NcType::Int,
                vec![str_attr("sample_dimension", "obs")],
            ),
        ],
        attributes: vec![str_attr("featureType", "timeSeriesProfile")],
        groups: vec![],
    };
    let two_layout = detect_dsg_layout(&two_group).unwrap().unwrap();
    assert!(matches!(
        two_layout.storage,
        DsgStorageLayout::TwoLevel { .. }
    ));
    let outer = vec![
        (0, DsgInstanceIndex::Contiguous(0..2)),
        (1, DsgInstanceIndex::Contiguous(2..3)),
    ];
    let inner = vec![
        (0, DsgInstanceIndex::Contiguous(0..2)),
        (1, DsgInstanceIndex::Contiguous(2..3)),
        (2, DsgInstanceIndex::Contiguous(3..5)),
    ];
    let composed = compose_two_level_partitions(&outer, &inner).unwrap();
    assert_eq!(composed[0].1.len(), 2);
    assert_eq!(composed[1].1[0].1, DsgInstanceIndex::Contiguous(3..5));

    // Also verify discover_time_coordinates stays isolated on errors.
    let bad_group = NcGroup {
        name: "/".into(),
        dimensions: vec![dim("t", 2)],
        variables: vec![make_var(
            "t",
            vec![dim("t", 2)],
            NcType::Double,
            vec![str_attr("units", "months since 2000-01-01")],
        )],
        attributes: vec![],
        groups: vec![],
    };
    assert!(discover_time_coordinates(&bad_group).unwrap().is_empty());
    assert_eq!(discover_time_coordinates_with_errors(&bad_group).1.len(), 1);
    assert_eq!(discover_time_variables(&bad_group).1.len(), 1);
}
