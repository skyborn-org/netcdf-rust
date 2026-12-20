#![cfg(feature = "cf")]

use std::collections::HashMap;

use netcdf_reader::cf::{
    plan_time_rebase, read_geometry, read_geometry_collection, read_raw_integer_array,
    read_time_slice_from_file, CellMeasureResolution, InterpolationMethod, SubsamplingPrecision,
    TimeCoordinateValues, TimeRebaseOptions,
};
use netcdf_reader::NcFile;

type Attr = (&'static str, u32, u32, Vec<u8>);

struct VarSpec {
    name: &'static str,
    dimids: Vec<u32>,
    attrs: Vec<Attr>,
    nc_type: u32,
    data: Vec<u8>,
}

struct MiniCdf1 {
    dims: Vec<(&'static str, u32)>,
    global_attrs: Vec<Attr>,
    vars: Vec<VarSpec>,
}

impl MiniCdf1 {
    fn new() -> Self {
        Self {
            dims: Vec::new(),
            global_attrs: Vec::new(),
            vars: Vec::new(),
        }
    }

    fn dim(&mut self, name: &'static str, size: u32) -> u32 {
        let id = self.dims.len() as u32;
        self.dims.push((name, size));
        id
    }

    fn text_attr(name: &'static str, val: &str) -> Attr {
        let mut bytes = val.as_bytes().to_vec();
        let len = bytes.len() as u32;
        pad4(&mut bytes);
        (name, 2, len, bytes)
    }

    fn u8_attr(name: &'static str, vals: &[u8]) -> Attr {
        let mut bytes = vals.to_vec();
        pad4(&mut bytes);
        (name, 1, vals.len() as u32, bytes)
    }

    fn f64_attr(name: &'static str, vals: &[f64]) -> Attr {
        (
            name,
            6,
            vals.len() as u32,
            vals.iter().flat_map(|v| v.to_be_bytes()).collect(),
        )
    }

    fn f64_bytes(vals: &[f64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_be_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_be_bytes()).collect()
    }

    fn build(self) -> Vec<u8> {
        let mut buf = b"CDF\x01\0\0\0\0".to_vec();
        buf.extend_from_slice(&0x0Au32.to_be_bytes());
        buf.extend_from_slice(&(self.dims.len() as u32).to_be_bytes());
        for (name, size) in &self.dims {
            write_str(&mut buf, name);
            buf.extend_from_slice(&size.to_be_bytes());
        }
        write_attrs(&mut buf, &self.global_attrs);
        buf.extend_from_slice(&0x0Bu32.to_be_bytes());
        buf.extend_from_slice(&(self.vars.len() as u32).to_be_bytes());
        let mut offsets = Vec::with_capacity(self.vars.len());
        for var in &self.vars {
            write_str(&mut buf, var.name);
            buf.extend_from_slice(&(var.dimids.len() as u32).to_be_bytes());
            for d in &var.dimids {
                buf.extend_from_slice(&d.to_be_bytes());
            }
            write_attrs(&mut buf, &var.attrs);
            buf.extend_from_slice(&var.nc_type.to_be_bytes());
            let vsize = var.data.len().div_ceil(4) * 4;
            buf.extend_from_slice(&(vsize as u32).to_be_bytes());
            offsets.push(buf.len());
            buf.extend_from_slice(&0u32.to_be_bytes());
        }
        for (idx, var) in self.vars.iter().enumerate() {
            let off = buf.len() as u32;
            buf[offsets[idx]..offsets[idx] + 4].copy_from_slice(&off.to_be_bytes());
            buf.extend_from_slice(&var.data);
            pad4(&mut buf);
        }
        buf
    }
}

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_be_bytes());
    buf.extend_from_slice(s.as_bytes());
    pad4(buf);
}

fn write_attrs(buf: &mut Vec<u8>, attrs: &[Attr]) {
    if attrs.is_empty() {
        buf.extend_from_slice(&[0u8; 8]);
        return;
    }
    buf.extend_from_slice(&0x0Cu32.to_be_bytes());
    buf.extend_from_slice(&(attrs.len() as u32).to_be_bytes());
    for (name, ty, nelems, data) in attrs {
        write_str(buf, name);
        buf.extend_from_slice(&ty.to_be_bytes());
        buf.extend_from_slice(&nelems.to_be_bytes());
        buf.extend_from_slice(data);
    }
}

#[test]
fn reads_and_rebases_time_and_bounds_across_two_classic_files() {
    let make_file = |units: &str, t: &[f64], b: &[f64]| {
        let mut cdf = MiniCdf1::new();
        let td = cdf.dim("time", t.len() as u32);
        let nv = cdf.dim("nv", 2);
        cdf.vars.push(VarSpec {
            name: "time",
            dimids: vec![td],
            attrs: vec![
                MiniCdf1::text_attr("units", units),
                MiniCdf1::text_attr("calendar", "proleptic_gregorian"),
                MiniCdf1::text_attr("bounds", "time_bnds"),
            ],
            nc_type: 6,
            data: MiniCdf1::f64_bytes(t),
        });
        cdf.vars.push(VarSpec {
            name: "time_bnds",
            dimids: vec![td, nv],
            attrs: vec![],
            nc_type: 6,
            data: MiniCdf1::f64_bytes(b),
        });
        NcFile::from_bytes(&cdf.build()).unwrap()
    };

    let f1 = make_file("days since 2000-01-01", &[0.0, 1.0], &[0.0, 0.5, 0.5, 1.5]);
    let f2 = make_file(
        "hours since 2000-01-03",
        &[0.0, 24.0],
        &[-12.0, 12.0, 12.0, 36.0],
    );
    let s1 = read_time_slice_from_file(&f1, "time").unwrap();
    let s2 = read_time_slice_from_file(&f2, "time").unwrap();
    let plan = plan_time_rebase(&[s1, s2], &TimeRebaseOptions::default()).unwrap();
    assert_eq!(
        plan.concatenated_values(),
        TimeCoordinateValues::F64(vec![0.0, 1.0, 2.0, 3.0])
    );
    assert_eq!(
        plan.concatenated_bounds().unwrap().values,
        TimeCoordinateValues::F64(vec![0.0, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5])
    );
}

#[test]
fn reads_simple_geometry_collection_and_single_instance_slice() {
    let mut cdf = MiniCdf1::new();
    let inst = cdf.dim("instance", 2);
    let parts = cdf.dim("part", 3);
    let nodes = cdf.dim("node", 14);
    cdf.vars.push(VarSpec {
        name: "basin_data",
        dimids: vec![inst],
        attrs: vec![MiniCdf1::text_attr("geometry", "geom_container")],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[1.0, 2.0]),
    });
    cdf.vars.push(VarSpec {
        name: "geom_container",
        dimids: vec![],
        attrs: vec![
            MiniCdf1::text_attr("geometry_type", "polygon"),
            MiniCdf1::text_attr("node_coordinates", "x y"),
            MiniCdf1::text_attr("node_count", "node_count"),
            MiniCdf1::text_attr("part_node_count", "part_node_count"),
            MiniCdf1::text_attr("interior_ring", "interior_ring"),
        ],
        nc_type: 4,
        data: MiniCdf1::i32_bytes(&[0]),
    });
    cdf.vars.push(VarSpec {
        name: "x",
        dimids: vec![nodes],
        attrs: vec![],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[
            0.0, 10.0, 10.0, 0.0, 0.0, 2.0, 2.0, 8.0, 8.0, 2.0, 20.0, 25.0, 25.0, 20.0,
        ]),
    });
    cdf.vars.push(VarSpec {
        name: "y",
        dimids: vec![nodes],
        attrs: vec![],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[
            0.0, 0.0, 10.0, 10.0, 0.0, 2.0, 8.0, 8.0, 2.0, 2.0, 0.0, 0.0, 5.0, 0.0,
        ]),
    });
    cdf.vars.push(VarSpec {
        name: "node_count",
        dimids: vec![inst],
        attrs: vec![],
        nc_type: 4,
        data: MiniCdf1::i32_bytes(&[10, 4]),
    });
    cdf.vars.push(VarSpec {
        name: "part_node_count",
        dimids: vec![parts],
        attrs: vec![],
        nc_type: 4,
        data: MiniCdf1::i32_bytes(&[5, 5, 4]),
    });
    cdf.vars.push(VarSpec {
        name: "interior_ring",
        dimids: vec![parts],
        attrs: vec![],
        nc_type: 4,
        data: MiniCdf1::i32_bytes(&[0, 1, 0]),
    });
    let file = NcFile::from_bytes(&cdf.build()).unwrap();
    let schema = file
        .cf_variable_geometry_schema("basin_data")
        .unwrap()
        .unwrap();
    let coll = read_geometry_collection(&file, &schema).unwrap();
    let single = read_geometry(&file, &schema, 1).unwrap();
    assert_eq!(coll.geometry(1).unwrap(), single);
    assert_eq!(
        u32::from_le_bytes(single.to_wkb().unwrap()[1..5].try_into().unwrap()),
        3
    );
    assert!(coll.geometry(0).unwrap().to_geojson().contains("Polygon"));
    // instance == count must return Err(InvalidData), never panic.
    assert!(matches!(
        read_geometry(&file, &schema, 2),
        Err(netcdf_reader::Error::InvalidData(_))
    ));
}

#[test]
fn evaluates_vertical_flags_cell_measures_and_subsampling_metadata() {
    let mut cdf = MiniCdf1::new();
    cdf.global_attrs
        .push(MiniCdf1::text_attr("external_variables", "volcello"));
    let lev = cdf.dim("lev", 2);
    let x = cdf.dim("x", 3);
    cdf.vars.push(VarSpec {
        name: "lev",
        dimids: vec![lev],
        attrs: vec![
            MiniCdf1::text_attr(
                "standard_name",
                "atmosphere_hybrid_sigma_pressure_coordinate",
            ),
            MiniCdf1::text_attr("formula_terms", "a: a b: b ps: ps p0: p0"),
        ],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[0.5, 0.9]),
    });
    cdf.vars.push(VarSpec {
        name: "a",
        dimids: vec![lev],
        attrs: vec![],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[0.1, 0.2]),
    });
    cdf.vars.push(VarSpec {
        name: "b",
        dimids: vec![lev],
        attrs: vec![],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[0.9, 0.5]),
    });
    cdf.vars.push(VarSpec {
        name: "p0",
        dimids: vec![],
        attrs: vec![],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[100_000.0]),
    });
    cdf.vars.push(VarSpec {
        name: "ps",
        dimids: vec![x],
        attrs: vec![MiniCdf1::f64_attr("_FillValue", &[-999.0])],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[101_000.0, -999.0, 99_000.0]),
    });
    cdf.vars.push(VarSpec {
        name: "areacella",
        dimids: vec![x],
        attrs: vec![],
        nc_type: 6,
        data: MiniCdf1::f64_bytes(&[1.0, 2.0, 3.0]),
    });
    cdf.vars.push(VarSpec {
        name: "qc",
        dimids: vec![x],
        attrs: vec![
            MiniCdf1::u8_attr("flag_masks", &[1, 2]),
            MiniCdf1::text_attr("flag_meanings", "cloud rain"),
            MiniCdf1::text_attr("cell_measures", "area: areacella volume: volcello"),
        ],
        nc_type: 1,
        data: vec![0, 1, 3],
    });
    cdf.vars.push(VarSpec {
        name: "interp",
        dimids: vec![],
        attrs: vec![
            MiniCdf1::text_attr("interpolation_name", "bi_linear_latitude_longitude"),
            MiniCdf1::text_attr("tie_point_mapping", "lat lon: tp_lat tp_lon"),
            MiniCdf1::text_attr("computational_precision", "single"),
        ],
        nc_type: 4,
        data: MiniCdf1::i32_bytes(&[0]),
    });

    let file = NcFile::from_bytes(&cdf.build()).unwrap();
    let mut slices = HashMap::new();
    slices.insert("x".to_string(), 0..2);
    let p = file
        .cf_evaluate_vertical_coordinate("lev", &["x".into(), "lev".into()], Some(&slices))
        .unwrap();
    assert_eq!(p.shape(), &[2, 2]);
    assert!((p[[0, 0]] - (0.1 * 100_000.0 + 0.9 * 101_000.0)).abs() < 1e-10);
    assert!(p[[1, 0]].is_nan());

    let flags = file.cf_variable_flags("qc").unwrap().unwrap();
    let raw_qc = read_raw_integer_array(&file, "qc").unwrap();
    let rain_mask = flags.decode_flag_mask("rain", &raw_qc, &[3]).unwrap();
    assert_eq!(rain_mask.as_slice().unwrap(), &[false, false, true]);

    let cm = file.cf_variable_cell_measures("qc").unwrap();
    assert_eq!(cm.len(), 2);
    assert!(matches!(cm[0].resolution, CellMeasureResolution::InFile(v) if v.name == "areacella"));
    assert_eq!(cm[1].resolution, CellMeasureResolution::External);

    let sub = file.cf_variable_subsampling("interp").unwrap().unwrap();
    assert_eq!(sub.method, InterpolationMethod::BiLinearLatitudeLongitude);
    assert_eq!(sub.precision, SubsamplingPrecision::Single);
}
