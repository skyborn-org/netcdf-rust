#![cfg(feature = "netcdf4")]

//! Deterministic seed-driven stateful differential writer harness.
//!
//! Generates reproducible random sequences of NetCDF write/reopen/mutate
//! operations across Classic (CDF-1), Offset64 (CDF-2), CDF-5, NetCDF-4, and
//! `archival_nc4_classic`, checks every checkpoint against an independent
//! ground-truth model (`f64` parity `rtol=1e-11`, `atol=1e-12`,
//! `equal_nan=true`), verifies strict archival HDF5 checksums, and invokes
//! `h5stat` / `h5debug` / `h5repack` whenever those HDF5 tools are available in
//! `PATH`.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use hdf5_reader::Hdf5File;
use netcdf_core::{NcAttrValue, NcAttribute, NcType};
use netcdf_reader::NcFile;
use netcdf_writer::{
    verify_hdf5_path, AppendVarSlice, AppendVariableSpec, ClassicEnddefParams, ClassicFileEditor,
    ClassicRecordSlice, LayoutHints, Nc4Appender, NcArchivalProfile, NcFileBuilder, NcWriteFormat,
    NcWriteOptions,
};

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_f64(&mut self) -> f64 {
        let v = self.next_u64();
        if v % 29 == 0 {
            f64::NAN
        } else {
            let signed = (v % 4096) as i64 - 2048;
            (signed as f64) * 0.125
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ModelAttr {
    Text(String),
    Doubles(Vec<f64>),
}

#[derive(Debug, Clone)]
struct ModelVar {
    dims: Vec<String>,
    data: Vec<f64>,
    attrs: BTreeMap<String, ModelAttr>,
}

#[derive(Debug, Clone)]
struct ModelState {
    dims: BTreeMap<String, (u64, bool)>,
    vars: BTreeMap<String, ModelVar>,
    root_attrs: BTreeMap<String, ModelAttr>,
    groups: BTreeMap<String, BTreeMap<String, ModelAttr>>,
}

impl ModelState {
    fn var_shape(&self, vname: &str) -> Vec<u64> {
        self.vars[vname]
            .dims
            .iter()
            .map(|d| self.dims[d].0)
            .collect()
    }
}

fn assert_f64_parity(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch for {label}: {} vs {}",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let ok = if a.is_nan() && e.is_nan() {
            true
        } else if a.is_nan() || e.is_nan() {
            false
        } else {
            (a - e).abs() <= 1e-12 + 1e-11 * e.abs()
        };
        assert!(
            ok,
            "value mismatch for {label}[{idx}]: actual={a} vs expected={e}"
        );
    }
}

fn assert_attrs_match(label: &str, actual: &[NcAttribute], expected: &BTreeMap<String, ModelAttr>) {
    let mut got: BTreeMap<String, ModelAttr> = BTreeMap::new();
    for attr in actual {
        if attr.name == "_FillValue" {
            continue;
        }
        if let Some(s) = attr.value.as_string() {
            got.insert(attr.name.clone(), ModelAttr::Text(s));
        } else if let Some(v) = attr.value.as_f64_vec() {
            got.insert(attr.name.clone(), ModelAttr::Doubles(v));
        }
    }
    assert_eq!(
        got.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>(),
        "attribute key mismatch at {label}"
    );
    for (k, exp) in expected {
        match (&got[k], exp) {
            (ModelAttr::Text(a), ModelAttr::Text(e)) => {
                assert_eq!(a, e, "text attr mismatch for {label}@{k}");
            }
            (ModelAttr::Doubles(a), ModelAttr::Doubles(e)) => {
                assert_f64_parity(&format!("{label}@{k}"), a, e);
            }
            _ => panic!("attr type mismatch for {label}@{k}"),
        }
    }
}

fn run_optional_hdf5_cli_checks(path: &Path, scratch_dir: &Path, check_repack: bool) {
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
        if let Some(root_addr) = h5.superblock().root_object_header_address {
            let probe = Command::new("h5debug").arg(path).output();
            if let Ok(out) = probe {
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    out.status.success() && !stderr.contains("HDF5-DIAG"),
                    "h5debug superblock failed on {}: stderr={stderr}",
                    path.display()
                );
                let ohdr = Command::new("h5debug")
                    .arg(path)
                    .arg(root_addr.to_string())
                    .output()
                    .unwrap();
                let ohdr_err = String::from_utf8_lossy(&ohdr.stderr);
                assert!(
                    ohdr.status.success() && !ohdr_err.contains("HDF5-DIAG"),
                    "h5debug root OHDR failed on {}: stderr={ohdr_err}",
                    path.display()
                );
            }
        }
    }

    if check_repack {
        if let Ok(probe) = Command::new("h5repack").arg("--version").output() {
            if probe.status.success() {
                let repacked = scratch_dir.join("repacked.nc");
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

fn verify_file_matches_model(
    path: &Path,
    model: &ModelState,
    archival_profile: Option<NcArchivalProfile>,
    is_nc4: bool,
    scratch_dir: &Path,
    check_repack: bool,
) {
    if let Some(profile) = archival_profile {
        let rep = verify_hdf5_path(path, Some(&profile.hdf5)).unwrap();
        assert_eq!(rep.superblock_version, 2);
    }

    let nc = NcFile::open(path).unwrap();
    let got_dims: BTreeMap<String, u64> = nc
        .dimensions()
        .unwrap()
        .iter()
        .map(|d| (d.name.clone(), d.size))
        .collect();
    let exp_dims: BTreeMap<String, u64> = model
        .dims
        .iter()
        .map(|(k, &(sz, _))| (k.clone(), sz))
        .collect();
    assert_eq!(
        got_dims,
        exp_dims,
        "dimension mismatch in {}",
        path.display()
    );

    assert_attrs_match("root", nc.global_attributes().unwrap(), &model.root_attrs);

    for (vname, mvar) in &model.vars {
        let var = nc.variable(vname).unwrap();
        assert_eq!(
            var.shape(),
            model.var_shape(vname),
            "shape mismatch for {vname}"
        );
        assert_attrs_match(vname, var.attributes(), &mvar.attrs);
        let arr = nc.read_variable_as_f64(vname).unwrap();
        assert_f64_parity(vname, arr.as_slice().unwrap(), &mvar.data);
    }

    for (gpath, gattrs) in &model.groups {
        let grp = nc.group(gpath).unwrap();
        assert_attrs_match(gpath, &grp.attributes, gattrs);
    }

    if is_nc4 {
        run_optional_hdf5_cli_checks(path, scratch_dir, check_repack);
    }
}

fn run_seeded_nc4_sequence(seed: u64, archival: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!(
        "stateful_{}_{seed}.nc",
        if archival { "archival" } else { "nc4" }
    ));
    let mut rng = XorShift64::new(seed);
    let profile = archival.then(NcArchivalProfile::archival_nc4_classic);
    let write_fmt = if archival {
        NcWriteFormat::Nc4Classic
    } else {
        NcWriteFormat::Nc4
    };

    let nx = 4 + (rng.next_usize(5) as u64);
    let init_t = 2 + (rng.next_usize(3) as u64);
    let mut x_dim = String::from("x");
    let mut main_var = String::from("tas");

    let init_tas: Vec<f64> = (0..(init_t * nx)).map(|_| rng.next_f64()).collect();
    let init_lon: Vec<f64> = (0..nx).map(|i| i as f64 * 1.5).collect();

    let mut b = NcFileBuilder::new();
    if let Some(p) = profile {
        b.set_archival_profile(Some(p));
    }
    let td = b.add_unlimited_dimension("time").unwrap();
    let xd = b.add_dimension(&x_dim, nx).unwrap();
    let v_tas = b.add_variable::<f64>(&main_var, &[td, xd]).unwrap();
    let v_lon = b.add_variable::<f64>("lon", &[xd]).unwrap();
    b.set_variable_chunking(v_tas, [2, 2]).unwrap();
    b.set_variable_deflate(v_tas, Some(3), true).unwrap();
    b.set_variable_fletcher32(v_tas, true).unwrap();
    b.write_variable(v_tas, &init_tas).unwrap();
    b.write_variable(v_lon, &init_lon).unwrap();
    b.add_attribute("title", NcAttrValue::Chars(format!("seed_{seed}")))
        .unwrap();
    b.add_variable_attribute(v_tas, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    b.write_path(&path, NcWriteOptions { format: write_fmt }, true)
        .unwrap();

    let mut model = ModelState {
        dims: BTreeMap::from([
            ("time".into(), (init_t, true)),
            (x_dim.clone(), (nx, false)),
        ]),
        vars: BTreeMap::from([
            (
                main_var.clone(),
                ModelVar {
                    dims: vec!["time".into(), x_dim.clone()],
                    data: init_tas,
                    attrs: BTreeMap::from([("units".into(), ModelAttr::Text("K".into()))]),
                },
            ),
            (
                "lon".into(),
                ModelVar {
                    dims: vec![x_dim.clone()],
                    data: init_lon,
                    attrs: BTreeMap::new(),
                },
            ),
        ]),
        root_attrs: BTreeMap::from([("title".into(), ModelAttr::Text(format!("seed_{seed}")))]),
        groups: BTreeMap::new(),
    };

    verify_file_matches_model(&path, &model, profile, true, dir.path(), true);

    let mut attr_counter = 0u32;
    let mut extra_counter = 0u32;
    let mut group_counter = 0u32;
    let mut renamed_var = false;
    let mut renamed_dim = false;

    for checkpoint in 0..6usize {
        let mut app = if let Some(p) = profile {
            Nc4Appender::open_path_with_profile(&path, p).unwrap()
        } else {
            Nc4Appender::open_path(&path).unwrap()
        };

        // 1. Append along unlimited dimension across all time-varying variables.
        let add_t = 1 + (rng.next_usize(3) as u64);
        let time_vars: Vec<String> = model
            .vars
            .iter()
            .filter(|(_, v)| v.dims.first().map(String::as_str) == Some("time"))
            .map(|(k, _)| k.clone())
            .collect();
        let mut raw_bufs: Vec<(String, Vec<f64>, Vec<u8>)> = Vec::new();
        for tv in &time_vars {
            let vals: Vec<f64> = (0..(add_t * nx)).map(|_| rng.next_f64()).collect();
            let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            raw_bufs.push((tv.clone(), vals, raw));
        }
        let slices: Vec<AppendVarSlice<'_>> = raw_bufs
            .iter()
            .map(|(name, _, raw)| AppendVarSlice::from_le_bytes(name, NcType::Double, raw))
            .collect();
        app.append_along_dim("time", add_t, &slices).unwrap();
        model.dims.get_mut("time").unwrap().0 += add_t;
        for (name, vals, _) in raw_bufs {
            model.vars.get_mut(&name).unwrap().data.extend(vals);
        }

        // 2. Partial and strided chunk overwrites on main_var.
        let cur_t = model.dims["time"].0;
        let t0 = rng.next_usize(cur_t as usize) as u64;
        let x0 = rng.next_usize(nx as usize) as u64;
        let ct = (1 + rng.next_usize((cur_t - t0) as usize) as u64).min(3);
        let cx = (1 + rng.next_usize((nx - x0) as usize) as u64).min(3);
        let patch: Vec<f64> = (0..(ct * cx)).map(|_| rng.next_f64()).collect();
        app.write_region(&main_var, &[t0, x0], &[ct, cx], &patch)
            .unwrap();
        {
            let mvar = model.vars.get_mut(&main_var).unwrap();
            for dt in 0..ct {
                for dx in 0..cx {
                    let dst = ((t0 + dt) * nx + (x0 + dx)) as usize;
                    let src = (dt * cx + dx) as usize;
                    mvar.data[dst] = patch[src];
                }
            }
        }
        // Strided element overwrites spanning multiple chunks.
        for x_idx in (0..nx).step_by(2) {
            let v = rng.next_f64();
            app.write_region(&main_var, &[t0, x_idx], &[1, 1], &[v])
                .unwrap();
            let dst = (t0 * nx + x_idx) as usize;
            model.vars.get_mut(&main_var).unwrap().data[dst] = v;
        }

        // 3. Attribute storm (>8 attrs & large payload -> OCHK continuation) + updates + deletes.
        let burst = if checkpoint == 1 { 12 } else { 2 };
        for j in 0..burst {
            attr_counter += 1;
            let name = format!("meta_{attr_counter:03}");
            let payload = if j == 0 && checkpoint == 1 {
                format!("ochk_large_{seed}_{attr_counter}_").repeat(96)
            } else {
                format!("v_{seed}_{attr_counter}")
            };
            app.set_attribute(
                None,
                &NcAttribute {
                    name: name.clone(),
                    value: NcAttrValue::Chars(payload.clone()),
                },
            )
            .unwrap();
            model.root_attrs.insert(name, ModelAttr::Text(payload));
        }
        if checkpoint >= 2 {
            if let Some(victim) = model.root_attrs.keys().next().cloned() {
                assert!(app.delete_attribute(None, &victim).unwrap());
                model.root_attrs.remove(&victim);
            }
        }
        // Update variable attribute with numeric array.
        let scale_vals = vec![rng.next_f64(), checkpoint as f64];
        app.set_attribute(
            Some(&main_var),
            &NcAttribute {
                name: "calib".into(),
                value: NcAttrValue::Doubles(scale_vals.clone()),
            },
        )
        .unwrap();
        model
            .vars
            .get_mut(&main_var)
            .unwrap()
            .attrs
            .insert("calib".into(), ModelAttr::Doubles(scale_vals));

        // 4. Object renames across checkpoints.
        if checkpoint == 2 && !renamed_var {
            let new_name = format!("tas_r{seed}");
            app.rename_variable(&main_var, &new_name).unwrap();
            let entry = model.vars.remove(&main_var).unwrap();
            model.vars.insert(new_name.clone(), entry);
            main_var = new_name;
            renamed_var = true;
        }
        if checkpoint == 3 && !renamed_dim {
            let new_dim = format!("x_r{seed}");
            app.rename_dimension(&x_dim, &new_dim).unwrap();
            let dval = model.dims.remove(&x_dim).unwrap();
            model.dims.insert(new_dim.clone(), dval);
            for mv in model.vars.values_mut() {
                for d in &mut mv.dims {
                    if d == &x_dim {
                        *d = new_dim.clone();
                    }
                }
            }
            x_dim = new_dim;
            renamed_dim = true;
        }

        // 5. Nested groups (full NetCDF-4 only).
        if !archival && checkpoint % 2 == 0 {
            group_counter += 1;
            let gpath = format!("g{group_counter}/nested_{group_counter}");
            app.create_group(&gpath).unwrap();
            let gval = format!("grp_note_{seed}_{group_counter}");
            app.set_attribute(
                Some(&gpath),
                &NcAttribute {
                    name: "note".into(),
                    value: NcAttrValue::Chars(gval.clone()),
                },
            )
            .unwrap();
            model.groups.insert(
                gpath,
                BTreeMap::from([("note".into(), ModelAttr::Text(gval))]),
            );
        }

        // 6. Add new variable with varied chunk shapes and filter pipelines.
        if checkpoint == 1 || checkpoint == 4 {
            extra_counter += 1;
            let ev_name = format!("extra_{extra_counter}");
            let cur_t = model.dims["time"].0;
            let ev_vals: Vec<f64> = (0..(cur_t * nx)).map(|_| rng.next_f64()).collect();
            let mut spec =
                AppendVariableSpec::new::<f64>(&ev_name, vec!["time".into(), x_dim.clone()])
                    .chunked(vec![3, (nx / 2).max(1)]);
            if checkpoint == 1 {
                spec = spec.deflate(4, true).fletcher32(true);
            } else {
                spec = spec.fletcher32(true);
            }
            app.add_variable(&spec, &ev_vals).unwrap();
            model.vars.insert(
                ev_name,
                ModelVar {
                    dims: vec!["time".into(), x_dim.clone()],
                    data: ev_vals,
                    attrs: BTreeMap::new(),
                },
            );
        }

        if archival {
            let _ = app.finish_verified().unwrap();
        } else {
            let _ = app.finish().unwrap();
        }

        verify_file_matches_model(&path, &model, profile, true, dir.path(), checkpoint == 5);
    }

    // Verify OCHK continuation was physically triggered during the attribute storm.
    let final_bytes = std::fs::read(&path).unwrap();
    assert!(
        final_bytes.windows(4).any(|w| w == b"OCHK"),
        "expected OCHK header continuation after attribute storm on seed {seed}"
    );
}

fn run_seeded_classic_sequence(seed: u64, fmt: NcWriteFormat) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("classic_{fmt:?}_{seed}.nc"));
    let mut rng = XorShift64::new(seed);
    let nx = 5u64;
    let init_t = 2u64;
    let mut x_dim = String::from("x");
    let mut main_var = String::from("temp");

    let init_vals: Vec<f64> = (0..(init_t * nx)).map(|_| rng.next_f64()).collect();
    let mut b = NcFileBuilder::new();
    b.set_layout_hints(LayoutHints::default().header_min_free(2048));
    let td = b.add_unlimited_dimension("time").unwrap();
    let xd = b.add_dimension(&x_dim, nx).unwrap();
    let vt = b.add_variable::<f64>(&main_var, &[td, xd]).unwrap();
    b.write_variable(vt, &init_vals).unwrap();
    b.add_attribute("seed_tag", NcAttrValue::Chars(format!("s{seed}")))
        .unwrap();
    b.write_path(&path, NcWriteOptions { format: fmt }, true)
        .unwrap();

    let mut model = ModelState {
        dims: BTreeMap::from([
            ("time".into(), (init_t, true)),
            (x_dim.clone(), (nx, false)),
        ]),
        vars: BTreeMap::from([(
            main_var.clone(),
            ModelVar {
                dims: vec!["time".into(), x_dim.clone()],
                data: init_vals,
                attrs: BTreeMap::new(),
            },
        )]),
        root_attrs: BTreeMap::from([("seed_tag".into(), ModelAttr::Text(format!("s{seed}")))]),
        groups: BTreeMap::new(),
    };

    verify_file_matches_model(&path, &model, None, false, dir.path(), false);

    for step in 0..4usize {
        let mut ed = ClassicFileEditor::open_path(&path).unwrap();
        let add_t = 1 + (rng.next_usize(3) as u64);
        let vals: Vec<f64> = (0..(add_t * nx)).map(|_| rng.next_f64()).collect();
        let be: Vec<u8> = vals.iter().flat_map(|v| v.to_be_bytes()).collect();
        ed.append_records(
            add_t,
            &[ClassicRecordSlice::from_be_bytes(
                &main_var,
                NcType::Double,
                &be,
            )],
        )
        .unwrap();
        model.dims.get_mut("time").unwrap().0 += add_t;
        model.vars.get_mut(&main_var).unwrap().data.extend(vals);

        ed.redef().unwrap();
        let aname = format!("attr_{step}");
        let aval = if step == 1 {
            format!("classic_grow_{seed}_").repeat(128)
        } else {
            format!("short_{step}")
        };
        ed.set_attribute(
            None,
            NcAttribute {
                name: aname.clone(),
                value: NcAttrValue::Chars(aval.clone()),
            },
        )
        .unwrap();
        model.root_attrs.insert(aname, ModelAttr::Text(aval));

        if step == 2 {
            let new_var = format!("temp_r{seed}");
            ed.rename_variable(&main_var, &new_var).unwrap();
            let mv = model.vars.remove(&main_var).unwrap();
            model.vars.insert(new_var.clone(), mv);
            main_var = new_var;
        }
        if step == 3 {
            let new_dim = format!("x_r{seed}");
            ed.rename_dimension(&x_dim, &new_dim).unwrap();
            let d = model.dims.remove(&x_dim).unwrap();
            model.dims.insert(new_dim.clone(), d);
            for mv in model.vars.values_mut() {
                for dm in &mut mv.dims {
                    if dm == &x_dim {
                        *dm = new_dim.clone();
                    }
                }
            }
            x_dim = new_dim;
        }
        ed.enddef(ClassicEnddefParams::default()).unwrap();
        let _ = ed.finish().unwrap();

        verify_file_matches_model(&path, &model, None, false, dir.path(), false);
    }
}

#[test]
fn stateful_seeded_nc4_and_archival_sequences_maintain_checkpoint_parity() {
    for seed in [7u64, 42, 1337] {
        run_seeded_nc4_sequence(seed, false);
        run_seeded_nc4_sequence(seed, true);
    }
}

#[test]
fn stateful_seeded_classic_family_sequences_maintain_checkpoint_parity() {
    for (seed, fmt) in [
        (11u64, NcWriteFormat::Classic),
        (29u64, NcWriteFormat::Offset64),
        (73u64, NcWriteFormat::Cdf5),
    ] {
        run_seeded_classic_sequence(seed, fmt);
    }
}
