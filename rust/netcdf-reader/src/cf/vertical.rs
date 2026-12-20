//! CF Appendix D parametric vertical coordinate evaluation.
//!
//! Evaluates dimensionless vertical coordinates (`formula_terms`) into physical
//! pressure, height, or depth `ArrayD<f64>` fields with arbitrary dimension-order
//! broadcasting, `_FillValue`/`NaN` propagation, and slice-scoped evaluation.

use std::collections::HashMap;
use std::ops::Range;

use ndarray::{ArrayD, IxDyn};

use crate::error::{Error, Result};
use crate::types::{NcSliceInfo, NcSliceInfoElem, NcVariable};
use crate::NcFile;

use super::bounds::parse_formula_terms;
use super::{checked_shape_product, resolve_var_path_in_tree};

/// Supported CF Appendix D parametric vertical coordinate formulas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerticalFormula {
    AtmosphereLnPressure,
    AtmosphereSigma,
    AtmosphereHybridSigmaPressure,
    AtmosphereHybridHeight,
    AtmosphereSleve,
    OceanSigma,
    OceanS,
    OceanSG1,
    OceanSG2,
    OceanSigmaZ,
    OceanDoubleSigma,
}

impl VerticalFormula {
    /// Match a CF `standard_name` for a parametric vertical coordinate.
    pub fn from_standard_name(name: &str) -> Option<Self> {
        match name.trim() {
            "atmosphere_ln_pressure_coordinate" => Some(Self::AtmosphereLnPressure),
            "atmosphere_sigma_coordinate" => Some(Self::AtmosphereSigma),
            "atmosphere_hybrid_sigma_pressure_coordinate" => {
                Some(Self::AtmosphereHybridSigmaPressure)
            }
            "atmosphere_hybrid_height_coordinate" => Some(Self::AtmosphereHybridHeight),
            "atmosphere_sleve_coordinate" => Some(Self::AtmosphereSleve),
            "ocean_sigma_coordinate" => Some(Self::OceanSigma),
            "ocean_s_coordinate" => Some(Self::OceanS),
            "ocean_s_coordinate_g1" => Some(Self::OceanSG1),
            "ocean_s_coordinate_g2" => Some(Self::OceanSG2),
            "ocean_sigma_z_coordinate" => Some(Self::OceanSigmaZ),
            "ocean_double_sigma_coordinate" => Some(Self::OceanDoubleSigma),
            _ => None,
        }
    }
}

/// Named numeric array operand carrying its dimension names for order-independent broadcasting.
#[derive(Debug, Clone)]
pub struct NamedField {
    pub dims: Vec<String>,
    pub data: ArrayD<f64>,
}

impl NamedField {
    pub fn scalar(value: f64) -> Self {
        Self {
            dims: Vec::new(),
            data: ArrayD::from_elem(IxDyn(&[]), value),
        }
    }

    pub fn from_1d(dim: impl Into<String>, values: Vec<f64>) -> Result<Self> {
        let len = values.len();
        let data = ArrayD::from_shape_vec(IxDyn(&[len]), values)
            .map_err(|e| Error::InvalidData(format!("invalid 1-D field shape: {e}")))?;
        Ok(Self {
            dims: vec![dim.into()],
            data,
        })
    }

    /// Map each dimension name to its axis index in `target_dims`, returning a flat-strided reader.
    fn plan_broadcast<'a>(&'a self, target_dims: &[String]) -> Result<BroadcastField<'a>> {
        if self.dims.len() != self.data.ndim() {
            return Err(Error::InvalidData(format!(
                "field has {} dim names for rank-{} array",
                self.dims.len(),
                self.data.ndim()
            )));
        }
        let mut target_axes = Vec::with_capacity(self.dims.len());
        let shape = self.data.shape();
        for (axis, dim_name) in self.dims.iter().enumerate() {
            let pos = target_dims
                .iter()
                .position(|name| name == dim_name)
                .ok_or_else(|| {
                    Error::InvalidData(format!(
                        "field dimension '{dim_name}' is missing from target dimensions {target_dims:?}"
                    ))
                })?;
            target_axes.push((pos, shape[axis]));
        }
        let flat = self.data.as_slice_memory_order();
        let strides: Vec<usize> = if flat.is_some() {
            let mut s = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                s[i] = s[i + 1] * shape[i + 1];
            }
            s
        } else {
            Vec::new()
        };
        Ok(BroadcastField {
            data: &self.data,
            target_axes,
            flat_std: if self.data.is_standard_layout() {
                flat
            } else {
                None
            },
            row_strides: strides,
        })
    }
}

struct BroadcastField<'a> {
    data: &'a ArrayD<f64>,
    target_axes: Vec<(usize, usize)>,
    flat_std: Option<&'a [f64]>,
    row_strides: Vec<usize>,
}

impl BroadcastField<'_> {
    #[inline]
    fn get(&self, target_idx: &[usize], scratch: &mut [usize]) -> f64 {
        if let Some(slice) = self.flat_std {
            let mut offset = 0usize;
            for (axis, &(t_axis, _)) in self.target_axes.iter().enumerate() {
                offset += target_idx[t_axis] * self.row_strides[axis];
            }
            slice[offset]
        } else {
            for (axis, &(t_axis, _)) in self.target_axes.iter().enumerate() {
                scratch[axis] = target_idx[t_axis];
            }
            self.data[IxDyn(&scratch[..self.target_axes.len()])]
        }
    }
}

fn required<'a>(terms: &'a HashMap<String, NamedField>, key: &str) -> Result<&'a NamedField> {
    terms.get(key).ok_or_else(|| {
        Error::InvalidData(format!(
            "missing required CF Appendix D formula term '{key}'"
        ))
    })
}

fn validate_target_shape(
    target_dims: &[String],
    terms: &HashMap<String, NamedField>,
) -> Result<Vec<usize>> {
    let mut shape: Vec<Option<usize>> = vec![None; target_dims.len()];
    for (name, field) in terms {
        if field.dims.len() != field.data.ndim() {
            return Err(Error::InvalidData(format!(
                "formula term '{name}' has {} dim names for rank-{} data",
                field.dims.len(),
                field.data.ndim()
            )));
        }
        for (axis, dim_name) in field.dims.iter().enumerate() {
            let Some(pos) = target_dims.iter().position(|d| d == dim_name) else {
                return Err(Error::InvalidData(format!(
                    "formula term '{name}' references dimension '{dim_name}' not in target {target_dims:?}"
                )));
            };
            let len = field.data.shape()[axis];
            if let Some(prev) = shape[pos] {
                if prev != len {
                    return Err(Error::InvalidData(format!(
                        "dimension '{dim_name}' size mismatch on term '{name}': {len} vs {prev}"
                    )));
                }
            } else {
                shape[pos] = Some(len);
            }
        }
    }
    shape
        .into_iter()
        .enumerate()
        .map(|(i, opt)| {
            opt.ok_or_else(|| {
                Error::InvalidData(format!(
                    "target dimension '{}' is not constrained by any formula term",
                    target_dims[i]
                ))
            })
        })
        .collect()
}

fn next_multi_index(idx: &mut [usize], shape: &[usize]) -> bool {
    for axis in (0..idx.len()).rev() {
        idx[axis] += 1;
        if idx[axis] < shape[axis] {
            return true;
        }
        idx[axis] = 0;
    }
    false
}

fn run_eval<F>(shape: &[usize], total: usize, mut f: F) -> Vec<f64>
where
    F: FnMut(&[usize], &mut [usize]) -> f64,
{
    let mut out = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    let mut idx = vec![0usize; shape.len()];
    let mut scratch = vec![0usize; shape.len().max(1)];
    loop {
        out.push(f(&idx, &mut scratch));
        if !next_multi_index(&mut idx, shape) {
            break;
        }
    }
    out
}

/// Evaluate any CF Appendix D formula over `target_dims` in exact `f64` arithmetic.
pub fn evaluate_vertical_formula(
    formula: VerticalFormula,
    terms: &HashMap<String, NamedField>,
    target_dims: &[String],
) -> Result<ArrayD<f64>> {
    evaluate_vertical_formula_with_k_offset(formula, terms, target_dims, 0, None)
}

fn evaluate_vertical_formula_with_k_offset(
    formula: VerticalFormula,
    terms: &HashMap<String, NamedField>,
    target_dims: &[String],
    k_start: usize,
    full_k_len: Option<usize>,
) -> Result<ArrayD<f64>> {
    let shape = validate_target_shape(target_dims, terms)?;
    let total = checked_shape_product(&shape, "vertical coordinate output size")?;

    let data = match formula {
        VerticalFormula::AtmosphereLnPressure => {
            let p0 = required(terms, "p0")?.plan_broadcast(target_dims)?;
            let lev = required(terms, "lev")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, s| p0.get(i, s) * (-lev.get(i, s)).exp())
        }
        VerticalFormula::AtmosphereSigma => {
            let sigma = required(terms, "sigma")?.plan_broadcast(target_dims)?;
            let ps = required(terms, "ps")?.plan_broadcast(target_dims)?;
            let ptop = required(terms, "ptop")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, s| {
                let pt = ptop.get(i, s);
                pt + sigma.get(i, s) * (ps.get(i, s) - pt)
            })
        }
        VerticalFormula::AtmosphereHybridSigmaPressure => {
            let b = required(terms, "b")?.plan_broadcast(target_dims)?;
            let ps = required(terms, "ps")?.plan_broadcast(target_dims)?;
            if let Some(ap_field) = terms.get("ap") {
                let ap = ap_field.plan_broadcast(target_dims)?;
                run_eval(&shape, total, |i, s| {
                    ap.get(i, s) + b.get(i, s) * ps.get(i, s)
                })
            } else {
                let a = required(terms, "a")?.plan_broadcast(target_dims)?;
                let p0 = required(terms, "p0")?.plan_broadcast(target_dims)?;
                run_eval(&shape, total, |i, s| {
                    a.get(i, s) * p0.get(i, s) + b.get(i, s) * ps.get(i, s)
                })
            }
        }
        VerticalFormula::AtmosphereHybridHeight => {
            let a = required(terms, "a")?.plan_broadcast(target_dims)?;
            let b = required(terms, "b")?.plan_broadcast(target_dims)?;
            let orog = required(terms, "orog")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, s| {
                a.get(i, s) + b.get(i, s) * orog.get(i, s)
            })
        }
        VerticalFormula::AtmosphereSleve => {
            let a = required(terms, "a")?.plan_broadcast(target_dims)?;
            let b1 = required(terms, "b1")?.plan_broadcast(target_dims)?;
            let b2 = required(terms, "b2")?.plan_broadcast(target_dims)?;
            let ztop = required(terms, "ztop")?.plan_broadcast(target_dims)?;
            let zsurf1 = required(terms, "zsurf1")?.plan_broadcast(target_dims)?;
            let zsurf2 = required(terms, "zsurf2")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, s| {
                a.get(i, s) * ztop.get(i, s)
                    + b1.get(i, s) * zsurf1.get(i, s)
                    + b2.get(i, s) * zsurf2.get(i, s)
            })
        }
        VerticalFormula::OceanSigma => {
            let sigma = required(terms, "sigma")?.plan_broadcast(target_dims)?;
            let eta = required(terms, "eta")?.plan_broadcast(target_dims)?;
            let depth = required(terms, "depth")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, s| {
                let e = eta.get(i, s);
                e + sigma.get(i, s) * (depth.get(i, s) + e)
            })
        }
        VerticalFormula::OceanS => {
            let s_coord = required(terms, "s")?.plan_broadcast(target_dims)?;
            let eta = required(terms, "eta")?.plan_broadcast(target_dims)?;
            let depth = required(terms, "depth")?.plan_broadcast(target_dims)?;
            let a = required(terms, "a")?.plan_broadcast(target_dims)?;
            let b = required(terms, "b")?.plan_broadcast(target_dims)?;
            let depth_c = required(terms, "depth_c")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, sc| {
                let sv = s_coord.get(i, sc);
                let av = a.get(i, sc);
                let bv = b.get(i, sc);
                let c = if av == 0.0 {
                    sv
                } else {
                    (1.0 - bv) * (av * sv).sinh() / av.sinh()
                        + bv * ((av * (sv + 0.5)).tanh() / (2.0 * (0.5 * av).tanh()) - 0.5)
                };
                let dc = depth_c.get(i, sc);
                eta.get(i, sc) * (1.0 + sv) + dc * sv + (depth.get(i, sc) - dc) * c
            })
        }
        VerticalFormula::OceanSG1 => {
            let s_coord = required(terms, "s")?.plan_broadcast(target_dims)?;
            let c_stretch = required(terms, "C")?.plan_broadcast(target_dims)?;
            let eta = required(terms, "eta")?.plan_broadcast(target_dims)?;
            let depth = required(terms, "depth")?.plan_broadcast(target_dims)?;
            let depth_c = required(terms, "depth_c")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, sc| {
                let sv = s_coord.get(i, sc);
                let dc = depth_c.get(i, sc);
                let d = depth.get(i, sc);
                let s_val = dc * sv + (d - dc) * c_stretch.get(i, sc);
                s_val + eta.get(i, sc) * (1.0 + s_val / d)
            })
        }
        VerticalFormula::OceanSG2 => {
            let s_coord = required(terms, "s")?.plan_broadcast(target_dims)?;
            let c_stretch = required(terms, "C")?.plan_broadcast(target_dims)?;
            let eta = required(terms, "eta")?.plan_broadcast(target_dims)?;
            let depth = required(terms, "depth")?.plan_broadcast(target_dims)?;
            let depth_c = required(terms, "depth_c")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, sc| {
                let dc = depth_c.get(i, sc);
                let d = depth.get(i, sc);
                let e = eta.get(i, sc);
                let s_val = (dc * s_coord.get(i, sc) + d * c_stretch.get(i, sc)) / (dc + d);
                e + (e + d) * s_val
            })
        }
        VerticalFormula::OceanSigmaZ => {
            let sigma = required(terms, "sigma")?.plan_broadcast(target_dims)?;
            let eta = required(terms, "eta")?.plan_broadcast(target_dims)?;
            let depth = required(terms, "depth")?.plan_broadcast(target_dims)?;
            let depth_c = required(terms, "depth_c")?.plan_broadcast(target_dims)?;
            let zlev = required(terms, "zlev")?.plan_broadcast(target_dims)?;
            run_eval(&shape, total, |i, sc| {
                let sig = sigma.get(i, sc);
                if sig.is_nan() {
                    zlev.get(i, sc)
                } else {
                    let e = eta.get(i, sc);
                    let dc = depth_c.get(i, sc);
                    e + sig * (dc.min(depth.get(i, sc)) + e)
                }
            })
        }
        VerticalFormula::OceanDoubleSigma => {
            let sigma_field = required(terms, "sigma")?;
            let k_dim = sigma_field.dims.first().ok_or_else(|| {
                Error::InvalidData(
                    "ocean_double_sigma_coordinate 'sigma' must be at least 1-D".into(),
                )
            })?;
            let k_axis = target_dims.iter().position(|d| d == k_dim).ok_or_else(|| {
                Error::InvalidData(format!(
                    "vertical dim '{k_dim}' missing from target dims {target_dims:?}"
                ))
            })?;
            let sigma = sigma_field.plan_broadcast(target_dims)?;
            let depth = required(terms, "depth")?.plan_broadcast(target_dims)?;
            let z1 = required(terms, "z1")?.plan_broadcast(target_dims)?;
            let z2 = required(terms, "z2")?.plan_broadcast(target_dims)?;
            let a = required(terms, "a")?.plan_broadcast(target_dims)?;
            let href = required(terms, "href")?.plan_broadcast(target_dims)?;
            let kc_val = required(terms, "k_c")?
                .data
                .iter()
                .next()
                .copied()
                .ok_or_else(|| {
                    Error::InvalidData("ocean_double_sigma_coordinate 'k_c' is empty".into())
                })?;
            let k_limit = full_k_len.unwrap_or(shape[k_axis]);
            if !kc_val.is_finite()
                || kc_val < 0.0
                || kc_val.fract() != 0.0
                || kc_val >= k_limit as f64
            {
                return Err(Error::InvalidData(format!(
                    "ocean_double_sigma_coordinate 'k_c' must be an integer in 0..{k_limit}, got {kc_val}"
                )));
            }
            let kc = kc_val as usize;
            run_eval(&shape, total, |i, sc| {
                let d = depth.get(i, sc);
                let z1v = z1.get(i, sc);
                let z2v = z2.get(i, sc);
                let f = if z1v == z2v {
                    z1v
                } else {
                    0.5 * (z1v + z2v)
                        + 0.5
                            * (z1v - z2v)
                            * (2.0 * a.get(i, sc) / (z1v - z2v) * (d - href.get(i, sc))).tanh()
                };
                let sig = sigma.get(i, sc);
                let global_k = k_start.saturating_add(i[k_axis]);
                if global_k <= kc {
                    sig * f
                } else {
                    f + (sig - 1.0) * (d - f)
                }
            })
        }
    };

    ArrayD::from_shape_vec(IxDyn(&shape), data).map_err(|e| {
        Error::InvalidData(format!("failed to assemble vertical coordinate array: {e}"))
    })
}

fn read_masked_term(
    file: &NcFile,
    var_path: &str,
    var: &NcVariable,
    slices: Option<&HashMap<String, Range<usize>>>,
) -> Result<NamedField> {
    let dims: Vec<String> = var.dimensions.iter().map(|d| d.name.clone()).collect();
    let data = if let Some(ranges) = slices {
        let selections: Vec<NcSliceInfoElem> = dims
            .iter()
            .map(|dim_name| {
                if let Some(r) = ranges.get(dim_name) {
                    NcSliceInfoElem::Slice {
                        start: r.start as u64,
                        end: r.end as u64,
                        step: 1,
                    }
                } else {
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: u64::MAX,
                        step: 1,
                    }
                }
            })
            .collect();
        file.read_variable_slice_unpacked_masked(var_path, &NcSliceInfo { selections })?
    } else {
        file.read_variable_unpacked_masked(var_path)?
    };
    Ok(NamedField { dims, data })
}

/// Evaluate a file's parametric vertical coordinate using its `standard_name` and `formula_terms`.
///
/// Pass `dim_slices` to compute only a hyperslab (e.g. a single time step or tile)
/// without materializing the full 4-D field in memory.
pub fn compute_vertical_coordinate(
    file: &NcFile,
    coord_var_path: &str,
    target_dims: &[String],
    dim_slices: Option<&HashMap<String, Range<usize>>>,
) -> Result<ArrayD<f64>> {
    let var = file.variable(coord_var_path)?;
    let std_name = var
        .attribute("standard_name")
        .and_then(|a| a.value.as_string())
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "vertical coordinate '{coord_var_path}' is missing 'standard_name'"
            ))
        })?;
    let formula = VerticalFormula::from_standard_name(&std_name).ok_or_else(|| {
        Error::UnsupportedFeature(format!(
            "unsupported parametric vertical coordinate standard_name '{std_name}'"
        ))
    })?;
    let root = file.root_group()?;
    let raw_terms = var
        .attribute("formula_terms")
        .and_then(|a| a.value.as_string())
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "vertical coordinate '{coord_var_path}' is missing 'formula_terms'"
            ))
        })?;
    let parsed = parse_formula_terms(&raw_terms)?;
    let mut terms = HashMap::with_capacity(parsed.len());
    let mut k_start = 0usize;
    let mut full_k_len = None;
    for (term, target) in parsed {
        if let Some((full_path, term_var)) = resolve_var_path_in_tree(root, coord_var_path, &target)
        {
            if formula == VerticalFormula::OceanDoubleSigma && term == "sigma" {
                if let Some(k_dim) = term_var.dimensions.first() {
                    full_k_len = usize::try_from(k_dim.size).ok();
                    k_start = dim_slices
                        .and_then(|s| s.get(&k_dim.name))
                        .map_or(0, |r| r.start);
                }
            }
            terms.insert(
                term,
                read_masked_term(file, &full_path, term_var, dim_slices)?,
            );
        }
    }
    if terms.is_empty() {
        return Err(Error::InvalidData(format!(
            "vertical coordinate '{coord_var_path}' has no resolvable 'formula_terms'"
        )));
    }
    evaluate_vertical_formula_with_k_offset(formula, &terms, target_dims, k_start, full_k_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        let tol = 1e-12 + 1e-11 * b.abs();
        assert!(
            (a - b).abs() <= tol,
            "mismatch: left={a}, right={b}, diff={}",
            (a - b).abs()
        );
    }

    #[test]
    fn evaluates_atmosphere_formulas_with_dimension_permutations() {
        let mut terms = HashMap::new();
        terms.insert(
            "a".into(),
            NamedField::from_1d("lev", vec![0.1, 0.2]).unwrap(),
        );
        terms.insert(
            "b".into(),
            NamedField::from_1d("lev", vec![0.9, 0.5]).unwrap(),
        );
        terms.insert("p0".into(), NamedField::scalar(100_000.0));
        let ps_data = ArrayD::from_shape_vec(
            IxDyn(&[1, 2, 2]),
            vec![101_000.0, 99_000.0, f64::NAN, 95_000.0],
        )
        .unwrap();
        terms.insert(
            "ps".into(),
            NamedField {
                dims: vec!["time".into(), "lat".into(), "lon".into()],
                data: ps_data,
            },
        );
        let dims_tl = vec!["time".into(), "lev".into(), "lat".into(), "lon".into()];
        let dims_lt = vec!["lat".into(), "lon".into(), "lev".into(), "time".into()];
        let p_tl = evaluate_vertical_formula(
            VerticalFormula::AtmosphereHybridSigmaPressure,
            &terms,
            &dims_tl,
        )
        .unwrap();
        let p_lt = evaluate_vertical_formula(
            VerticalFormula::AtmosphereHybridSigmaPressure,
            &terms,
            &dims_lt,
        )
        .unwrap();
        approx(p_tl[[0, 0, 0, 0]], 0.1 * 100_000.0 + 0.9 * 101_000.0);
        approx(p_lt[[0, 0, 0, 0]], p_tl[[0, 0, 0, 0]]);
        assert!(p_tl[[0, 1, 1, 0]].is_nan());
        assert!(p_lt[[1, 0, 1, 0]].is_nan());

        // `ap + b * ps` form
        terms.remove("a");
        terms.remove("p0");
        terms.insert(
            "ap".into(),
            NamedField::from_1d("lev", vec![10_000.0, 20_000.0]).unwrap(),
        );
        let p_ap = evaluate_vertical_formula(
            VerticalFormula::AtmosphereHybridSigmaPressure,
            &terms,
            &dims_tl,
        )
        .unwrap();
        approx(p_ap[[0, 1, 0, 1]], 20_000.0 + 0.5 * 99_000.0);

        // `atmosphere_sigma_coordinate`
        let mut sig_terms = HashMap::new();
        sig_terms.insert(
            "sigma".into(),
            NamedField::from_1d("lev", vec![0.0, 1.0]).unwrap(),
        );
        sig_terms.insert("ptop".into(), NamedField::scalar(500.0));
        sig_terms.insert(
            "ps".into(),
            NamedField::from_1d("x", vec![1000.0, 900.0]).unwrap(),
        );
        let p_sig = evaluate_vertical_formula(
            VerticalFormula::AtmosphereSigma,
            &sig_terms,
            &["lev".into(), "x".into()],
        )
        .unwrap();
        approx(p_sig[[0, 0]], 500.0);
        approx(p_sig[[1, 1]], 900.0);

        // `atmosphere_hybrid_height_coordinate`
        let mut hh = HashMap::new();
        hh.insert(
            "a".into(),
            NamedField::from_1d("lev", vec![100.0, 500.0]).unwrap(),
        );
        hh.insert(
            "b".into(),
            NamedField::from_1d("lev", vec![0.8, 0.2]).unwrap(),
        );
        hh.insert(
            "orog".into(),
            NamedField::from_1d("x", vec![1000.0]).unwrap(),
        );
        let z = evaluate_vertical_formula(
            VerticalFormula::AtmosphereHybridHeight,
            &hh,
            &["lev".into(), "x".into()],
        )
        .unwrap();
        approx(z[[0, 0]], 900.0);
        approx(z[[1, 0]], 700.0);
    }

    #[test]
    fn evaluates_ocean_sigma_s_g1_g2_and_double_sigma() {
        let mut common = HashMap::new();
        common.insert("eta".into(), NamedField::from_1d("x", vec![0.5]).unwrap());
        common.insert(
            "depth".into(),
            NamedField::from_1d("x", vec![100.0]).unwrap(),
        );
        common.insert("depth_c".into(), NamedField::scalar(10.0));
        common.insert("s".into(), NamedField::from_1d("k", vec![-0.5]).unwrap());
        common.insert("C".into(), NamedField::from_1d("k", vec![-0.25]).unwrap());

        let dims = ["k".to_string(), "x".to_string()];
        let g1 = evaluate_vertical_formula(VerticalFormula::OceanSG1, &common, &dims).unwrap();
        let s1 = 10.0 * (-0.5) + (100.0 - 10.0) * (-0.25);
        approx(g1[[0, 0]], s1 + 0.5 * (1.0 + s1 / 100.0));

        let g2 = evaluate_vertical_formula(VerticalFormula::OceanSG2, &common, &dims).unwrap();
        let s2 = (10.0 * (-0.5) + 100.0 * (-0.25)) / (10.0 + 100.0);
        approx(g2[[0, 0]], 0.5 + (0.5 + 100.0) * s2);

        let mut os = common.clone();
        os.insert("a".into(), NamedField::scalar(0.0));
        os.insert("b".into(), NamedField::scalar(1.0));
        let z_os = evaluate_vertical_formula(VerticalFormula::OceanS, &os, &dims).unwrap();
        approx(z_os[[0, 0]], 0.5 * 0.5 + 10.0 * (-0.5) + 90.0 * (-0.5));

        os.insert("a".into(), NamedField::scalar(3.0));
        os.insert("b".into(), NamedField::scalar(0.4));
        let c_ref = (1.0 - 0.4) * (3.0_f64 * -0.5).sinh() / 3.0_f64.sinh()
            + 0.4 * ((3.0_f64 * 0.0).tanh() / (2.0 * (1.5_f64).tanh()) - 0.5);
        let z_os_ab = evaluate_vertical_formula(VerticalFormula::OceanS, &os, &dims).unwrap();
        approx(z_os_ab[[0, 0]], 0.5 * 0.5 + 10.0 * (-0.5) + 90.0 * c_ref);

        // `ocean_sigma_coordinate` & `ocean_sigma_z_coordinate`
        let mut osig = HashMap::new();
        osig.insert(
            "sigma".into(),
            NamedField::from_1d("k", vec![-0.5, f64::NAN]).unwrap(),
        );
        osig.insert("eta".into(), NamedField::from_1d("x", vec![1.0]).unwrap());
        osig.insert(
            "depth".into(),
            NamedField::from_1d("x", vec![100.0]).unwrap(),
        );
        osig.insert("depth_c".into(), NamedField::scalar(20.0));
        osig.insert(
            "zlev".into(),
            NamedField::from_1d("k", vec![-999.0, -50.0]).unwrap(),
        );
        let z_osz = evaluate_vertical_formula(VerticalFormula::OceanSigmaZ, &osig, &dims).unwrap();
        approx(z_osz[[0, 0]], 1.0 + (-0.5) * (20.0 + 1.0));
        approx(z_osz[[1, 0]], -50.0);

        let z_osig = evaluate_vertical_formula(VerticalFormula::OceanSigma, &osig, &dims).unwrap();
        approx(z_osig[[0, 0]], 1.0 + (-0.5) * 101.0);

        // `atmosphere_ln_pressure_coordinate` & `atmosphere_sleve_coordinate`
        let mut lnp = HashMap::new();
        lnp.insert("p0".into(), NamedField::scalar(1000.0));
        lnp.insert(
            "lev".into(),
            NamedField::from_1d("k", vec![0.0, 1.0]).unwrap(),
        );
        let p_lnp =
            evaluate_vertical_formula(VerticalFormula::AtmosphereLnPressure, &lnp, &["k".into()])
                .unwrap();
        approx(p_lnp[[0]], 1000.0);
        approx(p_lnp[[1]], 1000.0 * (-1.0_f64).exp());

        let mut sleve = HashMap::new();
        sleve.insert("a".into(), NamedField::from_1d("k", vec![0.5]).unwrap());
        sleve.insert("b1".into(), NamedField::from_1d("k", vec![0.3]).unwrap());
        sleve.insert("b2".into(), NamedField::from_1d("k", vec![0.2]).unwrap());
        sleve.insert("ztop".into(), NamedField::scalar(10_000.0));
        sleve.insert(
            "zsurf1".into(),
            NamedField::from_1d("x", vec![1000.0]).unwrap(),
        );
        sleve.insert(
            "zsurf2".into(),
            NamedField::from_1d("x", vec![200.0]).unwrap(),
        );
        let z_sl =
            evaluate_vertical_formula(VerticalFormula::AtmosphereSleve, &sleve, &dims).unwrap();
        approx(z_sl[[0, 0]], 5000.0 + 300.0 + 40.0);

        let mut ods = HashMap::new();
        ods.insert(
            "sigma".into(),
            NamedField::from_1d("k", vec![0.5, 1.5]).unwrap(),
        );
        ods.insert(
            "depth".into(),
            NamedField::from_1d("x", vec![200.0]).unwrap(),
        );
        ods.insert("z1".into(), NamedField::scalar(100.0));
        ods.insert("z2".into(), NamedField::scalar(50.0));
        ods.insert("a".into(), NamedField::scalar(1.0));
        ods.insert("href".into(), NamedField::scalar(200.0));
        ods.insert("k_c".into(), NamedField::scalar(0.0));
        let z_ds =
            evaluate_vertical_formula(VerticalFormula::OceanDoubleSigma, &ods, &dims).unwrap();
        let f = 0.5 * (100.0 + 50.0); // tanh(0) = 0
        approx(z_ds[[0, 0]], 0.5 * f);
        approx(z_ds[[1, 0]], f + 0.5 * (200.0 - f));

        // z1 == z2 must return the finite limit f = z1 instead of NaN.
        ods.insert("z2".into(), NamedField::scalar(100.0));
        let z_eq =
            evaluate_vertical_formula(VerticalFormula::OceanDoubleSigma, &ods, &dims).unwrap();
        approx(z_eq[[0, 0]], 0.5 * 100.0);
        approx(z_eq[[1, 0]], 100.0 + 0.5 * (200.0 - 100.0));

        // k_c out of range (including huge float exceeding usize::MAX) must be rejected.
        ods.insert("k_c".into(), NamedField::scalar(2.0));
        assert!(evaluate_vertical_formula(VerticalFormula::OceanDoubleSigma, &ods, &dims).is_err());
        ods.insert("k_c".into(), NamedField::scalar(1e30));
        assert!(evaluate_vertical_formula(VerticalFormula::OceanDoubleSigma, &ods, &dims).is_err());
    }

    #[test]
    fn vertical_fortran_order_packed_terms_and_sliced_ocean_double_sigma() {
        use ndarray::ShapeBuilder;

        // 1. Non-standard-layout (Fortran-order) lower-rank NamedField must not panic.
        let mut terms = HashMap::new();
        terms.insert(
            "a".into(),
            NamedField::from_1d("lev", vec![0.1, 0.2]).unwrap(),
        );
        terms.insert(
            "b".into(),
            NamedField::from_1d("lev", vec![0.9, 0.5]).unwrap(),
        );
        terms.insert("p0".into(), NamedField::scalar(100_000.0));
        let ps_std = ndarray::Array2::from_shape_vec(
            (2, 3),
            vec![
                100_000.0, 101_000.0, 102_000.0, 95_000.0, 96_000.0, 97_000.0,
            ],
        )
        .unwrap();
        let mut ps_f = ndarray::Array2::zeros((2, 3).f());
        ps_f.assign(&ps_std);
        assert!(!ps_f.is_standard_layout());
        terms.insert(
            "ps".into(),
            NamedField {
                dims: vec!["lat".into(), "lon".into()],
                data: ps_f.into_dyn(),
            },
        );
        let dims = vec!["lev".into(), "lat".into(), "lon".into()];
        let out_f = evaluate_vertical_formula(
            VerticalFormula::AtmosphereHybridSigmaPressure,
            &terms,
            &dims,
        )
        .unwrap();
        terms.insert(
            "ps".into(),
            NamedField {
                dims: vec!["lat".into(), "lon".into()],
                data: ps_std.into_dyn(),
            },
        );
        let out_std = evaluate_vertical_formula(
            VerticalFormula::AtmosphereHybridSigmaPressure,
            &terms,
            &dims,
        )
        .unwrap();
        assert_eq!(out_f, out_std);

        // Minimal CDF-1 builder for file-backed packed terms and OceanDoubleSigma slicing.
        let pad4 = |b: &mut Vec<u8>| {
            while b.len() % 4 != 0 {
                b.push(0);
            }
        };
        let push_s = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u32).to_be_bytes());
            b.extend_from_slice(s.as_bytes());
            pad4(b);
        };
        let push_txt = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_s(b, k);
            b.extend_from_slice(&2u32.to_be_bytes());
            b.extend_from_slice(&(v.len() as u32).to_be_bytes());
            b.extend_from_slice(v.as_bytes());
            pad4(b);
        };
        let push_f64 = |b: &mut Vec<u8>, k: &str, v: f64| {
            push_s(b, k);
            b.extend_from_slice(&6u32.to_be_bytes());
            b.extend_from_slice(&1u32.to_be_bytes());
            b.extend_from_slice(&v.to_be_bytes());
        };

        // 2. Packed i16 `ps` term must unpack scale_factor/add_offset.
        let mut b = Vec::new();
        b.extend_from_slice(b"CDF\x01");
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(&10u32.to_be_bytes());
        b.extend_from_slice(&2u32.to_be_bytes());
        push_s(&mut b, "lev");
        b.extend_from_slice(&1u32.to_be_bytes());
        push_s(&mut b, "x");
        b.extend_from_slice(&1u32.to_be_bytes());
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(&0u32.to_be_bytes());
        b.extend_from_slice(&11u32.to_be_bytes());
        b.extend_from_slice(&4u32.to_be_bytes());
        let mut slots = Vec::new();
        let mut write_var = |name: &str,
                             dim_ids: &[u32],
                             nc_type: u32,
                             payload_len: usize,
                             attrs: &dyn Fn(&mut Vec<u8>)| {
            push_s(&mut b, name);
            b.extend_from_slice(&(dim_ids.len() as u32).to_be_bytes());
            for &d in dim_ids {
                b.extend_from_slice(&d.to_be_bytes());
            }
            attrs(&mut b);
            b.extend_from_slice(&nc_type.to_be_bytes());
            let vsize = (payload_len + 3) & !3;
            b.extend_from_slice(&(vsize as u32).to_be_bytes());
            slots.push(b.len());
            b.extend_from_slice(&0u32.to_be_bytes());
        };
        write_var("lev", &[0], 6, 8, &|b| {
            b.extend_from_slice(&12u32.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            push_txt(b, "standard_name", "atmosphere_sigma_coordinate");
            push_txt(b, "formula_terms", "sigma: lev ps: ps ptop: ptop");
        });
        write_var("ps", &[1], 3, 2, &|b| {
            b.extend_from_slice(&12u32.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            push_f64(b, "scale_factor", 10.0);
            push_f64(b, "add_offset", 100_000.0);
        });
        write_var("ptop", &[], 6, 8, &|b| {
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
        });
        write_var("unused", &[1], 6, 8, &|b| {
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
        });
        let payloads: Vec<Vec<u8>> = vec![
            1.0f64.to_be_bytes().to_vec(),
            {
                let mut v = 100i16.to_be_bytes().to_vec();
                v.extend_from_slice(&[0, 0]);
                v
            },
            500.0f64.to_be_bytes().to_vec(),
            0.0f64.to_be_bytes().to_vec(),
        ];
        for (slot, p) in slots.into_iter().zip(payloads) {
            let off = b.len() as u32;
            b[slot..slot + 4].copy_from_slice(&off.to_be_bytes());
            b.extend_from_slice(&p);
        }
        let file = NcFile::from_bytes(&b).unwrap();
        let p =
            compute_vertical_coordinate(&file, "lev", &["lev".into(), "x".into()], None).unwrap();
        approx(p[[0, 0]], 101_000.0);

        // 3. Sliced OceanDoubleSigma must offset `k_c` by `k_start` and allow slices disjoint from `k_c`.
        let mut o = Vec::new();
        o.extend_from_slice(b"CDF\x01");
        o.extend_from_slice(&0u32.to_be_bytes());
        o.extend_from_slice(&10u32.to_be_bytes());
        o.extend_from_slice(&2u32.to_be_bytes());
        push_s(&mut o, "k");
        o.extend_from_slice(&4u32.to_be_bytes());
        push_s(&mut o, "x");
        o.extend_from_slice(&1u32.to_be_bytes());
        o.extend_from_slice(&0u32.to_be_bytes());
        o.extend_from_slice(&0u32.to_be_bytes());
        o.extend_from_slice(&11u32.to_be_bytes());
        o.extend_from_slice(&7u32.to_be_bytes());
        let mut oslots = Vec::new();
        let mut write_ovar = |name: &str,
                              dim_ids: &[u32],
                              nc_type: u32,
                              payload_len: usize,
                              attrs: &dyn Fn(&mut Vec<u8>)| {
            push_s(&mut o, name);
            o.extend_from_slice(&(dim_ids.len() as u32).to_be_bytes());
            for &d in dim_ids {
                o.extend_from_slice(&d.to_be_bytes());
            }
            attrs(&mut o);
            o.extend_from_slice(&nc_type.to_be_bytes());
            let vsize = (payload_len + 3) & !3;
            o.extend_from_slice(&(vsize as u32).to_be_bytes());
            oslots.push(o.len());
            o.extend_from_slice(&0u32.to_be_bytes());
        };
        write_ovar("k", &[0], 6, 32, &|b| {
            b.extend_from_slice(&12u32.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            push_txt(b, "standard_name", "ocean_double_sigma_coordinate");
            push_txt(
                b,
                "formula_terms",
                "sigma: k depth: depth z1: z1 z2: z2 a: a href: href k_c: k_c",
            );
        });
        for name in ["depth", "z1", "z2", "a", "href", "k_c"] {
            let dims_arg: &[u32] = if name == "depth" { &[1] } else { &[] };
            write_ovar(name, dims_arg, 6, 8, &|b| {
                b.extend_from_slice(&0u32.to_be_bytes());
                b.extend_from_slice(&0u32.to_be_bytes());
            });
        }
        let opayloads: Vec<Vec<u8>> = vec![
            [0.25f64, 0.5, 1.25, 1.75]
                .into_iter()
                .flat_map(f64::to_be_bytes)
                .collect(),
            200.0f64.to_be_bytes().to_vec(),
            100.0f64.to_be_bytes().to_vec(),
            50.0f64.to_be_bytes().to_vec(),
            1.0f64.to_be_bytes().to_vec(),
            200.0f64.to_be_bytes().to_vec(),
            2.0f64.to_be_bytes().to_vec(),
        ];
        for (slot, p) in oslots.into_iter().zip(opayloads) {
            let off = o.len() as u32;
            o[slot..slot + 4].copy_from_slice(&off.to_be_bytes());
            o.extend_from_slice(&p);
        }
        let ofile = NcFile::from_bytes(&o).unwrap();
        let full =
            compute_vertical_coordinate(&ofile, "k", &["k".into(), "x".into()], None).unwrap();
        let mut s_hi = HashMap::new();
        s_hi.insert("k".into(), 3..4);
        let sliced_hi =
            compute_vertical_coordinate(&ofile, "k", &["k".into(), "x".into()], Some(&s_hi))
                .unwrap();
        approx(sliced_hi[[0, 0]], full[[3, 0]]);
        let mut s_lo = HashMap::new();
        s_lo.insert("k".into(), 0..2);
        let sliced_lo =
            compute_vertical_coordinate(&ofile, "k", &["k".into(), "x".into()], Some(&s_lo))
                .unwrap();
        approx(sliced_lo[[0, 0]], full[[0, 0]]);
        approx(sliced_lo[[1, 0]], full[[1, 0]]);
    }
}
