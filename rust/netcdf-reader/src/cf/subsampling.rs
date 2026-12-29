//! CF-1.10+ coordinate compression by subsampling (CF §8.3, Appendix J).
//!
//! Discovers `tie_point_mapping` and `coordinate_interpolation` metadata and
//! reconstructs full or slice-scoped coordinate arrays using exact pure-Rust
//! tie-point interpolation (`linear`, `bi_linear`, `bi_linear_latitude_longitude`,
//! `quadratic`, `quadratic_latitude_longitude`, and `bi_quadratic_latitude_longitude`).
//! Slice-scoped reconstruction evaluates the exact same global cell stencil as
//! full-array reconstruction so results are bit-exact identical to slicing the full output.

use std::ops::Range;

use ndarray::{Array1, Array2};

use crate::error::{Error, Result};
use crate::types::{NcGroup, NcVariable};

use super::{
    checked_shape_product, raw_ints_to_non_negative_usize, resolve_var_in_tree,
    split_key_value_pairs, split_whitespace_names, RawIntegerArray,
};

/// Computational precision declared by CF §8.3 `computational_precision`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SubsamplingPrecision {
    Single,
    #[default]
    Double,
}

impl SubsamplingPrecision {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "single" | "32" | "float" | "float32" | "f32" => Ok(Self::Single),
            "double" | "64" | "float64" | "f64" => Ok(Self::Double),
            other => Err(Error::InvalidData(format!(
                "unsupported CF computational_precision '{other}'"
            ))),
        }
    }

    #[inline]
    fn round(self, value: f64) -> f64 {
        match self {
            Self::Single => f64::from(value as f32),
            Self::Double => value,
        }
    }
}

/// Configurable numerical parameters for CF Appendix J spherical interpolation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubsamplingConfig {
    /// Angular threshold (radians) below which spherical `slerp` falls back to
    /// normalized linear interpolation to avoid `0 / 0` division.
    pub slerp_collinear_epsilon: f64,
    /// Optional ellipsoid flattening (e.g. WGS84 `1.0 / 298.257223563`) to convert
    /// geodetic latitude to geocentric latitude before unit-vector interpolation.
    pub ellipsoid_flattening: Option<f64>,
    /// Computational precision (`Single` or `Double`).
    pub precision: SubsamplingPrecision,
}

impl Default for SubsamplingConfig {
    fn default() -> Self {
        Self {
            slerp_collinear_epsilon: 1e-12,
            ellipsoid_flattening: None,
            precision: SubsamplingPrecision::Double,
        }
    }
}

/// Standard CF Appendix J coordinate interpolation methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationMethod {
    Linear,
    BiLinear,
    BiLinearLatitudeLongitude,
    Quadratic,
    QuadraticLatitudeLongitude,
    BiQuadraticLatitudeLongitude,
}

impl InterpolationMethod {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "bi_linear" | "bilinear" => Ok(Self::BiLinear),
            "bi_linear_latitude_longitude" => Ok(Self::BiLinearLatitudeLongitude),
            "quadratic" => Ok(Self::Quadratic),
            "quadratic_latitude_longitude" => Ok(Self::QuadraticLatitudeLongitude),
            "bi_quadratic_latitude_longitude" => Ok(Self::BiQuadraticLatitudeLongitude),
            other => Err(Error::UnsupportedFeature(format!(
                "unsupported CF Appendix J interpolation_name '{other}'"
            ))),
        }
    }
}

/// Parsed CF §8.3 `tie_point_mapping` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiePointMappingEntry {
    pub target_names: Vec<String>,
    pub tie_point_names: Vec<String>,
}

/// Discovered CF-1.10+ subsampling metadata for an interpolation container variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubsamplingMetadata {
    pub container_name: String,
    pub method: InterpolationMethod,
    pub tie_point_mappings: Vec<TiePointMappingEntry>,
    pub tie_point_index_vars: Vec<String>,
    pub interpolation_parameters: Vec<(String, String)>,
    pub description: Option<String>,
    pub precision: SubsamplingPrecision,
}

/// Parse a CF `tie_point_mapping` attribute (supports both `"lat lon: tp_lat tp_lon"`
/// and `"dim1: idx1 dim2: idx2"` syntaxes).
pub fn parse_tie_point_mapping(raw: &str) -> Result<Vec<TiePointMappingEntry>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let mut entries = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        let mut lhs = Vec::new();
        while idx < tokens.len() {
            let tok = tokens[idx];
            if let Some(name) = tok.strip_suffix(':') {
                if !name.is_empty() {
                    lhs.push(name.to_string());
                }
                idx += 1;
                break;
            }
            if tokens.get(idx + 1).is_some_and(|next| *next == ":") {
                lhs.push(tok.to_string());
                idx += 2;
                break;
            }
            lhs.push(tok.to_string());
            idx += 1;
        }
        if lhs.is_empty() {
            return Err(Error::InvalidData(format!(
                "invalid tie_point_mapping '{raw}': missing target name before ':'"
            )));
        }
        let mut rhs = Vec::new();
        while idx < tokens.len() {
            let tok = tokens[idx];
            if tok.ends_with(':') || tokens.get(idx + 1).is_some_and(|next| *next == ":") {
                break;
            }
            rhs.push(tok.to_string());
            idx += 1;
        }
        if rhs.is_empty() {
            return Err(Error::InvalidData(format!(
                "invalid tie_point_mapping '{raw}': missing tie-point variables after ':'"
            )));
        }
        entries.push(TiePointMappingEntry {
            target_names: lhs,
            tie_point_names: rhs,
        });
    }
    Ok(entries)
}

/// Discover and validate CF §8.3 subsampling metadata from a data variable or
/// interpolation container variable, resolving references through ancestor groups.
pub fn discover_subsampling_metadata(
    root: &NcGroup,
    var: &NcVariable,
    var_path: &str,
) -> Result<Option<SubsamplingMetadata>> {
    let mapping_raw = var
        .attribute("tie_point_mapping")
        .and_then(|a| a.value.as_string());
    let interp_raw = var
        .attribute("interpolation_name")
        .and_then(|a| a.value.as_string());
    if mapping_raw.is_none() && interp_raw.is_none() {
        return Ok(None);
    }

    let tie_point_mappings = match mapping_raw {
        Some(raw) => parse_tie_point_mapping(&raw)?,
        None => Vec::new(),
    };
    let method = match interp_raw {
        Some(name) => InterpolationMethod::parse(&name)?,
        None => {
            return Err(Error::InvalidData(format!(
                "subsampling variable '{var_path}' is missing 'interpolation_name'"
            )));
        }
    };
    let tie_point_index_vars = var
        .attribute("tie_point_index")
        .and_then(|a| a.value.as_string())
        .map(|s| split_whitespace_names(&s))
        .unwrap_or_default();
    for idx_name in &tie_point_index_vars {
        if resolve_var_in_tree(root, var_path, idx_name).is_none() {
            return Err(Error::InvalidData(format!(
                "subsampling variable '{var_path}' references missing tie_point_index '{idx_name}'"
            )));
        }
    }
    let interpolation_parameters = match var
        .attribute("interpolation_parameters")
        .and_then(|a| a.value.as_string())
    {
        Some(raw) => split_key_value_pairs(&raw, "interpolation_parameters")?,
        None => Vec::new(),
    };
    for (param, target) in &interpolation_parameters {
        if resolve_var_in_tree(root, var_path, target).is_none() {
            return Err(Error::InvalidData(format!(
                "interpolation_parameters '{param}' on '{var_path}' references missing variable '{target}'"
            )));
        }
    }
    let precision = match var
        .attribute("computational_precision")
        .and_then(|a| a.value.as_string())
    {
        Some(raw) => SubsamplingPrecision::parse(&raw)?,
        None => SubsamplingPrecision::Double,
    };
    let description = var
        .attribute("interpolation_description")
        .and_then(|a| a.value.as_string());

    Ok(Some(SubsamplingMetadata {
        container_name: var.name.clone(),
        method,
        tie_point_mappings,
        tie_point_index_vars,
        interpolation_parameters,
        description,
        precision,
    }))
}

/// Convert exact integer tie-point indices to validated strictly increasing `usize` indices.
pub fn validate_tie_point_indices_raw(
    raw: &RawIntegerArray,
    full_len: usize,
    min_points: usize,
) -> Result<Vec<usize>> {
    let out = raw_ints_to_non_negative_usize(raw, "tie-point index")?;
    validate_tie_point_indices(&out, full_len, min_points)?;
    Ok(out)
}

/// Validate strictly increasing tie-point indices bounded by `full_len`.
pub fn validate_tie_point_indices(
    indices: &[usize],
    full_len: usize,
    min_points: usize,
) -> Result<()> {
    if indices.len() < min_points {
        return Err(Error::InvalidData(format!(
            "need at least {min_points} tie-point indices, got {}",
            indices.len()
        )));
    }
    for (i, &idx) in indices.iter().enumerate() {
        if idx >= full_len {
            return Err(Error::InvalidData(format!(
                "tie-point index {idx} at position {i} exceeds target dimension length {full_len}"
            )));
        }
        if i > 0 && idx <= indices[i - 1] {
            return Err(Error::InvalidData(format!(
                "tie-point indices must be strictly increasing (pos {i}: {idx} <= {})",
                indices[i - 1]
            )));
        }
    }
    Ok(())
}

fn validate_range(range: &Range<usize>, indices: &[usize]) -> Result<()> {
    if range.start > range.end {
        return Err(Error::InvalidData(format!(
            "invalid slice range {}..{}",
            range.start, range.end
        )));
    }
    if range.start < range.end {
        let first = indices[0];
        let last = indices[indices.len() - 1];
        if range.start < first || range.end - 1 > last {
            return Err(Error::InvalidData(format!(
                "slice range {}..{} lies outside tie-point span {}..={}",
                range.start, range.end, first, last
            )));
        }
    }
    Ok(())
}

/// Return the enclosing interval index `k` such that `indices[k] <= coord <= indices[k + 1]`.
#[inline]
fn enclosing_cell(indices: &[usize], coord: usize) -> usize {
    let pos = indices.partition_point(|&tp| tp <= coord);
    if pos == 0 {
        0
    } else if pos >= indices.len() {
        indices.len() - 2
    } else {
        pos - 1
    }
}

/// Return a 3-point stencil start index `k0` containing cell `k` within `0..indices.len()`.
#[inline]
fn quadratic_stencil_start(indices_len: usize, cell: usize) -> usize {
    if cell + 2 < indices_len {
        cell
    } else {
        indices_len - 3
    }
}

#[inline]
fn lagrange_weights(x: f64, x0: f64, x1: f64, x2: f64) -> [f64; 3] {
    let l0 = ((x - x1) * (x - x2)) / ((x0 - x1) * (x0 - x2));
    let l1 = ((x - x0) * (x - x2)) / ((x1 - x0) * (x1 - x2));
    let l2 = ((x - x0) * (x - x1)) / ((x2 - x0) * (x2 - x1));
    [l0, l1, l2]
}

#[inline]
fn geodetic_to_unit_vec(lat_deg: f64, lon_deg: f64, config: SubsamplingConfig) -> [f64; 3] {
    let lat_rad = lat_deg.to_radians();
    let lat = match config.ellipsoid_flattening {
        Some(f) => {
            let scale = (1.0 - f) * (1.0 - f);
            (scale * lat_rad.tan()).atan()
        }
        None => lat_rad,
    };
    let lon = lon_deg.to_radians();
    let cos_lat = lat.cos();
    [cos_lat * lon.cos(), cos_lat * lon.sin(), lat.sin()]
}

#[inline]
fn unit_vec_to_geodetic(v: [f64; 3], config: SubsamplingConfig) -> (f64, f64) {
    let [x, y, z] = normalize_vec(v);
    let lat_gc = z.atan2(x.hypot(y));
    let lat = match config.ellipsoid_flattening {
        Some(f) => {
            let inv_scale = 1.0 / ((1.0 - f) * (1.0 - f));
            (inv_scale * lat_gc.tan()).atan()
        }
        None => lat_gc,
    };
    let lon = y.atan2(x);
    (
        config.precision.round(lat.to_degrees()),
        config.precision.round(lon.to_degrees()),
    )
}

#[inline]
fn normalize_vec(v: [f64; 3]) -> [f64; 3] {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return [f64::NAN, f64::NAN, f64::NAN];
    }
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm > 0.0 && norm.is_finite() {
        [v[0] / norm, v[1] / norm, v[2] / norm]
    } else {
        [f64::NAN, f64::NAN, f64::NAN]
    }
}

fn validate_config(config: SubsamplingConfig) -> Result<()> {
    if !config.slerp_collinear_epsilon.is_finite() || config.slerp_collinear_epsilon < 0.0 {
        return Err(Error::InvalidData(format!(
            "slerp_collinear_epsilon must be finite and non-negative, got {}",
            config.slerp_collinear_epsilon
        )));
    }
    if let Some(f) = config.ellipsoid_flattening {
        if !f.is_finite() || !(0.0..1.0).contains(&f) {
            return Err(Error::InvalidData(format!(
                "ellipsoid_flattening must lie in [0, 1), got {f}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn orthogonal_unit_vec(u: [f64; 3]) -> [f64; 3] {
    let ref_axis = if u[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize_vec([
        u[1] * ref_axis[2] - u[2] * ref_axis[1],
        u[2] * ref_axis[0] - u[0] * ref_axis[2],
        u[0] * ref_axis[1] - u[1] * ref_axis[0],
    ])
}

#[inline]
fn slerp(u0: [f64; 3], u1: [f64; 3], t: f64, eps: f64) -> [f64; 3] {
    if t == 0.0 {
        return normalize_vec(u0);
    }
    if t == 1.0 {
        return normalize_vec(u1);
    }
    let dot = (u0[0] * u1[0] + u0[1] * u1[1] + u0[2] * u1[2]).clamp(-1.0, 1.0);
    let theta = dot.acos();
    if theta <= eps {
        let blend = [
            (1.0 - t) * u0[0] + t * u1[0],
            (1.0 - t) * u0[1] + t * u1[1],
            (1.0 - t) * u0[2] + t * u1[2],
        ];
        return normalize_vec(blend);
    }
    if std::f64::consts::PI - theta <= eps {
        let ortho = orthogonal_unit_vec(u0);
        let angle = t * std::f64::consts::PI;
        let (sin_a, cos_a) = angle.sin_cos();
        return normalize_vec([
            cos_a * u0[0] + sin_a * ortho[0],
            cos_a * u0[1] + sin_a * ortho[1],
            cos_a * u0[2] + sin_a * ortho[2],
        ]);
    }
    let sin_theta = theta.sin();
    if sin_theta == 0.0 {
        return normalize_vec(u0);
    }
    let w0 = ((1.0 - t) * theta).sin() / sin_theta;
    let w1 = (t * theta).sin() / sin_theta;
    normalize_vec([
        w0 * u0[0] + w1 * u1[0],
        w0 * u0[1] + w1 * u1[1],
        w0 * u0[2] + w1 * u1[2],
    ])
}

#[inline]
fn unit_basis_tangent_normal(u0: [f64; 3], u1: [f64; 3], eps: f64) -> ([f64; 3], [f64; 3]) {
    let cross = [
        u0[1] * u1[2] - u0[2] * u1[1],
        u0[2] * u1[0] - u0[0] * u1[2],
        u0[0] * u1[1] - u0[1] * u1[0],
    ];
    let cross_norm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if cross_norm <= eps {
        let tangent = orthogonal_unit_vec(u0);
        let normal = normalize_vec([
            u0[1] * tangent[2] - u0[2] * tangent[1],
            u0[2] * tangent[0] - u0[0] * tangent[2],
            u0[0] * tangent[1] - u0[1] * tangent[0],
        ]);
        return (tangent, normal);
    }
    let tangent = normalize_vec([u1[0] - u0[0], u1[1] - u0[1], u1[2] - u0[2]]);
    let normal = [
        cross[0] / cross_norm,
        cross[1] / cross_norm,
        cross[2] / cross_norm,
    ];
    (tangent, normal)
}

/// Reconstruct a 1-D `linear` subsampled coordinate over `slice` (bit-exact with full array).
pub fn reconstruct_linear_1d_slice(
    indices: &[usize],
    tie_values: &[f64],
    full_len: usize,
    slice: Range<usize>,
    precision: SubsamplingPrecision,
) -> Result<Array1<f64>> {
    validate_tie_point_indices(indices, full_len, 2)?;
    if tie_values.len() != indices.len() {
        return Err(Error::InvalidData(format!(
            "tie_values length {} does not match indices length {}",
            tie_values.len(),
            indices.len()
        )));
    }
    validate_range(&slice, indices)?;
    let mut out = Vec::with_capacity(slice.end - slice.start);
    for i in slice {
        let k = enclosing_cell(indices, i);
        if i == indices[k] {
            out.push(precision.round(tie_values[k]));
            continue;
        }
        if i == indices[k + 1] {
            out.push(precision.round(tie_values[k + 1]));
            continue;
        }
        let i0 = indices[k] as f64;
        let i1 = indices[k + 1] as f64;
        let s = precision.round((i as f64 - i0) / (i1 - i0));
        let v0 = precision.round(tie_values[k]);
        let v1 = precision.round(tie_values[k + 1]);
        out.push(precision.round(v0 + s * (v1 - v0)));
    }
    Ok(Array1::from_vec(out))
}

/// Reconstruct a 1-D `quadratic` subsampled coordinate over `slice`.
///
/// When `ca` (length `indices.len() - 1`) is supplied, evaluates CF Appendix J
/// `(1 - s) * v0 + s * v1 + 4 * s * (1 - s) * ca[k]`. Otherwise uses exact 3-point
/// quadratic Lagrange interpolation over the local tie-point stencil.
pub fn reconstruct_quadratic_1d_slice(
    indices: &[usize],
    tie_values: &[f64],
    ca: Option<&[f64]>,
    full_len: usize,
    slice: Range<usize>,
    precision: SubsamplingPrecision,
) -> Result<Array1<f64>> {
    let min_pts = if ca.is_some() { 2 } else { 3 };
    validate_tie_point_indices(indices, full_len, min_pts)?;
    if tie_values.len() != indices.len() {
        return Err(Error::InvalidData(format!(
            "tie_values length {} does not match indices length {}",
            tie_values.len(),
            indices.len()
        )));
    }
    if let Some(coeffs) = ca {
        if coeffs.len() != indices.len() - 1 {
            return Err(Error::InvalidData(format!(
                "quadratic coefficient 'ca' length {} must equal {}",
                coeffs.len(),
                indices.len() - 1
            )));
        }
    }
    validate_range(&slice, indices)?;
    let mut out = Vec::with_capacity(slice.end - slice.start);
    for i in slice {
        let k = enclosing_cell(indices, i);
        let val = if let Some(coeffs) = ca {
            if i == indices[k] {
                precision.round(tie_values[k])
            } else if i == indices[k + 1] {
                precision.round(tie_values[k + 1])
            } else {
                let i0 = indices[k] as f64;
                let i1 = indices[k + 1] as f64;
                let s = precision.round((i as f64 - i0) / (i1 - i0));
                if s == 0.0 {
                    precision.round(tie_values[k])
                } else if s == 1.0 {
                    precision.round(tie_values[k + 1])
                } else {
                    let v0 = precision.round(tie_values[k]);
                    let v1 = precision.round(tie_values[k + 1]);
                    let ck = precision.round(coeffs[k]);
                    precision.round(v0 + s * (v1 - v0) + 4.0 * s * (1.0 - s) * ck)
                }
            }
        } else {
            let k0 = quadratic_stencil_start(indices.len(), k);
            if i == indices[k0] {
                precision.round(tie_values[k0])
            } else if i == indices[k0 + 1] {
                precision.round(tie_values[k0 + 1])
            } else if i == indices[k0 + 2] {
                precision.round(tie_values[k0 + 2])
            } else {
                let w = lagrange_weights(
                    i as f64,
                    indices[k0] as f64,
                    indices[k0 + 1] as f64,
                    indices[k0 + 2] as f64,
                );
                let mut v = 0.0;
                for (m, &wm) in w.iter().enumerate() {
                    if wm != 0.0 {
                        v += wm * precision.round(tie_values[k0 + m]);
                    }
                }
                precision.round(v)
            }
        };
        out.push(val);
    }
    Ok(Array1::from_vec(out))
}

fn validate_2d_inputs(
    row_indices: &[usize],
    col_indices: &[usize],
    shape: (usize, usize),
    full_shape: (usize, usize),
    row_slice: &Range<usize>,
    col_slice: &Range<usize>,
    min_pts: usize,
) -> Result<()> {
    validate_tie_point_indices(row_indices, full_shape.0, min_pts)?;
    validate_tie_point_indices(col_indices, full_shape.1, min_pts)?;
    if shape != (row_indices.len(), col_indices.len()) {
        return Err(Error::InvalidData(format!(
            "tie-point array shape {:?} does not match index lengths ({}, {})",
            shape,
            row_indices.len(),
            col_indices.len()
        )));
    }
    validate_range(row_slice, row_indices)?;
    validate_range(col_slice, col_indices)?;
    Ok(())
}

/// Reconstruct a 2-D `bi_linear` Cartesian coordinate over `(row_slice, col_slice)`.
pub fn reconstruct_bilinear_2d_slice(
    row_indices: &[usize],
    col_indices: &[usize],
    tie_values: &Array2<f64>,
    full_shape: (usize, usize),
    row_slice: Range<usize>,
    col_slice: Range<usize>,
    precision: SubsamplingPrecision,
) -> Result<Array2<f64>> {
    validate_2d_inputs(
        row_indices,
        col_indices,
        tie_values.dim(),
        full_shape,
        &row_slice,
        &col_slice,
        2,
    )?;
    let nrows = row_slice.end - row_slice.start;
    let ncols = col_slice.end - col_slice.start;
    let total = checked_shape_product(&[nrows, ncols], "bi_linear output size")?;
    let mut out = Vec::with_capacity(total);
    for r in row_slice {
        let kr = enclosing_cell(row_indices, r);
        let sr = precision.round(
            (r as f64 - row_indices[kr] as f64)
                / (row_indices[kr + 1] as f64 - row_indices[kr] as f64),
        );
        for c in col_slice.clone() {
            let kc = enclosing_cell(col_indices, c);
            let sc = precision.round(
                (c as f64 - col_indices[kc] as f64)
                    / (col_indices[kc + 1] as f64 - col_indices[kc] as f64),
            );
            let lerp_row = |rk: usize| {
                if sc == 0.0 {
                    precision.round(tie_values[[rk, kc]])
                } else if sc == 1.0 {
                    precision.round(tie_values[[rk, kc + 1]])
                } else {
                    let v0 = precision.round(tie_values[[rk, kc]]);
                    let v1 = precision.round(tie_values[[rk, kc + 1]]);
                    v0 + sc * (v1 - v0)
                }
            };
            let val = if sr == 0.0 {
                lerp_row(kr)
            } else if sr == 1.0 {
                lerp_row(kr + 1)
            } else {
                let top = lerp_row(kr);
                let bot = lerp_row(kr + 1);
                top + sr * (bot - top)
            };
            out.push(precision.round(val));
        }
    }
    Array2::from_shape_vec((nrows, ncols), out)
        .map_err(|e| Error::InvalidData(format!("invalid bi_linear output shape: {e}")))
}

/// Reconstruct 2-D `bi_linear_latitude_longitude` using antimeridian/pole-safe spherical `slerp`.
#[expect(
    clippy::too_many_arguments,
    reason = "public CF bilinear lat/lon reconstruction API"
)]
pub fn reconstruct_bilinear_latlon_slice(
    row_indices: &[usize],
    col_indices: &[usize],
    tie_lat: &Array2<f64>,
    tie_lon: &Array2<f64>,
    full_shape: (usize, usize),
    row_slice: Range<usize>,
    col_slice: Range<usize>,
    config: SubsamplingConfig,
) -> Result<(Array2<f64>, Array2<f64>)> {
    validate_config(config)?;
    if tie_lat.dim() != tie_lon.dim() {
        return Err(Error::InvalidData(
            "tie_lat and tie_lon shapes must match".into(),
        ));
    }
    validate_2d_inputs(
        row_indices,
        col_indices,
        tie_lat.dim(),
        full_shape,
        &row_slice,
        &col_slice,
        2,
    )?;
    let nrows = row_slice.end - row_slice.start;
    let ncols = col_slice.end - col_slice.start;
    let total = checked_shape_product(&[nrows, ncols], "bi_linear_latitude_longitude output size")?;
    let mut out_lat = Vec::with_capacity(total);
    let mut out_lon = Vec::with_capacity(total);
    for r in row_slice {
        let kr = enclosing_cell(row_indices, r);
        let sr = (r as f64 - row_indices[kr] as f64)
            / (row_indices[kr + 1] as f64 - row_indices[kr] as f64);
        for c in col_slice.clone() {
            let kc = enclosing_cell(col_indices, c);
            let sc = (c as f64 - col_indices[kc] as f64)
                / (col_indices[kc + 1] as f64 - col_indices[kc] as f64);
            let slerp_row = |rk: usize| {
                if sc == 0.0 {
                    geodetic_to_unit_vec(tie_lat[[rk, kc]], tie_lon[[rk, kc]], config)
                } else if sc == 1.0 {
                    geodetic_to_unit_vec(tie_lat[[rk, kc + 1]], tie_lon[[rk, kc + 1]], config)
                } else {
                    let u0 = geodetic_to_unit_vec(tie_lat[[rk, kc]], tie_lon[[rk, kc]], config);
                    let u1 =
                        geodetic_to_unit_vec(tie_lat[[rk, kc + 1]], tie_lon[[rk, kc + 1]], config);
                    slerp(u0, u1, sc, config.slerp_collinear_epsilon)
                }
            };
            let p = if sr == 0.0 {
                slerp_row(kr)
            } else if sr == 1.0 {
                slerp_row(kr + 1)
            } else {
                let top = slerp_row(kr);
                let bot = slerp_row(kr + 1);
                slerp(top, bot, sr, config.slerp_collinear_epsilon)
            };
            let (lat, lon) = unit_vec_to_geodetic(p, config);
            out_lat.push(lat);
            out_lon.push(lon);
        }
    }
    Ok((
        Array2::from_shape_vec((nrows, ncols), out_lat)
            .map_err(|e| Error::InvalidData(format!("invalid lat output shape: {e}")))?,
        Array2::from_shape_vec((nrows, ncols), out_lon)
            .map_err(|e| Error::InvalidData(format!("invalid lon output shape: {e}")))?,
    ))
}

/// Reconstruct 1-D `quadratic_latitude_longitude` using unit-vector spherical quadratic interpolation.
///
/// Supports optional `(ca, ce)` midpoint expansion terms (tangent/normal deviations in
/// unit-sphere coordinates) or 3-point unit-vector quadratic Lagrange interpolation.
#[expect(
    clippy::too_many_arguments,
    reason = "public CF quadratic lat/lon reconstruction API"
)]
pub fn reconstruct_quadratic_latlon_slice(
    indices: &[usize],
    tie_lat: &[f64],
    tie_lon: &[f64],
    ca: Option<&[f64]>,
    ce: Option<&[f64]>,
    full_len: usize,
    slice: Range<usize>,
    config: SubsamplingConfig,
) -> Result<(Array1<f64>, Array1<f64>)> {
    validate_config(config)?;
    let has_coeffs = ca.is_some() || ce.is_some();
    let min_pts = if has_coeffs { 2 } else { 3 };
    validate_tie_point_indices(indices, full_len, min_pts)?;
    if tie_lat.len() != indices.len() || tie_lon.len() != indices.len() {
        return Err(Error::InvalidData(
            "tie_lat/tie_lon lengths must match indices length".into(),
        ));
    }
    for (name, opt) in [("ca", ca), ("ce", ce)] {
        if let Some(arr) = opt {
            if arr.len() != indices.len() - 1 {
                return Err(Error::InvalidData(format!(
                    "quadratic_latitude_longitude '{name}' length {} must equal {}",
                    arr.len(),
                    indices.len() - 1
                )));
            }
        }
    }
    validate_range(&slice, indices)?;
    let n = slice.end - slice.start;
    let mut out_lat = Vec::with_capacity(n);
    let mut out_lon = Vec::with_capacity(n);
    for i in slice {
        let k = enclosing_cell(indices, i);
        let p = if has_coeffs {
            if i == indices[k] {
                geodetic_to_unit_vec(tie_lat[k], tie_lon[k], config)
            } else if i == indices[k + 1] {
                geodetic_to_unit_vec(tie_lat[k + 1], tie_lon[k + 1], config)
            } else {
                let s =
                    (i as f64 - indices[k] as f64) / (indices[k + 1] as f64 - indices[k] as f64);
                let u0 = geodetic_to_unit_vec(tie_lat[k], tie_lon[k], config);
                let u1 = geodetic_to_unit_vec(tie_lat[k + 1], tie_lon[k + 1], config);
                let base = slerp(u0, u1, s, config.slerp_collinear_epsilon);
                let q = 4.0 * s * (1.0 - s);
                let cav = ca.map_or(0.0, |v| v[k]);
                let cev = ce.map_or(0.0, |v| v[k]);
                if q == 0.0 || (cav == 0.0 && cev == 0.0) {
                    base
                } else {
                    let (tangent, normal) =
                        unit_basis_tangent_normal(u0, u1, config.slerp_collinear_epsilon);
                    normalize_vec([
                        base[0] + q * (cav * tangent[0] + cev * normal[0]),
                        base[1] + q * (cav * tangent[1] + cev * normal[1]),
                        base[2] + q * (cav * tangent[2] + cev * normal[2]),
                    ])
                }
            }
        } else {
            let k0 = quadratic_stencil_start(indices.len(), k);
            if i == indices[k0] {
                geodetic_to_unit_vec(tie_lat[k0], tie_lon[k0], config)
            } else if i == indices[k0 + 1] {
                geodetic_to_unit_vec(tie_lat[k0 + 1], tie_lon[k0 + 1], config)
            } else if i == indices[k0 + 2] {
                geodetic_to_unit_vec(tie_lat[k0 + 2], tie_lon[k0 + 2], config)
            } else {
                let w = lagrange_weights(
                    i as f64,
                    indices[k0] as f64,
                    indices[k0 + 1] as f64,
                    indices[k0 + 2] as f64,
                );
                let mut acc = [0.0f64; 3];
                for (m, &wm) in w.iter().enumerate() {
                    if wm != 0.0 {
                        let u = geodetic_to_unit_vec(tie_lat[k0 + m], tie_lon[k0 + m], config);
                        acc[0] += wm * u[0];
                        acc[1] += wm * u[1];
                        acc[2] += wm * u[2];
                    }
                }
                normalize_vec(acc)
            }
        };
        let (lat, lon) = unit_vec_to_geodetic(p, config);
        out_lat.push(lat);
        out_lon.push(lon);
    }
    Ok((Array1::from_vec(out_lat), Array1::from_vec(out_lon)))
}

/// Optional CF Appendix J expansion arrays for `bi_quadratic_latitude_longitude`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BiQuadraticExpansion<'a> {
    pub ca1: Option<&'a Array2<f64>>,
    pub ce1: Option<&'a Array2<f64>>,
    pub ca2: Option<&'a Array2<f64>>,
    pub ce2: Option<&'a Array2<f64>>,
    pub ca3: Option<&'a Array2<f64>>,
    pub ce3: Option<&'a Array2<f64>>,
}

/// Reconstruct 2-D `bi_quadratic_latitude_longitude` over `(row_slice, col_slice)`.
///
/// Uses unit-vector 2-D tensor-product quadratic Lagrange over the local 3x3 tie-point
/// stencil when expansion arrays are absent, or applies the supplied CF Appendix J
/// `(ca1/ce1, ca2/ce2, ca3/ce3)` midpoint deviations over the bilinear spherical base.
#[expect(
    clippy::too_many_arguments,
    reason = "public CF biquadratic lat/lon reconstruction API"
)]
pub fn reconstruct_biquadratic_latlon_slice(
    row_indices: &[usize],
    col_indices: &[usize],
    tie_lat: &Array2<f64>,
    tie_lon: &Array2<f64>,
    expansion: BiQuadraticExpansion<'_>,
    full_shape: (usize, usize),
    row_slice: Range<usize>,
    col_slice: Range<usize>,
    config: SubsamplingConfig,
) -> Result<(Array2<f64>, Array2<f64>)> {
    validate_config(config)?;
    if tie_lat.dim() != tie_lon.dim() {
        return Err(Error::InvalidData(
            "tie_lat and tie_lon shapes must match".into(),
        ));
    }
    let has_expansion = expansion.ca1.is_some()
        || expansion.ce1.is_some()
        || expansion.ca2.is_some()
        || expansion.ce2.is_some()
        || expansion.ca3.is_some()
        || expansion.ce3.is_some();
    let min_pts = if has_expansion { 2 } else { 3 };
    validate_2d_inputs(
        row_indices,
        col_indices,
        tie_lat.dim(),
        full_shape,
        &row_slice,
        &col_slice,
        min_pts,
    )?;
    let (tp_r, tp_c) = tie_lat.dim();
    for (label, arr, expected) in [
        ("ca1", expansion.ca1, (tp_r - 1, tp_c)),
        ("ce1", expansion.ce1, (tp_r - 1, tp_c)),
        ("ca2", expansion.ca2, (tp_r, tp_c - 1)),
        ("ce2", expansion.ce2, (tp_r, tp_c - 1)),
        ("ca3", expansion.ca3, (tp_r - 1, tp_c - 1)),
        ("ce3", expansion.ce3, (tp_r - 1, tp_c - 1)),
    ] {
        if let Some(a) = arr {
            if a.dim() != expected {
                return Err(Error::InvalidData(format!(
                    "bi_quadratic coefficient '{label}' shape {:?} does not match expected {expected:?}",
                    a.dim()
                )));
            }
        }
    }

    let nrows = row_slice.end - row_slice.start;
    let ncols = col_slice.end - col_slice.start;
    let total = checked_shape_product(
        &[nrows, ncols],
        "bi_quadratic_latitude_longitude output size",
    )?;
    let mut out_lat = Vec::with_capacity(total);
    let mut out_lon = Vec::with_capacity(total);

    for r in row_slice {
        let kr = enclosing_cell(row_indices, r);
        for c in col_slice.clone() {
            let kc = enclosing_cell(col_indices, c);
            let p = if has_expansion {
                let sr = (r as f64 - row_indices[kr] as f64)
                    / (row_indices[kr + 1] as f64 - row_indices[kr] as f64);
                let sc = (c as f64 - col_indices[kc] as f64)
                    / (col_indices[kc + 1] as f64 - col_indices[kc] as f64);
                let qr = 4.0 * sr * (1.0 - sr);
                let qc = 4.0 * sc * (1.0 - sc);
                let edge_at = |col_idx: usize| {
                    let u0 = if sr == 1.0 {
                        [0.0; 3]
                    } else {
                        geodetic_to_unit_vec(tie_lat[[kr, col_idx]], tie_lon[[kr, col_idx]], config)
                    };
                    let u1 = if sr == 0.0 {
                        [0.0; 3]
                    } else {
                        geodetic_to_unit_vec(
                            tie_lat[[kr + 1, col_idx]],
                            tie_lon[[kr + 1, col_idx]],
                            config,
                        )
                    };
                    apply_quad_edge(
                        u0,
                        u1,
                        sr,
                        qr,
                        expansion.ca1,
                        expansion.ce1,
                        (kr, col_idx),
                        config,
                    )
                };
                if sc == 0.0 {
                    edge_at(kc)
                } else if sc == 1.0 {
                    edge_at(kc + 1)
                } else {
                    let left = edge_at(kc);
                    let right = edge_at(kc + 1);
                    let base = slerp(left, right, sc, config.slerp_collinear_epsilon);
                    let ca2_blend = blend_pair(expansion.ca2, (kr, kc), (kr + 1, kc), sr);
                    let ce2_blend = blend_pair(expansion.ce2, (kr, kc), (kr + 1, kc), sr);
                    let cross = qr * qc;
                    let ca3_v = if cross == 0.0 {
                        0.0
                    } else {
                        expansion.ca3.map_or(0.0, |a| a[[kr, kc]])
                    };
                    let ce3_v = if cross == 0.0 {
                        0.0
                    } else {
                        expansion.ce3.map_or(0.0, |a| a[[kr, kc]])
                    };
                    let dt = qc * ca2_blend + cross * ca3_v;
                    let dn = qc * ce2_blend + cross * ce3_v;
                    if dt == 0.0 && dn == 0.0 {
                        base
                    } else {
                        let (t_h, n_h) =
                            unit_basis_tangent_normal(left, right, config.slerp_collinear_epsilon);
                        normalize_vec([
                            base[0] + dt * t_h[0] + dn * n_h[0],
                            base[1] + dt * t_h[1] + dn * n_h[1],
                            base[2] + dt * t_h[2] + dn * n_h[2],
                        ])
                    }
                }
            } else {
                let r0 = quadratic_stencil_start(row_indices.len(), kr);
                let c0 = quadratic_stencil_start(col_indices.len(), kc);
                let wr = lagrange_weights(
                    r as f64,
                    row_indices[r0] as f64,
                    row_indices[r0 + 1] as f64,
                    row_indices[r0 + 2] as f64,
                );
                let wc = lagrange_weights(
                    c as f64,
                    col_indices[c0] as f64,
                    col_indices[c0 + 1] as f64,
                    col_indices[c0 + 2] as f64,
                );
                let mut acc = [0.0f64; 3];
                for dr in 0..3 {
                    if wr[dr] == 0.0 {
                        continue;
                    }
                    for dc in 0..3 {
                        if wc[dc] == 0.0 {
                            continue;
                        }
                        let w = wr[dr] * wc[dc];
                        let u = geodetic_to_unit_vec(
                            tie_lat[[r0 + dr, c0 + dc]],
                            tie_lon[[r0 + dr, c0 + dc]],
                            config,
                        );
                        acc[0] += w * u[0];
                        acc[1] += w * u[1];
                        acc[2] += w * u[2];
                    }
                }
                normalize_vec(acc)
            };
            let (lat, lon) = unit_vec_to_geodetic(p, config);
            out_lat.push(lat);
            out_lon.push(lon);
        }
    }

    Ok((
        Array2::from_shape_vec((nrows, ncols), out_lat)
            .map_err(|e| Error::InvalidData(format!("invalid lat output shape: {e}")))?,
        Array2::from_shape_vec((nrows, ncols), out_lon)
            .map_err(|e| Error::InvalidData(format!("invalid lon output shape: {e}")))?,
    ))
}

#[inline]
fn blend_pair(arr: Option<&Array2<f64>>, p0: (usize, usize), p1: (usize, usize), t: f64) -> f64 {
    arr.map_or(0.0, |a| {
        if t == 0.0 {
            a[[p0.0, p0.1]]
        } else if t == 1.0 {
            a[[p1.0, p1.1]]
        } else {
            (1.0 - t) * a[[p0.0, p0.1]] + t * a[[p1.0, p1.1]]
        }
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal quadratic edge interpolation helper"
)]
#[inline]
fn apply_quad_edge(
    u0: [f64; 3],
    u1: [f64; 3],
    s: f64,
    q: f64,
    ca: Option<&Array2<f64>>,
    ce: Option<&Array2<f64>>,
    pos: (usize, usize),
    config: SubsamplingConfig,
) -> [f64; 3] {
    if s == 0.0 {
        return normalize_vec(u0);
    }
    if s == 1.0 {
        return normalize_vec(u1);
    }
    let base = slerp(u0, u1, s, config.slerp_collinear_epsilon);
    if q == 0.0 {
        return base;
    }
    let cav = ca.map_or(0.0, |a| a[[pos.0, pos.1]]);
    let cev = ce.map_or(0.0, |a| a[[pos.0, pos.1]]);
    if cav == 0.0 && cev == 0.0 {
        return base;
    }
    let (tangent, normal) = unit_basis_tangent_normal(u0, u1, config.slerp_collinear_epsilon);
    normalize_vec([
        base[0] + q * (cav * tangent[0] + cev * normal[0]),
        base[1] + q * (cav * tangent[1] + cev * normal[1]),
        base[2] + q * (cav * tangent[2] + cev * normal[2]),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "left={a}, right={b}, diff={}",
            (a - b).abs()
        );
    }

    #[test]
    fn parses_tie_point_mapping_and_rejects_unknown_method() {
        let parsed = parse_tie_point_mapping("lat lon: tp_lat tp_lon").unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].target_names, vec!["lat", "lon"]);
        assert_eq!(parsed[0].tie_point_names, vec!["tp_lat", "tp_lon"]);
        assert!(matches!(
            InterpolationMethod::parse("cubic_magic"),
            Err(Error::UnsupportedFeature(_))
        ));
    }

    #[test]
    fn reconstructs_linear_and_quadratic_with_bit_exact_slicing() {
        let idx = [0usize, 2, 5];
        let vals = [0.0, 4.0, 25.0]; // y = x^2 at 0, 2, 5
        let full_lin = reconstruct_linear_1d_slice(
            &idx,
            &[0.0, 2.0, 5.0],
            6,
            0..6,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        let sub_lin = reconstruct_linear_1d_slice(
            &idx,
            &[0.0, 2.0, 5.0],
            6,
            1..5,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        assert_eq!(
            sub_lin.as_slice().unwrap(),
            &full_lin.as_slice().unwrap()[1..5]
        );
        approx(full_lin[3], 3.0, 1e-12);

        let full_quad = reconstruct_quadratic_1d_slice(
            &idx,
            &vals,
            None,
            6,
            0..6,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        let sub_quad = reconstruct_quadratic_1d_slice(
            &idx,
            &vals,
            None,
            6,
            2..5,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        assert_eq!(
            sub_quad.as_slice().unwrap(),
            &full_quad.as_slice().unwrap()[2..5]
        );
        for i in 0..6 {
            approx(full_quad[i], (i * i) as f64, 1e-12);
        }

        // Single-precision mode matches f32 tolerance.
        let single = reconstruct_linear_1d_slice(
            &idx,
            &[0.0, 2.0, 5.0],
            6,
            0..6,
            SubsamplingPrecision::Single,
        )
        .unwrap();
        approx(single[3], 3.0, 1e-6);
    }

    #[test]
    fn reconstructs_bilinear_and_antimeridian_latlon_without_seam_jump() {
        let ri = [0usize, 4];
        let ci = [0usize, 4];
        let tie_lat = Array2::from_shape_vec((2, 2), vec![10.0, 10.0, 20.0, 20.0]).unwrap();
        let tie_lon = Array2::from_shape_vec((2, 2), vec![178.0, -178.0, 178.0, -178.0]).unwrap();
        let (lat, lon) = reconstruct_bilinear_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            (5, 5),
            0..5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        let (sub_lat, sub_lon) = reconstruct_bilinear_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            (5, 5),
            1..4,
            1..4,
            SubsamplingConfig::default(),
        )
        .unwrap();
        // Crossing antimeridian midpoint must sit on +/-180 deg, NOT 0 deg!
        assert!(lon[[0, 2]].abs() > 179.9999, "got {}", lon[[0, 2]]);
        for r in 0..3 {
            for c in 0..3 {
                assert_eq!(sub_lat[[r, c]].to_bits(), lat[[r + 1, c + 1]].to_bits());
                assert_eq!(sub_lon[[r, c]].to_bits(), lon[[r + 1, c + 1]].to_bits());
            }
        }
    }

    #[test]
    fn reconstructs_biquadratic_latlon_and_validates_bounds() {
        let ri = [0usize, 2, 4];
        let ci = [0usize, 2, 4];
        let tie_lat =
            Array2::from_shape_vec((3, 3), vec![0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 10.0, 10.0, 10.0])
                .unwrap();
        let tie_lon = Array2::from_shape_vec(
            (3, 3),
            vec![
                175.0, 180.0, -175.0, 175.0, 180.0, -175.0, 175.0, 180.0, -175.0,
            ],
        )
        .unwrap();
        let (lat, lon) = reconstruct_biquadratic_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            BiQuadraticExpansion::default(),
            (5, 5),
            0..5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(lat[[0, 2]], 0.0, 1e-12);
        assert!(lon[[1, 2]].abs() > 179.9999);
        assert!(validate_tie_point_indices(&[0, 3, 2], 5, 2).is_err());
        assert!(validate_tie_point_indices(&[0, 5], 5, 2).is_err());
    }

    #[test]
    fn handles_polar_crossing_quadratic_latlon_and_subarea_discontinuity() {
        // Across the North Pole from (88, 0) to (88, 180) midpoint sits at lat=90.
        let ri = [0usize, 2];
        let ci = [0usize, 2];
        let tie_lat = Array2::from_shape_vec((2, 2), vec![88.0, 88.0, 88.0, 88.0]).unwrap();
        let tie_lon = Array2::from_shape_vec((2, 2), vec![0.0, 180.0, 0.0, 180.0]).unwrap();
        let (lat, _) = reconstruct_bilinear_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            (3, 3),
            0..3,
            0..3,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(lat[[0, 1]], 90.0, 1e-12);

        // 1-D quadratic_latitude_longitude with explicit ca coefficient and 3-point mode.
        let (qlat, qlon) = reconstruct_quadratic_latlon_slice(
            &[0, 2, 4],
            &[0.0, 0.0, 0.0],
            &[176.0, 180.0, -176.0],
            None,
            None,
            5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(qlat[2], 0.0, 1e-12);
        assert!(qlon[2].abs() > 179.9999);

        let (qlat_c, _) = reconstruct_quadratic_latlon_slice(
            &[0, 4],
            &[0.0, 0.0],
            &[0.0, 10.0],
            Some(&[0.0]),
            Some(&[0.05]),
            5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        assert!(qlat_c[2].abs() > 1.0);

        // Non-uniform / adjacent subarea boundary indices `[0, 2, 3, 5]`.
        let subarea = reconstruct_linear_1d_slice(
            &[0, 2, 3, 5],
            &[10.0, 20.0, 100.0, 120.0],
            6,
            0..6,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        approx(subarea[2], 20.0, 1e-12);
        approx(subarea[3], 100.0, 1e-12);
        approx(subarea[4], 110.0, 1e-12);
    }

    #[test]
    fn supports_biquadratic_expansion_arrays_and_rejects_bad_shapes() {
        let ri = [0usize, 4];
        let ci = [0usize, 4];
        let tie_lat = Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 10.0, 10.0]).unwrap();
        let tie_lon = Array2::from_shape_vec((2, 2), vec![0.0, 10.0, 0.0, 10.0]).unwrap();
        let ca3 = Array2::from_shape_vec((1, 1), vec![0.02]).unwrap();
        let (lat, lon) = reconstruct_biquadratic_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            BiQuadraticExpansion {
                ca3: Some(&ca3),
                ..BiQuadraticExpansion::default()
            },
            (5, 5),
            0..5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        let (slat, slon) = reconstruct_biquadratic_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            BiQuadraticExpansion {
                ca3: Some(&ca3),
                ..BiQuadraticExpansion::default()
            },
            (5, 5),
            2..4,
            1..4,
            SubsamplingConfig::default(),
        )
        .unwrap();
        assert_eq!(slat[[0, 1]].to_bits(), lat[[2, 2]].to_bits());
        assert_eq!(slon[[0, 1]].to_bits(), lon[[2, 2]].to_bits());

        let bad_ca3 = Array2::from_shape_vec((2, 2), vec![0.0; 4]).unwrap();
        assert!(reconstruct_biquadratic_latlon_slice(
            &ri,
            &ci,
            &tie_lat,
            &tie_lon,
            BiQuadraticExpansion {
                ca3: Some(&bad_ca3),
                ..BiQuadraticExpansion::default()
            },
            (5, 5),
            0..5,
            0..5,
            SubsamplingConfig::default(),
        )
        .is_err());
    }

    #[test]
    fn handles_antipodal_slerp_flattening_validation_and_exact_nan_neighbor() {
        let (lat, lon) = reconstruct_bilinear_latlon_slice(
            &[0, 2],
            &[0, 2],
            &Array2::from_shape_vec((2, 2), vec![0.0, 0.0, 0.0, 0.0]).unwrap(),
            &Array2::from_shape_vec((2, 2), vec![0.0, 180.0, 0.0, 180.0]).unwrap(),
            (3, 3),
            0..3,
            0..3,
            SubsamplingConfig::default(),
        )
        .unwrap();
        assert!(lat[[0, 1]].abs() > 89.0 || lon[[0, 1]].abs() > 1.0);

        let bad_cfg = SubsamplingConfig {
            ellipsoid_flattening: Some(1.0),
            ..SubsamplingConfig::default()
        };
        assert!(reconstruct_bilinear_latlon_slice(
            &[0, 1],
            &[0, 1],
            &Array2::from_shape_vec((2, 2), vec![0.0; 4]).unwrap(),
            &Array2::from_shape_vec((2, 2), vec![0.0; 4]).unwrap(),
            (2, 2),
            0..2,
            0..2,
            bad_cfg,
        )
        .is_err());

        let exact = reconstruct_linear_1d_slice(
            &[0, 2],
            &[12.5, f64::NAN],
            3,
            0..3,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        approx(exact[0], 12.5, 1e-12);
        assert!(exact[1].is_nan());
        assert!(exact[2].is_nan());
    }

    #[test]
    fn eps_zero_and_zero_weight_nan_isolation() {
        // normalize_vec must propagate NaN/zero instead of snapping to [1, 0, 0].
        assert!(normalize_vec([0.0, 0.0, 0.0]).iter().all(|v| v.is_nan()));
        assert!(normalize_vec([f64::NAN, 0.0, 1.0])
            .iter()
            .all(|v| v.is_nan()));

        // slerp_collinear_epsilon == 0.0 with identical tie points must not yield Null Island (0, 0).
        let zero_eps = SubsamplingConfig {
            slerp_collinear_epsilon: 0.0,
            ..SubsamplingConfig::default()
        };
        let (blat, blon) = reconstruct_bilinear_latlon_slice(
            &[0, 2],
            &[0, 2],
            &Array2::from_shape_vec((2, 2), vec![45.0; 4]).unwrap(),
            &Array2::from_shape_vec((2, 2), vec![90.0; 4]).unwrap(),
            (3, 3),
            0..3,
            0..3,
            zero_eps,
        )
        .unwrap();
        approx(blat[[1, 1]], 45.0, 1e-12);
        approx(blon[[1, 1]], 90.0, 1e-12);

        let (qlat0, qlon0) = reconstruct_quadratic_latlon_slice(
            &[0, 2],
            &[45.0, 45.0],
            &[90.0, 90.0],
            Some(&[0.01]),
            Some(&[0.0]),
            3,
            0..3,
            zero_eps,
        )
        .unwrap();
        assert!(qlat0[1].is_finite() && qlon0[1].is_finite());
        approx(qlat0[0], 45.0, 1e-12);
        approx(qlon0[0], 90.0, 1e-12);

        // Quadratic 1-D zero-weight NaN isolation (ca and Lagrange modes).
        let q_ca = reconstruct_quadratic_1d_slice(
            &[0, 2],
            &[10.0, 20.0],
            Some(&[f64::NAN]),
            3,
            0..3,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        approx(q_ca[0], 10.0, 1e-12);
        assert!(q_ca[1].is_nan());
        approx(q_ca[2], 20.0, 1e-12);

        let q_lag = reconstruct_quadratic_1d_slice(
            &[0, 2, 4],
            &[10.0, 20.0, f64::NAN],
            None,
            5,
            0..5,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        approx(q_lag[0], 10.0, 1e-12);
        approx(q_lag[2], 20.0, 1e-12);
        assert!(q_lag[4].is_nan());

        // Bilinear 2-D zero-weight NaN isolation.
        let b2 = reconstruct_bilinear_2d_slice(
            &[0, 2],
            &[0, 2],
            &Array2::from_shape_vec((2, 2), vec![10.0, 15.0, 20.0, f64::NAN]).unwrap(),
            (3, 3),
            0..3,
            0..3,
            SubsamplingPrecision::Double,
        )
        .unwrap();
        approx(b2[[0, 0]], 10.0, 1e-12);
        approx(b2[[0, 1]], 12.5, 1e-12);
        approx(b2[[0, 2]], 15.0, 1e-12);
        approx(b2[[1, 0]], 15.0, 1e-12);
        approx(b2[[2, 0]], 20.0, 1e-12);
        assert!(b2[[2, 2]].is_nan());

        // Bilinear latlon zero-weight NaN isolation.
        let (ll_lat, ll_lon) = reconstruct_bilinear_latlon_slice(
            &[0, 2],
            &[0, 2],
            &Array2::from_shape_vec((2, 2), vec![10.0, 10.0, 20.0, f64::NAN]).unwrap(),
            &Array2::from_shape_vec((2, 2), vec![30.0, 40.0, 30.0, f64::NAN]).unwrap(),
            (3, 3),
            0..3,
            0..3,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(ll_lat[[0, 0]], 10.0, 1e-12);
        approx(ll_lon[[0, 0]], 30.0, 1e-12);
        approx(ll_lat[[0, 2]], 10.0, 1e-12);
        approx(ll_lon[[0, 2]], 40.0, 1e-12);
        approx(ll_lat[[2, 0]], 20.0, 1e-12);
        assert!(ll_lat[[2, 2]].is_nan());

        // Quadratic latlon zero-weight NaN isolation (ca/ce and Lagrange modes).
        let (ql_lat, ql_lon) = reconstruct_quadratic_latlon_slice(
            &[0, 2],
            &[10.0, f64::NAN],
            &[20.0, f64::NAN],
            Some(&[f64::NAN]),
            Some(&[f64::NAN]),
            3,
            0..3,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(ql_lat[0], 10.0, 1e-12);
        approx(ql_lon[0], 20.0, 1e-12);
        assert!(ql_lat[2].is_nan());

        let (qll_lat, qll_lon) = reconstruct_quadratic_latlon_slice(
            &[0, 2, 4],
            &[10.0, 20.0, f64::NAN],
            &[30.0, 40.0, f64::NAN],
            None,
            None,
            5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(qll_lat[0], 10.0, 1e-12);
        approx(qll_lon[0], 30.0, 1e-12);
        approx(qll_lat[2], 20.0, 1e-12);
        assert!(qll_lat[4].is_nan());

        // Biquadratic latlon zero-weight NaN isolation (expansion and Lagrange modes).
        let ca2_nan = Array2::from_shape_vec((2, 1), vec![0.0, f64::NAN]).unwrap();
        let ca3_nan = Array2::from_shape_vec((1, 1), vec![f64::NAN]).unwrap();
        let (bq_lat, bq_lon) = reconstruct_biquadratic_latlon_slice(
            &[0, 2],
            &[0, 2],
            &Array2::from_shape_vec((2, 2), vec![10.0, 10.0, 20.0, f64::NAN]).unwrap(),
            &Array2::from_shape_vec((2, 2), vec![30.0, 40.0, 30.0, f64::NAN]).unwrap(),
            BiQuadraticExpansion {
                ca2: Some(&ca2_nan),
                ca3: Some(&ca3_nan),
                ..BiQuadraticExpansion::default()
            },
            (3, 3),
            0..3,
            0..3,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(bq_lat[[0, 0]], 10.0, 1e-12);
        approx(bq_lon[[0, 0]], 30.0, 1e-12);
        approx(bq_lat[[0, 2]], 10.0, 1e-12);
        approx(bq_lon[[0, 2]], 40.0, 1e-12);
        approx(bq_lat[[2, 0]], 20.0, 1e-12);
        assert!(bq_lat[[2, 2]].is_nan());

        let mut bq_tlat =
            Array2::from_shape_vec((3, 3), vec![0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 10.0, 10.0, 10.0])
                .unwrap();
        let mut bq_tlon =
            Array2::from_shape_vec((3, 3), vec![0.0, 5.0, 10.0, 0.0, 5.0, 10.0, 0.0, 5.0, 10.0])
                .unwrap();
        bq_tlat[[2, 2]] = f64::NAN;
        bq_tlon[[2, 2]] = f64::NAN;
        let (bql_lat, bql_lon) = reconstruct_biquadratic_latlon_slice(
            &[0, 2, 4],
            &[0, 2, 4],
            &bq_tlat,
            &bq_tlon,
            BiQuadraticExpansion::default(),
            (5, 5),
            0..5,
            0..5,
            SubsamplingConfig::default(),
        )
        .unwrap();
        approx(bql_lat[[0, 0]], 0.0, 1e-12);
        approx(bql_lon[[0, 0]], 0.0, 1e-12);
        approx(bql_lat[[2, 2]], 5.0, 1e-12);
        assert!(bql_lat[[4, 4]].is_nan());
    }
}
