//! PyO3 bindings for chunk-pruning sparse extraction (`extract_points`,
//! `extract_trajectory`, `extract_mask`).
//!
//! Query arrays cross the FFI boundary as little-endian `f64` byte buffers and
//! results are returned as `f64` byte buffers plus a JSON execution report, so
//! the Rust layer never depends on NumPy.

use netcdf_ops::extract::{
    extract_mask as rs_extract_mask, extract_points as rs_extract_points,
    extract_trajectory as rs_extract_trajectory, ExtractConfig, ExtractMethod, ExtractOutput,
    MaskReduce, OutOfBounds,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use super::{extract_byte_payload, ops_err_to_py};
use crate::ffi_detach::detach_scoped;

fn bytes_to_f64(py: Python<'_>, obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<f64>> {
    let payload = extract_byte_payload(py, obj)?;
    let raw = payload.as_slice();
    if raw.len() % std::mem::size_of::<f64>() != 0 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a little-endian float64 buffer (length not a multiple of 8)"
        )));
    }
    Ok(raw
        .chunks_exact(std::mem::size_of::<f64>())
        .map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0u8; 8])))
        .collect())
}

fn bytes_to_u8(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    Ok(extract_byte_payload(py, obj)?.into_vec())
}

fn f64_to_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * std::mem::size_of::<f64>());
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Build an [`ExtractConfig`] from a Python mapping; unknown keys are rejected.
fn config_from_mapping(
    variable: &str,
    mapping: Option<&Bound<'_, PyDict>>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<ExtractConfig> {
    let mut cfg = ExtractConfig::new(variable);
    let mut wrap_flag: Option<bool> = None;
    let mut wrap_period: Option<f64> = None;
    if let Some(map) = mapping {
        for (k, v) in map.iter() {
            if v.is_none() {
                continue;
            }
            let key: String = k.extract()?;
            match key.as_str() {
                "method" => {
                    cfg.method =
                        ExtractMethod::parse(&v.extract::<String>()?).map_err(ops_err_to_py)?;
                }
                "x_dim" => cfg.x_dim = Some(v.extract()?),
                "y_dim" => cfg.y_dim = Some(v.extract()?),
                "time_dim" => cfg.time_dim = Some(v.extract()?),
                "fixed_indices" => cfg.fixed_indices = v.extract()?,
                "wrap_longitude" => wrap_flag = Some(v.extract()?),
                "lon_wrap_period" => wrap_period = Some(v.extract()?),
                "lon_wrap_max_gap_ratio" => cfg.lon_wrap_max_gap_ratio = v.extract()?,
                "nearest_tolerance" => cfg.nearest_tolerance = Some(v.extract()?),
                "time_tolerance" => cfg.time_tolerance = Some(v.extract()?),
                "out_of_bounds" => {
                    cfg.out_of_bounds =
                        OutOfBounds::parse(&v.extract::<String>()?).map_err(ops_err_to_py)?;
                }
                "mask_reduce" => {
                    cfg.mask_reduce =
                        MaskReduce::parse(&v.extract::<String>()?).map_err(ops_err_to_py)?;
                }
                "mask_default_fill" => cfg.mask_default_fill = v.extract()?,
                "max_mem_bytes" => cfg.max_mem_bytes = Some(v.extract()?),
                "auto_stream" => {
                    cfg.auto_stream =
                        netcdf_planner::AutoStreamMode::parse(&v.extract::<String>()?)
                            .map_err(|e| PyValueError::new_err(e.to_string()))?;
                }
                "offline_storage_policy" => {
                    cfg.offline_storage_policy =
                        netcdf_planner::OfflineStoragePolicy::parse(&v.extract::<String>()?)
                            .map_err(|e| PyValueError::new_err(e.to_string()))?;
                }
                "storage_medium" => {
                    cfg.storage_medium = Some(crate::planner::parse_storage_medium(
                        &v.extract::<String>()?,
                    )?);
                }
                "chunk_cache_bytes" => cfg.chunk_cache_bytes = v.extract()?,
                "chunk_cache_slots" => cfg.chunk_cache_slots = v.extract()?,
                "collect_chunk_plan" => cfg.collect_chunk_plan = v.extract()?,
                "profile_io" => cfg.profile_io = v.extract()?,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown extract config key '{other}'"
                    )))
                }
            }
        }
    }
    if wrap_flag == Some(false) {
        cfg.lon_wrap_period = None;
    } else if let Some(p) = wrap_period {
        cfg.lon_wrap_period = Some(p);
    }
    let parsed_security = crate::security::parse_security_arg(security)?;
    cfg.open_limits = crate::security::ops_open_limits(parsed_security);
    Ok(cfg)
}

fn output_to_py(py: Python<'_>, out: &ExtractOutput) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_time", out.n_time)?;
    d.set_item("n_query", out.n_query)?;
    d.set_item("values", PyBytes::new(py, &f64_to_bytes(&out.values)))?;
    match &out.times {
        Some(t) => d.set_item("times", PyBytes::new(py, &f64_to_bytes(t)))?,
        None => d.set_item("times", py.None())?,
    }
    d.set_item("time_units", out.time_units.as_deref())?;
    d.set_item("time_calendar", out.time_calendar.as_deref())?;
    match &out.handled {
        Some(h) => {
            let raw: Vec<u8> = h.iter().map(|&b| u8::from(b)).collect();
            d.set_item("handled", PyBytes::new(py, &raw))?;
        }
        None => d.set_item("handled", py.None())?,
    }
    d.set_item("mask_cells", out.mask_cells)?;
    d.set_item("report_json", out.report.to_json())?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (path, variable, y, x, *, config=None, security=None))]
fn extract_points_file(
    py: Python<'_>,
    path: &str,
    variable: &str,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyDict>>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let cfg = config_from_mapping(variable, config, security)?;
    let yv = bytes_to_f64(py, y, "y")?;
    let xv = bytes_to_f64(py, x, "x")?;
    let path = path.to_string();
    let out = detach_scoped(py, None, move || rs_extract_points(&path, &cfg, &yv, &xv))
        .map_err(ops_err_to_py)?;
    output_to_py(py, &out)
}

#[pyfunction]
#[pyo3(signature = (path, variable, t, y, x, *, config=None, security=None))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the typed extract configuration mapping plus query arrays"
)]
fn extract_trajectory_file(
    py: Python<'_>,
    path: &str,
    variable: &str,
    t: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyDict>>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let cfg = config_from_mapping(variable, config, security)?;
    let tv = bytes_to_f64(py, t, "t")?;
    let yv = bytes_to_f64(py, y, "y")?;
    let xv = bytes_to_f64(py, x, "x")?;
    let path = path.to_string();
    let out = detach_scoped(py, None, move || {
        rs_extract_trajectory(&path, &cfg, &tv, &yv, &xv)
    })
    .map_err(ops_err_to_py)?;
    output_to_py(py, &out)
}

#[pyfunction]
#[pyo3(signature = (path, variable, mask, *, config=None, security=None))]
fn extract_mask_file(
    py: Python<'_>,
    path: &str,
    variable: &str,
    mask: &Bound<'_, PyAny>,
    config: Option<&Bound<'_, PyDict>>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let cfg = config_from_mapping(variable, config, security)?;
    let mv = bytes_to_u8(py, mask)?;
    let path = path.to_string();
    let out = detach_scoped(py, None, move || rs_extract_mask(&path, &cfg, &mv))
        .map_err(ops_err_to_py)?;
    output_to_py(py, &out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extract_points_file, m)?)?;
    m.add_function(wrap_pyfunction!(extract_trajectory_file, m)?)?;
    m.add_function(wrap_pyfunction!(extract_mask_file, m)?)?;
    Ok(())
}
