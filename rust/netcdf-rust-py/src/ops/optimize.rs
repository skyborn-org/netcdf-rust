//! PyO3 bindings for the `netcdfx optimize` advisor and verified repacker.
//!
//! Configuration crosses the FFI boundary as a plain mapping (unknown keys are rejected,
//! omitted keys keep the Rust `OptimizeConfig` default) and the report returns as JSON.

use std::path::PathBuf;

use netcdf_ops::optimize::{
    analyze_netcdf as rs_analyze, optimize_netcdf as rs_optimize, parse_quantize_spec,
    AccessPattern, CodecPreset, OptimizeConfig,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::ops_err_to_py;
use crate::ffi_detach::detach_scoped;

/// Build an [`OptimizeConfig`] from a Python mapping; unknown keys are rejected.
fn config_from_mapping(
    mapping: Option<&Bound<'_, PyDict>>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<OptimizeConfig> {
    let mut cfg = OptimizeConfig::default();
    if let Some(map) = mapping {
        for (k, v) in map.iter() {
            if v.is_none() {
                continue;
            }
            let key: String = k.extract()?;
            match key.as_str() {
                "access" => {
                    cfg.access =
                        AccessPattern::parse(&v.extract::<String>()?).map_err(ops_err_to_py)?;
                }
                "target_chunk_bytes" => cfg.target_chunk_bytes = v.extract()?,
                "sample_budget_bytes" => cfg.sample_budget_bytes = v.extract()?,
                "codecs" => {
                    let specs: Vec<String> = v.extract()?;
                    cfg.codecs = specs
                        .iter()
                        .map(|s| CodecPreset::parse(s))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(ops_err_to_py)?;
                }
                "quantize" => {
                    cfg.quantize =
                        Some(parse_quantize_spec(&v.extract::<String>()?).map_err(ops_err_to_py)?);
                }
                "variables" => cfg.variables = Some(v.extract()?),
                "time_dim" => cfg.time_dim = Some(v.extract()?),
                "probe_repeats" => cfg.probe_repeats = v.extract()?,
                "measure_latency" => cfg.measure_latency = v.extract()?,
                "min_variable_bytes" => cfg.min_variable_bytes = v.extract()?,
                "include_current_layout" => cfg.include_current_layout = v.extract()?,
                "convert_classic_to_nc4" => cfg.convert_classic_to_nc4 = v.extract()?,
                "verify_roundtrip" => cfg.verify_roundtrip = v.extract()?,
                "verify_slab_bytes" => cfg.verify_slab_bytes = v.extract()?,
                "max_mem_bytes" => cfg.max_mem_bytes = Some(v.extract()?),
                "temp_dir" => cfg.temp_dir = Some(PathBuf::from(v.extract::<String>()?)),
                "append_history" => cfg.append_history = v.extract()?,
                "history_entry" => cfg.history_entry = Some(v.extract()?),
                "jobs" => cfg.jobs = Some(v.extract()?),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown optimize config key '{other}'"
                    )))
                }
            }
        }
    }
    let parsed_security = crate::security::parse_security_arg(security)?;
    cfg.open_limits = crate::security::ops_open_limits(parsed_security);
    Ok(cfg)
}

/// Analyse `path` (and repack to `output` when given); returns `{"json": <report>}`.
#[pyfunction]
#[pyo3(signature = (path, *, output=None, config=None, security=None))]
fn optimize_netcdf_file(
    py: Python<'_>,
    path: &str,
    output: Option<&str>,
    config: Option<&Bound<'_, PyDict>>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyDict>> {
    let cfg = config_from_mapping(config, security)?;
    let src = path.to_string();
    let dst = output.map(PathBuf::from);
    let jobs = cfg.jobs;
    let report = detach_scoped(py, jobs, move || match dst.as_deref() {
        Some(out) => rs_optimize(&src, Some(out), &cfg),
        None => rs_analyze(&src, &cfg),
    })
    .map_err(ops_err_to_py)?;
    let d = PyDict::new(py);
    d.set_item("json", report.to_json())?;
    Ok(d.unbind())
}

/// Return the Rust defaults of every advisor tunable.
#[pyfunction]
fn optimize_defaults(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let cfg = OptimizeConfig::default();
    let d = PyDict::new(py);
    d.set_item("access", cfg.access.as_str())?;
    d.set_item("target_chunk_bytes", cfg.target_chunk_bytes)?;
    d.set_item("sample_budget_bytes", cfg.sample_budget_bytes)?;
    let codecs = PyList::new(py, cfg.codecs.iter().map(|c| c.name.as_str()))?;
    d.set_item("codecs", codecs)?;
    d.set_item("quantize", py.None())?;
    d.set_item("probe_repeats", cfg.probe_repeats)?;
    d.set_item("measure_latency", cfg.measure_latency)?;
    d.set_item("min_variable_bytes", cfg.min_variable_bytes)?;
    d.set_item("include_current_layout", cfg.include_current_layout)?;
    d.set_item("convert_classic_to_nc4", cfg.convert_classic_to_nc4)?;
    d.set_item("verify_roundtrip", cfg.verify_roundtrip)?;
    d.set_item("verify_slab_bytes", cfg.verify_slab_bytes)?;
    d.set_item("append_history", cfg.append_history)?;
    Ok(d.unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(optimize_netcdf_file, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_defaults, m)?)?;
    Ok(())
}
