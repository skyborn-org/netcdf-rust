//! PyO3 bindings for `netcdf_reader::diff` (`compare_netcdf` and `DiffReport`).

use netcdf_reader::diff::{
    compare_paths_with_options, DiffOptions, DiffReport as RsDiffReport, DEFAULT_RECORD_SAMPLES,
    DEFAULT_SLAB_BUDGET_BYTES,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::ffi_detach::detach_scoped;
use crate::nc_err_to_py;

/// Structured result returned by [`compare_netcdf`].
#[pyclass(frozen, name = "DiffReport", from_py_object)]
#[derive(Clone)]
pub struct PyDiffReport {
    inner: RsDiffReport,
}

#[pymethods]
impl PyDiffReport {
    #[getter]
    fn left_path(&self) -> &str {
        &self.inner.left_path
    }

    #[getter]
    fn right_path(&self) -> &str {
        &self.inner.right_path
    }

    #[getter]
    fn left_format(&self) -> &str {
        &self.inner.left_format
    }

    #[getter]
    fn right_format(&self) -> &str {
        &self.inner.right_format
    }

    #[getter]
    fn identical(&self) -> bool {
        self.inner.identical
    }

    #[getter]
    fn truncated(&self) -> bool {
        self.inner.truncated
    }

    #[getter]
    fn exit_code(&self) -> i32 {
        self.inner.exit_code()
    }

    #[getter]
    fn schema_diffs<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let items = PyList::empty(py);
        for rec in &self.inner.schema_diffs {
            let d = PyDict::new(py);
            d.set_item("kind", rec.kind.as_str())?;
            d.set_item("path", &rec.path)?;
            d.set_item("detail", &rec.detail)?;
            d.set_item("left", rec.left.as_deref())?;
            d.set_item("right", rec.right.as_deref())?;
            items.append(d)?;
        }
        Ok(items.unbind())
    }

    #[getter]
    fn variable_diffs<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let items = PyList::empty(py);
        for var in &self.inner.variable_diffs {
            let d = PyDict::new(py);
            d.set_item("name", &var.name)?;
            d.set_item("left_dtype", &var.left_dtype)?;
            d.set_item("right_dtype", &var.right_dtype)?;
            d.set_item("shape", &var.shape)?;
            d.set_item("n_elements", var.n_elements)?;
            d.set_item("n_compared", var.n_compared)?;
            d.set_item("n_differing", var.n_differing)?;
            d.set_item("n_mask_mismatch", var.n_mask_mismatch)?;
            d.set_item("n_fill_mismatch", var.n_fill_mismatch)?;
            d.set_item("n_nan_mismatch", var.n_nan_mismatch)?;
            d.set_item("n_inf_mismatch", var.n_inf_mismatch)?;
            d.set_item("min_diff", var.min_diff)?;
            d.set_item("max_diff", var.max_diff)?;
            d.set_item("max_abs_diff", var.max_abs_diff)?;
            d.set_item("max_rel_diff", var.max_rel_diff)?;
            d.set_item("max_ulp", var.max_ulp)?;
            d.set_item("mean_abs_diff", var.mean_abs_diff)?;
            d.set_item("rmse", var.rmse)?;
            d.set_item(
                "exact_int_max_abs",
                var.exact_int_max_abs.map(|v| v.to_string()),
            )?;
            d.set_item("worst_index", &var.worst_index)?;
            d.set_item("truncated", var.truncated)?;
            let samples = PyList::empty(py);
            for s in &var.samples {
                let sd = PyDict::new(py);
                sd.set_item("index", &s.index)?;
                sd.set_item("left", &s.left)?;
                sd.set_item("right", &s.right)?;
                sd.set_item("abs_diff", s.abs_diff)?;
                sd.set_item("rel_diff", s.rel_diff)?;
                sd.set_item("ulp", s.ulp)?;
                sd.set_item("reason", s.reason.as_str())?;
                samples.append(sd)?;
            }
            d.set_item("samples", samples)?;
            items.append(d)?;
        }
        Ok(items.unbind())
    }

    fn to_text(&self) -> String {
        self.inner.to_text()
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("left_path", &self.inner.left_path)?;
        d.set_item("right_path", &self.inner.right_path)?;
        d.set_item("left_format", &self.inner.left_format)?;
        d.set_item("right_format", &self.inner.right_format)?;
        d.set_item("identical", self.inner.identical)?;
        d.set_item("truncated", self.inner.truncated)?;
        d.set_item("exit_code", self.inner.exit_code())?;
        d.set_item("schema_diffs", self.schema_diffs(py)?)?;
        d.set_item("variable_diffs", self.variable_diffs(py)?)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "DiffReport(identical={}, schema_diffs={}, variable_diffs={}, truncated={})",
            self.inner.identical,
            self.inner.schema_diffs.len(),
            self.inner.variable_diffs.len(),
            self.inner.truncated
        )
    }
}

/// Compare two NetCDF files using the chunk-parallel pure-Rust diff engine.
#[pyfunction]
#[pyo3(signature = (
    left,
    right,
    *,
    compare_metadata=true,
    compare_data=true,
    compare_format=true,
    compare_global_attrs=true,
    compare_attrs=true,
    compare_groups=true,
    compare_chunking=false,
    ignore_attrs=None,
    include_vars=None,
    exclude_vars=None,
    force_dtype_compare=false,
    atol=0.0,
    rtol=0.0,
    max_ulp=None,
    equal_nan=true,
    check_nan_payload=false,
    check_signed_zero=false,
    check_fill_mask=true,
    max_diffs_per_var=None,
    max_total_diffs=None,
    quiet=false,
    slab_budget_bytes=DEFAULT_SLAB_BUDGET_BYTES,
    num_threads=None,
    record_samples=DEFAULT_RECORD_SAMPLES,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Python keyword-only diff configuration mirrors DiffOptions directly."
)]
fn compare_netcdf(
    py: Python<'_>,
    left: String,
    right: String,
    compare_metadata: bool,
    compare_data: bool,
    compare_format: bool,
    compare_global_attrs: bool,
    compare_attrs: bool,
    compare_groups: bool,
    compare_chunking: bool,
    ignore_attrs: Option<Vec<String>>,
    include_vars: Option<Vec<String>>,
    exclude_vars: Option<Vec<String>>,
    force_dtype_compare: bool,
    atol: f64,
    rtol: f64,
    max_ulp: Option<u64>,
    equal_nan: bool,
    check_nan_payload: bool,
    check_signed_zero: bool,
    check_fill_mask: bool,
    max_diffs_per_var: Option<usize>,
    max_total_diffs: Option<usize>,
    quiet: bool,
    slab_budget_bytes: usize,
    num_threads: Option<usize>,
    record_samples: usize,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDiffReport> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let opts = DiffOptions {
        compare_metadata,
        compare_data,
        compare_format,
        compare_global_attrs,
        compare_attrs,
        compare_groups,
        compare_chunking,
        ignore_attrs: ignore_attrs.unwrap_or_default(),
        include_vars: include_vars.unwrap_or_default(),
        exclude_vars: exclude_vars.unwrap_or_default(),
        force_dtype_compare,
        atol,
        rtol,
        max_ulp,
        equal_nan,
        check_nan_payload,
        check_signed_zero,
        check_fill_mask,
        max_diffs_per_var,
        max_total_diffs,
        quiet,
        slab_budget_bytes,
        num_threads,
        record_samples,
        left_label: Some(left.clone()),
        right_label: Some(right.clone()),
    };
    let report = detach_scoped(py, num_threads, move || {
        compare_paths_with_options(&left, &right, &opts, || {
            crate::security::open_options_from_security(parsed_security)
        })
    })
    .map_err(nc_err_to_py)?;
    Ok(PyDiffReport { inner: report })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDiffReport>()?;
    m.add_function(wrap_pyfunction!(compare_netcdf, m)?)?;
    Ok(())
}
