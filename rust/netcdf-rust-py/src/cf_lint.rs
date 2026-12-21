//! PyO3 bindings for `netcdf_reader::cf::lint` (`lint_cf` and `CfLintReport`).

use netcdf_reader::cf::lint::{
    lint_cf_path_with_options, CfVersion, LintOptions, LintReport as RsLintReport,
    StandardNameTable,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::ffi_detach::detach_scoped;
use crate::nc_err_to_py;

/// Structured result returned by [`lint_cf`].
#[pyclass(frozen, name = "CfLintReport", from_py_object)]
#[derive(Clone)]
pub struct PyCfLintReport {
    inner: RsLintReport,
}

#[pymethods]
impl PyCfLintReport {
    #[getter]
    fn file(&self) -> Option<&str> {
        self.inner.file.as_deref()
    }

    #[getter]
    fn cf_version(&self) -> String {
        self.inner.cf_version.to_string()
    }

    #[getter]
    fn declared_conventions(&self) -> Option<&str> {
        self.inner.declared_conventions.as_deref()
    }

    #[getter]
    fn error_count(&self) -> usize {
        self.inner.error_count()
    }

    #[getter]
    fn warning_count(&self) -> usize {
        self.inner.warning_count()
    }

    #[getter]
    fn info_count(&self) -> usize {
        self.inner.info_count()
    }

    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Py<PyList>> {
        let items = PyList::empty(py);
        for d in &self.inner.diagnostics {
            let entry = PyDict::new(py);
            entry.set_item("rule_id", &d.rule_id)?;
            entry.set_item("cf_min_version", d.cf_min_version.to_string())?;
            entry.set_item("severity", d.severity.as_str())?;
            let loc = PyDict::new(py);
            loc.set_item("file", d.location.file.as_deref())?;
            loc.set_item("group", &d.location.group)?;
            loc.set_item("variable", d.location.variable.as_deref())?;
            loc.set_item("attribute", d.location.attribute.as_deref())?;
            loc.set_item("path", d.location.qualified_name())?;
            entry.set_item("location", loc)?;
            entry.set_item("message", &d.message)?;
            entry.set_item("suggestion", d.suggestion.as_deref())?;
            items.append(entry)?;
        }
        Ok(items.unbind())
    }

    #[pyo3(signature = (strict=false))]
    fn is_clean(&self, strict: bool) -> bool {
        self.inner.is_clean(strict)
    }

    #[pyo3(signature = (strict=false))]
    fn exit_code(&self, strict: bool) -> i32 {
        self.inner.exit_code(strict)
    }

    fn to_text(&self) -> String {
        self.inner.to_text()
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    fn to_sarif(&self) -> String {
        self.inner.to_sarif()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("file", self.inner.file.as_deref())?;
        d.set_item("cf_version", self.inner.cf_version.to_string())?;
        d.set_item(
            "declared_conventions",
            self.inner.declared_conventions.as_deref(),
        )?;
        d.set_item("error_count", self.inner.error_count())?;
        d.set_item("warning_count", self.inner.warning_count())?;
        d.set_item("info_count", self.inner.info_count())?;
        d.set_item("diagnostics", self.diagnostics(py)?)?;
        Ok(d.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "CfLintReport(cf_version='{}', errors={}, warnings={}, info={})",
            self.inner.cf_version,
            self.inner.error_count(),
            self.inner.warning_count(),
            self.inner.info_count()
        )
    }
}

/// Validate a NetCDF file against CF Conventions (1.0–1.12) completely offline.
#[pyfunction]
#[pyo3(signature = (
    path,
    *,
    cf_version=None,
    strict=false,
    check_coord_monotonic=false,
    check_recommended_metadata=true,
    check_standard_names=true,
    standard_name_table_xml=None,
    security=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Python keyword-only lint configuration mirrors LintOptions directly."
)]
fn lint_cf(
    py: Python<'_>,
    path: String,
    cf_version: Option<String>,
    strict: bool,
    check_coord_monotonic: bool,
    check_recommended_metadata: bool,
    check_standard_names: bool,
    standard_name_table_xml: Option<String>,
    security: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCfLintReport> {
    let parsed_security = crate::security::parse_security_arg(security)?;
    let open_opts = crate::security::open_options_from_security(parsed_security);
    let parsed_version = cf_version
        .as_deref()
        .map(CfVersion::parse)
        .transpose()
        .map_err(nc_err_to_py)?;
    let table = standard_name_table_xml
        .as_deref()
        .map(StandardNameTable::from_xml_path)
        .transpose()
        .map_err(nc_err_to_py)?;
    let opts = LintOptions {
        cf_version: parsed_version,
        strict,
        check_coord_monotonic,
        check_recommended_metadata,
        check_standard_names,
        standard_name_table: table,
        file_label: Some(path.clone()),
    };
    let report = detach_scoped(py, None, move || {
        lint_cf_path_with_options(&path, &opts, open_opts)
    })
    .map_err(nc_err_to_py)?;
    Ok(PyCfLintReport { inner: report })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCfLintReport>()?;
    m.add_function(wrap_pyfunction!(lint_cf, m)?)?;
    Ok(())
}
