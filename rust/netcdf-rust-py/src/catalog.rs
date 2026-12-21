//! PyO3 bridge for the Rayon-parallel Rust NetCDF header scanner (`scan_catalog`).

use std::collections::HashMap;
use std::path::PathBuf;

use crate::ffi_detach::detach_scoped;

use netcdf_reader::catalog::{scan_catalog as rs_scan_catalog, CatalogOptions};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::nc_err_to_py;

/// Scan files, directories, or glob patterns in parallel and extract NetCDF metadata records.
#[pyfunction]
#[pyo3(signature = (
    paths,
    *,
    recursive=true,
    attrs=None,
    num_threads=None,
    include_archives=true,
    ignore_errors=false,
    skip_unchanged=None,
    max_archive_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "Python keyword arguments mirror CatalogOptions directly."
)]
fn scan_catalog<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    recursive: bool,
    attrs: Option<Vec<String>>,
    num_threads: Option<usize>,
    include_archives: bool,
    ignore_errors: bool,
    skip_unchanged: Option<HashMap<String, (i64, u64)>>,
    max_archive_bytes: Option<usize>,
) -> PyResult<Py<PyDict>> {
    let checked_threads = crate::validate_num_threads(num_threads)?;
    let inputs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let options = CatalogOptions {
        recursive,
        include_archives,
        attr_keys: attrs,
        num_threads: checked_threads,
        ignore_errors,
        skip_unchanged: skip_unchanged.unwrap_or_default(),
        max_archive_bytes,
    };
    let num_threads = options.num_threads;
    let result = detach_scoped(py, num_threads, move || rs_scan_catalog(&inputs, &options))
        .map_err(nc_err_to_py)?;

    let records_py = PyList::empty(py);
    for rec in result.records {
        let d = PyDict::new(py);
        d.set_item("path", rec.path)?;
        d.set_item("mtime_ns", rec.mtime_ns)?;
        d.set_item("size", rec.size)?;
        d.set_item("format", rec.format)?;
        d.set_item("groups", rec.groups)?;

        let dims_py = PyList::empty(py);
        for dim in rec.dimensions {
            let dd = PyDict::new(py);
            dd.set_item("group_path", dim.group_path)?;
            dd.set_item("name", dim.name)?;
            dd.set_item("size", dim.size)?;
            dd.set_item("is_unlimited", dim.is_unlimited)?;
            dims_py.append(dd)?;
        }
        d.set_item("dimensions", dims_py)?;

        let vars_py = PyList::empty(py);
        for var in rec.variables {
            let vd = PyDict::new(py);
            vd.set_item("group_path", var.group_path)?;
            vd.set_item("name", var.name)?;
            vd.set_item("dimensions", var.dimensions)?;
            vd.set_item("dtype", var.dtype)?;
            vd.set_item("shape", var.shape)?;
            vd.set_item("chunk_shape", var.chunk_shape)?;
            vd.set_item("standard_name", var.standard_name)?;
            vd.set_item("units", var.units)?;
            vd.set_item("long_name", var.long_name)?;
            vars_py.append(vd)?;
        }
        d.set_item("variables", vars_py)?;

        let attrs_py = PyDict::new(py);
        for (k, v) in rec.global_attrs {
            attrs_py.set_item(k, v)?;
        }
        d.set_item("global_attrs", attrs_py)?;

        d.set_item("time_var", rec.time_var)?;
        d.set_item("time_units", rec.time_units)?;
        d.set_item("time_calendar", rec.time_calendar)?;
        d.set_item("time_start", rec.time_start)?;
        d.set_item("time_end", rec.time_end)?;
        d.set_item("time_start_num", rec.time_start_num)?;
        d.set_item("time_end_num", rec.time_end_num)?;
        d.set_item("lat_min", rec.lat_min)?;
        d.set_item("lat_max", rec.lat_max)?;
        d.set_item("lon_min", rec.lon_min)?;
        d.set_item("lon_max", rec.lon_max)?;
        records_py.append(d)?;
    }

    let errors_py = PyList::empty(py);
    for err in result.errors {
        let ed = PyDict::new(py);
        ed.set_item("path", err.path)?;
        ed.set_item("message", err.message)?;
        errors_py.append(ed)?;
    }

    let out = PyDict::new(py);
    out.set_item("records", records_py)?;
    out.set_item("skipped", result.skipped)?;
    out.set_item("seen_paths", result.seen_paths)?;
    out.set_item("errors", errors_py)?;
    Ok(out.unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_catalog, m)?)?;
    Ok(())
}
