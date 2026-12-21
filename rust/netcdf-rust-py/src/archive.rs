//! PyO3 bridge for transparent archive container inspection (`list_archive_members`).

use netcdf_reader::archive::list_archive_members as rs_list_archive_members;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::ffi_detach::detach_scoped;
use crate::nc_err_to_py;

/// List selectable members inside a compressed stream or archive container.
#[pyfunction]
#[pyo3(signature = (path, *, max_archive_bytes=None))]
fn list_archive_members<'py>(
    py: Python<'py>,
    path: String,
    max_archive_bytes: Option<usize>,
) -> PyResult<Py<PyList>> {
    let members = detach_scoped(py, None, move || {
        rs_list_archive_members(&path, max_archive_bytes)
    })
    .map_err(nc_err_to_py)?;
    let out = PyList::empty(py);
    for m in members {
        let d = PyDict::new(py);
        d.set_item("name", m.name)?;
        d.set_item("size", m.size)?;
        d.set_item("compressed_size", m.compressed_size)?;
        d.set_item("method", m.method)?;
        d.set_item("data_offset", m.data_offset)?;
        d.set_item("is_zero_copy", m.is_zero_copy)?;
        out.append(d)?;
    }
    Ok(out.unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(list_archive_members, m)?)?;
    Ok(())
}
